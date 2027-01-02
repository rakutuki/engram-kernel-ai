#!/usr/bin/env python3
"""Stage 33-B: Safe, poc/.venv-preserving Tier-M (4B/8B) OpenVINO INT4 IR Builder.

Supports two reproducible acquisition / build modes without ever installing
`optimum-intel` into `poc/.venv` (preserving `torch+xpu` and `openvino` coexistence):

  1. `prebuilt` (default, fast):
     Downloads official OpenVINO INT4 IR weights from Hugging Face
     (`OpenVINO/Qwen3-4B-int4-ov` or `OpenVINO/Qwen3-8B-int4-ov`) and stages them
     into `poc/.cache/ov_models/<dir_name>` strictly via `shutil.copyfile`
     (never `Move-Item` from `%TEMP%`, preserving standard Windows NTFS ACLs).

  2. `local-nncf` (reproducible local quantization):
     - If `--fp16-ir-dir` is given: loads `openvino_model.xml` directly in `poc/.venv`
       and compresses weights with `nncf.compress_weights` (INT4_SYM / INT4_ASYM,
       group_size=128, optional AWQ / scale estimation), saving via `ov.save_model`
       and copying tokenizer / chat template files via `shutil.copyfile`.
     - If `--hf-source` (or default HF model ID like `Qwen/Qwen3-4B`) is given:
       exports an intermediate FP16 Stateful OpenVINO IR into a workspace staging
       directory using an isolated `uvx` environment (zero impact on `poc/.venv`),
       then compresses it with `poc/.venv`'s `nncf.compress_weights` and promotes
       artifacts via `shutil.copyfile`.

Usage:
    poc\\.venv\\Scripts\\python.exe poc\\scripts\\build_tier_m_ov_ir.py --self-check
    poc\\.venv\\Scripts\\python.exe poc\\scripts\\build_tier_m_ov_ir.py --profile tier-m-4b --mode prebuilt --verify-gpu
    poc\\.venv\\Scripts\\python.exe poc\\scripts\\build_tier_m_ov_ir.py --profile tier-m-4b --mode local-nncf --fp16-ir-dir poc\\.cache\\ov_models\\qwen3-4b-fp16-ov
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent

for _p in (str(REPO_ROOT), str(POC_ROOT), str(POC_ROOT / "poc_a_router")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from poc_a_router.core_profiles import (  # noqa: E402
    CoreProfileSpec,
    OFFICIAL_CORE_PROFILES,
    TIER_M_PROFILES,
    detect_core_family_from_model_dir,
    detect_core_profile_from_model_dir,
    get_core_profile_spec,
)
from poc_a_router.device_resolver import (  # noqa: E402
    resolve_device_for_profile,
)

DEFAULT_MODELS_DIR = POC_ROOT / ".cache" / "ov_models"
DEFAULT_STAGING_DIR = POC_ROOT / ".cache" / "tier_m_build_staging"

OFFICIAL_PREBUILT_REPOS: dict[str, str] = {
    "tier-m-4b": "OpenVINO/Qwen3-4B-int4-ov",
    "tier-m-8b": "OpenVINO/Qwen3-8B-int4-ov",
}

OFFICIAL_HF_BASE_REPOS: dict[str, str] = {
    "tier-m-4b": "Qwen/Qwen3-4B",
    "tier-m-8b": "Qwen/Qwen3-8B",
}

REQUIRED_OV_FILES: tuple[str, ...] = (
    "openvino_model.xml",
    "openvino_model.bin",
    "openvino_tokenizer.xml",
    "openvino_tokenizer.bin",
    "openvino_detokenizer.xml",
    "openvino_detokenizer.bin",
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "openvino_config.json",
)

OPTIONAL_OV_FILES: tuple[str, ...] = (
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
)

_SAFE_REL_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_DEFAULT_HASH_CHUNK = 1024 * 1024  # 1 MiB


@dataclass(frozen=True)
class TierMBuildTarget:
    profile_name: str
    spec: CoreProfileSpec
    prebuilt_hf_repo: str
    base_hf_repo: str
    output_dir: Path


@dataclass
class BuildVerificationReport:
    ok: bool
    profile_name: str
    mode: str
    output_dir: str
    detected_core_family: str
    detected_core_profile: str
    config_summary: dict[str, Any]
    missing_files: list[str]
    file_entries: list[dict[str, Any]]
    total_bytes: int
    gpu_smoke: dict[str, Any] | None = None
    manifest_snippet: dict[str, Any] | None = None
    elapsed_sec: float = 0.0
    notes: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _log(msg: str, *, quiet: bool = False) -> None:
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


def compute_sha256(path: Path, chunk_size: int = _DEFAULT_HASH_CHUNK) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def validate_safe_filename(filename: str) -> str:
    """Reject path traversal, separators, or hidden dot-entries."""
    cleaned = str(filename or "").strip()
    if (
        not cleaned
        or cleaned in (".", "..")
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or not _SAFE_REL_NAME_RE.match(cleaned)
    ):
        raise ValueError(f"Unsafe artifact filename rejected: {filename!r}")
    return cleaned


def resolve_safe_output_dir(
    profile_name: str,
    *,
    models_dir: Path = DEFAULT_MODELS_DIR,
    output_dir: Path | None = None,
    allowed_root: Path | None = None,
) -> TierMBuildTarget:
    """Resolve and validate the Tier-M profile and destination directory."""
    spec = get_core_profile_spec(profile_name)
    if spec is None or spec.tier != "M" or spec.profile_name not in TIER_M_PROFILES:
        raise ValueError(
            f"Unsupported Tier-M profile {profile_name!r}. "
            f"Supported: {', '.join(TIER_M_PROFILES)}"
        )

    base_models = Path(models_dir).resolve()
    if output_dir is not None:
        resolved_out = Path(output_dir).resolve()
    else:
        resolved_out = (base_models / spec.model_dir_name).resolve()

    guard_root = Path(allowed_root).resolve() if allowed_root is not None else base_models
    if output_dir is None:
        try:
            resolved_out.relative_to(guard_root)
        except ValueError as exc:
            raise ValueError(
                f"Output directory escapes allowed root {guard_root}: {resolved_out}"
            ) from exc

    return TierMBuildTarget(
        profile_name=spec.profile_name,
        spec=spec,
        prebuilt_hf_repo=OFFICIAL_PREBUILT_REPOS[spec.profile_name],
        base_hf_repo=OFFICIAL_HF_BASE_REPOS[spec.profile_name],
        output_dir=resolved_out,
    )


def copy_file_inheriting_acl(src: Path, dst: Path) -> Path:
    """Copy a file via `shutil.copyfile` so destination inherits workspace NTFS ACLs.

    Never uses `shutil.move` / `os.replace` from `%TEMP%` to avoid inheriting
    restrictive temporary-folder ACLs that break OpenVINO / .NET readers.
    """
    src_p = Path(src)
    dst_p = Path(dst)
    if src_p.is_symlink():
        src_p = src_p.resolve()
    if not src_p.is_file():
        raise FileNotFoundError(f"Source file not found: {src_p}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    if src_p.resolve() == dst_p.resolve():
        return dst_p
    tmp_dst = dst_p.parent / f".{dst_p.name}.copying.tmp"
    try:
        shutil.copyfile(src_p, tmp_dst)
        # Same-directory replace preserves the newly created file's workspace ACL.
        os.replace(tmp_dst, dst_p)
    finally:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass
    return dst_p


def validate_tier_m_model_dir(
    model_dir: Path,
    spec: CoreProfileSpec,
    *,
    compute_hashes: bool = True,
) -> tuple[bool, list[str], dict[str, Any], list[dict[str, Any]], int]:
    """Validate required files, `config.json` dimensions, and core family detection."""
    out = Path(model_dir)
    missing: list[str] = []
    for fname in REQUIRED_OV_FILES:
        validate_safe_filename(fname)
        if not (out / fname).is_file():
            missing.append(fname)

    cfg_summary: dict[str, Any] = {}
    cfg_path = out / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_summary = {
            "model_type": cfg.get("model_type"),
            "architectures": cfg.get("architectures"),
            "num_hidden_layers": int(cfg.get("num_hidden_layers") or 0),
            "hidden_size": int(cfg.get("hidden_size") or 0),
            "vocab_size": int(cfg.get("vocab_size") or 0),
            "max_position_embeddings": int(cfg.get("max_position_embeddings") or 0),
            "num_attention_heads": int(cfg.get("num_attention_heads") or 0),
            "num_key_value_heads": int(cfg.get("num_key_value_heads") or 0),
        }
        if cfg_summary["num_hidden_layers"] != spec.num_layers:
            missing.append(
                f"config.json:num_hidden_layers={cfg_summary['num_hidden_layers']}!=expected({spec.num_layers})"
            )
        if cfg_summary["hidden_size"] != spec.hidden_size:
            missing.append(
                f"config.json:hidden_size={cfg_summary['hidden_size']}!=expected({spec.hidden_size})"
            )

    file_entries: list[dict[str, Any]] = []
    total_bytes = 0
    for fname in REQUIRED_OV_FILES:
        fp = out / fname
        if fp.is_file():
            sz = fp.stat().st_size
            total_bytes += sz
            entry: dict[str, Any] = {
                "path": fname,
                "approx_bytes": sz,
                "required": True,
            }
            if compute_hashes:
                entry["sha256"] = compute_sha256(fp)
            file_entries.append(entry)

    ok = len(missing) == 0
    return ok, missing, cfg_summary, file_entries, total_bytes


def build_manifest_snippet(
    target: TierMBuildTarget,
    *,
    hf_repo_id: str,
    file_entries: list[dict[str, Any]],
    total_bytes: int,
    status: str = "ready",
) -> dict[str, Any]:
    """Generate a `runtime/models_manifest.json` compatible profile snippet."""
    spec = target.spec
    return {
        spec.profile_name: {
            "tier": spec.tier,
            "opt_in": spec.opt_in,
            "status": status,
            "base_model": target.base_hf_repo,
            "hf_repo_id": hf_repo_id,
            "dir_name": spec.model_dir_name,
            "core_family": spec.core_family,
            "num_layers": spec.num_layers,
            "approx_size_mb": max(1, int(round(total_bytes / (1024 * 1024)))),
            "preferred_device": spec.preferred_device,
            "min_vram_gb": spec.min_vram_gb,
            "max_context_tokens": spec.max_context_tokens,
            "files": file_entries,
        }
    }


def fetch_prebuilt_tier_m_ir(
    target: TierMBuildTarget,
    *,
    hf_repo_id: str | None = None,
    revision: str | None = None,
    force: bool = False,
    quiet: bool = False,
    downloader: Callable[..., str] | None = None,
    available_files: set[str] | None = None,
) -> dict[str, Any]:
    """Download official OpenVINO INT4 IR artifacts into workspace via `shutil.copyfile`."""
    repo = (hf_repo_id or target.prebuilt_hf_repo).strip()
    out_dir = target.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if downloader is None:
        from huggingface_hub import HfApi, hf_hub_download  # type: ignore

        api = HfApi()
        info = api.model_info(repo, revision=revision)
        available_remote = (
            set(available_files)
            if available_files is not None
            else {s.rfilename for s in (info.siblings or [])}
        )
        downloader_fn = hf_hub_download
    else:
        available_remote = (
            set(available_files)
            if available_files is not None
            else set(REQUIRED_OV_FILES)
        )
        downloader_fn = downloader

    wanted: list[str] = []
    for fname in REQUIRED_OV_FILES:
        validate_safe_filename(fname)
        if fname not in available_remote:
            raise FileNotFoundError(f"Required file {fname!r} missing in remote repo {repo!r}")
        wanted.append(fname)
    for fname in OPTIONAL_OV_FILES:
        validate_safe_filename(fname)
        if fname in available_remote:
            wanted.append(fname)

    copied: list[str] = []
    skipped_existing: list[str] = []
    for idx, fname in enumerate(wanted, start=1):
        dst = out_dir / fname
        if dst.is_file() and dst.stat().st_size > 0 and not force:
            skipped_existing.append(fname)
            _log(f"  [{idx}/{len(wanted)}] keep existing {fname} ({dst.stat().st_size:,} B)", quiet=quiet)
            continue
        _log(f"  [{idx}/{len(wanted)}] downloading {repo}/{fname} ...", quiet=quiet)
        cached_path = Path(downloader_fn(repo_id=repo, filename=fname, revision=revision))
        copy_file_inheriting_acl(cached_path, dst)
        copied.append(fname)
        _log(f"  [{idx}/{len(wanted)}] staged {fname} ({dst.stat().st_size:,} B)", quiet=quiet)

    return {
        "source_repo": repo,
        "revision": revision or "main",
        "copied_files": copied,
        "skipped_existing_files": skipped_existing,
    }


def _ensure_ov_tokenizers(
    source_dir: Path,
    out_dir: Path,
    *,
    quiet: bool = False,
) -> list[str]:
    """Copy existing OpenVINO tokenizer IRs or convert them via `openvino_tokenizers`."""
    tok_files = (
        "openvino_tokenizer.xml",
        "openvino_tokenizer.bin",
        "openvino_detokenizer.xml",
        "openvino_detokenizer.bin",
    )
    if all((source_dir / f).is_file() for f in tok_files):
        for f in tok_files:
            copy_file_inheriting_acl(source_dir / f, out_dir / f)
        return list(tok_files)

    _log("  Generating OpenVINO tokenizer/detokenizer IR via openvino_tokenizers...", quiet=quiet)
    import openvino as ov  # type: ignore
    import openvino_tokenizers  # type: ignore
    from transformers import AutoTokenizer  # type: ignore

    hf_tok = AutoTokenizer.from_pretrained(str(source_dir), trust_remote_code=False)
    ov_tok, ov_detok = openvino_tokenizers.convert_tokenizer(hf_tok, with_detokenizer=True)
    ov.save_model(ov_tok, str(out_dir / "openvino_tokenizer.xml"))
    ov.save_model(ov_detok, str(out_dir / "openvino_detokenizer.xml"))
    return list(tok_files)


def _export_fp16_ir_via_isolated_uvx(
    hf_source: str,
    staging_dir: Path,
    *,
    quiet: bool = False,
) -> Path:
    """Export an HF CausalLM to FP16 Stateful OpenVINO IR using isolated `uvx`.

    Never modifies `poc/.venv` (`torch+xpu` and `openvino` remain untouched).
    """
    uvx_exe = shutil.which("uvx")
    if not uvx_exe:
        raise RuntimeError(
            "`uvx` was not found on PATH. Install `uv` or supply an existing "
            "`--fp16-ir-dir`, or use `--mode prebuilt`."
        )
    staging_dir = Path(staging_dir).resolve()
    staging_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        uvx_exe,
        "--from",
        "optimum-intel[openvino]",
        "optimum-cli",
        "export",
        "openvino",
        "--model",
        hf_source,
        "--task",
        "text-generation-with-past",
        "--weight-format",
        "fp16",
        str(staging_dir),
    ]
    _log(f"  Running isolated uvx FP16 export: {' '.join(cmd)}", quiet=quiet)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Isolated uvx export failed with exit code {proc.returncode}")
    if not (staging_dir / "openvino_model.xml").is_file():
        raise FileNotFoundError(f"uvx export did not produce openvino_model.xml in {staging_dir}")
    return staging_dir


def build_local_nncf_tier_m_ir(
    target: TierMBuildTarget,
    *,
    fp16_ir_dir: Path | None = None,
    hf_source: str | None = None,
    quant_mode: str = "int4_sym",
    group_size: int = 128,
    ratio: float = 1.0,
    quiet: bool = False,
) -> dict[str, Any]:
    """Compress an FP16 OpenVINO IR to INT4 using `poc/.venv`'s `nncf.compress_weights`."""
    if fp16_ir_dir is not None:
        src_ir_dir = Path(fp16_ir_dir).resolve()
        if not (src_ir_dir / "openvino_model.xml").is_file():
            raise FileNotFoundError(f"FP16 OpenVINO IR not found: {src_ir_dir / 'openvino_model.xml'}")
        export_origin = f"fp16_ir:{src_ir_dir}"
    else:
        src_hf = (hf_source or target.base_hf_repo).strip()
        staging = DEFAULT_STAGING_DIR / f"{target.spec.model_dir_name}_fp16_stage"
        src_ir_dir = _export_fp16_ir_via_isolated_uvx(src_hf, staging, quiet=quiet)
        export_origin = f"uvx_isolated_fp16:{src_hf}"

    import nncf  # type: ignore
    import openvino as ov  # type: ignore

    mode_map = {
        "int4_sym": nncf.CompressWeightsMode.INT4_SYM,
        "int4_asym": nncf.CompressWeightsMode.INT4_ASYM,
    }
    if quant_mode not in mode_map:
        raise ValueError(f"Unsupported quant_mode={quant_mode!r}; use int4_sym or int4_asym")

    out_dir = target.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    _log(f"  Reading FP16 IR from {src_ir_dir} ...", quiet=quiet)
    core = ov.Core()
    ov_model = core.read_model(str(src_ir_dir / "openvino_model.xml"))

    _log(
        f"  Running nncf.compress_weights(mode={quant_mode}, group_size={group_size}, ratio={ratio}) ...",
        quiet=quiet,
    )
    compressed = nncf.compress_weights(
        ov_model,
        mode=mode_map[quant_mode],
        group_size=int(group_size),
        ratio=float(ratio),
        backup_mode=nncf.CompressWeightsMode.INT8_SYM,
        all_layers=True,
    )
    ov.save_model(compressed, str(out_dir / "openvino_model.xml"), compress_to_fp16=True)

    # Copy metadata & tokenizer files inheriting workspace NTFS ACLs.
    meta_files = (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        *OPTIONAL_OV_FILES,
    )
    for fname in meta_files:
        src_f = src_ir_dir / fname
        if src_f.is_file():
            copy_file_inheriting_acl(src_f, out_dir / fname)

    _ensure_ov_tokenizers(src_ir_dir, out_dir, quiet=quiet)

    ov_cfg = {
        "dtype": "fp16",
        "quantization_config": {
            "bits": 4,
            "sym": quant_mode == "int4_sym",
            "group_size": int(group_size),
            "ratio": float(ratio),
            "backup_mode": "int8_sym",
            "all_layers": True,
            "builder": "engram-kernel-ai/build_tier_m_ov_ir.py",
        },
        "source_origin": export_origin,
    }
    (out_dir / "openvino_config.json").write_text(
        json.dumps(ov_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "source_origin": export_origin,
        "quant_mode": quant_mode,
        "group_size": int(group_size),
        "ratio": float(ratio),
    }


def run_gpu_smoke_verify(
    model_dir: Path,
    spec: CoreProfileSpec,
    *,
    requested_device: str = "auto",
    quiet: bool = False,
) -> dict[str, Any]:
    """Run a minimal OpenVINO GenAI GPU LLMPipeline smoke load & 8-token generation."""
    dev_res = resolve_device_for_profile(spec, requested_device)
    dev = dev_res.resolved_device
    if not dev.upper().startswith("GPU"):
        return {
            "ok": False,
            "skipped": True,
            "reason": f"No eligible GPU for {spec.profile_name}: {dev_res.reason}",
            "device_resolution": dev_res.to_dict(),
        }

    import openvino_genai as ov_genai  # type: ignore

    cache_dir = POC_ROOT / ".cache" / "ov_cache" / f"llm_{dev.lower().replace('.', '_')}_{model_dir.name}_{dev_res.recommended_context_bucket}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    _log(
        f"  [GPU Smoke] Loading {model_dir.name} on {dev} "
        f"(ctx={dev_res.recommended_context_bucket}, cache={cache_dir.name}) ...",
        quiet=quiet,
    )
    t_load0 = time.perf_counter()
    pipe = ov_genai.LLMPipeline(str(model_dir), dev, CACHE_DIR=str(cache_dir))
    load_sec = time.perf_counter() - t_load0

    cfg = ov_genai.GenerationConfig()
    cfg.max_new_tokens = 12
    cfg.do_sample = False

    t_gen0 = time.perf_counter()
    prompt = "<|im_start|>user\nReply with OK only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    out_text = str(pipe.generate(prompt, cfg)).strip()
    gen_sec = time.perf_counter() - t_gen0

    del pipe
    return {
        "ok": bool(out_text),
        "skipped": False,
        "device": dev,
        "device_resolution": dev_res.to_dict(),
        "load_sec": round(load_sec, 3),
        "smoke_gen_sec": round(gen_sec, 3),
        "smoke_output_preview": out_text[:120],
    }


def check_venv_health() -> dict[str, Any]:
    """Verify poc/.venv retains `torch+xpu` (if installed) and `openvino` + `nncf`."""
    info: dict[str, Any] = {"python": sys.executable, "packages": {}}
    for mod_name in ("torch", "openvino", "openvino_genai", "openvino_tokenizers", "nncf"):
        try:
            mod = __import__(mod_name)
            info["packages"][mod_name] = getattr(mod, "__version__", "installed")
        except Exception as exc:
            info["packages"][mod_name] = f"MISSING:{type(exc).__name__}"
    torch_ver = str(info["packages"].get("torch", ""))
    info["torch_has_xpu"] = "+xpu" in torch_ver
    info["openvino_ready"] = not str(info["packages"].get("openvino", "")).startswith("MISSING")
    return info


def run_build(
    *,
    profile_name: str,
    mode: str = "prebuilt",
    models_dir: Path = DEFAULT_MODELS_DIR,
    output_dir: Path | None = None,
    hf_repo_id: str | None = None,
    revision: str | None = None,
    fp16_ir_dir: Path | None = None,
    hf_source: str | None = None,
    quant_mode: str = "int4_sym",
    group_size: int = 128,
    ratio: float = 1.0,
    force: bool = False,
    verify_gpu: bool = True,
    requested_device: str = "auto",
    write_manifest_snippet: Path | None = None,
    quiet: bool = False,
) -> BuildVerificationReport:
    """Execute Tier-M IR acquisition/build, validation, and optional GPU smoke check."""
    t0 = time.perf_counter()
    target = resolve_safe_output_dir(profile_name, models_dir=models_dir, output_dir=output_dir)
    notes: list[str] = []

    if mode == "prebuilt":
        stage_meta = fetch_prebuilt_tier_m_ir(
            target,
            hf_repo_id=hf_repo_id,
            revision=revision,
            force=force,
            quiet=quiet,
        )
        effective_repo = stage_meta["source_repo"]
        notes.append(
            f"prebuilt:{effective_repo} (copied={len(stage_meta['copied_files'])}, "
            f"kept={len(stage_meta['skipped_existing_files'])})"
        )
    elif mode == "local-nncf":
        stage_meta = build_local_nncf_tier_m_ir(
            target,
            fp16_ir_dir=fp16_ir_dir,
            hf_source=hf_source,
            quant_mode=quant_mode,
            group_size=group_size,
            ratio=ratio,
            quiet=quiet,
        )
        effective_repo = hf_repo_id or target.base_hf_repo
        notes.append(f"local-nncf:{stage_meta['source_origin']}")
    else:
        raise ValueError(f"Unsupported build mode: {mode!r} (expected 'prebuilt' or 'local-nncf')")

    ok, missing, cfg_summary, file_entries, total_bytes = validate_tier_m_model_dir(
        target.output_dir, target.spec, compute_hashes=True
    )
    detected_fam = detect_core_family_from_model_dir(target.output_dir)
    detected_prof = detect_core_profile_from_model_dir(target.output_dir)
    if detected_prof != target.profile_name:
        ok = False
        missing.append(f"detected_profile={detected_prof}!=expected({target.profile_name})")

    gpu_smoke: dict[str, Any] | None = None
    if ok and verify_gpu:
        gpu_smoke = run_gpu_smoke_verify(
            target.output_dir, target.spec, requested_device=requested_device, quiet=quiet
        )
        if not gpu_smoke.get("ok") and not gpu_smoke.get("skipped"):
            ok = False

    snippet = build_manifest_snippet(
        target,
        hf_repo_id=effective_repo,
        file_entries=file_entries,
        total_bytes=total_bytes,
        status="ready" if ok else "incomplete",
    )

    build_manifest_path = target.output_dir / "tier_m_build_manifest.json"
    build_manifest_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "profile_name": target.profile_name,
                "mode": mode,
                "source_meta": stage_meta,
                "detected_core_family": detected_fam,
                "detected_core_profile": detected_prof,
                "config_summary": cfg_summary,
                "total_bytes": total_bytes,
                "gpu_smoke": gpu_smoke,
                "manifest_snippet": snippet,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    if write_manifest_snippet is not None:
        write_manifest_snippet.parent.mkdir(parents=True, exist_ok=True)
        write_manifest_snippet.write_text(
            json.dumps(snippet, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return BuildVerificationReport(
        ok=ok,
        profile_name=target.profile_name,
        mode=mode,
        output_dir=str(target.output_dir),
        detected_core_family=detected_fam,
        detected_core_profile=detected_prof,
        config_summary=cfg_summary,
        missing_files=missing,
        file_entries=file_entries,
        total_bytes=total_bytes,
        gpu_smoke=gpu_smoke,
        manifest_snippet=snippet,
        elapsed_sec=round(time.perf_counter() - t0, 3),
        notes=notes,
    )


def run_self_check() -> int:
    """Fast deterministic offline self-check (no downloads, no real GPU required)."""
    with tempfile.TemporaryDirectory(prefix="tier_m_builder_sc_") as td:
        root = Path(td)
        models_dir = root / "ov_models"
        fake_cache = root / "hf_cache"
        fake_cache.mkdir(parents=True, exist_ok=True)

        # 1. Path traversal rejection
        for bad in ("../evil.bin", "sub/file.xml", "a\\b.json", "..", ""):
            try:
                validate_safe_filename(bad)
                raise AssertionError(f"Expected ValueError for unsafe filename {bad!r}")
            except ValueError:
                pass

        # 2. Tier-S profile must be rejected by Tier-M builder
        try:
            resolve_safe_output_dir("balanced", models_dir=models_dir)
            raise AssertionError("Expected ValueError for Tier-S profile 'balanced'")
        except ValueError:
            pass

        # 3. Valid Tier-M target resolution & stub prebuilt staging via shutil.copyfile
        t4 = resolve_safe_output_dir("tier-m-4b", models_dir=models_dir)
        assert t4.output_dir.name == "qwen3-4b-int4-ov"
        assert t4.prebuilt_hf_repo == "OpenVINO/Qwen3-4B-int4-ov"

        t8 = resolve_safe_output_dir("tier-m-8b", models_dir=models_dir)
        assert t8.output_dir.name == "qwen3-8b-int4-ov"
        assert t8.prebuilt_hf_repo == "OpenVINO/Qwen3-8B-int4-ov"

        stub_cfg = {
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "num_hidden_layers": 36,
            "hidden_size": 2560,
            "vocab_size": 151936,
            "max_position_embeddings": 40960,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
        }
        for fname in REQUIRED_OV_FILES:
            p = fake_cache / fname
            if fname == "config.json":
                p.write_text(json.dumps(stub_cfg), encoding="utf-8")
            else:
                p.write_text(f"stub:{fname}", encoding="utf-8")

        def _fake_dl(*, repo_id: str, filename: str, revision: str | None = None) -> str:
            return str(fake_cache / filename)

        stage_meta = fetch_prebuilt_tier_m_ir(t4, downloader=_fake_dl, quiet=True)
        assert len(stage_meta["copied_files"]) == len(REQUIRED_OV_FILES)

        ok, missing, cfg_sum, entries, total_b = validate_tier_m_model_dir(
            t4.output_dir, t4.spec, compute_hashes=True
        )
        assert ok and not missing, f"Validation failed: {missing}"
        assert cfg_sum["num_hidden_layers"] == 36 and cfg_sum["hidden_size"] == 2560
        assert detect_core_family_from_model_dir(t4.output_dir) == "qwen3-4b"
        assert detect_core_profile_from_model_dir(t4.output_dir) == "tier-m-4b"
        assert len(entries) == len(REQUIRED_OV_FILES) and total_b > 0
        assert all(len(e["sha256"]) == 64 for e in entries)

        # 4. Dimension mismatch detection (e.g. 28L disguised in tier-m-4b folder)
        bad_cfg = dict(stub_cfg, num_hidden_layers=28, hidden_size=2048)
        (t4.output_dir / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
        ok_bad, missing_bad, _, _, _ = validate_tier_m_model_dir(
            t4.output_dir, t4.spec, compute_hashes=False
        )
        assert not ok_bad and any("num_hidden_layers" in m for m in missing_bad)

        # 5. Manifest snippet structure
        snippet = build_manifest_snippet(
            t4, hf_repo_id=t4.prebuilt_hf_repo, file_entries=entries, total_bytes=total_b
        )
        assert snippet["tier-m-4b"]["tier"] == "M"
        assert snippet["tier-m-4b"]["opt_in"] is True
        assert snippet["tier-m-4b"]["hf_repo_id"] == "OpenVINO/Qwen3-4B-int4-ov"

    print(
        json.dumps(
            {
                "self_check": "PASS",
                "profiles": list(TIER_M_PROFILES),
                "prebuilt_repos": OFFICIAL_PREBUILT_REPOS,
                "venv_health": check_venv_health(),
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build or fetch Tier-M (4B/8B GPU) OpenVINO INT4 IR safely without modifying poc/.venv."
    )
    p.add_argument(
        "--profile",
        choices=list(TIER_M_PROFILES),
        default="tier-m-4b",
        help="Target Tier-M profile (default: tier-m-4b).",
    )
    p.add_argument(
        "--mode",
        choices=("prebuilt", "local-nncf"),
        default="prebuilt",
        help="prebuilt: fetch official OpenVINO INT4 IR; local-nncf: compress FP16 IR via NNCF.",
    )
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--hf-repo-id", type=str, default=None, help="Override HF repo for prebuilt mode.")
    p.add_argument("--revision", type=str, default=None, help="Optional HF revision/commit.")
    p.add_argument("--fp16-ir-dir", type=Path, default=None, help="Existing FP16 OpenVINO IR dir for local-nncf.")
    p.add_argument("--hf-source", type=str, default=None, help="HF model ID or local path for isolated uvx export.")
    p.add_argument("--quant-mode", choices=("int4_sym", "int4_asym"), default="int4_sym")
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--ratio", type=float, default=1.0)
    p.add_argument("--force", action="store_true", help="Re-copy/overwrite existing files.")
    p.add_argument("--verify-gpu", action="store_true", default=True)
    p.add_argument("--skip-verify-gpu", action="store_true", help="Skip OpenVINO GenAI GPU smoke verification.")
    p.add_argument("--device", type=str, default="auto", help="GPU device hint for smoke verification.")
    p.add_argument("--write-manifest-snippet", type=Path, default=None)
    p.add_argument("--json", action="store_true", help="Emit full JSON report to stdout.")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--self-check", action="store_true", help="Run fast offline self-check.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_check:
        return run_self_check()

    report = run_build(
        profile_name=args.profile,
        mode=args.mode,
        models_dir=args.models_dir,
        output_dir=args.output_dir,
        hf_repo_id=args.hf_repo_id,
        revision=args.revision,
        fp16_ir_dir=args.fp16_ir_dir,
        hf_source=args.hf_source,
        quant_mode=args.quant_mode,
        group_size=args.group_size,
        ratio=args.ratio,
        force=args.force,
        verify_gpu=bool(args.verify_gpu and not args.skip_verify_gpu),
        requested_device=args.device,
        write_manifest_snippet=args.write_manifest_snippet,
        quiet=args.quiet,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        status_txt = "OK" if report.ok else "FAILED"
        print(
            f"[Tier-M Builder] {status_txt} profile={report.profile_name} mode={report.mode} "
            f"family={report.detected_core_family} size={report.total_bytes / (1024**2):.1f}MB "
            f"elapsed={report.elapsed_sec:.2f}s out={report.output_dir}"
        )
        if report.gpu_smoke:
            print(f"[GPU Smoke] {json.dumps(report.gpu_smoke, ensure_ascii=False)}")
        if report.missing_files:
            print(f"[Missing/Errors] {report.missing_files}", file=sys.stderr)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
