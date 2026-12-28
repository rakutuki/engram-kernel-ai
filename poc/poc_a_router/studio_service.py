"""Stage-16D Part 1 (Track 16-6): GUI Mod Studio Validation, Serialized Async Forge Runner & Colab Bundle Exporter.

Backs loopback-only `/v1/studio/*` endpoints in `ek_daemon.py`:
- `GET  /v1/studio/recipes`             : Starter recipe templates from `poc/studio_recipes/*.json`
- `POST /v1/studio/validate`            : <20ms draft recipe + `_FACT_TOKEN_RE` missing-token guard
- `POST /v1/studio/jobs`                : Serialized (max 1 active -> HTTP 409 if busy) async forge job
                                          (`cpu-fast` or `b70-ssh`) with inline `knowledge_markdown`,
                                          4-gate post-forge verification & optional shelf install/rescan
- `GET  /v1/studio/jobs` & `/<job_id>`  : Poll live phase progress & strictly PII-redacted logs
- `POST /v1/studio/export_colab_bundle` : Build zero-PII Colab Forge Bundle `.zip` (Base64 + cached file)
"""

from __future__ import annotations

import base64
import io
import json
import re
import shutil
import threading
import time
import uuid
import zipfile
from collections import deque
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from safetensors.numpy import load_file as np_load_safetensors

from poc_a_router.setup_doctor import scrub_pii_obj, scrub_pii_text
from poc_b_socket.run_stage3_sidecar_and_cvec import find_qwenese_chars
from scripts.b70_xpu_offload import redact_b70_text

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
DEFAULT_MOD_STUDIO_CACHE = POC_ROOT / ".cache" / "mod_studio"
DEFAULT_MODS_SHELF_DIR = REPO_ROOT / "runtime" / "mods_shelf"
DEFAULT_RECIPES_DIR = POC_ROOT / "studio_recipes"
DEFAULT_COLAB_NOTEBOOK = REPO_ROOT / "notebooks" / "Stage15_Aimod_Mod_Studio_Colab.ipynb"

_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\/\s\"']+", re.IGNORECASE)
_BENCH_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "aetherflux",
    "err_afx",
    "zephyrmesh",
    "veloxswarm",
    "orbitalcore",
    "aetherbus",
    "quantum_lock_v9",
    "ek-bench",
)

_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MOD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,79}$")


class StudioJobBusyError(RuntimeError):
    """Raised when a second forge job is requested while another job is still running (HTTP 409)."""


def _safe_slug(raw: str, fallback: str = "custom_mod") -> str:
    tail = str(raw or "").strip().split(".")[-1]
    cleaned = _SAFE_SLUG_RE.sub("_", tail).strip("._-")
    return cleaned[:48] or fallback


def _redact_studio_line(text: str, *, repo_root: Path = REPO_ROOT) -> str:
    return scrub_pii_text(redact_b70_text(str(text)), repo_root=repo_root)


def list_studio_recipes(*, recipes_dir: Path = DEFAULT_RECIPES_DIR, repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Load starter Mod Studio recipes from `poc/studio_recipes/*.json` (zero PII)."""
    items: list[dict[str, Any]] = []
    if recipes_dir.is_dir():
        for rp in sorted(recipes_dir.glob("*.json")):
            try:
                raw = rp.read_text(encoding="utf-8")
                if _PRIVATE_IP_RE.search(raw) or _WIN_USER_PATH_RE.search(raw):
                    continue
                data = json.loads(raw)
                items.append(
                    {
                        "filename": rp.name,
                        "mod_id": str(data.get("mod_id", "")),
                        "display_name": str(data.get("display_name", rp.stem)),
                        "description": str(data.get("description", "")),
                        "slot_role": str(data.get("slot_role", "base_lang")),
                        "default_alpha": float(data.get("default_alpha", 0.85)),
                        "cvec_weight": float(data.get("cvec_weight", 0.06)),
                        "override_mode": str(data.get("override_mode", "blend")),
                        "seed_count": len(data.get("seed_examples") or []),
                        "recipe": data,
                    }
                )
            except Exception:
                continue
    return scrub_pii_obj({"status": "ok", "count": len(items), "recipes": items}, repo_root=repo_root)


def validate_draft_recipe(
    draft: Mapping[str, Any],
    *,
    knowledge_markdown: str | None = None,
) -> dict[str, Any]:
    """Validate a Mod Studio draft recipe in <20 ms with per-seed `_FACT_TOKEN_RE` missing-token reporting."""
    t0 = time.perf_counter()
    if not isinstance(draft, Mapping):
        raise ValueError("Recipe draft must be a JSON object")

    errors: list[str] = []
    warnings: list[str] = []

    mod_id = str(draft.get("mod_id") or "").strip()
    display_name = str(draft.get("display_name") or "").strip()
    description = str(draft.get("description") or "").strip()
    slot_role = str(draft.get("slot_role") or "").strip().lower()

    if not mod_id:
        errors.append("Missing required field 'mod_id'")
    elif not _MOD_ID_RE.match(mod_id):
        errors.append("Invalid 'mod_id' format (use 2-80 chars of letters, digits, '.', '_', '-')")
    if not display_name:
        errors.append("Missing required field 'display_name'")
    if slot_role not in ("base_lang", "domain", "none"):
        errors.append(f"Invalid slot_role {slot_role!r}; expected 'base_lang', 'domain', or 'none'")

    try:
        default_alpha = float(draft.get("default_alpha", 0.85))
    except (TypeError, ValueError):
        default_alpha = 0.85
        errors.append("Invalid 'default_alpha' (must be numeric)")
    if not (0.0 <= default_alpha <= 1.25):
        errors.append(f"default_alpha {default_alpha} out of allowed range [0.00, 1.25]")

    try:
        cvec_weight = float(draft.get("cvec_weight", 0.06))
    except (TypeError, ValueError):
        cvec_weight = 0.06
        errors.append("Invalid 'cvec_weight' (must be numeric)")
    if not (0.0 <= cvec_weight <= 0.15):
        errors.append(f"cvec_weight {cvec_weight} out of allowed range [0.00, 0.15]")

    override_mode = str(draft.get("override_mode", "blend")).strip().lower()
    if override_mode not in ("blend", "replace"):
        errors.append(f"Invalid override_mode {override_mode!r}; expected 'blend' or 'replace'")

    # Non-blocking 2-slot alpha stacking guidance
    if slot_role == "domain" and default_alpha > 0.60:
        warnings.append(
            f"slot_role='domain' with default_alpha={default_alpha:.2f} exceeds 0.60; "
            "2-Slot 重ね掛け時の残差過増幅防止のため 0.45〜0.55 を推奨します (Σα <= 1.05)。"
        )
    elif slot_role == "base_lang" and default_alpha > 0.90:
        warnings.append(
            f"slot_role='base_lang' with default_alpha={default_alpha:.2f} leaves narrow 2-Slot headroom; "
            "0.50〜0.85 を推奨します。"
        )

    # Global metadata + optional inline knowledge_markdown zero-leak / zero-CN scan
    meta_blobs = [
        mod_id,
        display_name,
        description,
        json.dumps(draft.get("activation") or {}, ensure_ascii=False),
        json.dumps(draft.get("voice_guidelines") or {}, ensure_ascii=False),
        str(knowledge_markdown or ""),
    ]
    meta_joined = "\n".join(meta_blobs)
    if _PRIVATE_IP_RE.search(meta_joined):
        errors.append("Private LAN IPv4 address detected in recipe metadata or knowledge_markdown")
    if _WIN_USER_PATH_RE.search(meta_joined):
        errors.append("Windows user path (C:\\Users\\...) detected in recipe metadata or knowledge_markdown")
    if _EMAIL_RE.search(meta_joined):
        errors.append("Email address detected in recipe metadata or knowledge_markdown")
    cn_meta = find_qwenese_chars(meta_joined)
    if cn_meta:
        errors.append(f"Simplified-CN characters detected in recipe metadata: {''.join(cn_meta[:5])}")
    low_meta = meta_joined.lower()
    hit_bench = [b for b in _BENCH_FORBIDDEN_SUBSTRINGS if b in low_meta]
    if hit_bench:
        errors.append(f"Benchmark token leak detected in recipe metadata: {', '.join(hit_bench)}")

    # Per-seed quality + `_FACT_TOKEN_RE` verification
    seeds_raw = draft.get("seed_examples")
    if seeds_raw is None:
        seeds: list[Any] = []
        if slot_role != "none":
            errors.append("Missing required field 'seed_examples'")
    elif not isinstance(seeds_raw, list):
        seeds = []
        errors.append("'seed_examples' must be a JSON array")
    else:
        seeds = list(seeds_raw)

    if slot_role != "none" and len(seeds) < 4:
        errors.append(f"At least 4 seed_examples are required when slot_role={slot_role!r} (got {len(seeds)})")

    seed_results: list[dict[str, Any]] = []
    any_seed_failed = False
    for idx, item in enumerate(seeds):
        if not isinstance(item, Mapping):
            any_seed_failed = True
            seed_results.append(
                {
                    "index": idx,
                    "ok": False,
                    "reason": "invalid_seed_object",
                    "required_fact_tokens": [],
                    "missing_fact_tokens": [],
                }
            )
            continue

        from scripts.mod_studio import _extract_critical_fact_tokens, _item_passes_quality_and_zero_leak

        facts = [str(x).strip() for x in (item.get("verified_facts") or []) if str(x).strip()]
        req_tokens = _extract_critical_fact_tokens([f.replace(",", "") for f in facts])
        target_norm = str(item.get("assistant_target", "")).replace(",", "")
        missing_tokens = [
            tok
            for tok in req_tokens
            if (tok not in target_norm) and not (tok.endswith(".0") and tok[:-2] in target_norm)
        ]

        ok, reason = _item_passes_quality_and_zero_leak(item, recipe_mod_id=mod_id)
        if not ok:
            any_seed_failed = True
        seed_results.append(
            {
                "index": idx,
                "ok": bool(ok),
                "reason": str(reason),
                "required_fact_tokens": req_tokens,
                "missing_fact_tokens": missing_tokens,
            }
        )

    if any_seed_failed:
        failed_cnt = sum(1 for r in seed_results if not r["ok"])
        errors.append(f"{failed_cnt} seed example(s) failed quality or fact-token validation")

    valid = (len(errors) == 0) and (not any_seed_failed)
    return {
        "status": "ok",
        "valid": valid,
        "errors": errors,
        "warnings": warnings,
        "seed_results": seed_results,
        "seed_count": len(seed_results),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def verify_forged_cartridge_4gate(mod_dir: Path) -> dict[str, Any]:
    """Run 4-gate post-forge verification on a freshly forged `.aimod` directory.

    Gates:
      1. Pure-data strict whitelist & Layer-0 `AimodLoader.verify_pure_data_safety`
      2. Zero SQLite `-wal` / `-shm` sidecar files
      3. All dual-core `.safetensors` tensors are 100% finite (`np.isfinite`)
      4. Zero private LAN IP or Windows user path leaks in `manifest.json` & JSON files
    """
    # Gate 1: Pure-data safety
    from scripts.mod_studio import verify_studio_pure_data_strict

    sec = verify_studio_pure_data_strict(mod_dir)

    # Gate 2: Zero -wal / -shm sidecars
    wal_shm = [
        str(p.relative_to(mod_dir)).replace("\\", "/")
        for p in mod_dir.rglob("*")
        if p.is_file() and p.name.lower().endswith(("-wal", "-shm"))
    ]
    if wal_shm:
        raise ValueError(f"SQLite WAL/SHM sidecar files remain in forged cartridge: {wal_shm}")

    # Gate 3: Finite tensor verification across all `.safetensors`
    st_files = sorted(mod_dir.rglob("*.safetensors"))
    checked_tensors = 0
    for st_p in st_files:
        tensors = np_load_safetensors(str(st_p))
        for tname, arr in tensors.items():
            if np.issubdtype(arr.dtype, np.floating):
                if not bool(np.isfinite(arr).all()):
                    raise ValueError(f"Non-finite tensor detected in {st_p.name}:{tname}")
            checked_tensors += 1

    # Gate 4: Zero private LAN IP / OS user path leak in manifest.json & JSON files
    for jp in sorted(mod_dir.rglob("*.json")):
        txt = jp.read_text(encoding="utf-8")
        if _PRIVATE_IP_RE.search(txt) or _WIN_USER_PATH_RE.search(txt):
            raise ValueError(f"Private IP or OS user path leaked into {jp.relative_to(mod_dir)}")

    return {
        "gate1_pure_data_ok": bool(sec["pure_data_ok"]),
        "gate2_zero_wal_shm_ok": True,
        "gate3_finite_tensors_ok": True,
        "gate3_safetensors_files": len(st_files),
        "gate3_tensors_checked": checked_tensors,
        "gate4_zero_leak_json_ok": True,
        "file_count": int(sec["file_count"]),
    }


def _clean_recipe_for_serialization(draft: Mapping[str, Any]) -> dict[str, Any]:
    """Produce a clean, host-path-free recipe dictionary ready for JSON serialization."""
    out: dict[str, Any] = {
        "schema_version": str(draft.get("schema_version") or "1.0"),
        "mod_id": str(draft["mod_id"]).strip(),
        "version": str(draft.get("version") or "1.0.0"),
        "display_name": str(draft["display_name"]).strip(),
        "description": str(draft.get("description") or "").strip(),
        "slot_role": str(draft["slot_role"]).strip().lower(),
        "default_alpha": float(draft.get("default_alpha", 0.85)),
        "cvec_weight": float(draft.get("cvec_weight", 0.06)),
        "override_mode": str(draft.get("override_mode", "blend")).strip().lower(),
        "activation": dict(draft.get("activation") or {"keywords": [], "min_cosine_sim": 0.25}),
        "knowledge_docs": list(draft.get("knowledge_docs") or []),
        "voice_guidelines": dict(draft.get("voice_guidelines") or {}),
        "seed_examples": list(draft.get("seed_examples") or []),
    }
    return out


def export_colab_forge_bundle(
    draft: Mapping[str, Any],
    *,
    knowledge_markdown: str | None = None,
    repo_root: Path = REPO_ROOT,
    bundles_dir: Path | None = None,
) -> dict[str, Any]:
    """Package a validated recipe (+ optional inline knowledge + Colab notebook) into a zero-PII `.zip`."""
    val = validate_draft_recipe(draft, knowledge_markdown=knowledge_markdown)
    if not val["valid"]:
        raise ValueError(f"Draft recipe failed validation: {'; '.join(val['errors'])}")

    recipe = _clean_recipe_for_serialization(draft)
    slug = _safe_slug(recipe["mod_id"], fallback="custom_mod")
    nb_path = (repo_root / "notebooks" / "Stage15_Aimod_Mod_Studio_Colab.ipynb").resolve()
    if not nb_path.is_file():
        raise FileNotFoundError("Stage15_Aimod_Mod_Studio_Colab.ipynb not found in repository")

    k_md = str(knowledge_markdown or "").strip()
    if k_md:
        k_docs = list(recipe.get("knowledge_docs") or [])
        if "assets/knowledge.md" not in k_docs:
            k_docs.append("assets/knowledge.md")
        recipe["knowledge_docs"] = k_docs
    else:
        # Remove host-relative knowledge_docs that cannot be bundled without source files
        recipe["knowledge_docs"] = []

    recipe_txt = json.dumps(recipe, indent=2, ensure_ascii=False) + "\n"
    if _PRIVATE_IP_RE.search(recipe_txt) or _WIN_USER_PATH_RE.search(recipe_txt):
        raise ValueError("Private IP or OS user path detected in exported recipe.json")

    readme_txt = (
        f"# Engram Kernel AI — Colab Forge Bundle ({recipe['display_name']})\n\n"
        f"- mod_id: {recipe['mod_id']}\n"
        f"- slot_role: {recipe['slot_role']}\n"
        f"- default_alpha: {recipe['default_alpha']}\n"
        f"- cvec_weight: {recipe['cvec_weight']}\n\n"
        "## Steps\n"
        "1. Open `Stage15_Aimod_Mod_Studio_Colab.ipynb` in Google Colab (T4 / L4 / A100 GPU).\n"
        "2. Upload this ZIP (or `recipe.json` and `assets/` if present) to the Colab workspace.\n"
        "3. Run all cells to forge dual-core (`qwen3-1.7b-52k` 28L + `ek-1.16b-52k` 24L) Top-4 r=16 LoRA + 4 KiB CVec.\n"
        "4. Download the produced `<slug>.aimod.zip` and drop it onto Engram Cockpit -> Pure-Data Safe Installer.\n"
    )
    if _PRIVATE_IP_RE.search(readme_txt) or _WIN_USER_PATH_RE.search(readme_txt):
        raise ValueError("Private IP or OS user path detected in README_COLAB_FORGE.txt")

    buf = io.BytesIO()
    bundled_files: list[str] = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("recipe.json", recipe_txt.encode("utf-8"))
        bundled_files.append("recipe.json")
        if k_md:
            zf.writestr("assets/knowledge.md", (k_md + "\n").encode("utf-8"))
            bundled_files.append("assets/knowledge.md")
        zf.write(nb_path, arcname="Stage15_Aimod_Mod_Studio_Colab.ipynb")
        bundled_files.append("Stage15_Aimod_Mod_Studio_Colab.ipynb")
        zf.writestr("README_COLAB_FORGE.txt", readme_txt.encode("utf-8"))
        bundled_files.append("README_COLAB_FORGE.txt")

    zip_bytes = buf.getvalue()
    filename = f"{slug}_colab_bundle.zip"
    out_dir = Path(bundles_dir).resolve() if bundles_dir is not None else (DEFAULT_MOD_STUDIO_CACHE / "colab_bundles").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_path = out_dir / filename
    saved_path.write_bytes(zip_bytes)

    return scrub_pii_obj(
        {
            "status": "ok",
            "filename": filename,
            "size_bytes": len(zip_bytes),
            "files": bundled_files,
            "saved_path": str(saved_path),
            "zip_base64": base64.b64encode(zip_bytes).decode("ascii"),
        },
        repo_root=repo_root,
    )


class StudioJobManager:
    """Serialized (max 1 active) background forge job runner for Cockpit Mod Studio."""

    def __init__(
        self,
        *,
        repo_root: Path = REPO_ROOT,
        jobs_root: Path | None = None,
        on_shelf_installed: Callable[[Path], None] | None = None,
        max_history: int = 30,
    ) -> None:
        self._repo_root = Path(repo_root).resolve()
        self._jobs_root = (
            Path(jobs_root).resolve()
            if jobs_root is not None
            else (DEFAULT_MOD_STUDIO_CACHE / "gui_jobs").resolve()
        )
        self._on_shelf_installed = on_shelf_installed
        self._lock = threading.RLock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._order: deque[str] = deque(maxlen=max(4, int(max_history)))
        self._active_job_id: str | None = None

    def _append_log(self, job_id: str, msg: str) -> None:
        clean = _redact_studio_line(msg, repo_root=self._repo_root)
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job["logs"].append(f"[{ts}] {clean}")
                if len(job["logs"]) > 120:
                    job["logs"] = job["logs"][-120:]

    def _update_job(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.update(fields)
                job["updated_at"] = round(time.time(), 3)

    def list_jobs(self) -> dict[str, Any]:
        with self._lock:
            jobs = [self._snapshot_locked(jid) for jid in reversed(self._order) if jid in self._jobs]
            return scrub_pii_obj(
                {
                    "status": "ok",
                    "active_job_id": self._active_job_id,
                    "count": len(jobs),
                    "jobs": jobs,
                },
                repo_root=self._repo_root,
            )

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Unknown studio job_id {job_id!r}")
            return scrub_pii_obj(
                {"status": "ok", "job": self._snapshot_locked(job_id)},
                repo_root=self._repo_root,
            )

    def _snapshot_locked(self, job_id: str) -> dict[str, Any]:
        j = self._jobs[job_id]
        return {
            "job_id": j["job_id"],
            "status": j["status"],
            "phase": j["phase"],
            "progress_pct": j["progress_pct"],
            "mod_id": j["mod_id"],
            "display_name": j["display_name"],
            "backend": j["backend"],
            "expand_count": j["expand_count"],
            "train_steps": j["train_steps"],
            "install_shelf": j["install_shelf"],
            "created_at": j["created_at"],
            "updated_at": j["updated_at"],
            "elapsed_s": round(time.perf_counter() - j["_t0"], 2)
            if j["status"] in ("queued", "running")
            else j.get("elapsed_s", 0.0),
            "logs": list(j["logs"]),
            "verification": j.get("verification"),
            "result": j.get("result"),
            "error": j.get("error"),
        }

    def start_job(
        self,
        *,
        recipe: Mapping[str, Any],
        backend: str = "cpu-fast",
        expand_count: int = 12,
        train_steps: int = 320,
        install_shelf: bool = False,
        target_shelf_dir: str | Path | None = None,
        knowledge_markdown: str | None = None,
    ) -> dict[str, Any]:
        """Validate draft recipe and launch a serialized background forge job (409 if busy)."""
        norm_backend = str(backend or "cpu-fast").strip().lower()
        if norm_backend not in ("cpu-fast", "b70-ssh"):
            raise ValueError(f"Unsupported studio backend {backend!r}; expected 'cpu-fast' or 'b70-ssh'")
        exp_cnt = max(0, min(240, int(expand_count)))
        steps = max(16, min(2000, int(train_steps)))

        val = validate_draft_recipe(recipe, knowledge_markdown=knowledge_markdown)
        if not val["valid"]:
            raise ValueError(f"Recipe validation failed: {'; '.join(val['errors'])}")

        clean_rec = _clean_recipe_for_serialization(recipe)
        slug = _safe_slug(clean_rec["mod_id"], fallback="gui_mod")
        shelf_target = (
            Path(target_shelf_dir).resolve()
            if target_shelf_dir is not None and str(target_shelf_dir).strip()
            else DEFAULT_MODS_SHELF_DIR.resolve()
        )

        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active["status"] in ("queued", "running"):
                    raise StudioJobBusyError(
                        f"Studio forge job '{self._active_job_id}' is already running (status={active['status']})"
                    )

            job_id = f"job_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            job_dir = (self._jobs_root / job_id).resolve()
            job_dir.mkdir(parents=True, exist_ok=True)

            k_md = str(knowledge_markdown or "").strip()
            if k_md:
                assets_dir = job_dir / "assets"
                assets_dir.mkdir(parents=True, exist_ok=True)
                (assets_dir / "knowledge.md").write_text(k_md + "\n", encoding="utf-8")
                k_docs = list(clean_rec.get("knowledge_docs") or [])
                if "assets/knowledge.md" not in k_docs:
                    k_docs.append("assets/knowledge.md")
                clean_rec["knowledge_docs"] = k_docs
            else:
                # Copy any existing relative knowledge_docs from default recipes dir if present
                resolved_docs: list[str] = []
                for rel in clean_rec.get("knowledge_docs") or []:
                    cand = (DEFAULT_RECIPES_DIR / str(rel)).resolve()
                    if cand.is_file():
                        assets_dir = job_dir / "assets"
                        assets_dir.mkdir(parents=True, exist_ok=True)
                        dst = assets_dir / cand.name
                        shutil.copyfile(cand, dst)
                        resolved_docs.append(f"assets/{cand.name}")
                clean_rec["knowledge_docs"] = resolved_docs

            recipe_path = job_dir / "recipe.json"
            recipe_path.write_text(
                json.dumps(clean_rec, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            out_mod_dir = job_dir / "out" / f"{slug}.aimod"

            now = round(time.time(), 3)
            rec_state: dict[str, Any] = {
                "job_id": job_id,
                "status": "queued",
                "phase": "queued",
                "progress_pct": 5,
                "mod_id": clean_rec["mod_id"],
                "display_name": clean_rec["display_name"],
                "backend": norm_backend,
                "expand_count": exp_cnt,
                "train_steps": steps,
                "install_shelf": bool(install_shelf),
                "created_at": now,
                "updated_at": now,
                "elapsed_s": 0.0,
                "_t0": time.perf_counter(),
                "logs": [],
                "verification": None,
                "result": None,
                "error": None,
            }
            self._jobs[job_id] = rec_state
            self._order.append(job_id)
            # Evict old jobs beyond deque retention
            keep = set(self._order)
            for old_id in list(self._jobs.keys()):
                if old_id not in keep and old_id != self._active_job_id:
                    self._jobs.pop(old_id, None)
            self._active_job_id = job_id

        t = threading.Thread(
            target=self._run_job_thread,
            args=(job_id, recipe_path, out_mod_dir, norm_backend, exp_cnt, steps, bool(install_shelf), shelf_target),
            daemon=True,
            name=f"ek-studio-{job_id}",
        )
        t.start()
        return self.get_job(job_id)

    def _run_job_thread(
        self,
        job_id: str,
        recipe_path: Path,
        out_mod_dir: Path,
        backend: str,
        expand_count: int,
        train_steps: int,
        install_shelf: bool,
        shelf_target: Path,
    ) -> None:
        try:
            self._update_job(job_id, status="running", phase="forging", progress_pct=25)
            self._append_log(
                job_id,
                f"Starting Mod Studio forge (backend={backend}, expand_count={expand_count}, train_steps={train_steps})",
            )

            from scripts.mod_studio import build_studio_cartridges

            build_res = build_studio_cartridges(
                [(recipe_path, out_mod_dir)],
                backend=backend,
                expand_count=expand_count,
                install_shelf=False,
                force=True,
                train_steps=train_steps,
            )
            self._update_job(job_id, phase="verifying_4gate", progress_pct=80)
            self._append_log(job_id, "Running 4-gate post-forge verification (pure-data, zero WAL/SHM, finite tensors, zero leak)...")

            ver = verify_forged_cartridge_4gate(out_mod_dir)
            self._append_log(
                job_id,
                f"4-gate verification PASSED (files={ver['file_count']}, tensors_checked={ver['gate3_tensors_checked']})",
            )

            installed_path: Path | None = None
            if install_shelf:
                self._update_job(job_id, phase="installing_shelf", progress_pct=92)
                shelf_target.mkdir(parents=True, exist_ok=True)
                dst_shelf = (shelf_target / out_mod_dir.name).resolve()
                if dst_shelf.exists():
                    shutil.rmtree(dst_shelf)
                shutil.copytree(out_mod_dir, dst_shelf)
                verify_forged_cartridge_4gate(dst_shelf)
                installed_path = dst_shelf
                self._append_log(job_id, f"Installed verified cartridge to shelf: {dst_shelf}")
                if self._on_shelf_installed is not None:
                    try:
                        self._on_shelf_installed(dst_shelf)
                        self._append_log(job_id, "Triggered ModShelf live rescan.")
                    except Exception as cb_exc:
                        self._append_log(job_id, f"ModShelf rescan warning: {cb_exc}")

            cart_info = (build_res.get("cartridges") or [{}])[0]
            with self._lock:
                elapsed_s = round(time.perf_counter() - self._jobs[job_id]["_t0"], 2)
            result_payload = scrub_pii_obj(
                {
                    "mod_id": cart_info.get("mod_id"),
                    "display_name": cart_info.get("display_name"),
                    "slot_role": cart_info.get("slot_role"),
                    "supported_core_families": cart_info.get("supported_core_families") or [],
                    "has_knowledge": bool(cart_info.get("has_knowledge")),
                    "has_lora": bool(cart_info.get("has_lora")),
                    "has_cvec": bool(cart_info.get("has_cvec")),
                    "file_count": int(cart_info.get("file_count", 0)),
                    "total_mb": float(cart_info.get("total_mb", 0.0)),
                    "out_dir": str(out_mod_dir),
                    "installed_shelf_path": str(installed_path) if installed_path is not None else None,
                    "pure_data_verified": bool(cart_info.get("pure_data_verified", False)),
                },
                repo_root=self._repo_root,
            )
            self._update_job(
                job_id,
                status="completed",
                phase="completed",
                progress_pct=100,
                elapsed_s=elapsed_s,
                verification=ver,
                result=result_payload,
            )
            self._append_log(job_id, f"Forge job completed in {elapsed_s}s.")
        except Exception as exc:
            err_msg = _redact_studio_line(f"{type(exc).__name__}: {exc}", repo_root=self._repo_root)
            with self._lock:
                elapsed_s = round(time.perf_counter() - self._jobs[job_id]["_t0"], 2)
            self._append_log(job_id, f"Forge job FAILED: {err_msg}")
            self._update_job(
                job_id,
                status="failed",
                phase="failed",
                elapsed_s=elapsed_s,
                error=err_msg,
            )
        finally:
            with self._lock:
                if self._active_job_id == job_id:
                    self._active_job_id = None
