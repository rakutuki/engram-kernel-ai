"""Hermes Agent Daily First-Line Dogfooding Setup Script (Stage-11 Track 11-B).

Safely inspects an existing Hermes Agent configuration directory (`%LOCALAPPDATA%\\hermes`
by default) in strict READ-ONLY mode to inherit the user's local LAN upstream LLM provider
(`api`, `default_model`, `context_length`), builds the isolated `runtime/` production shelf
and gateway config, and optionally installs an isolated `engram-local` Hermes profile.

Strict Privacy & Non-Destructive Invariants:
- NEVER modifies `%LOCALAPPDATA%\\hermes\\config.yaml` (`default`) or
  `%LOCALAPPDATA%\\hermes\\profiles\\cloud-dev\\config.yaml` (verified by pre/post SHA-256).
- NEVER reads, copies, or logs `.env`, `auth.json`, or any API key / secret / token lines.
- All environment-specific configs (LAN IP, compiled `.aimod` shelf, crystallized overlay)
  are written exclusively under `runtime/` (gitignored).
- Zero new external dependencies (uses Python stdlib + existing `ek_core`; PyYAML optional).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader
from ek_core.ek_compile_fast import compile_aimod_fast

DEFAULT_CHAMPION_OV_MODEL = POC_ROOT / ".cache" / "ov_models" / "qwen3-1.7b-int4-awq-ov"
DEFAULT_OV_CACHE_DIR = POC_ROOT / ".cache" / "ov_cache"
DEFAULT_GATEWAY_HOST = "127.0.0.1"
DEFAULT_GATEWAY_PORT = 18080
DEFAULT_CONTEXT_LENGTH = 262144

_SECRET_LINE_RE = re.compile(
    r"(?i)\b(?:api_?key|secret|token|password|passwd|bearer|auth_?token|private_?key)\b"
)
_PRIVATE_IP_RE = re.compile(
    r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)


def mask_private_ips(text: str) -> str:
    """Replace RFC1918 private LAN IPs with `<LAN_UPSTREAM_HOST>` for safe logs/reports."""
    return _PRIVATE_IP_RE.sub("<LAN_UPSTREAM_HOST>", str(text or ""))


def sha256_file_if_exists(path: Path) -> str | None:
    """Compute SHA-256 hex digest of a file if it exists (read-only)."""
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_chat_completions_url(api_url: str) -> str:
    """Normalize an OpenAI-compatible base/API URL into `.../v1/chat/completions`."""
    raw = str(api_url or "").strip().rstrip("/")
    if not raw:
        return ""
    if raw.endswith("/v1/chat/completions"):
        return raw
    if raw.endswith("/chat/completions"):
        return raw
    if raw.endswith("/v1"):
        return f"{raw}/chat/completions"
    return f"{raw}/v1/chat/completions"


def _strip_secret_lines(raw_yaml: str) -> str:
    """Strip any secret/key lines BEFORE YAML parsing so credentials never enter parser state."""
    safe_lines: list[str] = []
    for line in raw_yaml.splitlines():
        if _SECRET_LINE_RE.search(line):
            continue
        safe_lines.append(line)
    return "\n".join(safe_lines)


def _fallback_parse_hermes_yaml(safe_yaml: str) -> dict[str, Any]:
    """Zero-dependency lightweight indentation parser for Hermes `delegation` and `providers`."""
    result: dict[str, Any] = {"delegation": {}, "providers": {}}
    section: str | None = None
    cur_provider: str | None = None
    in_models = False
    cur_model: str | None = None

    def _clean_val(v: str) -> Any:
        s = v.split(" #", 1)[0].strip()
        if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
            s = s[1:-1]
        if s.isdigit():
            return int(s)
        return s

    for raw_line in safe_yaml.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if indent == 0:
            cur_provider = None
            in_models = False
            cur_model = None
            if stripped.startswith("delegation:"):
                section = "delegation"
            elif stripped.startswith("providers:"):
                section = "providers"
            else:
                section = None
            continue

        if section == "delegation" and indent >= 2 and ":" in stripped:
            k, v = stripped.split(":", 1)
            result["delegation"][k.strip()] = _clean_val(v)
        elif section == "providers":
            if indent == 2 and stripped.endswith(":"):
                cur_provider = stripped[:-1].strip().strip("'\"")
                result["providers"][cur_provider] = {"models": {}}
                in_models = False
                cur_model = None
            elif cur_provider is not None and indent == 4 and ":" in stripped:
                k, v = stripped.split(":", 1)
                ks = k.strip()
                if ks == "models" and not v.strip():
                    in_models = True
                    cur_model = None
                else:
                    in_models = False
                    cur_model = None
                    result["providers"][cur_provider][ks] = _clean_val(v)
            elif cur_provider is not None and in_models and indent == 6 and stripped.endswith(":"):
                cur_model = stripped[:-1].strip().strip("'\"")
                result["providers"][cur_provider]["models"][cur_model] = {}
            elif cur_provider is not None and in_models and cur_model is not None and indent >= 8 and ":" in stripped:
                k, v = stripped.split(":", 1)
                result["providers"][cur_provider]["models"][cur_model][k.strip()] = _clean_val(v)
    return result


def _parse_hermes_config_readonly(config_path: Path) -> dict[str, Any]:
    """Read `config.yaml` with secret-line redaction before parsing (read-only)."""
    if not config_path.is_file():
        return {}
    raw_text = config_path.read_text(encoding="utf-8", errors="replace")
    safe_text = _strip_secret_lines(raw_text)
    try:
        import yaml  # type: ignore[import-not-found]

        loaded = yaml.safe_load(safe_text)
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass
    return _fallback_parse_hermes_yaml(safe_text)


@dataclass(frozen=True)
class DetectedUpstreamProvider:
    provider_id: str | None
    raw_api_url: str | None
    chat_completions_url: str | None
    model_name: str
    context_length: int
    source: str  # "hermes_delegation", "hermes_local_provider", "cli_override", "fallback_default"


def detect_hermes_upstream_provider(
    hermes_dir: Path,
    *,
    override_url: str | None = None,
    override_model: str | None = None,
    override_context_length: int | None = None,
) -> DetectedUpstreamProvider:
    """Auto-detect upstream local LLM endpoint, model, and context_length from Hermes config.yaml."""
    cfg = _parse_hermes_config_readonly(hermes_dir / "config.yaml")
    delegation = cfg.get("delegation") if isinstance(cfg.get("delegation"), dict) else {}
    providers = cfg.get("providers") if isinstance(cfg.get("providers"), dict) else {}

    chosen_pid: str | None = None
    chosen_cfg: dict[str, Any] = {}
    source = "fallback_default"

    del_pid = str(delegation.get("provider") or "").strip()
    if del_pid and isinstance(providers.get(del_pid), dict):
        chosen_pid = del_pid
        chosen_cfg = dict(providers[del_pid])
        source = "hermes_delegation"
    else:
        for pid, pcfg in providers.items():
            if not isinstance(pcfg, dict):
                continue
            api_s = str(pcfg.get("api") or pcfg.get("base_url") or "").strip()
            if api_s.startswith("http://"):
                chosen_pid = str(pid)
                chosen_cfg = dict(pcfg)
                source = "hermes_local_provider"
                break

    raw_api = str(chosen_cfg.get("api") or chosen_cfg.get("base_url") or "").strip() or None
    models_map = chosen_cfg.get("models") if isinstance(chosen_cfg.get("models"), dict) else {}
    detected_model = (
        str(chosen_cfg.get("default_model") or "").strip()
        or str(delegation.get("model") or "").strip()
        or (next(iter(models_map.keys())) if models_map else "")
        or "upstream-default"
    )

    detected_ctx = DEFAULT_CONTEXT_LENGTH
    if detected_model in models_map and isinstance(models_map[detected_model], dict):
        cval = models_map[detected_model].get("context_length")
        if isinstance(cval, int) and cval > 0:
            detected_ctx = cval
    elif isinstance(chosen_cfg.get("context_length"), int) and int(chosen_cfg["context_length"]) > 0:
        detected_ctx = int(chosen_cfg["context_length"])
    elif models_map:
        for mcfg in models_map.values():
            if isinstance(mcfg, dict) and isinstance(mcfg.get("context_length"), int) and mcfg["context_length"] > 0:
                detected_ctx = int(mcfg["context_length"])
                break

    final_raw_api = override_url.strip() if (override_url and override_url.strip()) else raw_api
    final_chat_url = normalize_chat_completions_url(final_raw_api) if final_raw_api else None
    final_model = override_model.strip() if (override_model and override_model.strip()) else detected_model
    final_ctx = int(override_context_length) if (override_context_length and override_context_length > 0) else detected_ctx
    if override_url:
        source = "cli_override"

    return DetectedUpstreamProvider(
        provider_id=chosen_pid,
        raw_api_url=final_raw_api,
        chat_completions_url=final_chat_url,
        model_name=final_model,
        context_length=final_ctx,
        source=source,
    )


def probe_upstream_endpoint(chat_completions_url: str | None, *, timeout_sec: float = 1.5) -> dict[str, Any]:
    """Non-blocking short probe against the inherited LAN upstream server (/v1/models or /health)."""
    if not chat_completions_url:
        return {"reachable": False, "status": None, "note": "no_upstream_url"}
    base = chat_completions_url.split("/v1/")[0].rstrip("/")
    for suffix in ("/v1/models", "/health"):
        url = f"{base}{suffix}"
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "reachable": 200 <= int(resp.status) < 400,
                    "status": int(resp.status),
                    "probe_path": suffix,
                    "latency_ms": round(ms, 2),
                }
        except urllib.error.HTTPError as exc:
            ms = (time.perf_counter() - t0) * 1000.0
            if exc.code in (401, 403, 404, 405):
                # Server responded over TCP/HTTP; try next path or mark reachable if auth-gated
                if exc.code in (401, 403):
                    return {
                        "reachable": True,
                        "status": int(exc.code),
                        "probe_path": suffix,
                        "latency_ms": round(ms, 2),
                    }
                continue
            return {
                "reachable": False,
                "status": int(exc.code),
                "probe_path": suffix,
                "latency_ms": round(ms, 2),
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}"
            continue
    return {"reachable": False, "status": None, "note": last_err if "last_err" in locals() else "unreachable"}


def _yaml_single_quote(val: str) -> str:
    return "'" + str(val).replace("'", "''") + "'"


def render_hermes_mcp_snippet_yaml(*, python_exe: Path, ek_cli_py: Path, daemon_url: str) -> str:
    """Render portable YAML snippet for adding `engram_kernel` MCP server to any Hermes profile."""
    return "\n".join(
        [
            "# Paste under `mcp_servers:` in any Hermes profile config.yaml",
            "mcp_servers:",
            "  engram_kernel:",
            f"    command: {_yaml_single_quote(str(python_exe))}",
            "    args:",
            f"      - {_yaml_single_quote(str(ek_cli_py))}",
            "      - mcp",
            "      - --daemon-url",
            f"      - {_yaml_single_quote(daemon_url)}",
            "    enabled: true",
            "",
        ]
    )


def render_hermes_engram_local_yaml(
    *,
    gateway_base_v1: str,
    local_model_id: str,
    context_length: int,
    python_exe: Path,
    ek_cli_py: Path,
    daemon_url: str,
) -> str:
    """Render isolated `%LOCALAPPDATA%\\hermes\\profiles\\engram-local\\config.yaml`."""
    return "\n".join(
        [
            "# Isolated Hermes Agent Profile for Engram Kernel AI First-Line NPU Gateway",
            "# Generated by poc/scripts/setup_hermes_dogfood.py (Stage-11)",
            "# Launch with: hermes -p engram-local",
            "providers:",
            "  engram-npu-18080:",
            f"    api: {gateway_base_v1}",
            "    name: Engram-NPU-Gateway",
            f"    default_model: {local_model_id}",
            f"    context_length: {int(context_length)}",
            "    models:",
            f"      {local_model_id}:",
            f"        context_length: {int(context_length)}",
            "    transport: chat_completions",
            "model:",
            f"  default: {local_model_id}",
            "  provider: engram-npu-18080",
            f"  base_url: {gateway_base_v1}",
            "  api_mode: chat_completions",
            "mcp_servers:",
            "  engram_kernel:",
            f"    command: {_yaml_single_quote(str(python_exe))}",
            "    args:",
            f"      - {_yaml_single_quote(str(ek_cli_py))}",
            "      - mcp",
            "      - --daemon-url",
            f"      - {_yaml_single_quote(daemon_url)}",
            "    enabled: true",
            "",
        ]
    )


def _collect_lightweight_doc_files(project_dir: Path, *, max_files: int = 16, max_bytes: int = 256 * 1024) -> list[Path]:
    """Collect lightweight Markdown design docs from a sibling project without binaries/logs."""
    picked: list[Path] = []
    for name in ("README.md", "README.ja.md", "GEMINI.md", "ARCHITECTURE.md"):
        cand = project_dir / name
        if cand.is_file() and cand.stat().st_size <= max_bytes:
            picked.append(cand)
    docs_dir = project_dir / "docs"
    if docs_dir.is_dir():
        for md in sorted(docs_dir.glob("*.md")):
            if len(picked) >= max_files:
                break
            if md.is_file() and md.stat().st_size <= max_bytes and md not in picked:
                picked.append(md)
    return picked[:max_files]


def _resolve_default_ov_model(explicit_ov_model: str | Path | None) -> Path:
    if explicit_ov_model:
        return Path(explicit_ov_model).resolve()
    if DEFAULT_CHAMPION_OV_MODEL.is_dir():
        return DEFAULT_CHAMPION_OV_MODEL.resolve()
    ov_root = POC_ROOT / ".cache" / "ov_models"
    if ov_root.is_dir():
        for cand in sorted(ov_root.iterdir()):
            if cand.is_dir() and (cand / "openvino_model.xml").is_file():
                return cand.resolve()
    return DEFAULT_CHAMPION_OV_MODEL.resolve()


def _safe_slug(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw or "").strip()).strip("_").lower()
    return s[:48] or "custom_mod"


def _initialize_persistent_overlay(overlay_dir: Path) -> bool:
    """Initialize writable `99_user_crystallized.aimod` while preserving any existing data."""
    existed_db = (overlay_dir / "memory" / "verified.db").is_file()
    overlay_dir.mkdir(parents=True, exist_ok=True)
    with AimodLoader(overlay_mod_dir=overlay_dir) as loader:
        _ = loader._overlay_db
    AimodLoader.verify_pure_data_safety(overlay_dir)
    return existed_db


_ENRICH_SYMBOL_RE = re.compile(
    r"`([A-Za-z_][A-Za-z0-9_.\-]{2,48})`"
    r"|\b([A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+)\b"
    r"|\b([A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]{3,})\b"
    r"|\b([A-Z]{2,}[0-9]+[A-Za-z0-9_]*)\b"
)
_ENRICH_IGNORE_LOWER: frozenset[str] = frozenset(
    {
        "true", "false", "null", "none", "json", "yaml", "http", "https",
        "utf", "utf-8", "readme", "license", "notice", "default", "config",
        "status", "error", "warning", "model", "models", "test", "tests",
        "file", "files", "path", "paths", "data", "value", "values", "type",
        "index", "query", "result", "results", "output", "input", "client",
        "server", "system", "runtime", "engine", "memory", "cache", "local",
    }
)


def _enrich_manifest_activation_keywords(
    out_dir: Path,
    *,
    seed_keywords: Sequence[str] = (),
    max_keywords: int = 48,
) -> list[str]:
    """Enrich `manifest.json` activation.keywords from compiled L2 docs.db distinctive symbols.

    Keeps `poc/ek_core/` untouched while ensuring large multi-doc production shelf packs
    expose high-information API/ABI/class identifiers for 0-token ModShelf auto-recall.
    """
    manifest_path = out_dir / "manifest.json"
    db_path = out_dir / "memory" / "docs.db"
    if not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    act = manifest.get("activation")
    if not isinstance(act, dict):
        act = {"mode": "on_trigger", "keywords": [], "trigger_vec": "trigger.vec", "min_cosine_sim": 0.25}
        manifest["activation"] = act

    counts: Counter[str] = Counter()
    if db_path.is_file():
        conn = sqlite3.connect(str(db_path))
        try:
            for title, content in conn.execute("SELECT title, content FROM chunks"):
                blob = f"{title or ''}\n{content or ''}"
                for m in _ENRICH_SYMBOL_RE.finditer(blob):
                    tok = next((g for g in m.groups() if g), "").strip(" .:-/")
                    low = tok.lower()
                    if len(tok) < 3 or len(tok) > 48 or low in _ENRICH_IGNORE_LOWER or low.isdigit():
                        continue
                    if "/" in tok or "\\" in tok:
                        continue
                    counts[tok] += 1
        finally:
            conn.close()

    merged: list[str] = []
    seen_low: set[str] = set()

    def _add(kw: str) -> None:
        s = str(kw or "").strip()
        if not s:
            return
        sl = s.lower()
        if sl in seen_low:
            return
        seen_low.add(sl)
        merged.append(s)

    for kw in seed_keywords:
        _add(kw)
    for tok, _cnt in counts.most_common(max_keywords):
        if len(merged) >= max_keywords:
            break
        _add(tok)
    for kw in act.get("keywords") or []:
        if len(merged) >= max_keywords:
            break
        _add(str(kw))

    act["keywords"] = merged[:max_keywords]
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return list(act["keywords"])


def compile_production_shelf(
    *,
    shelf_dir: Path,
    repo_root: Path = REPO_ROOT,
    extra_mods: Sequence[str] = (),
    minimal_shelf: bool = False,
) -> list[dict[str, Any]]:
    """Compile practical `.aimod` cartridges into `runtime/mods_shelf/` with pure-data checks."""
    shelf_dir.mkdir(parents=True, exist_ok=True)
    built: list[dict[str, Any]] = []

    def _compile_one(
        mod_id: str,
        display_name: str,
        folder_name: str,
        inputs: Sequence[Path],
        seed_keywords: Sequence[str] = (),
    ) -> None:
        valid_inputs = [p for p in inputs if p.exists()]
        if not valid_inputs:
            return
        out_dir = shelf_dir / f"{folder_name}.aimod"
        t0 = time.perf_counter()
        rep = compile_aimod_fast(
            input_paths=valid_inputs,
            out_mod_dir=out_dir,
            mod_id=mod_id,
            display_name=display_name,
            override_mode="blend",
        )
        enriched_kws = _enrich_manifest_activation_keywords(out_dir, seed_keywords=seed_keywords)
        AimodLoader.verify_pure_data_safety(out_dir)
        built.append(
            {
                "mod_id": rep.mod_id,
                "display_name": display_name,
                "out_dir": str(out_dir),
                "total_files": rep.total_files,
                "total_chunks": rep.total_chunks,
                "kept_anchors": rep.kept_anchors,
                "activation_keywords": len(enriched_kws),
                "egm_bytes": rep.egm_bytes,
                "db_bytes": rep.db_bytes,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        )

    # 1. engram_kernel_specs.aimod (GEMINI.md, README.md, 00_vision..06_reports)
    spec_inputs: list[Path] = []
    for fname in ("GEMINI.md", "README.md"):
        p = repo_root / fname
        if p.is_file():
            spec_inputs.append(p)
    for dname in (
        "00_vision",
        "01_memory_engram",
        "02_npu_core",
        "03_mod_loader",
        "04_agent_routing",
        "05_poc_and_eval",
        "06_reports",
    ):
        d = repo_root / dname
        if d.is_dir():
            spec_inputs.append(d)
    _compile_one(
        mod_id="engram.kernel.specs",
        display_name="Engram Kernel AI Specs",
        folder_name="engram_kernel_specs",
        inputs=spec_inputs,
        seed_keywords=(
            "engram-kernel-ai",
            "EGM1",
            "AimodLoader",
            "verify_pure_data_safety",
            "HostRouterFSM",
            "Tier3PIIScrubber",
            "SlimHybridDB",
            "ModShelf",
            "ek_core",
            "compile_aimod_fast",
            "DirectHALCoreAdapter",
            "HarnessPassthroughGuard",
            "requires_grad",
        ),
    )

    # 2. godot_csharp_sdk.aimod (sdk/godot_csharp/)
    sdk_dir = repo_root / "sdk" / "godot_csharp"
    if sdk_dir.is_dir():
        _compile_one(
            mod_id="engram.sdk.godot_csharp",
            display_name="Godot 4 C# SDK",
            folder_name="godot_csharp_sdk",
            inputs=[sdk_dir],
            seed_keywords=(
                "EngramKernelClient",
                "Godot",
                "Godot4",
                "godot_csharp",
                "EngramKernelOptions",
                "EkChatResponse",
            ),
        )

    # 3. Optional sibling workspace design docs (enabled by default unless --minimal-shelf)
    if not minimal_shelf:
        ws_parent = repo_root.parent
        sibling_specs = [
            (
                "ArcHitecture-core",
                "workspace.architecture.docs",
                "ArcHitecture Core Docs",
                "architecture_core_docs",
                ("ArcHitecture", "ArcHitecture-core", "architec", "architec-ds4", "architec-m5"),
            ),
            (
                "Muvluv-Beyond_the_Dust",
                "workspace.muvluv.docs",
                "Muvluv Beyond the Dust Docs",
                "muvluv_docs",
                ("Muvluv-Beyond_the_Dust", "Muvluv"),
            ),
        ]
        for sibling_dir_name, mod_id, disp, folder_slug, seed_kws in sibling_specs:
            sib_root = ws_parent / sibling_dir_name
            if (sib_root / "README.md").is_file():
                doc_files = _collect_lightweight_doc_files(sib_root)
                if doc_files:
                    _compile_one(
                        mod_id=mod_id,
                        display_name=disp,
                        folder_name=folder_slug,
                        inputs=doc_files,
                        seed_keywords=seed_kws,
                    )

    # 4. User-specified --add-mod <mod_id>=<path>
    for item in extra_mods:
        if "=" not in item:
            raise ValueError(f"--add-mod must be in '<mod_id>=<path>' format, got: {item!r}")
        raw_mid, raw_path = item.split("=", 1)
        mid = raw_mid.strip()
        src_p = Path(raw_path.strip()).resolve()
        if not mid:
            raise ValueError(f"Empty mod_id in --add-mod: {item!r}")
        if not src_p.exists():
            raise FileNotFoundError(f"--add-mod path not found: '{src_p}'")
        _compile_one(
            mod_id=mid,
            display_name=mid,
            folder_name=_safe_slug(mid),
            inputs=[src_p],
        )

    return built


def setup_hermes_dogfood(
    *,
    hermes_dir: Path,
    runtime_dir: Path,
    repo_root: Path = REPO_ROOT,
    ov_model: str | Path | None = None,
    ov_device: str = "NPU",
    host: str = DEFAULT_GATEWAY_HOST,
    port: int = DEFAULT_GATEWAY_PORT,
    upstream_url: str | None = None,
    upstream_model: str | None = None,
    context_length: int | None = None,
    extra_mods: Sequence[str] = (),
    minimal_shelf: bool = False,
    skip_compile: bool = False,
    install_hermes_profile: bool = False,
    probe_upstream: bool = True,
) -> dict[str, Any]:
    """Run full non-destructive Hermes dogfooding environment setup with SHA-256 verification."""
    hermes_dir = hermes_dir.resolve()
    runtime_dir = runtime_dir.resolve()
    runtime_dir.mkdir(parents=True, exist_ok=True)

    # Snapshot SHA-256 of protected Hermes profile files BEFORE touching anything
    protected_default_cfg = hermes_dir / "config.yaml"
    protected_cloud_cfg = hermes_dir / "profiles" / "cloud-dev" / "config.yaml"
    pre_sha_default = sha256_file_if_exists(protected_default_cfg)
    pre_sha_cloud = sha256_file_if_exists(protected_cloud_cfg)

    detected = detect_hermes_upstream_provider(
        hermes_dir,
        override_url=upstream_url,
        override_model=upstream_model,
        override_context_length=context_length,
    )

    resolved_ov_model = _resolve_default_ov_model(ov_model)
    local_model_id = resolved_ov_model.name or "qwen3-1.7b-int4-awq-ov"
    shelf_dir = runtime_dir / "mods_shelf"
    overlay_dir = runtime_dir / "99_user_crystallized.aimod"

    overlay_preserved_existing = _initialize_persistent_overlay(overlay_dir)
    compiled_mods: list[dict[str, Any]] = []
    if not skip_compile:
        compiled_mods = compile_production_shelf(
            shelf_dir=shelf_dir,
            repo_root=repo_root,
            extra_mods=extra_mods,
            minimal_shelf=minimal_shelf,
        )
    else:
        shelf_dir.mkdir(parents=True, exist_ok=True)

    # Write runtime/gateway_config.json (gitignored)
    gateway_cfg: dict[str, Any] = {
        "ov_model": str(resolved_ov_model),
        "ov_device": str(ov_device).upper(),
        "ov_cache_dir": str(DEFAULT_OV_CACHE_DIR.resolve()),
        "use_triage_head": "auto",
        "host": str(host),
        "port": int(port),
        "mod_shelf_dirs": [str(shelf_dir)],
        "overlay_dir": str(overlay_dir),
        "upstream_url": detected.chat_completions_url,
        "upstream_model": detected.model_name,
        "upstream_tier": 2,
        "force_pii_scrub": False,
        "direct_delegate": True,
        "tools_triage_mode": "qa_intercept",
        "max_auto_mods": 4,
        "auto_mod_ttl_sec": 900,
        "passthrough_char_threshold": 3200,
        "profile": "dev_lan" if detected.chat_completions_url else "gaming",
        "persona": "concise_tech_ja",
    }
    gateway_cfg_path = runtime_dir / "gateway_config.json"
    gateway_cfg_path.write_text(
        json.dumps(gateway_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Render isolated Hermes `engram-local` profile YAML + MCP snippet
    daemon_base = f"http://{host}:{int(port)}"
    gateway_v1 = f"{daemon_base}/v1"
    python_exe = (repo_root / "poc" / ".venv" / "Scripts" / "python.exe").resolve()
    ek_cli_py = (repo_root / "poc" / "ek_cli.py").resolve()

    profile_yaml_text = render_hermes_engram_local_yaml(
        gateway_base_v1=gateway_v1,
        local_model_id=local_model_id,
        context_length=detected.context_length,
        python_exe=python_exe,
        ek_cli_py=ek_cli_py,
        daemon_url=daemon_base,
    )
    runtime_profile_yaml = runtime_dir / "hermes_profile_engram_local.yaml"
    runtime_profile_yaml.write_text(profile_yaml_text, encoding="utf-8")

    mcp_snippet_text = render_hermes_mcp_snippet_yaml(
        python_exe=python_exe,
        ek_cli_py=ek_cli_py,
        daemon_url=daemon_base,
    )
    runtime_mcp_snippet = runtime_dir / "hermes_mcp_snippet.yaml"
    runtime_mcp_snippet.write_text(mcp_snippet_text, encoding="utf-8")

    installed_profile_path: Path | None = None
    if install_hermes_profile:
        target_profile_dir = hermes_dir / "profiles" / "engram-local"
        target_profile_dir.mkdir(parents=True, exist_ok=True)
        installed_profile_path = target_profile_dir / "config.yaml"
        installed_profile_path.write_text(profile_yaml_text, encoding="utf-8")

    # Non-destructive SHA-256 post-verification (MUST be 100% identical!)
    post_sha_default = sha256_file_if_exists(protected_default_cfg)
    post_sha_cloud = sha256_file_if_exists(protected_cloud_cfg)
    assert pre_sha_default == post_sha_default, (
        f"PROTECTED FILE MUTATED: {protected_default_cfg} ({pre_sha_default} != {post_sha_default})"
    )
    assert pre_sha_cloud == post_sha_cloud, (
        f"PROTECTED FILE MUTATED: {protected_cloud_cfg} ({pre_sha_cloud} != {post_sha_cloud})"
    )

    probe_res = probe_upstream_endpoint(detected.chat_completions_url) if probe_upstream else {"reachable": None}

    return {
        "status": "ok",
        "hermes_dir": str(hermes_dir),
        "runtime_dir": str(runtime_dir),
        "gateway_config_path": str(gateway_cfg_path),
        "runtime_profile_yaml": str(runtime_profile_yaml),
        "runtime_mcp_snippet": str(runtime_mcp_snippet),
        "installed_hermes_profile_path": str(installed_profile_path) if installed_profile_path else None,
        "local_model_id": local_model_id,
        "detected_upstream": {
            "provider_id": detected.provider_id,
            "chat_completions_url_masked": mask_private_ips(detected.chat_completions_url or ""),
            "model_name": detected.model_name,
            "context_length": detected.context_length,
            "source": detected.source,
            "probe": probe_res,
        },
        "overlay_dir": str(overlay_dir),
        "overlay_preserved_existing": overlay_preserved_existing,
        "compiled_mods": compiled_mods,
        "protected_files_sha256": {
            "default_config_yaml": {
                "path": str(protected_default_cfg),
                "before": pre_sha_default,
                "after": post_sha_default,
                "unchanged": pre_sha_default == post_sha_default,
            },
            "cloud_dev_config_yaml": {
                "path": str(protected_cloud_cfg),
                "before": pre_sha_cloud,
                "after": post_sha_cloud,
                "unchanged": pre_sha_cloud == post_sha_cloud,
            },
        },
    }


def _default_hermes_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "hermes"
    return Path.home() / ".hermes"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Set up Engram Kernel AI First-Line Gateway & isolated Hermes `engram-local` profile"
    )
    parser.add_argument(
        "--hermes-dir",
        default=str(_default_hermes_dir()),
        help="Hermes Agent config root (default: %%LOCALAPPDATA%%\\hermes)",
    )
    parser.add_argument(
        "--runtime-dir",
        default=str(REPO_ROOT / "runtime"),
        help="Gitignored runtime output directory (default: <repo>/runtime)",
    )
    parser.add_argument("--ov-model", default=None, help="OpenVINO IR directory (default: qwen3-1.7b-int4-awq-ov)")
    parser.add_argument("--ov-device", default="NPU", help="OpenVINO device (default: NPU)")
    parser.add_argument("--host", default=DEFAULT_GATEWAY_HOST, help="Gateway host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=DEFAULT_GATEWAY_PORT, help="Gateway port (default: 18080)")
    parser.add_argument("--upstream-url", default=None, help="Manual override for upstream LLM URL")
    parser.add_argument("--upstream-model", default=None, help="Manual override for upstream model name")
    parser.add_argument("--context-length", type=int, default=None, help="Manual override for context_length")
    parser.add_argument(
        "--add-mod",
        action="append",
        default=[],
        help="Compile additional project spec folder into shelf (`<mod_id>=<path>`, repeatable)",
    )
    parser.add_argument(
        "--minimal-shelf",
        action="store_true",
        help="Compile only the 2 core shelf Mods (engram_kernel_specs + godot_csharp_sdk)",
    )
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Skip compiling shelf .aimod packages (only regenerate config/YAML)",
    )
    parser.add_argument(
        "--install-hermes-profile",
        action="store_true",
        help="Install isolated `profiles/engram-local/config.yaml` inside --hermes-dir",
    )
    parser.add_argument("--no-probe", action="store_true", help="Skip short HTTP probe to upstream LAN server")
    parser.add_argument("--json", action="store_true", help="Print full sanitized JSON summary")
    args = parser.parse_args(list(argv) if argv is not None else None)

    summary = setup_hermes_dogfood(
        hermes_dir=Path(args.hermes_dir),
        runtime_dir=Path(args.runtime_dir),
        ov_model=args.ov_model,
        ov_device=args.ov_device,
        host=args.host,
        port=args.port,
        upstream_url=args.upstream_url,
        upstream_model=args.upstream_model,
        context_length=args.context_length,
        extra_mods=args.add_mod,
        minimal_shelf=args.minimal_shelf,
        skip_compile=args.skip_compile,
        install_hermes_profile=args.install_hermes_profile,
        probe_upstream=not args.no_probe,
    )

    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        up = summary["detected_upstream"]
        print(f"[setup_hermes_dogfood] Runtime ready: {summary['runtime_dir']}")
        print(
            f"  Upstream : {up['chat_completions_url_masked'] or '(none)'} "
            f"(model={up['model_name']}, ctx={up['context_length']}, src={up['source']})"
        )
        print(f"  Shelf    : {len(summary['compiled_mods'])} .aimod packages compiled")
        for m in summary["compiled_mods"]:
            print(f"    - {m['mod_id']} ({m['total_chunks']} chunks, {m['kept_anchors']} anchors, {m['elapsed_ms']} ms)")
        print(f"  Profile  : {summary['installed_hermes_profile_path'] or summary['runtime_profile_yaml']}")
        sha_def = summary["protected_files_sha256"]["default_config_yaml"]
        sha_cld = summary["protected_files_sha256"]["cloud_dev_config_yaml"]
        print(
            f"  SHA-256  : default unchanged={sha_def['unchanged']} | cloud-dev unchanged={sha_cld['unchanged']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
