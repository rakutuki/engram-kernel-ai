"""Stage-16C (Track 16-5): Setup Doctor & 1-Click External Agent/SDK Onboarding Engine.

Provides zero-PII, non-disruptive (<200ms steady-state) system diagnostics and copyable
connection snippets for `GET /v1/system/doctor` and safe non-destructive actions for
`POST /v1/system/doctor/action` (loopback-only).

Hard Invariants:
- 0 extra packages beyond Python stdlib + existing `openvino` / `poc_a_router` / `scripts`.
- 0 NPU pipeline reloads during diagnostics.
- Strict Zero-PII redaction: all private LAN IPv4 addresses (`10.*`, `192.168.*`, `172.16-31.*`)
  and Windows user home paths (`C:\\Users\\<Name>\\...`) are scrubbed to `<LAN_HOST>` /
  `<USER_HOME>` / `<REPO_ROOT>` across every returned field and snippet.
- Never reads or mutates Hermes `default` or `cloud-dev` profile secrets.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from poc_a_router.core_profiles import (
    DEFAULT_OV_MODELS_DIR,
    OFFICIAL_CORE_PROFILES,
)
from poc_a_router.device_resolver import resolve_openvino_device

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
DEFAULT_OV_CACHE_DIR = POC_ROOT / ".cache" / "ov_cache"

_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/\s\"'<>|]+", re.IGNORECASE)

_OV_PROBE_LOCK = threading.Lock()
_OV_PROBE_CACHE: dict[str, Any] | None = None
_OV_PROBE_TS: float = 0.0
_OV_PROBE_TTL_SEC: float = 300.0


def scrub_pii_text(text: str, *, repo_root: Path = REPO_ROOT) -> str:
    """Scrub private LAN IPv4 addresses and Windows user home / repo root paths from display text."""
    s = str(text)
    if not s:
        return s

    # 1. Replace repo root path first so workspace paths become readable `<REPO_ROOT>`
    try:
        rr = str(Path(repo_root).resolve())
        for variant in (rr, rr.replace("\\", "/")):
            if variant:
                s = re.sub(re.escape(variant), "<REPO_ROOT>", s, flags=re.IGNORECASE)
    except Exception:
        pass

    # 2. Replace current user's home directory and any C:\Users\<Name> pattern
    try:
        home_str = str(Path.home().resolve())
        for variant in (home_str, home_str.replace("\\", "/")):
            if variant:
                s = re.sub(re.escape(variant), "<USER_HOME>", s, flags=re.IGNORECASE)
    except Exception:
        pass
    s = _WIN_USER_PATH_RE.sub("<USER_HOME>", s)

    # 3. Replace private LAN IPv4 (preserving loopback 127.0.0.1 / ::1)
    s = _PRIVATE_IP_RE.sub("<LAN_HOST>", s)
    return s


def scrub_pii_obj(obj: Any, *, repo_root: Path = REPO_ROOT) -> Any:
    """Recursively apply `scrub_pii_text` to every string inside a JSON-serializable object."""
    if isinstance(obj, str):
        return scrub_pii_text(obj, repo_root=repo_root)
    if isinstance(obj, dict):
        return {str(k): scrub_pii_obj(v, repo_root=repo_root) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub_pii_obj(v, repo_root=repo_root) for v in obj]
    return obj


def _probe_openvino_cached(*, force_refresh: bool = False) -> dict[str, Any]:
    """Inspect OpenVINO runtime & NPU device metadata with a 5-minute TTL cache (zero pipeline load)."""
    global _OV_PROBE_CACHE, _OV_PROBE_TS
    now = time.monotonic()
    with _OV_PROBE_LOCK:
        if (not force_refresh) and _OV_PROBE_CACHE is not None and (now - _OV_PROBE_TS) < _OV_PROBE_TTL_SEC:
            return dict(_OV_PROBE_CACHE)

    info: dict[str, Any] = {
        "openvino_installed": False,
        "openvino_version": None,
        "openvino_genai_installed": False,
        "openvino_genai_version": None,
        "available_devices": [],
        "npu_detected": False,
        "npu_full_device_name": None,
        "probe_error": None,
    }
    try:
        import openvino as ov  # type: ignore[import-not-found]

        info["openvino_installed"] = True
        info["openvino_version"] = str(getattr(ov, "__version__", "unknown"))
        core = ov.Core()
        devs = [str(d) for d in core.available_devices]
        info["available_devices"] = devs
        if "NPU" in devs:
            info["npu_detected"] = True
            try:
                info["npu_full_device_name"] = str(core.get_property("NPU", "FULL_DEVICE_NAME"))
            except Exception:
                info["npu_full_device_name"] = "Intel NPU"
    except Exception as exc:
        info["probe_error"] = f"{type(exc).__name__}: {exc}"

    try:
        import openvino_genai as ovg  # type: ignore[import-not-found]

        info["openvino_genai_installed"] = True
        info["openvino_genai_version"] = str(getattr(ovg, "__version__", "installed"))
    except Exception:
        pass

    with _OV_PROBE_LOCK:
        _OV_PROBE_CACHE = dict(info)
        _OV_PROBE_TS = time.monotonic()
    return info


def _is_file_ntfs_readable(path: Path) -> bool:
    """Confirm a file exists and can actually be opened/read under current NTFS ACL."""
    if not path.is_file():
        return False
    try:
        with path.open("rb") as f:
            _ = f.read(16)
        return True
    except OSError:
        return False


def _probe_upstream_fast(upstream_url: str | None, *, timeout_sec: float = 0.35) -> dict[str, Any]:
    """Fast non-disruptive upstream health probe (<= 350 ms) with zero PII in return dict."""
    if not upstream_url or not str(upstream_url).strip().startswith(("http://", "https://")):
        return {"reachable": None, "probe_latency_ms": None, "http_status": None}

    raw = str(upstream_url).strip()
    base = raw.split("/v1/")[0].rstrip("/")
    candidates = [f"{base}/health", f"{base}/v1/models"]
    t0 = time.perf_counter()
    for url in candidates:
        try:
            req = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=max(0.05, float(timeout_sec))) as resp:
                code = int(resp.status)
                if 200 <= code < 400:
                    return {
                        "reachable": True,
                        "probe_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                        "http_status": code,
                    }
        except urllib.error.HTTPError as err:
            if int(err.code) in (401, 403):
                return {
                    "reachable": True,
                    "probe_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "http_status": int(err.code),
                }
            continue
        except Exception:
            # Connection refused / timeout -> host unreachable; do not burn a second timeout
            break
    return {
        "reachable": False,
        "probe_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "http_status": None,
    }


def _resolve_default_hermes_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return (Path(local_app) / "hermes").resolve()
    return (Path.home() / ".hermes").resolve()


def _count_dual_core_lora_mods(runtime: Any) -> int:
    """Count pure-data `.aimod` packages in shelf/registered that carry dual-core LoRA adapters."""
    seen_dirs: set[Path] = set()
    try:
        shelf_mgr = getattr(runtime, "_mod_shelf", None)
        if shelf_mgr is not None and getattr(shelf_mgr, "catalog", None) is not None:
            for entry in shelf_mgr.catalog.entries.values():
                p = getattr(entry, "path", None) or getattr(entry, "mod_dir", None) or getattr(entry, "root", None)
                if p is not None:
                    seen_dirs.add(Path(p).resolve())
    except Exception:
        pass
    try:
        loader = getattr(runtime, "_loader", None)
        if loader is not None:
            for reg in getattr(loader, "_registered", {}).values():
                p = getattr(reg, "root", None) or getattr(reg, "path", None) or getattr(reg, "mod_dir", None)
                if p is not None:
                    seen_dirs.add(Path(p).resolve())
    except Exception:
        pass

    dual_cnt = 0
    for mod_dir in seen_dirs:
        mf_path = mod_dir / "manifest.json"
        if not mf_path.is_file():
            continue
        try:
            mf = json.loads(mf_path.read_text(encoding="utf-8"))
            lora = (mf.get("components") or {}).get("sidecar_lora") or {}
            fams = list(lora.get("supported_core_families") or [])
            if len(fams) >= 2:
                dual_cnt += 1
        except Exception:
            continue
    return dual_cnt


def _check_vault_writable(runtime: Any, repo_root: Path) -> tuple[bool, bool]:
    """Return `(vault_mounted, vault_writable)` without creating any leftover files."""
    overlay_dir = getattr(runtime, "_overlay_mod_dir", None)
    loader = getattr(runtime, "_loader", None)
    mounted = bool(loader is not None and getattr(loader, "_overlay_db", None) is not None)
    target_dir = Path(overlay_dir) if overlay_dir is not None else (repo_root / "runtime" / "99_user_crystallized.aimod")
    if target_dir.is_dir():
        writable = os.access(str(target_dir), os.W_OK)
        return mounted, bool(writable)
    parent = target_dir.parent
    writable = parent.is_dir() and os.access(str(parent), os.W_OK)
    return mounted, bool(writable)


def build_onboarding_snippets(*, port: int = 18080, model_id: str = "qwen3-1.7b-52k-triage-v2-int4-ov") -> dict[str, dict[str, str]]:
    """Build 100% zero-PII, copyable connection snippets for OpenAI SDK, curl, MCP, Hermes, and Godot 4 C#."""
    base_url = f"http://127.0.0.1:{int(port)}"
    return {
        "openai_python": {
            "title": "OpenAI Python SDK",
            "lang": "python",
            "code": (
                "from openai import OpenAI\n\n"
                "client = OpenAI(\n"
                f'    base_url="{base_url}/v1",\n'
                '    api_key="engram-local",\n'
                ")\n"
                "resp = client.chat.completions.create(\n"
                f'    model="{model_id}",\n'
                '    messages=[{"role": "user", "content": "装着中 Mod の要点を簡潔に教えて。"}],\n'
                ")\n"
                "print(resp.choices[0].message.content)"
            ),
        },
        "curl_chat": {
            "title": "curl / HTTP Chat Completion",
            "lang": "bash",
            "code": (
                f'curl -sS {base_url}/v1/chat/completions \\\n'
                '  -H "Content-Type: application/json" \\\n'
                '  -d \'{"messages":[{"role":"user","content":"現在のNPUコア状態を教えて"}]}\''
            ),
        },
        "mcp_servers_json": {
            "title": "MCP stdio Config (mcp_servers.json)",
            "lang": "json",
            "code": json.dumps(
                {
                    "mcpServers": {
                        "engram-kernel": {
                            "command": "<REPO_ROOT>/poc/.venv/Scripts/python.exe",
                            "args": [
                                "<REPO_ROOT>/poc/ek_cli.py",
                                "mcp",
                                "--daemon-url",
                                base_url,
                            ],
                        }
                    }
                },
                indent=2,
                ensure_ascii=False,
            ),
        },
        "hermes_cli": {
            "title": "Hermes CLI (Isolated engram-local Profile)",
            "lang": "powershell",
            "code": (
                "# Isolated profile (default / cloud-dev untouched)\n"
                'hermes --profile engram-local chat "Engram Kernel 経由で現在の設定を確認"\n\n'
                "# Sync/refresh isolated profile from repo:\n"
                "poc\\.venv\\Scripts\\python.exe poc\\scripts\\setup_hermes_dogfood.py --install-hermes-profile"
            ),
        },
        "godot_csharp": {
            "title": "Godot 4 (.NET 8 / C#) Single-File SDK",
            "lang": "csharp",
            "code": (
                "// Copy sdk/godot_csharp/EngramKernelClient.cs into your Godot 4 C# project\n"
                "using EngramKernel.Client;\n\n"
                f'private readonly EngramKernelClient _kernel = new("{base_url}");\n'
                "KernelStatusResponse st = await _kernel.GetStatusAsync(ct);\n"
                'KernelChatResponse reply = await _kernel.ChatAsync("戦術状況を報告せよ。", ct: ct);\n'
                'GD.Print($"[EK {st.Device} | {reply.ThroughputTokS:F1} tok/s] {reply.Content}");'
            ),
        },
    }


def run_setup_doctor(
    runtime: Any,
    *,
    repo_root: Path = REPO_ROOT,
    ov_models_root: Path | None = None,
    ov_cache_dir: Path | None = None,
    hermes_dir: Path | None = None,
    probe_timeout_sec: float = 0.35,
    daemon_port: int = 18080,
    force_ov_refresh: bool = False,
) -> dict[str, Any]:
    """Run non-disruptive Setup Doctor diagnostics and return a strictly PII-scrubbed report."""
    t0 = time.perf_counter()
    st = runtime.get_status()
    shelf_st = runtime.get_shelf_status()
    gw_stats = runtime.get_gateway_stats()
    gw_cfg = dict(gw_stats.get("config") or {})
    vault_info = runtime.list_crystallized()

    # 1. NPU Silicon & OpenVINO Runtime (with graceful GPU/CPU fallback diagnostics)
    ov_info = _probe_openvino_cached(force_refresh=force_ov_refresh)
    raw_dev_info = st.get("device_info")
    if isinstance(raw_dev_info, dict) and raw_dev_info.get("resolved_device"):
        dev_info = {
            "requested_device": str(raw_dev_info.get("requested_device") or "auto"),
            "resolved_device": str(raw_dev_info.get("resolved_device")),
            "available_devices": list(raw_dev_info.get("available_devices") or ov_info["available_devices"]),
            "device_full_name": str(raw_dev_info.get("device_full_name") or st.get("device") or ""),
            "fallback_active": bool(raw_dev_info.get("fallback_active", False)),
            "fallback_reason": raw_dev_info.get("fallback_reason"),
        }
    else:
        dev_names: dict[str, str] = {}
        if ov_info["npu_detected"] and ov_info["npu_full_device_name"]:
            dev_names["NPU"] = str(ov_info["npu_full_device_name"])
        probed_res = resolve_openvino_device(
            "auto",
            available_devices=ov_info["available_devices"],
            device_names=dev_names,
        )
        dev_info = probed_res.to_dict()

    lora_rt = st.get("lora_runtime") or {}
    lora_mode = lora_rt.get("backend_mode")
    adapter_hw_mode = st.get("adapter_hw_mode") or lora_mode or "none"
    lora_ready = bool(
        (lora_mode and ("static_rank" in str(lora_mode).lower() or "auto" in str(lora_mode).lower()))
        or bool(lora_rt.get("active_slots"))
        or ov_info["openvino_genai_installed"]
    )
    if not ov_info["openvino_installed"]:
        npu_status = "error"
        npu_summary = f"OpenVINO 未検出 ({ov_info.get('probe_error') or 'import failed'})"
    elif ov_info["npu_detected"] and not dev_info.get("fallback_active"):
        npu_status = "ok"
        npu_summary = (
            f"{ov_info['npu_full_device_name']} 検出 · OpenVINO {ov_info['openvino_version']} · "
            f"LoRA MODE_STATIC_RANK {'Ready' if lora_ready else 'Standby'}"
        )
    else:
        npu_status = "warn"
        resolved_label = str(dev_info.get("resolved_device") or "CPU")
        npu_summary = (
            f"Running on GPU/CPU fallback ({resolved_label}) — 48 TOPS Intel NPU recommended for "
            f"0%-GPU game coexistence (利用可能: {', '.join(ov_info['available_devices']) or 'none'})"
        )

    check_npu = {
        "status": npu_status,
        "available_devices": list(ov_info["available_devices"]),
        "npu_detected": bool(ov_info["npu_detected"]),
        "npu_full_device_name": ov_info["npu_full_device_name"],
        "openvino_version": ov_info["openvino_version"],
        "openvino_genai_version": ov_info["openvino_genai_version"],
        "lora_bridge_ready": lora_ready,
        "lora_backend_mode": lora_mode,
        "adapter_hw_mode": adapter_hw_mode,
        "active_device": st.get("device"),
        "device_info": dict(dev_info),
        "active_core_profile": st.get("core_profile"),
        "active_core_family": st.get("active_core_family"),
        "summary": npu_summary,
    }

    # 2. Dual-Core Models & Precompiled .blob Cache
    models_root = Path(ov_models_root).resolve() if ov_models_root is not None else DEFAULT_OV_MODELS_DIR
    cache_dir = (
        Path(ov_cache_dir).resolve()
        if ov_cache_dir is not None
        else (getattr(runtime, "_ov_cache_dir", None) or DEFAULT_OV_CACHE_DIR)
    )
    cache_dir = Path(cache_dir).resolve()
    blob_count = len(list(cache_dir.rglob("*.blob"))) if cache_dir.is_dir() else 0

    profiles_diag: dict[str, dict[str, Any]] = {}
    any_prof_err = False
    any_prof_warn = False
    req_total = 0
    req_ok = 0
    opt_in_ready = 0
    for prof_name, spec in OFFICIAL_CORE_PROFILES.items():
        mdir = (models_root / spec.model_dir_name).resolve()
        xml_p = mdir / "openvino_model.xml"
        bin_p = mdir / "openvino_model.bin"
        xml_ok = xml_p.is_file()
        bin_ok = bin_p.is_file()
        acl_ok = _is_file_ntfs_readable(xml_p) and _is_file_ntfs_readable(bin_p)
        triage_ok = (mdir / "triage_v2_manifest.json").is_file() or (mdir / "triage_head_manifest.json").is_file()
        is_opt_in = bool(getattr(spec, "opt_in", False))
        if not is_opt_in:
            req_total += 1
        if is_opt_in and (not xml_ok and not bin_ok):
            p_status = "not_installed"
        elif xml_ok and bin_ok and acl_ok and (triage_ok or is_opt_in):
            p_status = "ok"
            if is_opt_in:
                opt_in_ready += 1
            else:
                req_ok += 1
        elif xml_ok and bin_ok and acl_ok:
            p_status = "warn"
            if not is_opt_in:
                any_prof_warn = True
        else:
            p_status = "error" if not is_opt_in else "warn"
            if not is_opt_in:
                any_prof_err = True
        profiles_diag[prof_name] = {
            "status": p_status,
            "tier": str(getattr(spec, "tier", "S")),
            "opt_in": is_opt_in,
            "core_family": spec.core_family,
            "model_dir_name": spec.model_dir_name,
            "num_layers": spec.num_layers,
            "preferred_device": str(getattr(spec, "preferred_device", "NPU")),
            "min_vram_gb": float(getattr(spec, "min_vram_gb", 0.0)),
            "xml_exists": xml_ok,
            "bin_exists": bin_ok,
            "ntfs_readable": acl_ok,
            "triage_manifest_exists": triage_ok,
            "blob_cache_present": blob_count > 0,
        }

    if any_prof_err:
        dual_status = "error"
    elif any_prof_warn or blob_count == 0:
        dual_status = "warn"
    else:
        dual_status = "ok"
    opt_suffix = f" · Tier-M {opt_in_ready} 件導入済" if opt_in_ready > 0 else ""
    check_models = {
        "status": dual_status,
        "profiles": profiles_diag,
        "blob_cache_count": blob_count,
        "blob_cache_present": blob_count > 0,
        "ov_cache_dir_display": str(cache_dir),
        "summary": f"公式デュアルコア {req_ok}/{req_total} 正常 (NTFS ACL 可読){opt_suffix} · .blob キャッシュ {blob_count} 件",
    }

    # 3. ModShelf & Crystallized Vault
    shelf_count = int(shelf_st.get("shelf_mod_count", 0))
    quar_count = int(len(shelf_st.get("quarantined") or []))
    pinned_count = int(len(shelf_st.get("pinned") or []))
    auto_count = int(len(shelf_st.get("auto_paged") or []))
    dual_lora_count = _count_dual_core_lora_mods(runtime)
    vault_mounted, vault_writable = _check_vault_writable(runtime, repo_root)
    vault_chunks = int(len(vault_info.get("chunks") or []))

    if quar_count > 0:
        mods_status = "warn"
    elif not vault_writable:
        mods_status = "warn"
    else:
        mods_status = "ok"
    check_mods = {
        "status": mods_status,
        "shelf_mod_count": shelf_count,
        "pinned_count": pinned_count,
        "auto_paged_count": auto_count,
        "quarantined_count": quar_count,
        "dual_core_lora_mod_count": dual_lora_count,
        "vault_mounted": vault_mounted,
        "vault_writable": vault_writable,
        "vault_chunk_count": vault_chunks,
        "summary": (
            f"純粋データ Mod {shelf_count} 件 (Dual-Core LoRA {dual_lora_count} 件 / 検疫 {quar_count} 件) · "
            f"Vault {'書込可' if vault_writable else '要確認'} ({vault_chunks} chunks)"
        ),
    }

    # 4. Upstream Worker & Privacy (Tier3PIIScrubber)
    raw_upstream_url = str(getattr(runtime, "_gateway_config", None).upstream_url or "") if getattr(runtime, "_gateway_config", None) else str(gw_cfg.get("upstream_url") or "")
    configured = bool(raw_upstream_url.strip())
    probe = _probe_upstream_fast(raw_upstream_url, timeout_sec=probe_timeout_sec) if configured else {
        "reachable": None,
        "probe_latency_ms": None,
        "http_status": None,
    }
    display_url = scrub_pii_text(raw_upstream_url, repo_root=repo_root) if configured else "none (0-Net Local Mode)"
    if not configured:
        up_status = "ok"
        up_summary = "ローカル完結 (0-Net) · Tier3PIIScrubber 待機中"
    elif probe["reachable"]:
        up_status = "ok"
        up_summary = f"上位ワーカー疎通 OK ({probe['probe_latency_ms']} ms) · {display_url}"
    else:
        up_status = "warn"
        up_summary = f"上位ワーカー応答なし ({display_url}) — ローカル NPU で継続動作"

    check_upstream = {
        "status": up_status,
        "configured": configured,
        "display_url": display_url,
        "upstream_model": str(gw_cfg.get("upstream_model") or ""),
        "upstream_tier": int(gw_cfg.get("upstream_tier", 3)),
        "reachable": probe["reachable"],
        "probe_latency_ms": probe["probe_latency_ms"],
        "pii_scrubber_active": True,
        "force_pii_scrub": bool(gw_cfg.get("force_pii_scrub", False)),
        "direct_delegate": bool(gw_cfg.get("direct_delegate", False)),
        "tools_triage_mode": str(gw_cfg.get("tools_triage_mode", "strict_passthrough")),
        "summary": up_summary,
    }

    # 5. Agent & SDK Integrations (NEVER reads Hermes default / cloud-dev secrets!)
    h_dir = Path(hermes_dir).resolve() if hermes_dir is not None else _resolve_default_hermes_dir()
    hermes_engram_cfg = h_dir / "profiles" / "engram-local" / "config.yaml"
    hermes_ok = hermes_engram_cfg.is_file()
    godot_ok = (repo_root / "sdk" / "godot_csharp" / "EngramKernelClient.cs").is_file()
    skill_ok = (repo_root / ".agents" / "skills" / "aimod-studio" / "SKILL.md").is_file()
    colab_ok = (repo_root / "notebooks" / "Stage15_Aimod_Mod_Studio_Colab.ipynb").is_file()

    if hermes_ok and godot_ok and skill_ok:
        ag_status = "ok"
    else:
        ag_status = "warn"
    check_agents = {
        "status": ag_status,
        "hermes_engram_local_exists": hermes_ok,
        "godot_csharp_sdk_exists": godot_ok,
        "aimod_studio_skill_exists": skill_ok,
        "colab_notebook_exists": colab_ok,
        "summary": (
            f"Hermes engram-local: {'済' if hermes_ok else '未設定'} · "
            f"Godot C# SDK: {'OK' if godot_ok else '欠損'} · "
            f"aimod-studio Skill: {'OK' if skill_ok else '欠損'}"
        ),
    }

    # 6. Auto-Game Watcher Summary
    ag_cfg = runtime.get_auto_game_config() if hasattr(runtime, "get_auto_game_config") else {
        "enabled": False,
        "detected_games": [],
        "auto_switched_active": False,
        "manual_override_active": False,
        "watch_patterns": [],
        "enter_polls": 2,
        "exit_cooldown_polls": 3,
    }
    check_auto_game = {
        "status": "ok",
        "enabled": bool(ag_cfg.get("enabled", False)),
        "detected_games": list(ag_cfg.get("detected_games") or []),
        "auto_switched_active": bool(ag_cfg.get("auto_switched_active", False)),
        "manual_override_active": bool(ag_cfg.get("manual_override_active", False)),
        "watch_patterns": list(ag_cfg.get("watch_patterns") or []),
        "enter_polls": int(ag_cfg.get("enter_polls", 2)),
        "exit_cooldown_polls": int(ag_cfg.get("exit_cooldown_polls", 3)),
        "summary": (
            f"Auto-Game 監視: {'ON' if ag_cfg.get('enabled') else 'OFF (既定安全)'} · "
            f"検知中: {', '.join(ag_cfg.get('detected_games') or []) or 'なし'}"
        ),
    }

    core_statuses = [
        check_npu["status"],
        check_models["status"],
        check_mods["status"],
        check_upstream["status"],
        check_agents["status"],
    ]
    if "error" in core_statuses:
        overall = "action_needed"
    elif "warn" in core_statuses:
        overall = "degraded"
    else:
        overall = "healthy"

    snippets = build_onboarding_snippets(
        port=daemon_port,
        model_id=str(st.get("model_id") or "qwen3-1.7b-52k-triage-v2-int4-ov"),
    )

    result = {
        "status": "ok",
        "overall_status": overall,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "device_info": dict(dev_info),
        "checks": {
            "npu_silicon": check_npu,
            "dual_core_models": check_models,
            "mods_and_vault": check_mods,
            "upstream_and_privacy": check_upstream,
            "agent_integrations": check_agents,
            "auto_game_watcher": check_auto_game,
        },
        "snippets": snippets,
    }
    return scrub_pii_obj(result, repo_root=repo_root)


def run_setup_doctor_action(
    runtime: Any,
    *,
    action: str,
    dry_run: bool = False,
    repo_root: Path = REPO_ROOT,
    hermes_dir: Path | None = None,
    daemon_port: int = 18080,
) -> dict[str, Any]:
    """Execute a safe, non-destructive Setup Doctor action (`rescan_shelf` or `ensure_hermes_profile`)."""
    t0 = time.perf_counter()
    act = str(action or "").strip().lower()

    if act == "rescan_shelf":
        shelf_res = runtime.configure_shelf(rescan=True)
        out = {
            "status": "ok",
            "action": "rescan_shelf",
            "shelf_mod_count": int(shelf_res.get("shelf_mod_count", 0)),
            "pinned_count": len(shelf_res.get("pinned") or []),
            "auto_paged_count": len(shelf_res.get("auto_paged") or []),
            "quarantined_count": len(shelf_res.get("quarantined") or []),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return scrub_pii_obj(out, repo_root=repo_root)

    if act == "ensure_hermes_profile":
        from scripts.setup_hermes_dogfood import (
            render_hermes_engram_local_yaml,
            sha256_file_if_exists,
        )

        h_dir = Path(hermes_dir).resolve() if hermes_dir is not None else _resolve_default_hermes_dir()
        protected_default = h_dir / "config.yaml"
        protected_cloud = h_dir / "profiles" / "cloud-dev" / "config.yaml"
        pre_default_sha = sha256_file_if_exists(protected_default)
        pre_cloud_sha = sha256_file_if_exists(protected_cloud)

        target_cfg = h_dir / "profiles" / "engram-local" / "config.yaml"
        existed_before = target_cfg.is_file()

        st = runtime.get_status()
        local_model_id = str(st.get("model_id") or "qwen3-1.7b-52k-triage-v2-int4-ov")
        daemon_base = f"http://127.0.0.1:{int(daemon_port)}"
        py_exe = (repo_root / "poc" / ".venv" / "Scripts" / "python.exe").resolve()
        ek_cli_py = (repo_root / "poc" / "ek_cli.py").resolve()
        yaml_text = render_hermes_engram_local_yaml(
            gateway_base_v1=f"{daemon_base}/v1",
            local_model_id=local_model_id,
            context_length=32768,
            python_exe=py_exe,
            ek_cli_py=ek_cli_py,
            daemon_url=daemon_base,
        )

        written = False
        if not dry_run:
            target_cfg.parent.mkdir(parents=True, exist_ok=True)
            target_cfg.write_text(yaml_text, encoding="utf-8")
            written = True

        post_default_sha = sha256_file_if_exists(protected_default)
        post_cloud_sha = sha256_file_if_exists(protected_cloud)
        assert pre_default_sha == post_default_sha, "Protected Hermes default config.yaml mutated!"
        assert pre_cloud_sha == post_cloud_sha, "Protected Hermes cloud-dev config.yaml mutated!"

        out = {
            "status": "ok",
            "action": "ensure_hermes_profile",
            "dry_run": bool(dry_run),
            "existed_before": existed_before,
            "written": written,
            "profile_exists": target_cfg.is_file(),
            "profile_path_display": str(target_cfg),
            "protected_profiles_unchanged": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return scrub_pii_obj(out, repo_root=repo_root)

    raise ValueError(f"Unsupported doctor action {action!r}; expected 'rescan_shelf' or 'ensure_hermes_profile'")
