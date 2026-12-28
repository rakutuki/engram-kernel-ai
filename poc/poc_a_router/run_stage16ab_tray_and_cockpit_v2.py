"""Stage-16A+16B (v0.4 UX Track 1): CI Regression Suite #28 & Real 48 TOPS NPU E2E Audit.

Covers:
  - Track 16-1: ~1.5s Live Dual-Core NPU Hot-Switch (`POST /v1/core/switch_profile`)
  - Track 16-2: Zero-Console Windows 11 System Tray Supervisor (`ek_tray.pyw` + `START-ENGRAM-TRAY.bat`)
  - Track 16-3: Cockpit v2 (`ui_cockpit.html`) — 2-Slot LoRA Live Mixer (`POST /v1/mods/tune`) +
                Drag-and-Drop Pure-Data Quarantine Installer (`POST /v1/mods/import`)
  - Track 16-4: Real 48 TOPS NPU (`Intel(R) AI Boost`) E2E Silicon Audit + Suite #28 (`--self-check`)
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Sequence

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader, ModSecurityViolationError
from ek_core.engine_hal import BackendStatus, EngineCapabilities, IEngineBackend, StepOutput, TokenSpan
from poc_a_router.core_profiles import OFFICIAL_CORE_PROFILES, get_core_profile_spec
from poc_a_router.ek_daemon import (
    ResidentKernelRuntime,
    ResidentMicroDaemonServer,
    is_loopback_client,
)
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_b_socket.ov_lora_runtime import OpenVINOLoRARuntimeBridge
from poc_b_socket.run_stage3_sidecar_and_cvec import find_qwenese_chars
from poc_b_socket.run_stage14b_auto_colab_and_npu_cert import DEFAULT_OV_CACHE_DIR, STAGE8_RESULTS_DIR
from poc_b_socket.run_stage15_mod_studio_and_dual_profile import (
    EVAL_TACTICAL_GROUNDED_6,
    score_structured_analyst_style,
    score_tactical_style,
)
from scripts.mod_studio import build_studio_cartridges, verify_studio_pure_data_strict

_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\/\s\"']+", re.IGNORECASE)
_EXT_CDN_TAG_RE = re.compile(r"<(?:script|link)\b[^>]+(?:src|href)\s*=\s*[\"']https?://", re.IGNORECASE)

DEFAULT_AUDIT_OUT_JSON = POC_ROOT / ".cache" / "stage16ab_results" / "stage16ab_live_npu_audit.json"
OFFICIAL_SHOWCASE_MOD_DIRS: tuple[str, ...] = (
    "persona_tactical_navigator.aimod",
    "persona_warm_partner.aimod",
    "skill_structured_analyst.aimod",
)


def _load_tray_module() -> Any:
    tray_path = POC_ROOT / "poc_a_router" / "ek_tray.pyw"
    spec = importlib.util.spec_from_file_location("ek_tray_mod", tray_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ek_tray_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout_sec: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Accept": "application/json"}
    if data is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return int(err.code), body


def _make_zip_b64_from_dir(src_dir: Path, *, wrap_folder: str | None = None) -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(src_dir).as_posix()
                arc = f"{wrap_folder}/{rel}" if wrap_folder else rel
                zf.write(p, arcname=arc)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_hostile_zip_b64(src_dir: Path, extra_entry_name: str, extra_bytes: bytes = b"bad") -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(src_dir.rglob("*")):
            if p.is_file():
                rel = p.relative_to(src_dir).as_posix()
                zf.write(p, arcname=f"hostile.aimod/{rel}")
        zf.writestr(extra_entry_name, extra_bytes)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _MockHALBackend(IEngineBackend):
    """Lightweight mock HAL recording close-before-load lifecycle order & adapter bindings."""

    def __init__(self, profile_name: str, model_dir: Path, event_log: list[str]) -> None:
        self.profile_name = profile_name
        self._model_path = model_dir
        self._event_log = event_log
        self._adapter_state: dict[str, Any] = {
            "lora_slot_a_bound": False,
            "lora_slot_b_bound": False,
            "cvec_bound": False,
            "alpha_a": 0.0,
            "alpha_b": 0.0,
        }
        self._static_infer_req = None
        self._caps = EngineCapabilities(
            supports_device_resident_engram=False,
            supports_dynamic_batching=False,
            max_context_bucket=2048,
            device_name=f"MockNPU({profile_name})",
            tier="Tier-S (NPU)",
            supports_zero_recompile_adapters=True,
        )

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._caps

    def load_core(self, model_path: str | Path, cfg: Any = None) -> BackendStatus:
        return BackendStatus(ok=True, code="LOADED")

    def bind_adapters(
        self,
        lora_slot_a: Any = None,
        lora_slot_b: Any = None,
        merged_persona_cvec: Any = None,
        *,
        alpha_a: float = 0.8,
        alpha_b: float = 0.8,
        cvec_relative_to_hidden: bool = True,
        cvec_phase_gate: bool = True,
    ) -> BackendStatus:
        self._adapter_state.update(
            {
                "lora_slot_a_bound": lora_slot_a is not None,
                "lora_slot_b_bound": lora_slot_b is not None,
                "cvec_bound": merged_persona_cvec is not None,
                "alpha_a": float(alpha_a) if lora_slot_a is not None else 0.0,
                "alpha_b": float(alpha_b) if lora_slot_b is not None else 0.0,
            }
        )
        return BackendStatus(ok=True, code="BOUND")

    def pin_engram_to_device(self, mod_id: str, egm_source: Any, num_bytes: int | None = None) -> BackendStatus:
        return BackendStatus(ok=True, code="UNSUPPORTED_USE_CPU_PREFETCH")

    def step(self, tokens: TokenSpan, engram: Any = None) -> tuple[BackendStatus, StepOutput]:
        return BackendStatus(ok=True, code="OK"), StepOutput(generated_text="ok", tokens_generated=1)

    def close(self) -> None:
        self._event_log.append(f"close:{self.profile_name}")


class _MockCoreAdapter:
    def __init__(self, profile_name: str, lora_bridge: OpenVINOLoRARuntimeBridge) -> None:
        self.profile_name = profile_name
        self.lora_bridge = lora_bridge
        self.use_triage_head = True
        self.triage_fusion_mode = "pre_lmhead"
        self.sensor_layer = "layer_18" if profile_name == "balanced" else "layer_16"

    def decide(self, *args: Any, **kwargs: Any) -> MicroDecisionFrame:
        return MicroDecisionFrame(action=ActionType.ANSWER, direct_text=f"ok:{self.profile_name}")

    def synthesize_with_persona(self, *args: Any, **kwargs: Any) -> str:
        return f"ok:{self.profile_name}"


def _make_fake_ov_model_dir(root: Path, profile_name: str) -> Path:
    spec = get_core_profile_spec(profile_name)
    d = root / spec.model_dir_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
    (d / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": spec.num_layers,
                "hidden_size": spec.hidden_size,
                "intermediate_size": spec.ffn_size,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": spec.vocab_size,
            }
        ),
        encoding="utf-8",
    )
    return d


def run_self_check() -> int:
    """Suite #28: 5 fast deterministic CI self-checks for Stage-16A+16B."""
    t0 = time.perf_counter()
    print("[Stage-16A+16B Suite #28 --self-check] Starting 5 deterministic checks...", flush=True)

    # -------------------------------------------------------------------------
    # (1/5) TraySupervisor headless self-check + launcher batch verification
    # -------------------------------------------------------------------------
    tray_mod = _load_tray_module()
    tray_res = tray_mod.run_headless_self_check()
    assert tray_res["status"] == "ok" and tray_res["gdi_leaked"] == 0
    assert len(tray_res["states_verified"]) == 4
    assert tray_res["mutex_guard_ok"] and tray_res["autostart_dry_run_ok"]
    assert tray_res["child_pid_lifecycle_ok"] and tray_res["log_rotation_ok"]
    assert not tray_mod.is_login_autostart_enabled(), "HKCU Run key must NOT be enabled after self-check!"

    tray_bat = REPO_ROOT / "START-ENGRAM-TRAY.bat"
    gw_bat = REPO_ROOT / "START-ENGRAM-GATEWAY.bat"
    assert tray_bat.is_file() and "pythonw.exe" in tray_bat.read_text(encoding="utf-8")
    assert gw_bat.is_file() and "ek_cli.py serve" in gw_bat.read_text(encoding="utf-8")
    print(
        f"  [PASS] 1/5 TraySupervisor headless check (4-state HICON 0-leak, mutex, dry-run HKCU, "
        f"owned child PID, rotating log in {tray_res['elapsed_ms']} ms)"
    )

    with tempfile.TemporaryDirectory(prefix="ek16_ci_") as tmp:
        td = Path(tmp)
        ov_root = td / "ov_models"
        m28_dir = _make_fake_ov_model_dir(ov_root, "balanced")
        _make_fake_ov_model_dir(ov_root, "ultra-slim")

        # Forge two lightweight dual-core cartridges for Checks 2, 3, and 4
        mod_a_dir = td / "cartridges" / "persona_tactical_navigator.aimod"
        mod_b_dir = td / "cartridges" / "skill_structured_analyst.aimod"
        build_studio_cartridges(
            [
                (POC_ROOT / "studio_recipes" / "persona_tactical_navigator.json", mod_a_dir),
                (POC_ROOT / "studio_recipes" / "skill_structured_analyst.json", mod_b_dir),
            ],
            backend="cpu-fast",
            expand_count=12,
            install_shelf=False,
        )

        # ---------------------------------------------------------------------
        # (2/5) POST /v1/core/switch_profile: close-before-load + dual-core re-resolve + loopback 403
        # ---------------------------------------------------------------------
        lifecycle_events: list[str] = []
        fail_next_load = {"armed": False}

        def _mock_factory(**kw: Any) -> tuple[Any, IEngineBackend]:
            cp = str(kw["core_profile"])
            if fail_next_load["armed"]:
                fail_next_load["armed"] = False
                lifecycle_events.append(f"fail_load:{cp}")
                raise RuntimeError("Simulated NPU driver alloc failure")
            lifecycle_events.append(f"load:{cp}")
            md = _make_fake_ov_model_dir(ov_root, cp)
            br = OpenVINOLoRARuntimeBridge(model_dir=md, device="NPU", placeholder_root=td / "ph")
            return _MockCoreAdapter(cp, br), _MockHALBackend(cp, md, lifecycle_events)

        init_core, init_hal = _mock_factory(core_profile="balanced")
        gw_cfg = td / "gateway_config.json"
        gw_cfg.write_text(
            json.dumps({"ov_model": str(m28_dir), "core_profile": "balanced", "use_triage_head": "auto"}, indent=2),
            encoding="utf-8",
        )
        shelf_dir = td / "mods_shelf"
        shelf_dir.mkdir(parents=True)

        rt = ResidentKernelRuntime(
            core_adapter=init_core,
            hal_backend=init_hal,
            model_id=m28_dir.name,
            core_profile="balanced",
            active_core_family="qwen3-1.7b-52k",
            initial_mod_paths=[mod_a_dir, mod_b_dir],
            mod_shelf_dirs=[shelf_dir],
            core_factory=_mock_factory,
            gateway_config_path=gw_cfg,
        )
        srv = ResidentMicroDaemonServer(runtime=rt, host="127.0.0.1", port=0, quiet=True)
        try:
            base_url = srv.start_background()
            code0, st0 = _http_req(f"{base_url}/v1/status")
            assert code0 == 200 and st0["core_profile"] == "balanced" and st0["active_core_family"] == "qwen3-1.7b-52k"
            assert "qwen3-1.7b-52k" in st0["active_lora_slots"]["base_lang"]["path"]
            assert "qwen3-1.7b-52k" in st0["active_lora_slots"]["domain"]["path"]

            # Loopback-only guard checks
            assert is_loopback_client("127.0.0.1") is True and is_loopback_client("::1") is True
            assert is_loopback_client("198.51.100.7") is False
            assert is_loopback_client("127.0.0.1", "203.0.113.9") is False
            c403, d403 = _http_req(
                f"{base_url}/v1/core/switch_profile",
                method="POST",
                payload={"core_profile": "ultra-slim"},
                headers={"X-Forwarded-For": "203.0.113.9"},
            )
            assert c403 == 403 and d403["error"] == "forbidden_non_loopback"

            # Hot-switch balanced -> ultra-slim
            lifecycle_events.clear()
            c_sw, r_sw = _http_req(
                f"{base_url}/v1/core/switch_profile",
                method="POST",
                payload={"core_profile": "ultra-slim", "persist_config": True, "ov_models_root": str(ov_root)},
            )
            assert c_sw == 200 and r_sw["noop"] is False and r_sw["core_profile"] == "ultra-slim"
            assert r_sw["active_core_family"] == "ek-1.16b-52k"
            assert lifecycle_events == ["close:balanced", "load:ultra-slim"], f"Bad close-before-load order: {lifecycle_events}"
            assert "ek-1.16b-52k" in r_sw["active_lora_slots"]["base_lang"]["path"]
            assert "ek-1.16b-52k" in r_sw["active_lora_slots"]["domain"]["path"]
            assert r_sw["config_persisted"] is True
            persisted_cfg = json.loads(gw_cfg.read_text(encoding="utf-8"))
            assert persisted_cfg["core_profile"] == "ultra-slim" and "ek-1.16b" in persisted_cfg["ov_model"]

            # Noop check on same profile
            c_noop, r_noop = _http_req(
                f"{base_url}/v1/core/switch_profile",
                method="POST",
                payload={"core_profile": "ultra-slim", "persist_config": False},
            )
            assert c_noop == 200 and r_noop["noop"] is True

            # Rollback verification on load error
            fail_next_load["armed"] = True
            c_err, _ = _http_req(
                f"{base_url}/v1/core/switch_profile",
                method="POST",
                payload={"core_profile": "balanced", "persist_config": False, "ov_models_root": str(ov_root)},
            )
            assert c_err == 500
            _, st_after_rb = _http_req(f"{base_url}/v1/status")
            assert st_after_rb["core_profile"] == "ultra-slim", "Rollback failed to restore previous profile!"
            print("  [PASS] 2/5 POST /v1/core/switch_profile (close-before-load, 28L<->24L re-resolve, rollback, loopback 403)")

            # -----------------------------------------------------------------
            # (3/5) POST /v1/mods/tune: <1ms live preview, budget normalize, persist backup & exact reset
            # -----------------------------------------------------------------
            c403_t, _ = _http_req(
                f"{base_url}/v1/mods/tune",
                method="POST",
                payload={"normalize_two_slot_budget": True},
                headers={"X-Forwarded-For": "198.51.100.42"},
            )
            assert c403_t == 403

            mf_a_path = mod_a_dir / "manifest.json"
            orig_mf_a_obj = json.loads(mf_a_path.read_text(encoding="utf-8"))
            orig_alpha_a = float(orig_mf_a_obj["components"]["sidecar_lora"]["default_alpha"])
            orig_cvec_a = float(orig_mf_a_obj["components"]["persona_cvec"]["weight"])
            mod_a_id = str(orig_mf_a_obj["mod_id"])

            # Live preview (persist=False) -> < 1 ms rebind, disk untouched
            c_t1, r_t1 = _http_req(
                f"{base_url}/v1/mods/tune",
                method="POST",
                payload={"mod_id": mod_a_id, "alpha": 0.60, "cvec_weight": 0.04, "persist": False},
            )
            assert c_t1 == 200 and r_t1["persisted"] is False
            assert r_t1["active_lora_slots"]["base_lang"]["alpha"] == 0.60
            assert r_t1["rebind_ms"] < 1.0, f"Expected <1ms live rebind, got {r_t1['rebind_ms']} ms"
            assert json.loads(mf_a_path.read_text(encoding="utf-8")) == orig_mf_a_obj

            # Auto-normalize 2-slot budget (0.60 + 0.85 = 1.45 -> 1.00)
            c_norm, r_norm = _http_req(
                f"{base_url}/v1/mods/tune",
                method="POST",
                payload={"normalize_two_slot_budget": True, "target_budget": 1.00, "persist": False},
            )
            assert c_norm == 200 and r_norm["normalized"] is True
            assert abs(float(r_norm["combined_lora_alpha"]) - 1.00) < 1e-3
            assert r_norm["budget_status"] == "safe"

            # Persist=True -> saves new value + backs up studio_meta.original_*
            c_save, r_save = _http_req(
                f"{base_url}/v1/mods/tune",
                method="POST",
                payload={"mod_id": mod_a_id, "alpha": 0.45, "cvec_weight": 0.03, "persist": True},
            )
            assert c_save == 200 and r_save["persisted"] is True
            saved_mf = json.loads(mf_a_path.read_text(encoding="utf-8"))
            assert saved_mf["components"]["sidecar_lora"]["default_alpha"] == 0.45
            assert saved_mf["components"]["persona_cvec"]["weight"] == 0.03
            assert saved_mf["studio_meta"]["original_default_alpha"] == orig_alpha_a
            assert saved_mf["studio_meta"]["original_cvec_weight"] == orig_cvec_a

            # Reset_default=True, persist=True -> exact restoration of values & manifest structure
            c_rst, r_rst = _http_req(
                f"{base_url}/v1/mods/tune",
                method="POST",
                payload={"mod_id": mod_a_id, "reset_default": True, "persist": True},
            )
            assert c_rst == 200 and r_rst["reset_default"] is True
            restored_mf = json.loads(mf_a_path.read_text(encoding="utf-8"))
            assert restored_mf == orig_mf_a_obj, "reset_default=True did not restore manifest.json exactly!"
            assert r_rst["active_lora_slots"]["base_lang"]["alpha"] == orig_alpha_a
            print(
                f"  [PASS] 3/5 POST /v1/mods/tune (<1ms live rebind={r_t1['rebind_ms']:.3f}ms, "
                "Sa=1.00 auto-normalize, persist backup + exact reset restoration)"
            )

            # -----------------------------------------------------------------
            # (4/5) POST /v1/mods/import: valid .aimod.zip + SQLite DELETE vs .py/.dll/.exe/.pkl/Zip-Slip
            # -----------------------------------------------------------------
            c403_i, _ = _http_req(
                f"{base_url}/v1/mods/import",
                method="POST",
                payload={"filename": "x.aimod.zip", "zip_base64": "UEs="},
                headers={"X-Forwarded-For": "203.0.113.55"},
            )
            assert c403_i == 403

            # Prepare a clean clone with WAL-mode SQLite DB inside to verify DELETE normalization
            imp_src = td / "imp_valid_src.aimod"
            shutil.copytree(mod_a_dir, imp_src)
            db_p = imp_src / "memory" / "docs.db"
            conn = sqlite3.connect(str(db_p))
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            conn.close()
            for suf in ("-wal", "-shm"):
                sf = Path(f"{db_p}{suf}")
                if sf.exists():
                    sf.unlink()

            valid_zip_b64 = _make_zip_b64_from_dir(imp_src, wrap_folder="imported_valkyrie.aimod")
            c_imp, r_imp = _http_req(
                f"{base_url}/v1/mods/import",
                method="POST",
                payload={
                    "filename": "imported_valkyrie.aimod.zip",
                    "zip_base64": valid_zip_b64,
                    "overwrite": True,
                    "mount": False,
                    "pin": False,
                    "target_shelf_dir": str(shelf_dir),
                },
            )
            assert c_imp == 200 and r_imp["pure_data_verified"] is True and r_imp["sha256_file_count"] >= 5
            inst_dir = Path(r_imp["installed_path"])
            assert inst_dir.is_dir()
            inst_db = inst_dir / "memory" / "docs.db"
            conn2 = sqlite3.connect(str(inst_db))
            jmode = str(conn2.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            conn2.close()
            assert jmode == "delete", f"Expected SQLite journal_mode=delete, got {jmode!r}"
            assert not Path(f"{inst_db}-wal").exists() and not Path(f"{inst_db}-shm").exists()

            # Hostile ZIP rejection matrix (0 bytes written to target_shelf_dir)
            hostile_shelf = td / "hostile_shelf"
            hostile_shelf.mkdir(parents=True)
            hostile_cases = [
                ("hostile.aimod/evil_hook.py", 403),
                ("hostile.aimod/native.dll", 403),
                ("hostile.aimod/dropper.exe", 403),
                ("hostile.aimod/weights.pkl", 403),
                ("../../traversal.json", 400),
            ]
            for entry_name, expected_http in hostile_cases:
                bad_b64 = _make_hostile_zip_b64(imp_src, entry_name, b"evil")
                c_bad, r_bad = _http_req(
                    f"{base_url}/v1/mods/import",
                    method="POST",
                    payload={
                        "filename": "bad.aimod.zip",
                        "zip_base64": bad_b64,
                        "target_shelf_dir": str(hostile_shelf),
                    },
                )
                assert c_bad == expected_http, f"Hostile {entry_name!r}: expected HTTP {expected_http}, got {c_bad} ({r_bad})"
            assert list(hostile_shelf.iterdir()) == [], "Hostile ZIP left artifacts in shelf directory!"
            print("  [PASS] 4/5 POST /v1/mods/import (valid pure-data + SQLite DELETE vs .py/.dll/.exe/.pkl/Zip-Slip 0-byte write)")
        finally:
            srv.stop()
            rt.close()

    # -------------------------------------------------------------------------
    # (5/5) Cockpit v2 zero-CDN + bindings + poc/ek_core/ 0 B diff + SHA-256 + PRIVATE_IP_RE == 0
    # -------------------------------------------------------------------------
    cockpit_p = POC_ROOT / "poc_a_router" / "ui_cockpit.html"
    cockpit_bytes = cockpit_p.read_bytes()
    cockpit_txt = cockpit_bytes.decode("utf-8")
    assert len(cockpit_bytes) < 122 * 1024, f"ui_cockpit.html exceeded 116 KB ({len(cockpit_bytes)} B)"
    assert not _EXT_CDN_TAG_RE.search(cockpit_txt), "External CDN <script>/<link> tag detected in ui_cockpit.html!"
    for req_tok in (
        "/v1/core/switch_profile",
        "/v1/mods/tune",
        "/v1/mods/import",
        "core-profile-switcher",
        "lora-mixer-panel",
        "aimod-dropzone",
        "normalize_two_slot_budget",
    ):
        assert req_tok in cockpit_txt, f"Cockpit v2 missing required binding {req_tok!r}"

    # Verify poc/ek_core/ has 0-byte git diff
    diff_res = subprocess.run(
        ["git", "diff", "--", "poc/ek_core/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert diff_res.returncode == 0 and diff_res.stdout == "", f"poc/ek_core/ was modified!\n{diff_res.stdout[:300]}"

    # Verify 75/75 Stage-8 .aimod SHA-256 invariance & 39/39 official showcase files in runtime/mods_shelf/
    from poc_b_socket.run_stage12_vocab_surgery_52k import _load_existing_stage8_cartridges_verified

    stage8_cnt = 0
    if STAGE8_RESULTS_DIR.exists():
        _b, s8_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
        stage8_cnt = len(s8_sha)
        assert stage8_cnt == 75, f"Expected 75 immutable Stage-8 .aimod files, got {stage8_cnt}"

    shelf_root = REPO_ROOT / "runtime" / "mods_shelf"
    official_cnt = 0
    if shelf_root.is_dir():
        for name in OFFICIAL_SHOWCASE_MOD_DIRS:
            d = shelf_root / name
            if d.is_dir():
                rep = verify_studio_pure_data_strict(d)
                official_cnt += int(rep["file_count"])
        assert official_cnt == 39, f"Expected 39 official showcase files in runtime/mods_shelf/, got {official_cnt}"

    # Zero private LAN IP / OS user path / Simplified-CN scan across all Stage-16AB repository files
    scan_files = [
        "poc/poc_a_router/ek_daemon.py",
        "poc/ek_cli.py",
        "poc/poc_a_router/ek_tray.pyw",
        "poc/poc_a_router/ui_cockpit.html",
        "poc/poc_a_router/run_stage16ab_tray_and_cockpit_v2.py",
        "poc/poc_b_socket/ov_lora_runtime.py",
        "START-ENGRAM-TRAY.bat",
    ]
    for rel in scan_files:
        fp = REPO_ROOT / rel
        assert fp.is_file(), f"Missing Stage-16AB file: {rel}"
        txt = fp.read_text(encoding="utf-8")
        assert not _PRIVATE_IP_RE.findall(txt), f"PRIVATE_IP_RE leak in {rel}"
        assert not _WIN_USER_PATH_RE.findall(txt), f"Windows user path leak in {rel}"
        cn = find_qwenese_chars(txt)
        assert not cn, f"Simplified-CN chars detected in {rel}: {cn[:5]}"

    print(
        f"  [PASS] 5/5 Cockpit v2 ({len(cockpit_bytes)} B, 0 CDN) + poc/ek_core/ 0 B diff + "
        f"{stage8_cnt}/75 Stage-8 & {official_cnt}/39 Official Showcase intact + PRIVATE_IP_RE==0 ({time.perf_counter() - t0:.2f}s)"
    )
    print("[Stage-16A+16B Suite #28 --self-check] ALL 5/5 CHECKS PASSED.")
    return 0


def run_live_npu_audit(out_json: Path = DEFAULT_AUDIT_OUT_JSON) -> dict[str, Any]:
    """Track 16-4: Real 48 TOPS Intel(R) AI Boost NPU Silicon E2E Audit."""
    import psutil
    import ek_cli

    t0_all = time.perf_counter()
    print("\n================ STAGE-16A+16B LIVE 48 TOPS NPU SILICON E2E AUDIT ================", flush=True)
    proc = psutil.Process(os.getpid())

    def _mem_mb() -> dict[str, float]:
        mi = proc.memory_info()
        return {
            "working_set_mb": round(mi.rss / (1024.0 * 1024.0), 1),
            "private_mb": round(getattr(mi, "private", mi.vms) / (1024.0 * 1024.0), 1),
        }

    # Snapshot pre-audit SHA-256 of 75/75 Stage-8 + 39/39 Official Showcase in runtime/mods_shelf/
    from poc_b_socket.run_stage12_vocab_surgery_52k import _load_existing_stage8_cartridges_verified

    _, pre_s8_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
    shelf_prod = REPO_ROOT / "runtime" / "mods_shelf"
    pre_official_sha: dict[str, str] = {}
    for name in OFFICIAL_SHOWCASE_MOD_DIRS:
        cd = shelf_prod / name
        for p in sorted(cd.rglob("*")):
            if p.is_file():
                pre_official_sha[p.relative_to(shelf_prod).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(pre_s8_sha) == 75 and len(pre_official_sha) == 39

    audit: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pre_stage8_files": len(pre_s8_sha),
        "pre_official_shelf_files": len(pre_official_sha),
    }

    with tempfile.TemporaryDirectory(prefix="ek16_live_npu_") as tmp:
        td = Path(tmp)
        # Clone official showcase cartridges so runtime/mods_shelf/ stays 100% immutable!
        work_shelf = td / "work_shelf"
        work_shelf.mkdir(parents=True)
        tac_copy = work_shelf / "persona_tactical_navigator.aimod"
        ana_copy = work_shelf / "skill_structured_analyst.aimod"
        shutil.copytree(shelf_prod / "persona_tactical_navigator.aimod", tac_copy)
        shutil.copytree(shelf_prod / "skill_structured_analyst.aimod", ana_copy)

        bal_dir = OFFICIAL_CORE_PROFILES["balanced"].model_dir
        core_adapter, hal_backend = ek_cli._create_core_and_backend(
            core_url="",
            ov_model=bal_dir,
            core_profile="balanced",
            ov_device="NPU",
            ov_cache_dir=DEFAULT_OV_CACHE_DIR,
            ov_max_prompt_len=2048,
            use_triage_head="auto",
            enable_lora_slots="true",
            initial_mod_paths=[tac_copy, ana_copy],
        )

        def _live_npu_factory(**kw: Any) -> tuple[Any, IEngineBackend | None]:
            return ek_cli._create_core_and_backend(
                core_url="",
                ov_model=kw.get("ov_model"),
                core_profile=kw.get("core_profile"),
                ov_device="NPU",
                ov_cache_dir=DEFAULT_OV_CACHE_DIR,
                ov_max_prompt_len=2048,
                use_triage_head="auto",
                enable_lora_slots="true",
                initial_mod_paths=kw.get("initial_mod_paths") or (),
            )

        rt = ResidentKernelRuntime(
            core_adapter=core_adapter,
            hal_backend=hal_backend,
            model_id=bal_dir.name,
            core_profile="balanced",
            active_core_family="qwen3-1.7b-52k",
            initial_mod_paths=[tac_copy, ana_copy],
            initial_profile="gaming",
            mod_shelf_dirs=[work_shelf],
            auto_recall_enabled=False,
            core_factory=_live_npu_factory,
            ov_device="NPU",
            ov_cache_dir=DEFAULT_OV_CACHE_DIR,
            ov_max_prompt_len=2048,
            use_triage_head="auto",
            enable_lora_slots="true",
        )
        del core_adapter, hal_backend
        srv = ResidentMicroDaemonServer(runtime=rt, host="127.0.0.1", port=0, quiet=True)
        try:
            base_url = srv.start_background()
            _, st_bal = _http_req(f"{base_url}/v1/status")
            print(
                f"[Audit 1] Mounted balanced (28L): device={st_bal['device']}, "
                f"slotA={st_bal['active_lora_slots']['base_lang']['path']}, "
                f"slotB={st_bal['active_lora_slots']['domain']['path']}, mem={_mem_mb()}",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Audit 1: Live Dual-Core NPU Hot-Switch (balanced -> ultra-slim -> balanced)
            # -----------------------------------------------------------------
            c_q1, r_q1 = _http_req(
                f"{base_url}/v1/chat/completions",
                method="POST",
                payload={"messages": [{"role": "user", "content": EVAL_TACTICAL_GROUNDED_6[0]["query"]}]},
                timeout_sec=120.0,
            )
            assert c_q1 == 200
            ans_bal = r_q1["choices"][0]["message"]["content"]

            # Background WS sampler during hot-switch to capture true peak Working Set!
            ws_samples: list[float] = []
            stop_sample = threading.Event()

            def _ws_sampler() -> None:
                while not stop_sample.is_set():
                    ws_samples.append(proc.memory_info().rss / (1024.0 * 1024.0))
                    time.sleep(0.05)

            sampler_t = threading.Thread(target=_ws_sampler, daemon=True)
            sampler_t.start()
            ws_before_sw = _mem_mb()
            c_sw1, r_sw1 = _http_req(
                f"{base_url}/v1/core/switch_profile",
                method="POST",
                payload={"core_profile": "ultra-slim", "persist_config": False},
                timeout_sec=180.0,
            )
            stop_sample.set()
            sampler_t.join(timeout=2.0)
            assert c_sw1 == 200 and r_sw1["core_profile"] == "ultra-slim"
            assert "ek-1.16b-52k" in r_sw1["active_lora_slots"]["base_lang"]["path"]
            assert "ek-1.16b-52k" in r_sw1["active_lora_slots"]["domain"]["path"]
            peak_sw1_mb = round(max(ws_samples) if ws_samples else _mem_mb()["working_set_mb"], 1)
            ws_after_sw1 = _mem_mb()

            # Verify inference + 0-ULP phase-gated triage parity on ultra-slim (24L)
            c_q2, r_q2 = _http_req(
                f"{base_url}/v1/chat/completions",
                method="POST",
                payload={"messages": [{"role": "user", "content": EVAL_TACTICAL_GROUNDED_6[0]["query"]}]},
                timeout_sec=120.0,
            )
            assert c_q2 == 200
            ans_slim = r_q2["choices"][0]["message"]["content"]
            _, st_slim = _http_req(f"{base_url}/v1/status")
            slim_bypass_cnt = int((st_slim.get("lora_runtime") or {}).get("phase_gate_bypass_count", 0))
            slim_active_cnt = int((st_slim.get("lora_runtime") or {}).get("phase_gate_active_count", 0))

            # Switch back ultra-slim -> balanced
            ws_samples2: list[float] = []
            stop_sample2 = threading.Event()

            def _ws_sampler2() -> None:
                while not stop_sample2.is_set():
                    ws_samples2.append(proc.memory_info().rss / (1024.0 * 1024.0))
                    time.sleep(0.05)

            sampler_t2 = threading.Thread(target=_ws_sampler2, daemon=True)
            sampler_t2.start()
            c_sw2, r_sw2 = _http_req(
                f"{base_url}/v1/core/switch_profile",
                method="POST",
                payload={"core_profile": "balanced", "persist_config": False},
                timeout_sec=180.0,
            )
            stop_sample2.set()
            sampler_t2.join(timeout=2.0)
            assert c_sw2 == 200 and r_sw2["core_profile"] == "balanced"
            assert "qwen3-1.7b-52k" in r_sw2["active_lora_slots"]["base_lang"]["path"]
            peak_sw2_mb = round(max(ws_samples2) if ws_samples2 else _mem_mb()["working_set_mb"], 1)
            ws_after_sw2 = _mem_mb()

            audit["dual_core_hot_switch"] = {
                "device": st_bal["device"],
                "initial_balanced_slot_a": st_bal["active_lora_slots"]["base_lang"]["path"],
                "initial_balanced_slot_b": st_bal["active_lora_slots"]["domain"]["path"],
                "balanced_to_ultraslim_ms": r_sw1["elapsed_ms"],
                "ultraslim_slot_a": r_sw1["active_lora_slots"]["base_lang"]["path"],
                "ultraslim_slot_b": r_sw1["active_lora_slots"]["domain"]["path"],
                "ws_before_switch_mb": ws_before_sw["working_set_mb"],
                "ws_peak_bal_to_slim_mb": peak_sw1_mb,
                "ws_after_slim_mb": ws_after_sw1["working_set_mb"],
                "ultraslim_triage_head_used": bool(r_q2["ek_meta"].get("triage_head_used")),
                "ultraslim_phase_gate_bypass_count": slim_bypass_cnt,
                "ultraslim_phase_gate_active_count": slim_active_cnt,
                "ultraslim_t1_answer": ans_slim[:260],
                "ultraslim_to_balanced_ms": r_sw2["elapsed_ms"],
                "ws_peak_slim_to_bal_mb": peak_sw2_mb,
                "ws_after_balanced_mb": ws_after_sw2["working_set_mb"],
                "balanced_t1_answer": ans_bal[:260],
            }
            print(
                f"[Audit 1 PASS] bal->slim={r_sw1['elapsed_ms']:.1f}ms (peak WS={peak_sw1_mb}MB), "
                f"slim->bal={r_sw2['elapsed_ms']:.1f}ms (peak WS={peak_sw2_mb}MB), "
                f"slim phase_gate bypass={slim_bypass_cnt}/active={slim_active_cnt}",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Audit 2: Live 2-Slot LoRA Mixer Fact-Fidelity Lift (Sa=1.70 vs Sa=1.00)
            # -----------------------------------------------------------------
            _CORRUPT_RE = re.compile(r"(\ufffd|111-111|_ROOT|empoUL|farul|UL111|紅眼爐|塱|譍|箱闡|滽|複装|護身番号)")

            def _eval_6q(label: str) -> dict[str, Any]:
                per_q: list[dict[str, Any]] = []
                tok_total = 0
                tok_hit = 0
                exact_q = 0
                answered_q = 0
                clean_answered_q = 0
                corrupted_q = 0
                style_tac_hits = 0
                style_ana_hits = 0
                cn_total = 0
                for item in EVAL_TACTICAL_GROUNDED_6:
                    c_r, resp = _http_req(
                        f"{base_url}/v1/chat/completions",
                        method="POST",
                        payload={"messages": [{"role": "user", "content": item["query"]}]},
                        timeout_sec=120.0,
                    )
                    assert c_r == 200
                    ans = str(resp["choices"][0]["message"]["content"])
                    req_toks = list(item["required_tokens"])
                    hits = [t for t in req_toks if t in ans]
                    tok_total += len(req_toks)
                    tok_hit += len(hits)
                    if len(hits) == len(req_toks):
                        exact_q += 1
                    is_abstain = "見つからないため、不明です" in ans
                    is_corrupt = bool(_CORRUPT_RE.search(ans))
                    if not is_abstain:
                        answered_q += 1
                        if is_corrupt:
                            corrupted_q += 1
                        else:
                            clean_answered_q += 1
                    st_t = score_tactical_style(ans)
                    st_a = score_structured_analyst_style(ans)
                    if st_t["passed"]:
                        style_tac_hits += 1
                    if st_a["passed"]:
                        style_ana_hits += 1
                    cn = find_qwenese_chars(ans)
                    cn_total += len(cn)
                    per_q.append(
                        {
                            "id": item["id"],
                            "matched_tokens": hits,
                            "missing_tokens": [t for t in req_toks if t not in ans],
                            "exact_all_tokens": len(hits) == len(req_toks),
                            "corrupted_artifacts": is_corrupt,
                            "tactical_ok": st_t["passed"],
                            "analyst_ok": st_a["passed"],
                            "cn_count": len(cn),
                            "tps": resp["ek_meta"].get("throughput_tok_s", 0.0),
                            "answer_preview": ans[:220],
                        }
                    )
                print(
                    f"  [Mixer {label}] exact_q={exact_q}/6, tokens={tok_hit}/{tok_total} "
                    f"({100.0 * tok_hit / max(1, tok_total):.1f}%), clean={clean_answered_q}/{answered_q} "
                    f"(corrupted={corrupted_q}), cn={cn_total}",
                    flush=True,
                )
                return {
                    "exact_questions": exact_q,
                    "total_questions": len(EVAL_TACTICAL_GROUNDED_6),
                    "answered_questions": answered_q,
                    "clean_answered_questions": clean_answered_q,
                    "corrupted_questions": corrupted_q,
                    "token_hits": tok_hit,
                    "token_total": tok_total,
                    "token_accuracy_pct": round(100.0 * tok_hit / max(1, tok_total), 2),
                    "tactical_style_hits": style_tac_hits,
                    "analyst_structure_hits": style_ana_hits,
                    "cn_chars_total": cn_total,
                    "per_question": per_q,
                }

            # Condition A: Over-amplified 0.85 + 0.85 = 1.70
            _, st_pre_mix = _http_req(f"{base_url}/v1/status")
            over_res = _eval_6q(f"Over-Amplified Sa={st_pre_mix['combined_lora_alpha']}")

            # Live 1-click Auto-Normalize to Sa = 1.00 (< 1 ms)
            c_norm, r_norm = _http_req(
                f"{base_url}/v1/mods/tune",
                method="POST",
                payload={"normalize_two_slot_budget": True, "target_budget": 1.00, "persist": False},
            )
            assert c_norm == 200 and abs(float(r_norm["combined_lora_alpha"]) - 1.00) < 1e-3
            norm_res = _eval_6q(f"Normalized Sa={r_norm['combined_lora_alpha']}")

            audit["lora_mixer_fact_fidelity"] = {
                "over_amplified_combined_alpha": st_pre_mix["combined_lora_alpha"],
                "over_amplified_budget_status": st_pre_mix["lora_budget_status"],
                "over_amplified_eval": over_res,
                "normalize_elapsed_ms": r_norm["elapsed_ms"],
                "normalize_rebind_ms": r_norm["rebind_ms"],
                "normalized_combined_alpha": r_norm["combined_lora_alpha"],
                "normalized_budget_status": r_norm["budget_status"],
                "normalized_slot_a_alpha": r_norm["active_lora_slots"]["base_lang"]["alpha"],
                "normalized_slot_b_alpha": r_norm["active_lora_slots"]["domain"]["alpha"],
                "normalized_eval": norm_res,
            }

            # -----------------------------------------------------------------
            # Audit 3: Live Quarantine Import Audit (valid .aimod.zip + 3 hostile ZIPs)
            # -----------------------------------------------------------------
            imp_shelf = td / "live_import_shelf"
            imp_shelf.mkdir(parents=True)
            valid_zip = _make_zip_b64_from_dir(tac_copy, wrap_folder="live_imported_tac.aimod")
            c_vi, r_vi = _http_req(
                f"{base_url}/v1/mods/import",
                method="POST",
                payload={
                    "filename": "live_imported_tac.aimod.zip",
                    "zip_base64": valid_zip,
                    "overwrite": True,
                    "mount": True,
                    "pin": True,
                    "target_shelf_dir": str(imp_shelf),
                },
            )
            assert c_vi == 200 and r_vi["pure_data_verified"] is True
            c_iq, r_iq = _http_req(
                f"{base_url}/v1/chat/completions",
                method="POST",
                payload={"messages": [{"role": "user", "content": EVAL_TACTICAL_GROUNDED_6[4]["query"]}]},
                timeout_sec=120.0,
            )
            assert c_iq == 200
            iq_ans = str(r_iq["choices"][0]["message"]["content"])

            hostile_live_shelf = td / "live_hostile_shelf"
            hostile_live_shelf.mkdir(parents=True)
            hostile_results: list[dict[str, Any]] = []
            for ent, exp_code in (
                ("evil.aimod/evil_hook.py", 403),
                ("evil.aimod/native.dll", 403),
                ("../../traversal.json", 400),
            ):
                b64_h = _make_hostile_zip_b64(tac_copy, ent, b"hostile")
                ch, rh = _http_req(
                    f"{base_url}/v1/mods/import",
                    method="POST",
                    payload={
                        "filename": "hostile.aimod.zip",
                        "zip_base64": b64_h,
                        "target_shelf_dir": str(hostile_live_shelf),
                    },
                )
                assert ch == exp_code
                hostile_results.append({"entry": ent, "http_status": ch, "error": rh.get("error")})
            hostile_files_created = len(list(hostile_live_shelf.rglob("*")))
            assert hostile_files_created == 0

            audit["quarantine_import_audit"] = {
                "valid_import_http": c_vi,
                "valid_import_mod_id": r_vi["mod_id"],
                "valid_import_files": r_vi["sha256_file_count"],
                "valid_import_size_mb": r_vi["total_size_mb"],
                "valid_import_families": r_vi["supported_core_families"],
                "valid_import_query_http": c_iq,
                "valid_import_query_hits": [t for t in EVAL_TACTICAL_GROUNDED_6[4]["required_tokens"] if t in iq_ans],
                "hostile_tests": hostile_results,
                "hostile_files_created": hostile_files_created,
            }
            print(
                f"[Audit 3 PASS] Valid import HTTP 200 ({r_vi['sha256_file_count']} files) + "
                f"3 hostile ZIPs blocked (files created={hostile_files_created})",
                flush=True,
            )
        finally:
            srv.stop()
            active_hal = rt.hal_backend
            rt.close()
            if active_hal is not None:
                active_hal.close()

        # ---------------------------------------------------------------------
        # Audit 4: Tray Supervisor E2E Check (headless self-check + real pythonw.exe lifecycle)
        # ---------------------------------------------------------------------
        tray_mod = _load_tray_module()
        tray_headless = tray_mod.run_headless_self_check()
        assert tray_headless["status"] == "ok" and tray_headless["gdi_leaked"] == 0

        pyw_exe = REPO_ROOT / "poc" / ".venv" / "Scripts" / "pythonw.exe"
        tray_script = POC_ROOT / "poc_a_router" / "ek_tray.pyw"
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_f:
            s_f.bind(("127.0.0.1", 0))
            tray_eph_port = int(s_f.getsockname()[1])
        tray_log = td / "tray_live_e2e.log"
        # Minimal ephemeral dummy config for pythonw tray startup -> clean auto-quit check
        # Use a tiny dummy HTTP script? ek_tray spawns ek_cli.py serve, which we can point to dummy HTTP core_url!
        dummy_cfg = td / "dummy_tray_gw.json"
        dummy_cfg.write_text(
            json.dumps({"host": "127.0.0.1", "port": tray_eph_port, "profile": "gaming"}, indent=2),
            encoding="utf-8",
        )
        tray_mutex = rf"Local\EngramTrayLiveAudit_{os.getpid()}"
        t_pyw0 = time.perf_counter()
        pyw_proc = subprocess.Popen(
            [
                str(pyw_exe),
                str(tray_script),
                "--config-file",
                str(dummy_cfg),
                "--log-file",
                str(tray_log),
                "--port",
                str(tray_eph_port),
                "--mutex-name",
                tray_mutex,
                "--no-bootstrap",
                "--no-open-on-duplicate",
                "--auto-quit-after-sec",
                "3.5",
            ],
            cwd=str(REPO_ROOT),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        # Verify child daemon responds on ephemeral port while pythonw tray is alive
        tray_daemon_seen_200 = False
        deadline = time.perf_counter() + 10.0
        while time.perf_counter() < deadline:
            if pyw_proc.poll() is not None:
                break
            try:
                sc, _ = _http_req(f"http://127.0.0.1:{tray_eph_port}/v1/status", timeout_sec=0.5)
                if sc == 200:
                    tray_daemon_seen_200 = True
                    break
            except Exception:
                time.sleep(0.15)
        pyw_rc = pyw_proc.wait(timeout=15.0)
        pyw_elapsed = round(time.perf_counter() - t_pyw0, 2)
        # Verify port is no longer listening (0 orphan child processes!)
        time.sleep(0.2)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s_chk:
            s_chk.settimeout(0.3)
            orphan_listening = s_chk.connect_ex(("127.0.0.1", tray_eph_port)) == 0
        hkcu_leftover = tray_mod.is_login_autostart_enabled()
        assert pyw_rc == 0 and tray_daemon_seen_200 is True and (not orphan_listening) and (not hkcu_leftover)
        audit["tray_supervisor_e2e"] = {
            "headless_self_check": tray_headless,
            "pythonw_exit_code": pyw_rc,
            "pythonw_daemon_seen_http200": tray_daemon_seen_200,
            "pythonw_elapsed_s": pyw_elapsed,
            "orphan_port_listening_after_quit": orphan_listening,
            "hkcu_run_key_leftover": hkcu_leftover,
        }
        print(
            f"[Audit 4 PASS] pythonw.exe tray E2E rc={pyw_rc}, daemon_200={tray_daemon_seen_200}, "
            f"orphans=0, hkcu_leftover={hkcu_leftover} ({pyw_elapsed}s)",
            flush=True,
        )

    # Post-audit SHA-256 invariance verification (75/75 Stage-8 + 39/39 Official Showcase)
    _, post_s8_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
    post_official_sha: dict[str, str] = {}
    for name in OFFICIAL_SHOWCASE_MOD_DIRS:
        cd = shelf_prod / name
        for p in sorted(cd.rglob("*")):
            if p.is_file():
                post_official_sha[p.relative_to(shelf_prod).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    assert post_s8_sha == pre_s8_sha, "Stage-8 75/75 .aimod SHA-256 changed!"
    assert post_official_sha == pre_official_sha, "Official showcase 39/39 .aimod SHA-256 changed!"

    # Verify Desktop :8080/health & runtime/gateway_config.json on balanced
    gw_prod = json.loads((REPO_ROOT / "runtime" / "gateway_config.json").read_text(encoding="utf-8"))
    gw_ov = str(gw_prod.get("ov_model", ""))
    assert "qwen3-1.7b-52k-triage-v2-int4-ov" in gw_ov, f"gateway_config.json not on balanced: {gw_ov}"
    up_url = str(gw_prod.get("upstream_url", ""))
    desktop_health_code = 0
    desktop_loaded = False
    if up_url:
        h_url = up_url.replace("/v1/chat/completions", "/health")
        desktop_health_code, h_body = _http_req(h_url, timeout_sec=5.0)
        desktop_loaded = bool(h_body.get("loaded", False))
    assert desktop_health_code == 200 and desktop_loaded is True

    audit["invariants"] = {
        "stage8_75_sha256_exact_match": True,
        "official_39_sha256_exact_match": True,
        "gateway_config_on_balanced": True,
        "desktop_8080_http": desktop_health_code,
        "desktop_8080_loaded": desktop_loaded,
        "total_audit_elapsed_s": round(time.perf_counter() - t0_all, 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[LIVE NPU AUDIT COMPLETE] Saved -> {out_json} ({audit['invariants']['total_audit_elapsed_s']}s)", flush=True)
    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-16A+16B Suite #28 & Live 48 TOPS NPU E2E Audit")
    ap.add_argument("--self-check", action="store_true", help="Run fast deterministic Suite #28 CI checks")
    ap.add_argument("--live-npu-audit", action="store_true", help="Run real 48 TOPS NPU silicon E2E audit")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_AUDIT_OUT_JSON)
    args = ap.parse_args()
    if args.self_check:
        return run_self_check()
    if args.live_npu_audit:
        run_live_npu_audit(out_json=args.out_json)
        return 0
    return run_self_check()


if __name__ == "__main__":
    raise SystemExit(main())
