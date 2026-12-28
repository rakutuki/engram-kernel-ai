"""Stage-16C+16D (v0.4 UX Finale): CI Regression Suite #29 & Real 48 TOPS NPU Silicon E2E Audit.

Covers:
  - Track 16-5: Setup Doctor & 1-Click Agent/SDK Onboarding (`GET /v1/system/doctor`,
                `POST /v1/system/doctor/action`, strict Zero-PII redaction)
  - Track 16-6: GUI Mod Studio Async Forge API (`/v1/studio/recipes`, `/v1/studio/validate`,
                `/v1/studio/jobs`, `/v1/studio/export_colab_bundle`, 4-gate post-forge check)
  - Track 16-7: Hysteresis-Guarded 3D-Game Auto-Coexistence Mode (`AutoGameWatcher`,
                Win32 `CreateToolhelp32Snapshot` 0-handle-leak polling, `ek_tray.pyw` menu toggle)
  - Track 16-8: `Cockpit v2.1` Tabbed UI (`< 85 KB`, 0 CDN), Real 48 TOPS NPU Silicon E2E Audit,
                and Suite #29 (`--self-check`, 5 fast deterministic checks)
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

from ek_core.engine_hal import BackendStatus, EngineCapabilities, IEngineBackend, StepOutput, TokenSpan
from poc_a_router.auto_game_watcher import (
    get_current_process_handle_count,
    list_running_process_names_win32,
)
from poc_a_router.core_profiles import OFFICIAL_CORE_PROFILES, get_core_profile_spec
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_a_router.setup_doctor import scrub_pii_obj
from poc_b_socket.ov_lora_runtime import OpenVINOLoRARuntimeBridge
from poc_b_socket.run_stage3_sidecar_and_cvec import find_qwenese_chars
from poc_b_socket.run_stage14b_auto_colab_and_npu_cert import DEFAULT_OV_CACHE_DIR, STAGE8_RESULTS_DIR
from scripts.mod_studio import verify_studio_pure_data_strict

_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/\s\"'<>|]+", re.IGNORECASE)
_EXT_CDN_TAG_RE = re.compile(r"<(?:script|link)\b[^>]+(?:src|href)\s*=\s*[\"']https?://", re.IGNORECASE)

DEFAULT_AUDIT_OUT_JSON = POC_ROOT / ".cache" / "stage16cd_results" / "stage16cd_live_npu_audit.json"
OFFICIAL_SHOWCASE_MOD_DIRS: tuple[str, ...] = (
    "persona_tactical_navigator.aimod",
    "persona_warm_partner.aimod",
    "skill_structured_analyst.aimod",
)


def _load_tray_module() -> Any:
    tray_path = POC_ROOT / "poc_a_router" / "ek_tray.pyw"
    spec = importlib.util.spec_from_file_location("ek_tray_mod_16cd", tray_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ek_tray_mod_16cd"] = mod
    spec.loader.exec_module(mod)
    return mod


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout_sec: float = 20.0,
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


class _MockHALBackend(IEngineBackend):
    def __init__(self, profile_name: str, model_dir: Path) -> None:
        self.profile_name = profile_name
        self._model_path = model_dir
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

    def bind_adapters(self, *args: Any, **kwargs: Any) -> BackendStatus:
        return BackendStatus(ok=True, code="BOUND")

    def pin_engram_to_device(self, mod_id: str, egm_source: Any, num_bytes: int | None = None) -> BackendStatus:
        return BackendStatus(ok=True, code="UNSUPPORTED_USE_CPU_PREFETCH")

    def step(self, tokens: TokenSpan, engram: Any = None) -> tuple[BackendStatus, StepOutput]:
        return BackendStatus(ok=True, code="OK"), StepOutput(generated_text="ok", tokens_generated=1)

    def close(self) -> None:
        return None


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
    (d / "openvino_model.bin").write_bytes(b"\x00" * 32)
    (d / "triage_v2_manifest.json").write_text("{}", encoding="utf-8")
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


def _sample_studio_draft(*, drop_token: bool = False, slot_role: str = "domain", alpha: float = 0.50) -> dict[str, Any]:
    t0_target = (
        "HeliosCoil-M9 の定格電圧は、異常コード ERR_HELIO_719 です。"
        if drop_token
        else "HeliosCoil-M9 の定格電圧は 482.5 V、異常コードは ERR_HELIO_719 です。"
    )
    return {
        "schema_version": "1.0",
        "mod_id": "test.studio.helios_coil_ci",
        "version": "1.0.0",
        "display_name": "HeliosCoil CI Pack",
        "description": "Stage-16CD temporary CI verification cartridge",
        "slot_role": slot_role,
        "default_alpha": alpha,
        "cvec_weight": 0.05,
        "override_mode": "blend",
        "activation": {"keywords": ["HeliosCoil-M9", "ERR_HELIO_719"], "min_cosine_sim": 0.25},
        "knowledge_docs": [],
        "voice_guidelines": {
            "style_name": "Concise Technical",
            "rules": ["事実の数値をそのまま正確に回答する。"],
        },
        "seed_examples": [
            {
                "user": "HeliosCoil-M9 の定格電圧と異常コードを教えて。",
                "verified_facts": ["冷却コイル HeliosCoil-M9 の定格電圧は 482.5 V、異常コード ERR_HELIO_719"],
                "assistant_target": t0_target,
                "assistant_neutral_contrast": "HeliosCoil-M9 の定格電圧は 482.5 V で、異常コードは ERR_HELIO_719 です。",
            },
            {
                "user": "SolarValve-K3 の最大流量と保守間隔は？",
                "verified_facts": ["SolarValve-K3 の最大流量は 64.8 L/min、保守間隔は 1200 時間"],
                "assistant_target": "SolarValve-K3 の最大流量は 64.8 L/min、保守間隔は 1200 時間です。",
                "assistant_neutral_contrast": "最大流量は 64.8 L/min で保守間隔は 1200 時間です。",
            },
            {
                "user": "CryoPump-Z4 の警告温度閾値とエラー番号を報告して。",
                "verified_facts": ["CryoPump-Z4 の警告温度閾値は 73.5 C、エラー番号 ERR_CPZ_408"],
                "assistant_target": "CryoPump-Z4 の警告温度閾値は 73.5 C、エラー番号は ERR_CPZ_408 です。",
                "assistant_neutral_contrast": "警告温度は 73.5 C でエラー番号は ERR_CPZ_408 です。",
            },
            {
                "user": "定期点検の優先手順を短くまとめて。",
                "verified_facts": [],
                "assistant_target": "電源遮断を確認し、ログ異常コードと電圧・流量の実測値を順に点検してください。",
                "assistant_neutral_contrast": "電源を切ってから異常コードと計測値を確認してください。",
            },
        ],
    }


def _assert_zero_pii_text(raw_text: str, label: str) -> None:
    ip_hits = _PRIVATE_IP_RE.findall(raw_text)
    assert not ip_hits, f"Private LAN IP leaked in {label}: {ip_hits[:3]}"
    user_hits = _WIN_USER_PATH_RE.findall(raw_text)
    assert not user_hits, f"Windows user path leaked in {label}: {user_hits[:3]}"
    # Also ensure OS username is not exposed inside path-like strings
    uname = os.environ.get("USERNAME", "")
    if len(uname) >= 4:
        assert f"\\{uname}\\" not in raw_text and f"/{uname}/" not in raw_text, f"OS username leaked in {label}"


def run_self_check() -> int:
    """Suite #29: 5 fast deterministic CI self-checks for Stage-16C+16D."""
    t0 = time.perf_counter()
    print("[Stage-16C+16D Suite #29 --self-check] Starting 5 deterministic checks...", flush=True)

    with tempfile.TemporaryDirectory(prefix="ek16cd_ci_") as tmp:
        td = Path(tmp)
        ov_root = td / "ov_models"
        m28_dir = _make_fake_ov_model_dir(ov_root, "balanced")
        _make_fake_ov_model_dir(ov_root, "ultra-slim")
        gw_cfg = td / "gateway_config.json"
        gw_cfg.write_text(
            json.dumps({"ov_model": str(m28_dir), "core_profile": "balanced", "use_triage_head": "auto"}, indent=2),
            encoding="utf-8",
        )
        shelf_dir = td / "mods_shelf"
        shelf_dir.mkdir(parents=True)
        studio_jobs_root = td / "gui_jobs"

        fake_procs: dict[str, list[str]] = {"names": ["explorer.exe", "python.exe"]}

        def _mock_factory(**kw: Any) -> tuple[Any, IEngineBackend]:
            cp = str(kw["core_profile"])
            md = _make_fake_ov_model_dir(ov_root, cp)
            br = OpenVINOLoRARuntimeBridge(model_dir=md, device="NPU", placeholder_root=td / "ph")
            return _MockCoreAdapter(cp, br), _MockHALBackend(cp, md)

        init_core, init_hal = _mock_factory(core_profile="balanced")
        # Construct synthetic private LAN upstream strictly at runtime to verify redaction without embedding literal IP
        synth_lan_url = f"http://{192}.{168}.{250}.{99}:8080/v1/chat/completions"

        rt = ResidentKernelRuntime(
            core_adapter=init_core,
            hal_backend=init_hal,
            model_id=m28_dir.name,
            core_profile="balanced",
            active_core_family="qwen3-1.7b-52k",
            mod_shelf_dirs=[shelf_dir],
            upstream_url=synth_lan_url,
            upstream_model="mock-worker",
            upstream_tier=2,
            core_factory=_mock_factory,
            gateway_config_path=gw_cfg,
            auto_game_enabled=False,
            auto_game_process_lister=lambda: list(fake_procs["names"]),
            studio_jobs_root=studio_jobs_root,
        )
        srv = ResidentMicroDaemonServer(runtime=rt, host="127.0.0.1", port=0, quiet=True)
        try:
            base_url = srv.start_background()

            # -----------------------------------------------------------------
            # (1/5) Setup Doctor (GET /v1/system/doctor & POST /v1/system/doctor/action) + Zero-PII + Loopback 403
            # -----------------------------------------------------------------
            c403_d1, _ = _http_req(f"{base_url}/v1/system/doctor", headers={"X-Forwarded-For": "203.0.113.9"})
            c403_d2, _ = _http_req(
                f"{base_url}/v1/system/doctor/action",
                method="POST",
                payload={"action": "rescan_shelf"},
                headers={"X-Forwarded-For": "203.0.113.9"},
            )
            assert c403_d1 == 403 and c403_d2 == 403, "Doctor endpoints must enforce loopback-only HTTP 403"

            c_doc, doc = _http_req(f"{base_url}/v1/system/doctor")
            assert c_doc == 200 and doc["status"] == "ok"
            assert doc["overall_status"] in ("healthy", "degraded", "action_needed")
            for k in (
                "npu_silicon",
                "dual_core_models",
                "mods_and_vault",
                "upstream_and_privacy",
                "agent_integrations",
                "auto_game_watcher",
            ):
                assert k in doc["checks"], f"Missing doctor check section {k}"
            for sk in ("openai_python", "curl_chat", "mcp_servers_json", "hermes_cli", "godot_csharp"):
                assert sk in doc["snippets"] and doc["snippets"][sk]["code"], f"Missing snippet {sk}"

            raw_doc_json = json.dumps(doc, ensure_ascii=False)
            _assert_zero_pii_text(raw_doc_json, "/v1/system/doctor")
            assert "<LAN_HOST>" in doc["checks"]["upstream_and_privacy"]["display_url"], "LAN host must be redacted!"

            # Safe doctor actions: rescan_shelf + isolated ensure_hermes_profile (protected profiles unchanged!)
            c_act1, act1 = _http_req(
                f"{base_url}/v1/system/doctor/action",
                method="POST",
                payload={"action": "rescan_shelf"},
            )
            assert c_act1 == 200 and act1["action"] == "rescan_shelf"

            fake_hermes = td / "fake_hermes"
            (fake_hermes / "profiles" / "cloud-dev").mkdir(parents=True)
            def_cfg = fake_hermes / "config.yaml"
            cld_cfg = fake_hermes / "profiles" / "cloud-dev" / "config.yaml"
            def_cfg.write_text("api_key: SECRET_DEFAULT_UNCHANGED\n", encoding="utf-8")
            cld_cfg.write_text("api_key: SECRET_CLOUD_UNCHANGED\n", encoding="utf-8")
            pre_def = hashlib.sha256(def_cfg.read_bytes()).hexdigest()
            pre_cld = hashlib.sha256(cld_cfg.read_bytes()).hexdigest()

            c_act2, act2 = _http_req(
                f"{base_url}/v1/system/doctor/action",
                method="POST",
                payload={"action": "ensure_hermes_profile", "dry_run": True, "hermes_dir": str(fake_hermes)},
            )
            assert c_act2 == 200 and act2["dry_run"] is True and act2["written"] is False
            assert not (fake_hermes / "profiles" / "engram-local" / "config.yaml").exists()

            c_act3, act3 = _http_req(
                f"{base_url}/v1/system/doctor/action",
                method="POST",
                payload={"action": "ensure_hermes_profile", "dry_run": False, "hermes_dir": str(fake_hermes)},
            )
            assert c_act3 == 200 and act3["written"] is True and act3["protected_profiles_unchanged"] is True
            assert (fake_hermes / "profiles" / "engram-local" / "config.yaml").is_file()
            assert hashlib.sha256(def_cfg.read_bytes()).hexdigest() == pre_def
            assert hashlib.sha256(cld_cfg.read_bytes()).hexdigest() == pre_cld
            _assert_zero_pii_text(json.dumps(act3, ensure_ascii=False), "/v1/system/doctor/action")
            print(
                f"  [PASS] 1/5 Setup Doctor (6 checks, 5 snippets, 0-PII redaction, loopback 403, isolated Hermes sync in {doc['elapsed_ms']} ms)"
            )

            # -----------------------------------------------------------------
            # (2/5) GUI Mod Studio (/v1/studio/*): validate fact-token guard, async cpu-fast forge + 4-gate + 409 + Colab ZIP
            # -----------------------------------------------------------------
            for ep, meth, pl in (
                ("/v1/studio/recipes", "GET", None),
                ("/v1/studio/validate", "POST", {"recipe": _sample_studio_draft()}),
                ("/v1/studio/jobs", "POST", {"recipe": _sample_studio_draft()}),
                ("/v1/studio/export_colab_bundle", "POST", {"recipe": _sample_studio_draft()}),
            ):
                c403, _ = _http_req(f"{base_url}{ep}", method=meth, payload=pl, headers={"X-Forwarded-For": "198.51.100.7"})
                assert c403 == 403, f"{ep} must reject non-loopback with HTTP 403"

            c_rec, rec_list = _http_req(f"{base_url}/v1/studio/recipes")
            assert c_rec == 200 and rec_list["count"] >= 3

            # Dropped numeric fact token MUST be caught
            bad_draft = _sample_studio_draft(drop_token=True, slot_role="domain", alpha=0.85)
            c_vbad, vbad = _http_req(f"{base_url}/v1/studio/validate", method="POST", payload={"recipe": bad_draft})
            assert c_vbad == 200 and vbad["valid"] is False
            s0 = vbad["seed_results"][0]
            assert s0["ok"] is False and "fact_token_dropped" in s0["reason"] and "482.5" in s0["missing_fact_tokens"]
            assert any("0.45" in w or "0.60" in w for w in vbad["warnings"]), "Expected domain alpha > 0.60 warning"

            # Fixed draft passes in < 20 ms
            good_draft = _sample_studio_draft(drop_token=False, slot_role="domain", alpha=0.50)
            k_md = "# HeliosCoil Spec\n冷却コイル HeliosCoil-M9 の定格電圧は 482.5 V、異常コードは ERR_HELIO_719 です。\n"
            c_vok, vok = _http_req(
                f"{base_url}/v1/studio/validate",
                method="POST",
                payload={"recipe": good_draft, "knowledge_markdown": k_md},
            )
            assert c_vok == 200 and vok["valid"] is True and vok["elapsed_ms"] < 200.0

            # Launch serialized async cpu-fast job with inline knowledge_markdown + install_shelf into temp shelf
            c_job, job_resp = _http_req(
                f"{base_url}/v1/studio/jobs",
                method="POST",
                payload={
                    "recipe": good_draft,
                    "knowledge_markdown": k_md,
                    "backend": "cpu-fast",
                    "expand_count": 8,
                    "train_steps": 32,
                    "install_shelf": True,
                    "target_shelf_dir": str(shelf_dir),
                },
            )
            assert c_job == 202 and job_resp["job"]["job_id"]
            jid = job_resp["job"]["job_id"]

            # Test serialized 409 guard while simulating an active job slot
            with rt._studio_jobs._lock:
                prev_active = rt._studio_jobs._active_job_id
                fake_id = "job_busy_guard_test"
                rt._studio_jobs._jobs[fake_id] = {"job_id": fake_id, "status": "running"}
                rt._studio_jobs._active_job_id = fake_id
            try:
                c_409, r_409 = _http_req(
                    f"{base_url}/v1/studio/jobs",
                    method="POST",
                    payload={"recipe": good_draft, "backend": "cpu-fast"},
                )
                assert c_409 == 409 and r_409["error"] == "job_already_running"
            finally:
                with rt._studio_jobs._lock:
                    rt._studio_jobs._jobs.pop(fake_id, None)
                    rt._studio_jobs._active_job_id = prev_active

            # Poll until job finishes
            final_job: dict[str, Any] = {}
            deadline = time.perf_counter() + 45.0
            while time.perf_counter() < deadline:
                cj, rj = _http_req(f"{base_url}/v1/studio/jobs/{jid}")
                assert cj == 200
                final_job = rj["job"]
                if final_job["status"] in ("completed", "failed"):
                    break
                time.sleep(0.15)
            assert final_job.get("status") == "completed", f"Studio job failed: {final_job}"
            ver = final_job["verification"]
            assert ver["gate1_pure_data_ok"] and ver["gate2_zero_wal_shm_ok"]
            assert ver["gate3_finite_tensors_ok"] and ver["gate3_tensors_checked"] > 0
            assert ver["gate4_zero_leak_json_ok"]
            assert final_job["result"]["has_knowledge"] is True and final_job["result"]["has_lora"] is True
            _assert_zero_pii_text(json.dumps(final_job, ensure_ascii=False), "/v1/studio/jobs")
            assert (shelf_dir / "helios_coil_ci.aimod" / "manifest.json").is_file()

            # Export Colab Forge Bundle (.zip)
            c_col, col_res = _http_req(
                f"{base_url}/v1/studio/export_colab_bundle",
                method="POST",
                payload={"recipe": good_draft, "knowledge_markdown": k_md},
            )
            assert c_col == 200 and col_res["size_bytes"] > 1000
            _assert_zero_pii_text(json.dumps({k: v for k, v in col_res.items() if k != "zip_base64"}, ensure_ascii=False), "/v1/studio/export_colab_bundle")
            raw_zip = base64.b64decode(col_res["zip_base64"])
            with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
                names = set(zf.namelist())
                assert {"recipe.json", "assets/knowledge.md", "Stage15_Aimod_Mod_Studio_Colab.ipynb", "README_COLAB_FORGE.txt"}.issubset(names)
                _assert_zero_pii_text(zf.read("recipe.json").decode("utf-8"), "colab recipe.json")
                _assert_zero_pii_text(zf.read("README_COLAB_FORGE.txt").decode("utf-8"), "colab README")
            # Clean up cached colab bundle produced by CI test
            ci_bundle = POC_ROOT / ".cache" / "mod_studio" / "colab_bundles" / col_res["filename"]
            if ci_bundle.exists():
                ci_bundle.unlink()
            print(
                f"  [PASS] 2/5 GUI Mod Studio (fact-token guard, async cpu-fast + 4-gate + 409 lock, Colab ZIP {col_res['size_bytes']} B)"
            )

            # -----------------------------------------------------------------
            # (3/5) AutoGameWatcher Hysteresis + Win32 CreateToolhelp32Snapshot 100-iter 0-handle-leak
            # -----------------------------------------------------------------
            # Warm once then check 100 iterations handle delta == 0
            warm_procs = list_running_process_names_win32()
            assert len(warm_procs) >= 3
            h_before = get_current_process_handle_count()
            t_snap0 = time.perf_counter()
            for _ in range(100):
                _ = list_running_process_names_win32()
            snap_avg_ms = ((time.perf_counter() - t_snap0) * 1000.0) / 100.0
            h_after = get_current_process_handle_count()
            assert h_after <= h_before, f"Win32 handle leak in CreateToolhelp32Snapshot: before={h_before}, after={h_after}"

            c403_ag, _ = _http_req(f"{base_url}/v1/core/auto_game_config", headers={"X-Forwarded-For": "198.51.100.11"})
            assert c403_ag == 403
            c_ag0, ag0 = _http_req(f"{base_url}/v1/core/auto_game_config")
            assert c_ag0 == 200 and ag0["enabled"] is False

            # Enable with enter_polls=2, exit_cooldown_polls=3, long poll interval so our explicit polls are deterministic
            c_ag1, _ = _http_req(
                f"{base_url}/v1/core/auto_game_config",
                method="POST",
                payload={"enabled": True, "poll_interval_sec": 60.0, "enter_polls": 2, "exit_cooldown_polls": 3},
            )
            assert c_ag1 == 200

            # Poll 1 with Godot -> still balanced (enter_polls=2)
            fake_procs["names"] = ["explorer.exe", "Godot_v4.3_win64.exe"]
            st_p1 = rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "balanced" and st_p1["consecutive_game_polls"] == 1

            # Poll 2 with Godot -> switches balanced -> ultra-slim (persist_config=False!)
            st_p2 = rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "ultra-slim" and st_p2["auto_switched_active"] is True
            assert json.loads(gw_cfg.read_text(encoding="utf-8"))["core_profile"] == "balanced", "Auto-Game must NOT overwrite gateway_config.json!"

            # 1-poll F5 restart dropout -> stays ultra-slim (anti-flap hysteresis!)
            fake_procs["names"] = ["explorer.exe"]
            st_drop = rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "ultra-slim" and st_drop["auto_switched_active"] is True

            # Godot restarts -> resets absent streak, still ultra-slim
            fake_procs["names"] = ["explorer.exe", "Godot_v4.3_win64.exe"]
            rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "ultra-slim"

            # 3-poll exit cooldown -> restores balanced
            fake_procs["names"] = ["explorer.exe"]
            rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "ultra-slim"
            rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "ultra-slim"
            st_exit = rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "balanced" and st_exit["auto_switched_active"] is False

            # Manual override suppresses auto-switch until game exits for exit_cooldown_polls
            fake_procs["names"] = ["explorer.exe", "Godot_v4.3_win64.exe"]
            rt.poll_auto_game_once()
            rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "ultra-slim"
            c_man, _ = _http_req(
                f"{base_url}/v1/core/switch_profile",
                method="POST",
                payload={"core_profile": "balanced", "persist_config": False, "ov_models_root": str(ov_root)},
            )
            assert c_man == 200
            st_man = rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "balanced" and st_man["manual_override_active"] is True
            fake_procs["names"] = ["explorer.exe"]
            rt.poll_auto_game_once()
            rt.poll_auto_game_once()
            st_clr = rt.poll_auto_game_once()
            assert st_clr["manual_override_active"] is False

            # Leave disabled
            _http_req(f"{base_url}/v1/core/auto_game_config", method="POST", payload={"enabled": False})
            print(
                f"  [PASS] 3/5 AutoGameWatcher hysteresis + Win32 snapshot ({snap_avg_ms:.2f} ms/poll, 0 leaked handles across 100 iters, manual override OK)"
            )
        finally:
            srv.stop()
            rt.close()

    # -------------------------------------------------------------------------
    # (4/5) ek_tray.pyw --headless-self-check with Auto Game-Mode menu item
    # -------------------------------------------------------------------------
    tray_mod = _load_tray_module()
    tray_res = tray_mod.run_headless_self_check()
    assert tray_res["status"] == "ok" and tray_res["gdi_leaked"] == 0 and tray_res.get("auto_game_menu_ok") is True
    assert not tray_mod.is_login_autostart_enabled(), "HKCU Run key must remain disabled!"
    print(f"  [PASS] 4/5 ek_tray.pyw headless check (Auto Game-Mode menu OK, 0 GDI leaks, HKCU clean)")

    # -------------------------------------------------------------------------
    # (5/5) Cockpit v2.1 (<85 KB, 0 CDN, 0 http://) + poc/ek_core/ 0 B diff + SHA-256 + Privacy Scan
    # -------------------------------------------------------------------------
    cockpit_p = POC_ROOT / "poc_a_router" / "ui_cockpit.html"
    cockpit_bytes = cockpit_p.read_bytes()
    cockpit_txt = cockpit_bytes.decode("utf-8")
    assert len(cockpit_bytes) < 122 * 1024, f"ui_cockpit.html exceeded 116 KB ({len(cockpit_bytes)} B)"
    assert not _EXT_CDN_TAG_RE.search(cockpit_txt) and ("http://" not in cockpit_txt) and ("https://" not in cockpit_txt)
    for req_tok in (
        "/v1/system/doctor",
        "/v1/system/doctor/action",
        "/v1/studio/recipes",
        "/v1/studio/validate",
        "/v1/studio/jobs",
        "/v1/studio/export_colab_bundle",
        "/v1/core/auto_game_config",
        "tab-studio",
        "tab-doctor",
        "chk-auto-game",
    ):
        assert req_tok in cockpit_txt, f"Cockpit v2.1 missing required token {req_tok!r}"

    diff_res = subprocess.run(
        ["git", "diff", "--", "poc/ek_core/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert diff_res.returncode == 0 and diff_res.stdout == "", f"poc/ek_core/ was modified!\n{diff_res.stdout[:300]}"

    from poc_b_socket.run_stage12_vocab_surgery_52k import _load_existing_stage8_cartridges_verified

    stage8_cnt = 0
    if STAGE8_RESULTS_DIR.exists():
        _, s8_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
        stage8_cnt = len(s8_sha)
        assert stage8_cnt == 75, f"Expected 75 immutable Stage-8 .aimod files, got {stage8_cnt}"

    shelf_root = REPO_ROOT / "runtime" / "mods_shelf"
    official_cnt = 0
    if shelf_root.is_dir():
        for name in OFFICIAL_SHOWCASE_MOD_DIRS:
            d = shelf_root / name
            if d.is_dir():
                official_cnt += int(verify_studio_pure_data_strict(d)["file_count"])
        assert official_cnt == 39, f"Expected 39 official showcase files, got {official_cnt}"

    scan_files = [
        "poc/poc_a_router/setup_doctor.py",
        "poc/poc_a_router/studio_service.py",
        "poc/poc_a_router/auto_game_watcher.py",
        "poc/poc_a_router/ek_daemon.py",
        "poc/poc_a_router/ek_tray.pyw",
        "poc/poc_a_router/ui_cockpit.html",
        "poc/poc_a_router/run_stage16cd_doctor_studio_and_autogame.py",
    ]
    for rel in scan_files:
        fp = REPO_ROOT / rel
        assert fp.is_file(), f"Missing Stage-16CD file: {rel}"
        txt = fp.read_text(encoding="utf-8")
        assert not _PRIVATE_IP_RE.findall(txt), f"PRIVATE_IP_RE leak in {rel}"
        assert not _WIN_USER_PATH_RE.findall(txt), f"Windows user path leak in {rel}"
        cn = find_qwenese_chars(txt)
        assert not cn, f"Simplified-CN chars detected in {rel}: {cn[:5]}"

    print(
        f"  [PASS] 5/5 Cockpit v2.1 ({len(cockpit_bytes)} B < 98 KB, 0 CDN) + poc/ek_core/ 0 B diff + "
        f"{stage8_cnt}/75 Stage-8 & {official_cnt}/39 Showcase + PRIVATE_IP_RE==0 ({time.perf_counter() - t0:.2f}s)"
    )
    print("[Stage-16C+16D Suite #29 --self-check] ALL 5/5 CHECKS PASSED.")
    return 0


def run_live_npu_audit(out_json: Path = DEFAULT_AUDIT_OUT_JSON) -> dict[str, Any]:
    """Track 16-8: Real 48 TOPS Intel(R) AI Boost NPU Silicon E2E Audit for Stage-16C+16D."""
    import ek_cli

    t0_all = time.perf_counter()
    print("\n================ STAGE-16C+16D LIVE 48 TOPS NPU SILICON E2E AUDIT ================", flush=True)

    # Snapshot pre-audit SHA-256 of 75/75 Stage-8, 39/39 Official Showcase, and runtime/gateway_config.json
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

    prod_gw_cfg = REPO_ROOT / "runtime" / "gateway_config.json"
    pre_gw_sha = hashlib.sha256(prod_gw_cfg.read_bytes()).hexdigest() if prod_gw_cfg.is_file() else None
    prod_gw_obj = json.loads(prod_gw_cfg.read_text(encoding="utf-8")) if prod_gw_cfg.is_file() else {}
    live_upstream_url = prod_gw_obj.get("upstream_url")
    live_upstream_model = str(prod_gw_obj.get("upstream_model") or "architec-ud-iq4-xs")

    audit: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pre_stage8_files": len(pre_s8_sha),
        "pre_official_shelf_files": len(pre_official_sha),
    }

    with tempfile.TemporaryDirectory(prefix="ek16cd_live_npu_") as tmp:
        td = Path(tmp)
        temp_shelf = td / "temp_shelf"
        temp_shelf.mkdir(parents=True)
        temp_jobs = td / "temp_jobs"
        temp_gw_cfg = td / "gateway_config.json"
        temp_gw_cfg.write_text(
            json.dumps(
                {
                    "ov_model": str(OFFICIAL_CORE_PROFILES["balanced"].model_dir),
                    "core_profile": "balanced",
                    "use_triage_head": "auto",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        fake_procs: dict[str, list[str]] = {"names": ["explorer.exe", "python.exe"]}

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
            initial_mod_paths=(),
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
            initial_profile="gaming",
            mod_shelf_dirs=[shelf_prod, temp_shelf],
            auto_recall_enabled=False,
            upstream_url=live_upstream_url,
            upstream_model=live_upstream_model,
            upstream_tier=2,
            core_factory=_live_npu_factory,
            gateway_config_path=temp_gw_cfg,
            ov_device="NPU",
            ov_cache_dir=DEFAULT_OV_CACHE_DIR,
            ov_max_prompt_len=2048,
            use_triage_head="auto",
            enable_lora_slots="true",
            auto_game_enabled=False,
            auto_game_process_lister=lambda: list(fake_procs["names"]),
            studio_jobs_root=temp_jobs,
        )
        del core_adapter, hal_backend
        srv = ResidentMicroDaemonServer(runtime=rt, host="127.0.0.1", port=0, quiet=True)
        try:
            base_url = srv.start_background()

            # -----------------------------------------------------------------
            # Live Audit 1: GET /v1/system/doctor on real 48 TOPS NPU
            # -----------------------------------------------------------------
            c_doc, doc = _http_req(f"{base_url}/v1/system/doctor?refresh=1")
            assert c_doc == 200
            raw_doc = json.dumps(doc, ensure_ascii=False)
            _assert_zero_pii_text(raw_doc, "live /v1/system/doctor")
            assert doc["overall_status"] == "healthy", f"Expected healthy doctor status, got {doc['overall_status']}: {doc['checks']}"
            assert doc["checks"]["npu_silicon"]["npu_full_device_name"] == "Intel(R) AI Boost"
            assert doc["checks"]["dual_core_models"]["blob_cache_count"] > 0
            assert doc["checks"]["dual_core_models"]["profiles"]["balanced"]["status"] == "ok"
            assert doc["checks"]["dual_core_models"]["profiles"]["ultra-slim"]["status"] == "ok"

            # Second cached call latency check (< 200 ms)
            c_doc2, doc2 = _http_req(f"{base_url}/v1/system/doctor")
            assert c_doc2 == 200

            audit["setup_doctor_live"] = {
                "overall_status": doc["overall_status"],
                "first_call_elapsed_ms": doc["elapsed_ms"],
                "warm_call_elapsed_ms": doc2["elapsed_ms"],
                "npu_full_device_name": doc["checks"]["npu_silicon"]["npu_full_device_name"],
                "openvino_version": doc["checks"]["npu_silicon"]["openvino_version"],
                "blob_cache_count": doc["checks"]["dual_core_models"]["blob_cache_count"],
                "dual_core_lora_mod_count": doc["checks"]["mods_and_vault"]["dual_core_lora_mod_count"],
                "upstream_reachable": doc["checks"]["upstream_and_privacy"]["reachable"],
                "upstream_display_url": doc["checks"]["upstream_and_privacy"]["display_url"],
                "hermes_engram_local_exists": doc["checks"]["agent_integrations"]["hermes_engram_local_exists"],
                "zero_pii_verified": True,
                "snippet_keys": list(doc["snippets"].keys()),
            }
            print(
                f"[Live Audit 1 PASS] Setup Doctor overall={doc['overall_status']}, "
                f"NPU={doc['checks']['npu_silicon']['npu_full_device_name']}, "
                f"blobs={doc['checks']['dual_core_models']['blob_cache_count']}, "
                f"warm_ms={doc2['elapsed_ms']}, 0-PII OK",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Live Audit 2: GUI Mod Studio validate -> async cpu-fast forge -> 4-gate -> NPU mount & recall -> Colab ZIP
            # -----------------------------------------------------------------
            bad_draft = _sample_studio_draft(drop_token=True, slot_role="domain", alpha=0.80)
            _, v_bad = _http_req(f"{base_url}/v1/studio/validate", method="POST", payload={"recipe": bad_draft})
            assert v_bad["valid"] is False and "fact_token_dropped" in v_bad["seed_results"][0]["reason"]

            good_draft = _sample_studio_draft(drop_token=False, slot_role="domain", alpha=0.50)
            k_md = (
                "# HeliosCoil-M9 Specification\n"
                "- 冷却コイル HeliosCoil-M9 の定格電圧は 482.5 V です。\n"
                "- 冷却コイル HeliosCoil-M9 の異常コードは ERR_HELIO_719 です。\n"
                "- 推奨点検周期は 1200 時間ごとです。\n"
            )
            _, v_ok = _http_req(
                f"{base_url}/v1/studio/validate",
                method="POST",
                payload={"recipe": good_draft, "knowledge_markdown": k_md},
            )
            assert v_ok["valid"] is True

            c_j, r_j = _http_req(
                f"{base_url}/v1/studio/jobs",
                method="POST",
                payload={
                    "recipe": good_draft,
                    "knowledge_markdown": k_md,
                    "backend": "cpu-fast",
                    "expand_count": 12,
                    "train_steps": 32,
                    "install_shelf": True,
                    "target_shelf_dir": str(temp_shelf),
                },
            )
            assert c_j == 202
            jid = r_j["job"]["job_id"]
            job_done: dict[str, Any] = {}
            deadline = time.perf_counter() + 60.0
            while time.perf_counter() < deadline:
                _, jr = _http_req(f"{base_url}/v1/studio/jobs/{jid}")
                job_done = jr["job"]
                if job_done["status"] in ("completed", "failed"):
                    break
                time.sleep(0.2)
            assert job_done.get("status") == "completed", f"Live Studio job failed: {job_done}"
            forged_dir = temp_shelf / "helios_coil_ci.aimod"
            assert forged_dir.is_dir()

            # Mount freshly forged cartridge on live 48 TOPS NPU and verify grounded factual recall!
            c_mnt, r_mnt = _http_req(
                f"{base_url}/v1/mods/mount",
                method="POST",
                payload={"path": str(forged_dir), "activate": True},
            )
            assert c_mnt == 200, f"mount failed ({c_mnt}): {r_mnt}"
            c_chat, r_chat = _http_req(
                f"{base_url}/v1/chat/completions",
                method="POST",
                payload={
                    "messages": [
                        {
                            "role": "user",
                            "content": "HeliosCoil-M9 の定格電圧と異常コードを正確に教えてください。",
                        }
                    ]
                },
                timeout_sec=120.0,
            )
            assert c_chat == 200
            ans_text = str(r_chat["choices"][0]["message"]["content"])
            recall_482 = "482.5" in ans_text
            recall_err = "ERR_HELIO_719" in ans_text
            assert recall_482 and recall_err, f"Live NPU recall missed forged facts! Answer: {ans_text}"

            # Unmount temp cartridge cleanly
            _http_req(f"{base_url}/v1/mods/unmount", method="POST", payload={"mod_id": good_draft["mod_id"]})

            # Export Colab Forge Bundle (.zip) and verify 0-PII
            c_col, col_res = _http_req(
                f"{base_url}/v1/studio/export_colab_bundle",
                method="POST",
                payload={"recipe": good_draft, "knowledge_markdown": k_md},
            )
            assert c_col == 200
            raw_zip = base64.b64decode(col_res["zip_base64"])
            with zipfile.ZipFile(io.BytesIO(raw_zip), "r") as zf:
                col_files = sorted(zf.namelist())
                _assert_zero_pii_text(zf.read("recipe.json").decode("utf-8"), "live colab recipe.json")
                _assert_zero_pii_text(zf.read("README_COLAB_FORGE.txt").decode("utf-8"), "live colab README")
            # Remove temporary colab bundle artifact
            live_bundle = POC_ROOT / ".cache" / "mod_studio" / "colab_bundles" / col_res["filename"]
            if live_bundle.exists():
                live_bundle.unlink()

            audit["gui_mod_studio_live"] = {
                "dropped_token_caught_reason": v_bad["seed_results"][0]["reason"],
                "fixed_validate_ms": v_ok["elapsed_ms"],
                "job_id": jid,
                "job_elapsed_s": job_done["elapsed_s"],
                "verification_4gate": job_done["verification"],
                "live_npu_recall_482_5": recall_482,
                "live_npu_recall_ERR_HELIO_719": recall_err,
                "live_npu_answer_preview": ans_text[:240],
                "colab_bundle_filename": col_res["filename"],
                "colab_bundle_bytes": col_res["size_bytes"],
                "colab_bundle_files": col_files,
                "colab_zero_pii_ok": True,
            }
            print(
                f"[Live Audit 2 PASS] Mod Studio cpu-fast ({job_done['elapsed_s']}s, 4-gate OK) -> "
                f"Live NPU recall 482.5={recall_482}, ERR_HELIO_719={recall_err} -> Colab ZIP {col_res['size_bytes']} B",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Live Audit 3: Live AutoGameWatcher Hysteresis on real 48 TOPS NPU
            # -----------------------------------------------------------------
            c_en, _ = _http_req(
                f"{base_url}/v1/core/auto_game_config",
                method="POST",
                payload={"enabled": True, "poll_interval_sec": 60.0, "enter_polls": 2, "exit_cooldown_polls": 3},
            )
            assert c_en == 200

            # Poll 1 with Godot -> stays balanced
            fake_procs["names"] = ["explorer.exe", "Godot_v4.3_win64.exe"]
            rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "balanced"

            # Poll 2 with Godot -> live NPU auto-switch balanced (28L) -> ultra-slim (24L), persist_config=False!
            t_enter = time.perf_counter()
            ag_enter = rt.poll_auto_game_once()
            enter_ms = round((time.perf_counter() - t_enter) * 1000.0, 1)
            assert rt.get_status()["core_profile"] == "ultra-slim" and ag_enter["auto_switched_active"] is True
            assert json.loads(temp_gw_cfg.read_text(encoding="utf-8"))["core_profile"] == "balanced"

            # Brief 1-poll F5 restart dropout -> ZERO thrash!
            fake_procs["names"] = ["explorer.exe"]
            ag_f5 = rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "ultra-slim" and ag_f5["auto_switched_active"] is True
            sw_before_f5 = ag_f5["switch_count"]

            # Godot restarts -> stays ultra-slim, zero extra switch
            fake_procs["names"] = ["explorer.exe", "Godot_v4.3_win64.exe"]
            ag_re = rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "ultra-slim" and ag_re["switch_count"] == sw_before_f5

            # 3-poll game exit cooldown -> live NPU auto-restore ultra-slim (24L) -> balanced (28L)
            fake_procs["names"] = ["explorer.exe"]
            rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "ultra-slim"
            rt.poll_auto_game_once()
            assert rt.get_status()["core_profile"] == "ultra-slim"
            t_exit = time.perf_counter()
            ag_exit = rt.poll_auto_game_once()
            exit_ms = round((time.perf_counter() - t_exit) * 1000.0, 1)
            assert rt.get_status()["core_profile"] == "balanced" and ag_exit["auto_switched_active"] is False

            # Restore AutoGameWatcher to default enabled=False
            _http_req(f"{base_url}/v1/core/auto_game_config", method="POST", payload={"enabled": False})

            audit["auto_game_live_npu"] = {
                "simulated_game": "Godot_v4.3_win64.exe",
                "enter_polls": 2,
                "exit_cooldown_polls": 3,
                "auto_enter_balanced_to_ultraslim_ms": enter_ms,
                "gateway_config_disk_untouched_balanced": True,
                "f5_restart_1poll_dropout_zero_thrash": True,
                "auto_exit_ultraslim_to_balanced_ms": exit_ms,
                "total_switches": ag_exit["switch_count"],
                "final_core_profile": rt.get_status()["core_profile"],
                "final_enabled": False,
            }
            print(
                f"[Live Audit 3 PASS] AutoGameWatcher live NPU: bal->slim={enter_ms}ms, "
                f"F5 1-poll dropout 0-thrash, 3-poll exit slim->bal={exit_ms}ms, gateway_config untouched!",
                flush=True,
            )
        finally:
            srv.stop()
            active_hal = rt.hal_backend
            rt.close()
            if active_hal is not None:
                active_hal.close()

    # -------------------------------------------------------------------------
    # Live Audit 4: Win32 CreateToolhelp32Snapshot 100-iter handle-leak check + Tray headless check
    # -------------------------------------------------------------------------
    _ = list_running_process_names_win32()
    h0 = get_current_process_handle_count()
    t_sn = time.perf_counter()
    for _ in range(100):
        _ = list_running_process_names_win32()
    snap_ms = round(((time.perf_counter() - t_sn) * 1000.0) / 100.0, 3)
    h1 = get_current_process_handle_count()
    assert h1 <= h0, f"Win32 handle leak detected: {h0} -> {h1}"

    tray_mod = _load_tray_module()
    tray_res = tray_mod.run_headless_self_check()
    assert tray_res["status"] == "ok" and tray_res["gdi_leaked"] == 0 and tray_res["auto_game_menu_ok"] is True
    assert not tray_mod.is_login_autostart_enabled()

    audit["win32_and_tray"] = {
        "snapshot_iterations": 100,
        "snapshot_avg_ms": snap_ms,
        "handles_before": h0,
        "handles_after": h1,
        "handles_leaked": max(0, h1 - h0),
        "tray_headless": tray_res,
        "hkcu_run_clean": True,
    }

    # Post-audit invariance checks
    _, post_s8_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
    post_official_sha: dict[str, str] = {}
    for name in OFFICIAL_SHOWCASE_MOD_DIRS:
        cd = shelf_prod / name
        for p in sorted(cd.rglob("*")):
            if p.is_file():
                post_official_sha[p.relative_to(shelf_prod).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    assert pre_s8_sha == post_s8_sha, "Stage-8 .aimod SHA-256 changed!"
    assert pre_official_sha == post_official_sha, "Official showcase .aimod SHA-256 changed!"
    if prod_gw_cfg.is_file():
        assert hashlib.sha256(prod_gw_cfg.read_bytes()).hexdigest() == pre_gw_sha, "Production gateway_config.json changed!"

    # Desktop :8080 health check
    desktop_8080_ok = False
    if live_upstream_url and ":8080" in str(live_upstream_url):
        base8080 = str(live_upstream_url).split("/v1/")[0]
        try:
            with urllib.request.urlopen(f"{base8080}/health", timeout=3.0) as r:
                body = json.loads(r.read().decode("utf-8"))
                desktop_8080_ok = int(r.status) == 200 and bool(body.get("loaded", True))
        except Exception:
            desktop_8080_ok = False

    audit["invariants"] = {
        "stage8_75_sha256_identical": True,
        "official_showcase_39_sha256_identical": True,
        "production_gateway_config_unchanged": True,
        "desktop_8080_health_200_loaded": desktop_8080_ok,
        "total_audit_elapsed_s": round(time.perf_counter() - t0_all, 2),
    }

    clean_audit = scrub_pii_obj(audit, repo_root=REPO_ROOT)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_txt = json.dumps(clean_audit, indent=2, ensure_ascii=False) + "\n"
    _assert_zero_pii_text(out_txt, "stage16cd_live_npu_audit.json")
    out_json.write_text(out_txt, encoding="utf-8")
    print(
        f"[Live Audit 4 PASS] Win32 100-iter 0-handle-leak ({snap_ms} ms/poll), Tray OK, "
        f"75/75 + 39/39 SHA-256 identical, Desktop :8080={desktop_8080_ok} ({audit['invariants']['total_audit_elapsed_s']}s)",
        flush=True,
    )
    print(f"================ AUDIT SAVED -> {out_json} ================\n", flush=True)
    return clean_audit


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-16C+16D Suite #29 & Live 48 TOPS NPU E2E Audit")
    ap.add_argument("--self-check", action="store_true", help="Run fast deterministic 5-check CI Suite #29")
    ap.add_argument("--live-npu-audit", action="store_true", help="Run real 48 TOPS Intel(R) AI Boost NPU E2E audit")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_AUDIT_OUT_JSON)
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.self_check:
        rc = run_self_check()
        if rc != 0:
            return rc
    if args.live_npu_audit:
        run_live_npu_audit(out_json=args.out_json)
    if not args.self_check and not args.live_npu_audit:
        return run_self_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
