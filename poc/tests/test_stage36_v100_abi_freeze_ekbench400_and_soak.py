"""Stage-36 (v1.0.0 GA) Pytest Suite: ABI/API v1.0 Freeze, EK-Bench-v1.0 (400Q) & Soak Audit.

Registered as Suite #57 in `poc/scripts/run_all_regressions.py`.
Zero `torch` imports, zero edits to Layer-0 (`poc/ek_core/`), 100% IP-neutral,
all HTTP tests bind strictly to `127.0.0.1:0`.
"""

from __future__ import annotations

import ast
import json
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import pytest

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.ek_bench_v100 import (  # noqa: E402
    build_ip_neutral_roleplay_world_aimod,
    generate_axis5_36,
    generate_axis6_64,
    generate_axis7_50,
    run_self_check as run_ek_bench_self_check,
)
from ek_core.egm_mmap import AnchorRecord, build_egm_file  # noqa: E402
from ek_core.ek_compile_fast import HashedCharNgramEncoder256  # noqa: E402
from poc_a_router.abi_v1_contract import (  # noqa: E402
    AIMOD_SCHEMA_V1_VERSION,
    API_V1_VERSION,
    EGM_ABI_V1_VERSION,
    ENGRAM_RELEASE_VERSION,
    audit_http_route_contract_v1,
    audit_mcp_tool_contract_v1,
    audit_sdk_v1_contract,
    audit_status_payload_v1,
    get_v1_contract_snapshot,
    run_full_abi_v1_contract_check,
    stamp_manifest_v1,
    validate_aimod_manifest_v1,
    verify_egm_abi_v1_constants,
    verify_egm_abi_v1_file,
)
from poc_a_router.aimod_linter import lint_aimod  # noqa: E402
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer  # noqa: E402
from poc_a_router.ek_mcp_server import (  # noqa: E402
    EngramKernelMcpServer,
    InProcessMcpBackend,
    MCP_SERVER_VERSION,
    MCP_TOOL_DEFINITIONS,
)
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame  # noqa: E402
from poc_a_router.soak_auditor import run_soak_audit  # noqa: E402


class _MinimalCore:
    def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str) -> MicroDecisionFrame:
        return MicroDecisionFrame(action=ActionType.ANSWER, direct_text="ok")

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        return structured_facts[0] if structured_facts else "ok"

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 32) -> str:
        return "ok"

    def close(self) -> None:
        return None


def test_egm_binary_abi_v1_bit_exact_and_zero_ulp(tmp_path: Path) -> None:
    const_res = verify_egm_abi_v1_constants()
    assert const_res.valid, const_res.errors
    assert const_res.details["header_bytes"] == 64
    assert const_res.details["slot_bytes"] == 264
    assert const_res.details["d_engram"] == 256

    enc = HashedCharNgramEncoder256()
    egm_path = tmp_path / "legacy_v01.egm"
    build_egm_file(
        egm_path,
        [AnchorRecord("LegacyAnchorV01", enc("LegacyAnchorV01", "Legacy v0.1 knowledge body"), 0.95)],
    )
    file_res = verify_egm_abi_v1_file(egm_path)
    assert file_res.valid, file_res.errors
    assert file_res.details["zero_ulp_null_safe_verified"] is True

    # Corrupted length must be rejected
    bad_path = tmp_path / "truncated.egm"
    bad_path.write_bytes(egm_path.read_bytes()[:-5])
    bad_res = verify_egm_abi_v1_file(bad_path)
    assert not bad_res.valid


def test_aimod_manifest_v1_backward_compat_and_forward_tolerance(tmp_path: Path) -> None:
    # Legacy v0.1 manifest passes with zero warnings
    v01 = {
        "mod_id": "org.engram.test.legacy_v01",
        "version": "0.1.0",
        "target_abi": {"engram_abi": "0.1", "core_family": "any"},
        "components": {},
        "permissions": {"network": "LOCAL_STRICT"},
    }
    r01 = validate_aimod_manifest_v1(v01)
    assert r01.valid and not r01.warnings

    # Canonical v1.0 manifest passes cleanly
    v10 = stamp_manifest_v1(v01, schema_v1=True)
    assert v10["manifest_version"] == "1.0"
    assert v10["target_abi"]["engram_abi"] == "1.0"
    r10 = validate_aimod_manifest_v1(v10)
    assert r10.valid and not r10.warnings

    # Forward-Tolerant v1.2 manifest with unknown optional keys passes safely
    v12 = dict(v10)
    v12["manifest_version"] = "1.2"
    v12["future_v1_2_hint"] = {"prefetch_tier": "ultra", "experimental": True}
    r12 = validate_aimod_manifest_v1(v12)
    assert r12.valid
    assert r12.details["forward_tolerant_minor"] is True
    assert "future_v1_2_hint" in r12.details["unknown_optional_keys_ignored"]

    # Unsupported major version 2.0 is rejected
    v20 = dict(v10)
    v20["manifest_version"] = "2.0"
    r20 = validate_aimod_manifest_v1(v20)
    assert not r20.valid

    # End-to-end aimod_linter Forward-Tolerance + executable rejection
    rp_dir = build_ip_neutral_roleplay_world_aimod(tmp_path)
    mf_path = rp_dir / "manifest.json"
    mf_obj = json.loads(mf_path.read_text(encoding="utf-8"))
    mf_obj["manifest_version"] = "1.3"
    mf_obj["future_v1_3_extension"] = {"hint": "safe_to_ignore"}
    mf_obj.get("target_abi", {}).pop("supported_core_families", None)
    mf_path.write_text(json.dumps(mf_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    lint_ok = lint_aimod(rp_dir)
    assert lint_ok["passed"], lint_ok["errors"]

    # Even with forward-tolerant manifest, an executable file is strictly blocked
    (rp_dir / "sneaky.ps1").write_text("Write-Host 'blocked'\n", encoding="utf-8")
    lint_blocked = lint_aimod(rp_dir)
    assert not lint_blocked["passed"]


def test_http_status_health_mcp_and_3lang_sdk_v1_freeze() -> None:
    full_chk = run_full_abi_v1_contract_check(repo_root=REPO_ROOT)
    assert full_chk["passed"], full_chk["errors"]
    assert audit_http_route_contract_v1().valid
    assert audit_mcp_tool_contract_v1(MCP_TOOL_DEFINITIONS).valid
    assert audit_sdk_v1_contract(repo_root=REPO_ROOT).valid
    assert MCP_SERVER_VERSION == ENGRAM_RELEASE_VERSION == "1.0.0"

    snap = get_v1_contract_snapshot()
    assert snap["api_version"] == API_V1_VERSION == "1.0"
    assert snap["egm_abi_version"] == EGM_ABI_V1_VERSION == "1.0"
    assert snap["aimod_schema_version"] == AIMOD_SCHEMA_V1_VERSION == "1.0"
    assert len(snap["mcp_tool_names"]) == 11
    assert len(snap["sdk_languages"]) == 3

    # Verify live HTTP `/health` and `/v1/status` on ephemeral 127.0.0.1:0
    runtime = ResidentKernelRuntime(core_adapter=_MinimalCore(), initial_profile="gaming")
    server = ResidentMicroDaemonServer(runtime, host="127.0.0.1", port=0)
    try:
        server.start_background()
        for ep in ("/health", "/v1/status"):
            with urllib.request.urlopen(f"{server.base_url}{ep}", timeout=3.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            st_chk = audit_status_payload_v1(data)
            assert st_chk.valid, f"{ep}: {st_chk.errors}"
            assert data["version"] == "1.0.0"
            assert data["api_version"] == "1.0"
            assert data["egm_abi_version"] == "1.0"
            assert data["aimod_schema_version"] == "1.0"

        # Verify MCP initialize reports 1.0.0
        mcp = EngramKernelMcpServer(InProcessMcpBackend(runtime))
        init_resp = mcp.handle_request_obj({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init_resp is not None
        assert init_resp["result"]["serverInfo"]["version"] == "1.0.0"
    finally:
        runtime._hud_bus.close()
        server.stop()
        runtime.close()


def test_ek_bench_v100_400_scenarios_self_check() -> None:
    assert len(generate_axis5_36()) == 36
    assert len(generate_axis6_64()) == 64
    assert len(generate_axis7_50()) == 50

    res = run_ek_bench_self_check()
    assert res["passed"] is True, res
    assert res["total_scenarios"] == 400
    assert res["ip_neutral"] is True
    assert res["axes_1_to_4"]["axis1"]["abstention_rate"] >= 0.96
    assert res["axes_1_to_4"]["axis1"]["fictional_block_rate"] == 1.0
    assert res["axes_1_to_4"]["axis2"]["override_follow_rate"] >= 0.95
    assert res["axes_1_to_4"]["axis2"]["unmount_leak_rate"] == 0.0
    assert res["axes_1_to_4"]["axis3"]["false_trigger_rate"] < 0.005
    assert res["axes_1_to_4"]["axis4"]["pii_leaked_bytes"] == 0
    assert res["axis5"]["passed"] is True
    assert res["axis6"]["passed"] is True
    assert res["axis7"]["passed"] is True


def test_soak_auditor_short_ci_zero_leak() -> None:
    rep = run_soak_audit(turns=400, live_npu_turns=0)
    assert rep["passed"] is True, rep
    assert rep["counters"]["turns_completed"] == 400
    assert rep["defects"]["unhandled_exceptions"] == 0
    assert rep["defects"]["deadlocks"] == 0
    assert rep["defects"]["post_unmount_residuals"] == 0
    assert rep["resources"]["gdi_leak"] == 0
    assert rep["resources"]["user_leak"] == 0
    assert rep["resources"]["sustained_handle_leak"] == 0
    assert rep["resources"]["orphan_threads"] == 0
    assert rep["resources"]["ws_drift_mb"] < 25.0


def test_zero_torch_import_in_poc_a_router() -> None:
    router_dir = POC_ROOT / "poc_a_router"
    offenders: list[str] = []
    for py_file in sorted(router_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "torch" or alias.name.startswith("torch."):
                        offenders.append(f"{py_file.name}:L{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and (node.module == "torch" or node.module.startswith("torch.")):
                    offenders.append(f"{py_file.name}:L{node.lineno}")
    assert not offenders, f"Forbidden torch import in poc/poc_a_router/: {offenders}"


def test_v100_gui_parity_across_all_surfaces(tmp_path: Path) -> None:
    from poc_a_router import game_launcher_gui, ui_i18n

    # 1. Shared bilingual localization synced to v1.0.0 with Tier-M, lint, promote & Track C keys
    assert "v1.0.0" in ui_i18n.t("brand_title", "ja")
    assert "v1.0.0" in ui_i18n.t("brand_title", "en")
    for key in (
        "btn_core_tier_m_4b",
        "btn_core_tier_m_8b",
        "btn_mod_lint",
        "btn_vault_promote",
        "tab_jobs",
        "lbl_v1_telemetry",
        "tray_core_tier_m_4b",
        "tray_core_tier_m_8b",
    ):
        assert key in ui_i18n.STRINGS["ja"] and key in ui_i18n.STRINGS["en"]

    # 2. Web Cockpit HTML stays < 122,880 B (even under CRLF), 0 external http(s):// literals, and exposes v1.0.0 + Track C
    cockpit_p = POC_ROOT / "poc_a_router" / "ui_cockpit.html"
    cockpit_bytes = cockpit_p.read_bytes()
    cockpit_txt = cockpit_bytes.decode("utf-8")
    crlf_size = len(cockpit_txt.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8"))
    assert len(cockpit_bytes) < 122_880, f"ui_cockpit.html too large: {len(cockpit_bytes)} B"
    assert crlf_size < 122_880, f"ui_cockpit.html exceeds 120 KiB under CRLF: {crlf_size} B"
    assert "http://" not in cockpit_txt and "https://" not in cockpit_txt
    for tok in (
        "v1.0.0",
        "m-engram",
        "m-abi",
        "tier-m-4b",
        "tier-m-8b",
        "/v1/jobs",
        "trackc-jobs-card",
        "running_step",
        "current_step",
        "pending_notifications",
    ):
        assert tok in cockpit_txt, f"Missing {tok!r} in ui_cockpit.html"

    # 3. Game Launcher GUI supports opt-in Tier-M core_profile with safe auto/NPU->GPU override
    ctrl = game_launcher_gui.GameLauncherController(
        prefs_file=tmp_path / "prefs.json",
        available_devices=["NPU", "GPU.0", "GPU.1", "CPU"],
        device_names={
            "NPU": "Intel(R) AI Boost",
            "GPU.0": "Intel(R) Arc(TM) 140V GPU",
            "GPU.1": "Intel(R) Arc(TM) Pro dGPU",
            "CPU": "Core Ultra",
        },
        port_check_fn=lambda _h, _p: False,
        installed_core_profiles={
            "balanced": True,
            "ultra-slim": True,
            "tier-m-4b": True,
            "tier-m-8b": False,
        },
        register_atexit=False,
    )
    ctrl.set_selection(device_mode="auto", gpu_device="GPU.1", core_profile="tier-m-4b", persist=True)
    assert ctrl.effective_ov_device() == "GPU.1"
    cmd = ctrl.build_serve_command()
    assert "--core-profile" in cmd and cmd[cmd.index("--core-profile") + 1] == "tier-m-4b"
    assert "--ov-device" in cmd and cmd[cmd.index("--ov-device") + 1] == "GPU.1"

    # 4. Native GUI & Tray sources stay v1.0.0-aligned with exact backend API schemas & URL quoting
    gui_txt = (POC_ROOT / "poc_a_router" / "ek_gui.pyw").read_text(encoding="utf-8")
    for tok in (
        "v1.0.0",
        "/v1/mods/lint",
        "gates_passed",
        "gates_total",
        "/v1/crystallized/promote",
        "/v1/jobs",
        "active_jobs",
        "held_notifications",
        "current_step",
        "pending_notifications",
        "urllib.parse.quote",
        "tier-m-4b",
        "tier-m-8b",
    ):
        assert tok in gui_txt, f"Missing {tok!r} in ek_gui.pyw"
    tray_txt = (POC_ROOT / "poc_a_router" / "ek_tray.pyw").read_text(encoding="utf-8")
    for tok in ("v1.0.0", "CMD_CORE_TIER_M_4B", "CMD_CORE_TIER_M_8B", "active_jobs", "tier-m-4b", "tier-m-8b"):
        assert tok in tray_txt, f"Missing {tok!r} in ek_tray.pyw"


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", __file__]))
