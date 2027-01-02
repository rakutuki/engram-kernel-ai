#!/usr/bin/env python3
"""Unified Zero-Dependency Regression Runner for engram-kernel-ai (Stage 1..36).

Dispatches all 58 main regression suites + 2 standalone auxiliary self-checks (60 total)
using their exact required invocation modes (direct script, pytest with strict
non-zero collection check, or --self-check) and verifies the Layer-0 `poc/ek_core/`
freeze invariant (`git diff v0.2.0 -- poc/ek_core/` == 0 bytes).

Usage:
    poc\\.venv\\Scripts\\python.exe poc\\scripts\\run_all_regressions.py
    poc\\.venv\\Scripts\\python.exe poc\\scripts\\run_all_regressions.py --list
    poc\\.venv\\Scripts\\python.exe poc\\scripts\\run_all_regressions.py --filter stage32
    poc\\.venv\\Scripts\\python.exe poc\\scripts\\run_all_regressions.py --skip-npu-lora --fail-fast
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class SuiteSpec:
    index: int
    name: str
    kind: str  # "direct" | "pytest" | "self_check"
    rel_path: str
    group: str  # "tests" | "poc_b_socket" | "poc_a_router" | "aux"


ALL_SUITES: List[SuiteSpec] = [
    # --- A. poc/tests/ direct-python suites (11) ---
    SuiteSpec(1, "test_ek_core_e2e", "direct", "poc/tests/test_ek_core_e2e.py", "tests"),
    SuiteSpec(2, "test_poc_b_socket", "direct", "poc/tests/test_poc_b_socket.py", "tests"),
    SuiteSpec(3, "test_poc_a_router_e2e", "direct", "poc/tests/test_poc_a_router_e2e.py", "tests"),
    SuiteSpec(4, "test_aimod_compiler_and_loader_e2e", "direct", "poc/tests/test_aimod_compiler_and_loader_e2e.py", "tests"),
    SuiteSpec(5, "test_openai_http_e2e", "direct", "poc/tests/test_openai_http_e2e.py", "tests"),
    SuiteSpec(6, "test_stage1_p0_fixes", "direct", "poc/tests/test_stage1_p0_fixes.py", "tests"),
    # --- B. poc/poc_b_socket/ --self-check suites (21) ---
    SuiteSpec(7, "stage1_hf_grafting_mini", "self_check", "poc/poc_b_socket/run_hf_grafting_mini.py", "poc_b_socket"),
    SuiteSpec(8, "stage2_zeroshot_egm", "self_check", "poc/poc_b_socket/run_stage2_zeroshot_egm.py", "poc_b_socket"),
    SuiteSpec(9, "stage3_sidecar_and_cvec", "self_check", "poc/poc_b_socket/run_stage3_sidecar_and_cvec.py", "poc_b_socket"),
    SuiteSpec(10, "stage4_npu_hal_verify", "self_check", "poc/poc_b_socket/run_stage4_npu_hal_verify.py", "poc_b_socket"),
    SuiteSpec(11, "stage5_awq_and_crystallize", "self_check", "poc/poc_b_socket/run_stage5_awq_and_crystallize.py", "poc_b_socket"),
    SuiteSpec(12, "stage6_quant_and_daemon", "self_check", "poc/poc_b_socket/run_stage6_quant_and_daemon.py", "poc_b_socket"),
    SuiteSpec(13, "stage7_sdk_mcp_and_10mod", "self_check", "poc/poc_b_socket/run_stage7_sdk_mcp_and_10mod.py", "poc_b_socket"),
    SuiteSpec(14, "stage8_ek_bench_mini_250", "self_check", "poc/poc_b_socket/run_stage8_ek_bench_mini_250.py", "poc_b_socket"),
    SuiteSpec(15, "stage9_mod_shelf_and_gui", "self_check", "poc/poc_b_socket/run_stage9_mod_shelf_and_gui.py", "poc_b_socket"),
    SuiteSpec(16, "stage10_harness_triage_gateway", "self_check", "poc/poc_b_socket/run_stage10_harness_triage_gateway.py", "poc_b_socket"),
    SuiteSpec(17, "stage11_hermes_dogfood_setup", "self_check", "poc/poc_b_socket/run_stage11_hermes_dogfood_setup.py", "poc_b_socket"),
    SuiteSpec(18, "stage12_vocab_surgery_52k", "self_check", "poc/poc_b_socket/run_stage12_vocab_surgery_52k.py", "poc_b_socket"),
    SuiteSpec(19, "stage13_zero_drift_and_triage_head", "self_check", "poc/poc_b_socket/run_stage13_zero_drift_and_triage_head.py", "poc_b_socket"),
    SuiteSpec(20, "stage13_5_pre_lmhead_and_friction", "self_check", "poc/poc_b_socket/run_stage13_5_pre_lmhead_and_friction.py", "poc_b_socket"),
    SuiteSpec(21, "stage14a_slim_prep_and_bundle", "self_check", "poc/poc_b_socket/run_stage14a_slim_prep_and_bundle.py", "poc_b_socket"),
    SuiteSpec(22, "stage14b_auto_colab_and_npu_cert", "self_check", "poc/poc_b_socket/run_stage14b_auto_colab_and_npu_cert.py", "poc_b_socket"),
    SuiteSpec(23, "stage14c_precision_recovery_and_promotion", "self_check", "poc/poc_b_socket/run_stage14c_precision_recovery_and_promotion.py", "poc_b_socket"),
    SuiteSpec(24, "stage14d_kl_anchor_116b_and_promotion", "self_check", "poc/poc_b_socket/run_stage14d_kl_anchor_116b_and_promotion.py", "poc_b_socket"),
    SuiteSpec(25, "stage14e_npu40xx_quant_rescue_and_promotion", "self_check", "poc/poc_b_socket/run_stage14e_npu40xx_quant_rescue_and_promotion.py", "poc_b_socket"),
    SuiteSpec(26, "stage14f_full_primary_promotion", "self_check", "poc/poc_b_socket/run_stage14f_full_primary_promotion.py", "poc_b_socket"),
    SuiteSpec(27, "stage15_mod_studio_and_dual_profile", "self_check", "poc/poc_b_socket/run_stage15_mod_studio_and_dual_profile.py", "poc_b_socket"),
    # --- C. poc/poc_a_router/ --self-check suites (11) ---
    SuiteSpec(28, "stage16ab_tray_and_cockpit_v2", "self_check", "poc/poc_a_router/run_stage16ab_tray_and_cockpit_v2.py", "poc_a_router"),
    SuiteSpec(29, "stage16cd_doctor_studio_and_autogame", "self_check", "poc/poc_a_router/run_stage16cd_doctor_studio_and_autogame.py", "poc_a_router"),
    SuiteSpec(30, "stage17_npu_turbo_and_translator", "self_check", "poc/poc_a_router/run_stage17_npu_turbo_and_translator.py", "poc_a_router"),
    SuiteSpec(31, "stage18_screen_ocr_and_hud_bus", "self_check", "poc/poc_a_router/run_stage18_screen_ocr_and_hud_bus.py", "poc_a_router"),
    SuiteSpec(32, "stage19_voice_io_stt_tts_bridge", "self_check", "poc/poc_a_router/run_stage19_voice_io_stt_tts_bridge.py", "poc_a_router"),
    SuiteSpec(33, "stage20_streaming_tts_and_preemption", "self_check", "poc/poc_a_router/run_stage20_streaming_tts_and_preemption.py", "poc_a_router"),
    SuiteSpec(34, "stage21_oss_release_readiness", "self_check", "poc/poc_a_router/run_stage21_oss_release_readiness.py", "poc_a_router"),
    SuiteSpec(35, "stage23_native_gui_and_i18n", "self_check", "poc/poc_a_router/run_stage23_native_gui_and_i18n.py", "poc_a_router"),
    SuiteSpec(36, "stage24_ssd_deep_vault", "self_check", "poc/poc_a_router/run_stage24_ssd_deep_vault.py", "poc_a_router"),
    SuiteSpec(37, "stage25_precrystallized_npu_bench", "self_check", "poc/poc_a_router/run_stage25_precrystallized_npu_bench.py", "poc_a_router"),
    SuiteSpec(38, "stage26_v080_release_audit", "self_check", "poc/poc_a_router/run_stage26_v080_release_audit.py", "poc_a_router"),
    # --- D. Stage 27..32.1 poc/tests/ suites (8: 5 direct + 3 pytest) ---
    SuiteSpec(39, "test_stage27_v09_frontline_agent", "direct", "poc/tests/test_stage27_v09_frontline_agent.py", "tests"),
    SuiteSpec(40, "test_stage28_game_roleplay_engine", "direct", "poc/tests/test_stage28_game_roleplay_engine.py", "tests"),
    SuiteSpec(41, "test_stage29_game_launcher_gui", "direct", "poc/tests/test_stage29_game_launcher_gui.py", "tests"),
    SuiteSpec(42, "test_stage29_1_launcher_hardening", "direct", "poc/tests/test_stage29_1_launcher_hardening.py", "tests"),
    SuiteSpec(43, "test_stage30a_personabridge_and_rp_lora", "direct", "poc/tests/test_stage30a_personabridge_and_rp_lora.py", "tests"),
    SuiteSpec(44, "test_stage30c_port_5route_utterance_multilayer", "pytest", "poc/tests/test_stage30c_port_5route_utterance_multilayer.py", "tests"),
    SuiteSpec(45, "test_stage31_dialogue_bank_and_grounded_rp", "pytest", "poc/tests/test_stage31_dialogue_bank_and_grounded_rp.py", "tests"),
    SuiteSpec(46, "test_stage32_domain_focus_and_priority", "pytest", "poc/tests/test_stage32_domain_focus_and_priority.py", "tests"),
    SuiteSpec(47, "test_stage33a_tier_m_profile_and_parity", "pytest", "poc/tests/test_stage33a_tier_m_profile_and_parity.py", "tests"),
    SuiteSpec(48, "test_stage33b_tier_m_builder_and_gpu_parity", "pytest", "poc/tests/test_stage33b_tier_m_builder_and_gpu_parity.py", "tests"),
    SuiteSpec(49, "stage33b_tier_m_gpu_parity_bench", "self_check", "poc/poc_a_router/run_stage33b_tier_m_gpu_parity_bench.py", "poc_a_router"),
    SuiteSpec(50, "test_stage33c_tier_m_vram_multiplex_and_multitier_forge", "pytest", "poc/tests/test_stage33c_tier_m_vram_multiplex_and_multitier_forge.py", "tests"),
    SuiteSpec(51, "stage33c_vram_engram_and_multiplex_bench", "self_check", "poc/poc_a_router/run_stage33c_vram_engram_and_multiplex_bench.py", "poc_a_router"),
    SuiteSpec(52, "test_stage34_studio_v3_and_lint_mod", "pytest", "poc/tests/test_stage34_studio_v3_and_lint_mod.py", "tests"),
    SuiteSpec(53, "stage34_studio_v3_e2e_audit", "self_check", "poc/poc_a_router/run_stage34_studio_v3_e2e_audit.py", "poc_a_router"),
    SuiteSpec(54, "test_stage35_async_dual_brain_and_sdk_v1", "pytest", "poc/tests/test_stage35_async_dual_brain_and_sdk_v1.py", "tests"),
    SuiteSpec(55, "stage35_async_dual_brain_audit", "self_check", "poc/poc_a_router/run_stage35_async_dual_brain_audit.py", "poc_a_router"),
    SuiteSpec(56, "test_stage33_personabridge2_smart_hybrid_and_diegetic_meta", "pytest", "poc/tests/test_stage33_personabridge2_smart_hybrid_and_diegetic_meta.py", "tests"),
    SuiteSpec(57, "test_stage36_v100_abi_freeze_ekbench400_and_soak", "pytest", "poc/tests/test_stage36_v100_abi_freeze_ekbench400_and_soak.py", "tests"),
    SuiteSpec(58, "stage36_v100_ga_certification_audit", "self_check", "poc/poc_a_router/run_stage36_v100_ga_certification_audit.py", "poc_a_router"),
    # --- E. Standalone auxiliary self-checks (2) ---
    SuiteSpec(59, "aux_build_tier_m_ov_ir", "self_check", "poc/scripts/build_tier_m_ov_ir.py", "aux"),
    SuiteSpec(60, "aux_forge_aimod_via_architecture", "self_check", "poc/scripts/forge_aimod_via_architecture.py", "aux"),
]


@dataclass
class SuiteResult:
    index: int
    name: str
    kind: str
    rel_path: str
    passed: bool
    returncode: int
    duration_sec: float
    detail: str


def _resolve_python(explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    venv_py = REPO_ROOT / "poc" / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return str(venv_py)
    return sys.executable


def _check_layer0_freeze() -> tuple[bool, str]:
    """Verify `git diff v0.2.0 -- poc/ek_core/` is 0 bytes (when tag exists)."""
    tag_check = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "v0.2.0"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if tag_check.returncode != 0:
        return True, "SKIP (tag v0.2.0 not present in this checkout)"
    diff = subprocess.run(
        ["git", "diff", "v0.2.0", "--", "poc/ek_core/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
    )
    if diff.returncode != 0:
        return False, f"git diff failed (rc={diff.returncode})"
    nbytes = len(diff.stdout)
    if nbytes != 0:
        return False, f"Layer-0 violation: poc/ek_core/ diff vs v0.2.0 is {nbytes} bytes (must be 0)"
    return True, "PASS (0 bytes diff vs v0.2.0)"


def _run_suite(spec: SuiteSpec, python_exe: str, env: dict[str, str], timeout_sec: int) -> SuiteResult:
    target = REPO_ROOT / spec.rel_path
    if not target.is_file():
        return SuiteResult(spec.index, spec.name, spec.kind, spec.rel_path, False, 127, 0.0, f"missing file: {spec.rel_path}")

    if spec.kind == "direct":
        cmd = [python_exe, str(target)]
    elif spec.kind == "pytest":
        cmd = [python_exe, "-m", "pytest", "-q", str(target)]
    elif spec.kind == "self_check":
        cmd = [python_exe, str(target), "--self-check"]
    else:
        raise ValueError(f"Unknown suite kind: {spec.kind}")

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        dt = time.perf_counter() - t0
        return SuiteResult(spec.index, spec.name, spec.kind, spec.rel_path, False, 124, dt, f"TIMEOUT after {timeout_sec}s")

    dt = time.perf_counter() - t0
    combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    passed = proc.returncode == 0
    detail = ""

    # Guard against Silent Zero-Test execution in pytest suites.
    if spec.kind == "pytest":
        m = re.search(r"(\d+)\s+passed", combined)
        if not m or int(m.group(1)) <= 0 or "no tests ran" in combined.lower():
            passed = False
            detail = "Silent zero-test trap detected (0 tests passed)"
        else:
            detail = f"{m.group(1)} passed"

    if not passed and not detail:
        tail = [ln.strip() for ln in combined.splitlines() if ln.strip()][-6:]
        detail = " | ".join(tail) if tail else f"rc={proc.returncode}"
    elif passed and not detail:
        detail = "OK"

    return SuiteResult(spec.index, spec.name, spec.kind, spec.rel_path, passed, proc.returncode, dt, detail)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run all engram-kernel-ai regression suites (Stage 1..36).")
    parser.add_argument("--python", default=None, help="Explicit Python executable path (defaults to poc/.venv).")
    parser.add_argument("--filter", default=None, help="Case-insensitive substring filter on suite name or path.")
    parser.add_argument("--main-only", action="store_true", help="Run only main suites (exclude auxiliary scripts).")
    parser.add_argument("--skip-layer0-check", action="store_true", help="Skip git diff v0.2.0 -- poc/ek_core/ check.")
    parser.add_argument("--skip-npu-lora", action="store_true", help="Set EK_SKIP_NPU_LORA_TEST=1 for Stage-30A NPU LoRA check.")
    parser.add_argument("--fail-fast", action="store_true", help="Abort immediately on the first failing suite.")
    parser.add_argument("--timeout", type=int, default=300, help="Per-suite timeout in seconds (default: 300).")
    parser.add_argument("--list", action="store_true", help="Print matched suites and exit without running.")
    parser.add_argument("--json-out", default=None, help="Optional JSON path to write structured summary.")
    args = parser.parse_args(argv)

    selected = list(ALL_SUITES)
    if args.main_only:
        selected = [s for s in selected if s.group != "aux"]
    if args.filter:
        needle = args.filter.lower()
        selected = [s for s in selected if needle in s.name.lower() or needle in s.rel_path.lower()]

    if args.list:
        for s in selected:
            print(f"[{s.index:02d}] ({s.kind:10s}) {s.name:44s} -> {s.rel_path}")
        print(f"Total matched: {len(selected)}")
        return 0

    if not selected:
        print("ERROR: No regression suites matched the given filter.", file=sys.stderr)
        return 2

    python_exe = _resolve_python(args.python)
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    if args.skip_npu_lora:
        env["EK_SKIP_NPU_LORA_TEST"] = "1"

    print(f"=== engram-kernel-ai Regression Runner ({len(selected)} suites) ===")
    print(f"Python: {python_exe}")

    layer0_ok, layer0_msg = (True, "SKIP") if args.skip_layer0_check else _check_layer0_freeze()
    print(f"[Layer-0 Freeze] {layer0_msg}")
    if not layer0_ok:
        return 1

    results: List[SuiteResult] = []
    t_start = time.perf_counter()
    for spec in selected:
        res = _run_suite(spec, python_exe, env, args.timeout)
        results.append(res)
        status = "PASS" if res.passed else "FAIL"
        print(f"[{res.index:02d}/{len(ALL_SUITES)}] {status:4s} ({res.duration_sec:6.2f}s) {res.name} :: {res.detail}", flush=True)
        if not res.passed and args.fail_fast:
            break

    total_sec = time.perf_counter() - t_start
    passed_count = sum(1 for r in results if r.passed)
    failed = [r for r in results if not r.passed]

    print(f"\n=== Summary: {passed_count}/{len(results)} PASS in {total_sec:.2f}s ===")
    if failed:
        print("Failed suites:")
        for r in failed:
            print(f"  - [{r.index:02d}] {r.name} (rc={r.returncode}): {r.detail}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "python": python_exe,
            "layer0_freeze": {"ok": layer0_ok, "detail": layer0_msg},
            "passed": passed_count,
            "total": len(results),
            "duration_sec": round(total_sec, 3),
            "results": [asdict(r) for r in results],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0 if (layer0_ok and not failed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
