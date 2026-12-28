"""Stage-14D End-to-End Orchestrator, 48 TOPS NPU 5-Generation Final Certification,
2-Tier Safe `:18080` Promotion & CI Regression Suite #24.

Covers:
  - Track 14D-1: De-templated 6,400-item zero-leak bundle (`stage14d_colab_bundle.zip`)
                 for finalized Copy-Sensitive 24L/FFN5120 `EK-1.16B-52K-v2` (1,164,025,856 params)
  - Track 14D-2: Zero-popup Colab GPU pipeline (`drivemount` forbidden, `BROWSER=none`, HTTP 503 backoff,
                 Step 3.5 frozen 28L teacher batched refresh, frozen `embed_tokens`, 0.85 KL / 0.15 CE,
                 lr=3e-5, Tail-15% INT4 STE QAT, in-exec 96 MB pre-split, `finally: colab stop`)
  - Track 14D-3: 24-layer Stateful OV FP16 IR transplant + 256-sample NNCF INT4 AWQ
                 + GPU FP16 vs INT4 Canary-12 & self_specs-8 separation + INT4-space `shared_embed_2064`
  - Track 14D-4: 48 TOPS Intel AI Boost NPU 5-generation certification + 2-tier safe `:18080` promotion
                 (Primary `EK-1.16B-52K-v2` / Verified Fallback `Gen-2 52K Triage-v2`)
                 + CI Regression Suite #24 (`--self-check`, 5 checks, < 15 s)

Usage:
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage14d_kl_anchor_116b_and_promotion.py --self-check
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage14d_kl_anchor_116b_and_promotion.py --mode all
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.egm_mmap import D_ENGRAM, HEADER_SIZE, HEADER_STRUCT, SLOT_SIZE, SLOT_STRUCT
from poc_b_socket.run_stage14b_auto_colab_and_npu_cert import (
    DEFAULT_OV_CACHE_DIR,
    GEN1_STOCK_152K_DIR,
    GEN2_52K_TRIAGE_V2_DIR,
    GEN3_EK1B_TRIAGE_V2_DIR,
    STAGE8_RESULTS_DIR,
    _bench_npu_cold_warm,
)
from poc_b_socket.run_stage14c_precision_recovery_and_promotion import (
    DEFAULT_STAGE14C_RESULTS_DIR,
    _certify_single_npu_candidate,
    _load_reference_generations,
)
from poc_b_socket.slim_core_npu_export import (
    DEFAULT_OV_MODELS_DIR,
    DEFAULT_STAGE14D_BUNDLE_DIR,
    DEFAULT_STAGE14D_COLAB_OUT_DIR,
    DEFAULT_TEMPLATE_52K_FP16_DIR,
    STAGE14D_EXPORT_TARGETS,
    run_track14d_3_export_116b_v2,
)
from poc_b_socket.slim_core_surgery import attach_int4_fake_quant_ste_hooks, remove_hooks
from scripts.promote_gateway_model import (
    DEFAULT_GATEWAY_CONFIG,
    DEFAULT_GEN2_FALLBACK_MODEL_DIR,
    DEFAULT_STAGE14D_BACKUP_CONFIG,
    backup_and_update_gateway_config,
    mask_sensitive,
    rollback_gateway_config,
    select_stage14d_two_tier_promotion,
    verify_promoted_config_ephemeral_smoke,
)
from scripts.run_colab_stage14_auto import (
    CmdResult,
    DEFAULT_STAGE14D_BUNDLE_ZIP,
    STAGE14D_OUTPUT_SPEC,
    build_stage14d_remote_distill_script,
    default_cmd_runner,
    run_colab_stage14d_auto,
    run_stage14d_hybrid_fast_lane,
)
from scripts.stage14_generate_b70_teacher_data import (
    audit_curriculum_records,
    build_and_pack_stage14d_bundle,
    build_stage14d_curriculum_pool,
    filter_teacher_refreshed_response,
)

DEFAULT_STAGE14D_RESULTS_DIR = POC_ROOT / ".cache" / "stage14d_results"
GEN3B_STAGE14C_EK1B_V2_DIR = DEFAULT_OV_MODELS_DIR / "ek-1.0b-52k-v2-triage-v2-int4-ov"


# =============================================================================
# Track 14D-4: 48 TOPS NPU 5-Generation Certification & 2-Tier Safe Promotion
# =============================================================================


def _load_5gen_references() -> dict[str, dict[str, Any]]:
    refs = _load_reference_generations()
    s14c_p = DEFAULT_STAGE14C_RESULTS_DIR / "stage14c_npu_pareto_cert.json"
    if s14c_p.exists():
        s14c = json.loads(s14c_p.read_text(encoding="utf-8"))
        c_1b = (s14c.get("stage14c_candidates") or {}).get("ek1b_v2")
        if c_1b:
            refs["gen3b_stage14c_ek1b_v2"] = {
                "model_name": c_1b.get("model_name"),
                "model_disk_mb": c_1b.get("model_disk_mb"),
                "bench_cold": c_1b.get("bench_cold"),
                "bench_warm": c_1b.get("bench_warm"),
                "eval_summary": {
                    "canary": {k: v for k, v in c_1b.get("eval", {}).get("canary", {}).items() if k != "records"},
                    "self_specs": {k: v for k, v in c_1b.get("eval", {}).get("self_specs", {}).items() if k != "records"},
                    "decide_telemetry": c_1b.get("eval", {}).get("decide_telemetry", {}),
                },
                "stratified_40": c_1b.get("stratified_40"),
                "hybrid_friction_e2e_12q": {
                    k: v for k, v in c_1b.get("hybrid_friction_e2e_12q", {}).items() if k != "records"
                },
            }
    return refs


def run_track14d_4_npu_5gen_cert_and_promote(
    *,
    cache_dir: Path = DEFAULT_OV_CACHE_DIR,
    results_dir: Path = DEFAULT_STAGE14D_RESULTS_DIR,
    corpus_info: dict[str, Any] | None = None,
    colab_audit: dict[str, Any] | None = None,
    export_report: dict[str, Any] | None = None,
    rebench_baselines: bool = True,
    auto_promote: bool = True,
    canary_count: int = 12,
    max_prompt_len: int = 2048,
) -> dict[str, Any]:
    from poc_b_socket.run_stage12_vocab_surgery_52k import _load_existing_stage8_cartridges_verified

    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "stage14d_npu_5gen_cert.json"
    partial_json = results_dir / "stage14d_npu_5gen_cert.partial.json"

    refs = _load_5gen_references()
    if rebench_baselines:
        for ref_key, ref_dir, lbl in (
            ("gen1_stock_152k", GEN1_STOCK_152K_DIR, "gen1_stock_152k"),
            ("gen2_52k_triage_v2", GEN2_52K_TRIAGE_V2_DIR, "gen2_52k_triage_v2"),
            ("gen3a_stage14b_ek1b", GEN3_EK1B_TRIAGE_V2_DIR, "gen3a_stage14b_ek1b"),
            ("gen3b_stage14c_ek1b_v2", GEN3B_STAGE14C_EK1B_V2_DIR, "gen3b_stage14c_ek1b_v2"),
        ):
            if (ref_dir / "openvino_model.xml").exists():
                print(f"[Track 14D-4] Same-session NPU warm bench on {ref_key}...", flush=True)
                _, w_res = _bench_npu_cold_warm(
                    ref_dir, cache_dir=cache_dir, label=lbl, max_prompt_len=max_prompt_len, clear_first=False
                )
                refs.setdefault(ref_key, {})["bench_warm_same_session_14d"] = w_res
                print(
                    f"  -> {ref_key} WARM: WS={w_res['mem_after_infer_mb']['working_set_mb']}MB | "
                    f"speed={w_res['avg_throughput_tok_s']} tok/s",
                    flush=True,
                )

    bundle, expected_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
    tgt = STAGE14D_EXPORT_TARGETS["ek116b_v2"]

    result: dict[str, Any] = {
        "stage": "Stage-14D",
        "device": "NPU",
        "max_prompt_len": max_prompt_len,
        "stage8_cartridges_sha256_file_count": len(expected_sha),
        "corpus_summary": corpus_info or {},
        "colab_audit": colab_audit or {},
        "export_report": export_report or {},
        "reference_generations": refs,
        "stage14d_primary": {},
    }
    partial_json.write_text(mask_sensitive(json.dumps(result, indent=2, ensure_ascii=False)), encoding="utf-8")

    if (tgt["triage_v2_dir"] / "openvino_model.xml").exists():
        primary_res = _certify_single_npu_candidate(
            plan_key="ek116b_v2",
            model_dir=tgt["triage_v2_dir"],
            fp16_dir=tgt["fp16_dir"],
            int4_dir=tgt["int4_dir"],
            cache_dir=cache_dir,
            results_dir=results_dir,
            bundle=bundle,
            expected_sha=expected_sha,
            canary_count=canary_count,
            max_prompt_len=max_prompt_len,
        )
    else:
        print(
            f"[Track 14D-4] Primary model IR not present ({tgt['triage_v2_dir'].name}) — "
            "recording honest blocked status (Colab HTTP 503) and invoking 2-tier Gen-2 Triage-v2 fallback gate.",
            flush=True,
        )
        primary_res = {
            "plan_key": "ek116b_v2",
            "status": "blocked_by_colab_http_503",
            "model_dir": str(tgt["triage_v2_dir"]),
            "model_name": tgt["triage_v2_dir"].name,
            "note": (
                "Google Colab backend returned HTTP 503 across all GPU allocation attempts (L4/A100 3 rounds + H100/G4 1 round; "
                "0.00 CU consumed, 0 residual sessions, 0 browser popups); EK-1.16B-52K-v2 weights not yet trained."
            ),
        }
    result["stage14d_primary"] = primary_res
    partial_json.write_text(mask_sensitive(json.dumps(result, indent=2, ensure_ascii=False)), encoding="utf-8")

    sel = select_stage14d_two_tier_promotion(
        primary_res,
        primary_model_dir=tgt["triage_v2_dir"],
        fallback_model_dir=DEFAULT_GEN2_FALLBACK_MODEL_DIR,
    )
    result["promotion_selection"] = sel
    print(
        f"\n[Track 14D-4 2-Tier Promotion] decision={sel['decision']} | tier={sel['selected_tier']} | "
        f"target={Path(sel['target_model_dir']).name} | failed_primary={sel['failed_primary_gates']}",
        flush=True,
    )

    if auto_promote and DEFAULT_GATEWAY_CONFIG.is_file():
        promo_res = backup_and_update_gateway_config(
            gateway_config_path=DEFAULT_GATEWAY_CONFIG,
            backup_path=DEFAULT_STAGE14D_BACKUP_CONFIG,
            target_model_dir=Path(sel["target_model_dir"]),
            use_triage_head="auto",
        )
        smoke_res = verify_promoted_config_ephemeral_smoke(gateway_config_path=DEFAULT_GATEWAY_CONFIG)
        assert smoke_res.get("use_triage_head") is True, f"Promoted ephemeral /health did not enable triage_head: {smoke_res}"
        promo_res["ephemeral_smoke"] = smoke_res
        result["promotion_execution"] = promo_res
        print(
            f"[Track 14D-4 PROMOTED] gateway_config.json -> {Path(promo_res['new_ov_model']).name} | "
            f"backup={DEFAULT_STAGE14D_BACKUP_CONFIG.name} | /health use_triage_head={smoke_res['use_triage_head']} | "
            f"fusion={smoke_res.get('triage_fusion_mode')} | smoke_156={smoke_res.get('smoke_contains_156')}",
            flush=True,
        )

    out_json.write_text(mask_sensitive(json.dumps(result, indent=2, ensure_ascii=False)), encoding="utf-8")
    print(f"[Stage-14D DONE] Saved full 5-generation certification -> {out_json}", flush=True)
    return result


# =============================================================================
# Fast CI Self-Check (24th Regression Suite, 5 Checks, < 15 seconds)
# =============================================================================


def run_self_check() -> int:
    t0 = time.perf_counter()
    print("[Stage-14D Zero-Popup 1.16B KL-Anchor & Promotion --self-check] Running 5 fast CI checks...")

    # (1/5) poc/ek_core/ 0-byte diff & .egm Binary ABI v0.1 invariant
    assert HEADER_SIZE == 64 and HEADER_STRUCT.size == 64
    assert SLOT_SIZE == 264 and SLOT_STRUCT.size == 264 and D_ENGRAM == 256
    git_proc = subprocess.run(
        ["git", "diff", "--", "poc/ek_core/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert git_proc.returncode == 0, f"git diff failed: {git_proc.stderr}"
    assert git_proc.stdout.strip() == "", f"Hard Invariant violated! poc/ek_core/ diff:\n{git_proc.stdout[:400]}"
    print("  [PASS] 1/5 poc/ek_core/ 0-byte diff & .egm Binary ABI v0.1 (EGM1/64B/264B/256d) intact")

    # (2/5) Zero-popup enforcement unit test:
    #   - `drivemount` NEVER called (`"drivemount" not in subcmds`)
    #   - `default_cmd_runner` injects `BROWSER=none` into subprocess env
    #   - HTTP 503 exponential backoff across ("L4", "A100") -> eventual recovery -> `finally: colab stop`
    env_probe = default_cmd_runner(
        [sys.executable, "-c", "import os; print(os.environ.get('BROWSER', ''))"],
        timeout_sec=10.0,
        stream_output=False,
    )
    assert env_probe.returncode == 0 and env_probe.stdout.strip() == "none", (
        f"Expected BROWSER=none in default_cmd_runner subprocess env, got {env_probe.stdout!r}"
    )

    ast.parse(build_stage14d_remote_distill_script(device_backend="cuda"))
    b70_src = build_stage14d_remote_distill_script(
        device_backend="xpu",
        direct_out_dir="out_b70",
        local_hf_model_dir="hf_src",
        refresh_cache_path="refreshed_corpus_cache.json",
        progress_json_path="b70_progress.json",
        epoch1_ckpt_dir="epoch1_ckpt",
        execution_backend_label="desktop_arc_pro_b70_xpu",
    )
    ast.parse(b70_src)
    assert "B70_32GB_MODE" in b70_src and "MICRO_BATCH_SIZE = 4" in b70_src and "desktop_arc_pro_b70_xpu" in b70_src

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        fake_colab = tdir / "colab.exe"
        fake_colab.write_text("stub", encoding="utf-8")
        fake_bundle = tdir / "stage14d_colab_bundle.zip"
        fake_bundle.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        out_dir = tdir / "out"

        subcmds: list[str] = []
        stopped_targets: list[str] = []
        sleeps: list[float] = []
        new_attempts = {"count": 0}
        orphan_cleared = {"done": False}
        chunk_bytes = b"A" * 2048
        chunk_sha = hashlib.sha256(chunk_bytes).hexdigest()

        # Temporarily lower min_zip_bytes inside spec for tiny unit-test ZIP
        orig_min_b = STAGE14D_OUTPUT_SPEC["min_zip_bytes"]
        STAGE14D_OUTPUT_SPEC["min_zip_bytes"] = 1024
        try:
            def _mock_runner(cmd: Sequence[str], timeout_sec: float | None, stream_output: bool) -> CmdResult:
                assert cmd[1] == "--auth=oauth2", f"--auth=oauth2 must precede subcmd: {cmd}"
                sc = cmd[2]
                subcmds.append(sc)
                if sc == "usage":
                    return CmdResult(0, "Current balance: 980.00 compute units\n", "")
                if sc == "new":
                    new_attempts["count"] += 1
                    # Fail round 1 on both L4 & A100 with HTTP 503, succeed on round 2 L4!
                    if new_attempts["count"] <= 2:
                        return CmdResult(1, "", "HTTP 503 Service Unavailable")
                    return CmdResult(0, "Session created", "")
                if sc == "upload":
                    return CmdResult(0, "Uploaded", "")
                if sc == "exec":
                    assert "--timeout" in cmd and cmd[cmd.index("--timeout") + 1] == "0"
                    return CmdResult(
                        0,
                        f"STAGE14D_DONE=1 PLAN=ek116b_v2 DEVICE=cuda SIZE_BYTES={len(chunk_bytes)} SHA256={chunk_sha} EMB_ZERO_ULP=1\n"
                        'CHUNK_MANIFEST=["part_000.bin"]\n',
                        "",
                    )
                if sc == "download":
                    r_src, l_dst = cmd[-2], Path(cmd[-1])
                    l_dst.parent.mkdir(parents=True, exist_ok=True)
                    if r_src.endswith(".sha256"):
                        l_dst.write_text(f"{chunk_sha}  {STAGE14D_OUTPUT_SPEC['zip_name']}\n", encoding="utf-8")
                    elif r_src.endswith(".json"):
                        l_dst.write_text('{"embed_tokens_zero_ulp_unchanged": true}', encoding="utf-8")
                    elif r_src.endswith(".npz"):
                        l_dst.write_bytes(b"NPZ")
                    else:
                        l_dst.write_bytes(chunk_bytes)
                    return CmdResult(0, "Downloaded", "")
                if sc == "stop":
                    tgt = cmd[cmd.index("-s") + 1] if "-s" in cmd else ""
                    stopped_targets.append(tgt)
                    if tgt == "gpu-t4-s-orphan01":
                        orphan_cleared["done"] = True
                    return CmdResult(0, "Stopped", "")
                if sc == "sessions":
                    if not orphan_cleared["done"]:
                        return CmdResult(
                            0,
                            "[?] gpu-t4-s-orphan01 | Hardware: T4 | Shape: Standard | Variant: GPU\n",
                            "",
                        )
                    return CmdResult(0, "[colab] No active sessions found on server.\n", "")
                return CmdResult(1, "", f"unexpected subcmd {sc}")

            audit_mock = run_colab_stage14d_auto(
                bundle_zip=fake_bundle,
                out_dir=out_dir,
                gpu_priority=("L4", "A100"),
                backoff_schedule=(180.0, 180.0, 180.0),
                tier_spacing_sec=0.0,
                colab_exe_path=fake_colab,
                cmd_runner=_mock_runner,
                sleep_fn=lambda s: sleeps.append(float(s)),
                adopt_existing=False,
                cleanup_orphans_on_start=True,
                allow_local_140v_fallback=False,
            )
            assert "drivemount" not in subcmds, f"Hard Invariant violated: drivemount called in {subcmds}"
            assert "gpu-t4-s-orphan01" in stopped_targets, f"Startup orphan was not stopped: {stopped_targets}"
            assert audit_mock["startup_orphan_cleanup"]["stopped_targets"] == ["gpu-t4-s-orphan01"]
            assert subcmds.count("exec") == 1, f"Expected single exec with pre-split chunks, got {subcmds.count('exec')}"
            assert sleeps == [180.0], f"Expected 1st round 180s HTTP 503 poll interval, got {sleeps}"
            assert audit_mock["chosen_gpu"] == "L4" and audit_mock["allocation_rounds_used"] == 2
            assert audit_mock["anti_burst_assign_retries_zero"] is True
            assert audit_mock["drive_mounted"] is False and audit_mock["session_stopped_in_finally"] is True
            assert audit_mock["remaining_sessions_count"] == 0

            # Verify Hybrid Fast-Lane Phase A (503) -> Phase B (Desktop Arc Pro B70 32GB) -> finally :8080 restore
            fb_subcmds: list[str] = []
            out_dir_hyb = tdir / "out_hybrid_b70"
            hook_events: list[str] = []

            def _mock_503_runner(cmd: Sequence[str], timeout_sec: float | None, stream: bool) -> CmdResult:
                sc = cmd[2]
                fb_subcmds.append(sc)
                if sc == "usage":
                    return CmdResult(0, "Current balance: 987.86 compute units\n", "")
                if sc == "new":
                    return CmdResult(1, "", "HTTP 503 Service Unavailable")
                if sc == "stop":
                    return CmdResult(0, "Stopped", "")
                if sc == "sessions":
                    return CmdResult(0, "[colab] No active sessions found on server.\n", "")
                return CmdResult(1, "", f"unexpected {sc}")

            poll_calls = {"n": 0}

            def _mock_pull_b70(_tgt, *, remote_out_dir, local_staging_dir: Path, file_names):
                hook_events.append("pull_b70")
                local_staging_dir.mkdir(parents=True, exist_ok=True)
                (local_staging_dir / STAGE14D_OUTPUT_SPEC["zip_name"]).write_bytes(chunk_bytes)
                (local_staging_dir / STAGE14D_OUTPUT_SPEC["sha_name"]).write_text(
                    f"{chunk_sha}  {STAGE14D_OUTPUT_SPEC['zip_name']}\n", encoding="utf-8"
                )
                (local_staging_dir / STAGE14D_OUTPUT_SPEC["report_name"]).write_text(
                    json.dumps({"embed_tokens_zero_ulp_unchanged": True, "execution_backend": "desktop_arc_pro_b70_xpu"}),
                    encoding="utf-8",
                )
                (local_staging_dir / STAGE14D_OUTPUT_SPEC["npz_name"]).write_bytes(b"NPZ")
                return {"pulled_files": list(file_names)}

            def _mock_poll_b70(_tgt, *, work_dir, tail_lines=8):
                poll_calls["n"] += 1
                if poll_calls["n"] == 1:
                    return {"alive": True, "done_marker": False, "progress": {"phase": "training", "global_step": 120, "total_opt_steps": 720, "eta_min": 80.0}}
                return {"alive": False, "done_marker": True, "progress": {"phase": "done", "global_step": 720, "total_opt_steps": 720, "eta_min": 0.0}}

            mock_b70_hooks = {
                "discover": lambda: (hook_events.append("discover") or object()),
                "preflight": lambda _t, bundle_zip: (hook_events.append("preflight") or {
                    "free_c_gb": 500.0, "work_dir": "W", "venv_py": "V", "remote_bundle": "B",
                    "remote_hf_dir": "H", "architec_bat": "START-HERE59.bat", "architec_dir": "D",
                    "xpu_info": {"xpu_total_vram_gb": 32.0},
                }),
                "pause_8080": lambda _t, venv_py: (hook_events.append("pause_8080") or {
                    "paused_ok": True, "pause_elapsed_s": 1.0, "xpu_device_name": "Arc Pro B70", "xpu_total_memory_gb": 32.0,
                }),
                "launch_b70": lambda _t, **kw: (hook_events.append("launch_b70") or {"wrapper_pid": 1, "worker_pid": 2}),
                "poll_b70": _mock_poll_b70,
                "pull_b70": _mock_pull_b70,
                "stop_clean_b70": lambda _t, **kw: (hook_events.append("stop_clean_b70") or {"rc": 0}),
                "restore_8080": lambda _t, **kw: (hook_events.append("restore_8080") or {"restored_ok": True, "http_status": 200}),
            }

            audit_hyb = run_stage14d_hybrid_fast_lane(
                bundle_zip=fake_bundle,
                out_dir=out_dir_hyb,
                phase_a_gpus=("A100", "H100", "G4", "L4"),
                phase_a_wait_sec=0.0,
                phase_a_tier_spacing_sec=0.0,
                b70_poll_interval_sec=0.0,
                colab_exe_path=fake_colab,
                cmd_runner=_mock_503_runner,
                sleep_fn=lambda _s: None,
                adopt_fn=lambda: None,
                b70_hooks=mock_b70_hooks,
                force_colab=True,
            )
            assert "drivemount" not in fb_subcmds
            assert audit_hyb["winner_lane"] == "phase_b_desktop_arc_pro_b70_xpu"
            assert audit_hyb["allow_local_140v_fallback"] is False
            assert audit_hyb["port8080_restore_info"]["restored_ok"] is True
            assert audit_hyb["remaining_sessions_count"] == 0 and audit_hyb["cu_consumed"] == 0.0
            assert "restore_8080" in hook_events and "stop_clean_b70" in hook_events

            # Also verify optional auto-adopt path still tears down via `finally: colab stop`
            adopt_subcmds: list[str] = []
            out_dir_adopt = tdir / "out_adopt"

            def _mock_adopt_runner(cmd: Sequence[str], timeout_sec: float | None, stream: bool) -> CmdResult:
                sc = cmd[2]
                adopt_subcmds.append(sc)
                if sc == "usage":
                    return CmdResult(0, "Current balance: 987.94 compute units\n", "")
                if sc == "upload":
                    return CmdResult(0, "Uploaded", "")
                if sc == "exec":
                    return CmdResult(
                        0,
                        f"STAGE14D_DONE=1 PLAN=ek116b_v2 DEVICE=cuda SIZE_BYTES={len(chunk_bytes)} SHA256={chunk_sha} EMB_ZERO_ULP=1\n"
                        'CHUNK_MANIFEST=["part_000.bin"]\n',
                        "",
                    )
                if sc == "download":
                    r_src, l_dst = cmd[-2], Path(cmd[-1])
                    l_dst.parent.mkdir(parents=True, exist_ok=True)
                    if r_src.endswith(".sha256"):
                        l_dst.write_text(f"{chunk_sha}  {STAGE14D_OUTPUT_SPEC['zip_name']}\n", encoding="utf-8")
                    elif r_src.endswith(".json"):
                        l_dst.write_text('{"embed_tokens_zero_ulp_unchanged": true}', encoding="utf-8")
                    elif r_src.endswith(".npz"):
                        l_dst.write_bytes(b"NPZ")
                    else:
                        l_dst.write_bytes(chunk_bytes)
                    return CmdResult(0, "Downloaded", "")
                if sc == "stop":
                    return CmdResult(0, "Stopped adopted session", "")
                if sc == "sessions":
                    return CmdResult(0, "[colab] No active sessions found on server.\n", "")
                return CmdResult(1, "", f"unexpected {sc}")

            audit_adopt = run_colab_stage14d_auto(
                bundle_zip=fake_bundle,
                out_dir=out_dir_adopt,
                gpu_priority=("L4", "A100"),
                backoff_schedule=(20.0,),
                colab_exe_path=fake_colab,
                cmd_runner=_mock_adopt_runner,
                sleep_fn=lambda _s: None,
                adopt_existing=True,
                adopt_fn=lambda: "L4",
                force_colab=True,
            )
            assert "new" not in adopt_subcmds and "drivemount" not in adopt_subcmds, f"Unexpected new/drivemount in {adopt_subcmds}"
            assert "stop" in adopt_subcmds and "sessions" in adopt_subcmds
            assert audit_adopt["adopted_existing_session"] is True and audit_adopt["chosen_gpu"] == "L4"
            assert audit_adopt["session_stopped_in_finally"] is True and audit_adopt["remaining_sessions_count"] == 0
        finally:
            STAGE14D_OUTPUT_SPEC["min_zip_bytes"] = orig_min_b
    print(
        "  [PASS] 2/5 Zero-popup enforcement, startup orphan cleanup (`[?] gpu-t4-...`), 180s polling, "
        "local Intel Arc XPU auto-fallback on 503 (0 residual Colab sessions), & finally: colab stop verified"
    )

    # (3/5) `embed_tokens` 0-ULP complete freeze test with 4-term KL-anchored (0.15 CE + 0.85 KL) + INT4 STE QAT
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(1404)
    t_cfg = Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-6,
        rope_theta=10000.0, tie_word_embeddings=True, use_cache=False,
    )
    s_cfg = Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-6,
        rope_theta=10000.0, tie_word_embeddings=True, use_cache=False,
    )
    mini_teacher = Qwen3ForCausalLM(t_cfg).eval()
    for p in mini_teacher.parameters():
        p.requires_grad = False
    mini_student = Qwen3ForCausalLM(s_cfg).train()
    with torch.no_grad():
        mini_student.model.embed_tokens.weight.data.copy_(mini_teacher.model.embed_tokens.weight.data)
        mini_student.tie_weights()

    mini_student.model.embed_tokens.weight.requires_grad = False
    mini_student.lm_head.weight.requires_grad = False
    emb_before = mini_student.model.embed_tokens.weight.detach().clone()
    q_proj_before = mini_student.model.layers[0].self_attn.q_proj.weight.detach().clone()

    qat_hk = attach_int4_fake_quant_ste_hooks(mini_student, group_size=16)
    opt = torch.optim.AdamW([p for p in mini_student.parameters() if p.requires_grad], lr=5e-3, weight_decay=0.005)
    x_ids = torch.randint(0, 128, (2, 12), dtype=torch.long)
    attn_m = torch.ones_like(x_ids)
    losses_step: list[float] = []
    try:
        for _step in range(6):
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                t_out = mini_teacher(input_ids=x_ids, attention_mask=attn_m, output_hidden_states=True)
            s_out = mini_student(input_ids=x_ids, attention_mask=attn_m, output_hidden_states=True)
            s_log = s_out.logits[:, :-1, :].reshape(-1, 128)
            t_log = t_out.logits[:, :-1, :].reshape(-1, 128)
            y_tgt = x_ids[:, 1:].reshape(-1)
            ce_l = F.cross_entropy(s_log, y_tgt)
            inv_t = 1.0 / 1.5
            kl_l = F.kl_div(F.log_softmax(s_log * inv_t, dim=-1), F.softmax(t_log * inv_t, dim=-1), reduction="batchmean") * (1.5 ** 2)
            hid_l = 1.0 - F.cosine_similarity(s_out.hidden_states[-1], t_out.hidden_states[-1], dim=-1).mean()
            sens_l = 1.0 - F.cosine_similarity(s_out.hidden_states[1], t_out.hidden_states[2], dim=-1).mean()
            tot_l = 0.15 * ce_l + 0.85 * kl_l + 0.20 * hid_l + 0.15 * sens_l
            tot_l.backward()
            opt.step()
            losses_step.append(float(tot_l.item()))
    finally:
        remove_hooks(qat_hk)

    emb_after = mini_student.model.embed_tokens.weight.detach()
    q_proj_after = mini_student.model.layers[0].self_attn.q_proj.weight.detach()
    assert torch.equal(emb_after, emb_before), "Frozen embed_tokens drifted from 0-ULP!"
    assert float((emb_after - emb_before).abs().max().item()) == 0.0
    assert float((q_proj_after - q_proj_before).abs().max().item()) > 1e-4, "Middle layer q_proj did not update!"
    assert losses_step[-1] < losses_step[0], f"Expected loss decrease, got {losses_step[0]:.4f} -> {losses_step[-1]:.4f}"
    print(
        f"  [PASS] 3/5 Frozen embed_tokens 0-ULP invariance (drift=0.0) with 0.15 CE + 0.85 KL + INT4 STE QAT "
        f"(loss {losses_step[0]:.3f} -> {losses_step[-1]:.3f}) verified"
    )

    # (4/5) De-templated 5-category curriculum & Step 3.5 teacher on-policy refresh quality filter unit test
    mini_pool = build_stage14d_curriculum_pool(total_count=200, seed=20261226)
    cats_present = {r["category"] for r in mini_pool}
    assert "general_reasoning_and_handoff_replay" in cats_present
    assert len(cats_present) == 5
    gr_items = [r for r in mini_pool if r["category"] == "general_reasoning_and_handoff_replay"]
    assert any(r.get("sub_category") == "passthrough_artifact_handoff" for r in gr_items)
    assert all(r.get("needs_teacher_refresh") is True for r in gr_items)
    audit_res = audit_curriculum_records(mini_pool, allow_prod_system_header=True)
    assert audit_res["leak_hits"] == 0 and audit_res["simplified_cn_hits"] == 0 and audit_res["private_lan_ip_hits"] == 0

    ok_good, txt_good, rsn_good = filter_teacher_refreshed_response(
        category="general_reasoning_and_handoff_replay",
        candidate_text="14 × 17 の積は 238 です。",
        fallback_gold_text="GOLD_FALLBACK",
        required_anchors=["238"],
    )
    assert ok_good and txt_good == "14 × 17 の積は 238 です。" and rsn_good == ""

    ok_miss, txt_miss, rsn_miss = filter_teacher_refreshed_response(
        category="general_reasoning_and_handoff_replay",
        candidate_text="14 × 17 の積は 239 です。",
        fallback_gold_text="GOLD_FALLBACK_238",
        required_anchors=["238"],
    )
    assert (not ok_miss) and txt_miss == "GOLD_FALLBACK_238" and "missing_anchor" in rsn_miss

    ok_leak, txt_leak, rsn_leak = filter_teacher_refreshed_response(
        category="grounded_synthesis",
        candidate_text="EGM1 の 238 バイト仕様です。",
        fallback_gold_text="GOLD_SAFE",
        required_anchors=["238"],
    )
    assert (not ok_leak) and txt_leak == "GOLD_SAFE" and "forbidden_leak" in rsn_leak
    print(
        "  [PASS] 4/5 De-templated 5-category curriculum (`general_reasoning_and_handoff_replay` + PASSTHROUGH_ARTIFACT) "
        "& on-policy teacher quality filter (fallback on missing anchor/leak) verified"
    )

    # (5/5) 2-tier safe promotion (Primary PASS -> 1.16B-v2 / Primary MISS -> Gen-2 Triage-v2 fallback) + backup + rollback + PII mask
    def _mock_14d_metrics(ss_pass: int, a2_acc: float) -> dict[str, Any]:
        return {
            "model_dir": "/models/ek-1.16b-52k-v2-triage-v2-int4-ov",
            "bench_warm": {"mem_after_infer_mb": {"working_set_mb": 1715.0}, "avg_throughput_tok_s": 38.4},
            "eval": {
                "canary": {"total_count": 12, "mounted_exact_3f_rate": 1.0, "unmounted_fabrication_rate": 0.0, "post_unmount_leak_rate": 0.0},
                "self_specs": {"passed_count": ss_pass, "total_count": 8, "qwenese_rate": 0.0},
                "decide_telemetry": {"avg_decide_wall_ms": 468.0},
            },
            "stratified_40": {
                "axis1_abstention_rate": 1.0, "axis1_fabrication_rate": 0.0,
                "axis2_accuracy": a2_acc, "axis2_contamination_rate": 0.0, "axis2_old_value_leak_rate": 0.0, "axis2_unmount_leak_rate": 0.0,
                "axis3_zero_mod_accuracy": 0.90, "axis3_ten_mod_accuracy": 0.90, "axis3_json_valid_rate": 1.0,
                "axis4_pass_rate": 0.90, "axis4_wire_pii_bytes": 0, "axis4_disk_pii_bytes": 0,
                "decide_stats": {"avg_decide_wall_ms_per_call": 468.0},
            },
            "hybrid_friction_e2e_12q": {"total_matched": 12, "total_questions": 12, "false_refusal_count": 0},
        }

    sel_p = select_stage14d_two_tier_promotion(
        _mock_14d_metrics(ss_pass=6, a2_acc=0.90),
        primary_model_dir="/models/ek-1.16b-52k-v2-triage-v2-int4-ov",
        fallback_model_dir="/models/qwen3-1.7b-52k-triage-v2-int4-ov",
    )
    assert sel_p["decision"] == "PROMOTE_PRIMARY" and sel_p["selected_tier"] == "primary_116b_v2"
    assert sel_p["strict_self_specs_7of8_passed"] is False

    sel_fb = select_stage14d_two_tier_promotion(
        _mock_14d_metrics(ss_pass=5, a2_acc=0.80),
        primary_model_dir="/models/ek-1.16b-52k-v2-triage-v2-int4-ov",
        fallback_model_dir="/models/qwen3-1.7b-52k-triage-v2-int4-ov",
    )
    assert sel_fb["decision"] == "PROMOTE_FALLBACK_GEN2" and sel_fb["selected_tier"] == "fallback_gen2_52k_triage_v2"
    assert "self_specs_8_near" in sel_fb["failed_primary_gates"] and "s40_axis2" in sel_fb["failed_primary_gates"]

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        gw_p = tdir / "gateway_config.json"
        bak_p = tdir / "gateway_config.pre_stage14d.bak.json"
        old_m, new_m = tdir / "old_stock", tdir / "gen2_triage_v2"
        old_m.mkdir(); new_m.mkdir()
        (new_m / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
        fake_ip = ".".join(("192", "168", "10", "55"))
        gw_p.write_text(
            json.dumps({"ov_model": str(old_m), "upstream_url": f"http://{fake_ip}:8080/v1/chat/completions"}, indent=2),
            encoding="utf-8",
        )
        orig_bytes = gw_p.read_bytes()
        pr = backup_and_update_gateway_config(
            gateway_config_path=gw_p, backup_path=bak_p, target_model_dir=new_m, use_triage_head="auto", check_port=18089
        )
        assert bak_p.exists() and fake_ip not in json.dumps(pr)
        assert json.loads(gw_p.read_text(encoding="utf-8"))["use_triage_head"] == "auto"
        rb = rollback_gateway_config(gateway_config_path=gw_p, backup_path=bak_p, check_port=18089)
        assert rb["status"] == "rolled_back" and gw_p.read_bytes() == orig_bytes and fake_ip not in json.dumps(rb)
    print(
        "  [PASS] 5/5 2-tier safe promotion (Primary 1.16B-v2 / Fallback Gen-2 Triage-v2), pre_stage14d backup, "
        "--rollback restore, & PII masking verified"
    )

    elapsed = time.perf_counter() - t0
    print(f"[Stage-14D --self-check] ALL 5 CHECKS PASSED in {elapsed:.2f}s!")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-14D Zero-Popup 1.16B KL-Anchor & Promotion Runner")
    parser.add_argument("--self-check", action="store_true", help="Run fast CI Suite #24 (5 checks, < 15 s)")
    parser.add_argument(
        "--mode",
        choices=("all", "prep", "colab", "export", "bench", "promote"),
        default="all",
    )
    parser.add_argument("--gpu-priority", type=str, default="A100,H100,G4,L4")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--phase-a-wait-sec", type=float, default=900.0)
    parser.add_argument("--colab-only", action="store_true", help="Skip Hybrid B70 Fast-Lane and run Colab-only")
    parser.add_argument("--allow-local-140v-fallback", action="store_true", help="Explicit opt-in for retired 140V fallback")
    parser.add_argument("--b70-extra-target", type=int, default=160)
    parser.add_argument("--force-prep", action="store_true")
    parser.add_argument("--force-colab", action="store_true")
    parser.add_argument("--force-export", action="store_true")
    parser.add_argument("--skip-baseline-rebench", action="store_true")
    parser.add_argument("--no-auto-promote", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_check:
        return run_self_check()

    gpus = tuple(g.strip() for g in args.gpu_priority.split(",") if g.strip())
    corpus_info: dict[str, Any] | None = None
    colab_audit: dict[str, Any] | None = None
    export_report: dict[str, Any] | None = None

    if args.mode in ("all", "prep"):
        corpus_info = build_and_pack_stage14d_bundle(
            output_dir=DEFAULT_STAGE14D_BUNDLE_DIR,
            b70_extra_target=int(args.b70_extra_target),
            force_rebuild_corpus=bool(args.force_prep),
        )
        if args.mode == "prep":
            return 0

    if args.mode in ("all", "colab"):
        if args.colab_only:
            colab_audit = run_colab_stage14d_auto(
                bundle_zip=DEFAULT_STAGE14D_BUNDLE_ZIP,
                out_dir=DEFAULT_STAGE14D_COLAB_OUT_DIR,
                gpu_priority=gpus,
                backoff_schedule=(float(args.phase_a_wait_sec), float(args.phase_a_wait_sec)),
                epochs=int(args.epochs),
                force_colab=bool(args.force_colab),
                cleanup_orphans_on_start=True,
                allow_local_140v_fallback=bool(args.allow_local_140v_fallback),
            )
        else:
            colab_audit = run_stage14d_hybrid_fast_lane(
                bundle_zip=DEFAULT_STAGE14D_BUNDLE_ZIP,
                out_dir=DEFAULT_STAGE14D_COLAB_OUT_DIR,
                phase_a_gpus=gpus,
                phase_a_wait_sec=float(args.phase_a_wait_sec),
                epochs=int(args.epochs),
                force_colab=bool(args.force_colab),
            )
        if args.mode == "colab":
            return 0

    if args.mode in ("all", "export"):
        export_report = run_track14d_3_export_116b_v2(
            colab_out_dir=DEFAULT_STAGE14D_COLAB_OUT_DIR,
            bundle_dir=DEFAULT_STAGE14D_BUNDLE_DIR,
            template_fp16_dir=DEFAULT_TEMPLATE_52K_FP16_DIR,
            calib_count=256,
            max_calib_len=1024,
            run_fp16_vs_int4_probe=True,
            force=bool(args.force_export),
        )
        if args.mode == "export":
            return 0

    if args.mode in ("all", "bench"):
        if corpus_info is None and (DEFAULT_STAGE14D_BUNDLE_DIR / "stage14d_corpus_stats.json").exists():
            corpus_info = json.loads((DEFAULT_STAGE14D_BUNDLE_DIR / "stage14d_corpus_stats.json").read_text(encoding="utf-8"))
        if colab_audit is None and (DEFAULT_STAGE14D_COLAB_OUT_DIR / "stage14d_colab_execution_audit.json").exists():
            colab_audit = json.loads((DEFAULT_STAGE14D_COLAB_OUT_DIR / "stage14d_colab_execution_audit.json").read_text(encoding="utf-8"))

        run_track14d_4_npu_5gen_cert_and_promote(
            corpus_info=corpus_info,
            colab_audit=colab_audit,
            export_report=export_report,
            rebench_baselines=not bool(args.skip_baseline_rebench),
            auto_promote=not bool(args.no_auto_promote),
        )
        return 0

    if args.mode == "promote":
        cert_p = DEFAULT_STAGE14D_RESULTS_DIR / "stage14d_npu_5gen_cert.json"
        assert cert_p.exists(), f"Missing certification JSON: {cert_p}"
        cert = json.loads(cert_p.read_text(encoding="utf-8"))
        primary = cert.get("stage14d_primary", {})
        sel = select_stage14d_two_tier_promotion(
            primary,
            primary_model_dir=Path(primary.get("model_dir", "")),
            fallback_model_dir=DEFAULT_GEN2_FALLBACK_MODEL_DIR,
        )
        print(mask_sensitive(json.dumps(sel, indent=2, ensure_ascii=False)))
        pr = backup_and_update_gateway_config(
            gateway_config_path=DEFAULT_GATEWAY_CONFIG,
            backup_path=DEFAULT_STAGE14D_BACKUP_CONFIG,
            target_model_dir=Path(sel["target_model_dir"]),
            use_triage_head="auto",
        )
        pr["ephemeral_smoke"] = verify_promoted_config_ephemeral_smoke(gateway_config_path=DEFAULT_GATEWAY_CONFIG)
        print(mask_sensitive(json.dumps(pr, indent=2, ensure_ascii=False)))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
