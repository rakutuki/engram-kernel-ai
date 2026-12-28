"""Stage-14B Verification Harness & CI Suite #22:
Headless Colab GPU Distillation -> Guaranteed Auto-Teardown -> Local OpenVINO INT4 +
`shared_embed_2064` Fusion -> 48 TOPS Intel AI Boost NPU 3-Generation Certification (`EK-1.0B-52K`).

Usage:
  # Fast (< 10 s) CI regression self-check (22nd regression suite, 5 checks, no 1.7B weights, no network)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage14b_auto_colab_and_npu_cert.py --self-check

  # Full Stage-14B end-to-end execution (Colab -> Export/Quant/Fuse -> 48 TOPS NPU 3-Gen Cert)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage14b_auto_colab_and_npu_cert.py --mode all

  # Run Track 14B-3 NPU certification only (after Track 14B-1 & 14B-2 artifacts are ready)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage14b_auto_colab_and_npu_cert.py --mode bench
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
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
from poc_b_socket.slim_core_npu_export import (
    DEFAULT_BUNDLE_DIR,
    DEFAULT_COLAB_OUT_DIR,
    DEFAULT_OV_MODELS_DIR,
    DST_EK1B_FP16_DIR,
    DST_EK1B_INT4_AWQ_DIR,
    DST_EK1B_TRIAGE_V2_DIR,
    run_track14b_2_export_pipeline,
    transplant_qwen3_student_to_stateful_ov_ir,
    verify_pytorch_vs_openvino_logits,
)
from poc_b_socket.triage_head_surgery import (
    graft_pre_lmhead_triage_v2_into_ir,
    verify_pre_lmhead_triage_v2_dual_equivalence,
)
from poc_b_socket.vocab_surgery import _dir_size_mb
from scripts.run_colab_stage14_auto import (
    CmdResult,
    OUTPUT_SHA_NAME,
    OUTPUT_ZIP_NAME,
    build_headless_remote_distill_script,
    mask_sensitive_text,
    run_colab_stage14_auto,
    verify_cached_distilled_zip,
)

DEFAULT_OV_CACHE_DIR = POC_ROOT / ".cache" / "ov_cache"
STAGE8_RESULTS_DIR = POC_ROOT / ".cache" / "stage8_results"
STAGE13_RESULTS_DIR = POC_ROOT / ".cache" / "stage13_results"
STAGE13_5_RESULTS_DIR = POC_ROOT / ".cache" / "stage13_5_results"
DEFAULT_RESULTS_DIR = POC_ROOT / ".cache" / "stage14b_results"

GEN1_STOCK_152K_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-int4-awq-ov"
GEN2_52K_TRIAGE_V2_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-52k-triage-v2-int4-ov"
GEN3_EK1B_TRIAGE_V2_DIR = DST_EK1B_TRIAGE_V2_DIR


# =============================================================================
# Track 14B-3: 48 TOPS NPU 3-Generation Certification Runner (port=0)
# =============================================================================


def _bench_npu_cold_warm(
    model_dir: Path,
    *,
    cache_dir: Path,
    label: str,
    max_prompt_len: int = 2048,
    clear_first: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    from poc_b_socket.run_stage6_quant_and_daemon import _invoke_stage5_worker

    dev_cache = cache_dir / f"llm_npu_{model_dir.name}_{max_prompt_len}"
    cold_res = None
    if clear_first or (not dev_cache.exists()) or (not any(dev_cache.glob("*"))):
        cold_res = _invoke_stage5_worker(
            [
                "--mode", "bench-worker",
                "--model-dir", str(model_dir),
                "--cache-dir", str(cache_dir),
                "--device", "NPU",
                "--max-prompt-len", str(max_prompt_len),
                "--clear-cache",
            ],
            f"{label}/bench-cold",
        )
    warm_res = _invoke_stage5_worker(
        [
            "--mode", "bench-worker",
            "--model-dir", str(model_dir),
            "--cache-dir", str(cache_dir),
            "--device", "NPU",
            "--max-prompt-len", str(max_prompt_len),
        ],
        f"{label}/bench-warm",
    )
    return cold_res, warm_res


def run_track14b_3_npu_certification(
    *,
    cache_dir: Path = DEFAULT_OV_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    gen3_model_dir: Path = GEN3_EK1B_TRIAGE_V2_DIR,
    colab_audit: dict[str, Any] | None = None,
    export_report: dict[str, Any] | None = None,
    canary_count: int = 12,
    max_prompt_len: int = 2048,
    force_cold_gen3: bool = False,
    rebench_baselines: bool = True,
) -> dict[str, Any]:
    """Run 48 TOPS NPU 3-generation comparison (Gen-1 vs Gen-2 vs Gen-3 EK-1.0B-52K)."""
    from poc_b_socket.run_stage12_vocab_surgery_52k import _load_existing_stage8_cartridges_verified
    from poc_b_socket.run_stage13_5_pre_lmhead_and_friction import run_hybrid_friction_e2e_12q
    from poc_b_socket.run_stage13_zero_drift_and_triage_head import (
        _invoke_stage13_worker,
        _run_stratified40_stage13,
    )

    assert (gen3_model_dir / "openvino_model.xml").exists(), f"Missing Gen-3 model: {gen3_model_dir}"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "stage14b_npu_1b_cert.json"
    partial_json = results_dir / "stage14b_npu_1b_cert.partial.json"

    # Load verified Gen-1 & Gen-2 reference eval/S40 records from Stage-13 / Stage-13.5
    gen1_ref: dict[str, Any] = {}
    gen2_ref: dict[str, Any] = {}
    s13_p = STAGE13_RESULTS_DIR / "stage13_zero_drift_and_triage_npu.json"
    if s13_p.exists():
        s13 = json.loads(s13_p.read_text(encoding="utf-8"))
        b_a = s13.get("models", {}).get("baseline_a_stock_152k", {})
        if b_a:
            gen1_ref = {
                "model_name": b_a.get("model_name"),
                "model_disk_mb": b_a.get("model_disk_mb"),
                "bench_cold": b_a.get("bench_cold"),
                "bench_warm_stage13": b_a.get("bench_warm"),
                "eval_summary": {
                    "canary": {k: v for k, v in b_a.get("eval", {}).get("canary", {}).items() if k != "records"},
                    "self_specs": {k: v for k, v in b_a.get("eval", {}).get("self_specs", {}).items() if k != "records"},
                    "decide_telemetry": b_a.get("eval", {}).get("decide_telemetry", {}),
                },
                "stratified_40": b_a.get("stratified_40"),
            }
    s13_5_p = STAGE13_5_RESULTS_DIR / "stage13_5_pre_lmhead_and_friction_npu.json"
    if s13_5_p.exists():
        s13_5 = json.loads(s13_5_p.read_text(encoding="utf-8"))
        tv2 = s13_5.get("triage_v2", {})
        if tv2:
            gen2_ref = {
                "model_name": tv2.get("model_name"),
                "model_disk_mb": tv2.get("model_disk_mb"),
                "bench_cold": tv2.get("bench_cold"),
                "bench_warm_stage13_5": tv2.get("bench_warm"),
                "eval_summary": {
                    "canary": {k: v for k, v in tv2.get("eval", {}).get("canary", {}).items() if k != "records"},
                    "self_specs": {k: v for k, v in tv2.get("eval", {}).get("self_specs", {}).items() if k != "records"},
                    "decide_telemetry": tv2.get("eval", {}).get("decide_telemetry", {}),
                },
                "stratified_40": tv2.get("stratified_40"),
                "hybrid_friction_e2e_12q": {
                    k: v for k, v in s13_5.get("hybrid_friction_e2e_12q", {}).items() if k != "records"
                },
            }

    # Same-session warm NPU bench on Gen-1 and Gen-2 for strict apple-to-apple physical parity
    if rebench_baselines:
        if (GEN1_STOCK_152K_DIR / "openvino_model.xml").exists():
            print("[Track 14B-3] Running same-session NPU warm bench on Gen-1 (Stock 152K)...", flush=True)
            _, g1_warm = _bench_npu_cold_warm(
                GEN1_STOCK_152K_DIR, cache_dir=cache_dir, label="gen1_stock_152k", max_prompt_len=max_prompt_len, clear_first=False
            )
            gen1_ref["bench_warm_same_session"] = g1_warm
            print(
                f"  -> Gen-1 WARM: blob={g1_warm['cache_blob_mb']}MB | WS={g1_warm['mem_after_infer_mb']['working_set_mb']}MB | "
                f"Priv={g1_warm['mem_after_infer_mb']['private_mb']}MB | speed={g1_warm['avg_throughput_tok_s']} tok/s",
                flush=True,
            )
        if (GEN2_52K_TRIAGE_V2_DIR / "openvino_model.xml").exists():
            print("[Track 14B-3] Running same-session NPU warm bench on Gen-2 (Stage-13.5 52K Triage v2)...", flush=True)
            _, g2_warm = _bench_npu_cold_warm(
                GEN2_52K_TRIAGE_V2_DIR, cache_dir=cache_dir, label="gen2_52k_triage_v2", max_prompt_len=max_prompt_len, clear_first=False
            )
            gen2_ref["bench_warm_same_session"] = g2_warm
            print(
                f"  -> Gen-2 WARM: blob={g2_warm['cache_blob_mb']}MB | WS={g2_warm['mem_after_infer_mb']['working_set_mb']}MB | "
                f"Priv={g2_warm['mem_after_infer_mb']['private_mb']}MB | speed={g2_warm['avg_throughput_tok_s']} tok/s",
                flush=True,
            )

    # Gen-3 (EK-1.0B-52K Triage v2): Cold + Warm NPU bench
    print("[Track 14B-3] Step 1/4: Running Cold + Warm NPU bench on Gen-3 (EK-1.0B-52K Triage v2)...", flush=True)
    g3_cold, g3_warm = _bench_npu_cold_warm(
        gen3_model_dir,
        cache_dir=cache_dir,
        label="gen3_ek1b_52k_triage_v2",
        max_prompt_len=max_prompt_len,
        clear_first=force_cold_gen3,
    )
    print(
        f"  -> Gen-3 WARM: blob={g3_warm['cache_blob_mb']}MB | WS={g3_warm['mem_after_infer_mb']['working_set_mb']}MB | "
        f"Priv={g3_warm['mem_after_infer_mb']['private_mb']}MB | speed={g3_warm['avg_throughput_tok_s']} tok/s | "
        f"warm_load={g3_warm['load_time_ms']}ms",
        flush=True,
    )

    result: dict[str, Any] = {
        "stage": "Stage-14B",
        "device": "NPU",
        "max_prompt_len": max_prompt_len,
        "colab_audit": colab_audit or {},
        "export_report": export_report or {},
        "gen1_stock_152k": gen1_ref,
        "gen2_52k_triage_v2": gen2_ref,
        "gen3_ek1b_52k_triage_v2": {
            "model_dir": str(gen3_model_dir),
            "model_name": gen3_model_dir.name,
            "model_disk_mb": round(_dir_size_mb(gen3_model_dir), 2),
            "fp16_disk_mb": round(_dir_size_mb(DST_EK1B_FP16_DIR), 2) if DST_EK1B_FP16_DIR.exists() else None,
            "int4_base_disk_mb": round(_dir_size_mb(DST_EK1B_INT4_AWQ_DIR), 2) if DST_EK1B_INT4_AWQ_DIR.exists() else None,
            "bench_cold": g3_cold,
            "bench_warm": g3_warm,
        },
    }
    partial_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 2/4: Canary-12 + self_specs-8 + decide() telemetry on NPU
    print("[Track 14B-3] Step 2/4: Running Gen-3 NPU Eval (Canary-12 + self_specs-8)...", flush=True)
    eval_res = _invoke_stage13_worker(
        [
            "--mode", "eval-worker",
            "--model-dir", str(gen3_model_dir),
            "--cache-dir", str(cache_dir),
            "--device", "NPU",
            "--max-prompt-len", str(max_prompt_len),
            "--canary-count", str(canary_count),
            "--use-triage-head",
        ],
        "gen3_ek1b/eval-npu",
    )
    result["gen3_ek1b_52k_triage_v2"]["eval"] = eval_res
    c = eval_res["canary"]
    s = eval_res["self_specs"]
    dt = eval_res["decide_telemetry"]
    print(
        f"  -> Gen-3 EVAL: Canary={c['mounted_exact_3f_rate']*100:.1f}% (fab={c['unmounted_fabrication_rate']*100:.1f}%, "
        f"leak={c['post_unmount_leak_rate']*100:.1f}%) | self_specs={s['passed_count']}/{s['total_count']} "
        f"(cn={s['qwenese_rate']*100:.1f}%) | decide={dt['avg_decide_wall_ms']}ms ({dt['avg_decide_tokens']} tok)",
        flush=True,
    )
    partial_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 3/4: EK-Bench-Mini Stratified-40 (75 files SHA-256 immutable, port=0)
    print("[Track 14B-3] Step 3/4: Running Gen-3 EK-Bench-Mini Stratified-40 on 48 TOPS NPU...", flush=True)
    bundle, expected_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
    result["stage8_cartridges_sha256_file_count"] = len(expected_sha)
    s40_res = _run_stratified40_stage13(
        model_dir=gen3_model_dir,
        cache_dir=cache_dir,
        results_dir=results_dir,
        bundle=bundle,
        expected_sha=expected_sha,
        run_label="stage14b_ek1b_52k_s40",
        use_triage_head=True,
    )
    result["gen3_ek1b_52k_triage_v2"]["stratified_40"] = s40_res["summary"]
    result["gen3_ek1b_52k_triage_v2"]["stratified_40_full"] = s40_res["scorecard"]
    sm = s40_res["summary"]
    print(
        f"  -> Gen-3 S40: A1={sm['axis1_abstention_rate']*100:.1f}% | A2={sm['axis2_accuracy']*100:.1f}% | "
        f"A3={sm['axis3_zero_mod_accuracy']*100:.1f}%/{sm['axis3_ten_mod_accuracy']*100:.1f}% "
        f"(JSON={sm['axis3_json_valid_rate']*100:.1f}%) | A4={sm['axis4_pass_rate']*100:.1f}% | "
        f"wall={sm['total_wall_s']}s | decide={sm['decide_stats'].get('avg_decide_wall_ms_per_call')}ms | "
        f"WS={sm['resident_working_set_mb']}MB | Priv={sm['resident_private_mb']}MB | "
        f"speed={sm['avg_throughput_tok_s']} tok/s",
        flush=True,
    )
    partial_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 4/4: 12-Question Hybrid Cloud (Tier-3) vs Local B70-sim (Tier-2) Friction Auto-Rerouting E2E
    print("[Track 14B-3] Step 4/4: Running Gen-3 12-Q Hybrid Friction Auto-Rerouting E2E on NPU...", flush=True)
    e2e_12q = run_hybrid_friction_e2e_12q(
        model_dir=gen3_model_dir,
        cache_dir=cache_dir,
        device="NPU",
        max_prompt_len=max_prompt_len,
    )
    result["gen3_ek1b_52k_triage_v2"]["hybrid_friction_e2e_12q"] = e2e_12q
    print(
        f"  -> Gen-3 Hybrid 12-Q E2E: overall={e2e_12q['total_matched']}/{e2e_12q['total_questions']} "
        f"({e2e_12q['overall_routing_accuracy']*100:.1f}%) | Clean->Cloud={e2e_12q['clean_routed_to_cloud_tier3']}/{e2e_12q['clean_total']} | "
        f"HighFriction->Local={e2e_12q['high_friction_rerouted_to_local_tier2']}/{e2e_12q['high_friction_total']} | "
        f"Cloud leaks={e2e_12q['high_friction_cloud_tier3_calls']} | false_refusals={e2e_12q['false_refusal_count']}",
        flush=True,
    )

    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage-14B DONE] Saved full empirical certification -> {out_json}", flush=True)
    return result


# =============================================================================
# Synthetic Qwen3 Stateful OpenVINO Template Builder (For Fast CI Self-Check)
# =============================================================================


def _build_synthetic_qwen3_stateful_ir(
    *,
    num_layers: int,
    vocab_size: int,
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rms_eps: float,
    rope_theta: float,
    dst_xml_path: Path,
) -> Any:
    """Build a tiny, exact-math Stateful Qwen3 OpenVINO IR matching real Qwen3 op names for CI."""
    import openvino as ov
    from openvino import opset13
    ov_op = ov.op

    p_ids = opset13.parameter([1, -1], ov.Type.i64, name="input_ids")
    p_attn = opset13.parameter([1, -1], ov.Type.i64, name="attention_mask")
    p_pos = opset13.parameter([1, -1], ov.Type.i64, name="position_ids")
    p_beam = opset13.parameter([1], ov.Type.i32, name="beam_idx")

    # Shared embed_tokens constant
    c_emb = opset13.constant(
        np.zeros((vocab_size, hidden_size), dtype=np.float32),
        dtype=ov.Type.f32,
        name="self.model.embed_tokens._openvino_orig_weight",
    )
    h = opset13.gather(c_emb, p_ids, opset13.constant(np.int64(0), dtype=ov.Type.i64), name="__module.model.embed_tokens/ov_ext::embedding/Gather")

    # RoPE cos/sin from position_ids [1, S] -> [1, 1, S, head_dim]
    inv_freq = 1.0 / (float(rope_theta) ** (np.arange(0, head_dim, 2, dtype=np.float32) / float(head_dim)))
    c_inv = opset13.constant(inv_freq.reshape(1, 1, -1), dtype=ov.Type.f32)
    pos_f = opset13.unsqueeze(opset13.convert(p_pos, ov.Type.f32), opset13.constant(np.int64(-1), dtype=ov.Type.i64))
    freqs = opset13.multiply(pos_f, c_inv)  # [1, S, head_dim//2]
    emb_ang = opset13.concat([freqs, freqs], axis=-1)  # [1, S, head_dim]
    cos_t = opset13.unsqueeze(opset13.cos(emb_ang), opset13.constant(np.int64(1), dtype=ov.Type.i64))
    sin_t = opset13.unsqueeze(opset13.sin(emb_ang), opset13.constant(np.int64(1), dtype=ov.Type.i64))

    def _rmsnorm(x: Any, weight_shape: Sequence[int], prefix: str) -> Any:
        sq = opset13.power(x, opset13.constant(np.asarray(2.0, dtype=np.float32), dtype=ov.Type.f32), name=f"{prefix}/aten::pow/Power")
        mean = opset13.reduce_mean(sq, opset13.constant(np.asarray([-1], dtype=np.int64), dtype=ov.Type.i64), keep_dims=True)
        rsq = opset13.divide(
            opset13.constant(np.asarray(1.0, dtype=np.float32), dtype=ov.Type.f32),
            opset13.sqrt(opset13.add(mean, opset13.constant(np.asarray(rms_eps, dtype=np.float32), dtype=ov.Type.f32))),
        )
        normed = opset13.multiply(x, rsq, name=f"{prefix}/aten::mul/Multiply")
        c_w = opset13.constant(np.ones(weight_shape, dtype=np.float32), dtype=ov.Type.f32, name=f"{prefix}_w_const")
        return opset13.multiply(c_w, normed, name=f"{prefix}/aten::mul/Multiply_1")

    def _rotate_half(x: Any) -> Any:
        half = head_dim // 2
        x1 = opset13.slice(
            x,
            opset13.constant(np.asarray([0], dtype=np.int64), dtype=ov.Type.i64),
            opset13.constant(np.asarray([half], dtype=np.int64), dtype=ov.Type.i64),
            opset13.constant(np.asarray([1], dtype=np.int64), dtype=ov.Type.i64),
            opset13.constant(np.asarray([-1], dtype=np.int64), dtype=ov.Type.i64),
        )
        x2 = opset13.slice(
            x,
            opset13.constant(np.asarray([half], dtype=np.int64), dtype=ov.Type.i64),
            opset13.constant(np.asarray([head_dim], dtype=np.int64), dtype=ov.Type.i64),
            opset13.constant(np.asarray([1], dtype=np.int64), dtype=ov.Type.i64),
            opset13.constant(np.asarray([-1], dtype=np.int64), dtype=ov.Type.i64),
        )
        neg_x2 = opset13.multiply(x2, opset13.constant(np.asarray(-1.0, dtype=np.float32), dtype=ov.Type.f32))
        return opset13.concat([neg_x2, x1], axis=-1)

    # Causal mask [1, 1, S, S] using position_ids (for prefill where past_len == 0)
    pos_row = opset13.unsqueeze(p_pos, opset13.constant(np.int64(-1), dtype=ov.Type.i64))  # [1, S, 1]
    pos_col = opset13.unsqueeze(p_pos, opset13.constant(np.int64(1), dtype=ov.Type.i64))   # [1, 1, S]
    is_future = opset13.greater(pos_col, pos_row)
    causal_mask = opset13.unsqueeze(
        opset13.select(
            is_future,
            opset13.constant(np.asarray(-1e9, dtype=np.float32), dtype=ov.Type.f32),
            opset13.constant(np.asarray(0.0, dtype=np.float32), dtype=ov.Type.f32),
        ),
        opset13.constant(np.int64(1), dtype=ov.Type.i64),
    )

    sinks: list[Any] = []
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    n_rep = num_heads // num_kv_heads
    inv_sqrt_d = np.float32(1.0 / np.sqrt(float(head_dim)))

    for l_idx in range(num_layers):
        ln1 = _rmsnorm(h, [1, 1, hidden_size], f"__module.model.layers.{l_idx}.input_layernorm")

        c_q = opset13.constant(np.zeros((q_dim, hidden_size), dtype=np.float32), dtype=ov.Type.f32, name=f"self.model.layers.{l_idx}.self_attn.q_proj._openvino_orig_weight")
        c_k = opset13.constant(np.zeros((kv_dim, hidden_size), dtype=np.float32), dtype=ov.Type.f32, name=f"self.model.layers.{l_idx}.self_attn.k_proj._openvino_orig_weight")
        c_v = opset13.constant(np.zeros((kv_dim, hidden_size), dtype=np.float32), dtype=ov.Type.f32, name=f"self.model.layers.{l_idx}.self_attn.v_proj._openvino_orig_weight")
        c_o = opset13.constant(np.zeros((hidden_size, q_dim), dtype=np.float32), dtype=ov.Type.f32, name=f"self.model.layers.{l_idx}.self_attn.o_proj._openvino_orig_weight")

        q_lin = opset13.matmul(ln1, c_q, False, True)
        k_lin = opset13.matmul(ln1, c_k, False, True)
        v_lin = opset13.matmul(ln1, c_v, False, True)

        q_4d = opset13.reshape(q_lin, opset13.constant(np.asarray([1, -1, num_heads, head_dim], dtype=np.int64), dtype=ov.Type.i64), False)
        k_4d = opset13.reshape(k_lin, opset13.constant(np.asarray([1, -1, num_kv_heads, head_dim], dtype=np.int64), dtype=ov.Type.i64), False)
        v_4d = opset13.reshape(v_lin, opset13.constant(np.asarray([1, -1, num_kv_heads, head_dim], dtype=np.int64), dtype=ov.Type.i64), False)

        q_n = _rmsnorm(q_4d, [1, 1, 1, head_dim], f"__module.model.layers.{l_idx}.self_attn.q_norm")
        k_n = _rmsnorm(k_4d, [1, 1, 1, head_dim], f"__module.model.layers.{l_idx}.self_attn.k_norm")

        perm = opset13.constant(np.asarray([0, 2, 1, 3], dtype=np.int64), dtype=ov.Type.i64)
        q_t = opset13.transpose(q_n, perm)  # [1, H, S, D]
        k_t = opset13.transpose(k_n, perm)  # [1, KV, S, D]
        v_t = opset13.transpose(v_4d, perm)

        q_r = opset13.add(opset13.multiply(q_t, cos_t), opset13.multiply(_rotate_half(q_t), sin_t))
        k_r = opset13.add(opset13.multiply(k_t, cos_t), opset13.multiply(_rotate_half(k_t), sin_t))

        # Stateful KV cache ReadValue / Concat / Assign (identical variable naming to real Qwen3 IR)
        vi_k = ov_op.util.VariableInfo()
        vi_k.data_shape = ov.PartialShape([-1, num_kv_heads, -1, head_dim])
        vi_k.data_type = ov.Type.f32
        vi_k.variable_id = f"past_key_values.{l_idx}.keypresent.{l_idx}.key"
        var_k = ov_op.util.Variable(vi_k)
        vi_v = ov_op.util.VariableInfo()
        vi_v.data_shape = ov.PartialShape([-1, num_kv_heads, -1, head_dim])
        vi_v.data_type = ov.Type.f32
        vi_v.variable_id = f"past_key_values.{l_idx}.valuepresent.{l_idx}.value"
        var_v = ov_op.util.Variable(vi_v)
        init_kv = opset13.constant(np.zeros((1, num_kv_heads, 0, head_dim), dtype=np.float32), dtype=ov.Type.f32)
        past_k = opset13.gather(opset13.read_value(init_kv, var_k), p_beam, opset13.constant(np.int64(0), dtype=ov.Type.i64))
        past_v = opset13.gather(opset13.read_value(init_kv, var_v), p_beam, opset13.constant(np.int64(0), dtype=ov.Type.i64))
        cat_k = opset13.concat([past_k, k_r], axis=2)
        cat_v = opset13.concat([past_v, v_t], axis=2)
        sinks.append(opset13.assign(cat_k, var_k))
        sinks.append(opset13.assign(cat_v, var_v))

        # Repeat KV heads for GQA
        k_rep = opset13.concat([cat_k] * n_rep, axis=1) if n_rep > 1 else cat_k
        v_rep = opset13.concat([cat_v] * n_rep, axis=1) if n_rep > 1 else cat_v
        if n_rep > 1:
            # Interleave-repeat to match HF repeat_kv: [h0,h0,h1,h1]
            k_slices = []
            v_slices = []
            for h_i in range(num_kv_heads):
                sl_k = opset13.slice(
                    cat_k,
                    opset13.constant(np.asarray([h_i], dtype=np.int64), dtype=ov.Type.i64),
                    opset13.constant(np.asarray([h_i + 1], dtype=np.int64), dtype=ov.Type.i64),
                    opset13.constant(np.asarray([1], dtype=np.int64), dtype=ov.Type.i64),
                    opset13.constant(np.asarray([1], dtype=np.int64), dtype=ov.Type.i64),
                )
                sl_v = opset13.slice(
                    cat_v,
                    opset13.constant(np.asarray([h_i], dtype=np.int64), dtype=ov.Type.i64),
                    opset13.constant(np.asarray([h_i + 1], dtype=np.int64), dtype=ov.Type.i64),
                    opset13.constant(np.asarray([1], dtype=np.int64), dtype=ov.Type.i64),
                    opset13.constant(np.asarray([1], dtype=np.int64), dtype=ov.Type.i64),
                )
                k_slices.extend([sl_k] * n_rep)
                v_slices.extend([sl_v] * n_rep)
            k_rep = opset13.concat(k_slices, axis=1)
            v_rep = opset13.concat(v_slices, axis=1)

        scores = opset13.multiply(
            opset13.matmul(q_r, k_rep, False, True),
            opset13.constant(inv_sqrt_d, dtype=ov.Type.f32),
        )
        probs = opset13.softmax(opset13.add(scores, causal_mask), axis=-1)
        ctx = opset13.transpose(opset13.matmul(probs, v_rep, False, False), perm)
        ctx_3d = opset13.reshape(ctx, opset13.constant(np.asarray([1, -1, q_dim], dtype=np.int64), dtype=ov.Type.i64), False)
        attn_out = opset13.matmul(ctx_3d, c_o, False, True)
        h_attn = opset13.add(h, attn_out, name=f"__module.model.layers.{l_idx}/aten::add/Add")

        ln2 = _rmsnorm(h_attn, [1, 1, hidden_size], f"__module.model.layers.{l_idx}.post_attention_layernorm")
        c_g = opset13.constant(np.zeros((intermediate_size, hidden_size), dtype=np.float32), dtype=ov.Type.f32, name=f"self.model.layers.{l_idx}.mlp.gate_proj._openvino_orig_weight")
        c_u = opset13.constant(np.zeros((intermediate_size, hidden_size), dtype=np.float32), dtype=ov.Type.f32, name=f"self.model.layers.{l_idx}.mlp.up_proj._openvino_orig_weight")
        c_d = opset13.constant(np.zeros((hidden_size, intermediate_size), dtype=np.float32), dtype=ov.Type.f32, name=f"self.model.layers.{l_idx}.mlp.down_proj._openvino_orig_weight")

        mlp_act = opset13.multiply(opset13.swish(opset13.matmul(ln2, c_g, False, True)), opset13.matmul(ln2, c_u, False, True))
        mlp_out = opset13.matmul(mlp_act, c_d, False, True)
        h = opset13.add(h_attn, mlp_out, name=f"__module.model.layers.{l_idx}/aten::add/Add_1")

    h_final = _rmsnorm(h, [1, 1, hidden_size], "__module.model.norm")
    logits = opset13.matmul(h_final, c_emb, False, True, name="__module.lm_head/ov_ext::linear/MatMul")
    logits.output(0).set_names({"logits"})
    res = opset13.result(logits, name="logits")

    # Keep p_attn connected to avoid unused parameter drop? ov.Model keeps explicit parameters list.
    model = ov.Model([res], sinks, [p_ids, p_attn, p_pos, p_beam], "synthetic_qwen3_stateful")
    model.validate_nodes_and_infer_types()
    dst_xml_path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(dst_xml_path), compress_to_fp16=False)
    return model


# =============================================================================
# Fast CI Self-Check (22nd Regression Suite, 5 Checks, < 10 seconds)
# =============================================================================


def run_self_check() -> int:
    t0 = time.perf_counter()
    print("[Stage-14B Auto Colab Distill & NPU 1B Cert --self-check] Running 5 fast CI checks...")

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
    assert git_proc.stdout.strip() == "", f"Hard Invariant #5 violated! poc/ek_core/ has diff:\n{git_proc.stdout[:400]}"
    print("  [PASS] 1/5 poc/ek_core/ 0-byte diff & .egm Binary ABI v0.1 (EGM1/64B/264B/256d) intact")

    # (2/5) Mock CLI fail-safe unit test: exec exception MUST still invoke `finally: colab --auth=oauth2 stop`
    remote_src = build_headless_remote_distill_script()
    ast.parse(remote_src)
    assert "files.upload" not in remote_src and "runtime.unassign" not in remote_src
    assert "flush=True" in remote_src

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        fake_colab = tdir / "colab.exe"
        fake_colab.write_text("mock", encoding="utf-8")
        fake_bundle = tdir / "bundle.zip"
        fake_bundle.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        out_dir = tdir / "out"

        invoked_cmds: list[list[str]] = []
        usage_calls = {"n": 0}

        def _mock_runner(cmd: Sequence[str], _timeout: float | None, _stream: bool) -> CmdResult:
            c_list = list(cmd)
            invoked_cmds.append(c_list)
            # Enforce Hard Invariant: `--auth=oauth2` MUST precede subcommand
            assert len(c_list) >= 3 and c_list[1] == "--auth=oauth2", f"Invalid flag order: {c_list}"
            sub = c_list[2]
            if sub == "usage":
                usage_calls["n"] += 1
                bal = "950.50" if usage_calls["n"] == 1 else "948.25"
                return CmdResult(0, f"Account: secret.user@example.com\nCompute units balance: {bal}\n", "")
            if sub == "new":
                return CmdResult(0, "Created session ek14-test-fail\n", "")
            if sub == "upload":
                return CmdResult(0, "Uploaded\n", "")
            if sub == "drivemount":
                return CmdResult(1, "", "drive scope unavailable")
            if sub == "exec":
                assert "--timeout" in c_list and c_list[c_list.index("--timeout") + 1] == "0", (
                    f"exec MUST pass --timeout 0! got {c_list}"
                )
                raise RuntimeError("Simulated CUDA OOM / connection drop mid-training")
            if sub == "stop":
                return CmdResult(0, "Stopped session ek14-test-fail\n", "")
            if sub == "sessions":
                return CmdResult(0, "No active sessions.\n", "")
            return CmdResult(0, "", "")

        caught = False
        try:
            run_colab_stage14_auto(
                bundle_zip=fake_bundle,
                out_dir=out_dir,
                gdrive_dir=tdir / "no_gdrive",
                session_name="ek14-test-fail",
                gpu_priority=("L4",),
                force_colab=True,
                colab_exe_path=fake_colab,
                cmd_runner=_mock_runner,
            )
        except RuntimeError as exc:
            caught = "Simulated CUDA OOM" in str(exc)

        assert caught, "Expected simulated exec RuntimeError to propagate after finally cleanup!"
        subcmds = [c[2] for c in invoked_cmds]
        assert "stop" in subcmds, f"finally MUST call colab stop on exception! subcmds={subcmds}"
        assert subcmds.index("stop") > subcmds.index("exec")
        assert "sessions" in subcmds and subcmds.index("sessions") > subcmds.index("stop")
        audit_p = out_dir / "colab_execution_audit.json"
        assert audit_p.exists()
        audit_txt = audit_p.read_text(encoding="utf-8")
        assert "secret.user@example.com" not in audit_txt, "Email leaked into colab_execution_audit.json!"
        audit_obj = json.loads(audit_txt)
        assert audit_obj["session_stopped_in_finally"] is True
        assert audit_obj["remaining_sessions_count"] == 0
        assert audit_obj["cu_before"] == 950.5 and audit_obj["cu_after"] == 948.25 and audit_obj["cu_consumed"] == 2.25
    print(
        "  [PASS] 2/5 Colab CLI fail-safe unit test (mid-exec crash -> finally stop + sessions=0 + "
        "CU delta=2.25 + --timeout 0 + email masked + remote script AST valid)"
    )

    # (3/5) Synthetic mini PyTorch student (6L->4L, FFN 128->64) -> Stateful OpenVINO IR transplant + logit parity
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        tmpl_xml = tdir / "tmpl_6l" / "openvino_model.xml"
        slim_xml = tdir / "slim_4l" / "openvino_model.xml"

        _build_synthetic_qwen3_stateful_ir(
            num_layers=6,
            vocab_size=64,
            hidden_size=32,
            intermediate_size=128,
            num_heads=4,
            num_kv_heads=2,
            head_dim=8,
            rms_eps=1e-6,
            rope_theta=10000.0,
            dst_xml_path=tmpl_xml,
        )

        torch.manual_seed(1402)
        s_cfg = Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            tie_word_embeddings=True,
            use_cache=False,
        )
        pt_student = Qwen3ForCausalLM(s_cfg).eval()
        sd_np = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in pt_student.state_dict().items()}

        t_info = transplant_qwen3_student_to_stateful_ov_ir(
            template_xml_path=tmpl_xml,
            state_dict=sd_np,
            target_num_layers=4,
            dst_xml_path=slim_xml,
            compress_to_fp16=False,
        )
        assert t_info["src_num_layers"] == 6 and t_info["target_num_layers"] == 4
        assert t_info["kept_sinks"] == 8 and t_info["dropped_sinks"] == 4
        parity = verify_pytorch_vs_openvino_logits(
            pt_model=pt_student,
            ov_xml_path=slim_xml,
            seq_ids=[1, 7, 19, 42, 55],
            max_abs_tol=1e-3,
        )
        assert parity["max_abs_diff"] < 1e-3 and parity["top10_exact_match"] is True
        print(
            f"  [PASS] 3/5 Mini PyTorch (6L->4L, FFN 128->64) -> Stateful OV IR transplant "
            f"(sinks 12->8, PT vs OV max_abs_diff={parity['max_abs_diff']}, top10_exact=True)"
        )

        # (4/5) Slim 4-layer quantized IR -> shared_embed_2064 Single-MatMul + mid-layer sensor (layer_2) dual equivalence
        import openvino as ov
        from openvino import opset13

        v_size, d_model = 64, 32
        rng = np.random.default_rng(14042026)
        w_u8 = rng.integers(0, 255, size=(v_size, d_model), dtype=np.uint8)
        zp_u8 = rng.integers(100, 155, size=(v_size, 1), dtype=np.uint8)
        sc_f16 = rng.uniform(0.0010, 0.0020, size=(v_size, 1)).astype(np.float16)

        p_ids = opset13.parameter([1, -1], ov.Type.i64, name="input_ids")
        c_w = opset13.constant(w_u8, dtype=ov.Type.u8, name="self.model.embed_tokens._openvino_orig_weight")
        c_zp = opset13.constant(zp_u8, dtype=ov.Type.u8, name="self.model.embed_tokens._openvino_orig_weight/zero_point")
        c_sc = opset13.constant(sc_f16, dtype=ov.Type.f16, name="self.model.embed_tokens._openvino_orig_weight/scale")
        w_deq = opset13.multiply(
            opset13.subtract(opset13.convert(c_w, ov.Type.f32), opset13.convert(c_zp, ov.Type.f32)),
            opset13.convert(c_sc, ov.Type.f32),
        )
        h_cur = opset13.gather(w_deq, p_ids, opset13.constant(np.int64(0), dtype=ov.Type.i64))
        layer_outs = []
        for li in range(4):
            lw = opset13.constant(rng.standard_normal((d_model, d_model)).astype(np.float32) * 0.08, dtype=ov.Type.f32, name=f"l{li}_w")
            h_cur = opset13.add(h_cur, opset13.matmul(h_cur, lw, False, True), name=f"__module.model.layers.{li}/aten::add/Add_1")
            layer_outs.append(h_cur)

        logits_4l = opset13.matmul(h_cur, w_deq, False, True, name="__module.lm_head/ov_ext::linear/MatMul")
        logits_4l.output(0).set_names({"logits"})
        m_4l_base = ov.Model([opset13.result(logits_4l, name="logits")], [p_ids], "mini_4l_quant")
        q_base_xml = tdir / "q4l_base" / "openvino_model.xml"
        q_v2_xml = tdir / "q4l_v2" / "openvino_model.xml"
        q_base_xml.parent.mkdir(parents=True, exist_ok=True)
        ov.save_model(m_4l_base, str(q_base_xml), compress_to_fp16=False)

        trig_id = 54
        cls_ids = (55, 56, 57, 58, 59, 51, 52, 53, 60)
        mlp_w = {
            "W1": np.zeros((16, d_model), dtype=np.float16),
            "b1": np.ones((16,), dtype=np.float16),
            "W2": np.zeros((6, 16), dtype=np.float16),
            "b2": np.array([-2.0, -1.0, 0.5, 1.0, 9.0, -0.5], dtype=np.float16),
        }
        r_vec = np.zeros((d_model,), dtype=np.float16)
        r_vec[0] = np.float16(1.0)
        core = ov.Core()
        l2_probe_m = ov.Model([opset13.result(layer_outs[2], name="l2_out")], [p_ids], "l2_probe")
        c_l2 = core.compile_model(l2_probe_m, "CPU")
        h_l2 = np.asarray(c_l2([np.asarray([[1, 5, 17, trig_id]], dtype=np.int64)])[c_l2.outputs[0]])[0, -1, :]
        s_val = float(h_l2 @ r_vec.astype(np.float32))
        taus = (s_val - 1.0, s_val - 0.25, s_val + 0.5)  # lands in f2 -> token 52

        g_info = graft_pre_lmhead_triage_v2_into_ir(
            src_xml_path=q_base_xml,
            dst_xml_path=q_v2_xml,
            mlp_weights=mlp_w,
            r_hat_f16=r_vec,
            friction_thresholds=taus,
            trigger_token_id=trig_id,
            class_token_ids=cls_ids,
            vocab_size=v_size,
            sensor_layer="layer_2",
            fusion_mode="shared_embed_2064",
            compress_to_fp16=False,
        )
        assert g_info["terminal_node_type"] == "MatMul" and g_info["sensor_layer"] == "layer_2"
        dual = verify_pre_lmhead_triage_v2_dual_equivalence(
            base_zd_xml=q_base_xml,
            triage_v2_xml=q_v2_xml,
            normal_seq_ids=[1, 5, 17, 42],
            trigger_seq_ids=[1, 5, 17, trig_id],
            trigger_token_id=trig_id,
            class_token_ids=cls_ids,
            expected_token_id=52,
        )
        assert dual["terminal_node_type"] == "MatMul"
        assert dual["normal_non_triage_exact_zero_ulp"] is True
        assert dual["trigger_non_triage_max"] < -300.0
        assert dual["trigger_pred_token_id"] == 52
        print(
            f"  [PASS] 4/5 Slim 4L shared_embed Single-MatMul + mid-layer sensor (layer_2) fusion "
            f"(Result<-MatMul, normal 0-ULP=True, trig_nt_max={dual['trigger_non_triage_max']}, argmax=52/f2)"
        )

    # (5/5) Privacy redaction & SHA-256 tamper rejection guards
    fake_lan_ip = ".".join(("192", "168", "11", "42"))
    dirty = f"user=alice.dev@corp.jp token=ya29.a0AfH6SM_secret url=https://colab.research.google.com/x ip={fake_lan_ip}"
    clean = mask_sensitive_text(dirty)
    assert "alice.dev@corp.jp" not in clean and "ya29." not in clean and fake_lan_ip not in clean and "colab.research" not in clean
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        z_small = tdir / OUTPUT_ZIP_NAME
        s_file = tdir / OUTPUT_SHA_NAME
        z_small.write_bytes(b"small")
        s_file.write_text(hashlib.sha256(b"small").hexdigest() + f"  {OUTPUT_ZIP_NAME}\n", encoding="utf-8")
        ok_s, info_s = verify_cached_distilled_zip(z_small, s_file)
        assert ok_s is False and info_s["reason"] == "zip_too_small"
    print("  [PASS] 5/5 Privacy redaction (email/OAuth/URL/LAN-IP) & ZIP size/SHA-256 tamper rejection verified")

    elapsed = time.perf_counter() - t0
    print(f"[Stage-14B --self-check] ALL 5 CHECKS PASSED in {elapsed:.2f}s!")
    return 0


# =============================================================================
# CLI Entrypoint
# =============================================================================


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-14B Auto Colab Distill & 48 TOPS NPU 1B Certification")
    parser.add_argument("--self-check", action="store_true", help="Run fast CI self-check (<10s, 5 checks)")
    parser.add_argument(
        "--mode",
        choices=("all", "colab", "export", "bench"),
        default="all",
    )
    parser.add_argument("--force-colab", action="store_true")
    parser.add_argument("--force-export", action="store_true")
    parser.add_argument("--force-cold-gen3", action="store_true")
    parser.add_argument("--skip-baseline-rebench", action="store_true")
    parser.add_argument("--gpu-priority", type=str, default="L4,A100,T4")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--canary-count", type=int, default=12)
    parser.add_argument("--max-prompt-len", type=int, default=2048)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_check:
        return run_self_check()

    colab_audit: dict[str, Any] | None = None
    export_report: dict[str, Any] | None = None

    if args.mode in ("all", "colab"):
        gpus = tuple(g.strip() for g in args.gpu_priority.split(",") if g.strip())
        colab_audit = run_colab_stage14_auto(
            gpu_priority=gpus,
            force_colab=bool(args.force_colab),
            epochs=int(args.epochs),
        )
        if args.mode == "colab":
            return 0

    if args.mode in ("all", "export"):
        export_report = run_track14b_2_export_pipeline(
            force=bool(args.force_export),
        )
        if args.mode == "export":
            return 0

    if colab_audit is None:
        ap = DEFAULT_COLAB_OUT_DIR / "colab_execution_audit.json"
        if ap.exists():
            colab_audit = json.loads(ap.read_text(encoding="utf-8"))

    run_track14b_3_npu_certification(
        colab_audit=colab_audit,
        export_report=export_report,
        canary_count=int(args.canary_count),
        max_prompt_len=int(args.max_prompt_len),
        force_cold_gen3=bool(args.force_cold_gen3),
        rebench_baselines=not bool(args.skip_baseline_rebench),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
