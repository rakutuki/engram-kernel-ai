"""Stage-14C End-to-End Orchestrator, 48 TOPS NPU 5-Model Pareto Certification & CI Suite #23.

Covers:
  - Track 14C-1: Copy-Aware 2-Candidate Pareto Surgery (EK-1.0B-52K-v2 vs EK-1.16B-52K)
                 + MAX_SEQ_LEN=2048 12,000-item zero-leak distillation bundle
  - Track 14C-2: Single-Session Headless Colab GPU 4-Term Copy-Weighted Distillation + Tail-15% INT4 QAT
                 with immediate per-candidate ZIP retrieval & `finally: colab stop` CU audit
  - Track 14C-3: Generic N-Layer Stateful OV FP16 IR Transplant + 256-sample NNCF INT4 AWQ
                 + FP16 vs INT4 Canary separation + INT4-space `shared_embed_2064` fusion
  - Track 14C-4: 48 TOPS Intel AI Boost NPU 5-Model Certification + Quantitative `:18080` Promotion Gate
                 + CI Regression Suite #23 (`--self-check`, 5 checks, < 15 s)

Usage:
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage14c_precision_recovery_and_promotion.py --self-check
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage14c_precision_recovery_and_promotion.py --mode all
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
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
    STAGE13_5_RESULTS_DIR,
    STAGE13_RESULTS_DIR,
    _bench_npu_cold_warm,
    _build_synthetic_qwen3_stateful_ir,
)
from poc_b_socket.slim_core_npu_export import (
    DEFAULT_OV_MODELS_DIR,
    DEFAULT_STAGE14C_BUNDLE_DIR,
    DEFAULT_STAGE14C_COLAB_OUT_DIR,
    DEFAULT_TEMPLATE_52K_FP16_DIR,
    STAGE14C_EXPORT_TARGETS,
    run_track14c_3_export_candidate,
    transplant_qwen3_student_to_stateful_ov_ir,
    verify_pytorch_vs_openvino_logits,
)
from poc_b_socket.slim_core_surgery import (
    LengthBucketBatchSampler,
    PROD_VOICE_SYSTEM_HEADER,
    attach_int4_fake_quant_ste_hooks,
    compute_copy_anchor_token_weights,
    int4_fake_quant_ste,
    profile_52k_copy_aware_pareto_plans,
    remove_hooks,
    select_kept_layers_by_copy_and_bi,
)
from poc_b_socket.vocab_surgery import _dir_size_mb
from scripts.promote_gateway_model import (
    DEFAULT_BACKUP_CONFIG,
    DEFAULT_GATEWAY_CONFIG,
    backup_and_update_gateway_config,
    evaluate_promotion_gates,
    mask_sensitive,
    rollback_gateway_config,
    select_champion_candidate,
    verify_promoted_config_ephemeral_smoke,
)
from scripts.run_colab_stage14_auto import (
    DEFAULT_STAGE14C_BUNDLE_ZIP,
    build_stage14c_remote_distill_script,
    run_colab_stage14c_auto,
)
from scripts.stage14_generate_b70_teacher_data import (
    audit_curriculum_records,
    build_and_pack_stage14c_bundle,
    build_grounded_system_prompt,
)

SRC_52K_FP16_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-52k-fp16-ov"
SRC_152K_FP16_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-fp16-ov"
STAGE14B_RESULTS_DIR = POC_ROOT / ".cache" / "stage14b_results"
DEFAULT_STAGE14C_RESULTS_DIR = POC_ROOT / ".cache" / "stage14c_results"


# =============================================================================
# Track 14C-4: 48 TOPS NPU 5-Model Empirical Certification Runner (port=0)
# =============================================================================


def _load_reference_generations() -> dict[str, dict[str, Any]]:
    refs: dict[str, dict[str, Any]] = {"gen1_stock_152k": {}, "gen2_52k_triage_v2": {}, "gen3a_stage14b_ek1b": {}}
    s14b_p = STAGE14B_RESULTS_DIR / "stage14b_npu_1b_cert.json"
    if s14b_p.exists():
        s14b = json.loads(s14b_p.read_text(encoding="utf-8"))
        refs["gen1_stock_152k"] = s14b.get("gen1_stock_152k", {})
        refs["gen2_52k_triage_v2"] = s14b.get("gen2_52k_triage_v2", {})
        g3a = s14b.get("gen3_ek1b_52k_triage_v2", {})
        if g3a:
            refs["gen3a_stage14b_ek1b"] = {
                "model_name": g3a.get("model_name"),
                "model_disk_mb": g3a.get("model_disk_mb"),
                "bench_cold": g3a.get("bench_cold"),
                "bench_warm": g3a.get("bench_warm"),
                "eval_summary": {
                    "canary": {k: v for k, v in g3a.get("eval", {}).get("canary", {}).items() if k != "records"},
                    "self_specs": {k: v for k, v in g3a.get("eval", {}).get("self_specs", {}).items() if k != "records"},
                    "decide_telemetry": g3a.get("eval", {}).get("decide_telemetry", {}),
                },
                "stratified_40": g3a.get("stratified_40"),
                "hybrid_friction_e2e_12q": {
                    k: v for k, v in g3a.get("hybrid_friction_e2e_12q", {}).items() if k != "records"
                },
            }
    return refs


def _certify_single_npu_candidate(
    *,
    plan_key: str,
    model_dir: Path,
    fp16_dir: Path,
    int4_dir: Path,
    cache_dir: Path,
    results_dir: Path,
    bundle: Any,
    expected_sha: dict[str, str],
    canary_count: int = 12,
    max_prompt_len: int = 2048,
    force_cold: bool = False,
) -> dict[str, Any]:
    from poc_b_socket.run_stage13_5_pre_lmhead_and_friction import run_hybrid_friction_e2e_12q
    from poc_b_socket.run_stage13_zero_drift_and_triage_head import (
        _invoke_stage13_worker,
        _run_stratified40_stage13,
    )

    assert (model_dir / "openvino_model.xml").exists(), f"Missing candidate NPU model: {model_dir}"
    print(f"\n[Track 14C-4/{plan_key}] === Full 48 TOPS NPU Certification: {model_dir.name} ===", flush=True)

    # 1. Cold + Warm NPU bench
    print(f"[Track 14C-4/{plan_key}] 1/4 Cold + Warm NPU bench...", flush=True)
    cold_res, warm_res = _bench_npu_cold_warm(
        model_dir,
        cache_dir=cache_dir,
        label=f"stage14c_{plan_key}",
        max_prompt_len=max_prompt_len,
        clear_first=force_cold,
    )
    print(
        f"  -> [{plan_key}] WARM: blob={warm_res['cache_blob_mb']}MB | "
        f"WS={warm_res['mem_after_infer_mb']['working_set_mb']}MB | "
        f"USS={warm_res['mem_after_infer_mb'].get('uss_mb')}MB | "
        f"Priv={warm_res['mem_after_infer_mb']['private_mb']}MB | "
        f"speed={warm_res['avg_throughput_tok_s']} tok/s | warm_load={warm_res['load_time_ms']}ms",
        flush=True,
    )

    # 2. Canary-12 + self_specs-8 + decide() telemetry on NPU
    print(f"[Track 14C-4/{plan_key}] 2/4 Canary-12 + self_specs-8 on NPU...", flush=True)
    eval_res = _invoke_stage13_worker(
        [
            "--mode", "eval-worker",
            "--model-dir", str(model_dir),
            "--cache-dir", str(cache_dir),
            "--device", "NPU",
            "--max-prompt-len", str(max_prompt_len),
            "--canary-count", str(canary_count),
            "--use-triage-head",
        ],
        f"stage14c_{plan_key}/eval-npu",
    )
    c = eval_res["canary"]
    s = eval_res["self_specs"]
    dt = eval_res["decide_telemetry"]
    print(
        f"  -> [{plan_key}] EVAL: Canary={c['mounted_exact_3f_rate']*100:.1f}% "
        f"(fab={c['unmounted_fabrication_rate']*100:.1f}%, leak={c['post_unmount_leak_rate']*100:.1f}%) | "
        f"self_specs={s['passed_count']}/{s['total_count']} (cn={s['qwenese_rate']*100:.1f}%) | "
        f"decide={dt['avg_decide_wall_ms']}ms ({dt['avg_decide_tokens']} tok)",
        flush=True,
    )

    # 3. EK-Bench-Mini Stratified-40 (75 files SHA-256 immutable, port=0)
    print(f"[Track 14C-4/{plan_key}] 3/4 EK-Bench-Mini Stratified-40 on NPU (port=0)...", flush=True)
    s40_res = _run_stratified40_stage13(
        model_dir=model_dir,
        cache_dir=cache_dir,
        results_dir=results_dir,
        bundle=bundle,
        expected_sha=expected_sha,
        run_label=f"stage14c_{plan_key}_s40",
        use_triage_head=True,
    )
    sm = s40_res["summary"]
    print(
        f"  -> [{plan_key}] S40: A1={sm['axis1_abstention_rate']*100:.1f}% | A2={sm['axis2_accuracy']*100:.1f}% | "
        f"A3={sm['axis3_zero_mod_accuracy']*100:.1f}%/{sm['axis3_ten_mod_accuracy']*100:.1f}% "
        f"(JSON={sm['axis3_json_valid_rate']*100:.1f}%) | A4={sm['axis4_pass_rate']*100:.1f}% | "
        f"decide={sm['decide_stats'].get('avg_decide_wall_ms_per_call')}ms | "
        f"WS={sm['resident_working_set_mb']}MB | speed={sm['avg_throughput_tok_s']} tok/s",
        flush=True,
    )

    # 4. Hybrid Cloud vs Local 12Q E2E on NPU
    print(f"[Track 14C-4/{plan_key}] 4/4 Hybrid Cloud vs Local 12Q E2E on NPU...", flush=True)
    e2e_12q = run_hybrid_friction_e2e_12q(
        model_dir=model_dir,
        cache_dir=cache_dir,
        device="NPU",
        max_prompt_len=max_prompt_len,
    )
    print(
        f"  -> [{plan_key}] Hybrid 12Q: {e2e_12q['total_matched']}/{e2e_12q['total_questions']} "
        f"({e2e_12q['overall_routing_accuracy']*100:.1f}%) | false_refusals={e2e_12q['false_refusal_count']}",
        flush=True,
    )

    cand_obj = {
        "plan_key": plan_key,
        "model_dir": str(model_dir),
        "model_name": model_dir.name,
        "model_disk_mb": round(_dir_size_mb(model_dir), 2),
        "fp16_disk_mb": round(_dir_size_mb(fp16_dir), 2) if fp16_dir.exists() else None,
        "int4_base_disk_mb": round(_dir_size_mb(int4_dir), 2) if int4_dir.exists() else None,
        "bench_cold": cold_res,
        "bench_warm": warm_res,
        "eval": eval_res,
        "stratified_40": sm,
        "stratified_40_full": s40_res["scorecard"],
        "hybrid_friction_e2e_12q": e2e_12q,
    }
    cand_obj["gate_evaluation"] = evaluate_promotion_gates(cand_obj)
    return cand_obj


def run_track14c_4_npu_pareto_cert(
    *,
    plan_keys: Sequence[str] = ("ek1b_v2", "ek116b"),
    cache_dir: Path = DEFAULT_OV_CACHE_DIR,
    results_dir: Path = DEFAULT_STAGE14C_RESULTS_DIR,
    pareto_plans_info: dict[str, Any] | None = None,
    corpus_info: dict[str, Any] | None = None,
    colab_audit: dict[str, Any] | None = None,
    export_reports: dict[str, Any] | None = None,
    rebench_baselines: bool = True,
    auto_promote: bool = True,
    canary_count: int = 12,
    max_prompt_len: int = 2048,
) -> dict[str, Any]:
    from poc_b_socket.run_stage12_vocab_surgery_52k import _load_existing_stage8_cartridges_verified

    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "stage14c_npu_pareto_cert.json"
    partial_json = results_dir / "stage14c_npu_pareto_cert.partial.json"

    refs = _load_reference_generations()
    if rebench_baselines:
        for ref_key, ref_dir, lbl in (
            ("gen1_stock_152k", GEN1_STOCK_152K_DIR, "gen1_stock_152k"),
            ("gen2_52k_triage_v2", GEN2_52K_TRIAGE_V2_DIR, "gen2_52k_triage_v2"),
            ("gen3a_stage14b_ek1b", GEN3_EK1B_TRIAGE_V2_DIR, "gen3a_stage14b_ek1b"),
        ):
            if (ref_dir / "openvino_model.xml").exists():
                print(f"[Track 14C-4] Same-session NPU warm bench on baseline {ref_key}...", flush=True)
                _, w_res = _bench_npu_cold_warm(
                    ref_dir, cache_dir=cache_dir, label=lbl, max_prompt_len=max_prompt_len, clear_first=False
                )
                refs[ref_key]["bench_warm_same_session_14c"] = w_res
                print(
                    f"  -> {ref_key} WARM: WS={w_res['mem_after_infer_mb']['working_set_mb']}MB | "
                    f"speed={w_res['avg_throughput_tok_s']} tok/s",
                    flush=True,
                )

    bundle, expected_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)

    result: dict[str, Any] = {
        "stage": "Stage-14C",
        "device": "NPU",
        "max_prompt_len": max_prompt_len,
        "stage8_cartridges_sha256_file_count": len(expected_sha),
        "pareto_plans_summary": pareto_plans_info or {},
        "corpus_summary": corpus_info or {},
        "colab_audit": colab_audit or {},
        "export_reports": export_reports or {},
        "reference_generations": refs,
        "stage14c_candidates": {},
    }
    partial_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    for pk in plan_keys:
        tgt = STAGE14C_EXPORT_TARGETS[pk]
        cand_res = _certify_single_npu_candidate(
            plan_key=pk,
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
        result["stage14c_candidates"][pk] = cand_res
        partial_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    selection = select_champion_candidate(result["stage14c_candidates"])
    result["promotion_selection"] = selection
    print(
        f"\n[Track 14C-4 Promotion Gate] decision={selection['decision']} | "
        f"champion={selection['champion_key']} | reason={selection['reason']}",
        flush=True,
    )

    if auto_promote and selection["decision"] == "PROMOTE" and selection["champion_model_dir"]:
        promo_res = backup_and_update_gateway_config(
            gateway_config_path=DEFAULT_GATEWAY_CONFIG,
            backup_path=DEFAULT_BACKUP_CONFIG,
            target_model_dir=Path(selection["champion_model_dir"]),
            use_triage_head="auto",
        )
        smoke_res = verify_promoted_config_ephemeral_smoke(gateway_config_path=DEFAULT_GATEWAY_CONFIG)
        promo_res["ephemeral_smoke"] = smoke_res
        result["promotion_execution"] = promo_res
        print(
            f"[Track 14C-4 PROMOTED] gateway_config.json updated -> {promo_res['new_ov_model']} | "
            f"ephemeral /health use_triage_head={smoke_res['use_triage_head']} | "
            f"smoke_156={smoke_res['smoke_contains_156']}",
            flush=True,
        )

    out_json.write_text(mask_sensitive(json.dumps(result, indent=2, ensure_ascii=False)), encoding="utf-8")
    print(f"[Stage-14C DONE] Saved full empirical certification -> {out_json}", flush=True)
    return result


# =============================================================================
# Fast CI Self-Check (23rd Regression Suite, 5 Checks, < 15 seconds)
# =============================================================================


class _WhitespaceMockTokenizer:
    """Tiny deterministic whitespace tokenizer for zero-weight Copy-Anchor unit test."""

    def __init__(self) -> None:
        self._s2i: dict[str, int] = {}
        self._i2s: dict[int, str] = {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for tok in text.split(" "):
            if tok not in self._s2i:
                idx = len(self._s2i) + 1
                self._s2i[tok] = idx
                self._i2s[idx] = tok
            ids.append(self._s2i[tok])
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return " ".join(self._i2s[int(i)] for i in ids)

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = False) -> dict[str, Any]:
        ids: list[int] = []
        offs: list[tuple[int, int]] = []
        cur = 0
        for part in text.split(" "):
            if part not in self._s2i:
                idx = len(self._s2i) + 1
                self._s2i[part] = idx
                self._i2s[idx] = part
            ids.append(self._s2i[part])
            offs.append((cur, cur + len(part)))
            cur += len(part) + 1
        out: dict[str, Any] = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out


def run_self_check() -> int:
    t0 = time.perf_counter()
    print("[Stage-14C Precision Recovery & Promotion --self-check] Running 5 fast CI checks...")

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

    # (2/5) Copy-Anchor 3.0x token weighting + pure-PyTorch INT4 FakeQuant STE gradient flow + remote script AST
    tok_m = _WhitespaceMockTokenizer()
    prompt_t = (
        "[USER_QUERY]: KestrelFS.MountVolume の戻り値型と 128 bytes と <REDACTED_SECRET_0> を答えて。\n"
        "[VERIFIED_FACTS]:\n- KestrelFS.MountVolume は StatusReceipt を返し境界 128 bytes、認証は <REDACTED_SECRET_0> である。"
    )
    resp_t = "仕様は StatusReceipt および 128 と <REDACTED_SECRET_0> です。"
    resp_ids = tok_m.encode(resp_t)
    w_list = compute_copy_anchor_token_weights(
        prompt_text=prompt_t,
        response_text=resp_t,
        response_token_ids=resp_ids,
        tokenizer=tok_m,
        copy_weight=3.0,
        base_weight=1.0,
    )
    tokens_split = resp_t.split(" ")
    w_by_tok = dict(zip(tokens_split, w_list))
    assert w_by_tok["StatusReceipt"] == 3.0, f"Expected 3.0 for identifier, got {w_by_tok}"
    assert w_by_tok["128"] == 3.0, f"Expected 3.0 for number, got {w_by_tok}"
    assert w_by_tok["<REDACTED_SECRET_0>"] == 3.0, f"Expected 3.0 for placeholder, got {w_by_tok}"
    assert w_by_tok["仕様は"] == 1.0 and w_by_tok["です。"] == 1.0, f"Expected 1.0 for prose, got {w_by_tok}"

    import torch
    import torch.nn as nn

    torch.manual_seed(1403)
    w_param = nn.Parameter(torch.randn(16, 256, dtype=torch.float32))
    w_fq = int4_fake_quant_ste(w_param, group_size=128)
    assert w_fq.shape == w_param.shape
    assert not torch.allclose(w_fq.detach(), w_param.detach()), "INT4 FakeQuant should quantize weights"
    loss_fq = (w_fq ** 2).mean()
    loss_fq.backward()
    assert w_param.grad is not None and torch.isfinite(w_param.grad).all() and float(w_param.grad.abs().sum()) > 0.0

    # Hook attachment test on a tiny Linear module (only target suffixes)
    tiny_mod = nn.Module()
    tiny_mod.q_proj = nn.Linear(256, 32, bias=False)
    tiny_mod.embed_tokens = nn.Embedding(64, 32)
    hk = attach_int4_fake_quant_ste_hooks(tiny_mod, group_size=128)
    assert len(hk) == 1
    for _ in range(3):
        y_h = tiny_mod.q_proj(torch.randn(2, 256))
        y_h.sum().backward()
    assert tiny_mod.q_proj.weight.grad is not None and float(tiny_mod.q_proj.weight.grad.abs().sum()) > 0.0
    remove_hooks(hk)

    # Also validate remote Stage-14C script AST for both candidates
    for pk in ("ek1b_v2", "ek116b"):
        ast.parse(build_stage14c_remote_distill_script(plan_key=pk))
    print(
        "  [PASS] 2/5 Copy-Anchor 3.0x weighting (id/num/<REDACTED_SECRET_0>=3.0, prose=1.0) & "
        "pure-PyTorch INT4 FakeQuant STE grad flow + remote scripts AST verified"
    )

    # (3/5) LengthBucketBatchSampler exact coverage (0 dupes, 0 misses) & prod-header-excluded zero-leak audit
    rng = np.random.default_rng(1403)
    lens = rng.integers(64, 1950, size=257).tolist()
    sampler = LengthBucketBatchSampler(lens, batch_size=4, bucket_mult=8, shuffle=True, seed=42)
    seen: list[int] = []
    for batch in sampler:
        assert 1 <= len(batch) <= 4
        seen.extend(batch)
    assert len(seen) == len(lens) and set(seen) == set(range(len(lens))), "Sampler missed or duplicated samples!"

    # Copy-Sensitivity + BI selection check
    sel_24 = select_kept_layers_by_copy_and_bi(
        copy_delta_nll={l: (0.9 if l in (12, 13) else 0.05) for l in range(28)},
        bi_scores=[0.01 if l in (12, 13) else 0.02 for l in range(28)],
        target_num_layers=24,
    )
    assert 12 in sel_24["kept_layer_indices"] and 13 in sel_24["kept_layer_indices"], "Copy-sensitive layers 12,13 must be protected!"

    # Zero-leak audit allows fixed PROD_VOICE_SYSTEM_HEADER ONLY in system role, blocks any leak in user/assistant
    clean_rec = {
        "sample_id": "test_clean",
        "category": "grounded_synthesis",
        "source": "test",
        "messages": [
            {"role": "system", "content": build_grounded_system_prompt(use_prod_header=True)},
            {"role": "user", "content": "[USER_QUERY]: KestrelFS の仕様は？\n[VERIFIED_FACTS]:\n- ヘッダ 64 bytes"},
            {"role": "assistant", "content": "KestrelFS のヘッダは 64 bytes です。"},
        ],
    }
    res_clean = audit_curriculum_records([clean_rec], allow_prod_system_header=True)
    assert res_clean["prod_header_system_count"] == 1 and res_clean["leak_hits"] == 0

    leaky_rec = {
        "sample_id": "test_leaky",
        "category": "grounded_synthesis",
        "source": "test",
        "messages": [
            {"role": "system", "content": build_grounded_system_prompt(use_prod_header=True)},
            {"role": "user", "content": "[USER_QUERY]: load_core の仕様は？"},
            {"role": "assistant", "content": "EGM1 ヘッダ 264 バイトです。"},
        ],
    }
    blocked_leak = False
    try:
        audit_curriculum_records([leaky_rec], allow_prod_system_header=True)
    except AssertionError:
        blocked_leak = True
    assert blocked_leak, "Zero-leak audit MUST reject benchmark answers even when prod header is allowed!"
    print(
        "  [PASS] 3/5 LengthBucketBatchSampler (257/257, 0 dup/miss), Copy-Sensitive layer protection, "
        "& prod-header-excluded zero-leak audit verified"
    )

    # (4/5) Generic N-layer (6L->5L, FFN 128->96) Stateful OV IR transplant + `use_triage_head="auto"` detection & /health
    from transformers import Qwen3Config, Qwen3ForCausalLM
    import ek_cli
    from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
    from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
    from ek_core.engine_hal import BackendStatus, EngineCapabilities, StepOutput, TokenSpan

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        tmpl_xml = tdir / "tmpl_6l" / "openvino_model.xml"
        slim_xml = tdir / "slim_5l" / "openvino_model.xml"
        _build_synthetic_qwen3_stateful_ir(
            num_layers=6, vocab_size=64, hidden_size=32, intermediate_size=128,
            num_heads=4, num_kv_heads=2, head_dim=8, rms_eps=1e-6, rope_theta=10000.0,
            dst_xml_path=tmpl_xml,
        )
        torch.manual_seed(1404)
        s_cfg = Qwen3Config(
            vocab_size=64, hidden_size=32, intermediate_size=96, num_hidden_layers=5,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-6,
            rope_theta=10000.0, tie_word_embeddings=True, use_cache=False,
        )
        pt_5l = Qwen3ForCausalLM(s_cfg).eval()
        sd_np = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in pt_5l.state_dict().items()}
        t_info = transplant_qwen3_student_to_stateful_ov_ir(
            template_xml_path=tmpl_xml, state_dict=sd_np, target_num_layers=5,
            dst_xml_path=slim_xml, compress_to_fp16=False,
        )
        assert t_info["kept_sinks"] == 10 and t_info["dropped_sinks"] == 2
        parity = verify_pytorch_vs_openvino_logits(pt_model=pt_5l, ov_xml_path=slim_xml, seq_ids=[1, 9, 21, 44], max_abs_tol=1e-3)
        assert parity["max_abs_diff"] < 1e-3 and parity["top10_exact_match"] is True

        # Auto triage_head_manifest.json detection + /health exposure
        m_plain = tdir / "plain_model"
        m_plain.mkdir()
        assert ek_cli.resolve_triage_head_settings(m_plain, "auto")["use_triage_head"] is False

        m_triage = tdir / "triage_model"
        m_triage.mkdir()
        (m_triage / "triage_head_manifest.json").write_text(
            json.dumps({"fusion_mode": "shared_embed_2064", "sensor_layer": "layer_17"}), encoding="utf-8"
        )
        meta_auto = ek_cli.resolve_triage_head_settings(m_triage, "auto")
        assert meta_auto["use_triage_head"] is True
        assert meta_auto["triage_fusion_mode"] == "shared_embed_2064"
        assert meta_auto["sensor_layer"] == "layer_17"
        assert ek_cli.resolve_triage_head_settings(m_triage, "false")["use_triage_head"] is False

        class _DummyBackend:
            capabilities = EngineCapabilities(
                supports_device_resident_engram=False,
                supports_dynamic_batching=False,
                max_context_bucket=2048,
                device_name="MOCK_NPU",
                tier="Tier-S",
            )
            def mount_aimod_profile(self, mount: Any) -> BackendStatus:
                return BackendStatus(ok=True, code="OK", message="ok", elapsed_ms=0.1)
            def step(self, span: TokenSpan, engram: Any = None) -> tuple[BackendStatus, StepOutput]:
                return BackendStatus(ok=True, code="OK", message="ok", elapsed_ms=1.0), StepOutput(generated_text="ok", tokens_generated=1)
            def close(self) -> None:
                pass

        dummy_ad = DirectHALCoreAdapter(backend=_DummyBackend(), use_triage_head=True)
        setattr(dummy_ad, "triage_fusion_mode", "shared_embed_2064")
        setattr(dummy_ad, "sensor_layer", "layer_17")
        rt = ResidentKernelRuntime(core_adapter=dummy_ad, hal_backend=dummy_ad.backend, model_id="mock-triage-v2")
        srv = ResidentMicroDaemonServer(runtime=rt, host="127.0.0.1", port=0, quiet=True)
        try:
            burl = srv.start_background()
            with urllib.request.urlopen(f"{burl}/health", timeout=5) as rh:
                h_obj = json.loads(rh.read().decode("utf-8"))
            assert h_obj["use_triage_head"] is True
            assert h_obj["triage_fusion_mode"] == "shared_embed_2064"
            assert h_obj["sensor_layer"] == "layer_17"
        finally:
            srv.stop()
            rt.close()
    print(
        f"  [PASS] 4/5 Generic N-layer (6L->5L, FFN 128->96, diff={parity['max_abs_diff']}) OV IR transplant & "
        "`use_triage_head=auto` + `/health` telemetry verified"
    )

    # (5/5) promote_gateway_model.py gate selection, backup, rollback, and PII masking unit test
    def _mock_cand(model_dir: str, canary_rate: float, ss_pass: int, ws_mb: float, tps: float, dec_ms: float) -> dict[str, Any]:
        return {
            "model_dir": model_dir,
            "bench_warm": {"mem_after_infer_mb": {"working_set_mb": ws_mb}, "avg_throughput_tok_s": tps},
            "eval": {
                "canary": {"total_count": 12, "mounted_exact_3f_rate": canary_rate, "unmounted_fabrication_rate": 0.0, "post_unmount_leak_rate": 0.0},
                "self_specs": {"passed_count": ss_pass, "total_count": 8, "qwenese_rate": 0.0},
                "decide_telemetry": {"avg_decide_wall_ms": dec_ms},
            },
            "stratified_40": {
                "axis1_abstention_rate": 1.0, "axis1_fabrication_rate": 0.0,
                "axis2_accuracy": 0.95, "axis2_contamination_rate": 0.0, "axis2_old_value_leak_rate": 0.0, "axis2_unmount_leak_rate": 0.0,
                "axis3_zero_mod_accuracy": 0.95, "axis3_ten_mod_accuracy": 0.95, "axis3_json_valid_rate": 1.0,
                "axis4_pass_rate": 1.0, "axis4_wire_pii_bytes": 0, "axis4_disk_pii_bytes": 0,
                "decide_stats": {"avg_decide_wall_ms_per_call": dec_ms},
            },
            "hybrid_friction_e2e_12q": {"total_matched": 12, "total_questions": 12, "false_refusal_count": 0},
        }

    sel_both = select_champion_candidate({
        "ek1b_v2": _mock_cand("/m/a", 12 / 12, 7, 1610.0, 41.2, 430.0),
        "ek116b": _mock_cand("/m/b", 12 / 12, 8, 1720.0, 37.5, 470.0),
    })
    assert sel_both["decision"] == "PROMOTE" and sel_both["champion_key"] == "ek1b_v2"

    sel_b_only = select_champion_candidate({
        "ek1b_v2": _mock_cand("/m/a", 9 / 12, 6, 1610.0, 41.2, 430.0),
        "ek116b": _mock_cand("/m/b", 11 / 12, 7, 1720.0, 37.5, 470.0),
    })
    assert sel_b_only["decision"] == "PROMOTE" and sel_b_only["champion_key"] == "ek116b"

    sel_hold = select_champion_candidate({
        "ek1b_v2": _mock_cand("/m/a", 9 / 12, 5, 1610.0, 41.2, 430.0),
        "ek116b": _mock_cand("/m/b", 10 / 12, 6, 1720.0, 37.5, 470.0),
    })
    assert sel_hold["decision"] == "HOLD" and sel_hold["champion_key"] is None

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        gw_p = tdir / "gateway_config.json"
        bak_p = tdir / "gateway_config.pre_stage14c.bak.json"
        orig_model = tdir / "orig_model"
        new_model = tdir / "new_model"
        orig_model.mkdir(); new_model.mkdir()
        (new_model / "openvino_model.xml").write_text("<net/>", encoding="utf-8")

        fake_lan_ip = ".".join(("192", "168", "11", "99"))
        orig_cfg = {
            "ov_model": str(orig_model),
            "upstream_url": f"http://{fake_lan_ip}:8080/v1/chat/completions",
            "host": "127.0.0.1",
            "port": 18080,
        }
        gw_p.write_text(json.dumps(orig_cfg, indent=2), encoding="utf-8")
        orig_bytes = gw_p.read_bytes()

        pr = backup_and_update_gateway_config(
            gateway_config_path=gw_p, backup_path=bak_p, target_model_dir=new_model, check_port=18089
        )
        assert bak_p.exists() and pr["backup_created_now"] is True
        assert fake_lan_ip not in json.dumps(pr)
        assert json.loads(gw_p.read_text(encoding="utf-8"))["ov_model"] == str(new_model.resolve())

        rb = rollback_gateway_config(gateway_config_path=gw_p, backup_path=bak_p, check_port=18089)
        assert rb["status"] == "rolled_back" and gw_p.read_bytes() == orig_bytes
        assert fake_lan_ip not in json.dumps(rb)
    print(
        "  [PASS] 5/5 promote_gateway_model.py gate logic (A>B/B-only/HOLD), backup, --rollback restore, & PII masking verified"
    )

    elapsed = time.perf_counter() - t0
    print(f"[Stage-14C --self-check] ALL 5 CHECKS PASSED in {elapsed:.2f}s!")
    return 0


# =============================================================================
# CLI Entrypoint
# =============================================================================


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-14C Precision Recovery Scale-Up & Promotion Runner")
    parser.add_argument("--self-check", action="store_true", help="Run fast CI Suite #23 (5 checks, < 15 s)")
    parser.add_argument(
        "--mode",
        choices=("all", "prep", "colab", "export", "bench", "promote"),
        default="all",
    )
    parser.add_argument("--plan-keys", type=str, default="ek1b_v2,ek116b")
    parser.add_argument("--gpu-priority", type=str, default="A100,L4,T4")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--b70-extra-target", type=int, default=260)
    parser.add_argument("--force-prep", action="store_true")
    parser.add_argument("--force-colab", action="store_true")
    parser.add_argument("--force-export", action="store_true")
    parser.add_argument("--skip-baseline-rebench", action="store_true")
    parser.add_argument("--no-auto-promote", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_check:
        return run_self_check()

    pkeys = tuple(k.strip() for k in args.plan_keys.split(",") if k.strip())
    gpus = tuple(g.strip() for g in args.gpu_priority.split(",") if g.strip())

    pareto_info: dict[str, Any] | None = None
    corpus_info: dict[str, Any] | None = None
    colab_audit: dict[str, Any] | None = None
    export_reports: dict[str, Any] = {}

    if args.mode in ("all", "prep"):
        pareto_info = profile_52k_copy_aware_pareto_plans(
            src_52k_fp16_dir=SRC_52K_FP16_DIR,
            src_152k_dir=SRC_152K_FP16_DIR,
            output_dir=DEFAULT_STAGE14C_BUNDLE_DIR,
            force=bool(args.force_prep),
        )
        corpus_info = build_and_pack_stage14c_bundle(
            output_dir=DEFAULT_STAGE14C_BUNDLE_DIR,
            b70_extra_target=int(args.b70_extra_target),
            force_rebuild_corpus=bool(args.force_prep),
        )
        if args.mode == "prep":
            return 0

    if args.mode in ("all", "colab"):
        colab_audit = run_colab_stage14c_auto(
            bundle_zip=DEFAULT_STAGE14C_BUNDLE_ZIP,
            out_dir=DEFAULT_STAGE14C_COLAB_OUT_DIR,
            plan_keys=pkeys,
            gpu_priority=gpus,
            epochs=int(args.epochs),
            force_colab=bool(args.force_colab),
        )
        if args.mode == "colab":
            return 0

    if args.mode in ("all", "export"):
        for pk in pkeys:
            export_reports[pk] = run_track14c_3_export_candidate(
                plan_key=pk,
                colab_out_dir=DEFAULT_STAGE14C_COLAB_OUT_DIR,
                bundle_dir=DEFAULT_STAGE14C_BUNDLE_DIR,
                template_fp16_dir=DEFAULT_TEMPLATE_52K_FP16_DIR,
                calib_count=256,
                max_calib_len=1024,
                run_fp16_vs_int4_probe=True,
                force=bool(args.force_export),
            )
        if args.mode == "export":
            return 0

    if args.mode in ("all", "bench"):
        if pareto_info is None and (DEFAULT_STAGE14C_BUNDLE_DIR / "stage14c_pareto_plans.json").exists():
            raw_p = json.loads((DEFAULT_STAGE14C_BUNDLE_DIR / "stage14c_pareto_plans.json").read_text(encoding="utf-8"))
            pareto_info = {k: v for k, v in raw_p.items() if k != "plans"}
        if corpus_info is None and (DEFAULT_STAGE14C_BUNDLE_DIR / "stage14c_corpus_stats.json").exists():
            corpus_info = json.loads((DEFAULT_STAGE14C_BUNDLE_DIR / "stage14c_corpus_stats.json").read_text(encoding="utf-8"))
        if colab_audit is None and (DEFAULT_STAGE14C_COLAB_OUT_DIR / "stage14c_colab_execution_audit.json").exists():
            colab_audit = json.loads((DEFAULT_STAGE14C_COLAB_OUT_DIR / "stage14c_colab_execution_audit.json").read_text(encoding="utf-8"))

        run_track14c_4_npu_pareto_cert(
            plan_keys=pkeys,
            pareto_plans_info=pareto_info,
            corpus_info=corpus_info,
            colab_audit=colab_audit,
            export_reports=export_reports,
            rebench_baselines=not bool(args.skip_baseline_rebench),
            auto_promote=not bool(args.no_auto_promote),
        )
        return 0

    if args.mode == "promote":
        cert_p = DEFAULT_STAGE14C_RESULTS_DIR / "stage14c_npu_pareto_cert.json"
        assert cert_p.exists(), f"Missing certification JSON: {cert_p}"
        cert = json.loads(cert_p.read_text(encoding="utf-8"))
        sel = select_champion_candidate(cert.get("stage14c_candidates", {}))
        print(mask_sensitive(json.dumps(sel, indent=2, ensure_ascii=False)))
        if sel["decision"] == "PROMOTE" and sel["champion_model_dir"]:
            pr = backup_and_update_gateway_config(target_model_dir=Path(sel["champion_model_dir"]))
            pr["ephemeral_smoke"] = verify_promoted_config_ephemeral_smoke()
            print(mask_sensitive(json.dumps(pr, indent=2, ensure_ascii=False)))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
