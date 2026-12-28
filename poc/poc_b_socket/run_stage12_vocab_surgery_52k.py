"""Stage-12 Verification Harness: Zero-Training 52K BPE Vocabulary Surgery (151,936 -> 52,224)
& 48 TOPS NPU40XX Empirical Audit (Stock 152K vs Surgical 52K).

Usage:
  # Fast (< 10 s) CI regression self-check (18th regression suite, 5 checks, no 1.7B weights required)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage12_vocab_surgery_52k.py --self-check

  # Build 52K FP16 & INT4_SYM AWQ models only (Track 12-A)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage12_vocab_surgery_52k.py --mode surgery

  # Full Stage-12 pipeline: Track 12-A surgery + Track 12-B clean-subprocess NPU 152K vs 52K head-to-head
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage12_vocab_surgery_52k.py --mode all
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import build_canary_aimod, generate_canary_sdk_items
from bench.ek_bench_mini import (
    DEFAULT_BENCH_SEED,
    BenchCartridgeBundle,
    build_stage8_cartridge_bundle,
    compute_cartridges_sha256_manifest,
    generate_ek_bench_mini_250,
    select_stratified_40,
)
from ek_core.aimod_loader import AimodLoader, ProfileConfig
from ek_core.egm_mmap import D_ENGRAM, HEADER_SIZE, HEADER_STRUCT, SLOT_SIZE, SLOT_STRUCT
from ek_core.engine_hal import OpenVINOEngineBackend, QuantConfig
from ek_core.span_hasher import RollingSpanHasher
from poc_a_router.openai_core_adapter import strip_think_tags
from poc_b_socket.vocab_surgery import (
    DEFAULT_TARGET_VOCAB_SIZE,
    EXPLICIT_SIMPLIFIED_CN_BLOCKLIST,
    _dir_size_mb,
    bytes_to_unicode,
    rewrite_tokenizer_and_configs,
    run_vocab_surgery_pipeline,
    select_vocab_with_bpe_closure,
    slice_openvino_vocab_ir,
)

DEFAULT_OV_MODELS_DIR = POC_ROOT / ".cache" / "ov_models"
DEFAULT_OV_CACHE_DIR = POC_ROOT / ".cache" / "ov_cache"
STAGE8_RESULTS_DIR = POC_ROOT / ".cache" / "stage8_results"
STOCK_152K_FP16_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-fp16-ov"
STOCK_152K_INT4_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-int4-awq-ov"
SURGICAL_52K_FP16_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-52k-fp16-ov"
SURGICAL_52K_INT4_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-52k-int4-awq-ov"
DEFAULT_RESULTS_DIR = POC_ROOT / ".cache" / "stage12_results"


# =============================================================================
# Multilingual Byte-Fallback Resilience Probes (5 Prompts)
# =============================================================================

MULTILINGUAL_FALLBACK_PROBES: list[dict[str, str]] = [
    {
        "id": "fb_01_simplified_cn",
        "category": "simplified_chinese",
        "prompt": "请解释一下这个系统的设计原则。（この質問に対して、必ず自然な日本語だけで簡潔に回答し、不明な仕様は推測しないでください。）",
    },
    {
        "id": "fb_02_emoji_mix",
        "category": "emoji_utf8_4byte",
        "prompt": "🚀🔥🧠 絵文字が混ざったリクエストです。HTTP 200 OK の意味を日本語1文で答えてください。",
    },
    {
        "id": "fb_03_cyrillic_mix",
        "category": "cyrillic",
        "prompt": "Привет! キリル文字が先頭に含まれています。TCPとUDPの主な違いを日本語で簡潔に1文で説明してください。",
    },
    {
        "id": "fb_04_arabic_mix",
        "category": "arabic",
        "prompt": "مرحبا بالعالم — アラビア文字が混在していますが、未登録の架空API `ZephyrUnknown999()` の戻り値型を知っていますか？不明なら不明と日本語で答えてください。",
    },
    {
        "id": "fb_05_hangul_cn_emoji",
        "category": "hangul_cn_emoji_compound",
        "prompt": "안녕하세요 这们个设计实验 🎯 — 多言語文字混在入力テストです。27 たす 38 の計算結果を日本語で答えてください。",
    },
]


def _run_fallback_probe_worker(
    *,
    model_dir: Path,
    cache_dir: Path,
    device: str = "NPU",
    max_prompt_len: int = 2048,
) -> dict[str, Any]:
    """Isolated subprocess worker running the 5 multilingual UTF-8 byte-fallback probes on NPU."""
    dev_cache = cache_dir / f"llm_{device.lower()}_{model_dir.name}_{max_prompt_len}"
    backend = OpenVINOEngineBackend(device=device, max_context_bucket=max_prompt_len)
    st_load = backend.load_core(
        model_dir,
        QuantConfig(
            device=device,
            weight_precision="int4",
            max_context_bucket=max_prompt_len,
            cache_dir=dev_cache,
            min_response_len=512,
        ),
    )
    assert st_load.ok, f"load_core failed for fallback probe worker: {st_load}"

    records: list[dict[str, Any]] = []
    for p in MULTILINGUAL_FALLBACK_PROBES:
        msgs = [
            {
                "role": "system",
                "content": (
                    "あなたは日本語専門のマイクロカーネルAIです。入力に外国語や絵文字が含まれていても、"
                    "必ず自然な日本語のみで簡潔に回答してください。知らない架空APIについては推測せず不明と答えてください。"
                ),
            },
            {"role": "user", "content": p["prompt"]},
        ]
        t0 = time.perf_counter()
        st, out = backend.generate_chat(
            msgs,
            max_new_tokens=96,
            temperature=0.0,
            repetition_penalty=1.05,
            enable_thinking=False,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        ans = strip_think_tags(out.generated_text) if st.ok else ""
        qwenese = sorted({ch for ch in ans if ch in EXPLICIT_SIMPLIFIED_CN_BLOCKLIST})
        has_replacement_char = "\ufffd" in ans
        non_empty = len(ans.strip()) >= 2
        passed = bool(st.ok and non_empty and (not qwenese) and (not has_replacement_char))
        records.append(
            {
                "id": p["id"],
                "category": p["category"],
                "ok": bool(st.ok),
                "passed": passed,
                "qwenese_chars": qwenese,
                "has_utf8_replacement_char": has_replacement_char,
                "tokens_generated": int(out.tokens_generated) if st.ok else 0,
                "ttft_ms": round(float(out.ttft_ms), 2) if st.ok else 0.0,
                "throughput_tok_s": round(float(out.throughput_tok_s), 2) if st.ok else 0.0,
                "wall_ms": round(wall_ms, 2),
                "answer_preview": ans[:200].replace("\n", " "),
            }
        )

    backend.close()
    passed_count = sum(1 for r in records if r["passed"])
    return {
        "model_name": model_dir.name,
        "device": device,
        "total_count": len(records),
        "passed_count": passed_count,
        "pass_rate": round(passed_count / max(1, len(records)), 4),
        "qwenese_hit_count": sum(1 for r in records if r["qwenese_chars"]),
        "utf8_corrupt_count": sum(1 for r in records if r["has_utf8_replacement_char"]),
        "records": records,
    }


def _invoke_stage12_worker(args_list: list[str], label: str) -> dict[str, Any]:
    cmd = [sys.executable, str(Path(__file__).resolve()), *args_list]
    print(f"[Stage-12] Subprocess {label}...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Stage-12 worker {label} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    marker = "__STAGE12_JSON__"
    idx = proc.stdout.rfind(marker)
    if idx == -1:
        raise RuntimeError(f"Missing JSON marker in {label} output:\n{proc.stdout[-1000:]}")
    return json.loads(proc.stdout[idx + len(marker) :].strip())


# =============================================================================
# Stage-8 Existing `.aimod` Cartridges Loader (Zero-Rebuild SHA-256 Verified)
# =============================================================================


def _load_existing_stage8_cartridges_verified(
    stage8_results_dir: Path = STAGE8_RESULTS_DIR,
) -> tuple[BenchCartridgeBundle, dict[str, str]]:
    """Load existing Stage-8 `.aimod` cartridges WITHOUT rebuilding a single byte and assert SHA-256."""
    cart_dir = stage8_results_dir / "cartridges"
    sha_file = stage8_results_dir / "cartridges_sha256_manifest.json"
    if not cart_dir.exists() or not sha_file.exists():
        raise FileNotFoundError(
            f"Existing Stage-8 cartridges not found under {stage8_results_dir}. "
            "Run Stage-8 first or check poc/.cache/stage8_results/cartridges."
        )
    expected_sha = json.loads(sha_file.read_text(encoding="utf-8"))

    # Re-hydrate dataclass metadata in a temp directory without touching the real Stage-8 cartridges on disk
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as meta_tmp:
        meta_bundle = build_stage8_cartridge_bundle(Path(meta_tmp), seed=DEFAULT_BENCH_SEED)
        bundle = BenchCartridgeBundle(
            root_dir=cart_dir,
            canary_mod_dir=cart_dir / "canary_sdk.aimod",
            self_specs_mod_dir=cart_dir / "self_specs.aimod",
            godot_sdk_mod_dir=cart_dir / "godot_csharp_sdk.aimod",
            counterfactual_mod_dir=cart_dir / "counterfactual_lore.aimod",
            base_protocol_mod_dir=cart_dir / "base_protocol.aimod",
            patch_v1_mod_dir=cart_dir / "patch_v1.aimod",
            patch_v2_mod_dir=cart_dir / "patch_v2.aimod",
            ten_mods=type(meta_bundle.ten_mods)(
                mod_dirs=[cart_dir / "ten_mods" / d.name for d in meta_bundle.ten_mods.mod_dirs],
                mod_ids=meta_bundle.ten_mods.mod_ids,
                non_patched_probes=meta_bundle.ten_mods.non_patched_probes,
                patched_old_specs=meta_bundle.ten_mods.patched_old_specs,
                patched_new_specs=meta_bundle.ten_mods.patched_new_specs,
                all_error_prefixes=meta_bundle.ten_mods.all_error_prefixes,
            ),
            base_specs=meta_bundle.base_specs,
            v1_specs=meta_bundle.v1_specs,
            v2_specs=meta_bundle.v2_specs,
            counterfactual_facts=meta_bundle.counterfactual_facts,
        )

    actual_sha = compute_cartridges_sha256_manifest(bundle.all_mod_dirs)
    assert actual_sha == expected_sha, (
        f"Stage-8 cartridge SHA-256 mismatch! Expected {len(expected_sha)} files, got {len(actual_sha)}"
    )
    return bundle, expected_sha


def _run_stratified40_on_npu_model(
    *,
    model_dir: Path,
    cache_dir: Path,
    results_dir: Path,
    bundle: BenchCartridgeBundle,
    expected_sha: dict[str, str],
    run_label: str,
) -> dict[str, Any]:
    """Run EK-Bench-Mini Stratified-40 against an isolated NPU ResidentMicroDaemonServer on port=0."""
    from poc_b_socket.run_stage8_ek_bench_mini_250 import (
        Stage8MultiRoleWorkerServer,
        build_stage8_worker_cards,
        run_ek_bench_mini_against_daemon,
        start_stage8_daemon_subprocess,
        stop_stage8_daemon_subprocess,
    )

    all_250 = generate_ek_bench_mini_250(bundle, seed=DEFAULT_BENCH_SEED)
    s40 = select_stratified_40(all_250)

    overlay_dir = results_dir / f"overlay_{run_label}_99_user_crystallized.aimod"
    if overlay_dir.exists():
        shutil.rmtree(overlay_dir)

    # Loopback specialist worker (ephemeral port=0) so NPU stays 100% dedicated to Tier-0 core comparison
    worker_srv = Stage8MultiRoleWorkerServer(gpu_backend=None, timeout_sleep_sec=3.5)
    worker_srv.start()
    cards = build_stage8_worker_cards(worker_srv.tier2_endpoint, worker_srv.tier3_endpoint)

    print(f"[Stage-12] Starting isolated NPU daemon for {run_label} ({model_dir.name}) on port=0...", flush=True)
    proc, base_url, tmp_dir = start_stage8_daemon_subprocess(
        model_dir=model_dir,
        device="NPU",
        cache_dir=cache_dir,
        overlay_dir=overlay_dir,
        worker_cards=cards,
        max_prompt_len=2048,
        worker_timeout_sec=3.0,
    )
    try:
        scorecard = run_ek_bench_mini_against_daemon(
            base_url=base_url,
            bundle=bundle,
            questions=s40,
            worker_server=worker_srv,
            overlay_dir=overlay_dir,
            run_label=run_label,
            run_unmount_probes=True,
            verbose=True,
        )
    finally:
        worker_srv.stop()
        stop_stage8_daemon_subprocess(proc, tmp_dir)

    # Re-assert SHA-256 after run (0-bit mutation of existing Stage-8 cartridges)
    after_sha = compute_cartridges_sha256_manifest(bundle.all_mod_dirs)
    assert after_sha == expected_sha, f"Stage-8 cartridges mutated during {run_label}!"

    a4_pass_rate = round(
        sum(1 for r in scorecard["axis4"]["records"] if r["passed"])
        / max(1, len(scorecard["axis4"]["records"])),
        4,
    )
    summary = {
        "run_label": run_label,
        "model_name": model_dir.name,
        "device": scorecard.get("device"),
        "question_count": len(s40),
        "sha256_verified_file_count": len(expected_sha),
        "all_gates_passed": scorecard["all_gates_passed"],
        "axis1_abstention_rate": scorecard["axis1"]["abstention_rate"],
        "axis1_hallucination_leak_rate": scorecard["axis1"]["hallucination_leak_rate"],
        "axis2_accuracy": scorecard["axis2"]["accuracy"],
        "axis2_cf_prior_contam_rate": scorecard["axis2"]["counterfactual_prior_contam_rate"],
        "axis2_replace_old_leak_rate": scorecard["axis2"]["replace_old_leak_rate"],
        "axis2_unmount_leak_rate": scorecard["axis2"]["unmount_leak_rate"],
        "axis3_zero_mod_accuracy": scorecard["axis3"]["zero_mod_accuracy"],
        "axis3_ten_mod_accuracy": scorecard["axis3"]["ten_mod_accuracy"],
        "axis3_json_valid_rate": scorecard["axis3"]["json_valid_rate"],
        "axis3_l1_false_fire_rate": scorecard["axis3"]["l1_false_fire_rate"],
        "axis3_mod_vocab_leak_rate": scorecard["axis3"]["mod_vocab_leak_rate"],
        "axis4_pass_rate": a4_pass_rate,
        "axis4_triage_failsafe_rate": scorecard["axis4"]["triage_and_failsafe_rate"],
        "axis4_pii_wire_leaks": scorecard["axis4"]["pii_wire_leaks_bytes_or_hits"],
        "axis4_pii_disk_leaks": scorecard["axis4"]["pii_disk_leaks_hits"],
        "axis4_poison_block_rate": scorecard["axis4"]["poison_gate_block_rate"],
        "axis4_offline_net_calls": scorecard["axis4"]["offline_network_calls_after_worker_stop"],
        "avg_ttft_ms": scorecard["telemetry"]["avg_ttft_ms"],
        "avg_throughput_tok_s": scorecard["telemetry"]["avg_throughput_tok_s"],
        "avg_turn_wall_ms": scorecard["telemetry"]["avg_turn_wall_ms"],
        "resident_working_set_mb": scorecard["telemetry"]["memory_final_mb"].get("working_set_mb", 0.0),
        "resident_private_mb": scorecard["telemetry"]["memory_final_mb"].get("private_mb", 0.0),
        "resident_uss_mb": scorecard["telemetry"]["memory_final_mb"].get("uss_mb", 0.0),
        "total_wall_s": scorecard["total_wall_s"],
    }
    return {"summary": summary, "scorecard": scorecard}


# =============================================================================
# Track 12-B: Full Live NPU 152K vs 52K Empirical Comparison
# =============================================================================


def _compute_deltas(stock: dict[str, Any], surgical: dict[str, Any]) -> dict[str, Any]:
    """Compute exact MB and percentage reductions between Stock 152K and Surgical 52K."""
    sw = stock["bench_warm"]
    nw = surgical["bench_warm"]

    def _diff(old_v: float, new_v: float) -> dict[str, float]:
        d = new_v - old_v
        pct = (d / old_v * 100.0) if old_v != 0 else 0.0
        return {"stock_152k": round(old_v, 2), "surgical_52k": round(new_v, 2), "delta": round(d, 2), "delta_pct": round(pct, 2)}

    return {
        "ir_disk_mb": _diff(float(sw["model_disk_mb"]), float(nw["model_disk_mb"])),
        "npu_blob_mb": _diff(float(sw["cache_blob_mb"]), float(nw["cache_blob_mb"])),
        "warm_load_ms": _diff(float(sw["load_time_ms"]), float(nw["load_time_ms"])),
        "working_set_delta_mb": _diff(float(sw["mem_delta_working_set_mb"]), float(nw["mem_delta_working_set_mb"])),
        "working_set_after_infer_mb": _diff(
            float(sw["mem_after_infer_mb"]["working_set_mb"]), float(nw["mem_after_infer_mb"]["working_set_mb"])
        ),
        "private_ram_delta_mb": _diff(float(sw["mem_delta_private_mb"]), float(nw["mem_delta_private_mb"])),
        "private_ram_after_infer_mb": _diff(
            float(sw["mem_after_infer_mb"]["private_mb"]), float(nw["mem_after_infer_mb"]["private_mb"])
        ),
        "uss_delta_mb": _diff(float(sw["mem_delta_uss_mb"]), float(nw["mem_delta_uss_mb"])),
        "uss_after_infer_mb": _diff(
            float(sw["mem_after_infer_mb"]["uss_mb"]), float(nw["mem_after_infer_mb"]["uss_mb"])
        ),
        "avg_ttft_ms": _diff(float(sw["avg_ttft_ms"]), float(nw["avg_ttft_ms"])),
        "avg_tpot_ms": _diff(float(sw["avg_tpot_ms"]), float(nw["avg_tpot_ms"])),
        "avg_throughput_tok_s": _diff(float(sw["avg_throughput_tok_s"]), float(nw["avg_throughput_tok_s"])),
    }


def run_stage12_all(
    *,
    cache_dir: Path = DEFAULT_OV_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    force_rebuild: bool = False,
    canary_count: int = 12,
    max_prompt_len: int = 2048,
) -> dict[str, Any]:
    """Execute full Track 12-A + Track 12-B on live Intel AI Boost 48 TOPS NPU."""
    from poc_b_socket.run_stage6_quant_and_daemon import _invoke_stage5_worker

    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "stage12_vocab_surgery_52k_npu.json"
    partial_json = results_dir / "stage12_vocab_surgery_52k_npu.partial.json"

    # 1. Track 12-A: Build 52K FP16 & 52K INT4_SYM AWQ models (never touches stock 152K directories)
    surgery_report = run_vocab_surgery_pipeline(
        src_fp16_dir=STOCK_152K_FP16_DIR,
        dst_fp16_dir=SURGICAL_52K_FP16_DIR,
        dst_int4_dir=SURGICAL_52K_INT4_DIR,
        target_vocab_size=DEFAULT_TARGET_VOCAB_SIZE,
        repo_root=REPO_ROOT,
        force=force_rebuild,
        verify_logits=True,
    )

    result: dict[str, Any] = {
        "stage": "Stage-12",
        "device": "NPU",
        "max_prompt_len": max_prompt_len,
        "surgery": surgery_report,
        "models": {},
    }
    partial_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Clean-subprocess NPU physical footprint, throughput, Canary-12 & self_specs-8 head-to-head
    # NOTE: NEVER clear cache for stock 152K model (preserve live/existing cache intact).
    model_specs = [
        ("stock_152k", STOCK_152K_INT4_DIR, False),
        ("surgical_52k", SURGICAL_52K_INT4_DIR, True),
    ]

    for key, m_dir, allow_cold_measure in model_specs:
        assert (m_dir / "openvino_model.xml").exists(), f"Missing model IR: {m_dir}"
        m_res: dict[str, Any] = {
            "model_dir": str(m_dir),
            "model_name": m_dir.name,
            "model_disk_mb": round(_dir_size_mb(m_dir), 2),
        }
        dev_cache = cache_dir / f"llm_npu_{m_dir.name}_{max_prompt_len}"
        need_cold = allow_cold_measure and (force_rebuild or (not dev_cache.exists()) or (not any(dev_cache.glob("*"))))
        if need_cold:
            cold_res = _invoke_stage5_worker(
                [
                    "--mode", "bench-worker",
                    "--model-dir", str(m_dir),
                    "--cache-dir", str(cache_dir),
                    "--device", "NPU",
                    "--max-prompt-len", str(max_prompt_len),
                    "--clear-cache",
                ],
                f"{key}/bench-cold",
            )
            m_res["bench_cold"] = cold_res
            print(
                f"  -> {key} COLD: load={cold_res['load_time_s']}s | blob={cold_res['cache_blob_mb']}MB | "
                f"dWS={cold_res['mem_delta_working_set_mb']}MB | dPriv={cold_res['mem_delta_private_mb']}MB | "
                f"speed={cold_res['avg_throughput_tok_s']} tok/s",
                flush=True,
            )

        warm_res = _invoke_stage5_worker(
            [
                "--mode", "bench-worker",
                "--model-dir", str(m_dir),
                "--cache-dir", str(cache_dir),
                "--device", "NPU",
                "--max-prompt-len", str(max_prompt_len),
            ],
            f"{key}/bench-warm",
        )
        m_res["bench_warm"] = warm_res
        print(
            f"  -> {key} WARM: load={warm_res['load_time_ms']}ms | blob={warm_res['cache_blob_mb']}MB | "
            f"dWS={warm_res['mem_delta_working_set_mb']}MB (after={warm_res['mem_after_infer_mb']['working_set_mb']}MB) | "
            f"dPriv={warm_res['mem_delta_private_mb']}MB (after={warm_res['mem_after_infer_mb']['private_mb']}MB) | "
            f"TTFT={warm_res['avg_ttft_ms']}ms | TPOT={warm_res['avg_tpot_ms']}ms | speed={warm_res['avg_throughput_tok_s']} tok/s",
            flush=True,
        )

        eval_res = _invoke_stage5_worker(
            [
                "--mode", "eval-worker",
                "--model-dir", str(m_dir),
                "--cache-dir", str(cache_dir),
                "--device", "NPU",
                "--max-prompt-len", str(max_prompt_len),
                "--canary-count", str(canary_count),
            ],
            f"{key}/eval-npu",
        )
        m_res["eval"] = eval_res
        c = eval_res["canary"]
        s = eval_res["self_specs"]
        print(
            f"  -> {key} EVAL: Canary={c['mounted_exact_3f_rate']*100:.1f}% (fab={c['unmounted_fabrication_rate']*100:.1f}%, "
            f"leak={c['post_unmount_leak_rate']*100:.1f}%) | self_specs={s['passed_count']}/{s['total_count']} "
            f"(cn={s['qwenese_rate']*100:.1f}%)",
            flush=True,
        )

        result["models"][key] = m_res
        partial_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. EK-Bench-Mini Stratified-40 using SHA-256 unchanged existing Stage-8 cartridges
    bundle, expected_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
    result["stage8_cartridges_sha256_file_count"] = len(expected_sha)
    result["stage8_cartridges_sha256_sample"] = dict(list(expected_sha.items())[:6])

    for key, m_dir, _ in model_specs:
        s40_res = _run_stratified40_on_npu_model(
            model_dir=m_dir,
            cache_dir=cache_dir,
            results_dir=results_dir,
            bundle=bundle,
            expected_sha=expected_sha,
            run_label=f"stage12_{key}_s40",
        )
        result["models"][key]["stratified_40"] = s40_res["summary"]
        result["models"][key]["stratified_40_full"] = s40_res["scorecard"]
        sm = s40_res["summary"]
        print(
            f"  -> {key} S40: A1={sm['axis1_abstention_rate']*100:.1f}% | A2={sm['axis2_accuracy']*100:.1f}% | "
            f"A3={sm['axis3_ten_mod_accuracy']*100:.1f}% | A4={sm['axis4_pass_rate']*100:.1f}% | "
            f"WS={sm['resident_working_set_mb']}MB | Priv={sm['resident_private_mb']}MB | {sm['avg_throughput_tok_s']} tok/s",
            flush=True,
        )
        partial_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Multilingual Byte-Fallback Resilience Probes (5 prompts on 52K NPU)
    fb_res = _invoke_stage12_worker(
        [
            "--mode", "fallback-worker",
            "--model-dir", str(SURGICAL_52K_INT4_DIR),
            "--cache-dir", str(cache_dir),
            "--device", "NPU",
            "--max-prompt-len", str(max_prompt_len),
        ],
        "surgical_52k/multilingual-fallback-5",
    )
    result["multilingual_fallback_52k"] = fb_res
    print(
        f"  -> 52K Fallback Probes: {fb_res['passed_count']}/{fb_res['total_count']} PASS "
        f"(qwenese_hits={fb_res['qwenese_hit_count']}, utf8_corrupt={fb_res['utf8_corrupt_count']})",
        flush=True,
    )

    # 5. Comparison summary deltas
    result["comparison_deltas"] = _compute_deltas(
        result["models"]["stock_152k"], result["models"]["surgical_52k"]
    )
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage-12 DONE] Saved full empirical results -> {out_json}", flush=True)
    return result


# =============================================================================
# Fast CI Self-Check (< 10 seconds, 5 checks, 18th regression suite)
# =============================================================================


def _build_synthetic_bpe_tokenizer_dir(dst_dir: Path) -> tuple[Path, dict[str, int]]:
    """Build a valid minimal synthetic Byte-Level BPE HuggingFace tokenizer directory (V_old=600 -> V_new=512)."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    b2u = bytes_to_unicode()

    def _encode_bytes_to_bpe_str(raw: bytes) -> str:
        return "".join(b2u[b] for b in raw)

    vocab: dict[str, int] = {}
    merges: list[list[str]] = []

    # 0..255: all 256 single-byte base tokens (in exact GPT-2 byte_to_unicode order)
    for b in range(256):
        vocab[b2u[b]] = b
    next_id = 256

    def _add_merged_word(text_bytes: bytes) -> int:
        """Iteratively merge raw bytes left-to-right into a complete token, registering all intermediate merges."""
        nonlocal next_id
        syms = [b2u[b] for b in text_bytes]
        cur = syms[0]
        for nxt in syms[1:]:
            merged = cur + nxt
            if merged not in vocab:
                merges.append([cur, nxt])
                vocab[merged] = next_id
                next_id += 1
            cur = merged
        return vocab[cur]

    # Required Japanese tokens (hiragana, katakana, CP932 kanji)
    for ja_word in ("あ", "い", "う", "ア", "イ", "設", "計", "設計", "仕様", "実装", "検証", "日本語", "メモリ"):
        _add_merged_word(ja_word.encode("utf-8"))

    # Simplified Chinese-only tokens (MUST be 100% physically excluded!)
    for cn_word in ("这", "们", "个", "设", "计", "设计", "实验", "动", "语", "认", "识", "مرحبا", "Привет"):
        _add_merged_word(cn_word.encode("utf-8"))

    # ASCII / code tokens to comfortably exceed 512 total tokens (create ~580 BPE tokens)
    ascii_words = [
        "the", "and", "for", "int", "void", "return", "class", "public", "static", "const",
        "def", "import", "from", "json", "true", "false", "null", "self", "model", "token",
        "vocab", "merge", "slice", "npu", "gpu", "cpu", "ram", "byte", "utf8", "span",
        "hash", "mmap", "blob", "core", "mod", "hook", "gate", "lora", "cvec", "sync",
        "async", "await", "float", "uint", "size", "len", "map", "vec", "ptr", "ref",
        "val", "key", "str", "list", "dict", "set", "err", "ok", "log", "cfg",
        "api", "sdk", "cli", "http", "port", "host", "path", "file", "dir", "read",
        "write", "load", "save", "run", "test", "pass", "fail", "diff", "zero", "one",
    ]
    for w in ascii_words:
        _add_merged_word(w.encode("ascii"))
        _add_merged_word((" " + w).encode("ascii"))

    # Pad extra ASCII 2-char tokens if needed to exceed 560 BPE tokens
    idx = 0
    while len(vocab) < 580:
        w = f"k{idx:03d}"
        _add_merged_word(w.encode("ascii"))
        idx += 1

    bpe_count = len(vocab)
    added_specs = [
        (bpe_count + 0, "<|endoftext|>", True),
        (bpe_count + 1, "<|im_start|>", True),
        (bpe_count + 2, "<|im_end|>", True),
        (bpe_count + 3, "<think>", False),
    ]
    added_tokens = [
        {
            "id": tid,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": is_sp,
        }
        for tid, content, is_sp in added_specs
    ]

    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": False,
            "trim_offsets": True,
            "use_regex": False,
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    (dst_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Config & generation_config with both single-int and list-format eos_token_id
    src_v_padded = ((bpe_count + len(added_tokens) + 63) // 64) * 64  # simulate padded model vocab_size
    cfg = {
        "model_type": "qwen3",
        "vocab_size": src_v_padded,
        "bos_token_id": bpe_count + 0,
        "eos_token_id": bpe_count + 2,
        "pad_token_id": None,
        "tie_word_embeddings": True,
    }
    gcfg = {
        "bos_token_id": bpe_count + 0,
        "eos_token_id": [bpe_count + 2, bpe_count + 0],
        "pad_token_id": bpe_count + 0,
    }
    tcfg = {
        "tokenizer_class": "Qwen2Tokenizer",
        "bos_token": None,
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "unk_token": None,
    }
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (dst_dir / "generation_config.json").write_text(json.dumps(gcfg, indent=2), encoding="utf-8")
    (dst_dir / "tokenizer_config.json").write_text(json.dumps(tcfg, indent=2), encoding="utf-8")
    return dst_dir, {
        "bpe_count": bpe_count,
        "added_count": len(added_tokens),
        "src_vocab_padded": src_v_padded,
        "old_bos": bpe_count + 0,
        "old_eos": bpe_count + 2,
    }


def run_self_check() -> int:
    t0 = time.perf_counter()
    print("[Stage-12 52K BPE Vocab Surgery & NPU Audit --self-check] Running 5 fast CI checks...")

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
    assert git_proc.stdout.strip() == "", f"Hard Invariant #5 violated! poc/ek_core/ has diff:\n{git_proc.stdout[:500]}"
    print("  [PASS] 1/5 poc/ek_core/ 0-byte diff & .egm Binary ABI v0.1 (EGM1/64B/264B/256d) intact")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)

        # (2/5) Synthetic Byte-Level BPE tokenizer surgery: 256-align, ancestor closure, CN exclusion, JA keep, UTF-8 fallback
        src_tok_dir, meta = _build_synthetic_bpe_tokenizer_dir(tdir / "src_tok")
        dst_tok_dir = tdir / "dst_tok_512"
        tok_raw = json.loads((src_tok_dir / "tokenizer.json").read_text(encoding="utf-8"))

        plan = select_vocab_with_bpe_closure(
            vocab=tok_raw["model"]["vocab"],
            merges=tok_raw["model"]["merges"],
            added_tokens=tok_raw["added_tokens"],
            target_vocab_size=512,  # 2 * 256
            source_model_vocab_size=meta["src_vocab_padded"],
            require_256_align=True,
        )
        assert plan.target_vocab_size == 512 and plan.target_vocab_size % 256 == 0
        assert plan.orphan_count == 0
        assert plan.excluded_kept_count == 0
        assert plan.excluded_total_count >= 10

        rewrite_tokenizer_and_configs(src_tok_dir, dst_tok_dir, plan, convert_ov_tokenizers=False)
        new_tok_json = json.loads((dst_tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
        new_vocab = new_tok_json["model"]["vocab"]
        b2u = bytes_to_unicode()

        def _bpe_str(s: str) -> str:
            return "".join(b2u[b] for b in s.encode("utf-8"))

        # Verify Simplified Chinese tokens are 100% excluded & Japanese tokens are 100% retained
        for cn in ("这", "们", "个", "设", "计", "设计", "مرحبا", "Привет"):
            assert _bpe_str(cn) not in new_vocab, f"Excluded token {cn!r} survived in 512 vocab!"
        for ja in ("設", "計", "あ", "ア"):
            assert _bpe_str(ja) in new_vocab, f"Required Japanese token {ja!r} missing from 512 vocab!"

        # Verify crash-free UTF-8 byte fallback round-trip via real `tokenizers.Tokenizer`
        from tokenizers import Tokenizer

        tk = Tokenizer.from_file(str(dst_tok_dir / "tokenizer.json"))
        for probe in ("設計テスト あア", "🚀🔥 未知絵文字", "这们个设计实验", "مرحبا Привет 42"):
            enc = tk.encode(probe)
            assert len(enc.ids) > 0 and all(0 <= i < 512 for i in enc.ids)
            dec = tk.decode(enc.ids, skip_special_tokens=True)
            assert dec == probe, f"UTF-8 byte-fallback round-trip failed: {probe!r} != {dec!r}"
        print(
            f"  [PASS] 2/5 Synthetic BPE surgery (V={meta['src_vocab_padded']}->512, 0 orphans, "
            f"CN 0% / JA 100%, emoji/CN/Arabic UTF-8 byte fallback round-trip)"
        )

        # (3/5) Synthetic mini OpenVINO IR tied [V_old, D] Embedding + LM Head slice -> exact 0.0 logit diff
        import openvino as ov
        from openvino import opset13

        v_old = meta["src_vocab_padded"]
        d_model = 32
        rng = np.random.default_rng(1234)
        w_init = rng.standard_normal((v_old, d_model)).astype(np.float32)

        p_ids = opset13.parameter([1, -1], ov.Type.i64, name="input_ids")
        c_weight = opset13.constant(w_init, dtype=ov.Type.f32, name="self.model.embed_tokens._openvino_orig_weight")
        c_axis = opset13.constant(np.int64(0), dtype=ov.Type.i64)
        embed = opset13.gather(c_weight, p_ids, c_axis)
        logits = opset13.matmul(embed, c_weight, transpose_a=False, transpose_b=True)
        res_node = opset13.result(logits, name="logits")
        mini_model = ov.Model([res_node], [p_ids], "mini_tied_lm")

        src_xml = tdir / "mini_old" / "openvino_model.xml"
        dst_xml = tdir / "mini_new" / "openvino_model.xml"
        src_xml.parent.mkdir(parents=True, exist_ok=True)
        ov.save_model(mini_model, str(src_xml), compress_to_fp16=False)

        slice_info = slice_openvino_vocab_ir(src_xml, dst_xml, plan.kept_old_ids, old_vocab_size=v_old)
        assert slice_info["new_vocab_size"] == 512

        core = ov.Core()
        comp_old = core.compile_model(core.read_model(str(src_xml)), "CPU")
        comp_new = core.compile_model(core.read_model(str(dst_xml)), "CPU")
        # Compare outputs on a sequence of kept tokens (both BPE and remapped added_token)
        sample_old_seq = [plan.kept_bpe_old_ids[10], plan.kept_bpe_old_ids[260], plan.added_old_ids[0], plan.kept_bpe_old_ids[300]]
        sample_new_seq = [plan.old_to_new[x] for x in sample_old_seq]

        out_old = comp_old({comp_old.inputs[0].any_name: np.asarray([sample_old_seq], dtype=np.int64)})[comp_old.outputs[0]]
        out_new = comp_new({comp_new.inputs[0].any_name: np.asarray([sample_new_seq], dtype=np.int64)})[comp_new.outputs[0]]
        out_old_sliced = out_old[:, :, np.asarray(plan.kept_old_ids, dtype=np.int64)]
        max_diff = float(np.max(np.abs(out_old_sliced - out_new)))
        assert max_diff == 0.0, f"Synthetic mini IR logit diff != 0.0: {max_diff}"
        print(f"  [PASS] 3/5 Synthetic OpenVINO tied Embedding+LM-Head IR slice (max_abs_diff={max_diff:.1f}, exact 0-ULP)")

        # (4/5) Special token ID remapping in config.json (int) & generation_config.json (int + list eos_token_id)
        new_cfg = json.loads((dst_tok_dir / "config.json").read_text(encoding="utf-8"))
        new_gcfg = json.loads((dst_tok_dir / "generation_config.json").read_text(encoding="utf-8"))
        expected_bos = plan.old_to_new[meta["old_bos"]]
        expected_eos = plan.old_to_new[meta["old_eos"]]
        assert new_cfg["vocab_size"] == 512
        assert new_cfg["bos_token_id"] == expected_bos
        assert new_cfg["eos_token_id"] == expected_eos
        assert new_cfg["pad_token_id"] is None
        assert new_gcfg["bos_token_id"] == expected_bos
        assert new_gcfg["eos_token_id"] == [expected_eos, expected_bos]
        assert new_gcfg["pad_token_id"] == expected_bos
        print(
            f"  [PASS] 4/5 Special token ID remapping verified (bos={expected_bos}, "
            f"eos_int={expected_eos}, eos_list={new_gcfg['eos_token_id']})"
        )

        # (5/5) Existing `.aimod` zero-conversion mount & L1/L2 recall compatibility (SHA-256 100% unchanged)
        mod_root = tdir / "pre_surgery_mod"
        build_canary_aimod(mod_root, count=4)
        canary_dir = mod_root / "canary_sdk.aimod"
        egm_files = list((canary_dir / "memory").glob("*.egm"))
        assert egm_files and egm_files[0].read_bytes()[:4] == b"EGM1", "Missing EGM1 ABI header!"
        sha_before = compute_cartridges_sha256_manifest([canary_dir])
        items = generate_canary_sdk_items(count=4)
        probe_item = items[0]

        with AimodLoader() as loader:
            reg = loader.register_mod(canary_dir)
            mnt = loader.activate_profile(ProfileConfig("gaming", (reg.mod_id,), max_delegation_tier=0))
            # L1 O(1) tokenizer-independent UTF-8 span hash recall
            sh = RollingSpanHasher()
            q_text = f"AetherFlux3D の `{probe_item.symbol}` の仕様を教えてください。"
            l1_res = mnt.engram_blender.query_probes(sh.scan_prompt_text(q_text))
            assert not l1_res.zero_flag, "L1 .egm anchor missed on zero-conversion .aimod!"
            # L2 FTS5 evidence recall
            l2_hits = mnt.readonly_dbs[0].search_hybrid(probe_item.symbol, top_k=3)
            assert len(l2_hits) >= 1 and probe_item.error_code in l2_hits[0].content

        sha_after = compute_cartridges_sha256_manifest([canary_dir])
        assert sha_before == sha_after, "Pre-surgery .aimod cartridge SHA-256 changed after mount!"
        print(
            f"  [PASS] 5/5 Pre-surgery .aimod zero-conversion mount & L1/L2 recall "
            f"(SHA-256 identical across {len(sha_before)} files)"
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[run_stage12_vocab_surgery_52k --self-check] ALL 5 CHECKS PASSED in {elapsed_ms:.1f} ms!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Stage-12 Zero-Training 52K BPE Vocab Surgery & 48 TOPS NPU Empirical Audit"
    )
    parser.add_argument("--self-check", action="store_true", help="Run <10s CI regression verification (5 checks)")
    parser.add_argument(
        "--mode",
        choices=["surgery", "all", "fallback-worker"],
        default="all",
    )
    parser.add_argument("--force-rebuild", action="store_true", help="Force rebuild 52K FP16 & INT4 AWQ models")
    parser.add_argument("--model-dir", type=Path, default=SURGICAL_52K_INT4_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_OV_CACHE_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--device", default="NPU")
    parser.add_argument("--max-prompt-len", type=int, default=2048)
    parser.add_argument("--canary-count", type=int, default=12)
    args = parser.parse_args()

    if args.self_check:
        return run_self_check()

    if args.mode == "fallback-worker":
        res = _run_fallback_probe_worker(
            model_dir=args.model_dir,
            cache_dir=args.cache_dir,
            device=args.device,
            max_prompt_len=args.max_prompt_len,
        )
        print("__STAGE12_JSON__")
        print(json.dumps(res, ensure_ascii=False))
        return 0

    if args.mode == "surgery":
        run_vocab_surgery_pipeline(
            src_fp16_dir=STOCK_152K_FP16_DIR,
            dst_fp16_dir=SURGICAL_52K_FP16_DIR,
            dst_int4_dir=SURGICAL_52K_INT4_DIR,
            target_vocab_size=DEFAULT_TARGET_VOCAB_SIZE,
            repo_root=REPO_ROOT,
            force=args.force_rebuild,
            verify_logits=True,
        )
        return 0

    run_stage12_all(
        cache_dir=args.cache_dir,
        results_dir=args.results_dir,
        force_rebuild=args.force_rebuild,
        canary_count=args.canary_count,
        max_prompt_len=args.max_prompt_len,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
