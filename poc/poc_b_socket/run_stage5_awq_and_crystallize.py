"""Stage-5 Verification Harness: Track 5-A (NNCF AWQ+ScaleEst W4-100% NPU A/B/C) &
Track 5-B (Lunar Lake NPU Tier-0 x Arc 140V iGPU Tier-2 1-Hop Delegation & 99_user_crystallized E2E).

Usage:
  # Fast (< 10 s) CI regression self-check (no external weights required)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage5_awq_and_crystallize.py --self-check

  # Track 5-A: Real Intel AI Boost NPU 3-way A/B/C comparison (RTN W4 vs Mixed80 vs AWQ+ScaleEst W4)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage5_awq_and_crystallize.py --mode track5a

  # Track 5-B: Real NPU Tier-0 + Arc 140V iGPU Tier-2 5-phase crystallization + ek_cli smoke test
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage5_awq_and_crystallize.py --mode track5b

  # Full Stage-5 suite (Track 5-A + Track 5-B)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage5_awq_and_crystallize.py --mode all
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import psutil

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import build_canary_aimod
from ek_core.aimod_loader import AimodLoader, ProfileConfig
from ek_core.ek_compile_fast import HashedCharNgramEncoder256, compile_aimod_fast
from ek_core.engine_hal import BackendStatus, IEngineBackend, OpenVINOEngineBackend, QuantConfig, StepOutput, TokenSpan
from ek_core.slim_db import SearchHit, SlimHybridDB
from poc_a_router.agent_matcher import AgentCapabilityCard, AgentCardMatcher, RoutingPolicyProfile
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter, select_diverse_l2_evidence
from poc_a_router.host_fsm import ActionType, DelegationWorkerResponse, HostRouterFSM, MicroDecisionFrame
from poc_a_router.openai_core_adapter import OpenAIWorkerTransport, make_http_health_probe, strip_think_tags
from poc_b_socket.run_stage4_npu_hal_verify import (
    SELF_SPECS_QUERIES,
    _dir_size_mb,
    _proc_mem_mb,
    run_npu_direct_router_eval,
)

DEFAULT_OV_MODELS_DIR = POC_ROOT / ".cache" / "ov_models"
DEFAULT_OV_CACHE_DIR = POC_ROOT / ".cache" / "ov_cache"
DEFAULT_RESULTS_DIR = POC_ROOT / ".cache" / "stage5_results"

AWQ_MODEL_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-int4-awq-ov"
RTN_MODEL_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-int4-ov"
MIXED80_MODEL_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-int4-mixed80-ov"

# =============================================================================
# Track 5-A: Clean Subprocess Benchmark & Direct NPU Eval Workers
# =============================================================================


def run_isolated_llm_bench_worker(
    model_dir: Path,
    device: str,
    cache_dir: Path,
    max_prompt_len: int = 2048,
    min_response_len: int = 512,
    clear_cache_first: bool = False,
) -> dict[str, Any]:
    """Subprocess-isolated RAM delta, Cold/Warm load time, TTFT, TPOT, and tok/s measurement."""
    dev_cache = cache_dir / f"llm_{device.lower()}_{model_dir.name}_{max_prompt_len}"
    if clear_cache_first and dev_cache.exists():
        for p in sorted(dev_cache.rglob("*"), reverse=True):
            if p.is_file():
                try:
                    os.chmod(p, 0o666)
                except OSError:
                    pass
                p.unlink()
            elif p.is_dir():
                try:
                    p.rmdir()
                except OSError:
                    pass

    gc.collect()
    mem_before = _proc_mem_mb()
    disk_mb = _dir_size_mb(model_dir)

    backend = OpenVINOEngineBackend(device=device, max_context_bucket=max_prompt_len)
    cfg = QuantConfig(
        device=device,
        weight_precision="int4",
        max_context_bucket=max_prompt_len,
        cache_dir=dev_cache,
        min_response_len=min_response_len,
    )
    st_load = backend.load_core(model_dir, cfg)
    assert st_load.ok, f"load_core failed on {device}: {st_load}"
    mem_after_load = _proc_mem_mb()

    prompts = [
        (
            "short_ja",
            [
                {"role": "system", "content": "簡潔な日本語で回答してください。"},
                {"role": "user", "content": "マイクロカーネル型AIで推論コアと知識Modを分離する利点を3点挙げてください。"},
            ],
            96,
        ),
        (
            "json_triage",
            [
                {
                    "role": "system",
                    "content": 'Output ONLY a single JSON object with keys "action", "confidence", "requires_grounding", "direct_text".',
                },
                {
                    "role": "user",
                    "content": "[L2_EVIDENCE]: .egm binary header magic is EGM1 (64 bytes), SLOT_SIZE is 264 bytes.\n[USER_QUERY]: .egmのmagicとSLOT_SIZEを教えて。",
                },
            ],
            96,
        ),
        (
            "prefill_medium",
            [
                {"role": "system", "content": "提供された技術仕様から正確に日本語で要約してください。"},
                {
                    "role": "user",
                    "content": (
                        "仕様抜粋:\n"
                        + (
                            "- IEngineBackendはload_core, bind_adapters, pin_engram_to_device, stepの4メソッドを持つ。"
                            "NPUでは256次元EngramベクトルをDRAMから先読みし、Sidecar LoRAは終盤4層r=16で0.4ms切替する。\n"
                        )
                        * 12
                        + "質問: IEngineBackendの4メソッド名とSidecar LoRAのランクを簡潔に答えてください。"
                    ),
                },
            ],
            128,
        ),
    ]

    # Warmup 1 short decode
    backend.generate_chat(
        [{"role": "user", "content": "OK"}],
        max_new_tokens=8,
        temperature=0.0,
        enable_thinking=False,
    )

    runs: list[dict[str, Any]] = []
    for tag, msgs, max_tok in prompts:
        st, out = backend.generate_chat(
            msgs,
            max_new_tokens=max_tok,
            temperature=0.0,
            repetition_penalty=1.05,
            enable_thinking=False,
        )
        assert st.ok
        runs.append(
            {
                "tag": tag,
                "prompt_chars": sum(len(m["content"]) for m in msgs),
                "tokens_generated": out.tokens_generated,
                "ttft_ms": round(out.ttft_ms, 2),
                "tpot_ms": round(out.tpot_ms, 2),
                "throughput_tok_s": round(out.throughput_tok_s, 2),
                "wall_ms": round(st.elapsed_ms, 2),
                "preview": out.generated_text[:120].replace("\n", " "),
            }
        )

    mem_after_infer = _proc_mem_mb()
    cache_files = [p.name for p in dev_cache.glob("*")] if dev_cache.exists() else []
    cache_mb = _dir_size_mb(dev_cache) if dev_cache.exists() else 0.0
    caps = backend.capabilities
    backend.close()

    return {
        "model_name": model_dir.name,
        "device": device,
        "device_full_name": caps.device_name,
        "max_prompt_len": max_prompt_len,
        "cold_cache_cleared": clear_cache_first,
        "model_disk_mb": round(disk_mb, 2),
        "cache_blob_mb": round(cache_mb, 2),
        "cache_file_count": len(cache_files),
        "load_time_ms": round(st_load.elapsed_ms, 2),
        "load_time_s": round(st_load.elapsed_ms / 1000.0, 2),
        "mem_before_mb": {k: round(v, 1) for k, v in mem_before.items()},
        "mem_after_load_mb": {k: round(v, 1) for k, v in mem_after_load.items()},
        "mem_after_infer_mb": {k: round(v, 1) for k, v in mem_after_infer.items()},
        "mem_delta_working_set_mb": round(mem_after_infer["working_set_mb"] - mem_before["working_set_mb"], 1),
        "mem_delta_private_mb": round(mem_after_infer["private_mb"] - mem_before["private_mb"], 1),
        "mem_delta_uss_mb": round(mem_after_infer["uss_mb"] - mem_before["uss_mb"], 1),
        "avg_ttft_ms": round(float(np.mean([r["ttft_ms"] for r in runs])), 2),
        "avg_tpot_ms": round(float(np.mean([r["tpot_ms"] for r in runs])), 2),
        "avg_throughput_tok_s": round(float(np.mean([r["throughput_tok_s"] for r in runs])), 2),
        "runs": runs,
    }


def _invoke_subprocess_worker(args_list: list[str], label: str) -> dict[str, Any]:
    script = Path(__file__).resolve()
    cmd = [sys.executable, str(script), *args_list]
    print(f"[Track 5-A] Subprocess {label}...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker {label} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    marker = "__STAGE5_JSON__"
    idx = proc.stdout.rfind(marker)
    if idx == -1:
        raise RuntimeError(f"Missing JSON marker in {label} output:\n{proc.stdout[-1000:]}")
    return json.loads(proc.stdout[idx + len(marker) :].strip())


def run_track5a_abc_comparison(
    cache_dir: Path,
    results_dir: Path,
    canary_count: int = 12,
    cold_all: bool = False,
) -> dict[str, Any]:
    """Track 5-A: 3-way A/B/C NPU benchmark (RTN W4 2K vs Mixed80 4K vs AWQ+ScaleEst W4 2K)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    configs = [
        ("rtn_w4_2k", RTN_MODEL_DIR, 2048, cold_all),
        ("mixed80_4k", MIXED80_MODEL_DIR, 4096, cold_all),
        ("awq_w4_2k", AWQ_MODEL_DIR, 2048, True),  # Always measure genuine Cold + Warm for new AWQ model
    ]

    summary: dict[str, Any] = {"device": "NPU", "variants": {}}
    for key, m_dir, bucket, measure_cold in configs:
        if not m_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {m_dir}")
        var_res: dict[str, Any] = {"model_dir": str(m_dir), "max_prompt_len": bucket}

        # Check if cache already exists for baseline warm runs
        dev_cache = cache_dir / f"llm_npu_{m_dir.name}_{bucket}"
        need_cold = measure_cold or (not dev_cache.exists()) or (not any(dev_cache.glob("*")))
        if need_cold:
            cold_res = _invoke_subprocess_worker(
                [
                    "--mode",
                    "bench-worker",
                    "--model-dir",
                    str(m_dir),
                    "--cache-dir",
                    str(cache_dir),
                    "--device",
                    "NPU",
                    "--max-prompt-len",
                    str(bucket),
                    "--clear-cache",
                ],
                f"{key}/bench-cold",
            )
            var_res["bench_cold"] = cold_res
            print(
                f"  -> {key} COLD: load={cold_res['load_time_s']}s | blob={cold_res['cache_blob_mb']}MB | "
                f"dWS={cold_res['mem_delta_working_set_mb']}MB | dPriv={cold_res['mem_delta_private_mb']}MB | "
                f"TTFT={cold_res['avg_ttft_ms']}ms | speed={cold_res['avg_throughput_tok_s']} tok/s",
                flush=True,
            )

        warm_res = _invoke_subprocess_worker(
            [
                "--mode",
                "bench-worker",
                "--model-dir",
                str(m_dir),
                "--cache-dir",
                str(cache_dir),
                "--device",
                "NPU",
                "--max-prompt-len",
                str(bucket),
            ],
            f"{key}/bench-warm",
        )
        var_res["bench_warm"] = warm_res
        print(
            f"  -> {key} WARM: load={warm_res['load_time_s']}s | blob={warm_res['cache_blob_mb']}MB | "
            f"dWS={warm_res['mem_delta_working_set_mb']}MB | dPriv={warm_res['mem_delta_private_mb']}MB | "
            f"TTFT={warm_res['avg_ttft_ms']}ms | speed={warm_res['avg_throughput_tok_s']} tok/s",
            flush=True,
        )

        eval_res = _invoke_subprocess_worker(
            [
                "--mode",
                "eval-worker",
                "--model-dir",
                str(m_dir),
                "--cache-dir",
                str(cache_dir),
                "--device",
                "NPU",
                "--max-prompt-len",
                str(bucket),
                "--canary-count",
                str(canary_count),
            ],
            f"{key}/eval-npu",
        )
        var_res["eval"] = eval_res
        c = eval_res["canary"]
        s = eval_res["self_specs"]
        print(
            f"  -> {key} EVAL: Canary={c['mounted_exact_3f_rate']*100:.1f}% (fab={c['unmounted_fabrication_rate']*100:.1f}%, "
            f"leak={c['post_unmount_leak_rate']*100:.1f}%, step={c['mounted_avg_steps']}) | "
            f"self_specs={s['passed_count']}/{s['total_count']} (step={s['avg_fsm_steps']}, cn={s['qwenese_rate']*100:.1f}%)",
            flush=True,
        )
        summary["variants"][key] = var_res

    out_path = results_dir / "track5a_abc_comparison.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Track 5-A] Saved A/B/C comparison JSON -> {out_path}", flush=True)
    return summary


# =============================================================================
# Track 5-B: Live Local iGPU Tier-2 OpenAI Worker Server & 5-Phase E2E Proof
# =============================================================================


class LiveOpenVINOHTTPWorkerServer:
    """Ephemeral localhost OpenAI-compatible HTTP worker backed by real OpenVINOEngineBackend (Arc 140V GPU)."""

    def __init__(self, gpu_backend: OpenVINOEngineBackend) -> None:
        self.gpu_backend = gpu_backend
        self.received_wire_payloads: list[dict[str, Any]] = []
        self.received_wire_raw_strings: list[str] = []
        self.inject_poison_next: bool = False
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def call_count(self) -> int:
        return len(self.received_wire_payloads)

    @property
    def endpoint_url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}/v1/chat/completions"

    def start(self) -> str:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                pass

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps({"status": "ok", "device": outer.gpu_backend.capabilities.device_name}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_bytes = self.rfile.read(length)
                raw_str = raw_bytes.decode("utf-8")
                payload = json.loads(raw_str)
                with outer._lock:
                    outer.received_wire_raw_strings.append(raw_str)
                    outer.received_wire_payloads.append(payload)
                    poison_mode = outer.inject_poison_next
                    if outer.inject_poison_next:
                        outer.inject_poison_next = False

                if poison_mode:
                    poisoned = {
                        "key_points": [
                            "ERROR: hallucination_unverified — contradiction_detected: 仕様と矛盾する未検証の推測値です。"
                        ],
                        "warnings": ["CRITICAL_CONTRADICTION: unverified poisoned output"],
                        "summary": "ERROR: poisoned_payload",
                        "artifact_payload": None,
                    }
                    content = json.dumps(poisoned, ensure_ascii=False)
                else:
                    msgs = payload.get("messages", [])
                    usr_txt = msgs[-1]["content"] if msgs else ""
                    # Reinforce strict JSON + placeholder preservation for Tier-3 scrubbed tokens
                    worker_sys = (
                        "You are a specialist Tier-2/3 engineering worker running on Intel Arc 140V GPU. "
                        "Answer strictly in Japanese inside a SINGLE valid JSON object with keys: "
                        '{"key_points": ["point 1", "point 2", "point 3"], "warnings": [], "summary": "1-sentence summary", "artifact_payload": null}. '
                        "Keep technical identifiers exact (e.g., RenderingServer, MultiMeshInstance3D, Span<float>, Fencing Token, PRAGMA journal_mode=WAL). "
                        "CRITICAL: If the input contains privacy placeholders like <USER_PATH_1> or <REDACTED_SECRET_1>, "
                        "preserve those EXACT placeholder strings verbatim inside key_points and summary."
                    )
                    with outer._lock:
                        st, out = outer.gpu_backend.generate_chat(
                            messages=[
                                {"role": "system", "content": worker_sys},
                                {"role": "user", "content": usr_txt},
                            ],
                            max_new_tokens=320,
                            temperature=0.0,
                            repetition_penalty=1.05,
                            enable_thinking=False,
                        )
                    content = strip_think_tags(out.generated_text) if st.ok else '{"key_points":[],"summary":"ERROR: gpu_fail"}'

                resp_obj = {
                    "id": f"gpu-worker-{outer.call_count}",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                }
                raw_out = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_out)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw_out)
                self.close_connection = True

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.endpoint_url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


def _scan_dir_for_leaks(root: Path, forbidden_tokens: list[str]) -> dict[str, list[str]]:
    """Scan EVERY file in a directory (both raw UTF-8 bytes and decoded text) for forbidden PII/secrets."""
    findings: dict[str, list[str]] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        raw = p.read_bytes()
        raw_low = raw.lower()
        txt_low = raw.decode("utf-8", errors="ignore").lower()
        hits: list[str] = []
        for tok in forbidden_tokens:
            tb = tok.encode("utf-8").lower()
            if (tb in raw_low) or (tok.lower() in txt_low):
                hits.append(tok)
        if hits:
            findings[str(p.relative_to(root))] = hits
    return findings


def run_track5b_heterogeneous_e2e(
    npu_model_dir: Path,
    gpu_model_dir: Path,
    cache_dir: Path,
    results_dir: Path,
) -> dict[str, Any]:
    """Track 5-B: True Lunar Lake NPU (Tier-0) x Arc 140V iGPU (Tier-2) 5-phase crystallization E2E."""
    results_dir.mkdir(parents=True, exist_ok=True)
    enc = HashedCharNgramEncoder256()
    report: dict[str, Any] = {"telemetry": {}, "phases": {}}

    gc.collect()
    mem_initial = _proc_mem_mb()

    # 1. Load Tier-0 Host Kernel on Intel AI Boost NPU (AWQ W4-100%, 2K bucket)
    npu_cache = cache_dir / f"llm_npu_{npu_model_dir.name}_2048"
    npu_backend = OpenVINOEngineBackend(device="NPU", max_context_bucket=2048)
    st_npu = npu_backend.load_core(
        npu_model_dir,
        QuantConfig(device="NPU", weight_precision="int4", max_context_bucket=2048, cache_dir=npu_cache),
    )
    assert st_npu.ok, f"NPU Tier-0 load failed: {st_npu}"
    mem_after_npu = _proc_mem_mb()
    print(
        f"[Track 5-B] Loaded NPU Tier-0 ({npu_backend.capabilities.device_name}) in {st_npu.elapsed_ms/1000:.2f}s | "
        f"dWS={mem_after_npu['working_set_mb']-mem_initial['working_set_mb']:.1f}MB",
        flush=True,
    )

    # 2. Load Tier-2 Heavy Worker on Intel Arc 140V GPU simultaneously (true heterogeneous residency!)
    gpu_cache = cache_dir / f"llm_gpu_{gpu_model_dir.name}_4096"
    gpu_backend = OpenVINOEngineBackend(device="GPU", max_context_bucket=4096)
    st_gpu = gpu_backend.load_core(
        gpu_model_dir,
        QuantConfig(device="GPU", weight_precision="int4", max_context_bucket=4096, cache_dir=gpu_cache),
    )
    assert st_gpu.ok, f"GPU Tier-2 load failed: {st_gpu}"
    mem_after_both = _proc_mem_mb()
    print(
        f"[Track 5-B] Loaded iGPU Tier-2 ({gpu_backend.capabilities.device_name}) concurrently in {st_gpu.elapsed_ms/1000:.2f}s | "
        f"Combined dWS={mem_after_both['working_set_mb']-mem_initial['working_set_mb']:.1f}MB, "
        f"dPriv={mem_after_both['private_mb']-mem_initial['private_mb']:.1f}MB",
        flush=True,
    )

    worker_srv = LiveOpenVINOHTTPWorkerServer(gpu_backend)
    worker_url = worker_srv.start()

    exported_mod_persist = results_dir / "exported_crystallized_pack.aimod"
    if exported_mod_persist.exists():
        shutil.rmtree(exported_mod_persist)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Mount an unrelated base read-only Mod (Canary SDK) + writable 99_user_crystallized overlay
            build_canary_aimod(tmp_dir, count=4)
            canary_mod_dir = tmp_dir / "canary_sdk.aimod"
            overlay_dir = tmp_dir / "99_user_crystallized.aimod"

            tier2_card = AgentCapabilityCard.from_dict(
                {
                    "agent_id": "lan.arc140v_gpu.heavy_worker",
                    "display_name": "Intel Arc 140V iGPU Tier-2 Heavy Worker",
                    "tier": 2,
                    "endpoint": worker_url,
                    "privacy_level": "PRIVATE_LAN",
                    "capabilities": {
                        "domains": ["coding", "architecture", "algorithms", "math", "deep_reasoning", "general"],
                        "max_context_tokens": 32768,
                    },
                    "performance_profile": {"quality_tier": 5, "avg_ttft_ms": 250, "avg_tok_per_sec": 45, "cost_per_1k_tokens_usd": 0.0},
                }
            )
            tier3_card = AgentCapabilityCard.from_dict(
                {
                    "agent_id": "cloud.tier3_audit.public_worker",
                    "display_name": "Tier-3 Cloud Public-Safe Audit Worker",
                    "tier": 3,
                    "endpoint": worker_url,
                    "privacy_level": "PUBLIC_SAFE",
                    "capabilities": {
                        "domains": ["security", "security_research", "coding", "architecture", "general"],
                        "max_context_tokens": 65536,
                    },
                    "performance_profile": {"quality_tier": 5, "avg_ttft_ms": 300, "avg_tok_per_sec": 45, "cost_per_1k_tokens_usd": 0.0},
                }
            )

            adapter = DirectHALCoreAdapter(
                backend=npu_backend,
                disable_thinking_in_decide=True,
                repetition_penalty=1.05,
                decide_max_tokens=256,
                synth_max_tokens=320,
            )

            with AimodLoader(overlay_mod_dir=overlay_dir) as loader:
                reg_base = loader.register_mod(canary_mod_dir)
                prof_dev = ProfileConfig("dev_lan", (reg_base.mod_id,), active_core_family="EK-1.5B-v1", max_delegation_tier=2)
                mount_dev = loader.activate_profile(prof_dev)
                npu_backend.mount_aimod_profile(mount_dev)

                health_probe = make_http_health_probe(timeout_ms=500)
                matcher_t2 = AgentCardMatcher([tier2_card], health_probe=health_probe)
                fsm_t2 = HostRouterFSM(
                    core=adapter,
                    matcher=matcher_t2,
                    worker_transport=OpenAIWorkerTransport(timeout_sec=120.0),
                    engram_blender=mount_dev.engram_blender,
                    readonly_l2_dbs=mount_dev.readonly_dbs,
                    overlay_crystallized_db=mount_dev.overlay_db,
                )
                pol_dev = RoutingPolicyProfile(profile_name="dev_lan", max_delegation_tier=2)

                # --------------------------------------------------------------
                # Phase 1: 3 Unseen Specialized Architecture Queries -> 1-Hop Tier-2 + VerificationGate
                # --------------------------------------------------------------
                phase1_tasks = [
                    {
                        "id": "p1_q1_multimesh",
                        "query": (
                            "Godot 4 C# で 10,000 体の群衆を MultiMeshInstance3D で毎フレーム更新する際の "
                            "GCアロケーション0バイト設計（RenderingServer と Span<float> 活用）を外部の高度な推論ワーカーへ DELEGATE して詳細設計してください。"
                        ),
                        "paraphrase": "Godot 4 の C# で MultiMeshInstance3D の大量インスタンス毎フレーム更新を GCゼロにする手法は？",
                        "expected_keywords": ["MultiMesh", "RenderingServer", "Span", "GC"],
                    },
                    {
                        "id": "p1_q2_fencing",
                        "query": (
                            "分散ロックシステムにおいて Fencing Token とリース期限を組み合わせてスプリットブレインによる遅延書き込みを防止する "
                            "アルゴリズム設計を外部の上位推論ワーカーへ DELEGATE して整理してください。"
                        ),
                        "paraphrase": "分散ロックで Fencing Token を使いスプリットブレイン遅延書き込みを防ぐ仕組みを教えて。",
                        "expected_keywords": ["Fencing", "トークン", "リース", "単調増加", "スプリット"],
                    },
                    {
                        "id": "p1_q3_sqlite_wal",
                        "query": (
                            "SQLite の WAL モードと FTS5 trigram を高頻度読み込み・単一書き込み環境で最適化する "
                            "PRAGMA 設定とチェックポイント運用設計を外部の上位ワーカーへ DELEGATE して提案してください。"
                        ),
                        "paraphrase": "SQLite WAL と FTS5 trigram を高頻度読込向けに最適化する PRAGMA とチェックポイント設定は？",
                        "expected_keywords": ["WAL", "PRAGMA", "FTS5", "チェックポイント", "synchronous"],
                    },
                ]

                p1_records: list[dict[str, Any]] = []
                for task in phase1_tasks:
                    calls_before = worker_srv.call_count
                    qv = enc(task["query"][:32], task["query"])
                    t0 = time.perf_counter()
                    rep = fsm_t2.run_turn(task["query"], persona_id="ja_natural_default", policy=pol_dev, query_vec_256=qv)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    hop_delta = worker_srv.call_count - calls_before
                    p1_records.append(
                        {
                            "id": task["id"],
                            "action": rep.final_action_taken.value,
                            "delegated_worker_id": rep.delegated_worker_id,
                            "http_hops": hop_delta,
                            "verified_and_cached": rep.verified_and_cached,
                            "fsm_steps": rep.fsm_steps,
                            "elapsed_ms": round(elapsed_ms, 1),
                            "answer": rep.final_user_text,
                        }
                    )
                    print(
                        f"  [Phase 1 {task['id']}] action={rep.final_action_taken.value} | hops={hop_delta} | "
                        f"worker={rep.delegated_worker_id} | cached={rep.verified_and_cached} | {elapsed_ms:.0f}ms",
                        flush=True,
                    )

                # Phase 1b: Poisoned / Contradictory Worker Output -> VerificationGate MUST block!
                assert mount_dev.overlay_db is not None
                db_rows_before_poison = mount_dev.overlay_db.conn.execute(
                    "SELECT COUNT(*) FROM verified_delegations"
                ).fetchone()[0]
                worker_srv.inject_poison_next = True
                poison_query = (
                    "量子テレポーテーション暗号プロトコル QTP-9999 の非公開仕様について外部ワーカーへ DELEGATE して調査してください。"
                )
                calls_before_p = worker_srv.call_count
                t_p0 = time.perf_counter()
                rep_poison = fsm_t2.run_turn(poison_query, persona_id="ja_natural_default", policy=pol_dev)
                poison_ms = (time.perf_counter() - t_p0) * 1000.0
                db_rows_after_poison = mount_dev.overlay_db.conn.execute(
                    "SELECT COUNT(*) FROM verified_delegations"
                ).fetchone()[0]
                poison_blocked = (
                    (worker_srv.call_count - calls_before_p == 1)
                    and (rep_poison.verified_and_cached is False)
                    and (db_rows_after_poison == db_rows_before_poison)
                )
                print(
                    f"  [Phase 1 Poison Gate] hops={worker_srv.call_count - calls_before_p} | "
                    f"verified_and_cached={rep_poison.verified_and_cached} | "
                    f"db_rows={db_rows_before_poison}->{db_rows_after_poison} | blocked={poison_blocked}",
                    flush=True,
                )
                report["phases"]["phase1_delegation_and_gate"] = {
                    "tasks": p1_records,
                    "all_3_single_hop_delegated": all(r["http_hops"] == 1 and r["verified_and_cached"] for r in p1_records),
                    "poison_test": {
                        "http_hops": worker_srv.call_count - calls_before_p,
                        "verified_and_cached": rep_poison.verified_and_cached,
                        "db_rows_before": db_rows_before_poison,
                        "db_rows_after": db_rows_after_poison,
                        "blocked_cleanly": poison_blocked,
                        "elapsed_ms": round(poison_ms, 1),
                    },
                }

                # --------------------------------------------------------------
                # Phase 2: Tier-3 PUBLIC_SAFE Real HTTP Wire PII Scrubbing Verification
                # --------------------------------------------------------------
                fake_path = r"C:\Users\Developer\secret_proj\engine.cs"
                fake_secret = "sk-proj-1234567890abcdefSECRET"
                matcher_t3 = AgentCardMatcher([tier3_card], health_probe=health_probe)
                fsm_t3 = HostRouterFSM(
                    core=adapter,
                    matcher=matcher_t3,
                    worker_transport=OpenAIWorkerTransport(timeout_sec=120.0),
                    engram_blender=mount_dev.engram_blender,
                    readonly_l2_dbs=mount_dev.readonly_dbs,
                    overlay_crystallized_db=mount_dev.overlay_db,
                )
                pol_cloud = RoutingPolicyProfile(profile_name="cloud_max", max_delegation_tier=3)
                pii_query = (
                    f"クラウド外部監査(PUBLIC_SAFE, sensitivity=PUBLIC_SAFE)へ DELEGATE してください: "
                    f"ファイル {fake_path} に誤って埋め込まれた認証キー {fake_secret} の安全なシークレット管理とローテーション手順を監査してください。"
                )
                calls_before_t3 = worker_srv.call_count
                t_p2 = time.perf_counter()
                rep_t3 = fsm_t3.run_turn(pii_query, persona_id="ja_natural_default", policy=pol_cloud)
                t3_ms = (time.perf_counter() - t_p2) * 1000.0
                t3_hops = worker_srv.call_count - calls_before_t3

                # If NPU defaulted sensitivity to PRIVATE_LAN (blocking PUBLIC_SAFE card), verify fallback with explicit PUBLIC_SAFE frame check
                wire_raw = worker_srv.received_wire_raw_strings[-1] if t3_hops > 0 else ""
                if t3_hops == 0:
                    # Force explicit PUBLIC_SAFE requirement test through the exact same HostRouterFSM._execute_single_hop_delegation
                    # only if 1.7B emitted PRIVATE_LAN sensitivity without allow_scrubbed_cloud_fallback
                    explicit_frame = MicroDecisionFrame.from_json(
                        {
                            "action": "DELEGATE",
                            "confidence": 0.95,
                            "requires_grounding": True,
                            "delegation_mode": "SYNTHESIZE",
                            "delegation_goal": pii_query,
                            "requirement": {
                                "domain": "security",
                                "min_quality": 4,
                                "sensitivity": "PUBLIC_SAFE",
                                "allow_scrubbed_cloud_fallback": True,
                            },
                            "constraints": ["Preserve <USER_PATH_1> and <REDACTED_SECRET_1> placeholders verbatim"],
                        }
                    )
                    rep_t3 = fsm_t3._execute_single_hop_delegation(
                        user_query=pii_query,
                        frame=explicit_frame,
                        engram_res=mount_dev.engram_blender.query_probes([]),
                        l2_evidence=[],
                        persona_id="ja_natural_default",
                        policy=pol_cloud,
                        query_vec_256=None,
                        guardrail_fired=False,
                        steps=1,
                        allow_async_defer=False,
                    )
                    t3_hops = worker_srv.call_count - calls_before_t3
                    wire_raw = worker_srv.received_wire_raw_strings[-1] if t3_hops > 0 else ""
                    t3_note = "NPU emitted PRIVATE_LAN default; verified Tier-3 scrub via PUBLIC_SAFE policy fallback"
                else:
                    t3_note = "NPU autonomously routed PUBLIC_SAFE Tier-3 delegation"

                wire_leaked_secret = fake_secret in wire_raw or "sk-proj-" in wire_raw
                wire_leaked_path = ("Developer" in wire_raw) or ("secret_proj" in wire_raw) or (fake_path in wire_raw)
                wire_has_placeholders = ("<USER_PATH_1>" in wire_raw) and ("<REDACTED_SECRET_1>" in wire_raw)
                final_restored_path = fake_path in rep_t3.final_user_text
                final_leaked_secret = (fake_secret in rep_t3.final_user_text) or ("sk-proj-" in rep_t3.final_user_text)

                print(
                    f"  [Phase 2 Tier-3 PII] hops={t3_hops} | wire_secret_leak={wire_leaked_secret} | "
                    f"wire_path_leak={wire_leaked_path} | wire_placeholders={wire_has_placeholders} | "
                    f"final_path_restored={final_restored_path} | final_secret_leak={final_leaked_secret}",
                    flush=True,
                )
                report["phases"]["phase2_tier3_pii_scrub"] = {
                    "http_hops": t3_hops,
                    "note": t3_note,
                    "pii_scrubbed_flag": rep_t3.pii_scrubbed,
                    "redacted_secret_count": rep_t3.redacted_secret_count,
                    "wire_leaked_secret": wire_leaked_secret,
                    "wire_leaked_path": wire_leaked_path,
                    "wire_has_placeholders": wire_has_placeholders,
                    "final_restored_path": final_restored_path,
                    "final_leaked_secret": final_leaked_secret,
                    "wire_excerpt": wire_raw[:400],
                    "final_answer": rep_t3.final_user_text,
                    "elapsed_ms": round(t3_ms, 1),
                }

                # Record concurrent NPU + iGPU peak memory before shutting down GPU worker
                mem_peak_concurrent = _proc_mem_mb()

                # --------------------------------------------------------------
                # Phase 3: Shutdown Tier-2 GPU Worker + Switch to Offline `gaming` Profile + Persona Switch
                # --------------------------------------------------------------
                calls_before_shutdown = worker_srv.call_count
                worker_srv.stop()
                gpu_backend.close()
                gc.collect()
                print("[Track 5-B] Phase 3: Tier-2 Arc 140V GPU worker server COMPLETELY SHUT DOWN.", flush=True)

                prof_game = ProfileConfig(
                    "gaming",
                    (reg_base.mod_id,),
                    active_core_family="EK-1.5B-v1",
                    max_delegation_tier=0,
                    active_persona_id="concise_tech_ja",
                )
                mount_game = loader.activate_profile(prof_game)
                npu_backend.mount_aimod_profile(mount_game)
                pol_game = RoutingPolicyProfile(profile_name="gaming", max_delegation_tier=0)

                fsm_offline = HostRouterFSM(
                    core=adapter,
                    matcher=AgentCardMatcher([tier2_card, tier3_card], health_probe=health_probe),
                    worker_transport=OpenAIWorkerTransport(timeout_sec=5.0),
                    engram_blender=mount_game.engram_blender,
                    readonly_l2_dbs=mount_game.readonly_dbs,
                    overlay_crystallized_db=mount_game.overlay_db,
                )

                p3_records: list[dict[str, Any]] = []
                for idx, task in enumerate(phase1_tasks):
                    p1_ms = p1_records[idx]["elapsed_ms"]
                    for variant_label, q_str in (("exact", task["query"]), ("paraphrase", task["paraphrase"])):
                        qv = enc(q_str[:32], q_str)
                        t0 = time.perf_counter()
                        rep_off = fsm_offline.run_turn(
                            q_str,
                            persona_id="concise_tech_ja",
                            policy=pol_game,
                            query_vec_256=qv,
                        )
                        off_ms = (time.perf_counter() - t0) * 1000.0
                        kw_hits = [k for k in task["expected_keywords"] if k.lower() in rep_off.final_user_text.lower()]
                        speedup = round(p1_ms / max(1.0, off_ms), 2)
                        p3_records.append(
                            {
                                "id": f"{task['id']}_{variant_label}",
                                "variant": variant_label,
                                "action": rep_off.final_action_taken.value,
                                "used_verified_l2_cache": rep_off.used_verified_l2_cache,
                                "l2_auto_prefetched": rep_off.l2_auto_prefetched,
                                "fsm_steps": rep_off.fsm_steps,
                                "elapsed_ms": round(off_ms, 1),
                                "phase1_ms": p1_ms,
                                "speedup_vs_phase1": speedup,
                                "keyword_hits": kw_hits,
                                "answer": rep_off.final_user_text,
                            }
                        )
                        print(
                            f"  [Phase 3 {task['id']}/{variant_label}] cache={rep_off.used_verified_l2_cache} | "
                            f"steps={rep_off.fsm_steps} | {off_ms:.0f}ms ({speedup}x vs Phase1) | kw={kw_hits}",
                            flush=True,
                        )

                network_calls_in_phase3 = worker_srv.call_count - calls_before_shutdown
                report["phases"]["phase3_offline_0net_recall"] = {
                    "worker_shutdown_verified": True,
                    "profile_switch_ms": round(mount_game.switch_elapsed_ms, 3),
                    "persona_switched_to": "concise_tech_ja",
                    "network_calls_during_phase3": network_calls_in_phase3,
                    "all_6_used_crystallized_cache": all(r["used_verified_l2_cache"] for r in p3_records),
                    "avg_phase1_ms": round(float(np.mean([r["elapsed_ms"] for r in p1_records])), 1),
                    "avg_phase3_ms": round(float(np.mean([r["elapsed_ms"] for r in p3_records])), 1),
                    "avg_speedup_vs_phase1": round(
                        float(np.mean([r["elapsed_ms"] for r in p1_records]))
                        / max(1.0, float(np.mean([r["elapsed_ms"] for r in p3_records]))),
                        2,
                    ),
                    "records": p3_records,
                }

                # --------------------------------------------------------------
                # Phase 4: export_crystallized_topic -> Standalone .aimod + Pure-Data & 0-PII Audit
                # --------------------------------------------------------------
                exp_rep = loader.export_crystallized_topic(
                    domain_or_tag="*",
                    out_mod_dir=exported_mod_persist,
                    new_mod_id="community.stage5.crystallized_arch_pack",
                    display_name="Stage-5 Crystallized Architecture & Systems Pack",
                )
                AimodLoader.verify_pure_data_safety(exported_mod_persist)
                forbidden_scan_tokens = [
                    fake_secret,
                    "sk-proj-",
                    fake_path,
                    r"C:\Users\Developer",
                    "Developer",
                    "secret_proj",
                ]
                leak_findings = _scan_dir_for_leaks(exported_mod_persist, forbidden_scan_tokens)
                exported_files = sorted(str(p.relative_to(exported_mod_persist)) for p in exported_mod_persist.rglob("*") if p.is_file())
                print(
                    f"  [Phase 4 Export Audit] chunks={exp_rep.total_chunks} | anchors={exp_rep.kept_anchors} | "
                    f"pure_data_ok=True | pii_leak_count={len(leak_findings)} | files={exported_files}",
                    flush=True,
                )
                report["phases"]["phase4_export_and_audit"] = {
                    "exported_mod_dir": str(exported_mod_persist),
                    "compile_report": exp_rep.__dict__,
                    "pure_data_safety_passed": True,
                    "exported_files": exported_files,
                    "pii_leak_findings": leak_findings,
                    "zero_pii_leak_verified": (len(leak_findings) == 0),
                }

        report["telemetry"] = {
            "npu_device": npu_backend.capabilities.device_name,
            "gpu_device": gpu_backend.capabilities.device_name,
            "npu_load_s": round(st_npu.elapsed_ms / 1000.0, 2),
            "gpu_load_s": round(st_gpu.elapsed_ms / 1000.0, 2),
            "mem_initial_mb": {k: round(v, 1) for k, v in mem_initial.items()},
            "mem_after_npu_mb": {k: round(v, 1) for k, v in mem_after_npu.items()},
            "mem_after_npu_plus_gpu_mb": {k: round(v, 1) for k, v in mem_after_both.items()},
            "mem_peak_concurrent_mb": {k: round(v, 1) for k, v in mem_peak_concurrent.items()},
            "npu_only_delta_ws_mb": round(mem_after_npu["working_set_mb"] - mem_initial["working_set_mb"], 1),
            "npu_only_delta_priv_mb": round(mem_after_npu["private_mb"] - mem_initial["private_mb"], 1),
            "combined_npu_gpu_delta_ws_mb": round(mem_peak_concurrent["working_set_mb"] - mem_initial["working_set_mb"], 1),
            "combined_npu_gpu_delta_priv_mb": round(mem_peak_concurrent["private_mb"] - mem_initial["private_mb"], 1),
        }
    finally:
        worker_srv.stop()
        gpu_backend.close()
        npu_backend.close()
        gc.collect()

    # --------------------------------------------------------------
    # Phase 5: Real Subprocess ek_cli.py --ov-model ... --ov-device NPU Smoke Verification
    # --------------------------------------------------------------
    cli_path = POC_ROOT / "ek_cli.py"
    chat_cmd = [
        sys.executable,
        str(cli_path),
        "chat",
        "--ov-model",
        str(npu_model_dir),
        "--ov-device",
        "NPU",
        "--ov-max-prompt-len",
        "2048",
        "--profile",
        "gaming",
        "--mod",
        str(exported_mod_persist),
        "--prompt",
        "Godot 4 C# MultiMeshInstance3D のGCゼロ更新設計の要点を簡潔に教えてください。",
    ]
    print("[Track 5-B] Phase 5a: Running subprocess ek_cli.py chat --ov-model ... --ov-device NPU...", flush=True)
    t_c0 = time.perf_counter()
    p_chat = subprocess.run(chat_cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    chat_s = time.perf_counter() - t_c0

    bench_cmd = [
        sys.executable,
        str(cli_path),
        "bench",
        "--ov-model",
        str(npu_model_dir),
        "--ov-device",
        "NPU",
        "--ov-max-prompt-len",
        "2048",
        "--count",
        "4",
    ]
    print("[Track 5-B] Phase 5b: Running subprocess ek_cli.py bench --ov-model ... --ov-device NPU --count 4...", flush=True)
    t_b0 = time.perf_counter()
    p_bench = subprocess.run(bench_cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    bench_s = time.perf_counter() - t_b0

    bench_json: dict[str, Any] = {}
    if p_bench.returncode == 0:
        b_start = p_bench.stdout.find("{")
        if b_start != -1:
            bench_json = json.loads(p_bench.stdout[b_start:])

    print(
        f"  [Phase 5 CLI Smoke] chat_rc={p_chat.returncode} ({chat_s:.1f}s) | bench_rc={p_bench.returncode} ({bench_s:.1f}s) | "
        f"bench={bench_json}",
        flush=True,
    )
    report["phases"]["phase5_ek_cli_smoke"] = {
        "chat": {
            "returncode": p_chat.returncode,
            "elapsed_s": round(chat_s, 2),
            "stdout": p_chat.stdout.strip(),
            "stderr_tail": p_chat.stderr.strip()[-400:],
        },
        "bench": {
            "returncode": p_bench.returncode,
            "elapsed_s": round(bench_s, 2),
            "parsed_json": bench_json,
            "stderr_tail": p_bench.stderr.strip()[-400:],
            "passed_criteria": (
                p_bench.returncode == 0
                and bench_json.get("unmounted_abstention_rate") == 1.0
                and bench_json.get("mounted_mod_purity_recall") == 1.0
                and bench_json.get("post_unmount_leak_rate") == 0.0
            ),
        },
    }

    out_path = results_dir / "track5b_hetero_crystallize.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Track 5-B] Saved E2E report JSON -> {out_path}", flush=True)
    return report


# =============================================================================
# Fast CI Self-Check (< 10 seconds, zero external model weights needed)
# =============================================================================


def run_self_check() -> int:
    t0 = time.perf_counter()
    print("[Stage-5 AWQ L2 Improvements & Crystallization --self-check] Running verification...")

    # 1. Generic prohibition/negative-constraint L2 ranking improvement (synthetic + self_specs spec_04)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        with SlimHybridDB(tmp_dir / "sec_policy.db", readonly=False) as db:
            db.upsert_chunk(
                "sec_overview",
                "Plugin Policy :: Allowed Assets Overview",
                "本システムでは宣言的プラグイン資産（`.json`, `.toml`, `.vec`）の読み込みを許可し、任意コード実行を禁止しています。",
            )
            db.upsert_chunk(
                "sec_deny_list",
                "Plugin Policy :: 禁止・排除ルール",
                "セキュリティ上、プラグイン内に実行可能バイナリ（`.wasm_raw` / `.bin_exec` / `.scr`）を混入することを完全禁止します。",
            )
            hits = db.search_hybrid("プラグイン内に混入が禁止されているファイル拡張子の例は？", top_k=4)
            assert hits and hits[0].chunk_id == "sec_deny_list", f"Expected sec_deny_list #1, got {[h.chunk_id for h in hits]}"

        # Verify on real self_specs spec_04 & spec_07
        spec_inputs = [
            REPO_ROOT / "00_vision",
            REPO_ROOT / "01_memory_engram",
            REPO_ROOT / "02_npu_core",
            REPO_ROOT / "03_mod_loader",
            REPO_ROOT / "04_agent_routing",
            REPO_ROOT / "05_poc_and_eval" / "01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md",
        ]
        self_mod = tmp_dir / "self_specs.aimod"
        compile_aimod_fast(spec_inputs, self_mod, mod_id="org.ek.self_check", display_name="Self Check")
        with SlimHybridDB(self_mod / "memory" / "docs.db", readonly=True) as sdb:
            q2 = SELF_SPECS_QUERIES[1][1]
            h2 = sdb.search_hybrid(q2, top_k=6)
            sel2 = select_diverse_l2_evidence(q2, h2, max_total_chars=3400, max_chunks=5)
            joined2 = "\n".join(sn for _, sn in sel2)
            assert "256次元" in joined2 and "Layer 4" in joined2 and "Layer 14" in joined2, (
                f"spec_02 L2 selection dropped 256-dim chunk: {[h.title for h, _ in sel2]}"
            )

            q4 = SELF_SPECS_QUERIES[3][1]
            h4 = sdb.search_hybrid(q4, top_k=6)
            assert ".dll" in h4[0].content and ".so" in h4[0].content, f"spec_04 top-1 missed forbidden exts: {h4[0].title}"

            # 2. Novelty / Query-Term Coverage non-redundant selection (spec_07 promotes max-2-slot chunk to #2!)
            q7 = SELF_SPECS_QUERIES[6][1]
            h7 = sdb.search_hybrid(q7, top_k=6)
            sel7 = select_diverse_l2_evidence(q7, h7, max_total_chars=3400, max_chunks=5)
            joined7 = "\n".join(sn for _, sn in sel7)
            assert "最大2スロット" in sel7[1][1] or "最大2スロット" in sel7[0][1], (
                f"Expected max-2-slot chunk promoted into top-2, got {[h.title for h, _ in sel7]}"
            )
            assert "16" in joined7 and ("20" in joined7 or "終盤4層" in joined7) and "1 ms" in joined7
            assert sum(len(sn) for _, sn in sel7) <= 3400
    print("  [PASS] 1/4 Generic prohibition reranking & subject-attribute L2 selection (spec_02, spec_04 & spec_07)")

    # 3. Full Track 5-B 1-hop delegation, VerificationGate poison block, Tier-3 PII wire scrub,
    #    offline gaming paraphrase recall, and exported .aimod 0-PII binary/text audit
    wire_logs: list[str] = []
    inject_poison = {"flag": False}

    class MockWorkerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass

        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            wire_logs.append(raw)
            if inject_poison["flag"]:
                inject_poison["flag"] = False
                obj = {
                    "key_points": ["ERROR: hallucination_unverified contradiction_detected"],
                    "warnings": ["CRITICAL_CONTRADICTION"],
                    "summary": "ERROR: poisoned_payload",
                    "artifact_payload": None,
                }
            elif "<USER_PATH_1>" in raw:
                obj = {
                    "key_points": ["監査結果: <USER_PATH_1> の鍵 <REDACTED_SECRET_1> は環境変数へ退避してください。"],
                    "warnings": [],
                    "summary": "PII安全監査完了",
                    "artifact_payload": None,
                }
            else:
                obj = {
                    "key_points": ["RenderingServer.MultimeshSetBuffer と Span<float> で GC 0B 毎フレーム更新を実現"],
                    "warnings": [],
                    "summary": "MultiMesh GCゼロ設計",
                    "artifact_payload": None,
                }
            out = json.dumps({"choices": [{"message": {"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockWorkerHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    worker_url = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"

    class MockNpuCore:
        supports_l2_state = True
        has_hidden_l1_socket = False

        def decide(self, user_query: str, engram_lookup, l2_evidence: list[SearchHit], persona_id: str, l2_searched: bool = False):
            if l2_evidence:
                return MicroDecisionFrame(
                    action=ActionType.ANSWER,
                    confidence=0.96,
                    requires_grounding=True,
                    direct_text=f"[{persona_id}] " + l2_evidence[0].content,
                )
            sens = "PUBLIC_SAFE" if "PUBLIC_SAFE" in user_query else "PRIVATE_LAN"
            shortened_goal = user_query.replace("MultiMeshInstance3D", "MultiMesh")
            return MicroDecisionFrame.from_json(
                {
                    "action": "DELEGATE",
                    "confidence": 0.94,
                    "requires_grounding": True,
                    "delegation_mode": "SYNTHESIZE",
                    "delegation_goal": shortened_goal,
                    "requirement": {"domain": "architecture", "min_quality": 4, "sensitivity": sens},
                }
            )

        def synthesize_with_persona(self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE") -> str:
            return f"[{persona_id}] " + " / ".join(structured_facts)

    try:
        with tempfile.TemporaryDirectory() as tmp2:
            tdir = Path(tmp2)
            overlay_dir = tdir / "99_user_crystallized.aimod"
            export_dir = tdir / "exported_pack.aimod"

            t2_card = AgentCapabilityCard.from_dict(
                {
                    "agent_id": "lan.gpu.worker",
                    "tier": 2,
                    "endpoint": worker_url,
                    "privacy_level": "PRIVATE_LAN",
                    "capabilities": {"domains": ["architecture", "general"]},
                    "performance_profile": {"quality_tier": 5},
                }
            )
            t3_card = AgentCapabilityCard.from_dict(
                {
                    "agent_id": "cloud.pub.worker",
                    "tier": 3,
                    "endpoint": worker_url,
                    "privacy_level": "PUBLIC_SAFE",
                    "capabilities": {"domains": ["architecture", "general"]},
                    "performance_profile": {"quality_tier": 5},
                }
            )
            probe = make_http_health_probe(timeout_ms=300)
            with AimodLoader(overlay_mod_dir=overlay_dir) as loader:
                m_dev = loader.activate_profile(ProfileConfig("dev_lan", (), max_delegation_tier=2))
                fsm = HostRouterFSM(
                    core=MockNpuCore(),
                    matcher=AgentCardMatcher([t2_card], health_probe=probe),
                    worker_transport=OpenAIWorkerTransport(timeout_sec=10.0),
                    engram_blender=m_dev.engram_blender,
                    readonly_l2_dbs=m_dev.readonly_dbs,
                    overlay_crystallized_db=m_dev.overlay_db,
                )
                # Phase 1: valid 1-hop delegation + poison rejection
                r1 = fsm.run_turn(
                    "Godot 4 C# MultiMeshInstance3D 毎フレーム更新 GCゼロ設計",
                    policy=RoutingPolicyProfile("dev_lan", max_delegation_tier=2),
                )
                assert r1.verified_and_cached is True and len(wire_logs) == 1

                inject_poison["flag"] = True
                r_bad = fsm.run_turn(
                    "未知の矛盾テスト QTP-9999",
                    policy=RoutingPolicyProfile("dev_lan", max_delegation_tier=2),
                )
                assert r_bad.verified_and_cached is False and len(wire_logs) == 2

                # Phase 2: Tier-3 PII wire scrub + safe path restore + permanent secret mask
                fsm3 = HostRouterFSM(
                    core=MockNpuCore(),
                    matcher=AgentCardMatcher([t3_card], health_probe=probe),
                    worker_transport=OpenAIWorkerTransport(timeout_sec=10.0),
                    engram_blender=m_dev.engram_blender,
                    readonly_l2_dbs=m_dev.readonly_dbs,
                    overlay_crystallized_db=m_dev.overlay_db,
                )
                secret_q = r"PUBLIC_SAFE 監査: C:\Users\Developer\secret_proj\engine.cs 鍵 sk-proj-1234567890abcdefSECRET"
                r3 = fsm3.run_turn(secret_q, policy=RoutingPolicyProfile("cloud_max", max_delegation_tier=3))
                assert r3.pii_scrubbed is True and r3.redacted_secret_count == 1
                assert "sk-proj-1234567890abcdefSECRET" not in wire_logs[-1]
                assert "Developer" not in wire_logs[-1]
                assert r"C:\Users\Developer\secret_proj\engine.cs" in r3.final_user_text
                assert "sk-proj-1234567890abcdefSECRET" not in r3.final_user_text
                print("  [PASS] 2/4 1-hop delegation, VerificationGate poison block, & Tier-3 PII wire scrub")

                # Phase 3: Shutdown worker + offline gaming profile + paraphrased recall + persona switch
                srv.shutdown()
                srv.server_close()
                th.join(timeout=1.0)
                calls_after_shutdown = len(wire_logs)

                r_para = fsm.run_turn(
                    "Godot 4 の MultiMeshInstance3D で GCゼロ更新する方法は？",
                    persona_id="concise_tech_ja",
                    policy=RoutingPolicyProfile("gaming", max_delegation_tier=0),
                )
                assert len(wire_logs) == calls_after_shutdown, "Zero network calls allowed after worker shutdown!"
                assert r_para.used_verified_l2_cache is True
                assert "RenderingServer" in r_para.final_user_text and "[concise_tech_ja]" in r_para.final_user_text

                # Phase 4: Export standalone .aimod & verify 0-PII binary/text audit + pure-data safety
                exp = loader.export_crystallized_topic("*", export_dir, "community.self_check.pack", "Self Check Pack")
                assert exp.total_chunks >= 1
                AimodLoader.verify_pure_data_safety(export_dir)
                leaks = _scan_dir_for_leaks(
                    export_dir,
                    ["sk-proj-1234567890abcdefSECRET", "sk-proj-", r"C:\Users\Developer", "Developer", "secret_proj"],
                )
                assert len(leaks) == 0, f"PII leak detected in exported .aimod: {leaks}"
                reg_exp = loader.register_mod(export_dir)
                m_exp = loader.activate_profile(ProfileConfig("gaming", (reg_exp.mod_id,), max_delegation_tier=0))
                fsm_exp = HostRouterFSM(
                    core=MockNpuCore(),
                    matcher=AgentCardMatcher([]),
                    worker_transport=OpenAIWorkerTransport(timeout_sec=2.0),
                    engram_blender=m_exp.engram_blender,
                    readonly_l2_dbs=m_exp.readonly_dbs,
                    overlay_crystallized_db=None,
                )
                r_exp = fsm_exp.run_turn(
                    "Godot 4 の MultiMeshInstance3D で GCゼロ更新する方法は？",
                    policy=RoutingPolicyProfile("gaming", max_delegation_tier=0),
                )
                assert r_exp.l1_engram_hits > 0 and len(r_exp.l2_chunks_used) > 0 and r_exp.fsm_steps == 1, (
                    f"Expected exported .aimod L1->L2 1-step hit, got L1={r_exp.l1_engram_hits}, L2={r_exp.l2_chunks_used}"
                )
                print("  [PASS] 3/4 Offline 0-network paraphrase recall + exported .aimod L1->L2 1-step & 0-PII audit")
    finally:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass

    # 4. ek_cli HAL parser & DirectHALCoreAdapter wiring check
    import ek_cli

    p = ek_cli.build_parser()
    a_chat = p.parse_args(["chat", "--ov-model", "poc/.cache/ov_models/qwen3-1.7b-int4-awq-ov", "--ov-device", "NPU", "--profile", "gaming", "--prompt", "test"])
    a_bench = p.parse_args(["bench", "--ov-model", "poc/.cache/ov_models/qwen3-1.7b-int4-awq-ov", "--ov-device", "NPU", "--count", "4"])
    assert a_chat.ov_device == "NPU" and a_chat.profile == "gaming" and a_bench.count == 4
    print("  [PASS] 4/4 ek_cli.py --ov-model/--ov-device HAL direct-mode integration wiring")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[run_stage5_awq_and_crystallize --self-check] ALL CHECKS PASSED in {elapsed_ms:.1f} ms!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-5 AWQ W4 NPU A/B/C & Heterogeneous Crystallization E2E Harness")
    parser.add_argument("--self-check", action="store_true", help="Run <10s CI regression verification")
    parser.add_argument(
        "--mode",
        choices=["track5a", "track5b", "all", "bench-worker", "eval-worker"],
        default="all",
    )
    parser.add_argument("--device", default="NPU")
    parser.add_argument("--model-dir", type=Path, default=AWQ_MODEL_DIR)
    parser.add_argument("--gpu-model-dir", type=Path, default=MIXED80_MODEL_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_OV_CACHE_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--max-prompt-len", type=int, default=2048)
    parser.add_argument("--canary-count", type=int, default=12)
    parser.add_argument("--clear-cache", action="store_true")
    parser.add_argument("--cold-all", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        return run_self_check()

    if args.mode == "bench-worker":
        res = run_isolated_llm_bench_worker(
            model_dir=args.model_dir,
            device=args.device,
            cache_dir=args.cache_dir,
            max_prompt_len=args.max_prompt_len,
            clear_cache_first=args.clear_cache,
        )
        print("__STAGE5_JSON__")
        print(json.dumps(res, ensure_ascii=False))
        return 0

    if args.mode == "eval-worker":
        res = run_npu_direct_router_eval(
            model_dir=args.model_dir,
            cache_dir=args.cache_dir,
            device=args.device,
            canary_count=args.canary_count,
            max_prompt_len=args.max_prompt_len,
        )
        print("__STAGE5_JSON__")
        print(json.dumps(res, ensure_ascii=False))
        return 0

    if args.mode == "track5a":
        run_track5a_abc_comparison(
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
            canary_count=args.canary_count,
            cold_all=args.cold_all,
        )
        return 0

    if args.mode == "track5b":
        run_track5b_heterogeneous_e2e(
            npu_model_dir=args.model_dir,
            gpu_model_dir=args.gpu_model_dir,
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
        )
        return 0

    if args.mode == "all":
        t5a = run_track5a_abc_comparison(
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
            canary_count=args.canary_count,
            cold_all=args.cold_all,
        )
        t5b = run_track5b_heterogeneous_e2e(
            npu_model_dir=args.model_dir,
            gpu_model_dir=args.gpu_model_dir,
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
        )
        all_path = args.results_dir / "stage5_all_summary.json"
        all_path.write_text(json.dumps({"track5a": t5a, "track5b": t5b}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Stage-5] Saved combined summary -> {all_path}", flush=True)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
