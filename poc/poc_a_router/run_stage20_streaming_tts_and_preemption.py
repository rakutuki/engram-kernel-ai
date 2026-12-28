"""Stage-20 (v0.6.0): Sub-0.65s Sentence-Streaming TTS & 50 Hz Continuous Lip-Sync (`tts_speech_chunk`)
+ Single-NPU `P0/P1/P2` 1-Token Cooperative Preemption Scheduler Verification Suite (#33).

Usage:
  - Fast deterministic CI self-check (< 6 s, 5 checks, play_audio=False, 0 popups):
      poc\\.venv\\Scripts\\python.exe poc\\poc_a_router\\run_stage20_streaming_tts_and_preemption.py --self-check
  - Real 48 TOPS NPU silent E2E benchmark (play_audio=False, OneCore/Desktop voices only):
      poc\\.venv\\Scripts\\python.exe poc\\poc_a_router\\run_stage20_streaming_tts_and_preemption.py --live-npu-bench
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
POC_ROOT = REPO_ROOT / "poc"
for _p in (str(POC_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ek_core.engine_hal import (
    BackendStatus,
    EngineCapabilities,
    EngramInput256,
    IEngineBackend,
    StepOutput,
    TokenSpan,
)
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer, _current_process_memory_mb
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
from poc_a_router.npu_preempt_scheduler import (
    NPUPriority,
    PreemptibleNPUScheduler,
    parse_npu_priority,
)
from poc_a_router.voice_audio_vad import compute_lipsync_rms_envelope
from poc_a_router.voice_stream_pipeline import SentenceStreamChunker, ThinkTagStreamFilter
from poc_b_socket.npu_speculative_turbo import SpeculativeTurboController
from poc_b_socket.ov_lora_runtime import OpenVINOLoRARuntimeBridge

DEFAULT_OV_CACHE_DIR = POC_ROOT / ".cache" / "ov_cache"
STAGE8_RESULTS_DIR = POC_ROOT / ".cache" / "stage8_results"
DEFAULT_BENCH_OUT_JSON = (
    REPO_ROOT / "05_poc_and_eval" / "results" / "stage20_streaming_tts_and_preemption_bench.json"
)
COCKPIT_HTML_PATH = POC_ROOT / "poc_a_router" / "ui_cockpit.html"

PRIVATE_IP_RE = re.compile(
    r"(?<!\d)(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?!\d)"
)
SIMPLIFIED_CN_ONLY_RE = re.compile(
    r"[这那们么为会说发对经时进还过让给从应关问种样现国爱见长马鱼鸟龙门车书东电语请谢欢没吗呢]"
)

OFFICIAL_SHELF_CARTRIDGE_DIRS = (
    "persona_tactical_navigator.aimod",
    "persona_warm_partner.aimod",
    "skill_structured_analyst.aimod",
    "skill_translate_ja_en.aimod",
)


def _snapshot_dir_sha256(root: Path, subdirs: tuple[str, ...] | None = None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not root.is_dir():
        return out
    targets = [root / s for s in subdirs] if subdirs is not None else [root]
    for base in targets:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(root)).replace("\\", "/")
                out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _get_process_gui_handles() -> tuple[int, int]:
    if sys.platform != "win32":
        return 0, 0
    try:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        hproc = kernel32.GetCurrentProcess()
        gdi = int(user32.GetGuiResources(hproc, 0))
        usr = int(user32.GetGuiResources(hproc, 1))
        return gdi, usr
    except Exception:
        return 0, 0


def _get_process_rss_mb() -> float:
    m = _current_process_memory_mb()
    if isinstance(m, Mapping):
        return float(m.get("rss_mb") or m.get("working_set_mb") or 0.0)
    return float(m or 0.0)


def _pid_is_alive(pid: int | None) -> bool:
    if pid is None or pid <= 0:
        return False
    if sys.platform != "win32":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    try:
        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return False
        try:
            code = ctypes.c_ulong(0)
            ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok) and int(code.value) == 259  # STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    except Exception:
        return False


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    timeout: float = 60.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req_hdrs = {"Content-Type": "application/json"} if data is not None else {}
    if headers:
        req_hdrs.update(dict(headers))
    req = urllib.request.Request(url, data=data, headers=req_hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as he:
        raw = he.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw.strip() else {}
        except Exception:
            body = {"raw": raw}
        return he.code, body


def _start_sse_collector(
    base_url: str,
    *,
    max_events: int = 8,
    timeout_sec: float = 15.0,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    stop_on_final_chunk: bool = True,
) -> tuple[threading.Thread, list[dict[str, Any]], threading.Event]:
    """Subscribe to `/v1/hud/events` SSE in a background thread and collect parsed events."""
    events: list[dict[str, Any]] = []
    ready_ev = threading.Event()
    url = f"{base_url}/v1/hud/events?replay=0&max_events={max_events}&timeout_sec={timeout_sec}"

    def _run() -> None:
        try:
            with urllib.request.urlopen(url, timeout=timeout_sec + 5.0) as resp:
                ready_ev.set()
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line.startswith("data:"):
                        payload_str = line[5:].strip()
                        if not payload_str or payload_str == "[DONE]":
                            continue
                        try:
                            obj = json.loads(payload_str)
                            obj["_received_mono"] = time.perf_counter()
                            events.append(obj)
                            if on_event is not None:
                                on_event(obj)
                            if stop_on_final_chunk and obj.get("is_final_chunk") is True:
                                break
                        except Exception:
                            pass
        except Exception:
            ready_ev.set()

    th = threading.Thread(target=_run, name="stage20-sse-collector", daemon=True)
    th.start()
    ready_ev.wait(timeout=3.0)
    time.sleep(0.05)
    return th, events, ready_ev


# ---------------------------------------------------------------------------
# Deterministic Streaming Mock Backend & Fast Silent Mock TTS Worker (for CI)
# ---------------------------------------------------------------------------

def _make_synthetic_wav_bytes(text: str, sample_rate: int = 16000) -> tuple[bytes, np.ndarray]:
    dur_sec = max(0.24, min(1.8, 0.16 + len(text) * 0.035))
    n_samples = int(sample_rate * dur_sec)
    t = np.linspace(0.0, dur_sec, n_samples, endpoint=False, dtype=np.float32)
    env = 0.45 + 0.35 * np.sin(2.0 * math.pi * 6.5 * t)
    sig = env * np.sin(2.0 * math.pi * 240.0 * t)
    pcm16 = np.clip(sig * 16000.0, -32767, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue(), pcm16


class _FastMockTtsWorker:
    """Zero-subprocess deterministic silent TTS worker for fast < 6 s CI self-check."""

    def __init__(self, *, synth_delay_ms: float = 8.0) -> None:
        self._delay_sec = max(0.0, synth_delay_ms / 1000.0)
        self.synth_calls: int = 0
        self.closed: bool = False

    @property
    def backend_name(self) -> str:
        return "mock_winrt_silent"

    @property
    def worker_pid(self) -> int | None:
        return None

    def list_voices(self, *, ensure_started: bool = False) -> list[dict[str, Any]]:
        return [
            {"name": "Microsoft Haruka Desktop", "lang": "ja-JP", "source": "mock"},
            {"name": "Microsoft Zira Desktop", "lang": "en-US", "source": "mock"},
        ]

    def synthesize_wav(
        self,
        text: str,
        *,
        lang: str = "auto",
        voice_hint: str = "",
        rate: int = 0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        if self._delay_sec > 0.0:
            time.sleep(self._delay_sec)
        self.synth_calls += 1
        wav_bytes, pcm16 = _make_synthetic_wav_bytes(text)
        lip = compute_lipsync_rms_envelope(pcm16, 16000, fps=50)
        is_ja = bool(re.search(r"[\u3040-\u30ff\u3400-\u9fff]", text))
        v_lang = "ja-JP" if (lang == "ja" or (lang == "auto" and is_ja)) else "en-US"
        v_name = "Microsoft Haruka Desktop" if v_lang == "ja-JP" else "Microsoft Zira Desktop"
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "wav_bytes": wav_bytes,
            "voice_name": v_name,
            "voice_lang": v_lang,
            "backend": self.backend_name,
            "tts_ms": wall_ms,
            "wall_ms": wall_ms,
            "cold_start": False,
            "sample_rate": 16000,
            "worker_pid": None,
            **lip,
        }

    def close(self) -> None:
        self.closed = True


class _StreamingMockBackend(IEngineBackend):
    """Deterministic paced token-streaming mock backend exercising real concurrency & preemption."""

    def __init__(self, *, token_delay_ms: float = 6.0) -> None:
        self._token_delay_sec = max(0.001, token_delay_ms / 1000.0)
        self._caps = EngineCapabilities(
            supports_device_resident_engram=False,
            supports_dynamic_batching=False,
            max_context_bucket=4096,
            device_name="MockStreamingNPU",
            tier="Tier-S (Mock)",
            supports_zero_recompile_adapters=True,
        )
        self.compile_count: int = 1
        self.active_generation_started = threading.Event()
        self.total_steps: int = 0

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._caps

    def load_core(self, model_path: str | Path, cfg: Any = None) -> BackendStatus:
        return BackendStatus(ok=True, code="LOADED")

    def bind_adapters(self, *args: Any, **kwargs: Any) -> BackendStatus:
        return BackendStatus(ok=True, code="OK")

    def pin_engram_to_device(self, *args: Any, **kwargs: Any) -> BackendStatus:
        return BackendStatus(ok=True, code="OK")

    def _script_for_prompt(self, prompt: str, max_new_tokens: int) -> list[str]:
        if "LONG_BACKGROUND_TASK" in prompt or "LONG_BARGE_IN_TASK" in prompt:
            base = (
                "</think>\n\n"
                "はい、了解しました、詳しい分析を順番に説明しますね。"
                "まず最初のポイントとして、単一NPU上での優先度制御が重要です。"
                "次に、バックグラウンド学習は会話が来た瞬間に安全に退避します。"
                "さらに、再コンパイルなしで即座に会話へ復帰できる構造になっています。"
                "最後に、メモリ増加ゼロで3Dゲームの裏でも安定動作を保ちます。"
            )
            # Emit 2-char subwords so a long generation has ~80+ paced steps
            return [base[i : i + 2] for i in range(0, len(base), 2)]
        if "SHORT_P0_URGENT" in prompt:
            txt = "おはよう、今すぐ確認したよ。異常はゼロで快調だよ！"
            return [txt[i : i + 3] for i in range(0, len(txt), 3)]
        if "TRANSLATE_STREAM_TEST" in prompt:
            txt = "了解しました、画面の警告内容を確認したよ。メモリ帯域は正常で、そのまま作業を続けられます。"
            return [txt[i : i + 3] for i in range(0, len(txt), 3)]
        txt = (
            "<think>まず落ち着いて考えよう。</think>\n"
            "もちろんだよ、星明りの灯台の仕組みを分かりやすく説明するね。"
            "まず共鳴結晶を3個集めると、頂上のランタンが青白く点灯します。"
            "その後で東の回廊へ進めば、隠しイベントを安全に解放できるよ。"
        )
        return [txt[i : i + 3] for i in range(0, len(txt), 3)]

    def step(self, tokens: TokenSpan, engram: EngramInput256 | None = None) -> tuple[BackendStatus, StepOutput]:
        return self.step_stream(tokens, engram=engram, token_callback=None)

    def step_stream(
        self,
        tokens: TokenSpan,
        engram: EngramInput256 | None = None,
        token_callback: Callable[[str], bool] | None = None,
    ) -> tuple[BackendStatus, StepOutput]:
        t0 = time.perf_counter()
        self.total_steps += 1
        prompt = str(tokens.prompt_text or "")

        # Triage decision JSON (cvec_phase_gate=False)
        if not bool(tokens.cvec_phase_gate):
            js = '{"action":"ANSWER","confidence":0.92,"requires_grounding":false,"direct_answer":"OK"}'
            out = StepOutput(
                generated_text=js,
                ttft_ms=2.0,
                tpot_ms=1.0,
                tokens_generated=12,
                throughput_tok_s=400.0,
            )
            return BackendStatus(ok=True, code="OK", elapsed_ms=2.0, details={"aborted": False}), out

        pieces = self._script_for_prompt(prompt, int(tokens.max_new_tokens))
        acc: list[str] = []
        aborted = False
        ttft_ms = 0.0
        self.active_generation_started.set()

        for idx, piece in enumerate(pieces):
            time.sleep(self._token_delay_sec)
            if idx == 0:
                ttft_ms = (time.perf_counter() - t0) * 1000.0
            acc.append(piece)
            if token_callback is not None:
                keep = bool(token_callback(piece))
                if not keep:
                    aborted = True
                    break

        wall_ms = (time.perf_counter() - t0) * 1000.0
        text = "".join(acc)
        n_tok = max(1, len(acc))
        out = StepOutput(
            generated_text=text,
            ttft_ms=ttft_ms if ttft_ms > 0.0 else wall_ms,
            tpot_ms=wall_ms / max(1, n_tok),
            tokens_generated=n_tok,
            throughput_tok_s=n_tok / max(0.001, wall_ms / 1000.0),
        )
        return (
            BackendStatus(
                ok=True,
                code="ABORTED" if aborted else "OK",
                elapsed_ms=wall_ms,
                details={"aborted": aborted},
            ),
            out,
        )

    def get_l1_socket_stats(self) -> dict[str, Any]:
        return {}


# ---------------------------------------------------------------------------
# Fast Deterministic CI Suite #33 (--self-check, 5 checks in < 6 s)
# ---------------------------------------------------------------------------

def run_self_check() -> dict[str, Any]:
    t0_all = time.perf_counter()
    print("\n================ STAGE-20 SELF-CHECK SUITE #33 (5 CHECKS) ================", flush=True)
    checks: dict[str, dict[str, Any]] = {}

    # -------------------------------------------------------------------------
    # Check 1: Two-Gear SentenceStreamChunker & ThinkTagStreamFilter
    # -------------------------------------------------------------------------
    # 1a. ThinkTagStreamFilter across jagged chunk splits
    tf = ThinkTagStreamFilter()
    raw_seq = ["<th", "ink>秘密の推", "論プロセス</thi", "nk>\n\n", "</th", "ink>  ", "こんにちは、", "世界！"]
    vis = "".join(tf.feed(p) for p in raw_seq) + tf.flush()
    assert "<think>" not in vis and "</think>" not in vis and "秘密" not in vis, f"think leak: {vis!r}"
    assert vis == "こんにちは、世界！", f"unexpected visible text: {vis!r}"

    # 1b. JA two-gear chunking + 0 duplicate chars + Gear-2 lookahead final chunk
    ch_ja = SentenceStreamChunker()
    ja_full = (
        "<think>内部思考テスト</think>\n"
        "了解しました、すぐに確認するね。まずログを見たところエラーはゼロだったよ。"
        "このまま安心して続けて大丈夫だよ！"
    )
    ja_streamed: list[tuple[int, str, bool]] = []
    for i in range(0, len(ja_full), 2):
        for idx, txt in ch_ja.feed(ja_full[i : i + 2]):
            ja_streamed.append((idx, txt, False))
    rem_ja = ch_ja.flush_remainder()
    assert rem_ja is not None, "Gear-2 lookahead must preserve final chunk for EOS flush_remainder"
    ja_streamed.append((rem_ja[0], rem_ja[1], True))
    assert len(ja_streamed) >= 3, f"expected >= 3 JA chunks, got {ja_streamed}"
    assert ja_streamed[0][0] == 0 and ja_streamed[0][1].endswith("、"), f"Gear-1 fast clause failed: {ja_streamed[0]}"
    assert ja_streamed[-1][2] is True, "Final chunk must be is_final_chunk=True"
    expected_ja = "了解しました、すぐに確認するね。まずログを見たところエラーはゼロだったよ。このまま安心して続けて大丈夫だよ！"
    assert "".join(c[1] for c in ja_streamed).strip() == expected_ja, f"JA mismatch/dup: {ja_streamed}"

    # 1c. EN abbreviation / decimal / version / placeholder protection
    ch_en = SentenceStreamChunker()
    en_full = "Hello Dr. Smith, version v0.6.0 scored 3.14 on {G0}. The streaming audio starts fast! Enjoy the ride."
    en_chunks: list[str] = []
    for i in range(0, len(en_full), 5):
        for _, txt in ch_en.feed(en_full[i : i + 5]):
            en_chunks.append(txt)
    rem_en = ch_en.flush_remainder()
    if rem_en is not None:
        en_chunks.append(rem_en[1])
    assert len(en_chunks) >= 2, f"expected >= 2 EN chunks, got {en_chunks}"
    assert not any(c.strip().endswith(("Dr.", "v0.", "3.")) for c in en_chunks), f"bad split on abbrev/num: {en_chunks}"
    assert "{G0}" in "".join(en_chunks) and "".join(en_chunks).strip() == en_full
    checks["check1_chunker_and_think_filter"] = {
        "pass": True,
        "ja_chunks": len(ja_streamed),
        "en_chunks": len(en_chunks),
        "first_ja_clause": ja_streamed[0][1],
    }
    print(f"[PASS] Check 1: Two-gear SentenceStreamChunker + ThinkTagStreamFilter (JA={len(ja_streamed)} chunks, EN={len(en_chunks)} chunks)", flush=True)

    # -------------------------------------------------------------------------
    # Check 2: PreemptibleNPUScheduler Priority Ordering & Lock-Free P0 Preemption
    # -------------------------------------------------------------------------
    sched = PreemptibleNPUScheduler()
    assert parse_npu_priority("p0") == NPUPriority.P0_REALTIME
    assert parse_npu_priority(None, header_value="P2_BACKGROUND") == NPUPriority.P2_BACKGROUND
    assert parse_npu_priority(None, default=NPUPriority.P0_REALTIME) == NPUPriority.P0_REALTIME

    p2_started = threading.Event()
    p2_result: dict[str, Any] = {}
    p0_result: dict[str, Any] = {}

    def _p2_worker() -> None:
        with sched.acquire(NPUPriority.P2_BACKGROUND, label="bg_learn") as lease:
            p2_started.set()
            tokens_done = 0
            for _ in range(100):
                time.sleep(0.005)
                tokens_done += 1
                stop, reason = lease.should_abort()
                if stop:
                    p2_result["aborted"] = True
                    p2_result["reason"] = reason
                    p2_result["tokens_done"] = tokens_done
                    return
            p2_result["aborted"] = False
            p2_result["tokens_done"] = tokens_done

    t_p2 = threading.Thread(target=_p2_worker, daemon=True)
    t_p2.start()
    assert p2_started.wait(timeout=2.0)
    time.sleep(0.015)

    t_p0_enter = time.perf_counter()
    with sched.acquire(NPUPriority.P0_REALTIME, label="realtime_voice") as lease_p0:
        p0_result["wait_ms"] = round((time.perf_counter() - t_p0_enter) * 1000.0, 2)
        p0_result["priority"] = lease_p0.priority.label
    t_p2.join(timeout=2.0)

    st_sched = sched.get_status()
    assert p2_result.get("aborted") is True and p2_result.get("reason") == "preempted_by_p0"
    assert p2_result.get("tokens_done", 100) < 30
    assert st_sched["preempt_count"] == 1
    assert st_sched["last_preempt_latency_ms"] < 60.0, f"preempt too slow: {st_sched}"
    checks["check2_scheduler_preemption"] = {
        "pass": True,
        "p2_tokens_before_abort": p2_result["tokens_done"],
        "p0_wait_ms": p0_result["wait_ms"],
        "last_preempt_latency_ms": st_sched["last_preempt_latency_ms"],
    }
    print(f"[PASS] Check 2: PreemptibleNPUScheduler P2->P0 preemption ({st_sched['last_preempt_latency_ms']:.2f} ms < 60 ms)", flush=True)

    # -------------------------------------------------------------------------
    # Checks 3, 4, 5: Live Loopback Daemon E2E (Stream TTS, Preemption, Barge-In, Security, Leaks)
    # -------------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="ek20_ci_") as tmp:
        td = Path(tmp)
        m28_dir = td / "mock_model_28L"
        m28_dir.mkdir(parents=True, exist_ok=True)
        (m28_dir / "config.json").write_text(
            json.dumps({"num_hidden_layers": 28, "hidden_size": 2048, "intermediate_size": 6144}),
            encoding="utf-8",
        )
        bridge = OpenVINOLoRARuntimeBridge(model_dir=m28_dir, device="CPU", placeholder_root=td / "ph")
        turbo = SpeculativeTurboController(mode="auto", device="CPU", pipeline_prompt_lookup_ready=True)
        backend = _StreamingMockBackend(token_delay_ms=6.0)
        core = DirectHALCoreAdapter(
            backend=backend,
            lora_bridge=bridge,
            turbo_controller=turbo,
        )
        rt = ResidentKernelRuntime(
            core_adapter=core,
            hal_backend=backend,
            model_id="mock-qwen3-1.7b-52k",
            core_profile="balanced",
            active_core_family="qwen3-1.7b-52k",
            auto_recall_enabled=False,
            glossary_store_path=td / "gl.json",
        )
        # Swap in deterministic fast silent mock TTS worker so CI stays < 6 s with 0 WinRT popups
        mock_tts = _FastMockTtsWorker(synth_delay_ms=8.0)
        rt.voice_io._tts = mock_tts  # type: ignore[assignment]

        srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
        base_url = srv.start_background()
        try:
            # --- Check 3: /v1/voice/speak_stream + 50 Hz tts_speech_chunk SSE + /v1/translate stream_tts ---
            sse_th, sse_events, _ = _start_sse_collector(base_url, max_events=6, timeout_sec=6.0)
            code_ss, resp_ss = _http_req(
                f"{base_url}/v1/voice/speak_stream",
                method="POST",
                payload={
                    "prompt": "星明りの灯台について3文で教えて。",
                    "lang": "ja",
                    "play_audio": False,
                    "emit_hud": True,
                },
            )
            sse_th.join(timeout=3.0)
            assert code_ss == 200 and resp_ss["status"] == "ok", f"speak_stream failed: {code_ss} {resp_ss}"
            assert resp_ss["chunks_count"] >= 2, f"expected >=2 chunks: {resp_ss}"
            assert resp_ss["first_audio_ready_ms"] is not None
            assert resp_ss["first_audio_ready_ms"] < resp_ss["total_generation_ms"], (
                f"overlap failed: 1st={resp_ss['first_audio_ready_ms']} gen={resp_ss['total_generation_ms']}"
            )
            assert resp_ss["speedup_vs_full_wait"] >= 1.5, f"low speedup: {resp_ss}"
            assert resp_ss["enqueue_max_ms"] < 5.0
            assert "<think>" not in resp_ss["full_text"] and "</think>" not in resp_ss["full_text"]

            chunk_sse = [e for e in sse_events if e.get("event_type") == "tts_speech_chunk" and e.get("utterance_id") == resp_ss["utterance_id"]]
            assert len(chunk_sse) == resp_ss["chunks_count"] and len(chunk_sse) >= 2, f"SSE count mismatch: {len(chunk_sse)} vs {resp_ss['chunks_count']}"
            idxs = [e["chunk_index"] for e in chunk_sse]
            assert idxs == list(range(len(chunk_sse))), f"out-of-order chunk_index: {idxs}"
            assert chunk_sse[-1]["is_final_chunk"] is True, f"last chunk not final: {chunk_sse[-1]}"
            for ev in chunk_sse:
                am = ev.get("audio_meta") or {}
                assert len(am.get("rms_envelope_50hz") or []) >= 5, f"missing 50Hz envelope: {ev}"
            joined_chunks = "".join(e["committed_text"] for e in chunk_sse).strip()
            assert joined_chunks == resp_ss["full_text"].strip(), f"duplicate/dropped text: {joined_chunks!r} != {resp_ss['full_text']!r}"

            # Also verify /v1/translate with stream_tts=True
            c_tr, r_tr = _http_req(
                f"{base_url}/v1/translate",
                method="POST",
                payload={
                    "text": "TRANSLATE_STREAM_TEST Warning: memory band normal.",
                    "source_lang": "en",
                    "target_lang": "ja",
                    "stream_tts": True,
                    "play_audio": False,
                    "emit_hud": True,
                },
            )
            assert c_tr == 200 and r_tr["status"] == "ok" and "stream_tts" in r_tr
            assert r_tr["stream_tts"]["chunks_count"] >= 2
            checks["check3_streaming_tts_overlap_and_sse"] = {
                "pass": True,
                "chunks_count": resp_ss["chunks_count"],
                "first_audio_ready_ms": resp_ss["first_audio_ready_ms"],
                "total_generation_ms": resp_ss["total_generation_ms"],
                "speedup_vs_full_wait": resp_ss["speedup_vs_full_wait"],
                "translate_stream_tts_chunks": r_tr["stream_tts"]["chunks_count"],
            }
            print(
                f"[PASS] Check 3: Streaming TTS overlap & 50 Hz SSE "
                f"(1st-audio={resp_ss['first_audio_ready_ms']} ms vs gen={resp_ss['total_generation_ms']} ms, "
                f"{resp_ss['speedup_vs_full_wait']}x, {resp_ss['chunks_count']} chunks, 0 dup)",
                flush=True,
            )

            # --- Check 4: HTTP Concurrent P2 -> P0 1-Token Preemption + Barge-In Mid-Stream Abort ---
            # 4a. P2 speak_stream preempted by P0 header priority
            p2_holder: dict[str, Any] = {}
            backend.active_generation_started.clear()

            def _run_p2_http() -> None:
                c, r = _http_req(
                    f"{base_url}/v1/voice/speak_stream",
                    method="POST",
                    payload={
                        "prompt": "LONG_BACKGROUND_TASK",
                        "priority": "p2",
                        "max_new_tokens": 200,
                        "play_audio": False,
                        "emit_hud": False,
                    },
                )
                p2_holder["code"] = c
                p2_holder["resp"] = r

            th_p2 = threading.Thread(target=_run_p2_http, daemon=True)
            th_p2.start()
            assert backend.active_generation_started.wait(timeout=3.0)
            time.sleep(0.035)  # let P2 emit several tokens first

            c_p0, r_p0 = _http_req(
                f"{base_url}/v1/voice/speak_stream",
                method="POST",
                headers={"X-Engram-Priority": "p0"},
                payload={
                    "prompt": "SHORT_P0_URGENT",
                    "max_new_tokens": 80,
                    "play_audio": False,
                    "emit_hud": False,
                },
            )
            th_p2.join(timeout=5.0)
            assert p2_holder["code"] == 200 and p2_holder["resp"]["status"] == "preempted", f"P2 not preempted: {p2_holder}"
            assert p2_holder["resp"]["preempted"] is True and len(p2_holder["resp"].get("partial_text") or "") > 0
            assert c_p0 == 200 and r_p0["status"] == "ok" and "おはよう" in r_p0["full_text"]

            c_sc, r_sc = _http_req(f"{base_url}/v1/scheduler/status")
            assert c_sc == 200 and r_sc["preempt_count"] >= 1 and r_sc["last_preempt_latency_ms"] < 60.0

            # 4b. Upstream-coupled Barge-In: POST /v1/voice/tts/stop aborts in-flight NPU generation!
            barge_holder: dict[str, Any] = {}
            barge_stopped_ev = threading.Event()
            stop_resp_holder: dict[str, Any] = {}

            def _on_barge_sse(ev: dict[str, Any]) -> None:
                if ev.get("event_type") == "tts_speech_chunk" and not barge_stopped_ev.is_set():
                    barge_stopped_ev.set()
                    cs, rs = _http_req(f"{base_url}/v1/voice/tts/stop", method="POST", payload={})
                    stop_resp_holder["code"] = cs
                    stop_resp_holder["resp"] = rs

            sse_b_th, _, _ = _start_sse_collector(base_url, max_events=1, timeout_sec=5.0, on_event=_on_barge_sse, stop_on_final_chunk=False)

            def _run_barge_http() -> None:
                c, r = _http_req(
                    f"{base_url}/v1/voice/speak_stream",
                    method="POST",
                    payload={
                        "prompt": "LONG_BARGE_IN_TASK",
                        "priority": "p0",
                        "max_new_tokens": 200,
                        "play_audio": False,
                        "emit_hud": True,
                    },
                )
                barge_holder["code"] = c
                barge_holder["resp"] = r

            th_barge = threading.Thread(target=_run_barge_http, daemon=True)
            th_barge.start()
            th_barge.join(timeout=6.0)
            sse_b_th.join(timeout=2.0)

            assert barge_stopped_ev.is_set(), "Barge-in SSE chunk_0 never triggered stop"
            assert stop_resp_holder.get("code") == 200 and stop_resp_holder["resp"]["cancelled_utterances_count"] >= 1
            assert barge_holder["code"] == 200 and barge_holder["resp"]["barge_in_cancelled"] is True
            assert barge_holder["resp"]["status"] == "cancelled"
            assert barge_holder["resp"]["tokens_generated"] < 60, f"did not abort early: {barge_holder['resp']}"

            # Verify follow-up normal call works cleanly after Barge-In
            c_post, r_post = _http_req(
                f"{base_url}/v1/voice/speak_stream",
                method="POST",
                payload={"prompt": "SHORT_P0_URGENT", "play_audio": False, "emit_hud": False},
            )
            assert c_post == 200 and r_post["status"] == "ok" and "おはよう" in r_post["full_text"]

            checks["check4_http_preemption_and_barge_in"] = {
                "pass": True,
                "preempt_latency_ms": r_sc["last_preempt_latency_ms"],
                "p2_partial_chars": len(p2_holder["resp"]["partial_text"]),
                "barge_in_tokens_generated": barge_holder["resp"]["tokens_generated"],
            }
            print(
                f"[PASS] Check 4: HTTP P2->P0 preemption ({r_sc['last_preempt_latency_ms']:.2f} ms) & "
                f"upstream-coupled Barge-In abort (stopped at {barge_holder['resp']['tokens_generated']} tokens)",
                flush=True,
            )

            # --- Check 5: Loopback 403, Cockpit UI v0.6 (< 122 KB, 0 CDN), Zero-PII & Leak Audit ---
            c_403_a, _ = _http_req(
                f"{base_url}/v1/voice/speak_stream",
                method="POST",
                headers={"X-Forwarded-For": "203.0.113.77"},
                payload={"prompt": "test", "play_audio": False},
            )
            c_403_b, _ = _http_req(
                f"{base_url}/v1/scheduler/status",
                method="GET",
                headers={"X-Forwarded-For": "203.0.113.77"},
            )
            assert c_403_a == 403 and c_403_b == 403, f"expected 403, got {c_403_a}, {c_403_b}"

            c_stat, r_stat = _http_req(f"{base_url}/v1/status")
            assert c_stat == 200 and "scheduler" in r_stat
            dump_str = json.dumps({"status": r_stat, "speak": resp_ss, "sched": r_sc}, ensure_ascii=False)
            assert PRIVATE_IP_RE.search(dump_str) is None, "private LAN IP leaked in telemetry"

            html_bytes = COCKPIT_HTML_PATH.read_bytes()
            html_txt = html_bytes.decode("utf-8")
            assert len(html_bytes) < 122 * 1024, f"ui_cockpit.html exceeded 122 KB: {len(html_bytes)}"
            assert "http://" not in html_txt and "https://" not in html_txt, "external URL literal found in ui_cockpit.html"
            for marker in ("v06-first-audio-badge", "v06-preempt-badge", "btn-v06-stream-test", "/v1/voice/speak_stream", "/v1/scheduler/status"):
                assert marker in html_txt, f"missing Cockpit v0.6 marker: {marker}"

            # Rapid 15-cycle streaming stability & zero active-utterance leak check
            gdi0, usr0 = _get_process_gui_handles()
            th0 = threading.active_count()
            for _ in range(15):
                ci, ri = _http_req(
                    f"{base_url}/v1/voice/speak_stream",
                    method="POST",
                    payload={"prompt": "SHORT_P0_URGENT", "play_audio": False, "emit_hud": False},
                )
                assert ci == 200 and ri["status"] == "ok"
            time.sleep(0.05)
            gdi1, usr1 = _get_process_gui_handles()
            th1 = threading.active_count()
            assert len(rt.voice_io._active_utterances) == 0, "leaked active utterance entry"
            assert (gdi1 - gdi0) <= 2 and (usr1 - usr0) <= 2, f"GUI handle leak: GDI {gdi0}->{gdi1}, USER {usr0}->{usr1}"
            assert (th1 - th0) <= 2, f"thread leak: {th0}->{th1}"

            checks["check5_security_cockpit_and_leaks"] = {
                "pass": True,
                "loopback_403_ok": True,
                "cockpit_bytes": len(html_bytes),
                "gdi_delta": gdi1 - gdi0,
                "user_delta": usr1 - usr0,
                "thread_delta": th1 - th0,
            }
            print(
                f"[PASS] Check 5: Loopback 403, Cockpit v0.6 ({len(html_bytes)/1024:.2f} KB < 122 KB, 0 CDN), "
                f"Zero-PII & 15-cycle zero-leak check",
                flush=True,
            )
        finally:
            srv.stop()
            rt.close()

    elapsed_s = round(time.perf_counter() - t0_all, 2)
    print(f"\n[OK] Stage-20 Suite #33 ALL 5/5 CHECKS PASSED in {elapsed_s:.2f} s", flush=True)
    return {"status": "PASS", "checks_passed": 5, "checks_total": 5, "elapsed_sec": elapsed_s, "checks": checks}


# ---------------------------------------------------------------------------
# Real 48 TOPS NPU Silent E2E Benchmark (--live-npu-bench, play_audio=False)
# ---------------------------------------------------------------------------

def run_live_npu_benchmark(*, out_json: Path = DEFAULT_BENCH_OUT_JSON) -> dict[str, Any]:
    """Run silent (`play_audio=False`, OneCore/Desktop voices only, 0 popups) 48 TOPS NPU benchmark."""
    from ek_cli import _create_core_and_backend
    from poc_b_socket.run_stage12_vocab_surgery_52k import _load_existing_stage8_cartridges_verified

    t0_all = time.perf_counter()
    print("\n================ STAGE-20 REAL 48 TOPS NPU LIVE BENCHMARK ================", flush=True)

    shelf_prod = REPO_ROOT / "runtime" / "mods_shelf"
    prod_gw_cfg = REPO_ROOT / "runtime" / "gateway_config.json"
    pre_gw_sha = hashlib.sha256(prod_gw_cfg.read_bytes()).hexdigest() if prod_gw_cfg.is_file() else ""
    pre_shelf_sha = _snapshot_dir_sha256(shelf_prod, OFFICIAL_SHELF_CARTRIDGE_DIRS)
    _, pre_s8_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
    assert len(pre_s8_sha) == 75 and len(pre_shelf_sha) == 51, (
        f"Unexpected cartridge counts: stage8={len(pre_s8_sha)}, shelf={len(pre_shelf_sha)}"
    )

    tts_pid_live: int | None = None
    bench_report: dict[str, Any] = {
        "stage": "Stage-20 (v0.6.0)",
        "play_audio": False,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    with tempfile.TemporaryDirectory(prefix="ek20_live_npu_") as tmp:
        td = Path(tmp)
        core, hal = _create_core_and_backend(
            core_url="http://127.0.0.1:8080/v1/chat/completions",
            core_profile="balanced",
            ov_device="NPU",
            ov_cache_dir=DEFAULT_OV_CACHE_DIR,
            ov_max_prompt_len=2048,
            use_triage_head="auto",
            enable_lora_slots=True,
            speculative_mode="auto",
            mod_shelf_dirs=[shelf_prod],
        )
        rt = ResidentKernelRuntime(
            core_adapter=core,
            hal_backend=hal,
            model_id="qwen3-1.7b-52k-triage-v2-int4-ov",
            core_profile="balanced",
            active_core_family="qwen3-1.7b-52k",
            mod_shelf_dirs=[shelf_prod],
            auto_recall_enabled=False,
            speculative_mode="auto",
            glossary_store_path=td / "dynamic_glossary.json",
        )
        # Mount Slot-A `persona_warm_partner` if available on shelf
        warm_partner_dir = shelf_prod / "persona_warm_partner.aimod"
        mounted_partner = False
        if warm_partner_dir.is_dir():
            try:
                rt.mount_mod(warm_partner_dir, activate=True)
                mounted_partner = True
            except Exception as exc:
                print(f"[WARN] Could not mount persona_warm_partner: {exc}", flush=True)

        srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
        base_url = srv.start_background()
        rss_after_load = _get_process_rss_mb()

        try:
            # Warm up WinRT TTS worker silently twice so cold JIT/voice init is excluded from warm runs
            for warm_i, warm_txt in enumerate(("準備完了だよ。", "了解しました、準備はバッチリだよ。")):
                c_warm_tts, r_warm_tts = _http_req(
                    f"{base_url}/v1/voice/tts/speak",
                    method="POST",
                    payload={
                        "text": warm_txt,
                        "lang": "ja",
                        "play_audio": False,
                        "emit_hud": False,
                    },
                )
                assert c_warm_tts == 200 and r_warm_tts["status"] == "ok"
                assert "cevio" not in str(r_warm_tts.get("voice_name", "")).lower(), f"CeVIO voice forbidden: {r_warm_tts}"
            tts_pid_live = rt.voice_io.tts_worker.worker_pid
            print(
                f"[WARMUP] TTS ready: voice={r_warm_tts['voice_name']} warm_tts_ms={r_warm_tts['tts_ms']} "
                f"pid={tts_pid_live} mounted_partner={mounted_partner} rss={rss_after_load} MB",
                flush=True,
            )

            # Warm up NPU streaming path once
            _http_req(
                f"{base_url}/v1/voice/speak_stream",
                method="POST",
                payload={
                    "prompt": "おはよう、今日もよろしくね。",
                    "system_prompt": "親しい相棒として自然な日本語で丁寧に3文で答えて。",
                    "max_new_tokens": 96,
                    "lang": "ja",
                    "play_audio": False,
                    "emit_hud": False,
                },
            )

            # -----------------------------------------------------------------
            # Bench 1: Sub-0.65s / >=2.2x Sentence-Streaming TTS vs Full-Wait Baseline (3 warm runs)
            # -----------------------------------------------------------------
            b1_prompts = [
                "今日は集中して開発を進めるつもりだよ。相棒として応援メッセージと集中を保つコツを、3つの文でしっかり詳しく話して。",
                "これから重い3Dゲームのボス戦に挑戦するよ。勝つための心構えと休憩の大切さを、3つの文でしっかり詳しく応援して。",
                "長い作業のあとにコーヒーを淹れて一息つく予定なんだ。リラックスする過ごし方と次の予定の立て方を、3つの文でしっかり優しく話して。",
            ]
            b1_runs: list[dict[str, Any]] = []
            for r_idx, prm in enumerate(b1_prompts):
                sse_th, sse_evs, _ = _start_sse_collector(base_url, max_events=12, timeout_sec=18.0)
                c1, r1 = _http_req(
                    f"{base_url}/v1/voice/speak_stream",
                    method="POST",
                    payload={
                        "prompt": prm,
                        "system_prompt": "親しい相棒として自然な日本語の話し言葉で、それぞれ十分な長さのある3〜4文で具体的に答えて。",
                        "max_new_tokens": 130,
                        "lang": "ja",
                        "priority": "p0",
                        "play_audio": False,
                        "emit_hud": True,
                    },
                )
                sse_th.join(timeout=4.0)
                assert c1 == 200 and r1["status"] == "ok", f"Bench1 run {r_idx} failed: {c1} {r1}"
                utt_evs = [
                    e for e in sse_evs
                    if e.get("event_type") == "tts_speech_chunk" and e.get("utterance_id") == r1["utterance_id"]
                ]
                assert len(utt_evs) == r1["chunks_count"] and len(utt_evs) >= 2, (
                    f"Bench1 run {r_idx} chunk count mismatch: sse={len(utt_evs)} resp={r1['chunks_count']} text={r1['full_text']!r}"
                )
                assert [e["chunk_index"] for e in utt_evs] == list(range(len(utt_evs)))
                assert utt_evs[-1]["is_final_chunk"] is True
                for ev in utt_evs:
                    am = ev.get("audio_meta") or {}
                    assert len(am.get("rms_envelope_50hz") or []) >= 4
                joined = "".join(e["committed_text"] for e in utt_evs).strip()
                norm_full = re.sub(r"\s+", "", r1["full_text"].strip())
                norm_join = re.sub(r"\s+", "", joined)
                assert norm_join == norm_full, f"dup/drop mismatch: {norm_join!r} != {norm_full!r}"
                assert SIMPLIFIED_CN_ONLY_RE.search(r1["full_text"]) is None, f"Simplified CN leak: {r1['full_text']!r}"

                b1_runs.append(
                    {
                        "run": r_idx + 1,
                        "utterance_id": r1["utterance_id"],
                        "ttft_ms": r1["ttft_ms"],
                        "first_chunk_text_ms": r1["first_chunk_text_ms"],
                        "first_audio_ready_ms": r1["first_audio_ready_ms"],
                        "total_generation_ms": r1["total_generation_ms"],
                        "total_wall_ms": r1["total_wall_ms"],
                        "speedup_vs_full_wait": r1["speedup_vs_full_wait"],
                        "chunks_count": r1["chunks_count"],
                        "tokens_generated": r1["tokens_generated"],
                        "throughput_tok_s": r1["throughput_tok_s"],
                        "enqueue_max_ms": r1["enqueue_max_ms"],
                        "full_text": r1["full_text"],
                        "chunk_texts": [e["committed_text"] for e in utt_evs],
                    }
                )
                print(
                    f"[BENCH-1 Run {r_idx+1}] TTFT={r1['ttft_ms']} ms | 1st-Chunk={r1['first_chunk_text_ms']} ms | "
                    f"1st-Audio={r1['first_audio_ready_ms']} ms vs FullGen={r1['total_generation_ms']} ms "
                    f"({r1['speedup_vs_full_wait']}x, {r1['chunks_count']} chunks, {r1['tokens_generated']} tok)",
                    flush=True,
                )

            mean_ttft = round(sum(x["ttft_ms"] for x in b1_runs) / len(b1_runs), 2)
            mean_first_audio = round(sum(x["first_audio_ready_ms"] for x in b1_runs) / len(b1_runs), 2)
            mean_full_gen = round(sum(x["total_generation_ms"] for x in b1_runs) / len(b1_runs), 2)
            mean_speedup = round(sum(x["speedup_vs_full_wait"] for x in b1_runs) / len(b1_runs), 2)
            bench_report["bench1_streaming_tts"] = {
                "runs": b1_runs,
                "mean_ttft_ms": mean_ttft,
                "mean_first_audio_ready_ms": mean_first_audio,
                "mean_total_generation_ms": mean_full_gen,
                "mean_speedup_vs_full_wait": mean_speedup,
                "sub_650ms_pass": mean_first_audio < 650.0,
                "speedup_ge_2_2x_pass": mean_speedup >= 2.2,
                "zero_duplicate_chars": True,
                "zero_simplified_cn": True,
            }
            print(
                f"[BENCH-1 SUMMARY] mean 1st-Audio={mean_first_audio} ms (target < 650 ms) | "
                f"mean FullGen={mean_full_gen} ms | speedup={mean_speedup}x (>= 2.2x)",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Bench 2: Live 48 TOPS NPU P2_BACKGROUND -> P0_REALTIME 1-Token Preemption
            # -----------------------------------------------------------------
            p2_live_holder: dict[str, Any] = {}

            def _run_live_p2() -> None:
                c, r = _http_req(
                    f"{base_url}/v1/voice/speak_stream",
                    method="POST",
                    payload={
                        "prompt": "量子コンピュータと古典コンピュータの違い、歴史、今後の応用分野について詳しく長文で解説してください。",
                        "system_prompt": "詳細な日本語で8文以上の長い解説を書いてください。",
                        "priority": "p2",
                        "max_new_tokens": 220,
                        "lang": "ja",
                        "play_audio": False,
                        "emit_hud": False,
                    },
                    timeout=90.0,
                )
                p2_live_holder["code"] = c
                p2_live_holder["resp"] = r

            th_p2 = threading.Thread(target=_run_live_p2, daemon=True)
            th_p2.start()

            # Wait until P2 has acquired NPU and passed prefill (~500 ms into decoding)
            t_wait0 = time.perf_counter()
            while (time.perf_counter() - t_wait0) < 10.0:
                _, sc_now = _http_req(f"{base_url}/v1/scheduler/status")
                if sc_now.get("busy") and sc_now.get("active_priority") == "p2":
                    break
                time.sleep(0.02)
            time.sleep(0.55)  # firmly inside token decoding past ~300 ms prefill

            t_p0_fire = time.perf_counter()
            c_p0_live, r_p0_live = _http_req(
                f"{base_url}/v1/voice/speak_stream",
                method="POST",
                headers={"X-Engram-Priority": "p0"},
                payload={
                    "prompt": "ねえ、今すぐ一言で『了解、切り替えたよ！』と元気に返事して。",
                    "system_prompt": "短く元気な日本語の話し言葉で1〜2文で答えて。",
                    "max_new_tokens": 48,
                    "lang": "ja",
                    "play_audio": False,
                    "emit_hud": False,
                },
                timeout=60.0,
            )
            p0_total_ms = round((time.perf_counter() - t_p0_fire) * 1000.0, 2)
            th_p2.join(timeout=15.0)

            _, sc_after = _http_req(f"{base_url}/v1/scheduler/status")
            lora_tel_b2 = core.lora_bridge.get_telemetry() if core.lora_bridge else {"compile_count": 1}
            rss_after_b2 = _get_process_rss_mb()

            assert p2_live_holder.get("code") == 200
            p2_r = p2_live_holder["resp"]
            assert p2_r["status"] == "preempted" and p2_r["preempted"] is True, f"P2 not preempted: {p2_r}"
            assert len(p2_r.get("partial_text") or "") > 0, f"P2 partial_text empty: {p2_r}"
            assert c_p0_live == 200 and r_p0_live["status"] == "ok" and len(r_p0_live["full_text"]) > 2
            assert lora_tel_b2["compile_count"] == 1, f"NPU recompiled! {lora_tel_b2}"

            preempt_ms = float(sc_after["last_preempt_latency_ms"])
            bench_report["bench2_p2_to_p0_preemption"] = {
                "preempt_latency_ms": preempt_ms,
                "preempt_lt_60ms_pass": preempt_ms < 60.0,
                "p2_status": p2_r["status"],
                "p2_preempted": p2_r["preempted"],
                "p2_tokens_before_preempt": p2_r["tokens_generated"],
                "p2_partial_text_preview": (p2_r.get("partial_text") or "")[:80],
                "p0_status": r_p0_live["status"],
                "p0_first_audio_ready_ms": r_p0_live["first_audio_ready_ms"],
                "p0_total_wall_ms": p0_total_ms,
                "p0_full_text": r_p0_live["full_text"],
                "compile_count": lora_tel_b2["compile_count"],
                "rss_before_mb": rss_after_load,
                "rss_after_mb": rss_after_b2,
                "rss_delta_mb": round(rss_after_b2 - rss_after_load, 2),
            }
            print(
                f"[BENCH-2 P2->P0] preempt_latency={preempt_ms:.2f} ms (target < 60 ms) | "
                f"P2 stopped at {p2_r['tokens_generated']} tok | P0 clean={r_p0_live['full_text']!r} | "
                f"compile_count={lora_tel_b2['compile_count']}",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Bench 3: Upstream-Coupled Barge-In Mid-Stream NPU Abort
            # -----------------------------------------------------------------
            b3_holder: dict[str, Any] = {}
            b3_stop_fired = threading.Event()
            b3_stop_resp: dict[str, Any] = {}

            def _on_b3_sse(ev: dict[str, Any]) -> None:
                if ev.get("event_type") == "tts_speech_chunk" and not b3_stop_fired.is_set():
                    b3_stop_fired.set()
                    cs, rs = _http_req(f"{base_url}/v1/voice/tts/stop", method="POST", payload={})
                    b3_stop_resp["code"] = cs
                    b3_stop_resp["resp"] = rs

            sse_b3_th, _, _ = _start_sse_collector(base_url, max_events=1, timeout_sec=15.0, on_event=_on_b3_sse, stop_on_final_chunk=False)

            def _run_b3() -> None:
                c, r = _http_req(
                    f"{base_url}/v1/voice/speak_stream",
                    method="POST",
                    payload={
                        "prompt": "太陽系の全惑星について、それぞれの特徴を順番に長く詳しく教えてください。",
                        "system_prompt": "最初の文に読点（、）を入れ、合計8文以上で詳しく説明してください。",
                        "priority": "p0",
                        "max_new_tokens": 200,
                        "lang": "ja",
                        "play_audio": False,
                        "emit_hud": True,
                    },
                    timeout=90.0,
                )
                b3_holder["code"] = c
                b3_holder["resp"] = r

            th_b3 = threading.Thread(target=_run_b3, daemon=True)
            th_b3.start()
            th_b3.join(timeout=30.0)
            sse_b3_th.join(timeout=3.0)

            assert b3_stop_fired.is_set(), "Bench3 chunk_0 SSE did not trigger Barge-In stop"
            b3_r = b3_holder["resp"]
            assert b3_holder["code"] == 200 and b3_r["barge_in_cancelled"] is True
            assert b3_r["tokens_generated"] < 80, f"Barge-In did not abort NPU early: {b3_r}"

            # Post-Barge-In clean recovery check
            c_rec, r_rec = _http_req(
                f"{base_url}/v1/voice/speak_stream",
                method="POST",
                payload={
                    "prompt": "ありがとう、正常に戻ったか1文で確認して。",
                    "system_prompt": "自然な日本語で1文だけ短く返答して。",
                    "max_new_tokens": 48,
                    "lang": "ja",
                    "play_audio": False,
                    "emit_hud": False,
                },
            )
            assert c_rec == 200 and r_rec["status"] == "ok" and len(r_rec["full_text"]) > 2
            lora_tel_b3 = core.lora_bridge.get_telemetry() if core.lora_bridge else {"compile_count": 1}
            assert lora_tel_b3["compile_count"] == 1

            bench_report["bench3_barge_in_npu_abort"] = {
                "barge_in_cancelled": b3_r["barge_in_cancelled"],
                "tokens_generated": b3_r["tokens_generated"],
                "max_new_tokens_budget": 200,
                "stopped_under_80_tok_pass": b3_r["tokens_generated"] < 80,
                "cancelled_utterances_count": b3_stop_resp.get("resp", {}).get("cancelled_utterances_count", 0),
                "post_recovery_ok": True,
                "post_recovery_text": r_rec["full_text"],
                "compile_count": lora_tel_b3["compile_count"],
            }
            print(
                f"[BENCH-3 Barge-In] NPU aborted cleanly at {b3_r['tokens_generated']}/200 tok | "
                f"post-recovery={r_rec['full_text']!r} | compile_count={lora_tel_b3['compile_count']}",
                flush=True,
            )

            # -----------------------------------------------------------------
            # Bench 4: 50-Cycle Handle / Thread / Worker Leak Audit
            # -----------------------------------------------------------------
            gdi0, usr0 = _get_process_gui_handles()
            th0 = threading.active_count()
            t_b4 = time.perf_counter()
            for i in range(50):
                # Silent warm TTS chunk + HUD SSE + periodic Barge-In stop cycle
                c_cy, r_cy = _http_req(
                    f"{base_url}/v1/voice/tts/speak",
                    method="POST",
                    payload={
                        "text": f"ストリーミング安定性チェック第{i+1}回です。",
                        "lang": "ja",
                        "play_audio": False,
                        "emit_hud": True,
                    },
                )
                assert c_cy == 200 and r_cy["status"] == "ok"
                if i % 10 == 9:
                    c_st, _ = _http_req(f"{base_url}/v1/voice/tts/stop", method="POST", payload={})
                    assert c_st == 200
            time.sleep(0.1)
            gdi1, usr1 = _get_process_gui_handles()
            th1 = threading.active_count()
            b4_ms = round((time.perf_counter() - t_b4) * 1000.0, 2)
            assert len(rt.voice_io._active_utterances) == 0
            assert (gdi1 - gdi0) <= 4 and (usr1 - usr0) <= 4, f"GUI leak: GDI {gdi0}->{gdi1}, USER {usr0}->{usr1}"
            assert (th1 - th0) <= 2, f"Thread leak: {th0}->{th1}"

            bench_report["bench4_50cycle_leak_audit"] = {
                "cycles": 50,
                "elapsed_ms": b4_ms,
                "gdi_before": gdi0,
                "gdi_after": gdi1,
                "gdi_delta": gdi1 - gdi0,
                "user_before": usr0,
                "user_after": usr1,
                "user_delta": usr1 - usr0,
                "threads_before": th0,
                "threads_after": th1,
                "threads_delta": th1 - th0,
                "active_utterances_remaining": len(rt.voice_io._active_utterances),
            }
            print(
                f"[BENCH-4 50-Cycle Audit] {b4_ms} ms | GDI delta={gdi1-gdi0} | USER delta={usr1-usr0} | "
                f"threads delta={th1-th0}",
                flush=True,
            )

        finally:
            srv.stop()
            rt.close()

    # Verify owned TTS worker PID terminated cleanly after close()
    time.sleep(0.35)
    tts_alive_after = _pid_is_alive(tts_pid_live)
    assert not tts_alive_after, f"TTS worker PID {tts_pid_live} leaked after close()!"

    # Verify 100% SHA-256 invariance of Stage-8 (75), official shelf (51), and gateway_config.json
    post_gw_sha = hashlib.sha256(prod_gw_cfg.read_bytes()).hexdigest() if prod_gw_cfg.is_file() else ""
    post_shelf_sha = _snapshot_dir_sha256(shelf_prod, OFFICIAL_SHELF_CARTRIDGE_DIRS)
    _, post_s8_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
    assert pre_gw_sha == post_gw_sha, "runtime/gateway_config.json was mutated!"
    assert pre_shelf_sha == post_shelf_sha, "runtime/mods_shelf/ .aimod files were mutated!"
    assert pre_s8_sha == post_s8_sha, "Stage-8 .aimod files were mutated!"

    bench_report["invariants"] = {
        "tts_worker_pid": tts_pid_live,
        "tts_worker_terminated_on_close": not tts_alive_after,
        "stage8_75_sha256_unchanged": True,
        "official_shelf_51_sha256_unchanged": True,
        "gateway_config_sha256_unchanged": True,
        "total_bench_sec": round(time.perf_counter() - t0_all, 2),
    }

    # Ensure zero private LAN IP in saved JSON report
    raw_json = json.dumps(bench_report, ensure_ascii=False, indent=2)
    assert PRIVATE_IP_RE.search(raw_json) is None, "Private LAN IP found in benchmark JSON!"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(raw_json, encoding="utf-8")
    print(f"\n[OK] Stage-20 Live 48 TOPS NPU Benchmark complete -> {out_json}", flush=True)
    return bench_report


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(description="Stage-20 Streaming TTS & NPU Preemption Verification")
    ap.add_argument("--self-check", action="store_true", help="Run fast deterministic 5-check CI suite (< 6 s)")
    ap.add_argument("--live-npu-bench", action="store_true", help="Run silent real 48 TOPS NPU E2E benchmark")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_BENCH_OUT_JSON, help="Output JSON path for live bench")
    args = ap.parse_args()

    if not args.self_check and not args.live_npu_bench:
        args.self_check = True

    if args.self_check:
        run_self_check()
    if args.live_npu_bench:
        run_live_npu_benchmark(out_json=args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
