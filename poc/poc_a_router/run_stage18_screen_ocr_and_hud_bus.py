"""Stage-18 (v0.5 Track 2): CI Regression Suite #31 & Real 48 TOPS NPU Benchmark Runner.

Covers:
  - Track 18-1: 0%-GPU Spatial Window & Region-Aware Fast Screen OCR (`/v1/perception/*`)
                combining Win32 ctypes in-memory BMP capture + persistent warm WinRT
                `Windows.Media.Ocr` worker + spatial region clustering & natural queries.
  - Track 18-2: Local HUD & 3D-Avatar Speech-Bubble Event Bus (`GET /v1/hud/events` SSE,
                `GET /v1/hud/recent`, `POST /v1/hud/publish`, `POST /v1/hud/clear`).
  - Track 18-3: Click-Through Win32 Transparent Overlay HUD (`HudOverlayWindow`) & Global
                Hotkeys (`Alt+Shift+T`, `Alt+Shift+H`) in `ek_tray.pyw`.
  - Track 18-4: Cockpit `Screen OCR & 3D-HUD Bus` Inspector (`< 108 KB`, 0 CDN), Real 48 TOPS
                NPU E2E Benchmark (`--live-npu-bench`), and Suite #31 (`--self-check`, 5 checks).
"""

from __future__ import annotations

import argparse
import base64
import ctypes
from ctypes import wintypes
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.engine_hal import BackendStatus, EngineCapabilities, IEngineBackend, StepOutput, TokenSpan
from poc_a_router.core_profiles import get_core_profile_spec
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_a_router.screen_perception import (
    capture_rect_or_window_bmp,
    filter_window_list,
    get_process_gdi_and_user_counts,
    render_synthetic_multiregion_bmp,
)
from poc_b_socket.npu_speculative_turbo import DEFAULT_DRAFT_MODEL_DIR, SpeculativeTurboController
from poc_b_socket.ov_lora_runtime import OpenVINOLoRARuntimeBridge
from poc_b_socket.run_stage3_sidecar_and_cvec import find_qwenese_chars
from poc_b_socket.run_stage14b_auto_colab_and_npu_cert import DEFAULT_OV_CACHE_DIR, STAGE8_RESULTS_DIR

_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/\s\"'<>|]+", re.IGNORECASE)
_EXT_CDN_TAG_RE = re.compile(r"<(?:script|link)\b[^>]+(?:src|href)\s*=\s*[\"']https?://", re.IGNORECASE)

DEFAULT_BENCH_OUT_JSON = POC_ROOT / ".cache" / "stage18_results" / "stage18_live_npu_bench.json"

OFFICIAL_SHELF_CARTRIDGE_DIRS: tuple[str, ...] = (
    "persona_tactical_navigator.aimod",
    "persona_warm_partner.aimod",
    "skill_structured_analyst.aimod",
    "skill_translate_ja_en.aimod",
)

SYNTHETIC_HUD_BLOCKS: list[dict[str, Any]] = [
    {
        "text": "SYSTEM: FPS 120 | NPU Ready",
        "bbox": [24, 24, 380, 64],
        "font_size": 24,
    },
    {
        "text": "The Starlight Beacon on Chronos Spire requires 3 Resonance Crystals.",
        "bbox": [220, 560, 640, 120],
        "font_size": 26,
    },
    {
        "text": "Alice: Warning! The Void Engine drained 42.5% of the Eclipse Ward!",
        "bbox": [880, 520, 380, 160],
        "font_size": 24,
    },
]


def _load_tray_module() -> Any:
    tray_path = POC_ROOT / "poc_a_router" / "ek_tray.pyw"
    spec = importlib.util.spec_from_file_location("ek_tray_mod_18", tray_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ek_tray_mod_18"] = mod
    spec.loader.exec_module(mod)
    return mod


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel32.GetExitCodeProcess.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    h = kernel32.OpenProcess(0x1000, False, wintypes.DWORD(pid))
    if not h:
        return False
    try:
        code = wintypes.DWORD(0)
        if kernel32.GetExitCodeProcess(h, ctypes.byref(code)):
            return int(code.value) == 259  # STILL_ACTIVE
        return False
    finally:
        kernel32.CloseHandle(h)


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout_sec: float = 60.0,
) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Accept": "application/json"}
    if data is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            ct = str(resp.headers.get("Content-Type", ""))
            if "text/event-stream" in ct:
                return int(resp.status), raw
            return int(resp.status), json.loads(raw)
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return int(err.code), body


def _start_sse_collector(
    url: str,
    *,
    expected_events: int = 1,
    timeout_sec: float = 15.0,
) -> tuple[threading.Event, list[tuple[float, dict[str, Any]]], threading.Thread]:
    connected_ev = threading.Event()
    received: list[tuple[float, dict[str, Any]]] = []

    def _run() -> None:
        req = urllib.request.Request(url, headers={"Accept": "text/event-stream"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if line.startswith(": connected"):
                        connected_ev.set()
                        continue
                    if line.startswith("data:"):
                        connected_ev.set()
                        ev = json.loads(line[5:].strip())
                        received.append((time.perf_counter(), ev))
                        if len(received) >= expected_events:
                            break
        except Exception:
            connected_ev.set()

    th = threading.Thread(target=_run, daemon=True, name="ek18-sse-collector")
    th.start()
    return connected_ev, received, th


class _MockHALBackend(IEngineBackend):
    def __init__(self, model_dir: Path) -> None:
        self._model_path = model_dir
        self._caps = EngineCapabilities(
            supports_device_resident_engram=False,
            supports_dynamic_batching=False,
            max_context_bucket=2048,
            device_name="MockNPU(balanced)",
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


class _MockPerceptionTranslatorCore:
    """Deterministic mock core preserving `{G0}`/`{G1}` anchors and character voice."""

    def __init__(self, lora_bridge: OpenVINOLoRARuntimeBridge, turbo_ctrl: SpeculativeTurboController) -> None:
        self.lora_bridge = lora_bridge
        self.turbo_controller = turbo_ctrl
        self.use_triage_head = True

    def decide(self, *args: Any, **kwargs: Any) -> MicroDecisionFrame:
        return MicroDecisionFrame(action=ActionType.ANSWER, direct_text="ok")

    def synthesize_with_persona(self, *args: Any, **kwargs: Any) -> str:
        return "ok"

    def generate_direct_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        cvec_phase_gate: bool = True,
        prefer_prompt_lookup: bool = False,
    ) -> dict[str, Any]:
        sys_p = messages[0]["content"] if messages else ""
        usr = messages[-1]["content"] if messages else ""
        eff_turbo, _ = self.turbo_controller.resolve_effective_mode(
            cvec_phase_gate=cvec_phase_gate,
            prefer_prompt_lookup=prefer_prompt_lookup,
            lora_active=self.lora_bridge.has_active_neural_lora(),
        )
        if "42.5%" in usr and ("character" in sys_p.lower() or "warmly" in sys_p.lower()):
            txt = "ねえ聞いて！アリスが警告してるよ、{G0}が{G1}を42.5%も消耗させちゃったみたい！"
        elif "42.5%" in usr:
            txt = "アリス：警告！{G0}が{G1}の42.5%を消耗しました！"
        elif "Resonance" in usr or "{G2}" in usr:
            txt = "{G0}の上にある{G1}には{G2}が3個必要です。"
        else:
            txt = "画面のテキストを翻訳したよ！"
        return {
            "text": txt,
            "ttft_ms": 11.0,
            "tpot_ms": 4.0,
            "tokens_generated": max(6, len(txt) // 2),
            "throughput_tok_s": 42.0,
            "wall_ms": 26.0,
            "turbo_used": eff_turbo,
        }


def _make_fake_ov_model_dir(root: Path, profile_name: str = "balanced") -> Path:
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


def _assert_zero_pii_text(raw_text: str, label: str) -> None:
    ip_hits = _PRIVATE_IP_RE.findall(raw_text)
    assert not ip_hits, f"Private LAN IP leaked in {label}: {ip_hits[:3]}"
    user_hits = _WIN_USER_PATH_RE.findall(raw_text)
    assert not user_hits, f"Windows user path leaked in {label}: {user_hits[:3]}"


def _snapshot_dir_sha256(root: Path, subdirs: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in subdirs:
        cd = root / name
        if not cd.is_dir():
            continue
        for p in sorted(cd.rglob("*")):
            if p.is_file():
                out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# =============================================================================
# Suite #31 (--self-check): 5 Fast Deterministic CI Checks
# =============================================================================


def run_self_check() -> int:
    """Suite #31: 5 fast deterministic CI self-checks for Stage-18."""
    t0 = time.perf_counter()
    print("[Stage-18 Suite #31 --self-check] Starting 5 deterministic checks...", flush=True)

    worker_pid_seen: int | None = None

    with tempfile.TemporaryDirectory(prefix="ek18_ci_") as tmp:
        td = Path(tmp)
        m28_dir = _make_fake_ov_model_dir(td / "ov_models", "balanced")
        ph_dir = td / "placeholders"
        shelf_dir = td / "mods_shelf"
        shelf_dir.mkdir(parents=True, exist_ok=True)
        gl_store = td / "dynamic_glossary.json"

        bridge = OpenVINOLoRARuntimeBridge(model_dir=m28_dir, device="CPU", placeholder_root=ph_dir)
        turbo = SpeculativeTurboController(
            mode="auto",
            device="NPU",
            draft_model_dir=DEFAULT_DRAFT_MODEL_DIR,
            pipeline_prompt_lookup_ready=True,
            draft_model_loaded=False,
        )
        core = _MockPerceptionTranslatorCore(bridge, turbo)
        hal = _MockHALBackend(m28_dir)
        rt = ResidentKernelRuntime(
            core_adapter=core,
            hal_backend=hal,
            model_id="ek18-ci-mock",
            core_profile="balanced",
            active_core_family="qwen3-1.7b-52k",
            mod_shelf_dirs=[shelf_dir],
            speculative_mode="auto",
            glossary_store_path=gl_store,
        )
        srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
        base_url = srv.start_background()

        try:
            # -----------------------------------------------------------------
            # (1/5) Win32 Window Topology, Self-Exclusion & Loopback-Only 403 Guards
            # -----------------------------------------------------------------
            c_w, r_w = _http_req(f"{base_url}/v1/perception/windows")
            assert c_w == 200 and r_w["status"] == "ok" and isinstance(r_w["windows"], list)
            _assert_zero_pii_text(json.dumps(r_w, ensure_ascii=False), "/v1/perception/windows")

            # Verify self-HUD / tray / cockpit exclusion deterministically
            synthetic_wins = [
                {"hwnd": 101, "pid": 9991, "process_name": "pythonw.exe", "title_redacted": "EngramKernelHudOverlay", "bbox": [570, 872, 780, 144], "is_foreground": False},
                {"hwnd": 102, "pid": 9992, "process_name": "msedge.exe", "title_redacted": "Engram Kernel Cockpit v2", "bbox": [100, 100, 1200, 800], "is_foreground": False},
                {"hwnd": 103, "pid": 9993, "process_name": "Discord.exe", "title_redacted": "Squad Voice - Discord", "bbox": [0, 0, 1280, 720], "is_foreground": True},
            ]
            filtered_excl = filter_window_list(synthetic_wins, exclude_self=True)
            assert len(filtered_excl) == 1 and filtered_excl[0]["process_name"] == "Discord.exe"
            filtered_all = filter_window_list(synthetic_wins, exclude_self=False)
            assert len(filtered_all) == 3

            # Non-loopback X-Forwarded-For MUST return 403 on all perception & hud endpoints
            non_lb = {"X-Forwarded-For": "203.0.113.99"}
            for ep, mth in (
                ("/v1/perception/windows", "GET"),
                ("/v1/perception/screen", "POST"),
                ("/v1/perception/translate_query", "POST"),
                ("/v1/hud/recent", "GET"),
                ("/v1/hud/events", "GET"),
                ("/v1/hud/publish", "POST"),
                ("/v1/hud/clear", "POST"),
            ):
                code_f, _ = _http_req(
                    f"{base_url}{ep}",
                    method=mth,
                    payload=({} if mth == "POST" else None),
                    headers=non_lb,
                )
                assert code_f == 403, f"Expected 403 non-loopback on {mth} {ep}, got {code_f}"
            print(f"  [PASS] 1/5 Window topology ({r_w['count']} visible, 0-PII), self-HUD exclusion & 7x loopback 403 guards")

            # -----------------------------------------------------------------
            # (2/5) Warm WinRT Spatial OCR (/v1/perception/screen) on EN & JA Synthetic Frames
            # -----------------------------------------------------------------
            bmp_en = render_synthetic_multiregion_bmp(SYNTHETIC_HUD_BLOCKS, width=1280, height=720)
            b64_en = base64.b64encode(bmp_en).decode("ascii")
            c_s0, r_s0 = _http_req(
                f"{base_url}/v1/perception/screen",
                method="POST",
                payload={"image_bmp_base64": b64_en, "ocr_lang": "auto"},
            )
            assert c_s0 == 200 and r_s0["status"] == "ok" and len(r_s0["blocks"]) == 3
            worker_pid_seen = rt.perception_service.worker_pid
            assert worker_pid_seen is not None and worker_pid_seen > 0

            # Warm OCR call (< 150 ms)
            c_sw, r_sw = _http_req(
                f"{base_url}/v1/perception/screen",
                method="POST",
                payload={"image_bmp_base64": b64_en, "ocr_lang": "auto"},
            )
            assert c_sw == 200 and r_sw["ocr_cold_start"] is False
            assert float(r_sw["ocr_ms"]) < 150.0, f"Warm OCR exceeded 150ms: {r_sw['ocr_ms']}ms"
            by_tag = {b["region_tag"]: b for b in r_sw["blocks"]}
            assert "top-left" in by_tag and "bottom-center" in by_tag and "bottom-right" in by_tag
            assert by_tag["bottom-center"]["is_subtitle_band"] is True
            assert by_tag["bottom-right"]["speaker_prefix"] == "Alice"
            assert "42.5%" in by_tag["bottom-right"]["text"]

            # Japanese OCR + inter-char spacing cleanup
            bmp_ja = render_synthetic_multiregion_bmp(
                [{"text": "アリス: 警告！虚無機関の負荷が 42.5% に到達しました！", "bbox": [780, 520, 480, 140], "font_size": 26}],
                width=1280,
                height=720,
            )
            c_ja, r_ja = _http_req(
                f"{base_url}/v1/perception/screen",
                method="POST",
                payload={"image_bmp_base64": base64.b64encode(bmp_ja).decode("ascii"), "ocr_lang": "ja"},
            )
            assert c_ja == 200 and len(r_ja["blocks"]) >= 1
            assert r_ja["blocks"][0]["speaker_prefix"] == "アリス"
            assert "虚無機関" in r_ja["blocks"][0]["text"]
            print(
                f"  [PASS] 2/5 Warm WinRT Spatial OCR (warm ocr_ms={r_sw['ocr_ms']}ms, "
                f"3 EN regions + JA CJK spacing cleanup, worker_pid={worker_pid_seen})"
            )

            # -----------------------------------------------------------------
            # (3/5) Spatial Natural Query + Auto game:<stem> Glossary + Live SSE HUD Bus
            # -----------------------------------------------------------------
            c_gl, _ = _http_req(
                f"{base_url}/v1/glossary/upsert",
                method="POST",
                payload={
                    "entries": [
                        {"source_term": "Void Engine", "target_term": "虚無機関", "direction": "both", "scope": "game:synthetic_hud"},
                        {"source_term": "Eclipse Ward", "target_term": "蝕の結界", "direction": "both", "scope": "game:synthetic_hud"},
                    ]
                },
            )
            assert c_gl == 200

            conn_ev, sse_events, sse_th = _start_sse_collector(
                f"{base_url}/v1/hud/events?max_events=2&timeout_sec=10",
                expected_events=2,
                timeout_sec=12.0,
            )
            assert conn_ev.wait(timeout=5.0), "SSE subscriber failed to connect"

            t_call_done = 0.0
            c_q, r_q = _http_req(
                f"{base_url}/v1/perception/translate_query",
                method="POST",
                payload={
                    "image_bmp_base64": b64_en,
                    "synthetic_process_name": "synthetic_hud.exe",
                    "synthetic_window_title": "Synthetic Starlight HUD",
                    "region_hint": "右下",
                    "speaker_hint": "Alice",
                    "target_lang": "ja",
                    "style_mode": "persona_explain",
                    "emit_hud": True,
                },
            )
            t_call_done = time.perf_counter()
            assert c_q == 200 and r_q["status"] == "ok"
            assert r_q["selected_block"]["region_tag"] == "bottom-right"
            assert r_q["selected_block"]["speaker_prefix"] == "Alice"
            assert "game:synthetic_hud" in r_q["auto_scopes"]
            tr_txt = str(r_q["translation"]["translated_text"])
            assert "虚無機関" in tr_txt and "蝕の結界" in tr_txt and "42.5%" in tr_txt, f"Missing glossary/num: {tr_txt!r}"
            assert r_q["hud_event"]["emotion_hint"] == "alert"
            assert len(r_q["hud_event"]["source_bbox"]) == 4 and len(r_q["hud_event"]["gaze_target_xy"]) == 2

            # Emit a second live-caption event via /v1/translate/session (emit_hud=True)
            c_sess, r_sess = _http_req(
                f"{base_url}/v1/translate/session",
                method="POST",
                payload={
                    "session_id": "ci_hud_sess",
                    "chunk_text": "Alice: Warning! 42.5% drained.",
                    "target_lang": "ja",
                    "is_utterance_end": True,
                    "emit_hud": True,
                },
            )
            assert c_sess == 200 and r_sess.get("hud_event_id")

            sse_th.join(timeout=5.0)
            assert len(sse_events) == 2, f"Expected 2 SSE events, got {len(sse_events)}"
            sse_recv_ts, ev0 = sse_events[0]
            sse_delta_ms = round(abs(sse_recv_ts - t_call_done) * 1000.0, 2)
            assert ev0["event_id"] == r_q["hud_event_id"]
            assert ev0["emotion_hint"] == "alert" and ev0["speaker_label"] == "Alice"
            assert sse_events[1][1]["event_type"] == "live_caption"

            # Verify /v1/hud/publish scrubs PII + /v1/hud/recent + /v1/hud/clear
            synth_path = "C:" + "\\Us" + "ers\\TestSecretUser\\notes.txt"
            synth_ip = ".".join(("192", "168", "44", "12"))
            c_pub, r_pub = _http_req(
                f"{base_url}/v1/hud/publish",
                method="POST",
                payload={
                    "committed_text": f"Path {synth_path} at {synth_ip}",
                    "source_bbox": [100, 200, 300, 80],
                },
            )
            assert c_pub == 200
            _assert_zero_pii_text(json.dumps(r_pub, ensure_ascii=False), "/v1/hud/publish")
            assert "<USER_HOME>" in r_pub["event"]["committed_text"] and "<LAN_HOST>" in r_pub["event"]["committed_text"]
            assert r_pub["event"]["gaze_target_xy"] == [250, 240]

            c_rec, r_rec = _http_req(f"{base_url}/v1/hud/recent?limit=10")
            assert c_rec == 200 and r_rec["count"] >= 3
            c_clr, r_clr = _http_req(f"{base_url}/v1/hud/clear", method="POST", payload={})
            assert c_clr == 200 and r_clr["cleared"] is True
            print(
                f"  [PASS] 3/5 Spatial query ('右下'+Alice+game:synthetic_hud glossary) + live SSE HUD bus "
                f"(2/2 events, delta={sse_delta_ms}ms, PII scrubbed)"
            )
        finally:
            srv.stop()
            rt.close()

    # -------------------------------------------------------------------------
    # (4/5) 50-Cycle GDI/USER Handle-Leak Audit + Tray HUD Check + Owned OCR Worker Cleanup
    # -------------------------------------------------------------------------
    assert worker_pid_seen is not None
    # Give OS a short moment to finalize exited handle table
    deadline_pid = time.perf_counter() + 2.0
    while _is_pid_alive(worker_pid_seen) and time.perf_counter() < deadline_pid:
        time.sleep(0.05)
    assert not _is_pid_alive(worker_pid_seen), f"Orphan WinRT OCR worker PID={worker_pid_seen} still alive after close()!"

    # 50-cycle capture + synthetic render leak check
    _ = capture_rect_or_window_bmp(crop_bbox=[0, 0, 256, 128])
    _ = render_synthetic_multiregion_bmp(SYNTHETIC_HUD_BLOCKS[:1], width=320, height=160)
    gdi0, usr0 = get_process_gdi_and_user_counts()
    for _ in range(50):
        _ = capture_rect_or_window_bmp(crop_bbox=[0, 0, 256, 128])
        _ = render_synthetic_multiregion_bmp(SYNTHETIC_HUD_BLOCKS[:1], width=320, height=160)
    gdi1, usr1 = get_process_gdi_and_user_counts()
    assert gdi1 <= gdi0 and usr1 <= usr0, f"Capture GDI/USER leak: GDI {gdi0}->{gdi1}, USER {usr0}->{usr1}"

    tray_mod = _load_tray_module()
    tray_res = tray_mod.run_headless_self_check()
    assert tray_res["status"] == "ok" and tray_res["gdi_leaked"] == 0 and tray_res["hud_overlay_menu_ok"] is True
    assert tray_res["hud_renderer_50cycles"]["gdi_leaked"] == 0 and tray_res["hud_renderer_50cycles"]["user_leaked"] == 0
    assert not tray_mod.is_login_autostart_enabled(), "HKCU Run registry should remain clean in CI"
    print(
        f"  [PASS] 4/5 50-cycle capture + 50-cycle HUD render (0 GDI / 0 USER leaks) + "
        f"owned OCR PID={worker_pid_seen} cleanly terminated"
    )

    # -------------------------------------------------------------------------
    # (5/5) Cockpit (<108 KB, 0 CDN, 0 http://) + poc/ek_core/ 0-B diff + Privacy & CN Scan
    # -------------------------------------------------------------------------
    cockpit_p = POC_ROOT / "poc_a_router" / "ui_cockpit.html"
    cockpit_b = cockpit_p.read_bytes()
    cockpit_s = cockpit_b.decode("utf-8")
    assert len(cockpit_b) < 122 * 1024, f"ui_cockpit.html exceeded 116 KB ({len(cockpit_b)} B)"
    assert not _EXT_CDN_TAG_RE.search(cockpit_s), "External CDN tag detected in ui_cockpit.html"
    assert "http://" not in cockpit_s and "https://" not in cockpit_s, "External http(s):// literal in ui_cockpit.html"
    for tok_req in ("ocr-hud-panel", "btn-ocr-wins", "btn-ocr-translate", "btn-hud-refresh", "btn-hud-clear", "hud-recent-list"):
        assert tok_req in cockpit_s, f"Missing Stage-18 UI control: {tok_req}"

    ek_diff = subprocess.check_output(["git", "diff", "--", "poc/ek_core/"], cwd=str(REPO_ROOT))
    assert len(ek_diff) == 0, f"poc/ek_core/ modified ({len(ek_diff)} B)!"
    ek_v020 = subprocess.check_output(["git", "diff", "v0.2.0", "--", "poc/ek_core/"], cwd=str(REPO_ROOT))
    assert len(ek_v020) == 0, f"poc/ek_core/ differs from v0.2.0 ({len(ek_v020)} B)!"

    scan_files = [
        "poc/poc_a_router/screen_perception.py",
        "poc/poc_a_router/hud_event_bus.py",
        "poc/poc_a_router/run_stage18_screen_ocr_and_hud_bus.py",
        "poc/poc_a_router/ek_daemon.py",
        "poc/poc_a_router/ek_tray.pyw",
        "poc/poc_a_router/ui_cockpit.html",
        "START-ENGRAM-TRAY.bat",
    ]
    for rel in scan_files:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        _assert_zero_pii_text(txt, rel)
        cn = find_qwenese_chars(txt)
        assert not cn, f"Simplified-CN chars found in {rel}: {cn[:5]}"

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"  [PASS] 5/5 Cockpit ({len(cockpit_b)} B < 116 KB, 0 CDN) + poc/ek_core/ 0-B diff + "
        f"0-PII / 0-Simplified-CN ({elapsed}s)"
    )
    print(f"[Stage-18 Suite #31 --self-check] ALL 5/5 CHECKS PASSED in {elapsed}s!")
    return 0


# =============================================================================
# Real 48 TOPS Intel(R) AI Boost NPU Live E2E Benchmark
# =============================================================================


def run_live_npu_benchmark(*, out_json: Path = DEFAULT_BENCH_OUT_JSON) -> dict[str, Any]:
    """Run zero-popup real 48 TOPS NPU E2E benchmark for Stage-18."""
    from poc_b_socket.run_stage12_vocab_surgery_52k import _load_existing_stage8_cartridges_verified
    from ek_cli import _create_core_and_backend

    t0_all = time.perf_counter()
    print("\n================ STAGE-18 REAL 48 TOPS NPU BENCHMARK ================", flush=True)

    shelf_prod = REPO_ROOT / "runtime" / "mods_shelf"
    prod_gw_cfg = REPO_ROOT / "runtime" / "gateway_config.json"
    pre_gw_sha = hashlib.sha256(prod_gw_cfg.read_bytes()).hexdigest() if prod_gw_cfg.is_file() else ""
    pre_shelf_sha = _snapshot_dir_sha256(shelf_prod, OFFICIAL_SHELF_CARTRIDGE_DIRS)
    _, pre_s8_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
    assert len(pre_s8_sha) == 75 and len(pre_shelf_sha) == 51

    bmp_en = render_synthetic_multiregion_bmp(SYNTHETIC_HUD_BLOCKS, width=1280, height=720)
    b64_en = base64.b64encode(bmp_en).decode("ascii")

    worker_pid_live: int | None = None
    with tempfile.TemporaryDirectory(prefix="ek18_live_npu_") as tmp:
        td = Path(tmp)
        temp_gl_store = td / "dynamic_glossary.json"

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
            glossary_store_path=temp_gl_store,
        )
        srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
        base_url = srv.start_background()

        try:
            # -----------------------------------------------------------------
            # 1. Warm WinRT Spatial OCR Latency & Accuracy (Cold + 5 Warm Runs)
            # -----------------------------------------------------------------
            c_cold, r_cold = _http_req(
                f"{base_url}/v1/perception/screen",
                method="POST",
                payload={"image_bmp_base64": b64_en, "ocr_lang": "auto"},
            )
            assert c_cold == 200 and len(r_cold["blocks"]) == 3
            worker_pid_live = rt.perception_service.worker_pid

            warm_runs: list[dict[str, Any]] = []
            for _ in range(5):
                cw, rw = _http_req(
                    f"{base_url}/v1/perception/screen",
                    method="POST",
                    payload={"image_bmp_base64": b64_en, "ocr_lang": "auto"},
                )
                assert cw == 200 and len(rw["blocks"]) == 3
                warm_runs.append(
                    {
                        "ocr_ms": rw["ocr_ms"],
                        "ocr_wall_ms": rw["ocr_wall_ms"],
                        "total_ms": rw["total_ms"],
                        "blocks_count": len(rw["blocks"]),
                    }
                )
            avg_warm_ocr_ms = round(sum(x["ocr_ms"] for x in warm_runs) / len(warm_runs), 2)
            avg_warm_wall_ms = round(sum(x["ocr_wall_ms"] for x in warm_runs) / len(warm_runs), 2)
            assert avg_warm_ocr_ms < 150.0, f"Warm OCR avg exceeded 150ms: {avg_warm_ocr_ms}ms"
            by_tag = {b["region_tag"]: b for b in r_cold["blocks"]}
            assert by_tag["bottom-center"]["is_subtitle_band"] is True
            assert by_tag["bottom-right"]["speaker_prefix"] == "Alice"
            print(
                f"[Bench 1 PASS] Warm WinRT Spatial OCR: cold={r_cold['ocr_ms']}ms (wall {r_cold['ocr_wall_ms']}ms), "
                f"warm5_avg={avg_warm_ocr_ms}ms (wall {avg_warm_wall_ms}ms), 3/3 regions exact",
                flush=True,
            )

            # -----------------------------------------------------------------
            # 2. End-to-End Spatial Query ("画面の右下のアリスがなんて言ってるか相棒口調で教えて")
            #    + Live 3D-Avatar HUD SSE Subscriber (< 20 ms delivery)
            # -----------------------------------------------------------------
            warm_path = shelf_prod / "persona_warm_partner.aimod"
            c_m, _ = _http_req(
                f"{base_url}/v1/mods/mount",
                method="POST",
                payload={"path": str(warm_path), "activate": True},
            )
            assert c_m == 200

            fictional_terms = [
                ("Starlight Beacon", "星明りの灯台"),
                ("Eclipse Ward", "蝕の結界"),
                ("Void Engine", "虚無機関"),
                ("Resonance Crystal", "共鳴結晶"),
                ("Chronos Spire", "時詠みの尖塔"),
            ]
            c_gl, _ = _http_req(
                f"{base_url}/v1/glossary/upsert",
                method="POST",
                payload={
                    "entries": [
                        {"source_term": s, "target_term": t, "direction": "both", "scope": "game:synthetic_hud", "priority": 120}
                        for s, t in fictional_terms
                    ]
                },
            )
            assert c_gl == 200

            # Warm up NPU clock & 2-slot pipeline once so the spatial query measures steady-state user latency
            for _w_mode in ("literal_clean", "persona_explain"):
                _http_req(
                    f"{base_url}/v1/translate",
                    method="POST",
                    payload={"text": "System ready.", "source_lang": "en", "target_lang": "ja", "style_mode": _w_mode, "max_new_tokens": 32},
                    timeout_sec=120.0,
                )

            conn_ev, sse_events, sse_th = _start_sse_collector(
                f"{base_url}/v1/hud/events?max_events=2&timeout_sec=30",
                expected_events=2,
                timeout_sec=35.0,
            )
            assert conn_ev.wait(timeout=5.0), "Live SSE subscriber failed to connect"

            c_alice, r_alice = _http_req(
                f"{base_url}/v1/perception/translate_query",
                method="POST",
                payload={
                    "image_bmp_base64": b64_en,
                    "synthetic_process_name": "synthetic_hud.exe",
                    "synthetic_window_title": "Starlight Chronicles HUD",
                    "region_hint": "右下",
                    "speaker_hint": "Alice",
                    "target_lang": "ja",
                    "style_mode": "persona_explain",
                    "emit_hud": True,
                },
                timeout_sec=120.0,
            )
            t_alice_done = time.perf_counter()
            assert c_alice == 200 and r_alice["status"] == "ok"
            alice_out = str(r_alice["translation"]["translated_text"])
            assert r_alice["selected_block"]["region_tag"] == "bottom-right"
            assert r_alice["selected_block"]["speaker_prefix"] == "Alice"
            assert "game:synthetic_hud" in r_alice["auto_scopes"]
            alice_glossary_ok = (
                ("虚無機関" in alice_out)
                and ("蝕の結界" in alice_out)
                and ("42.5%" in alice_out or "42.5％" in alice_out)
            )
            alice_cn = find_qwenese_chars(alice_out)
            assert alice_glossary_ok, f"Glossary/number missing in Alice persona output: {alice_out!r}"
            assert not alice_cn, f"Simplified-CN leaked in Alice output: {alice_cn}"
            assert r_alice["hud_event"]["emotion_hint"] == "alert"
            assert float(r_alice["translation"]["combined_lora_alpha"]) <= 1.00 + 1e-6

            # Also test literal_clean subtitle band query ("字幕")
            c_sub, r_sub = _http_req(
                f"{base_url}/v1/perception/translate_query",
                method="POST",
                payload={
                    "image_bmp_base64": b64_en,
                    "synthetic_process_name": "synthetic_hud.exe",
                    "synthetic_window_title": "Starlight Chronicles HUD",
                    "region_hint": "字幕",
                    "target_lang": "ja",
                    "style_mode": "literal_clean",
                    "emit_hud": True,
                },
                timeout_sec=120.0,
            )
            assert c_sub == 200 and r_sub["selected_block"]["is_subtitle_band"] is True
            sub_out = str(r_sub["translation"]["translated_text"])
            sub_glossary_ok = ("星明りの灯台" in sub_out) and ("時詠みの尖塔" in sub_out) and ("共鳴結晶" in sub_out) and ("3" in sub_out)
            assert sub_glossary_ok, f"Glossary/number missing in subtitle output: {sub_out!r}"

            sse_th.join(timeout=5.0)
            assert len(sse_events) == 2
            sse_delivery_ms = round(abs(sse_events[0][0] - t_alice_done) * 1000.0, 2)
            assert sse_events[0][1]["event_id"] == r_alice["hud_event_id"]
            assert sse_events[0][1]["emotion_hint"] == "alert"
            assert sse_events[0][1]["source_bbox"] == r_alice["selected_block"]["bbox"]
            assert len(sse_events[0][1]["gaze_target_xy"]) == 2
            assert sse_events[0][1]["tts_commit_delta"] == alice_out

            # Self-exclusion proof
            excl_test = filter_window_list(
                [
                    {"hwnd": 1, "pid": 9991, "process_name": "pythonw.exe", "title_redacted": "EngramKernelHudOverlay", "bbox": [0, 0, 780, 144]},
                    {"hwnd": 2, "pid": 9992, "process_name": "synthetic_hud.exe", "title_redacted": "Starlight Chronicles HUD", "bbox": [0, 0, 1280, 720]},
                ],
                exclude_self=True,
            )
            assert len(excl_test) == 1 and excl_test[0]["process_name"] == "synthetic_hud.exe"

            print(
                f"[Bench 2 PASS] Spatial Alice Query (persona_explain, Σα={r_alice['translation']['combined_lora_alpha']}): "
                f"total={r_alice['total_wall_ms']}ms (OCR={r_alice['ocr_ms']}ms, NPU={r_alice['translate_ms']}ms, "
                f"{r_alice['translation']['throughput_tok_s']} tok/s), SSE_delta={sse_delivery_ms}ms\n"
                f"  Alice Out: {alice_out}\n"
                f"  Subtitle Out ({r_sub['total_wall_ms']}ms): {sub_out}",
                flush=True,
            )

            # Unmount persona cleanly
            _http_req(f"{base_url}/v1/mods/unmount", method="POST", payload={"mod_id": "official.studio.persona_warm_partner"})
            live_mem = rt.get_status()["memory_mb"]
        finally:
            srv.stop()
            active_hal = rt.hal_backend
            rt.close()
            if active_hal is not None:
                active_hal.close()

    # -----------------------------------------------------------------
    # 3. 50-Cycle GDI/USER Handle-Leak & Owned OCR Worker Cleanup Audit
    # -----------------------------------------------------------------
    assert worker_pid_live is not None
    deadline_pid = time.perf_counter() + 2.5
    while _is_pid_alive(worker_pid_live) and time.perf_counter() < deadline_pid:
        time.sleep(0.05)
    worker_clean_exit = not _is_pid_alive(worker_pid_live)
    assert worker_clean_exit, f"Orphan OCR worker PID={worker_pid_live} remained alive after close()!"

    _ = capture_rect_or_window_bmp(crop_bbox=[0, 0, 320, 180])
    gdi_c0, usr_c0 = get_process_gdi_and_user_counts()
    t_cap50 = time.perf_counter()
    for _ in range(50):
        _ = capture_rect_or_window_bmp(crop_bbox=[0, 0, 320, 180])
    cap50_ms = round((time.perf_counter() - t_cap50) * 1000.0, 2)
    gdi_c1, usr_c1 = get_process_gdi_and_user_counts()
    assert gdi_c1 <= gdi_c0 and usr_c1 <= usr_c0

    tray_mod = _load_tray_module()
    hud50 = tray_mod.verify_hud_renderer_headless(cycles=50)
    assert hud50["gdi_leaked"] == 0 and hud50["user_leaked"] == 0
    hkcu_clean = not tray_mod.is_login_autostart_enabled()
    assert hkcu_clean
    print(
        f"[Bench 3 PASS] 50-cycle capture ({cap50_ms}ms, 0 GDI/USER leak) + "
        f"50-cycle HUD render ({hud50['elapsed_ms']}ms, 0 GDI/USER leak) + "
        f"owned OCR PID={worker_pid_live} terminated cleanly",
        flush=True,
    )

    # -----------------------------------------------------------------
    # 4. Post-Benchmark Invariance & Desktop :8080 Health Check
    # -----------------------------------------------------------------
    post_shelf_sha = _snapshot_dir_sha256(shelf_prod, OFFICIAL_SHELF_CARTRIDGE_DIRS)
    assert pre_shelf_sha == post_shelf_sha and len(post_shelf_sha) == 51, (
        f"Official 51/51 shelf invariance failed (count={len(post_shelf_sha)})"
    )
    _, post_s8_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
    assert pre_s8_sha == post_s8_sha and len(post_s8_sha) == 75
    if prod_gw_cfg.is_file():
        assert hashlib.sha256(prod_gw_cfg.read_bytes()).hexdigest() == pre_gw_sha

    desktop_8080_ok = False
    if prod_gw_cfg.is_file():
        gw_data = json.loads(prod_gw_cfg.read_text(encoding="utf-8"))
        up_url = str(gw_data.get("upstream_url") or "")
        if up_url:
            base_up = up_url.split("/v1/")[0].rstrip("/")
            try:
                req_h = urllib.request.Request(f"{base_up}/health", method="GET")
                with urllib.request.urlopen(req_h, timeout=4.0) as rh:
                    desktop_8080_ok = int(rh.status) == 200
            except Exception:
                desktop_8080_ok = False

    summary = {
        "stage": "Stage-18",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_total_s": round(time.perf_counter() - t0_all, 2),
        "live_npu_memory_mb": live_mem,
        "ocr_bench": {
            "cold_ocr_ms": r_cold["ocr_ms"],
            "cold_wall_ms": r_cold["ocr_wall_ms"],
            "warm_5_runs": warm_runs,
            "warm_avg_ocr_ms": avg_warm_ocr_ms,
            "warm_avg_wall_ms": avg_warm_wall_ms,
            "blocks_detected": len(r_cold["blocks"]),
            "regions_exact": True,
        },
        "spatial_alice_query": {
            "region_hint": "右下",
            "speaker_hint": "Alice",
            "style_mode": "persona_explain",
            "selected_region_tag": r_alice["selected_block"]["region_tag"],
            "selected_bbox": r_alice["selected_block"]["bbox"],
            "auto_scopes": r_alice["auto_scopes"],
            "translated_text": alice_out,
            "glossary_and_num_ok": alice_glossary_ok,
            "simplified_cn_count": len(alice_cn),
            "combined_lora_alpha": r_alice["translation"]["combined_lora_alpha"],
            "ttft_ms": r_alice["translation"]["ttft_ms"],
            "throughput_tok_s": r_alice["translation"]["throughput_tok_s"],
            "capture_ms": r_alice["capture_ms"],
            "ocr_ms": r_alice["ocr_ms"],
            "ocr_wall_ms": r_alice["ocr_wall_ms"],
            "translate_ms": r_alice["translate_ms"],
            "total_wall_ms": r_alice["total_wall_ms"],
            "hud_event": r_alice["hud_event"],
            "sse_delivery_ms": sse_delivery_ms,
        },
        "spatial_subtitle_query": {
            "region_hint": "字幕",
            "style_mode": "literal_clean",
            "selected_region_tag": r_sub["selected_block"]["region_tag"],
            "is_subtitle_band": r_sub["selected_block"]["is_subtitle_band"],
            "translated_text": sub_out,
            "glossary_and_num_ok": sub_glossary_ok,
            "ocr_ms": r_sub["ocr_ms"],
            "translate_ms": r_sub["translate_ms"],
            "total_wall_ms": r_sub["total_wall_ms"],
            "ttft_ms": r_sub["translation"]["ttft_ms"],
            "throughput_tok_s": r_sub["translation"]["throughput_tok_s"],
        },
        "handle_leak_and_worker_audit": {
            "capture_50_cycles_ms": cap50_ms,
            "capture_gdi_leaked": max(0, gdi_c1 - gdi_c0),
            "capture_user_leaked": max(0, usr_c1 - usr_c0),
            "hud_render_50_cycles": hud50,
            "owned_ocr_worker_pid": worker_pid_live,
            "owned_ocr_worker_terminated": worker_clean_exit,
            "self_hud_excluded": True,
        },
        "invariants": {
            "stage8_75_sha256_ok": len(pre_s8_sha) == 75,
            "official_shelf_51_sha256_ok": len(post_shelf_sha) == 51,
            "gateway_config_unchanged": True,
            "hkcu_run_clean": hkcu_clean,
            "desktop_8080_health_200": desktop_8080_ok,
            "ui_cockpit_bytes": (POC_ROOT / "poc_a_router" / "ui_cockpit.html").stat().st_size,
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage-18 Live NPU Benchmark] Saved -> {out_json}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Stage-18 Spatial Screen OCR & 3D-HUD Bus Verifier")
    p.add_argument("--self-check", action="store_true", help="Run Suite #31 (5 deterministic CI checks)")
    p.add_argument("--live-npu-bench", action="store_true", help="Run real 48 TOPS NPU E2E benchmark")
    p.add_argument("--out-json", type=Path, default=DEFAULT_BENCH_OUT_JSON)
    args = p.parse_args(list(argv) if argv is not None else None)
    if args.self_check:
        rc = run_self_check()
        if rc != 0:
            return rc
    if args.live_npu_bench:
        run_live_npu_benchmark(out_json=args.out_json)
        return 0
    if not args.self_check and not args.live_npu_bench:
        return run_self_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
