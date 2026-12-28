"""Stage-19 Track 19-3: Unified Duplex Voice I/O Service (`/v1/voice/*`).

Orchestrates the end-to-end 0%-GPU sensory voice pipeline:
  Mic / WASAPI Loopback -> `FrameVADSegmenter` -> `WarmLocalSttWorker`
  -> Stage-17 48 TOPS NPU Translation (`/v1/translate/session` or `/v1/translate` + Dynamic Glossary)
  -> duplicate-free `tts_commit_delta` -> `WarmLocalTtsWorker` + 50 Hz 3D-Avatar Lip-Sync Envelope
  -> `HudEventBus` (`/v1/hud/events`, `event_type="tts_speech"`).

Guarantees:
  - `play_audio=False` by default in programmatic/CI calls (0 speaker noise, 0 disk WAV writes).
  - Strict zero-PII scrubbing on all transcripts, device labels, and HUD events.
  - Deterministic owned-PID shutdown of STT, TTS, and optional WASAPI loopback workers in `close()`.
"""

from __future__ import annotations

import base64
import queue
import threading
import time
from typing import Any, Callable, Mapping, Sequence

from poc_a_router.hud_event_bus import HudEventBus
from poc_a_router.setup_doctor import scrub_pii_obj, scrub_pii_text
from poc_a_router.voice_audio_vad import (
    FrameVADSegmenter,
    WasapiLoopbackCaptureStream,
    WinMMMicCaptureStream,
    list_audio_devices,
)
from poc_a_router.voice_stt_bridge import WarmLocalSttWorker
from poc_a_router.voice_tts_bridge import TtsPlaybackQueue, WarmLocalTtsWorker


class VoiceIOService:
    """Unified coordinator for local STT, sentence-streaming TTS, Lip-Sync HUD & opt-in live capture."""

    def __init__(
        self,
        *,
        hud_bus: HudEventBus | None = None,
        stt_worker: WarmLocalSttWorker | None = None,
        tts_worker: WarmLocalTtsWorker | None = None,
    ) -> None:
        self._hud_bus = hud_bus
        self._stt = stt_worker if stt_worker is not None else WarmLocalSttWorker()
        self._tts = tts_worker if tts_worker is not None else WarmLocalTtsWorker()
        self._playback = TtsPlaybackQueue(maxsize=32)

        # Active streaming utterance cancel registry (Stage-20 upstream-coupled Barge-In)
        self._utt_lock = threading.Lock()
        self._active_utterances: dict[str, threading.Event] = {}

        # Opt-in live capture state
        self._cap_lock = threading.RLock()
        self._capture_active: bool = False
        self._capture_source: str = "mic"
        self._capture_session_id: str = "voice_live"
        self._capture_stream: WinMMMicCaptureStream | WasapiLoopbackCaptureStream | None = None
        self._capture_vad: FrameVADSegmenter | None = None
        self._capture_seg_q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=16)
        self._capture_worker_th: threading.Thread | None = None
        self._capture_stop_ev = threading.Event()
        self._capture_segments_processed: int = 0
        self._capture_last_error: str | None = None
        self._closed: bool = False

    @property
    def stt_worker(self) -> WarmLocalSttWorker:
        return self._stt

    @property
    def tts_worker(self) -> WarmLocalTtsWorker:
        return self._tts

    @property
    def playback_queue(self) -> TtsPlaybackQueue:
        return self._playback

    def get_lightweight_status(self) -> dict[str, Any]:
        """Fast `< 0.1 ms` summary for `GET /v1/status` (never spawns background workers)."""
        with self._cap_lock:
            cap_active = self._capture_active
            cap_src = self._capture_source
        return {
            "stt_backend": self._stt.backend_name,
            "tts_backend": self._tts.backend_name,
            "capture_active": cap_active,
            "capture_source": cap_src,
            "tts_queue_depth": self._playback.queue_depth,
            "tts_muted": self._playback.muted,
            "stt_worker_pid": self._stt.worker_pid,
            "tts_worker_pid": self._tts.worker_pid,
        }

    def get_status(self, *, probe_voices: bool = False) -> dict[str, Any]:
        """Return detailed 0-PII voice engine & audio device topology for `GET /v1/voice/status`."""
        with self._cap_lock:
            cap_active = self._capture_active
            cap_src = self._capture_source
            cap_sess = self._capture_session_id
            cap_segs = self._capture_segments_processed
            cap_err = self._capture_last_error
        payload = {
            "status": "ok",
            "stt_backend": self._stt.backend_name,
            "tts_backend": self._tts.backend_name,
            "available_stt_langs": self._stt.available_languages,
            "available_tts_voices": self._tts.list_voices(ensure_started=probe_voices),
            "capture_active": cap_active,
            "capture_source": cap_src,
            "capture_session_id": cap_sess,
            "capture_segments_processed": cap_segs,
            "capture_last_error": cap_err,
            "tts_queue_depth": self._playback.queue_depth,
            "tts_playing": self._playback.is_playing,
            "tts_muted": self._playback.muted,
            "stt_worker_pid": self._stt.worker_pid,
            "tts_worker_pid": self._tts.worker_pid,
            "audio_devices": list_audio_devices(),
        }
        return scrub_pii_obj(payload)

    def transcribe_wav(self, *, audio_wav_base64: str, lang: str = "auto") -> dict[str, Any]:
        """Decode base64 WAV in memory and run warm local STT (`POST /v1/voice/stt/transcribe`)."""
        raw_b64 = str(audio_wav_base64 or "").strip()
        if not raw_b64:
            raise ValueError("Field 'audio_wav_base64' must be a non-empty base64 string")
        try:
            wav_bytes = base64.b64decode(raw_b64, validate=True)
        except Exception as exc:
            raise ValueError(f"Invalid base64 in 'audio_wav_base64': {exc}") from exc
        if len(wav_bytes) < 44:
            raise ValueError("Decoded WAV payload too small (< 44 bytes)")

        res = self._stt.transcribe_wav(wav_bytes, lang=lang)
        return {
            "status": "ok",
            "text": res["text"],
            "lang_used": res["lang_used"],
            "confidence": res["confidence"],
            "stt_ms": res["stt_ms"],
            "wall_ms": res["wall_ms"],
            "backend": res["backend"],
            "cold_start": res["cold_start"],
        }

    def speak_text(
        self,
        *,
        text: str,
        lang: str = "auto",
        voice_hint: str = "",
        rate: int = 0,
        play_audio: bool = False,
        include_wav_base64: bool = False,
        emit_hud: bool = True,
        persona_id: str = "",
        speaker_label: str = "",
        emotion_hint: str | None = None,
        style_mode: str = "literal_clean",
        source_text: str = "",
        region_tag: str = "bottom-center",
        ttl_ms: int = 8000,
        silent_hold_ms: int = 0,
    ) -> dict[str, Any]:
        """Synthesize text into in-memory PCM16 WAV + 50 Hz Lip-Sync envelope & emit HUD SSE."""
        clean_txt = scrub_pii_text(str(text or "").strip())
        if not clean_txt:
            raise ValueError("Field 'text' must be a non-empty string")

        syn = self._tts.synthesize_wav(
            clean_txt,
            lang=lang,
            voice_hint=voice_hint,
            rate=rate,
        )
        wav_bytes: bytes = syn["wav_bytes"]

        queued_for_playback = False
        if bool(play_audio) and not self._playback.muted:
            queued_for_playback = self._playback.enqueue(wav_bytes, silent_hold_ms=0)
        elif int(silent_hold_ms) > 0:
            queued_for_playback = self._playback.enqueue(wav_bytes, silent_hold_ms=int(silent_hold_ms))

        audio_meta = {
            "duration_ms": syn["duration_ms"],
            "voice_lang": syn["voice_lang"],
            "voice_name": syn["voice_name"],
            "sample_rate": syn["sample_rate"],
            "peak_dbfs": syn["peak_dbfs"],
            "active_ratio": syn["active_ratio"],
            "rms_envelope_50hz": syn["rms_envelope_50hz"],
            "viseme_peaks": syn["viseme_peaks"],
        }

        hud_event: dict[str, Any] | None = None
        if bool(emit_hud) and self._hud_bus is not None:
            hud_event = self._hud_bus.publish(
                event_type="tts_speech",
                region_tag=region_tag,
                speaker_label=speaker_label,
                source_text=source_text,
                committed_text=clean_txt,
                provisional_text="",
                tts_commit_delta=clean_txt,
                persona_id=persona_id,
                style_mode=style_mode,
                emotion_hint=emotion_hint,
                ttl_ms=max(int(ttl_ms), int(syn["duration_ms"]) + 2000),
                audio_meta=audio_meta,
            )

        out: dict[str, Any] = {
            "status": "ok",
            "text": clean_txt,
            "voice_name": syn["voice_name"],
            "voice_lang": syn["voice_lang"],
            "backend": syn["backend"],
            "duration_ms": syn["duration_ms"],
            "tts_ms": syn["tts_ms"],
            "wall_ms": syn["wall_ms"],
            "lipsync_ms": syn["lipsync_ms"],
            "cold_start": syn["cold_start"],
            "sample_rate": syn["sample_rate"],
            "wav_bytes_len": len(wav_bytes),
            "peak_dbfs": syn["peak_dbfs"],
            "active_ratio": syn["active_ratio"],
            "rms_envelope_50hz": syn["rms_envelope_50hz"],
            "viseme_peaks": syn["viseme_peaks"],
            "play_audio": bool(play_audio),
            "queued_for_playback": queued_for_playback,
            "tts_queue_depth": self._playback.queue_depth,
            "hud_event_id": hud_event["event_id"] if hud_event is not None else None,
            "hud_event": hud_event,
        }
        if bool(include_wav_base64):
            out["audio_wav_base64"] = base64.b64encode(wav_bytes).decode("ascii")
        return out

    def register_utterance(self, utterance_id: str, cancel_event: threading.Event) -> None:
        """Register an in-flight streaming utterance so `stop_tts()` aborts NPU decoding too."""
        with self._utt_lock:
            self._active_utterances[str(utterance_id)] = cancel_event

    def unregister_utterance(self, utterance_id: str) -> None:
        with self._utt_lock:
            self._active_utterances.pop(str(utterance_id), None)

    def cancel_active_utterances(self) -> list[str]:
        """Trip cancel flags on all active streaming utterances (1-token NPU Barge-In abort)."""
        with self._utt_lock:
            items = list(self._active_utterances.items())
        cancelled: list[str] = []
        for utt_id, ev in items:
            ev.set()
            cancelled.append(utt_id)
        return cancelled

    def synthesize_chunk_and_publish(
        self,
        *,
        utterance_id: str,
        chunk_index: int,
        is_final_chunk: bool,
        text: str,
        lang: str = "auto",
        voice_hint: str = "",
        rate: int = 0,
        play_audio: bool = False,
        emit_hud: bool = True,
        persona_id: str = "",
        speaker_label: str = "",
        emotion_hint: str | None = None,
        style_mode: str = "partner_stream",
        source_text: str = "",
        region_tag: str = "bottom-center",
        gaze_target_xy: Sequence[int] | None = None,
        ttl_ms: int = 8000,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Synthesize 1 streaming clause/sentence chunk + 50 Hz lip-sync and publish `tts_speech_chunk`."""
        clean_txt = scrub_pii_text(str(text or "").strip())
        if not clean_txt:
            return {
                "utterance_id": utterance_id,
                "chunk_index": int(chunk_index),
                "is_final_chunk": bool(is_final_chunk),
                "text": "",
                "skipped": True,
            }
        if cancel_event is not None and cancel_event.is_set():
            return {
                "utterance_id": utterance_id,
                "chunk_index": int(chunk_index),
                "is_final_chunk": bool(is_final_chunk),
                "text": clean_txt,
                "cancelled": True,
            }

        syn = self._tts.synthesize_wav(
            clean_txt,
            lang=lang,
            voice_hint=voice_hint,
            rate=rate,
        )
        wav_bytes: bytes = syn["wav_bytes"]

        if cancel_event is not None and cancel_event.is_set():
            return {
                "utterance_id": utterance_id,
                "chunk_index": int(chunk_index),
                "is_final_chunk": bool(is_final_chunk),
                "text": clean_txt,
                "cancelled": True,
            }

        queued_for_playback = False
        if bool(play_audio) and not self._playback.muted:
            queued_for_playback = self._playback.enqueue(wav_bytes, silent_hold_ms=0)

        audio_meta = {
            "duration_ms": syn["duration_ms"],
            "voice_lang": syn["voice_lang"],
            "voice_name": syn["voice_name"],
            "sample_rate": syn["sample_rate"],
            "peak_dbfs": syn["peak_dbfs"],
            "active_ratio": syn["active_ratio"],
            "rms_envelope_50hz": syn["rms_envelope_50hz"],
            "viseme_peaks": syn["viseme_peaks"],
        }

        hud_event: dict[str, Any] | None = None
        if bool(emit_hud) and self._hud_bus is not None:
            hud_event = self._hud_bus.publish(
                event_type="tts_speech_chunk",
                gaze_target_xy=gaze_target_xy,
                region_tag=region_tag,
                speaker_label=speaker_label,
                source_text=source_text,
                committed_text=clean_txt,
                provisional_text="",
                tts_commit_delta=clean_txt,
                persona_id=persona_id,
                style_mode=style_mode,
                emotion_hint=emotion_hint,
                ttl_ms=max(int(ttl_ms), int(syn["duration_ms"]) + 2000),
                audio_meta=audio_meta,
                utterance_id=utterance_id,
                chunk_index=int(chunk_index),
                is_final_chunk=bool(is_final_chunk),
            )

        return {
            "utterance_id": utterance_id,
            "chunk_index": int(chunk_index),
            "is_final_chunk": bool(is_final_chunk),
            "text": clean_txt,
            "voice_name": syn["voice_name"],
            "voice_lang": syn["voice_lang"],
            "backend": syn["backend"],
            "duration_ms": syn["duration_ms"],
            "tts_ms": syn["tts_ms"],
            "wall_ms": syn["wall_ms"],
            "lipsync_ms": syn["lipsync_ms"],
            "cold_start": syn["cold_start"],
            "sample_rate": syn["sample_rate"],
            "wav_bytes_len": len(wav_bytes),
            "peak_dbfs": syn["peak_dbfs"],
            "active_ratio": syn["active_ratio"],
            "rms_envelope_frames": len(syn["rms_envelope_50hz"]),
            "viseme_peaks_count": len(syn["viseme_peaks"]),
            "play_audio": bool(play_audio),
            "queued_for_playback": queued_for_playback,
            "hud_event_id": hud_event["event_id"] if hud_event is not None else None,
        }

    def stop_tts(self, *, set_muted: bool | None = None) -> dict[str, Any]:
        """Instant Barge-In: halt audio playback, flush TTS queue, AND abort active NPU utterances."""
        cancelled_utts = self.cancel_active_utterances()
        if set_muted is not None:
            flushed = self._playback.set_muted(bool(set_muted))
        else:
            flushed = self._playback.stop()
        return {
            "status": "ok",
            "flushed_items": flushed,
            "cancelled_utterances": cancelled_utts,
            "cancelled_utterances_count": len(cancelled_utts),
            "tts_queue_depth": self._playback.queue_depth,
            "tts_muted": self._playback.muted,
        }

    def duplex_step(
        self,
        body: Mapping[str, Any],
        *,
        translate_session_fn: Callable[[Mapping[str, Any]], dict[str, Any]],
        translate_oneshot_fn: Callable[[Mapping[str, Any]], dict[str, Any]],
        active_persona_id: str = "",
    ) -> dict[str, Any]:
        """Execute one Audio -> STT -> NPU Translation -> Zero-Duplicate TTS + Lip-Sync HUD step."""
        t0 = time.perf_counter()
        session_id = str(body.get("session_id") or "voice_default").strip() or "voice_default"
        mode = str(body.get("mode") or "session").strip().lower()
        if mode not in ("session", "oneshot"):
            raise ValueError("Field 'mode' must be 'session' or 'oneshot'")
        source_lang = str(body.get("source_lang") or "auto").strip().lower()
        target_lang = str(body.get("target_lang") or "ja").strip().lower()
        style_mode = str(body.get("style_mode") or "literal_clean").strip().lower()
        is_utterance_end = bool(body.get("is_utterance_end", True))
        reset = bool(body.get("reset", False))
        scopes = body.get("scopes")
        speak_tts = bool(body.get("speak_tts", True))
        play_audio = bool(body.get("play_audio", False))
        include_tts_wav_base64 = bool(body.get("include_tts_wav_base64", False))
        emit_hud = bool(body.get("emit_hud", True))
        speaker_label = str(body.get("speaker_label") or "").strip()
        emotion_hint = body.get("emotion_hint")
        voice_hint = str(body.get("voice_hint") or "")
        rate = int(body.get("rate", 0))
        max_new_tokens = int(body.get("max_new_tokens", 256))

        # 1. Acoustic STT or override text
        override_txt = body.get("override_stt_text")
        wav_b64 = body.get("audio_wav_base64")
        if override_txt is not None and str(override_txt).strip():
            stt_text = scrub_pii_text(str(override_txt).strip())
            stt_info: dict[str, Any] = {
                "status": "ok",
                "text": stt_text,
                "lang_used": source_lang,
                "confidence": 1.0,
                "stt_ms": 0.0,
                "wall_ms": 0.0,
                "backend": "override_text",
                "cold_start": False,
            }
        elif wav_b64 is not None and str(wav_b64).strip():
            stt_info = self.transcribe_wav(audio_wav_base64=str(wav_b64), lang=source_lang)
            stt_text = str(stt_info["text"]).strip()
        else:
            raise ValueError("Provide either 'audio_wav_base64' or 'override_stt_text'")

        if not stt_text:
            return {
                "status": "ok",
                "mode": mode,
                "style_mode": style_mode,
                "session_id": session_id,
                "stt": stt_info,
                "translation": None,
                "tts_commit_delta": "",
                "tts_spoken": False,
                "tts": None,
                "hud_event_id": None,
                "hud_event": None,
                "total_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 2. Stage-17 48 TOPS NPU Translation
        t_tr = time.perf_counter()
        if mode == "session":
            tr_res = translate_session_fn(
                {
                    "session_id": session_id,
                    "chunk_text": stt_text,
                    "source_lang": source_lang,
                    "target_lang": target_lang,
                    "scopes": scopes,
                    "is_utterance_end": is_utterance_end,
                    "reset": reset,
                    "max_new_tokens": max_new_tokens,
                    "emit_hud": False,
                    "priority": body.get("priority", "p0"),
                }
            )
            committed_text = str(tr_res.get("committed_text") or "")
            provisional_text = str(tr_res.get("provisional_text") or "")
            tts_commit_delta = str(tr_res.get("tts_commit_delta") or "").strip()
            src_display = str(tr_res.get("source_buffer") or stt_text)
        else:
            tr_res = translate_oneshot_fn(
                {
                    "text": stt_text,
                    "source_lang": source_lang,
                    "target_lang": target_lang,
                    "scopes": scopes,
                    "style_mode": style_mode,
                    "max_new_tokens": max_new_tokens,
                    "emit_hud": False,
                    "priority": body.get("priority", "p0"),
                }
            )
            committed_text = str(tr_res.get("translated_text") or "")
            provisional_text = ""
            tts_commit_delta = committed_text.strip()
            src_display = stt_text
        translate_ms = round((time.perf_counter() - t_tr) * 1000.0, 2)

        # 3. Duplicate-Free Sentence-Streaming TTS + 3D-Avatar Lip-Sync HUD Broadcast
        tts_res: dict[str, Any] | None = None
        hud_event: dict[str, Any] | None = None
        if speak_tts and tts_commit_delta:
            tts_res = self.speak_text(
                text=tts_commit_delta,
                lang=target_lang,
                voice_hint=voice_hint,
                rate=rate,
                play_audio=play_audio,
                include_wav_base64=include_tts_wav_base64,
                emit_hud=emit_hud,
                persona_id=active_persona_id,
                speaker_label=speaker_label or session_id,
                emotion_hint=emotion_hint,
                style_mode=style_mode,
                source_text=src_display,
            )
            hud_event = tts_res.get("hud_event")
        elif emit_hud and self._hud_bus is not None and (committed_text or provisional_text):
            hud_event = self._hud_bus.publish(
                event_type="live_caption",
                region_tag="bottom-center",
                speaker_label=speaker_label or session_id,
                source_text=src_display,
                committed_text=committed_text,
                provisional_text=provisional_text,
                tts_commit_delta="",
                persona_id=active_persona_id,
                style_mode=style_mode,
                emotion_hint=emotion_hint,
                ttl_ms=8000,
            )

        return {
            "status": "ok",
            "mode": mode,
            "style_mode": style_mode,
            "session_id": session_id,
            "stt": stt_info,
            "translation": tr_res,
            "committed_text": committed_text,
            "provisional_text": provisional_text,
            "tts_commit_delta": tts_commit_delta,
            "tts_spoken": tts_res is not None,
            "tts": tts_res,
            "translate_ms": translate_ms,
            "hud_event_id": hud_event["event_id"] if hud_event is not None else None,
            "hud_event": hud_event,
            "total_wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def start_capture(
        self,
        body: Mapping[str, Any],
        *,
        duplex_callback: Callable[[Mapping[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        """Start opt-in 0%-GPU Mic or WASAPI Loopback capture loop feeding `FrameVADSegmenter` -> `duplex_step`."""
        source = str(body.get("source") or "mic").strip().lower()
        if source not in ("mic", "loopback", "simulated"):
            raise ValueError("Field 'source' must be 'mic', 'loopback', or 'simulated'")
        session_id = str(body.get("session_id") or f"voice_{source}").strip() or "voice_live"
        source_lang = str(body.get("source_lang") or "auto").strip().lower()
        target_lang = str(body.get("target_lang") or "ja").strip().lower()
        style_mode = str(body.get("style_mode") or "literal_clean").strip().lower()
        speak_tts = bool(body.get("speak_tts", True))
        play_audio = bool(body.get("play_audio", False))
        emit_hud = bool(body.get("emit_hud", True))
        scopes = body.get("scopes")
        device_id = int(body.get("device_id", -1))

        with self._cap_lock:
            if self._capture_active:
                self.stop_capture()

            self._capture_stop_ev.clear()
            self._capture_segments_processed = 0
            self._capture_last_error = None
            self._capture_source = source
            self._capture_session_id = session_id
            vad = FrameVADSegmenter(
                partial_interval_ms=int(body.get("partial_interval_ms", 1400)),
                silence_end_ms=int(body.get("silence_end_ms", 550)),
            )
            self._capture_vad = vad

            # Clear stale queue entries
            while True:
                try:
                    self._capture_seg_q.get_nowait()
                except queue.Empty:
                    break

            def _on_frame(frame_i16: Any) -> None:
                if self._capture_stop_ev.is_set():
                    return
                for seg in vad.push_frame(frame_i16):
                    try:
                        self._capture_seg_q.put_nowait(seg)
                    except queue.Full:
                        try:
                            _ = self._capture_seg_q.get_nowait()
                        except queue.Empty:
                            pass
                        try:
                            self._capture_seg_q.put_nowait(seg)
                        except queue.Full:
                            pass

            def _consumer() -> None:
                while not self._capture_stop_ev.is_set():
                    try:
                        seg = self._capture_seg_q.get(timeout=0.25)
                    except queue.Empty:
                        continue
                    if seg is None:
                        break
                    try:
                        wav_b64 = base64.b64encode(seg["wav_bytes"]).decode("ascii")
                        duplex_callback(
                            {
                                "session_id": session_id,
                                "audio_wav_base64": wav_b64,
                                "source_lang": source_lang,
                                "target_lang": target_lang,
                                "style_mode": style_mode,
                                "mode": "session",
                                "is_utterance_end": bool(seg["is_utterance_end"]),
                                "scopes": scopes,
                                "speak_tts": speak_tts,
                                "play_audio": play_audio,
                                "emit_hud": emit_hud,
                            }
                        )
                        with self._cap_lock:
                            self._capture_segments_processed += 1
                    except Exception as exc:
                        with self._cap_lock:
                            self._capture_last_error = scrub_pii_text(str(exc))

            th = threading.Thread(target=_consumer, daemon=True, name="ek-voice-capture-consumer")
            th.start()
            self._capture_worker_th = th

            stream: WinMMMicCaptureStream | WasapiLoopbackCaptureStream | None = None
            if source == "mic":
                stream = WinMMMicCaptureStream(
                    on_frame=_on_frame,
                    device_id=(0xFFFFFFFF if device_id < 0 else device_id),
                )
                stream.start()
            elif source == "loopback":
                stream = WasapiLoopbackCaptureStream(on_frame=_on_frame)
                stream.start()
            self._capture_stream = stream
            self._capture_active = True

        return {
            "status": "ok",
            "capture_active": True,
            "source": source,
            "session_id": session_id,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "play_audio": play_audio,
        }

    def stop_capture(self) -> dict[str, Any]:
        """Stop any active Mic / WASAPI Loopback capture loop cleanly (0 orphan PIDs/handles)."""
        with self._cap_lock:
            self._capture_stop_ev.set()
            stream = self._capture_stream
            self._capture_stream = None
            th = self._capture_worker_th
            self._capture_worker_th = None
            self._capture_active = False
            segs = self._capture_segments_processed
        if stream is not None:
            try:
                stream.stop(timeout_sec=2.0)
            except Exception:
                pass
        try:
            self._capture_seg_q.put_nowait(None)
        except queue.Full:
            pass
        if th is not None and th.is_alive():
            th.join(timeout=2.0)
        return {
            "status": "ok",
            "capture_active": False,
            "segments_processed": segs,
        }

    def close(self) -> None:
        """Deterministically shut down capture, playback, and owned STT/TTS workers."""
        if self._closed:
            return
        self._closed = True
        try:
            self.cancel_active_utterances()
        except Exception:
            pass
        try:
            self.stop_capture()
        except Exception:
            pass
        try:
            self._playback.close()
        except Exception:
            pass
        try:
            self._stt.close()
        except Exception:
            pass
        try:
            self._tts.close()
        except Exception:
            pass
