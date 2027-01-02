"""Stage-18 Track 18-2: Local HUD & 3D-Avatar Speech-Bubble Event Bus (`/v1/hud/*`).

Provides a zero-dependency, thread-safe, multi-subscriber pub/sub event bus that streams
standardized, zero-PII `HudOverlayEvent` packets over Server-Sent Events (`GET /v1/hud/events`).

Designed for both:
  1. The built-in click-through Win32 transparent overlay HUD in `ek_tray.pyw`, and
  2. Future 3D VRM avatar overlays (carrying `source_bbox`, `gaze_target_xy`, `speaker_label`,
     `committed_text`, `provisional_text`, `tts_commit_delta`, `persona_id`, and `emotion_hint`).
"""

from __future__ import annotations

import queue
import re
import threading
import time
from collections import deque
from typing import Any, Mapping, Sequence

from poc_a_router.pii_scrubber import Tier3PIIScrubber
from poc_a_router.setup_doctor import scrub_pii_obj

_HUD_TIER3_SCRUBBER = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")


def _scrub_hud_obj(obj: Any) -> Any:
    """Apply scrub_pii_obj first (<USER_HOME>/<LAN_HOST>), then Tier3PIIScrubber (secrets/Unix paths/Tailscale/email)."""
    if isinstance(obj, str):
        base = scrub_pii_obj(obj)
        t3, _ = _HUD_TIER3_SCRUBBER.scrub_text(str(base))
        return t3
    if isinstance(obj, dict):
        return {str(k): _scrub_hud_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_hud_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return [_scrub_hud_obj(v) for v in obj]
    return obj

VALID_EMOTION_HINTS: tuple[str, ...] = ("neutral", "warm", "alert", "thinking")

_ALERT_RE = re.compile(
    r"(?:\b(?:warning|error|alert|danger|critical|emergency|failed|caution)\b|警告|異常|危険|緊急|エラー|注意|[!！])",
    re.IGNORECASE,
)
_THINKING_RE = re.compile(r"[?？]")


def _normalize_bbox(raw_bbox: Any) -> list[int]:
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        try:
            x, y, w, h = (int(round(float(v))) for v in raw_bbox)
            return [x, y, max(0, w), max(0, h)]
        except Exception:
            pass
    return [0, 0, 0, 0]


def compute_gaze_target_xy(source_bbox: Sequence[int], explicit_xy: Any = None) -> list[int]:
    """Compute screen gaze anchor `[gx, gy]` from `source_bbox=[x, y, w, h]`."""
    if isinstance(explicit_xy, (list, tuple)) and len(explicit_xy) == 2:
        try:
            return [int(round(float(explicit_xy[0]))), int(round(float(explicit_xy[1])))]
        except Exception:
            pass
    bbox = _normalize_bbox(source_bbox)
    x, y, w, h = bbox
    return [x + (w // 2), y + (h // 2)]


def infer_emotion_hint(
    *,
    source_text: str = "",
    committed_text: str = "",
    provisional_text: str = "",
    style_mode: str = "literal_clean",
    explicit_hint: str | None = None,
) -> str:
    """Infer lightweight 3D-avatar facial/callout emotion hint (`neutral|warm|alert|thinking`)."""
    if explicit_hint is not None:
        norm = str(explicit_hint).strip().lower()
        if norm in VALID_EMOTION_HINTS:
            return norm

    combined = f"{source_text}\n{committed_text}\n{provisional_text}"
    if _ALERT_RE.search(combined):
        return "alert"
    if _THINKING_RE.search(combined):
        return "thinking"
    if str(style_mode or "").strip().lower() == "persona_explain":
        return "warm"
    return "neutral"


class HudEventBus:
    """Thread-safe bounded ring-buffer + per-subscriber queue bus for HUD / 3D-Avatar SSE."""

    def __init__(self, *, max_history: int = 64, subscriber_queue_size: int = 64) -> None:
        self._max_history = max(4, int(max_history))
        self._sub_qsize = max(8, int(subscriber_queue_size))
        self._lock = threading.RLock()
        self._history: deque[dict[str, Any]] = deque(maxlen=self._max_history)
        self._subscribers: dict[int, queue.Queue[dict[str, Any] | None]] = {}
        self._seq: int = 0
        self._next_sub_id: int = 1
        self._closed: bool = False

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def publish(
        self,
        *,
        event_type: str = "overlay",
        source_window: Mapping[str, Any] | None = None,
        source_bbox: Sequence[int] | None = None,
        gaze_target_xy: Sequence[int] | None = None,
        region_tag: str = "center",
        speaker_label: str = "",
        source_text: str = "",
        committed_text: str = "",
        provisional_text: str = "",
        tts_commit_delta: str = "",
        persona_id: str = "",
        style_mode: str = "literal_clean",
        emotion_hint: str | None = None,
        ttl_ms: int = 7000,
        audio_meta: Mapping[str, Any] | None = None,
        utterance_id: str | None = None,
        chunk_index: int | None = None,
        is_final_chunk: bool | None = None,
        job_id: str | None = None,
        job_meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build, PII-scrub, buffer, and broadcast a standardized `HudOverlayEvent`."""
        bbox = _normalize_bbox(source_bbox)
        gaze = compute_gaze_target_xy(bbox, explicit_xy=gaze_target_xy)
        src_txt = str(source_text or "")
        com_txt = str(committed_text or "")
        prov_txt = str(provisional_text or "")
        tts_txt = str(tts_commit_delta or "")
        style_norm = str(style_mode or "literal_clean").strip().lower()
        emo = infer_emotion_hint(
            source_text=src_txt,
            committed_text=com_txt,
            provisional_text=prov_txt,
            style_mode=style_norm,
            explicit_hint=emotion_hint,
        )
        ttl_clamped = max(0, min(60000, int(ttl_ms)))
        if event_type != "clear" and ttl_clamped < 500:
            ttl_clamped = 500

        with self._lock:
            self._seq += 1
            now = time.time()
            ev_id = f"hud_{self._seq:06d}_{int(now * 1000) % 100000:05d}"
            raw_event: dict[str, Any] = {
                "event_id": ev_id,
                "seq": self._seq,
                "timestamp": round(now, 3),
                "event_type": str(event_type or "overlay").strip().lower(),
                "source_window": dict(source_window) if isinstance(source_window, Mapping) else None,
                "source_bbox": bbox,
                "gaze_target_xy": gaze,
                "region_tag": str(region_tag or "center").strip().lower(),
                "speaker_label": str(speaker_label or "").strip(),
                "source_text": src_txt,
                "committed_text": com_txt,
                "provisional_text": prov_txt,
                "tts_commit_delta": tts_txt,
                "persona_id": str(persona_id or "").strip(),
                "style_mode": style_norm,
                "emotion_hint": emo,
                "ttl_ms": ttl_clamped,
            }
            if isinstance(audio_meta, Mapping):
                # Scrub string metadata in audio_meta without regex-scanning 100+ float RMS samples
                am_clean: dict[str, Any] = {}
                for k, v in audio_meta.items():
                    if k in ("rms_envelope_50hz", "viseme_peaks"):
                        am_clean[k] = v
                    else:
                        am_clean[k] = _scrub_hud_obj(v)
                raw_event["audio_meta"] = am_clean
            if utterance_id is not None and str(utterance_id).strip():
                raw_event["utterance_id"] = str(utterance_id).strip()
            if chunk_index is not None:
                raw_event["chunk_index"] = int(chunk_index)
            if is_final_chunk is not None:
                raw_event["is_final_chunk"] = bool(is_final_chunk)
            if job_id is not None and str(job_id).strip():
                raw_event["job_id"] = str(job_id).strip()
            if isinstance(job_meta, Mapping):
                raw_event["job_meta"] = dict(job_meta)
            audio_meta_fast = raw_event.pop("audio_meta", None)
            event: dict[str, Any] = _scrub_hud_obj(raw_event)
            if audio_meta_fast is not None:
                event["audio_meta"] = audio_meta_fast
            if event["event_type"] != "clear":
                self._history.append(event)
            subs = list(self._subscribers.values())

        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                try:
                    _ = q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(event)
                except queue.Full:
                    pass
        return event

    def publish_from_payload(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Validate and publish a `HudOverlayEvent` from an HTTP JSON payload."""
        raw_ttl = body.get("ttl_ms", 7000)
        try:
            ttl_val = int(raw_ttl)
        except Exception as exc:
            raise ValueError("Field 'ttl_ms' must be an integer") from exc
        return self.publish(
            event_type=str(body.get("event_type") or "custom"),
            source_window=body.get("source_window") if isinstance(body.get("source_window"), Mapping) else None,
            source_bbox=body.get("source_bbox"),
            gaze_target_xy=body.get("gaze_target_xy"),
            region_tag=str(body.get("region_tag") or "center"),
            speaker_label=str(body.get("speaker_label") or ""),
            source_text=str(body.get("source_text") or ""),
            committed_text=str(body.get("committed_text") or body.get("text") or ""),
            provisional_text=str(body.get("provisional_text") or ""),
            tts_commit_delta=str(body.get("tts_commit_delta") or ""),
            persona_id=str(body.get("persona_id") or ""),
            style_mode=str(body.get("style_mode") or "literal_clean"),
            emotion_hint=body.get("emotion_hint"),
            ttl_ms=ttl_val,
            audio_meta=body.get("audio_meta") if isinstance(body.get("audio_meta"), Mapping) else None,
            job_id=str(body["job_id"]) if body.get("job_id") is not None else None,
            job_meta=body.get("job_meta") if isinstance(body.get("job_meta"), Mapping) else None,
        )

    def clear(self, *, clear_history: bool = True) -> dict[str, Any]:
        """Clear buffered HUD events and broadcast a `clear` control packet to live overlays."""
        with self._lock:
            if clear_history:
                self._history.clear()
        ev = self.publish(
            event_type="clear",
            source_bbox=[0, 0, 0, 0],
            region_tag="center",
            emotion_hint="neutral",
            ttl_ms=0,
        )
        return {"status": "ok", "cleared": True, "event_id": ev["event_id"], "event": ev}

    def get_recent(self, *, limit: int = 20) -> list[dict[str, Any]]:
        lim = max(1, min(self._max_history, int(limit)))
        with self._lock:
            items = list(self._history)[-lim:]
        return items

    def subscribe(self, *, replay: int = 0) -> tuple[int, queue.Queue[dict[str, Any] | None], list[dict[str, Any]]]:
        """Register a new SSE subscriber and return `(sub_id, queue, replay_events)`."""
        rep = max(0, min(self._max_history, int(replay)))
        q: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=self._sub_qsize)
        with self._lock:
            sub_id = self._next_sub_id
            self._next_sub_id += 1
            replay_events = list(self._history)[-rep:] if rep > 0 else []
            if self._closed:
                q.put_nowait(None)
            else:
                self._subscribers[sub_id] = q
        return sub_id, q, replay_events

    def unsubscribe(self, sub_id: int) -> None:
        with self._lock:
            self._subscribers.pop(int(sub_id), None)

    def close(self) -> None:
        """Close the bus and wake all active SSE subscribers immediately."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            subs = list(self._subscribers.values())
            self._subscribers.clear()
        for q in subs:
            try:
                q.put_nowait(None)
            except queue.Full:
                try:
                    _ = q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass
