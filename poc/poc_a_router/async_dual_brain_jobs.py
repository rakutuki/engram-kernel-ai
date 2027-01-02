"""Stage-35 Track C: Async Dual-Brain Job Ticket Registry, Worker Lanes & Turn-Taking Gate.

Implements the 3-stage asynchronous dual-brain protocol specified in:
- `08_manuals/05_V06_STREAMING_PREEMPTION_AND_ASYNC_DUAL_BRAIN_SPEC.md`
- `docs/V1_0_ROADMAP_JA.md` (§3.3 / §4.2)

Architecture invariants:
1. Zero heavy external dependencies (Python stdlib + existing `poc_a_router` helpers only; zero `torch`).
2. Layer-0 (`poc/ek_core/`) untouched (`0 bytes`).
3. Fast Reflex Lane (`P0_REALTIME`): issues `job_id` + short companion acknowledgment in `< 650 ms`
   (typical `< 5 ms`) and immediately frees NPU so chat / translation / roleplay continue with
   `0 ms` worker blocking.
4. Background Worker Lane (strictly 1-hop star delegation — recursive delegation forbidden):
   Priority order:
   - `lan_worker` (roster / configured LAN upstream worker; scrubbed with `Tier3PIIScrubber`)
   - `local_igpu` (ONLY when `is_game_active() == False`; auto-demoted during 3D gaming)
   - `ssd_deep_vault` (when gaming/offline & local deep vault available)
   - `npu_p2_slice` (`PreemptibleNPUScheduler` `P2_BACKGROUND` idle slice with cooperative P0 yield)
5. Turn-Taking Gate:
   Before emitting spoken completion reports, enforces 3 mandatory hold conditions + natural pause:
   - `vad_speaking == False`
   - `tts_playing == False`
   - `presence_mode != "strict_silence"` (in `strict_silence`, emits HUD detail card only, `0` spoken audio)
   - `(now - last_speech_end) >= min_silence_gap_sec`
   Guarantees `0` false spoken interruptions (`turn_taking_collisions == 0`).
"""

from __future__ import annotations

import math
import re
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from poc_a_router.hud_event_bus import HudEventBus
from poc_a_router.npu_preempt_scheduler import NPUPriority, PreemptibleNPUScheduler
from poc_a_router.pii_scrubber import ScrubSession, Tier3PIIScrubber
from poc_a_router.setup_doctor import scrub_pii_text

# =============================================================================
# Constants & Valid Enums
# =============================================================================

JOB_STATE_QUEUED = "queued"
JOB_STATE_RUNNING_STEP = "running_step"
JOB_STATE_COMPLETED = "completed"
JOB_STATE_FAILED = "failed"
JOB_STATE_CANCELLED = "cancelled"

TERMINAL_JOB_STATES = frozenset({JOB_STATE_COMPLETED, JOB_STATE_FAILED, JOB_STATE_CANCELLED})
ACTIVE_JOB_STATES = frozenset({JOB_STATE_QUEUED, JOB_STATE_RUNNING_STEP})
ALL_JOB_STATES = ACTIVE_JOB_STATES | TERMINAL_JOB_STATES

VALID_WORKER_LANES = frozenset(
    {
        "auto",
        "lan_worker",
        "local_igpu",
        "npu_p2_slice",
        "ssd_deep_vault",
    }
)

VALID_PRESENCE_MODES = frozenset({"active", "quiet", "strict_silence"})

NOTIF_STATE_PENDING = "pending"
NOTIF_STATE_HELD = "held"
NOTIF_STATE_DELIVERED_SPOKEN_AND_HUD = "delivered_spoken_and_hud"
NOTIF_STATE_DELIVERED_HUD_ONLY = "delivered_hud_only"
NOTIF_STATE_DISMISSED = "dismissed"

MAX_SILENCE_GAP_SEC = 60.0
_P2_PREEMPT_MAX_WAIT_SEC = 30.0

# =============================================================================
# 0-Decode Intent Classifier & Fast Acknowledgment Generator
# =============================================================================

_PROGRESS_INQUIRY_RE = re.compile(
    r"(?:"
    r"(?:さっき|先ほど|先程|裏|バックグラウンド).{0,16}(?:調査|調べ|ジョブ|タスク|作業|件|解析|比較|結果)"
    r"|(?:進捗|進行状況|状況|ステータス).{0,10}(?:どう|教え|確認|わかった|終わった|ですか|？|\?)"
    r"|(?:調査|調べもの|解析|ジョブ|タスク).{0,10}(?:どうなった|終わった|できた|進んで|まだ|結果)"
    r"|\b(?:how(?:'s| is) (?:the|that) (?:job|task|check|research|investigation|analysis)|"
    r"job status|task progress|any update on (?:the|that) (?:job|task|research))\b"
    r")",
    re.IGNORECASE,
)

_HEAVY_ASYNC_TASK_RE = re.compile(
    r"(?:"
    r"(?:徹底的に|詳しく|網羅的に|全件|複数ファイル|ログ全体|仕様全体).{0,16}(?:調査|解析|比較|監査|まとめ|レビュー|検証)"
    r"|(?:ベンチマーク|仕様書|ドキュメント|リポジトリ).{0,14}(?:深掘り|横断比較|詳細分析|一括調査)"
    r"|\b(?:deep research|exhaustive audit|full benchmark comparison|cross-file analysis|"
    r"background investigation|async research)\b"
    r")",
    re.IGNORECASE,
)

_ASCII_ONLY_RE = re.compile(r"^[\x00-\x7F]+$")
_SHARED_SCRUBBER = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")


def deep_scrub_text(text: str, *, scrubber: Tier3PIIScrubber | None = None) -> str:
    """Apply BOTH `Tier3PIIScrubber` (secrets/Unix+Win paths/Tailscale IP/email) and `scrub_pii_text`."""
    raw = str(text or "")
    if not raw:
        return ""
    sc = scrubber or _SHARED_SCRUBBER
    tier3_clean, _ = sc.scrub_text(raw)
    return scrub_pii_text(tier3_clean)


def deep_scrub_obj(obj: Any, *, scrubber: Tier3PIIScrubber | None = None) -> Any:
    """Recursively sanitize nested dicts/lists/strings through Tier3PIIScrubber + scrub_pii_text."""
    sc = scrubber or _SHARED_SCRUBBER
    if isinstance(obj, str):
        return deep_scrub_text(obj, scrubber=sc)
    if isinstance(obj, dict):
        return {str(k): deep_scrub_obj(v, scrubber=sc) for k, v in obj.items()}
    if isinstance(obj, list):
        return [deep_scrub_obj(v, scrubber=sc) for v in obj]
    if isinstance(obj, tuple):
        return [deep_scrub_obj(v, scrubber=sc) for v in obj]
    return obj


def _validate_silence_gap(raw_val: Any) -> float:
    if isinstance(raw_val, bool):
        raise ValueError("Field 'min_silence_gap_sec' must be a finite number (not boolean)")
    try:
        val = float(raw_val)
    except Exception as exc:
        raise ValueError("Field 'min_silence_gap_sec' must be a finite number") from exc
    if not math.isfinite(val):
        raise ValueError("Field 'min_silence_gap_sec' must be finite (NaN/Infinity rejected)")
    if val < 0.0 or val > MAX_SILENCE_GAP_SEC:
        raise ValueError(
            f"Field 'min_silence_gap_sec' must be within [0.0, {MAX_SILENCE_GAP_SEC}] (got {val})"
        )
    return val


def classify_async_dual_brain_intent(
    query: str,
    *,
    active_job_count: int = 0,
    recent_job_count: int = 0,
) -> dict[str, Any]:
    """Deterministic 0-decode (`< 1 ms`) classifier for Track C dual-brain routing."""
    t0 = time.perf_counter()
    text = str(query or "").strip()
    if not text:
        return {
            "intent": "normal_realtime",
            "reason": "empty_query",
            "triage_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    if (active_job_count > 0 or recent_job_count > 0) and _PROGRESS_INQUIRY_RE.search(text):
        return {
            "intent": "progress_inquiry",
            "reason": "matched_progress_inquiry_pattern",
            "triage_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    if _HEAVY_ASYNC_TASK_RE.search(text) or len(text) >= 600:
        return {
            "intent": "heavy_async_task",
            "reason": "matched_heavy_task_signal",
            "triage_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    return {
        "intent": "normal_realtime",
        "reason": "realtime_interactive",
        "triage_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


def generate_fast_ack(
    query: str,
    *,
    persona_id: str = "ja_natural_default",
    worker_lane: str = "npu_p2_slice",
) -> str:
    """Generate a short companion acknowledgment utterance in `< 1 ms` (0-decode)."""
    text = str(query or "").strip()
    is_english = bool(text) and bool(_ASCII_ONLY_RE.match(text))
    persona = str(persona_id or "ja_natural_default").strip().lower()

    if is_english:
        lane_hint = {
            "lan_worker": "on the background worker",
            "local_igpu": "on the local GPU lane",
            "ssd_deep_vault": "in the local Deep Vault",
            "npu_p2_slice": "in the background",
        }.get(worker_lane, "in the background")
        return f"Got it, I'll check that {lane_hint} and let you know when it's ready."

    if "concise" in persona or "tech" in persona:
        return "了解しました。バックグラウンドで調査を開始します。完了次第ご報告します。"
    return "了解、裏で調べておくね。そのまま話しかけてくれて大丈夫だよ。"


def _compact_one_line(text: str, max_chars: int = 160) -> str:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max(16, max_chars - 1)].rstrip() + "…"


# =============================================================================
# Turn-Taking Gate
# =============================================================================


@dataclass
class TurnTakingDecision:
    allow_spoken: bool
    allow_hud_card: bool
    delivery_mode: str  # "held" | "hud_card_only" | "spoken_and_hud"
    hold_reason: str | None


class TurnTakingGate:
    """Coordinates spoken & HUD completion delivery without interrupting user speech.

    Enforces 3 mandatory hold conditions + natural pause gap:
    1. Audio capture VAD is NOT actively detecting user speech (`vad_speaking == False`).
    2. TTS is NOT currently playing another utterance (`tts_playing == False`).
    3. `presence_mode != "strict_silence"` (when `strict_silence`, emits HUD card only — `0` spoken audio).
    4. `(now - last_speech_end) >= min_silence_gap_sec`.
    """

    def __init__(
        self,
        *,
        presence_mode: str = "active",
        min_silence_gap_sec: float = 0.0,
        voice_io: Any = None,
    ) -> None:
        norm_mode = str(presence_mode or "active").strip().lower()
        if norm_mode not in VALID_PRESENCE_MODES:
            raise ValueError(f"Invalid presence_mode {presence_mode!r}; expected {sorted(VALID_PRESENCE_MODES)}")
        self._lock = threading.RLock()
        self._vad_speaking: bool = False
        self._last_observed_live_vad: bool = False
        self._tts_playing_override: bool | None = None
        self._presence_mode: str = norm_mode
        self._min_silence_gap_sec: float = _validate_silence_gap(min_silence_gap_sec)
        self._last_speech_end_mono: float = 0.0
        self._voice_io = voice_io
        self._collision_count: int = 0
        self._spoken_deliveries: int = 0
        self._hud_only_deliveries: int = 0
        self._held_evaluations: int = 0

    def _live_tts_playing_locked(self) -> bool:
        if self._tts_playing_override is not None:
            return bool(self._tts_playing_override)
        vio = self._voice_io
        if vio is None:
            return False
        playback = getattr(vio, "_playback", None)
        if playback is not None:
            try:
                return bool(getattr(playback, "is_playing", False))
            except Exception:
                return False
        return False

    def _live_vad_speaking_locked(self) -> bool:
        vio = self._voice_io
        vio_vad = bool(getattr(vio, "vad_speaking", False)) if vio is not None else False
        live = bool(self._vad_speaking or vio_vad)
        if self._last_observed_live_vad and not live:
            self._last_speech_end_mono = time.monotonic()
        self._last_observed_live_vad = live
        return live

    def _in_silence_gap_locked(self, now: float) -> bool:
        return (
            self._min_silence_gap_sec > 0.0
            and self._last_speech_end_mono > 0.0
            and (now - self._last_speech_end_mono) < self._min_silence_gap_sec
        )

    def update(
        self,
        *,
        vad_speaking: bool | None = None,
        tts_playing: bool | None = None,
        presence_mode: str | None = None,
        min_silence_gap_sec: float | None = None,
        speech_ended_now: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            prev_live_vad = self._live_vad_speaking_locked()
            if vad_speaking is not None:
                if not isinstance(vad_speaking, bool):
                    raise ValueError("Field 'vad_speaking' must be a boolean")
                self._vad_speaking = vad_speaking
                new_live_vad = self._live_vad_speaking_locked()
                if prev_live_vad and not new_live_vad:
                    self._last_speech_end_mono = time.monotonic()
            if speech_ended_now:
                self._vad_speaking = False
                self._last_observed_live_vad = False
                self._last_speech_end_mono = time.monotonic()
            if tts_playing is not None:
                if not isinstance(tts_playing, bool):
                    raise ValueError("Field 'tts_playing' must be a boolean")
                self._tts_playing_override = tts_playing
            if presence_mode is not None:
                norm = str(presence_mode).strip().lower()
                if norm not in VALID_PRESENCE_MODES:
                    raise ValueError(
                        f"Invalid presence_mode {presence_mode!r}; expected {sorted(VALID_PRESENCE_MODES)}"
                    )
                self._presence_mode = norm
            if min_silence_gap_sec is not None:
                self._min_silence_gap_sec = _validate_silence_gap(min_silence_gap_sec)
            return self.get_state()

    def clear_tts_override(self) -> None:
        with self._lock:
            self._tts_playing_override = None

    def evaluate(self, *, now_mono: float | None = None) -> TurnTakingDecision:
        with self._lock:
            now = time.monotonic() if now_mono is None else float(now_mono)
            vad_active = self._live_vad_speaking_locked()
            tts_active = self._live_tts_playing_locked()
            mode = self._presence_mode

            if mode == "strict_silence":
                return TurnTakingDecision(
                    allow_spoken=False,
                    allow_hud_card=True,
                    delivery_mode="hud_card_only",
                    hold_reason="strict_silence",
                )

            if vad_active:
                self._held_evaluations += 1
                return TurnTakingDecision(
                    allow_spoken=False,
                    allow_hud_card=False,
                    delivery_mode="held",
                    hold_reason="vad_speaking",
                )

            if tts_active:
                self._held_evaluations += 1
                return TurnTakingDecision(
                    allow_spoken=False,
                    allow_hud_card=False,
                    delivery_mode="held",
                    hold_reason="tts_playing",
                )

            if self._in_silence_gap_locked(now):
                self._held_evaluations += 1
                return TurnTakingDecision(
                    allow_spoken=False,
                    allow_hud_card=False,
                    delivery_mode="held",
                    hold_reason="waiting_natural_pause",
                )

            return TurnTakingDecision(
                allow_spoken=True,
                allow_hud_card=True,
                delivery_mode="spoken_and_hud",
                hold_reason=None,
            )

    def record_delivery(self, *, spoken: bool) -> bool:
        """Atomically verify no collision occurred at delivery time and update counters."""
        with self._lock:
            if spoken:
                now = time.monotonic()
                if (
                    self._live_vad_speaking_locked()
                    or self._live_tts_playing_locked()
                    or self._presence_mode == "strict_silence"
                    or self._in_silence_gap_locked(now)
                ):
                    self._collision_count += 1
                    return False
                self._spoken_deliveries += 1
                return True
            self._hud_only_deliveries += 1
            return True

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            vad_active = self._live_vad_speaking_locked()
            tts_active = self._live_tts_playing_locked()
            waiting_gap = self._in_silence_gap_locked(now)
            return {
                "vad_speaking": vad_active,
                "tts_playing": tts_active,
                "presence_mode": self._presence_mode,
                "min_silence_gap_sec": round(self._min_silence_gap_sec, 3),
                "can_speak_now": (
                    (not vad_active)
                    and (not tts_active)
                    and (self._presence_mode != "strict_silence")
                    and (not waiting_gap)
                ),
                "collision_count": int(self._collision_count),
                "spoken_deliveries": int(self._spoken_deliveries),
                "hud_only_deliveries": int(self._hud_only_deliveries),
                "held_evaluations": int(self._held_evaluations),
            }


# =============================================================================
# Async Job Ticket & BackgroundJobRegistry
# =============================================================================


@dataclass
class AsyncJobTicket:
    job_id: str
    title: str
    query_scrubbed: str
    ack_text: str
    ack_latency_ms: float
    worker_lane: str
    worker_id: str | None
    persona_id: str
    npc_id: str
    priority: str = "p2"
    state: str = JOB_STATE_QUEUED
    current_step: str = "バックグラウンドレーンへキュー投入済み"
    progress_pct: float = 0.0
    result_summary: str = ""
    result_detail: str = ""
    error_message: str | None = None
    created_ts: float = field(default_factory=time.time)
    updated_ts: float = field(default_factory=time.time)
    started_ts: float | None = None
    finished_ts: float | None = None
    notification_state: str = NOTIF_STATE_PENDING
    hold_reason: str | None = None
    spoken_delivered: bool = False
    hud_card_delivered: bool = False
    badge_emitted: bool = False
    pii_scrubbed_count: int = 0
    delegation_hops: int = 1
    preempt_yields: int = 0
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    thread: threading.Thread | None = field(default=None, repr=False)

    def to_public_dict(self, *, include_detail: bool = True) -> dict[str, Any]:
        now = time.time()
        elapsed_ms = (
            ((self.finished_ts - self.created_ts) * 1000.0)
            if self.finished_ts is not None
            else ((now - self.created_ts) * 1000.0)
        )
        out: dict[str, Any] = {
            "job_id": self.job_id,
            "title": self.title,
            "query_scrubbed": self.query_scrubbed,
            "state": self.state,
            "ack_text": self.ack_text,
            "ack_latency_ms": round(float(self.ack_latency_ms), 3),
            "worker_lane": self.worker_lane,
            "worker_id": self.worker_id,
            "persona_id": self.persona_id,
            "npc_id": self.npc_id,
            "priority": self.priority,
            "current_step": self.current_step,
            "progress_pct": round(max(0.0, min(100.0, float(self.progress_pct))), 1),
            "result_summary": self.result_summary,
            "error_message": self.error_message,
            "created_ts": round(self.created_ts, 3),
            "updated_ts": round(self.updated_ts, 3),
            "started_ts": round(self.started_ts, 3) if self.started_ts is not None else None,
            "finished_ts": round(self.finished_ts, 3) if self.finished_ts is not None else None,
            "elapsed_ms": round(max(0.0, elapsed_ms), 2),
            "notification_state": self.notification_state,
            "hold_reason": self.hold_reason,
            "spoken_delivered": bool(self.spoken_delivered),
            "hud_card_delivered": bool(self.hud_card_delivered),
            "badge_emitted": bool(self.badge_emitted),
            "pii_scrubbed_count": int(self.pii_scrubbed_count),
            "delegation_hops": int(self.delegation_hops),
            "preempt_yields": int(self.preempt_yields),
        }
        if include_detail:
            out["result_detail"] = self.result_detail
        return deep_scrub_obj(out)


class JobCapacityError(RuntimeError):
    """Raised when max concurrent background jobs are already active."""


class BackgroundJobRegistry:
    """Thread-safe Track C async dual-brain job manager with Turn-Taking Gate & HUD bus."""

    def __init__(
        self,
        *,
        hud_bus: HudEventBus | None = None,
        scheduler: PreemptibleNPUScheduler | None = None,
        voice_io: Any = None,
        is_game_active_fn: Callable[[], bool] | None = None,
        has_local_igpu_fn: Callable[[], bool] | None = None,
        roster_worker_selector_fn: Callable[[str], str | None] | None = None,
        deep_vault_executor_fn: Callable[[str], str | None] | None = None,
        default_worker_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        speak_callback: Callable[[str, dict[str, Any]], None] | None = None,
        max_jobs: int = 128,
        max_concurrent_jobs: int = 4,
        presence_mode: str = "active",
        min_silence_gap_sec: float = 0.0,
    ) -> None:
        # Lock hierarchy: _delivery_lock -> _lock -> _gate._lock -> hud_bus._lock
        self._delivery_lock = threading.RLock()
        self._lock = threading.RLock()
        self._hud_bus = hud_bus
        self._scheduler = scheduler
        self._voice_io = voice_io
        self._is_game_active_fn = is_game_active_fn
        self._has_local_igpu_fn = has_local_igpu_fn
        self._roster_worker_selector_fn = roster_worker_selector_fn
        self._deep_vault_executor_fn = deep_vault_executor_fn
        self._default_worker_fn = default_worker_fn
        self._speak_callback = speak_callback
        self._max_jobs = max(8, int(max_jobs))
        self._max_concurrent_jobs = max(1, int(max_concurrent_jobs))
        self._scrubber = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")
        self._gate = TurnTakingGate(
            presence_mode=presence_mode,
            min_silence_gap_sec=min_silence_gap_sec,
            voice_io=voice_io,
        )
        self._jobs: dict[str, AsyncJobTicket] = {}
        self._job_order: deque[str] = deque()
        self._delivered_notifications: deque[dict[str, Any]] = deque(maxlen=64)
        self._closed = False

    @property
    def turn_taking_gate(self) -> TurnTakingGate:
        return self._gate

    def _is_game_active(self) -> bool:
        if self._is_game_active_fn is None:
            return False
        try:
            return bool(self._is_game_active_fn())
        except Exception:
            return False

    def _has_local_igpu(self) -> bool:
        if self._has_local_igpu_fn is None:
            return False
        try:
            return bool(self._has_local_igpu_fn())
        except Exception:
            return False

    def select_worker_lane(
        self,
        query_scrubbed: str,
        *,
        preferred_lane: str | None = None,
    ) -> tuple[str, str | None]:
        """Select optimal background lane respecting game-safe 0%-GPU & 1-hop roster priority."""
        pref = str(preferred_lane or "auto").strip().lower()
        if pref not in VALID_WORKER_LANES:
            raise ValueError(f"Invalid worker_lane {preferred_lane!r}; expected {sorted(VALID_WORKER_LANES)}")

        game_active = self._is_game_active()
        roster_worker: str | None = None
        if self._roster_worker_selector_fn is not None:
            try:
                roster_worker = self._roster_worker_selector_fn(query_scrubbed)
            except Exception:
                roster_worker = None

        if pref == "lan_worker":
            if roster_worker:
                return "lan_worker", str(roster_worker)
            return "lan_worker", "roster_default_worker"

        if pref == "local_igpu":
            if not game_active:
                return "local_igpu", "local_igpu_lane"
            if self._deep_vault_executor_fn is not None:
                return "ssd_deep_vault", "ssd_deep_vault_lane"
            return "npu_p2_slice", "npu_p2_idle_slice"

        if pref == "ssd_deep_vault":
            return "ssd_deep_vault", "ssd_deep_vault_lane"

        if pref == "npu_p2_slice":
            return "npu_p2_slice", "npu_p2_idle_slice"

        if roster_worker:
            return "lan_worker", str(roster_worker)
        if (not game_active) and self._has_local_igpu():
            return "local_igpu", "local_igpu_lane"
        if game_active and self._deep_vault_executor_fn is not None:
            return "ssd_deep_vault", "ssd_deep_vault_lane"
        return "npu_p2_slice", "npu_p2_idle_slice"

    def submit_job(
        self,
        query: str,
        *,
        title: str | None = None,
        persona_id: str = "ja_natural_default",
        npc_id: str = "default",
        preferred_lane: str | None = None,
        worker_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
        delegation_depth: int = 0,
        parent_job_id: str | None = None,
    ) -> dict[str, Any]:
        """Accept a Track C async job, return `< 650 ms` ack immediately, and dispatch background worker."""
        t0 = time.perf_counter()
        raw_query = str(query or "").strip()
        if not raw_query:
            raise ValueError("Field 'query' must be non-empty")

        # Hard Invariant #4: Strict 1-hop star delegation — depth must be exact integer 0
        if isinstance(delegation_depth, bool):
            raise ValueError("Field 'delegation_depth' must be integer 0 (not boolean)")
        try:
            norm_depth = int(delegation_depth)
        except Exception as exc:
            raise ValueError("Field 'delegation_depth' must be integer 0") from exc
        if norm_depth != 0 or (parent_job_id is not None and str(parent_job_id).strip()):
            raise ValueError(
                "Recursive delegation is forbidden (1-hop star delegation invariant: delegation_depth must be 0)"
            )

        scrubbed_query, scrub_session = self._scrubber.scrub_text(raw_query)
        pii_scrub_count = int(scrub_session.redacted_secret_count) + len(scrub_session.reversible_map)
        public_query = scrub_pii_text(scrubbed_query)

        lane, worker_id = self.select_worker_lane(public_query, preferred_lane=preferred_lane)
        persona_norm = str(persona_id or "ja_natural_default").strip() or "ja_natural_default"
        npc_norm = str(npc_id or "default").strip()[:64] or "default"
        ack_text = generate_fast_ack(public_query, persona_id=persona_norm, worker_lane=lane)

        if title is not None and str(title).strip():
            title_t3, title_sess = self._scrubber.scrub_text(str(title))
            pii_scrub_count += int(title_sess.redacted_secret_count) + len(title_sess.reversible_map)
            clean_title = _compact_one_line(scrub_pii_text(title_t3), max_chars=72)
        else:
            clean_title = _compact_one_line(public_query, max_chars=72)

        safe_meta = (
            deep_scrub_obj(dict(metadata), scrubber=self._scrubber)
            if isinstance(metadata, Mapping)
            else {}
        )

        with self._lock:
            if self._closed:
                raise RuntimeError("BackgroundJobRegistry is closed")
            active_now = sum(1 for j in self._jobs.values() if j.state in ACTIVE_JOB_STATES)
            if active_now >= self._max_concurrent_jobs:
                raise JobCapacityError(
                    f"Maximum concurrent background jobs ({self._max_concurrent_jobs}) reached"
                )

            job_id = f"job_{uuid.uuid4().hex[:12]}"
            ack_latency_ms = (time.perf_counter() - t0) * 1000.0
            ticket = AsyncJobTicket(
                job_id=job_id,
                title=clean_title,
                query_scrubbed=public_query,
                ack_text=ack_text,
                ack_latency_ms=ack_latency_ms,
                worker_lane=lane,
                worker_id=worker_id,
                persona_id=persona_norm,
                npc_id=npc_norm,
                state=JOB_STATE_QUEUED,
                current_step=f"キュー受付完了（{lane} レーン起動待ち）",
                progress_pct=5.0,
                pii_scrubbed_count=pii_scrub_count,
                delegation_hops=1,
            )
            self._jobs[job_id] = ticket
            self._job_order.append(job_id)
            self._evict_old_terminal_locked()

            exec_fn = worker_fn or self._default_worker_fn
            th = threading.Thread(
                target=self._run_worker_thread,
                args=(ticket, scrub_session, exec_fn, safe_meta),
                name=f"ek-trackc-{job_id}",
                daemon=True,
            )
            ticket.thread = th
            snapshot = ticket.to_public_dict()
            th.start()

        self._publish_hud_job_event(
            event_type="job_accepted",
            ticket_dict=snapshot,
            committed_text=snapshot["ack_text"],
            emotion_hint="thinking",
            ttl_ms=4000,
        )

        return {
            "status": "accepted",
            "job": snapshot,
            "job_id": snapshot["job_id"],
            "ack_text": snapshot["ack_text"],
            "ack_latency_ms": snapshot["ack_latency_ms"],
            "worker_lane": snapshot["worker_lane"],
            "worker_id": snapshot["worker_id"],
            "state": snapshot["state"],
            "current_step": snapshot["current_step"],
            "turn_taking_gate": self._gate.get_state(),
        }

    def _evict_old_terminal_locked(self) -> None:
        while len(self._job_order) > self._max_jobs:
            oldest_id = self._job_order[0]
            oldest = self._jobs.get(oldest_id)
            if oldest is not None and oldest.state in ACTIVE_JOB_STATES:
                evicted = False
                for cid in list(self._job_order):
                    cand = self._jobs.get(cid)
                    if cand is None or cand.state in TERMINAL_JOB_STATES:
                        self._job_order.remove(cid)
                        self._jobs.pop(cid, None)
                        evicted = True
                        break
                if not evicted:
                    break
            else:
                self._job_order.popleft()
                self._jobs.pop(oldest_id, None)

    def _run_worker_thread(
        self,
        ticket: AsyncJobTicket,
        _scrub_session: ScrubSession,
        exec_fn: Callable[[dict[str, Any]], dict[str, Any]] | None,
        safe_meta: dict[str, Any],
    ) -> None:
        job_id = ticket.job_id

        def _update_step(step_text: str, progress_pct: float | None = None) -> None:
            self.update_job_progress(job_id, step_text, progress_pct=progress_pct)

        try:
            with self._lock:
                if self._closed or ticket.cancel_event.is_set() or ticket.state == JOB_STATE_CANCELLED:
                    return
                ticket.state = JOB_STATE_RUNNING_STEP
                ticket.started_ts = time.time()
                ticket.updated_ts = ticket.started_ts
                ticket.current_step = f"{ticket.worker_lane} でバックグラウンド調査を実行中..."
                ticket.progress_pct = 20.0

            ctx = {
                "job_id": job_id,
                "query_scrubbed": ticket.query_scrubbed,
                "worker_lane": ticket.worker_lane,
                "worker_id": ticket.worker_id,
                "persona_id": ticket.persona_id,
                "npc_id": ticket.npc_id,
                "metadata": safe_meta,
                "cancel_event": ticket.cancel_event,
                "update_progress": _update_step,
                "delegation_depth": 1,
            }

            if exec_fn is not None:
                raw_result = self._execute_with_lane_guard(ticket, lambda: exec_fn(ctx))
            else:
                raw_result = self._execute_builtin_lane(ticket, _update_step)

            if self._closed or ticket.cancel_event.is_set():
                return

            if isinstance(raw_result, Mapping):
                raw_summary = str(raw_result.get("summary") or raw_result.get("result_summary") or "")
                raw_detail = str(raw_result.get("detail") or raw_result.get("result_detail") or raw_summary)
            else:
                raw_summary = str(raw_result or "")
                raw_detail = raw_summary

            final_summary = _compact_one_line(
                deep_scrub_text(raw_summary, scrubber=self._scrubber) or "バックグラウンド調査が完了しました。",
                max_chars=220,
            )
            final_detail = deep_scrub_text(raw_detail, scrubber=self._scrubber) or final_summary

            with self._lock:
                if self._closed or ticket.cancel_event.is_set() or ticket.state == JOB_STATE_CANCELLED:
                    return
                ticket.state = JOB_STATE_COMPLETED
                ticket.progress_pct = 100.0
                ticket.current_step = "完了（報告待機中）"
                ticket.result_summary = final_summary
                ticket.result_detail = final_detail
                ticket.finished_ts = time.time()
                ticket.updated_ts = ticket.finished_ts
                ticket.notification_state = NOTIF_STATE_PENDING

            self.flush_ready_notifications()
        except Exception as exc:
            err_msg = _compact_one_line(
                deep_scrub_text(f"{type(exc).__name__}: {exc}", scrubber=self._scrubber),
                max_chars=200,
            )
            with self._lock:
                if self._closed or ticket.cancel_event.is_set() or ticket.state == JOB_STATE_CANCELLED:
                    return
                ticket.state = JOB_STATE_FAILED
                ticket.error_message = err_msg
                ticket.current_step = f"失敗: {err_msg}"
                ticket.result_summary = f"裏で進めていた調査でエラーが発生しました（{err_msg}）。"
                ticket.result_detail = err_msg
                ticket.finished_ts = time.time()
                ticket.updated_ts = ticket.finished_ts
                ticket.notification_state = NOTIF_STATE_PENDING
            self.flush_ready_notifications()
        finally:
            with self._lock:
                ticket.thread = None

    def _wait_for_p0_clear(self, ticket: AsyncJobTicket) -> bool:
        """Cooperatively yield until P0_REALTIME finishes. Returns False if cancelled/closed/timed out."""
        if self._scheduler is None:
            return not (self._closed or ticket.cancel_event.is_set())
        deadline = time.monotonic() + _P2_PREEMPT_MAX_WAIT_SEC
        while True:
            if self._closed or ticket.cancel_event.is_set():
                return False
            if self._scheduler.has_p0_waiter():
                with self._lock:
                    ticket.preempt_yields += 1
                    ticket.current_step = "P0 リアルタイム応答を優先中（完了後に自動再開）..."
                    ticket.updated_ts = time.time()
                if time.monotonic() >= deadline:
                    raise TimeoutError("P2 background slice yielded due to sustained P0 realtime load")
                ticket.cancel_event.wait(0.02)
                continue
            aborted_p0 = False
            with self._scheduler.acquire(
                NPUPriority.P2_BACKGROUND,
                cancel_event=ticket.cancel_event,
                label=f"trackc:{ticket.job_id}:admit",
            ) as lease:
                should_abort, reason = lease.should_abort()
                if should_abort:
                    if reason == "cancelled_by_barge_in":
                        return False
                    aborted_p0 = True
            if aborted_p0:
                with self._lock:
                    ticket.preempt_yields += 1
                    ticket.current_step = "P0 リアルタイム応答を優先中（完了後に自動再開）..."
                    ticket.updated_ts = time.time()
                if time.monotonic() >= deadline:
                    raise TimeoutError("P2 background slice preempted by sustained P0 realtime load")
                ticket.cancel_event.wait(0.02)
                continue
            return True

    def _execute_with_lane_guard(
        self,
        ticket: AsyncJobTicket,
        fn: Callable[[], Any],
    ) -> Any:
        """Cooperate with P0_REALTIME without holding the NPU mutex across blocking I/O."""
        if ticket.worker_lane == "npu_p2_slice" and self._scheduler is not None:
            if not self._wait_for_p0_clear(ticket):
                return {"summary": "cancelled", "detail": "cancelled"}
        return fn()

    def _execute_builtin_lane(
        self,
        ticket: AsyncJobTicket,
        update_step: Callable[[str, float | None], None],
    ) -> dict[str, Any]:
        """Default zero-dependency local/vault/P2 lane execution when no custom worker is injected."""
        update_step(f"Step 1/2: {ticket.worker_lane} で論点を整理中...", 45.0)
        if self._closed or ticket.cancel_event.is_set():
            return {"summary": "", "detail": ""}

        if ticket.worker_lane == "ssd_deep_vault" and self._deep_vault_executor_fn is not None:
            vault_ans = self._deep_vault_executor_fn(ticket.query_scrubbed)
            if vault_ans:
                update_step("Step 2/2: SSD Deep Vault 照合完了・要約を作成中...", 85.0)
                return {
                    "summary": f"さっきの調査が終わったよ。{vault_ans}",
                    "detail": str(vault_ans),
                }

        if ticket.worker_lane == "npu_p2_slice" and self._scheduler is not None:
            for slice_idx in range(2):
                if not self._wait_for_p0_clear(ticket):
                    return {"summary": "", "detail": ""}
                update_step(
                    f"Step {slice_idx + 1}/2: P2 空きスライスで調査中...",
                    55.0 + (slice_idx * 25.0),
                )
        else:
            update_step(f"Step 2/2: {ticket.worker_lane} 結果を要約中...", 85.0)

        short_topic = _compact_one_line(ticket.title, max_chars=48)
        summary = f"さっきの「{short_topic}」の調査が終わったよ。要点を HUD カードにまとめておいたよ。"
        detail = (
            f"対象: {ticket.query_scrubbed}\n"
            f"担当レーン: {ticket.worker_lane} ({ticket.worker_id or 'local'})\n"
            f"状態: 1-hop 非同期処理完了（PII 保護済み）"
        )
        return {"summary": summary, "detail": detail}

    def update_job_progress(
        self,
        job_id: str,
        step_text: str,
        *,
        progress_pct: float | None = None,
    ) -> dict[str, Any]:
        clean_step = _compact_one_line(
            deep_scrub_text(step_text, scrubber=self._scrubber),
            max_chars=160,
        )
        with self._lock:
            ticket = self._jobs.get(str(job_id))
            if ticket is None:
                raise KeyError(f"Unknown job_id: {job_id!r}")
            if self._closed or ticket.cancel_event.is_set() or ticket.state in TERMINAL_JOB_STATES:
                return ticket.to_public_dict()
            ticket.state = JOB_STATE_RUNNING_STEP
            ticket.current_step = clean_step
            if progress_pct is not None:
                ticket.progress_pct = max(0.0, min(99.0, float(progress_pct)))
            ticket.updated_ts = time.time()
            snap = ticket.to_public_dict(include_detail=False)

        with self._lock:
            if self._closed or ticket.cancel_event.is_set() or ticket.state in TERMINAL_JOB_STATES:
                return ticket.to_public_dict()
        self._publish_hud_job_event(
            event_type="job_progress",
            ticket_dict=snap,
            committed_text="",
            provisional_text=clean_step,
            emotion_hint="thinking",
            ttl_ms=3000,
        )
        return snap

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        emit_cancelled = False
        with self._lock:
            ticket = self._jobs.get(str(job_id))
            if ticket is None:
                raise KeyError(f"Unknown job_id: {job_id!r}")
            ticket.cancel_event.set()
            if ticket.state not in TERMINAL_JOB_STATES:
                ticket.state = JOB_STATE_CANCELLED
                ticket.current_step = "ユーザー要求によりキャンセル済み"
                ticket.finished_ts = time.time()
                ticket.updated_ts = ticket.finished_ts
                ticket.notification_state = NOTIF_STATE_DISMISSED
                ticket.hold_reason = None
                emit_cancelled = True
            elif ticket.notification_state in (NOTIF_STATE_PENDING, NOTIF_STATE_HELD):
                # Dismiss held/pending completion notification so a cancelled held job never speaks later
                ticket.notification_state = NOTIF_STATE_DISMISSED
                ticket.hold_reason = None
                ticket.current_step = "通知をキャンセル・破棄済み"
                ticket.updated_ts = time.time()
                emit_cancelled = True
            snap = ticket.to_public_dict()

        if emit_cancelled:
            self._publish_hud_job_event(
                event_type="job_cancelled",
                ticket_dict=snap,
                committed_text=f"ジョブ {snap['job_id']} をキャンセルしました。",
                emotion_hint="neutral",
                ttl_ms=3000,
            )
        return {"status": "ok", "job": snap}

    def get_job(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            ticket = self._jobs.get(str(job_id))
            if ticket is None:
                raise KeyError(f"Unknown job_id: {job_id!r}")
            snap = ticket.to_public_dict()
        return {"status": "ok", "job": snap, "turn_taking_gate": self._gate.get_state()}

    def list_jobs(self, *, state: str | None = None, limit: int = 50) -> dict[str, Any]:
        lim = max(1, min(self._max_jobs, int(limit)))
        state_filter = str(state).strip().lower() if state is not None and str(state).strip() else None
        if state_filter is not None and state_filter not in ALL_JOB_STATES:
            raise ValueError(f"Invalid job state filter {state!r}; expected {sorted(ALL_JOB_STATES)}")
        with self._lock:
            ids = list(reversed(self._job_order))
            items: list[dict[str, Any]] = []
            active_count = 0
            pending_notifs = 0
            for jid in ids:
                t = self._jobs.get(jid)
                if t is None:
                    continue
                if t.state in ACTIVE_JOB_STATES:
                    active_count += 1
                if t.state in (JOB_STATE_COMPLETED, JOB_STATE_FAILED) and t.notification_state in (
                    NOTIF_STATE_PENDING,
                    NOTIF_STATE_HELD,
                ):
                    pending_notifs += 1
                if state_filter and t.state != state_filter:
                    continue
                if len(items) < lim:
                    items.append(t.to_public_dict(include_detail=False))
        return {
            "status": "ok",
            "total": len(items),
            "active_count": active_count,
            "pending_notifications": pending_notifs,
            "jobs": items,
            "turn_taking_gate": self._gate.get_state(),
        }

    def get_live_progress_summary(self) -> dict[str, Any]:
        """Instant 0 ms non-blocking 1-line summary of active & recent jobs for P0 chat context."""
        t0 = time.perf_counter()
        with self._lock:
            active_lines: list[dict[str, Any]] = []
            recent_done: list[dict[str, Any]] = []
            for jid in reversed(self._job_order):
                t = self._jobs.get(jid)
                if t is None:
                    continue
                row = {
                    "job_id": t.job_id,
                    "title": t.title,
                    "state": t.state,
                    "worker_lane": t.worker_lane,
                    "current_step": t.current_step,
                    "progress_pct": round(float(t.progress_pct), 1),
                    "notification_state": t.notification_state,
                    "result_summary": t.result_summary if t.state == JOB_STATE_COMPLETED else "",
                }
                if t.state in ACTIVE_JOB_STATES:
                    active_lines.append(row)
                elif len(recent_done) < 3:
                    recent_done.append(row)

        summary_parts: list[str] = []
        for a in active_lines:
            summary_parts.append(
                f"[{a['job_id']}] {a['title']} — {a['current_step']} ({a['progress_pct']:.0f}%, {a['worker_lane']})"
            )
        if not summary_parts and recent_done:
            latest = recent_done[0]
            if latest["state"] == JOB_STATE_COMPLETED:
                summary_parts.append(
                    f"[{latest['job_id']}] {latest['title']} — 完了: {latest['result_summary']}"
                )
            else:
                summary_parts.append(f"[{latest['job_id']}] {latest['title']} — {latest['current_step']}")

        return deep_scrub_obj(
            {
                "active_count": len(active_lines),
                "recent_completed_count": len(recent_done),
                "active_jobs": active_lines,
                "recent_jobs": recent_done,
                "one_line_summary": " / ".join(summary_parts) if summary_parts else "現在実行中の裏ジョブはありません。",
                "lookup_ms": round((time.perf_counter() - t0) * 1000.0, 4),
            },
            scrubber=self._scrubber,
        )

    def format_progress_reply(self, *, persona_id: str = "ja_natural_default") -> tuple[str, dict[str, Any]]:
        """Format immediate non-blocking companion reply to a user's progress inquiry."""
        snap = self.get_live_progress_summary()
        active = snap["active_jobs"]
        recent = snap["recent_jobs"]
        persona = str(persona_id or "ja_natural_default").strip().lower()
        polite = ("concise" in persona) or ("tech" in persona)

        if active:
            top = active[0]
            if polite:
                text = (
                    f"バックグラウンド調査（{top['title']}）は現在進行中です。"
                    f"進捗: {top['current_step']}（{top['progress_pct']:.0f}%、レーン: {top['worker_lane']}）。"
                )
            else:
                text = (
                    f"いま裏で「{top['title']}」を進めているよ。"
                    f"現在の状況は「{top['current_step']}」（{top['progress_pct']:.0f}%）で、もうすぐまとまるよ。"
                )
        elif recent:
            top = recent[0]
            if top["state"] == JOB_STATE_COMPLETED:
                text = top["result_summary"] or f"「{top['title']}」の調査はもう終わっているよ。"
            else:
                text = f"「{top['title']}」は現在「{top['current_step']}」の状態だよ。"
        else:
            text = "今、裏で走っている調査ジョブはないよ。"
        return text, snap

    def update_turn_taking_state(
        self,
        *,
        vad_speaking: bool | None = None,
        tts_playing: bool | None = None,
        presence_mode: str | None = None,
        min_silence_gap_sec: float | None = None,
        speech_ended_now: bool = False,
        flush: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            self._gate.update(
                vad_speaking=vad_speaking,
                tts_playing=tts_playing,
                presence_mode=presence_mode,
                min_silence_gap_sec=min_silence_gap_sec,
                speech_ended_now=speech_ended_now,
            )
        flushed = self.flush_ready_notifications() if flush else []
        return {
            "status": "ok",
            "turn_taking_gate": self._gate.get_state(),
            "flushed_notifications": flushed,
            "flushed_count": len(flushed),
        }

    def flush_ready_notifications(
        self,
        *,
        speak_callback: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate Turn-Taking Gate one job at a time and deliver safely with zero collisions.

        Guarantees:
        - Re-evaluates the live Turn-Taking Gate immediately before EVERY job.
        - Emits at most ONE spoken report per flush cycle so multiple completed jobs never talk
          over each other; remaining ready jobs stay `held` until the next clear turn.
        - Never fires `speak_callback` or spoken HUD card if `vad_speaking`, `tts_playing`,
          `strict_silence`, `waiting_natural_pause`, cancellation, or registry shutdown occurs.
        """
        newly_delivered: list[dict[str, Any]] = []
        cb = speak_callback or self._speak_callback
        spoken_emitted_in_cycle = False

        with self._delivery_lock:
            with self._lock:
                if self._closed:
                    return []
                candidate_ids = list(self._job_order)

            for jid in candidate_ids:
                badge_payload: tuple[dict[str, Any], str] | None = None
                card_payload: tuple[dict[str, Any], dict[str, Any]] | None = None

                with self._lock:
                    if self._closed:
                        break
                    ticket = self._jobs.get(jid)
                    if ticket is None:
                        continue
                    if ticket.state not in (JOB_STATE_COMPLETED, JOB_STATE_FAILED):
                        continue
                    if ticket.notification_state not in (NOTIF_STATE_PENDING, NOTIF_STATE_HELD):
                        continue

                    decision = self._gate.evaluate()
                    if decision.delivery_mode == "spoken_and_hud" and spoken_emitted_in_cycle:
                        # Prevent multi-job self-collision within the same flush cycle
                        ticket.notification_state = NOTIF_STATE_HELD
                        ticket.hold_reason = "tts_playing"
                        ticket.current_step = "完了（直前の完了報告終了待ち）"
                        ticket.updated_ts = time.time()
                        if not ticket.badge_emitted:
                            ticket.badge_emitted = True
                            badge_payload = (ticket.to_public_dict(include_detail=False), "tts_playing")
                    elif decision.delivery_mode == "held":
                        ticket.notification_state = NOTIF_STATE_HELD
                        ticket.hold_reason = decision.hold_reason
                        ticket.current_step = f"完了（会話の切れ目待機中: {decision.hold_reason}）"
                        ticket.updated_ts = time.time()
                        if not ticket.badge_emitted:
                            ticket.badge_emitted = True
                            badge_payload = (
                                ticket.to_public_dict(include_detail=False),
                                str(decision.hold_reason or "held"),
                            )
                    elif decision.delivery_mode == "hud_card_only":
                        self._gate.record_delivery(spoken=False)
                        ticket.notification_state = NOTIF_STATE_DELIVERED_HUD_ONLY
                        ticket.hold_reason = decision.hold_reason
                        ticket.spoken_delivered = False
                        ticket.hud_card_delivered = True
                        ticket.current_step = "完了（strict_silence: HUD カード通知済み・音声抑止）"
                        ticket.updated_ts = time.time()
                        snap = ticket.to_public_dict()
                        notif = {
                            "job_id": snap["job_id"],
                            "title": snap["title"],
                            "state": snap["state"],
                            "worker_lane": snap["worker_lane"],
                            "delivery_mode": "hud_card_only",
                            "spoken_allowed": False,
                            "spoken_suppressed": True,
                            "hold_reason": "strict_silence",
                            "spoken_text": "",
                            "summary": snap["result_summary"],
                            "detail": snap["result_detail"],
                            "delivered_ts": round(ticket.updated_ts, 3),
                        }
                        self._delivered_notifications.append(notif)
                        newly_delivered.append(notif)
                        card_payload = (snap, notif)
                    else:
                        # delivery_mode == "spoken_and_hud" (first spoken job in this cycle)
                        safe_to_speak = self._gate.record_delivery(spoken=True)
                        if not safe_to_speak:
                            ticket.notification_state = NOTIF_STATE_HELD
                            ticket.hold_reason = "race_guard_hold"
                            continue
                        spoken_emitted_in_cycle = True
                        ticket.notification_state = NOTIF_STATE_DELIVERED_SPOKEN_AND_HUD
                        ticket.hold_reason = None
                        ticket.spoken_delivered = True
                        ticket.hud_card_delivered = True
                        ticket.current_step = "完了（音声報告・HUD カード通知済み）"
                        ticket.updated_ts = time.time()
                        snap = ticket.to_public_dict()
                        notif = {
                            "job_id": snap["job_id"],
                            "title": snap["title"],
                            "state": snap["state"],
                            "worker_lane": snap["worker_lane"],
                            "delivery_mode": "spoken_and_hud",
                            "spoken_allowed": True,
                            "spoken_suppressed": False,
                            "hold_reason": None,
                            "spoken_text": snap["result_summary"],
                            "summary": snap["result_summary"],
                            "detail": snap["result_detail"],
                            "delivered_ts": round(ticket.updated_ts, 3),
                        }
                        self._delivered_notifications.append(notif)
                        newly_delivered.append(notif)
                        card_payload = (snap, notif)

                if badge_payload is not None:
                    snap_b, reason_b = badge_payload
                    self._publish_hud_job_event(
                        event_type="job_ready_badge",
                        ticket_dict=snap_b,
                        committed_text="",
                        provisional_text=f"調査完了（切れ目待機中: {snap_b['title']}）",
                        emotion_hint="warm",
                        ttl_ms=6000,
                        extra_job_meta={
                            "delivery_mode": "held_badge",
                            "spoken_allowed": False,
                            "spoken_suppressed": True,
                            "hold_reason": reason_b,
                        },
                    )

                if card_payload is not None:
                    snap_c, notif_c = card_payload
                    self._publish_hud_job_event(
                        event_type="job_completed_card",
                        ticket_dict=snap_c,
                        committed_text=notif_c["summary"],
                        provisional_text="",
                        tts_commit_delta=notif_c["spoken_text"] if notif_c["spoken_allowed"] else "",
                        emotion_hint="alert" if snap_c["state"] == JOB_STATE_FAILED else "warm",
                        ttl_ms=12000,
                        extra_job_meta={
                            "delivery_mode": notif_c["delivery_mode"],
                            "spoken_allowed": notif_c["spoken_allowed"],
                            "spoken_suppressed": notif_c["spoken_suppressed"],
                            "hold_reason": notif_c["hold_reason"],
                            "detail_text": notif_c["detail"],
                        },
                    )
                    if notif_c["spoken_allowed"] and cb is not None and notif_c["spoken_text"]:
                        # Final atomic gate check right before invoking callback
                        can_fire = False
                        with self._lock:
                            if not self._closed:
                                d_now = self._gate.evaluate()
                                can_fire = d_now.delivery_mode == "spoken_and_hud"
                        if can_fire:
                            try:
                                cb(notif_c["spoken_text"], notif_c)
                            except Exception:
                                pass

        return newly_delivered

    def get_ready_notifications(self, *, flush: bool = True, consume: bool = False) -> dict[str, Any]:
        """Return delivered completion notifications & held jobs under Turn-Taking Gate."""
        if flush:
            self.flush_ready_notifications()
        with self._lock:
            delivered = list(self._delivered_notifications)
            if consume:
                self._delivered_notifications.clear()
            held: list[dict[str, Any]] = []
            for jid in self._job_order:
                t = self._jobs.get(jid)
                if t is not None and t.notification_state == NOTIF_STATE_HELD:
                    held.append(
                        {
                            "job_id": t.job_id,
                            "title": t.title,
                            "state": t.state,
                            "hold_reason": t.hold_reason,
                            "badge_emitted": bool(t.badge_emitted),
                        }
                    )
        return {
            "status": "ok",
            "delivered_count": len(delivered),
            "held_count": len(held),
            "notifications": delivered,
            "held_jobs": held,
            "turn_taking_gate": self._gate.get_state(),
        }

    def get_status_summary(self) -> dict[str, Any]:
        with self._lock:
            active_count = sum(1 for j in self._jobs.values() if j.state in ACTIVE_JOB_STATES)
            held_count = sum(1 for j in self._jobs.values() if j.notification_state == NOTIF_STATE_HELD)
            total_count = len(self._jobs)
        gate = self._gate.get_state()
        return {
            "total_jobs": total_count,
            "active_jobs": active_count,
            "held_notifications": held_count,
            "presence_mode": gate["presence_mode"],
            "vad_speaking": gate["vad_speaking"],
            "tts_playing": gate["tts_playing"],
            "turn_taking_collisions": gate["collision_count"],
        }

    def _publish_hud_job_event(
        self,
        *,
        event_type: str,
        ticket_dict: dict[str, Any],
        committed_text: str = "",
        provisional_text: str = "",
        tts_commit_delta: str = "",
        emotion_hint: str = "neutral",
        ttl_ms: int = 7000,
        extra_job_meta: Mapping[str, Any] | None = None,
    ) -> None:
        bus = self._hud_bus
        if bus is None or bus.is_closed:
            return
        jmeta: dict[str, Any] = {
            "job_id": ticket_dict.get("job_id"),
            "title": ticket_dict.get("title"),
            "state": ticket_dict.get("state"),
            "worker_lane": ticket_dict.get("worker_lane"),
            "worker_id": ticket_dict.get("worker_id"),
            "progress_pct": ticket_dict.get("progress_pct"),
            "current_step": ticket_dict.get("current_step"),
            "notification_state": ticket_dict.get("notification_state"),
        }
        if extra_job_meta:
            jmeta.update(dict(extra_job_meta))
        try:
            bus.publish(
                event_type=event_type,
                region_tag="top_right",
                speaker_label="AsyncDualBrain",
                source_text=str(ticket_dict.get("title") or ""),
                committed_text=committed_text,
                provisional_text=provisional_text,
                tts_commit_delta=tts_commit_delta,
                persona_id=str(ticket_dict.get("persona_id") or ""),
                style_mode="persona_explain",
                emotion_hint=emotion_hint,
                ttl_ms=ttl_ms,
                job_id=str(ticket_dict.get("job_id") or ""),
                job_meta=deep_scrub_obj(jmeta, scrubber=self._scrubber),
            )
        except Exception:
            pass

    def close(self) -> None:
        threads: list[threading.Thread] = []
        current = threading.current_thread()
        with self._lock:
            self._closed = True
            for ticket in self._jobs.values():
                ticket.cancel_event.set()
                if ticket.thread is not None and ticket.thread.is_alive() and ticket.thread is not current:
                    threads.append(ticket.thread)
        for th in threads:
            th.join(timeout=2.0)
