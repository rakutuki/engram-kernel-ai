"""engram-kernel-ai Python Single-File Client SDK v1.0.

Zero external dependencies — relies strictly on the Python standard library
(`dataclasses`, `enum`, `http.client`, `json`, `re`, `time`, `typing`, `urllib`).
Drop this single file into any Python 3.10+ application, agent harness, or script.

Supported capabilities (v0.15.0 / SDK v1):
- `:18080` (resident micro-daemon) & `:18088` (isolated game launcher) endpoints
- `--startup-nonce` ownership handshake (`get_health`, `verify_startup_nonce`)
- `X-Engram-Priority` (`P0`/`P1`/`P2`) & `X-Engram-NPC-ID` request headers
- `roleplay_world` response metadata (`[mood]`, `dialogue_source`, `dialogue_bank_mode`)
- 50 Hz lip-sync & HUD SSE stream subscription (`stream_hud_events` on `GET /v1/hud/events`)
- Track C Async Dual-Brain job tickets (`/v1/jobs/*`) & Turn-Taking Gate control
- Mod management & pure-data introspection (`/v1/mods/*`)
"""

from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator, Mapping, Sequence

DEFAULT_DAEMON_URL = "http://127.0.0.1:18080"
DEFAULT_GAME_LAUNCHER_URL = "http://127.0.0.1:18088"
EXPECTED_SERVICE_ID = "engram-kernel-ai"

_MOOD_TAG_RE = re.compile(r"^\s*\[([a-zA-Z][a-zA-Z0-9_-]{0,23})\]")
_RESERVED_JOB_IDS = frozenset({"turn_taking", "ready_notifications"})


def _validate_job_id(job_id: str) -> str:
    cleaned = str(job_id or "").strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or cleaned in _RESERVED_JOB_IDS:
        raise ValueError(f"Invalid job_id: {job_id!r}")
    return cleaned


def _extract_job_dict(raw: Mapping[str, Any], *, context: str) -> Mapping[str, Any]:
    job_obj = raw.get("job")
    if isinstance(job_obj, Mapping) and str(job_obj.get("job_id") or "").strip():
        return job_obj
    if str(raw.get("job_id") or "").strip():
        return raw
    raise EngramKernelApiError(500, "invalid_job_response", f"Daemon response for {context} did not contain a valid job ticket")


class EngramPriority(str, Enum):
    """NPU preemptive scheduler priority levels (`X-Engram-Priority`)."""

    P0 = "p0"
    P1 = "p1"
    P2 = "p2"


class EngramKernelApiError(RuntimeError):
    """Raised when the engram-kernel-ai micro-daemon returns a non-2xx HTTP status."""

    def __init__(
        self,
        status_code: int,
        error_code: str,
        message: str,
        raw_body: str | None = None,
    ) -> None:
        super().__init__(f"engram-kernel-ai API error (HTTP {status_code}, {error_code}): {message}")
        self.status_code = int(status_code)
        self.error_code = str(error_code or "http_error")
        self.message = str(message)
        self.raw_body = raw_body


class StartupNonceMismatchError(RuntimeError):
    """Raised when `--startup-nonce` ownership verification fails."""


def extract_mood_tag(content: str) -> str | None:
    """Extract leading `[mood]` tag (e.g. `[happy]`, `[neutral]`) from assistant content."""
    if not content:
        return None
    m = _MOOD_TAG_RE.match(content)
    return m.group(1).lower() if m else None


@dataclass(frozen=True)
class HealthResponse:
    status: str
    startup_phase: str
    ready: bool
    service_id: str
    startup_nonce: str | None
    model_id: str
    device: str
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RoleplayMetadata:
    mod_kind: str | None
    roleplay_mod_id: str | None
    rp_subroute: str | None
    dialogue_source: str | None
    dialogue_bank_mode: str | None
    mood_tag: str | None
    beat_mood_tags: tuple[str, ...]
    matched_topic_id: str | None


@dataclass(frozen=True)
class ChatResponse:
    id: str
    model: str
    content: str
    finish_reason: str
    action: str
    gateway_route: str
    fsm_steps: int
    l1_engram_hits: int
    l2_chunks_used: tuple[str, ...]
    used_verified_l2_cache: bool
    delegated_worker_id: str | None
    turn_wall_ms: float
    ttft_ms: float
    tpot_ms: float
    throughput_tok_s: float
    tokens_generated: int
    profile: str
    persona: str
    roleplay: RoleplayMetadata
    async_job_id: str | None = None
    ack_latency_ms: float | None = None
    worker_lane: str | None = None
    job_blocking_ms: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VisemePeak:
    t_ms: int
    level: float
    viseme: str


@dataclass(frozen=True)
class LipSyncAudioMeta:
    duration_ms: float
    sample_rate: int
    peak_dbfs: float
    active_ratio: float
    rms_envelope_50hz: tuple[float, ...]
    viseme_peaks: tuple[VisemePeak, ...]


@dataclass(frozen=True)
class HudEvent:
    event_id: str
    seq: int
    timestamp: float
    event_type: str
    committed_text: str
    provisional_text: str
    tts_commit_delta: str
    emotion_hint: str
    persona_id: str
    utterance_id: str | None
    chunk_index: int | None
    is_final_chunk: bool | None
    audio_meta: LipSyncAudioMeta | None
    job_id: str | None
    job_meta: dict[str, Any] | None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TurnTakingGateState:
    vad_speaking: bool
    tts_playing: bool
    presence_mode: str
    min_silence_gap_sec: float
    can_speak_now: bool
    collision_count: int
    spoken_deliveries: int
    hud_only_deliveries: int
    held_evaluations: int


@dataclass(frozen=True)
class AsyncJobTicketView:
    job_id: str
    title: str
    query_scrubbed: str
    state: str
    ack_text: str
    ack_latency_ms: float
    worker_lane: str
    worker_id: str | None
    persona_id: str
    npc_id: str
    current_step: str
    progress_pct: float
    result_summary: str
    result_detail: str
    error_message: str | None
    notification_state: str
    hold_reason: str | None
    spoken_delivered: bool
    hud_card_delivered: bool
    delegation_hops: int
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JobNotificationView:
    job_id: str
    title: str
    state: str
    worker_lane: str
    delivery_mode: str
    spoken_allowed: bool
    spoken_suppressed: bool
    hold_reason: str | None
    spoken_text: str
    summary: str
    detail: str
    delivered_ts: float


@dataclass(frozen=True)
class JobNotificationsResponse:
    delivered_count: int
    held_count: int
    notifications: tuple[JobNotificationView, ...]
    held_jobs: tuple[dict[str, Any], ...]
    turn_taking_gate: TurnTakingGateState


def _parse_turn_taking(raw: Mapping[str, Any] | None) -> TurnTakingGateState:
    d = raw if isinstance(raw, Mapping) else {}
    return TurnTakingGateState(
        vad_speaking=bool(d.get("vad_speaking", False)),
        tts_playing=bool(d.get("tts_playing", False)),
        presence_mode=str(d.get("presence_mode") or "active"),
        min_silence_gap_sec=float(d.get("min_silence_gap_sec") or 0.0),
        can_speak_now=bool(d.get("can_speak_now", True)),
        collision_count=int(d.get("collision_count") or 0),
        spoken_deliveries=int(d.get("spoken_deliveries") or 0),
        hud_only_deliveries=int(d.get("hud_only_deliveries") or 0),
        held_evaluations=int(d.get("held_evaluations") or 0),
    )


def _parse_job_ticket(raw: Mapping[str, Any]) -> AsyncJobTicketView:
    return AsyncJobTicketView(
        job_id=str(raw.get("job_id") or ""),
        title=str(raw.get("title") or ""),
        query_scrubbed=str(raw.get("query_scrubbed") or ""),
        state=str(raw.get("state") or "queued"),
        ack_text=str(raw.get("ack_text") or ""),
        ack_latency_ms=float(raw.get("ack_latency_ms") or 0.0),
        worker_lane=str(raw.get("worker_lane") or ""),
        worker_id=str(raw["worker_id"]) if raw.get("worker_id") is not None else None,
        persona_id=str(raw.get("persona_id") or ""),
        npc_id=str(raw.get("npc_id") or "default"),
        current_step=str(raw.get("current_step") or ""),
        progress_pct=float(raw.get("progress_pct") or 0.0),
        result_summary=str(raw.get("result_summary") or ""),
        result_detail=str(raw.get("result_detail") or ""),
        error_message=str(raw["error_message"]) if raw.get("error_message") is not None else None,
        notification_state=str(raw.get("notification_state") or "pending"),
        hold_reason=str(raw["hold_reason"]) if raw.get("hold_reason") is not None else None,
        spoken_delivered=bool(raw.get("spoken_delivered", False)),
        hud_card_delivered=bool(raw.get("hud_card_delivered", False)),
        delegation_hops=int(raw.get("delegation_hops") or 1),
        raw=dict(raw),
    )


def _parse_lipsync(raw: Mapping[str, Any] | None) -> LipSyncAudioMeta | None:
    if not isinstance(raw, Mapping):
        return None
    rms_raw = raw.get("rms_envelope_50hz")
    rms = tuple(float(x) for x in rms_raw) if isinstance(rms_raw, Sequence) and not isinstance(rms_raw, (str, bytes)) else ()
    peaks_raw = raw.get("viseme_peaks")
    peaks: list[VisemePeak] = []
    if isinstance(peaks_raw, Sequence) and not isinstance(peaks_raw, (str, bytes)):
        for p in peaks_raw:
            if isinstance(p, Mapping):
                peaks.append(
                    VisemePeak(
                        t_ms=int(p.get("t_ms") or 0),
                        level=float(p.get("level") or 0.0),
                        viseme=str(p.get("viseme") or "sil"),
                    )
                )
    return LipSyncAudioMeta(
        duration_ms=float(raw.get("duration_ms") or 0.0),
        sample_rate=int(raw.get("sample_rate") or 0),
        peak_dbfs=float(raw.get("peak_dbfs") or -120.0),
        active_ratio=float(raw.get("active_ratio") or 0.0),
        rms_envelope_50hz=rms,
        viseme_peaks=tuple(peaks),
    )


def _parse_hud_event(raw: Mapping[str, Any]) -> HudEvent:
    return HudEvent(
        event_id=str(raw.get("event_id") or ""),
        seq=int(raw.get("seq") or 0),
        timestamp=float(raw.get("timestamp") or 0.0),
        event_type=str(raw.get("event_type") or "overlay"),
        committed_text=str(raw.get("committed_text") or ""),
        provisional_text=str(raw.get("provisional_text") or ""),
        tts_commit_delta=str(raw.get("tts_commit_delta") or ""),
        emotion_hint=str(raw.get("emotion_hint") or "neutral"),
        persona_id=str(raw.get("persona_id") or ""),
        utterance_id=str(raw["utterance_id"]) if raw.get("utterance_id") is not None else None,
        chunk_index=int(raw["chunk_index"]) if raw.get("chunk_index") is not None else None,
        is_final_chunk=bool(raw["is_final_chunk"]) if raw.get("is_final_chunk") is not None else None,
        audio_meta=_parse_lipsync(raw.get("audio_meta")),
        job_id=str(raw["job_id"]) if raw.get("job_id") is not None else None,
        job_meta=dict(raw["job_meta"]) if isinstance(raw.get("job_meta"), Mapping) else None,
        raw=dict(raw),
    )


class EngramKernelClient:
    """Zero-dependency HTTP & SSE client for the resident `engram-kernel-ai` micro-daemon."""

    def __init__(
        self,
        base_url: str = DEFAULT_DAEMON_URL,
        *,
        timeout_sec: float = 120.0,
        expected_startup_nonce: str | None = None,
    ) -> None:
        cleaned = str(base_url or "").strip().rstrip("/")
        parsed = urllib.parse.urlsplit(cleaned)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Invalid HTTP/HTTPS daemon URL: {base_url!r}")
        self.base_url = cleaned
        self._parsed_url = parsed
        self.timeout_sec = float(timeout_sec)
        self.expected_startup_nonce = expected_startup_nonce

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        query: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if query:
            qs = urllib.parse.urlencode(
                {k: v for k, v in query.items() if v is not None},
                doseq=False,
            )
            if qs:
                url = f"{url}?{qs}"
        headers: dict[str, str] = {"Accept": "application/json"}
        if extra_headers:
            for k, v in extra_headers.items():
                if v is not None and str(v).strip():
                    headers[str(k)] = str(v)

        data: bytes | None = None
        if payload is not None:
            data = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(data))
        elif method.upper() == "POST":
            data = b"{}"
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = "2"

        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw_text = resp.read().decode("utf-8")
                obj = json.loads(raw_text)
                if not isinstance(obj, dict):
                    raise EngramKernelApiError(int(resp.status), "invalid_json", f"Expected JSON object from {path}", raw_text)
                return obj
        except urllib.error.HTTPError as exc:
            raw_err = exc.read().decode("utf-8", errors="replace")
            err_code = "http_error"
            err_msg = raw_err or f"HTTP {exc.code}"
            try:
                parsed_err = json.loads(raw_err)
                if isinstance(parsed_err, dict):
                    err_code = str(parsed_err.get("error") or err_code)
                    err_msg = str(parsed_err.get("message") or err_msg)
            except Exception:
                pass
            raise EngramKernelApiError(int(exc.code), err_code, err_msg, raw_err) from exc

    # -------------------------------------------------------------------------
    # Health, Startup-Nonce Handshake & Status
    # -------------------------------------------------------------------------

    def get_health(self) -> HealthResponse:
        raw = self._request_json("GET", "/health")
        phase = str(raw.get("startup_phase") or raw.get("status") or "unknown")
        return HealthResponse(
            status=str(raw.get("status") or "unknown"),
            startup_phase=phase,
            ready=bool(raw.get("ready", phase == "ready" or raw.get("status") == "ok")),
            service_id=str(raw.get("service_id") or ""),
            startup_nonce=str(raw["startup_nonce"]) if raw.get("startup_nonce") is not None else None,
            model_id=str(raw.get("model_id") or ""),
            device=str(raw.get("device") or ""),
            raw=raw,
        )

    def verify_startup_nonce(self, expected_nonce: str | None = None) -> HealthResponse:
        """Verify `:18080` / `:18088` daemon ownership via `service_id` & `--startup-nonce`."""
        target = expected_nonce if expected_nonce is not None else self.expected_startup_nonce
        if not target or not str(target).strip():
            raise ValueError("expected_nonce must be non-empty")
        health = self.get_health()
        if health.service_id != EXPECTED_SERVICE_ID:
            raise StartupNonceMismatchError(
                f"Unexpected service_id {health.service_id!r}; expected {EXPECTED_SERVICE_ID!r}"
            )
        if health.startup_nonce != str(target):
            raise StartupNonceMismatchError(
                f"startup_nonce mismatch: expected {target!r}, got {health.startup_nonce!r}"
            )
        return health

    def get_status(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/status")

    # -------------------------------------------------------------------------
    # Chat Completions (Priority, NPC ID, Roleplay World Metadata, Async Job)
    # -------------------------------------------------------------------------

    def chat(
        self,
        user_prompt: str,
        *,
        persona: str | None = None,
        profile: str | None = None,
        system_prompt: str | None = None,
        model: str | None = None,
        priority: EngramPriority | str | None = None,
        npc_id: str | None = None,
        dialogue_bank_mode: str | None = None,
        async_job: bool = False,
        auto_async_triage: bool = False,
        worker_lane: str | None = None,
    ) -> ChatResponse:
        prompt = str(user_prompt or "").strip()
        if not prompt:
            raise ValueError("user_prompt must be non-empty")

        messages: list[dict[str, str]] = []
        if system_prompt and str(system_prompt).strip():
            messages.append({"role": "system", "content": str(system_prompt)})
        messages.append({"role": "user", "content": prompt})

        body: dict[str, Any] = {"messages": messages}
        if persona:
            body["persona"] = persona
        if profile:
            body["profile"] = profile
        if model:
            body["model"] = model
        if dialogue_bank_mode:
            body["dialogue_bank_mode"] = dialogue_bank_mode
        if async_job:
            body["async_job"] = True
        if auto_async_triage:
            body["auto_async_triage"] = True
        if worker_lane:
            body["worker_lane"] = worker_lane

        headers: dict[str, str] = {}
        if priority is not None:
            prio_val = priority.value if isinstance(priority, EngramPriority) else str(priority).strip().lower()
            headers["X-Engram-Priority"] = prio_val
            body["priority"] = prio_val
        if npc_id and str(npc_id).strip():
            headers["X-Engram-NPC-ID"] = str(npc_id).strip()
            body["npc_id"] = str(npc_id).strip()

        raw = self._request_json("POST", "/v1/chat/completions", payload=body, extra_headers=headers)
        choices = raw.get("choices") or []
        first = choices[0] if choices and isinstance(choices[0], Mapping) else {}
        msg = first.get("message") if isinstance(first.get("message"), Mapping) else {}
        content = str(msg.get("content") or "")
        meta = raw.get("ek_meta") if isinstance(raw.get("ek_meta"), Mapping) else {}
        san = meta.get("sanitize_meta") if isinstance(meta.get("sanitize_meta"), Mapping) else {}

        mood_tag = (
            str(san["mood_tag"]).lower()
            if san.get("mood_tag") is not None and str(san.get("mood_tag")).strip()
            else extract_mood_tag(content)
        )
        raw_beats = san.get("beat_mood_tags")
        beat_tags = (
            tuple(str(b).lower() for b in raw_beats)
            if isinstance(raw_beats, Sequence) and not isinstance(raw_beats, (str, bytes))
            else ()
        )
        rp_meta = RoleplayMetadata(
            mod_kind=str(meta["mod_kind"]) if meta.get("mod_kind") is not None else None,
            roleplay_mod_id=str(meta["roleplay_mod_id"]) if meta.get("roleplay_mod_id") is not None else None,
            rp_subroute=str(meta["rp_subroute"]) if meta.get("rp_subroute") is not None else None,
            dialogue_source=str(meta["dialogue_source"]) if meta.get("dialogue_source") is not None else None,
            dialogue_bank_mode=(
                str(meta["dialogue_bank_mode"]) if meta.get("dialogue_bank_mode") is not None else None
            ),
            mood_tag=mood_tag,
            beat_mood_tags=beat_tags,
            matched_topic_id=str(meta["matched_topic_id"]) if meta.get("matched_topic_id") is not None else None,
        )

        return ChatResponse(
            id=str(raw.get("id") or ""),
            model=str(raw.get("model") or ""),
            content=content,
            finish_reason=str(first.get("finish_reason") or ""),
            action=str(meta.get("action") or ""),
            gateway_route=str(meta.get("gateway_route") or ""),
            fsm_steps=int(meta.get("fsm_steps") or 0),
            l1_engram_hits=int(meta.get("l1_engram_hits") or 0),
            l2_chunks_used=tuple(str(c) for c in (meta.get("l2_chunks_used") or ())),
            used_verified_l2_cache=bool(meta.get("used_verified_l2_cache", False)),
            delegated_worker_id=(
                str(meta["delegated_worker_id"]) if meta.get("delegated_worker_id") is not None else None
            ),
            turn_wall_ms=float(meta.get("turn_wall_ms") or 0.0),
            ttft_ms=float(meta.get("ttft_ms") or 0.0),
            tpot_ms=float(meta.get("tpot_ms") or 0.0),
            throughput_tok_s=float(meta.get("throughput_tok_s") or 0.0),
            tokens_generated=int(meta.get("tokens_generated") or 0),
            profile=str(meta.get("profile") or ""),
            persona=str(meta.get("persona") or ""),
            roleplay=rp_meta,
            async_job_id=str(meta["async_job_id"]) if meta.get("async_job_id") is not None else None,
            ack_latency_ms=float(meta["ack_latency_ms"]) if meta.get("ack_latency_ms") is not None else None,
            worker_lane=str(meta["worker_lane"]) if meta.get("worker_lane") is not None else None,
            job_blocking_ms=float(meta["job_blocking_ms"]) if meta.get("job_blocking_ms") is not None else None,
            raw=raw,
        )

    # -------------------------------------------------------------------------
    # Track C Async Dual-Brain Jobs (`/v1/jobs/*`)
    # -------------------------------------------------------------------------

    def submit_job(
        self,
        query: str,
        *,
        title: str | None = None,
        worker_lane: str | None = None,
        persona: str | None = None,
        npc_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AsyncJobTicketView:
        cleaned_query = str(query or "").strip()
        if not cleaned_query:
            raise ValueError("query must be non-empty")
        body: dict[str, Any] = {"query": cleaned_query}
        if title is not None:
            body["title"] = title
        if worker_lane is not None:
            body["worker_lane"] = worker_lane
        if persona is not None:
            body["persona"] = persona
        if metadata is not None:
            body["metadata"] = dict(metadata)
        headers: dict[str, str] = {}
        if npc_id and str(npc_id).strip():
            headers["X-Engram-NPC-ID"] = str(npc_id).strip()
            body["npc_id"] = str(npc_id).strip()
        raw = self._request_json("POST", "/v1/jobs", payload=body, extra_headers=headers)
        return _parse_job_ticket(_extract_job_dict(raw, context="POST /v1/jobs"))

    def list_jobs(self, *, state: str | None = None, limit: int = 50) -> tuple[list[AsyncJobTicketView], TurnTakingGateState]:
        raw = self._request_json("GET", "/v1/jobs", query={"state": state, "limit": int(limit)})
        items = [_parse_job_ticket(j) for j in (raw.get("jobs") or []) if isinstance(j, Mapping)]
        return items, _parse_turn_taking(raw.get("turn_taking_gate"))

    def get_job(self, job_id: str) -> AsyncJobTicketView:
        jid = urllib.parse.quote(_validate_job_id(job_id), safe="")
        raw = self._request_json("GET", f"/v1/jobs/{jid}")
        return _parse_job_ticket(_extract_job_dict(raw, context=f"GET /v1/jobs/{jid}"))

    def cancel_job(self, job_id: str) -> AsyncJobTicketView:
        jid = urllib.parse.quote(_validate_job_id(job_id), safe="")
        raw = self._request_json("POST", f"/v1/jobs/{jid}/cancel", payload={})
        return _parse_job_ticket(_extract_job_dict(raw, context=f"POST /v1/jobs/{jid}/cancel"))

    def get_ready_notifications(
        self,
        *,
        flush: bool = True,
        consume: bool = False,
    ) -> JobNotificationsResponse:
        raw = self._request_json(
            "GET",
            "/v1/jobs/ready_notifications",
            query={"flush": "1" if flush else "0", "consume": "1" if consume else "0"},
        )
        notifs: list[JobNotificationView] = []
        for n in raw.get("notifications") or []:
            if isinstance(n, Mapping):
                notifs.append(
                    JobNotificationView(
                        job_id=str(n.get("job_id") or ""),
                        title=str(n.get("title") or ""),
                        state=str(n.get("state") or ""),
                        worker_lane=str(n.get("worker_lane") or ""),
                        delivery_mode=str(n.get("delivery_mode") or ""),
                        spoken_allowed=bool(n.get("spoken_allowed", False)),
                        spoken_suppressed=bool(n.get("spoken_suppressed", False)),
                        hold_reason=str(n["hold_reason"]) if n.get("hold_reason") is not None else None,
                        spoken_text=str(n.get("spoken_text") or ""),
                        summary=str(n.get("summary") or ""),
                        detail=str(n.get("detail") or ""),
                        delivered_ts=float(n.get("delivered_ts") or 0.0),
                    )
                )
        held = tuple(dict(h) for h in (raw.get("held_jobs") or []) if isinstance(h, Mapping))
        return JobNotificationsResponse(
            delivered_count=int(raw.get("delivered_count") or len(notifs)),
            held_count=int(raw.get("held_count") or len(held)),
            notifications=tuple(notifs),
            held_jobs=held,
            turn_taking_gate=_parse_turn_taking(raw.get("turn_taking_gate")),
        )

    def get_turn_taking_state(self) -> TurnTakingGateState:
        raw = self._request_json("GET", "/v1/jobs/turn_taking")
        return _parse_turn_taking(raw.get("turn_taking_gate"))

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
        body: dict[str, Any] = {"speech_ended_now": bool(speech_ended_now), "flush": bool(flush)}
        if vad_speaking is not None:
            body["vad_speaking"] = bool(vad_speaking)
        if tts_playing is not None:
            body["tts_playing"] = bool(tts_playing)
        if presence_mode is not None:
            body["presence_mode"] = str(presence_mode)
        if min_silence_gap_sec is not None:
            body["min_silence_gap_sec"] = float(min_silence_gap_sec)
        return self._request_json("POST", "/v1/jobs/turn_taking", payload=body)

    def wait_for_job(
        self,
        job_id: str,
        *,
        poll_interval_sec: float = 0.05,
        timeout_sec: float = 30.0,
    ) -> AsyncJobTicketView:
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        while True:
            job = self.get_job(job_id)
            if job.state in ("completed", "failed", "cancelled"):
                return job
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for async job {job_id!r} (last state={job.state!r})")
            time.sleep(max(0.01, float(poll_interval_sec)))

    # -------------------------------------------------------------------------
    # 50 Hz Lip-Sync & HUD SSE Subscription (`GET /v1/hud/events`)
    # -------------------------------------------------------------------------

    def stream_hud_events(
        self,
        *,
        replay: int = 0,
        max_events: int = 0,
        timeout_sec: float = 0.0,
    ) -> Iterator[HudEvent]:
        """Subscribe to `GET /v1/hud/events` SSE (50 Hz lip-sync chunks & Track C job cards)."""
        qs = urllib.parse.urlencode(
            {
                "replay": max(0, int(replay)),
                "max_events": max(0, int(max_events)),
                "timeout_sec": max(0.0, float(timeout_sec)),
            }
        )
        host = self._parsed_url.hostname or "127.0.0.1"
        port = self._parsed_url.port or (443 if self._parsed_url.scheme == "https" else 80)
        base_path = self._parsed_url.path.rstrip("/")
        sock_timeout = (float(timeout_sec) + 5.0) if timeout_sec > 0 else self.timeout_sec
        conn: http.client.HTTPConnection
        if self._parsed_url.scheme == "https":
            conn = http.client.HTTPSConnection(host, port, timeout=sock_timeout)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=sock_timeout)

        resp: http.client.HTTPResponse | None = None
        try:
            conn.request("GET", f"{base_path}/v1/hud/events?{qs}", headers={"Accept": "text/event-stream"})
            resp = conn.getresponse()
            if resp.status < 200 or resp.status >= 300:
                err_body = resp.read().decode("utf-8", errors="replace")
                err_code = "sse_error"
                err_msg = err_body or f"HTTP {resp.status}"
                try:
                    parsed_err = json.loads(err_body)
                    if isinstance(parsed_err, dict):
                        err_code = str(parsed_err.get("error") or err_code)
                        err_msg = str(parsed_err.get("message") or err_msg)
                except Exception:
                    pass
                raise EngramKernelApiError(resp.status, err_code, err_msg, err_body)

            data_lines: list[str] = []
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if line == "":
                    if data_lines:
                        payload_str = "\n".join(data_lines)
                        data_lines.clear()
                        try:
                            parsed = json.loads(payload_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(parsed, Mapping):
                            yield _parse_hud_event(parsed)
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
            if data_lines:
                try:
                    parsed = json.loads("\n".join(data_lines))
                    if isinstance(parsed, Mapping):
                        yield _parse_hud_event(parsed)
                except json.JSONDecodeError:
                    pass
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
            conn.close()

    # -------------------------------------------------------------------------
    # Profile & Mod Management / Introspection
    # -------------------------------------------------------------------------

    def switch_profile(
        self,
        *,
        profile: str | None = None,
        persona: str | None = None,
        load_order: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if profile is not None:
            body["profile"] = profile
        if persona is not None:
            body["persona"] = persona
        if load_order is not None:
            body["load_order"] = [str(m) for m in load_order]
        return self._request_json("POST", "/v1/mods/profile", payload=body)

    def mount_mod(self, mod_path: str, *, activate: bool = True) -> dict[str, Any]:
        return self._request_json("POST", "/v1/mods/mount", payload={"path": str(mod_path), "activate": bool(activate)})

    def unmount_mod(self, mod_id: str = "*") -> dict[str, Any]:
        return self._request_json("POST", "/v1/mods/unmount", payload={"mod_id": str(mod_id)})

    def introspect_mods(self, *, mod_id: str | None = None, include_shelf: bool = True) -> dict[str, Any]:
        return self._request_json(
            "GET",
            "/v1/mods/introspect",
            query={"mod_id": mod_id, "include_shelf": "1" if include_shelf else "0"},
        )
