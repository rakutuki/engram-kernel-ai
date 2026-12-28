"""Stage-20 Track 20-1: Single-NPU P0/P1/P2 Priority Scheduler & 1-Token Cooperative Preemption.

Serializes execution on the single 48 TOPS NPU (`Intel(R) AI Boost`) with 0 MB extra RAM and
zero pipeline recompilations (`compile_count == 1`):
  - `P0_REALTIME`    (0): Voice conversation, duplex translation, screen explain, speak_stream
  - `P1_INTERACTIVE` (1): Standard interactive `/v1/chat/completions`, `/v1/translate`, Cockpit UI
  - `P2_BACKGROUND`  (2): Ambient screen learning, idle reverie summaries, low-priority background work

Critical lock-free preemption guarantee:
  When `P0_REALTIME` arrives, it atomically increments `_p0_waiters` and sets `_p0_preempt_event`
  BEFORE waiting on NPU admission. Any in-flight `P2_BACKGROUND` generation checks
  `lease.should_abort()` inside its per-token OpenVINO streamer callback (`~22-30 ms/token`),
  returns `StreamingStatus.STOP` immediately, releases the NPU lease cleanly, and wakes `P0`.
"""

from __future__ import annotations

import heapq
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Iterator


class NPUPriority(IntEnum):
    P0_REALTIME = 0
    P1_INTERACTIVE = 1
    P2_BACKGROUND = 2

    @property
    def label(self) -> str:
        if self == NPUPriority.P0_REALTIME:
            return "p0"
        if self == NPUPriority.P1_INTERACTIVE:
            return "p1"
        return "p2"


_PRIORITY_ALIASES: dict[str, NPUPriority] = {
    "0": NPUPriority.P0_REALTIME,
    "p0": NPUPriority.P0_REALTIME,
    "p0_realtime": NPUPriority.P0_REALTIME,
    "realtime": NPUPriority.P0_REALTIME,
    "high": NPUPriority.P0_REALTIME,
    "1": NPUPriority.P1_INTERACTIVE,
    "p1": NPUPriority.P1_INTERACTIVE,
    "p1_interactive": NPUPriority.P1_INTERACTIVE,
    "interactive": NPUPriority.P1_INTERACTIVE,
    "normal": NPUPriority.P1_INTERACTIVE,
    "2": NPUPriority.P2_BACKGROUND,
    "p2": NPUPriority.P2_BACKGROUND,
    "p2_background": NPUPriority.P2_BACKGROUND,
    "background": NPUPriority.P2_BACKGROUND,
    "low": NPUPriority.P2_BACKGROUND,
}


def parse_npu_priority(
    value: Any,
    *,
    header_value: str | None = None,
    default: NPUPriority = NPUPriority.P1_INTERACTIVE,
) -> NPUPriority:
    """Parse priority from JSON body field or HTTP `X-Engram-Priority` header."""
    raw = value if value is not None and str(value).strip() != "" else header_value
    if raw is None or str(raw).strip() == "":
        return default
    if isinstance(raw, NPUPriority):
        return raw
    if isinstance(raw, int) and raw in (0, 1, 2):
        return NPUPriority(raw)
    key = str(raw).strip().lower()
    if key in _PRIORITY_ALIASES:
        return _PRIORITY_ALIASES[key]
    raise ValueError(
        f"Invalid priority {raw!r}; expected one of 'p0', 'p1', 'p2' (or realtime/interactive/background)"
    )


@dataclass
class ExecutionLease:
    """Active single-NPU execution lease returned by `PreemptibleNPUScheduler.acquire()`."""

    scheduler: "PreemptibleNPUScheduler"
    priority: NPUPriority
    label: str = ""
    cancel_event: threading.Event | None = None
    wait_ms: float = 0.0
    acquired_mono: float = field(default_factory=time.perf_counter)
    aborted: bool = False
    abort_reason: str = ""
    preempt_detected_mono: float | None = None

    def should_abort(self) -> tuple[bool, str]:
        """Lock-free check called on every generated token by the NPU streamer."""
        if self.cancel_event is not None and self.cancel_event.is_set():
            if not self.aborted:
                self.aborted = True
                self.abort_reason = "cancelled_by_barge_in"
                self.preempt_detected_mono = time.perf_counter()
            return True, "cancelled_by_barge_in"

        if self.priority == NPUPriority.P2_BACKGROUND and self.scheduler.has_p0_waiter():
            if not self.aborted:
                self.aborted = True
                self.abort_reason = "preempted_by_p0"
                self.preempt_detected_mono = time.perf_counter()
            return True, "preempted_by_p0"

        return False, ""

    @property
    def is_preempted(self) -> bool:
        return self.aborted and self.abort_reason == "preempted_by_p0"

    @property
    def is_barge_in_cancelled(self) -> bool:
        return self.aborted and self.abort_reason == "cancelled_by_barge_in"


class PreemptibleNPUScheduler:
    """Priority-ordered single-NPU execution scheduler with lock-free P0 preemption signal."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._p0_preempt_event = threading.Event()
        self._busy: bool = False
        self._active_priority: NPUPriority | None = None
        self._active_label: str = ""
        self._p0_waiters: int = 0
        self._p0_guard_refs: int = 0
        self._seq: int = 0
        # Min-heap of (priority_int, seq, label)
        self._waiters: list[tuple[int, int, str]] = []
        self._p0_arrived_while_p2_mono: float | None = None

        # Telemetry counters
        self._p0_count: int = 0
        self._p1_count: int = 0
        self._p2_count: int = 0
        self._preempt_count: int = 0
        self._barge_in_abort_count: int = 0
        self._last_preempt_latency_ms: float = 0.0
        self._max_preempt_latency_ms: float = 0.0
        self._last_p0_wait_ms: float = 0.0

    def has_p0_waiter(self) -> bool:
        """Lock-free O(1) check used inside the NPU per-token streamer callback."""
        return self._p0_preempt_event.is_set()

    def _sync_p0_event_locked(self) -> None:
        if self._p0_waiters > 0 or self._p0_guard_refs > 0:
            self._p0_preempt_event.set()
        else:
            self._p0_preempt_event.clear()

    @contextmanager
    def p0_arrival_guard(self) -> Iterator[None]:
        """Optional early P0 announcement before acquiring any auxiliary metadata lock."""
        with self._cond:
            self._p0_guard_refs += 1
            if self._busy and self._active_priority == NPUPriority.P2_BACKGROUND:
                if self._p0_arrived_while_p2_mono is None:
                    self._p0_arrived_while_p2_mono = time.perf_counter()
            self._sync_p0_event_locked()
        try:
            yield
        finally:
            with self._cond:
                self._p0_guard_refs = max(0, self._p0_guard_refs - 1)
                self._sync_p0_event_locked()

    @contextmanager
    def acquire(
        self,
        priority: NPUPriority = NPUPriority.P1_INTERACTIVE,
        *,
        cancel_event: threading.Event | None = None,
        label: str = "",
    ) -> Iterator[ExecutionLease]:
        """Acquire exclusive single-NPU execution lease in strict P0 > P1 > P2 priority order."""
        t_enter = time.perf_counter()
        prio = NPUPriority(int(priority))

        with self._cond:
            self._seq += 1
            my_seq = self._seq
            entry = (int(prio), my_seq, str(label or ""))
            heapq.heappush(self._waiters, entry)

            # CRITICAL: Announce P0 arrival BEFORE waiting on the NPU mutex!
            if prio == NPUPriority.P0_REALTIME:
                self._p0_waiters += 1
                if self._busy and self._active_priority == NPUPriority.P2_BACKGROUND:
                    if self._p0_arrived_while_p2_mono is None:
                        self._p0_arrived_while_p2_mono = t_enter
                self._sync_p0_event_locked()

            try:
                while self._busy or self._waiters[0][1] != my_seq:
                    self._cond.wait()
            except BaseException:
                # Cleanly remove cancelled waiter on exception
                self._waiters = [w for w in self._waiters if w[1] != my_seq]
                heapq.heapify(self._waiters)
                if prio == NPUPriority.P0_REALTIME:
                    self._p0_waiters = max(0, self._p0_waiters - 1)
                    self._sync_p0_event_locked()
                self._cond.notify_all()
                raise

            heapq.heappop(self._waiters)
            self._busy = True
            self._active_priority = prio
            self._active_label = str(label or "")
            if prio == NPUPriority.P0_REALTIME:
                self._p0_waiters = max(0, self._p0_waiters - 1)
                self._sync_p0_event_locked()
                self._p0_count += 1
            elif prio == NPUPriority.P1_INTERACTIVE:
                self._p1_count += 1
            else:
                self._p2_count += 1

            t_acquired = time.perf_counter()
            wait_ms = (t_acquired - t_enter) * 1000.0
            if prio == NPUPriority.P0_REALTIME:
                self._last_p0_wait_ms = wait_ms

        lease = ExecutionLease(
            scheduler=self,
            priority=prio,
            label=str(label or ""),
            cancel_event=cancel_event,
            wait_ms=wait_ms,
            acquired_mono=t_acquired,
        )

        try:
            yield lease
        finally:
            t_release = time.perf_counter()
            with self._cond:
                if lease.is_preempted:
                    self._preempt_count += 1
                    if self._p0_arrived_while_p2_mono is not None:
                        lat_ms = max(0.0, (t_release - self._p0_arrived_while_p2_mono) * 1000.0)
                        self._last_preempt_latency_ms = lat_ms
                        if lat_ms > self._max_preempt_latency_ms:
                            self._max_preempt_latency_ms = lat_ms
                        self._p0_arrived_while_p2_mono = None
                    elif lease.preempt_detected_mono is not None:
                        lat_ms = max(0.0, (t_release - lease.preempt_detected_mono) * 1000.0)
                        self._last_preempt_latency_ms = lat_ms
                        if lat_ms > self._max_preempt_latency_ms:
                            self._max_preempt_latency_ms = lat_ms
                elif lease.is_barge_in_cancelled:
                    self._barge_in_abort_count += 1
                elif prio == NPUPriority.P2_BACKGROUND:
                    # P2 completed naturally without preemption
                    self._p0_arrived_while_p2_mono = None

                self._busy = False
                self._active_priority = None
                self._active_label = ""
                self._cond.notify_all()

    def get_status(self) -> dict[str, Any]:
        """Return lightweight scheduler telemetry (microsecond snapshot, never waits on NPU)."""
        with self._cond:
            q_p0 = sum(1 for p, _, _ in self._waiters if p == int(NPUPriority.P0_REALTIME))
            q_p1 = sum(1 for p, _, _ in self._waiters if p == int(NPUPriority.P1_INTERACTIVE))
            q_p2 = sum(1 for p, _, _ in self._waiters if p == int(NPUPriority.P2_BACKGROUND))
            return {
                "status": "ok",
                "busy": self._busy,
                "active_priority": self._active_priority.label if self._active_priority is not None else None,
                "active_label": self._active_label or None,
                "p0_waiting_count": self._p0_waiters,
                "p0_preempt_signal": self._p0_preempt_event.is_set(),
                "queue_depths": {"p0": q_p0, "p1": q_p1, "p2": q_p2},
                "p0_count": self._p0_count,
                "p1_count": self._p1_count,
                "p2_count": self._p2_count,
                "preempt_count": self._preempt_count,
                "barge_in_abort_count": self._barge_in_abort_count,
                "last_preempt_latency_ms": round(self._last_preempt_latency_ms, 2),
                "max_preempt_latency_ms": round(self._max_preempt_latency_ms, 2),
                "last_p0_wait_ms": round(self._last_p0_wait_ms, 2),
            }
