"""Stage 33-C Layer-3 Concurrent NPC Request Multiplexer (Tier-M GPU Scaling & Tier-S Compatible).

Coordinates concurrent multi-NPC / multi-client requests on top of `PreemptibleNPUScheduler`
without modifying frozen `poc/ek_core/` (0 bytes diff) and without disturbing Tier-S NPU
single-slot preemption behavior.

Design Principles:
1. Tier-S (`supports_dynamic_batching=False`, NPU): keeps strict 1-slot serial execution
   (`max_prep_concurrency=1`, `max_fast_lane_concurrency=1`, `max_infer_concurrency=1`) so
   the 1.0 GB RAM / NPU footprint and Stage 21/24 preemption semantics remain 100% unchanged.
2. Tier-M (`supports_dynamic_batching=True`, GPU):
   - Stage 1 (Prep Lane): allows up to `max_prep_concurrency` (default 4) concurrent threads
     for read-only L1 VRAM-Pinned Engram / L2 lookup & prompt preparation.
   - Fast Lane (`bank_direct` / non-LLM routes): allows up to `max_fast_lane_concurrency`
     (default 4) concurrent completions without waiting behind an active GPU LLM generation.
   - Stage 2 (Infer Lane): enforces strict `P0_REALTIME > P1_INTERACTIVE > P2_BACKGROUND`
     priority plus per-NPC round-robin fairness within the same priority tier so a single
     chatty NPC cannot starve sibling NPCs, bounded by `max_queue_depth` backpressure.
3. Zero `torch` import; pure Python standard library (`threading`, `heapq`, `collections`).
"""

from __future__ import annotations

import heapq
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

from .npu_preempt_scheduler import (
    ExecutionLease,
    NPUPriority,
    PreemptibleNPUScheduler,
)


class MultiplexQueueFullError(RuntimeError):
    """Raised when incoming concurrent requests exceed `max_queue_depth`."""


class MultiplexTimeoutError(TimeoutError):
    """Raised when a queued request exceeds `queue_timeout_s` waiting for an execution slot."""


@dataclass(frozen=True)
class MultiplexConfig:
    """Capability-driven concurrency and backpressure parameters."""

    tier: str = "S"
    supports_dynamic_batching: bool = False
    max_prep_concurrency: int = 1
    max_fast_lane_concurrency: int = 1
    max_infer_concurrency: int = 1
    max_queue_depth: int = 32
    queue_timeout_s: float = 30.0
    fair_npc_scheduling: bool = True

    @classmethod
    def from_capabilities(
        cls,
        capabilities: Any | None = None,
        *,
        tier: str | None = None,
        max_queue_depth: int = 32,
        queue_timeout_s: float = 30.0,
    ) -> "MultiplexConfig":
        """Build tier-appropriate concurrency limits from HAL `EngineCapabilities`."""
        eff_tier = str(tier or getattr(capabilities, "tier", "S") or "S").strip().upper()
        dyn_batch = bool(getattr(capabilities, "supports_dynamic_batching", False))
        is_tier_m_plus = eff_tier in ("M", "L") or dyn_batch
        if is_tier_m_plus:
            return cls(
                tier=eff_tier if eff_tier in ("M", "L") else "M",
                supports_dynamic_batching=True,
                max_prep_concurrency=4,
                max_fast_lane_concurrency=4,
                max_infer_concurrency=1,
                max_queue_depth=max(4, int(max_queue_depth)),
                queue_timeout_s=max(0.1, float(queue_timeout_s)),
                fair_npc_scheduling=True,
            )
        return cls(
            tier="S",
            supports_dynamic_batching=False,
            max_prep_concurrency=1,
            max_fast_lane_concurrency=1,
            max_infer_concurrency=1,
            max_queue_depth=max(4, int(max_queue_depth)),
            queue_timeout_s=max(0.1, float(queue_timeout_s)),
            fair_npc_scheduling=True,
        )


@dataclass
class MultiplexLease:
    """Lease returned by `NPCRequestMultiplexer.acquire_*` context managers."""

    request_id: int
    npc_id: str
    priority: NPUPriority
    lane: str
    queue_wait_ms: float
    overtook_lower_priority: bool = False
    npu_lease: ExecutionLease | None = None
    _started_mono: float = field(default_factory=time.perf_counter, repr=False)

    def should_abort(self) -> tuple[bool, str]:
        """Delegate cooperative preemption check to underlying `ExecutionLease` if present."""
        if self.npu_lease is not None:
            return self.npu_lease.should_abort()
        return False, ""

    @property
    def aborted(self) -> bool:
        return bool(self.npu_lease.aborted) if self.npu_lease is not None else False

    @property
    def abort_reason(self) -> str:
        return str(self.npu_lease.abort_reason) if self.npu_lease is not None else ""

    @property
    def is_preempted(self) -> bool:
        return bool(self.npu_lease.is_preempted) if self.npu_lease is not None else False

    @property
    def is_barge_in_cancelled(self) -> bool:
        return bool(self.npu_lease.is_barge_in_cancelled) if self.npu_lease is not None else False

    @property
    def wait_ms(self) -> float:
        extra = float(self.npu_lease.wait_ms) if self.npu_lease is not None else 0.0
        return float(self.queue_wait_ms) + extra

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self._started_mono) * 1000.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(round((pct / 100.0) * (len(ordered) - 1)))
    idx = max(0, min(len(ordered) - 1, idx))
    return float(ordered[idx])


def normalize_npc_id(
    npc_id: str | None = None,
    *,
    header_npc_id: str | None = None,
    model: str | None = None,
    default: str = "default",
) -> str:
    """Resolve a sanitized NPC / client routing identifier for fairness and telemetry."""
    for cand in (npc_id, header_npc_id, model):
        s = str(cand or "").strip()
        if s:
            return s[:64]
    return default


class NPCRequestMultiplexer:
    """Priority + per-NPC fair multiplexer with parallel prep/fast lanes for Tier-M GPU."""

    def __init__(
        self,
        config: MultiplexConfig | None = None,
        *,
        scheduler: PreemptibleNPUScheduler | None = None,
        max_latency_samples: int = 256,
        max_tracked_npcs: int = 512,
    ) -> None:
        self._config = config or MultiplexConfig()
        self._scheduler = scheduler
        self._max_tracked_npcs = max(32, int(max_tracked_npcs))
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._prep_cond = threading.Condition(self._lock)
        self._fast_cond = threading.Condition(self._lock)

        self._next_req_id = 0
        self._next_seq = 0

        # Active slot counts
        self._active_prep = 0
        self._active_fast = 0
        self._active_infer = 0
        self._peak_concurrent = 0

        # Priority + Start-Time Fair Queuing (STFQ) min-heap for infer lane:
        # Entry: (prio_int, fairness_rank, seq, req_id, npc_id)
        self._infer_waiters: list[tuple[int, int, int, int, str]] = []
        self._queued_by_prio_npc: dict[tuple[int, str], int] = {}
        self._npc_dispatch_epoch: dict[tuple[int, str], int] = {}
        self._virtual_epoch_by_prio: dict[int, int] = {}

        # Metrics
        self._total_requests = 0
        self._completed_requests = 0
        self._fast_lane_bypasses = 0
        self._p0_overtakes = 0
        self._rejected_queue_full = 0
        self._timed_out = 0
        self._aborted_requests = 0
        self._error_requests = 0
        self._queue_wait_samples: deque[float] = deque(maxlen=max(16, int(max_latency_samples)))
        self._total_ms_samples: deque[float] = deque(maxlen=max(16, int(max_latency_samples)))
        self._per_npc: dict[str, dict[str, Any]] = {}

    @property
    def config(self) -> MultiplexConfig:
        with self._lock:
            return self._config

    def reconfigure(self, config: MultiplexConfig) -> None:
        """Dynamically switch limits (e.g. when `switch_core_profile()` moves Tier-S <-> Tier-M)."""
        with self._lock:
            self._config = config
            self._prep_cond.notify_all()
            self._fast_cond.notify_all()
            self._cond.notify_all()

    def reconfigure_for_capabilities(self, capabilities: Any | None, *, tier: str | None = None) -> MultiplexConfig:
        cfg = MultiplexConfig.from_capabilities(
            capabilities,
            tier=tier,
            max_queue_depth=self._config.max_queue_depth,
            queue_timeout_s=self._config.queue_timeout_s,
        )
        self.reconfigure(cfg)
        return cfg

    def _ensure_npc_bucket_locked(self, npc_id: str) -> dict[str, Any]:
        bucket = self._per_npc.get(npc_id)
        if bucket is None:
            if len(self._per_npc) >= self._max_tracked_npcs:
                # Evict oldest idle NPC entries to keep memory strictly bounded under dynamic IDs
                for cand_id in list(self._per_npc.keys()):
                    if len(self._per_npc) < self._max_tracked_npcs:
                        break
                    if self._per_npc[cand_id].get("active", 0) == 0:
                        self._per_npc.pop(cand_id, None)
            bucket = {
                "active": 0,
                "completed": 0,
                "fast_lane": 0,
                "aborted": 0,
                "errors": 0,
                "total_ms_sum": 0.0,
                "queue_wait_ms_sum": 0.0,
            }
            self._per_npc[npc_id] = bucket
        return bucket

    def _prune_dispatch_epochs_locked(self) -> None:
        if len(self._npc_dispatch_epoch) <= self._max_tracked_npcs * 2:
            return
        for key in list(self._npc_dispatch_epoch.keys()):
            if len(self._npc_dispatch_epoch) <= self._max_tracked_npcs:
                break
            if key not in self._queued_by_prio_npc:
                self._npc_dispatch_epoch.pop(key, None)

    def _update_peak_locked(self) -> None:
        total_active = self._active_prep + self._active_fast + self._active_infer
        if total_active > self._peak_concurrent:
            self._peak_concurrent = total_active

    @contextmanager
    def acquire_prep(
        self,
        *,
        npc_id: str = "default",
        priority: NPUPriority = NPUPriority.P1_INTERACTIVE,
        timeout_s: float | None = None,
    ) -> Iterator[MultiplexLease]:
        """Acquire a Stage-1 parallel preparation slot (L1/L2 lookup, prompt assembly)."""
        eff_npc = normalize_npc_id(npc_id)
        t_enter = time.perf_counter()
        deadline = None if timeout_s is None else (t_enter + max(0.01, float(timeout_s)))
        with self._lock:
            self._next_req_id += 1
            req_id = self._next_req_id
            while self._active_prep >= self._config.max_prep_concurrency:
                if deadline is not None:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        self._timed_out += 1
                        raise MultiplexTimeoutError(f"Prep lane timed out for npc={eff_npc}")
                    self._prep_cond.wait(timeout=rem)
                else:
                    self._prep_cond.wait()
            self._active_prep += 1
            self._update_peak_locked()
            wait_ms = (time.perf_counter() - t_enter) * 1000.0
        lease = MultiplexLease(
            request_id=req_id,
            npc_id=eff_npc,
            priority=priority,
            lane="prep",
            queue_wait_ms=wait_ms,
        )
        try:
            yield lease
        finally:
            with self._lock:
                self._active_prep = max(0, self._active_prep - 1)
                self._prep_cond.notify_all()

    @contextmanager
    def acquire_fast_lane(
        self,
        *,
        npc_id: str = "default",
        priority: NPUPriority = NPUPriority.P1_INTERACTIVE,
        timeout_s: float | None = None,
    ) -> Iterator[MultiplexLease]:
        """Acquire a non-LLM fast-lane slot (e.g. `DialogueBank` `bank_direct` hits).

        Bypasses the LLM inference queue so multiple NPCs hitting DialogueBank can respond
        in parallel even while GPU LLM generation is busy on another NPC.
        """
        eff_npc = normalize_npc_id(npc_id)
        t_enter = time.perf_counter()
        eff_timeout = self._config.queue_timeout_s if timeout_s is None else max(0.01, float(timeout_s))
        deadline = t_enter + eff_timeout
        with self._lock:
            self._next_req_id += 1
            req_id = self._next_req_id
            self._total_requests += 1
            while self._active_fast >= self._config.max_fast_lane_concurrency:
                rem = deadline - time.perf_counter()
                if rem <= 0:
                    self._timed_out += 1
                    raise MultiplexTimeoutError(f"Fast lane timed out for npc={eff_npc}")
                self._fast_cond.wait(timeout=rem)
            self._active_fast += 1
            self._fast_lane_bypasses += 1
            self._update_peak_locked()
            bucket = self._ensure_npc_bucket_locked(eff_npc)
            bucket["active"] += 1
            wait_ms = (time.perf_counter() - t_enter) * 1000.0
            self._queue_wait_samples.append(wait_ms)

        lease = MultiplexLease(
            request_id=req_id,
            npc_id=eff_npc,
            priority=priority,
            lane="fast_lane",
            queue_wait_ms=wait_ms,
        )
        failed = False
        try:
            yield lease
        except Exception:
            failed = True
            raise
        finally:
            total_ms = (time.perf_counter() - t_enter) * 1000.0
            with self._lock:
                self._active_fast = max(0, self._active_fast - 1)
                self._completed_requests += 1
                if failed:
                    self._error_requests += 1
                self._total_ms_samples.append(total_ms)
                bucket = self._ensure_npc_bucket_locked(eff_npc)
                bucket["active"] = max(0, bucket["active"] - 1)
                bucket["completed"] += 1
                bucket["fast_lane"] += 1
                if failed:
                    bucket["errors"] += 1
                bucket["total_ms_sum"] += total_ms
                bucket["queue_wait_ms_sum"] += wait_ms
                self._fast_cond.notify_all()

    @contextmanager
    def acquire_infer(
        self,
        *,
        npc_id: str = "default",
        priority: NPUPriority = NPUPriority.P1_INTERACTIVE,
        cancel_event: threading.Event | None = None,
        label: str = "npc_infer",
        timeout_s: float | None = None,
        scheduler: PreemptibleNPUScheduler | None = None,
    ) -> Iterator[MultiplexLease]:
        """Acquire a Stage-2 LLM inference slot with priority + per-NPC round-robin fairness."""
        eff_npc = normalize_npc_id(npc_id)
        eff_sched = scheduler if scheduler is not None else self._scheduler
        t_enter = time.perf_counter()
        eff_timeout = self._config.queue_timeout_s if timeout_s is None else max(0.01, float(timeout_s))
        deadline = t_enter + eff_timeout

        p0_ctx = (
            eff_sched.p0_arrival_guard()
            if (eff_sched is not None and priority == NPUPriority.P0_REALTIME)
            else None
        )
        if p0_ctx is not None:
            p0_ctx.__enter__()

        removed_from_queue = False
        overtook = False
        entry: tuple[int, int, int, int, str] | None = None
        try:
            with self._lock:
                if len(self._infer_waiters) >= self._config.max_queue_depth:
                    self._rejected_queue_full += 1
                    raise MultiplexQueueFullError(
                        f"NPC multiplexer queue full ({len(self._infer_waiters)}/{self._config.max_queue_depth})"
                    )
                self._next_req_id += 1
                req_id = self._next_req_id
                self._next_seq += 1
                seq = self._next_seq
                self._total_requests += 1

                # Start-Time Fair Queuing (STFQ) per-NPC fairness rank:
                # Floor every newcomer at the current priority virtual epoch so a burst of fresh
                # NPC IDs can never starve an existing resident NPC, while sibling NPCs within
                # the same burst interleave fairly instead of letting one NPC monopolize the lane.
                prio_int = int(priority)
                prio_key = (prio_int, eff_npc)
                if self._config.fair_npc_scheduling:
                    v_ep = self._virtual_epoch_by_prio.get(prio_int, 0)
                    npc_q = self._queued_by_prio_npc.get(prio_key, 0)
                    base_ep = max(self._npc_dispatch_epoch.get(prio_key, 0), v_ep)
                    fairness_rank = base_ep + npc_q
                else:
                    fairness_rank = 0

                overtook = any(w[0] > prio_int for w in self._infer_waiters)
                entry = (prio_int, int(fairness_rank), seq, req_id, eff_npc)
                heapq.heappush(self._infer_waiters, entry)
                self._queued_by_prio_npc[prio_key] = self._queued_by_prio_npc.get(prio_key, 0) + 1

                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        self._remove_waiter_locked(entry)
                        removed_from_queue = True
                        self._aborted_requests += 1
                        raise MultiplexTimeoutError(f"Request cancelled while queued for npc={eff_npc}")
                    if (
                        self._active_infer < self._config.max_infer_concurrency
                        and self._infer_waiters
                        and self._infer_waiters[0][3] == req_id
                    ):
                        popped = heapq.heappop(self._infer_waiters)
                        popped_rank = popped[1]
                        removed_from_queue = True
                        self._decrement_npc_queue_locked(prio_int, eff_npc)
                        self._active_infer += 1
                        if self._config.fair_npc_scheduling:
                            cur_v = self._virtual_epoch_by_prio.get(prio_int, 0)
                            self._virtual_epoch_by_prio[prio_int] = max(cur_v, popped_rank)
                            self._npc_dispatch_epoch[prio_key] = popped_rank + 1
                            self._prune_dispatch_epochs_locked()
                        if overtook and priority == NPUPriority.P0_REALTIME:
                            self._p0_overtakes += 1
                        self._update_peak_locked()
                        bucket = self._ensure_npc_bucket_locked(eff_npc)
                        bucket["active"] += 1
                        wait_ms = (time.perf_counter() - t_enter) * 1000.0
                        self._queue_wait_samples.append(wait_ms)
                        break

                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        self._remove_waiter_locked(entry)
                        removed_from_queue = True
                        self._timed_out += 1
                        raise MultiplexTimeoutError(
                            f"Infer lane timed out after {eff_timeout:.2f}s for npc={eff_npc}"
                        )
                    self._cond.wait(timeout=min(rem, 0.05))
        except BaseException:
            if not removed_from_queue and entry is not None:
                with self._lock:
                    self._remove_waiter_locked(entry)
            if p0_ctx is not None:
                p0_ctx.__exit__(None, None, None)
            raise

        # Release early P0 guard before acquiring scheduler (scheduler.acquire sets its own P0 event)
        if p0_ctx is not None:
            p0_ctx.__exit__(None, None, None)
            p0_ctx = None

        failed = False
        aborted = False
        sched_ctx = (
            eff_sched.acquire(priority, cancel_event=cancel_event, label=f"{label}:{eff_npc}")
            if eff_sched is not None
            else None
        )
        sched_entered = False
        npu_lease: ExecutionLease | None = None
        try:
            if sched_ctx is not None:
                npu_lease = sched_ctx.__enter__()
                sched_entered = True
            lease = MultiplexLease(
                request_id=req_id,
                npc_id=eff_npc,
                priority=priority,
                lane="infer",
                queue_wait_ms=wait_ms,
                overtook_lower_priority=overtook,
                npu_lease=npu_lease,
            )
            yield lease
            if npu_lease is not None and npu_lease.aborted:
                aborted = True
        except BaseException:
            failed = True
            raise
        finally:
            if sched_ctx is not None and sched_entered:
                sched_ctx.__exit__(None, None, None)
            total_ms = (time.perf_counter() - t_enter) * 1000.0
            with self._lock:
                self._active_infer = max(0, self._active_infer - 1)
                if self._config.fair_npc_scheduling:
                    cur_v = self._virtual_epoch_by_prio.get(prio_int, 0)
                    self._virtual_epoch_by_prio[prio_int] = max(cur_v, popped_rank + 1)
                self._completed_requests += 1
                if aborted:
                    self._aborted_requests += 1
                if failed:
                    self._error_requests += 1
                self._total_ms_samples.append(total_ms)
                bucket = self._ensure_npc_bucket_locked(eff_npc)
                bucket["active"] = max(0, bucket["active"] - 1)
                bucket["completed"] += 1
                if aborted:
                    bucket["aborted"] += 1
                if failed:
                    bucket["errors"] += 1
                bucket["total_ms_sum"] += total_ms
                bucket["queue_wait_ms_sum"] += wait_ms
                self._cond.notify_all()

    def _decrement_npc_queue_locked(self, prio_int: int, npc_id: str) -> None:
        key = (prio_int, npc_id)
        cur = self._queued_by_prio_npc.get(key, 0)
        if cur <= 1:
            self._queued_by_prio_npc.pop(key, None)
        else:
            self._queued_by_prio_npc[key] = cur - 1

    def _remove_waiter_locked(self, entry: tuple[int, int, int, int, str]) -> None:
        try:
            self._infer_waiters.remove(entry)
            heapq.heapify(self._infer_waiters)
            self._decrement_npc_queue_locked(entry[0], entry[4])
            self._cond.notify_all()
        except ValueError:
            pass

    def get_status(self) -> dict[str, Any]:
        """Return thread-safe multiplexer configuration and latency/fairness telemetry."""
        with self._lock:
            cfg = self._config
            qw = list(self._queue_wait_samples)
            tm = list(self._total_ms_samples)
            per_npc_summary: dict[str, dict[str, Any]] = {}
            for npc, st in sorted(self._per_npc.items()):
                comp = int(st["completed"])
                per_npc_summary[npc] = {
                    "active": int(st["active"]),
                    "completed": comp,
                    "fast_lane": int(st["fast_lane"]),
                    "aborted": int(st["aborted"]),
                    "errors": int(st["errors"]),
                    "avg_ms": round(float(st["total_ms_sum"]) / max(1, comp), 2),
                    "avg_queue_wait_ms": round(float(st["queue_wait_ms_sum"]) / max(1, comp), 2),
                }
            return {
                "enabled": True,
                "tier": cfg.tier,
                "supports_dynamic_batching": bool(cfg.supports_dynamic_batching),
                "max_prep_concurrency": int(cfg.max_prep_concurrency),
                "max_fast_lane_concurrency": int(cfg.max_fast_lane_concurrency),
                "max_infer_concurrency": int(cfg.max_infer_concurrency),
                "max_queue_depth": int(cfg.max_queue_depth),
                "fair_npc_scheduling": bool(cfg.fair_npc_scheduling),
                "active_prep": int(self._active_prep),
                "active_fast_lane": int(self._active_fast),
                "active_infer": int(self._active_infer),
                "queued_infer": int(len(self._infer_waiters)),
                "peak_concurrent_requests": int(self._peak_concurrent),
                "total_requests": int(self._total_requests),
                "completed_requests": int(self._completed_requests),
                "fast_lane_bypasses": int(self._fast_lane_bypasses),
                "p0_overtakes": int(self._p0_overtakes),
                "rejected_queue_full": int(self._rejected_queue_full),
                "timed_out": int(self._timed_out),
                "aborted_requests": int(self._aborted_requests),
                "error_requests": int(self._error_requests),
                "queue_wait_ms_p50": round(_percentile(qw, 50.0), 3),
                "queue_wait_ms_p95": round(_percentile(qw, 95.0), 3),
                "total_ms_p50": round(_percentile(tm, 50.0), 3),
                "total_ms_p95": round(_percentile(tm, 95.0), 3),
                "per_npc": per_npc_summary,
            }
