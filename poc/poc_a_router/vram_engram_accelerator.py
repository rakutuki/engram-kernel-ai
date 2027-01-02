"""Stage 33-C Layer-3 VRAM-Pinned Engram Accelerator & Batch Lookup Engine.

Provides high-throughput vectorized and optional OpenVINO GPU-resident (`Gather` kernel)
lookup over `.egm` Binary ABI v0.1 cartridges pinned via frozen `IEngineBackend.pin_engram_to_device()`.

Hard Invariants:
- Zero modifications to `poc/ek_core/` (`0 bytes` diff vs `v0.2.0`).
- Zero `torch` import (pure Python + `numpy` + optional `openvino` GPU kernel).
- 100% numerical & semantic parity with `EgmMultiModBlender.query_probes()` (longest-span-first
  `12 -> 6 -> 3`, `>=6` skips `<=3`, high-to-low cartridge order, `override_mode == "replace"`,
  `lex[:128]` / `rel[128:256]` independent `1/sqrt(2)` normalization).
- Zero overhead on Tier-S NPU (`dram_prefetch` leaves accelerator disabled).
"""

from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from ek_core.egm_mmap import D_ENGRAM, HEADER_SIZE, SLOT_SIZE, EgmCartridge, LookupResult
from ek_core.span_hasher import RollingSpanHasher, SpanProbe

_INV_SQRT2 = 1.0 / math.sqrt(2.0)

_SLOT_DTYPE = np.dtype(
    [
        ("verify_tag", "<u4"),
        ("scale", "<f2"),
        ("salience", "<f2"),
        ("payload", "i1", (D_ENGRAM,)),
    ]
)
assert _SLOT_DTYPE.itemsize == SLOT_SIZE


def _extract_raw_bytes_view(cart: Any, pinned_buffer: Any | None = None) -> memoryview | np.ndarray | None:
    """Resolve raw uint8 buffer from an `ov.Tensor`, `bytes`, `np.ndarray`, or `EgmCartridge._mm`."""
    if pinned_buffer is not None:
        if isinstance(pinned_buffer, np.ndarray):
            return pinned_buffer.view(np.uint8).reshape(-1)
        data_attr = getattr(pinned_buffer, "data", None)
        if data_attr is not None:
            try:
                return np.asarray(data_attr, dtype=np.uint8).reshape(-1)
            except Exception:
                pass
        if isinstance(pinned_buffer, (bytes, bytearray, memoryview)):
            return np.frombuffer(pinned_buffer, dtype=np.uint8)

    mm = getattr(cart, "_mm", None)
    if mm is not None:
        return np.frombuffer(mm, dtype=np.uint8)
    cpath = getattr(cart, "path", None)
    if cpath is not None:
        try:
            return np.fromfile(str(cpath), dtype=np.uint8)
        except Exception:
            return None
    return None


@dataclass
class PinnedEgmTable:
    """Contiguous structured array view of a single ABI v0.1 `.egm` cartridge."""

    mod_id: str
    override_mode: str
    base_weight: float
    num_slots: int
    slot_mask: int | None
    verify_tags: np.ndarray  # uint32 [num_slots]
    scales: np.ndarray  # float32 [num_slots]
    salience: np.ndarray  # float32 [num_slots]
    payloads: np.ndarray  # int8 [num_slots, 256]
    raw_bytes_size: int
    prefer_xxh3: bool = True
    _gpu_compiled: Any = field(default=None, repr=False)
    _gpu_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def from_cartridge(
        cls,
        cart: EgmCartridge | Any,
        *,
        pinned_buffer: Any | None = None,
    ) -> "PinnedEgmTable":
        raw = _extract_raw_bytes_view(cart, pinned_buffer=pinned_buffer)
        if raw is None:
            raise ValueError(f"Cannot read raw bytes for .egm cartridge {getattr(cart, 'mod_id', 'unknown')}")

        byte_offset = int(getattr(cart, "byte_offset", 0))
        num_slots = int(getattr(cart, "num_slots", 0))
        slots_start = byte_offset + HEADER_SIZE
        slots_bytes = num_slots * SLOT_SIZE
        if num_slots <= 0 or len(raw) < slots_start + slots_bytes:
            raise ValueError(
                f"Invalid .egm buffer length={len(raw)} for num_slots={num_slots}, offset={byte_offset}"
            )

        # Always copy out of mmap / ov.Tensor so `OWNDATA == True` even when `num_slots == 1`,
        # preventing `BufferError` and Win32 handle leaks when `EgmCartridge.close()` is called.
        slot_slice = np.array(raw[slots_start : slots_start + slots_bytes], dtype=np.uint8, copy=True, order="C")
        structured = np.frombuffer(slot_slice.data, dtype=_SLOT_DTYPE, count=num_slots)

        verify_tags = np.array(structured["verify_tag"], dtype=np.uint32, copy=True, order="C")
        scales = np.array(structured["scale"], dtype=np.float32, copy=True, order="C")
        salience = np.array(structured["salience"], dtype=np.float32, copy=True, order="C")
        payloads = np.array(structured["payload"], dtype=np.int8, copy=True, order="C")
        del structured, slot_slice

        slot_mask = (num_slots - 1) if (num_slots & (num_slots - 1)) == 0 else None
        return cls(
            mod_id=str(getattr(cart, "mod_id", "unknown")),
            override_mode=str(getattr(cart, "override_mode", "blend")),
            base_weight=float(getattr(cart, "base_weight", 1.0)),
            num_slots=num_slots,
            slot_mask=slot_mask,
            verify_tags=verify_tags,
            scales=scales,
            salience=salience,
            payloads=payloads,
            raw_bytes_size=int(HEADER_SIZE + slots_bytes),
            prefer_xxh3=bool(getattr(cart, "prefer_xxh3", True)),
        )

    def ensure_gpu_gather_kernel(self, device: str = "GPU") -> bool:
        """Lazily compile an OpenVINO GPU-resident Gather+Dequantize kernel for batch lookup.

        Returns True when the compiled GPU kernel is ready, False if OpenVINO GPU is unavailable.
        """
        if self._gpu_compiled is not None:
            return True
        lock = self._gpu_lock or threading.Lock()
        with lock:
            if self._gpu_compiled is not None:
                return True
            try:
                import openvino as ov
                from openvino import opset13 as ops

                core = ov.Core()
                avail = [str(d).upper() for d in core.available_devices]
                target_dev = str(device or "GPU").upper()
                if not any(d == target_dev or d.startswith(f"{target_dev}.") for d in avail):
                    return False

                # Graph: indices [N] (int32) -> dequant_vectors [N, 256] (fp32) on GPU VRAM/USM
                idx_param = ops.parameter(ov.PartialShape([-1]), ov.Type.i32, name="slot_indices")
                payload_const = ops.constant(self.payloads)  # int8 [num_slots, 256] pinned in device memory
                scale_const = ops.constant(self.scales.reshape(-1, 1))  # fp32 [num_slots, 1]
                axis_0 = ops.constant(np.int64(0))

                gathered_i8 = ops.gather(payload_const, idx_param, axis_0)
                gathered_f32 = ops.convert(gathered_i8, ov.Type.f32)
                gathered_scale = ops.gather(scale_const, idx_param, axis_0)
                dequant = ops.multiply(gathered_f32, gathered_scale)
                res = ops.result(dequant, name="dequant_vectors")

                ov_model = ov.Model([res], [idx_param], f"vram_egm_gather_{self.mod_id[:24]}")
                self._gpu_compiled = core.compile_model(
                    ov_model,
                    target_dev,
                    {"INFERENCE_PRECISION_HINT": "f32"},
                )
                return True
            except Exception:
                return False

    def gather_dequant_gpu(self, slot_indices: np.ndarray) -> np.ndarray | None:
        """Execute batched GPU-resident Gather+Dequantize returning float32 `[N, 256]`."""
        if self._gpu_compiled is None or slot_indices.size == 0:
            return None
        idx_i32 = np.ascontiguousarray(slot_indices, dtype=np.int32).reshape(-1)
        lock = self._gpu_lock or threading.Lock()
        with lock:
            req = self._gpu_compiled.create_infer_request()
            req.infer({0: idx_i32})
            return np.asarray(req.get_output_tensor(0).data, dtype=np.float32).copy()

    def probe_first_hit(self, indices: np.ndarray, tags: np.ndarray) -> tuple[int, float, float] | None:
        """Vectorized Stage-1 verify_tag + positive salience/scale check; returns first hit `(slot_idx, salience, scale)`."""
        if indices.size == 0:
            return None
        stored_tags = self.verify_tags[indices]
        mask = stored_tags == tags
        if not np.any(mask):
            return None
        cand_pos = np.flatnonzero(mask)
        for p in cand_pos:
            s_idx = int(indices[p])
            sal = float(self.salience[s_idx])
            sc = float(self.scales[s_idx])
            if sal > 0.0 and sc > 0.0:
                return s_idx, sal, sc
        return None


class VRAMPinnedEngramBlender:
    """Layer-3 drop-in accelerated blender with exact `EgmMultiModBlender` semantics.

    Exposes `cartridges` and `query_probes(probes) -> LookupResult` so it can accelerate
    `HostRouterFSM` and `ResidentKernelRuntime` without touching `poc/ek_core/`.
    """

    def __init__(
        self,
        cartridges_low_to_high: Sequence[EgmCartridge | Any],
        *,
        pinned_buffers: dict[str, Any] | None = None,
        cache_max_entries: int = 512,
        enable_gpu_kernel: bool = False,
        gpu_device: str = "GPU",
        gpu_batch_min_hits: int = 8,
    ) -> None:
        self.cartridges = list(cartridges_low_to_high)
        self._gpu_device = str(gpu_device or "GPU")
        self._gpu_batch_min_hits = max(1, int(gpu_batch_min_hits))
        self._cache_max_entries = max(0, int(cache_max_entries))

        buffers = pinned_buffers or {}
        self._tables: list[PinnedEgmTable] = []
        for cart in self.cartridges:
            mid = str(getattr(cart, "mod_id", "unknown"))
            tbl = PinnedEgmTable.from_cartridge(cart, pinned_buffer=buffers.get(mid))
            self._tables.append(tbl)

        self._gpu_kernel_ready = False
        if enable_gpu_kernel and self._tables:
            self.warm_gpu_kernels(device=self._gpu_device)

        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[tuple[int, int, int], ...], LookupResult] = OrderedDict()
        self._single_queries = 0
        self._batch_queries = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._gpu_gather_calls = 0
        self._total_lookup_us = 0.0
        self._last_lookup_us = 0.0

    def warm_gpu_kernels(self, device: str | None = None) -> bool:
        """Compile GPU-resident Gather kernels for all indexed cartridges."""
        target = str(device or self._gpu_device or "GPU")
        ok_all = bool(self._tables)
        for tbl in self._tables:
            if not tbl.ensure_gpu_gather_kernel(device=target):
                ok_all = False
        self._gpu_kernel_ready = ok_all
        return ok_all

    def invalidate_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    @staticmethod
    def _make_cache_key(probes: Sequence[SpanProbe]) -> tuple[tuple[int, int, int, int], ...]:
        return tuple((int(p.span_len), int(p.head_idx), int(p.hash64), int(p.verify_tag)) for p in probes)

    def _compute_slots_for_table(self, tbl: PinnedEgmTable, hashes: np.ndarray) -> np.ndarray:
        if tbl.slot_mask is not None:
            return (hashes & np.uint64(tbl.slot_mask)).astype(np.int64)
        return (hashes % np.uint64(tbl.num_slots)).astype(np.int64)

    def _query_probes_uncached(self, probes: Sequence[SpanProbe]) -> LookupResult:
        if not probes or not self._tables:
            return LookupResult(True, [0.0] * D_ENGRAM, [], 0)

        by_span_hashes: dict[int, list[int]] = {}
        by_span_tags: dict[int, list[int]] = {}
        for pr in probes:
            sl = int(pr.span_len)
            by_span_hashes.setdefault(sl, []).append(int(pr.hash64))
            by_span_tags.setdefault(sl, []).append(int(pr.verify_tag))

        acc = np.zeros(D_ENGRAM, dtype=np.float64)
        total_weight = 0.0
        matched_set: dict[str, None] = {}
        hits = 0
        replace_floor_idx = 0
        matched_long_span = False

        for span_len in sorted(by_span_hashes.keys(), reverse=True):
            if span_len <= 3 and matched_long_span:
                continue
            hashes_arr = np.asarray(by_span_hashes[span_len], dtype=np.uint64)
            tags_arr = np.asarray(by_span_tags[span_len], dtype=np.uint32)
            span_boost = 1.0 + 0.25 * (0 if span_len <= 3 else (1 if span_len <= 6 else 2))

            for c_idx in range(len(self._tables) - 1, replace_floor_idx - 1, -1):
                tbl = self._tables[c_idx]
                idxs = self._compute_slots_for_table(tbl, hashes_arr)
                hit = tbl.probe_first_hit(idxs, tags_arr)
                if hit is None:
                    continue
                s_idx, sal, sc = hit
                w = tbl.base_weight * sal * span_boost
                acc += (w * sc) * tbl.payloads[s_idx].astype(np.float64)
                total_weight += w
                matched_set[tbl.mod_id] = None
                hits += 1
                if span_len >= 6:
                    matched_long_span = True
                if tbl.override_mode == "replace":
                    replace_floor_idx = max(replace_floor_idx, c_idx)
                    break

        return self._finalize_lookup(acc, total_weight, list(matched_set.keys()), hits)

    @staticmethod
    def _finalize_lookup(
        acc: np.ndarray,
        total_weight: float,
        matched_mods: list[str],
        hits: int,
    ) -> LookupResult:
        if hits == 0 or total_weight <= 1e-9:
            return LookupResult(True, [0.0] * D_ENGRAM, [], 0)
        merged = acc * (1.0 / total_weight)
        lex_norm = float(np.linalg.norm(merged[:128]))
        rel_norm = float(np.linalg.norm(merged[128:]))
        if lex_norm > 1e-8:
            merged[:128] *= _INV_SQRT2 / lex_norm
        if rel_norm > 1e-8:
            merged[128:] *= _INV_SQRT2 / rel_norm
        return LookupResult(False, merged.tolist(), matched_mods, hits)

    def query_probes(self, probes: Sequence[SpanProbe]) -> LookupResult:
        """Drop-in replacement for `EgmMultiModBlender.query_probes` with LRU cache + SIMD table lookup."""
        t0 = time.perf_counter()
        if not probes or not self._tables:
            elapsed_us = (time.perf_counter() - t0) * 1e6
            with self._lock:
                self._single_queries += 1
                self._last_lookup_us = elapsed_us
                self._total_lookup_us += elapsed_us
            return LookupResult(True, [0.0] * D_ENGRAM, [], 0)

        key = self._make_cache_key(probes) if self._cache_max_entries > 0 else None
        if key is not None:
            with self._lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self._single_queries += 1
                    self._cache_hits += 1
                    elapsed_us = (time.perf_counter() - t0) * 1e6
                    self._last_lookup_us = elapsed_us
                    self._total_lookup_us += elapsed_us
                    return LookupResult(
                        cached.zero_flag,
                        list(cached.vector_256),
                        list(cached.matched_mods),
                        int(cached.total_hits),
                    )

        res = self._query_probes_uncached(probes)
        elapsed_us = (time.perf_counter() - t0) * 1e6
        with self._lock:
            self._single_queries += 1
            self._cache_misses += 1
            self._last_lookup_us = elapsed_us
            self._total_lookup_us += elapsed_us
            if key is not None:
                self._cache[key] = LookupResult(
                    res.zero_flag,
                    list(res.vector_256),
                    list(res.matched_mods),
                    int(res.total_hits),
                )
                self._cache.move_to_end(key)
                while len(self._cache) > self._cache_max_entries:
                    self._cache.popitem(last=False)
        return res

    def query_probes_batch(
        self,
        probes_list: Sequence[Sequence[SpanProbe]],
        *,
        use_gpu_gather: bool = False,
    ) -> list[LookupResult]:
        """Batch-resolve multiple NPC/client probe sets; uses OpenVINO GPU Gather when enabled & ready."""
        t0 = time.perf_counter()
        n = len(probes_list)
        if n == 0:
            return []
        if not self._tables:
            with self._lock:
                self._batch_queries += 1
            return [LookupResult(True, [0.0] * D_ENGRAM, [], 0) for _ in range(n)]

        # Phase 1: collect winning (table_idx, slot_idx, weight, mod_id) hits across all queries
        # so payload dequantization can be dispatched in a single batched GPU Gather call per table.
        query_hits: list[list[tuple[int, int, float, str]]] = [[] for _ in range(n)]
        per_table_gather: dict[int, list[tuple[int, int, float]]] = {}
        total_hit_count = 0

        for q_idx, probes in enumerate(probes_list):
            if not probes:
                continue
            by_span_hashes: dict[int, list[int]] = {}
            by_span_tags: dict[int, list[int]] = {}
            for pr in probes:
                sl = int(pr.span_len)
                by_span_hashes.setdefault(sl, []).append(int(pr.hash64))
                by_span_tags.setdefault(sl, []).append(int(pr.verify_tag))

            replace_floor_idx = 0
            matched_long_span = False
            for span_len in sorted(by_span_hashes.keys(), reverse=True):
                if span_len <= 3 and matched_long_span:
                    continue
                hashes_arr = np.asarray(by_span_hashes[span_len], dtype=np.uint64)
                tags_arr = np.asarray(by_span_tags[span_len], dtype=np.uint32)
                span_boost = 1.0 + 0.25 * (0 if span_len <= 3 else (1 if span_len <= 6 else 2))

                for c_idx in range(len(self._tables) - 1, replace_floor_idx - 1, -1):
                    tbl = self._tables[c_idx]
                    idxs = self._compute_slots_for_table(tbl, hashes_arr)
                    hit = tbl.probe_first_hit(idxs, tags_arr)
                    if hit is None:
                        continue
                    s_idx, sal, _sc = hit
                    w = tbl.base_weight * sal * span_boost
                    query_hits[q_idx].append((c_idx, s_idx, w, tbl.mod_id))
                    per_table_gather.setdefault(c_idx, []).append((q_idx, s_idx, w))
                    total_hit_count += 1
                    if span_len >= 6:
                        matched_long_span = True
                    if tbl.override_mode == "replace":
                        replace_floor_idx = max(replace_floor_idx, c_idx)
                        break

        # Phase 2: batched payload dequantize (GPU Gather kernel or vectorized NumPy gather)
        acc_batch = np.zeros((n, D_ENGRAM), dtype=np.float64)
        weight_batch = np.zeros(n, dtype=np.float64)
        gpu_calls = 0

        for c_idx, entries in per_table_gather.items():
            tbl = self._tables[c_idx]
            q_indices = [e[0] for e in entries]
            s_indices = np.asarray([e[1] for e in entries], dtype=np.int64)
            weights = np.asarray([e[2] for e in entries], dtype=np.float64)

            dequant_vecs: np.ndarray | None = None
            if use_gpu_gather and tbl._gpu_compiled is not None and len(entries) >= self._gpu_batch_min_hits:
                dequant_vecs = tbl.gather_dequant_gpu(s_indices)
                if dequant_vecs is not None:
                    gpu_calls += 1

            if dequant_vecs is None:
                sc_vec = tbl.scales[s_indices].astype(np.float64)[:, None]
                dequant_vecs = tbl.payloads[s_indices].astype(np.float64) * sc_vec

            scaled = dequant_vecs.astype(np.float64) * weights[:, None]
            np.add.at(acc_batch, q_indices, scaled)
            np.add.at(weight_batch, q_indices, weights)

        results: list[LookupResult] = []
        for q_idx in range(n):
            q_h = query_hits[q_idx]
            if not q_h:
                results.append(LookupResult(True, [0.0] * D_ENGRAM, [], 0))
                continue
            matched_mods = list(dict.fromkeys(m for _, _, _, m in q_h))
            results.append(self._finalize_lookup(acc_batch[q_idx], float(weight_batch[q_idx]), matched_mods, len(q_h)))

        elapsed_us = (time.perf_counter() - t0) * 1e6
        with self._lock:
            self._batch_queries += 1
            self._gpu_gather_calls += gpu_calls
            self._last_lookup_us = elapsed_us / max(1, n)
            self._total_lookup_us += elapsed_us
        return results

    def query_texts_batch(
        self,
        texts: Sequence[str],
        *,
        use_gpu_gather: bool = False,
    ) -> list[LookupResult]:
        """Hash and batch-resolve raw prompt strings across all pinned cartridges."""
        prefer_xxh3 = all(t.prefer_xxh3 for t in self._tables) if self._tables else True
        hasher = RollingSpanHasher(prefer_xxh3=prefer_xxh3)
        probes_list = [hasher.scan_prompt_text(str(txt or "")) for txt in texts]
        return self.query_probes_batch(probes_list, use_gpu_gather=use_gpu_gather)

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            total_single = int(self._single_queries)
            hits = int(self._cache_hits)
            misses = int(self._cache_misses)
            denom = max(1, total_single + int(self._batch_queries))
            return {
                "active": bool(self._tables),
                "backend_kind": "ov_gpu_gather" if self._gpu_kernel_ready else "vectorized_pinned_np",
                "gpu_kernel_ready": bool(self._gpu_kernel_ready),
                "gpu_device": self._gpu_device,
                "indexed_mods": [t.mod_id for t in self._tables],
                "indexed_slots": int(sum(t.num_slots for t in self._tables)),
                "indexed_bytes": int(sum(t.raw_bytes_size for t in self._tables)),
                "single_queries": total_single,
                "batch_queries": int(self._batch_queries),
                "gpu_gather_calls": int(self._gpu_gather_calls),
                "cache_entries": int(len(self._cache)),
                "cache_max_entries": int(self._cache_max_entries),
                "cache_hits": hits,
                "cache_misses": misses,
                "cache_hit_rate": round(hits / max(1, hits + misses), 4),
                "avg_lookup_us": round(self._total_lookup_us / denom, 2),
                "last_lookup_us": round(self._last_lookup_us, 2),
            }
