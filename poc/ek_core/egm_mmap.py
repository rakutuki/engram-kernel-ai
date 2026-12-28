"""Zero-copy mmap reader/writer and Multi-Mod Load-Order Blender for .egm (ABI v0.1).

Binary layout (01_MEMORY_AND_ENGRAM_SPEC.md §3.2):
  Header (64 bytes):
    magic: "EGM1" (4B)
    abi_version: uint16 (2B) = 1
    d_engram: uint16 (2B) = 256
    num_heads: uint8 (1B) = 2
    quant_type: uint8 (1B) = 1 (INT8_PER_SLOT_FP16_SCALE)
    hook_mask: uint16 (2B) = 0b11 (Hook1 + Hook2)
    num_slots: uint64 (8B)
    domain_signature: uint64 (8B)
    hash_algo: uint8 (1B) (1=XXH3_64, 2=BLAKE2B_64)
    reserved: 35B
  Slot Entry (264 bytes * num_slots, d_engram=256):
    verify_tag: uint32 (4B)  -- 0 means empty
    scale: fp16 (2B)
    salience: fp16 (2B)
    payload: int8[256] (256B) -- [0..127] Lexical, [128..255] Relational
"""

from __future__ import annotations

import math
import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .span_hasher import (
    HASH_ALGO_BLAKE2B_64,
    HASH_ALGO_XXH3_64,
    HAS_XXHASH,
    SpanProbe,
    probes_for_anchor,
)

HEADER_STRUCT = struct.Struct("<4sHHBBHQQB35x")
SLOT_STRUCT = struct.Struct("<Iee256b")
D_ENGRAM = 256
HEADER_SIZE = 64
SLOT_SIZE = 264

assert HEADER_STRUCT.size == HEADER_SIZE
assert SLOT_STRUCT.size == SLOT_SIZE


@dataclass(frozen=True)
class AnchorRecord:
    anchor: str
    vector_256: Sequence[float]  # Length 256 float vector ([0:128] Lex, [128:256] Rel)
    salience: float = 1.0


@dataclass(frozen=True)
class LookupResult:
    zero_flag: bool
    vector_256: list[float]  # Exact [0.0]*256 when zero_flag is True
    matched_mods: list[str]
    total_hits: int


def _next_power_of_two(n: int, min_slots: int = 64) -> int:
    p = min_slots
    while p < n:
        p <<= 1
    return p


def quantize_int8_slot(vec: Sequence[float]) -> tuple[float, tuple[int, ...]]:
    """Quantize a 256d float vector to symmetric INT8 + FP16-safe scale."""
    if len(vec) != D_ENGRAM:
        raise ValueError(f"Expected {D_ENGRAM} dims, got {len(vec)}")
    max_abs = max((abs(float(v)) for v in vec), default=0.0)
    if max_abs < 1e-8:
        return 0.0, (0,) * D_ENGRAM
    scale = max_abs / 127.0
    inv = 1.0 / scale
    q = tuple(max(-127, min(127, int(round(float(v) * inv)))) for v in vec)
    return scale, q


def build_egm_file(
    out_path: str | Path,
    records: Sequence[AnchorRecord],
    num_slots: int | None = None,
    num_heads: int = 2,
    hook_mask: int = 0b11,
    domain_signature: int = 0xEC01,
    prefer_xxh3: bool = True,
) -> Path:
    """Compile AnchorRecords into a 64-byte-aligned .egm flat binary cartridge.

    Uses multi-head open choice placement: each span places into the first empty
    candidate head slot (cutting table occupancy in half and avoiding self-collision).
    """
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    use_xxh3 = prefer_xxh3 and HAS_XXHASH
    algo_id = HASH_ALGO_XXH3_64 if use_xxh3 else HASH_ALGO_BLAKE2B_64

    if num_slots is None:
        # 3 spans per record * ~3x headroom => load factor <= 0.35
        est_entries = max(64, len(records) * 3 * 4)
        num_slots = _next_power_of_two(est_entries, min_slots=64)
    elif num_slots & (num_slots - 1) != 0 or num_slots < 64:
        num_slots = _next_power_of_two(num_slots, min_slots=64)

    slot_tags = [0] * num_slots
    slot_scales = [0.0] * num_slots
    slot_saliences = [0.0] * num_slots
    slot_payloads: list[tuple[int, ...] | None] = [None] * num_slots

    for rec in records:
        if rec.salience <= 0.0:
            continue
        scale, q_vec = quantize_int8_slot(rec.vector_256)
        sal = min(1.0, max(0.0, float(rec.salience)))
        all_probes = probes_for_anchor(rec.anchor, num_heads=num_heads, prefer_xxh3=use_xxh3)

        # Group candidate probes by span_len so we place 1 winner across num_heads
        by_span: dict[int, list[SpanProbe]] = {}
        for pr in all_probes:
            by_span.setdefault(pr.span_len, []).append(pr)

        for candidates in by_span.values():
            placed = False
            # 1. Place in first empty head slot (or update identical verify_tag)
            for pr in candidates:
                idx = pr.slot_index(num_slots)
                if slot_tags[idx] == 0 or slot_tags[idx] == pr.verify_tag:
                    slot_tags[idx] = pr.verify_tag
                    slot_scales[idx] = scale
                    slot_saliences[idx] = sal
                    slot_payloads[idx] = q_vec
                    placed = True
                    break
            if not placed:
                # 2. Fallback: replace lowest-salience head slot if new record is at least as salient
                worst_pr = min(candidates, key=lambda p: slot_saliences[p.slot_index(num_slots)])
                w_idx = worst_pr.slot_index(num_slots)
                if sal >= slot_saliences[w_idx]:
                    slot_tags[w_idx] = worst_pr.verify_tag
                    slot_scales[w_idx] = scale
                    slot_saliences[w_idx] = sal
                    slot_payloads[w_idx] = q_vec

    header_bytes = HEADER_STRUCT.pack(
        b"EGM1",
        1,  # abi_version
        D_ENGRAM,
        num_heads,
        1,  # quant_type = INT8_PER_SLOT_FP16_SCALE
        hook_mask,
        num_slots,
        domain_signature & 0xFFFFFFFFFFFFFFFF,
        algo_id,
    )

    empty_slot = b"\x00" * SLOT_SIZE
    with open(out, "wb") as f:
        f.write(header_bytes)
        for i in range(num_slots):
            tag = slot_tags[i]
            payload = slot_payloads[i]
            if tag == 0 or payload is None:
                f.write(empty_slot)
            else:
                f.write(SLOT_STRUCT.pack(tag, slot_scales[i], slot_saliences[i], *payload))
    return out


class EgmCartridge:
    """Zero-copy mmap reader for a single .egm cartridge (supports container byte offset)."""

    def __init__(
        self,
        mod_id: str,
        path: str | Path,
        override_mode: str = "blend",
        base_weight: float = 1.0,
        byte_offset: int = 0,
    ) -> None:
        if override_mode not in ("blend", "replace"):
            raise ValueError(f"override_mode must be 'blend' or 'replace', got {override_mode}")
        self.mod_id = mod_id
        self.path = Path(path)
        self.override_mode = override_mode
        self.base_weight = float(base_weight)
        self.byte_offset = byte_offset

        self._fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        file_size = os.fstat(self._fd).st_size
        self._mm = mmap.mmap(self._fd, file_size, access=mmap.ACCESS_READ)

        hdr = HEADER_STRUCT.unpack_from(self._mm, self.byte_offset)
        magic, abi_ver, d_eng, n_heads, q_type, h_mask, n_slots, dom_sig, algo_id = hdr
        if magic != b"EGM1":
            self.close()
            raise ValueError(f"Invalid .egm magic in {self.path}: {magic!r}")
        if d_eng != D_ENGRAM:
            self.close()
            raise ValueError(f"Unsupported d_engram={d_eng} (expected {D_ENGRAM})")

        self.abi_version = abi_ver
        self.num_heads = n_heads
        self.quant_type = q_type
        self.hook_mask = h_mask
        self.num_slots = n_slots
        self.domain_signature = dom_sig
        self.hash_algo = algo_id
        self._slots_base = self.byte_offset + HEADER_SIZE

    @property
    def prefer_xxh3(self) -> bool:
        return self.hash_algo == HASH_ALGO_XXH3_64

    def probe_slot(self, probe: SpanProbe) -> tuple[float, list[float]] | None:
        """O(1) slot lookup with 32-bit verify_tag hard filter (Stage 1 Null-Safe Gate)."""
        idx = probe.slot_index(self.num_slots)
        pos = self._slots_base + idx * SLOT_SIZE
        stored_tag = struct.unpack_from("<I", self._mm, pos)[0]
        if stored_tag != probe.verify_tag:
            return None

        unpacked = SLOT_STRUCT.unpack_from(self._mm, pos)
        scale = float(unpacked[1])
        salience = float(unpacked[2])
        if salience <= 0.0 or scale <= 0.0:
            return None
        dequant = [q * scale for q in unpacked[3:]]
        return salience, dequant

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fd", None) is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "EgmCartridge":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class EgmMultiModBlender:
    """Deterministic Load-Order resolver across multiple mounted .egm Mods.

    Evaluates longest spans first (12 -> 6 -> 3) from highest priority Mod down to
    lowest. When a higher-priority Mod with override_mode == 'replace' matches,
    lower-priority Mods are masked out cleanly so hotfix/lore patches never leak.
    """

    def __init__(self, cartridges_low_to_high: Sequence[EgmCartridge]) -> None:
        self.cartridges = list(cartridges_low_to_high)

    def query_probes(self, probes: Sequence[SpanProbe]) -> LookupResult:
        if not probes or not self.cartridges:
            return LookupResult(True, [0.0] * D_ENGRAM, [], 0)

        by_span: dict[int, list[SpanProbe]] = {}
        for pr in probes:
            by_span.setdefault(pr.span_len, []).append(pr)

        acc = [0.0] * D_ENGRAM
        total_weight = 0.0
        matched_set: dict[str, None] = {}
        hits = 0
        replace_floor_idx = 0  # Mask cartridges below a 'replace' hit on longer/equal spans

        matched_long_span = False
        for span_len in sorted(by_span.keys(), reverse=True):
            # When a high-specificity long span (6 or 12 chars) already matched, skip short
            # 3-char suffix probes to prevent spurious cross-Mod suffix collisions (e.g. Q0901 vs 9901).
            if span_len <= 3 and matched_long_span:
                continue
            candidates = by_span[span_len]
            span_boost = 1.0 + 0.25 * (0 if span_len <= 3 else (1 if span_len <= 6 else 2))

            for c_idx in range(len(self.cartridges) - 1, replace_floor_idx - 1, -1):
                cart = self.cartridges[c_idx]
                hit_pair: tuple[float, list[float]] | None = None
                for pr in candidates:
                    hit_pair = cart.probe_slot(pr)
                    if hit_pair is not None:
                        break
                if hit_pair is None:
                    continue

                salience, vec = hit_pair
                w = cart.base_weight * salience * span_boost
                for d in range(D_ENGRAM):
                    acc[d] += w * vec[d]
                total_weight += w
                matched_set[cart.mod_id] = None
                hits += 1
                if span_len >= 6:
                    matched_long_span = True

                if cart.override_mode == "replace":
                    # Prevent lower-priority Mods from bleeding into this span or shorter suffix sub-spans
                    replace_floor_idx = max(replace_floor_idx, c_idx)
                    break

        if hits == 0 or total_weight <= 1e-9:
            return LookupResult(True, [0.0] * D_ENGRAM, [], 0)

        inv_w = 1.0 / total_weight
        merged = [v * inv_w for v in acc]

        lex_norm = math.sqrt(sum(v * v for v in merged[:128]))
        rel_norm = math.sqrt(sum(v * v for v in merged[128:]))
        if lex_norm > 1e-8:
            s_lex = (1.0 / math.sqrt(2.0)) / lex_norm
            for i in range(128):
                merged[i] *= s_lex
        if rel_norm > 1e-8:
            s_rel = (1.0 / math.sqrt(2.0)) / rel_norm
            for i in range(128, 256):
                merged[i] *= s_rel

        return LookupResult(False, merged, list(matched_set.keys()), hits)
