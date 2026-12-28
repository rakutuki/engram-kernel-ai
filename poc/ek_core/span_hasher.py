"""Tokenizer-agnostic Rolling UTF-8 Canonical Span Hasher (ABI v0.1).

Extracts trailing normalized codepoint spans (Span-S=3, Span-M=6, Span-L=12)
independent of any LLM tokenizer so .egm cartridges remain portable across
Gemma, Llama/SmolLM, Qwen, and future custom EK-1.5B cores.
"""

from __future__ import annotations

import hashlib
import struct
import unicodedata
from dataclasses import dataclass
from typing import Iterable

try:
    import xxhash as _xxhash
    HAS_XXHASH = True
except ImportError:
    _xxhash = None
    HAS_XXHASH = False

SPAN_LENGTHS: tuple[int, ...] = (3, 6, 12)
HEAD_SEEDS: tuple[int, ...] = (0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9)

HASH_ALGO_XXH3_64 = 1
HASH_ALGO_BLAKE2B_64 = 2


@dataclass(frozen=True)
class SpanProbe:
    span_len: int
    head_idx: int
    hash64: int
    verify_tag: int  # Non-zero upper 32-bit tag (0 is reserved for empty slots)

    def slot_index(self, num_slots: int) -> int:
        # num_slots is power-of-two in standard .egm tables
        if num_slots & (num_slots - 1) == 0:
            return self.hash64 & (num_slots - 1)
        return self.hash64 % num_slots


def normalize_canonical(text: str) -> str:
    """Apply NFKC + ASCII lowercase + contiguous whitespace collapse."""
    if not text:
        return ""
    norm = unicodedata.normalize("NFKC", text)
    out_chars: list[str] = []
    prev_space = False
    for ch in norm:
        if "A" <= ch <= "Z":
            ch = chr(ord(ch) + 32)
        if ch.isspace():
            if not prev_space:
                out_chars.append(" ")
                prev_space = True
        else:
            out_chars.append(ch)
            prev_space = False
    return "".join(out_chars)


def hash64_seeded(utf8_bytes: bytes, seed: int, prefer_xxh3: bool = True) -> tuple[int, int]:
    """Compute deterministic 64-bit hash and return (hash64, algo_id)."""
    if prefer_xxh3 and HAS_XXHASH:
        h = _xxhash.xxh3_64_intdigest(utf8_bytes, seed=seed & 0xFFFFFFFFFFFFFFFF)
        return h, HASH_ALGO_XXH3_64
    person = struct.pack("<Q", seed & 0xFFFFFFFFFFFFFFFF)
    digest = hashlib.blake2b(utf8_bytes, digest_size=8, person=person).digest()
    return struct.unpack("<Q", digest)[0], HASH_ALGO_BLAKE2B_64


def make_verify_tag(hash64: int) -> int:
    """Extract upper 32 bits as verify_tag; remap 0 -> 1 so 0 always means empty."""
    tag = (hash64 >> 32) & 0xFFFFFFFF
    return 1 if tag == 0 else tag


def extract_trailing_spans(normalized_buffer: str, lengths: Iterable[int] = SPAN_LENGTHS) -> list[tuple[int, str]]:
    """Extract available trailing spans of exact codepoint lengths."""
    buf_len = len(normalized_buffer)
    spans: list[tuple[int, str]] = []
    for length in lengths:
        if buf_len >= length:
            spans.append((length, normalized_buffer[-length:]))
    return spans


def probes_for_anchor(anchor_text: str, num_heads: int = 2, prefer_xxh3: bool = True) -> list[SpanProbe]:
    """Generate deterministic compile-time/query-time probes for an anchor string.

    For anchors shorter than a span window, only matching/shorter windows fire;
    for anchors >= 3 chars, trailing windows align directly with rolling decode tails.
    """
    norm = normalize_canonical(anchor_text).strip()
    if not norm:
        return []

    target_spans = extract_trailing_spans(norm)
    if not target_spans:
        # Very short 1-2 char symbol fallback
        target_spans = [(len(norm), norm)]
    else:
        # Longest-fitting-span placement (ABI v0.1 compatible):
        # Index each anchor only at its longest fitting window (12 for >=12 chars, 6 for 6..11 chars,
        # 3 for 3..5 chars). RollingSpanHasher still emits all (3, 6, 12) windows at query time,
        # preserving 100% recall while eliminating 3/6-char tail false firings across 10+ stacked Mods
        # (e.g. 'VoyageToken' trailing 'ken' falsely matching 'spoken', or '9901' colliding with 'Q0901').
        target_spans = [max(target_spans, key=lambda pair: pair[0])]

    probes: list[SpanProbe] = []
    seeds = HEAD_SEEDS[:num_heads]
    for span_len, span_str in target_spans:
        raw = span_str.encode("utf-8")
        for h_idx, base_seed in enumerate(seeds):
            combined_seed = (base_seed ^ (span_len * 0x517CC1B727220A95)) & 0xFFFFFFFFFFFFFFFF
            h64, _ = hash64_seeded(raw, combined_seed, prefer_xxh3=prefer_xxh3)
            probes.append(
                SpanProbe(
                    span_len=span_len,
                    head_idx=h_idx,
                    hash64=h64,
                    verify_tag=make_verify_tag(h64),
                )
            )
    return probes


class RollingSpanHasher:
    """Host CPU 64-codepoint rolling buffer maintained alongside token streaming."""

    def __init__(self, max_chars: int = 64, num_heads: int = 2, prefer_xxh3: bool = True) -> None:
        self.max_chars = max_chars
        self.num_heads = num_heads
        self.prefer_xxh3 = prefer_xxh3
        self._buffer: str = ""

    def reset(self) -> None:
        self._buffer = ""

    @property
    def buffer(self) -> str:
        return self._buffer

    def push_token_text(self, token_str: str) -> list[SpanProbe]:
        """Append decoded token text, normalize tail, and emit O(1) lookup probes."""
        if not token_str:
            return []
        merged = normalize_canonical(self._buffer + token_str)
        if len(merged) > self.max_chars:
            merged = merged[-self.max_chars :]
        self._buffer = merged

        probes: list[SpanProbe] = []
        seeds = HEAD_SEEDS[: self.num_heads]
        for span_len, span_str in extract_trailing_spans(self._buffer):
            raw = span_str.encode("utf-8")
            for h_idx, base_seed in enumerate(seeds):
                combined_seed = (base_seed ^ (span_len * 0x517CC1B727220A95)) & 0xFFFFFFFFFFFFFFFF
                h64, _ = hash64_seeded(raw, combined_seed, prefer_xxh3=self.prefer_xxh3)
                probes.append(
                    SpanProbe(
                        span_len=span_len,
                        head_idx=h_idx,
                        hash64=h64,
                        verify_tag=make_verify_tag(h64),
                    )
                )
        return probes

    def scan_prompt_text(self, prompt_text: str) -> list[SpanProbe]:
        """Prefill scanner: step across token/identifier boundaries in a full user prompt.

        During real LLM prefill, push_token_text() runs once per token so mid-sentence
        anchors fire at their exact token position. When given a whole prompt string at
        once (e.g., HostRouterFSM prefill), scanning word/identifier chunks reproduces
        token-by-token prefill probes without missing mid-sentence symbols.
        """
        if not prompt_text:
            return []
        import re as _re

        # Split into identifier/word/punctuation/CJK chunks (~2-8 chars like real BPE tokens)
        pseudo_tokens = _re.findall(r"[A-Za-z0-9_.\-]+|[^\x00-\x7F]{1,3}|\s+|[^\sA-Za-z0-9_]", prompt_text)
        seen: set[tuple[int, int, int]] = set()
        collected: list[SpanProbe] = []
        for tok in pseudo_tokens:
            for pr in self.push_token_text(tok):
                key = (pr.span_len, pr.head_idx, pr.hash64)
                if key not in seen:
                    seen.add(key)
                    collected.append(pr)
        return collected
