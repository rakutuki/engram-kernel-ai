"""Stage-20 Track 20-2: Two-Gear SentenceStreamChunker & Async CPUxNPU Streaming TTS Pipeline.

Enables sub-0.65s time-to-first-audio (`first_audio_ready_ms`) and seamless 50 Hz continuous
lip-sync (`tts_speech_chunk` SSE) on a single 48 TOPS NPU with +0 MB extra NPU RAM:
  - `ThinkTagStreamFilter`: strips `<think>...</think>` blocks and stray `</think>` markers
    across arbitrary subword token chunk boundaries so TTS never speaks internal reasoning tags.
  - `SentenceStreamChunker`:
      * Gear 1 (First-Clause Fast Flush, `chunk_index == 0`): flushes immediately once buffered
        text reaches >= 6 chars (JA) or >= 18 chars (EN) and hits a clause/sentence delimiter
        (`、`, `。`, `！`, `？`, `, `, `. `, `! `, `? `, `; `, `: `, `\n`) or soft cap (45 chars).
      * Gear 2 (Full-Sentence Cadence, `chunk_index >= 1`): flushes on full sentence boundaries
        (`。`, `！`, `？`, `. `, `! `, `? `, `\n`) or soft cap (90 chars), with a 1-char lookahead
        so the final sentence of a multi-chunk utterance is cleanly tagged `is_final_chunk=True`
        at EOS with valid 50 Hz lip-sync envelope and 0 duplicate spoken characters.
  - `StreamingVoiceUtteranceRunner`: decouples NPU token streaming (`< 0.05 ms` enqueue) from
    background CPU WinRT TTS synthesis (`~16 ms`) + 50 Hz RMS lip-sync (`< 1 ms`) + HUD SSE
    broadcast, with upstream-coupled Barge-In cancellation via `VoiceIOService.stop_tts()`.
"""

from __future__ import annotations

import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Sequence

if TYPE_CHECKING:
    from poc_a_router.voice_io_service import VoiceIOService


_CJK_OR_KANA_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uff00-\uffef]")
_EN_ABBREV_RE = re.compile(
    r"(?:\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|Fig|No|Vol|Eq|Inc|Ltd|Co)\.|"
    r"\bv\d+(?:\.\d+)*\.?|"
    r"\d+\.\d*)$",
    re.IGNORECASE,
)

_JA_GEAR1_DELIMS = frozenset("、。！？!?\n")
_JA_GEAR2_DELIMS = frozenset("。！？\n")
_EN_GEAR1_DELIMS = frozenset(",.!?;:")
_EN_GEAR2_DELIMS = frozenset(".!?")


def _is_ja_dominant(text: str) -> bool:
    return bool(_CJK_OR_KANA_RE.search(text))


class ThinkTagStreamFilter:
    """Incrementally strips Qwen3 `<think>...</think>` blocks and stray leading `</think>`."""

    _OPEN_TAG = "<think>"
    _CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._buf: str = ""
        self._in_think: bool = False
        self._seen_visible: bool = False

    def feed(self, delta: str) -> str:
        if not delta:
            return ""
        self._buf += delta
        out_parts: list[str] = []

        while self._buf:
            if self._in_think:
                idx = self._buf.find(self._CLOSE_TAG)
                if idx != -1:
                    self._buf = self._buf[idx + len(self._CLOSE_TAG) :]
                    self._in_think = False
                    continue
                # Retain tail that might be a partial `</think>`
                keep = len(self._CLOSE_TAG) - 1
                if len(self._buf) > keep:
                    self._buf = self._buf[-keep:]
                break

            # Not inside <think>: check for `<think>` or stray `</think>`
            idx_open = self._buf.find(self._OPEN_TAG)
            idx_close = self._buf.find(self._CLOSE_TAG)

            if idx_open != -1 and (idx_close == -1 or idx_open < idx_close):
                if idx_open > 0:
                    out_parts.append(self._buf[:idx_open])
                self._buf = self._buf[idx_open + len(self._OPEN_TAG) :]
                self._in_think = True
                continue

            if idx_close != -1:
                if idx_close > 0:
                    out_parts.append(self._buf[:idx_close])
                self._buf = self._buf[idx_close + len(self._CLOSE_TAG) :]
                continue

            # Check if the tail could be a partial `<think>` or `</think>`
            lt_pos = self._buf.rfind("<")
            if lt_pos != -1:
                tail = self._buf[lt_pos:]
                if self._OPEN_TAG.startswith(tail) or self._CLOSE_TAG.startswith(tail):
                    if lt_pos > 0:
                        out_parts.append(self._buf[:lt_pos])
                        self._buf = tail
                    break

            out_parts.append(self._buf)
            self._buf = ""

        emitted = "".join(out_parts)
        if not self._seen_visible:
            emitted = emitted.lstrip()
            if emitted:
                self._seen_visible = True
        return emitted

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        if not self._seen_visible:
            rem = rem.lstrip()
            if rem:
                self._seen_visible = True
        return rem


class SentenceStreamChunker:
    """Two-gear incremental chunker guaranteeing zero duplicate characters and natural prosody."""

    def __init__(
        self,
        *,
        min_first_chars_ja: int = 6,
        min_first_chars_en: int = 18,
        first_soft_max_chars: int = 45,
        min_next_chars: int = 10,
        next_soft_max_chars: int = 90,
        strip_think_tags: bool = True,
    ) -> None:
        self.min_first_chars_ja = max(2, int(min_first_chars_ja))
        self.min_first_chars_en = max(6, int(min_first_chars_en))
        self.first_soft_max_chars = max(self.min_first_chars_en + 4, int(first_soft_max_chars))
        self.min_next_chars = max(4, int(min_next_chars))
        self.next_soft_max_chars = max(self.min_next_chars + 10, int(next_soft_max_chars))
        self._think_filter = ThinkTagStreamFilter() if strip_think_tags else None

        self._buf: str = ""
        self._chunk_index: int = 0
        self._all_visible: list[str] = []
        self._emitted_chunks: list[str] = []

    @property
    def chunk_count(self) -> int:
        return self._chunk_index

    @property
    def full_visible_text(self) -> str:
        return "".join(self._all_visible)

    @property
    def emitted_chunks(self) -> list[str]:
        return list(self._emitted_chunks)

    @staticmethod
    def _inside_placeholder(text: str, pos: int) -> bool:
        """Return True if index `pos` sits inside an unclosed `{...}` placeholder (e.g. `{G0}`)."""
        open_idx = text.rfind("{", 0, pos + 1)
        if open_idx == -1:
            return False
        close_idx = text.find("}", open_idx, pos + 1)
        return close_idx == -1

    def _is_protected_dot_or_colon(self, text: str, idx: int) -> bool:
        """Protect decimals (`3.14`), versions (`v0.6`), IPs, abbreviations (`Dr.`), and `{G0}`."""
        ch = text[idx]
        if self._inside_placeholder(text, idx):
            return True
        if ch == ".":
            prefix = text[: idx + 1]
            # Check decimal/version/IP right across the dot (next char is digit)
            if idx + 1 < len(text) and text[idx + 1].isdigit():
                return True
            if _EN_ABBREV_RE.search(prefix):
                return True
        elif ch == ":":
            # Avoid splitting timestamps like 12:30 or URLs/drives
            if idx > 0 and idx + 1 < len(text) and text[idx - 1].isdigit() and text[idx + 1].isdigit():
                return True
        return False

    def _find_split_pos(self, buf: str, *, is_first: bool) -> int | None:
        """Return end index (exclusive) to split `buf`, or None if more text is needed.

        Note:
          - Gear 1 (`is_first=True`): immediate split as soon as a valid delimiter is reached!
          - Gear 2 (`is_first=False`): requires at least 1 non-whitespace character AFTER the
            delimiter (1-char lookahead) so that the final sentence of an utterance is flushed
            at EOS via `flush_remainder()` with `is_final_chunk=True`.
        """
        n = len(buf)
        if n == 0:
            return None

        ja = _is_ja_dominant(buf)
        if is_first:
            min_chars = self.min_first_chars_ja if ja else self.min_first_chars_en
            soft_max = self.first_soft_max_chars
        else:
            min_chars = self.min_next_chars
            soft_max = self.next_soft_max_chars

        # Scan for earliest eligible punctuation boundary
        for i, ch in enumerate(buf):
            cand_len = len(buf[: i + 1].strip())
            if cand_len < min_chars:
                continue

            split_end: int | None = None
            if ch == "\n":
                split_end = i + 1
            elif ch in (_JA_GEAR1_DELIMS if is_first else _JA_GEAR2_DELIMS):
                # Consume any immediately following closing quote/bracket or repeated !/?
                j = i + 1
                while j < n and buf[j] in "」』”）)\"!?！？":
                    j += 1
                split_end = j
            elif ch in (_EN_GEAR1_DELIMS if is_first else _EN_GEAR2_DELIMS):
                if self._is_protected_dot_or_colon(buf, i):
                    continue
                # ASCII punctuation must be followed by whitespace/newline (or closing quote + space)
                j = i + 1
                while j < n and buf[j] in "\"')]}!?":
                    j += 1
                if j < n and buf[j].isspace():
                    while j < n and buf[j] in " \t":
                        j += 1
                    split_end = j

            if split_end is not None:
                if is_first:
                    return split_end
                # Gear 2 lookahead: only flush while streaming if at least 1 non-whitespace char follows
                if buf[split_end:].strip():
                    return split_end
                # Wait for either the next sentence char or EOS flush_remainder()
                return None

        # Soft max fallback when no punctuation appears within soft_max chars
        if len(buf.strip()) >= soft_max:
            # For Gear 2 soft-max, keep >= 1 trailing char so EOS can still emit cleanly if needed
            limit = soft_max if is_first else min(n - 1, soft_max)
            if limit <= min_chars:
                return None
            # Prefer breaking on whitespace / Japanese particle / comma if available
            for k in range(limit, min_chars - 1, -1):
                if buf[k - 1].isspace() or buf[k - 1] in "、,・/":
                    if not self._inside_placeholder(buf, k - 1):
                        if is_first or buf[k:].strip():
                            return k
            # Hard break at soft cap (avoiding inside `{...}`)
            k = limit
            while k < n and self._inside_placeholder(buf, k - 1):
                k += 1
            if k < n and (is_first or buf[k:].strip()):
                return k

        return None

    def feed(self, delta: str) -> list[tuple[int, str]]:
        """Feed a token/subword delta and return zero or more `(chunk_index, chunk_text)` pairs."""
        vis = self._think_filter.feed(delta) if self._think_filter is not None else (delta or "")
        if not vis:
            return []
        self._all_visible.append(vis)
        self._buf += vis

        emitted: list[tuple[int, str]] = []
        while self._buf:
            is_first = self._chunk_index == 0
            pos = self._find_split_pos(self._buf, is_first=is_first)
            if pos is None:
                break
            chunk_raw = self._buf[:pos]
            self._buf = self._buf[pos:]
            if not chunk_raw.strip():
                continue
            idx = self._chunk_index
            self._chunk_index += 1
            self._emitted_chunks.append(chunk_raw)
            emitted.append((idx, chunk_raw))
        return emitted

    def flush_remainder(self) -> tuple[int, str] | None:
        """Flush any remaining buffered text at EOS."""
        if self._think_filter is not None:
            tail = self._think_filter.flush()
            if tail:
                self._all_visible.append(tail)
                self._buf += tail
        rem = self._buf
        self._buf = ""
        if not rem.strip():
            return None
        idx = self._chunk_index
        self._chunk_index += 1
        self._emitted_chunks.append(rem)
        return idx, rem


@dataclass
class _SynthJob:
    chunk_index: int
    text: str
    is_final_chunk: bool
    enqueued_mono: float


class StreamingVoiceUtteranceRunner:
    """Overlaps NPU token generation with background CPU TTS synthesis & 50 Hz lip-sync SSE."""

    def __init__(
        self,
        *,
        voice_io: "VoiceIOService",
        utterance_id: str | None = None,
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
        chunker: SentenceStreamChunker | None = None,
        t_request_mono: float | None = None,
    ) -> None:
        self._voice_io = voice_io
        self.utterance_id = utterance_id or f"utt_{uuid.uuid4().hex[:12]}"
        self.lang = str(lang or "auto")
        self.voice_hint = str(voice_hint or "")
        self.rate = int(rate)
        self.play_audio = bool(play_audio)
        self.emit_hud = bool(emit_hud)
        self.persona_id = str(persona_id or "")
        self.speaker_label = str(speaker_label or "")
        self.emotion_hint = emotion_hint
        self.style_mode = str(style_mode or "partner_stream")
        self.source_text = str(source_text or "")
        self.region_tag = str(region_tag or "bottom-center")
        self.gaze_target_xy = list(gaze_target_xy) if gaze_target_xy is not None else None
        self.ttl_ms = int(ttl_ms)
        self.chunker = chunker or SentenceStreamChunker()
        self.t_request_mono = t_request_mono if t_request_mono is not None else time.perf_counter()

        self.cancel_event = threading.Event()
        self._job_q: queue.Queue[_SynthJob | None] = queue.Queue(maxsize=64)
        self._results_lock = threading.Lock()
        self._chunk_results: list[dict[str, Any]] = []
        self._worker_error: str | None = None

        self.ttft_ms: float | None = None
        self.first_chunk_text_ms: float | None = None
        self.first_audio_ready_ms: float | None = None
        self.token_callbacks_count: int = 0
        self.enqueue_max_ms: float = 0.0
        self._worker_thread: threading.Thread | None = None
        self._started: bool = False
        self._finished: bool = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._voice_io.register_utterance(self.utterance_id, self.cancel_event)
        self._worker_thread = threading.Thread(
            target=self._synth_worker_loop,
            name=f"ek-tts-stream-{self.utterance_id[-6:]}",
            daemon=True,
        )
        self._worker_thread.start()

    def _enqueue_job(self, chunk_index: int, text: str, *, is_final_chunk: bool) -> None:
        if self.cancel_event.is_set():
            return
        t_enq0 = time.perf_counter()
        job = _SynthJob(
            chunk_index=chunk_index,
            text=text,
            is_final_chunk=is_final_chunk,
            enqueued_mono=t_enq0,
        )
        try:
            self._job_q.put_nowait(job)
        except queue.Full:
            self._job_q.put(job, timeout=2.0)
        enq_ms = (time.perf_counter() - t_enq0) * 1000.0
        if enq_ms > self.enqueue_max_ms:
            self.enqueue_max_ms = enq_ms

    def on_token(self, subword: str, *, abort_check: Callable[[], tuple[bool, str]] | None = None) -> bool:
        """Non-blocking NPU token callback (< 0.05 ms). Returns False to STOP NPU decoding."""
        self.token_callbacks_count += 1
        if self.cancel_event.is_set():
            return False
        if abort_check is not None:
            should_stop, _ = abort_check()
            if should_stop:
                return False

        if subword:
            now = time.perf_counter()
            if self.ttft_ms is None:
                self.ttft_ms = (now - self.t_request_mono) * 1000.0
            emitted = self.chunker.feed(subword)
            for idx, chunk_txt in emitted:
                if self.first_chunk_text_ms is None:
                    self.first_chunk_text_ms = (time.perf_counter() - self.t_request_mono) * 1000.0
                self._enqueue_job(idx, chunk_txt, is_final_chunk=False)

        # Re-check cancel/preempt after processing delta
        if self.cancel_event.is_set():
            return False
        if abort_check is not None:
            should_stop, _ = abort_check()
            if should_stop:
                return False
        return True

    def finish(self, *, cancelled: bool = False, join_timeout_sec: float = 15.0) -> list[dict[str, Any]]:
        """Flush final chunk (unless cancelled), wait for background TTS worker, and clean up."""
        if self._finished:
            with self._results_lock:
                return list(self._chunk_results)
        self._finished = True
        try:
            if cancelled or self.cancel_event.is_set():
                self.cancel_event.set()
                # Drain any queued un-synthesized chunks immediately
                while True:
                    try:
                        _ = self._job_q.get_nowait()
                    except queue.Empty:
                        break
            else:
                rem = self.chunker.flush_remainder()
                if rem is not None:
                    idx, tail_txt = rem
                    if self.first_chunk_text_ms is None:
                        self.first_chunk_text_ms = (time.perf_counter() - self.t_request_mono) * 1000.0
                    self._enqueue_job(idx, tail_txt, is_final_chunk=True)

            # Signal worker shutdown
            try:
                self._job_q.put(None, timeout=1.0)
            except queue.Full:
                pass

            if self._worker_thread is not None and self._worker_thread.is_alive():
                self._worker_thread.join(timeout=join_timeout_sec)
        finally:
            self._voice_io.unregister_utterance(self.utterance_id)

        with self._results_lock:
            return list(self._chunk_results)

    def _synth_worker_loop(self) -> None:
        while True:
            job = self._job_q.get()
            if job is None:
                break
            if self.cancel_event.is_set():
                continue
            dequeued_mono = time.perf_counter()
            try:
                res = self._voice_io.synthesize_chunk_and_publish(
                    utterance_id=self.utterance_id,
                    chunk_index=job.chunk_index,
                    is_final_chunk=job.is_final_chunk,
                    text=job.text,
                    lang=self.lang,
                    voice_hint=self.voice_hint,
                    rate=self.rate,
                    play_audio=self.play_audio,
                    emit_hud=self.emit_hud,
                    persona_id=self.persona_id,
                    speaker_label=self.speaker_label,
                    emotion_hint=self.emotion_hint,
                    style_mode=self.style_mode,
                    source_text=self.source_text,
                    region_tag=self.region_tag,
                    gaze_target_xy=self.gaze_target_xy,
                    ttl_ms=self.ttl_ms,
                    cancel_event=self.cancel_event,
                )
                ready_ms = (time.perf_counter() - self.t_request_mono) * 1000.0
                res["ready_from_start_ms"] = round(ready_ms, 2)
                res["queue_wait_ms"] = round((dequeued_mono - job.enqueued_mono) * 1000.0, 2)
                res["queue_delay_ms"] = round((time.perf_counter() - job.enqueued_mono) * 1000.0, 2)
                with self._results_lock:
                    if self.first_audio_ready_ms is None:
                        self.first_audio_ready_ms = ready_ms
                    self._chunk_results.append(res)
            except Exception as exc:
                with self._results_lock:
                    self._worker_error = f"{type(exc).__name__}: {exc}"

    @property
    def worker_error(self) -> str | None:
        with self._results_lock:
            return self._worker_error
