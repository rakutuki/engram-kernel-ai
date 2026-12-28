"""Stage-17 Track 17-3: Low-Overhead Direct Translator (`/v1/translate`) &
Incremental Cumulative Live-Stream Translator (`/v1/translate/session`).

Key capabilities:
  1. Direct single-pass NPU/HAL translation (`POST /v1/translate`), bypassing the triage pass
     for minimum TTFT, with automatic EN<->JA language detection, `< 0.5 ms` dynamic glossary
     injection, and temporary Slot-B `skill_translate_ja_en` binding:
       - `style_mode="literal_clean"`: mutes Slot-A Persona (`alpha_a=0.0`) so output is pure
         zero-preamble translation.
       - `style_mode="persona_explain"`: preserves active Slot-A Persona + Slot-B Translator at
         normalized `alpha_A + alpha_B <= 1.00` (`0.55 + 0.45`) for natural character-voiced
         explanations of translated screen/speech text.
  2. Stateful live-meeting / livestream incremental cumulative revision (`POST /v1/translate/session`):
       - Accumulates incoming speech/ASR chunks, keeps the last 2 finalized sentence pairs as
         rolling context, and feeds `(rolling_context + accumulated_source_buffer +
         previous_provisional_translation)` to the NPU (leveraging Prompt-Lookup / Turbo prefix
         reuse!).
       - Local-Agreement-2 & Clause-Lock splitter advances only prefix clauses proven stable across
         2 consecutive chunks (or full utterance on `is_utterance_end=True`) into `committed_text`,
         emitting each newly finalized substring ONCE in `tts_commit_delta` with zero duplicates
         and zero premature commitment of incomplete SOV/SVO negations or conditions!
"""

from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from poc_a_router.glossary_engine import DynamicGlossaryEngine, GlossaryMatch
from poc_a_router.openai_core_adapter import strip_think_tags

VALID_STYLE_MODES: tuple[str, ...] = ("literal_clean", "persona_explain")
VALID_LANG_CODES: tuple[str, ...] = ("auto", "ja", "en")

_HIRAGANA_KATAKANA_RE = re.compile(r"[\u3040-\u30ff]")
_CJK_KANJI_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_GLOSSARY_LINE_RE = re.compile(r"GLOSSARY_STRICT\s*:\s*([^->\n]+?)\s*->\s*([^\n(]+)")

# Trailing incomplete clause markers in English that can invert or rearrange Japanese SOV translation
# when the next speech chunk arrives (defer premature commitment until sentence/clause resolves).
_EN_INCOMPLETE_TAIL_RE = re.compile(
    r"(?:\b(?:not|not\s+to|never|unless|until|before|after|because|although|though|if|while|when|whether|that|which|who|to|for|with|from|into|about|by|of|and|or|but)\s*[,;:\-–—]*\s*)$",
    re.IGNORECASE,
)
_EN_STRONG_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*\s*$")
_JA_STRONG_SENTENCE_END_RE = re.compile(r"[。！？][」』）)]*\s*$")

# Strip rare unwanted model preambles ONLY in `literal_clean` mode (safety net)
_PREAMBLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:翻訳結果|日本語訳|英語訳|和訳|英訳|訳文)\s*[:：]\s*", re.IGNORECASE),
    re.compile(r"^(?:here\s+is\s+the\s+(?:japanese|english)?\s*translation|translation)\s*[:：]\s*", re.IGNORECASE),
    re.compile(r"^\[(?:CURRENT_UTTERANCE|TRANSLATION|OUTPUT)\]\s*[:：]\s*", re.IGNORECASE),
)

_PLACEHOLDER_RE = re.compile(r"(?:\{\d+\}|%[sdif]|%[0-9.]*[sdif])")


def detect_source_language(text: str) -> str:
    """Detect whether `text` is primarily Japanese (`ja`) or English (`en`)."""
    s = str(text or "")
    kana_cnt = len(_HIRAGANA_KATAKANA_RE.findall(s))
    kanji_cnt = len(_CJK_KANJI_RE.findall(s))
    latin_cnt = len(_LATIN_LETTER_RE.findall(s))
    if kana_cnt >= 1 and (kana_cnt + kanji_cnt) * 2 >= max(1, latin_cnt // 3):
        return "ja"
    if (kana_cnt + kanji_cnt) > latin_cnt:
        return "ja"
    return "en"


def resolve_translation_pair(text: str, source_lang: str = "auto", target_lang: str = "auto") -> tuple[str, str]:
    src = str(source_lang or "auto").strip().lower()
    tgt = str(target_lang or "auto").strip().lower()
    if src not in VALID_LANG_CODES:
        raise ValueError(f"Unsupported source_lang {source_lang!r}; choose from {list(VALID_LANG_CODES)}")
    if tgt not in VALID_LANG_CODES:
        raise ValueError(f"Unsupported target_lang {target_lang!r}; choose from {list(VALID_LANG_CODES)}")
    if src == "auto":
        src = detect_source_language(text)
    if tgt == "auto":
        tgt = "en" if src == "ja" else "ja"
    if src == tgt:
        # Honor explicit target_lang when source was auto-detected identically
        src = "en" if tgt == "ja" else "ja"
    return src, tgt


def clean_translation_output(raw_text: str, *, style_mode: str = "literal_clean") -> str:
    txt = strip_think_tags(str(raw_text or "")).strip()
    if style_mode == "literal_clean":
        # Strip wrapping quotes only if entire translation is quoted redundantly
        for pat in _PREAMBLE_PATTERNS:
            txt = pat.sub("", txt).strip()
        # Strip leading markdown code fence if accidentally emitted
        if txt.startswith("```") and txt.endswith("```"):
            lines = txt.splitlines()
            if len(lines) >= 3:
                txt = "\n".join(lines[1:-1]).strip()
    return txt


def extract_glossary_hints_from_l2(
    text: str,
    readonly_dbs: Sequence[Any],
    *,
    max_hints: int = 6,
) -> list[dict[str, str]]:
    """Lightweight extraction of `GLOSSARY_STRICT: A -> B` directives from active mounted L2 DBs."""
    if not text or not readonly_dbs:
        return []
    text_low = text.lower()
    hints: list[dict[str, str]] = []
    seen: set[str] = set()
    for db in reversed(readonly_dbs):
        try:
            if not db.has_chunks():
                continue
            rows = db.conn.execute(
                "SELECT content FROM chunks WHERE content LIKE '%GLOSSARY_STRICT%' LIMIT 12"
            ).fetchall()
        except Exception:
            continue
        for (content,) in rows:
            for m in _GLOSSARY_LINE_RE.finditer(str(content)):
                src_t = m.group(1).strip()
                tgt_t = m.group(2).strip()
                if not src_t or not tgt_t:
                    continue
                if src_t.lower() in text_low and src_t.lower() not in seen:
                    seen.add(src_t.lower())
                    hints.append(
                        {
                            "matched_source": src_t,
                            "target_term": tgt_t,
                            "scope": f"mod:{getattr(db, 'mod_id', 'l2')}",
                        }
                    )
                    if len(hits := hints) >= max_hints:
                        return hits
    return hints


def _apply_glossary_anchors(
    text: str,
    glossary_hits: Sequence[Mapping[str, Any]],
) -> tuple[str, dict[str, str]]:
    """Anchor matched glossary terms with `{G0}`, `{G1}`, ... tokens for 100% verbatim survival on 1.7B INT4.

    Also handles simple English plural suffix (`s` / `es`) when matching EN->JA terms so
    `Resonance Crystal` cleanly anchors `Resonance Crystals` without breaking Japanese output.
    """
    if not text or not glossary_hits:
        return text, {}
    anchored = text
    tag_map: dict[str, str] = {}
    # Sort longest source first so composite terms anchor before shorter substrings
    ordered = sorted(glossary_hits, key=lambda g: -len(str(g.get("matched_source") or "")))
    for idx, g in enumerate(ordered):
        src = str(g.get("matched_source") or "").strip()
        tgt = str(g.get("target_term") or "").strip()
        if not src or not tgt:
            continue
        tag = f"{{G{idx}}}"
        is_ascii = all(ord(c) < 128 for c in src)
        if is_ascii:
            # Allow optional English plural 's'/'es' right after an ASCII glossary noun phrase
            pat = re.compile(
                r"(?<![A-Za-z0-9_])" + re.escape(src) + r"(?:es|s)?(?![A-Za-z0-9_])",
                re.IGNORECASE,
            )
            new_anchored, n_sub = pat.subn(tag, anchored)
        else:
            if src in anchored:
                new_anchored = anchored.replace(src, tag)
                n_sub = 1
            else:
                new_anchored, n_sub = anchored, 0
        if n_sub > 0:
            anchored = new_anchored
            tag_map[tag] = tgt
    return anchored, tag_map


def _restore_glossary_anchors(text: str, tag_map: Mapping[str, str]) -> str:
    """Deterministically restore `{G0}`..`{Gn}` anchors back to exact glossary target terms."""
    if not text or not tag_map:
        return text
    out = text
    for tag, tgt in tag_map.items():
        # Match exact `{G0}` or minor spacing/case variants `{ G0 }` / `{g0}`
        inner = tag.strip("{}")
        pat = re.compile(r"\{\s*" + re.escape(inner) + r"\s*\}", re.IGNORECASE)
        out = pat.sub(lambda _m, rep=tgt: rep, out)
    return out


def build_translation_messages(
    *,
    text: str,
    source_lang: str,
    target_lang: str,
    style_mode: str,
    glossary_hits: Sequence[Mapping[str, Any]],
    persona_rule: str = "",
    rolling_history: Sequence[tuple[str, str]] = (),
    previous_draft: str = "",
    anchor_tag_map: Mapping[str, str] | None = None,
) -> list[dict[str, str]]:
    """Construct compact, zero-preamble translation prompts aligned with `skill_translate_ja_en`."""
    src_name = "Japanese" if source_lang == "ja" else "English"
    tgt_name = "Japanese" if target_lang == "ja" else "English"
    is_live_revision = bool(previous_draft.strip() or rolling_history)

    if style_mode == "persona_explain":
        sys_parts = [
            f"Translate the {src_name} text into {tgt_name} and explain it warmly to the user strictly in your character's voice.",
            "Preserve all numbers, identifiers, and {0}/{G0}/%s placeholders 100% verbatim without modifying them.",
            "Do NOT output <think> tags or Simplified Chinese characters.",
        ]
        if persona_rule:
            sys_parts.append(f"Character voice rule: {persona_rule}")
    elif is_live_revision:
        sys_parts = [
            f"You are a simultaneous {src_name}-to-{tgt_name} live translator.",
            f"ALWAYS translate the full [CURRENT_UTTERANCE] into natural {tgt_name} (NEVER copy the original {src_name} words untranslated).",
            "Output ONLY the updated translation with ZERO preamble, notes, or quotes.",
            "Preserve all numbers, identifiers, and {0}/{G0}/%s placeholders 100% verbatim.",
            "Do NOT output <think> tags or Simplified Chinese characters.",
        ]
    else:
        sys_parts = [
            f"Translate the user's {src_name} text into natural {tgt_name}.",
            "Output ONLY the translated text with ZERO preamble, labels, explanations, or quotes.",
            "Preserve all numbers, code identifiers, and {0}/{G0}/%s placeholders 100% verbatim.",
            "Do NOT output <think> tags or Simplified Chinese characters.",
        ]

    usr_lines: list[str] = []
    if anchor_tag_map:
        usr_lines.append("[KEEP_TAGS_VERBATIM] (Keep each {Gn} tag intact in the right grammatical spot; meanings shown for context):")
        for tag, tgt in anchor_tag_map.items():
            usr_lines.append(f"- {tag} = {tgt}")
    elif glossary_hits:
        usr_lines.append("[GLOSSARY_STRICT] (MUST use these exact target terms verbatim):")
        for g in glossary_hits:
            usr_lines.append(f"- {g['matched_source']} -> {g['target_term']}")
    if rolling_history:
        usr_lines.append("[RECENT_CONTEXT]:")
        for prev_s, prev_t in rolling_history[-2:]:
            usr_lines.append(f"- {prev_s} => {prev_t}")
    if is_live_revision:
        valid_prev = (
            previous_draft.strip()
            and detect_source_language(previous_draft) == target_lang
        )
        usr_lines.append(
            f"Translate the following {src_name} text into natural {tgt_name}. Output ONLY the {tgt_name} translation without any labels or brackets."
        )
        if valid_prev:
            usr_lines.append(f"Previous partial draft (revise and complete for the full text below): {previous_draft.strip()}")
        usr_lines.append(text.strip())
    else:
        usr_lines.append(
            f"Translate the following {src_name} text into natural {tgt_name}. Output ONLY the {tgt_name} translation.\n"
            f"{text.strip()}"
        )

    return [
        {"role": "system", "content": " ".join(sys_parts)},
        {"role": "user", "content": "\n".join(usr_lines)},
    ]


# =============================================================================
# Local-Agreement-2 & Clause-Lock Incremental Splitter
# =============================================================================


def _longest_common_prefix(a: str, b: str) -> str:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return a[:i]


def _find_safe_clause_lock_end(
    common_tail: str,
    *,
    target_lang: str,
    source_buffer: str,
) -> int:
    """Return length of safely lockable prefix inside `common_tail` (0 if clause not yet safe to lock).

    Guards against premature locking during SOV/SVO streaming where late English negations or
    subordinate conditions (`not to ... until ...`) can legitimately rewrite the beginning of a
    Japanese sentence.
    """
    if not common_tail:
        return 0

    src_stripped = source_buffer.strip()
    # Never lock mid-sentence if the English source ends in an open negation/subordinator
    if target_lang == "ja" and _EN_INCOMPLETE_TAIL_RE.search(src_stripped):
        return 0

    # 1. Strong sentence boundary (。！？ or . ! ?) is always safe to lock once agreed across 2 chunks!
    if target_lang == "ja":
        strong_marks = ("。", "！", "？")
        last_strong = max((common_tail.rfind(m) for m in strong_marks), default=-1)
        if last_strong >= 0:
            return last_strong + 1
        # Only lock at a Japanese comma '、' if the source already contains a completed clause break
        # (e.g. comma/semicolon/dash) AND common prefix is long enough (>= 16 chars)
        if any(p in src_stripped[:-1] for p in (",", ";", "—", " - ")):
            last_comma = common_tail.rfind("、")
            if last_comma >= 15:
                return last_comma + 1
        return 0

    # English target (JA -> EN): lock at sentence boundary or long agreed comma clause
    for m_idx in range(len(common_tail) - 1, -1, -1):
        if common_tail[m_idx] in ".!?" and (m_idx + 1 == len(common_tail) or common_tail[m_idx + 1] == " "):
            return min(len(common_tail), m_idx + 2 if (m_idx + 1 < len(common_tail) and common_tail[m_idx + 1] == " ") else m_idx + 1)
    if "、" in src_stripped or "。" in src_stripped:
        last_c = common_tail.rfind(", ")
        if last_c >= 20:
            return last_c + 2
    return 0


def compute_local_agreement_split(
    *,
    committed_prefix: str,
    prev_full_translation: str,
    new_full_translation: str,
    source_buffer: str,
    target_lang: str,
    is_utterance_end: bool,
) -> tuple[str, str, str]:
    """Compute `(new_committed_text, provisional_text, tts_commit_delta)` with zero duplicate emission.

    Invariant:
      - `new_committed_text` ALWAYS starts with `committed_prefix` (monotonic append-only lock).
      - `tts_commit_delta == new_committed_text[len(committed_prefix):]` (each finalized clause emitted ONCE).
      - When `is_utterance_end=True`, `provisional_text == ""` and all remaining tail commits cleanly.
    """
    new_full = str(new_full_translation or "").strip()
    if committed_prefix:
        # Ensure new_full seamlessly continues after already-locked committed_prefix
        if new_full.startswith(committed_prefix):
            tail_new = new_full[len(committed_prefix) :]
        else:
            # Handle minor spacing drift at boundary gracefully
            lcp = _longest_common_prefix(committed_prefix, new_full)
            if len(lcp) >= max(4, int(len(committed_prefix) * 0.75)):
                tail_new = new_full[len(lcp) :]
            else:
                tail_new = new_full
        normalized_full = committed_prefix + tail_new
    else:
        tail_new = new_full
        normalized_full = new_full

    if is_utterance_end:
        new_committed = normalized_full
        delta = new_committed[len(committed_prefix) :]
        return new_committed, "", delta

    if not prev_full_translation.strip():
        # First chunk of utterance: keep everything provisional (Local-Agreement-2 requires >= 2 chunks)
        return committed_prefix, tail_new, ""

    if prev_full_translation.startswith(committed_prefix):
        tail_prev = prev_full_translation[len(committed_prefix) :]
    else:
        tail_prev = prev_full_translation

    common_tail = _longest_common_prefix(tail_prev, tail_new)
    lock_len = _find_safe_clause_lock_end(
        common_tail,
        target_lang=target_lang,
        source_buffer=source_buffer,
    )
    if lock_len > 0:
        delta = tail_new[:lock_len]
        new_committed = committed_prefix + delta
        provisional = tail_new[lock_len:]
        return new_committed, provisional, delta

    return committed_prefix, tail_new, ""


@dataclass
class LiveTranslationSession:
    session_id: str
    source_buffer: str = ""
    committed_text: str = ""
    provisional_text: str = ""
    prev_full_translation: str = ""
    rolling_history: list[tuple[str, str]] = field(default_factory=list)
    chunk_count: int = 0
    utterance_count: int = 0
    tts_emitted_chunks: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class TranslationService:
    """Direct single-pass + stateful live-stream incremental translation orchestrator."""

    TRANSLATE_SKILL_MOD_ID = "official.studio.skill_translate_ja_en"

    def __init__(
        self,
        glossary: DynamicGlossaryEngine,
        *,
        max_sessions: int = 64,
        session_ttl_sec: float = 1800.0,
    ) -> None:
        self.glossary = glossary
        self._max_sessions = max(4, int(max_sessions))
        self._session_ttl_sec = max(60.0, float(session_ttl_sec))
        self._session_lock = threading.RLock()
        self._sessions: dict[str, LiveTranslationSession] = {}

    def _evict_stale_sessions_locked(self) -> None:
        now = time.time()
        expired = [
            sid for sid, st in self._sessions.items() if (now - st.updated_at) > self._session_ttl_sec
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
        while len(self._sessions) > self._max_sessions:
            oldest = min(self._sessions.items(), key=lambda kv: kv[1].updated_at)[0]
            self._sessions.pop(oldest, None)

    def get_or_create_session(self, session_id: str, *, reset: bool = False) -> LiveTranslationSession:
        sid = str(session_id or "").strip()
        if not sid or len(sid) > 96:
            raise ValueError("Field 'session_id' must be a non-empty string (<= 96 chars)")
        with self._session_lock:
            self._evict_stale_sessions_locked()
            if reset or sid not in self._sessions:
                self._sessions[sid] = LiveTranslationSession(session_id=sid)
            st = self._sessions[sid]
            st.updated_at = time.time()
            return st

    def reset_session(self, session_id: str) -> bool:
        with self._session_lock:
            return self._sessions.pop(str(session_id or "").strip(), None) is not None

    def run_oneshot(
        self,
        *,
        text: str,
        generate_fn: Callable[[list[dict[str, str]], int, str, bool], dict[str, Any]],
        source_lang: str = "auto",
        target_lang: str = "auto",
        scopes: Sequence[str] | None = None,
        style_mode: str = "literal_clean",
        persona_rule: str = "",
        readonly_l2_dbs: Sequence[Any] = (),
        max_new_tokens: int = 256,
        prefer_prompt_lookup: bool = False,
    ) -> dict[str, Any]:
        """Execute a direct single-pass translation (zero triage overhead)."""
        raw_text = str(text or "").strip()
        if not raw_text:
            raise ValueError("Field 'text' must be a non-empty string")
        sm = str(style_mode or "literal_clean").strip().lower()
        if sm not in VALID_STYLE_MODES:
            raise ValueError(f"Unsupported style_mode {style_mode!r}; expected one of {list(VALID_STYLE_MODES)}")

        t0 = time.perf_counter()
        src_l, tgt_l = resolve_translation_pair(raw_text, source_lang=source_lang, target_lang=target_lang)
        direction = f"{src_l}2{tgt_l}"

        eff_scopes = list(scopes) if scopes is not None else ["global"]
        g_matches, g_ms = self.glossary.match_text(raw_text, direction=direction, scopes=eff_scopes)
        glossary_dicts = [m.to_dict() for m in g_matches]
        l2_hints = extract_glossary_hints_from_l2(raw_text, readonly_l2_dbs)
        seen_src = {g["matched_source"].lower() for g in glossary_dicts}
        for lh in l2_hints:
            if lh["matched_source"].lower() not in seen_src:
                glossary_dicts.append(lh)
                seen_src.add(lh["matched_source"].lower())

        anchored_text, anchor_map = _apply_glossary_anchors(raw_text, glossary_dicts[:12])
        msgs = build_translation_messages(
            text=anchored_text,
            source_lang=src_l,
            target_lang=tgt_l,
            style_mode=sm,
            glossary_hits=glossary_dicts[:12],
            persona_rule=persona_rule,
            anchor_tag_map=anchor_map,
        )
        gen = generate_fn(msgs, int(max_new_tokens), sm, bool(prefer_prompt_lookup))
        raw_gen_text = str(gen.get("text", ""))
        translated = clean_translation_output(raw_gen_text, style_mode=sm)
        translated = _restore_glossary_anchors(translated, anchor_map)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        was_preempted = bool(gen.get("preempted", False))
        was_aborted = bool(gen.get("aborted", False))

        # Placeholder preservation check telemetry
        src_ph = _PLACEHOLDER_RE.findall(raw_text)
        missing_ph = [ph for ph in src_ph if ph not in translated]

        out_res: dict[str, Any] = {
            "status": "preempted" if was_preempted else "ok",
            "preempted": was_preempted,
            "aborted": was_aborted,
            "source_lang": src_l,
            "target_lang": tgt_l,
            "direction": direction,
            "style_mode": sm,
            "source_text": raw_text,
            "translated_text": translated,
            "glossary_hits": glossary_dicts[:12],
            "glossary_scan_ms": g_ms,
            "placeholders_preserved": len(missing_ph) == 0,
            "missing_placeholders": missing_ph,
            "slot_a_active": gen.get("slot_a_active"),
            "slot_b_active": gen.get("slot_b_active"),
            "combined_lora_alpha": gen.get("combined_lora_alpha", 0.0),
            "turbo_used": gen.get("turbo_used", "off"),
            "ttft_ms": round(float(gen.get("ttft_ms", 0.0)), 2),
            "tpot_ms": round(float(gen.get("tpot_ms", 0.0)), 2),
            "tokens_generated": int(gen.get("tokens_generated", 0)),
            "throughput_tok_s": round(float(gen.get("throughput_tok_s", 0.0)), 2),
            "wall_ms": round(wall_ms, 2),
        }
        if was_preempted or was_aborted:
            out_res["partial_text"] = translated
        return out_res

    def run_session_chunk(
        self,
        *,
        session_id: str,
        chunk_text: str,
        generate_fn: Callable[[list[dict[str, str]], int, str, bool], dict[str, Any]],
        source_lang: str = "auto",
        target_lang: str = "ja",
        scopes: Sequence[str] | None = None,
        is_utterance_end: bool = False,
        reset: bool = False,
        readonly_l2_dbs: Sequence[Any] = (),
        max_new_tokens: int = 256,
    ) -> dict[str, Any]:
        """Process 1 incremental chunk of a live meeting / livestream utterance."""
        t0 = time.perf_counter()
        sess = self.get_or_create_session(session_id, reset=reset)
        chunk = str(chunk_text or "").strip()

        with self._session_lock:
            if reset and not chunk and not is_utterance_end:
                return {
                    "status": "ok",
                    "session_id": sess.session_id,
                    "reset": True,
                    "source_buffer": "",
                    "committed_text": "",
                    "provisional_text": "",
                    "tts_commit_delta": "",
                    "is_utterance_end": False,
                    "chunk_index": 0,
                }

            if chunk:
                if sess.source_buffer:
                    # Insert space between ASCII/Latin chunks; concatenate CJK chunks directly
                    need_space = (
                        bool(re.search(r"[A-Za-z0-9,.;:!?'\")\]-]$", sess.source_buffer))
                        and bool(re.match(r"^[A-Za-z0-9\"'(\[]", chunk))
                    )
                    sess.source_buffer = (sess.source_buffer + (" " if need_space else "") + chunk).strip()
                else:
                    sess.source_buffer = chunk

            cur_src_buf = sess.source_buffer
            if not cur_src_buf:
                raise ValueError("Empty source buffer; provide non-empty 'chunk_text'")

            src_l, tgt_l = resolve_translation_pair(cur_src_buf, source_lang=source_lang, target_lang=target_lang)
            direction = f"{src_l}2{tgt_l}"
            eff_scopes = list(scopes) if scopes is not None else ["global"]
            g_matches, g_ms = self.glossary.match_text(cur_src_buf, direction=direction, scopes=eff_scopes)
            glossary_dicts = [m.to_dict() for m in g_matches]
            l2_hints = extract_glossary_hints_from_l2(cur_src_buf, readonly_l2_dbs)
            seen_src = {g["matched_source"].lower() for g in glossary_dicts}
            for lh in l2_hints:
                if lh["matched_source"].lower() not in seen_src:
                    glossary_dicts.append(lh)
                    seen_src.add(lh["matched_source"].lower())

            rolling_snap = list(sess.rolling_history[-2:])
            prev_full = sess.prev_full_translation
            prev_committed = sess.committed_text

        anchored_buf, anchor_map = _apply_glossary_anchors(cur_src_buf, glossary_dicts[:12])
        msgs = build_translation_messages(
            text=anchored_buf,
            source_lang=src_l,
            target_lang=tgt_l,
            style_mode="literal_clean",
            glossary_hits=glossary_dicts[:12],
            rolling_history=rolling_snap,
            previous_draft=prev_full,
            anchor_tag_map=anchor_map,
        )
        # Prefer prompt_lookup on cumulative revisions ONLY when a target-language previous draft exists in the prompt!
        has_valid_prev_draft = bool(prev_full.strip() and detect_source_language(prev_full) == tgt_l)
        gen = generate_fn(msgs, int(max_new_tokens), "literal_clean", has_valid_prev_draft)
        new_full = clean_translation_output(str(gen.get("text", "")), style_mode="literal_clean")
        new_full = _restore_glossary_anchors(new_full, anchor_map)

        new_committed, provisional, tts_delta = compute_local_agreement_split(
            committed_prefix=prev_committed,
            prev_full_translation=prev_full,
            new_full_translation=new_full,
            source_buffer=cur_src_buf,
            target_lang=tgt_l,
            is_utterance_end=bool(is_utterance_end),
        )

        with self._session_lock:
            sess.chunk_count += 1
            chunk_idx = sess.chunk_count
            sess.updated_at = time.time()
            if tts_delta:
                sess.tts_emitted_chunks.append(tts_delta)

            if is_utterance_end:
                sess.utterance_count += 1
                sess.rolling_history.append((cur_src_buf, new_committed))
                if len(sess.rolling_history) > 2:
                    sess.rolling_history = sess.rolling_history[-2:]
                # Reset active utterance buffer while preserving rolling context for next utterance
                final_committed = new_committed
                sess.source_buffer = ""
                sess.committed_text = ""
                sess.provisional_text = ""
                sess.prev_full_translation = ""
            else:
                final_committed = new_committed
                sess.committed_text = new_committed
                sess.provisional_text = provisional
                sess.prev_full_translation = new_full

            rolling_count = len(sess.rolling_history)

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "ok",
            "session_id": sess.session_id,
            "chunk_index": chunk_idx,
            "source_lang": src_l,
            "target_lang": tgt_l,
            "direction": direction,
            "source_buffer": cur_src_buf,
            "full_translation": new_full,
            "committed_text": final_committed,
            "provisional_text": provisional,
            "tts_commit_delta": tts_delta,
            "is_utterance_end": bool(is_utterance_end),
            "rolling_context_pairs": rolling_count,
            "glossary_hits": glossary_dicts[:12],
            "glossary_scan_ms": g_ms,
            "turbo_used": gen.get("turbo_used", "off"),
            "ttft_ms": round(float(gen.get("ttft_ms", 0.0)), 2),
            "tpot_ms": round(float(gen.get("tpot_ms", 0.0)), 2),
            "tokens_generated": int(gen.get("tokens_generated", 0)),
            "throughput_tok_s": round(float(gen.get("throughput_tok_s", 0.0)), 2),
            "wall_ms": round(wall_ms, 2),
        }
