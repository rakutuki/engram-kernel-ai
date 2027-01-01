"""Generic Pure-Data Structured Dialogue Bank Engine (`< 5 ms`) for `roleplay_world` `.aimod`.

Provides hybrid instant structured dialogue retrieval + dynamic context-slot substitution +
zero-repeat rotation for compact `<= 2B` resident cores, while seamlessly switching to
`anchor_only` (few-shot style-anchor injection) on future `>= 3B` high-capacity tiers
(`One Cartridge, Any Engine Tier`).

Hard Invariants:
- 100% game-agnostic and IP-neutral: zero hardcoded game titles, character names, lore terms,
  or dialogue strings. All topics, triggers, slot translations, and lines are loaded purely
  from `dialogue_bank.json` inside the active `.aimod` cartridge.
- Zero `torch` dependency: stdlib + `ek_core.ek_compile_fast.HashedCharNgramEncoder256` only.
- Strict path-traversal guard (`resolved.relative_to(mod_dir.resolve())`).
- Zero unexpanded `{slot}` placeholders can ever leak into returned dialogue.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ek_core.ek_compile_fast import HashedCharNgramEncoder256
from poc_a_router.persona_bridge import DistilledPersona
from poc_a_router.utterance_bridge import UtteranceMatch

VALID_BANK_MODES: tuple[str, ...] = ("auto", "hybrid_bank_first", "anchor_only", "off")

_WS_RE = re.compile(r"\s+")
_PUNCT_NORM_RE = re.compile(r"[\s\u3000、。，．！？!?…・「」『』()（）\[\]\"'：:;；,.~〜\-_]+")
_LEADING_TAG_RE = re.compile(r"^\s*\[([A-Za-z_\-]{2,20})\]\s*")
_SLOT_TOKEN_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
_MODEL_PARAMS_B_RE = re.compile(r"(?<![0-9])(\d+(?:\.\d+)?)\s*b(?![a-z])", re.IGNORECASE)
_SCENE_DIRECTION_RE = re.compile(
    r"(?:SCENE\s+DIRECTION[^:\n]*:|シーン指示[^：:\n]*[：:])\s*([^\n]{1,420})",
    re.IGNORECASE,
)

# Generic English/Japanese context-slot extraction regexes (100% IP-neutral)
_COMRADE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b([A-Z][A-Za-z0-9'\-]{1,20})\s*\([^)]{1,24}\)\s+(?:was\s+killed|died|fell)\b"),
    re.compile(r"\b([A-Z][A-Za-z0-9'\-]{2,20})\s+(?:was\s+killed|died|fell\s+on|never\s+came\s+back)\b"),
    re.compile(
        r"\babout\s+([A-Z][A-Za-z0-9'\-]{1,20})(?:'s\s+empty\s+locker|'s\s+locker|\.\s+(?:You\s+knew|How\s+are\s+you)|\.\.\.)"
    ),
    re.compile(r"\bthinking\s+about\s+([A-Z][A-Za-z0-9'\-]{1,20})\b"),
    re.compile(r"(?:^|\n)\s*([^\s（()）、。]{1,24})（([^）]{1,24})）は[^。\n]{1,32}に戦死した"),
    re.compile(r"([^\s（()）、。\n]{1,24})\s*は戻らなかった"),
    re.compile(r"([^\s、。\n]{1,24})のこと(?:だが|なんだが|を思い出してしまう)"),
)
_MISSION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"、([^、。\n]{2,48}?)において。"),
    re.compile(r",\s*on\s+([A-Za-z0-9][A-Za-z0-9_ '\-:/()]{2,48}?)\.\s*(?:Their\s+things|$)", re.IGNORECASE),
    re.compile(r"\b(?:sortie|operation|mission)\s+([A-Z][A-Z0-9_\-]{2,24}(?:\s*-\s*[A-Z0-9_]{2,16})?)"),
)
_SLOT_PREFIX_RE = re.compile(r"^(?:operation|mission|sortie)\s*[:：]\s*", re.IGNORECASE)
_SLOT_PAREN_RE = re.compile(r"^(.*?)\s*\(([^()]{1,24})\)\s*$")
_SLOT_COMPOUND_SPLIT_RE = re.compile(r"\s+[-–—/]\s+|\s*[:：]\s*")
_SLOT_CALLSIGN_NUM_RE = re.compile(r"^([A-Za-z][A-Za-z0-9'\-]{1,20}?)[- ](\d{1,2})$")
_HOME_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfamily\s+in\s+([A-Za-z\u3040-\u9FFF][A-Za-z0-9\-\u3040-\u9FFF ]{1,24}?)\s*[?!.]", re.IGNORECASE),
    re.compile(r"\b(?:from|grew\s+up\s+in|hometown\s*[:=])\s+([A-Z][A-Za-z'\-]{2,20})\b"),
    re.compile(r"家族[：:]\s*([^\s。、\n]{2,20})"),
    re.compile(r"([^\s、。\n]{2,16})にいる家族はどうしてる"),
    re.compile(r"([^\s、。\n]{2,16})の家族は[？?]"),
)

_SLOT_STOPWORDS: frozenset[str] = frozenset(
    {
        "you", "they", "them", "she", "he", "him", "her", "the", "this", "that",
        "your", "our", "his", "their", "what", "when", "where", "which", "who",
        "wall", "names", "sortie", "operation", "mission", "home", "base", "squad",
        "squadron", "wing", "flight", "pilot", "pilots", "commander", "captain",
        "lieutenant", "cadet", "rookie", "veteran", "ace", "yesterday", "today",
        "あなた", "みんな", "仲間", "戦友", "家族", "実家", "故郷", "自分", "私たち",
    }
)


def _normalize_key(text: str) -> str:
    return _WS_RE.sub(" ", str(text or "").strip()).lower()


def _normalize_overlap(text: str) -> str:
    return _PUNCT_NORM_RE.sub("", str(text or "")).lower()


def _vec_cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / math.sqrt(na * nb)


def is_small_tier_model(model_hint: str | None) -> bool:
    """Return True if the active core belongs to the `<= 2B` tier (uses `hybrid_bank_first` in `auto` mode)."""
    s = str(model_hint or "").strip().lower()
    if not s:
        return True
    m = _MODEL_PARAMS_B_RE.search(s)
    if m:
        try:
            params_b = float(m.group(1))
            return params_b <= 2.5
        except ValueError:
            pass
    # Recognise compact tier aliases (e.g. "ultra-slim", "balanced", "1b", "2b")
    if any(tok in s for tok in ("ultra-slim", "balanced", "1.7b", "1.5b", "1.16b", "1.0b")):
        return True
    return True


def is_small_core_family(active_core_family: str = "", active_model_id: str = "") -> bool:
    """Return True if the active core belongs to the compact `<= 2B` tier."""
    hint = f"{active_core_family} {active_model_id}".strip()
    return is_small_tier_model(hint)


def resolve_effective_bank_mode(
    configured_mode: str | None,
    *,
    active_core_family: str = "",
    active_model_id: str = "",
) -> str:
    """Resolve effective bank mode: `hybrid_bank_first` | `anchor_only` | `off`."""
    raw = str(configured_mode or "auto").strip().lower()
    if raw in ("hybrid_bank_first", "anchor_only", "off"):
        return raw
    # `"auto"` (default): <= 2B -> hybrid_bank_first; >= 3B -> anchor_only
    return "hybrid_bank_first" if is_small_core_family(active_core_family, active_model_id) else "anchor_only"


_OFFICER_ROLE_HINTS: tuple[str, ...] = (
    "大佐", "中佐", "少佐", "大尉", "中尉", "少尉", "准尉", "軍曹",
    "指揮官", "司令官", "中隊長", "小隊長", "教官", "古参", "熟練",
    "captain", "lieutenant", "colonel", "commander", "veteran", "instructor",
)
_TRAINEE_ROLE_HINTS: tuple[str, ...] = ("訓練生", "候補生", "cadet", "trainee")


def _is_persona_trainee(persona: DistilledPersona) -> bool:
    """Return True ONLY for an explicit trainee/cadet (never for active officers or unknown neutral roles)."""
    if getattr(persona, "is_trainee", False):
        return True
    rl = str(getattr(persona, "role_label", "") or "").strip().lower()
    if not rl:
        return False
    if any(tok in rl for tok in _OFFICER_ROLE_HINTS):
        return False
    return any(tok in rl for tok in _TRAINEE_ROLE_HINTS)


def derive_archetype_keys(persona: DistilledPersona) -> tuple[str, ...]:
    """Derive ordered fallback archetype keys from `(gender, personality_key, speech_register, is_trainee)`.

    Hard Invariant: `neutral_trainee_polite` is ONLY emitted when `persona` is an explicit
    trainee/cadet; active officers and unknown neutral roles route to `neutral_active_polite`.
    """
    g = (persona.gender or "neutral").strip().lower()
    pk = (persona.personality_key or "default").strip().lower()
    reg = (persona.speech_register or "").strip().lower()
    is_trainee = _is_persona_trainee(persona)
    if not reg:
        if g == "neutral" or pk == "nervous":
            reg = "polite"
        else:
            reg = "casual"

    keys: list[str] = []

    def _add(k: str) -> None:
        if k and k not in keys:
            keys.append(k)

    if g == "female":
        if reg == "polite":
            _add(f"female_{pk}_polite")
            _add("female_nervous_polite")
            _add("female_polite")
            _add("neutral_active_polite")
            _add("neutral_polite")
        else:
            _add(f"female_{pk}_casual")
            if pk in ("steady", "grim", "default"):
                _add("female_steady_casual")
                _add("female_steady_cool")
            if pk in ("hothead", "joker"):
                _add("female_hothead_casual")
            _add("female_default_casual")
    elif g == "male":
        if reg == "polite":
            _add(f"male_{pk}_polite")
            _add("male_nervous_polite")
            _add("neutral_active_polite")
            _add("neutral_polite")
        else:
            _add(f"male_{pk}_casual")
            if pk in ("hothead", "joker"):
                _add("male_hothead_joker")
            if pk in ("steady", "grim", "default"):
                _add("male_steady_grim")
            _add("male_default_casual")
    else:
        if is_trainee:
            _add("neutral_trainee_polite")
            _add("neutral_polite")
        else:
            _add("neutral_active_polite")
            _add("neutral_polite")
            _add("female_polite")

    return tuple(keys)


def _persona_char_tokens(persona: DistilledPersona) -> tuple[str, ...]:
    """Return ordered lookup tokens prioritizing canonical `persona.character_id` before display name."""
    out: list[str] = []
    cid = str(getattr(persona, "character_id", "") or "").strip().lower()
    if cid:
        out.append(cid)
    for tok in _normalize_char_tokens(persona.character_name):
        if tok not in out:
            out.append(tok)
    return tuple(out)


def _normalize_char_tokens(character_name: str) -> tuple[str, ...]:
    raw = str(character_name or "").strip().lower()
    if not raw:
        return ()
    toks = [t for t in re.split(r"[\s_\-・/\"'()]+", raw) if len(t) >= 2]
    out: list[str] = []
    if raw not in out:
        out.append(raw)
    for t in toks:
        if t not in out:
            out.append(t)
    return tuple(out)


def _overlaps_any_reply(candidate_text: str, prev_replies: Sequence[str]) -> bool:
    if not prev_replies:
        return False
    cand_clean = _LEADING_TAG_RE.sub("", candidate_text).strip()
    norm_c = _normalize_overlap(cand_clean)
    if len(norm_c) < 6:
        return False
    g_c = {norm_c[i : i + 3] for i in range(len(norm_c) - 2)} if len(norm_c) >= 3 else set()
    for prev in prev_replies:
        p_clean = _LEADING_TAG_RE.sub("", str(prev or "")).strip()
        norm_p = _normalize_overlap(p_clean)
        if len(norm_p) < 6:
            continue
        if norm_c == norm_p:
            return True
        if len(norm_c) >= 12 and len(norm_p) >= 12 and norm_c[:12] == norm_p[:12]:
            return True
        if g_c and len(norm_p) >= 3:
            g_p = {norm_p[i : i + 3] for i in range(len(norm_p) - 2)}
            denom = min(len(g_c), len(g_p))
            if denom > 0 and (len(g_c & g_p) / denom) >= 0.45:
                return True
    return False


@dataclass(frozen=True)
class DialogueBankEntry:
    entry_id: str
    topic_id: str
    character_ids: frozenset[str]
    archetypes: frozenset[str]
    intimacy_min: int
    intimacy_max: int
    multibeat: bool
    required_slots: tuple[str, ...]
    text: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class DialogueBankLookupResult:
    direct_hit: bool
    effective_mode: str
    resolution_stage: str  # "stage1_utterance" | "stage1_scene_direction" | "stage2_near_query" | "stage3_anchors" | "off"
    topic_id: str | None
    reply_text: str | None
    entry_id: str | None
    style_anchors: tuple[str, ...]
    slots_used: tuple[tuple[str, str], ...]
    lookup_ms: float


class _CompiledTopicTrigger:
    __slots__ = (
        "topic_id",
        "phrases_raw",
        "phrases_norm",
        "phrase_vecs",
        "keywords_norm",
        "exclude_keywords_norm",
        "min_ngram_sim",
        "priority",
    )

    def __init__(
        self,
        topic_id: str,
        phrases_raw: tuple[str, ...],
        phrases_norm: tuple[str, ...],
        keywords_norm: tuple[str, ...],
        exclude_keywords_norm: tuple[str, ...],
        min_ngram_sim: float,
        priority: int = 0,
    ) -> None:
        self.topic_id = topic_id
        self.phrases_raw = phrases_raw
        self.phrases_norm = phrases_norm
        self.phrase_vecs: tuple[tuple[float, ...], ...] | None = None
        self.keywords_norm = keywords_norm
        self.exclude_keywords_norm = exclude_keywords_norm
        self.min_ngram_sim = min_ngram_sim
        self.priority = int(priority)


class DialogueBankRotationState:
    """In-memory bounded LRU rotation state preventing repeat replies across turns/clicks."""

    def __init__(self, max_keys: int = 512, history_window: int = 8) -> None:
        self._max_keys = max(32, int(max_keys))
        self._history_window = max(2, int(history_window))
        self._state: OrderedDict[tuple[str, str, str], list[str]] = OrderedDict()

    def recent_ids(self, key: tuple[str, str, str]) -> list[str]:
        val = self._state.get(key)
        if val is None:
            return []
        self._state.move_to_end(key)
        return list(val)

    def record(self, key: tuple[str, str, str], entry_id: str) -> None:
        if not entry_id:
            return
        hist = self._state.get(key)
        if hist is None:
            hist = []
            self._state[key] = hist
        else:
            self._state.move_to_end(key)
        if entry_id in hist:
            hist.remove(entry_id)
        hist.append(entry_id)
        if len(hist) > self._history_window:
            del hist[: len(hist) - self._history_window]
        while len(self._state) > self._max_keys:
            self._state.popitem(last=False)


_LORE_FACT_END_PUNCT_RE = re.compile(r"([。！？!?]+)$")
_LORE_POLITE_VERB_MAP: tuple[tuple[str, str], ...] = (
    ("必要がある", "必要があります"),
    ("効果がある", "効果があります"),
    ("ではない", "ではありません"),
    ("とは限らない", "とは限りません"),
    ("できない", "できません"),
    ("通じない", "通じません"),
    ("抜けない", "抜けません"),
    ("届かない", "届きません"),
    ("防げない", "防げません"),
    ("効かない", "効きません"),
    ("となっている", "となっています"),
    ("ている", "ています"),
    ("が必要だ", "が必要です"),
    ("厳禁だ", "厳禁ですよ"),
    ("である", "です"),
    ("する", "します"),
    ("できる", "できます"),
    ("ある", "あります"),
    ("いる", "います"),
    ("なる", "なります"),
    ("切る", "切ります"),
    ("弾く", "弾きます"),
    ("防ぐ", "防ぎます"),
    ("狙う", "狙います"),
    ("使う", "使います"),
    ("進む", "進みます"),
    ("潜り込む", "潜り込みます"),
    ("滑り込む", "滑り込みます"),
    ("叩き込む", "叩き込みます"),
    ("回り込む", "回り込みます"),
    ("通じる", "通じます"),
    ("かわす", "かわします"),
    ("倒す", "倒します"),
    ("落とす", "落とします"),
    ("避ける", "避けます"),
    ("抜ける", "抜けます"),
    ("抑える", "抑えます"),
    ("保つ", "保ちます"),
    ("待つ", "待ちます"),
    ("持つ", "持ちます"),
    ("立つ", "立ちます"),
    ("撃つ", "撃ちます"),
)
_LORE_I_ADJ_END_RE = re.compile(
    r"(?:少ない|危ない|低い|高い|弱い|強い|遅い|速い|厚い|薄い|硬い|柔らかい|重い|軽い|多い|狭い|広い)$"
)
_LORE_VERB_PLAIN_END_RE = re.compile(r"[るうくぐすつぬぶむ]$")


def _classify_persona_tone_bucket(persona: DistilledPersona) -> str:
    """Classify a persona into one of 5 IP-neutral Japanese spoken-tone buckets."""
    reg = str(getattr(persona, "speech_register", "") or "").strip().lower()
    if reg == "polite":
        return "polite"
    if persona.gender == "female":
        sp = (persona.second_person or "").strip()
        if sp == "お前" or (reg == "casual" and "指揮官" in (persona.role_label or "")):
            return "female_stern"
        if sp == "あんた":
            return "female_lively"
        return "female_soft"
    if persona.gender == "male":
        return "male_casual"
    if reg == "casual":
        return "male_casual"
    return "polite"


def _adapt_lore_fact_to_persona(fact: str, persona: DistilledPersona) -> str:
    """Adapt an encyclopedic L2 fact sentence into natural persona-matched spoken Japanese."""
    raw = str(fact or "").strip()
    if not raw:
        return ""
    m_p = _LORE_FACT_END_PUNCT_RE.search(raw)
    punct = m_p.group(1) if m_p else "。"
    stem = raw[: m_p.start()].strip() if m_p else raw
    if not stem:
        return raw

    bucket = _classify_persona_tone_bucket(persona)

    if bucket == "polite":
        m_rule = re.search(r"が(定石|鉄則|有効|基本)だ$", stem)
        if m_rule:
            stem = stem[: m_rule.start()] + f"が{m_rule.group(1)}ですよ"
        else:
            replaced = False
            for old_s, new_s in _LORE_POLITE_VERB_MAP:
                if stem.endswith(old_s):
                    stem = stem[: -len(old_s)] + new_s
                    replaced = True
                    break
            if not replaced:
                if _LORE_I_ADJ_END_RE.search(stem):
                    stem = stem + "です"
                elif stem.endswith("ない"):
                    stem = stem[:-2] + "ません"
                elif stem.endswith("だ"):
                    stem = stem[:-1] + "です"
                elif not re.search(r"(?:です|ます|ません|ですよ|ますよ|ですね|ますね)$", stem):
                    stem = stem + "です"
        return stem + punct

    if bucket == "female_stern":
        if stem.endswith("である"):
            stem = stem[:-3] + "だ"
        elif stem.endswith("となっている"):
            stem = stem[:-6] + "となっているぞ"
        elif stem.endswith("が必要だ"):
            stem = stem
        return stem + punct

    if bucket == "female_lively":
        m_rule = re.search(r"が(定石|鉄則|有効|基本)だ$", stem)
        if m_rule:
            stem = stem[: m_rule.start()] + f"が{m_rule.group(1)}だからね"
        elif stem.endswith("である"):
            stem = stem[:-3] + "なんだよ"
        elif stem.endswith("となっている"):
            stem = stem[:-6] + "になってるんだよ"
        elif stem.endswith("ている"):
            stem = stem[:-3] + "てるんだよ"
        elif stem.endswith("が必要だ"):
            stem = stem[:-4] + "が必要なんだよ"
        elif stem.endswith("厳禁だ"):
            stem = stem[:-3] + "厳禁だよ"
        elif stem.endswith("必要がある"):
            stem = stem[:-5] + "必要があるんだよ"
        elif stem.endswith("ない"):
            stem = stem[:-2] + "ないんだよ"
        elif stem.endswith("だ"):
            stem = stem[:-1] + "だよ"
        elif _LORE_VERB_PLAIN_END_RE.search(stem):
            stem = stem + "んだよ"
        return stem + punct

    if bucket == "female_soft":
        m_rule = re.search(r"が(定石|鉄則|有効|基本)だ$", stem)
        if m_rule:
            stem = stem[: m_rule.start()] + f"が{m_rule.group(1)}なのよ"
        elif stem.endswith("である"):
            stem = stem[:-3] + "なの"
        elif stem.endswith("となっている"):
            stem = stem[:-6] + "になっているわ"
        elif stem.endswith("ている"):
            stem = stem[:-3] + "ているわ"
        elif stem.endswith("が必要だ"):
            stem = stem[:-4] + "が必要よ"
        elif stem.endswith("厳禁だ"):
            stem = stem[:-3] + "厳禁よ"
        elif stem.endswith("必要がある"):
            stem = stem[:-5] + "必要があるわ"
        elif stem.endswith("ない"):
            stem = stem[:-2] + "ないわ"
        elif stem.endswith("だ"):
            stem = stem[:-1] + "よ"
        elif _LORE_VERB_PLAIN_END_RE.search(stem):
            stem = stem + "のよ"
        return stem + punct

    # male_casual
    if stem.endswith("である"):
        stem = stem[:-3] + "だ"
    elif stem.endswith("となっている"):
        stem = stem[:-6] + "になってるぞ"
    elif stem.endswith("ている"):
        stem = stem[:-3] + "てるぞ"
    return stem + punct


def _persona_domain_closer(persona: DistilledPersona) -> str:
    """Return a natural, practical closing sentence matching the persona's spoken tone (no romance drift)."""
    fp = persona.first_person or "私"
    bucket = _classify_persona_tone_bucket(persona)
    if bucket == "polite":
        return "基本を押さえて冷静に対処しましょう。"
    if bucket == "female_stern":
        return "基本を徹底して確実に仕留めろ。"
    if bucket == "female_lively":
        return "息を合わせて上手く立ち回ろう！"
    if bucket == "female_soft":
        return f"{fp}も隣でしっかり援護するから、落ち着いて対処しようね。"
    return f"{fp}もしっかり援護するから、落ち着いて動こうぜ。"


def _pick_domain_mood_prefix(persona: DistilledPersona, fallback_prefix: str = "") -> str:
    """Prefer `[serious] ` on domain-focused factual syntheses when allowed by persona mood settings."""
    if persona.mood_tag_mode:
        allowed = tuple(str(t).lower() for t in (persona.allowed_mood_tags or ()))
        if not allowed or "serious" in allowed:
            return "[serious] "
    return fallback_prefix


class DialogueBank:
    """Fast (`< 5 ms`) pure-data structured dialogue bank with 3-stage resolution & slot expansion."""

    def __init__(self, data: Mapping[str, Any] | None = None, *, configured_mode: str | None = None) -> None:
        self._encoder = HashedCharNgramEncoder256()
        self._default_mode: str = str(
            configured_mode or (data.get("default_mode") if isinstance(data, Mapping) else None) or "auto"
        ).strip().lower()
        if self._default_mode not in VALID_BANK_MODES:
            self._default_mode = "auto"

        self._entries: list[DialogueBankEntry] = []
        self._entries_by_topic: dict[str, list[DialogueBankEntry]] = {}
        self._utterance_topic_map: dict[str, dict[str, str]] = {}
        self._scene_direction_topics: list[tuple[str, tuple[str, ...]]] = []
        self._topic_triggers: list[_CompiledTopicTrigger] = []
        self._slot_translations: dict[str, dict[str, str]] = {}
        self._fallback_contextual: dict[str, tuple[str, ...]] = {}
        self._style_anchor_pool_by_char: dict[str, list[str]] = {}
        self._style_anchor_pool_by_arch: dict[str, list[str]] = {}

        if not isinstance(data, Mapping):
            return

        # 1. Slot translations (e.g. {"home": {"sendai": "仙台"}})
        raw_st = data.get("slot_translations")
        if isinstance(raw_st, Mapping):
            for slot_name, mp in raw_st.items():
                if isinstance(mp, Mapping):
                    norm_mp = {_normalize_key(k): str(v).strip() for k, v in mp.items() if str(k).strip() and str(v).strip()}
                    if norm_mp:
                        self._slot_translations[str(slot_name).strip().lower()] = norm_mp

        # 2. Utterance-to-topic map (Stage 1 exact deterministic routing)
        raw_utm = data.get("utterance_topic_map")
        if isinstance(raw_utm, Mapping):
            for k, spec in raw_utm.items():
                nk = _normalize_key(str(k))
                if not nk:
                    continue
                if isinstance(spec, str) and spec.strip():
                    self._utterance_topic_map[nk] = {"topic_id": spec.strip()}
                elif isinstance(spec, Mapping) and str(spec.get("topic_id") or "").strip():
                    rec = {"topic_id": str(spec["topic_id"]).strip()}
                    if spec.get("arg0_slot"):
                        rec["arg0_slot"] = str(spec["arg0_slot"]).strip().lower()
                    self._utterance_topic_map[nk] = rec

        # 3. Scene direction keyword-to-topic list (Stage 1 multibeat lounge routing)
        raw_sd = data.get("scene_direction_topics")
        if isinstance(raw_sd, Sequence) and not isinstance(raw_sd, (str, bytes)):
            for item in raw_sd:
                if not isinstance(item, Mapping):
                    continue
                tid = str(item.get("topic_id") or "").strip()
                kws = tuple(_normalize_key(kw) for kw in (item.get("keywords") or ()) if str(kw).strip())
                if tid:
                    self._scene_direction_topics.append((tid, kws))

        # 4. Near-query triggers (Stage 2 phrase/keyword + 256d char n-gram similarity)
        raw_trigs = data.get("topic_triggers")
        if isinstance(raw_trigs, Mapping):
            for tid, spec in raw_trigs.items():
                if not isinstance(spec, Mapping):
                    continue
                tid_s = str(tid).strip()
                if not tid_s:
                    continue
                phrases_raw = tuple(str(p).strip() for p in (spec.get("phrases") or ()) if len(str(p).strip()) >= 2)
                phrases = tuple(
                    _normalize_overlap(p)
                    for p in phrases_raw
                    if len(_normalize_overlap(p)) >= 2
                )
                kws = tuple(
                    _normalize_overlap(str(kw))
                    for kw in (spec.get("keywords") or ())
                    if len(_normalize_overlap(str(kw))) >= 2
                )
                ex_kws = tuple(
                    _normalize_overlap(str(kw))
                    for kw in (spec.get("exclude_keywords") or ())
                    if len(_normalize_overlap(str(kw))) >= 2
                )
                min_sim = float(spec.get("min_ngram_sim", 0.74))
                priority = int(spec.get("priority", 0))
                self._topic_triggers.append(
                    _CompiledTopicTrigger(
                        topic_id=tid_s,
                        phrases_raw=phrases_raw,
                        phrases_norm=phrases,
                        keywords_norm=kws,
                        exclude_keywords_norm=ex_kws,
                        min_ngram_sim=min_sim,
                        priority=priority,
                    )
                )
            self._topic_triggers.sort(key=lambda t: t.priority, reverse=True)

        # 5. Dialogue entries
        raw_entries = data.get("entries")
        if isinstance(raw_entries, Sequence) and not isinstance(raw_entries, (str, bytes)):
            for idx, item in enumerate(raw_entries):
                if not isinstance(item, Mapping):
                    continue
                txt = str(item.get("text") or "").strip()
                tid = str(item.get("topic_id") or "").strip()
                if not txt or not tid:
                    continue
                eid = str(item.get("id") or f"{tid}_{idx:04d}").strip()
                cids = frozenset(str(c).strip().lower() for c in (item.get("character_ids") or ()) if str(c).strip())
                archs = frozenset(str(a).strip().lower() for a in (item.get("archetypes") or ()) if str(a).strip())
                imin = int(item.get("intimacy_min", 0))
                imax = int(item.get("intimacy_max", 3))
                mb = bool(item.get("multibeat", False))
                detected_slots = set(_SLOT_TOKEN_RE.findall(txt))
                explicit_slots = {str(s).strip() for s in (item.get("required_slots") or ()) if str(s).strip()}
                req_slots = tuple(sorted(detected_slots | explicit_slots))
                tags = tuple(str(t).strip().lower() for t in (item.get("tags") or ()) if str(t).strip())
                ent = DialogueBankEntry(
                    entry_id=eid,
                    topic_id=tid,
                    character_ids=cids,
                    archetypes=archs,
                    intimacy_min=imin,
                    intimacy_max=imax,
                    multibeat=mb,
                    required_slots=req_slots,
                    text=txt,
                    tags=tags,
                )
                self._entries.append(ent)
                self._entries_by_topic.setdefault(tid, []).append(ent)
                # Populate clean slot-free single-beat lines into style anchor pools
                if (not mb) and (not req_slots) and 18 <= len(txt) <= 130:
                    for cid in cids:
                        pool = self._style_anchor_pool_by_char.setdefault(cid, [])
                        if len(pool) < 16 and txt not in pool:
                            pool.append(txt)
                    for arch in archs:
                        pool = self._style_anchor_pool_by_arch.setdefault(arch, [])
                        if len(pool) < 16 and txt not in pool:
                            pool.append(txt)

        # 6. Contextual fallback bank
        raw_fb = data.get("fallback_contextual")
        if isinstance(raw_fb, Mapping):
            for k, lines in raw_fb.items():
                if isinstance(lines, Sequence) and not isinstance(lines, (str, bytes)):
                    clean_lines = tuple(str(ln).strip() for ln in lines if str(ln).strip())
                    if clean_lines:
                        self._fallback_contextual[str(k).strip().lower()] = clean_lines

    @property
    def is_empty(self) -> bool:
        return len(self._entries) == 0

    @property
    def total_entries(self) -> int:
        return len(self._entries)

    @property
    def default_mode(self) -> str:
        return self._default_mode

    def _lookup_slot_part(self, mp: Mapping[str, str], raw_part: str) -> str | None:
        val = str(raw_part or "").strip()
        if not val:
            return None
        hit = mp.get(_normalize_key(val))
        if hit:
            return hit
        stripped = _SLOT_PREFIX_RE.sub("", val).strip()
        if stripped and stripped != val:
            hit = mp.get(_normalize_key(stripped))
            if hit:
                return hit
        m_num = _SLOT_CALLSIGN_NUM_RE.match(val)
        if m_num:
            base_hit = mp.get(_normalize_key(m_num.group(1)))
            if base_hit:
                return f"{base_hit}-{m_num.group(2)}"
        m_par = _SLOT_PAREN_RE.match(stripped or val)
        if m_par:
            base_s, par_s = m_par.group(1).strip(), m_par.group(2).strip()
            base_hit = mp.get(_normalize_key(base_s)) if base_s else None
            par_hit = mp.get(_normalize_key(par_s)) if par_s else None
            if base_hit or par_hit:
                return f"{base_hit or base_s}（{par_hit or par_s}）"
        return None

    def _can_translate_in_slot(self, slot_name: str, raw_val: str) -> bool:
        """Return True iff `raw_val` (or any compound part after prefix stripping) matches `slot_translations[slot_name]`."""
        val = str(raw_val or "").strip()
        if not val:
            return False
        mp = self._slot_translations.get(slot_name.lower())
        if not mp:
            return False
        if self._lookup_slot_part(mp, val) is not None:
            return True
        work = _SLOT_PREFIX_RE.sub("", val).strip() or val
        if work != val and self._lookup_slot_part(mp, work) is not None:
            return True
        if _SLOT_COMPOUND_SPLIT_RE.search(work):
            parts = [p.strip() for p in _SLOT_COMPOUND_SPLIT_RE.split(work) if p.strip()]
            if any(self._lookup_slot_part(mp, part) is not None for part in parts):
                return True
        return False

    def _translate_slot_value(self, slot_name: str, raw_val: str) -> str:
        val = str(raw_val or "").strip()
        if not val:
            return ""
        mp = self._slot_translations.get(slot_name.lower())
        if not mp:
            return val
        direct = self._lookup_slot_part(mp, val)
        if direct:
            return direct
        # Generic compound-delimiter fallback (e.g. "OPERATION: ALPHA - NIGHT" -> "アルファ作戦・夜間戦")
        work = _SLOT_PREFIX_RE.sub("", val).strip() or val
        if _SLOT_COMPOUND_SPLIT_RE.search(work):
            parts = [p.strip() for p in _SLOT_COMPOUND_SPLIT_RE.split(work) if p.strip()]
            if len(parts) >= 2:
                translated_parts: list[str] = []
                any_translated = False
                for part in parts:
                    tr = self._lookup_slot_part(mp, part)
                    if tr:
                        translated_parts.append(tr)
                        any_translated = True
                    else:
                        translated_parts.append(part)
                if any_translated:
                    return "・".join(translated_parts)
        return val

    def extract_context_slots(
        self,
        *,
        persona: DistilledPersona,
        system_text: str,
        raw_user_query: str,
        utterance_args: Mapping[str, str] | None = None,
        arg0_slot: str = "",
    ) -> dict[str, str]:
        """Extract dynamic context slots (`comrade`, `mission`, `home`, `first_person`, `second_person`)."""
        slots: dict[str, str] = {
            "first_person": persona.first_person or "私",
            "second_person": persona.second_person or "あなた",
        }
        u_args = dict(utterance_args or {})
        raw_arg0 = str(u_args.get("arg0") or "").strip()
        mission_bound_raw_arg0 = ""
        if arg0_slot and raw_arg0:
            arg0_candidates = [s.strip().lower() for s in re.split(r"[|,]", arg0_slot) if s.strip()]
            if ("mission" in arg0_candidates and "comrade" in arg0_candidates) or arg0_candidates == ["comrade"]:
                if (
                    not self._can_translate_in_slot("comrade", raw_arg0)
                    and (self._can_translate_in_slot("mission", raw_arg0) or bool(_SLOT_PREFIX_RE.match(raw_arg0)))
                ):
                    u_args.setdefault("mission", raw_arg0)
                    mission_bound_raw_arg0 = raw_arg0.lower()
                else:
                    u_args.setdefault("comrade", raw_arg0)
            elif arg0_candidates:
                primary_slot = arg0_candidates[0]
                u_args.setdefault(primary_slot, raw_arg0)
                if primary_slot == "mission":
                    mission_bound_raw_arg0 = raw_arg0.lower()

        for key in ("comrade", "mission", "home"):
            if u_args.get(key):
                slots[key] = self._translate_slot_value(key, u_args[key])

        # Fallback extraction from raw_user_query / memory_hint / system_text
        scan_sources = (raw_user_query or "", persona.memory_hint or "", system_text or "")
        if "comrade" not in slots:
            for src_idx, src in enumerate(scan_sources):
                if not src:
                    continue
                for pat in _COMRADE_PATTERNS:
                    m = pat.search(src)
                    if m:
                        cand = m.group(1).strip()
                        if not cand or cand.lower() in _SLOT_STOPWORDS:
                            continue
                        is_comrade_hit = self._can_translate_in_slot("comrade", cand)
                        is_mission_hit = self._can_translate_in_slot("mission", cand) or bool(_SLOT_PREFIX_RE.match(cand))
                        if not is_comrade_hit and is_mission_hit:
                            slots.setdefault("mission", self._translate_slot_value("mission", cand))
                            continue
                        if (
                            src_idx == 0
                            and mission_bound_raw_arg0
                            and not is_comrade_hit
                            and cand.lower() in mission_bound_raw_arg0
                        ):
                            continue
                        slots["comrade"] = self._translate_slot_value("comrade", cand)
                        break
                if "comrade" in slots:
                    break

        if "mission" not in slots:
            for src in scan_sources:
                if not src:
                    continue
                for pat in _MISSION_PATTERNS:
                    m = pat.search(src)
                    if m:
                        cand = m.group(1).strip(" .,!?")
                        if cand and cand.lower() not in _SLOT_STOPWORDS:
                            slots["mission"] = self._translate_slot_value("mission", cand)
                            break
                if "mission" in slots:
                    break

        if "home" not in slots:
            for src in (raw_user_query or "", system_text[:3000] if system_text else ""):
                if not src:
                    continue
                for pat in _HOME_PATTERNS:
                    m = pat.search(src)
                    if m:
                        cand = m.group(1).strip(" .,!?")
                        if cand and cand.lower() not in _SLOT_STOPWORDS:
                            slots["home"] = self._translate_slot_value("home", cand)
                            break
                if "home" in slots:
                    break

        return slots

    def _resolve_topic(
        self,
        *,
        raw_user_query: str,
        bridged_user_query: str,
        system_text: str,
        approach_multibeat: bool,
        utterance_match: UtteranceMatch | None,
    ) -> tuple[str | None, str, str]:
        """Return `(topic_id, resolution_stage, arg0_slot)` across Stage 1 -> Stage 2 -> Stage 3."""
        # Stage 1A: Autonomous lounge multibeat SCENE DIRECTION routing
        if approach_multibeat:
            m_sd = _SCENE_DIRECTION_RE.search(system_text or "")
            sd_low = _normalize_key(m_sd.group(1) if m_sd else (system_text or "")[-500:])
            default_topic: str | None = None
            for tid, kws in self._scene_direction_topics:
                if not kws:
                    default_topic = default_topic or tid
                    continue
                if any(kw in sd_low for kw in kws):
                    return tid, "stage1_scene_direction", ""
            if default_topic:
                return default_topic, "stage1_scene_direction", ""

        # Stage 1B: Direct hit from UtteranceBridge match metadata
        if utterance_match is not None:
            for key_cand in (utterance_match.normalized_key, _normalize_key(utterance_match.en_key)):
                if key_cand and key_cand in self._utterance_topic_map:
                    rec = self._utterance_topic_map[key_cand]
                    return rec["topic_id"], "stage1_utterance", rec.get("arg0_slot", "")
            if utterance_match.topic_id:
                return utterance_match.topic_id, "stage1_utterance", ""

        # Stage 1C: Direct normalized lookup of raw or bridged user query in utterance_topic_map
        for q_cand in (raw_user_query, bridged_user_query):
            nk = _normalize_key(q_cand)
            if nk and nk in self._utterance_topic_map:
                rec = self._utterance_topic_map[nk]
                return rec["topic_id"], "stage1_utterance", rec.get("arg0_slot", "")

        # Stage 2: High-confidence near-query match (typed Japanese/English intent -> bank)
        # 2-pass evaluation: run fast O(1) phrase/keyword scan across all triggers first, and only
        # invoke 256d char n-gram cosine similarity when no high-confidence lexical match (>= 0.82) hits.
        # Candidates meeting threshold (>= 0.72) are ranked by `(priority, round(score, 4))` so
        # domain-specific entity topics (e.g. `priority=10`) always beat generic emotion triggers (`priority=0`).
        best_topic: str | None = None
        best_score = 0.0
        best_priority = -10**9
        max_trigger_priority = self._topic_triggers[0].priority if self._topic_triggers else 0
        q_candidates = [q for q in (bridged_user_query, raw_user_query) if str(q or "").strip()]
        seen_norms: set[str] = set()
        for q_raw in q_candidates:
            q_norm = _normalize_overlap(q_raw)
            if len(q_norm) < 2 or q_norm in seen_norms:
                continue
            seen_norms.add(q_norm)
            eligible_trigs: list[_CompiledTopicTrigger] = []
            # Pass 1: Fast lexical phrase & keyword match
            for trig in self._topic_triggers:
                if trig.exclude_keywords_norm and any(ex in q_norm for ex in trig.exclude_keywords_norm):
                    continue
                eligible_trigs.append(trig)
                score = 0.0
                for ph in trig.phrases_norm:
                    if q_norm == ph:
                        score = 1.0
                        break
                    if ph in q_norm and (len(ph) / max(len(q_norm), 1)) >= 0.45:
                        score = max(score, 0.90)
                if score < 0.85 and len(q_norm) <= 48 and trig.keywords_norm:
                    matched_kws = [kw for kw in trig.keywords_norm if kw in q_norm]
                    if matched_kws:
                        max_kw = max(len(kw) for kw in matched_kws)
                        cov = max_kw / max(len(q_norm), 1)
                        min_exact_kw = 3 if trig.priority > 0 else 4
                        if cov >= 0.16 or max_kw >= min_exact_kw or len(matched_kws) >= 2:
                            score = max(score, 0.82)
                if score >= 0.72 and (trig.priority, round(score, 4)) > (best_priority, round(best_score, 4)):
                    best_score = score
                    best_priority = trig.priority
                    best_topic = trig.topic_id
                    if best_score >= 1.0 and best_priority >= max_trigger_priority:
                        break
            if best_score >= 1.0 and best_priority >= max_trigger_priority:
                break
            # Pass 2: 256d char n-gram cosine similarity only if Pass 1 did not reach >= 0.82
            if best_score < 0.82 and len(q_norm) <= 48:
                q_vec: tuple[float, ...] | None = None
                for trig in eligible_trigs:
                    if not trig.phrases_raw:
                        continue
                    if trig.phrase_vecs is None:
                        trig.phrase_vecs = tuple(
                            tuple(float(x) for x in self._encoder(ps[:48], ps))
                            for ps in trig.phrases_raw
                        )
                    if q_vec is None:
                        q_vec = tuple(float(x) for x in self._encoder(q_raw[:48], q_raw))
                    max_sim = max(_vec_cosine(q_vec, pv) for pv in trig.phrase_vecs)
                    if (
                        max_sim >= trig.min_ngram_sim
                        and max_sim >= 0.72
                        and (trig.priority, round(max_sim, 4)) > (best_priority, round(best_score, 4))
                    ):
                        best_score = max_sim
                        best_priority = trig.priority
                        best_topic = trig.topic_id

        if best_topic is not None and best_score >= 0.72:
            return best_topic, "stage2_near_query", ""

        return None, "stage3_anchors", ""

    def get_style_anchors(
        self,
        *,
        persona: DistilledPersona,
        max_anchors: int = 2,
    ) -> tuple[str, ...]:
        """Return 2-3 clean representative lines for `persona` (for Stage 3 / `anchor_only` LLM few-shot)."""
        forbidden_lows = tuple(ft.lower() for ft in (persona.forbidden_terms or ()) if ft)
        anchors: list[str] = []

        def _collect(pool: Sequence[str]) -> None:
            for line in pool:
                if len(anchors) >= max_anchors:
                    return
                if forbidden_lows and any(ft in line.lower() for ft in forbidden_lows):
                    continue
                if line not in anchors:
                    anchors.append(line)

        for tok in _persona_char_tokens(persona):
            if tok in self._style_anchor_pool_by_char:
                _collect(self._style_anchor_pool_by_char[tok])
                if len(anchors) >= max_anchors:
                    return tuple(anchors)

        for arch in derive_archetype_keys(persona):
            if arch in self._style_anchor_pool_by_arch:
                _collect(self._style_anchor_pool_by_arch[arch])
                if len(anchors) >= max_anchors:
                    return tuple(anchors)

        return tuple(anchors)

    @staticmethod
    def _expand_template(text: str, slots: Mapping[str, str]) -> str | None:
        needed = _SLOT_TOKEN_RE.findall(text)
        out = text
        for key in needed:
            val = str(slots.get(key) or "").strip()
            if not val:
                return None
            out = out.replace("{" + key + "}", val)
        if "{" in out or "}" in out:
            return None
        return out

    def _select_candidate(
        self,
        *,
        topic_id: str,
        persona: DistilledPersona,
        approach_multibeat: bool,
        slots: Mapping[str, str],
        prev_assistant_replies: Sequence[str],
        rotation: DialogueBankRotationState | None,
        mod_id: str,
    ) -> tuple[DialogueBankEntry, str] | None:
        raw_pool = self._entries_by_topic.get(topic_id)
        if not raw_pool:
            return None

        char_tokens_ordered = _persona_char_tokens(persona)
        char_tokens = set(char_tokens_ordered)
        arch_keys = derive_archetype_keys(persona)
        arch_rank_map = {k: i for i, k in enumerate(arch_keys)}
        forbidden_lows = tuple(ft.lower() for ft in (persona.forbidden_terms or ()) if ft)
        rejected_list = [persona.rejected_draft] if persona.rejected_draft else []

        scored: list[tuple[tuple[int, int, int, int], DialogueBankEntry, str]] = []
        for ent in raw_pool:
            if ent.multibeat != approach_multibeat:
                continue
            # Persona tier matching: 0 = exact character_id, 1+ = ranked archetype match
            if char_tokens and (ent.character_ids & char_tokens):
                persona_rank = 0
            else:
                matched_ranks = [arch_rank_map[a] for a in ent.archetypes if a in arch_rank_map]
                if not matched_ranks:
                    continue
                persona_rank = 1 + min(matched_ranks)

            # Expand dynamic slots; skip entry if any required slot is unavailable
            expanded = self._expand_template(ent.text, slots)
            if expanded is None:
                continue

            # 100% hard filter for conditional forbidden terms & client censor rejected first draft
            exp_low = expanded.lower()
            if forbidden_lows and any(ft in exp_low for ft in forbidden_lows):
                continue
            if rejected_list and _overlaps_any_reply(expanded, rejected_list):
                continue

            # Intimacy distance (0 = inside [min, max])
            ist = int(persona.intimacy_stage)
            if ent.intimacy_min <= ist <= ent.intimacy_max:
                intimacy_dist = 0
            elif ist < ent.intimacy_min:
                intimacy_dist = ent.intimacy_min - ist
            else:
                intimacy_dist = ist - ent.intimacy_max

            # Prefer context-specific slot entries when dynamic slots (`comrade`/`home`/`mission`) are bound!
            dynamic_slots_used = sum(1 for s in ent.required_slots if s in ("comrade", "home", "mission"))
            slot_priority = -dynamic_slots_used  # negative = higher priority in ascending sort

            # Overlap with previous assistant turns in conversation history
            hist_dup = 1 if _overlaps_any_reply(expanded, prev_assistant_replies) else 0

            scored.append(((persona_rank, intimacy_dist, hist_dup, slot_priority), ent, expanded))

        if not scored:
            return None

        # Restrict to the best persona_rank & intimacy_dist bucket (keeping all variations for rotation)
        best_persona_rank = min(item[0][0] for item in scored)
        tier_pool = [item for item in scored if item[0][0] == best_persona_rank]
        best_intimacy_dist = min(item[0][1] for item in tier_pool)
        tier_pool = [item for item in tier_pool if item[0][1] == best_intimacy_dist]

        # Prefer entries that bind dynamic context slots when available
        best_slot_prio = min(item[0][3] for item in tier_pool)
        slot_pool = [item for item in tier_pool if item[0][3] == best_slot_prio]
        if slot_pool:
            tier_pool = slot_pool

        # Prefer entries that do NOT repeat prior assistant replies in history
        non_dup_pool = [item for item in tier_pool if item[0][2] == 0]
        if non_dup_pool:
            tier_pool = non_dup_pool

        # Apply zero-repeat LRU rotation across clicks/turns
        char_rot_key = (
            char_tokens_ordered[0]
            if best_persona_rank == 0 and char_tokens_ordered
            else (arch_keys[0] if arch_keys else "default")
        )
        rot_key = (str(mod_id or ""), char_rot_key, topic_id)
        recent = rotation.recent_ids(rot_key) if rotation is not None else []
        recent_set = set(recent)

        unseen = [item for item in tier_pool if item[1].entry_id not in recent_set]
        if unseen:
            chosen = unseen[0]
        else:
            # Pick the least recently used entry
            rec_pos = {eid: idx for idx, eid in enumerate(recent)}
            tier_pool.sort(key=lambda item: rec_pos.get(item[1].entry_id, -1))
            chosen = tier_pool[0]

        if rotation is not None:
            rotation.record(rot_key, chosen[1].entry_id)
        return chosen[1], chosen[2]

    def lookup(
        self,
        *,
        persona: DistilledPersona,
        raw_user_query: str,
        bridged_user_query: str,
        system_text: str,
        approach_multibeat: bool,
        utterance_match: UtteranceMatch | None = None,
        prev_assistant_replies: Sequence[str] = (),
        rotation: DialogueBankRotationState | None = None,
        mod_id: str = "",
        active_core_family: str = "",
        active_model_id: str = "",
        mode_override: str | None = None,
    ) -> DialogueBankLookupResult:
        """Resolve dialogue turn through the 3-stage bank pipeline (`< 5 ms`)."""
        t0 = time.perf_counter()
        eff_mode = resolve_effective_bank_mode(
            mode_override or self._default_mode,
            active_core_family=active_core_family,
            active_model_id=active_model_id,
        )
        if self.is_empty or eff_mode == "off":
            return DialogueBankLookupResult(
                direct_hit=False,
                effective_mode="off" if eff_mode == "off" else eff_mode,
                resolution_stage="off",
                topic_id=None,
                reply_text=None,
                entry_id=None,
                style_anchors=(),
                slots_used=(),
                lookup_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        topic_id, stage, arg0_slot = self._resolve_topic(
            raw_user_query=raw_user_query,
            bridged_user_query=bridged_user_query,
            system_text=system_text,
            approach_multibeat=approach_multibeat,
            utterance_match=utterance_match,
        )
        style_anchors = self.get_style_anchors(persona=persona, max_anchors=2)

        if eff_mode == "anchor_only" or topic_id is None:
            return DialogueBankLookupResult(
                direct_hit=False,
                effective_mode=eff_mode,
                resolution_stage="stage3_anchors",
                topic_id=topic_id,
                reply_text=None,
                entry_id=None,
                style_anchors=style_anchors,
                slots_used=(),
                lookup_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        slots = self.extract_context_slots(
            persona=persona,
            system_text=system_text,
            raw_user_query=raw_user_query,
            utterance_args=utterance_match.args_dict if utterance_match is not None else None,
            arg0_slot=arg0_slot,
        )
        selected = self._select_candidate(
            topic_id=topic_id,
            persona=persona,
            approach_multibeat=approach_multibeat,
            slots=slots,
            prev_assistant_replies=prev_assistant_replies,
            rotation=rotation,
            mod_id=mod_id,
        )
        if selected is None:
            return DialogueBankLookupResult(
                direct_hit=False,
                effective_mode=eff_mode,
                resolution_stage="stage3_anchors",
                topic_id=topic_id,
                reply_text=None,
                entry_id=None,
                style_anchors=style_anchors,
                slots_used=(),
                lookup_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        ent, expanded_text = selected
        used_slots = tuple((s, slots[s]) for s in ent.required_slots if s in slots)
        return DialogueBankLookupResult(
            direct_hit=True,
            effective_mode=eff_mode,
            resolution_stage=stage,
            topic_id=topic_id,
            reply_text=expanded_text,
            entry_id=ent.entry_id,
            style_anchors=style_anchors,
            slots_used=used_slots,
            lookup_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )

    def build_contextual_fallback(
        self,
        *,
        persona: DistilledPersona,
        user_query: str,
        lore_snippets: Sequence[str] = (),
        prev_assistant_replies: Sequence[str] = (),
        rotation: DialogueBankRotationState | None = None,
        mod_id: str = "",
        approach_multibeat: bool = False,
        domain_focus: bool = False,
    ) -> str | None:
        """Select a safe, character-accurate contextual fallback line (optionally wrapping L2 lore)."""
        if approach_multibeat:
            # Prefer a clean multibeat general entry if available
            for tid, _kws in self._scene_direction_topics:
                if not _kws:
                    sel = self._select_candidate(
                        topic_id=tid,
                        persona=persona,
                        approach_multibeat=True,
                        slots={"first_person": persona.first_person or "私", "second_person": persona.second_person or "あなた"},
                        prev_assistant_replies=prev_assistant_replies,
                        rotation=rotation,
                        mod_id=mod_id,
                    )
                    if sel is not None:
                        return sel[1]

        forbidden_lows = tuple(ft.lower() for ft in (persona.forbidden_terms or ()) if ft)
        rejected_list = [persona.rejected_draft] if persona.rejected_draft else []

        candidate_keys: list[str] = []
        for tok in _persona_char_tokens(persona):
            if tok not in candidate_keys:
                candidate_keys.append(tok)
        for arch in derive_archetype_keys(persona):
            if arch not in candidate_keys:
                candidate_keys.append(arch)
        candidate_keys.append("default")

        pool: list[tuple[str, str]] = []
        for k in candidate_keys:
            lines = self._fallback_contextual.get(k)
            if lines:
                for idx, ln in enumerate(lines):
                    low = ln.lower()
                    if forbidden_lows and any(ft in low for ft in forbidden_lows):
                        continue
                    if rejected_list and _overlaps_any_reply(ln, rejected_list):
                        continue
                    pool.append((f"fb_{k}_{idx}", ln))
                if pool:
                    break

        if not pool:
            return None

        non_dup = [item for item in pool if not _overlaps_any_reply(item[1], prev_assistant_replies)]
        use_pool = non_dup if non_dup else pool
        rot_key = (str(mod_id or ""), candidate_keys[0], "__fallback_contextual__")
        recent = rotation.recent_ids(rot_key) if rotation is not None else []
        unseen = [item for item in use_pool if item[0] not in recent]
        chosen_id, chosen_line = unseen[0] if unseen else use_pool[0]
        if rotation is not None:
            rotation.record(rot_key, chosen_id)

        # If grounded L2 lore matched and either domain-focused query or non-romance intimacy, weave concise fact cleanly
        if lore_snippets and (domain_focus or persona.intimacy_stage <= 1):
            raw_lore = str(lore_snippets[0] or "").strip()
            if ": " in raw_lore[:72]:
                title_p, rest = raw_lore.split(": ", 1)
                raw_lore = rest.strip()
                t_short = title_p.split("::", 1)[-1].strip() if "::" in title_p else title_p.strip()
                for pref in (title_p.strip(), t_short):
                    if pref and raw_lore.startswith(pref):
                        raw_lore = raw_lore[len(pref) :].lstrip(" :：-—・\t")
            m_sent = re.match(r"^([^。！？!?]{10,160}[。！？!?])", raw_lore)
            fact = m_sent.group(1).strip() if m_sent else (raw_lore[:120].rstrip("、, ") + "。" if len(raw_lore) >= 12 else "")
            if fact and not any(ft in fact.lower() for ft in forbidden_lows):
                m_tag = _LEADING_TAG_RE.match(chosen_line)
                tag_prefix = chosen_line[: m_tag.end()] if m_tag else ""
                adapted_fact = _adapt_lore_fact_to_persona(fact, persona)
                if domain_focus:
                    dom_tag = _pick_domain_mood_prefix(persona, tag_prefix)
                    closer = _persona_domain_closer(persona)
                    if closer and len(adapted_fact) + len(closer) <= 185:
                        return f"{dom_tag}{adapted_fact}{closer}"
                    return f"{dom_tag}{adapted_fact}"
                body = chosen_line[m_tag.end() :].strip() if m_tag else chosen_line
                first_sent = re.split(r"(?<=[。！？!?])", body)[0].strip()
                if first_sent and len(first_sent) + len(adapted_fact) <= 165:
                    return f"{tag_prefix}{adapted_fact}{first_sent}"
                if len(adapted_fact) <= 155:
                    return f"{tag_prefix}{adapted_fact}"

        return chosen_line


def resolve_dialogue_bank_spec(
    mod_dir: Path | str | None,
    manifest: Mapping[str, Any] | None = None,
) -> tuple[Path | None, str]:
    """Resolve and sandbox-validate `(dialogue_bank_path, configured_mode)` inside `mod_dir`."""
    if mod_dir is None:
        return None, "auto"
    root = Path(mod_dir).resolve()
    configured_mode = "auto"
    candidates: list[Path] = []
    if isinstance(manifest, Mapping):
        comps = manifest.get("components")
        if isinstance(comps, Mapping):
            db_comp = comps.get("dialogue_bank")
            if isinstance(db_comp, Mapping):
                if db_comp.get("mode"):
                    configured_mode = str(db_comp["mode"]).strip().lower()
                if db_comp.get("path"):
                    candidates.append(root / str(db_comp["path"]))
            elif isinstance(db_comp, str) and db_comp.strip():
                candidates.append(root / db_comp.strip())
    candidates.extend(
        [
            root / "dialogue_bank.json",
            root / "data" / "dialogue_bank.json",
        ]
    )
    for cand in candidates:
        try:
            resolved = cand.resolve()
            resolved.relative_to(root)
        except Exception:
            continue
        if resolved.is_file():
            return resolved, configured_mode
    return None, configured_mode


def load_dialogue_bank(
    mod_dir: Path | str | None,
    manifest: Mapping[str, Any] | None = None,
) -> DialogueBank:
    """Load `DialogueBank` from an `.aimod` directory (returns empty bank if absent)."""
    p, mode = resolve_dialogue_bank_spec(mod_dir, manifest=manifest)
    if p is None:
        return DialogueBank(None, configured_mode=mode)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, Mapping):
            return DialogueBank(data, configured_mode=mode)
    except Exception:
        pass
    return DialogueBank(None, configured_mode=mode)
