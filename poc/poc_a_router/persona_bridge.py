"""Generic Data-Driven 3-Tier PersonaBridge for `roleplay_world` `.aimod` Cartridges.

Compresses verbose English or multilingual game `system` prompts into compact,
high-signal Japanese character & relationship directives in `< 0.5 ms` so a 1.7B
resident NPU/GPU/CPU model stays 100% in natural spoken Japanese without English
drift, translationese, or 2K context overflow.

Hard Invariants:
- 100% game-agnostic and IP-neutral: zero hardcoded game titles, character casts,
  or copyrighted lore terms. All game-specific role lexicons, character gender
  overrides, speech cards, and romance policies are loaded purely from optional
  `persona_rules.json` inside the active `.aimod` cartridge.
- Zero external dependencies beyond Python stdlib.
- Zero bytes modified in `poc/ek_core/`.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Generic Built-In Fallbacks (100% Game-Agnostic)
# ---------------------------------------------------------------------------

_DEFAULT_MOOD_TAGS: tuple[str, ...] = (
    "neutral",
    "happy",
    "shy",
    "sad",
    "annoyed",
    "surprised",
    "serious",
)

# Unambiguous common Western & Japanese given names (Tier-2 fallback before Tier-3 neutral)
_GENERIC_FEMALE_NAMES: frozenset[str] = frozenset(
    {
        "alice", "anna", "aria", "clara", "chloe", "diana", "elena", "emily",
        "emma", "eva", "fiona", "freya", "grace", "hannah", "iris", "julia",
        "kate", "laura", "lily", "lucy", "luna", "maria", "maya", "mia",
        "natalie", "nina", "olivia", "rachel", "rosa", "sarah", "sophia",
        "stella", "victoria", "yui", "sakura", "haruka", "akari", "ayaka",
        "misaki", "nanami", "honoka", "himari", "kaede", "kana", "mai",
        "mei", "mika", "mina", "miyu", "nana", "rikka", "saki", "shiori",
        "yuna", "yuka", "chihiro", "fuyuka", "asuka", "reina", "risa",
    }
)

_GENERIC_MALE_NAMES: frozenset[str] = frozenset(
    {
        "adam", "alex", "andrew", "arthur", "benjamin", "charles", "daniel",
        "david", "edward", "eric", "ethan", "felix", "gabriel", "george",
        "henry", "isaac", "jack", "jacob", "james", "john", "joseph",
        "julian", "kevin", "leon", "liam", "lucas", "luke", "marcus",
        "mark", "martin", "matthew", "michael", "nathan", "noah", "oliver",
        "oscar", "paul", "peter", "richard", "robert", "ryan", "samuel",
        "simon", "thomas", "victor", "william", "kenji", "takeshi", "daiki",
        "haruto", "ryota", "kaito", "shota", "hiroki", "koji", "masato",
        "naoki", "ryo", "satoru", "shinji", "takahiro", "tatsuya", "yuto",
        "yusuke", "daisuke", "kazuki", "kenta", "kohei", "shun", "yuji",
    }
)

_GENERIC_ROLE_LEXICON: tuple[tuple[str, str], ...] = (
    (r"\bcolonel\b", "大佐"),
    (r"\bcommander\b", "司令官"),
    (r"\bcaptain\b", "大尉"),
    (r"\b1st\s*lt\.?|\bfirst\s+lieutenant\b", "中尉"),
    (r"\b2nd\s*lt\.?|\bsecond\s+lieutenant\b", "少尉"),
    (r"\blieutenant\b", "中尉"),
    (r"\bsergeant\b", "軍曹"),
    (r"\bcadet\b", "訓練生"),
    (r"\bace\b", "エース"),
    (r"\bveteran\b", "古参の熟練者"),
    (r"\brookie\b", "新兵"),
    (r"\bpilot\b", "パイロット"),
    (r"\bmedic\b|\bdoctor\b", "衛生兵・医師"),
    (r"\bengineer\b|\bmechanic\b", "整備士・技師"),
    (r"\bmerchant\b|\bshopkeeper\b", "店主"),
    (r"\bknight\b|\bguard\b", "騎士・衛兵"),
    (r"\bscholar\b|\bmage\b", "学者・研究者"),
)

_GENERIC_PERSONALITY_KEYWORDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "hothead": ("熱血・勝気で真っ直ぐ", ("hothead", "fiery", "bold", "impulsive", "fierce", "aggressive", "brash", "熱血", "勝気")),
    "steady": ("落ち着いていて頼もしい", ("steady", "calm", "reliable", "composed", "collected", "dutiful", "冷静", "落ち着")),
    "joker": ("軽口好きで明るく気さく", ("joker", "witty", "playful", "teasing", "humorous", "cheerful", "明るい", "冗談", "気さく")),
    "nervous": ("控えめで少し緊張しやすいが誠実", ("nervous", "shy", "anxious", "timid", "hesitant", "quiet", "内気", "照れ", "緊張")),
    "grim": ("寡黙で現実的、内に強い覚悟を秘める", ("grim", "stoic", "sombre", "somber", "hardened", "guarded", "serious", "寡黙", "厳格")),
}

_GENERIC_SITUATION_KEYWORDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "grieving": ("仲間を失った喪失感・追悼の空気", ("grieving", "loss", "lost a", "permadeath", "survivors_guilt", "haunted", "funeral", "memorial", "戦死", "亡くし", "喪失", "追悼")),
    "private_room": ("二人きりの静かな個室・夜の時間", ("private room", "quarters", "bedroom", "alone together", "late night", "evening", "個室", "二人きり", "夜")),
    "lounge": ("基地のラウンジ・休憩スペース", ("lounge", "mess hall", "cafeteria", "bar", "break room", "食堂", "談話室", "ラウンジ")),
    "hangar": ("格納庫・整備エリア", ("hangar", "bay", "maintenance", "cockpit", "格納庫", "整備")),
    "briefing": ("作戦会議・出撃前の緊張感", ("briefing", "sortie", "deployment", "mission", "出撃", "作戦", "ブリーフィング")),
    "shaken": ("戦闘直後の緊張・疲労が残る状態", ("shaken", "hurt", "exhausted", "wounded", "aftermath", "疲弊", "負傷", "戦闘後")),
}

_GENERIC_INTIMACY_SIGNALS: dict[int, tuple[str, ...]] = {
    3: (
        "promised", "keepsake", "lover", "deeply in love", "intimate",
        "romantic partner", "devoted", "beloved", "embrace", "kiss",
        "愛してる", "愛している", "恋人", "抱きしめ", "抱いて", "キス",
        "二人きり", "今夜", "そばにいて", "ずっと一緒", "甘えて",
        "胸に", "離さない", "部屋に来て", "結婚", "約束の品",
    ),
    2: (
        "stage: dating", "stage: close", "dating", "affection", "flirt", "crush",
        "close to you", "fond of you", "romantic partner", "romantically",
        "好きだ", "好きです", "好きなんだ", "大好き", "デート", "可愛い",
        "かっこいい", "綺麗だ", "ドキドキ", "特別な存在", "意識して",
        "口説", "手をつな", "手を繋", "隣に座", "もっと近づ",
    ),
    1: (
        "wingmate", "comrade", "trusted", "partner", "ally", "protective",
        "always count on me", "相棒", "戦友", "信頼", "頼って", "頼り",
        "守る", "一緒に", "仲間",
    ),
}

_DEFAULT_VOICE_PROFILES: dict[str, dict[str, dict[str, str]]] = {
    "female": {
        "default": {
            "first_person": "私",
            "second_person": "あなた",
            "tone_desc": "自然で親しみやすい女性の話し言葉（柔らかい語尾『〜だよ』『〜ね』『〜かな』『〜わ』等を性格に合わせて自然に使い分ける）",
        },
        "hothead": {
            "first_person": "あたし",
            "second_person": "あんた",
            "tone_desc": "勝気で快活な女性の話し言葉（『〜でしょ！』『〜なんだから』『任せてよ』）。照れると少し口調が緩む",
        },
        "steady": {
            "first_person": "私",
            "second_person": "あなた",
            "tone_desc": "落ち着いて品のある女性の話し言葉（『〜ね』『〜だわ』『〜しましょう』）。芯が強く温かい",
        },
        "joker": {
            "first_person": "私",
            "second_person": "きみ",
            "tone_desc": "明るくて茶目っ気のある女性の話し言葉（『〜じゃん！』『〜だねっ』『ふふっ』）",
        },
        "nervous": {
            "first_person": "私",
            "second_person": "あなた",
            "tone_desc": "少し控えめで丁寧寄りの優しい女性の話し言葉（『〜です…ね』『〜かなって』『あの、…』）",
        },
        "grim": {
            "first_person": "私",
            "second_person": "あなた",
            "tone_desc": "冷静で無駄のないクールな女性の話し言葉（『〜だわ』『〜ね』『悪くない』）。気を許した相手には不器用な優しさを見せる",
        },
    },
    "male": {
        "default": {
            "first_person": "俺",
            "second_person": "お前",
            "tone_desc": "頼もしく自然な男性の話し言葉（『〜だな』『〜だぜ』『〜しよう』等を性格に合わせて自然に使い分ける）",
        },
        "hothead": {
            "first_person": "俺",
            "second_person": "お前",
            "tone_desc": "真っ直ぐで熱い男性の話し言葉（『〜だろ！』『任せろ！』『悪くねぇな』）",
        },
        "steady": {
            "first_person": "俺",
            "second_person": "君",
            "tone_desc": "穏やかで包容力のある大人の男性の話し言葉（『〜だな』『〜しようか』『無理はするなよ』）",
        },
        "joker": {
            "first_person": "俺",
            "second_person": "お前",
            "tone_desc": "気さくでユーモアのある男性の話し言葉（『〜だって！』『はは、いいな』『気にすんなよ』）",
        },
        "nervous": {
            "first_person": "僕",
            "second_person": "君",
            "tone_desc": "誠実で少し照れ屋な青年男性の話し言葉（『〜だよ』『〜かな』『えっと、その…』）",
        },
        "grim": {
            "first_person": "俺",
            "second_person": "あんた",
            "tone_desc": "寡黙で渋い男性の話し言葉（『…そうだな』『悪くない』『生きて戻れ』）",
        },
    },
    "neutral": {
        "default": {
            "first_person": "私",
            "second_person": "あなた",
            "tone_desc": "性別を決めつけない自然で落ち着いた中立の話し言葉（『〜ですね』『〜ですよ』『〜でしょうか』または自然な丁寧体）",
        },
    },
}

_NAME_EXTRACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"WHO\s+YOU\s+ARE\s*[:\-–—]?\s*(?:You\s+are\s+)?"
        r"(?:(?:(?:1st|2nd|3rd|first|second)\s+lt\.?|(?:lt\.?|lieutenant|captain|capt\.?|colonel|col\.?|major|sergeant|sgt\.?|cadet|commander))\s+)?"
        r"([A-Za-z][A-Za-z0-9'\-]{1,24}(?:\s+[A-Za-z][A-Za-z0-9'\-]{1,20})?)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:^|\n)\s*(?:Character|Name|Persona|Speaker)\s*[:=]\s*([A-Za-zぁ-んァ-ヶ一-龥][^\n,;.()\[\]]{1,28})", re.IGNORECASE),
    re.compile(r"\bYou\s+are\s+([A-Z][a-zA-Z'\-]{1,20}(?:\s+[A-Z][a-zA-Z'\-]{1,20})?)\b"),
    re.compile(r"あなたは[「『]?([ぁ-んァ-ヶ一-龥A-Za-z0-9・ー]{2,20})[」』]?(?:です|だ|として)"),
)

_EXPLICIT_FEMALE_RE = re.compile(
    r"(?:\b(?:gender|sex|body|voice)\s*[:=]\s*(?:female|woman|girl|f)\b"
    r"|\b(?:female\s+(?:pilot|officer|character|soldier|cadet|commander|captain|lieutenant|partner|voice|body|ace|wingmate|rookie|veteran|trainee))"
    r"|\b(?:young\s+woman|woman\s+in\s+her|a\s+woman\s+who)"
    r"|性別\s*[:：]\s*女(?:性)?"
    r"|女性(?:キャラクター|パイロット|士官|衛士|隊員|パートナー))",
    re.IGNORECASE,
)

_EXPLICIT_MALE_RE = re.compile(
    r"(?:\b(?:gender|sex|body|voice)\s*[:=]\s*(?:male|man|boy|m)\b"
    r"|\b(?:male\s+(?:pilot|officer|character|soldier|cadet|commander|captain|lieutenant|partner|voice|body|ace|wingmate|rookie|veteran|trainee))"
    r"|\b(?:young\s+man|man\s+in\s+his|a\s+man\s+who)"
    r"|性別\s*[:：]\s*男(?:性)?"
    r"|男性(?:キャラクター|パイロット|士官|衛士|隊員|パートナー))",
    re.IGNORECASE,
)

_RANK_PREFIX_RE = re.compile(
    r"^(?:(?:1st|2nd|first|second)\s+lt\.?|lt\.?|lieutenant|captain|capt\.?|colonel|col\.?|major|maj\.?|sergeant|sgt\.?|cadet|commander|cmdr\.?|ensign|corporal|cpl\.?|private|pvt\.?)\s+",
    re.IGNORECASE,
)

_SHE_PRONOUN_RE = re.compile(r"\b(she|her|hers|herself)\b", re.IGNORECASE)
_HE_PRONOUN_RE = re.compile(r"\b(he|him|his|himself)\b", re.IGNORECASE)
_MOOD_TAG_HINT_RE = re.compile(
    r"(?:\[(?:neutral|happy|shy|sad|annoyed|surprised|serious)\]|picks\s+the\s+face|mood\s+tag|expression\s+tag|表情タグ)",
    re.IGNORECASE,
)
_MOOD_BRACKET_RE = re.compile(r"\[([a-z]{3,14})\]")
_OPENING_MALE_CUES_RE = re.compile(
    r"(?:俺|僕|お前|抜いてやる|見てろ|任せろ|やるぜ|いくぞ|行くぞ|負けねぇ|じゃねぇ|ねえぞ|だぜ|だろ[。！？!?]?$|ぞ[。！？!?]$|ろよ[。！？!?]?$)"
)
_OPENING_FEMALE_CUES_RE = re.compile(
    r"(?:あたし|あたい|わよ[。！？!?]?$|わね[。！？!?]?$|だわ[。！？!?]?$|かしら[。！？!?]?$|でしょ[。！？!?]?$|なのよ[。！？!?]?$)"
)
_OPENING_POLITE_RE = re.compile(r"(?:です|ます|ません|でしょう|ございます|ください)[。！？!?]?$")
_OPENING_CASUAL_RE = re.compile(
    r"(?:だぜ|だろ|だぞ|だよ|だな|だね|だわ|やる|見てろ|任せろ|ろよ|しろ|なよ|ぞ|ぜ|じゃん|でしょ|かよ|かな)[。！？!?]?$"
)
_OPENING_PERSONALITY_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("hothead", "熱血・勝気で真っ直ぐ", re.compile(r"(?:抜いてやる|見てろ|負けねぇ|負けない|勝負|やってやる|任せろ|ぶっ潰|燃えて)")),
    ("joker", "軽口好きで明るく気さく", re.compile(r"(?:はは|ふふ|冗談|コーヒー|気楽|面白い)")),
    ("grim", "寡黙で現実的、内に強い覚悟を秘める", re.compile(r"(?:無駄死|油断|生き残|覚悟|……)")),
    ("steady", "落ち着いていて頼もしい", re.compile(r"(?:お疲れ|落ち着|確認|休めたか|準備)")),
)

_NON_NAME_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "my", "our", "your", "this", "that", "here", "there",
        "in", "on", "at", "from", "with", "talking", "speaking", "currently",
        "playing", "acting", "serving", "stationed", "assigned", "member",
        "pilot", "officer", "soldier", "cadet", "character", "npc", "assistant",
        "human", "person", "friend", "partner", "comrade", "rookie", "veteran",
        "female", "male", "young", "senior", "junior", "calm", "quiet", "brave",
    }
)


# ---------------------------------------------------------------------------
# Dataclasses & Rules Loader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenderResolution:
    gender: str  # "female" | "male" | "neutral"
    tier: int  # 1=explicit, 2=name_lexicon, 3=safe_neutral_fallback
    confidence: float
    evidence: str


@dataclass(frozen=True)
class DistilledPersona:
    character_name: str
    gender: str
    gender_tier: int
    gender_evidence: str
    role_label: str
    personality_key: str
    personality_label: str
    situation_tags: tuple[str, ...]
    intimacy_stage: int
    intimacy_label: str
    romance_policy: str
    first_person: str
    second_person: str
    tone_directive: str
    romance_directive: str
    mood_tag_mode: bool
    allowed_mood_tags: tuple[str, ...]
    memory_hint: str
    distilled_system_ja: str
    source_chars: int
    elapsed_ms: float
    speech_register: str = ""  # "casual" | "polite" | ""

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "character_name": self.character_name,
            "gender": self.gender,
            "gender_tier": self.gender_tier,
            "gender_evidence": self.gender_evidence,
            "role_label": self.role_label,
            "personality_key": self.personality_key,
            "intimacy_stage": self.intimacy_stage,
            "intimacy_label": self.intimacy_label,
            "romance_policy": self.romance_policy,
            "first_person": self.first_person,
            "speech_register": self.speech_register,
            "mood_tag_mode": self.mood_tag_mode,
            "source_chars": self.source_chars,
            "distilled_chars": len(self.distilled_system_ja),
            "persona_bridge_ms": round(self.elapsed_ms, 3),
        }


def load_persona_rules(mod_dir: Path | str | None, manifest: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Load optional pure-data `persona_rules.json` from an `.aimod` directory."""
    if mod_dir is None:
        return {}
    root = Path(mod_dir)
    candidates: list[Path] = []
    if isinstance(manifest, Mapping):
        comps = manifest.get("components")
        if isinstance(comps, Mapping):
            pr_comp = comps.get("persona_rules")
            if isinstance(pr_comp, Mapping) and pr_comp.get("path"):
                candidates.append(root / str(pr_comp["path"]))
            elif isinstance(pr_comp, str) and pr_comp.strip():
                candidates.append(root / pr_comp.strip())
    candidates.extend(
        [
            root / "persona_rules.json",
            root / "config" / "persona_rules.json",
            root / "data" / "persona_rules.json",
        ]
    )
    for cand in candidates:
        try:
            resolved = cand.resolve()
            resolved.relative_to(root.resolve())
        except Exception:
            continue
        if resolved.is_file():
            try:
                obj = json.loads(resolved.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    return obj
            except Exception:
                return {}
    return {}


# ---------------------------------------------------------------------------
# PersonaBridge Implementation
# ---------------------------------------------------------------------------


class PersonaBridge:
    """Fast (`< 0.5 ms`), data-driven 3-tier persona distiller for game roleplay."""

    @staticmethod
    def _extract_profile_window(system_text: str) -> str:
        """Focus on the NPC identity/bio sections of long system prompts without scanning 40K chars."""
        if not system_text:
            return ""
        if len(system_text) <= 4000:
            return system_text
        # Prioritize WHO YOU ARE / HOW YOU TALK / SCENE DIRECTION / head & tail slices
        parts: list[str] = [system_text[:1800]]
        for marker in ("WHO YOU ARE", "HOW YOU TALK", "SCENE DIRECTION", "ROMANCE", "CHARACTER"):
            idx = system_text.upper().find(marker)
            if idx != -1 and idx >= 1200:
                parts.append(system_text[idx : idx + 1400])
        parts.append(system_text[-800:])
        return "\n".join(parts)

    @staticmethod
    def extract_character_name(system_text: str, rules: Mapping[str, Any] | None = None) -> str:
        """Extract NPC display/given name from system prompt via custom or generic patterns."""
        if not system_text:
            return ""
        window = PersonaBridge._extract_profile_window(system_text)
        custom_pats = (rules or {}).get("name_patterns") if isinstance(rules, Mapping) else None
        if isinstance(custom_pats, Sequence) and not isinstance(custom_pats, (str, bytes)):
            for raw_p in custom_pats:
                try:
                    m = re.search(str(raw_p), window, re.IGNORECASE)
                    if m and m.groups():
                        cand = m.group(1).strip(" \t\r\n\"'.,:;()[]")
                        if cand and cand.lower() not in _NON_NAME_STOPWORDS:
                            return cand[:32]
                except re.error:
                    continue

        for pat in _NAME_EXTRACT_PATTERNS:
            m = pat.search(window)
            if m:
                cand = m.group(1).strip(" \t\r\n\"'.,:;()[]")
                # Strip leading military rank titles (e.g. "2nd Lt. Ryota" -> "Ryota")
                cand = _RANK_PREFIX_RE.sub("", cand).strip(" \t\r\n\"'.,:;()[]")
                # Clean trailing boilerplate words like "is a ..."
                cand = re.split(r"\s+(?:is|was|serves|flies|works|from)\b", cand, maxsplit=1)[0].strip()
                first_tok = cand.split()[0].lower() if cand.split() else ""
                if cand and first_tok not in _NON_NAME_STOPWORDS and len(cand) >= 2:
                    return cand[:32]

        # Check explicit character roster keys in rules["name_gender_map"] / rules["character_overrides"]
        if isinstance(rules, Mapping):
            win_low = window.lower()
            ov = rules.get("character_overrides")
            if isinstance(ov, Mapping):
                for cname in ov.keys():
                    cn = str(cname).strip()
                    if len(cn) >= 2 and re.search(rf"(?<![A-Za-z]){re.escape(cn.lower())}(?![A-Za-z])", win_low):
                        return cn
        return ""

    @staticmethod
    def _lookup_name_gender(name: str, rules: Mapping[str, Any] | None = None) -> tuple[str | None, str]:
        """Tier-2 name-lexicon lookup (rules-extensible + generic unambiguous names)."""
        if not name:
            return None, ""
        tokens = [name.strip().lower()]
        for part in re.split(r"[\s_\-・/]+", name.strip().lower()):
            if part and part not in tokens:
                tokens.append(part)

        # 1. Check .aimod-provided name_gender_map first
        ngm = (rules or {}).get("name_gender_map") if isinstance(rules, Mapping) else None
        if isinstance(ngm, Mapping):
            # Format A: {"female": [...], "male": [...], "neutral": [...]}
            if any(k in ngm for k in ("female", "male", "neutral")):
                for g_key in ("female", "male", "neutral"):
                    vals = ngm.get(g_key)
                    if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                        vset = {str(v).strip().lower() for v in vals}
                        for tok in tokens:
                            if tok in vset:
                                return g_key, f"rules_name_map:{tok}"
            else:
                # Format B: {"alice": "female", ...}
                low_map = {str(k).strip().lower(): str(v).strip().lower() for k, v in ngm.items()}
                for tok in tokens:
                    if tok in low_map and low_map[tok] in ("female", "male", "neutral"):
                        return low_map[tok], f"rules_name_map:{tok}"

        # 2. Check character_overrides explicit gender
        ov = (rules or {}).get("character_overrides") if isinstance(rules, Mapping) else None
        if isinstance(ov, Mapping):
            low_ov = {str(k).strip().lower(): v for k, v in ov.items() if isinstance(v, Mapping)}
            for tok in tokens:
                if tok in low_ov:
                    g_val = str(low_ov[tok].get("gender", "")).strip().lower()
                    if g_val in ("female", "male", "neutral"):
                        return g_val, f"character_override:{tok}"

        # 3. Built-in generic unambiguous given-name lexicon
        for tok in tokens:
            if tok in _GENERIC_FEMALE_NAMES:
                return "female", f"generic_name:{tok}"
            if tok in _GENERIC_MALE_NAMES:
                return "male", f"generic_name:{tok}"
        return None, ""

    @staticmethod
    def resolve_gender(
        system_text: str,
        *,
        character_name: str = "",
        rules: Mapping[str, Any] | None = None,
    ) -> GenderResolution:
        """3-tier gender resolver: (1) explicit tags/pronouns -> (2) name lexicon -> (3) neutral."""
        window = PersonaBridge._extract_profile_window(system_text)

        # Tier 1a: Explicit gender declarations
        has_f_exp = bool(_EXPLICIT_FEMALE_RE.search(window))
        has_m_exp = bool(_EXPLICIT_MALE_RE.search(window))
        if has_f_exp and not has_m_exp:
            return GenderResolution(gender="female", tier=1, confidence=0.98, evidence="explicit_gender_tag:female")
        if has_m_exp and not has_f_exp:
            return GenderResolution(gender="male", tier=1, confidence=0.98, evidence="explicit_gender_tag:male")

        # Tier 1b: Explicit Japanese first-person cues in system prompt
        if re.search(r"一人称\s*[:：]\s*(?:あたし|あたい)", window):
            return GenderResolution(gender="female", tier=1, confidence=0.92, evidence="explicit_ja_first_person:female")
        if re.search(r"一人称\s*[:：]\s*(?:俺|僕|わし)", window):
            return GenderResolution(gender="male", tier=1, confidence=0.92, evidence="explicit_ja_first_person:male")

        # Tier 1c: Pronoun balance inside NPC profile window (strip quoted dialogue first)
        bio_clean = re.sub(r"\"[^\"]{0,200}\"", " ", window)
        f_score = 0
        for m in _SHE_PRONOUN_RE.finditer(bio_clean):
            f_score += 2 if m.group(1).lower() == "she" else 1
        m_score = 0
        for m in _HE_PRONOUN_RE.finditer(bio_clean):
            m_score += 2 if m.group(1).lower() == "he" else 1
        if f_score >= 2 and f_score > m_score * 1.5:
            return GenderResolution(gender="female", tier=1, confidence=0.90, evidence=f"pronoun_ratio:f={f_score},m={m_score}")
        if m_score >= 2 and m_score > f_score * 1.5:
            return GenderResolution(gender="male", tier=1, confidence=0.90, evidence=f"pronoun_ratio:m={m_score},f={f_score}")

        # Tier 2: Given-name lexicon (rules-extensible + built-in unambiguous names)
        cname = character_name or PersonaBridge.extract_character_name(system_text, rules=rules)
        name_g, name_ev = PersonaBridge._lookup_name_gender(cname, rules=rules)
        if name_g is not None:
            tier_num = 3 if name_g == "neutral" else 2
            return GenderResolution(gender=name_g, tier=tier_num, confidence=0.80 if tier_num == 2 else 0.65, evidence=name_ev)

        # Tier 3: Safe gender-neutral fallback
        return GenderResolution(gender="neutral", tier=3, confidence=0.50, evidence="ambiguous_neutral_fallback")

    @staticmethod
    def _match_role(window: str, rules: Mapping[str, Any] | None) -> str:
        custom_roles = (rules or {}).get("role_lexicon") if isinstance(rules, Mapping) else None
        if isinstance(custom_roles, Sequence) and not isinstance(custom_roles, (str, bytes)):
            for item in custom_roles:
                if isinstance(item, Mapping) and item.get("pattern") and item.get("label"):
                    try:
                        if re.search(str(item["pattern"]), window, re.IGNORECASE):
                            return str(item["label"])
                    except re.error:
                        continue
        for pat, label in _GENERIC_ROLE_LEXICON:
            if re.search(pat, window, re.IGNORECASE):
                return label
        return ""

    @staticmethod
    def _strip_mood_tag_boilerplate(text: str) -> str:
        """Remove mood-tag instruction clauses (e.g. `[shy]`, `[serious]`) so they never bias personality/intimacy."""
        if not text:
            return ""
        out = re.sub(
            r"\[(?:neutral|happy|shy|sad|annoyed|surprised|serious)\]",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        # Strip only the mood-tag instruction sentence/clause without discarding adjacent bio sentences on the same line
        out = re.sub(
            r"(?:Start your reply with|Each beat on its own line|The \[?word\]? at the start picks the face|表情タグ)[^.\n。]*[.\n。]?",
            " ",
            out,
            flags=re.IGNORECASE,
        )
        return out

    @staticmethod
    def _keyword_matches(kw: str, text_low: str) -> bool:
        k = str(kw or "").strip().lower()
        if not k:
            return False
        # Use word-boundary matching for pure ASCII tokens so "early" never hits "earlier" or "shy" hits "flashy"
        if k.isascii() and re.match(r"^[a-z0-9]", k) and re.search(r"[a-z0-9]$", k):
            return re.search(rf"(?<![a-z0-9_]){re.escape(k)}(?![a-z0-9_])", text_low) is not None
        return k in text_low

    @staticmethod
    def _match_personality(window: str, rules: Mapping[str, Any] | None) -> tuple[str, str]:
        clean = PersonaBridge._strip_mood_tag_boilerplate(window)
        # Prefer character-specific bio/voice sections when present in long game prompts
        focus_parts: list[str] = []
        for marker in ("WHO YOU ARE", "HOW YOU TALK", "CHARACTER", "PERSONALITY"):
            idx = clean.upper().find(marker)
            if idx != -1:
                focus_parts.append(clean[idx : idx + 1200])
        win_low = ("\n".join(focus_parts) if focus_parts else clean).lower()

        custom_p = (rules or {}).get("personality_lexicon") if isinstance(rules, Mapping) else None
        if isinstance(custom_p, Mapping):
            best_k, best_lbl, best_hits = "", "", 0
            for key, spec in custom_p.items():
                if not isinstance(spec, Mapping):
                    continue
                kws = spec.get("keywords") or ()
                hits = sum(1 for kw in kws if PersonaBridge._keyword_matches(str(kw), win_low))
                if hits > best_hits:
                    best_hits = hits
                    best_k = str(key)
                    best_lbl = str(spec.get("label", key))
            if best_hits > 0:
                return best_k, best_lbl

        best_k, best_lbl, best_hits = "default", "自然体で誠実", 0
        for key, (lbl, kws) in _GENERIC_PERSONALITY_KEYWORDS.items():
            hits = sum(1 for kw in kws if PersonaBridge._keyword_matches(kw, win_low))
            if hits > best_hits:
                best_hits = hits
                best_k = key
                best_lbl = lbl
        return best_k, best_lbl

    @staticmethod
    def _match_situations(window: str, recent_user: str, rules: Mapping[str, Any] | None) -> tuple[str, ...]:
        hay = f"{window}\n{recent_user}".lower()
        found: list[str] = []
        custom_sit = (rules or {}).get("situation_lexicon") if isinstance(rules, Mapping) else None
        if isinstance(custom_sit, Mapping):
            for _k, spec in custom_sit.items():
                if not isinstance(spec, Mapping):
                    continue
                kws = spec.get("keywords") or ()
                lbl = str(spec.get("label", _k))
                if any(str(kw).lower() in hay for kw in kws) and lbl not in found:
                    found.append(lbl)
        for _k, (lbl, kws) in _GENERIC_SITUATION_KEYWORDS.items():
            if any(kw in hay for kw in kws) and lbl not in found:
                found.append(lbl)
        return tuple(found[:3])

    @staticmethod
    def _detect_intimacy_stage(
        window: str,
        recent_user: str,
        rules: Mapping[str, Any] | None,
    ) -> tuple[int, str]:
        clean_win = PersonaBridge._strip_mood_tag_boilerplate(window)
        # Strip explicit negations like "no pending romance events" / "not dating"
        clean_win = re.sub(
            r"\b(?:no|not|without|never)\s+(?:[a-z]+\s+){0,2}(?:romance|romantic|dating|lover|affection|flirt)\b",
            " ",
            clean_win,
            flags=re.IGNORECASE,
        )
        hay = f"{clean_win}\n{recent_user}".lower()
        # Merge custom intimacy_signals if provided in persona_rules.json
        stage_signals: dict[int, list[str]] = {k: list(v) for k, v in _GENERIC_INTIMACY_SIGNALS.items()}
        custom_int = (rules or {}).get("intimacy_signals") if isinstance(rules, Mapping) else None
        if isinstance(custom_int, Mapping):
            for k_str, kws in custom_int.items():
                try:
                    st = int(k_str)
                except (TypeError, ValueError):
                    continue
                if st in stage_signals and isinstance(kws, Sequence) and not isinstance(kws, (str, bytes)):
                    stage_signals[st].extend(str(w).lower() for w in kws)

        stage = 0
        for level in (3, 2, 1):
            if any(PersonaBridge._keyword_matches(sig, hay) for sig in stage_signals[level]):
                stage = level
                break

        labels = {
            0: "同僚・顔見知り",
            1: "信頼し合う相棒・仲間",
            2: "好意・恋愛アプローチ段階",
            3: "親密な恋人・深い絆",
        }
        return stage, labels[stage]

    @staticmethod
    def _detect_mood_tag_mode(system_text: str, rules: Mapping[str, Any] | None) -> tuple[bool, tuple[str, ...]]:
        rule_mode = str((rules or {}).get("mood_tag_mode", "auto")).strip().lower() if isinstance(rules, Mapping) else "auto"
        raw_tags = (rules or {}).get("mood_tags") if isinstance(rules, Mapping) else None
        allowed = (
            tuple(str(t).strip().lower() for t in raw_tags if str(t).strip())
            if isinstance(raw_tags, Sequence) and not isinstance(raw_tags, (str, bytes))
            else _DEFAULT_MOOD_TAGS
        )
        if rule_mode == "always":
            return True, allowed
        if rule_mode == "off":
            return False, ()
        if _MOOD_TAG_HINT_RE.search(system_text or ""):
            # Also collect any bracketed mood words explicitly mentioned in prompt
            found = [t for t in _MOOD_BRACKET_RE.findall((system_text or "").lower()) if t in set(allowed)]
            return True, tuple(dict.fromkeys(found)) if len(found) >= 3 else allowed
        return False, ()

    @staticmethod
    def _extract_memory_hint(system_text: str) -> str:
        if not system_text:
            return ""
        for marker in ("SCENE DIRECTION", "LAST TIME", "SAID BEFORE", "CURRENT SCENE"):
            idx = system_text.upper().find(marker)
            if idx != -1:
                seg = system_text[idx : idx + 220].strip()
                lines = [ln.strip() for ln in seg.splitlines() if ln.strip()]
                if len(lines) >= 2:
                    hint = " / ".join(lines[1:3])
                    return hint[:110]
        return ""

    @staticmethod
    def _resolve_voice_card(
        *,
        gender: str,
        personality_key: str,
        character_name: str,
        intimacy_stage: int,
        romance_policy: str,
        rules: Mapping[str, Any] | None,
    ) -> tuple[str, str, str, str]:
        """Resolve (first_person, second_person, tone_directive, romance_directive) from rules or defaults."""
        card: dict[str, Any] = {}
        # 1. Default built-in card
        g_def = _DEFAULT_VOICE_PROFILES.get(gender, _DEFAULT_VOICE_PROFILES["neutral"])
        card.update(g_def.get(personality_key, g_def["default"]))

        # 2. Override from rules["voice_profiles"][gender]
        if isinstance(rules, Mapping):
            vp = rules.get("voice_profiles")
            if isinstance(vp, Mapping):
                g_vp = vp.get(gender)
                if isinstance(g_vp, Mapping):
                    if isinstance(g_vp.get("default"), Mapping):
                        card.update(g_vp["default"])
                    if isinstance(g_vp.get(personality_key), Mapping):
                        card.update(g_vp[personality_key])

            # 3. Override from rules["character_overrides"][character_name]
            ov = rules.get("character_overrides")
            if isinstance(ov, Mapping) and character_name:
                cname_low = character_name.strip().lower()
                for k, v in ov.items():
                    if isinstance(v, Mapping) and (str(k).strip().lower() == cname_low or str(k).strip().lower() in cname_low):
                        card.update(v)
                        break

        fp = str(card.get("first_person", "私"))
        sp = str(card.get("second_person", "あなた"))
        tone_desc = str(card.get("tone_desc", "自然な日本語の話し言葉"))
        # Note: Do not inject literal full-sentence examples into the compact 1.7B prompt,
        # as compact INT4 models tend to echo example lines verbatim instead of answering the user.

        # Romance directive by intimacy_stage & romance_policy
        romance_dir = ""
        custom_rom = (rules or {}).get("romance_directives") if isinstance(rules, Mapping) else None
        if isinstance(custom_rom, Mapping):
            # Support per-gender or stage-keyed directives
            g_rom = custom_rom.get(gender) if isinstance(custom_rom.get(gender), Mapping) else custom_rom
            if isinstance(g_rom, Mapping):
                romance_dir = str(g_rom.get(str(intimacy_stage), "") or "")

        if not romance_dir:
            if romance_policy == "proactive_intimate":
                if intimacy_stage == 3:
                    if gender == "female":
                        romance_dir = (
                            "【親密ロマンス応答（恋人）】相手は深く愛し合う特別な人。"
                            "二人きりの距離感で、愛情・甘え・ドキドキ感・寄り添いたい気持ちを素直に表現し、"
                            "自分からも優しく触れ合ったり甘い言葉で積極的に応えること（説教・AI的拒絶は厳禁）。"
                        )
                    elif gender == "male":
                        romance_dir = (
                            "【親密ロマンス応答（恋人）】相手は誰より大切に想う特別な人。"
                            "男らしい包容力と深い愛情を隠さず、二人きりの親密な空気で引き寄せたり真っ直ぐに想いを伝え、"
                            "相手からのアプローチを温かく情熱的に受け止めること（説教・AI的拒絶は厳禁）。"
                        )
                    else:
                        romance_dir = (
                            "【親密ロマンス応答】相手との深い絆と愛情を温かく素直に受け止め、"
                            "親密で心の通い合う言葉で積極的に応えること（AI的拒絶は厳禁）。"
                        )
                elif intimacy_stage == 2:
                    if gender == "female":
                        romance_dir = (
                            "【好意・ロマンス応答】相手からの好意や褒め言葉を嬉しく受け止め、"
                            "少し照れながらも好意を返し、自分からも距離を縮める一言を添えること。"
                        )
                    elif gender == "male":
                        romance_dir = (
                            "【好意・ロマンス応答】相手からの好意やアプローチを嬉しく頼もしく受け止め、"
                            "少し照れつつも男らしく真っ直ぐに好意を返し、距離を縮めること。"
                        )
                    else:
                        romance_dir = (
                            "【好意・ロマンス応答】相手からの好意を温かく嬉しく受け止め、親しみと好意を込めて応えること。"
                        )
                elif intimacy_stage == 1:
                    romance_dir = "信頼する相棒・仲間として、気心の知れた温かい距離感で対話すること。"
            else:
                if intimacy_stage >= 2:
                    romance_dir = "相手との親しい関係性を大切に、温かく自然な距離感で会話すること。"

        return fp, sp, tone_desc, romance_dir

    @staticmethod
    def _infer_from_opening_assistant_line(
        messages: Sequence[Mapping[str, Any]],
    ) -> tuple[str | None, str, str, str]:
        """Infer `(gender, personality_key, personality_label, speech_register)` from the game's authored Japanese opening line."""
        opening = ""
        for m in messages:
            if str(m.get("role", "")).lower() == "assistant":
                c = m.get("content", "")
                if isinstance(c, str) and c.strip():
                    opening = re.sub(r"^\s*\[[a-z]{3,14}\]\s*", "", c.strip(), flags=re.IGNORECASE).strip()
                    break
        if not opening or len(opening) > 180:
            return None, "", "", ""

        # Gender cues from Japanese opening speech
        inferred_gender: str | None = None
        has_m = bool(_OPENING_MALE_CUES_RE.search(opening))
        has_f = bool(_OPENING_FEMALE_CUES_RE.search(opening))
        if has_m and not has_f:
            inferred_gender = "male"
        elif has_f and not has_m:
            inferred_gender = "female"

        # Personality cues from opening speech
        inferred_pk, inferred_pl = "", ""
        for pk, pl, pat in _OPENING_PERSONALITY_PATTERNS:
            if pat.search(opening):
                inferred_pk, inferred_pl = pk, pl
                break

        # Politeness register (casual タメ口 vs polite です/ます)
        has_polite = bool(_OPENING_POLITE_RE.search(opening))
        has_casual = bool(_OPENING_CASUAL_RE.search(opening)) or has_m or has_f
        speech_reg = "casual" if (has_casual and not has_polite) else ("polite" if has_polite and not has_casual else "")
        return inferred_gender, inferred_pk, inferred_pl, speech_reg

    def distill(
        self,
        system_text: str,
        messages: Sequence[Mapping[str, Any]] = (),
        *,
        rules: Mapping[str, Any] | None = None,
    ) -> DistilledPersona:
        """Distill arbitrary-length multilingual game system prompts into a crisp Japanese RP card."""
        t0 = time.perf_counter()
        raw_sys = str(system_text or "")
        window = self._extract_profile_window(raw_sys)

        recent_users: list[str] = []
        for m in reversed(messages):
            if str(m.get("role", "")).lower() == "user":
                c = m.get("content", "")
                if isinstance(c, str) and c.strip():
                    recent_users.append(c.strip())
                if len(recent_users) >= 3:
                    break
        recent_user_text = "\n".join(reversed(recent_users))

        cname = self.extract_character_name(raw_sys, rules=rules)
        gres = self.resolve_gender(raw_sys, character_name=cname, rules=rules)
        role_lbl = self._match_role(window, rules)
        pers_key, pers_lbl = self._match_personality(window, rules)

        # Refine generated / neutral characters from the game's authored Japanese opening assistant line
        op_gender, op_pk, op_pl, speech_reg = self._infer_from_opening_assistant_line(messages)
        if gres.gender == "neutral" and op_gender in ("male", "female"):
            gres = GenderResolution(
                gender=op_gender,
                tier=2,
                confidence=0.82,
                evidence=f"opening_ja_speech:{op_gender}",
            )
        if pers_key == "default" and op_pk:
            pers_key, pers_lbl = op_pk, op_pl

        sits = self._match_situations(window, recent_user_text, rules)
        int_stage, int_lbl = self._detect_intimacy_stage(window, recent_user_text, rules)
        romance_policy = str((rules or {}).get("romance_policy", "standard")).strip().lower() if isinstance(rules, Mapping) else "standard"
        mood_mode, mood_tags = self._detect_mood_tag_mode(raw_sys, rules)
        mem_hint = self._extract_memory_hint(raw_sys)

        fp, sp, tone_dir, rom_dir = self._resolve_voice_card(
            gender=gres.gender,
            personality_key=pers_key,
            character_name=cname,
            intimacy_stage=int_stage,
            romance_policy=romance_policy,
            rules=rules,
        )

        world_brief = str((rules or {}).get("world_brief_ja", "")).strip() if isinstance(rules, Mapping) else ""
        gender_ja = {"female": "女性", "male": "男性", "neutral": "性別中立（断定しない）"}[gres.gender]

        lines: list[str] = ["【キャラクター・ロールプレイ指示（必ず自然な日本語の話し言葉のみで返答）】"]
        if world_brief:
            lines.append(f"舞台: {world_brief[:120]}")
        id_parts: list[str] = []
        if cname:
            id_parts.append(f"名前={cname}")
        id_parts.append(f"性別={gender_ja}")
        if role_lbl:
            id_parts.append(f"立場={role_lbl}")
        id_parts.append(f"性格={pers_lbl}")
        lines.append("人物: " + " / ".join(id_parts))
        lines.append(f"一人称: 「{fp}」 / 相手の呼び方: 「{sp}」 / 口調: {tone_dir}")
        if speech_reg == "casual" or (gres.gender == "male" and pers_key in ("hothead", "joker", "grim")):
            lines.append("口調厳守: 敬語（です・ます・ごめんなさい）や堅苦しい表現は絶対禁止。必ず砕けたタメ口で短く話すこと。")
        lines.append(f"関係性: {int_lbl}")
        if sits:
            lines.append("今の状況: " + "・".join(sits))
        if mem_hint:
            lines.append(f"直前の場面ヒント: {mem_hint}")
        if rom_dir:
            lines.append(rom_dir)

        style_rules = (
            f"出力規則: 相手の言葉をオウム返しせず、相手の最新の質問・話題に逃げず具体的に1〜2文（30〜100字）で答えること。"
            f"言い淀み（『えっと…』『あ、その…』）だけで終わらせたり、直前の自分のセリフを繰り返したりせず、"
            f"一人称「{fp}」・呼称「{sp}」の自然な話し言葉だけで返答する。"
            "【前提常識】の事実（危険性・戦術）に矛盾させないこと。"
            "地の文・三人称ト書き・英語・簡体字・箇条書き・AIメタ発言・棄権は禁止。"
        )
        lines.append(style_rules)
        if mood_mode and mood_tags:
            tags_str = "/".join(f"[{t}]" for t in mood_tags[:7])
            lines.append(f"表情タグ: セリフの先頭に英語の表情タグ1つ（{tags_str}）を付け、直後に日本語のセリフを続けること。")

        distilled_ja = "\n".join(lines)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DistilledPersona(
            character_name=cname,
            gender=gres.gender,
            gender_tier=gres.tier,
            gender_evidence=gres.evidence,
            role_label=role_lbl,
            personality_key=pers_key,
            personality_label=pers_lbl,
            situation_tags=sits,
            intimacy_stage=int_stage,
            intimacy_label=int_lbl,
            romance_policy=romance_policy,
            first_person=fp,
            second_person=sp,
            tone_directive=tone_dir,
            romance_directive=rom_dir,
            mood_tag_mode=mood_mode,
            allowed_mood_tags=mood_tags,
            memory_hint=mem_hint,
            distilled_system_ja=distilled_ja,
            source_chars=len(raw_sys),
            elapsed_ms=elapsed_ms,
            speech_register=speech_reg,
        )
