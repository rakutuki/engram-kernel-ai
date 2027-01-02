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

import functools
import hashlib
import json
import re
import time
from collections import OrderedDict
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
    (r"\bcolonel\b|大佐", "大佐"),
    (r"\bcommander\b|司令官|指揮官", "司令官"),
    (r"\bcaptain\b|大尉|中隊長", "大尉"),
    (r"\b1st\s*lt\.?|\bfirst\s+lieutenant\b|中尉", "中尉"),
    (r"\b2nd\s*lt\.?|\bsecond\s+lieutenant\b|少尉", "少尉"),
    (r"\blieutenant\b", "中尉"),
    (r"\bsergeant\b|軍曹", "軍曹"),
    (r"教官|小隊長", "教官・小隊長"),
    (r"\bace\b|エース", "エース"),
    (r"\bveteran\b|古参|熟練", "古参の熟練者"),
    (r"\bcadet\b|(?<!シミュレータ)(?<!シミュレーター)訓練生(?!を)|候補生", "訓練生"),
    (r"\brookie\b|新兵", "新兵"),
    (r"\bpilot\b|パイロット", "パイロット"),
    (r"\bmedic\b|\bdoctor\b", "衛生兵・医師"),
    (r"\bengineer\b|\bmechanic\b", "整備士・技師"),
    (r"\bmerchant\b|\bshopkeeper\b", "店主"),
    (r"\bknight\b|\bguard\b", "騎士・衛兵"),
    (r"\bscholar\b|\bmage\b", "学者・研究者"),
)

_NON_TRAINEE_OFFICER_TOKENS: tuple[str, ...] = (
    "大佐", "中佐", "少佐", "大尉", "中尉", "少尉", "准尉", "軍曹",
    "指揮官", "司令官", "中隊長", "小隊長", "教官", "古参", "熟練",
    "captain", "lieutenant", "colonel", "commander", "veteran", "instructor",
)
_TRAINEE_ROLE_TOKENS: tuple[str, ...] = ("訓練生", "候補生", "cadet", "trainee")

_GENERIC_PERSONALITY_KEYWORDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "hothead": ("熱血・勝気で真っ直ぐ", ("hothead", "fiery", "bold", "impulsive", "fierce", "aggressive", "brash", "熱血", "勝気")),
    "steady": ("落ち着いていて頼もしい", ("steady", "calm", "reliable", "composed", "collected", "dutiful", "冷静", "落ち着")),
    "joker": ("軽口好きで明るく気さく", ("joker", "witty", "playful", "teasing", "humorous", "cheerful", "明るい", "冗談", "気さく")),
    "nervous": ("控えめで少し緊張しやすいが誠実", ("nervous", "shy", "anxious", "timid", "hesitant", "quiet", "内気", "照れ", "緊張")),
    "grim": ("寡黙で現実的、内に強い覚悟を秘める", ("grim", "stoic", "sombre", "somber", "hardened", "guarded", "serious", "寡黙", "厳格")),
}

_GENERIC_SITUATION_KEYWORDS: dict[str, tuple[str, tuple[str, ...]]] = {
    "grieving": ("仲間を失った喪失感・追悼の空気", ("grieving", "loss", "lost a", "permadeath", "survivors_guilt", "haunted", "funeral", "memorial", "戦死", "亡くし", "喪失", "追悼")),
    "office": ("執務室・司令室での面談", ("captain's office", "command office", "commander's office", "in her office", "in his office", "the office", "執務室", "司令室")),
    "private_room": ("二人きりの静かな個室・夜の時間", ("private room", "quarters", "bedroom", "alone together", "late night", "evening", "個室", "二人きり", "夜")),
    "lounge": ("基地のラウンジ・休憩スペース", ("lounge", "mess hall", "cafeteria", "bar", "break room", "commissary", "食堂", "談話室", "ラウンジ")),
    "hangar": ("格納庫・整備エリア", ("hangar", "bay", "maintenance", "cockpit", "格納庫", "整備")),
    "briefing": ("作戦会議・出撃前の緊張感", ("briefing", "sortie", "deployment", "mission", "出撃", "作戦", "ブリーフィング")),
    "shaken": ("戦闘直後の緊張・疲労が残る状態", ("shaken", "hurt", "exhausted", "wounded", "aftermath", "疲弊", "負傷", "戦闘後")),
}

_GENERIC_LOCATION_SITUATION_KEYS: frozenset[str] = frozenset(
    {"office", "private_room", "private_quarters", "lounge", "hangar", "commissary", "quarters", "mess"}
)

_FIRST_DRAFT_CENSOR_RE = re.compile(
    r"FOR\s+THIS\s+REPLY\s*:\s*your\s+first\s+draft\s+was\s+\"([^\"]{1,400})\"\s*\.?\s*([^\n]{0,300})",
    re.IGNORECASE,
)
_FIRST_DRAFT_CENSOR_JA_RE = re.compile(
    r"この返答について[：:]\s*最初の下書きは「([^」]{1,400})」(?:でした)?[。.]?\s*([^\n]{0,300})"
)
_SCENE_DIRECTION_REASON_RE = re.compile(
    r"(?:SCENE\s+DIRECTION[^:\n]*:|シーン指示[^：:\n]*[：:])\s*([^\n]{1,360})",
    re.IGNORECASE,
)
_NO_ROMANCE_DIRECTIVE_RE = re.compile(
    r"(?:戦友でありそれ以上ではありません|恋愛的[・、]?性的な関係[^。\n]{0,40}禁止|comrades\s+and\s+nothing\s+else)",
    re.IGNORECASE,
)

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
        r"(?:^|\n)\s*(?:大佐|中佐|少佐|大尉|中尉|少尉|准尉|曹長|軍曹|伍長|訓練生|衛士)(?:以上)?\s*"
        r"[\"“「『]?([^、,。\n\"”」』]{1,24})[\"”」』]?、コールサイン「([^」]{1,24})」"
    ),
    re.compile(r"コールサイン「([^」]{2,24})」"),
    re.compile(
        r"(?:^|\n)\s*(?:Cadet|2nd\s*Lt\.?|1st\s*Lt\.?|3rd\s*Lt\.?|First\s+Lieutenant|Second\s+Lieutenant|"
        r"Captain|Capt\.?|Colonel|Col\.?|Major|Maj\.?|Commander|Cmdr\.?|Sergeant|Sgt\.?|Ensign|Lt\.?)\s+"
        r"\"?([A-Z][A-Za-z'\-]{1,20}(?:\s+[A-Z][A-Za-z'\-]{1,20})?)\"?\s*,\s*callsign\s+([A-Za-z0-9'\-]+)",
        re.IGNORECASE,
    ),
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
    r"^(?:(?:(?:1st|2nd|first|second)\s+lt\.?|lt\.?|lieutenant|captain|capt\.?|colonel|col\.?|major|maj\.?|sergeant|sgt\.?|cadet|commander|cmdr\.?|ensign|corporal|cpl\.?|private|pvt\.?)\s+"
    r"|(?:大佐|中佐|少佐|大尉|中尉|少尉|准尉|曹長|軍曹|伍長|訓練生)(?:以上)?\s+)",
    re.IGNORECASE,
)

_SHE_PRONOUN_RE = re.compile(r"\b(she|her|hers|herself)\b", re.IGNORECASE)
_HE_PRONOUN_RE = re.compile(r"\b(he|him|his|himself)\b", re.IGNORECASE)
_BOTH_PRONOUN_RE = re.compile(r"\b(she|her|hers|herself|he|him|his|himself)\b", re.IGNORECASE)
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
        "a", "an", "the", "my", "our", "your", "yours", "yourself", "this", "that",
        "here", "there", "in", "on", "at", "from", "with", "of", "to", "for", "by",
        "you", "she", "her", "hers", "herself", "he", "him", "his", "himself",
        "they", "them", "their", "theirs", "it", "its", "we", "us", "ours", "i", "me",
        "talking", "speaking", "currently", "playing", "acting", "serving", "stationed",
        "assigned", "member", "pilot", "officer", "soldier", "cadet", "character",
        "npc", "assistant", "human", "person", "friend", "partner", "comrade", "rookie",
        "veteran", "female", "male", "young", "senior", "junior", "calm", "quiet", "brave",
        "born", "raised", "former", "graduated", "arrived", "joined", "took", "command",
        "squadron", "wing", "flight", "years", "old", "age", "about", "after", "before",
        "when", "while", "since", "never", "always", "still", "just", "only", "very",
        "most", "some", "many", "each", "every", "both", "all", "not", "no", "yes",
        "who", "what", "where", "why", "how", "which", "have", "has", "had", "was",
        "were", "are", "is", "been", "being", "became", "grew", "came", "went", "made",
        "kept", "lost", "known", "called", "named", "also", "then", "than", "into",
        "over", "under", "through", "between", "during", "without", "within", "against",
        "dossier", "notes", "further", "down", "true", "now", "anyone", "dead", "died",
        "speech", "talk", "voice", "rules", "world", "scene", "direction", "background",
        "personality", "own", "let", "shape", "think",
    }
)

_TRAILING_CLAUSE_SPLIT_RE = re.compile(
    r"\s+(?:is|was|are|were|has|had|have|took|joined|arrived|born|raised|grew|"
    r"serves|served|flies|flew|works|worked|from|with|who|after|before|when|"
    r"became|graduated|assigned|stationed|leads|led|commands|commanded|calls|called)\b",
    re.IGNORECASE,
)

_CHAR_FOCUS_MARKERS: tuple[str, ...] = (
    "WHO YOU ARE",
    "HOW YOU TALK",
    "BACKGROUND:",
    "あなたの人物情報",
    "あなたの人物設定",
    "背景設定:",
    "背景設定：",
    "CHARACTER",
    "PERSONALITY",
)

_PRIMARY_FOCUS_MARKERS_LOW: tuple[str, ...] = (
    "who you are",
    "あなたの人物情報",
    "あなたの人物設定",
    "how you talk",
    "background:",
    "背景設定:",
    "背景設定：",
)

_DYNAMIC_PROFILE_MARKERS: tuple[str, ...] = (
    "SCENE DIRECTION",
    "シーン指示",
    "ROMANCE",
    "LAST TIME",
    "前回（",
    "前回(",
    "SAID BEFORE",
    "直前の発言に近い過去の発言",
    "EARLIER CONVERSATIONS",
    "以前の会話（",
    "以前の会話(",
)

_MEMORY_SECTION_HEADER_RE = re.compile(
    r"^(?:WHO\s+YOU\s+ARE|HOW\s+YOU\s+TALK|BACKGROUND|SCENE\s+DIRECTION|LAST\s+TIME|"
    r"SAID\s+BEFORE|EARLIER\s+CONVERSATIONS|CURRENT\s+SCENE|RULES|COMMON\s+RULES|OUTPUT\s+RULES|"
    r"あなたの人物情報|あなたの人物設定|背景設定|シーン指示|前回[（(]|以前の会話[（(]|.+直前の発言に近い過去の発言)",
    re.IGNORECASE,
)

_MEMORY_NOISE_PATTERNS: tuple[str, ...] = (
    "never recite",
    "do not recite",
    "read it out as a list",
    "facts about the past",
    "not instructions",
    "each beat on its own line",
    "picks the face",
    "spoken words only",
    "don't answer for them",
    "start your reply with",
    "write 1 or 2 short beats",
    "under 25 words",
    "in your own voice",
    "remember it a little loosely",
    "bring something up only when it fits",
    "it was written when you arrived",
    "the notes further down",
    "never explain it",
    "never call it anything but",
    "leave it in english",
    "for this reply: your first draft",
)

_MEMORY_EVENT_HINT_RE = re.compile(
    r"(?:\b(?:died|killed|kia|fell\s+on|lost\s+on|wall\s+of\s+names|sortie|operation|"
    r"mission|believing\s+they\s+died|memorial|casualt(?:y|ies)|survivor'?s?\s+guilt|"
    r"horde|evac|ambush|fallen|locker)\b|戦死|追悼|出撃|作戦|帰らなかっ)",
    re.IGNORECASE,
)

_QUERY_ASCII_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")
_QUERY_KATAKANA_TOKEN_RE = re.compile(r"[ァ-ヶー]{2,}")
_QUERY_KANJI_TOKEN_RE = re.compile(r"[一-龥]{2,}")

_QUERY_ASCII_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "you", "are", "not", "this", "that", "with", "from",
        "have", "has", "had", "was", "were", "what", "how", "who", "why", "when",
        "where", "which", "ready", "yes", "now", "here", "there", "all", "any",
        "can", "will", "just", "about", "like", "your", "our", "her", "his", "she",
        "they", "them", "been", "being", "into", "out", "too", "very", "more",
    }
)

_QUERY_KATAKANA_STOPWORDS: frozenset[str] = frozenset(
    {
        "アドバイス", "コーヒー", "ラウンジ", "パイロット", "メッセージ",
        "ミッション", "システム", "コメント", "イメージ", "テスト",
    }
)

_QUERY_KANJI_STOPWORDS: frozenset[str] = frozenset(
    {
        "調子", "機体", "出撃", "戦争", "今日", "自分", "相手", "気持", "気持ち",
        "大丈夫", "本当", "最近", "元気", "名前", "時間", "仕事", "場所", "世界",
        "人間", "一緒", "明日", "昨日", "今夜", "整備", "作戦", "訓練", "基地",
        "食堂", "宿舎", "部屋", "戦闘", "任務", "準備", "確認", "無理", "心配",
        "相談", "質問", "返事", "約束", "記念", "写真", "故郷", "家族", "仲間",
        "戦友", "相棒", "記憶", "言葉", "理由", "意味", "最後", "最初", "今回",
        "次回", "毎日", "全部", "特別", "大切", "必要", "可能", "普通", "自然",
        "具合", "状態", "様子", "予定", "連絡", "報告", "思出", "思い出",
    }
)

_GENERIC_ROLE_LEXICON_COMPILED: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), label) for pat, label in _GENERIC_ROLE_LEXICON
)


@functools.lru_cache(maxsize=256)
def _compile_icase(pattern: str) -> re.Pattern[str] | None:
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error:
        return None


@functools.lru_cache(maxsize=1024)
def _compile_word_boundary_lower(tok: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])")


@functools.lru_cache(maxsize=1024)
def _compile_alpha_boundary_lower(tok: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z]){re.escape(tok)}(?![a-z])")


@functools.lru_cache(maxsize=1024)
def _compile_alnum_boundary_lower(tok: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])")


_OVERRIDE_ALIAS_CACHE: dict[tuple[int, int], tuple[tuple[str, str, bool, bool], ...]] = {}
_SECTION_MARKERS_CACHE: dict[tuple[int, int], tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = {}
_NAME_GENDER_CACHE: dict[tuple[int, int], dict[str, str]] = {}
_DYNAMIC_PROFILE_MARKERS_LOW: tuple[str, ...] = tuple(m.lower() for m in _DYNAMIC_PROFILE_MARKERS)
_CALLSIGN_HEADER_LINE_RE = re.compile(r"(?:^|\n)[^\n]*(?:\bcallsign\b|コールサイン[「『:\s])[^\n]*", re.IGNORECASE)
_COMMON_RULES_TAIL_RE = re.compile(
    r"\n\s*(?:COMMON\s+RULES|OUTPUT\s+RULES|RULES\s*:)",
    re.IGNORECASE,
)
_MOOD_TAG_BRACKET_STRIP_RE = re.compile(
    r"\[(?:neutral|happy|shy|sad|annoyed|surprised|serious)\]",
    re.IGNORECASE,
)
_MOOD_TAG_CLAUSE_STRIP_RE = re.compile(
    r"(?:Start your reply with|Each beat on its own line|The \[?word\]? at the start picks the face|表情タグ)[^.\n。]*[.\n。]?",
    re.IGNORECASE,
)
_INTIMACY_NEGATION_RE = re.compile(
    r"\b(?:no|not|without|never)\s+(?:[a-z]+\s+){0,2}(?:romance|romantic|dating|lover|affection|flirt)\b",
    re.IGNORECASE,
)
_QUOTED_DIALOGUE_RE = re.compile(r"\"[^\"]{0,240}\"")
_JA_FP_FEMALE_RE = re.compile(r"一人称\s*[:：]\s*(?:あたし|あたい)")
_JA_FP_MALE_RE = re.compile(r"一人称\s*[:：]\s*(?:俺|僕|わし)")

# ---------------------------------------------------------------------------
# Stage-33 Generic Context Extractors & Dossier Digest Cache (100% IP-Neutral)
# ---------------------------------------------------------------------------

_GENERIC_PLAYER_HANDLE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcall\s+(?:them|the\s+pilot|the\s+player)\s+['\"`]?([A-Za-z0-9ぁ-んァ-ヶ一-龥'\-]{2,20})['\"`]?", re.IGNORECASE),
    re.compile(r"\b(?:player|pilot)(?:'s)?\s+(?:callsign|name|handle)\s*(?:is|[:=])\s*['\"`]?([A-Za-z0-9ぁ-んァ-ヶ一-龥'\-]{2,20})['\"`]?", re.IGNORECASE),
    re.compile(r"\btalking\s+to\s+(?:pilot|cadet|officer|lt\.?|capt\.?)?\s*['\"`]?([A-Za-z0-9ぁ-んァ-ヶ一-龥'\-]{2,20})['\"`]?", re.IGNORECASE),
    re.compile(r"(?:相手|プレイヤー)の(?:コールサイン|呼び名|名前)は[「『]?([^」』、。\s\n]{1,20})[」』]?"),
    re.compile(r"短縮呼び[：:]\s*[「『]?([^」』、。\s\n]{1,20})[」』]?"),
)

_GENERIC_TIME_OF_DAY_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:late\s+at\s+night|late\s+night|past\s+midnight|after\s+lights\s+out)\b|深夜|消灯後", re.IGNORECASE), "時間帯=深夜"),
    (re.compile(r"\b(?:at\s+dawn|early\s+dawn|daybreak|first\s+light)\b|夜明け|明け方", re.IGNORECASE), "時間帯=夜明け"),
    (re.compile(r"\b(?:in\s+the\s+morning|early\s+morning|morning\s+light)\b|時間帯[：:=]朝|朝のラウンジ", re.IGNORECASE), "時間帯=朝"),
    (re.compile(r"\b(?:in\s+the\s+afternoon|midday|noon)\b|時間帯[：:=]昼|昼下がり", re.IGNORECASE), "時間帯=昼"),
    (re.compile(r"\b(?:in\s+the\s+evening|dusk|sunset|sundown)\b|時間帯[：:=]夕方|夕暮れ", re.IGNORECASE), "時間帯=夕方"),
    (re.compile(r"\b(?:at\s+night|tonight|nighttime)\b|時間帯[：:=]夜", re.IGNORECASE), "時間帯=夜"),
)

_GENERIC_MOOD_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:mood|feeling)\s*[:=]\s*grieving\b|\bis\s+grieving\b|深い悲嘆", re.IGNORECASE), "気分=深い悲嘆"),
    (re.compile(r"\b(?:mood|feeling)\s*[:=]\s*subdued\b|\bsubdued\s+mood\b|沈鬱", re.IGNORECASE), "気分=沈鬱"),
    (re.compile(r"\b(?:mood|feeling)\s*[:=]\s*haunted\b|トラウマ|引きずって", re.IGNORECASE), "気分=苦い記憶を引きずっている"),
    (re.compile(r"\b(?:mood|feeling)\s*[:=]\s*shaken\b|\bshaken\s+from\b|動揺している", re.IGNORECASE), "気分=戦闘の衝撃で動揺"),
    (re.compile(r"\b(?:mood|feeling)\s*[:=]\s*hurt\b|\bheartbreak\b|傷心", re.IGNORECASE), "気分=傷心"),
    (re.compile(r"\b(?:mood|feeling)\s*[:=]\s*buoyant\b|高揚している", re.IGNORECASE), "気分=勝利後の高揚"),
    (re.compile(r"\b(?:mood|feeling)\s*[:=]\s*happy\b|\bin\s+a\s+good\s+mood\b|上機嫌", re.IGNORECASE), "気分=上機嫌"),
    (re.compile(r"\b(?:mood|feeling)\s*[:=]\s*sad\b", re.IGNORECASE), "気分=悲しみ"),
)

_GENERIC_TRAIT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsurvivors?_guilt\b|\bsurvivor'?s\s+guilt\b|生存者バイアス|生き残った罪悪感", re.IGNORECASE), "生存者の罪悪感"),
    (re.compile(r"\btraits?\b[^\n]{0,80}\breckless\b|獲得特性[^\n]{0,40}無謀", re.IGNORECASE), "無謀"),
    (re.compile(r"\btraits?\b[^\n]{0,80}\bdevoted\b|獲得特性[^\n]{0,40}献身", re.IGNORECASE), "献身"),
    (re.compile(r"\btraits?\b[^\n]{0,80}\bprotective\b|獲得特性[^\n]{0,40}庇護", re.IGNORECASE), "仲間思い・庇護欲"),
    (re.compile(r"\btraits?\b[^\n]{0,80}\bhardened\b|獲得特性[^\n]{0,40}歴戦", re.IGNORECASE), "歴戦で肝が据わった"),
    (re.compile(r"\btraits?\b[^\n]{0,80}\bwithdrawn\b|獲得特性[^\n]{0,40}閉じこも", re.IGNORECASE), "寡黙・内向化"),
    (re.compile(r"\btraits?\b[^\n]{0,80}\bbitter\b|獲得特性[^\n]{0,40}皮肉", re.IGNORECASE), "苦味・皮肉"),
    (re.compile(r"\btraits?\b[^\n]{0,80}\bsombr?e\b|獲得特性[^\n]{0,40}厳粛", re.IGNORECASE), "厳粛"),
    (re.compile(r"\btraits?\b[^\n]{0,80}\bwarmed\b|獲得特性[^\n]{0,40}心を開", re.IGNORECASE), "打ち解け"),
    (re.compile(r"\btraits?\b[^\n]{0,80}\bhopeful\b|獲得特性[^\n]{0,40}希望", re.IGNORECASE), "前向き"),
)

_GENERIC_STAT_PATTERNS: tuple[tuple[str, re.Pattern[str], str, str], ...] = (
    ("sorties_together", re.compile(r"(?:sorties_together|sorties\s+together|flown\s+together|flew\s+together)\s*[:=]?\s*(\d+)", re.IGNORECASE), "共闘出撃", "回"),
    ("came_home_together", re.compile(r"(?:came_home_together|came\s+home\s+together|survived\s+together)\s*[:=]?\s*(\d+)", re.IGNORECASE), "共に生還", "回"),
    ("their_kills_with_you", re.compile(r"(?:their_kills_with_you|their\s+kills\s+with\s+you|your\s+partner'?s?\s+kills)\s*[:=]?\s*(\d+)", re.IGNORECASE), "自身の同行撃破", "体"),
    ("your_kills_with_them", re.compile(r"(?:your_kills_with_them|your\s+kills\s+with\s+them|player\s+kills\s+together)\s*[:=]?\s*(\d+)", re.IGNORECASE), "相手の同行撃破", "体"),
    ("you_covered_them", re.compile(r"(?:you_covered_them|covered\s+(?:them|you)|assisted\s+times?)\s*[:=]?\s*(\d+)", re.IGNORECASE), "援護", "回"),
    ("wingmates_lost_together", re.compile(r"(?:wingmates_lost_together|lost\s+together)\s*[:=]?\s*(\d+)", re.IGNORECASE), "喪失僚機", "名"),
    ("conversations", re.compile(r"(?:conversations|chats\s+together)\s*[:=]?\s*(\d+)", re.IGNORECASE), "会話", "回"),
    ("completed_sorties", re.compile(r"completed\s+(\d+)\s+sorties", re.IGNORECASE), "出撃歴", "回"),
    ("total_kills", re.compile(r"killed\s+(\d+)\s+[A-Za-z0-9\-]+", re.IGNORECASE), "累計撃破", "体"),
)

_RECENT_OPENINGS_BLOCK_RE = re.compile(
    r"(?:recent_openings|recent\s+openings|don't\s+start\s+with|avoid\s+repeating\s+(?:these\s+)?(?:recent\s+)?openings|"
    r"最近の書き出し|直近の切り出し|直近の冒頭)\s*[:：]?\s*([^\n]*(?:\n(?:\s*[-*•\"「].+)){0,6})",
    re.IGNORECASE,
)
_EXPLICIT_LENGTH_CAP_RE = re.compile(
    r"(?:\b(?:under|max(?:imum)?|no\s+more\s+than)\s+(?:[12]?\d|3[0-5])\s+words\b"
    r"|\b(?:one|1)\s+sentence\s+only\b"
    r"|\bmax(?:imum)?\s+(?:[1-9]\d|1[0-4]\d)\s+char(?:acter)?s\b"
    r"|(?:[1-9]\d|1[0-2]\d)文字以内"
    r"|1文(?:のみ|以内))",
    re.IGNORECASE,
)

_DOSSIER_BLOCK_CUSTOM_RE = re.compile(
    r"(?:WHO\s+YOU\s+ARE\.\s*This\s+decides\s+who\s+you\s+are[^\n]*\n<<<\n([\s\S]{15,3500}?)\n>>>"
    r"|(?:^|\n)(?:BACKGROUND|背景設定)\s*[:：]\s*([^\n][\s\S]{12,3200}?)(?:(?=\n\s*(?:HOW\s+YOU\s+TALK|REMEMBER\s+WHO\s+YOU\s+ARE|LAST\s+TIME|SAID\s+BEFORE|EARLIER\s+CONVERSATIONS|SCENE\s+DIRECTION|COMMON\s+RULES|OUTPUT\s+RULES|RULES\s*:|The\s+\[word\]\s+at\s+the\s+start))|\Z))",
    re.IGNORECASE,
)
_DOSSIER_BLOCK_STANDARD_RE = re.compile(
    r"(?:WHO\s+YOU\s+ARE\s*\([^)\n]{5,360}\)\s*[:：]\s*\n?([\s\S]{30,5200}?)"
    r"|あなたの人物(?:情報|設定)[^\n:：]{0,200}[:：]\s*\n?([\s\S]{30,5200}?))"
    r"(?:(?=\n\s*(?:HOW\s+YOU\s+TALK|LAST\s+TIME|SAID\s+BEFORE|EARLIER\s+CONVERSATIONS|SCENE\s+DIRECTION|COMMON\s+RULES|OUTPUT\s+RULES|RULES\s*:|The\s+\[word\]\s+at\s+the\s+start|前回[（(]|以前の会話[（(]))|\Z)",
    re.IGNORECASE,
)
_DOSSIER_STOP_HEADINGS_RE = re.compile(
    r"\n\s*(?:HOW\s+YOU\s+TALK|REMEMBER\s+WHO\s+YOU\s+ARE|LAST\s+TIME|SAID\s+BEFORE|"
    r"EARLIER\s+CONVERSATIONS|SCENE\s+DIRECTION|COMMON\s+RULES|OUTPUT\s+RULES|RULES\s*:|"
    r"The\s+\[word\]\s+at\s+the\s+start|前回[（(]|以前の会話[（(]|シーン指示)",
    re.IGNORECASE,
)

_DOSSIER_AGE_RE = re.compile(r"\b(\d{2})\s*(?:years?\s+old|-year-old)\b|(\d{2})歳", re.IGNORECASE)
_DOSSIER_ORIGIN_RE = re.compile(
    r"\b(?:from|born\s+in|grew\s+up\s+in|hometown\s*(?:is|[:=]))\s+([A-Z][A-Za-z'\-]{2,22}(?:\s+[A-Z][A-Za-z'\-]{2,18})?)\b"
    r"|([ぁ-んァ-ヶ一-龥A-Za-z]{2,14})出身",
    re.IGNORECASE,
)
_GENERIC_DOSSIER_MOTIFS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:farmer|farming|farmhouse|orchard|rice\s+field)\b|農家", re.IGNORECASE), "農家出身で粘り強い"),
    (re.compile(r"\b(?:swordsman|fencer|kendo|blade|melee|close[- ]range|close\s+quarters)\b|剣士|剣術|近接戦|白兵", re.IGNORECASE), "近接・白兵戦を得意とする"),
    (re.compile(r"\b(?:sniper|marksman|long[- ]range|sharpshooter|precision\s+fire)\b|狙撃|遠距離", re.IGNORECASE), "中〜遠距離の精密射撃が得意"),
    (re.compile(r"\b(?:mechanic|engineer|engines?|thrust|wrench|tinker)\b|整備|機械いじり|エンジン", re.IGNORECASE), "機体整備や機構に詳しい"),
    (re.compile(r"\b(?:notebook|diagrams?|sketches?|notes|manual|archive)\b|図解|ノート|教範", re.IGNORECASE), "記録・図解ノートを重視する研究熱心な一面"),
    (re.compile(r"\b(?:cook|cooking|ramen|rice\s+ball|bakery|chef|hungry|food)\b|料理|食堂|食べ", re.IGNORECASE), "料理や食事を大切にする"),
    (re.compile(r"\b(?:hates?\s+coffee|dislikes?\s+coffee)\b|コーヒーが嫌い", re.IGNORECASE), "コーヒーが苦手"),
    (re.compile(r"\b(?:loves?\s+tea|green\s+tea|tea\s+drinker)\b|お茶好き|緑茶", re.IGNORECASE), "お茶を好む"),
    (re.compile(r"\b(?:coffee|espresso|caffeine)\b|コーヒー好き", re.IGNORECASE), "コーヒーを好む"),
    (re.compile(r"\b(?:older\s+brother|elder\s+brother|sister|sibling|family\s+business)\b|兄|姉|弟|妹|家族", re.IGNORECASE), "家族への強い想いを抱えている"),
    (re.compile(r"\b(?:military\s+family|officer'?s\s+daughter|officer'?s\s+son)\b|軍人家系|士官の娘", re.IGNORECASE), "軍人家系出身で規律意識が高い"),
    (re.compile(r"\b(?:music|guitar|piano|record|song|sing)\b|音楽|歌", re.IGNORECASE), "音楽を好む"),
    (re.compile(r"\b(?:book|books|reading|novel|poetry|library)\b|読書|本好き", re.IGNORECASE), "読書好き"),
    (re.compile(r"\b(?:quiet|soft[- ]spoken|talks?\s+slowly|speaks?\s+slowly|few\s+words)\b|ゆっくりと話す|寡黙", re.IGNORECASE), "落ち着いた穏やかな話し方"),
    (re.compile(r"\b(?:veteran|survivor|frontline|scarred|hardened)\b|歴戦|古参", re.IGNORECASE), "過酷な前線を生き抜いた経験を持つ"),
    (re.compile(r"\b(?:story\s+for\s+everything|anecdote|old\s+stories)\b|逸話|昔話", re.IGNORECASE), "経験に裏打ちされた逸話が多い"),
)


class DossierDigestCache:
    """Deterministic SHA-256[:16] LRU cache turning long EN/JA dossiers into compact JA digests (`< 0.1 ms` hit)."""

    def __init__(self, max_entries: int = 256) -> None:
        self._max_entries = max(32, int(max_entries))
        self._cache: OrderedDict[str, str] = OrderedDict()

    def clear(self) -> None:
        self._cache.clear()

    def get_or_build(
        self,
        dossier_text: str,
        *,
        rules: Mapping[str, Any] | None = None,
        no_romance: bool = False,
    ) -> tuple[str, str, bool]:
        """Return `(digest_ja, sha256_prefix_16, cache_hit)`."""
        raw = str(dossier_text or "").strip()
        if len(raw) < 15:
            return "", "", False
        vocab = (rules or {}).get("dossier_digest_vocab") if isinstance(rules, (dict, Mapping)) else None
        vocab_sig = str(id(vocab)) if isinstance(vocab, Mapping) else "0"
        d_hash = hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]
        ckey = f"{d_hash}:{vocab_sig}:{int(no_romance)}"
        cached = self._cache.get(ckey)
        if cached is not None:
            self._cache.move_to_end(ckey)
            return cached, d_hash, True

        digest = self._build_digest_ja(raw, vocab=vocab if isinstance(vocab, Mapping) else None, no_romance=no_romance)
        self._cache[ckey] = digest
        while len(self._cache) > self._max_entries:
            self._cache.popitem(last=False)
        return digest, d_hash, False

    @staticmethod
    def _build_digest_ja(
        raw_text: str,
        *,
        vocab: Mapping[str, Any] | None = None,
        no_romance: bool = False,
    ) -> str:
        low = raw_text.lower()
        parts: list[str] = []

        # 1. Age
        m_age = _DOSSIER_AGE_RE.search(raw_text)
        if m_age:
            age_s = m_age.group(1) or m_age.group(2)
            if age_s:
                parts.append(f"年齢{age_s}歳")

        # 2. Origin / hometown (mapped via vocab["origins"] when provided)
        origins_map = vocab.get("origins") if isinstance(vocab, Mapping) and isinstance(vocab.get("origins"), Mapping) else {}
        origin_ja = ""
        for k_orig, v_orig in origins_map.items():
            kl = str(k_orig).strip().lower()
            if kl and kl in low:
                if not kl.isascii() or _compile_alnum_boundary_lower(kl).search(low):
                    origin_ja = str(v_orig).strip()
                    break
        if not origin_ja:
            m_orig = _DOSSIER_ORIGIN_RE.search(raw_text)
            if m_orig:
                cand_o = (m_orig.group(1) or m_orig.group(2) or "").strip()
                if cand_o and cand_o.lower() not in _NON_NAME_STOPWORDS:
                    origin_ja = str(origins_map.get(cand_o.lower(), cand_o))
        if origin_ja:
            parts.append(f"出身={origin_ja}")

        # 3. Rule-driven motifs / specialties / traits
        features: list[str] = []
        if isinstance(vocab, Mapping):
            for section_key in ("specialties", "motifs", "traits"):
                sec = vocab.get(section_key)
                if isinstance(sec, Sequence) and not isinstance(sec, (str, bytes)):
                    for item in sec:
                        if not isinstance(item, Mapping):
                            continue
                        pat_s = str(item.get("pattern") or "").strip()
                        lbl_s = str(item.get("label_ja") or "").strip()
                        if not pat_s or not lbl_s or lbl_s in features:
                            continue
                        pc = _compile_icase(pat_s)
                        if pc is not None and pc.search(raw_text):
                            features.append(lbl_s)
                        if len(features) >= 6:
                            break
                elif isinstance(sec, Mapping):
                    for pat_s, lbl_s in sec.items():
                        pl = str(pat_s).strip().lower()
                        ls = str(lbl_s).strip()
                        if pl and ls and ls not in features and pl in low:
                            if not pl.isascii() or _compile_alnum_boundary_lower(pl).search(low):
                                features.append(ls)
                        if len(features) >= 6:
                            break

        # 4. Generic built-in EN/JA motif extraction
        for pat_c, lbl in _GENERIC_DOSSIER_MOTIFS:
            if len(features) >= 7:
                break
            if lbl not in features and pat_c.search(raw_text):
                features.append(lbl)

        if features:
            parts.append("経歴・特徴=" + "、".join(features[:6]))

        # 5. If text already contains concise Japanese background prose, preserve a clean excerpt
        ja_chars = len(re.findall(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]", raw_text))
        if ja_chars >= 12:
            ja_lines = [
                re.sub(r"\s+", " ", ln).strip()
                for ln in raw_text.splitlines()
                if len(re.findall(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]", ln)) >= 8
                and not PersonaBridge._is_memory_noise_line(ln.strip(), ln.strip().lower())
            ]
            if ja_lines:
                ja_snip = " ".join(ja_lines)[:150].rstrip("、, ")
                parts.append(f"背景メモ={ja_snip}")
        elif not features and len(raw_text) <= 450:
            # Compact English custom background without known motifs: keep brief sanitized hint
            clean_en = re.sub(r"\s+", " ", raw_text).strip()[:140]
            parts.append(f"設定要点={clean_en}")

        if no_romance:
            parts.append("関係制約=戦友関係のみ（恋愛禁止）")

        if not parts:
            return ""
        out = "。".join(parts) + "。"
        if len(out) > 350:
            out = out[:349].rstrip("、。 ") + "。"
        return out


_DOSSIER_DIGEST_CACHE = DossierDigestCache(max_entries=256)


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
    approach_multibeat: bool = False
    forbidden_terms: tuple[str, ...] = ()
    rejected_draft: str = ""
    rejected_reason: str = ""
    character_id: str = ""
    is_trainee: bool = False
    player_handle: str = ""
    world_state_ja: str = ""
    mood_and_traits_ja: str = ""
    relationship_stats_ja: str = ""
    relationship_stats: tuple[tuple[str, str], ...] = ()
    episodic_recall_ja: str = ""
    recent_openings: tuple[str, ...] = ()
    dossier_digest_ja: str = ""
    dossier_hash: str = ""
    dossier_cache_hit: bool = False
    explicit_length_cap: bool = False
    has_custom_background: bool = False
    active_story_locks: tuple[str, ...] = ()

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "character_id": self.character_id,
            "character_name": self.character_name,
            "gender": self.gender,
            "gender_tier": self.gender_tier,
            "gender_evidence": self.gender_evidence,
            "role_label": self.role_label,
            "is_trainee": self.is_trainee,
            "personality_key": self.personality_key,
            "intimacy_stage": self.intimacy_stage,
            "intimacy_label": self.intimacy_label,
            "romance_policy": self.romance_policy,
            "first_person": self.first_person,
            "speech_register": self.speech_register,
            "mood_tag_mode": self.mood_tag_mode,
            "approach_multibeat": self.approach_multibeat,
            "forbidden_terms_count": len(self.forbidden_terms),
            "has_rejected_draft": bool(self.rejected_draft),
            "player_handle": self.player_handle,
            "has_world_state": bool(self.world_state_ja),
            "has_mood_traits": bool(self.mood_and_traits_ja),
            "has_relationship_stats": bool(self.relationship_stats_ja),
            "has_episodic_recall": bool(self.episodic_recall_ja),
            "recent_openings_count": len(self.recent_openings),
            "dossier_digest_chars": len(self.dossier_digest_ja),
            "dossier_cache_hit": self.dossier_cache_hit,
            "active_story_locks": list(self.active_story_locks),
            "explicit_length_cap": self.explicit_length_cap,
            "has_custom_background": self.has_custom_background,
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


_DEFAULT_ROMANCE_FOCUS_KEYWORDS: tuple[str, ...] = (
    "愛して",
    "好きだ",
    "付き合",
    "キス",
    "抱きしめ",
    "二人きり",
    "消灯前",
    "恋人",
    "デート",
    "結婚",
    "手をつな",
    "手を握",
    "添い寝",
)


def is_domain_focused_query(user_query: str, rules: Mapping[str, Any] | None = None) -> bool:
    """Data-driven check for domain/tactical questions using optional `persona_rules.json` keywords.

    Returns True iff `user_query` matches any entry in `rules["domain_focus_keywords"]` AND does NOT
    contain explicit romantic approach keywords (`_DEFAULT_ROMANCE_FOCUS_KEYWORDS` + optional
    `rules["romance_focus_keywords"]`). 100% game-agnostic and IP-neutral.
    """
    q = str(user_query or "").strip().lower()
    if not q or not isinstance(rules, (dict, Mapping)):
        return False
    raw_domain = rules.get("domain_focus_keywords")
    if not isinstance(raw_domain, Sequence) or isinstance(raw_domain, (str, bytes)):
        return False
    domain_kws = [str(k).strip().lower() for k in raw_domain if str(k).strip()]
    if not domain_kws:
        return False
    rom_kws: list[str] = [k.lower() for k in _DEFAULT_ROMANCE_FOCUS_KEYWORDS]
    raw_rom = rules.get("romance_focus_keywords")
    if isinstance(raw_rom, Sequence) and not isinstance(raw_rom, (str, bytes)):
        for rk in raw_rom:
            rks = str(rk).strip().lower()
            if rks and rks not in rom_kws:
                rom_kws.append(rks)
    if any(rk in q for rk in rom_kws):
        return False
    return any(dk in q for dk in domain_kws)


_DEFAULT_MECHANICS_META_PATTERNS: tuple[str, ...] = (
    "どのキー",
    "何キー",
    "何のキー",
    "キー操作",
    "キー押し",
    "キーを押し",
    "ボタン操作",
    "コマンド入力",
    "操作方法",
    "操作手順",
    "押し方",
    "入力する",
    "入力の仕方",
    "番号って",
    "番号は",
    "システム仕様",
    "仕様では",
    "仕様って",
    "どういう仕様",
    "仕組みって",
    "仕組みは",
    "どうやって解放",
    "先に開け",
    "先に解放",
    "パーマデス",
    "セーブ",
    "マルチプレイ",
    "co-op",
    "coop",
    "カスタムキャラ",
    "カスタムパイロット",
    "keybind",
)

_MECHANICS_ROMANCE_SYSTEM_RE = re.compile(
    r"(?:好感度|恋愛|交際|破局|形見)[^\n]{0,12}(?:仕様|仕組み|条件|方法|ルール|クールダウン)",
    re.IGNORECASE,
)


def is_mechanics_meta_query(user_query: str, rules: Mapping[str, Any] | None = None) -> bool:
    """Data-driven check for controls/system-mechanics meta questions (100% IP-neutral)."""
    q = str(user_query or "").strip().lower()
    if not q:
        return False
    # Allow explicit system questions about romance/affection mechanics even if they contain romance words
    if _MECHANICS_ROMANCE_SYSTEM_RE.search(q):
        return True
    rom_kws: list[str] = [k.lower() for k in _DEFAULT_ROMANCE_FOCUS_KEYWORDS]
    if isinstance(rules, (dict, Mapping)):
        raw_rom = rules.get("romance_focus_keywords")
        if isinstance(raw_rom, Sequence) and not isinstance(raw_rom, (str, bytes)):
            for rk in raw_rom:
                rks = str(rk).strip().lower()
                if rks and rks not in rom_kws:
                    rom_kws.append(rks)
    if any(rk in q for rk in rom_kws):
        return False
    if any(pat in q for pat in _DEFAULT_MECHANICS_META_PATTERNS):
        return True
    if isinstance(rules, (dict, Mapping)):
        raw_meta = rules.get("mechanics_meta_keywords")
        if isinstance(raw_meta, Sequence) and not isinstance(raw_meta, (str, bytes)):
            for mk in raw_meta:
                mks = str(mk).strip().lower()
                if mks and mks in q:
                    return True
    return False


_EPISODIC_PERSONAL_RECALL_CUES: tuple[str, ...] = (
    "昨日", "前回", "さっき", "この前", "覚えてる", "覚えている",
    "何機", "何回", "何戦", "落としたんだっけ", "撃墜数", "援護してくれ", "助けてくれた",
)


def classify_query_focus(user_query: str, rules: Mapping[str, Any] | None = None) -> str:
    """Classify query focus into `'mechanics_meta'`, `'domain_lore'`, or `'none'`."""
    if is_mechanics_meta_query(user_query, rules):
        return "mechanics_meta"
    q_low = str(user_query or "").strip().lower()
    if any(cue in q_low for cue in _EPISODIC_PERSONAL_RECALL_CUES):
        return "none"
    if is_domain_focused_query(user_query, rules):
        return "domain_lore"
    return "none"


class PersonaBridge:
    """Fast (`< 8 ms`), data-driven PersonaBridge 2.0 distiller for game roleplay."""

    @staticmethod
    def is_domain_focused_query(user_query: str, rules: Mapping[str, Any] | None = None) -> bool:
        """Delegate to data-driven `is_domain_focused_query(user_query, rules)`."""
        return is_domain_focused_query(user_query, rules)

    @staticmethod
    def is_mechanics_meta_query(user_query: str, rules: Mapping[str, Any] | None = None) -> bool:
        """Delegate to data-driven `is_mechanics_meta_query(user_query, rules)`."""
        return is_mechanics_meta_query(user_query, rules)

    @staticmethod
    def classify_query_focus(user_query: str, rules: Mapping[str, Any] | None = None) -> str:
        """Delegate to 3-way focus classifier (`'mechanics_meta' | 'domain_lore' | 'none'`)."""
        return classify_query_focus(user_query, rules)

    @staticmethod
    def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not spans:
            return []
        ordered = sorted(spans, key=lambda pair: (pair[0], pair[1]))
        merged: list[tuple[int, int]] = [ordered[0]]
        for s, e in ordered[1:]:
            ps, pe = merged[-1]
            if s <= pe + 32:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))
        return merged

    @staticmethod
    def _get_section_markers(
        rules: Mapping[str, Any] | None,
    ) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
        """Merge built-in generic EN/JA section markers with optional `rules['section_markers']` (cached)."""
        sm = (rules or {}).get("section_markers") if isinstance(rules, (dict, Mapping)) else None
        if not isinstance(sm, Mapping) or not sm:
            return _PRIMARY_FOCUS_MARKERS_LOW, _DYNAMIC_PROFILE_MARKERS_LOW, (), ()
        ck = (id(sm), len(sm))
        cached = _SECTION_MARKERS_CACHE.get(ck)
        if cached is not None:
            return cached
        focus_list: list[str] = list(_PRIMARY_FOCUS_MARKERS_LOW)
        dyn_list: list[str] = list(_DYNAMIC_PROFILE_MARKERS_LOW)
        fd_list: list[str] = []
        nr_list: list[str] = []
        for key, dst in (
            ("focus_markers", focus_list),
            ("dynamic_markers", dyn_list),
            ("first_draft_patterns", fd_list),
            ("no_romance_patterns", nr_list),
        ):
            vals = sm.get(key)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                for v in vals:
                    vs = str(v).strip()
                    if not vs:
                        continue
                    norm = vs.lower() if key in ("focus_markers", "dynamic_markers") else vs
                    if norm not in dst:
                        dst.append(norm)
        res = (tuple(focus_list), tuple(dyn_list), tuple(fd_list), tuple(nr_list))
        if len(_SECTION_MARKERS_CACHE) > 64:
            _SECTION_MARKERS_CACHE.clear()
        _SECTION_MARKERS_CACHE[ck] = res
        return res

    @staticmethod
    def _trim_leading_lore_boundary(low: str, raw_start: int, marker_idx: int) -> int:
        """Prevent leading global world-primer lines from leaking into the 1,500-char pre-marker window."""
        if marker_idx <= raw_start:
            return raw_start
        seg = low[raw_start:marker_idx]
        cut = -1
        for boundary in ("world primer", "common rules", "output rules"):
            pos = seg.rfind(boundary)
            if pos != -1:
                nl = seg.find("\n", pos)
                if nl != -1 and nl + 1 > cut:
                    cut = nl + 1
        if cut > 0 and (marker_idx - (raw_start + cut)) >= 20:
            return raw_start + cut
        return raw_start

    @staticmethod
    def _extract_character_focus_window(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
        *,
        _sys_low: str | None = None,
    ) -> str:
        """Extract character-specific sections excluding leading global worldbuilding lore.

        For each primary character-identity marker (`WHO YOU ARE`, `あなたの人物情報`,
        `あなたの人物設定`, `HOW YOU TALK`, `BACKGROUND:`, `背景設定:`, plus rule-driven
        `section_markers.focus_markers`), captures up to `1,500` chars before the marker
        (trimmed at any preceding global-lore boundary) and `1,800` chars after so any
        preceding `<Rank> <Name>, callsign <CALLSIGN>.` / `<階級> <名前>、コールサイン「...」`
        header is 100% preserved even across a 1,000+ char persona block.
        """
        if not system_text:
            return ""
        n = len(system_text)
        low = _sys_low if _sys_low is not None else system_text.lower()
        primary_markers, _dyn, _fd, _nr = PersonaBridge._get_section_markers(rules)
        spans: list[tuple[int, int]] = []
        _asc = low.isascii()
        for marker in primary_markers:
            if _asc and not marker.isascii():
                continue
            idx = low.find(marker)
            if idx != -1:
                raw_start = max(0, idx - 1500)
                start = PersonaBridge._trim_leading_lore_boundary(low, raw_start, idx)
                spans.append((start, min(n, idx + 1800)))
        if not spans:
            for marker in ("character:", "personality:", "character", "personality"):
                idx = low.find(marker)
                if idx != -1:
                    raw_start = max(0, idx - 1500)
                    start = PersonaBridge._trim_leading_lore_boundary(low, raw_start, idx)
                    spans.append((start, min(n, idx + 1800)))
                    if marker.endswith(":"):
                        break
        if not spans:
            return system_text if n <= 2400 else ""
        merged = PersonaBridge._merge_spans(spans)
        return "\n".join(system_text[s:e] for s, e in merged)

    @staticmethod
    def _extract_identity_header_window(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
        *,
        _sys_low: str | None = None,
    ) -> str:
        """Character-identity header window (`pre=1500`) around EN/JA dossier & background headings."""
        if not system_text:
            return ""
        n = len(system_text)
        low = _sys_low if _sys_low is not None else system_text.lower()
        primary_markers, _dyn, _fd, _nr = PersonaBridge._get_section_markers(rules)
        spans: list[tuple[int, int]] = []
        _asc = low.isascii()
        for marker in primary_markers:
            if _asc and not marker.isascii():
                continue
            idx = low.find(marker)
            if idx != -1:
                pre = 1500 if marker != "how you talk" else 650
                raw_start = max(0, idx - pre)
                start = PersonaBridge._trim_leading_lore_boundary(low, raw_start, idx)
                if idx > start and ("callsign" in low[start:idx] or "コールサイン" in low[start:idx]):
                    m_cs = _CALLSIGN_HEADER_LINE_RE.search(system_text[start:idx])
                    if m_cs:
                        start = start + m_cs.start()
                spans.append((start, min(n, idx + 450)))
        if spans:
            merged = PersonaBridge._merge_spans(spans)
            return "\n".join(system_text[s:e] for s, e in merged)
        focus = PersonaBridge._extract_character_focus_window(system_text, rules=rules, _sys_low=low)
        return focus if focus else PersonaBridge._extract_profile_window(system_text, rules=rules, _sys_low=low)

    @staticmethod
    def _extract_post_voice_hooks(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
        *,
        _sys_low: str | None = None,
    ) -> str:
        """Extract post-voice dynamic hooks (beyond focus window) excluding past logs & common rules."""
        if not system_text:
            return ""
        low = _sys_low if _sys_low is not None else system_text.lower()
        start = low.find("how you talk")
        if start == -1:
            primary_markers, _dyn, _fd, _nr = PersonaBridge._get_section_markers(rules)
            for mk in primary_markers:
                p = low.find(mk)
                if p != -1:
                    start = p
                    break
        if start == -1:
            return ""
        hook_start = start + 1750
        if hook_start >= len(system_text):
            return ""
        tail = system_text[hook_start:]
        tail_low = low[hook_start:]
        cut_positions: list[int] = []
        _t_asc = tail_low.isascii()
        for log_mk in ("earlier conversations", "以前の会話（", "以前の会話("):
            if _t_asc and not log_mk.isascii():
                continue
            pos = tail_low.find(log_mk)
            if pos != -1:
                cut_positions.append(pos)
        if "rules" in tail_low[-2000:]:
            m_rules = _COMMON_RULES_TAIL_RE.search(tail)
            if m_rules:
                cut_positions.append(m_rules.start())
        if cut_positions:
            tail = tail[: min(cut_positions)]
        if len(tail) > 2200:
            tail = tail[:1100] + "\n" + tail[-1100:]
        if '"' in tail:
            return _QUOTED_DIALOGUE_RE.sub(" ", tail)
        return tail

    @staticmethod
    def _extract_profile_window(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
        *,
        _sys_low: str | None = None,
    ) -> str:
        """Focus on the NPC identity/bio/hook sections of long system prompts without scanning 40K chars."""
        if not system_text:
            return ""
        n = len(system_text)
        if n <= 4000:
            return system_text
        low = _sys_low if _sys_low is not None else system_text.lower()
        focus_markers, dyn_markers, _fd, _nr = PersonaBridge._get_section_markers(rules)
        spans: list[tuple[int, int]] = [(0, min(n, 1800))]
        _asc = low.isascii()
        for marker in (*focus_markers, "character", "personality"):
            if _asc and not marker.isascii():
                continue
            idx = low.find(marker)
            if idx != -1:
                spans.append((max(0, idx - 1500), min(n, idx + 1800)))
        for marker in dyn_markers:
            if _asc and not marker.isascii():
                continue
            idx = low.find(marker)
            if idx != -1:
                spans.append((max(0, idx - 200), min(n, idx + 1400)))
        spans.append((max(0, n - 800), n))
        merged = PersonaBridge._merge_spans(spans)
        return "\n".join(system_text[s:e] for s, e in merged)

    @staticmethod
    def _resolve_character_scopes(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
        *,
        _sys_low: str | None = None,
    ) -> tuple[str, str, bool]:
        """Return `(focus_only, focus_plus_hooks, used_focus_scope)` isolating global lore on long prompts."""
        low = _sys_low if _sys_low is not None else system_text.lower()
        focus = PersonaBridge._extract_character_focus_window(system_text, rules=rules, _sys_low=low)
        if len(system_text) > 2200 and focus:
            hooks = PersonaBridge._extract_post_voice_hooks(system_text, rules=rules, _sys_low=low)
            combined = f"{focus}\n{hooks}" if hooks else focus
            return focus, combined, True
        win = PersonaBridge._extract_profile_window(system_text, rules=rules, _sys_low=low)
        return win, win, False

    @staticmethod
    def _clean_candidate_name(raw_cand: str) -> str:
        """Validate & normalize a raw regex name capture, rejecting stopwords and verb clauses."""
        cand = str(raw_cand or "").strip(" \t\r\n\"'.,:;()[]<>-–—")
        if not cand:
            return ""
        # Cut off punctuation-delimited clauses (e.g., "Elena Vance, a steady Captain")
        cand = re.split(r"[,;()\[\]]", cand, maxsplit=1)[0].strip(" \t\r\n\"'.,:;()[]<>-–—")
        # Strip leading military rank titles (up to twice for compound ranks)
        for _ in range(2):
            stripped = _RANK_PREFIX_RE.sub("", cand).strip(" \t\r\n\"'.,:;()[]<>-–—")
            if stripped == cand:
                break
            cand = stripped
        # Cut off trailing verb / preposition clauses (e.g., "You took", "Aria joined")
        cand = _TRAILING_CLAUSE_SPLIT_RE.split(cand, maxsplit=1)[0].strip(" \t\r\n\"'.,:;()[]<>-–—")
        if len(cand) < 2:
            return ""
        parts = [p.strip(" \t\r\n\"'.,:;()[]<>") for p in cand.split() if p.strip()]
        if not parts:
            return ""
        # Reject if the leading word or ANY constituent word is a non-name stopword
        for part in parts:
            if part.lower() in _NON_NAME_STOPWORDS:
                return ""
        return cand[:32]

    @staticmethod
    def _build_override_alias_table(
        overrides: Mapping[str, Any] | None,
    ) -> tuple[tuple[str, str, bool, bool], ...]:
        """Return cached `(alias_low, canonical_id, is_ascii, exact_only)` sorted longest-first."""
        if not isinstance(overrides, Mapping) or not overrides:
            return ()
        ck = (id(overrides), len(overrides))
        cached = _OVERRIDE_ALIAS_CACHE.get(ck)
        if cached is not None:
            return cached
        rows: list[tuple[str, str, bool, bool]] = []
        seen: set[tuple[str, str]] = set()
        for raw_cid, entry in overrides.items():
            cid = str(raw_cid).strip()
            if not cid:
                continue
            has_aliases = isinstance(entry, (dict, Mapping)) and bool(entry.get("aliases"))
            cands: list[tuple[str, bool]] = [(cid, cid.isascii() and len(cid) <= 2 and has_aliases)]
            if isinstance(entry, (dict, Mapping)):
                aliases = entry.get("aliases")
                if isinstance(aliases, Sequence) and not isinstance(aliases, (str, bytes)):
                    for al in aliases:
                        als = str(al).strip()
                        if als:
                            cands.append((als, False))
            for cand, exact_only in cands:
                clow = cand.lower()
                if len(clow) < 2:
                    continue
                key = (clow, cid.lower())
                if key in seen:
                    continue
                seen.add(key)
                rows.append((clow, cid, cand.isascii(), exact_only))
        rows.sort(key=lambda r: (len(r[0]), 0 if not r[2] else 1), reverse=True)
        res = tuple(rows)
        if len(_OVERRIDE_ALIAS_CACHE) > 64:
            _OVERRIDE_ALIAS_CACHE.clear()
        _OVERRIDE_ALIAS_CACHE[ck] = res
        return res

    @staticmethod
    def _alias_matches_text(alias_low: str, is_ascii: bool, text_low: str) -> bool:
        if not alias_low or alias_low not in text_low:
            return False
        if is_ascii:
            return _compile_alnum_boundary_lower(alias_low).search(text_low) is not None
        return True

    @staticmethod
    def _match_override_in_text(text: str, overrides: Mapping[str, Any] | None) -> str:
        """Return matching canonical `character_overrides` ID if any canonical ID or alias matches `text`."""
        if not text or not isinstance(overrides, Mapping):
            return ""
        text_low = text.strip().lower()
        if not text_low:
            return ""
        for alias_low, cid, is_asc, exact_only in PersonaBridge._build_override_alias_table(overrides):
            if alias_low not in text_low:
                continue
            if exact_only:
                if text_low == alias_low:
                    return cid
                continue
            if not is_asc or _compile_alnum_boundary_lower(alias_low).search(text_low) is not None:
                return cid
        return ""

    @staticmethod
    def _match_override_key_in_name(name: str, overrides: Mapping[str, Any] | None) -> str:
        """Return matching canonical `character_overrides` key if `name` matches key or any alias."""
        if not name or not isinstance(overrides, Mapping):
            return ""
        name_low = name.strip().lower()
        tokens = set(re.split(r"[\s_\-・/\"'「」『』]+", name_low))
        for k in overrides.keys():
            kl = str(k).strip().lower()
            if len(kl) >= 2 and (kl == name_low or kl in tokens):
                return str(k).strip()
        return PersonaBridge._match_override_in_text(name, overrides)

    @staticmethod
    def _resolve_character_identity(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
        *,
        _precomputed_scopes: tuple[str, str, bool] | None = None,
        _sys_low: str | None = None,
    ) -> tuple[str, str]:
        """Return `(display_name, canonical_character_id)` using multilingual patterns & override aliases."""
        if not system_text:
            return "", ""
        focus_only, _combined, used_focus = (
            _precomputed_scopes
            if _precomputed_scopes is not None
            else PersonaBridge._resolve_character_scopes(system_text, rules=rules, _sys_low=_sys_low)
        )
        scan_window = focus_only if used_focus else PersonaBridge._extract_profile_window(system_text, rules=rules, _sys_low=_sys_low)
        ov = rules.get("character_overrides") if isinstance(rules, (dict, Mapping)) else None

        # 1. Check `character_overrides` (canonical IDs + aliases) inside identity header window
        identity_override_hit = ""
        callsign_line_override_hit = ""
        if isinstance(ov, (dict, Mapping)) and ov:
            id_win = PersonaBridge._extract_identity_header_window(system_text, rules=rules, _sys_low=_sys_low)
            identity_override_hit = PersonaBridge._match_override_in_text(id_win, ov)
            m_cs_hdr = _CALLSIGN_HEADER_LINE_RE.search(id_win)
            if m_cs_hdr:
                callsign_line_override_hit = PersonaBridge._match_override_in_text(m_cs_hdr.group(0), ov)

        # 2. Extract name/callsign groups via custom & built-in patterns (inspect ALL capture groups)
        extracted = ""
        extracted_ov_id = ""
        extracted_explicit_header = False
        custom_pats = (rules or {}).get("name_patterns") if isinstance(rules, (dict, Mapping)) else None
        all_pats: list[tuple[re.Pattern[str], bool]] = []
        if isinstance(custom_pats, Sequence) and not isinstance(custom_pats, (str, bytes)):
            for raw_p in custom_pats:
                pc = _compile_icase(str(raw_p))
                if pc is not None:
                    all_pats.append((pc, True))
        for idx_bp, bp in enumerate(_NAME_EXTRACT_PATTERNS):
            # Pattern 0 (`<Rank> <Name>, callsign ...`) and Pattern 2 (`Character:/Name:`) are explicit headers
            all_pats.append((bp, idx_bp in (0, 2)))

        for pat, is_explicit_hdr in all_pats:
            m = pat.search(scan_window)
            if not m or not m.groups():
                continue
            cleaned_groups: list[str] = []
            for raw_g in m.groups():
                if not raw_g:
                    continue
                cand = PersonaBridge._clean_candidate_name(raw_g)
                if cand:
                    cleaned_groups.append(cand)
            if not cleaned_groups:
                continue
            if not extracted:
                extracted = cleaned_groups[0]
                extracted_explicit_header = is_explicit_hdr
            if isinstance(ov, (dict, Mapping)) and ov:
                for cg in cleaned_groups:
                    hit_cid = PersonaBridge._match_override_key_in_name(cg, ov)
                    if hit_cid:
                        extracted = cg
                        extracted_ov_id = hit_cid
                        break
                if extracted_ov_id or extracted_explicit_header or not identity_override_hit:
                    break
            elif extracted:
                break

        if extracted_ov_id:
            return extracted, extracted_ov_id

        # If the speaker's own single callsign header line explicitly mentions an overridden character name
        # (even when the translated callsign inside quotes is unrecognized), resolve the canonical character_id.
        if callsign_line_override_hit:
            return extracted or callsign_line_override_hit, callsign_line_override_hit

        # If an explicit `<Rank> <Name>, callsign ...` header identified a procedural/non-overridden speaker,
        # never let incidental mentions of an overridden commander in global lore or dossier prose hijack them.
        if extracted and extracted_explicit_header:
            return extracted, ""

        if identity_override_hit:
            if extracted and PersonaBridge._match_override_key_in_name(extracted, ov):
                return extracted, identity_override_hit
            return extracted or identity_override_hit, identity_override_hit

        if extracted:
            return extracted, ""

        # 3. Fallback: check explicit character_overrides & aliases across wider character focus window
        if isinstance(ov, (dict, Mapping)) and ov:
            wide_hit = PersonaBridge._match_override_in_text(scan_window, ov)
            if wide_hit:
                return wide_hit, wide_hit
        return "", ""

    @staticmethod
    def extract_character_name(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
        *,
        _precomputed_scopes: tuple[str, str, bool] | None = None,
        _sys_low: str | None = None,
    ) -> str:
        """Extract NPC display/given name from system prompt via custom or generic patterns."""
        disp, _cid = PersonaBridge._resolve_character_identity(
            system_text,
            rules=rules,
            _precomputed_scopes=_precomputed_scopes,
            _sys_low=_sys_low,
        )
        return disp

    @staticmethod
    def _lookup_name_gender(name: str, rules: Mapping[str, Any] | None = None) -> tuple[str | None, str]:
        """Tier-2 name-lexicon lookup (rules-extensible + generic unambiguous names)."""
        if not name:
            return None, ""
        tokens = [name.strip().lower()]
        for part in re.split(r"[\s_\-・/]+", name.strip().lower()):
            if part and part not in tokens:
                tokens.append(part)

        # 1. Check .aimod-provided name_gender_map first (cached flattened dict)
        ngm = (rules or {}).get("name_gender_map") if isinstance(rules, (dict, Mapping)) else None
        if isinstance(ngm, Mapping) and ngm:
            ck = (id(ngm), len(ngm))
            flat_map = _NAME_GENDER_CACHE.get(ck)
            if flat_map is None:
                flat_map = {}
                if any(k in ngm for k in ("female", "male", "neutral")):
                    for g_key in ("female", "male", "neutral"):
                        vals = ngm.get(g_key)
                        if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                            for v in vals:
                                vs = str(v).strip().lower()
                                if vs:
                                    flat_map[vs] = g_key
                else:
                    for k, v in ngm.items():
                        vl = str(v).strip().lower()
                        if vl in ("female", "male", "neutral"):
                            flat_map[str(k).strip().lower()] = vl
                if len(_NAME_GENDER_CACHE) > 64:
                    _NAME_GENDER_CACHE.clear()
                _NAME_GENDER_CACHE[ck] = flat_map
            for tok in tokens:
                g_hit = flat_map.get(tok)
                if g_hit is not None:
                    return g_hit, f"rules_name_map:{tok}"

        # 2. Check character_overrides explicit gender
        ov = (rules or {}).get("character_overrides") if isinstance(rules, (dict, Mapping)) else None
        if isinstance(ov, (dict, Mapping)):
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
    def _lookup_character_override_entry(
        name: str,
        rules: Mapping[str, Any] | None,
        *,
        character_id: str = "",
    ) -> tuple[str, Mapping[str, Any] | None]:
        """Find matching `(canonical_id, entry)` in `rules['character_overrides']` by ID, token, or alias."""
        if not isinstance(rules, (dict, Mapping)):
            return "", None
        ov = rules.get("character_overrides")
        if not isinstance(ov, (dict, Mapping)) or not ov:
            return "", None
        low_ov = {str(k).strip().lower(): (str(k).strip(), v) for k, v in ov.items() if isinstance(v, Mapping)}
        if character_id:
            cid_low = character_id.strip().lower()
            if cid_low in low_ov:
                return low_ov[cid_low]
        if not name:
            return "", None
        tokens = [name.strip().lower()]
        for part in re.split(r"[\s_\-・/\"'「」『』]+", name.strip().lower()):
            if part and part not in tokens:
                tokens.append(part)
        for tok in tokens:
            if tok in low_ov:
                return low_ov[tok]
        matched_cid = PersonaBridge._match_override_in_text(name, ov)
        if matched_cid and matched_cid.lower() in low_ov:
            return low_ov[matched_cid.lower()]
        return "", None

    @staticmethod
    def resolve_gender(
        system_text: str,
        *,
        character_name: str = "",
        character_id: str = "",
        rules: Mapping[str, Any] | None = None,
        _precomputed_scopes: tuple[str, str, bool] | None = None,
    ) -> GenderResolution:
        """3-tier gender resolver: (1) overrides/explicit tags/pronouns -> (2) name lexicon -> (3) neutral."""
        scopes = (
            _precomputed_scopes
            if _precomputed_scopes is not None
            else PersonaBridge._resolve_character_scopes(system_text, rules=rules)
        )
        _focus_only, scan_window, _used_focus = scopes
        cname = character_name
        cid = character_id
        if not cname and not cid:
            cname, cid = PersonaBridge._resolve_character_identity(
                system_text, rules=rules, _precomputed_scopes=scopes
            )

        # Tier 1-override: Explicit character_overrides gender beats noisy secondary pronouns in long logs
        ov_key, ov_entry = PersonaBridge._lookup_character_override_entry(cname, rules, character_id=cid)
        if ov_entry is not None:
            g_ov = str(ov_entry.get("gender", "")).strip().lower()
            if g_ov in ("female", "male", "neutral"):
                return GenderResolution(
                    gender=g_ov,
                    tier=1 if g_ov != "neutral" else 3,
                    confidence=0.99 if g_ov != "neutral" else 0.70,
                    evidence=f"character_override:{ov_key.lower()}",
                )

        # Tier 1a: Explicit gender declarations inside character scope (fast substring pre-check)
        scan_low = scan_window.lower()
        has_f_exp = (
            any(tok in scan_low for tok in ("female", "woman", "girl", "gender:", "sex:", "voice:", "body:", "性別", "女性"))
            and bool(_EXPLICIT_FEMALE_RE.search(scan_window))
        )
        has_m_exp = (
            any(tok in scan_low for tok in ("male", "man ", "boy", "gender:", "sex:", "voice:", "body:", "性別", "男性"))
            and bool(_EXPLICIT_MALE_RE.search(scan_window))
        )
        if has_f_exp and not has_m_exp:
            return GenderResolution(gender="female", tier=1, confidence=0.98, evidence="explicit_gender_tag:female")
        if has_m_exp and not has_f_exp:
            return GenderResolution(gender="male", tier=1, confidence=0.98, evidence="explicit_gender_tag:male")

        # Tier 1b: Explicit Japanese first-person cues in system prompt
        if "一人称" in scan_window:
            if _JA_FP_FEMALE_RE.search(scan_window):
                return GenderResolution(gender="female", tier=1, confidence=0.92, evidence="explicit_ja_first_person:female")
            if _JA_FP_MALE_RE.search(scan_window):
                return GenderResolution(gender="male", tier=1, confidence=0.92, evidence="explicit_ja_first_person:male")

        # Tier 1c: Single-pass pronoun balance inside NPC character scope (strip quoted dialogue first)
        if " she " in scan_low or " her " in scan_low or " he " in scan_low or " his " in scan_low or " him " in scan_low or "\nshe " in scan_low or "\nhe " in scan_low:
            bio_clean = _QUOTED_DIALOGUE_RE.sub(" ", scan_window) if '"' in scan_window else scan_window
            f_score = 0
            m_score = 0
            for m in _BOTH_PRONOUN_RE.finditer(bio_clean):
                w = m.group(1).lower()
                if w == "she":
                    f_score += 2
                elif w in ("her", "hers", "herself"):
                    f_score += 1
                elif w == "he":
                    m_score += 2
                else:
                    m_score += 1
            if f_score >= 2 and f_score > m_score * 1.5:
                return GenderResolution(gender="female", tier=1, confidence=0.90, evidence=f"pronoun_ratio:f={f_score},m={m_score}")
            if m_score >= 2 and m_score > f_score * 1.5:
                return GenderResolution(gender="male", tier=1, confidence=0.90, evidence=f"pronoun_ratio:m={m_score},f={f_score}")

        # Tier 2: Given-name lexicon (rules-extensible + built-in unambiguous names)
        name_g, name_ev = PersonaBridge._lookup_name_gender(cname, rules=rules)
        if name_g is not None:
            tier_num = 3 if name_g == "neutral" else 2
            return GenderResolution(gender=name_g, tier=tier_num, confidence=0.80 if tier_num == 2 else 0.65, evidence=name_ev)

        # Tier 3: Safe gender-neutral fallback
        return GenderResolution(gender="neutral", tier=3, confidence=0.50, evidence="ambiguous_neutral_fallback")

    @staticmethod
    def _match_role(window: str, rules: Mapping[str, Any] | None, *, _already_focused: bool = False) -> str:
        scan = window
        if (not _already_focused) and len(window) > 2600:
            focus = PersonaBridge._extract_character_focus_window(window, rules=rules)
            if focus:
                scan = focus
        scan_candidates: list[str] = []
        low = scan.lower()
        idx_wya = -1
        for mk in ("who you are", "あなたの人物情報", "あなたの人物設定"):
            p = low.find(mk)
            if p != -1 and (idx_wya == -1 or p < idx_wya):
                idx_wya = p
        if idx_wya > 0:
            lead = scan[:idx_wya]
            # Prefer starting at the callsign identity header line when present in the pre-dossier lead
            m_cs = _CALLSIGN_HEADER_LINE_RE.search(lead) if ("callsign" in low[:idx_wya] or "コールサイン" in lead) else None
            if m_cs:
                hdr_line = m_cs.group(0).strip()
                if hdr_line:
                    scan_candidates.append(hdr_line)
                tight_start = m_cs.start()
            else:
                # Trim any global world-primer boundary so generic nouns (engineer/mechanic) never leak
                tight_start = PersonaBridge._trim_leading_lore_boundary(low, 0, idx_wya)
                if tight_start == 0:
                    last_para = lead.rfind("\n\n")
                    tight_start = (last_para + 2) if last_para != -1 else max(0, idx_wya - 240)
            tight = scan[tight_start:]
            if tight.strip():
                scan_candidates.append(tight)
        if not scan_candidates:
            scan_candidates.append(scan)

        custom_roles = (rules or {}).get("role_lexicon") if isinstance(rules, (dict, Mapping)) else None
        for sub in scan_candidates:
            if isinstance(custom_roles, Sequence) and not isinstance(custom_roles, (str, bytes)):
                for item in custom_roles:
                    if isinstance(item, (dict, Mapping)) and item.get("pattern") and item.get("label"):
                        pat_c = _compile_icase(str(item["pattern"]))
                        if pat_c is not None and pat_c.search(sub):
                            return str(item["label"])
            for pat_c, label in _GENERIC_ROLE_LEXICON_COMPILED:
                if pat_c.search(sub):
                    return label
        return ""

    @staticmethod
    def _is_explicit_trainee_role(role_label: str, ov_entry: Mapping[str, Any] | None = None) -> bool:
        """Return True strictly for explicit trainees/cadets (never for officers/commanders/instructors)."""
        if isinstance(ov_entry, (dict, Mapping)) and "is_trainee" in ov_entry:
            return bool(ov_entry["is_trainee"])
        rl = str(role_label or "").strip().lower()
        if not rl:
            return False
        if any(tok in rl for tok in _NON_TRAINEE_OFFICER_TOKENS):
            return False
        return any(tok in rl for tok in _TRAINEE_ROLE_TOKENS)

    @staticmethod
    def _strip_mood_tag_boilerplate(text: str) -> str:
        """Remove mood-tag instruction clauses (e.g. `[shy]`, `[serious]`) so they never bias personality/intimacy."""
        if not text:
            return ""
        out = _MOOD_TAG_BRACKET_STRIP_RE.sub(" ", text) if "[" in text else text
        low = out.lower()
        if (
            "start your reply with" in low
            or "each beat on its own line" in low
            or "picks the face" in low
            or "表情タグ" in out
        ):
            out = _MOOD_TAG_CLAUSE_STRIP_RE.sub(" ", out)
        return out

    @staticmethod
    def _keyword_matches(kw: str, text_low: str, *, _text_asc: bool = False) -> bool:
        if _text_asc and isinstance(kw, str) and not kw.isascii():
            return False
        k = kw if (isinstance(kw, str) and kw.islower() and kw == kw.strip()) else str(kw or "").strip().lower()
        if not k or k not in text_low:
            return False
        # Use cached word-boundary matching for pure ASCII tokens so "early" never hits "earlier"
        if k.isascii() and k[0].isalnum() and k[-1].isalnum():
            return _compile_word_boundary_lower(k).search(text_low) is not None
        return True

    @staticmethod
    def _match_personality(window: str, rules: Mapping[str, Any] | None) -> tuple[str, str]:
        clean = PersonaBridge._strip_mood_tag_boilerplate(window)
        focus_markers, _dyn, _fd, _nr = PersonaBridge._get_section_markers(rules)
        focus_parts: list[str] = []
        clean_low = clean.lower()
        for marker in (*focus_markers, "character", "personality"):
            idx = clean_low.find(marker)
            if idx != -1:
                focus_parts.append(clean[idx : idx + 1800])

        search_candidates = ["\n".join(focus_parts).lower(), clean.lower()] if focus_parts else [clean.lower()]
        custom_p = (rules or {}).get("personality_lexicon") if isinstance(rules, (dict, Mapping)) else None

        for win_low in search_candidates:
            if isinstance(custom_p, Mapping):
                best_k, best_lbl, best_hits = "", "", 0
                for key, spec in custom_p.items():
                    if not isinstance(spec, (dict, Mapping)):
                        continue
                    kws = spec.get("keywords") or ()
                    w_asc = win_low.isascii()
                    hits = sum(1 for kw in kws if PersonaBridge._keyword_matches(kw, win_low, _text_asc=w_asc))
                    if hits > best_hits:
                        best_hits = hits
                        best_k = str(key)
                        best_lbl = str(spec.get("label", key))
                if best_hits > 0:
                    return best_k, best_lbl

            best_k, best_lbl, best_hits = "default", "自然体で誠実", 0
            for key, (lbl, kws) in _GENERIC_PERSONALITY_KEYWORDS.items():
                w_asc = win_low.isascii()
                hits = sum(1 for kw in kws if PersonaBridge._keyword_matches(kw, win_low, _text_asc=w_asc))
                if hits > best_hits:
                    best_hits = hits
                    best_k = key
                    best_lbl = lbl
            if best_hits > 0:
                return best_k, best_lbl

        return "default", "自然体で誠実"

    @staticmethod
    def _match_situations(
        window: str,
        recent_user: str,
        rules: Mapping[str, Any] | None,
        *,
        location_scope: str | None = None,
    ) -> tuple[str, ...]:
        """Match current situation tags, giving system-prompt room hooks strict priority over user nouns."""
        sys_hay = (location_scope if location_scope is not None else window).lower()
        user_hay = str(recent_user or "").lower()
        custom_sit = (rules or {}).get("situation_lexicon") if isinstance(rules, (dict, Mapping)) else None

        # Pass 1 & 2: Match explicit locations and non-location states without redundant allocations
        sys_locations: list[str] = []
        sys_non_locations: list[str] = []
        user_loc_cands: list[str] = []
        user_non_loc_cands: list[str] = []

        sys_asc = sys_hay.isascii()
        user_asc = user_hay.isascii()

        def _hit(kws: Sequence[Any], hay: str, hay_asc: bool = False) -> bool:
            for raw_kw in kws:
                kw = raw_kw if isinstance(raw_kw, str) else str(raw_kw)
                if hay_asc and not kw.isascii():
                    continue
                if not kw.islower():
                    kw = kw.lower()
                if kw and kw in hay:
                    if kw.isascii() and len(kw) <= 6 and kw[0].isalnum() and kw[-1].isalnum():
                        if _compile_word_boundary_lower(kw).search(hay) is not None:
                            return True
                    else:
                        return True
            return False

        def _eval_group(k_low: str, lbl: str, kws: Sequence[Any], is_loc: bool) -> None:
            if _hit(kws, sys_hay, sys_asc):
                dst = sys_locations if is_loc else sys_non_locations
                if lbl not in dst:
                    dst.append(lbl)
            elif user_hay and _hit(kws, user_hay, user_asc):
                dst = user_loc_cands if is_loc else user_non_loc_cands
                if lbl not in dst:
                    dst.append(lbl)

        if isinstance(custom_sit, Mapping):
            for k, spec in custom_sit.items():
                if not isinstance(spec, (dict, Mapping)):
                    continue
                kws = spec.get("keywords") or ()
                lbl = str(spec.get("label", k))
                k_low = str(k).strip().lower()
                is_loc = (
                    k_low in _GENERIC_LOCATION_SITUATION_KEYS
                    or spec.get("category") == "location"
                    or spec.get("is_location") is True
                )
                _eval_group(k_low, lbl, kws, is_loc)
        for k, (lbl, kws) in _GENERIC_SITUATION_KEYWORDS.items():
            _eval_group(k, lbl, kws, k in _GENERIC_LOCATION_SITUATION_KEYS)

        # System room hooks take strict priority over user-query location nouns
        ordered = sys_locations[:1] + sys_non_locations
        if not sys_locations:
            for lbl in user_loc_cands:
                if lbl not in ordered:
                    ordered.append(lbl)
        for lbl in user_non_loc_cands:
            if lbl not in ordered:
                ordered.append(lbl)
        return tuple(ordered[:3])

    @staticmethod
    def _resolve_conditional_forbidden_terms(
        system_text: str,
        rules: Mapping[str, Any] | None,
        *,
        _sys_low: str | None = None,
    ) -> tuple[str, ...]:
        """Collect data-driven forbidden terms whose unlock hooks are absent from `system_text`."""
        if not isinstance(rules, (dict, Mapping)):
            return ()
        cond_list = rules.get("conditional_forbidden_terms")
        if not isinstance(cond_list, Sequence) or isinstance(cond_list, (str, bytes)):
            return ()
        low = _sys_low if _sys_low is not None else str(system_text or "").lower()
        out: list[str] = []
        for entry in cond_list:
            if not isinstance(entry, (dict, Mapping)):
                continue
            terms = entry.get("terms") or ()
            allow_any = entry.get("allow_if_system_contains_any") or ()
            unlocked = any(
                str(marker).strip().lower() in low
                for marker in allow_any
                if str(marker).strip()
            )
            if not unlocked:
                for t in terms:
                    ts = str(t).strip()
                    if ts and ts not in out:
                        out.append(ts)
        return tuple(out)

    @staticmethod
    def _extract_censor_retry_directive(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
        *,
        _sys_low: str | None = None,
    ) -> tuple[str, str]:
        """Extract `(rejected_draft, reason)` from EN/JA client first-draft censor prompts."""
        if not system_text:
            return "", ""
        low = _sys_low if _sys_low is not None else system_text.lower()
        _fm, _dm, custom_fd, _nr = PersonaBridge._get_section_markers(rules)
        idx_en = low.rfind("first draft")
        if idx_en != -1:
            m = _FIRST_DRAFT_CENSOR_RE.search(system_text[max(0, idx_en - 40) :])
            if m:
                draft = m.group(1).strip()
                tail = re.sub(r"\s*Write\s+a\s+different\s+reply.*$", "", m.group(2).strip(), flags=re.IGNORECASE).strip()
                return draft, tail
        idx_ja = -1 if system_text.isascii() else system_text.rfind("最初の下書き")
        if idx_ja != -1:
            m_ja = _FIRST_DRAFT_CENSOR_JA_RE.search(system_text[max(0, idx_ja - 32) :])
            if m_ja:
                return m_ja.group(1).strip(), m_ja.group(2).strip()
        for raw_pat in custom_fd:
            pc = _compile_icase(raw_pat)
            if pc is not None:
                mc = pc.search(system_text)
                if mc and mc.groups():
                    return mc.group(1).strip(), (mc.group(2).strip() if len(mc.groups()) >= 2 and mc.group(2) else "")
        return "", ""

    @staticmethod
    def _detect_intimacy_stage(
        window: str,
        recent_user: str,
        rules: Mapping[str, Any] | None,
    ) -> tuple[int, str]:
        clean_win = PersonaBridge._strip_mood_tag_boilerplate(window)
        cw_low = clean_win.lower()
        _fm, _dm, _fd, custom_nr = PersonaBridge._get_section_markers(rules)
        strict_no_romance = False
        if "戦友" in clean_win or "恋愛" in clean_win or "comrades" in cw_low:
            strict_no_romance = bool(_NO_ROMANCE_DIRECTIVE_RE.search(clean_win))
            if not strict_no_romance and custom_nr:
                for pat_s in custom_nr:
                    pc = _compile_icase(pat_s)
                    if pc is not None and pc.search(clean_win):
                        strict_no_romance = True
                        break
        if strict_no_romance:
            cw_low = _NO_ROMANCE_DIRECTIVE_RE.sub(" ", cw_low)
        if (
            "romance" in cw_low
            or "romantic" in cw_low
            or "dating" in cw_low
            or "lover" in cw_low
            or "affection" in cw_low
            or "flirt" in cw_low
        ):
            cw_low = _INTIMACY_NEGATION_RE.sub(" ", cw_low)
        hay = f"{cw_low}\n{recent_user.lower()}" if recent_user else cw_low
        custom_int = (rules or {}).get("intimacy_signals") if isinstance(rules, (dict, Mapping)) else None

        hay_asc = hay.isascii()
        stage = 0
        for level in (3, 2, 1):
            hit = False
            for sig in _GENERIC_INTIMACY_SIGNALS[level]:
                if hay_asc and not sig.isascii():
                    continue
                if sig in hay:
                    if not sig.isascii() or len(sig) > 6 or PersonaBridge._keyword_matches(sig, hay):
                        hit = True
                        break
            if not hit and isinstance(custom_int, Mapping):
                kws = custom_int.get(str(level))
                if isinstance(kws, Sequence) and not isinstance(kws, (str, bytes)):
                    for raw_w in kws:
                        w_low = str(raw_w).lower()
                        if w_low and w_low in hay:
                            if not w_low.isascii() or len(w_low) > 6 or PersonaBridge._keyword_matches(w_low, hay):
                                hit = True
                                break
            if hit:
                stage = level
                break
        if strict_no_romance and stage > 1:
            stage = 1

        labels = {
            0: "同僚・顔見知り",
            1: "信頼し合う相棒・仲間",
            2: "好意・恋愛アプローチ段階",
            3: "親密な恋人・深い絆",
        }
        return stage, labels[stage]

    @staticmethod
    def _detect_mood_tag_mode(system_text: str, rules: Mapping[str, Any] | None) -> tuple[bool, tuple[str, ...]]:
        rule_mode = str((rules or {}).get("mood_tag_mode", "auto")).strip().lower() if isinstance(rules, (dict, Mapping)) else "auto"
        raw_tags = (rules or {}).get("mood_tags") if isinstance(rules, (dict, Mapping)) else None
        allowed = (
            tuple(str(t).strip().lower() for t in raw_tags if str(t).strip())
            if isinstance(raw_tags, Sequence) and not isinstance(raw_tags, (str, bytes))
            else _DEFAULT_MOOD_TAGS
        )
        if rule_mode == "always":
            return True, allowed
        if rule_mode == "off":
            return False, ()
        txt = system_text or ""
        if not txt:
            return False, ()
        if "[" not in txt and "表情タグ" not in txt:
            low = txt.lower()
            if "picks the face" not in low and "mood tag" not in low and "expression tag" not in low:
                return False, ()
        if _MOOD_TAG_HINT_RE.search(txt):
            # Also collect any bracketed mood words explicitly mentioned in prompt
            found = [t for t in _MOOD_BRACKET_RE.findall(txt.lower()) if t in set(allowed)]
            return True, tuple(dict.fromkeys(found)) if len(found) >= 3 else allowed
        return False, ()

    @staticmethod
    def _extract_query_memory_tokens(recent_user_text: str) -> list[tuple[str, bool]]:
        """Extract proper-noun / salient query tokens `(token_lower, is_ascii)` for `<0.5ms` lookup."""
        if not recent_user_text:
            return []
        seen: set[str] = set()
        tokens: list[tuple[str, bool]] = []

        for m in _QUERY_ASCII_TOKEN_RE.finditer(recent_user_text):
            raw = m.group(0).strip("-")
            low = raw.lower()
            if len(low) >= 3 and low not in _QUERY_ASCII_STOPWORDS and low not in seen:
                seen.add(low)
                tokens.append((low, True))

        for m in _QUERY_KATAKANA_TOKEN_RE.finditer(recent_user_text):
            tok = m.group(0)
            if tok not in _QUERY_KATAKANA_STOPWORDS and tok not in seen:
                seen.add(tok)
                tokens.append((tok, False))

        for m in _QUERY_KANJI_TOKEN_RE.finditer(recent_user_text):
            tok = m.group(0)
            if tok not in _QUERY_KANJI_STOPWORDS and tok not in seen:
                seen.add(tok)
                tokens.append((tok, False))

        return tokens[:12]

    @staticmethod
    def _is_memory_noise_line(line: str, line_low: str) -> bool:
        if len(line) < 4:
            return True
        if any(noise in line_low for noise in _MEMORY_NOISE_PATTERNS):
            return True
        if _MEMORY_SECTION_HEADER_RE.match(line):
            # Pure section heading (e.g. "LAST TIME (...):" or "EARLIER CONVERSATIONS (...):")
            if line.endswith(":") or ":" not in line:
                return True
            # Heading followed only by parenthetical instruction
            after_colon = line.split(":", 1)[1].strip()
            if not after_colon or len(after_colon) < 8:
                return True
        return False

    @staticmethod
    def _clip_memory_line(line: str, matched_tokens: Sequence[str], max_len: int = 96) -> str:
        clean = re.sub(r"\s+", " ", line).strip(" \t\r\n-*•—–")
        if len(clean) <= max_len:
            return clean
        if matched_tokens:
            low = clean.lower()
            first_pos = -1
            for tok in matched_tokens:
                p = low.find(tok)
                if p != -1 and (first_pos == -1 or p < first_pos):
                    first_pos = p
            if first_pos != -1 and first_pos > max_len - 20:
                start = max(0, first_pos - 28)
                end = min(len(clean), start + max_len)
                prefix = "…" if start > 0 else ""
                suffix = "…" if end < len(clean) else ""
                return f"{prefix}{clean[start:end].strip()}{suffix}"
        return clean[:max_len].rstrip() + "…"

    @staticmethod
    def _extract_memory_hint(
        system_text: str,
        recent_user_text: str = "",
        rules: Mapping[str, Any] | None = None,
        *,
        _sys_low: str | None = None,
    ) -> str:
        """Query-aware `<0.5ms` reverse lookup + recent episode extractor (max 3 lines, <=220 chars)."""
        if not system_text:
            return ""
        sys_low = _sys_low if _sys_low is not None else system_text.lower()
        focus_markers, dyn_markers, _fd, _nr = PersonaBridge._get_section_markers(rules)
        _sys_asc = sys_low.isascii()
        start = -1
        for mk in focus_markers:
            if _sys_asc and not mk.isascii():
                continue
            p = sys_low.find(mk)
            if p != -1 and (start == -1 or p < start):
                start = p
        cut_start = max(0, start - 200) if start != -1 else 0
        region = system_text[cut_start:]
        region_low = sys_low[cut_start:]
        if "rules" in region_low[-2500:]:
            m_rules = _COMMON_RULES_TAIL_RE.search(region)
            if m_rules:
                region = region[: m_rules.start()]
                region_low = region_low[: m_rules.start()]

        query_tokens = PersonaBridge._extract_query_memory_tokens(recent_user_text)
        # Fast pre-filter: only keep query tokens that actually occur somewhere in `region_low`
        present_ascii: list[tuple[str, re.Pattern[str]]] = [
            (tok, _compile_alnum_boundary_lower(tok))
            for tok, is_asc in query_tokens
            if is_asc and tok in region_low
        ]
        present_non_ascii = [tok for tok, is_asc in query_tokens if (not is_asc) and (tok in region_low)]

        query_hits: list[tuple[int, int, int, str, list[str]]] = []
        recent_events: list[tuple[int, int, str]] = []

        mem_section_starts: list[int] = []
        mem_markers = tuple(
            dict.fromkeys(
                (
                    "last time",
                    "said before",
                    "earlier conversations",
                    "scene direction",
                    "current scene",
                    "前回（",
                    "前回(",
                    "直前の発言に近い過去の発言",
                    "以前の会話（",
                    "以前の会話(",
                    "シーン指示",
                    *dyn_markers,
                )
            )
        )
        for marker in mem_markers:
            if marker == "romance" or (_sys_asc and not marker.isascii()):
                continue
            p = region_low.find(marker)
            while p != -1:
                mem_section_starts.append(p)
                p = region_low.find(marker, p + len(marker))
        mem_section_starts.sort()

        def _extract_line_at(pos: int) -> tuple[int, str]:
            ls = region.rfind("\n", 0, pos) + 1
            le = region.find("\n", pos)
            if le == -1:
                le = len(region)
            return ls, region[ls:le].strip()

        def _is_in_mem_section(line_start: int) -> bool:
            for ms in mem_section_starts:
                if ms <= line_start <= ms + 2400:
                    return True
            return False

        # 1. Fast O(hits) query proper-noun reverse lookup via substring find
        hit_lines: dict[int, tuple[str, list[str]]] = {}
        for tok, pat in present_ascii:
            pos = region_low.find(tok)
            while pos != -1:
                ls, ln = _extract_line_at(pos)
                if ln and ls not in hit_lines:
                    ln_low = ln.lower()
                    if not PersonaBridge._is_memory_noise_line(ln, ln_low):
                        matched: list[str] = []
                        for t2, p2 in present_ascii:
                            if t2 in ln_low and p2.search(ln_low):
                                matched.append(t2)
                        for t2 in present_non_ascii:
                            if t2 in ln_low:
                                matched.append(t2)
                        if matched:
                            hit_lines[ls] = (ln, matched)
                pos = region_low.find(tok, pos + len(tok))
                if len(hit_lines) >= 24:
                    break

        for tok in present_non_ascii:
            pos = region_low.find(tok)
            while pos != -1:
                ls, ln = _extract_line_at(pos)
                if ln and ls not in hit_lines:
                    ln_low = ln.lower()
                    if not PersonaBridge._is_memory_noise_line(ln, ln_low):
                        matched = [t2 for t2 in present_non_ascii if t2 in ln_low]
                        for t2, p2 in present_ascii:
                            if t2 in ln_low and p2.search(ln_low):
                                matched.append(t2)
                        if matched:
                            hit_lines[ls] = (ln, matched)
                pos = region_low.find(tok, pos + len(tok))
                if len(hit_lines) >= 24:
                    break

        for ls, (ln, matched) in hit_lines.items():
            query_hits.append((len(matched), 1 if _is_in_mem_section(ls) else 0, ls, ln, matched))

        selected: list[str] = []
        seen_norms: set[str] = set()

        # Priority 1: Query-matched lines (most matched tokens first, memory sections first, newer lines first)
        query_hits.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        for _cnt, _in_mem, _ls, ln, matched in query_hits:
            clipped = PersonaBridge._clip_memory_line(ln, matched, max_len=96)
            norm = clipped.lower()
            if norm not in seen_norms:
                seen_norms.add(norm)
                selected.append(clipped)
            if len(selected) >= 3:
                break

        # Priority 2: Fill remaining slots from memory sections & recent sortie/loss hooks
        needed = 0 if len(query_hits) >= 2 and len(selected) >= 2 else (3 - len(selected))
        if needed > 0:
            seen_ev_starts: set[int] = set(hit_lines.keys())
            for ms in reversed(mem_section_starts):
                seg = region[ms : ms + 900]
                offset = ms
                for raw_ln in seg.splitlines():
                    ln = raw_ln.strip()
                    ls = offset
                    offset += len(raw_ln) + 1
                    if not ln or ls in seen_ev_starts:
                        continue
                    ln_low = ln.lower()
                    if PersonaBridge._is_memory_noise_line(ln, ln_low):
                        continue
                    seen_ev_starts.add(ls)
                    recent_events.append((2, ls, ln))
                    if len(recent_events) >= max(4, needed * 2):
                        break
                if len(recent_events) >= max(4, needed * 2):
                    break

            if len(recent_events) < needed:
                # Scan last 8,000 chars for sortie/loss/memorial hooks
                tail_offset = max(0, len(region) - 8000)
                tail_seg = region[tail_offset:]
                for m in _MEMORY_EVENT_HINT_RE.finditer(tail_seg):
                    abs_pos = tail_offset + m.start()
                    ls, ln = _extract_line_at(abs_pos)
                    if not ln or ls in seen_ev_starts:
                        continue
                    ln_low = ln.lower()
                    if PersonaBridge._is_memory_noise_line(ln, ln_low):
                        continue
                    seen_ev_starts.add(ls)
                    recent_events.append((1, ls, ln))
                    if len(recent_events) >= 12:
                        break

            recent_events.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _prio, _ls, ln in recent_events:
                clipped = PersonaBridge._clip_memory_line(ln, (), max_len=88)
                norm = clipped.lower()
                if norm not in seen_norms:
                    seen_norms.add(norm)
                    selected.append(clipped)
                if len(selected) >= 3:
                    break

        if not selected:
            return ""

        out_parts: list[str] = []
        total_len = 0
        for part in selected[:3]:
            sep_len = 3 if out_parts else 0
            rem = 220 - total_len - sep_len
            if rem < 16:
                break
            if len(part) > rem:
                part = part[: max(12, rem - 1)].rstrip() + "…"
            out_parts.append(part)
            total_len += sep_len + len(part)
        return " / ".join(out_parts)[:220]

    @staticmethod
    def _resolve_voice_card_details(
        *,
        gender: str,
        personality_key: str,
        character_name: str,
        character_id: str = "",
        intimacy_stage: int,
        romance_policy: str,
        rules: Mapping[str, Any] | None,
    ) -> tuple[str, str, str, str, str, str]:
        """Resolve `(fp, sp, tone_desc, romance_dir, override_role_label, override_speech_register)`."""
        card: dict[str, Any] = {}
        # 1. Default built-in card
        g_def = _DEFAULT_VOICE_PROFILES.get(gender, _DEFAULT_VOICE_PROFILES["neutral"])
        card.update(g_def.get(personality_key, g_def["default"]))

        # 2. Override from rules["voice_profiles"][gender]
        if isinstance(rules, (dict, Mapping)):
            vp = rules.get("voice_profiles")
            if isinstance(vp, Mapping):
                g_vp = vp.get(gender)
                if isinstance(g_vp, Mapping):
                    if isinstance(g_vp.get("default"), Mapping):
                        card.update(g_vp["default"])
                    if isinstance(g_vp.get(personality_key), Mapping):
                        card.update(g_vp[personality_key])

            # 3. Override from rules["character_overrides"][character_id / character_name]
            _ov_key, ov_entry = PersonaBridge._lookup_character_override_entry(
                character_name, rules, character_id=character_id
            )
            if ov_entry is not None:
                card.update(ov_entry)

        fp = str(card.get("first_person", "私"))
        sp = str(card.get("second_person", "あなた"))
        tone_desc = str(card.get("tone_desc", "自然な日本語の話し言葉"))
        override_role_label = str(card.get("role_label", "") or "").strip()
        override_speech_reg = str(card.get("speech_register", "") or "").strip().lower()
        if override_speech_reg not in ("casual", "polite"):
            override_speech_reg = ""
        # Note: Do not inject literal full-sentence examples into the compact 1.7B prompt,
        # as compact INT4 models tend to echo example lines verbatim instead of answering the user.

        # Romance directive by intimacy_stage & romance_policy
        romance_dir = ""
        custom_rom = (rules or {}).get("romance_directives") if isinstance(rules, (dict, Mapping)) else None
        if isinstance(custom_rom, Mapping):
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

        return fp, sp, tone_desc, romance_dir, override_role_label, override_speech_reg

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
        """Backward-compatible wrapper returning `(first_person, second_person, tone_directive, romance_directive)`."""
        fp, sp, tone_desc, romance_dir, _role_lbl, _speech_reg = PersonaBridge._resolve_voice_card_details(
            gender=gender,
            personality_key=personality_key,
            character_name=character_name,
            intimacy_stage=intimacy_stage,
            romance_policy=romance_policy,
            rules=rules,
        )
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

    @staticmethod
    def _extract_player_handle(system_text: str, rules: Mapping[str, Any] | None = None) -> str:
        """Extract player's callsign/handle using declarative `context_extractors` + generic patterns."""
        if not system_text:
            return ""
        ce = (rules or {}).get("context_extractors") if isinstance(rules, (dict, Mapping)) else None
        patterns: list[re.Pattern[str]] = []
        if isinstance(ce, Mapping):
            raw_pats = ce.get("player_handle_patterns")
            if isinstance(raw_pats, Sequence) and not isinstance(raw_pats, (str, bytes)):
                for p in raw_pats:
                    pc = _compile_icase(str(p))
                    if pc is not None:
                        patterns.append(pc)
        patterns.extend(_GENERIC_PLAYER_HANDLE_PATTERNS)
        for pat in patterns:
            m = pat.search(system_text)
            if not m or not m.groups():
                continue
            cand = str(m.group(1) or "").strip(" \t\r\n\"'.,:;()[]「」『』")
            if 1 <= len(cand) <= 20 and cand.lower() not in _NON_NAME_STOPWORDS:
                return cand
        return ""

    @staticmethod
    def _extract_world_state(system_text: str, rules: Mapping[str, Any] | None = None) -> str:
        """Extract time of day, progression locks, special states, and secondary-unit updates into concise JA."""
        if not system_text:
            return ""
        items: list[str] = []
        seen: set[str] = set()
        ce = (rules or {}).get("context_extractors") if isinstance(rules, (dict, Mapping)) else None

        def _add(lbl: str) -> None:
            s = lbl.strip()
            if s and s not in seen:
                seen.add(s)
                items.append(s)

        if isinstance(ce, Mapping):
            ws_rules = ce.get("world_state_rules")
            if isinstance(ws_rules, Sequence) and not isinstance(ws_rules, (str, bytes)):
                for rule in ws_rules:
                    if not isinstance(rule, Mapping):
                        continue
                    pat_s = str(rule.get("pattern") or "").strip()
                    lbl_t = str(rule.get("label_ja") or "").strip()
                    if not pat_s or not lbl_t:
                        continue
                    pc = _compile_icase(pat_s)
                    if pc is None:
                        continue
                    m = pc.search(system_text)
                    if m:
                        try:
                            formatted = lbl_t.format(*[g or "" for g in m.groups()]) if ("{" in lbl_t and m.groups()) else lbl_t
                        except Exception:
                            formatted = lbl_t
                        _add(formatted)
                        if len(items) >= 5:
                            break

        if not any("時間帯=" in x for x in items):
            for pat_c, lbl in _GENERIC_TIME_OF_DAY_RULES:
                if pat_c.search(system_text):
                    _add(lbl)
                    break

        return " / ".join(items[:5])[:260]

    @staticmethod
    def resolve_story_lock_specs(rules: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], ...]:
        """Collect declarative `story_locks` definitions from top-level or `context_extractors` (100% IP-neutral)."""
        if not isinstance(rules, (dict, Mapping)):
            return ()
        specs: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        sources: list[Any] = [rules.get("story_locks")]
        ce = rules.get("context_extractors")
        if isinstance(ce, Mapping):
            sources.append(ce.get("story_locks"))
        for raw_list in sources:
            if not isinstance(raw_list, Sequence) or isinstance(raw_list, (str, bytes)):
                continue
            for item in raw_list:
                if not isinstance(item, Mapping):
                    continue
                lid = str(item.get("lock_id") or "").strip()
                if not lid or lid in seen_ids:
                    continue
                seen_ids.add(lid)
                specs.append(
                    {
                        "lock_id": lid,
                        "system_patterns": tuple(
                            str(p).strip() for p in (item.get("system_patterns") or ()) if str(p).strip()
                        ),
                        "unoccurred_query_keywords": tuple(
                            str(k).strip() for k in (item.get("unoccurred_query_keywords") or ()) if str(k).strip()
                        ),
                        "fallback_topic_id": str(item.get("fallback_topic_id") or "").strip(),
                        "forbidden_reply_patterns": tuple(
                            str(p).strip() for p in (item.get("forbidden_reply_patterns") or ()) if str(p).strip()
                        ),
                    }
                )
        return tuple(specs)

    @staticmethod
    def _extract_active_story_locks(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
    ) -> tuple[str, ...]:
        """Evaluate declarative `story_locks` against `system_text` and return active `lock_id`s."""
        if not system_text:
            return ()
        specs = PersonaBridge.resolve_story_lock_specs(rules)
        if not specs:
            return ()
        active: list[str] = []
        for spec in specs:
            for pat_s in spec["system_patterns"]:
                pc = _compile_icase(pat_s)
                if pc is not None and pc.search(system_text):
                    active.append(spec["lock_id"])
                    break
        return tuple(active)

    @staticmethod
    def _extract_mood_and_traits(system_text: str, rules: Mapping[str, Any] | None = None) -> str:
        """Extract current mood (+ reason) and earned personality traits into concise JA."""
        if not system_text:
            return ""
        moods: list[str] = []
        traits: list[str] = []
        ce = (rules or {}).get("context_extractors") if isinstance(rules, (dict, Mapping)) else None

        if isinstance(ce, Mapping):
            for key, dst, limit in (("mood_patterns", moods, 2), ("trait_patterns", traits, 3)):
                raw_list = ce.get(key)
                if isinstance(raw_list, Sequence) and not isinstance(raw_list, (str, bytes)):
                    for item in raw_list:
                        if not isinstance(item, Mapping):
                            continue
                        pat_s = str(item.get("pattern") or "").strip()
                        lbl_t = str(item.get("label_ja") or "").strip()
                        if not pat_s or not lbl_t:
                            continue
                        pc = _compile_icase(pat_s)
                        if pc is None:
                            continue
                        m = pc.search(system_text)
                        if m:
                            try:
                                val = lbl_t.format(*[g or "" for g in m.groups()]) if ("{" in lbl_t and m.groups()) else lbl_t
                            except Exception:
                                val = lbl_t
                            if val and val not in dst:
                                dst.append(val)
                        if len(dst) >= limit:
                            break

        if not moods:
            for pat_c, lbl in _GENERIC_MOOD_PATTERNS:
                if pat_c.search(system_text):
                    moods.append(lbl)
                    break
        if len(traits) < 3:
            for pat_c, lbl in _GENERIC_TRAIT_PATTERNS:
                if lbl not in traits and pat_c.search(system_text):
                    traits.append(lbl)
                if len(traits) >= 3:
                    break

        parts: list[str] = []
        if moods:
            parts.append("・".join(moods[:2]))
        if traits:
            parts.append("獲得特性=" + "・".join(traits[:3]))
        return " / ".join(parts)[:180]

    @staticmethod
    def _extract_relationship_stats(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
    ) -> tuple[str, tuple[tuple[str, str], ...]]:
        """Extract shared-history numeric counters via declarative `stat_patterns` + generic defaults."""
        if not system_text:
            return "", ()
        found: dict[str, tuple[str, str, str]] = {}  # key -> (val, label_ja, unit_ja)
        ce = (rules or {}).get("context_extractors") if isinstance(rules, (dict, Mapping)) else None
        if isinstance(ce, Mapping):
            raw_stats = ce.get("stat_patterns")
            if isinstance(raw_stats, Sequence) and not isinstance(raw_stats, (str, bytes)):
                for item in raw_stats:
                    if not isinstance(item, Mapping):
                        continue
                    sk = str(item.get("key") or "").strip()
                    pat_s = str(item.get("pattern") or "").strip()
                    lbl = str(item.get("label_ja") or sk).strip()
                    unit = str(item.get("unit_ja") or "").strip()
                    if not sk or not pat_s or sk in found:
                        continue
                    pc = _compile_icase(pat_s)
                    if pc is None:
                        continue
                    m = pc.search(system_text)
                    if m and m.groups():
                        val = str(m.group(1) or "").strip()
                        if val:
                            found[sk] = (val, lbl, unit)

        for sk, pat_c, lbl, unit in _GENERIC_STAT_PATTERNS:
            if sk in found:
                continue
            m = pat_c.search(system_text)
            if m and m.groups():
                val = str(m.group(1) or "").strip()
                if val:
                    found[sk] = (val, lbl, unit)

        if not found:
            return "", ()
        summary = "・".join(f"{lbl}{val}{unit}" for _k, (val, lbl, unit) in found.items())
        pairs = tuple((k, val) for k, (val, _l, _u) in found.items())
        return summary[:180], pairs

    @staticmethod
    def _extract_recent_openings(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
        *,
        _sys_low: str | None = None,
    ) -> tuple[str, ...]:
        """Extract prior opening-line avoidance entries (`recent_openings`) in `< 0.2 ms`."""
        if not system_text:
            return ()
        low = _sys_low if _sys_low is not None else system_text.lower()
        # Fast O(N) substring pre-check before touching regex
        if not any(
            mk in low
            for mk in ("recent_openings", "recent openings", "don't start with", "avoid repeating", "最近の書き出し", "直近の切り出し", "直近の冒頭")
        ):
            ce = (rules or {}).get("context_extractors") if isinstance(rules, (dict, Mapping)) else None
            if not (isinstance(ce, Mapping) and ce.get("recent_openings_patterns")):
                return ()
        openings: list[str] = []
        seen: set[str] = set()
        patterns: list[re.Pattern[str]] = []
        ce = (rules or {}).get("context_extractors") if isinstance(rules, (dict, Mapping)) else None
        if isinstance(ce, Mapping):
            raw_pats = ce.get("recent_openings_patterns")
            if isinstance(raw_pats, Sequence) and not isinstance(raw_pats, (str, bytes)):
                for p in raw_pats:
                    pc = _compile_icase(str(p))
                    if pc is not None:
                        patterns.append(pc)
        patterns.append(_RECENT_OPENINGS_BLOCK_RE)

        for pat in patterns:
            for m in pat.finditer(system_text):
                raw_block = str(m.group(1) if m.groups() else m.group(0) or "").strip()
                if not raw_block:
                    continue
                if raw_block.startswith("[") and "]" in raw_block:
                    arr_part = raw_block[: raw_block.find("]") + 1]
                    try:
                        parsed = json.loads(arr_part)
                        if isinstance(parsed, list):
                            for elem in parsed:
                                s = str(elem or "").strip(" \t\"'「」『』")
                                if len(s) >= 4 and s.lower() not in seen:
                                    seen.add(s.lower())
                                    openings.append(s[:80])
                            continue
                    except Exception:
                        pass
                quoted = re.findall(r"[\"「『]([^\"」』\n]{4,80})[\"」』]", raw_block)
                cands = quoted if quoted else re.split(r"[\n;|/]+", raw_block)
                for cand in cands:
                    s = cand.strip(" \t\r\n-*•\"'「」『』[]")
                    s = re.sub(r"^\s*\[[a-z]{3,14}\]\s*", "", s, flags=re.IGNORECASE).strip()
                    if len(s) >= 4 and s.lower() not in seen:
                        seen.add(s.lower())
                        openings.append(s[:80])
                    if len(openings) >= 8:
                        return tuple(openings)
        return tuple(openings[:8])

    @staticmethod
    def _extract_episodic_recall(
        system_text: str,
        recent_user_text: str = "",
        rules: Mapping[str, Any] | None = None,
        *,
        _sys_low: str | None = None,
    ) -> str:
        """Fast `O(N)` `LAST TIME` / `SAID BEFORE` / `summary` / `events` extractor (`< 0.5 ms`, `<= 280` chars)."""
        if not system_text:
            return ""
        low = _sys_low if _sys_low is not None else system_text.lower()
        sections: list[str] = []
        seen: set[str] = set()

        stop_markers = (
            "\nlast time", "\nsaid before", "\nearlier conversations", "\nscene direction",
            "\nfor this reply", "\ncommon rules", "\noutput rules", "\nrules:",
            "\nrecent_openings", "\nrecent openings", "\n前回（", "\n前回(",
            "\n以前の会話", "\n直前の発言に近い過去の発言", "\n最近の書き出し", "\nthe [word]",
        )

        def _slice_after(markers: tuple[str, ...], prefix_ja: str, max_len: int = 110) -> None:
            pos = -1
            for mk in markers:
                p = low.find(mk)
                if p != -1:
                    pos = p
                    break
            if pos == -1:
                return
            colon_idx = system_text.find(":", pos, pos + 120)
            if colon_idx == -1:
                colon_idx = system_text.find("：", pos, pos + 120)
            if colon_idx == -1:
                return
            start = colon_idx + 1
            chunk = system_text[start : start + 480]
            chunk_low = low[start : start + 480]
            end = len(chunk)
            for sm in stop_markers:
                sp = chunk_low.find(sm)
                if sp != -1 and sp < end:
                    end = sp
            body = chunk[:end].strip()
            lines_clean: list[str] = []
            for ln in body.splitlines():
                s = re.sub(r"\s+", " ", ln).strip(" \t\r\n-*•—–")
                if not s or PersonaBridge._is_memory_noise_line(s, s.lower()):
                    continue
                lines_clean.append(s)
                if sum(len(x) for x in lines_clean) >= max_len:
                    break
            if not lines_clean:
                return
            joined = " ".join(lines_clean)
            if len(joined) > max_len:
                joined = joined[: max_len - 1].rstrip("、, ") + "…"
            if joined.lower() not in seen:
                seen.add(joined.lower())
                sections.append(f"{prefix_ja}{joined}")

        _slice_after(("said before", "直前の発言に近い過去の発言"), "過去類似発言: ", max_len=115)
        _slice_after(("last time", "前回（", "前回("), "前回会話: ", max_len=105)
        _slice_after(("\nmemory summary", "\nsummary:", "\n要約:", "\n要約："), "要約: ", max_len=95)
        _slice_after(("\nrecent events", "\nevents:", "\n主要イベント:", "\n主要イベント："), "出来事: ", max_len=95)

        if not sections:
            mh = PersonaBridge._extract_memory_hint(
                system_text, recent_user_text=recent_user_text, rules=rules, _sys_low=low
            )
            return mh[:280]

        out = " / ".join(sections)
        if len(out) > 280:
            out = out[:279].rstrip("、,/ ") + "…"
        return out

    @staticmethod
    def _extract_dossier_digest(
        system_text: str,
        rules: Mapping[str, Any] | None = None,
        *,
        no_romance: bool = False,
        _sys_low: str | None = None,
    ) -> tuple[str, str, bool, bool]:
        """Fast `O(N)` `str.find()` dossier / custom `background` extractor + SHA-256[:16] cache (`< 0.3 ms`)."""
        if not system_text:
            return "", "", False, False
        low = _sys_low if _sys_low is not None else system_text.lower()
        body = ""
        is_custom_bg = False

        # 1A. Explicit custom background wrapper (`WHO YOU ARE. This decides...\n<<<\n...\n>>>` or JA `あなたの人物設定...\n<<<\n...\n>>>`)
        for wrap_mk in ("who you are. this decides", "あなたの人物設定"):
            idx_c = low.find(wrap_mk)
            if idx_c != -1:
                s_tok = system_text.find("<<<", idx_c, idx_c + 240)
                if s_tok != -1:
                    e_tok = system_text.find(">>>", s_tok + 3, s_tok + 3600)
                    if e_tok != -1:
                        body = system_text[s_tok + 3 : e_tok].strip()
                        is_custom_bg = bool(body)
                        break

        # 2. Standard dossier (`WHO YOU ARE (...):` or `あなたの人物情報...：`) — checked BEFORE
        #    bare `\nBACKGROUND:` so an internal `Background:` sub-heading inside a standard dossier
        #    never misclassifies a built-in character as a custom-background pilot.
        if not body:
            for std_mk in ("who you are (", "あなたの人物情報", "あなたの人物設定"):
                p = low.find(std_mk)
                if p != -1:
                    c_en = system_text.find(":", p, p + 380)
                    c_ja = system_text.find("：", p, p + 380)
                    cands = [x for x in (c_en, c_ja) if x != -1]
                    if cands:
                        # For `WHO YOU ARE (your own dossier: ...):`, take the colon AFTER `)` if present
                        close_p = system_text.find(")", p, p + 380)
                        if close_p == -1:
                            close_p = system_text.find("）", p, p + 380)
                        if close_p != -1:
                            after_p = [x for x in (system_text.find(":", close_p, close_p + 12), system_text.find("：", close_p, close_p + 12)) if x != -1]
                            start = (min(after_p) + 1) if after_p else (min(cands) + 1)
                        else:
                            start = min(cands) + 1
                        body = system_text[start : start + 5200].strip()
                        break

        # 1B. Standalone custom background (`BACKGROUND:` / `背景設定:`) when no standard dossier header exists
        if not body:
            for bg_mk in ("\nbackground:", "\n背景設定:", "\n背景設定："):
                p = low.find(bg_mk)
                if p != -1:
                    body = system_text[p + len(bg_mk) : p + len(bg_mk) + 3200].strip()
                    is_custom_bg = bool(body)
                    break
            if not body and (low.startswith("background:") or system_text.startswith(("背景設定:", "背景設定："))):
                colon = system_text.find(":") if ":" in system_text[:10] else system_text.find("：")
                if colon != -1:
                    body = system_text[colon + 1 : colon + 3201].strip()
                    is_custom_bg = bool(body)

        if not body:
            return "", "", False, False
        m_stop = _DOSSIER_STOP_HEADINGS_RE.search(body)
        if m_stop:
            body = body[: m_stop.start()].strip()
        if len(body) < 15:
            return "", "", False, False
        dig, h16, hit = _DOSSIER_DIGEST_CACHE.get_or_build(body, rules=rules, no_romance=no_romance)
        return dig, h16, hit, is_custom_bg

    @staticmethod
    def _detect_explicit_length_cap(system_text: str, *, approach_multibeat: bool = False) -> bool:
        """Return True iff the game's system prompt explicitly requests a tight short-reply cap."""
        if approach_multibeat:
            return True
        if not system_text:
            return False
        # Ignore SCENE DIRECTION clause if not in multibeat mode
        return bool(_EXPLICIT_LENGTH_CAP_RE.search(system_text))

    def distill(
        self,
        system_text: str,
        messages: Sequence[Mapping[str, Any]] = (),
        *,
        rules: Mapping[str, Any] | None = None,
        approach_multibeat: bool = False,
    ) -> DistilledPersona:
        """Distill arbitrary-length multilingual game system prompts into a rich Japanese RP card (`< 8 ms`)."""
        t0 = time.perf_counter()
        raw_sys = str(system_text or "")
        raw_sys_low = raw_sys.lower()
        scopes = self._resolve_character_scopes(raw_sys, rules=rules, _sys_low=raw_sys_low)
        focus_only, focus_plus_hooks, _used_focus = scopes

        recent_users: list[str] = []
        for m in reversed(messages):
            if str(m.get("role", "")).lower() == "user":
                c = m.get("content", "")
                if isinstance(c, str) and c.strip():
                    recent_users.append(c.strip())
                if len(recent_users) >= 3:
                    break
        recent_user_text = "\n".join(reversed(recent_users))

        cname, char_id = self._resolve_character_identity(
            raw_sys, rules=rules, _precomputed_scopes=scopes, _sys_low=raw_sys_low
        )
        ov_key, ov_entry = self._lookup_character_override_entry(cname, rules, character_id=char_id)
        if ov_key and not char_id:
            char_id = ov_key
        gres = self.resolve_gender(
            raw_sys, character_name=cname, character_id=char_id, rules=rules, _precomputed_scopes=scopes
        )
        role_lbl = self._match_role(focus_only, rules, _already_focused=True)
        pers_key, pers_lbl = self._match_personality(focus_plus_hooks, rules)

        # Refine generated / neutral characters from the game's authored Japanese opening assistant line.
        # NEVER override an already-resolved Tier 1 / Tier 2 gender (`female` / `male`) with opening prose.
        op_gender, op_pk, op_pl, op_speech_reg = self._infer_from_opening_assistant_line(messages)
        if gres.gender == "neutral" and op_gender in ("male", "female"):
            gres = GenderResolution(
                gender=op_gender,
                tier=2,
                confidence=0.82,
                evidence=f"opening_ja_speech:{op_gender}",
            )
        if pers_key == "default" and op_pk:
            pers_key, pers_lbl = op_pk, op_pl

        sits = self._match_situations(focus_plus_hooks, recent_user_text, rules, location_scope=focus_plus_hooks)
        int_stage, int_lbl = self._detect_intimacy_stage(focus_plus_hooks, recent_user_text, rules)
        romance_policy = str((rules or {}).get("romance_policy", "standard")).strip().lower() if isinstance(rules, (dict, Mapping)) else "standard"
        mood_mode, mood_tags = self._detect_mood_tag_mode(focus_plus_hooks, rules)
        if approach_multibeat and not mood_mode:
            mood_mode = True
            mood_tags = mood_tags or _DEFAULT_MOOD_TAGS
        mem_hint = self._extract_memory_hint(raw_sys, recent_user_text=recent_user_text, rules=rules, _sys_low=raw_sys_low)
        forbidden_terms = self._resolve_conditional_forbidden_terms(raw_sys, rules, _sys_low=raw_sys_low)
        rejected_draft, rejected_reason = self._extract_censor_retry_directive(raw_sys, rules=rules, _sys_low=raw_sys_low)

        # Stage-33 PersonaBridge 2.0 declarative context & dossier digest extraction (< 3 ms on 40K prompts)
        # Scan compact dynamic tail (excluding leading world primer & middle dossier prose) for state/mood/stats
        dyn_scope = raw_sys if len(raw_sys) <= 3600 else f"{raw_sys[:600]}\n{raw_sys[-2600:]}"
        no_romance_active = ("comrades" in raw_sys_low or "戦友" in raw_sys or "恋愛" in raw_sys) and bool(_NO_ROMANCE_DIRECTIVE_RE.search(dyn_scope))
        player_handle = self._extract_player_handle(dyn_scope, rules=rules)
        world_state_ja = self._extract_world_state(dyn_scope, rules=rules)
        active_story_locks = self._extract_active_story_locks(dyn_scope, rules=rules)
        if not active_story_locks and len(raw_sys) > len(dyn_scope):
            active_story_locks = self._extract_active_story_locks(raw_sys, rules=rules)
        mood_and_traits_ja = self._extract_mood_and_traits(dyn_scope, rules=rules)
        rel_stats_ja, rel_stats_pairs = self._extract_relationship_stats(dyn_scope, rules=rules)
        episodic_recall_ja = self._extract_episodic_recall(
            raw_sys, recent_user_text=recent_user_text, rules=rules, _sys_low=raw_sys_low
        )
        recent_openings = self._extract_recent_openings(dyn_scope, rules=rules)
        dossier_digest_ja, dossier_hash, dossier_cache_hit, has_custom_bg = self._extract_dossier_digest(
            raw_sys, rules=rules, no_romance=no_romance_active, _sys_low=raw_sys_low
        )
        # Named built-in characters in `character_overrides` never trigger custom-background bank bypass
        # unless an explicit custom-background `<<<...>>>` wrapper (EN or JA) is present.
        has_explicit_custom_wrapper = (
            ("who you are. this decides" in raw_sys_low)
            or (
                "あなたの人物設定" in raw_sys
                and raw_sys.find("<<<", raw_sys.find("あなたの人物設定"), raw_sys.find("あなたの人物設定") + 240) != -1
            )
        )
        if has_custom_bg and ov_key and not has_explicit_custom_wrapper:
            has_custom_bg = False
        explicit_length_cap = self._detect_explicit_length_cap(dyn_scope, approach_multibeat=approach_multibeat)

        fp, sp, tone_dir, rom_dir, override_role_lbl, override_speech_reg = self._resolve_voice_card_details(
            gender=gres.gender,
            personality_key=pers_key,
            character_name=cname,
            character_id=char_id,
            intimacy_stage=int_stage,
            romance_policy=romance_policy,
            rules=rules,
        )
        if override_role_lbl:
            role_lbl = override_role_lbl
        is_trainee = self._is_explicit_trainee_role(role_lbl, ov_entry)

        # Determine final speech_register (gender-agnostic)
        if override_speech_reg in ("casual", "polite"):
            speech_reg = override_speech_reg
        elif op_speech_reg in ("casual", "polite"):
            speech_reg = op_speech_reg
        elif pers_key in ("hothead", "joker", "grim"):
            speech_reg = "casual"
        elif pers_key == "nervous":
            speech_reg = "polite"
        else:
            speech_reg = ""

        world_brief = str((rules or {}).get("world_brief_ja", "")).strip() if isinstance(rules, (dict, Mapping)) else ""
        gender_ja = {"female": "女性", "male": "男性", "neutral": "性別中立（断定しない）"}[gres.gender]

        lines: list[str] = ["【キャラクター・ロールプレイ指示（必ず自然な日本語の話し言葉のみで返答）】"]
        if world_brief:
            lines.append(f"舞台: {world_brief[:140]}")
        id_parts: list[str] = []
        if cname:
            id_parts.append(f"名前={cname}")
        id_parts.append(f"性別={gender_ja}")
        if role_lbl:
            id_parts.append(f"立場={role_lbl}")
        id_parts.append(f"性格={pers_lbl}")
        lines.append("人物: " + " / ".join(id_parts))
        call_note = f"（相手のコールサイン: {player_handle}）" if player_handle else ""
        lines.append(f"一人称: 「{fp}」 / 相手の呼び方: 「{sp}」{call_note} / 口調: {tone_dir}")
        if speech_reg == "casual":
            lines.append(
                f"口調厳守: 敬語（です・ます・願います等）は禁止。一人称「{fp}」・呼称「{sp}」の自然なタメ口で短く話すこと。"
            )
        lines.append(f"関係性: {int_lbl}")
        if sits:
            lines.append("今の状況: " + "・".join(sits))
        if world_state_ja:
            lines.append(f"【現在の状況・世界状態】{world_state_ja}")
        if mood_and_traits_ja:
            lines.append(f"【気分・獲得特性】{mood_and_traits_ja}")
        if rel_stats_ja:
            lines.append(f"【二人の戦歴】{rel_stats_ja}")
        if dossier_digest_ja:
            lines.append(
                f"【自分の経歴・好み・得意分野（相手からこれに該当する役割や好みを尋ねられたら、疑ったり否定したりせず自信を持って肯定し自分の口調で答えること）】{dossier_digest_ja}"
            )
        if episodic_recall_ja:
            lines.append(f"【直近の記憶・戦友・作戦メモ】{episodic_recall_ja}")
        elif mem_hint:
            lines.append(f"直近の記憶・戦友・作戦メモ: {mem_hint}")
        if rom_dir:
            lines.append(rom_dir)
        if forbidden_terms:
            lines.append("禁止語（この会話では絶対に出すな）: " + " / ".join(forbidden_terms))
        if rejected_draft:
            reason_s = f"（理由: {rejected_reason[:120]}）" if rejected_reason else ""
            lines.append(
                f"【再生成厳守】前回のボツ案「{rejected_draft[:120]}」と同じ言い回し・話題は絶対に使わず、"
                f"全く別の自然なセリフで返答せよ{reason_s}。"
            )

        if approach_multibeat:
            sd_reason = ""
            m_sd = _SCENE_DIRECTION_REASON_RE.search(raw_sys)
            if m_sd:
                sd_reason = m_sd.group(1).strip()
            if sd_reason:
                lines.append(f"声かけ状況: {sd_reason[:180]}")
            tags_str = "/".join(f"[{t}]" for t in (mood_tags or _DEFAULT_MOOD_TAGS)[:7])
            lines.append(
                f"出力規則（自律アプローチ・2ビート形式）: 相手のところへ歩み寄って話しかけるセリフを1〜2行（改行区切り）で書け。"
                f"各行の先頭に必ず英語の表情タグ1つ（{tags_str}）と半角スペースを付け、各行1〜2文（50字前後）の話し言葉だけで書くこと。"
                f"相手の返答を先取りせず、相手が答えやすい問いかけで終えろ。"
                f"一人称「{fp}」・呼称「{sp}」を厳守し、地の文・括弧・英語・簡体字・AIメタ発言は禁止。"
            )
        else:
            style_rules = (
                f"出力規則: 相手の言葉をオウム返しせず、相手の最新の質問・話題に逃げず具体的に1〜3文（30〜150字）で答えること。"
                f"言い淀み（『えっと…』『あ、その…』）だけで終わらせたり、直前の自分のセリフを繰り返したりせず、"
                f"一人称「{fp}」・呼称「{sp}」の自然な話し言葉だけで返答する。"
                "【前提常識】【二人の戦歴】【人物背景ダイジェスト】の事実に矛盾させないこと。"
                "地の文・三人称ト書き・英語・簡体字・箇条書き・AIメタ発言・棄権は禁止。"
            )
            lines.append(style_rules)
            if mood_mode and mood_tags:
                tags_str = "/".join(f"[{t}]" for t in mood_tags[:7])
                lines.append(f"表情タグ: セリフの先頭に英語の表情タグ1つ（{tags_str}）を付け、直後に日本語のセリフを続けること。")

        distilled_ja = "\n".join(lines)
        if len(distilled_ja) > 2100:
            distilled_ja = distilled_ja[:2099].rstrip()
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
            approach_multibeat=bool(approach_multibeat),
            forbidden_terms=forbidden_terms,
            rejected_draft=rejected_draft,
            rejected_reason=rejected_reason,
            character_id=char_id,
            is_trainee=is_trainee,
            player_handle=player_handle,
            world_state_ja=world_state_ja,
            mood_and_traits_ja=mood_and_traits_ja,
            relationship_stats_ja=rel_stats_ja,
            relationship_stats=rel_stats_pairs,
            episodic_recall_ja=episodic_recall_ja,
            recent_openings=recent_openings,
            dossier_digest_ja=dossier_digest_ja,
            dossier_hash=dossier_hash,
            dossier_cache_hit=dossier_cache_hit,
            explicit_length_cap=explicit_length_cap,
            has_custom_background=has_custom_bg,
            active_story_locks=active_story_locks,
        )
