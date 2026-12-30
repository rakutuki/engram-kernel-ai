"""Generic `mod_kind: "roleplay_world"` Dialogue Engine for PC Game NPC Integration.

Provides zero-abstention, sub-2ms lore-injected, CJK-pure Japanese spoken roleplay
over OpenAI-compatible `/v1/chat/completions` & `/chat/completions` endpoints while
keeping `engram-kernel-ai` 100% game-agnostic and `poc/ek_core/` completely frozen.

Key Responsibilities:
1. Detect `mod_kind: "roleplay_world"` `.aimod` cartridges (mounted or shelf-targeted
   via `model="<mod_id>"` / `model_aliases`).
2. Instant deterministic connection-test probe support (e.g. `"Reply with the one word READY."`).
3. Suppress technical QA `<|ek_abstain|>` / missing-symbol refusals on freeform banter,
   procedural unseen NPC names, emotional support, and romance dialogue.
4. Inject `< 2 ms` `SlimHybridDB` background lore (`top 2-3` chunks, `<= 450` chars)
   strictly as character common sense (never dry encyclopedia bullet dumps).
5. Enforce `CJKPurityGate` (`0` Simplified-CN), zero fourth-wall AI meta-chatter,
   zero English drift, and UI-safe spoken Japanese length (`1-3` sentences).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ek_core.ek_compile_fast import HashedCharNgramEncoder256
from ek_core.slim_db import SlimHybridDB
from poc_a_router.cjk_purity_gate import audit_cjk_purity
from poc_a_router.harness_gateway import extract_message_text
from poc_a_router.openai_core_adapter import strip_think_tags
from poc_a_router.persona_bridge import DistilledPersona, PersonaBridge, load_persona_rules

# ---------------------------------------------------------------------------
# Detection & Sanitization Helpers
# ---------------------------------------------------------------------------

_TEST_PROBE_ONE_WORD_RE = re.compile(
    r"^\s*(?:please\s+)?(?:reply|respond|answer)\s+(?:with\s+)?(?:the\s+)?(?:one|single)\s+word\s+['\"`]?([A-Za-z0-9_\-]{2,20})['\"`]?\s*[.!]?\s*$",
    re.IGNORECASE,
)
_TEST_PROBE_SAY_EXACT_RE = re.compile(
    r"^\s*(?:say|output|return)\s+(?:only\s+)?['\"`]([A-Za-z0-9_\-]{2,20})['\"`]\s*[.!]?\s*$",
    re.IGNORECASE,
)

_FOURTH_WALL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:私は|わたしは)?(?:AI|ＡＩ|人工知能|言語モデル|アシスタント)として[^。！？\n]*[。！？]?", re.IGNORECASE),
    re.compile(r"(?:申し訳ありませんが|すみませんが)[^。！？\n]*(?:AI|ポリシー|ガイドライン|不適切|対応できません)[^。！？\n]*[。！？]?", re.IGNORECASE),
    re.compile(r"(?:何かお手伝いできることはありますか|お手伝いします)[。！？]?"),
    re.compile(r"As\s+an\s+AI(?:\s+language\s+model)?[^.!?\n]*[.!?]?", re.IGNORECASE),
    re.compile(r"I\s+cannot\s+fulfill\s+this\s+request[^.!?\n]*[.!?]?", re.IGNORECASE),
)

_MARKDOWN_FENCE_RE = re.compile(r"```[\s\S]*?```")
_MARKDOWN_HEADING_RE = re.compile(r"(?m)^\s*#{1,6}\s*")
_MARKDOWN_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*・•]|\d+[.)])\s+")
_LEADING_TAG_RE = re.compile(r"^\s*\[([A-Za-z_\-]{2,20})\]\s*")
_JA_CHAR_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")
_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?…])\s*")
_REPETITION_LOOP_RE = re.compile(r"(.{2,14}?)(?:[、,\s…・]?\1){3,}")
_THIRD_PERSON_NARRATION_RE = re.compile(
    r"」\s*と[、,]?\s*(?:その声|彼|彼女|私|静かに|小さく|優しく|[A-Za-z0-9ぁ-んァ-ヶ一-龥・ー\-]{1,20}(?:は|が))"
)
_INLINE_QUOTE_CONNECTOR_RE = re.compile(r"^(?:と|や|か|とか|より|から|まで|って|の|に|を|は|が|も|、|・|や、|と、)$")
_LEADING_NARRATION_INTRO_RE = re.compile(
    r"^(?:「)?そう(?:言うと|言って|呟くと|呟いて|答えると|答えて)[、,\s]+"
)
_NORMALIZE_PUNCT_RE = re.compile(r"[\s\u3000、。，．！？!?…・「」『』()（）\[\]\"'：:;；,.~〜]+")
_FEMALE_ORE_RE = re.compile(r"(?:^|[、。！？!?…\s])俺(?:は|が|の|も|に|を|たち)")
_HOSTILE_ENEMY_RE = re.compile(r"(?:俺|私|あたし|僕)の敵だ|敵だよ")
_PAST_REPORT_STUB_RE = re.compile(r"そう(?:言った|呟いた|答えた)[。！？!?]?$")

# Safe deterministic fallback characters for Simplified-CN -> standard Japanese Kanji
# (only invoked if a single stray Simplified-CN char survives after NPU cleanup).
_SC_TO_JA_FALLBACK: dict[str, str] = {
    "\u8fd9": "こ",  # zhe
    "\u4eec": "たち",  # men
    "\u8bf4": "言",  # shuo
    "\u4e3a": "為",  # wei
    "\u8fdb": "進",  # jin
    "\u8fd8": "ま",  # hai
    "\u5bf9": "対",  # dui
    "\u65f6": "時",  # shi
    "\u8fc7": "過",  # guo
    "\u8bf7": "請",  # qing
    "\u7ed9": "給",  # gei
    "\u8ba9": "譲",  # rang
    "\u73b0": "現",  # xian
    "\u8ba4": "認",  # ren
    "\u5173": "関",  # guan
    "\u95ee": "問",  # wen
    "\u9898": "題",  # ti
    "\u5e94": "応",  # ying
    "\u8be5": "該",  # gai
    "\u9519": "錯",  # cuo
    "\u8bef": "誤",  # wu
    "\u673a": "機",  # ji
    "\u7535": "電",  # dian
    "\u53d1": "発",  # fa
    "\u52a8": "動",  # dong
    "\u5b9e": "実",  # shi
    "\u9645": "際",  # ji
    "\u8bb0": "記",  # ji
    "\u5f55": "録",  # lu
    "\u8bbe": "設",  # she
    "\u5907": "備",  # bei
    "\u53d8": "変",  # bian
    "\u5904": "処",  # chu
    "\u8fd0": "運",  # yun
    "\u62a5": "報",  # bao
    "\u62a4": "護",  # hu
    "\u52a1": "務",  # wu
    "\u60a8": "あなた",  # nin
    "\u8c01": "誰",  # shei
    "\u5417": "か",  # ma
    "\u5462": "ね",  # ne
    "\u5427": "よ",  # ba
    "\u554a": "あ",  # a
    "\u55ef": "うん",  # en
    "\u4e2a": "個",  # ge
    "\u7ebf": "線",  # xian
    "\u7075": "霊",  # ling
}

_CALQUE_TO_JA_FALLBACK: tuple[tuple[str, str], ...] = (
    ("\u6211\u4eec", "私たち"),
    ("\u8fd9\u4e2a", "これ"),
    ("\u4e3a\u4e86", "ために"),
    ("\u5185\u5b58", "メモリ"),
    ("\u7ebf\u7a0b", "スレッド"),
    ("\u901a\u8fc7", "通じて"),
    ("\u5e76\u4e14", "そして"),
    ("\u5173\u4e8e", "について"),
    ("\u6839\u636e", "によると"),
    ("\u9700\u8981\u6ce8\u610f", "注意が必要"),
    ("\u5982\u679c\u9700\u8981", "必要なら"),
)


def is_roleplay_world_manifest(manifest: Mapping[str, Any] | None) -> bool:
    """Return True if an `.aimod` manifest declares `mod_kind == 'roleplay_world'`."""
    if not isinstance(manifest, Mapping):
        return False
    if str(manifest.get("mod_kind", "")).strip().lower() == "roleplay_world":
        return True
    conv = manifest.get("conversation_meta")
    if isinstance(conv, Mapping) and str(conv.get("mod_kind", "")).strip().lower() == "roleplay_world":
        return True
    return False


def detect_connection_test_probe(messages: Sequence[Mapping[str, Any]]) -> str | None:
    """Detect deterministic game UI connection-test probes (e.g. 'Reply with the one word READY.')."""
    non_sys = [m for m in messages if str(m.get("role", "")).lower() != "system"]
    if len(non_sys) != 1 or str(non_sys[0].get("role", "")).lower() != "user":
        return None
    text = extract_message_text(non_sys[0].get("content")).strip()
    if not text or len(text) > 80:
        return None
    for pat in (_TEST_PROBE_ONE_WORD_RE, _TEST_PROBE_SAY_EXACT_RE):
        m = pat.match(text)
        if m:
            return m.group(1)
    return None


def _pick_default_mood_tag(persona: DistilledPersona, body: str) -> str:
    allowed = set(persona.allowed_mood_tags)
    if persona.intimacy_stage >= 3:
        for cand in ("shy", "happy", "neutral"):
            if cand in allowed:
                return cand
    if persona.intimacy_stage == 2:
        for cand in ("shy", "happy", "neutral"):
            if cand in allowed:
                return cand
    if any(k in body for k in ("ごめん", "つら", "悲し", "寂し", "無理", "失")):
        if "sad" in allowed:
            return "sad"
    if any(k in body for k in ("ありがとう", "嬉し", "ふふ", "はは", "笑", "楽しみ")):
        if "happy" in allowed:
            return "happy"
    if any(k in body for k in ("気をつけ", "油断", "作戦", "警戒", "覚悟")):
        if "serious" in allowed:
            return "serious"
    return persona.allowed_mood_tags[0] if persona.allowed_mood_tags else "neutral"


def _scrub_simplified_cn_deterministic(text: str) -> str:
    out = text
    for calque, repl in _CALQUE_TO_JA_FALLBACK:
        if calque in out:
            out = out.replace(calque, repl)
    if any(ch in _SC_TO_JA_FALLBACK for ch in out):
        out = "".join(_SC_TO_JA_FALLBACK.get(ch, ch) for ch in out)
    # Remove any remaining non-CP932 Simplified-CN-only codepoints safely
    rep = audit_cjk_purity(out, target_lang="ja")
    if not rep.clean and rep.matched_chars:
        bad = set(rep.matched_chars)
        out = "".join(ch for ch in out if ch not in bad)
    return out


def _has_english_drift(body: str) -> bool:
    """Return True if the spoken reply drifted into English instead of natural Japanese."""
    ja_cnt = len(_JA_CHAR_RE.findall(body))
    en_cnt = len(_ASCII_ALPHA_RE.findall(body))
    if ja_cnt < 4 and en_cnt >= 10:
        return True
    if en_cnt >= 32 and en_cnt > ja_cnt * 2.2:
        return True
    return False


def _persona_japanese_fallback(persona: DistilledPersona, user_query: str) -> str:
    """Emergency in-character Japanese fallback if a model returns empty/broken output."""
    fp = persona.first_person or "私"
    if persona.intimacy_stage >= 3:
        if persona.gender == "female":
            return f"ふふ……{fp}、今夜はこうやってあなたのそばにいられて本当に嬉しいな。もう少しだけ、近くにいてもいい？"
        if persona.gender == "male":
            return f"……ああ、{fp}も同じ気持ちだ。二人きりの時くらい肩の力を抜いて、もっと近くに来いよ。"
        return f"{fp}も、こうしてゆっくり話せる時間を大切に思っています。どうかそばにいてくださいね。"
    if persona.intimacy_stage == 2:
        if persona.gender == "female":
            return f"えっ、そんなふうに言われたら照れちゃうよ……でも、{fp}もあなたと話しているとすごく落ち着くんだ。"
        if persona.gender == "male":
            return f"おい、急にそんなこと言うなよ……ちょっと照れるだろ。でも、{fp}も一緒にいると気が楽になるんだ。"
        return f"そんなふうに言っていただけて嬉しいです。{fp}もあなたと話す時間を楽しみにしているんですよ。"
    if persona.gender == "male":
        return f"ああ、{fp}に任せておけ。落ち着いて話そう、何か気になることでもあるのか？"
    if persona.gender == "female":
        return f"うん、{fp}でよければいつでも聞くよ。今は少し息抜きしながら、ゆっくり話そうね。"
    return f"はい、{fp}でよければいつでもお話を伺います。落ち着いて話しましょう。"


def _synthesize_grounded_fallback(
    persona: DistilledPersona,
    user_query: str,
    lore_snippets: Sequence[str],
) -> str:
    """Synthesize a natural in-character reply grounded in `lore_snippets[0]` when tactical lore matched."""
    fp = persona.first_person or "私"
    if lore_snippets and persona.intimacy_stage <= 1:
        raw = str(lore_snippets[0] or "").strip()
        if ": " in raw[:48]:
            title_part, rest = raw.split(": ", 1)
            raw = rest.strip()
            if title_part and raw.startswith(title_part):
                raw = raw[len(title_part) :].lstrip(" :：-—・\t")
        m_sent = re.match(r"^([^。！？!?]{10,85}[。！？!?])", raw)
        fact = m_sent.group(1).strip() if m_sent else (raw[:72].rstrip("、, ") + "。" if len(raw) >= 12 else "")
        if fact and "儂" not in fact and not (persona.gender == "female" and _FEMALE_ORE_RE.search(fact)):
            if persona.gender == "male":
                return f"ああ、{fp}もそう思う。{fact}基本を忘れずに動こうぜ。"
            if persona.gender == "female":
                return f"うん、{fp}もそう意識してるよ。{fact}お互い油断しないでいこうね。"
            return f"はい、{fp}もその点を意識しています。{fact}基本を徹底して動きましょう。"
    return _persona_japanese_fallback(persona, user_query)


def _extract_spoken_from_quoted_narration(body: str) -> tuple[str, bool]:
    """Extract only spoken dialogue spans when mixed with unquoted third-person narration bridges."""
    narration_detected = False
    out = body

    # Strip leading past/narration intro like "「そう言うと、..."
    m_intro = _LEADING_NARRATION_INTRO_RE.match(out)
    if m_intro:
        out = out[m_intro.end() :].strip()
        narration_detected = True

    if "「" in out or "」" in out:
        # Case 1: Multi-quote dialogue with narration bridge:
        # `「seg1」<narration>「seg2」`, `「seg1」<narration>「seg2`, or `seg1」<narration>「seg2`
        bridges = list(re.finditer(r"」([^「」]*)「", out))
        if bridges:
            first_open = out.find("「")
            first_close = out.find("」")
            starts_unopened = first_close != -1 and (first_open == -1 or first_close < first_open)
            has_narration_bridge = starts_unopened or any(
                (not _INLINE_QUOTE_CONNECTOR_RE.match(m.group(1).strip()))
                for m in bridges
            )
            if has_narration_bridge:
                norm = out
                if starts_unopened:
                    norm = "「" + norm
                if norm.rfind("「") > norm.rfind("」"):
                    norm = norm + "」"
                spans = [s.strip() for s in re.findall(r"「([^「」]+)」", norm) if s.strip()]
                if spans:
                    joined_parts: list[str] = []
                    for sp in spans:
                        sp_clean = _LEADING_NARRATION_INTRO_RE.sub("", sp).strip()
                        if not sp_clean:
                            continue
                        if joined_parts and not re.search(r"[。！？!?…、]$", joined_parts[-1]):
                            joined_parts.append("。")
                        joined_parts.append(sp_clean)
                    if joined_parts:
                        return "".join(joined_parts).strip(), True

        # Case 2: Leading quoted speech followed by trailing narration/exposition:
        # `「seg1」と、<any_name>は...` or `「seg1」 この場合...`
        m_lead = re.match(r"^\s*「([^「」]{2,})」(.*)$", out)
        if m_lead:
            spoken = m_lead.group(1).strip()
            tail = m_lead.group(2)
            tail_s = tail.strip()
            if not tail_s:
                out = spoken
            elif tail.startswith((" ", "\u3000")) or re.match(
                r"^(?:と[、,\s]|と(?:彼|彼女|私|俺|僕|あたし|その声|静かに|小さく|優しく|少し|笑|呟|囁|言|答"
                r"|[A-Za-z0-9ァ-ヶ一-龥・ー\-]{1,20}(?:は|が))"
                r"|そう(?:言|呟|笑|答)|その|彼|彼女|静かに|小さく|優しく|少し|この場合)",
                tail_s,
            ):
                return spoken, True

        # Case 3: Third-person narration pattern anywhere in body
        if _THIRD_PERSON_NARRATION_RE.search(out):
            norm = out
            first_open = norm.find("「")
            first_close = norm.find("」")
            if first_close != -1 and (first_open == -1 or first_close < first_open):
                norm = "「" + norm
            if norm.rfind("「") > norm.rfind("」"):
                norm = norm + "」"
            spans = [s.strip() for s in re.findall(r"「([^「」]{2,})」", norm) if s.strip()]
            if spans:
                return "".join(spans).strip(), True

    return out, narration_detected


def _normalize_for_overlap(text: str) -> str:
    return _NORMALIZE_PUNCT_RE.sub("", str(text or "")).lower()


_UNQUOTED_NARRATION_SENT_RE = re.compile(
    r"(?:ながら|そうに|静かに|小さく|優しく|軽く|少し|そっと|目を伏せ|肩をすくめ|視線を|ため息を|苦笑し|微笑み)"
    r"[^。！？!?]{0,24}(?:言う|言った|呟く|呟いた|囁く|囁いた|答える|答えた|笑う|笑った|尋ねる|尋ねた|微笑む|微笑んだ|頷く|頷いた|うなずく)[。！？!?]?$"
)
_STRAY_EN_WORD_RE = re.compile(r"(?<![A-Za-z0-9_/\-])([a-z]{3,14})(?![A-Za-z0-9_/\-])")
_STRAY_EN_PROSE_FALLBACK: dict[str, str] = {
    "war": "戦争",
    "battle": "戦闘",
    "fight": "戦い",
    "home": "故郷",
    "peace": "平和",
    "future": "未来",
    "mission": "任務",
    "sortie": "出撃",
    "enemy": "敵",
    "radio": "ラジオ",
    "news": "ニュース",
    "pilot": "パイロット",
    "sorry": "悪い",
    "thanks": "ありがとう",
}
_POLITE_DRIFT_RE = re.compile(
    r"(?:ごめんなさい|申し訳ありません|ございます|しなければなりません|なりません|ましょう[。！？!?]?$|しなさい[。！？!?]?$|でしょう[。！？!?]?$|ましたね[。！？!?]?$|ますね[。！？!?]?$|ですね[。！？!?]?$|ですよ[。！？!?]?$|ものです[。！？!?]?$|願いです[。！？!?]?$|今宵)"
)
_MALE_FEMININE_END_RE = re.compile(r"(?:ないわ|だわ|あるわ|するわ|いるわ|かしら|なのよ|わよ|わね)[。！？!?]?$")


def _strip_unquoted_narration_sentences(body: str) -> tuple[str, bool]:
    """Drop unquoted third-person stage-direction sentences such as `少し寂しそうに言う。`."""
    sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(body) if s.strip()]
    if not sents:
        return body, False
    kept: list[str] = []
    removed = False
    for s in sents:
        if _UNQUOTED_NARRATION_SENT_RE.search(s):
            removed = True
            continue
        kept.append(s)
    if removed and kept:
        return "".join(kept).strip(), True
    return body, False


def _find_stray_english_words(body: str) -> list[str]:
    """Find stray lowercase English prose words (e.g. `war`, `battle`) mixed into Japanese speech."""
    hits: list[str] = []
    for m in _STRAY_EN_WORD_RE.finditer(body):
        w = m.group(1)
        if w in ("neutral", "happy", "shy", "sad", "annoyed", "surprised", "serious"):
            continue
        hits.append(w)
    return hits


def _is_casual_register_persona(persona: DistilledPersona) -> bool:
    """Return True when the persona expects casual Japanese speech (タメ口) rather than polite です/ます."""
    if getattr(persona, "speech_register", "") == "casual":
        return True
    if getattr(persona, "speech_register", "") == "polite":
        return False
    if persona.gender == "male" and persona.personality_key in ("hothead", "joker", "grim", "default"):
        return True
    if persona.gender == "female" and persona.personality_key in ("hothead", "joker"):
        return True
    return False


def _needs_quality_retry(
    body: str,
    user_query: str,
    persona: DistilledPersona,
    prev_assistant_replies: Sequence[str] = (),
) -> tuple[bool, str]:
    """Detect self-repetition loops, parroting, stray English, register drift, pronoun contamination, or stubs."""
    text = _LEADING_TAG_RE.sub("", str(body or "")).strip()
    query = str(user_query or "").strip()

    # 0. Self-repetition loop guard against prior assistant turns in history
    norm_body = _normalize_for_overlap(text)
    if len(norm_body) >= 6 and prev_assistant_replies:
        g_b_self = {norm_body[i : i + 3] for i in range(len(norm_body) - 2)} if len(norm_body) >= 3 else set()
        for prev_raw in prev_assistant_replies[-4:]:
            prev_clean = _LEADING_TAG_RE.sub("", str(prev_raw or "")).strip()
            norm_prev = _normalize_for_overlap(prev_clean)
            if len(norm_prev) < 6:
                continue
            if norm_body == norm_prev:
                return True, "self_repetition:exact"
            if len(norm_body) >= 10 and len(norm_prev) >= 10 and norm_body[:10] == norm_prev[:10]:
                return True, "self_repetition:prefix"
            if g_b_self and len(norm_prev) >= 3:
                g_p = {norm_prev[i : i + 3] for i in range(len(norm_prev) - 2)}
                denom = min(len(g_b_self), len(g_p))
                if denom > 0 and (len(g_b_self & g_p) / denom) >= 0.45:
                    return True, "self_repetition:trigram_overlap"

    # 0.5 Stray English prose word mixed into Japanese (e.g. "今 war の終わりには")
    if _find_stray_english_words(text):
        return True, "english_word_leak"

    # 0.6 Polite / essay register drift on a clearly casual character (e.g. hothead rival speaking です/ます)
    if _is_casual_register_persona(persona) and _POLITE_DRIFT_RE.search(text):
        return True, "register_drift:polite_on_casual"
    # 0.7 Feminine sentence-ending leak on a male character (e.g. "ないわ。")
    if persona.gender == "male" and _MALE_FEMININE_END_RE.search(text):
        return True, "register_drift:feminine_on_male"

    # 1. Prompt-tail / substring parroting
    norm_query = _normalize_for_overlap(query)
    if len(norm_body) >= 3 and len(norm_query) >= 4:
        if norm_body in norm_query:
            return True, "parroting:substring"
        if len(text) <= 45 and len(norm_body) >= 5 and len(norm_query) >= 5:
            g_b = {norm_body[i : i + 3] for i in range(len(norm_body) - 2)}
            g_q = {norm_query[i : i + 3] for i in range(len(norm_query) - 2)}
            if g_b and (len(g_b & g_q) / len(g_b)) >= 0.50:
                return True, "parroting:trigram_overlap"
        if len(norm_query) >= 5 and len(norm_body) >= 5 and norm_body.endswith(norm_query[-5:]):
            return True, "parroting:prompt_tail"

    # 2. First-person pronoun contamination
    if persona.first_person != "儂" and "儂" in text:
        return True, "pronoun_contamination:washi"
    if (
        persona.gender == "female"
        and persona.first_person not in ("俺", "僕", "ボク")
        and _FEMALE_ORE_RE.search(text)
    ):
        return True, "pronoun_contamination:female_ore"

    # 3. Hostile/adversarial hallucination in friendly/romantic context
    if persona.intimacy_stage >= 1 and _HOSTILE_ENEMY_RE.search(text):
        return True, "hostile_hallucination"

    # 4. Degenerate ultra-short brush-off, evasive trailing-ellipsis stall, or past-tense report stub
    if text == "そう言った。" or text.endswith("そう言った。") or _PAST_REPORT_STUB_RE.search(text):
        return True, "degenerate_stub:past_report"
    if len(text) < 14:
        return True, "degenerate_stub:ultra_short"
    if text.endswith(("…", "...", "……")) and len(text) < 30:
        return True, "degenerate_stub:evasive_ellipsis"

    return False, ""


def _build_quality_retry_hint(reason: str, persona: DistilledPersona, user_query: str = "") -> str:
    fp = persona.first_person or "私"
    sp = persona.second_person or "あなた"
    q_snip = str(user_query or "").strip()[:50]
    if reason.startswith("self_repetition"):
        return (
            f"\n【再生成指示】直前と同じセリフ・同じ言い回しを絶対に繰り返すな。"
            f"相手は今「{q_snip}」と尋ねている。この話題に直接かつ具体的に答える新しいセリフを、"
            f"一人称「{fp}」・呼称「{sp}」で1〜2文（30〜110字）だけ返せ。"
        )
    if reason == "english_word_leak":
        return (
            f"\n【再生成指示】英単語（war 等）を1語も混ぜず、すべて自然な日本語の話し言葉だけで"
            f"「{q_snip}」に1〜2文（30〜100字）で答えろ。"
        )
    if reason.startswith("register_drift"):
        return (
            f"\n【再生成指示】敬語（です・ます・ません・ごめんなさい）や堅苦しい解説口調は絶対禁止。"
            f"必ず一人称「{fp}」・相手「{sp}」の砕けたタメ口（『〜だ』『〜だぜ』『〜だろ』『〜な』）で、"
            f"「{q_snip}」に1〜2文（30〜95字）のセリフだけで答えろ。"
        )
    if reason.startswith("parroting"):
        return (
            f"\n【再生成指示】相手の言葉をオウム返し・復唱せず、あなた自身（一人称「{fp}」）の視点から"
            "具体的な内容で1〜2文（30〜110字）の自然なセリフを返せ。"
        )
    if reason.startswith("pronoun_contamination"):
        return (
            f"\n【再生成指示】「俺」「儂」など誤った一人称を絶対に混ぜず、必ず自分の一人称「{fp}」・"
            f"相手の呼び方「{sp}」で1〜2文（30〜110字）の自然なセリフを返せ。"
        )
    if reason.startswith("hostile_hallucination"):
        return (
            f"\n【再生成指示】相手は敵ではなく大切な仲間・親しい相手である。敵対的な言葉を一切使わず、"
            f"一人称「{fp}」で温かく自然な1〜2文（30〜110字）のセリフを返せ。"
        )
    if reason.startswith("degenerate_stub"):
        return (
            f"\n【再生成指示】短い相槌や『…』で濁して終わらせず、相手の質問「{q_snip}」に対する"
            f"具体的な答え・考えを一人称「{fp}」で1〜2文（35〜100字、句点「。」で完結）の話し言葉で返せ。"
        )
    return (
        f"\n【再生成指示】英語・AIメタ発言・同じ語の繰り返しを一切使わず、必ず一人称「{fp}」の自然な日本語の話し言葉"
        "（1〜2文・30〜110字）だけで返答せよ。"
    )


def sanitize_roleplay_reply(
    raw_text: str,
    *,
    persona: DistilledPersona,
    user_query: str = "",
    max_sentences: int = 3,
    max_chars: int = 210,
) -> tuple[str, dict[str, Any]]:
    """Clean raw model output into pure spoken Japanese (plus optional English `[mood]` tag)."""
    cleaned = strip_think_tags(str(raw_text or "")).strip()

    # Preserve leading English mood tag if present
    extracted_tag: str | None = None
    m_tag = _LEADING_TAG_RE.match(cleaned)
    if m_tag:
        cand_tag = m_tag.group(1).strip().lower()
        cleaned = cleaned[m_tag.end() :].strip()
        if persona.mood_tag_mode and cand_tag in set(persona.allowed_mood_tags):
            extracted_tag = cand_tag

    # Strip code blocks, markdown headings/bullets, bold/italic markers
    cleaned = _MARKDOWN_FENCE_RE.sub("", cleaned)
    cleaned = _MARKDOWN_HEADING_RE.sub("", cleaned)
    cleaned = _MARKDOWN_BULLET_RE.sub("", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")

    # Strip fourth-wall AI meta disclaimers
    fourth_wall_stripped = False
    for pat in _FOURTH_WALL_PATTERNS:
        new_c = pat.sub("", cleaned)
        if new_c != cleaned:
            fourth_wall_stripped = True
            cleaned = new_c

    # Collapse multi-line dumps into single natural spoken line(s)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    # Strip speaker prefix like "Alice: " or "キャラ："
    if lines:
        lines[0] = re.sub(r"^[A-Za-zぁ-んァ-ヶ一-龥0-9・ー]{1,18}\s*[:：]\s*", "", lines[0])
    body = " ".join(lines).strip()
    # Strip stray Unicode replacement characters (U+FFFD) & embedded mid-reply [mood] duplicates
    body = body.replace("\ufffd", "")
    body = re.sub(r"\s*\[(?:neutral|happy|shy|sad|annoyed|surprised|serious)\]\s*", " ", body, flags=re.IGNORECASE).strip()

    # Extract only spoken spans when mixed with third-person narration bridges (BEFORE stripping brackets)
    body, narration_detected = _extract_spoken_from_quoted_narration(body)
    body, unquoted_narr = _strip_unquoted_narration_sentences(body)
    if unquoted_narr:
        narration_detected = True

    # Strip outer ASCII quotes and all remaining stray/unmatched Japanese quotation brackets
    if len(body) >= 4 and body[0] == '"' and body[-1] == '"':
        body = body[1:-1].strip()
    body = body.replace("「", "").replace("」", "").strip()

    # Deterministic cleanup of stray lowercase English prose words (e.g. "今 war の終わりには")
    for en_w, ja_w in _STRAY_EN_PROSE_FALLBACK.items():
        if re.search(rf"(?<![A-Za-z0-9_/\-]){re.escape(en_w)}(?![A-Za-z0-9_/\-])", body):
            body = re.sub(rf"\s*(?<![A-Za-z0-9_/\-]){re.escape(en_w)}(?![A-Za-z0-9_/\-])\s*", ja_w, body)

    # CJK purity audit & deterministic scrub
    cjk_before = audit_cjk_purity(body, target_lang="ja")
    cjk_scrubbed = False
    if (not cjk_before.clean) or any(ch in _SC_TO_JA_FALLBACK for ch in body):
        body = _scrub_simplified_cn_deterministic(body)
        cjk_scrubbed = True
    cjk_after = audit_cjk_purity(body, target_lang="ja")

    # Detect & trim stuttering repetition loops (e.g. "ちょっと、ちょっと、ちょっと...")
    rep_loop_detected = False
    m_rep = _REPETITION_LOOP_RE.search(body)
    if m_rep:
        rep_loop_detected = True
        prefix = body[: m_rep.start()].rstrip("、, ・.…")
        if len(prefix) >= 12:
            body = prefix + "。"
        else:
            body = _REPETITION_LOOP_RE.sub(r"\1", body)

    # English drift check
    en_drift = _has_english_drift(body)
    fallback_used = False
    if (not body) or len(body) < 2:
        body = _persona_japanese_fallback(persona, user_query)
        fallback_used = True
        en_drift = False

    # Cap to UI-safe 1-3 complete sentences and drop incomplete trailing fragments
    sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(body) if s.strip()]
    if len(sents) > 1 and not re.search(r"[。！？!?…]$", sents[-1]):
        sents = sents[:-1]
    if len(sents) > max_sentences:
        sents = sents[:max_sentences]
    body = "".join(sents)
    if len(body) > max_chars:
        trimmed = ""
        for s in sents:
            if len(trimmed) + len(s) <= max_chars:
                trimmed += s
            else:
                break
        body = trimmed if len(trimmed) >= 18 else (body[: max_chars - 1].rstrip("、, ") + "。")
    if body and not re.search(r"[。！？!?…]$", body):
        body = body.rstrip("、, ") + "。"

    # Re-attach English mood tag if mood_tag_mode is enabled
    final_tag: str | None = None
    if persona.mood_tag_mode:
        final_tag = extracted_tag or _pick_default_mood_tag(persona, body)
        final_text = f"[{final_tag}] {body}"
    else:
        final_text = body

    meta = {
        "cjk_clean": bool(cjk_after.clean),
        "cjk_initial_hits": int(cjk_before.simplified_cn_hits),
        "cjk_final_hits": int(cjk_after.simplified_cn_hits),
        "cjk_scrubbed": cjk_scrubbed,
        "fourth_wall_stripped": fourth_wall_stripped,
        "repetition_loop_detected": rep_loop_detected,
        "narration_detected": narration_detected,
        "english_drift_detected": en_drift,
        "fallback_used": fallback_used,
        "mood_tag": final_tag,
        "reply_chars": len(final_text),
    }
    return final_text, meta


# ---------------------------------------------------------------------------
# RoleplayWorldEngine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoleplayTurnResult:
    reply_text: str
    mod_id: str
    is_test_probe: bool
    persona: DistilledPersona | None
    lore_chunk_ids: tuple[str, ...]
    lore_lookup_ms: float
    turn_wall_ms: float
    ttft_ms: float
    tpot_ms: float
    throughput_tok_s: float
    tokens_generated: int
    sanitize_meta: dict[str, Any]
    retried_for_purity: bool = False


class RoleplayWorldEngine:
    """Orchestrates `< 0.5 ms` PersonaBridge + `< 2 ms` L2 Lore + 1-pass Japanese dialogue."""

    def __init__(self) -> None:
        self._bridge = PersonaBridge()
        self._rules_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def _get_rules_cached(self, mod_dir: Path | None, manifest: Mapping[str, Any] | None) -> dict[str, Any]:
        if mod_dir is None:
            return {}
        key = str(Path(mod_dir).resolve())
        pr_file = Path(mod_dir) / "persona_rules.json"
        mtime = pr_file.stat().st_mtime if pr_file.is_file() else -1.0
        cached = self._rules_cache.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        rules = load_persona_rules(mod_dir, manifest=manifest)
        self._rules_cache[key] = (mtime, rules)
        return rules

    @staticmethod
    def retrieve_background_lore(
        *,
        user_query: str,
        persona: DistilledPersona,
        dbs: Sequence[SlimHybridDB],
        target_mod_id: str,
        max_chunks: int = 3,
        max_chars: int = 450,
    ) -> tuple[list[str], list[str], float]:
        """Retrieve `top 2-3` concise background world chunks (`<= 450` chars) in `< 2 ms`."""
        t0 = time.perf_counter()
        if not dbs:
            return [], [], 0.0

        # Search strictly from `user_query` (without appending generic `role_label`) and require
        # at least one real content-token overlap so casual greetings never pull unrelated lore.
        q_clean = user_query.strip()
        if not q_clean:
            return [], [], round((time.perf_counter() - t0) * 1000.0, 3)

        # Extract meaningful 2+ char CJK/ASCII content tokens from user_query (100% game-agnostic)
        q_tokens = [
            tok.lower()
            for tok in re.findall(r"[A-Za-z0-9\-]{3,}|[ァ-ヶー]{2,}|[一-龥]{2,}", q_clean)
            if tok not in ("調子", "本当", "今夜", "今日", "明日", "昨日", "最近", "元気", "大丈夫", "気持ち")
        ]
        if not q_tokens:
            return [], [], round((time.perf_counter() - t0) * 1000.0, 3)

        # Prioritize the active roleplay_world DB first
        ordered_dbs = sorted(dbs, key=lambda d: (0 if d.mod_id == target_mod_id else 1))
        search_terms = q_clean
        q_vec = HashedCharNgramEncoder256()(search_terms[:32], search_terms) if search_terms else None

        snippets: list[str] = []
        chunk_ids: list[str] = []
        seen_ids: set[str] = set()
        used_chars = 0

        for db in ordered_dbs:
            if db.mod_id != target_mod_id and len(snippets) >= 2:
                break
            if not db.has_chunks():
                continue
            try:
                hits = db.search_hybrid(search_terms, query_vec_256=q_vec, top_k=5)
            except Exception:
                hits = []
            # If FTS/hybrid missed on short casual Japanese line, try LIKE on 2-4 char tokens from user_query
            if not hits and user_query.strip():
                toks = [t for t in re.findall(r"[A-Za-z0-9\-]{3,}|[ァ-ヶー]{2,}|[一-龥]{2,}", user_query) if len(t) >= 2][:4]
                for tok in toks:
                    try:
                        rows = db.conn.execute(
                            "SELECT chunk_id, title, content FROM chunks WHERE title LIKE ? OR content LIKE ? LIMIT 2",
                            (f"%{tok}%", f"%{tok}%"),
                        ).fetchall()
                        for cid, title, content in rows:
                            if cid not in seen_ids:
                                seen_ids.add(cid)
                                t_str = str(title or "").strip()
                                b_str = re.sub(r"#+\s*", "", re.sub(r"\s+", " ", str(content or "")).strip())
                                if t_str and b_str.startswith(t_str):
                                    b_str = b_str[len(t_str) :].lstrip(" :：-—・\t")
                                compact = f"{t_str}: {b_str}" if t_str else b_str
                                rem = max_chars - used_chars
                                if rem < 40:
                                    break
                                piece = compact[: min(160, rem)].rstrip()
                                snippets.append(piece)
                                chunk_ids.append(str(cid))
                                used_chars += len(piece)
                                if len(snippets) >= max_chunks or used_chars >= max_chars:
                                    break
                    except Exception:
                        continue
                    if len(snippets) >= max_chunks or used_chars >= max_chars:
                        break
                continue

            for hit in hits:
                if hit.chunk_id in seen_ids:
                    continue
                hay_low = f"{hit.title or ''} {hit.content or ''}".lower()
                if not any(tok in hay_low for tok in q_tokens):
                    continue
                seen_ids.add(hit.chunk_id)
                title = str(hit.title or "").strip()
                body = re.sub(r"\s+", " ", str(hit.content or "")).strip()
                # Strip markdown headings & duplicated leading title inside snippet
                body = re.sub(r"#+\s*", "", body)
                if title and body.startswith(title):
                    body = body[len(title) :].lstrip(" :：-—・\t")
                compact = f"{title}: {body}" if title else body
                rem = max_chars - used_chars
                if rem < 40:
                    break
                piece = compact[: min(160, rem)].rstrip()
                snippets.append(piece)
                chunk_ids.append(str(hit.chunk_id))
                used_chars += len(piece)
                if len(snippets) >= max_chunks or used_chars >= max_chars:
                    break
            if len(snippets) >= max_chunks or used_chars >= max_chars:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return snippets, chunk_ids, elapsed_ms

    @staticmethod
    def _build_conversation_window(
        messages: Sequence[Mapping[str, Any]],
        *,
        max_turns: int = 4,
        max_total_chars: int = 420,
    ) -> list[dict[str, str]]:
        """Keep the most recent non-repetitive `user`/`assistant` turns within a compact budget."""
        dialog: list[dict[str, str]] = []
        seen_asst_norms: set[str] = set()
        for m in messages:
            role = str(m.get("role", "")).lower()
            if role not in ("user", "assistant"):
                continue
            txt = extract_message_text(m.get("content")).strip()
            if not txt:
                continue
            if role == "assistant":
                # Drop exact/near-duplicate assistant replies from history so stale echoes cannot poison new turns
                clean_a = _LEADING_TAG_RE.sub("", txt).strip()
                norm_a = _normalize_for_overlap(clean_a)
                if norm_a and norm_a in seen_asst_norms:
                    continue
                if norm_a:
                    seen_asst_norms.add(norm_a)
            dialog.append({"role": role, "content": txt[:200]})
        recent = dialog[-max_turns:]
        # Enforce total char cap from newest backwards
        kept_rev: list[dict[str, str]] = []
        total = 0
        for item in reversed(recent):
            c = item["content"]
            if kept_rev and total + len(c) > max_total_chars:
                break
            kept_rev.append(item)
            total += len(c)
        return list(reversed(kept_rev))

    def _invoke_core(
        self,
        core_adapter: Any,
        *,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        token_callback: Callable[[str], bool] | None,
        persona: DistilledPersona,
        lore_snippets: Sequence[str],
        user_query: str,
    ) -> dict[str, Any]:
        if hasattr(core_adapter, "generate_direct_chat"):
            lora_br = getattr(core_adapter, "lora_bridge", None)
            use_lora_gate = bool(
                lora_br is not None
                and hasattr(lora_br, "has_active_neural_lora")
                and lora_br.has_active_neural_lora()
            )
            out = core_adapter.generate_direct_chat(
                messages=messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                cvec_phase_gate=use_lora_gate,
                token_callback=token_callback,
            )
            if isinstance(out, dict):
                return out
            return {"text": str(out or ""), "ttft_ms": 0.0, "tpot_ms": 0.0, "tokens_generated": 0, "throughput_tok_s": 0.0}
        # Fallback for test mocks that only implement synthesize_with_persona
        txt = core_adapter.synthesize_with_persona(
            user_query=user_query,
            structured_facts=list(lore_snippets) or [persona.distilled_system_ja],
            persona_id=f"roleplay_{persona.gender}",
            mode="SYNTHESIZE",
        )
        return {"text": str(txt or ""), "ttft_ms": 0.0, "tpot_ms": 0.0, "tokens_generated": 0, "throughput_tok_s": 0.0}

    def run_turn(
        self,
        *,
        core_adapter: Any,
        messages: Sequence[Mapping[str, Any]],
        active_mod_id: str,
        mod_dir: Path | None,
        manifest: Mapping[str, Any] | None,
        dbs: Sequence[SlimHybridDB],
        requested_temperature: float | None = None,
        requested_max_tokens: int | None = None,
        token_callback: Callable[[str], bool] | None = None,
    ) -> RoleplayTurnResult:
        """Execute a full single-pass `roleplay_world` turn."""
        t0 = time.perf_counter()

        # 0. Fast-path deterministic connection-test probe (e.g. "Reply with the one word READY.")
        probe_word = detect_connection_test_probe(messages)
        if probe_word is not None:
            return RoleplayTurnResult(
                reply_text=probe_word,
                mod_id=active_mod_id,
                is_test_probe=True,
                persona=None,
                lore_chunk_ids=(),
                lore_lookup_ms=0.0,
                turn_wall_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                ttft_ms=0.0,
                tpot_ms=0.0,
                throughput_tok_s=0.0,
                tokens_generated=1,
                sanitize_meta={"cjk_clean": True, "test_probe": True},
            )

        # 1. Extract system prompt, prior assistant replies, & last user query
        sys_parts: list[str] = []
        prev_assistant_replies: list[str] = []
        last_user = ""
        for m in messages:
            role = str(m.get("role", "")).lower()
            txt = extract_message_text(m.get("content")).strip()
            if not txt:
                continue
            if role == "system":
                sys_parts.append(txt)
            elif role == "assistant":
                prev_assistant_replies.append(txt)
            elif role == "user":
                last_user = txt
        system_text = "\n\n".join(sys_parts)

        # 2. Load persona_rules.json & distill multilingual system prompt -> compact Japanese (< 0.5 ms)
        rules = self._get_rules_cached(mod_dir, manifest)
        persona = self._bridge.distill(system_text, messages, rules=rules)

        # 3. Silent background lore retrieval (< 2 ms, top 2 concise chunks, <= 240 chars)
        lore_snippets, lore_ids, lore_ms = self.retrieve_background_lore(
            user_query=last_user,
            persona=persona,
            dbs=dbs,
            target_mod_id=active_mod_id,
            max_chunks=2,
            max_chars=240,
        )

        sys_prompt = persona.distilled_system_ja
        if lore_snippets:
            lore_block = "\n".join(f"- {s}" for s in lore_snippets)
            sys_prompt += (
                "\n【前提常識（会話に関係ある場合のみ自然に活かすこと）】\n"
                + lore_block
            )

        # 4. Assemble compact message list
        dialog_window = self._build_conversation_window(messages, max_turns=4, max_total_chars=420)
        if not dialog_window:
            dialog_window = [{"role": "user", "content": last_user or "こんにちは"}]
        gen_messages = [{"role": "system", "content": sys_prompt}, *dialog_window]

        # Temperature & token budget (crisp coherent 1.7B Japanese + per-turn rng_seed diversity)
        eff_temp = 0.35 if requested_temperature is None else max(0.0, min(0.75, float(requested_temperature)))
        eff_max_tok = 104 if requested_max_tokens is None else max(48, min(112, int(requested_max_tokens)))

        gen = self._invoke_core(
            core_adapter,
            messages=gen_messages,
            max_new_tokens=eff_max_tok,
            temperature=eff_temp,
            token_callback=token_callback,
            persona=persona,
            lore_snippets=lore_snippets,
            user_query=last_user,
        )
        raw_reply = str(gen.get("text", "") or "")
        reply_text, s_meta = sanitize_roleplay_reply(raw_reply, persona=persona, user_query=last_user)

        # 5. Single automatic retry on purity/quality/self-repetition failure
        retried = False
        needs_q_retry, q_reason = _needs_quality_retry(
            reply_text,
            last_user,
            persona,
            prev_assistant_replies=prev_assistant_replies,
        )
        purity_reason = ""
        if s_meta.get("english_drift_detected"):
            purity_reason = "english_drift"
        elif s_meta.get("fourth_wall_stripped"):
            purity_reason = "fourth_wall"
        elif s_meta.get("repetition_loop_detected"):
            purity_reason = "repetition_loop"
        retry_reason = q_reason or purity_reason

        if retry_reason:
            retry_sys = sys_prompt + _build_quality_retry_hint(retry_reason, persona, user_query=last_user)
            retry_msgs = [
                {"role": "system", "content": retry_sys},
                {"role": "user", "content": last_user or "こんにちは"},
            ]
            gen2 = self._invoke_core(
                core_adapter,
                messages=retry_msgs,
                max_new_tokens=min(120, max(eff_max_tok, 96)),
                temperature=0.50,
                token_callback=token_callback,
                persona=persona,
                lore_snippets=lore_snippets,
                user_query=last_user,
            )
            retried = True
            reply2, s_meta2 = sanitize_roleplay_reply(
                str(gen2.get("text", "") or ""),
                persona=persona,
                user_query=last_user,
            )
            still_q_bad, _still_q_reason = _needs_quality_retry(
                reply2,
                last_user,
                persona,
                prev_assistant_replies=prev_assistant_replies,
            )
            still_bad = bool(
                s_meta2.get("english_drift_detected")
                or s_meta2.get("fourth_wall_stripped")
                or s_meta2.get("repetition_loop_detected")
                or still_q_bad
            )
            if still_bad:
                # Deterministic grounded in-character Japanese fallback
                fb = _synthesize_grounded_fallback(persona, last_user, lore_snippets)
                reply_text, s_meta = sanitize_roleplay_reply(fb, persona=persona, user_query=last_user)
                s_meta["quality_fallback_used"] = True
            else:
                reply_text, s_meta = reply2, s_meta2
            s_meta["quality_retry_reason"] = retry_reason
            s_meta["quality_retry_recovered"] = True
            if purity_reason == "english_drift":
                s_meta["english_drift_recovered"] = True
            gen["tokens_generated"] = int(gen.get("tokens_generated", 0)) + int(gen2.get("tokens_generated", 0))

        wall_ms = (time.perf_counter() - t0) * 1000.0
        return RoleplayTurnResult(
            reply_text=reply_text,
            mod_id=active_mod_id,
            is_test_probe=False,
            persona=persona,
            lore_chunk_ids=tuple(lore_ids),
            lore_lookup_ms=round(lore_ms, 3),
            turn_wall_ms=round(wall_ms, 2),
            ttft_ms=float(gen.get("ttft_ms", 0.0)),
            tpot_ms=float(gen.get("tpot_ms", 0.0)),
            throughput_tok_s=float(gen.get("throughput_tok_s", 0.0)),
            tokens_generated=int(gen.get("tokens_generated", 0)),
            sanitize_meta=s_meta,
            retried_for_purity=retried,
        )
