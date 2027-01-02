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
from poc_a_router.dialogue_bank import (
    DialogueBank,
    DialogueBankRotationState,
    _adapt_lore_fact_to_persona,
    _build_stat_grounded_fallback,
    _classify_persona_tone_bucket,
    _extract_leading_lore_facts,
    _is_combat_stat_query,
    _persona_domain_closer,
    _pick_domain_mood_prefix,
    is_small_core_family,
    load_dialogue_bank,
    resolve_dialogue_bank_spec,
)
from poc_a_router.harness_gateway import extract_message_text
from poc_a_router.openai_core_adapter import strip_think_tags
from poc_a_router.persona_bridge import DistilledPersona, PersonaBridge, load_persona_rules
from poc_a_router.utterance_bridge import (
    UtteranceBridge,
    load_utterance_bridge,
    resolve_utterance_bridge_path,
)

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

RP_SUBROUTE_PROBE = "connection_probe"
RP_SUBROUTE_JSON_PLANNER = "structured_json_planner"
RP_SUBROUTE_DOSSIER = "dossier_generation"
RP_SUBROUTE_APPROACH_MULTIBEAT = "lounge_approach_multibeat"
RP_SUBROUTE_CHAT = "roleplay_chat"

_MULTIBEAT_TAG_SPLIT_RE = re.compile(
    r"(?<!^)(?=\[(?:neutral|happy|shy|sad|annoyed|surprised|serious)\]\s*)",
    re.IGNORECASE,
)
_JSON_FENCE_STRIP_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _match_route_marker_spec(spec: Any, text_low: str) -> bool:
    """Evaluate a data-driven route marker rule (string, list of strings/dicts, or {any_of, all_of})."""
    if not spec or not text_low:
        return False
    if isinstance(spec, str):
        tok = spec.strip().lower()
        return bool(tok and tok in text_low)
    if isinstance(spec, Mapping):
        all_of = spec.get("all_of")
        any_of = spec.get("any_of")
        ok = True
        if isinstance(all_of, Sequence) and not isinstance(all_of, (str, bytes)):
            ok = all(str(s).strip().lower() in text_low for s in all_of if str(s).strip())
        if ok and isinstance(any_of, Sequence) and not isinstance(any_of, (str, bytes)):
            ok = any(str(s).strip().lower() in text_low for s in any_of if str(s).strip())
        return ok and bool(all_of or any_of)
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        return any(_match_route_marker_spec(item, text_low) for item in spec)
    return False


def detect_roleplay_subroute(
    messages: Sequence[Mapping[str, Any]],
    system_text: str = "",
    rules: Mapping[str, Any] | None = None,
) -> str:
    """Classify a `roleplay_world` request into one of the 5 deterministic routes (game-agnostic + data-driven)."""
    # Route 1: Deterministic connection-test probe
    if detect_connection_test_probe(messages) is not None:
        return RP_SUBROUTE_PROBE

    sys_parts: list[str] = [system_text] if system_text else []
    user_parts: list[str] = []
    for m in messages:
        role = str(m.get("role", "")).lower()
        txt = extract_message_text(m.get("content")).strip()
        if not txt:
            continue
        if role == "system" and not system_text:
            sys_parts.append(txt)
        elif role == "user":
            user_parts.append(txt)

    sys_joined = "\n\n".join(sys_parts)
    sys_low = sys_joined.lower()
    user_low = "\n\n".join(user_parts).lower()
    combined_low = f"{sys_low}\n\n{user_low}".strip()
    route_markers = (rules or {}).get("route_markers") if isinstance(rules, Mapping) else None
    rm = route_markers if isinstance(route_markers, Mapping) else {}

    # Route 2: Structured JSON planner bypass
    generic_json_planner = (
        ("return only one complete valid" in combined_low and "json" in combined_low)
        or (
            any(
                sig in combined_low
                for sig in (
                    "return only valid json",
                    "output only valid json",
                    "return only a valid json",
                    "only one complete valid",
                )
            )
            and "json" in combined_low
            and any(k in combined_low for k in ("plan", "schema", "objectives", "groups", "format:"))
        )
    )
    if generic_json_planner or _match_route_marker_spec(rm.get("json_planner"), combined_low):
        return RP_SUBROUTE_JSON_PLANNER

    # Route 3: Character dossier / background generation bypass (must NOT contain active chat headers)
    has_active_chat_header = (
        "who you are (your own dossier" in combined_low
        or "who you are:" in sys_low
        or "あなたの人物情報" in sys_low
        or "あなたの人物設定" in sys_low
        or "scene direction" in sys_low
        or "scene direction (" in combined_low
        or "シーン指示" in sys_low
    )
    if not has_active_chat_header:
        generic_dossier = (
            "dossier" in combined_low
            and any(
                sig in combined_low
                for sig in (
                    "write a",
                    "write the",
                    "second person",
                    "second-person",
                    "character profile",
                    "character background",
                    "plain text",
                    "400 characters",
                    "you are",
                )
            )
        )
        if generic_dossier or _match_route_marker_spec(rm.get("dossier_generation"), combined_low):
            return RP_SUBROUTE_DOSSIER

    # Route 4: Lounge autonomous approach multi-beat (1-2 lines, each with leading [mood] tag)
    has_scene_dir = ("scene direction" in sys_low) or ("シーン指示" in sys_low)
    generic_multibeat = has_scene_dir and (
        "write 1 or 2 short beats" in sys_low
        or "each beat on its own line" in sys_low
        or "short beats" in sys_low
        or "各フレーズは改行で分け" in sys_low
    )
    if generic_multibeat or (has_scene_dir and _match_route_marker_spec(rm.get("lounge_approach_multibeat"), sys_low)):
        return RP_SUBROUTE_APPROACH_MULTIBEAT

    # Route 5: Standard roleplay chat (including client censor first-draft regeneration)
    return RP_SUBROUTE_CHAT


def _strip_json_code_fences(raw_text: str) -> str:
    """Strip think tags & Markdown fences and extract the outermost valid JSON object/array if present."""
    cleaned = strip_think_tags(str(raw_text or "")).strip()
    cleaned = _JSON_FENCE_STRIP_RE.sub("", cleaned).strip()
    # Extract first balanced JSON object if surrounded by stray prose
    import json as _json

    try:
        _json.loads(cleaned)
        return cleaned
    except Exception:
        pass
    s_idx = cleaned.find("{")
    e_idx = cleaned.rfind("}")
    if s_idx != -1 and e_idx > s_idx:
        cand = cleaned[s_idx : e_idx + 1].strip()
        try:
            _json.loads(cand)
            return cand
        except Exception:
            return cand
    return cleaned


def _complete_required_json_plan(
    parsed_obj: dict[str, Any],
    prompt_text: str,
) -> tuple[dict[str, Any], list[str]]:
    """Fill missing required top-level schema keys declared in the prompt (100% generic & IP-neutral)."""
    out = dict(parsed_obj)
    completed: list[str] = []
    pt = str(prompt_text or "")

    # 1. `format` literal (e.g. `format:'schema.v1'`)
    if not out.get("format"):
        m_fmt = re.search(r"\bformat\s*:\s*['\"]([A-Za-z0-9._\-]+)['\"]", pt)
        if m_fmt:
            out["format"] = m_fmt.group(1)
            completed.append("format")

    # 2. `title` hint (e.g. `titled 'Ridge Hold'`)
    if not out.get("title"):
        m_title = re.search(r"\btitled\s+['\"]([^'\"]{2,64})['\"]", pt, re.IGNORECASE)
        if m_title:
            out["title"] = m_title.group(1).strip()
            completed.append("title")

    # 3. `map` hint (e.g. `on map 'valley_01'`)
    if not out.get("map"):
        m_map = re.search(r"\bmap\s+['\"]([A-Za-z0-9._\-]{2,48})['\"]", pt, re.IGNORECASE)
        if m_map:
            out["map"] = m_map.group(1).strip()
            completed.append("map")

    # 4. `seed` literal (e.g. `seed:42`)
    if "seed" not in out or out.get("seed") is None:
        m_seed = re.search(r"\bseed\s*:\s*(-?\d+)", pt)
        if m_seed:
            out["seed"] = int(m_seed.group(1))
            completed.append("seed")

    # 5. Collect primary group IDs for `start.takeover` synthesis
    first_group_id = ""
    groups_val = out.get("groups")
    if isinstance(groups_val, list):
        for g in groups_val:
            if isinstance(g, Mapping):
                for gk in ("id", "name", "group_id", "callsign"):
                    gv = str(g.get(gk) or "").strip()
                    if gv:
                        first_group_id = gv
                        break
            elif isinstance(g, str) and g.strip():
                first_group_id = g.strip()
            if first_group_id:
                break
    if not first_group_id:
        m_grp = re.search(r"\bgroup\s+['\"]([A-Za-z0-9._\-]{1,32})['\"]", pt, re.IGNORECASE)
        if m_grp:
            first_group_id = m_grp.group(1).strip()

    # 6. `start` object (e.g. `start:{view:'spectator',takeover:['alpha']}`)
    m_start_spec = re.search(r"\bstart\s*:\s*\{([^}]{0,220})\}", pt)
    if m_start_spec or re.search(r"\bstart\b\s*:", pt):
        cur_start = out.get("start")
        spec_body = m_start_spec.group(1) if m_start_spec else ""
        if not isinstance(cur_start, Mapping) or not cur_start:
            m_view = re.search(r"\bview\s*:\s*['\"]([A-Za-z0-9._\-]+)['\"]", spec_body)
            view_val = m_view.group(1) if m_view else "spectator"
            m_to = re.search(r"\btakeover\s*:\s*\[\s*['\"]([A-Za-z0-9._\-]+)['\"]", spec_body)
            to_id = first_group_id or (m_to.group(1) if m_to else "alpha")
            out["start"] = {"view": view_val, "takeover": [to_id]}
            completed.append("start")
        else:
            st_copy = dict(cur_start)
            changed = False
            if "view" not in st_copy or not st_copy.get("view"):
                m_view = re.search(r"\bview\s*:\s*['\"]([A-Za-z0-9._\-]+)['\"]", spec_body)
                st_copy["view"] = m_view.group(1) if m_view else "spectator"
                changed = True
            if "takeover" not in st_copy or not isinstance(st_copy.get("takeover"), list) or not st_copy.get("takeover"):
                m_to = re.search(r"\btakeover\s*:\s*\[\s*['\"]([A-Za-z0-9._\-]+)['\"]", spec_body)
                to_id = first_group_id or (m_to.group(1) if m_to else "alpha")
                st_copy["takeover"] = [to_id]
                changed = True
            if changed:
                out["start"] = st_copy
                completed.append("start")

    # 7. `objectives` list (populate when missing or empty while prompt requests >= 1 objective)
    wants_objectives_key = bool(re.search(r"\bobjectives\b", pt, re.IGNORECASE))
    m_obj_cnt = re.search(r"\b([1-9]\d*)\s+objectives?\b", pt, re.IGNORECASE)
    wants_nonempty_obj = bool(m_obj_cnt)
    cur_objs = out.get("objectives")
    if wants_objectives_key:
        if not isinstance(cur_objs, list):
            cur_objs = []
        if len(cur_objs) == 0 and wants_nonempty_obj:
            obj_title = str(out.get("title") or "Primary Objective").strip()
            default_obj: dict[str, Any] = {
                "id": "obj_1",
                "type": "hold",
                "description": obj_title,
            }
            if first_group_id:
                default_obj["group"] = first_group_id
            out["objectives"] = [default_obj]
            completed.append("objectives")
        elif "objectives" not in out:
            out["objectives"] = cur_objs
            completed.append("objectives")

    return out, completed


_DOSSIER_SUBJECT_RE = re.compile(
    r"\b((?:(?:1st|2nd|3rd|First|Second)\s+Lt\.?|Captain|Capt\.?|Colonel|Col\.?|Major|Sgt\.?|Sergeant|Cadet|Ensign|Lt\.?)\s+"
    r"[A-Z][A-Za-z'\-]{1,20}(?:\s+[A-Z][A-Za-z'\-]{1,20})?)\b"
)
_DOSSIER_CALLSIGN_RE = re.compile(r"\bcallsign\s+([A-Z0-9'\-]{2,20})\b", re.IGNORECASE)
_DOSSIER_FROM_RE = re.compile(r"\bfrom\s+([A-Z][A-Za-z'\-]{2,24})\b")
_DOSSIER_AGE_RE = re.compile(r"\b(\d{2})-year-old\b", re.IGNORECASE)
_DOSSIER_MENTOR_DRIFT_RE = re.compile(
    r"\b(?:assigned\s+to\s+the\s+service\s+of|becoming\s+(?:his|her)\s+mentor|"
    r"(?:his|her)\s+mentor|your\s+time\s+as\s+(?:his|her)\s+mentor|"
    r"you\s+must\s+learn\s+to\s+read\s+(?:him|her)|"
    r"what\s+makes\s+[A-Z][a-z]+\s+tick)\b",
    re.IGNORECASE,
)


def _extract_dossier_subject(prompt_text: str) -> tuple[str, str, str, str, str]:
    """Extract `(rank_and_name, given_name, callsign, origin, age)` from a dossier prompt."""
    pt = str(prompt_text or "")
    m_sub = _DOSSIER_SUBJECT_RE.search(pt)
    full_name = m_sub.group(1).strip() if m_sub else ""
    given = ""
    if full_name:
        # Remove rank tokens to find the given name
        no_rank = re.sub(
            r"^(?:(?:1st|2nd|3rd|First|Second)\s+Lt\.?|Captain|Capt\.?|Colonel|Col\.?|Major|Sgt\.?|Sergeant|Cadet|Ensign|Lt\.?)\s+",
            "",
            full_name,
            flags=re.IGNORECASE,
        ).strip()
        parts = [p for p in no_rank.split() if p]
        given = parts[0] if parts else ""
    m_cs = _DOSSIER_CALLSIGN_RE.search(pt)
    callsign = m_cs.group(1).strip() if m_cs else ""
    m_from = _DOSSIER_FROM_RE.search(pt)
    origin = m_from.group(1).strip() if m_from else ""
    m_age = _DOSSIER_AGE_RE.search(pt)
    age = m_age.group(1).strip() if m_age else ""
    return full_name, given, callsign, origin, age


def _has_dossier_third_person_drift(dossier_text: str, subject_given: str) -> bool:
    """Detect mentor-POV or third-person drift in a second-person character dossier."""
    txt = str(dossier_text or "").strip()
    if not txt:
        return True
    head = txt[:900]
    if _DOSSIER_MENTOR_DRIFT_RE.search(txt):
        return True
    if subject_given:
        pat_sub = re.compile(
            rf"\b{re.escape(subject_given)}\s+(?:is|was|has|had|grew|keeps|speaks|moves|carries|rarely)\b",
            re.IGNORECASE,
        )
        if pat_sub.search(head):
            return True
    # Count third-person singular pronouns in the opening 900 chars vs second-person
    third_hits = len(re.findall(r"\b(?:He|She|His|Her)\s+(?:is|was|has|had|voice|eyes|manner|nature|calm)\b", head))
    you_hits = len(re.findall(r"\b(?:You|Your|You're|You've)\b", head))
    if third_hits >= 2:
        return True
    if you_hits == 0:
        return True
    if not re.match(r"^\s*You\b", txt):
        return True
    return False


def _repair_dossier_second_person_pov(
    prompt_text: str,
    subject_full: str,
    callsign: str,
    origin: str,
    age: str,
) -> str:
    """Deterministic second-person subject-POV fallback dossier (>= 650 chars) if LLM persists in mentor POV."""
    who = subject_full or "a newly assigned officer"
    cs_clause = f", callsign {callsign}," if callsign else ""
    age_clause = f" At {age} years old, you" if age else " You"
    orig_clause = (
        f" Growing up in {origin} taught you to stay calm when everyone else starts rushing, and you still carry that quiet steadiness into every ready room."
        if origin
        else " Your upbringing taught you to stay calm when everyone else starts rushing, and you still carry that quiet steadiness into every ready room."
    )
    m_pers = re.search(r"Personality\s*:\s*([^.\n]+)", prompt_text, re.IGNORECASE)
    pers_clause = (
        f" Others quickly notice that you are {m_pers.group(1).strip().rstrip('.')}."
        if m_pers
        else " Others quickly notice your steady, observant temperament and quiet reliability."
    )
    m_voice = re.search(r"Voice\s*:\s*([^.\n]+)", prompt_text, re.IGNORECASE)
    voice_clause = (
        f" You speak in a {m_voice.group(1).strip().rstrip('.')} manner, preferring concise remarks over loud speeches."
        if m_voice
        else " You speak in a calm, understated manner, preferring concise remarks over loud speeches."
    )
    paras = [
        f"You are {who}{cs_clause} newly assigned to the frontline unit.{age_clause} take pride in keeping your head clear before anyone else even finishes their pre-flight checks.{orig_clause}",
        f"{pers_clause.strip()}{voice_clause} When rookies tighten up before a briefing, you check their gear and walk them through the basics without making a show of it. You remember names, habits, and small warnings that louder officers miss.",
        "Off duty, you keep your notes orderly and spend quiet evenings listening rather than boasting. You rarely open up about your past unless someone earns your trust, measuring people by whether they keep their word under pressure and bring their wingmates home alive.",
    ]
    return "\n\n".join(paras)


def _clean_dossier_text(raw_text: str) -> str:
    """Clean a generated second-person character dossier while preserving multi-sentence prose."""
    cleaned = strip_think_tags(str(raw_text or "")).strip()
    cleaned = _MARKDOWN_FENCE_RE.sub("", cleaned)
    cleaned = _MARKDOWN_HEADING_RE.sub("", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    # Remove any accidental leading [mood] tag
    cleaned = _LEADING_TAG_RE.sub("", cleaned).strip()
    # Normalize excessive blank lines
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n+", cleaned) if p.strip()]
    out = "\n\n".join(paras)
    if len(out) > 4500:
        cut = out[:4500]
        last_stop = max(cut.rfind("."), cut.rfind("。"), cut.rfind("!"), cut.rfind("?"))
        out = cut[: last_stop + 1].strip() if last_stop >= 450 else cut.strip()
    return out


def _pad_dossier_if_short(text: str, prompt_text: str, min_chars: int = 450) -> str:
    """Deterministic safety pad ONLY if both generation passes still fell below client minimum."""
    out = text.strip()
    if len(out) >= min_chars:
        return out
    additions = [
        "You keep your gear checked before every shift and prefer quiet routines over loud boasts when the ready room fills up.",
        "You remember the people who taught you how to stay calm under pressure, and you measure trust by who keeps their word when things go wrong.",
        "Even when fatigue settles in after a hard day, you make time to check on your squadmates and keep your personal notes orderly so nothing important gets overlooked.",
        "You rarely talk at length about your past unless someone asks directly, preferring practical habits, dry humor, and steady focus on getting everyone home alive.",
    ]
    for extra in additions:
        if len(out) >= min_chars:
            break
        out = f"{out}\n\n{extra}" if out else extra
    return out[:4500].strip()

_FOURTH_WALL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:私は|わたしは)?(?:AI|ＡＩ|人工知能|言語モデル|アシスタント)として[^。！？\n]*[。！？]?", re.IGNORECASE),
    re.compile(r"(?:私は|わたしは)?(?:AI|ＡＩ|言語モデル)なので[^。！？\n]*[。！？]?", re.IGNORECASE),
    re.compile(
        r"(?:私は|わたしは|私だって|俺は|俺だって|僕は|あたしは|こっちは)?(?:生身の)?(?:人間じゃない|人間ではない|人間ではありません)[^。！？\n]*[。！？]?"
    ),
    re.compile(
        r"(?:私は|わたしは|俺は|僕は|あたしは)(?:ただの)?(?:AI|ＡＩ|人工知能|プログラム|ボット|チャットボット|機械|システム)(?:だ|だよ|だね|なんだ|です|ですよ|だけど|だが|だから|なので|って|じゃないか)?[^。！？\n]*[。！？]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:AI|ＡＩ|人工知能|プログラム|ボット|システム)(?:だから|なので|なんだから|にすぎない|に過ぎない)[^。！？\n]*[。！？]?",
        re.IGNORECASE,
    ),
    re.compile(r"(?:システムプロンプト|学習データ|OpenAI)[^。！？\n]*[。！？]?", re.IGNORECASE),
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
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*|(?<=…)(?!…)\s+")
_REPETITION_LOOP_RE = re.compile(r"(.{2,14}?)(?:[、,\s…・]?\1){3,}")
_THIRD_PERSON_NARRATION_RE = re.compile(
    r"」\s*と[、,]?\s*(?:その声|彼|彼女|私|静かに|小さく|優しく|[A-Za-z0-9ぁ-んァ-ヶ一-龥・ー\-]{1,20}(?:は|が))"
)
_INLINE_QUOTE_CONNECTOR_RE = re.compile(r"^(?:と|や|か|とか|より|から|まで|って|の|に|を|は|が|も|、|・|や、|と、)$")
_LEADING_NARRATION_INTRO_RE = re.compile(
    r"^(?:「)?そう(?:言うと|言って|呟くと|呟いて|答えると|答えて)[、,\s]+"
)
_NORMALIZE_PUNCT_RE = re.compile(r"[\s\u3000、。，．！？!?…・「」『』()（）\[\]\"'：:;；,.~〜]+")
_FEMALE_ORE_RE = re.compile(r"(?:俺|僕|儂)(?:は|が|の|も|に|を|だ|で|たち|ら|っち)")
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
    "\u8bdd": "話",  # hua
    "\u8c22": "謝",  # xie
    "\u95f4": "間",  # jian
    "\u5f00": "開",  # kai
    "\u8fde": "連",  # lian
    "\u9009": "選",  # xuan
    "\u6218": "戦",  # zhan
    "\u89c9": "覚",  # jue
    "\u6837": "様",  # yang
    "\u867d": "雖",  # sui
    "\u5934": "頭",  # tou
    "\u957f": "長",  # chang
    "\u95e8": "門",  # men
    "\u98de": "飛",  # fei
    "\u542c": "聴",  # ting
    "\u89c1": "見",  # jian
    "\u51fb": "撃",  # ji
    "\u7ea7": "級",  # ji
    "\u7ec4": "組",  # zu
    "\u8bad": "訓",  # xun
    "\u7ec3": "練",  # lian
    "\u8ba1": "計",  # ji
    "\u79cd": "種",  # zhong
    "\u7c7b": "類",  # lei
    "\u5f39": "弾",  # dan
    "\u836f": "薬",  # yao
    "\u80dc": "勝",  # sheng
    "\u7b80": "簡",  # jian
    "\u5355": "単",  # dan
    "\u590d": "複",  # fu
    "\u8f7b": "軽",  # qing
    "\u8fdc": "遠",  # yuan
    "\u96be": "難",  # nan
    "\u65e0": "無",  # wu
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
    ("\u673a\u5185", "機内"),
    ("\u673a\u4f53", "機体"),
    ("\u673a\u5668", "機器"),
    ("\u673a\u4f1a", "機会"),
    ("\u673a\u80fd", "機能"),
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


def _scrub_simplified_cn_with_audit(text: str) -> tuple[str, Any]:
    out = text
    for calque, repl in _CALQUE_TO_JA_FALLBACK:
        if calque in out:
            out = out.replace(calque, repl)
    if any(ch in _SC_TO_JA_FALLBACK for ch in out):
        out = "".join(_SC_TO_JA_FALLBACK.get(ch, ch) for ch in out)
    # Audit BEFORE deleting unmapped Simplified-CN codepoints so `run_turn` can trigger a clean retry
    rep = audit_cjk_purity(out, target_lang="ja")
    if not rep.clean and rep.matched_chars:
        bad = set(rep.matched_chars)
        out = "".join(ch for ch in out if ch not in bad)
    return out, rep


def _scrub_simplified_cn_deterministic(text: str) -> str:
    out, _rep = _scrub_simplified_cn_with_audit(text)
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


def _is_dossier_personal_query(user_query: str, dossier_digest_ja: str) -> bool:
    """Return True if `dossier_digest_ja` is present and `user_query` asks about tastes/origin/specialty/role."""
    if not str(dossier_digest_ja or "").strip():
        return False
    q = str(user_query or "").strip().lower()
    if not q:
        return False
    return any(
        kw in q
        for kw in (
            "コーヒー", "お茶", "飲み物", "好み", "好き", "苦手", "食べ", "料理",
            "故郷", "出身", "思い出", "得意", "役割", "戦い方", "援護", "遠距離",
            "近接", "白兵", "長刀", "剣", "頼んでいい", "任せ", "経歴", "特技",
        )
    )


def _synthesize_dossier_grounded_fallback(persona: DistilledPersona, user_query: str) -> str:
    """Synthesize a register-safe, tone-adapted reply grounded in `persona.dossier_digest_ja` (zero romance on restricted)."""
    dig = str(getattr(persona, "dossier_digest_ja", "") or "").strip()
    if not dig:
        return ""
    fp = persona.first_person or "私"
    bucket = _classify_persona_tone_bucket(persona)
    q = str(user_query or "").strip()
    q_low = q.lower()

    # Parse structured segments from `dossier_digest_ja`
    origin = ""
    m_orig = re.search(r"出身=([^。]+)", dig)
    if m_orig:
        origin = m_orig.group(1).strip()
    features: list[str] = []
    m_feat = re.search(r"経歴・特徴=([^。]+)", dig)
    if m_feat:
        features = [f.strip() for f in m_feat.group(1).split("、") if f.strip()]

    sents: list[str] = []

    # 1. Drink / food preference query
    if any(k in q_low for k in ("コーヒー", "お茶", "飲み物", "一杯")):
        hates_coffee = any("コーヒーが苦手" in f for f in features)
        loves_tea = any("お茶を好む" in f for f in features)
        if hates_coffee and loves_tea:
            if bucket == "polite":
                sents.append(f"{fp}はコーヒーが少し苦手なので、よろしければお茶をいただけますか。")
            elif bucket == "female_stern":
                sents.append(f"{fp}はコーヒーが苦手でな、お茶があるならそっちを頼む。")
            elif bucket == "female_lively":
                sents.append(f"{fp}はコーヒー苦手なんだよね、お茶があるならそっちがいいな！")
            elif bucket == "female_soft":
                sents.append(f"{fp}はコーヒーが苦手なの、もしよければお茶をもらえるかしら。")
            else:
                sents.append(f"{fp}はコーヒーが苦手でな、お茶があるならそっちをもらうよ。")
        elif hates_coffee:
            sents.append(_adapt_lore_fact_to_persona(f"{fp}はコーヒーが苦手だ。", persona))
        elif loves_tea:
            sents.append(_adapt_lore_fact_to_persona(f"{fp}はお茶が好きだ。", persona))

    # 2. Origin / hometown query
    if any(k in q_low for k in ("故郷", "出身", "思い出")) and origin:
        if bucket == "polite":
            sents.append(f"{fp}の出身は{origin}です。懐かしい土地のことは今でもよく思い出しますよ。")
        elif bucket == "female_stern":
            sents.append(f"{fp}の出身は{origin}だ。守るべき故郷があるからこそ、ここを退くわけにはいかん。")
        elif bucket == "female_lively":
            sents.append(f"{fp}は{origin}出身だよ！ 落ち着いたらまた戻りたい場所なんだよね。")
        elif bucket == "female_soft":
            sents.append(f"{fp}の出身は{origin}よ。穏やかな頃の思い出が今でも支えになっているわ。")
        else:
            sents.append(f"{fp}の出身は{origin}だ。守りたい場所があるから、こうして前線に立っている。")

    # 3. Specialty / combat role / support request query
    if any(k in q_low for k in ("得意", "戦い方", "役割", "援護", "遠距離", "近接", "白兵", "長刀", "頼んでいい", "任せ")):
        spec_feats = [
            f
            for f in features
            if any(
                k in f
                for k in ("得意", "射撃", "白兵", "長刀", "機動", "盾", "ミサイル", "索敵", "整備", "剣士", "料理")
            )
        ]
        # Prefer combat/support specialty over cooking when asking about combat/support
        combat_specs = [
            f
            for f in spec_feats
            if any(k in f for k in ("得意", "射撃", "白兵", "長刀", "機動", "盾", "ミサイル", "索敵", "整備", "剣士"))
        ]
        picked_specs = combat_specs[:2] if combat_specs else spec_feats[:2]
        if picked_specs:
            primary_spec = picked_specs[0]
            if re.search(r"[るうくぐすつぬぶむ]$", primary_spec):
                core_fact = f"{primary_spec}。"
            else:
                core_fact = f"{primary_spec}だ。"
            is_support_req = any(k in q_low for k in ("援護", "頼んでいい", "任せ"))
            if is_support_req:
                if bucket == "polite":
                    sents.append(f"はい、お任せください。{fp}は{primary_spec}ですので、次の作戦でもしっかり援護しますよ。")
                elif bucket == "female_stern":
                    sents.append(f"もちろんだ。{fp}は{primary_spec}だからな、次の作戦でも確実に援護してやる。")
                elif bucket == "female_lively":
                    sents.append(f"もちろん任せてよ！ {fp}は{primary_spec}だから、次の作戦でもバッチリ援護するからね！")
                elif bucket == "female_soft":
                    sents.append(f"ええ、任せて。{fp}は{primary_spec}だから、次の作戦でもしっかり援護するわね。")
                else:
                    sents.append(f"ああ、任せろ。{fp}は{primary_spec}だからな、次の作戦でもきっちり援護するぜ。")
            else:
                adapted_spec = _adapt_lore_fact_to_persona(f"{fp}は{core_fact}", persona)
                if bucket == "polite":
                    sents.append(f"{adapted_spec}実戦でもその強みを活かしてお力になりますね。")
                elif bucket == "female_stern":
                    sents.append(f"{adapted_spec}実戦でもその腕で道を切り開くぞ。")
                elif bucket == "female_lively":
                    sents.append(f"{adapted_spec}次の出撃でもバッチリ見せてあげるよ！")
                elif bucket == "female_soft":
                    sents.append(f"{adapted_spec}仲間を支えられるように力を尽くすわね。")
                else:
                    sents.append(f"{adapted_spec}実戦でもこの戦い方で前線を支えるさ。")

    # 4. Fallback if query matched generic personal cue without hitting a specific branch above
    if not sents and features:
        adapted = _adapt_lore_fact_to_persona(f"{fp}は{'、'.join(features[:2])}だ。", persona)
        sents.append(adapted)

    if not sents:
        return ""
    body = "".join(sents[:2])
    if persona.mood_tag_mode:
        allowed = tuple(str(t).lower() for t in (persona.allowed_mood_tags or ()))
        tag = "neutral" if (not allowed or "neutral" in allowed) else allowed[0]
        return f"[{tag}] {body}"
    return body


def _synthesize_grounded_fallback(
    persona: DistilledPersona,
    user_query: str,
    lore_snippets: Sequence[str],
    *,
    domain_focus: bool = False,
) -> str:
    """Synthesize a natural in-character reply grounded in stats, dossier, or `lore_snippets[0]`."""
    if getattr(persona, "relationship_stats_ja", "") and _is_combat_stat_query(user_query):
        stat_fb = _build_stat_grounded_fallback(persona, user_query)
        if stat_fb:
            return stat_fb
    if getattr(persona, "dossier_digest_ja", "") and _is_dossier_personal_query(user_query, persona.dossier_digest_ja):
        dos_fb = _synthesize_dossier_grounded_fallback(persona, user_query)
        if dos_fb:
            return dos_fb
    fp = persona.first_person or "私"
    if lore_snippets and (domain_focus or persona.intimacy_stage <= 1):
        raw = _strip_lore_title_prefix(lore_snippets[0])
        fact = _extract_leading_lore_facts(
            raw,
            max_sentences=2 if domain_focus else 1,
            max_chars=165 if domain_focus else 120,
        )
        if fact and "儂" not in fact and not (persona.gender == "female" and _FEMALE_ORE_RE.search(fact)):
            adapted = _adapt_lore_fact_to_persona(fact, persona)
            if domain_focus:
                tag_prefix = _pick_domain_mood_prefix(persona)
                closer = _persona_domain_closer(persona)
                return f"{tag_prefix}{adapted}{closer}"
            if persona.gender == "male":
                return f"ああ、{fp}もそう思う。{adapted}基本を忘れずに動こうぜ。"
            if persona.gender == "female":
                return f"うん、{fp}もそう意識してるよ。{adapted}お互い油断しないでいこうね。"
            return f"はい、{fp}もその点を意識しています。{adapted}基本を徹底して動きましょう。"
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
    " or ": "か",
}
_POLITE_DRIFT_RE = re.compile(
    r"(?:ごめんなさい|申し訳ありません|ございます|しなければなりません|なりません|今宵"
    r"|(?:しなさい|ものです|願いです)(?:[。！？!?]|$)"
    r"|(?:です|ます|ました|ません|ございます|ましょう|でしょう)(?:よ|ね|よね|わ|か|な|とも)?(?:[。！？!?]|$))"
)
_MALE_FEMININE_END_RE = re.compile(
    r"(?:ないわ|だわ|あるわ|するわ|いるわ|かしら|なのよ|わよ|わね|なの|のよ|だもん|ちゃうわ)[。！？!?]?$"
)
_STERN_COMMANDER_SOFT_FEM_END_RE = re.compile(
    r"(?:なの|だわ|わよ|わね|かしら|なのよ|だもん|ちゃうわ|てるの|いいんだよ|同じだね)[。！？!?]?$"
)
_SOFT_FEMALE_MASCULINE_DRIFT_RE = re.compile(
    r"(?:なんだが|だろう|だぜ|だぞ|だな|しろよ|すんな|ねえぞ|じゃねえ|ちまうぞ)(?:[。！？!?、]|$)"
)
_HALLUCINATION_AND_COINAGE_RE = re.compile(
    r"(?:もう生きていない|生きていないんだ|生き残らないぞ|亡くなることを願|命を取ったら|命を取られるなら|"
    r"誰よりも早く死ぬ|不分か|空砕|後哨点|お前はお前だ|そばかす|そば下|さすがにんびん|さすがにん|"
    r"この機械は機転|話せたい|話せるたい|思えたい|見えたい|知れたい|行けたい|できたい|"
    r"伝わりない|分かれない|わかりない|心が転んで|おまけで壊れて|足が冷えて|一か二本立てて|"
    r"訊[ばびぶべぼ]|問[ばびぶべぼ]|答[ばびぶべぼ]|聞こえてくるな|残された悪臭|"
    r"そばを握|ただいまさらになら|ただいまさらに|地球を飲み干|世界を飲み干|"
    r"実戻|撃ち落てる|撃ち落て|味噌汁みたいに辛い)"
)
_DOMAIN_EVASION_RE = re.compile(
    r"(?:よく分か(?:ら|ん)ないけど|よくわか(?:ら|ん)ないけど|分か(?:ら|ん)ないけど|"
    r"わか(?:ら|ん)ないけど|そんなことより|詳しいことは分か|よく知らないけど)"
)
_DOMAIN_NUMERIC_UNIT_RE = re.compile(
    r"(?:[0-9０-９]+(?:\.[0-9０-９]+)?|[一二三四五六七八九十百]+)"
    r"(?:分間|分|秒間|秒|時間|km/h|km|mm|cm|m|発|門|機|倍|割|%|度)"
)
_DOMAIN_NUMERIC_IDIOMS = frozenset({"十分", "半分", "一度", "二度", "三度", "一割"})
_FW_DIGITS_TRANS = str.maketrans("０１２３４５６７８９．％", "0123456789.%")
_KANJI_NUM_MAP: dict[str, str] = {
    "一": "1", "二": "2", "三": "3", "四": "4", "五": "5",
    "六": "6", "七": "7", "八": "8", "九": "9", "十": "10", "百": "100",
}
_ARABIC_TO_KANJI_MAP: dict[str, str] = {v: k for k, v in _KANJI_NUM_MAP.items()}
_LORE_BLOCK_NEGATION_RE = re.compile(r"(?:弾く|弾かれ|無効|通じない|貫通しない|防ぐ)")
_REPLY_AFFIRM_PENETRATE_RE = re.compile(r"(?:通り抜ける|貫通する)")
_LORE_ANCHOR_TOK_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?(?:[A-Za-z%]+|[分秒時m個発体割回基度]+)|[一-龥]{2,}|[ァ-ヶー]{3,}|[A-Z][A-Z0-9\-]{2,}")
_LORE_ANCHOR_STOPWORDS = frozenset(
    {
        "こと", "もの", "ため", "場合", "必要", "重要", "基本", "定石", "鉄則", "厳禁",
        "可能", "状態", "状況", "方法", "対象", "全体", "周囲", "直後", "同時", "一方",
        "最初", "最後", "普段", "普段は", "通常", "十分", "完全", "絶対", "確実", "無理",
    }
)


def _numeric_expr_variants(expr: str) -> set[str]:
    """Generate normalized variants (full/half-width, kanji/arabic, 分間<->分) for numeric grounding check."""
    base = expr.translate(_FW_DIGITS_TRANS).lower()
    variants: set[str] = {base}
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?|[一二三四五六七八九十百]+)(.+)$", base)
    if m:
        num_s, unit_s = m.group(1), m.group(2)
        num_forms = {num_s}
        if num_s in _KANJI_NUM_MAP:
            num_forms.add(_KANJI_NUM_MAP[num_s])
        if num_s in _ARABIC_TO_KANJI_MAP:
            num_forms.add(_ARABIC_TO_KANJI_MAP[num_s])
        unit_forms = {unit_s}
        if unit_s == "分間":
            unit_forms.add("分")
        elif unit_s == "分":
            unit_forms.add("分間")
        elif unit_s == "秒間":
            unit_forms.add("秒")
        elif unit_s == "秒":
            unit_forms.add("秒間")
        for nf in num_forms:
            for uf in unit_forms:
                variants.add(nf + uf)
    return variants


def _has_ungrounded_domain_numeric(
    text: str,
    user_query: str,
    lore_snippets: Sequence[str],
    extra_context: str = "",
) -> bool:
    """Return True if `text` introduces an explicit numeric+unit value absent from query, L2 lore, and stats."""
    matches = _DOMAIN_NUMERIC_UNIT_RE.findall(text)
    if not matches:
        return False
    ref_norm = (
        str(user_query or "")
        + " "
        + " ".join(str(s or "") for s in lore_snippets)
        + " "
        + str(extra_context or "")
    ).translate(_FW_DIGITS_TRANS).lower()
    for expr in matches:
        if expr in _DOMAIN_NUMERIC_IDIOMS:
            continue
        variants = _numeric_expr_variants(expr)
        if not any(v in ref_norm for v in variants):
            return True
    return False


def _format_lore_snippet(title: str, content: str, max_piece_chars: int = 210) -> str:
    """Format an L2 chunk cleanly: strip markdown heading lines & `doc::` prefix, skip heading-only stubs."""
    t_raw = str(title or "").strip()
    t_short = t_raw.split("::", 1)[-1].strip() if "::" in t_raw else t_raw
    raw_lines = [ln.strip() for ln in str(content or "").splitlines() if ln.strip()]
    body_lines = [ln for ln in raw_lines if not re.match(r"^#+\s*", ln)]
    if not body_lines:
        return ""
    body = re.sub(r"\s+", " ", " ".join(body_lines)).strip()
    for pref in (t_raw, t_short):
        if pref and body.startswith(pref):
            body = body[len(pref) :].lstrip(" :：-—・\t")
    if len(body) < 12:
        return ""
    compact = f"{t_short}: {body}" if t_short else body
    if len(compact) <= max_piece_chars:
        return compact
    cut = compact[:max_piece_chars]
    last_end = max(cut.rfind("。"), cut.rfind("！"), cut.rfind("？"))
    if last_end >= len(t_short) + 18:
        return cut[: last_end + 1].strip()
    return cut.rstrip()


def _strip_lore_title_prefix(raw_snippet: str) -> str:
    raw = str(raw_snippet or "").strip()
    if ": " in raw[:72]:
        title_p, rest = raw.split(": ", 1)
        raw = rest.strip()
        t_short = title_p.split("::", 1)[-1].strip() if "::" in title_p else title_p.strip()
        for pref in (title_p.strip(), t_short):
            if pref and raw.startswith(pref):
                raw = raw[len(pref) :].lstrip(" :：-—・\t")
    return raw


def _extract_primary_lore_fact_and_anchors(
    lore_snippets: Sequence[str],
    user_query: str,
) -> tuple[str, tuple[str, ...]]:
    """Extract the leading factual sentence from `lore_snippets[0]` and novel anchors from `lore_snippets[:2]`."""
    if not lore_snippets:
        return "", ()
    raw0 = _strip_lore_title_prefix(lore_snippets[0])
    m_sent = re.match(r"^([^。！？!?]{10,160}[。！？!?])", raw0)
    fact = m_sent.group(1).strip() if m_sent else raw0[:120].strip()
    anchor_sources = [fact]
    if len(lore_snippets) >= 2:
        raw1 = _strip_lore_title_prefix(lore_snippets[1])
        m_s1 = re.match(r"^([^。！？!?]{10,160}[。！？!?])", raw1)
        anchor_sources.append(m_s1.group(1).strip() if m_s1 else raw1[:120].strip())
    q_low = str(user_query or "").lower()
    novel: list[str] = []
    seen_low: set[str] = set()
    for src_text in anchor_sources:
        for tok in _LORE_ANCHOR_TOK_RE.findall(src_text):
            tl = tok.lower()
            if tok in _LORE_ANCHOR_STOPWORDS or tl in q_low or tl in seen_low:
                continue
            seen_low.add(tl)
            novel.append(tok)
    return fact, tuple(novel[:10])
_DIALECT_AND_TRANSLATION_DRIFT_RE = re.compile(
    r"(?:(?:なんよ|なんや|やねん|やで|やんけ)(?:[。！？!?、]|$)|国際空間|次の回転中)"
)
_NOBLE_COMMAND_DRIFT_RE = re.compile(r"(?:おっしゃいなさい|なさいませ|おっしゃるな|お好きなのか)")
_INTRA_MASCULINE_MARKERS_RE = re.compile(
    r"(?:だぜ|だぞ|なんだぜ|そうさ[、。！!]|苦手だが|好きだが|だが[、。]|なんだよな)"
)
_INTRA_SOFT_FEM_MARKERS_RE = re.compile(
    r"(?:ほしいわ|みたいわ|だわ|あるわ|なのよ|かしら|わよ|わね|てるわ|いるわ|するわ|ないわ|ちゃうわ)(?:[。！？!?、]|$)"
)
_DOSSIER_SELF_DOUBT_RE = re.compile(
    r"(?:本当に必要|必要あるの|必要なのか|必要ですか|自信がない|無理かも|向いてない|リスクが高い"
    r"|(?:お前|あなた|あんた)(?:は|には)[^。]{0,12}(?:苦手なんだろ|好きなんじゃない))"
)
_STRAY_TITLECASE_EN_WORD_RE = re.compile(r"(?<![A-Za-z0-9_/\-])([A-Z][a-z]{2,14})(?![A-Za-z0-9_/\-])")
_STRAY_EN_PHRASE_RE = re.compile(r"(?<![A-Za-z0-9_/\-])([A-Z][a-z]{1,14}(?:\s+[A-Z]?[a-z]{2,14})+)(?![A-Za-z0-9_/\-])")
_MODEL_SERIES_DESIGNATOR_AFTER_RE = re.compile(r"^\s*\d")
_CASUAL_POLITE_OPENER_RE = re.compile(r"^(?:はい|いいえ)[、,\s]+(?:お前|あんた|それは|そんな|私|俺|僕|あたし)?")
_SECOND_PERSON_OMAE_RE = re.compile(r"お前(?:は|が|の|に|を|も|ら|たち|こそ|だけ|だって|なら|と|へ|って)")
_SECOND_PERSON_ANTA_RE = re.compile(r"あんた(?:は|が|の|に|を|も|ら|たち|こそ|だけ|だって|なら|と|へ|って)")
_SECOND_PERSON_ANATA_RE = re.compile(r"あなた(?:は|が|の|に|を|も|たち|こそ|だけ|だって|なら|と|へ|って)")
_SECOND_PERSON_KIMI_RE = re.compile(r"(?:^|[^一-龥ぁ-んァ-ヶ])(?:君|きみ)(?:は|が|の|に|を|も|たち|こそ|だけ|なら|と|へ|って)")


def _has_second_person_mix(text: str, persona: DistilledPersona) -> bool:
    """Detect inconsistent second-person pronoun mixing within one reply (e.g. `お前` + `あなた`)."""
    has_omae = bool(_SECOND_PERSON_OMAE_RE.search(text))
    has_anta = bool(_SECOND_PERSON_ANTA_RE.search(text))
    has_anata = bool(_SECOND_PERSON_ANATA_RE.search(text))
    has_kimi = bool(_SECOND_PERSON_KIMI_RE.search(text))
    used_cnt = int(has_omae) + int(has_anta) + int(has_anata) + int(has_kimi)
    if used_cnt >= 2:
        return True
    sp = (persona.second_person or "").strip()
    if sp == "お前" and has_anata:
        return True
    if sp == "あんた" and (has_anata or has_omae):
        return True
    if sp == "あなた" and (has_omae or has_anta):
        return True
    return False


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


_GENERIC_CONTROLS_ALLOWED_WORDS: frozenset[str] = frozenset(
    {
        "ctrl", "alt", "shift", "space", "tab", "esc", "enter", "mouse", "numpad",
        "coop", "hud", "key", "keys", "json", "vrm", "glb", "save", "chat", "logs",
        "memory", "auto", "mode", "pilot", "squad", "rank", "tree", "point", "points",
    }
)


def _collect_allowed_english_tokens(rules: Mapping[str, Any] | None) -> frozenset[str]:
    """Collect lowercase ASCII tokens allowed in Diegetic Meta / domain replies from generic + pack rules."""
    tokens = set(_GENERIC_CONTROLS_ALLOWED_WORDS)
    if isinstance(rules, (dict, Mapping)):
        for key in ("mechanics_meta_keywords", "domain_focus_keywords"):
            vals = rules.get(key)
            if isinstance(vals, Sequence) and not isinstance(vals, (str, bytes)):
                for v in vals:
                    for m in re.findall(r"[a-z]{3,14}", str(v or "").lower()):
                        tokens.add(m)
    return frozenset(tokens)


def _collect_context_english_tokens(
    user_query: str,
    persona: DistilledPersona | None,
    lore_snippets: Sequence[str] = (),
) -> tuple[frozenset[str], str]:
    """Collect lowercase ASCII word tokens & full lowercase text legitimately present in query/persona/lore."""
    parts: list[str] = [str(user_query or "")]
    if persona is not None:
        parts.append(str(getattr(persona, "character_name", "") or ""))
        parts.append(str(getattr(persona, "player_handle", "") or ""))
    for s in lore_snippets:
        parts.append(str(s or ""))
    joined_low = " ".join(parts).lower()
    toks = frozenset(re.findall(r"[a-z]{2,16}", joined_low))
    return toks, joined_low


def _has_intra_reply_register_clash(text: str, persona: DistilledPersona) -> bool:
    """Detect conflicting spoken-register endings inside a single reply (100% IP-neutral)."""
    tone = str(getattr(persona, "tone_directive", "") or "")
    if _NOBLE_COMMAND_DRIFT_RE.search(text) and not _NOBLE_COMMAND_DRIFT_RE.search(tone):
        return True
    if persona.gender == "male" and _INTRA_SOFT_FEM_MARKERS_RE.search(text):
        return True
    if _INTRA_MASCULINE_MARKERS_RE.search(text) and _INTRA_SOFT_FEM_MARKERS_RE.search(text):
        return True
    return False


def _has_dossier_self_doubt(text: str, user_query: str, persona: DistilledPersona) -> bool:
    """Detect a dossier-backed character questioning or contradicting their own stated combat/support specialty."""
    dig = str(getattr(persona, "dossier_digest_ja", "") or "")
    if not dig or not _is_dossier_personal_query(user_query, dig):
        return False
    q_low = str(user_query or "").lower()
    if any(k in q_low for k in ("援護", "遠距離", "近接", "得意", "戦い方", "役割", "頼んでいい")):
        if _DOSSIER_SELF_DOUBT_RE.search(text):
            return True
    return False


def _find_stray_english_words(
    body: str,
    *,
    allow_controls_tokens: bool = False,
    allowed_tokens: frozenset[str] = frozenset(),
    context_allowed_tokens: frozenset[str] = frozenset(),
    context_text_low: str = "",
) -> list[str]:
    """Find stray lowercase & Title-Case English prose words/phrases mixed into Japanese speech."""
    hits: list[str] = []
    mood_set = ("neutral", "happy", "shy", "sad", "annoyed", "surprised", "serious")
    allowed = (_GENERIC_CONTROLS_ALLOWED_WORDS | allowed_tokens) if allow_controls_tokens else allowed_tokens
    allowed_all = allowed | context_allowed_tokens
    for m in _STRAY_EN_WORD_RE.finditer(body):
        w = m.group(1)
        if w in mood_set or w in allowed_all:
            continue
        hits.append(w)
    for m in _STRAY_TITLECASE_EN_WORD_RE.finditer(body):
        w = m.group(1)
        wl = w.lower()
        if wl in mood_set or wl in allowed_all:
            continue
        # Permit model/series designators immediately followed by a numeral (e.g. `Phase 3`, `Tier 2`, `Flight 2`)
        if _MODEL_SERIES_DESIGNATOR_AFTER_RE.match(body[m.end() :]):
            continue
        if w not in hits:
            hits.append(w)
    if context_text_low or not allow_controls_tokens:
        for m in _STRAY_EN_PHRASE_RE.finditer(body):
            phr = m.group(1).strip()
            phr_low = re.sub(r"\s+", " ", phr).lower()
            if context_text_low and phr_low in context_text_low:
                continue
            words_low = phr_low.split()
            if any(wl not in context_allowed_tokens for wl in words_low):
                if phr not in hits:
                    hits.append(phr)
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
    *,
    domain_focus: bool = False,
    has_lore: bool = False,
    lore_snippets: Sequence[str] = (),
    mechanics_meta: bool = False,
    allowed_english_tokens: frozenset[str] = frozenset(),
    story_lock_forbidden_patterns: Sequence[str] = (),
) -> tuple[bool, str]:
    """Detect self-repetition loops, recent_openings repeats, story-lock breaches, stray English, or register clash."""
    text = _LEADING_TAG_RE.sub("", str(body or "")).strip()
    query = str(user_query or "").strip()

    # 0.0 Declarative Story-Lock forbidden reply pattern guard (prevents anachronistic spoiler fabrication)
    for pat_s in story_lock_forbidden_patterns:
        if not pat_s:
            continue
        try:
            if re.search(pat_s, text, re.IGNORECASE):
                return True, "story_lock_violation"
        except re.error:
            continue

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

    # 0.1 Stage-33 Cross-session `recent_openings` anti-repetition check
    recent_openings = getattr(persona, "recent_openings", ()) or ()
    if len(norm_body) >= 6 and recent_openings:
        head_norm = norm_body[:24]
        g_head = {head_norm[i : i + 3] for i in range(len(head_norm) - 2)} if len(head_norm) >= 3 else set()
        for op_raw in recent_openings:
            op_clean = _LEADING_TAG_RE.sub("", str(op_raw or "")).strip()
            norm_op = _normalize_for_overlap(op_clean)
            if len(norm_op) < 5:
                continue
            pref_len = min(8, len(norm_op), len(norm_body))
            if pref_len >= 5 and norm_body[:pref_len] == norm_op[:pref_len]:
                return True, "self_repetition:recent_opening"
            if g_head and len(norm_op) >= 5:
                g_op = {norm_op[i : i + 3] for i in range(len(norm_op) - 2)}
                denom_op = min(len(g_head), len(g_op))
                if denom_op > 0 and (len(g_head & g_op) / denom_op) >= 0.55:
                    return True, "self_repetition:recent_opening"

    # 0.2 Conditional forbidden terms check (data-driven from persona_rules.json)
    if persona.forbidden_terms:
        low_txt = text.lower()
        for fterm in persona.forbidden_terms:
            if fterm and fterm.lower() in low_txt:
                return True, f"forbidden_term:{fterm}"

    # 0.3 Client censor rejected-draft repeat guard (`FOR THIS REPLY: your first draft was ...`)
    if persona.rejected_draft:
        norm_rej = _normalize_for_overlap(_LEADING_TAG_RE.sub("", persona.rejected_draft).strip())
        if len(norm_body) >= 6 and len(norm_rej) >= 6:
            if norm_body == norm_rej or (len(norm_body) >= 10 and norm_body[:10] == norm_rej[:10]):
                return True, "rejected_draft_repeat"
            g_b_r = {norm_body[i : i + 3] for i in range(len(norm_body) - 2)}
            g_r = {norm_rej[i : i + 3] for i in range(len(norm_rej) - 2)}
            denom_r = min(len(g_b_r), len(g_r))
            if denom_r > 0 and (len(g_b_r & g_r) / denom_r) >= 0.45:
                return True, "rejected_draft_repeat"

    # 0.5 Stray English prose word / Title-Case phrase mixed into Japanese
    ctx_en_tokens, ctx_text_low = _collect_context_english_tokens(query, persona, lore_snippets)
    if _find_stray_english_words(
        text,
        allow_controls_tokens=(mechanics_meta or domain_focus),
        allowed_tokens=allowed_english_tokens,
        context_allowed_tokens=ctx_en_tokens,
        context_text_low=ctx_text_low,
    ):
        return True, "english_word_leak"

    # 0.55 Intra-reply register clash (`おっしゃいなさい` / mixed masculine+feminine endings / male feminine ending)
    if _has_intra_reply_register_clash(text, persona):
        return True, "register_drift:intra_reply_clash"

    # 0.58 Dossier specialty self-doubt check (questioning one's own stated specialty)
    if _has_dossier_self_doubt(text, query, persona):
        return True, "dossier_self_doubt"

    # 0.6 Polite / essay register drift on a clearly casual character (e.g. hothead rival speaking です/ます)
    if _is_casual_register_persona(persona) and _POLITE_DRIFT_RE.search(text):
        return True, "register_drift:polite_on_casual"
    # 0.65 Literal-translation polite yes/no opener (`いいえ、お前には…` / `はい、お前…`) on casual/rough register
    if (
        (persona.second_person in ("お前", "あんた") or _is_casual_register_persona(persona))
        and _CASUAL_POLITE_OPENER_RE.search(text)
    ):
        return True, "register_drift:polite_opener_on_casual"
    # 0.7 Feminine sentence-ending leak on a male character or stern commander (`second_person == "お前"`)
    if persona.gender == "male" and _MALE_FEMININE_END_RE.search(text):
        return True, "register_drift:feminine_on_male"
    if (
        persona.gender == "female"
        and (
            persona.second_person == "お前"
            or (persona.speech_register == "casual" and "指揮官" in (persona.role_label or ""))
        )
        and _STERN_COMMANDER_SOFT_FEM_END_RE.search(text)
    ):
        return True, "register_drift:soft_feminine_on_stern"
    # 0.75 Rough masculine drift on soft casual female speaker (second_person not お前/あんた)
    if (
        persona.gender == "female"
        and _is_casual_register_persona(persona)
        and persona.second_person not in ("お前", "あんた")
        and _SOFT_FEMALE_MASCULINE_DRIFT_RE.search(text)
    ):
        return True, "register_drift:masculine_on_soft_female"

    # 0.8 Stage-31/33 Hallucination, death-wish drift, & known coinage/garbled-kanji gate
    if _HALLUCINATION_AND_COINAGE_RE.search(text) or any(ch in text for ch in ("橚", "橢")):
        return True, "hallucination_or_coinage"
    # 0.85 Stage-31.3 Unnatural dialectal sentence-ending or literal-translation drift gate
    if _DIALECT_AND_TRANSLATION_DRIFT_RE.search(text):
        return True, "dialect_or_translation_drift"
    # 0.88 Stage-32/32.1 Domain-focused factual evasion, numeric hallucination, inversion & anchor density guard
    if domain_focus and has_lore:
        if _DOMAIN_EVASION_RE.search(text):
            return True, "domain_evasion"
        if lore_snippets:
            extra_ctx = " ".join(
                str(x or "")
                for x in (
                    getattr(persona, "relationship_stats_ja", ""),
                    getattr(persona, "episodic_recall_ja", ""),
                    getattr(persona, "dossier_digest_ja", ""),
                )
            )
            if _has_ungrounded_domain_numeric(text, user_query, lore_snippets, extra_context=extra_ctx):
                return True, "domain_numeric_hallucination"
            if _LORE_BLOCK_NEGATION_RE.search(str(lore_snippets[0] or "")) and _REPLY_AFFIRM_PENETRATE_RE.search(text):
                return True, "domain_ungrounded"
            _fact, novel_anchors = _extract_primary_lore_fact_and_anchors(lore_snippets, user_query)
            if len(novel_anchors) >= 2:
                txt_low = text.lower()
                min_hits = 2 if len(novel_anchors) >= 3 else 1
                hit_cnt = sum(1 for anc in novel_anchors if anc.lower() in txt_low)
                if hit_cnt < min_hits:
                    return True, "domain_ungrounded"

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
    if persona.first_person != "わたくし" and "わたくし" in text:
        return True, "pronoun_contamination:watakushi"
    if (
        persona.gender == "female"
        and persona.first_person not in ("俺", "僕", "ボク")
        and _FEMALE_ORE_RE.search(text)
    ):
        return True, "pronoun_contamination:female_ore"

    # 2.5 Stage-31 Second-person pronoun mixing / drift gate (e.g. お前 + あなた)
    if _has_second_person_mix(text, persona):
        return True, "second_person_mix"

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


def _in_character_fourth_wall_fallback(persona: DistilledPersona) -> str:
    """Safe IP-neutral in-character response when retry still triggers a fourth-wall break."""
    fp = persona.first_person or "私"
    sp = persona.second_person or "あなた"
    reg = str(getattr(persona, "speech_register", "") or "").strip().lower()
    if reg == "polite":
        return f"急に何を言い出すんですか、{sp}。{fp}はここにいる生身の人間ですよ。少しお疲れではないですか？"
    if persona.gender == "male":
        return f"なんだ急に妙な冗談を言い出すな、{sp}。{fp}はちゃんとここにいる生身の人間だぞ。"
    if sp == "お前" or (reg == "casual" and "指揮官" in (persona.role_label or "")):
        return f"急に何を言っているんだ、{sp}。{fp}はここにいる生身の人間だ。冗談を言う余裕があるなら持ち場を確認しろ。"
    return f"急に何言ってるの、{sp}？{fp}はちゃんとここにいる生身の人間だよ。少し疲れが溜まってるんじゃない？"


def _build_quality_retry_hint(
    reason: str,
    persona: DistilledPersona,
    user_query: str = "",
    lore_snippets: Sequence[str] = (),
) -> str:
    fp = persona.first_person or "私"
    sp = persona.second_person or "あなた"
    q_snip = str(user_query or "").strip()[:50]
    if reason == "cjk_taint":
        return (
            f"\n【再生成指示】中国語の漢字（簡体字）や中国語表現を1文字も混ぜず、純粋で自然な日本語の話し言葉だけで"
            f"「{q_snip}」に一人称「{fp}」・呼称「{sp}」で1〜2文（30〜110字）で答えろ。"
        )
    if reason == "fourth_wall":
        return (
            f"\n【再生成指示】『AI』『人工知能』『プログラム』『人間じゃない』といったメタ発言や自己否定は絶対禁止。"
            f"あなたはこの世界で実際に生きている生身の人物として、相手の突飛な冗談や質問「{q_snip}」に対し"
            f"一人称「{fp}」・呼称「{sp}」で自然に笑い飛ばしたり呆れたりしながら1〜2文（25〜100字）で返せ。"
        )
    if reason == "story_lock_violation":
        return (
            f"\n【再生成指示】まだ実戦配属前の訓練期間中であり、将来の実戦経験や配属先部隊での連携は一切起きていない。"
            f"過去の実戦を捏造せず、まだ訓練中である旨を一人称「{fp}」・呼称「{sp}」の自然な話し言葉で1〜2文で答えろ。"
        )
    if reason == "dossier_self_doubt":
        return (
            f"\n【再生成指示】自分の得意分野や役割を疑ったり否定したりせず、自信を持って引き受ける返答を"
            f"一人称「{fp}」・呼称「{sp}」の統一された口調で1〜2文（30〜100字）で返せ。"
        )
    if reason == "register_drift:intra_reply_clash":
        return (
            f"\n【再生成指示】1つの返答の中で男言葉と女言葉や不自然な命令調を絶対に混ぜるな。"
            f"必ず一人称「{fp}」・呼称「{sp}」の一貫した自然な口調で1〜2文（30〜100字）だけ返せ。"
        )
    if reason.startswith("forbidden_term:"):
        bad_t = reason.split(":", 1)[1]
        return (
            f"\n【再生成指示】語句「{bad_t}」および関連する話題を1文字も出さず、まったく別の自然なセリフを"
            f"一人称「{fp}」・呼称「{sp}」で1〜2文（30〜100字）だけ返せ。"
        )
    if reason == "rejected_draft_repeat":
        return (
            f"\n【再生成指示】ボツになった前回の文面と違う切り口・違う言い回しで、一人称「{fp}」・呼称「{sp}」の"
            "新しい自然な日本語セリフを1〜2文（30〜100字）だけ返せ。"
        )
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
    if reason == "hallucination_or_coinage":
        return (
            f"\n【再生成指示】不自然な造語や脈絡のない死・悲観の言い回しを絶対に使わず、"
            f"相手の質問「{q_snip}」に正面から答える自然で落ち着いた日本語セリフを"
            f"一人称「{fp}」・呼称「{sp}」で1〜2文（30〜95字）だけ返せ。"
        )
    if reason == "dialect_or_translation_drift":
        return (
            f"\n【再生成指示】不自然な方言語尾（〜なんよ／〜なんや等）や直訳調の表現を一切使わず、"
            f"相手の質問「{q_snip}」に正面から答える自然で落ち着いた標準的な日本語セリフを"
            f"一人称「{fp}」・呼称「{sp}」で1〜2文（30〜95字）だけ返せ。"
        )
    if reason == "domain_evasion":
        return (
            f"\n【再生成指示】『よく分からない』『そんなことより』等とはぐらかしたり甘えて話を逸らしたりせず、"
            f"上の【質問に対する確定知識】の事実を必ず踏まえて、相手の質問「{q_snip}」に対し"
            f"一人称「{fp}」・呼称「{sp}」の自然な話し言葉で1〜2文（30〜100字）で的確に答えろ。"
        )
    if reason == "register_drift:masculine_on_soft_female":
        return (
            f"\n【再生成指示】『なんだが』『だろう』『だぜ』『だぞ』等の粗野な男言葉は禁止。"
            f"必ず一人称「{fp}」・呼称「{sp}」の柔らかく自然な女性口調（『〜よ』『〜わ』『〜ね』）で、"
            f"「{q_snip}」に1〜2文（30〜100字）で答えろ。"
        )
    if reason == "domain_numeric_hallucination":
        fact, _ancs = _extract_primary_lore_fact_and_anchors(lore_snippets, user_query)
        fact_clause = f"確定事実「{fact}」以外の勝手な数値や時間を捏造せず、" if fact else "勝手な数値や時間を捏造せず、"
        return (
            f"\n【再生成指示】{fact_clause}"
            f"一人称「{fp}」・呼称「{sp}」の自然な話し言葉で1〜2文（35〜110字）で的確に答えろ。"
        )
    if reason == "domain_ungrounded":
        fact, _ancs = _extract_primary_lore_fact_and_anchors(lore_snippets, user_query)
        fact_clause = f"確定事実「{fact}」の要点を必ずそのまま盛り込み、" if fact else "上の【質問に対する確定知識】の要点を必ず盛り込み、"
        return (
            f"\n【再生成指示】勝手な創作や逆の事実を書くな。{fact_clause}"
            f"一人称「{fp}」・呼称「{sp}」の自然な話し言葉で1〜2文（35〜110字）で的確に答えろ。"
        )
    if reason == "second_person_mix":
        return (
            f"\n【再生成指示】相手の呼び方を途中で変えるな。必ず一人称「{fp}」・呼称「{sp}」だけに統一して、"
            f"「{q_snip}」へ自然な話し言葉で1〜2文（30〜95字）だけ答えろ。"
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


def _sanitize_single_spoken_body(
    raw_body: str,
    *,
    persona: DistilledPersona,
    user_query: str,
    max_sentences: int,
    max_chars: int,
) -> tuple[str, dict[str, Any]]:
    """Sanitize a single spoken dialogue beat body (after any leading `[mood]` tag is stripped)."""
    body = raw_body.replace("\ufffd", "")
    body = re.sub(
        r"\s*\[(?:neutral|happy|shy|sad|annoyed|surprised|serious)\]\s*",
        " ",
        body,
        flags=re.IGNORECASE,
    ).strip()

    # Extract only spoken spans when mixed with third-person narration bridges (BEFORE stripping brackets)
    body, narration_detected = _extract_spoken_from_quoted_narration(body)
    body, unquoted_narr = _strip_unquoted_narration_sentences(body)
    if unquoted_narr:
        narration_detected = True

    # Strip outer ASCII quotes and all remaining stray/unmatched Japanese quotation brackets
    if len(body) >= 4 and body[0] == '"' and body[-1] == '"':
        body = body[1:-1].strip()
    body = body.replace("「", "").replace("」", "").strip()

    # Deterministic cleanup of stray lowercase English prose words (never corrupting filenames like `pilot.json`)
    for en_w, ja_w in _STRAY_EN_PROSE_FALLBACK.items():
        if en_w.startswith(" ") and en_w.endswith(" "):
            core = en_w.strip()
            body = re.sub(rf"[ \t]+{re.escape(core)}[ \t]+", ja_w, body)
        elif re.search(rf"(?<![A-Za-z0-9_/\-\.]){re.escape(en_w)}(?![A-Za-z0-9_/\-\.])", body):
            body = re.sub(rf"\s*(?<![A-Za-z0-9_/\-\.]){re.escape(en_w)}(?![A-Za-z0-9_/\-\.])\s*", ja_w, body)

    # CJK purity audit & deterministic scrub
    cjk_before = audit_cjk_purity(body, target_lang="ja")
    cjk_scrubbed = False
    cjk_after = cjk_before
    if (not cjk_before.clean) or any(ch in _SC_TO_JA_FALLBACK for ch in body):
        body, cjk_after = _scrub_simplified_cn_with_audit(body)
        cjk_scrubbed = True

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

    en_drift = _has_english_drift(body)
    fallback_used = False
    if (not body) or len(body) < 2:
        body = _persona_japanese_fallback(persona, user_query)
        fallback_used = True
        en_drift = False

    # Cap to UI-safe complete sentences and drop incomplete trailing fragments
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
        body = trimmed if len(trimmed) >= 14 else (body[: max_chars - 1].rstrip("、, ") + "。")
    if body and not re.search(r"[。！？!?…]$", body):
        body = body.rstrip("、, ") + "。"

    return body, {
        "cjk_clean": bool(cjk_after.clean),
        "cjk_initial_hits": int(cjk_before.simplified_cn_hits),
        "cjk_final_hits": int(cjk_after.simplified_cn_hits),
        "cjk_scrubbed": cjk_scrubbed,
        "repetition_loop_detected": rep_loop_detected,
        "narration_detected": narration_detected,
        "english_drift_detected": en_drift,
        "fallback_used": fallback_used,
    }


def sanitize_roleplay_reply(
    raw_text: str,
    *,
    persona: DistilledPersona,
    user_query: str = "",
    max_sentences: int = 3,
    max_chars: int = 210,
    approach_multibeat: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Clean raw model output into pure spoken Japanese (single-turn or 1-2 line `[mood]` multibeat)."""
    cleaned = strip_think_tags(str(raw_text or "")).strip()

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

    allowed_tags = set(persona.allowed_mood_tags or ("neutral", "happy", "shy", "sad", "annoyed", "surprised", "serious"))

    # --- Multi-beat branch (e.g. autonomous lounge approach: 1-2 lines, each with its own `[mood]` tag) ---
    if approach_multibeat:
        raw_lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        split_beats: list[str] = []
        for ln in raw_lines:
            parts = [p.strip() for p in _MULTIBEAT_TAG_SPLIT_RE.split(ln) if p.strip()]
            split_beats.extend(parts if parts else [ln])
        if not split_beats:
            split_beats = [""]
        # If the model emitted 1 line containing 2+ sentences without a newline, split into 2 clean beats
        if len(split_beats) == 1:
            one_raw = split_beats[0].strip()
            m_one_tag = _LEADING_TAG_RE.match(one_raw)
            lead_prefix = one_raw[: m_one_tag.end()] if m_one_tag else ""
            one_body = one_raw[m_one_tag.end() :].strip() if m_one_tag else one_raw
            one_sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(one_body) if s.strip()]
            if len(one_sents) >= 2:
                split_beats = [f"{lead_prefix}{one_sents[0]}".strip(), "".join(one_sents[1:3]).strip()]

        beat_texts: list[str] = []
        beat_tags: list[str] = []
        cjk_clean_all = True
        cjk_init_sum = 0
        cjk_fin_sum = 0
        cjk_scrub_any = False
        rep_any = False
        narr_any = False
        en_drift_any = False
        fb_any = False

        for raw_b in split_beats[:2]:
            b_tag: str | None = None
            b_work = raw_b.strip()
            m_bt = _LEADING_TAG_RE.match(b_work)
            if m_bt:
                cand_t = m_bt.group(1).strip().lower()
                b_work = b_work[m_bt.end() :].strip()
                if cand_t in allowed_tags:
                    b_tag = cand_t
            b_work = re.sub(r"^[A-Za-zぁ-んァ-ヶ一-龥0-9・ー]{1,18}\s*[:：]\s*", "", b_work)
            b_body, b_meta = _sanitize_single_spoken_body(
                b_work,
                persona=persona,
                user_query=user_query,
                max_sentences=2,
                max_chars=min(max_chars, 90),
            )
            final_b_tag = b_tag or _pick_default_mood_tag(persona, b_body)
            beat_texts.append(f"[{final_b_tag}] {b_body}")
            beat_tags.append(final_b_tag)
            cjk_clean_all = cjk_clean_all and bool(b_meta["cjk_clean"])
            cjk_init_sum += int(b_meta["cjk_initial_hits"])
            cjk_fin_sum += int(b_meta["cjk_final_hits"])
            cjk_scrub_any = cjk_scrub_any or bool(b_meta["cjk_scrubbed"])
            rep_any = rep_any or bool(b_meta["repetition_loop_detected"])
            narr_any = narr_any or bool(b_meta["narration_detected"])
            en_drift_any = en_drift_any or bool(b_meta["english_drift_detected"])
            fb_any = fb_any or bool(b_meta["fallback_used"])

        final_text = "\n".join(beat_texts)
        meta = {
            "cjk_clean": cjk_clean_all,
            "cjk_initial_hits": cjk_init_sum,
            "cjk_final_hits": cjk_fin_sum,
            "cjk_scrubbed": cjk_scrub_any,
            "fourth_wall_stripped": fourth_wall_stripped,
            "repetition_loop_detected": rep_any,
            "narration_detected": narr_any,
            "english_drift_detected": en_drift_any,
            "fallback_used": fb_any,
            "mood_tag": beat_tags[0] if beat_tags else None,
            "multibeat": True,
            "beat_count": len(beat_texts),
            "beat_mood_tags": beat_tags,
            "reply_chars": len(final_text),
        }
        return final_text, meta

    # --- Standard single-beat branch ---
    extracted_tag: str | None = None
    m_tag = _LEADING_TAG_RE.match(cleaned)
    if m_tag:
        cand_tag = m_tag.group(1).strip().lower()
        cleaned = cleaned[m_tag.end() :].strip()
        if persona.mood_tag_mode and cand_tag in allowed_tags:
            extracted_tag = cand_tag

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        lines[0] = re.sub(r"^[A-Za-zぁ-んァ-ヶ一-龥0-9・ー]{1,18}\s*[:：]\s*", "", lines[0])
    body_raw = " ".join(lines).strip()
    body, b_meta = _sanitize_single_spoken_body(
        body_raw,
        persona=persona,
        user_query=user_query,
        max_sentences=max_sentences,
        max_chars=max_chars,
    )

    final_tag: str | None = None
    if persona.mood_tag_mode:
        final_tag = extracted_tag or _pick_default_mood_tag(persona, body)
        final_text = f"[{final_tag}] {body}"
    else:
        final_text = body

    meta = {
        **b_meta,
        "fourth_wall_stripped": fourth_wall_stripped,
        "mood_tag": final_tag,
        "multibeat": False,
        "beat_count": 1,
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
    rp_subroute: str = RP_SUBROUTE_CHAT
    lora_bypassed: bool = False
    utterance_bridge_hits: int = 0
    dialogue_source: str = "llm_freeform"
    matched_topic_id: str | None = None
    bank_lookup_ms: float = 0.0


class RoleplayWorldEngine:
    """Orchestrates 5-route dispatch, `< 5 ms` DialogueBank, `< 0.2 ms` UtteranceBridge, `< 0.5 ms` PersonaBridge & L2 Lore."""

    def __init__(self) -> None:
        self._bridge = PersonaBridge()
        self._rules_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._utterance_bridge_cache: dict[str, tuple[float, UtteranceBridge]] = {}
        self._dialogue_bank_cache: dict[str, tuple[float, str, DialogueBank]] = {}
        self._bank_rotation = DialogueBankRotationState()

    def _get_dialogue_bank_cached(
        self,
        mod_dir: Path | None,
        manifest: Mapping[str, Any] | None,
    ) -> DialogueBank:
        if mod_dir is None:
            return DialogueBank(None)
        db_path, cfg_mode = resolve_dialogue_bank_spec(mod_dir, manifest=manifest)
        if db_path is None:
            return DialogueBank(None, configured_mode=cfg_mode)
        key = str(db_path)
        mtime = db_path.stat().st_mtime if db_path.is_file() else -1.0
        cached = self._dialogue_bank_cache.get(key)
        if cached is not None and cached[0] == mtime and cached[1] == cfg_mode:
            return cached[2]
        bank = load_dialogue_bank(mod_dir, manifest=manifest)
        self._dialogue_bank_cache[key] = (mtime, cfg_mode, bank)
        return bank

    def prewarm_mod(self, mod_dir: Path | None, manifest: Mapping[str, Any] | None) -> None:
        """Warm pure-data rules, UtteranceBridge & DialogueBank caches at startup for `< 10 ms` first turn."""
        if mod_dir is None:
            return
        try:
            self._get_rules_cached(mod_dir, manifest)
            self._get_utterance_bridge_cached(mod_dir, manifest)
            self._get_dialogue_bank_cached(mod_dir, manifest)
        except Exception:
            pass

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

    def _get_utterance_bridge_cached(
        self,
        mod_dir: Path | None,
        manifest: Mapping[str, Any] | None,
    ) -> UtteranceBridge:
        if mod_dir is None:
            return UtteranceBridge(None)
        ub_path = resolve_utterance_bridge_path(mod_dir, manifest=manifest)
        if ub_path is None:
            return UtteranceBridge(None)
        key = str(ub_path)
        mtime = ub_path.stat().st_mtime if ub_path.is_file() else -1.0
        cached = self._utterance_bridge_cache.get(key)
        if cached is not None and cached[0] == mtime:
            return cached[1]
        ub = load_utterance_bridge(mod_dir, manifest=manifest)
        self._utterance_bridge_cache[key] = (mtime, ub)
        return ub

    # 100% game/IP-neutral Japanese query normalization & intent specs for L2 lore retrieval
    _LORE_EN2_STOP: frozenset[str] = frozenset({
        "is", "to", "of", "in", "on", "at", "by", "or", "an", "as", "it", "we",
        "he", "me", "my", "no", "so", "up", "do", "go", "if", "be", "am", "us",
    })
    _LORE_JA_STOP: frozenset[str] = frozenset({
        "調子", "本当", "今夜", "今日", "明日", "昨日", "最近", "元気", "大丈夫", "気持ち",
        "具合", "感じ", "時間", "自分", "相手", "場所", "理由", "意味",
    })
    _LORE_KANJI_SUFFIX_TRIM: frozenset[str] = frozenset("向用的系別前後中上下内外時方化性度率数順先済版型式")
    _LORE_AUDIENCE_MODIFIERS: frozenset[str] = frozenset({"初心者", "入門者", "序盤"})
    _LORE_ADVANCED_QUERY_RE: re.Pattern[str] = re.compile(r"(?:上位|上級|後半|発展|乗り換え|乗換|次|強化|ハイエンド)")
    _LORE_BASIC_TITLE_RE: re.Pattern[str] = re.compile(r"(?:基本|基礎|入門|最初)")
    _LORE_ADVANCED_TITLE_RE: re.Pattern[str] = re.compile(r"(?:上位|上級|応用|後半|発展)")
    _IDENTITY_AI_QUERY_RE: re.Pattern[str] = re.compile(
        r"(?:君|きみ|お前|おまえ|あなた|あんた|貴方|キミ|オマエ|そちら)(?:って|は|も)?\s*(?:AI|ＡＩ|人工知能|ボット|bot|プログラム|機械|人間じゃない|人間ではない|中身)"
        r"|(?:AI|ＡＩ|人工知能|ボット|プログラム)(?:でしょ|でしょう|なの|なのか|ですか|だよね|か\?|か？)",
        re.IGNORECASE,
    )
    _AI_SETUP_QUERY_RE: re.Pattern[str] = re.compile(
        r"(?:設定|接続|連携|URL|API|キー|モデル|ポート|起動|インストール|ローカル|テスト|共有|ホスト|リレー|導入|方法|手順)",
        re.IGNORECASE,
    )
    _EXTERNAL_AI_CONFIG_LORE_RE: re.Pattern[str] = re.compile(
        r"(?:外部\s*AI|AI\s*接続|AI\s*リレー|API|チャットログ|SHARE\s*AI|FIND\s*MODELS|接続テスト|サービス[：:]その他)",
        re.IGNORECASE,
    )
    _LORE_PAREN_SUB_RE: re.Pattern[str] = re.compile(r"[（(][^）)]*[）)]")
    _LORE_META_CTRL_RE: re.Pattern[str] = re.compile(r"(?:キー|操作|同時押し|仕様|設定|手順|コマンド|保存|→|[A-Z]\+[A-Z])")
    _LORE_CASUAL_GENERIC_SINGLE_TOKENS: frozenset[str] = frozenset(
        {
            "作戦", "戦闘", "任務", "出撃", "訓練", "演習", "基地", "戦場", "世界",
            "状況", "予定", "計画", "無理", "休息", "時間", "毎日", "日常", "話題",
            "仲間", "部隊", "生活", "気持ち", "今日", "今夜", "最近", "本当", "最後", "最初",
        }
    )
    _LORE_INTENT_SPECS: tuple[tuple[str, re.Pattern[str], tuple[str, ...]], ...] = (
        (
            "recommend",
            re.compile(r"(?:おすすめ|お勧め|オススメ|どれがいい|どれが良|何がいい|何が良い|選び方|乗り換え|乗換|好み)"),
            ("おすすめ", "基本", "入門", "選択", "選び方", "比較", "組み合わせ"),
        ),
        (
            "tactics_tips",
            re.compile(r"(?:立ち回り|立回り|戦い方|生き残|生残|生存|コツ|進め方|気をつけ|気を付け|落ちる|やられ|回避|被弾)"),
            ("立ち回り", "生き残", "鉄則", "生存", "回避", "コツ", "心得"),
        ),
        (
            "priority_unlock",
            re.compile(r"(?:優先|解放|使い道|先に開け|先行|ロードマップ)"),
            ("優先", "解放", "先行", "使い道", "ロードマップ"),
        ),
        (
            "combo_loadout",
            re.compile(r"(?:組み合わせ|組合せ|相性|セット|使い分け|両方|こなせる)"),
            ("組み合わせ", "使い分け", "汎用", "バランス"),
        ),
    )

    @classmethod
    def _is_identity_ai_query(cls, query_text: str) -> bool:
        """Return True when the user asks 'are you an AI?' rather than asking about AI connection setup."""
        q = str(query_text or "").strip()
        if not q:
            return False
        return bool(cls._IDENTITY_AI_QUERY_RE.search(q) and not cls._AI_SETUP_QUERY_RE.search(q))

    @staticmethod
    def _lore_token_in_text(tok: str, text_low: str) -> bool:
        """Match token in lowercase text with ASCII word-boundary protection (prevents e.g. `ai` hitting `aim`/`vain`)."""
        if not tok:
            return False
        if tok.isascii():
            return re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", text_low) is not None
        return tok in text_low

    @classmethod
    def _extract_lore_main_title(cls, title: str) -> str:
        """Strip document prefix (`::`) and parenthetical glosses to isolate primary heading."""
        part = title.rsplit("::", 1)[-1].strip() if "::" in title else title.strip()
        return cls._LORE_PAREN_SUB_RE.sub("", part).strip().lower()

    @classmethod
    def _extract_lore_query_parts(cls, query_text: str) -> tuple[list[str], list[str], list[str]]:
        """Extract IP-neutral `(content_tokens, intent_tokens, intent_boost_terms)` from a Japanese/EN query."""
        q_clean = str(query_text or "").strip()
        if not q_clean:
            return [], [], []

        raw_toks = re.findall(r"[A-Za-z0-9\+\-&]{2,}|[ァ-ヶー]{2,}|[一-龥]{2,}", q_clean)
        content: list[str] = []
        seen: set[str] = set()

        def _add_content(t: str) -> None:
            tl = t.lower()
            if tl and tl not in seen:
                seen.add(tl)
                content.append(tl)

        for tok in raw_toks:
            tl = tok.lower()
            if tl in cls._LORE_EN2_STOP or tok in cls._LORE_JA_STOP:
                continue
            cleaned = tok
            if not tok.isascii() and len(tok) >= 4:
                for sw in cls._LORE_JA_STOP:
                    if cleaned.endswith(sw) and len(cleaned) - len(sw) >= 2:
                        cleaned = cleaned[: -len(sw)]
                    elif cleaned.startswith(sw) and len(cleaned) - len(sw) >= 2:
                        cleaned = cleaned[len(sw) :]
            if cleaned in cls._LORE_JA_STOP:
                continue
            # Trim single generic trailing kanji suffix (e.g. `初心者向` -> `初心者`)
            if re.fullmatch(r"[一-龥]{3,6}", cleaned) and cleaned[-1] in cls._LORE_KANJI_SUFFIX_TRIM:
                stem = cleaned[:-1]
                if len(stem) >= 2 and stem not in cls._LORE_JA_STOP:
                    _add_content(stem)
                else:
                    _add_content(cleaned)
            else:
                _add_content(cleaned)
                if re.fullmatch(r"[一-龥]{4}", cleaned):
                    left, right = cleaned[:2], cleaned[2:]
                    if left not in cls._LORE_JA_STOP:
                        _add_content(left)
                    if right not in cls._LORE_JA_STOP:
                        _add_content(right)

        intent_tokens: list[str] = []
        intent_boost_terms: list[str] = []
        seen_intent: set[str] = set()
        seen_boost: set[str] = set()
        for _name, pat, boost_kws in cls._LORE_INTENT_SPECS:
            matches = pat.findall(q_clean)
            if matches:
                for mw in matches:
                    mwl = mw.lower()
                    if mwl not in seen_intent:
                        seen_intent.add(mwl)
                        intent_tokens.append(mwl)
                for bk in boost_kws:
                    bkl = bk.lower()
                    if bkl not in seen_boost:
                        seen_boost.add(bkl)
                        intent_boost_terms.append(bkl)

        return content, intent_tokens, intent_boost_terms

    @classmethod
    def extract_lore_query_tokens(cls, query_text: str) -> list[str]:
        """Return deduplicated content + Japanese intent tokens used by `retrieve_background_lore`."""
        content, intent_tokens, _boosts = cls._extract_lore_query_parts(query_text)
        out: list[str] = []
        seen: set[str] = set()
        for tok in (*content, *intent_tokens):
            if tok not in seen:
                seen.add(tok)
                out.append(tok)
        return out

    @classmethod
    def retrieve_background_lore(
        cls,
        *,
        user_query: str,
        persona: DistilledPersona,
        dbs: Sequence[SlimHybridDB],
        target_mod_id: str,
        max_chunks: int = 3,
        max_chars: int = 450,
        mechanics_meta: bool = False,
        domain_focus: bool = True,
    ) -> tuple[list[str], list[str], float]:
        """Retrieve top background world chunks (typically ~1-15 ms on SQLite hybrid index)."""
        t0 = time.perf_counter()
        if not dbs:
            return [], [], 0.0

        # Search strictly from `user_query` (without appending generic `role_label`) and require
        # genuine content/intent overlap with ASCII word-boundary protection.
        q_clean = user_query.strip()
        if not q_clean:
            return [], [], round((time.perf_counter() - t0) * 1000.0, 3)

        is_identity_ai = cls._is_identity_ai_query(q_clean)
        content_tokens, intent_tokens, intent_boost_terms = cls._extract_lore_query_parts(q_clean)
        if not content_tokens and not intent_tokens:
            return [], [], round((time.perf_counter() - t0) * 1000.0, 3)

        is_recommend_query = bool(cls._LORE_INTENT_SPECS[0][1].search(q_clean))
        is_tactics_query = bool(cls._LORE_INTENT_SPECS[1][1].search(q_clean))
        is_priority_unlock_query = bool(cls._LORE_INTENT_SPECS[2][1].search(q_clean))
        tactics_boost_set = frozenset(cls._LORE_INTENT_SPECS[1][2])
        priority_boost_set = frozenset(cls._LORE_INTENT_SPECS[2][2]) | frozenset({"仕組み", "未所持"})
        wants_advanced = bool(cls._LORE_ADVANCED_QUERY_RE.search(q_clean))

        content_set = set(content_tokens)
        core_content_tokens = [t for t in content_tokens if t not in cls._LORE_AUDIENCE_MODIFIERS]
        audience_tokens = [t for t in content_tokens if t in cls._LORE_AUDIENCE_MODIFIERS]
        pure_intent_tokens = [t for t in intent_tokens if len(t) >= 2 and t not in content_set]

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

            # 1. Gather candidate pool from hybrid search + targeted title/content SQLite scans
            cand_map: dict[str, tuple[str, str, str, int]] = {}
            try:
                hits = db.search_hybrid(search_terms, query_vec_256=q_vec, top_k=12)
            except Exception:
                hits = []
            for rank_idx, hit in enumerate(hits):
                cid = str(hit.chunk_id)
                if cid not in cand_map:
                    cand_map[cid] = (cid, str(hit.title or ""), str(hit.content or ""), rank_idx)

            for tok in content_tokens[:5]:
                try:
                    rows = db.conn.execute(
                        "SELECT chunk_id, title, content FROM chunks "
                        "WHERE title LIKE ? OR content LIKE ? "
                        "ORDER BY CASE WHEN title LIKE ? THEN 0 ELSE 1 END LIMIT 6",
                        (f"%{tok}%", f"%{tok}%", f"%{tok}%"),
                    ).fetchall()
                    for cid, title, content in rows:
                        cid_s = str(cid)
                        if cid_s not in cand_map:
                            cand_map[cid_s] = (cid_s, str(title or ""), str(content or ""), 20)
                except Exception:
                    continue

            if intent_tokens:
                fetch_terms: list[str] = []
                for term in (*pure_intent_tokens, *intent_boost_terms):
                    if len(term) >= 2 and term not in fetch_terms:
                        fetch_terms.append(term)
                for bk in fetch_terms[:6]:
                    try:
                        rows = db.conn.execute(
                            "SELECT chunk_id, title, content FROM chunks WHERE title LIKE ? LIMIT 8",
                            (f"%{bk}%",),
                        ).fetchall()
                        for cid, title, content in rows:
                            cid_s = str(cid)
                            if cid_s not in cand_map:
                                cand_map[cid_s] = (cid_s, str(title or ""), str(content or ""), 25)
                    except Exception:
                        continue

            # 2. Unified IP-neutral coordinate reranking (primary heading + content/intent coordination)
            scored_hits: list[tuple[int, int, str, str, str]] = []
            for cid_s, title_s, content_s, rank_idx in cand_map.values():
                if cid_s in seen_ids:
                    continue
                if is_identity_ai and cls._EXTERNAL_AI_CONFIG_LORE_RE.search(title_s + " " + content_s[:180]):
                    continue
                t_low = title_s.lower()
                b_low = content_s.lower()
                m_low = cls._extract_lore_main_title(title_s)

                c_main = sum(1 for tok in content_tokens if cls._lore_token_in_text(tok, m_low))
                c_title = sum(1 for tok in content_tokens if cls._lore_token_in_text(tok, t_low))
                c_body = sum(1 for tok in content_tokens if cls._lore_token_in_text(tok, b_low))
                core_main = sum(1 for tok in core_content_tokens if cls._lore_token_in_text(tok, m_low))
                core_title = sum(1 for tok in core_content_tokens if cls._lore_token_in_text(tok, t_low))
                core_body = sum(1 for tok in core_content_tokens if cls._lore_token_in_text(tok, b_low))
                aud_title = sum(1 for tok in audience_tokens if cls._lore_token_in_text(tok, t_low))
                aud_body = sum(1 for tok in audience_tokens if cls._lore_token_in_text(tok, b_low))
                i_direct_title = sum(1 for tok in pure_intent_tokens if cls._lore_token_in_text(tok, t_low))
                i_direct_body = sum(1 for tok in pure_intent_tokens if cls._lore_token_in_text(tok, b_low))
                i_boost_title = sum(1 for tok in intent_boost_terms if cls._lore_token_in_text(tok, t_low))
                i_boost_body = sum(1 for tok in intent_boost_terms if cls._lore_token_in_text(tok, b_low))
                tactics_main_hits = (
                    sum(1 for tok in tactics_boost_set if cls._lore_token_in_text(tok, m_low))
                    if is_tactics_query
                    else 0
                )

                # Guard: require real content match when content tokens exist (unless strong multi-intent title hit)
                if content_tokens and (c_title == 0 and c_body == 0):
                    if not ((i_direct_title >= 1 and i_boost_title >= 2) or (is_tactics_query and tactics_main_hits >= 2)):
                        continue
                if not content_tokens and (i_direct_title == 0 and i_boost_title == 0 and i_direct_body == 0):
                    continue
                # Guard: on non-domain casual/care banter (`query_focus == "none"`), suppress L2 injection
                # when a chunk matches only a single generic everyday/military token (e.g. `作戦` alone).
                if (not domain_focus) and (not mechanics_meta) and (not intent_tokens):
                    matched_toks = {
                        tok
                        for tok in content_tokens
                        if cls._lore_token_in_text(tok, t_low) or cls._lore_token_in_text(tok, b_low)
                    }
                    if len(matched_toks) <= 1 and matched_toks.issubset(cls._LORE_CASUAL_GENERIC_SINGLE_TOKENS):
                        continue

                if is_tactics_query:
                    # Pure tactical queries prioritize tactical heading hits over generic audience qualifiers (e.g. 初心者)
                    score = (
                        core_title * 4
                        + core_main * 3
                        + core_body * 1
                        + aud_title * 1
                        + aud_body * 1
                        + min(i_direct_title, 2) * 6
                        + min(i_direct_body, 2) * 2
                        + min(i_boost_title, 4) * 4
                        + min(i_boost_body, 2) * 1
                        + (6 if tactics_main_hits >= 2 else (3 if tactics_main_hits == 1 else 0))
                    )
                    if core_main >= 1 and (i_direct_title >= 1 or i_boost_title >= 1):
                        score += 6
                    elif core_title >= 1 and (i_direct_title >= 1 or i_boost_title >= 1):
                        score += 3
                    if core_title >= 2:
                        score += 3
                else:
                    score = (
                        c_title * 4
                        + c_main * 3
                        + c_body * 1
                        + min(i_direct_title, 2) * 5
                        + min(i_direct_body, 2) * 2
                        + min(i_boost_title, 3) * 2
                        + min(i_boost_body, 2) * 1
                    )
                    # Coordinate match bonus: primary heading matches BOTH content and query intent
                    if c_main >= 1 and (i_direct_title >= 1 or i_boost_title >= 1):
                        score += 6
                    elif c_title >= 1 and (i_direct_title >= 1 or i_boost_title >= 1):
                        score += 3
                    elif c_body >= 1 and (i_direct_title >= 1 or i_boost_title >= 2):
                        score += 4
                    if c_title >= 2:
                        score += 3
                if is_recommend_query and not (mechanics_meta and is_priority_unlock_query):
                    if not wants_advanced:
                        if cls._LORE_BASIC_TITLE_RE.search(m_low):
                            score += 3
                        if cls._LORE_ADVANCED_TITLE_RE.search(m_low):
                            score -= 2
                    elif cls._LORE_ADVANCED_TITLE_RE.search(m_low):
                        score += 2
                if mechanics_meta and is_priority_unlock_query:
                    p_main_hits = sum(1 for tok in priority_boost_set if cls._lore_token_in_text(tok, m_low))
                    p_title_hits = sum(1 for tok in priority_boost_set if cls._lore_token_in_text(tok, t_low))
                    if p_main_hits >= 1:
                        score += p_main_hits * 7
                    elif p_title_hits >= 1:
                        score += p_title_hits * 4
                    else:
                        score -= 4
                if mechanics_meta:
                    if cls._LORE_META_CTRL_RE.search(title_s):
                        score += 6
                    elif cls._LORE_META_CTRL_RE.search(content_s[:180]):
                        score += 3

                scored_hits.append((score, -rank_idx, cid_s, title_s, content_s))

            scored_hits.sort(key=lambda item: (item[0], item[1]), reverse=True)
            for _sc, _neg_idx, cid_s, title_s, content_s in scored_hits:
                if cid_s in seen_ids:
                    continue
                seen_ids.add(cid_s)
                rem = max_chars - used_chars
                if rem < 40:
                    break
                piece = _format_lore_snippet(title_s, content_s, max_piece_chars=min(210, rem))
                if not piece:
                    continue
                snippets.append(piece)
                chunk_ids.append(cid_s)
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
        persona: DistilledPersona | None,
        lore_snippets: Sequence[str],
        user_query: str,
        bypass_lora: bool = False,
    ) -> dict[str, Any]:
        if hasattr(core_adapter, "generate_direct_chat"):
            if bypass_lora:
                use_lora_gate = False
            else:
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
        p_id = f"roleplay_{persona.gender}" if persona is not None else "roleplay_bypass"
        facts = list(lore_snippets) or ([persona.distilled_system_ja] if persona is not None else [])
        txt = core_adapter.synthesize_with_persona(
            user_query=user_query,
            structured_facts=facts,
            persona_id=p_id,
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
        active_core_family: str = "",
        active_model_id: str = "",
        dialogue_bank_mode: str | None = None,
    ) -> RoleplayTurnResult:
        """Execute a 5-route `roleplay_world` turn with hybrid DialogueBank, UtteranceBridge & PersonaBridge."""
        t0 = time.perf_counter()

        # 0. Load pure-data rules & extract raw system prompt for 5-route classification
        rules = self._get_rules_cached(mod_dir, manifest)
        raw_sys_parts: list[str] = []
        raw_last_user = ""
        for m in messages:
            role = str(m.get("role", "")).lower()
            txt = extract_message_text(m.get("content")).strip()
            if not txt:
                continue
            if role == "system":
                raw_sys_parts.append(txt)
            elif role == "user":
                raw_last_user = txt
        raw_system_text = "\n\n".join(raw_sys_parts)

        subroute = detect_roleplay_subroute(messages, system_text=raw_system_text, rules=rules)

        # --- Route 1: Deterministic connection-test probe ---
        if subroute == RP_SUBROUTE_PROBE:
            probe_word = detect_connection_test_probe(messages) or "READY"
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
                sanitize_meta={"cjk_clean": True, "test_probe": True, "rp_subroute": subroute},
                rp_subroute=subroute,
                lora_bypassed=True,
                dialogue_source="bypass_route",
            )

        # --- Route 2: Structured JSON planner (complete PersonaBridge/LoRA/mood-tag bypass + schema completion) ---
        if subroute == RP_SUBROUTE_JSON_PLANNER:
            plan_msgs: list[dict[str, str]] = []
            for m in messages:
                r = str(m.get("role", "")).lower()
                c = extract_message_text(m.get("content")).strip()
                if r in ("system", "user", "assistant") and c:
                    plan_msgs.append({"role": r, "content": c})
            if not plan_msgs:
                plan_msgs = [{"role": "user", "content": raw_last_user or "{}"}]
            eff_max_tok = 768 if requested_max_tokens is None else max(512, min(1024, int(requested_max_tokens)))
            gen = self._invoke_core(
                core_adapter,
                messages=plan_msgs,
                max_new_tokens=eff_max_tok,
                temperature=0.1,
                token_callback=token_callback,
                persona=None,
                lore_snippets=(),
                user_query=raw_last_user,
                bypass_lora=True,
            )
            cleaned_json = _strip_json_code_fences(str(gen.get("text", "") or ""))
            import json as _json

            json_valid = False
            completed_keys: list[str] = []
            try:
                parsed_obj = _json.loads(cleaned_json)
                if isinstance(parsed_obj, dict):
                    prompt_for_schema = f"{raw_system_text}\n{raw_last_user}".strip()
                    parsed_obj, completed_keys = _complete_required_json_plan(parsed_obj, prompt_for_schema)
                    if completed_keys:
                        cleaned_json = _json.dumps(parsed_obj, ensure_ascii=False, indent=2)
                json_valid = True
            except Exception:
                json_valid = False
            wall_ms = (time.perf_counter() - t0) * 1000.0
            return RoleplayTurnResult(
                reply_text=cleaned_json,
                mod_id=active_mod_id,
                is_test_probe=False,
                persona=None,
                lore_chunk_ids=(),
                lore_lookup_ms=0.0,
                turn_wall_ms=round(wall_ms, 2),
                ttft_ms=float(gen.get("ttft_ms", 0.0)),
                tpot_ms=float(gen.get("tpot_ms", 0.0)),
                throughput_tok_s=float(gen.get("throughput_tok_s", 0.0)),
                tokens_generated=int(gen.get("tokens_generated", 0)),
                sanitize_meta={
                    "cjk_clean": True,
                    "rp_subroute": subroute,
                    "json_valid": json_valid,
                    "json_completed_keys": completed_keys,
                    "reply_chars": len(cleaned_json),
                },
                rp_subroute=subroute,
                lora_bypassed=True,
                dialogue_source="bypass_route",
            )

        # --- Route 3: Character dossier generation (2nd-person subject POV lock + 450..4500 chars) ---
        if subroute == RP_SUBROUTE_DOSSIER:
            subject_full, subject_given, subject_cs, subject_origin, subject_age = _extract_dossier_subject(
                f"{raw_system_text}\n{raw_last_user}"
            )
            start_hint = f'Start directly with "You are {subject_full}..."' if subject_full else 'Start directly with "You are ..."'
            pov_directive = (
                "Write a detailed, cohesive character dossier in plain text strictly using second person ('You', 'Your'). "
                f"CRITICAL POV RULE: 'You' MUST refer directly to the subject character described in the prompt ({start_hint}). "
                "NEVER write from a mentor's, commander's, or third-person observer perspective "
                "(never write 'assigned to the service of', 'his mentor', 'her mentor', 'He is', or 'She is' about the subject). "
                "No markdown headings, no bullet lists, no mood tags. Write 2-4 rich paragraphs (at least 650 characters)."
            )
            dossier_msgs: list[dict[str, str]] = []
            has_sys = False
            for m in messages:
                r = str(m.get("role", "")).lower()
                c = extract_message_text(m.get("content")).strip()
                if r in ("system", "user", "assistant") and c:
                    if r == "system":
                        has_sys = True
                        dossier_msgs.append({"role": "system", "content": f"{c[:5200]}\n\n{pov_directive}"})
                    else:
                        dossier_msgs.append({"role": r, "content": c[:6000]})
            if not has_sys:
                dossier_msgs.insert(0, {"role": "system", "content": pov_directive})
            eff_max_tok = 448 if requested_max_tokens is None else max(384, min(640, int(requested_max_tokens)))
            gen = self._invoke_core(
                core_adapter,
                messages=dossier_msgs,
                max_new_tokens=eff_max_tok,
                temperature=0.40,
                token_callback=token_callback,
                persona=None,
                lore_snippets=(),
                user_query=raw_last_user,
                bypass_lora=True,
            )
            dossier_text = _clean_dossier_text(str(gen.get("text", "") or ""))
            retried_dossier = False
            pov_drifted = _has_dossier_third_person_drift(dossier_text, subject_given)
            if len(dossier_text) < 420 or pov_drifted:
                retry_instruction = (
                    f"Rewrite this completely as a plain-text second-person ('You ...') character dossier of at least 700 characters. "
                    f"{start_hint} Every paragraph MUST address the subject themselves as 'You' / 'Your'. "
                    "Do NOT write as a mentor or commander, and do NOT use 'He is', 'She is', 'his mentor', or 'her mentor'. "
                    "Plain prose paragraphs only, no headings or bullets."
                )
                expand_msgs = list(dossier_msgs) + [
                    {"role": "assistant", "content": dossier_text or "You arrived at the base ready to serve."},
                    {"role": "user", "content": retry_instruction},
                ]
                gen2 = self._invoke_core(
                    core_adapter,
                    messages=expand_msgs,
                    max_new_tokens=512,
                    temperature=0.45,
                    token_callback=token_callback,
                    persona=None,
                    lore_snippets=(),
                    user_query=raw_last_user,
                    bypass_lora=True,
                )
                retried_dossier = True
                cand2 = _clean_dossier_text(str(gen2.get("text", "") or ""))
                cand2_drifted = _has_dossier_third_person_drift(cand2, subject_given)
                if cand2 and (not cand2_drifted) and len(cand2) >= 420:
                    dossier_text = cand2
                    pov_drifted = False
                elif (not pov_drifted) and len(cand2) > len(dossier_text) and (not cand2_drifted):
                    dossier_text = cand2
                elif cand2 and not cand2_drifted:
                    dossier_text = cand2
                    pov_drifted = False
                gen["tokens_generated"] = int(gen.get("tokens_generated", 0)) + int(gen2.get("tokens_generated", 0))
            pov_repaired = False
            if _has_dossier_third_person_drift(dossier_text, subject_given):
                dossier_text = _repair_dossier_second_person_pov(
                    raw_last_user,
                    subject_full,
                    subject_cs,
                    subject_origin,
                    subject_age,
                )
                pov_repaired = True
            dossier_text = _pad_dossier_if_short(dossier_text, raw_last_user, min_chars=450)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            return RoleplayTurnResult(
                reply_text=dossier_text,
                mod_id=active_mod_id,
                is_test_probe=False,
                persona=None,
                lore_chunk_ids=(),
                lore_lookup_ms=0.0,
                turn_wall_ms=round(wall_ms, 2),
                ttft_ms=float(gen.get("ttft_ms", 0.0)),
                tpot_ms=float(gen.get("tpot_ms", 0.0)),
                throughput_tok_s=float(gen.get("throughput_tok_s", 0.0)),
                tokens_generated=int(gen.get("tokens_generated", 0)),
                sanitize_meta={
                    "cjk_clean": True,
                    "rp_subroute": subroute,
                    "dossier_chars": len(dossier_text),
                    "dossier_retried": retried_dossier,
                    "dossier_pov_repaired": pov_repaired,
                    "reply_chars": len(dossier_text),
                },
                retried_for_purity=retried_dossier,
                rp_subroute=subroute,
                lora_bypassed=True,
                dialogue_source="bypass_route",
            )

        # --- Route 4 (`lounge_approach_multibeat`) & Route 5 (`roleplay_chat`) ---
        is_multibeat = subroute == RP_SUBROUTE_APPROACH_MULTIBEAT

        # 1. Pure-data UtteranceBridge (< 0.2 ms): normalize canned EN user/assistant lines -> JA
        u_bridge = self._get_utterance_bridge_cached(mod_dir, manifest)
        utterance_match = u_bridge.match_text("user", raw_last_user) if raw_last_user else None
        bridged_messages, bridge_hits = u_bridge.translate_messages(messages)

        # Extract system prompt, prior assistant replies, & last user query from bridged messages
        sys_parts: list[str] = []
        prev_assistant_replies: list[str] = []
        last_user = ""
        for m in bridged_messages:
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

        # 2. Distill multilingual system prompt -> compact Japanese (< 0.5 ms)
        persona = self._bridge.distill(
            system_text,
            bridged_messages,
            rules=rules,
            approach_multibeat=is_multibeat,
        )

        # 2.5 Stage-31/33 Smart Hybrid Structured Dialogue Bank lookup (< 5 ms)
        d_bank = self._get_dialogue_bank_cached(mod_dir, manifest)
        extra_cbs = rules.get("contextual_bypass_signals") if isinstance(rules, Mapping) else None
        story_lock_specs = PersonaBridge.resolve_story_lock_specs(rules)
        bank_res = d_bank.lookup(
            persona=persona,
            raw_user_query=raw_last_user,
            bridged_user_query=last_user,
            system_text=system_text,
            approach_multibeat=is_multibeat,
            utterance_match=utterance_match,
            prev_assistant_replies=prev_assistant_replies,
            rotation=self._bank_rotation,
            mod_id=active_mod_id,
            active_core_family=active_core_family,
            active_model_id=active_model_id,
            mode_override=dialogue_bank_mode,
            extra_bypass_signals=extra_cbs if isinstance(extra_cbs, Sequence) and not isinstance(extra_cbs, (str, bytes)) else (),
            story_lock_specs=story_lock_specs,
        )
        if bank_res.direct_hit and bank_res.reply_text:
            reply_text, s_meta = sanitize_roleplay_reply(
                bank_res.reply_text,
                persona=persona,
                user_query=last_user,
                approach_multibeat=is_multibeat,
            )
            s_meta["rp_subroute"] = subroute
            s_meta["utterance_bridge_hits"] = bridge_hits
            s_meta["dialogue_source"] = "bank_direct"
            s_meta["matched_topic_id"] = bank_res.topic_id
            s_meta["bank_entry_id"] = bank_res.entry_id
            s_meta["bank_resolution_stage"] = bank_res.resolution_stage
            s_meta["bank_effective_mode"] = bank_res.effective_mode
            if bank_res.slots_used:
                s_meta["bank_slots_used"] = dict(bank_res.slots_used)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            return RoleplayTurnResult(
                reply_text=reply_text,
                mod_id=active_mod_id,
                is_test_probe=False,
                persona=persona,
                lore_chunk_ids=(),
                lore_lookup_ms=0.0,
                turn_wall_ms=round(wall_ms, 2),
                ttft_ms=0.0,
                tpot_ms=0.0,
                throughput_tok_s=0.0,
                tokens_generated=0,
                sanitize_meta=s_meta,
                retried_for_purity=False,
                rp_subroute=subroute,
                lora_bypassed=True,
                utterance_bridge_hits=bridge_hits,
                dialogue_source="bank_direct",
                matched_topic_id=bank_res.topic_id,
                bank_lookup_ms=bank_res.lookup_ms,
            )

        # 3. Silent background lore retrieval (~1-15 ms)
        #    Stage-33: 3-way query focus (`mechanics_meta` / `domain_lore` / `none`) dynamically
        #    expands L2 lore budget, conversation history window, and output tokens while enabling
        #    Diegetic Meta Mode (in-world controls/mechanics answers with zero AI fourth-wall leaks).
        active_lock_ids = set(getattr(persona, "active_story_locks", ()) or ())
        active_lock_forbidden_pats: list[str] = []
        active_lock_fallback_tid: str | None = None
        if active_lock_ids and story_lock_specs:
            for lspec in story_lock_specs:
                if lspec.get("lock_id") in active_lock_ids:
                    active_lock_forbidden_pats.extend(lspec.get("forbidden_reply_patterns") or ())
                    if not active_lock_fallback_tid and lspec.get("fallback_topic_id"):
                        active_lock_fallback_tid = str(lspec["fallback_topic_id"])

        is_identity_ai_query = self._is_identity_ai_query(last_user) or (
            bool(raw_last_user) and self._is_identity_ai_query(raw_last_user)
        )
        query_focus = PersonaBridge.classify_query_focus(last_user, rules)
        if query_focus == "none" and raw_last_user:
            query_focus = PersonaBridge.classify_query_focus(raw_last_user, rules)
        if is_identity_ai_query:
            query_focus = "none"
        is_mechanics_meta = query_focus == "mechanics_meta"
        is_domain_focus = query_focus in ("domain_lore", "mechanics_meta")
        allowed_en_tokens = _collect_allowed_english_tokens(rules) if is_domain_focus else frozenset()

        # Skip generic world-lore injection on custom-background casual banter or "are you an AI?"
        # identity banter so external AI setup guides never provoke fourth-wall leaks.
        if is_identity_ai_query or (getattr(persona, "has_custom_background", False) and not is_domain_focus):
            lore_snippets, lore_ids, lore_ms = [], [], 0.0
        else:
            lore_snippets, lore_ids, lore_ms = self.retrieve_background_lore(
                user_query=last_user,
                persona=persona,
                dbs=dbs,
                target_mod_id=active_mod_id,
                max_chunks=4 if is_domain_focus else 2,
                max_chars=520 if is_domain_focus else 240,
                mechanics_meta=is_mechanics_meta,
                domain_focus=is_domain_focus,
            )
        if lore_snippets and is_identity_ai_query:
            lore_snippets, lore_ids = (
                [s for s in lore_snippets if not self._EXTERNAL_AI_CONFIG_LORE_RE.search(s)],
                [cid for s, cid in zip(lore_snippets, lore_ids) if not self._EXTERNAL_AI_CONFIG_LORE_RE.search(s)],
            )
        if persona.forbidden_terms and lore_snippets:
            f_lows = tuple(ft.lower() for ft in persona.forbidden_terms if ft)
            filt_snips: list[str] = []
            filt_ids: list[str] = []
            for s, cid in zip(lore_snippets, lore_ids):
                if not any(ft in s.lower() for ft in f_lows):
                    filt_snips.append(s)
                    filt_ids.append(cid)
            lore_snippets, lore_ids = filt_snips, filt_ids
        if active_lock_forbidden_pats and lore_snippets:
            compiled_lock_res: list[re.Pattern[str]] = []
            for pat_s in active_lock_forbidden_pats:
                try:
                    compiled_lock_res.append(re.compile(str(pat_s), re.IGNORECASE))
                except re.error:
                    continue
            if compiled_lock_res:
                filt_snips2: list[str] = []
                filt_ids2: list[str] = []
                for s, cid in zip(lore_snippets, lore_ids):
                    if not any(rx.search(s) for rx in compiled_lock_res):
                        filt_snips2.append(s)
                        filt_ids2.append(cid)
                lore_snippets, lore_ids = filt_snips2, filt_ids2

        sys_prompt = persona.distilled_system_ja
        if is_identity_ai_query:
            sys_prompt += (
                "\n【世界観維持（第四の壁厳守）】相手が『AIか？』『人間じゃないのか？』と尋ねても、"
                "絶対に『AI』『プログラム』『人間じゃない』と認めたりメタ発言したりせず、"
                "この世界で実際に生きている生身の人物として普段の一人称・口調で自然に呆れたり笑い飛ばしたりして返すこと。"
            )
        if is_mechanics_meta:
            meta_override = (
                "【操作・システム仕様への世界観内回答】相手は操作手順やシステムの仕組みを尋ねている。"
                "甘えてはぐらかしたり「AIなので分かりません」とメタ発言したりせず、【質問に対する確定知識】にある"
                "キー入力・手順・条件・数値を正確に使い、機体コンソール操作・実戦教範・部隊の仕組みを教えるように"
                "普段の一人称・口調で分かりやすく2〜3文で答えること。"
            )
            if persona.intimacy_stage >= 2 and persona.romance_directive and persona.romance_directive in sys_prompt:
                sys_prompt = sys_prompt.replace(persona.romance_directive, meta_override, 1)
            else:
                sys_prompt += "\n" + meta_override
        elif is_domain_focus:
            domain_override = (
                "【専門質問応答優先】相手とは親密な間柄であっても、今の専門・実務の質問に対しては"
                "甘えてはぐらかしたり話を逸らしたりせず、頼れる仲間・専門家として普段の一人称・口調で的確に答えること。"
            )
            if persona.intimacy_stage >= 2 and persona.romance_directive and persona.romance_directive in sys_prompt:
                sys_prompt = sys_prompt.replace(persona.romance_directive, domain_override, 1)
            else:
                sys_prompt += "\n" + domain_override
        if bank_res.style_anchors:
            anchor_block = "\n".join(f"- {a}" for a in bank_res.style_anchors[:2])
            sys_prompt += (
                "\n【この人物の話し方見本（口調と一人称のみ参考にし、文面は質問に合わせて新しく答えること）】\n"
                + anchor_block
            )
        if lore_snippets:
            lore_block = "\n".join(f"- {s}" for s in lore_snippets)
            if is_domain_focus:
                sys_prompt += (
                    "\n【質問に対する確定知識（最優先：甘えてはぐらかしたり「よく分からない」と逃げたりせず、"
                    "必ずこの事実・キー表記・数値を踏まえて普段の一人称・口調で2〜3文で的確に答えること）】\n"
                    + lore_block
                )
            else:
                sys_prompt += (
                    "\n【前提常識（会話に関係ある場合のみ自然に活かすこと）】\n"
                    + lore_block
                )

        # 4. Assemble dynamic conversation window & token budget (Stage-33)
        has_short_cap = bool(getattr(persona, "explicit_length_cap", False))
        win_turns = 4 if has_short_cap else 8
        win_chars = 420 if has_short_cap else 1200
        dialog_window = self._build_conversation_window(bridged_messages, max_turns=win_turns, max_total_chars=win_chars)
        if not dialog_window:
            dialog_window = [{"role": "user", "content": last_user or "こんにちは"}]
        gen_messages = [{"role": "system", "content": sys_prompt}, *dialog_window]

        # Stage-33 dynamic token ceiling: 176 for mechanics_meta/domain_lore, 120 multibeat, 112 normal chat
        eff_temp = 0.25 if requested_temperature is None else max(0.0, min(0.45, float(requested_temperature)))
        if is_multibeat:
            default_max_tok = 120
            tok_ceil = 136
        elif is_domain_focus and not has_short_cap:
            default_max_tok = 176
            tok_ceil = 192
        else:
            default_max_tok = 112
            tok_ceil = 128
        eff_max_tok = default_max_tok if requested_max_tokens is None else max(48, min(tok_ceil, int(requested_max_tokens)))
        eff_reply_max_chars = 260 if (is_domain_focus and not has_short_cap) else 210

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
        reply_text, s_meta = sanitize_roleplay_reply(
            raw_reply,
            persona=persona,
            user_query=last_user,
            max_chars=eff_reply_max_chars,
            approach_multibeat=is_multibeat,
        )
        s_meta["rp_subroute"] = subroute
        s_meta["utterance_bridge_hits"] = bridge_hits
        s_meta["bank_resolution_stage"] = bank_res.resolution_stage
        dialogue_source = "llm_freeform"

        # 5. Single automatic retry on purity/quality/recent_openings/story-lock/register-clash failure
        retried = False
        check_text = " ".join(_LEADING_TAG_RE.sub("", ln).strip() for ln in reply_text.splitlines()) if is_multibeat else reply_text
        needs_q_retry, q_reason = _needs_quality_retry(
            check_text,
            last_user,
            persona,
            prev_assistant_replies=prev_assistant_replies,
            domain_focus=is_domain_focus,
            has_lore=bool(lore_snippets),
            lore_snippets=lore_snippets,
            mechanics_meta=is_mechanics_meta,
            allowed_english_tokens=allowed_en_tokens,
            story_lock_forbidden_patterns=active_lock_forbidden_pats,
        )
        purity_reason = ""
        if s_meta.get("english_drift_detected"):
            purity_reason = "english_drift"
        elif not s_meta.get("cjk_clean", True):
            purity_reason = "cjk_taint"
        elif s_meta.get("fourth_wall_stripped"):
            purity_reason = "fourth_wall"
        elif s_meta.get("repetition_loop_detected"):
            purity_reason = "repetition_loop"
        retry_reason = q_reason or purity_reason

        is_small_core = is_small_core_family(active_core_family, active_model_id)
        is_dossier_personal_turn = (not is_multibeat) and _is_dossier_personal_query(
            last_user, getattr(persona, "dossier_digest_ja", "")
        )

        if retry_reason:
            use_fast_grounded_fb = bool(
                is_small_core
                and (not is_multibeat)
                and (
                    (is_domain_focus and lore_snippets)
                    or (retry_reason == "story_lock_violation" and active_lock_fallback_tid)
                    or (
                        is_dossier_personal_turn
                        and (
                            retry_reason.startswith(("register_drift", "pronoun_contamination"))
                            or retry_reason in ("dossier_self_doubt", "hallucination_or_coinage", "english_word_leak")
                        )
                    )
                    or (bool(getattr(persona, "relationship_stats_ja", "")) and _is_combat_stat_query(last_user))
                )
            )
            if use_fast_grounded_fb:
                retried = True
                fb = ""
                if retry_reason == "story_lock_violation" and active_lock_fallback_tid and not d_bank.is_empty:
                    fb = (
                        d_bank.build_contextual_fallback(
                            persona=persona,
                            user_query=last_user,
                            lore_snippets=(),
                            prev_assistant_replies=prev_assistant_replies,
                            rotation=self._bank_rotation,
                            mod_id=active_mod_id,
                            approach_multibeat=False,
                            domain_focus=False,
                            story_lock_topic_id=active_lock_fallback_tid,
                        )
                        or ""
                    )
                elif is_dossier_personal_turn and not is_domain_focus:
                    fb = _synthesize_dossier_grounded_fallback(persona, last_user)
                if not fb:
                    bank_fb = (
                        d_bank.build_contextual_fallback(
                            persona=persona,
                            user_query=last_user,
                            lore_snippets=lore_snippets,
                            prev_assistant_replies=prev_assistant_replies,
                            rotation=self._bank_rotation,
                            mod_id=active_mod_id,
                            approach_multibeat=is_multibeat,
                            domain_focus=is_domain_focus,
                            story_lock_topic_id=active_lock_fallback_tid if retry_reason == "story_lock_violation" else None,
                        )
                        if not d_bank.is_empty
                        else None
                    )
                    fb = bank_fb or _synthesize_grounded_fallback(
                        persona, last_user, lore_snippets, domain_focus=is_domain_focus
                    )
                reply_text, s_meta = sanitize_roleplay_reply(
                    fb,
                    persona=persona,
                    user_query=last_user,
                    max_chars=eff_reply_max_chars,
                    approach_multibeat=is_multibeat,
                )
                s_meta["quality_fallback_used"] = True
                s_meta["small_core_fast_grounded_fallback"] = True
                dialogue_source = "bank_fallback"
                s_meta["rp_subroute"] = subroute
                s_meta["utterance_bridge_hits"] = bridge_hits
                s_meta["bank_resolution_stage"] = bank_res.resolution_stage
                s_meta["quality_retry_reason"] = retry_reason
                s_meta["quality_retry_recovered"] = True
                if purity_reason == "english_drift":
                    s_meta["english_drift_recovered"] = True
            else:
                retry_sys = sys_prompt + _build_quality_retry_hint(
                    retry_reason,
                    persona,
                    user_query=last_user,
                    lore_snippets=lore_snippets,
                )
                retry_msgs = [
                    {"role": "system", "content": retry_sys},
                    {"role": "user", "content": last_user or "こんにちは"},
                ]
                gen2 = self._invoke_core(
                    core_adapter,
                    messages=retry_msgs,
                    max_new_tokens=min(tok_ceil, max(eff_max_tok, 112)),
                    temperature=0.32,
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
                    max_chars=eff_reply_max_chars,
                    approach_multibeat=is_multibeat,
                )
                check_text2 = " ".join(_LEADING_TAG_RE.sub("", ln).strip() for ln in reply2.splitlines()) if is_multibeat else reply2
                still_q_bad, still_q_reason = _needs_quality_retry(
                    check_text2,
                    last_user,
                    persona,
                    prev_assistant_replies=prev_assistant_replies,
                    domain_focus=is_domain_focus,
                    has_lore=bool(lore_snippets),
                    lore_snippets=lore_snippets,
                    mechanics_meta=is_mechanics_meta,
                    allowed_english_tokens=allowed_en_tokens,
                    story_lock_forbidden_patterns=active_lock_forbidden_pats,
                )
                still_bad = bool(
                    s_meta2.get("english_drift_detected")
                    or (not s_meta2.get("cjk_clean", True))
                    or s_meta2.get("fourth_wall_stripped")
                    or s_meta2.get("repetition_loop_detected")
                    or still_q_bad
                )
                if still_bad:
                    fb = ""
                    if (still_q_reason == "story_lock_violation" or retry_reason == "story_lock_violation") and active_lock_fallback_tid and not d_bank.is_empty:
                        fb = (
                            d_bank.build_contextual_fallback(
                                persona=persona,
                                user_query=last_user,
                                lore_snippets=(),
                                prev_assistant_replies=prev_assistant_replies,
                                rotation=self._bank_rotation,
                                mod_id=active_mod_id,
                                approach_multibeat=False,
                                domain_focus=False,
                                story_lock_topic_id=active_lock_fallback_tid,
                            )
                            or ""
                        )
                    elif retry_reason == "fourth_wall" or s_meta2.get("fourth_wall_stripped") or is_identity_ai_query:
                        fb = _in_character_fourth_wall_fallback(persona)
                    elif is_dossier_personal_turn and not is_domain_focus:
                        fb = _synthesize_dossier_grounded_fallback(persona, last_user)
                    if not fb:
                        bank_fb = (
                            d_bank.build_contextual_fallback(
                                persona=persona,
                                user_query=last_user,
                                lore_snippets=lore_snippets,
                                prev_assistant_replies=prev_assistant_replies,
                                rotation=self._bank_rotation,
                                mod_id=active_mod_id,
                                approach_multibeat=is_multibeat,
                                domain_focus=is_domain_focus,
                                story_lock_topic_id=active_lock_fallback_tid if retry_reason == "story_lock_violation" else None,
                            )
                            if not d_bank.is_empty
                            else None
                        )
                        fb = bank_fb or _synthesize_grounded_fallback(
                            persona, last_user, lore_snippets, domain_focus=is_domain_focus
                        )
                    reply_text, s_meta = sanitize_roleplay_reply(
                        fb,
                        persona=persona,
                        user_query=last_user,
                        max_chars=eff_reply_max_chars,
                        approach_multibeat=is_multibeat,
                    )
                    s_meta["quality_fallback_used"] = True
                    dialogue_source = "bank_fallback"
                else:
                    reply_text, s_meta = reply2, s_meta2
                s_meta["rp_subroute"] = subroute
                s_meta["utterance_bridge_hits"] = bridge_hits
                s_meta["bank_resolution_stage"] = bank_res.resolution_stage
                s_meta["quality_retry_reason"] = retry_reason
                s_meta["quality_retry_recovered"] = True
                if purity_reason == "english_drift":
                    s_meta["english_drift_recovered"] = True
                gen["tokens_generated"] = int(gen.get("tokens_generated", 0)) + int(gen2.get("tokens_generated", 0))

        s_meta["dialogue_source"] = dialogue_source
        s_meta["matched_topic_id"] = bank_res.topic_id
        s_meta["bank_effective_mode"] = bank_res.effective_mode
        s_meta["domain_focus"] = is_domain_focus
        s_meta["mechanics_meta"] = is_mechanics_meta
        s_meta["query_focus"] = query_focus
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
            rp_subroute=subroute,
            lora_bypassed=False,
            utterance_bridge_hits=bridge_hits,
            dialogue_source=dialogue_source,
            matched_topic_id=bank_res.topic_id,
            bank_lookup_ms=bank_res.lookup_ms,
        )
