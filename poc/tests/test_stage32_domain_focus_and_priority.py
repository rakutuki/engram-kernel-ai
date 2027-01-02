"""Stage-32 Automated Test Suite: Topic Priority Routing & Domain-Focused L2 Fact Grounding.

100% game-agnostic and IP-neutral tests (using original sci-fi fixtures) verifying:
1. DialogueBank topic `priority` ranking:
   - Specific entity topic (`priority: 10`, keyword score `0.82`) always beats a generic emotion topic
     (`priority: 0`, phrase/keyword match on `"怖い"`).
   - `build_contextual_fallback(..., domain_focus=True)` injects L2 facts even at `intimacy_stage == 3`.
2. PersonaBridge data-driven `is_domain_focused_query`:
   - Matches `persona_rules.json["domain_focus_keywords"]`.
   - Excludes explicit romantic approach queries (`愛して`, `二人きり`, custom `romance_focus_keywords`).
3. RoleplayWorldEngine Stage-3 (`llm_freeform`) domain grounding & romance drift suppression:
   - Even at `intimacy_stage == 3` (`proactive_intimate`), domain questions replace proactive romance
     directives with a domain-accuracy directive and inject the high-priority L2 fact header.
   - Evasive replies (`よく分からないけど…`) and 1.7B coinage (`そばを握ってあげるよ`) are caught by
     the quality gate, retried, and landed cleanly on L2-grounded character-accurate replies.
4. Hard Invariants:
   - `poc/ek_core/` diff == 0 bytes vs `v0.2.0`.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_a_router.dialogue_bank import DialogueBank, _adapt_lore_fact_to_persona
from poc_a_router.persona_bridge import DistilledPersona, PersonaBridge, is_domain_focused_query
from poc_a_router.roleplay_engine import RoleplayWorldEngine, _format_lore_snippet, _needs_quality_retry
from poc_a_router.mod_shelf import SlimHybridDB


def _make_scifi_persona_rules() -> dict[str, Any]:
    return {
        "schema_version": "1.1",
        "pack_id": "test.scifi.domain.focus",
        "world_brief_ja": "軌道防衛基地で機械獣の群れに立ち向かう防衛パイロットたちの物語。",
        "romance_policy": "proactive_intimate",
        "mood_tag_mode": "auto",
        "mood_tags": ["neutral", "happy", "shy", "sad", "annoyed", "surprised", "serious"],
        "domain_focus_keywords": [
            "照射ドローン",
            "重甲殻獣",
            "正面装甲",
            "レールキャノン",
            "倒し方",
            "弱点",
        ],
        "romance_focus_keywords": ["手を握って", "今夜ずっと"],
        "name_gender_map": {
            "female": ["serena"],
            "male": ["marcus"],
            "neutral": [],
        },
        "character_overrides": {
            "serena": {
                "gender": "female",
                "first_person": "私",
                "second_person": "あなた",
                "role_label": "小隊長（軌道防衛パイロット）",
                "speech_register": "casual",
                "tone_directive": "落ち着いた頼れる相棒口調で話す。",
            }
        },
    }


def _make_scifi_dialogue_bank() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "pack_id": "test.scifi.domain.focus",
        "default_mode": "auto",
        "topic_triggers": {
            # Generic emotion topic (priority 0) that previously hijacked `"怖い"`
            "generic_fear": {
                "priority": 0,
                "phrases": ["出撃前は怖いよな", "怖いよな", "怖いな"],
                "keywords": ["怖い", "不安"],
                "min_ngram_sim": 0.72,
            },
            # Specific threat entity topic (priority 10)
            "entity_beam_drone": {
                "priority": 10,
                "phrases": ["照射ドローンは怖いよな", "照射ドローンの倒し方"],
                "keywords": ["照射ドローン", "光学狙撃"],
                "min_ngram_sim": 0.72,
            },
        },
        "entries": [
            {
                "id": "serena_fear_1",
                "topic_id": "generic_fear",
                "character_ids": ["serena"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[serious] 出撃前は誰でも胸が重くなるよ。でも私が隣にいるから大丈夫。",
            },
            {
                "id": "serena_beam_1",
                "topic_id": "entity_beam_drone",
                "character_ids": ["serena"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[serious] 照射ドローンは高度を上げた瞬間に狙われるから本当に厄介だね。低空の遮蔽物リレーで懐まで潜り込んで最優先で潰そう。",
            },
        ],
        "fallback_contextual": {
            "serena": [
                "[serious] 基本を徹底して、無理せず一緒に切り抜けようね。",
            ],
            "default": [
                "[neutral] 落ち着いて状況を見極めて動こう。",
            ],
        },
    }


def _create_scifi_lore_db(db_path: Path, mod_id: str) -> SlimHybridDB:
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT, title TEXT, content TEXT)"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED, title, content)"
    )
    rows = [
        (
            "c_shell_01",
            "01_tactics.md",
            "重甲殻獣の正面装甲と側面回り込み",
            "重甲殻獣の前面甲殻は小口径弾をすべて弾くため正面からの撃ち合いは厳禁で、横移動で側背面へ回り込んでレールキャノンを叩き込むのが定石だ。",
        ),
        (
            "c_beam_01",
            "01_tactics.md",
            "照射ドローンの遮蔽接近",
            "照射ドローンは制限高度を超えた目標を即座に狙撃するため、地表すれすれの低空機動で地形を盾に接近して最優先排除する。",
        ),
    ]
    for cid, did, title, content in rows:
        conn.execute(
            "INSERT INTO chunks (chunk_id, doc_id, title, content) VALUES (?, ?, ?, ?)",
            (cid, did, title, content),
        )
        conn.execute(
            "INSERT INTO chunks_fts (chunk_id, title, content) VALUES (?, ?, ?)",
            (cid, title, content),
        )
    conn.commit()
    conn.close()
    return SlimHybridDB(mod_id=mod_id, db_path=db_path, readonly=True)


class _RecordingCoreAdapter:
    """Stub core adapter recording system prompts and returning scripted replies."""

    def __init__(self, scripted_replies: list[str]) -> None:
        self._replies = list(scripted_replies)
        self.captured_messages: list[list[dict[str, str]]] = []
        self.call_count = 0
        self.lora_bridge = type("_LB", (), {"has_active_neural_lora": lambda self: True})()

    def generate_direct_chat(
        self,
        *,
        messages: list[dict[str, str]],
        max_new_tokens: int = 96,
        temperature: float = 0.25,
        cvec_phase_gate: bool = False,
        token_callback: Any = None,
    ) -> dict[str, Any]:
        self.captured_messages.append([dict(m) for m in messages])
        idx = min(self.call_count, len(self._replies) - 1)
        self.call_count += 1
        txt = self._replies[idx]
        return {
            "text": txt,
            "ttft_ms": 12.0,
            "tpot_ms": 10.0,
            "throughput_tok_s": 40.0,
            "tokens_generated": max(1, len(txt) // 2),
        }


def test_stage32_priority_topic_beats_generic_emotion_trigger() -> None:
    """A `priority=10` entity trigger must beat a `priority=0` generic emotion trigger on `"怖い"`."""
    bank = DialogueBank(_make_scifi_dialogue_bank())
    bridge = PersonaBridge()
    rules = _make_scifi_persona_rules()
    persona = bridge.distill(
        "WHO YOU ARE: Serena, callsign Serena. ROMANCE: you are dating the player.",
        [{"role": "user", "content": "照射ドローンは怖いよな"}],
        rules=rules,
    )
    res = bank.lookup(
        persona=persona,
        raw_user_query="照射ドローンは怖いよな",
        bridged_user_query="照射ドローンは怖いよな",
        system_text="",
        approach_multibeat=False,
        active_core_family="qwen3_1_7b_int4",
        mode_override="hybrid_bank_first",
    )
    assert res.direct_hit is True
    assert res.topic_id == "entity_beam_drone", f"Expected entity_beam_drone, got {res.topic_id}"
    assert "照射ドローン" in res.reply_text

    # Without entity keyword, generic `"怖い"` still routes to `generic_fear`
    res_gen = bank.lookup(
        persona=persona,
        raw_user_query="出撃前は怖いよな",
        bridged_user_query="出撃前は怖いよな",
        system_text="",
        approach_multibeat=False,
        active_core_family="qwen3_1_7b_int4",
        mode_override="hybrid_bank_first",
    )
    assert res_gen.direct_hit is True
    assert res_gen.topic_id == "generic_fear"


def test_stage32_domain_focus_keyword_detection() -> None:
    rules = _make_scifi_persona_rules()
    assert is_domain_focused_query("重甲殻獣を正面から倒す方法はあるか？", rules) is True
    assert is_domain_focused_query("照射ドローンの弱点を教えて", rules) is True
    # Romantic approaches override domain focus
    assert is_domain_focused_query("愛してるよ、重甲殻獣の話より二人きりでいたい", rules) is False
    assert is_domain_focused_query("今夜ずっとそばにいて", rules) is False
    # General chat without domain keyword
    assert is_domain_focused_query("今日の晩ごはん何かな", rules) is False


def test_stage32_intimate_partner_stage3_grounds_l2_and_blocks_evasion() -> None:
    """At `intimacy_stage == 3`, a domain query injects priority L2 facts and blocks evasive romance drift."""
    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        rules = _make_scifi_persona_rules()
        bank_data = _make_scifi_dialogue_bank()
        (mod_dir / "persona_rules.json").write_text(
            json.dumps(rules, ensure_ascii=False), encoding="utf-8"
        )
        (mod_dir / "dialogue_bank.json").write_text(
            json.dumps(bank_data, ensure_ascii=False), encoding="utf-8"
        )
        manifest = {
            "id": "test.scifi.domain.focus",
            "mod_kind": "roleplay_world",
            "components": {
                "persona_rules": {"path": "persona_rules.json"},
                "dialogue_bank": {"path": "dialogue_bank.json", "mode": "anchor_only"},
            },
        }
        db = _create_scifi_lore_db(mod_dir / "docs.db", "test.scifi.domain.focus")
        try:
            engine = RoleplayWorldEngine()
            # First attempt: evasive romance drift + 1.7B coinage (`そばを握って`)
            # Second attempt: still evasive -> must land on bank_fallback WITH L2 fact!
            stub_core = _RecordingCoreAdapter(
                [
                    "[shy] えっと…そのことは、よく分からないけど、私はあなたのそばを握ってあげるよ。",
                    "[shy] よくわからないけど、そんなことより今は二人でゆっくりしようよ。",
                ]
            )
            sys_prompt_raw = (
                "WHO YOU ARE: Serena, callsign Serena. Squad leader.\n"
                "ROMANCE: You are deeply in love and dating the player."
            )
            res = engine.run_turn(
                core_adapter=stub_core,
                messages=[
                    {"role": "system", "content": sys_prompt_raw},
                    {"role": "user", "content": "重甲殻獣の正面装甲って弱点はあるのか？"},
                ],
                dbs=[db],
                active_mod_id="test.scifi.domain.focus",
                mod_dir=mod_dir,
                manifest=manifest,
                dialogue_bank_mode="anchor_only",
            )

            assert res.persona is not None
            assert res.persona.intimacy_stage >= 2
            assert res.sanitize_meta.get("domain_focus") is True
            assert res.retried_for_purity is True
            assert res.dialogue_source == "bank_fallback"
            assert "よく分から" not in res.reply_text
            assert "そばを握" not in res.reply_text
            # L2 fact MUST be woven into the reply even at intimacy_stage >= 2
            assert "前面甲殻" in res.reply_text or "側背面" in res.reply_text

            # Verify first-attempt system prompt replaced romance drift & injected high-priority L2 header
            sent_sys = stub_core.captured_messages[0][0]["content"]
            assert "【専門質問応答優先】" in sent_sys
            assert "【質問に対する確定知識（最優先" in sent_sys
            assert "甘え・ドキドキ感" not in sent_sys
        finally:
            db.close()


def test_stage32_intimate_partner_stage3_accepts_grounded_llm_reply() -> None:
    """When Stage-3 LLM answers directly with the L2 fact, it succeeds on the first try without retry."""
    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        rules = _make_scifi_persona_rules()
        bank_data = _make_scifi_dialogue_bank()
        (mod_dir / "persona_rules.json").write_text(
            json.dumps(rules, ensure_ascii=False), encoding="utf-8"
        )
        (mod_dir / "dialogue_bank.json").write_text(
            json.dumps(bank_data, ensure_ascii=False), encoding="utf-8"
        )
        manifest = {
            "id": "test.scifi.domain.focus",
            "mod_kind": "roleplay_world",
            "components": {
                "persona_rules": {"path": "persona_rules.json"},
                "dialogue_bank": {"path": "dialogue_bank.json", "mode": "anchor_only"},
            },
        }
        db = _create_scifi_lore_db(mod_dir / "docs.db", "test.scifi.domain.focus")
        try:
            engine = RoleplayWorldEngine()
            stub_core = _RecordingCoreAdapter(
                [
                    "[serious] 重甲殻獣の前面甲殻は小口径弾を弾くから、正面勝負は避けて側背面へ回り込んでレールキャノンを撃ち込もうね。",
                ]
            )
            res = engine.run_turn(
                core_adapter=stub_core,
                messages=[
                    {
                        "role": "system",
                        "content": "WHO YOU ARE: Serena, callsign Serena. ROMANCE: you are dating the player.",
                    },
                    {"role": "user", "content": "重甲殻獣の正面装甲って弱点はあるのか？"},
                ],
                dbs=[db],
                active_mod_id="test.scifi.domain.focus",
                mod_dir=mod_dir,
                manifest=manifest,
                dialogue_bank_mode="anchor_only",
            )
            assert res.dialogue_source == "llm_freeform"
            assert res.retried_for_purity is False
            assert "側背面" in res.reply_text
            assert res.lore_chunk_ids == ("c_shell_01",)
        finally:
            db.close()


def test_stage32_ek_core_frozen_zero_bytes() -> None:
    out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "v0.2.0", "--", "poc/ek_core/"],
        text=True,
    )
    assert out == "", f"poc/ek_core/ must remain frozen (0 bytes diff), got {len(out)} chars"


def test_stage32_ungrounded_hallucination_lands_on_l2_fact() -> None:
    """When Stage-3 LLM fabricates an answer ignoring all novel L2 anchors, it retries and lands on L2 fact."""
    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        rules = _make_scifi_persona_rules()
        bank_data = _make_scifi_dialogue_bank()
        (mod_dir / "persona_rules.json").write_text(
            json.dumps(rules, ensure_ascii=False), encoding="utf-8"
        )
        (mod_dir / "dialogue_bank.json").write_text(
            json.dumps(bank_data, ensure_ascii=False), encoding="utf-8"
        )
        manifest = {
            "id": "test.scifi.domain.focus",
            "mod_kind": "roleplay_world",
            "components": {
                "persona_rules": {"path": "persona_rules.json"},
                "dialogue_bank": {"path": "dialogue_bank.json", "mode": "anchor_only"},
            },
        }
        db = _create_scifi_lore_db(mod_dir / "docs.db", "test.scifi.domain.focus")
        try:
            engine = RoleplayWorldEngine()
            # Scripted ungrounded fabrications ignoring all novel L2 anchors (`前面甲殻`/`側背面`/`レールキャノン`)
            stub_core = _RecordingCoreAdapter(
                [
                    "[surprised] そんなこと聞こえたわ、今朝からずっと見えないバリアを作ってるんだけどね。",
                    "[serious] そうだね、気持ちで押し切れば何とかなると思うよ。",
                ]
            )
            res = engine.run_turn(
                core_adapter=stub_core,
                messages=[
                    {
                        "role": "system",
                        "content": "WHO YOU ARE: Serena, callsign Serena. ROMANCE: you are dating the player.",
                    },
                    {"role": "user", "content": "重甲殻獣の正面装甲って弱点はあるのか？"},
                ],
                dbs=[db],
                active_mod_id="test.scifi.domain.focus",
                mod_dir=mod_dir,
                manifest=manifest,
                dialogue_bank_mode="anchor_only",
            )
            assert res.retried_for_purity is True
            assert res.dialogue_source == "bank_fallback"
            assert "バリア" not in res.reply_text
            assert "前面甲殻" in res.reply_text or "側背面" in res.reply_text
            # Small-core fast grounded landing skips unstable gen2 call
            assert stub_core.call_count == 1
        finally:
            db.close()


def _make_persona(
    *,
    gender: str,
    first_person: str,
    second_person: str,
    speech_register: str,
    role_label: str = "小隊員",
    intimacy_stage: int = 3,
) -> DistilledPersona:
    return DistilledPersona(
        character_name="Tester",
        gender=gender,
        gender_tier=1,
        gender_evidence="test",
        role_label=role_label,
        personality_key="steady",
        personality_label="冷静",
        situation_tags=(),
        intimacy_stage=intimacy_stage,
        intimacy_label="親密",
        romance_policy="proactive_intimate",
        first_person=first_person,
        second_person=second_person,
        tone_directive="自然な話し言葉。",
        romance_directive="",
        mood_tag_mode=True,
        allowed_mood_tags=("neutral", "happy", "shy", "sad", "annoyed", "surprised", "serious"),
        memory_hint="",
        distilled_system_ja="",
        source_chars=100,
        elapsed_ms=0.1,
        speech_register=speech_register,
    )


def test_stage32_1_polite_drift_catches_particles_and_mid_sentence() -> None:
    """Casual speaker using `〜されますよ。` or mid-sentence polite endings must trigger `register_drift:polite_on_casual`."""
    soft_female = _make_persona(gender="female", first_person="私", second_person="あなた", speech_register="casual")
    polite_female = _make_persona(gender="female", first_person="私", second_person="あなた", speech_register="polite")

    bad, reason = _needs_quality_retry(
        "[serious] 基本的には数秒で照射ロックが切断されますよ。遮蔽へ滑り込もうね。",
        "妨害煙幕はどのくらい効く？",
        soft_female,
    )
    assert bad is True
    assert reason == "register_drift:polite_on_casual"

    bad_mid, reason_mid = _needs_quality_retry(
        "[serious] 正面装甲は非常に硬いです。側面へ回り込んで撃とうね。",
        "重甲殻獣の弱点は？",
        soft_female,
    )
    assert bad_mid is True
    assert reason_mid == "register_drift:polite_on_casual"

    # Polite speaker must NOT be flagged
    bad_pol, _ = _needs_quality_retry(
        "[serious] 基本的には数秒で照射ロックが切断されますよ。遮蔽へ滑り込みましょう。",
        "妨害煙幕はどのくらい効く？",
        polite_female,
    )
    assert bad_pol is False


def test_stage32_1_soft_female_masculine_drift_guard() -> None:
    """Soft casual female (`あなた`) must reject rough masculine endings, while stern female (`お前`) is unaffected."""
    soft_female = _make_persona(gender="female", first_person="私", second_person="あなた", speech_register="casual")
    stern_female = _make_persona(
        gender="female", first_person="私", second_person="お前", speech_register="casual", role_label="指揮官"
    )

    bad, reason = _needs_quality_retry(
        "[serious] そうなんだが、正面から撃つのは危険だから、横移動で回り込むのが命だろう。",
        "重甲殻獣の正面装甲は抜ける？",
        soft_female,
    )
    assert bad is True
    assert reason == "register_drift:masculine_on_soft_female"

    # Stern commander (`お前`) is NOT blocked by soft-female masculine drift
    bad_stern, reason_stern = _needs_quality_retry(
        "[serious] そうなんだが、正面から撃つのは危険だから、横移動で回り込むのが確実だろう。",
        "重甲殻獣の正面装甲は抜ける？",
        stern_female,
    )
    assert reason_stern != "register_drift:masculine_on_soft_female"


def test_stage32_1_domain_numeric_hallucination_and_inversion_guard() -> None:
    """Domain-focus guard catches fabricated numeric durations (e.g. `1分間` vs `数秒`) and polarity inversion."""
    soft_female = _make_persona(gender="female", first_person="私", second_person="あなた", speech_register="casual")
    smoke_lore = (
        "妨害煙幕の有効時間: 光学妨害煙幕は数秒だけ照射ロックを切断する繋ぎであり、過信せず即座に遮蔽物へ滑り込む必要がある。",
    )
    bad_num, reason_num = _needs_quality_retry(
        "[serious] 妨害煙幕は1分間以内に照射ロックを切断する繋ぎだから、遮蔽物へ滑り込もうね。",
        "妨害煙幕はどのくらい防げる？",
        soft_female,
        domain_focus=True,
        has_lore=True,
        lore_snippets=smoke_lore,
    )
    assert bad_num is True
    assert reason_num == "domain_numeric_hallucination"

    # Polarity inversion: lore says `弾く`, reply affirmatively says `通り抜ける`
    armor_lore = (
        "重甲殻獣の正面装甲: 重甲殻獣の前面甲殻は小口径弾をすべて弾くため正面勝負は厳禁で、側背面へ回り込むのが定石だ。",
    )
    bad_inv, reason_inv = _needs_quality_retry(
        "[serious] 重甲殻獣の前面甲殻は小口径弾が通り抜けるから、側背面へ回り込もうね。",
        "重甲殻獣の正面装甲って弱点ある？",
        soft_female,
        domain_focus=True,
        has_lore=True,
        lore_snippets=armor_lore,
    )
    assert bad_inv is True
    assert reason_inv == "domain_ungrounded"


def test_stage32_1_adapt_lore_fact_all_five_tone_buckets_at_intimacy3() -> None:
    """Verify `_adapt_lore_fact_to_persona` and `build_contextual_fallback(..., domain_focus=True)` across all 5 tones."""
    bank = DialogueBank(_make_scifi_dialogue_bank())
    fact_rule = "重甲殻獣の前面甲殻は小口径弾を弾くため、側背面へ回り込むのが定石だ。"
    fact_dearu = "妨害煙幕は数秒だけ照射ロックを切る繋ぎである。"
    lore_snips = (f"重甲殻獣の対策: {fact_rule}",)

    cases = [
        (
            _make_persona(gender="female", first_person="私", second_person="あなた", speech_register="polite", intimacy_stage=3),
            "定石ですよ。",
            "対処しましょう。",
            "繋ぎです。",
        ),
        (
            _make_persona(gender="female", first_person="私", second_person="お前", speech_register="casual", role_label="指揮官", intimacy_stage=3),
            "定石だ。",
            "仕留めろ。",
            "繋ぎだ。",
        ),
        (
            _make_persona(gender="female", first_person="あたし", second_person="あんた", speech_register="casual", intimacy_stage=3),
            "定石だからね。",
            "立ち回ろう！",
            "繋ぎなんだよ。",
        ),
        (
            _make_persona(gender="female", first_person="私", second_person="あなた", speech_register="casual", intimacy_stage=3),
            "定石なのよ。",
            "対処しようね。",
            "繋ぎなの。",
        ),
        (
            _make_persona(gender="male", first_person="俺", second_person="お前", speech_register="casual", intimacy_stage=3),
            "定石だ。",
            "動こうぜ。",
            "繋ぎだ。",
        ),
    ]

    for persona, expect_fact_end, expect_closer_part, expect_dearu_end in cases:
        adapted_rule = _adapt_lore_fact_to_persona(fact_rule, persona)
        adapted_dearu = _adapt_lore_fact_to_persona(fact_dearu, persona)
        assert adapted_rule.endswith(expect_fact_end), f"{persona}: got {adapted_rule!r}"
        assert adapted_dearu.endswith(expect_dearu_end), f"{persona}: got {adapted_dearu!r}"

        fb = bank.build_contextual_fallback(
            persona=persona,
            user_query="重甲殻獣の弱点は？",
            lore_snippets=lore_snips,
            domain_focus=True,
        )
        assert fb is not None
        assert fb.startswith("[serious] "), f"Expected [serious] tag, got {fb!r}"
        assert expect_fact_end in fb, f"Expected {expect_fact_end!r} in {fb!r}"
        assert expect_closer_part in fb, f"Expected {expect_closer_part!r} in {fb!r}"
        # Soft casual female must NOT leak polite endings
        if persona.speech_register == "casual":
            bad_pol, _ = _needs_quality_retry(fb, "重甲殻獣の弱点は？", persona, domain_focus=True, has_lore=True, lore_snippets=lore_snips)
            assert bad_pol is False, f"Fallback failed quality gate for {persona}: {fb!r}"


def test_stage32_1_format_lore_snippet_strips_heading_duplication_and_stubs() -> None:
    """`_format_lore_snippet` must strip `doc::` prefixes and markdown heading lines, and drop heading-only stubs."""
    formatted = _format_lore_snippet(
        "05_tactics :: 光学妨害煙幕の有効時間",
        "## 光学妨害煙幕の有効時間\n携行する妨害煙幕は1回分のみで、照射ロックを切れる時間も数秒に過ぎないため過信せず遮蔽へ滑り込むのが鉄則だ。普段は地形リレーで前進する。",
        max_piece_chars=210,
    )
    assert formatted.startswith("光学妨害煙幕の有効時間: 携行する妨害煙幕は1回分のみで")
    assert formatted.count("光学妨害煙幕の有効時間") == 1
    assert formatted.endswith("。")
    # Heading-only stub must be skipped (empty string)
    assert _format_lore_snippet("02_hardware :: 機動兵器の装備概要", "# 機動兵器の装備概要\n") == ""


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
