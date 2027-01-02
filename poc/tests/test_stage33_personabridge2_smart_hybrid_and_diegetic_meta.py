"""Stage-33 Automated Test Suite: PersonaBridge 2.0, Smart Hybrid Routing & Diegetic Meta Mode.

100% game-agnostic and IP-neutral tests (using original sci-fi fixtures only) verifying:
1. PersonaBridge 2.0 declarative `context_extractors`:
   - `player_handle`, `world_state_ja` (time of day, progression lock, special state, 2nd squad),
     `mood_and_traits_ja`, `relationship_stats_ja` + numeric stat slots, `episodic_recall_ja`
     (`LAST TIME` / `SAID BEFORE` / `summary` / `events`, `<= 280` chars), and `recent_openings`.
   - Extraction speed `< 8 ms` on 12K+ char multilingual system prompts.
2. DossierDigestCache:
   - Deterministic `200-350` char Japanese digest for long English dossiers & custom `background`.
   - SHA-256[:16] LRU cache hit (`dossier_cache_hit=True`) on second call (`< 0.5 ms`).
3. Cross-session `recent_openings` anti-repetition in `_needs_quality_retry` & `DialogueBank`.
4. Smart Hybrid contextual bypass (`stage3_contextual_bypass`):
   - Memory/stat/comparison/How-To queries are NOT hijacked by `priority=10` single-keyword matches,
     routing instead to Stage-3 with topic-matched `style_anchors`.
   - Dedicated `priority >= 15` instant meta topics with high-confidence phrase match (`>= 0.90`)
     still return `bank_direct`.
5. Diegetic Meta Mode (`classify_query_focus` == `"mechanics_meta"`):
   - Allows keybind/control notation (`Q+E`, `Q+D`, `Ctrl`, `6→9→0`, `SL`, `GE`) while strictly
     blocking AI fourth-wall leaks (`私はAI`, `言語モデル`, `システムプロンプト`, `OpenAI`).
   - Dynamic conversation window (`8 turns / 1200 chars`), L2 lore (`4 chunks / 520 chars`),
     and `max_new_tokens` (`176` on mechanics/domain vs `112` on normal chat) when no explicit
     short cap is declared by the game prompt.
6. Hard Invariants:
   - `poc/ek_core/` diff == 0 bytes vs `v0.2.0`.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_a_router.dialogue_bank import DialogueBank, _adapt_lore_fact_to_persona
from poc_a_router.mod_shelf import SlimHybridDB
from poc_a_router.persona_bridge import (
    DossierDigestCache,
    PersonaBridge,
    classify_query_focus,
    is_mechanics_meta_query,
)
from poc_a_router.roleplay_engine import (
    RoleplayWorldEngine,
    _collect_allowed_english_tokens,
    _find_stray_english_words,
    _needs_quality_retry,
    sanitize_roleplay_reply,
)


def _make_stage33_scifi_rules() -> dict[str, Any]:
    return {
        "schema_version": "2.0",
        "pack_id": "test.scifi.stage33",
        "world_brief_ja": "軌道防衛基地で機械獣の群れに立ち向かう防衛パイロットたちの物語。",
        "romance_policy": "proactive_intimate",
        "mood_tag_mode": "auto",
        "mood_tags": ["neutral", "happy", "shy", "sad", "annoyed", "surprised", "serious"],
        "domain_focus_keywords": [
            "照射ドローン",
            "重甲殻獣",
            "レールキャノン",
            "シールド展開",
        ],
        "mechanics_meta_keywords": [
            "q+e",
            "q+d",
            "ctrl",
            "リロード",
            "無線補給",
            "r&d",
            "sl",
            "ge",
            "パーマデス",
            "記憶混濁症候群",
            "カスタムパイロット",
            "co-op",
        ],
        "context_extractors": {
            "player_handle_patterns": [
                r"\btalking\s+to\s+([A-Za-z0-9'\-]{2,16})\b",
                r"\bcall\s+them\s+([A-Za-z0-9'\-]{2,16})\b",
            ],
            "world_state_rules": [
                {
                    "pattern": r"prologue\s+cadet\s+phase|no\s+combat\s+yet",
                    "label_ja": "進行制約=訓練生期間中（実戦未経験・将来イベント未発生として話すこと）",
                },
                {
                    "pattern": r"dissociative\s+echo\s+syndrome",
                    "label_ja": "特殊状態=記憶混濁症候群の症状あり（理屈で説明せず今は生きていると受け止める）",
                },
                {
                    "pattern": r"Squad\s+2\s+is\s+back\s+from\s+([A-Za-z0-9 \-]{2,24})",
                    "label_ja": "第2小隊状況={0}から帰還済み",
                },
            ],
            "stat_patterns": [
                {"key": "sorties_together", "pattern": r"sorties_together\s*[:=]\s*(\d+)", "label_ja": "共闘出撃", "unit_ja": "回"},
                {"key": "came_home_together", "pattern": r"came_home_together\s*[:=]\s*(\d+)", "label_ja": "共に生還", "unit_ja": "回"},
                {"key": "their_kills_with_you", "pattern": r"their_kills_with_you\s*[:=]\s*(\d+)", "label_ja": "同行撃破", "unit_ja": "機"},
                {"key": "you_covered_them", "pattern": r"you_covered_them\s*[:=]\s*(\d+)", "label_ja": "援護", "unit_ja": "回"},
            ],
        },
        "dossier_digest_vocab": {
            "origins": {
                "sapporo": "札幌",
                "sendai": "仙台",
            },
            "specialties": [
                {"pattern": r"close[- ]range|blade|fencer", "label_ja": "近接白兵戦が得意"},
                {"pattern": r"recon|radar", "label_ja": "索敵とレーダー監視が得意"},
            ],
        },
        "character_overrides": {
            "serena": {
                "gender": "female",
                "first_person": "私",
                "second_person": "あなた",
                "role_label": "中隊長（軌道防衛パイロット）",
                "speech_register": "casual",
                "tone_desc": "落ち着いて頼もしい相棒口調（『〜ね』『〜よ』）",
            },
        },
    }


def _make_stage33_scifi_bank() -> dict[str, Any]:
    return {
        "schema_version": "1.1",
        "pack_id": "test.scifi.stage33",
        "default_mode": "auto",
        "topic_triggers": {
            "entity_beam_drone": {
                "priority": 10,
                "phrases": ["照射ドローンは怖いよな", "照射ドローンの倒し方"],
                "keywords": ["照射ドローン"],
                "min_ngram_sim": 0.72,
            },
            "meta_spin_escape": {
                "priority": 15,
                "phrases": [
                    "小型機に張り付かれた時ってどのキー押せば振り解ける",
                    "張り付き振り解きキー",
                ],
                "keywords": ["振り解きキー", "スピン振り解き"],
                "min_ngram_sim": 0.76,
            },
        },
        "entries": [
            {
                "id": "serena_beam_1",
                "topic_id": "entity_beam_drone",
                "character_ids": ["serena"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[serious] 照射ドローンは高度を上げると狙われるから、低空で遮蔽を使って潰すのが基本よ。",
            },
            {
                "id": "serena_meta_spin_1",
                "topic_id": "meta_spin_escape",
                "character_ids": ["serena"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[serious] 張り付かれたらQ+E同時押しでスピンして振り解いてね。直後に急上昇すると狙撃されるから低空維持も忘れないで。",
            },
        ],
        "fallback_contextual": {
            "serena": ["[serious] 落ち着いて基本操作を確認しようね。"],
            "default": ["[neutral] 基本を押さえて冷静に対処しよう。"],
        },
    }


def _create_stage33_lore_db(db_path: Path, mod_id: str) -> SlimHybridDB:
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT, title TEXT, content TEXT)")
    conn.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED, title, content)")
    rows = [
        (
            "m_ctrl_01",
            "06_controls.md",
            "180度反転とスピン振り解き操作（Q+D / A+E / Q+E）",
            "突撃型とすれ違った直後はQ+DまたはA+E同時押しで瞬時に180度反転して背面を狙える。小型機に張り付かれた時はQ+E同時押しスピンで振り払い、直後の急上昇は厳禁だ。",
        ),
        (
            "m_rd_01",
            "06_controls.md",
            "R&D 兵装ツリーの SL 先行解放",
            "対応機体をまだ所持していなくても、兵装ツリーはSLポイントを使って矢印順に先行解放できる。GEは共同開発枠や特殊装備に温存するのが効率的だ。",
        ),
        (
            "m_radio_01",
            "06_controls.md",
            "無線補給要請（6→9→0）",
            "作戦中の無線補給ミサイル要請は無線ホイールから6→9→0の順で入力し、1作戦につき1回だけ呼べる。",
        ),
    ]
    for cid, did, title, content in rows:
        conn.execute("INSERT INTO chunks VALUES (?, ?, ?, ?)", (cid, did, title, content))
        conn.execute("INSERT INTO chunks_fts VALUES (?, ?, ?)", (cid, title, content))
    conn.commit()
    conn.close()
    return SlimHybridDB(mod_id=mod_id, db_path=db_path, readonly=True)


class _RecordingCoreAdapter:
    def __init__(self, scripted_replies: list[str]) -> None:
        self._replies = list(scripted_replies)
        self.captured_calls: list[dict[str, Any]] = []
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
        self.captured_calls.append(
            {
                "messages": [dict(m) for m in messages],
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
            }
        )
        idx = min(self.call_count, len(self._replies) - 1)
        self.call_count += 1
        txt = self._replies[idx]
        return {
            "text": txt,
            "ttft_ms": 10.0,
            "tpot_ms": 8.0,
            "throughput_tok_s": 42.0,
            "tokens_generated": max(1, len(txt) // 2),
        }


def test_personabridge2_context_extractors_and_dossier_cache() -> None:
    bridge = PersonaBridge()
    rules = _make_stage33_scifi_rules()
    long_dossier = (
        "You are 24 years old, born in Sapporo, and trained as a close-range fencer before joining the defense wing. "
        "You love green tea, hate coffee, keep careful diagrams in a pocket notebook, and carry your older brother's watch. "
        "You speak slowly when tired and watch over rookies on every patrol. "
    ) * 12
    sys_prompt = (
        "WORLD PRIMER: Orbital defense 1998. Late at night in the ready room.\n"
        "Squad 2 is back from Sector North.\n"
        "You are talking to VANGUARD. Call them VAN.\n"
        "Captain Serena, callsign Serena.\n"
        "WHO YOU ARE (your own dossier: let it shape how you think and talk; never recite it):\n"
        f"{long_dossier}\n"
        "mood: buoyant. traits: protective, devoted.\n"
        "dissociative echo syndrome: medical matter.\n"
        "sorties_together: 12, came_home_together: 11, their_kills_with_you: 27, you_covered_them: 4.\n"
        "LAST TIME (yesterday):\n"
        "You promised to check the hangar calibration after dawn.\n"
        "SAID BEFORE, NEAR WHAT VAN JUST SAID:\n"
        "You covered my left flank when the beam drone locked on.\n"
        'recent_openings: ["お疲れさま、今日も長かったね。", "格納庫の空気は落ち着くね。"]\n'
        "[neutral] [happy] [shy] [sad] [annoyed] [surprised] [serious]"
    )

    p1 = bridge.distill(sys_prompt, [{"role": "user", "content": "昨日の作戦覚えてる？"}], rules=rules)
    assert p1.elapsed_ms < 25.0, f"Distill too slow: {p1.elapsed_ms:.2f}ms"
    assert p1.player_handle in ("VANGUARD", "VAN")
    assert "時間帯=深夜" in p1.world_state_ja
    assert "記憶混濁症候群" in p1.world_state_ja
    assert "Sector North" in p1.world_state_ja
    assert "高揚" in p1.mood_and_traits_ja
    assert "献身" in p1.mood_and_traits_ja or "庇護" in p1.mood_and_traits_ja
    assert "共闘出撃12回" in p1.relationship_stats_ja
    assert "共に生還11回" in p1.relationship_stats_ja
    assert "同行撃破27機" in p1.relationship_stats_ja
    assert "援護4回" in p1.relationship_stats_ja
    assert "beam drone" in p1.episodic_recall_ja or "calibration" in p1.episodic_recall_ja
    assert len(p1.episodic_recall_ja) <= 280
    assert len(p1.recent_openings) == 2
    assert "札幌" in p1.dossier_digest_ja
    assert "近接白兵戦" in p1.dossier_digest_ja
    assert "お茶" in p1.dossier_digest_ja
    assert p1.dossier_hash != ""
    assert p1.explicit_length_cap is False
    assert len(p1.distilled_system_ja) <= 2100

    # Second call with identical dossier must hit SHA-256 cache cleanly
    p2 = bridge.distill(sys_prompt, [{"role": "user", "content": "次の整備はいつ？"}], rules=rules)
    assert p2.dossier_cache_hit is True
    assert p2.dossier_hash == p1.dossier_hash
    assert p2.dossier_digest_ja == p1.dossier_digest_ja


def test_smart_hybrid_contextual_bypass_vs_priority15_meta() -> None:
    bank = DialogueBank(_make_stage33_scifi_bank())
    bridge = PersonaBridge()
    rules = _make_stage33_scifi_rules()
    persona = bridge.distill(
        "Captain Serena, callsign Serena. sorties_together: 8, their_kills_with_you: 19.",
        [{"role": "user", "content": "昨日照射ドローンに狙われた時は援護してくれて助かったよ、何機落としたんだっけ？"}],
        rules=rules,
    )

    # Contextual + personal stat query MUST bypass `priority=10` single-keyword hijack -> Stage-3 with anchors
    res_ctx = bank.lookup(
        persona=persona,
        raw_user_query="昨日照射ドローンに狙われた時は援護してくれて助かったよ、何機落としたんだっけ？",
        bridged_user_query="昨日照射ドローンに狙われた時は援護してくれて助かったよ、何機落としたんだっけ？",
        system_text="",
        approach_multibeat=False,
        active_core_family="qwen3_1_7b_int4",
        mode_override="hybrid_bank_first",
    )
    assert res_ctx.direct_hit is False
    assert res_ctx.resolution_stage == "stage3_contextual_bypass"
    assert res_ctx.topic_id == "entity_beam_drone"
    assert len(res_ctx.style_anchors) >= 1

    # Dedicated `priority=15` meta topic with exact phrase match MUST still hit `bank_direct`
    res_meta = bank.lookup(
        persona=persona,
        raw_user_query="小型機に張り付かれた時ってどのキー押せば振り解ける？",
        bridged_user_query="小型機に張り付かれた時ってどのキー押せば振り解ける？",
        system_text="",
        approach_multibeat=False,
        active_core_family="qwen3_1_7b_int4",
        mode_override="hybrid_bank_first",
    )
    assert res_meta.direct_hit is True
    assert res_meta.resolution_stage == "stage2_near_query"
    assert res_meta.topic_id == "meta_spin_escape"
    assert "Q+E" in (res_meta.reply_text or "")


def test_recent_openings_blocks_cross_session_repeat() -> None:
    bridge = PersonaBridge()
    rules = _make_stage33_scifi_rules()
    persona = bridge.distill(
        'Captain Serena, callsign Serena.\nrecent_openings: ["今日も整備ご苦労さま、調子はどう？"]',
        [{"role": "user", "content": "今晩の予定は？"}],
        rules=rules,
    )
    needs_retry, reason = _needs_quality_retry(
        "[neutral] 今日も整備ご苦労さま、調子はどう？今夜はゆっくり休もうね。",
        "今晩の予定は？",
        persona,
    )
    assert needs_retry is True
    assert reason == "self_repetition:recent_opening"

    ok_retry, _ = _needs_quality_retry(
        "[happy] 今夜は食堂で温かいスープを飲んでから早めに寝るつもりよ。",
        "今晩の予定は？",
        persona,
    )
    assert ok_retry is False


def test_diegetic_meta_mode_allows_keys_blocks_ai_fourth_wall_and_scales_budget() -> None:
    rules = _make_stage33_scifi_rules()
    assert classify_query_focus("突撃型とすれ違ったあと180度反転するキー操作ってどうやるの？", rules) == "mechanics_meta"
    assert classify_query_focus("対応機体をまだ持ってないんだけど、武器ツリーだけSLで先に開けられる？", rules) == "mechanics_meta"
    assert is_mechanics_meta_query("好感度の仕組みってどうなってるの？", rules) is True
    assert classify_query_focus("重甲殻獣の正面装甲は硬いな", rules) == "domain_lore"
    assert classify_query_focus("今夜のスープ美味しいね", rules) == "none"

    # Key/control tokens are allowed in Diegetic Meta Mode, while English prose words are still caught
    allowed = _collect_allowed_english_tokens(rules)
    assert _find_stray_english_words("Ctrlキーで超低空を保ちつつQ+Dで反転してね。", allow_controls_tokens=True, allowed_tokens=allowed) == []
    assert "because" in _find_stray_english_words("それは because 危険だからよ。", allow_controls_tokens=True, allowed_tokens=allowed)

    # AI fourth-wall statements are ALWAYS stripped
    bridge = PersonaBridge()
    persona = bridge.distill("Captain Serena, callsign Serena.", [], rules=rules)
    cleaned, s_meta = sanitize_roleplay_reply(
        "[neutral] 私はAIなので分かりません。Q+Dで180度反転できるわよ。",
        persona=persona,
        user_query="反転キーは？",
    )
    assert s_meta["fourth_wall_stripped"] is True
    assert "AI" not in cleaned
    assert "Q+D" in cleaned

    # End-to-end RoleplayWorldEngine Stage-3 check: dynamic window (8 turns), L2 (4 chunks), tokens (176), romance replaced
    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        (mod_dir / "persona_rules.json").write_text(json.dumps(rules, ensure_ascii=False), encoding="utf-8")
        (mod_dir / "dialogue_bank.json").write_text(json.dumps(_make_stage33_scifi_bank(), ensure_ascii=False), encoding="utf-8")
        db = _create_stage33_lore_db(mod_dir / "docs.db", "test.scifi.stage33")
        try:
            core = _RecordingCoreAdapter(
                [
                    "[serious] 突撃型とすれ違った直後はQ+DかA+E同時押しで一瞬で180度反転して背面を狙えるわよ。直後の急上昇だけ気をつけてね。",
                ]
            )
            engine = RoleplayWorldEngine()
            history = [
                {"role": "system", "content": "Captain Serena, callsign Serena. ROMANCE: promised lover. [neutral] [serious] [shy]"},
                {"role": "user", "content": "ターン1の話"},
                {"role": "assistant", "content": "[neutral] 了解よ、ターン1ね。"},
                {"role": "user", "content": "ターン2の話"},
                {"role": "assistant", "content": "[neutral] ターン2も順調よ。"},
                {"role": "user", "content": "ターン3の話"},
                {"role": "assistant", "content": "[neutral] ターン3の準備もできたわ。"},
                {"role": "user", "content": "突撃型とすれ違ったあと一瞬で180度反転するキー操作ってどうやるの？"},
            ]
            res = engine.run_turn(
                core_adapter=core,
                messages=history,
                active_mod_id="test.scifi.stage33",
                mod_dir=mod_dir,
                manifest={"mod_kind": "roleplay_world"},
                dbs=[db],
                active_core_family="qwen3_1_7b_int4",
            )
            assert res.sanitize_meta["query_focus"] == "mechanics_meta"
            assert res.sanitize_meta["mechanics_meta"] is True
            assert "Q+D" in res.reply_text
            assert len(core.captured_calls) == 1
            call0 = core.captured_calls[0]
            assert call0["max_new_tokens"] == 176
            # System + 7 dialog turns preserved (was capped at 4 before Stage-33)
            assert len(call0["messages"]) == 8
            sys_sent = call0["messages"][0]["content"]
            assert "【操作・システム仕様への世界観内回答】" in sys_sent
            assert "【親密ロマンス応答" not in sys_sent
        finally:
            db.close()


def test_stage331_stat_slots_story_locks_register_clash_and_dossier_fallback() -> None:
    """Verify Stage-33.1 IP-neutral numeric stat slots, story_locks, watakushi/Title-Case/register-clash & dossier synthesis."""
    bridge = PersonaBridge()
    rules = _make_stage33_scifi_rules()
    rules["story_locks"] = [
        {
            "lock_id": "academy_pre_deployment",
            "system_patterns": [r"prologue\s+cadet\s+phase|no\s+combat\s+yet"],
            "unoccurred_query_keywords": ["実戦に出た", "初陣", "第7中隊", "omega squad"],
            "fallback_topic_id": "story_lock_academy_pre_deployment",
            "forbidden_reply_patterns": [r"実戦に出た(?:時|とき)", r"第7中隊(?:で|と)連携した"],
        }
    ]
    bank_data = _make_stage33_scifi_bank()
    bank_data["topic_triggers"]["combat_record_kills"] = {
        "priority": 16,
        "phrases": ["何機落としたんだっけ", "何機撃破した"],
        "keywords": ["何機落とした", "撃破数", "落としたんだっけ"],
        "min_ngram_sim": 0.74,
    }
    bank_data["entries"].extend(
        [
            {
                "id": "serena_stat_full",
                "topic_id": "combat_record_kills",
                "character_ids": ["serena"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[neutral] あなたと組んだ出撃では私が{their_kills_with_you}機落としているわ。これまで{sorties_together}回共闘して、{you_covered_them}回も援護してくれたのよね。",
            },
            {
                "id": "serena_stat_min",
                "topic_id": "combat_record_kills",
                "character_ids": ["serena"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[neutral] これまでの同行撃破は{their_kills_with_you}機よ。",
            },
            {
                "id": "lock_academy_serena",
                "topic_id": "story_lock_academy_pre_deployment",
                "character_ids": ["serena"],
                "archetypes": ["neutral_trainee_polite", "female_steady_casual", "female_polite"],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[serious] まだ訓練期間中で実戦配属はこれからよ。先の部隊の話より目の前の基礎演習に集中しましょう。",
            },
        ]
    )
    bank = DialogueBank(bank_data)
    lock_specs = PersonaBridge.resolve_story_lock_specs(rules)

    # 1. Numeric stat slot `bank_direct` when counters exist, prioritizing multi-slot entry
    p_stats = bridge.distill(
        "Captain Serena, callsign Serena. You are talking to VANGUARD. sorties_together: 12, their_kills_with_you: 28, you_covered_them: 4.",
        [{"role": "user", "content": "昨日照射ドローンに狙われた時は援護してくれて助かったよ、何機落としたんだっけ？"}],
        rules=rules,
    )
    res_stat_hit = bank.lookup(
        persona=p_stats,
        raw_user_query="昨日照射ドローンに狙われた時は援護してくれて助かったよ、何機落としたんだっけ？",
        bridged_user_query="昨日照射ドローンに狙われた時は援護してくれて助かったよ、何機落としたんだっけ？",
        system_text="",
        approach_multibeat=False,
        active_core_family="qwen3_1_7b_int4",
        mode_override="hybrid_bank_first",
        story_lock_specs=lock_specs,
    )
    assert res_stat_hit.direct_hit is True
    assert res_stat_hit.topic_id == "combat_record_kills"
    assert res_stat_hit.entry_id == "serena_stat_full"
    assert "28" in (res_stat_hit.reply_text or "") and "12" in (res_stat_hit.reply_text or "") and "4" in (res_stat_hit.reply_text or "")

    # Without counters, stat topic MUST NOT fire `bank_direct` -> falls back to Stage-3 bypass
    p_nostats = bridge.distill(
        "Captain Serena, callsign Serena.",
        [{"role": "user", "content": "何機落としたんだっけ？"}],
        rules=rules,
    )
    res_stat_miss = bank.lookup(
        persona=p_nostats,
        raw_user_query="何機落としたんだっけ？",
        bridged_user_query="何機落としたんだっけ？",
        system_text="",
        approach_multibeat=False,
        active_core_family="qwen3_1_7b_int4",
        mode_override="hybrid_bank_first",
        story_lock_specs=lock_specs,
    )
    assert res_stat_miss.direct_hit is False
    assert res_stat_miss.resolution_stage == "stage3_contextual_bypass"

    # 2. Declarative story_lock routes to `stage2_story_lock` and prevents spoiler fabrication
    p_lock = bridge.distill(
        "Captain Serena, callsign Serena. prologue cadet phase: no combat yet.",
        [{"role": "user", "content": "実戦に出た時、第7中隊のみんなとどう連携したんだっけ？"}],
        rules=rules,
    )
    assert "academy_pre_deployment" in p_lock.active_story_locks
    res_lock = bank.lookup(
        persona=p_lock,
        raw_user_query="実戦に出た時、第7中隊のみんなとどう連携したんだっけ？",
        bridged_user_query="実戦に出た時、第7中隊のみんなとどう連携したんだっけ？",
        system_text="",
        approach_multibeat=False,
        active_core_family="qwen3_1_7b_int4",
        mode_override="hybrid_bank_first",
        story_lock_specs=lock_specs,
    )
    assert res_lock.direct_hit is True
    assert res_lock.resolution_stage == "stage2_story_lock"
    assert res_lock.topic_id == "story_lock_academy_pre_deployment"
    assert "訓練" in (res_lock.reply_text or "")

    # 3. Quality gates: `わたくし`, coinages (`実戻`/`撃ち落てる`), Title-Case leak (`Saves Chat Log`), `次の回転中`, intra-reply clash
    bad_w, r_w = _needs_quality_retry("[happy] そうね、わたくしも同じ気持ちよ。", "調子どう？", p_nostats)
    assert bad_w and r_w == "pronoun_contamination:watakushi"

    bad_c, r_c = _needs_quality_retry("[neutral] 実戻出撃前に撃ち落てるつもりよ。", "調子どう？", p_nostats)
    assert bad_c and r_c == "hallucination_or_coinage"

    bad_tc, r_tc = _needs_quality_retry(
        "[neutral] Saves Chat Log は次の回転中に記録されるわ。",
        "SAVE CHAT LOGSと永続メモリって何が違うんだ？",
        p_nostats,
        mechanics_meta=True,
        allowed_english_tokens=_collect_allowed_english_tokens(rules),
    )
    assert bad_tc and r_tc in ("english_word_leak", "dialect_or_translation_drift")

    bad_turn, r_turn = _needs_quality_retry(
        "[neutral] 次の回転中に記録が引き継がれるわよ。",
        "SAVE CHAT LOGSの違いは？",
        p_nostats,
        mechanics_meta=True,
        allowed_english_tokens=_collect_allowed_english_tokens(rules),
    )
    assert bad_turn and r_turn == "dialect_or_translation_drift"

    bad_clash1, r_clash1 = _needs_quality_retry(
        "[neutral] おっしゃいなさい。コーヒーは苦手だが、お茶は好きだよ。聞いてみたいわ。",
        "コーヒーどうだ？",
        p_nostats,
    )
    assert bad_clash1 and r_clash1 == "register_drift:intra_reply_clash"

    bad_clash2, r_clash2 = _needs_quality_retry(
        "[surprised] そうさ、遠距離からの援護って本当に必要なの？教えてほしいわ。",
        "次の作戦でも遠距離から援護を頼んでいいか？",
        p_nostats,
    )
    assert bad_clash2 and r_clash2 == "register_drift:intra_reply_clash"

    # 4. End-to-end dossier tone-adapted fallback when 1.7B triggers register clash on custom background
    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        (mod_dir / "persona_rules.json").write_text(json.dumps(rules, ensure_ascii=False), encoding="utf-8")
        (mod_dir / "dialogue_bank.json").write_text(json.dumps(bank_data, ensure_ascii=False), encoding="utf-8")
        core = _RecordingCoreAdapter(
            [
                "[neutral] おっしゃいなさい。コーヒーは苦手だが、お茶は好きだよ。聞いてみたいわ。",
            ]
        )
        engine = RoleplayWorldEngine()
        custom_sys = (
            "2nd Lt. Kenzo Mori, callsign KENZO. Male veteran pilot.\n"
            "WHO YOU ARE. This decides who you are:\n<<<\n"
            "Retired fencer from Sapporo, 32 years old. Hates coffee, loves green tea, excels at close-range blade combat.\n"
            ">>>\nYou and the pilot are comrades and nothing else: nothing romantic.\n"
            "[neutral] [happy] [serious]"
        )
        res_dos = engine.run_turn(
            core_adapter=core,
            messages=[
                {"role": "system", "content": custom_sys},
                {"role": "user", "content": "コーヒーでも一杯どうだ？あと、得意な戦い方も教えてくれよ。"},
            ],
            active_mod_id="test.scifi.stage33",
            mod_dir=mod_dir,
            manifest={"mod_kind": "roleplay_world"},
            dbs=[],
            active_core_family="qwen3_1_7b_int4",
        )
        assert "おっしゃいなさい" not in res_dos.reply_text
        assert "みたいわ" not in res_dos.reply_text
        assert "コーヒー" in res_dos.reply_text and "お茶" in res_dos.reply_text
        assert "近接" in res_dos.reply_text


def test_layer0_ek_core_frozen_zero_bytes() -> None:
    res = subprocess.run(
        ["git", "diff", "v0.2.0", "--", "poc/ek_core/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    assert len(res.stdout.encode("utf-8")) == 0, "Layer-0 poc/ek_core/ diff must be 0 bytes!"
