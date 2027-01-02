"""Stage-31 Automated Test Suite: Hybrid DialogueBank, Grounded Freeform Gates & Route 2/3 Fixes.

100% game-agnostic and IP-neutral unit & integration tests verifying:
1. Workstream A:
   - `manifest.json["components"]["dialogue_bank"]` loading + path-traversal rejection + mtime cache.
   - Tier-aware mode switching (`auto`: `<= 2B` -> `hybrid_bank_first`, `>= 3B` -> `anchor_only`;
     explicit `hybrid_bank_first` / `anchor_only` / `off`).
   - 3-stage topic resolution:
     * Stage 1 (`UtteranceBridge` exact/template + `SCENE DIRECTION` multibeat)
     * Stage 2 (typed near-query phrase/keyword/char-ngram match vs out-of-domain freeform bypass)
     * Stage 3 (`style_anchors` returned for freeform LLM generation)
   - Character-specific priority over archetype fallback, intimacy range matching, multibeat match,
     forbidden-term & rejected-draft 100% exclusion.
   - Dynamic context slot substitution (`{comrade}`, `{home}` with `slot_translations`, `{mission}`,
     `{first_person}`, `{second_person}`) and zero-placeholder fallback when slot is absent.
   - Zero-repeat conversation rotation across 3+ consecutive identical clicks (`< 5 ms`).
2. Workstream B:
   - Freeform LLM generation receives `style_anchors`, uses `temperature=0.25` default,
     catches second-person mixing (`お前`+`あなた`) and hallucination/coinage patterns,
     and lands safely on `bank_fallback` (`dialogue_source="bank_fallback"`) with 0% broken output.
   - Route 3 (`dossier_generation`) enforces 2nd-person subject POV (`"You are ..."`), retries &
     repairs mentor/third-person drift (`"his mentor"` / `"He is"`).
   - Route 2 (`structured_json_planner`) completes missing `start` & `objectives` keys using
     generated `groups` IDs.
3. Hard Invariants:
   - `poc/ek_core/` diff == 0 bytes vs `v0.2.0`.
   - Zero game IP tokens in `engram-kernel-ai` Stage-31 files.
   - Zero `torch` import in `dialogue_bank.py` & `roleplay_engine.py` (blocked-import subprocess test).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_a_router.dialogue_bank import (
    DialogueBank,
    resolve_dialogue_bank_spec,
    resolve_effective_bank_mode,
)
from poc_a_router.roleplay_engine import (
    RP_SUBROUTE_APPROACH_MULTIBEAT,
    RP_SUBROUTE_CHAT,
    RP_SUBROUTE_DOSSIER,
    RP_SUBROUTE_JSON_PLANNER,
    RoleplayWorldEngine,
)


def _sample_bank_payload() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "pack_id": "test.generic.rp",
        "default_mode": "auto",
        "slot_translations": {
            "home": {"northport": "ノースポート", "riverbend": "リバーベンド"},
        },
        "utterance_topic_map": {
            "tell me about yourself.": {"topic_id": "about_yourself"},
            "how are you holding up?": {"topic_id": "holding_up"},
            "i keep thinking about %s. you knew them.": {"topic_id": "memorial_comrade", "arg0_slot": "comrade"},
            "how's your family in %s? any word?": {"topic_id": "family_home", "arg0_slot": "home"},
        },
        "scene_direction_topics": [
            {"topic_id": "lounge_coffee", "keywords": ["coffee", "cup", "drink"]},
            {"topic_id": "lounge_sofa", "keywords": ["sofa", "couch", "sit"]},
            {"topic_id": "lounge_general", "keywords": []},
        ],
        "topic_triggers": {
            "about_yourself": {
                "phrases": ["自己紹介して", "君自身のことを教えて", "経歴を教えて"],
                "keywords": ["自己紹介", "経歴"],
                "min_ngram_sim": 0.72,
            },
            "holding_up": {
                "phrases": ["調子はどう", "元気にしてる"],
                "keywords": ["調子はどう"],
                "min_ngram_sim": 0.74,
            },
        },
        "entries": [
            {
                "id": "elena_about_1",
                "topic_id": "about_yourself",
                "character_ids": ["elena"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[neutral] 私は北部防衛隊で五年飛んできた指揮官だ。部下を一人も無駄死にさせないのが信条だな。",
            },
            {
                "id": "elena_about_2",
                "topic_id": "about_yourself",
                "character_ids": ["elena"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[serious] 厳しいと言われることも多いが、お前たちが生きて夕飯の席に戻れるなら嫌われ役でも構わん。",
            },
            {
                "id": "elena_about_3",
                "topic_id": "about_yourself",
                "character_ids": ["elena"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[happy] 堅苦しい経歴話より、休日に濃いコーヒーを淹れる方が性に合っているんだがな。お前も一杯どうだ。",
            },
            {
                "id": "elena_hold_1",
                "topic_id": "holding_up",
                "character_ids": ["elena"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[neutral] 体調は万全だ。FORBIDDEN_TOKEN の噂など気にするな。",
            },
            {
                "id": "elena_hold_2",
                "topic_id": "holding_up",
                "character_ids": ["elena"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[neutral] 書類も片付いて調子は悪くない。お前こそ次の出撃に備えて少し休んでおけ。",
            },
            {
                "id": "elena_mem_slot",
                "topic_id": "memorial_comrade",
                "character_ids": ["elena"],
                "archetypes": ["female_steady_casual"],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[sad] {comrade}のことは今でも忘れない。{comrade}の分までお前たちは必ず生きて戻るぞ。",
            },
            {
                "id": "elena_mem_generic",
                "topic_id": "memorial_comrade",
                "character_ids": ["elena"],
                "archetypes": ["female_steady_casual"],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[sad] 先に逝った仲間の分まで、私たちが前を向いて生き抜くしかないな。",
            },
            {
                "id": "arch_home_slot",
                "topic_id": "family_home",
                "character_ids": [],
                "archetypes": ["female_steady_casual", "female_default_casual"],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[happy] {home}の家族からは先週手紙が届いたよ。みんな無事で元気にやっているみたいだ。",
            },
            {
                "id": "arch_home_generic",
                "topic_id": "family_home",
                "character_ids": [],
                "archetypes": ["female_steady_casual", "female_default_casual"],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[neutral] 実家のみんなも何とか踏ん張ってくれているよ。だからこそ、ここで食い止めないとな。",
            },
            {
                "id": "mb_coffee_1",
                "topic_id": "lounge_coffee",
                "character_ids": ["elena"],
                "archetypes": ["female_steady_casual"],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": True,
                "text": "[neutral] おい、今少し時間があるか。\n[happy] 温かいコーヒーを二杯淹れてきたんだ、一緒に飲まないか？",
            },
        ],
        "fallback_contextual": {
            "elena": [
                "[neutral] なるほど、お前らしい視点だな。次の整備の合間にでももう少し詳しく聞かせてくれ。",
                "[serious] 悪くない問いだ。焦らず状況を見極めてから動くのが一番確かだぞ。",
            ],
            "default": [
                "[neutral] なるほど、そう考えるんですね。落ち着いて一緒に整理してみましょう。",
            ],
        },
    }


def _sample_rules() -> dict[str, Any]:
    return {
        "mood_tag_mode": "auto",
        "conditional_forbidden_terms": [
            {"terms": ["FORBIDDEN_TOKEN"], "allow_if_system_contains_any": ["allow_forbidden_hook"]}
        ],
        "character_overrides": {
            "elena": {
                "gender": "female",
                "role_label": "大尉（指揮官）",
                "speech_register": "casual",
                "first_person": "私",
                "second_person": "お前",
                "tone_desc": "毅然とした女性指揮官口調（〜だ・〜だな・〜しろ）",
            }
        },
    }


def _sample_utterances() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "player_utterances": {
            "exact": {
                "Tell me about yourself.": {"ja": "君自身のことを教えてくれ。", "category": "quick"},
                "How are you holding up?": {"ja": "調子はどうだ？", "category": "quick"},
            },
            "templates": [
                {
                    "en": "I keep thinking about %s. You knew them.",
                    "regex": r"^I keep thinking about (?P<arg0>.+?)\. You knew them\.$",
                    "ja_template": "{arg0}のことを思い出してしまうんだ。君も知っていたはずだ。",
                    "category": "ask_about",
                },
                {
                    "en": "How's your family in %s? Any word?",
                    "regex": r"^How's your family in (?P<arg0>.+?)\? Any word\?$",
                    "ja_template": "{arg0}にいる家族はどうしてる？ 何か連絡はあったか？",
                    "category": "ask_about",
                },
            ],
        },
        "npc_greetings": {"exact": {}, "templates": []},
    }


class _MockCore:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.lora_bridge = type("_LB", (), {"has_active_neural_lora": lambda self: True})()

    def generate_direct_chat(
        self,
        *,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        cvec_phase_gate: bool,
        token_callback: Any = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "messages": messages,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "cvec_phase_gate": cvec_phase_gate,
            }
        )
        txt = self._responses.pop(0) if self._responses else "[neutral] 悪くない考えだな、お前。"
        return {"text": txt, "ttft_ms": 4.0, "tpot_ms": 1.0, "tokens_generated": 18, "throughput_tok_s": 50.0}


def test_workstream_a_tier_mode_rotation_slots_and_security() -> None:
    # 1. Tier-aware mode resolution (`<= 2B` -> hybrid_bank_first, `>= 3B` -> anchor_only)
    assert resolve_effective_bank_mode("auto", active_core_family="qwen3-1.7b-52k") == "hybrid_bank_first"
    assert resolve_effective_bank_mode("auto", active_core_family="ek-1.16b-52k") == "hybrid_bank_first"
    assert resolve_effective_bank_mode("auto", active_core_family="qwen3-4b-instruct") == "anchor_only"
    assert resolve_effective_bank_mode("auto", active_model_id="local-3b-hq") == "anchor_only"
    assert resolve_effective_bank_mode("anchor_only", active_core_family="qwen3-1.7b-52k") == "anchor_only"
    assert resolve_effective_bank_mode("off", active_core_family="qwen3-1.7b-52k") == "off"

    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        # Path traversal guard
        bad_manifest = {"components": {"dialogue_bank": {"path": "../outside.json", "mode": "auto"}}}
        p_bad, _ = resolve_dialogue_bank_spec(mod_dir, bad_manifest)
        assert p_bad is None

        (mod_dir / "persona_rules.json").write_text(json.dumps(_sample_rules(), ensure_ascii=False), encoding="utf-8")
        (mod_dir / "utterance_bridge.json").write_text(json.dumps(_sample_utterances(), ensure_ascii=False), encoding="utf-8")
        (mod_dir / "dialogue_bank.json").write_text(json.dumps(_sample_bank_payload(), ensure_ascii=False), encoding="utf-8")
        manifest = {"components": {"dialogue_bank": {"path": "dialogue_bank.json", "mode": "auto"}}}

        elena_sys = (
            "Captain Elena, callsign ELENA.\n"
            "WHO YOU ARE:\nSquadron commander.\n"
            "The [word] at the start picks the face: [neutral] [happy] [shy] [sad] [annoyed] [surprised] [serious]\n"
        )
        eng = RoleplayWorldEngine()
        eng.prewarm_mod(mod_dir, manifest)
        core = _MockCore([])

        # 2. 3 consecutive identical clicks -> 3 distinct variations, < 25 ms, zero LLM calls!
        replies: list[str] = []
        hist: list[dict[str, str]] = [{"role": "system", "content": elena_sys}]
        for _ in range(3):
            res = eng.run_turn(
                core_adapter=core,
                messages=[*hist, {"role": "user", "content": "Tell me about yourself."}],
                active_mod_id="test.rp",
                mod_dir=mod_dir,
                manifest=manifest,
                dbs=[],
                active_core_family="qwen3-1.7b-52k",
            )
            assert res.dialogue_source == "bank_direct"
            assert res.matched_topic_id == "about_yourself"
            assert res.turn_wall_ms < 25.0
            assert len(core.calls) == 0
            replies.append(res.reply_text)
            hist.append({"role": "user", "content": "Tell me about yourself."})
            hist.append({"role": "assistant", "content": res.reply_text})
        assert len(set(replies)) == 3, f"Expected 3 unique variations, got {replies}"

        # 3. Forbidden term exclusion: elena_hold_1 contains FORBIDDEN_TOKEN and MUST be skipped
        res_hold = eng.run_turn(
            core_adapter=core,
            messages=[{"role": "system", "content": elena_sys}, {"role": "user", "content": "How are you holding up?"}],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert res_hold.dialogue_source == "bank_direct"
        assert "FORBIDDEN_TOKEN" not in res_hold.reply_text
        assert len(core.calls) == 0

        # 4. Dynamic slot substitution: comrade + home (with Japanese translation) + missing-slot safe fallback
        res_mem = eng.run_turn(
            core_adapter=core,
            messages=[{"role": "system", "content": elena_sys}, {"role": "user", "content": "I keep thinking about Alex. You knew them."}],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert res_mem.dialogue_source == "bank_direct"
        assert "Alex" in res_mem.reply_text and "{" not in res_mem.reply_text

        clara_sys = "1st Lt. Clara, callsign CLARA.\nWHO YOU ARE:\nSteady female pilot.\nThe [word] at the start picks the face: [neutral] [happy]\n"
        res_home = eng.run_turn(
            core_adapter=core,
            messages=[{"role": "system", "content": clara_sys}, {"role": "user", "content": "How's your family in Northport? Any word?"}],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert res_home.dialogue_source == "bank_direct"
        assert "ノースポート" in res_home.reply_text and "{" not in res_home.reply_text

        # Missing slot safety: trigger memorial_comrade directly with no comrade anywhere -> picks generic slot-free line
        bank = DialogueBank(_sample_bank_payload())
        dp_elena = eng._bridge.distill(elena_sys, [{"role": "user", "content": "仲間の話"}], rules=_sample_rules())
        sel_no_slot = bank._select_candidate(
            topic_id="memorial_comrade",
            persona=dp_elena,
            approach_multibeat=False,
            slots={"first_person": "私", "second_person": "お前"},
            prev_assistant_replies=(),
            rotation=None,
            mod_id="test.rp",
        )
        assert sel_no_slot is not None
        assert "{" not in sel_no_slot[1] and "}" not in sel_no_slot[1]

        # 5. Stage 2 typed Japanese near-query match -> bank_direct
        res_s2 = eng.run_turn(
            core_adapter=core,
            messages=[{"role": "system", "content": elena_sys}, {"role": "user", "content": "自己紹介して"}],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert res_s2.dialogue_source == "bank_direct"
        assert res_s2.matched_topic_id == "about_yourself"

        # 6. Route 4 multibeat SCENE DIRECTION -> bank_direct 2-line [mood]
        mb_sys = (
            elena_sys
            + "\nSCENE DIRECTION: you walk over across the lounge because you brought coffee from the mess counter. "
            "Write 1 or 2 short beats. Each beat on its own line."
        )
        res_mb = eng.run_turn(
            core_adapter=core,
            messages=[{"role": "system", "content": mb_sys}, {"role": "user", "content": "(walk over)"}],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert res_mb.rp_subroute == RP_SUBROUTE_APPROACH_MULTIBEAT
        assert res_mb.dialogue_source == "bank_direct"
        assert len(res_mb.reply_text.splitlines()) == 2

        # 7. Future 4B tier auto-switches to `anchor_only` -> calls LLM with style anchors injected!
        core_4b = _MockCore(["[neutral] 私はこの基地の指揮を執っている。お前も基本を忘れるなよ。"])
        res_4b = eng.run_turn(
            core_adapter=core_4b,
            messages=[{"role": "system", "content": elena_sys}, {"role": "user", "content": "Tell me about yourself."}],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-4b-52k",
        )
        assert res_4b.dialogue_source == "llm_freeform"
        assert len(core_4b.calls) == 1
        assert "【この人物の話し方見本" in core_4b.calls[0]["messages"][0]["content"]
        assert core_4b.calls[0]["temperature"] == 0.25


def test_workstream_b_freeform_gates_and_route2_route3_fixes() -> None:
    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        (mod_dir / "persona_rules.json").write_text(json.dumps(_sample_rules(), ensure_ascii=False), encoding="utf-8")
        (mod_dir / "dialogue_bank.json").write_text(json.dumps(_sample_bank_payload(), ensure_ascii=False), encoding="utf-8")
        manifest = {"components": {"dialogue_bank": {"path": "dialogue_bank.json", "mode": "auto"}}}
        elena_sys = (
            "Captain Elena, callsign ELENA.\nWHO YOU ARE:\nSquadron commander.\n"
            "The [word] at the start picks the face: [neutral] [happy] [sad] [serious]\n"
        )
        eng = RoleplayWorldEngine()

        # 1. Hallucination + second-person mix caught -> retried -> still bad -> safe `bank_fallback` (0% broken)
        bad_core = _MockCore(
            [
                "[sad] お前がそう言うなら、私はもう生きていないんだ。あなたにも分からないだろう。",
                "[serious] 空砕で不分からないんだ、お前はお前だ。",
            ]
        )
        res_fb = eng.run_turn(
            core_adapter=bad_core,
            messages=[{"role": "system", "content": elena_sys}, {"role": "user", "content": "食堂のカレー、ちょっと辛すぎなかったか？"}],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert res_fb.rp_subroute == RP_SUBROUTE_CHAT
        assert res_fb.dialogue_source == "bank_fallback"
        assert res_fb.retried_for_purity is True
        assert len(bad_core.calls) == 2
        assert bad_core.calls[0]["temperature"] == 0.25
        assert "生きていない" not in res_fb.reply_text and "空砕" not in res_fb.reply_text

        # 2. Route 3 dossier POV lock: detects mentor/3rd-person drift & retries/repairs to "You are ..."
        mentor_drift = (
            "You are now assigned to the service of a young, capable pilot named Kenji Takahashi. "
            "In your time as his mentor, you will notice He is calm and observant. His voice is measured."
        ) * 3
        fixed_2nd = (
            "You are 2nd Lt. Kenji Takahashi, callsign FALCON, newly posted from Sendai to the northern frontline. "
            "At twenty-one you have already built a quiet reputation for methodical pre-flight habits and steady hands under pressure. "
            "You watch the ready room from the corner rather than chasing loud arguments, stepping in when rookies lose their footing. "
            "Your voice stays calm and understated even when alarms ring across the hangar deck. "
            "People learn quickly that you mean every word you say and never leave a damaged wingmate behind when the sky turns dark."
        )
        core_dos = _MockCore([mentor_drift, fixed_2nd])
        r3 = eng.run_turn(
            core_adapter=core_dos,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Write a character dossier in second person ('You ...') for a newly assigned 21-year-old pilot, "
                        "2nd Lt. Kenji Takahashi, callsign FALCON, from Sendai. Personality: steady, observant. Voice: calm."
                    ),
                }
            ],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
        )
        assert r3.rp_subroute == RP_SUBROUTE_DOSSIER
        assert r3.retried_for_purity is True
        assert r3.reply_text.startswith("You are 2nd Lt. Kenji Takahashi")
        assert "his mentor" not in r3.reply_text.lower()
        assert len(r3.reply_text) >= 450

        # 3. Route 2 JSON planner schema completion (`start` and non-empty `objectives`)
        incomplete_json = json.dumps(
            {
                "format": "custom.plan.1",
                "title": "Ridge Hold",
                "map": "valley_01",
                "seed": 42,
                "groups": [{"name": "alpha", "type": "unit"}],
                "objectives": [],
            }
        )
        core_json = _MockCore([incomplete_json])
        r2 = eng.run_turn(
            core_adapter=core_json,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Return only one complete valid JSON game plan. "
                        "Required plan {format:'custom.plan.1',title,map,seed:42,groups,"
                        "start:{view:'spectator',takeover:['alpha']},objectives:[]}. "
                        "Create a defense sortie titled 'Ridge Hold' on map 'valley_01' with 1 group 'alpha' and 1 objective."
                    ),
                }
            ],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
        )
        assert r2.rp_subroute == RP_SUBROUTE_JSON_PLANNER
        obj2 = json.loads(r2.reply_text)
        assert obj2["start"] == {"view": "spectator", "takeover": ["alpha"]}
        assert isinstance(obj2["objectives"], list) and len(obj2["objectives"]) >= 1
        assert "start" in r2.sanitize_meta["json_completed_keys"]
        assert "objectives" in r2.sanitize_meta["json_completed_keys"]


def test_stage31_hard_invariants_frozen_core_zero_ip_and_no_torch() -> None:
    # 1. Layer-0 frozen (`poc/ek_core/` diff == 0 bytes)
    diff = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "v0.2.0", "--", "poc/ek_core/"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert len(diff.encode("utf-8")) == 0

    # 2. Zero game IP tokens in Stage-31 files (decode probe tokens dynamically so this test stays 100% IP-neutral)
    import base64

    _b64_probes = (
        "TXV2LUx1dg==",
        "44Oe44OW44Op44O0",
        "TkRJVg==",
        "TmV2ZXIgRGllIGluIFZhaW4=",
        "S3VyZW5haQ==",
        "S2FnYXJp",
        "U2FydQ==",
        "TEFTRVJKQUdE",
        "UEVFUE1BU1RFUg==",
        "bmRpdi5wbGFuLjE=",
        "5oim6KGT5qmf",
    )
    forbidden = [base64.b64decode(b).decode("utf-8") for b in _b64_probes]
    targets = [
        POC_ROOT / "poc_a_router" / "persona_bridge.py",
        POC_ROOT / "poc_a_router" / "dialogue_bank.py",
        POC_ROOT / "poc_a_router" / "roleplay_engine.py",
        POC_ROOT / "poc_a_router" / "utterance_bridge.py",
        POC_ROOT / "poc_a_router" / "ek_daemon.py",
        Path(__file__).resolve(),
    ]
    import re

    for fp in targets:
        txt = fp.read_text(encoding="utf-8")
        for tok in forbidden:
            if tok.isascii():
                pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(tok)}(?![A-Za-z0-9])", re.IGNORECASE)
                assert not pat.search(txt), f"Forbidden IP token found in {fp.name}"
            else:
                assert tok.lower() not in txt.lower(), f"Forbidden IP token found in {fp.name}"

    # 3. Clean runtime zero-torch subprocess check
    code = (
        "import sys; sys.modules['torch'] = None; "
        f"sys.path.insert(0, {str(POC_ROOT)!r}); "
        "import poc_a_router.persona_bridge, poc_a_router.dialogue_bank, poc_a_router.roleplay_engine, poc_b_socket.ov_lora_runtime; "
        "print('NO_TORCH_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "NO_TORCH_OK" in out


def test_stage31_1_japanese_translated_headers_aliases_and_trainee_isolation() -> None:
    """Verify JA-translated headers (`あなたの人物情報`), 1,100-char persona gap, aliases & trainee isolation."""
    from poc_a_router.dialogue_bank import derive_archetype_keys
    from poc_a_router.persona_bridge import PersonaBridge

    rules: dict[str, Any] = {
        "mood_tag_mode": "auto",
        "section_markers": {
            "focus_markers": ["WHO YOU ARE", "HOW YOU TALK", "あなたの人物情報", "あなたの人物設定", "背景設定:"],
            "dynamic_markers": ["SCENE DIRECTION", "シーン指示（ゲーム側で決定済み）", "前回（", "以前の会話（"],
        },
        "route_markers": {
            "lounge_approach_multibeat": [
                "Write 1 or 2 short beats",
                "Each beat on its own line",
                "シーン指示（ゲーム側で決定済み）",
                "各フレーズは改行で分け",
            ]
        },
        "name_patterns": [
            r"(?:^|\n)\s*(?:大佐|中佐|少佐|大尉|中尉|少尉|准尉|曹長|軍曹|伍長|訓練生|衛士)(?:以上)?\s*[\"“「『]?([^、,。\n\"”」』]{1,24})[\"”」』]?、コールサイン「([^」]{1,24})」",
            r"コールサイン「([^」]{2,24})」",
        ],
        "character_overrides": {
            "captain_aria": {
                "aliases": ["aria", "captain aria", "アリア", "アリア大尉"],
                "gender": "female",
                "role_label": "大尉（指揮官）",
                "speech_register": "casual",
                "first_person": "私",
                "second_person": "お前",
                "tone_desc": "毅然とした女性指揮官口調（〜だ・〜だな・〜しろ）",
            },
            "cadet_mina": {
                "aliases": ["mina", "ミナ", "美奈"],
                "gender": "neutral",
                "role_label": "訓練生（候補生）",
                "is_trainee": True,
                "speech_register": "polite",
                "first_person": "私",
                "second_person": "あなた",
                "tone_desc": "丁寧な訓練生口調",
            },
        },
    }

    pb = PersonaBridge()
    # 1. Mixed EN/JA prompt with 1,000-char persona gap, "シミュレータ訓練" trap, NO `HOW YOU TALK`, 2nd-person EN dossier
    world_prefix = ("WORLD PRIMER (2098): Orbital defense base engineers and mechanics keep starfighters ready.\n") * 12
    persona_gap = ("You are a disciplined frontline commander who spent eight years on the outer rim. " * 14) + "\n\n"
    dossier_2nd = ("You arrived at the northern sector five years ago and earned every scar on your flight suit. " * 25)
    ja_aria_sys = (
        world_prefix
        + "\n大尉 アリア、コールサイン「アリア」。星間防衛中隊 指揮官（シミュレータ訓練や作戦説明も統括）。\n\n"
        + persona_gap
        + "あなたの人物情報（自身の経歴書：思考や口調に反映させること。そのまま読み上げてはならない）：\n"
        + dossier_2nd
        + "\n前回（昨日）：\nレオン（ホーク-4）は昨日戦死した：軌道防衛戦において。\n"
        + "家族：ノースポート。\n"
        + "The [word] at the start picks the face: [neutral] [happy] [shy] [sad] [annoyed] [surprised] [serious]\n"
    )
    dp_aria = pb.distill(ja_aria_sys, [{"role": "user", "content": "調子はどうだ？"}], rules=rules)
    assert dp_aria.character_id == "captain_aria", f"Expected captain_aria, got {dp_aria.character_id!r}"
    assert dp_aria.gender == "female"
    assert dp_aria.is_trainee is False
    assert dp_aria.first_person == "私" and dp_aria.second_person == "お前"
    assert "neutral_trainee_polite" not in derive_archetype_keys(dp_aria)

    # 2. Unknown active officer with neutral gender & 2nd-person dossier MUST NEVER route to neutral_trainee_polite
    ja_unknown_officer_sys = (
        world_prefix
        + "\n少尉 ノヴァ、コールサイン「ノヴァ」。防衛隊 現役パイロット。\n\n"
        + "あなたの人物情報（自身の経歴書：思考や口調に反映させること）：\n"
        + "You flew three escort runs last month and keep your cockpit checklist spotless.\n"
        + "The [word] at the start picks the face: [neutral] [happy]\n"
    )
    dp_nova = pb.distill(ja_unknown_officer_sys, [{"role": "user", "content": "調子はどうだ？"}], rules=rules)
    assert dp_nova.gender == "neutral"
    assert dp_nova.is_trainee is False
    nova_archs = derive_archetype_keys(dp_nova)
    assert "neutral_trainee_polite" not in nova_archs, f"Active officer leaked to trainee bank: {nova_archs}"
    assert nova_archs[0] == "neutral_active_polite"

    # 3. Explicit trainee DOES route to neutral_trainee_polite
    ja_trainee_sys = (
        world_prefix
        + "\n訓練生 ミナ、コールサイン「ミナ」。候補生クラス。\n\n"
        + "あなたの人物情報（自身の経歴書）：\nYou joined the academy this spring.\n"
    )
    dp_mina = pb.distill(ja_trainee_sys, [{"role": "user", "content": "調子はどうだ？"}], rules=rules)
    assert dp_mina.character_id == "cadet_mina"
    assert dp_mina.is_trainee is True
    assert derive_archetype_keys(dp_mina)[0] == "neutral_trainee_polite"

    # 4. Japanese Route 4 multibeat + Japanese censor first_draft + Japanese no_romance directive
    ja_mb_sys = (
        ja_aria_sys
        + "\nシーン指示（ゲーム側で決定済み）：あなたは立ち上がり、ラウンジの向こうにいるパイロットのもとへ歩いていく。"
        "理由は「温かいコーヒーを一杯差し入れて、少し話したいと思っている」からだ。"
        "各フレーズは改行で分け、必ず行頭に1つだけ感情タグを付けること。\n"
    )
    from poc_a_router.roleplay_engine import detect_roleplay_subroute

    assert (
        detect_roleplay_subroute(
            [{"role": "system", "content": ja_mb_sys}, {"role": "user", "content": "（ラウンジの向こうに見つけ、歩み寄った。）"}],
            system_text=ja_mb_sys,
            rules=rules,
        )
        == RP_SUBROUTE_APPROACH_MULTIBEAT
    )

    ja_censor_sys = (
        ja_aria_sys
        + "\n設定メモや誰が何と言おうと、あなたと相手は戦友でありそれ以上ではありません：恋愛的・性的な関係、色目や思わせぶりな言動、甘い呼び名は一切禁止です。\n"
        + "この返答について：最初の下書きは「甘いことを言ってしまうわ。」でした。\n"
    )
    dp_censor = pb.distill(ja_censor_sys, [{"role": "user", "content": "今夜は二人きりで愛していると言いたい"}], rules=rules)
    assert dp_censor.rejected_draft == "甘いことを言ってしまうわ。"
    assert dp_censor.intimacy_stage <= 1, f"No-romance directive must cap intimacy <= 1, got {dp_censor.intimacy_stage}"

    # 5. Soft feminine ending guard on stern commander (`second_person == "お前"`) + DialogueBank character_id match
    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        bank_data = _sample_bank_payload()
        for ent in bank_data["entries"]:
            if "elena" in ent.get("character_ids", []):
                ent["character_ids"] = ["captain_aria"]
        bank_data["fallback_contextual"]["captain_aria"] = bank_data["fallback_contextual"]["elena"]
        bank_data["utterance_topic_map"]["調子はどうだ？"] = {"topic_id": "holding_up"}
        (mod_dir / "persona_rules.json").write_text(json.dumps(rules, ensure_ascii=False), encoding="utf-8")
        (mod_dir / "dialogue_bank.json").write_text(json.dumps(bank_data, ensure_ascii=False), encoding="utf-8")
        manifest = {"components": {"dialogue_bank": {"path": "dialogue_bank.json", "mode": "auto"}}}
        eng = RoleplayWorldEngine()

        # Direct hit via canonical character_id even though prompt name is Japanese "アリア"
        core_empty = _MockCore([])
        res_ja_hit = eng.run_turn(
            core_adapter=core_empty,
            messages=[{"role": "system", "content": ja_aria_sys}, {"role": "user", "content": "調子はどうだ？"}],
            active_mod_id="test.starlight",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert res_ja_hit.dialogue_source == "bank_direct"
        assert res_ja_hit.persona is not None and res_ja_hit.persona.character_id == "captain_aria"
        assert len(core_empty.calls) == 0

        # Freeform soft-feminine ending (`〜なの。` / `〜だわ。`) on stern commander triggers retry & safe recovery
        soft_core = _MockCore(
            [
                "[happy] 実は食堂のシチューが好きなの。",
                "[neutral] 食堂のシチューは悪くない味だな、お前もしっかり食っておけ。",
            ]
        )
        res_soft = eng.run_turn(
            core_adapter=soft_core,
            messages=[{"role": "system", "content": ja_aria_sys}, {"role": "user", "content": "食堂のシチューってどう思う？"}],
            active_mod_id="test.starlight",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert res_soft.retried_for_purity is True
        assert "なの。" not in res_soft.reply_text
        assert res_soft.dialogue_source == "llm_freeform"
def test_daemon_initial_mod_prewarm_uses_registered_dict(tmp_path: Path) -> None:
    """Regression guard: --mod initial mount prewarm must read AimodLoader._registered (no .mods AttributeError)."""
    from poc_a_router.ek_daemon import ResidentKernelRuntime

    mod_dir = tmp_path / "sample_world.aimod"
    mod_dir.mkdir(parents=True)
    (mod_dir / "manifest.json").write_text(
        json.dumps(
            {
                "mod_id": "test.roleplay.sample_world",
                "version": "0.1.0",
                "display_name": "Sample Roleplay World",
                "kind": "roleplay_world",
                "components": {
                    "persona_rules": "persona_rules.json",
                    "dialogue_bank": "dialogue_bank.json",
                },
            }
        ),
        encoding="utf-8",
    )
    (mod_dir / "persona_rules.json").write_text(json.dumps({"characters": {}}), encoding="utf-8")
    (mod_dir / "dialogue_bank.json").write_text(json.dumps({"entries": []}), encoding="utf-8")

    rt = ResidentKernelRuntime(
        core_adapter=_MockCore([]),
        overlay_mod_dir=tmp_path / "overlay",
        initial_mod_paths=[mod_dir],
        check_worker_health=False,
        auto_game_enabled=False,
    )
    try:
        assert "test.roleplay.sample_world" in rt._loader._registered
    finally:
        rt.close()
def test_procedural_officer_not_hijacked_by_commander_in_lore_or_dossier() -> None:
    """Ensure a procedural officer header (`少尉 ...、コールサイン「...」`) is never hijacked by commander mentions in lore/dossier."""
    from poc_a_router.persona_bridge import PersonaBridge

    rules = {
        "name_patterns": [
            r"(?:^|\n)\s*(?:大尉|中尉|少尉|訓練生)\s*[\"“「『]?([^、,。\n\"”」』]{1,24})[\"”」』]?、コールサイン「([^」]{1,24})」",
            r"コールサイン「([^」]{2,24})」",
        ],
        "role_lexicon": [
            {"pattern": r"大尉", "label": "大尉（指揮官）"},
            {"pattern": r"少尉", "label": "少尉（パイロット）"},
        ],
        "character_overrides": {
            "captain_aria": {
                "aliases": ["captain aria", "アリア", "アリア大尉"],
                "gender": "female",
                "role_label": "大尉（防衛隊指揮官）",
                "first_person": "私",
                "second_person": "お前",
            }
        },
    }
    world_lore = ("Forward Base Alpha is commanded by Captain Aria, who oversees every squadron briefing. " * 14)
    persona_blk = ("(You are 22 years old.) You keep your fighter gauges calibrated before dawn. " * 8)
    dossier_blk = (
        "You reported to Captain Aria upon arrival last autumn and fly wingman patrols along the northern ridge. " * 10
    )
    sys_prompt = (
        f"{world_lore}\n\n少尉 神崎 桐、コールサイン「ウルフ2」。防衛中隊 寡黙で頼りになるパイロット。\n"
        f"{persona_blk}\nあなたの人物情報（自身の経歴書：思考や口調に反映させること。）：\n{dossier_blk}"
    )
    dp = PersonaBridge().distill(sys_prompt, rules=rules)
    assert dp.character_id == ""
    assert dp.character_name == "神崎 桐"
    assert dp.role_label == "少尉（パイロット）"
    assert dp.is_trainee is False


def test_stage31_2_compound_mission_callsign_slots_and_freeform_guards() -> None:
    """Verify Stage-31.2 compound mission/callsign slot translation, 3-tier slot priority & 1.7B typo/calque guards."""
    bank_data = _sample_bank_payload()
    bank_data["slot_translations"]["comrade"] = {
        "falcon": "ファルコン",
        "viper": "バイパー",
    }
    bank_data["slot_translations"]["mission"] = {
        "alpha_op": "アルファ作戦",
        "horde": "大群",
        "night": "夜間戦",
        "ridge_line": "稜線防衛戦",
    }
    bank_data["utterance_topic_map"]["%sのことを思い出してしまうんだ。君も知っていたはずだ。"] = {
        "topic_id": "memorial_comrade",
        "arg0_slot": "comrade",
    }
    bank_data["entries"].append(
        {
            "id": "elena_mem_mission_slot",
            "topic_id": "memorial_comrade",
            "character_ids": ["elena"],
            "archetypes": ["female_steady_casual"],
            "intimacy_min": 0,
            "intimacy_max": 3,
            "multibeat": False,
            "text": "[sad] {mission}で散った{comrade}のことは一日も忘れん。あいつの分まで生き抜くぞ。",
        }
    )

    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        (mod_dir / "persona_rules.json").write_text(json.dumps(_sample_rules(), ensure_ascii=False), encoding="utf-8")
        (mod_dir / "utterance_bridge.json").write_text(json.dumps(_sample_utterances(), ensure_ascii=False), encoding="utf-8")
        (mod_dir / "dialogue_bank.json").write_text(json.dumps(bank_data, ensure_ascii=False), encoding="utf-8")
        manifest = {"components": {"dialogue_bank": {"path": "dialogue_bank.json", "mode": "auto"}}}

        elena_base = (
            "Captain Elena, callsign ELENA.\nWHO YOU ARE:\nSquadron commander.\n"
            "The [word] at the start picks the face: [neutral] [happy] [sad] [serious]\n"
        )
        eng = RoleplayWorldEngine()
        core_empty = _MockCore([])

        # 1. JA death hook with compound English mission ("ALPHA_OP - HORDE") + English callsign ("Falcon")
        ja_hook_sys = (
            elena_base
            + "\n前回（昨日）：\nFalcon（FALCON）は昨日に戦死した：長距離砲撃、ALPHA_OP - HORDEにおいて。私物の整理はまだ終わっていない。\n"
        )
        r_ja = eng.run_turn(
            core_adapter=core_empty,
            messages=[
                {"role": "system", "content": ja_hook_sys},
                {"role": "user", "content": "I keep thinking about Falcon. You knew them."},
            ],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert r_ja.dialogue_source == "bank_direct"
        assert "ファルコン" in r_ja.reply_text and "Falcon" not in r_ja.reply_text
        assert "アルファ作戦・大群" in r_ja.reply_text and "ALPHA_OP" not in r_ja.reply_text
        assert "{" not in r_ja.reply_text and "}" not in r_ja.reply_text
        assert len(core_empty.calls) == 0

        # 2. EN death hook with "OPERATION: ALPHA_OP - NIGHT" + numbered callsign "Viper-2"
        en_hook_sys = (
            elena_base
            + "\nViper-2 (VIPER) died yesterday: ambush, on OPERATION: ALPHA_OP - NIGHT. Their things are still being packed up.\n"
        )
        r_en = eng.run_turn(
            core_adapter=core_empty,
            messages=[
                {"role": "system", "content": en_hook_sys},
                {"role": "user", "content": "I keep thinking about Viper-2. You knew them."},
            ],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert r_en.dialogue_source == "bank_direct"
        assert "バイパー-2" in r_en.reply_text
        assert "アルファ作戦・夜間戦" in r_en.reply_text
        assert "{" not in r_en.reply_text

        # 3. Missing mission falls back cleanly to {comrade}-only entry (never leaks {mission})
        r_no_m = eng.run_turn(
            core_adapter=core_empty,
            messages=[
                {"role": "system", "content": elena_base},
                {"role": "user", "content": "I keep thinking about Falcon. You knew them."},
            ],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert r_no_m.dialogue_source == "bank_direct"
        assert "ファルコン" in r_no_m.reply_text
        assert "{" not in r_no_m.reply_text and "}" not in r_no_m.reply_text

        # 4. Stage-3 freeform post-gate catches broken 1.7B verb coinage (`訊ぶ` / `聞こえてくるな`) & polite opener (`いいえ、お前には`)
        bad_freeform_core = _MockCore(
            [
                "[surprised] そんなこと聞こえてくるな、お前には何故そんなことを訊ぶんだ。",
                "[neutral] いいえ、お前には関係ない話だな。",
            ]
        )
        r_guard = eng.run_turn(
            core_adapter=bad_freeform_core,
            messages=[
                {"role": "system", "content": elena_base},
                {"role": "user", "content": "コックピットにお守りとか持ち込んでるのか？"},
            ],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert r_guard.retried_for_purity is True
        assert r_guard.dialogue_source == "bank_fallback"
        assert "訊ぶ" not in r_guard.reply_text
        assert "聞こえてくるな" not in r_guard.reply_text
        assert not r_guard.reply_text.startswith("[neutral] いいえ、")


def test_stage31_3_smart_mission_vs_comrade_slot_routing_and_callsign_line_override() -> None:
    """Verify Stage-31.3 dictionary-driven mission|comrade smart routing, 1-word mission guard & callsign-line override."""
    from poc_a_router.persona_bridge import PersonaBridge

    bank_data = _sample_bank_payload()
    bank_data["slot_translations"]["comrade"] = {
        "wingmate_leo": "レオ",
        "leo": "レオ",
    }
    bank_data["slot_translations"]["mission"] = {
        "solar - vanguard": "ソーラー作戦・先鋒",
        "solar": "ソーラー作戦",
        "vanguard": "先鋒",
        "citadel": "シタデル防衛戦",
    }
    bank_data["utterance_topic_map"]["about %s. how are you with it?"] = {
        "topic_id": "memorial_comrade",
        "arg0_slot": "mission|comrade",
    }
    bank_data["utterance_topic_map"]["about %s..."] = {
        "topic_id": "memorial_comrade",
        "arg0_slot": "mission|comrade",
    }
    bank_data["entries"].extend(
        [
            {
                "id": "lt_shadow_mem_mission_only",
                "topic_id": "memorial_comrade",
                "character_ids": ["lt_shadow"],
                "archetypes": ["female_steady_casual"],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[sad] {mission}の激戦は今も脳裏に焼き付いている。……だが気持ちの整理はついている、次の空域も飛び切るぞ。",
            },
            {
                "id": "lt_shadow_mem_mission_and_comrade",
                "topic_id": "memorial_comrade",
                "character_ids": ["lt_shadow"],
                "archetypes": ["female_steady_casual"],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[sad] {mission}で散った{comrade}のことは一日も忘れん。あいつの分まで私たちが生き抜くぞ。",
            },
            {
                "id": "lt_shadow_mem_comrade_only",
                "topic_id": "memorial_comrade",
                "character_ids": ["lt_shadow"],
                "archetypes": ["female_steady_casual"],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[sad] {comrade}のことは忘れない。{comrade}の分まで生き抜くぞ。",
            },
        ]
    )

    utterances = _sample_utterances()
    utterances["player_utterances"]["templates"].extend(
        [
            {
                "en": "About %s. How are you with it?",
                "ja": "%sのことだが。気持ちの整理はついたか？",
                "regex": r"^About\ (?P<arg0>.+?)\.\ How\ are\ you\ with\ it\?$",
                "ja_template": "{arg0}のことだが。気持ちの整理はついたか？",
                "category": "ask_about_sent",
            },
            {
                "en": "About %s. How are you with it?",
                "ja": "%sのことだが。気持ちの整理はついたか？",
                "regex": r"^(?P<arg0>.+?)のことだが。\s*気持ちの整理はついたか[？?]$",
                "ja_template": "{arg0}のことだが。気持ちの整理はついたか？",
                "category": "ask_about_sent_ja",
                "topic_id": "memorial_comrade",
            },
        ]
    )

    rules: dict[str, Any] = {
        "mood_tag_mode": "auto",
        "name_patterns": [
            r"(?:^|\n)\s*(?:大尉|中尉|少尉|訓練生)\s*[\"“「『]?([^、,。\n\"”」』]{1,24})[\"”」』]?、コールサイン「([^」]{1,24})」",
            r"コールサイン「([^」]{2,24})」",
        ],
        "character_overrides": {
            "lt_shadow": {
                "aliases": ["shadow", "シャドウ"],
                "gender": "female",
                "role_label": "少尉（二番機）",
                "is_trainee": False,
                "speech_register": "casual",
                "first_person": "私",
                "second_person": "お前",
                "tone_desc": "冷静で簡潔な二番機口調（〜だ・〜だな）",
            },
            "captain_aria": {
                "aliases": ["captain aria", "アリア", "アリア大尉"],
                "gender": "female",
                "role_label": "大尉（指揮官）",
                "is_trainee": False,
                "speech_register": "casual",
                "first_person": "私",
                "second_person": "お前",
                "tone_desc": "毅然とした指揮官口調",
            },
        },
    }

    # 4. Callsign header line override: speaker name "シャドウ" in overrides, callsign "アルファ2" NOT registered
    world_prefix = ("WORLD PRIMER (2098): Orbital defense base commanded by Captain Aria.\n") * 10
    shadow_ja_sys = (
        world_prefix
        + "\n二番機 シャドウ、コールサイン「アルファ2」。星間防衛中隊 二番機。\n\n"
        + "あなたの人物情報（自身の経歴書）：\nYou fly silent wingman cover.\n"
        + "The [word] at the start picks the face: [neutral] [happy] [sad] [serious]\n"
    )
    dp_shadow = PersonaBridge().distill(shadow_ja_sys, rules=rules)
    assert dp_shadow.character_id == "lt_shadow", f"Expected lt_shadow, got {dp_shadow.character_id!r}"
    assert dp_shadow.first_person == "私" and dp_shadow.second_person == "お前"

    # Procedural pilot whose header line has NO override MUST still NOT be hijacked by Captain Aria in lore/dossier
    proc_sys = (
        world_prefix
        + "\n少尉 佐藤 美咲、コールサイン「ヴァルキリー2」。防衛中隊 パイロット。\n\n"
        + "あなたの人物情報（自身の経歴書）：\nYou reported to Captain Aria last winter.\n"
    )
    dp_proc = PersonaBridge().distill(proc_sys, rules=rules)
    assert dp_proc.character_id == "", f"Procedural pilot was hijacked: {dp_proc.character_id!r}"
    assert dp_proc.character_name == "佐藤 美咲"

    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        (mod_dir / "persona_rules.json").write_text(json.dumps(rules, ensure_ascii=False), encoding="utf-8")
        (mod_dir / "utterance_bridge.json").write_text(json.dumps(utterances, ensure_ascii=False), encoding="utf-8")
        (mod_dir / "dialogue_bank.json").write_text(json.dumps(bank_data, ensure_ascii=False), encoding="utf-8")
        manifest = {"components": {"dialogue_bank": {"path": "dialogue_bank.json", "mode": "auto"}}}
        eng = RoleplayWorldEngine()
        core_empty = _MockCore([])

        # 1. Mission-only "About OPERATION: SOLAR - VANGUARD. How are you with it?" (no fallen comrade context)
        r1 = eng.run_turn(
            core_adapter=core_empty,
            messages=[
                {"role": "system", "content": shadow_ja_sys},
                {"role": "user", "content": "About OPERATION: SOLAR - VANGUARD. How are you with it?"},
            ],
            active_mod_id="pack_starlight_ja",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert r1.dialogue_source == "bank_direct"
        assert "ソーラー作戦・先鋒" in r1.reply_text
        assert "SOLAR" not in r1.reply_text and "VANGUARD" not in r1.reply_text
        assert "の分まで" not in r1.reply_text

        # 2. Same query WITH fallen comrade record in system_text -> selects 2-slot entry ({mission} + {comrade})
        shadow_with_leo = (
            shadow_ja_sys
            + "\n前回（昨日）：\nwingmate_leo（LEO）は昨日に戦死した：長距離砲撃、SOLAR - VANGUARDにおいて。\n"
        )
        r2 = eng.run_turn(
            core_adapter=core_empty,
            messages=[
                {"role": "system", "content": shadow_with_leo},
                {"role": "user", "content": "About OPERATION: SOLAR - VANGUARD. How are you with it?"},
            ],
            active_mod_id="pack_starlight_ja",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert r2.dialogue_source == "bank_direct"
        assert "ソーラー作戦・先鋒" in r2.reply_text
        assert "レオ" in r2.reply_text
        assert "の分まで" in r2.reply_text

        # 3. Single-word mission "CITADELのことだが。気持ちの整理はついたか？" -> routes to {mission}, NOT {comrade}
        r3 = eng.run_turn(
            core_adapter=core_empty,
            messages=[
                {"role": "system", "content": shadow_ja_sys},
                {"role": "user", "content": "CITADELのことだが。気持ちの整理はついたか？"},
            ],
            active_mod_id="pack_starlight_ja",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert r3.dialogue_source == "bank_direct"
        assert "シタデル防衛戦" in r3.reply_text
        assert "CITADEL" not in r3.reply_text
        assert "の分まで" not in r3.reply_text
        assert len(core_empty.calls) == 0


def test_stage31_3_dialect_and_translation_drift_gate_and_fallback() -> None:
    """Generic Japanese quality gate catches unnatural dialectal endings (`〜なんよ。`/`〜なんや。`)
    and literal translation drift (`国際空間`) and safely falls back to DialogueBank."""
    from poc_a_router.persona_bridge import DistilledPersona
    from poc_a_router.roleplay_engine import RoleplayWorldEngine, _needs_quality_retry

    persona = DistilledPersona(
        character_id="captain_rei",
        character_name="Rei",
        gender="female",
        gender_tier=1,
        gender_evidence="explicit",
        role_label="小隊長",
        personality_key="steady",
        personality_label="落ち着き",
        situation_tags=(),
        intimacy_stage=1,
        intimacy_label="戦友",
        romance_policy="off",
        first_person="私",
        second_person="お前",
        tone_directive="落ち着いたタメ口",
        romance_directive="",
        mood_tag_mode="single",
        allowed_mood_tags=("neutral", "serious", "happy"),
        memory_hint="",
        distilled_system_ja="小隊長レイとして話す。",
        source_chars=40,
        elapsed_ms=0.2,
        speech_register="casual",
    )

    for bad_line in (
        "[neutral] それは前線の整備班が決めることなんよ。",
        "[serious] 次の任務はまだまだ先のことなんや。",
        "[neutral] 国際空間の観測データを確認してから決めよう。",
    ):
        needs, reason = _needs_quality_retry(bad_line, "次の作戦はどうする？", persona)
        assert needs, f"Expected drift gate to catch {bad_line!r}"
        assert reason == "dialect_or_translation_drift", f"Unexpected reason={reason!r}"

    clean_line = "[neutral] 次の出撃までに補給と点検を済ませておこう。お前も準備を怠るなよ。"
    needs_clean, reason_clean = _needs_quality_retry(clean_line, "次の作戦はどうする？", persona)
    assert not needs_clean, f"False positive on clean line: {reason_clean!r}"

    with tempfile.TemporaryDirectory(prefix="engram_s31_3_drift_") as td:
        mod_dir = Path(td) / "pack_starlight_ja.aimod"
        mod_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "mod_id": "pack_starlight_ja",
            "mod_kind": "roleplay_world",
            "dialogue_bank_file": "dialogue_bank.json",
            "persona_rules_file": "persona_rules.json",
            "utterance_bridge_file": "utterance_bridge.json",
        }
        (mod_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        (mod_dir / "dialogue_bank.json").write_text(json.dumps(_sample_bank_payload()), encoding="utf-8")
        (mod_dir / "persona_rules.json").write_text(json.dumps(_sample_rules()), encoding="utf-8")
        (mod_dir / "utterance_bridge.json").write_text(json.dumps(_sample_utterances()), encoding="utf-8")

        class _AlwaysDriftingCore:
            def __init__(self) -> None:
                self.calls: list[Any] = []

            def generate_direct_chat(self, **kwargs: Any) -> dict[str, Any]:
                self.calls.append(kwargs)
                return {
                    "text": "[neutral] 国際空間の気流が乱れているから仕方ないことなんよ。",
                    "tokens_generated": 18,
                    "ttft_ms": 12.0,
                    "tpot_ms": 1.0,
                    "throughput_tok_s": 40.0,
                }

        eng = RoleplayWorldEngine()
        core = _AlwaysDriftingCore()
        res = eng.run_turn(
            core_adapter=core,
            messages=[
                {
                    "role": "system",
                    "content": "You are Captain Rei (Commander), female, steady. Speak naturally.",
                },
                {
                    "role": "user",
                    "content": "銀河の果ての気象観測データって普段どうやって確認してるんだ？",
                },
            ],
            active_mod_id="pack_starlight_ja",
            mod_dir=mod_dir,
            manifest=manifest,
            dbs=[],
            active_core_family="qwen3-1.7b-52k",
        )
        assert len(core.calls) == 2, f"Expected initial + 1 retry call, got {len(core.calls)}"
        assert res.dialogue_source == "bank_fallback"
        assert "なんよ" not in res.reply_text
        assert "国際空間" not in res.reply_text
        assert res.sanitize_meta.get("quality_retry_reason") == "dialect_or_translation_drift"
        assert res.sanitize_meta.get("quality_fallback_used") is True


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))




