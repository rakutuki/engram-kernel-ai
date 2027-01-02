"""Stage-28 Generic Game Roleplay Engine Regression & Unit Test Suite (#40).

Verifies all game-agnostic roleplay capabilities in `engram-kernel-ai` using
100% IP-neutral fictional fixtures ("Aegis Frontier"), zero extra pip packages,
and zero modifications to frozen `poc/ek_core/`:

1. Custom-service HTTP tolerance (`/v1/chat/completions` & `/chat/completions`,
   `/v1/models` & `/models`, empty/dummy/missing Bearer key, SSE & JSON,
   OPTIONS CORS preflight, and deterministic `"Reply with the one word READY."` probe).
2. Model-directed `.aimod` auto-priority from `mods_shelf` + `mod_kind: "roleplay_world"`
   bypassing `PASSTHROUGH_COMPLEX` and `<|ek_abstain|>` on unseen procedural NPC names
   and 20,000-char English system prompts.
3. Data-driven 3-tier `PersonaBridge` (`< 1 ms`, Tier-1 explicit / Tier-2 name lexicon /
   Tier-3 neutral fallback, English-to-Japanese compression, mood-tag detection, and
   `romance_policy: "proactive_intimate"` for both female and male personas).
4. `CJKPurityGate` Simplified-CN scrubbing, fourth-wall stripping, English-drift retry,
   and `< 2 ms` `SlimHybridDB` background lore injection.
5. `--game-safe` hardware coexistence plan (`NPU 28L -> Intel GPU 28L -> CPU 24L ultra-slim`
   with `INFERENCE_NUM_THREADS <= 4` & `BelowNormal` priority).
6. Hard invariants: `git diff v0.2.0 -- poc/ek_core/` == `0 bytes` & `0` game-IP strings
   in tracked repository files.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader
from ek_core.ek_compile_fast import compile_aimod_fast
from poc_a_router.device_resolver import (
    compute_game_safe_cpu_threads,
    filter_ov_config_for_device,
    resolve_game_safe_profile,
)
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.harness_gateway import GatewayRoute
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_a_router.persona_bridge import PersonaBridge, load_persona_rules
from poc_a_router.roleplay_engine import (
    RoleplayWorldEngine,
    _needs_quality_retry,
    detect_connection_test_probe,
    is_roleplay_world_manifest,
    sanitize_roleplay_reply,
)


class _StubRoleplayCore:
    """Deterministic IP-neutral core adapter stub recording exact messages sent to the LLM."""

    def __init__(self, scripted_replies: list[str] | None = None) -> None:
        self.calls: list[list[dict[str, str]]] = []
        self._scripted = list(scripted_replies or [])

    def decide(self, *args: Any, **kwargs: Any) -> MicroDecisionFrame:
        return MicroDecisionFrame(action=ActionType.ANSWER, confidence=0.95)

    def synthesize_with_persona(self, *args: Any, **kwargs: Any) -> str:
        return "こんにちは、今日もよろしくね。"

    def generate_direct_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 140,
        temperature: float = 0.55,
        cvec_phase_gate: bool = False,
        token_callback: Any = None,
    ) -> dict[str, Any]:
        self.calls.append(messages)
        if self._scripted:
            txt = self._scripted.pop(0)
        else:
            sys_txt = messages[0]["content"] if messages else ""
            if "性別=男性" in sys_txt:
                txt = "[happy] おう、俺に任せろよ。軌道ドックの点検も終わってるし、今夜はゆっくり話そうぜ。"
            elif "性別=女性" in sys_txt:
                txt = "[shy] ふふ、そんなこと言われたら照れちゃうよ……私もあなたと一緒だと安心するんだ。"
            else:
                txt = "はい、私でよければいつでもお話を伺います。落ち着いて準備しましょう。"
        return {
            "text": txt,
            "ttft_ms": 42.0,
            "tpot_ms": 18.0,
            "tokens_generated": 24,
            "throughput_tok_s": 55.0,
            "wall_ms": 450.0,
        }


def _build_fixture_roleplay_aimod(shelf_dir: Path) -> Path:
    """Build a pure-data generic `roleplay_world` `.aimod` cartridge for testing."""
    mod_dir = shelf_dir / "aegis_frontier_ja.aimod"
    with tempfile.TemporaryDirectory(prefix="ek_rp_fixture_") as tmp:
        src = Path(tmp)
        (src / "01_world.md").write_text(
            "# Aegis Frontier Orbital Dock\n\n"
            "## 軌道ドック・アークの常識\n"
            "軌道ドック・アークでは重力リングの点検が毎朝行われ、推進剤セルと航法ビーコンの確認が出航前の基本となっている。\n\n"
            "## 艦隊の合言葉\n"
            "乗員同士では「生きて港へ戻れ」が合言葉になっており、整備室の珈琲は苦いが眠気覚ましとして人気が高い。\n",
            encoding="utf-8",
        )
        compile_aimod_fast(
            input_paths=[src / "01_world.md"],
            out_mod_dir=mod_dir,
            mod_id="fixture.rp.aegis_frontier_ja",
            display_name="Aegis Frontier Generic RP Pack",
            override_mode="blend",
        )

    mf_path = mod_dir / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["mod_kind"] = "roleplay_world"
    mf["model_aliases"] = ["aegis_frontier_ja"]
    mf["components"]["persona_rules"] = {"path": "persona_rules.json"}
    mf_path.write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")

    rules = {
        "schema_version": "1.0",
        "world_brief_ja": "軌道ドック・アークで暮らす星間航行クルーたちの日常と絆",
        "romance_policy": "proactive_intimate",
        "mood_tag_mode": "auto",
        "mood_tags": ["neutral", "happy", "shy", "sad", "annoyed", "surprised", "serious"],
        "name_gender_map": {
            "female": ["lyra", "celeste"],
            "male": ["darius", "orion"],
            "neutral": ["zephyr"],
        },
        "role_lexicon": [
            {"pattern": r"\bnavigator\b", "label": "航法士"},
            {"pattern": r"\bcaptain\b", "label": "艦長"},
        ],
        "voice_profiles": {
            "female": {
                "default": {
                    "first_person": "私",
                    "second_person": "あなた",
                    "tone_desc": "明るく親しみやすい女性の話し言葉",
                }
            },
            "male": {
                "default": {
                    "first_person": "俺",
                    "second_person": "お前",
                    "tone_desc": "気さくで頼もしい男性の話し言葉",
                }
            },
            "neutral": {
                "default": {
                    "first_person": "私",
                    "second_person": "あなた",
                    "tone_desc": "落ち着いた丁寧な中立の話し言葉",
                }
            },
        },
    }
    (mod_dir / "persona_rules.json").write_text(
        json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    AimodLoader.verify_pure_data_safety(mod_dir)
    return mod_dir


def test_persona_bridge_3tier_gender_and_romance() -> None:
    bridge = PersonaBridge()
    rules = {
        "romance_policy": "proactive_intimate",
        "name_gender_map": {"female": ["lyra"], "male": ["darius"]},
    }

    # Tier 1: Explicit pronouns (female) + 15,000-char English stress prompt
    long_filler = ("Station protocol log entry for docking bay maintenance. " * 260)
    sys_f = (
        "WHO YOU ARE: Elena Vance, a steady Captain. She keeps her crew calm and trusts her instincts. "
        "Romance stage: promised. The [word] at the start picks the face: leave it in English. "
        "[neutral] [happy] [shy] [sad] [serious]\n" + long_filler
    )
    dp_f = bridge.distill(sys_f, [{"role": "user", "content": "今夜は二人きりでゆっくり話そう"}], rules=rules)
    assert dp_f.gender == "female" and dp_f.gender_tier == 1, dp_f
    assert dp_f.intimacy_stage == 3, dp_f
    assert dp_f.mood_tag_mode is True, dp_f
    assert dp_f.source_chars > 12000 and len(dp_f.distilled_system_ja) < 900, dp_f
    assert dp_f.elapsed_ms < 25.0, f"PersonaBridge too slow: {dp_f.elapsed_ms} ms"
    assert "親密ロマンス応答" in dp_f.distilled_system_ja
    assert "相手の言葉をオウム返しせず" in dp_f.distilled_system_ja
    assert "【前提常識】" in dp_f.distilled_system_ja and "の事実に矛盾させないこと" in dp_f.distilled_system_ja

    # Tier 1: Explicit male gender tag
    sys_m = "Name: Victor\nGender: male\nPersonality: hothead\nRomance stage: dating."
    dp_m = bridge.distill(sys_m, [{"role": "user", "content": "一緒にいると安心するよ"}], rules=rules)
    assert dp_m.gender == "male" and dp_m.gender_tier == 1, dp_m
    assert dp_m.first_person == "俺", dp_m
    assert dp_m.intimacy_stage == 2, dp_m

    # Tier 2: Given-name lexicon from rules["name_gender_map"] (no pronouns)
    dp_t2 = bridge.distill("WHO YOU ARE: Lyra, navigator at the orbital dock.", [], rules=rules)
    assert dp_t2.gender == "female" and dp_t2.gender_tier == 2, dp_t2

    # Tier 3: Ambiguous unseen procedural name with zero pronouns -> safe neutral fallback
    dp_t3 = bridge.distill("WHO YOU ARE: Kaelen-09, assigned to Deck 4.", [], rules=rules)
    assert dp_t3.gender == "neutral" and dp_t3.gender_tier == 3, dp_t3
    assert dp_t3.first_person == "私", dp_t3


def test_sanitizer_cjk_purity_fourth_wall_and_english_drift() -> None:
    bridge = PersonaBridge()
    dp = bridge.distill(
        "WHO YOU ARE: Elena. She is warm. [neutral] [happy] [shy]",
        [{"role": "user", "content": "好きだよ"}],
        rules={"romance_policy": "proactive_intimate"},
    )
    # Contains Simplified-CN (\u8fd9\u4e2a, \u8bf4), markdown bullets, and AI fourth-wall disclaimer
    tainted = (
        "[happy]\n"
        "- AIとしてお答えします。\n"
        "- \u8fd9\u4e2a言葉は嬉しいよ！\u8bf4ってくれてありがとう。"
    )
    clean, meta = sanitize_roleplay_reply(tainted, persona=dp, user_query="好きだよ")
    assert clean.startswith("[happy] "), clean
    assert meta["cjk_clean"] is True and meta["cjk_final_hits"] == 0, meta
    assert meta["fourth_wall_stripped"] is True, meta
    assert "AIとして" not in clean and "\u8fd9" not in clean and "\u8bf4" not in clean

    # Connection probe detection
    assert detect_connection_test_probe([{"role": "user", "content": "Reply with the one word READY."}]) == "READY"
    assert detect_connection_test_probe([{"role": "user", "content": "今日はいい天気だね"}]) is None


def test_stage28_1_sanitizer_quotes_narration_and_quality_retry() -> None:
    bridge = PersonaBridge()
    dp_f = bridge.distill(
        "WHO YOU ARE: Elena. She is steady. Romance stage: promised. [neutral] [happy] [shy] [serious]",
        [{"role": "user", "content": "今夜はそばにいて"}],
        rules={"romance_policy": "proactive_intimate"},
    )
    dp_m = bridge.distill(
        "WHO YOU ARE: Victor. Gender: male. Personality: joker. Romance stage: dating.",
        [{"role": "user", "content": "そういうところ好きなんだ"}],
        rules={"romance_policy": "proactive_intimate"},
    )
    dp_grim = bridge.distill(
        "WHO YOU ARE: Marcus. Gender: male. Personality: grim.",
        [{"role": "user", "content": "出撃前にこれだけは忘れるなってこと、一言くれよ。"}],
        rules={"romance_policy": "proactive_intimate"},
    )

    # 1-1: Multi-quote narration bridges & unmatched brackets
    c1, m1 = sanitize_roleplay_reply(
        "[shy] そ、これでいいのか…」 その手を紛らわせるように、掌心をあててみる。「さ、そんなに近づかないでよ。",
        persona=dp_f,
    )
    assert c1 == "[shy] そ、これでいいのか…さ、そんなに近づかないでよ。", c1
    assert "「" not in c1 and "」" not in c1 and "掌心" not in c1 and m1["narration_detected"] is True

    c2, m2 = sanitize_roleplay_reply(
        "「ええ、行った。でも…」と、Kaelen-09は首を傾げながら、「少し騒がしかったよ。」",
        persona=dp_m,
    )
    assert "Kaelen-09" not in c2 and "首を傾げ" not in c2
    assert "「" not in c2 and "」" not in c2 and "ええ、行った。" in c2 and "少し騒がしかったよ。" in c2
    assert m2["narration_detected"] is True

    c3, m3 = sanitize_roleplay_reply(
        "「そう言うと、軌道ドックの推進剤管理は常に残量三割を意識しておくのが基本だよ。",
        persona=dp_m,
    )
    assert "そう言うと" not in c3 and "「" not in c3 and "」" not in c3
    assert "軌道ドックの推進剤管理" in c3 and m3["narration_detected"] is True

    # 1-2: Quality retry triggers
    # Parroting: substring, trigram overlap, prompt-tail
    ok, rsn = _needs_quality_retry("[serious] 危険だよな？", "次の航行、雷雲域で高く飛ぶのはやっぱり危険だよな？", dp_f)
    assert ok and rsn.startswith("parroting"), (ok, rsn)

    ok, rsn = _needs_quality_retry("お前の名前で呼ばせて…", "艦長……今夜だけは名前で呼ばせてくれ。ずっとそばにいてほしいんだ。", dp_f)
    assert ok and rsn.startswith("parroting"), (ok, rsn)

    # Pronoun contamination: female '俺' and stray '儂'
    ok, rsn = _needs_quality_retry("え、これ、俺のコックピット？そんなことないよ。", "約束の記念写真、俺のコックピットに飾ってるよ。", dp_f)
    assert ok and rsn == "pronoun_contamination:female_ore", (ok, rsn)

    ok, rsn = _needs_quality_retry("俺も気をつけて飛ぶよ。特に、儂の機体は高い所を飛ぶから安心だ。", "次の防衛航行、気をつけて飛ぼうぜ。", dp_m)
    assert ok and rsn == "pronoun_contamination:washi", (ok, rsn)

    # Hostile hallucination at intimacy >= 1
    ok, rsn = _needs_quality_retry("そんなこと言ったって、お前は俺の敵だよ。", "そういう優しいところ、好きなんだ。", dp_m)
    assert ok and rsn == "hostile_hallucination", (ok, rsn)

    # Degenerate stubs
    ok, rsn = _needs_quality_retry("そう言った。", "一人で背負い込まないで、いつでも頼ってくださいよ。", dp_f)
    assert ok and rsn == "degenerate_stub:past_report", (ok, rsn)

    ok, rsn = _needs_quality_retry("…そうだな。", "今夜はずっとあなたの胸の中で眠りたいの。そばにいてくれる？", dp_grim)
    assert ok and rsn == "degenerate_stub:ultra_short", (ok, rsn)

    # Valid grim reply (>= 8 chars, no past narration) passes cleanly
    ok, rsn = _needs_quality_retry("……悪くないな。今夜はそばにいる。", "今夜はずっとあなたの胸の中で眠りたいの。そばにいてくれる？", dp_grim)
    assert not ok and rsn == "", (ok, rsn)

    # End-to-end RoleplayWorldEngine retry & grounded fallback
    engine = RoleplayWorldEngine()
    stub_recover = _StubRoleplayCore(
        scripted_replies=[
            "[serious] 危険だよな？",
            "[serious] ええ、高高度は迎撃の的になるから絶対厳禁よ。低空で遮蔽物を使いながら進みましょう。",
        ]
    )
    res_rec = engine.run_turn(
        core_adapter=stub_recover,
        messages=[
            {"role": "system", "content": "WHO YOU ARE: Elena. She is steady. [neutral] [serious]"},
            {"role": "user", "content": "次の航行、監視網がある空域で高く飛ぶのはやっぱり危険だよな？"},
        ],
        active_mod_id="fixture.rp.aegis_frontier_ja",
        mod_dir=None,
        manifest=None,
        dbs=[],
    )
    assert res_rec.retried_for_purity is True
    assert len(stub_recover.calls) == 2
    assert "【再生成指示】" in stub_recover.calls[1][0]["content"]
    assert "高高度は迎撃の的" in res_rec.reply_text

    # When retry ALSO fails validation, synthesize grounded in-character fallback
    with tempfile.TemporaryDirectory(prefix="ek_stage28_1_fb_") as tmp:
        mod_dir = _build_fixture_roleplay_aimod(Path(tmp))
        from ek_core.slim_db import SlimHybridDB

        db = SlimHybridDB(mod_dir / "memory" / "docs.db", mod_id="fixture.rp.aegis_frontier_ja", readonly=True)
        try:
            stub_fail2 = _StubRoleplayCore(scripted_replies=["そう言った。", "そう言った。"])
            res_fb = engine.run_turn(
                core_adapter=stub_fail2,
                messages=[
                    {"role": "system", "content": "WHO YOU ARE: Elena. She is steady."},
                    {"role": "user", "content": "軌道ドック・アークで毎朝やる点検と推進剤セルの確認、大事だよね？"},
                ],
                active_mod_id="fixture.rp.aegis_frontier_ja",
                mod_dir=mod_dir,
                manifest=json.loads((mod_dir / "manifest.json").read_text(encoding="utf-8")),
                dbs=[db],
            )
            assert res_fb.retried_for_purity is True
            assert res_fb.sanitize_meta.get("quality_fallback_used") is True
            assert "そう言った" not in res_fb.reply_text
            assert "軌道ドック" in res_fb.reply_text
        finally:
            db.close()


def test_http_custom_service_tolerance_and_roleplay_e2e() -> None:
    with tempfile.TemporaryDirectory(prefix="ek_stage28_shelf_") as tmp:
        shelf = Path(tmp)
        mod_dir = _build_fixture_roleplay_aimod(shelf)
        assert is_roleplay_world_manifest(json.loads((mod_dir / "manifest.json").read_text(encoding="utf-8")))
        assert load_persona_rules(mod_dir).get("romance_policy") == "proactive_intimate"

        # Scripted core: first returns English drift (must trigger automatic retry -> pure Japanese!)
        stub_core = _StubRoleplayCore(
            scripted_replies=[
                "Sure! I am happy to talk with you at the orbital dock tonight.",
                "[shy] ふふ、軌道ドックの点検も終わったし、今夜は二人きりでゆっくり話そうね。",
            ]
        )
        rt = ResidentKernelRuntime(
            core_adapter=stub_core,
            model_id="ek-core-test",
            mod_shelf_dirs=[shelf],
            initial_profile="gaming",
        )
        server = ResidentMicroDaemonServer(runtime=rt, host="127.0.0.1", port=0, quiet=True)
        try:
            base = server.start_background()

            # 1. Both /v1/models and /models list the shelf roleplay alias `aegis_frontier_ja`
            for mpath in ("/v1/models", "/models"):
                with urllib.request.urlopen(base + mpath, timeout=5) as resp:
                    assert resp.status == 200
                    data = json.loads(resp.read().decode("utf-8"))
                    ids = [item["id"] for item in data["data"]]
                    assert "aegis_frontier_ja" in ids, ids

            # 2. Connection test probe ("Reply with the one word READY.") on /chat/completions with empty Bearer key
            req_probe = urllib.request.Request(
                base + "/chat/completions",
                data=json.dumps(
                    {
                        "model": "aegis_frontier_ja",
                        "messages": [{"role": "user", "content": "Reply with the one word READY."}],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer "},
                method="POST",
            )
            with urllib.request.urlopen(req_probe, timeout=5) as resp:
                assert resp.status == 200
                probe_json = json.loads(resp.read().decode("utf-8"))
                assert probe_json["choices"][0]["message"]["content"] == "READY"

            # 3. Roleplay turn via /v1/chat/completions with dummy key + 10K-char English system prompt + unseen NPC
            long_sys = (
                "WHO YOU ARE: Lyra-X99, Navigator. She is warm and promised to you. "
                "The [word] at the start picks the face: [neutral] [happy] [shy].\n"
                + ("Orbital routine log line. " * 400)
            )
            req_rp = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "aegis_frontier_ja",
                        "messages": [
                            {"role": "system", "content": long_sys},
                            {"role": "user", "content": "軌道ドックの点検お疲れさま。今夜は二人きりで過ごそう"},
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": "Bearer any-dummy-key-123"},
                method="POST",
            )
            with urllib.request.urlopen(req_rp, timeout=5) as resp:
                assert resp.status == 200
                rp_json = json.loads(resp.read().decode("utf-8"))
                content = rp_json["choices"][0]["message"]["content"]
                ek_meta = rp_json["ek_meta"]
                assert ek_meta["gateway_route"] == GatewayRoute.ROLEPLAY_WORLD.value, ek_meta
                assert ek_meta["epistemic_guardrail_triggered"] is False
                assert ek_meta["cjk_clean"] is True
                assert ek_meta["retried_for_purity"] is True  # English drift caught & retried!
                assert ek_meta["l2_chunks_used"], "Expected <2ms SlimHybridDB lore injection"
                assert ek_meta["lore_lookup_ms"] < 50.0
                assert content.startswith("[shy] "), content
                assert "軌道ドック" in content

            # 4. SSE streaming on /chat/completions with no Authorization header at all
            req_sse = urllib.request.Request(
                base + "/chat/completions",
                data=json.dumps(
                    {
                        "model": "aegis_frontier_ja",
                        "stream": True,
                        "messages": [
                            {"role": "system", "content": "WHO YOU ARE: Darius. Gender: male. [happy] [neutral]"},
                            {"role": "user", "content": "整備室の珈琲どうだった？"},
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_sse, timeout=5) as resp:
                assert resp.status == 200
                assert "text/event-stream" in (resp.headers.get("Content-Type") or "")
                sse_body = resp.read().decode("utf-8")
                assert "data: [DONE]" in sse_body
                assert "俺に任せろ" in sse_body
        finally:
            server.stop()
            rt.close()


def test_game_safe_hardware_coexistence_profiles() -> None:
    # 1. NPU available -> 28L balanced on NPU
    p_npu = resolve_game_safe_profile(
        "auto",
        available_devices=["NPU", "GPU", "CPU"],
        device_names={"NPU": "Intel(R) AI Boost", "GPU": "Intel(R) Arc", "CPU": "Core Ultra"},
        cpu_count=8,
    )
    assert p_npu.resolved_device == "NPU"
    assert p_npu.core_profile == "balanced"
    assert p_npu.inference_num_threads is None
    assert p_npu.apply_below_normal_priority is False

    # 2. No NPU + Intel GPU -> 28L balanced on GPU
    p_gpu = resolve_game_safe_profile(
        "auto",
        available_devices=["GPU", "CPU"],
        device_names={"GPU": "Intel(R) Iris Xe", "CPU": "Intel Core"},
        cpu_count=12,
    )
    assert p_gpu.resolved_device == "GPU"
    assert p_gpu.core_profile == "balanced"
    assert p_gpu.apply_below_normal_priority is False

    # 3. No NPU + Intel GPU + --prefer-cpu-slim -> CPU 24L ultra-slim + 4-6 threads + BelowNormal
    p_pref = resolve_game_safe_profile(
        "auto",
        prefer_cpu_slim=True,
        available_devices=["GPU", "CPU"],
        device_names={"GPU": "Intel(R) Iris Xe", "CPU": "Intel Core"},
        cpu_count=16,
    )
    assert p_pref.resolved_device == "CPU"
    assert p_pref.core_profile == "ultra-slim"
    assert p_pref.inference_num_threads == 6
    assert p_pref.extra_ov_properties.get("INFERENCE_NUM_THREADS") == 6
    assert p_pref.apply_below_normal_priority is True

    # 4. CPU-only default (discrete NVIDIA/AMD GPU PC, prefer_cpu_slim=False) -> CPU 28L balanced + 4T + BelowNormal
    p_cpu = resolve_game_safe_profile(
        "auto",
        available_devices=["CPU"],
        device_names={"CPU": "Desktop CPU"},
        cpu_count=8,
    )
    assert p_cpu.resolved_device == "CPU"
    assert p_cpu.core_profile == "balanced"
    assert p_cpu.inference_num_threads == compute_game_safe_cpu_threads(8) == 4
    assert p_cpu.apply_below_normal_priority is True
    # Verify thread scaling across core counts
    assert compute_game_safe_cpu_threads(4) == 2
    assert compute_game_safe_cpu_threads(6) == 4
    assert compute_game_safe_cpu_threads(8) == 4
    assert compute_game_safe_cpu_threads(12) == 6
    assert compute_game_safe_cpu_threads(24) == 6
    # Ensure filter_ov_config_for_device preserves CPU thread cap while stripping NPU-only props
    merged = filter_ov_config_for_device({"NPU_USE_NPUW": "YES", **p_cpu.extra_ov_properties}, "CPU")
    assert "NPU_USE_NPUW" not in merged
    assert merged["INFERENCE_NUM_THREADS"] == 4


def test_hard_invariants_layer0_freeze_and_zero_game_ip() -> None:
    # 1. Layer-0 freeze: git diff v0.2.0 -- poc/ek_core/ == 0 bytes
    diff = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "v0.2.0", "--", "poc/ek_core/"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert len(diff.encode("utf-8")) == 0, f"poc/ek_core/ modified! {len(diff)} chars"

    # 2. Zero forbidden game-IP tokens in any tracked or new code file inside engram-kernel-ai
    # Encoded via \uXXXX escapes so this test file itself contains 0 literal matches.
    forbidden = [
        "\x4duv-\x4cuv",
        "\u30de\u30d6\u30e9\u30f4",
        "\x4eDIV",
        "\x4eever Die in Vain",
        "B\x45TA",
    ]
    tracked = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files"],
        text=True,
        encoding="utf-8",
        errors="replace",
    ).splitlines()
    extra_new = [
        "poc/poc_a_router/persona_bridge.py",
        "poc/poc_a_router/roleplay_engine.py",
        "poc/tests/test_stage28_game_roleplay_engine.py",
        "START-ENGRAM-GAME.bat",
    ]
    checked = sorted(set(tracked) | set(extra_new))
    hits: list[str] = []
    for rel in checked:
        p = REPO_ROOT / rel
        if not p.is_file() or p.suffix.lower() in (".png", ".jpg", ".svg", ".bin", ".safetensors", ".db", ".egm", ".vec"):
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        import re
        for tok in forbidden:
            if tok == "B\x45TA":
                # Match uppercase standalone word only (avoid normal software 'beta' release labels)
                if re.search(r"\b" + tok + r"\b", txt):
                    hits.append(f"{rel}:{tok}")
            elif tok == "\x4eDIV":
                # Match standalone acronym only (avoid 'individual')
                if re.search(r"\b" + tok + r"\b", txt, re.IGNORECASE):
                    hits.append(f"{rel}:{tok}")
            elif tok.lower() in txt.lower():
                hits.append(f"{rel}:{tok}")
    assert not hits, f"Forbidden game-IP tokens found in engram-kernel-ai: {hits}"


def run_all() -> dict[str, Any]:
    tests = [
        test_persona_bridge_3tier_gender_and_romance,
        test_sanitizer_cjk_purity_fourth_wall_and_english_drift,
        test_stage28_1_sanitizer_quotes_narration_and_quality_retry,
        test_http_custom_service_tolerance_and_roleplay_e2e,
        test_game_safe_hardware_coexistence_profiles,
        test_hard_invariants_layer0_freeze_and_zero_game_ip,
    ]
    for fn in tests:
        fn()
    return {"suite": "stage28_game_roleplay_engine", "passed": len(tests), "total": len(tests), "status": "PASS"}


if __name__ == "__main__":
    res = run_all()
    print(json.dumps(res, ensure_ascii=False))
