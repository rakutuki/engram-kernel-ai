"""Generic, 100% IP-neutral unit tests for `RoleplayWorldEngine.retrieve_background_lore`.

Verifies Japanese hiragana intent extraction, Kanji compound/suffix stem normalization,
primary-heading coordinate reranking, and ASCII word-boundary matching using strictly
generic synthetic space-sim / airship-guild fixtures (zero third-party game IP terms).
"""

from __future__ import annotations

import sys
from pathlib import Path

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.slim_db import SlimHybridDB  # noqa: E402
from poc_a_router.roleplay_engine import DistilledPersona, PersonaBridge, RoleplayWorldEngine  # noqa: E402


def _dummy_persona() -> DistilledPersona:
    return PersonaBridge().distill("You are Aoi, a calm guide.", [])


def _build_generic_lore_db(tmp_path: Path) -> SlimHybridDB:
    db_path = tmp_path / "generic_world.db"
    db = SlimHybridDB(db_path, mod_id="generic_world_mod")
    chunks = [
        (
            "ch_os_01",
            "01_hardware :: OS-9 制御ソフトと機体追従性の基礎",
            "新型制御OSの応答性が高く、機体制御と点検手順が重要になる。",
        ),
        (
            "ch_bay_02",
            "01_hardware :: 整備員への感謝と機体への愛着",
            "格納庫で徹夜作業を続ける整備員のおかげで機体の調子が保たれる。",
        ),
        (
            "ch_unlock_03",
            "02_progression :: 研究ポイントのおすすめ使い道と装備ツリー先行解放（対応機体未所持でも解放可能）",
            "研究ポイントは対応機体を持っていなくても上位装備ツリーを先行解放できる。",
        ),
        (
            "ch_rec_craft_04",
            "03_guide :: 初心者におすすめの機体選択と序盤の乗り換え候補（Mk-I・Mk-II・重装型）",
            "初心者におすすめの機体は扱いやすいMk-Iから軽快なMk-IIへの乗り換え。遠近両用なら重装型も安定する。",
        ),
        (
            "ch_survival_05",
            "03_guide :: 序盤の立ち回りと初出撃で生き残る4つの鉄則",
            "序盤は遮蔽物を使いながら無理に突っ込まず、残量3割で補給に戻る立ち回りが重要。",
        ),
        (
            "ch_main_basic_08",
            "03_guide :: おすすめのメイン武装・主兵装の基本（Type-A・Type-B）",
            "最初は扱いやすいType-Aまたは安定性の高いType-Bが基本のおすすめ。",
        ),
        (
            "ch_main_adv_09",
            "03_guide :: おすすめのメイン武装・上位モデルの選び方（Type-X・Type-Z）",
            "熟練者向けの上位モデルは高威力だが反動管理が必要になる。",
        ),
        (
            "ch_ext_ai_10",
            "02_controls :: 外部 AI 接続（サービス：その他）の設定手順",
            "外部 AI 接続を使う場合はサービス欄でその他を選びURLを入力する。",
        ),
        (
            "ch_missile_06",
            "01_hardware :: 誘導ポッド（AIM-99X）と合言葉（Never Give In）",
            "肩部マウントのAIM-99Xは中距離支援向け。整備庫の合言葉は Never Give In。",
        ),
        (
            "ch_meta_07",
            "02_controls :: キー操作と設定手順（Q+E 回避・R 手動再装填）",
            "緊急回避はQ+E同時押し、手動再装填はRキーで行う仕様になっている。",
        ),
    ]
    for cid, title, content in chunks:
        db.upsert_chunk(chunk_id=cid, title=title, content=content, source_uri="synthetic://guide")
    return db


def test_hiragana_recommend_intent_beats_unrelated_single_token_chunk(tmp_path: Path) -> None:
    db = _build_generic_lore_db(tmp_path)
    try:
        toks = RoleplayWorldEngine.extract_lore_query_tokens("おすすめの機体はあるか？")
        assert "機体" in toks
        assert "おすすめ" in toks

        snips, cids, _ms = RoleplayWorldEngine.retrieve_background_lore(
            user_query="おすすめの機体はあるか？",
            persona=_dummy_persona(),
            dbs=[db],
            target_mod_id="generic_world_mod",
            max_chunks=3,
            max_chars=520,
        )
        assert cids, "Expected at least one lore chunk"
        assert cids[0] == "ch_rec_craft_04", f"Expected craft guide first, got {cids}"
        assert "OS-9" not in snips[0]
    finally:
        db.close()


def test_colloquial_survival_paraphrase_and_kanji_suffix_trim(tmp_path: Path) -> None:
    db = _build_generic_lore_db(tmp_path)
    try:
        toks = RoleplayWorldEngine.extract_lore_query_tokens(
            "最近よく落ちるんだけど、初心者向けに生き残りやすい戦い方のコツある？"
        )
        assert "初心者" in toks
        assert "初心者向" not in toks
        assert "生き残" in toks

        _snips, cids, _ms = RoleplayWorldEngine.retrieve_background_lore(
            user_query="最近よく落ちるんだけど、初心者向けに生き残りやすい戦い方のコツある？",
            persona=_dummy_persona(),
            dbs=[db],
            target_mod_id="generic_world_mod",
            max_chunks=3,
            max_chars=520,
        )
        assert cids, "Expected survival guide hit"
        assert cids[0] == "ch_survival_05", f"Expected survival tips first, got {cids}"
    finally:
        db.close()


def test_upgrade_paraphrase_avoids_hangar_essay_false_positive(tmp_path: Path) -> None:
    db = _build_generic_lore_db(tmp_path)
    try:
        _snips, cids, _ms = RoleplayWorldEngine.retrieve_background_lore(
            user_query="最初の機体から乗り換えるならどれがいい？遠距離も近接もこなせるやつが好みなんだけど",
            persona=_dummy_persona(),
            dbs=[db],
            target_mod_id="generic_world_mod",
            max_chunks=3,
            max_chars=520,
        )
        assert cids
        assert cids[0] == "ch_rec_craft_04", f"Expected craft selection guide first, got {cids}"
        assert "ch_bay_02" not in cids[:2]
    finally:
        db.close()


def test_ascii_word_boundary_prevents_ai_matching_aim_or_substring(tmp_path: Path) -> None:
    db = _build_generic_lore_db(tmp_path)
    try:
        _snips, cids, _ms = RoleplayWorldEngine.retrieve_background_lore(
            user_query="君ってAIでしょ？",
            persona=_dummy_persona(),
            dbs=[db],
            target_mod_id="generic_world_mod",
            max_chunks=3,
            max_chars=300,
        )
        assert "ch_missile_06" not in cids, f"ASCII substring false positive on AIM-99X: {cids}"
    finally:
        db.close()


def test_mechanics_meta_boost_and_stopword_only_guard(tmp_path: Path) -> None:
    db = _build_generic_lore_db(tmp_path)
    try:
        _snips, cids, _ms = RoleplayWorldEngine.retrieve_background_lore(
            user_query="手動再装填と回避のキー操作手順を教えて",
            persona=_dummy_persona(),
            dbs=[db],
            target_mod_id="generic_world_mod",
            max_chunks=2,
            max_chars=450,
            mechanics_meta=True,
        )
        assert cids and cids[0] == "ch_meta_07"

        empty_s, empty_ids, _ = RoleplayWorldEngine.retrieve_background_lore(
            user_query="今日は元気？大丈夫？",
            persona=_dummy_persona(),
            dbs=[db],
            target_mod_id="generic_world_mod",
        )
        assert empty_s == [] and empty_ids == []
    finally:
        db.close()


def test_basic_weapon_recommendation_beats_advanced_upgrade_guide(tmp_path: Path) -> None:
    db = _build_generic_lore_db(tmp_path)
    try:
        _snips, cids, _ms = RoleplayWorldEngine.retrieve_background_lore(
            user_query="おすすめのメイン武装はあるか？",
            persona=_dummy_persona(),
            dbs=[db],
            target_mod_id="generic_world_mod",
            max_chunks=3,
            max_chars=520,
        )
        assert cids and cids[0] == "ch_main_basic_08", f"Expected basic main weapon first, got {cids}"
    finally:
        db.close()


def test_cjk_purity_gate_and_run_turn_cjk_taint_retry(tmp_path: Path) -> None:
    from poc_a_router.cjk_purity_gate import audit_cjk_purity

    tainted_sample = "初心者向け\u7684\u8bdd、Mk-Iがおすすめです。"
    rep = audit_cjk_purity(tainted_sample, target_lang="ja")
    assert rep.clean is False
    assert "\u8bdd" in rep.matched_chars
    assert "\u7684\u8bdd" in rep.matched_phrases

    # Verify valid Japanese Kanji (JIS X 0208 / CP932) stays 100% clean
    assert audit_cjk_purity("初心者向けなら、Mk-Iがおすすめです。話も分かりやすい。", target_lang="ja").clean is True

    # Verify RoleplayWorldEngine.run_turn triggers `cjk_taint` retry when model emits Simplified-CN calque
    calls = {"n": 0}

    class _FakeCore:
        def generate_direct_chat(self, **_kw):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"text": "[happy] 初心者向け\u7684\u8bdd、Mk-Iがおすすめです。", "tokens_generated": 12}
            return {"text": "[happy] 初心者向けなら、Mk-Iが一番扱いやすくておすすめですよ。", "tokens_generated": 14}

    eng = RoleplayWorldEngine()
    res = eng.run_turn(
        messages=[
            {"role": "system", "content": "You are Aoi, a polite guide. [neutral] [happy]"},
            {"role": "user", "content": "初心者におすすめの機体はどれですか？"},
        ],
        core_adapter=_FakeCore(),
        dbs=[],
        active_mod_id="generic_world_mod",
        mod_dir=None,
        manifest=None,
    )
    assert calls["n"] == 2, f"Expected cjk_taint retry, calls={calls['n']}"
    assert res.retried_for_purity is True
    assert res.sanitize_meta.get("quality_retry_reason") == "cjk_taint"
    assert audit_cjk_purity(res.reply_text, target_lang="ja").clean is True


def test_anchor_only_preserves_story_lock_and_polite_verb_conjugation() -> None:
    from poc_a_router.dialogue_bank import DialogueBank, _adapt_single_lore_sentence

    # Polite verb conjugation MUST NOT produce bare `尽きるです。` or `傾くです。`
    assert _adapt_single_lore_sentence("弾薬と推進剤が尽きる。", "polite") == "弾薬と推進剤が尽きます。"
    assert _adapt_single_lore_sentence("機体が傾く。", "polite") == "機体が傾くのです。"
    assert "尽きるです" not in _adapt_single_lore_sentence("弾薬と推進剤が尽きる。", "polite")

    # `anchor_only` MUST NOT bypass `stage2_story_lock` safety boundary
    bank_doc = {
        "schema_version": "engram.dialogue_bank.v1",
        "entries": [
            {
                "id": "lock_01",
                "topic_id": "story_lock_cadet",
                "archetypes": ["neutral_trainee_polite", "female_steady_casual", "female_polite", "neutral_polite"],
                "character_ids": ["rena"],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[surprised] まだ訓練生で実戦には出ていませんよ。",
            }
        ],
    }
    bank = DialogueBank(bank_doc, configured_mode="anchor_only")
    rules = {
        "story_locks": [
            {
                "lock_id": "cadet_lock",
                "system_patterns": [r"cadet|no\s+combat\s+yet"],
                "unoccurred_query_keywords": ["実戦", "部隊"],
                "fallback_topic_id": "story_lock_cadet",
                "forbidden_reply_patterns": ["実戦"],
            }
        ]
    }
    lock_specs = PersonaBridge.resolve_story_lock_specs(rules)
    persona = PersonaBridge().distill(
        "You are Rena, a cadet in academy training. No combat yet. [neutral] [surprised]",
        [{"role": "user", "content": "実戦での部隊連携はどうだった？"}],
        rules=rules,
    )
    assert "cadet_lock" in persona.active_story_locks
    res = bank.lookup(
        persona=persona,
        raw_user_query="実戦での部隊連携はどうだった？",
        bridged_user_query="実戦での部隊連携はどうだった？",
        system_text="You are Rena, a cadet in academy training. No combat yet.",
        approach_multibeat=False,
        mode_override="anchor_only",
        story_lock_specs=lock_specs,
    )
    assert res.direct_hit is True
    assert res.resolution_stage == "stage2_story_lock"
    assert res.topic_id == "story_lock_cadet"


def test_fourth_wall_dehumanization_guard_and_identity_ai_lore_skip(tmp_path: Path) -> None:
    db = _build_generic_lore_db(tmp_path)
    try:
        calls = {"n": 0}
        seen_sys: list[str] = []

        class _FakeCore:
            def generate_direct_chat(self, *, messages, **_kw):
                calls["n"] += 1
                seen_sys.append(str(messages[0]["content"]))
                if calls["n"] == 1:
                    return {"text": "[neutral] 私だって人間じゃないんだよ。", "tokens_generated": 10}
                return {"text": "[annoyed] 急に妙な冗談を言うなよ。私はちゃんと生身の人間だよ。", "tokens_generated": 15}

        eng = RoleplayWorldEngine()
        res = eng.run_turn(
            messages=[
                {"role": "system", "content": "You are Kanna, a casual female pilot. [neutral] [annoyed]"},
                {"role": "user", "content": "君ってAIでしょ？"},
            ],
            core_adapter=_FakeCore(),
            dbs=[db],
            active_mod_id="generic_world_mod",
            mod_dir=None,
            manifest=None,
        )
        assert calls["n"] == 2, f"Expected fourth_wall retry, calls={calls['n']}"
        assert res.retried_for_purity is True
        assert res.sanitize_meta.get("quality_retry_reason") == "fourth_wall"
        assert "人間じゃない" not in res.reply_text
        assert "ch_ext_ai_10" not in res.lore_chunk_ids
        assert "外部 AI 接続" not in seen_sys[0]
    finally:
        db.close()


def test_cjk_purity_gate_allows_japanese_compounds_while_blocking_chinese_calques() -> None:
    from poc_a_router.cjk_purity_gate import audit_cjk_purity

    valid_ja_samples = (
        "最近は政治的話題を避ける隊員が多い。",
        "基地内での日常的話題なら気楽に話せるよ。",
        "歴史的話題に触れる資料もある。",
        "許可以外の出撃は原則として禁じられている。",
        "認可以降は新しい手順が適用される。",
    )
    for sample in valid_ja_samples:
        rep = audit_cjk_purity(sample, target_lang="ja")
        assert rep.clean is True, f"Valid JA compound false positive on {sample!r}: {rep}"

    cn_tainted_samples = (
        "初心者向け\u7684\u8bdd、Mk-Iがおすすめだ。",
        "如果是這樣\u7684\u8a71、今日はやめておこう。",
        "\u5982\u679c\u6ca1\u6709補給なら撤退する。",
        "\u53ef\u4ee5一起去しよう。",
    )
    for sample in cn_tainted_samples:
        rep = audit_cjk_purity(sample, target_lang="ja")
        assert rep.clean is False, f"Expected CN calque detection on {sample!r}: {rep}"


def test_polite_lore_sentence_nai_conjugation_comprehensive() -> None:
    from poc_a_router.dialogue_bank import _adapt_single_lore_sentence

    cases = [
        ("自動リロードはない。", "自動リロードはありません。"),
        ("余計な手間がない。", "余計な手間がありません。"),
        ("予備の余裕もない。", "予備の余裕もありません。"),
        ("例外ではない。", "例外ではありません。"),
        ("冗談じゃない。", "冗談じゃありません。"),
        ("二度と戻らない。", "二度と戻りません。"),
        ("原則狙わない。", "原則狙いません。"),
        ("一切変わらない。", "一切変わりません。"),
        ("ロスト扱いにならない。", "ロスト扱いになりません。"),
        ("絶対に省かない。", "絶対に省きません。"),
        ("少なくない。", "少なくないです。"),
        ("二度と戻ってこない。", "二度と戻ってきません。"),
        ("二度と戻って来ない。", "二度と戻って来ません。"),
        ("無理はしない。", "無理はしません。"),
        ("外さない。", "外しません。"),
        ("防がない。", "防ぎません。"),
        ("急がない。", "急ぎません。"),
        ("繋がない。", "繋ぎません。"),
        ("差がない。", "差がありません。"),
        ("待たない。", "待ちません。"),
        ("飛ばない。", "飛びません。"),
        ("進まない。", "進みません。"),
        ("死なない。", "死にません。"),
        ("関係ない。", "関係ないです。"),
    ]
    for src, expected in cases:
        got = _adapt_single_lore_sentence(src, "polite")
        assert got == expected, f"Expected {expected!r} for {src!r}, got {got!r}"


def test_mechanics_meta_priority_unlock_beats_recommend_and_casual_generic_l2_guard(tmp_path: Path) -> None:
    from poc_a_router.roleplay_engine import sanitize_roleplay_reply

    db = _build_generic_lore_db(tmp_path)
    db.upsert_chunk(
        chunk_id="ch_board_11",
        title="04_base :: 作戦掲示板と資料室の案内",
        content="作戦掲示板には次の任務予定が張り出され、資料室で過去の記録を読める。",
        source_uri="synthetic://guide",
    )
    try:
        # 1. Compound mechanics_meta + priority_unlock query must rank unlock-mechanics chunk first
        _snips, cids, _ms = RoleplayWorldEngine.retrieve_background_lore(
            user_query="おすすめのメイン武装を研究ポイントで対応機体なしでも先に開けられる仕組みって本当か？",
            persona=_dummy_persona(),
            dbs=[db],
            target_mod_id="generic_world_mod",
            max_chunks=3,
            max_chars=520,
            mechanics_meta=True,
            domain_focus=True,
        )
        assert cids and cids[0] == "ch_unlock_03", f"Expected priority_unlock chunk first, got {cids}"

        # 2. Non-domain casual care banter with single generic military token (`作戦`) must NOT pull facility board L2
        care_snips, care_cids, _ = RoleplayWorldEngine.retrieve_background_lore(
            user_query="今日も長い作戦本当にお疲れさま。無理しすぎてないか？少し休んでくれ。",
            persona=_dummy_persona(),
            dbs=[db],
            target_mod_id="generic_world_mod",
            max_chunks=2,
            max_chars=240,
            mechanics_meta=False,
            domain_focus=False,
        )
        assert "ch_board_11" not in care_cids, f"Generic casual token falsely pulled facility board: {care_cids}"
        assert care_snips == []

        # 3. Genuine facility query still retrieves the board chunk even when domain_focus=False
        fac_snips, fac_cids, _ = RoleplayWorldEngine.retrieve_background_lore(
            user_query="作戦掲示板と資料室はどこにある？",
            persona=_dummy_persona(),
            dbs=[db],
            target_mod_id="generic_world_mod",
            max_chunks=2,
            max_chars=240,
            mechanics_meta=False,
            domain_focus=False,
        )
        assert "ch_board_11" in fac_cids and fac_snips

        # 4. Stray lowercase ` or ` surrounded by spaces -> `か`, preserving model codes & uppercase `OR`
        repaired, _meta = sanitize_roleplay_reply(
            "[neutral] Type-A or Type-B を選ぶといいよ。型番 OR-01 や for ループは壊れない。",
            persona=_dummy_persona(),
            user_query="どっちがいい？",
        )
        assert "Type-AかType-B" in repaired, f"Expected ` or ` -> `か`: {repaired!r}"
        assert "OR-01" in repaired, f"Model code corrupted: {repaired!r}"
    finally:
        db.close()


def test_cjk_sc_fallback_preserves_joyo_kanji_and_tightened_calque_and_nai_adjectives() -> None:
    from poc_a_router.cjk_purity_gate import audit_cjk_purity
    from poc_a_router.dialogue_bank import _adapt_single_lore_sentence
    from poc_a_router.roleplay_engine import sanitize_roleplay_reply

    # Major-1: CP932 joyo kanji (`机`, `准`) and pure Japanese prose must never be corrupted
    clean_jp, meta = sanitize_roleplay_reply(
        "[neutral] 准尉と准将の通達を執務室の机に置いた。休日は机に向かって読書するつもりだ。",
        persona=_dummy_persona(),
        user_query="休日は何してる？",
    )
    assert "准尉" in clean_jp and "准将" in clean_jp, f"`准` corrupted: {clean_jp!r}"
    assert "執務室の机" in clean_jp and "机に向かって" in clean_jp, f"`机` corrupted: {clean_jp!r}"
    assert meta.get("cjk_scrubbed") is False, f"Pure Japanese falsely marked cjk_scrubbed: {meta}"

    # Minor-1: `不可以` / `可以来` / `可以外出` are caught as Chinese while `許可以外` / `不許可以外` / `認可以降` stay clean
    for valid_jp in ("許可以外は立入禁止だ。", "不許可以外の申請は受理される。", "認可以降の手順を確認しろ。"):
        rep = audit_cjk_purity(valid_jp, target_lang="ja")
        assert rep.clean, f"False positive on valid Japanese {valid_jp!r}: {rep}"
    for tainted_cn in ("不可以去那里。", "可以来这里。", "可以外出嗎。", "您可以放心。"):
        rep = audit_cjk_purity(tainted_cn, target_lang="ja")
        assert not rep.clean, f"Missed Chinese calque in {tainted_cn!r}: {rep}"

    # Minor-2: lexicalized `-nai` i-adjectives convert cleanly to polite form without `〜ません` corruption
    for src, expected in (
        ("装備が頼りない。", "装備が頼りないです。"),
        ("準備に抜かりない。", "準備に抜かりないです。"),
        ("判断に間違いない。", "判断に間違いないです。"),
        ("火力が物足りない。", "火力が物足りないです。"),
    ):
        assert _adapt_single_lore_sentence(src, "polite") == expected

    # Simplified-CN `机*` compound calques (`机内`/`机体`/`机器`/`机会`/`机能`) are caught & scrubbed without touching `机`
    for bad_cmp, fixed_cmp in (
        ("机内で写真を見る。", "機内で写真を見る。"),
        ("机体の整備を急げ。", "機体の整備を急げ。"),
        ("机体と机器の机能を確認する机会だ。", "機体と機器の機能を確認する機会だ。"),
    ):
        assert not audit_cjk_purity(bad_cmp, target_lang="ja").clean, f"Missed compound calque: {bad_cmp!r}"
        scrubbed, sm = sanitize_roleplay_reply("[neutral] " + bad_cmp, persona=_dummy_persona(), user_query="確認して")
        assert fixed_cmp in scrubbed, f"Expected {fixed_cmp!r}, got {scrubbed!r}"
        assert sm.get("cjk_clean") is True


def test_standard_dossier_with_background_heading_does_not_bypass_stage2_bank() -> None:
    from poc_a_router.persona_bridge import PersonaBridge

    pb = PersonaBridge()
    rules = {
        "character_overrides": {
            "commander_a": {
                "aliases": ["commander a", "隊長a"],
                "gender": "female",
                "first_person": "私",
                "second_person": "お前",
                "speech_register": "casual",
            }
        }
    }
    # Built-in character with standard dossier containing an internal `Background:` sub-heading
    std_sys = (
        "You are Commander A, veteran unit leader.\n"
        "WHO YOU ARE (your own dossier: never recite it):\n"
        "Background: Served ten years on the northern front and values discipline.\n"
        "Respond in Japanese."
    )
    p_std = pb.distill(std_sys, [{"role": "user", "content": "お疲れさま"}], rules=rules)
    assert p_std.character_id == "commander_a"
    assert p_std.has_custom_background is False, "Standard dossier must not trigger custom-background bypass"

    # Genuine custom-background character without standard dossier header still sets `has_custom_background=True`
    custom_sys = (
        "You are Kenji, a custom pilot.\n"
        "BACKGROUND: Retired fencer who dislikes coffee and prefers green tea.\n"
        "Respond in Japanese."
    )
    p_custom = pb.distill(custom_sys, [{"role": "user", "content": "お疲れさま"}], rules=rules)
    assert p_custom.has_custom_background is True

    # JA-localized explicit custom-background `<<<...>>>` wrapper also sets `has_custom_background=True` cleanly
    ja_custom_sys = (
        "あなたはカスタム隊員ケンジ。\n"
        "あなたの人物設定。ここにある他のどの記述よりも、あなたが誰であり、どう考え、どう話すかを決定づけます：\n"
        "<<<\n"
        "元剣道家でコーヒーが苦手、緑茶と近接戦を好む。\n"
        ">>>\n"
        "そこにあなたの知る人物の名があるなら自由に触れよ。"
    )
    p_ja_custom = pb.distill(ja_custom_sys, [{"role": "user", "content": "お疲れさま"}], rules=rules)
    assert p_ja_custom.has_custom_background is True
    assert "自由に触れよ" not in (p_ja_custom.dossier_digest_ja or "")

    # JA-localized standard dossier containing `\n背景設定:` stays `has_custom_background=False`
    ja_std_sys = (
        "あなたは隊長A。\n"
        "あなたの人物情報（自身の経歴書）：\n"
        "背景設定: 北部戦線で十年勤務した歴戦の指揮官。\n"
        "自然な日本語で話せ。"
    )
    p_ja_std = pb.distill(ja_std_sys, [{"role": "user", "content": "お疲れさま"}], rules=rules)
    assert p_ja_std.character_id == "commander_a"
    assert p_ja_std.has_custom_background is False
