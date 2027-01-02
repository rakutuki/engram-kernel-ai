"""Stage-34 Regression Suite: Turnkey `.aimod` Auto-Forge Studio v3 & 8-Gate `lint-mod`.

Verifies:
1. All 8 deterministic quarantine gates in `poc_a_router.aimod_linter.lint_aimod`:
   - Gate 1: pure-data whitelist, zero WAL/SHM, pre-extract Zip-Slip & forbidden ext quarantine
   - Gate 2: 64B `EGM1` binary ABI header & slot/size alignment
   - Gate 3: strict JSON schemas (manifest, persona_rules 2.0, utterance_bridge, dialogue_bank, roster)
   - Gate 4: placeholder hygiene (runtime slots allowed vs unknown `{slot}` / `fallback_contextual` / `{{...}}` / `TODO`)
   - Gate 5: Simplified-CN zero-contagion (`audit_cjk_purity`)
   - Gate 6: PII / private LAN IP / OS user path / secret key zero-leak quarantine
   - Gate 7: L2 SQLite integrity, non-WAL mode, and self-retrieval Recall >= 90%
   - Gate 8: `.egm` Null-Safe & `alpha=0.0` 0-ULP + `adapters/*` finite & GQA shape parity
2. All 4 Auto-Forge Studio v3 packs (`knowledge` w/ AST chunker + checkpoint resume,
   `roleplay_world` from 100% IP-neutral third-party manuscripts + live RoleplayWorldEngine
   verification, `persona_skill`, and `model_roster`).
3. Unified `99_user_crystallized` overlay promotion (`list_promotable_topics` &
   `promote_crystallized_to_aimod`) with PII re-scrub, CJK gate, 8-gate lint & `.aimod.zip`.
4. CLI (`ek_cli.py lint-mod`, `studio forge-*`, `studio promote`) & `ResidentKernelRuntime` APIs.
5. Hard invariants: Layer-0 `poc/ek_core/` 0-byte diff vs `v0.2.0`, zero `torch` in runtime
   modules, and `ui_cockpit.html` size/hygiene compliance.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file as np_save_safetensors

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader, ProfileConfig
from ek_core.ek_compile_fast import HashedCharNgramEncoder256
from ek_core.slim_db import SlimHybridDB
from poc_a_router.aimod_linter import format_lint_report_text, lint_aimod
from poc_a_router.crystallized_promoter import (
    list_promotable_topics,
    promote_crystallized_to_aimod,
)
from poc_a_router.roleplay_engine import RoleplayWorldEngine
from poc_a_router.roster_aimod import load_model_roster_aimod
from poc_a_router.vault_crystallizer import (
    VaultExtractionPayload,
    VaultKnowledgeChunk,
    crystallize_vault_payload,
)
from scripts.studio_v3_forge import (
    forge_knowledge_pack,
    forge_model_roster_pack,
    forge_persona_skill_pack,
    forge_roleplay_world_pack,
)


def _sample_neutral_rp_sources(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create 100% IP-neutral third-party world lore, character CSV, and world_spec JSON."""
    lore_md = tmp_path / "stellar_dock_lore.md"
    lore_md.write_text(
        """# 軌道整備基地ステラ・ドック7 運用要綱

## 基地概要と補給プロトコル
ステラ・ドック7は外縁宙域の第4ラグランジュ点に配置された民間兼用の軌道整備基地である。
定期補給船ポラリス便は72時間周期でドックB-04へ接岸し、推進剤および冷却材を供給する。

## 緊急退避手順 CODE-AMBER
ドック内の気圧低下が基準値 82.5 kPa を下回った場合、全区画の隔壁ロックが 12 秒以内に自動閉鎖される。
整備班は酸素パック型式 OX-400 を装着し、中央連絡通路の緑色誘導灯に従って避難ハブへ移動する。

## 通信暗号とコールサイン規約
通常業務回線はチャンネル 14B を使用し、機密連絡時はワンタイム鍵プロトコル VEC-9 へ切り替える。
整備責任者は毎シフト開始時にドック運用日誌のチェックサムを確認する義務がある。
""",
        encoding="utf-8",
    )

    chars_csv = tmp_path / "characters.csv"
    chars_csv.write_text(
        "character_id,display_name,aliases,gender,role_label,speech_register,is_trainee,first_person,second_person,tone_desc,greeting_en,greeting_ja,domain_facts,catchphrases\n"
        "haruka,ハルカ,整備主任|ハル,female,整備主任,casual,false,あたし,あんた,気さくで頼もしい先輩口調。,Ready for the dock shift?,[happy] おつかれ、{second_person}。ドックの点検、今日もよろしくね。,ドックB-04の推進剤ラインとOX-400酸素パックの保守責任者。,整備は段取りが九割だよ。\n"
        "ren,レン,管制官|レン主任,male,軌道管制官,polite,false,私,あなた,冷静で実務的な敬語口調。,Dock telemetry looks steady.,[neutral] 軌道管制のレンです。現在のドック計器は安定しています。,チャンネル14Bの通信管理とポラリス便の接岸管制を担当。,数値に異常はありません。\n"
        "mira,ミラ,見習い|ミラ候補生,neutral,整備見習い,polite,true,私,あなた,誠実で丁寧な見習い口調。,Reporting for inspection.,[happy] 本日の点検に伺いました、{second_person}。,ステラ・ドック7の新人整備候補生。安全規程CODE-AMBERを暗記している。,確認を徹底します。\n",
        encoding="utf-8",
    )

    spec_json = tmp_path / "world_spec.json"
    spec_json.write_text(
        json.dumps(
            {
                "world_brief_ja": "外縁宙域の軌道整備基地ステラ・ドック7で働く整備員として自然に会話する。",
                "domain_focus_keywords": ["ステラ・ドック", "ポラリス", "CODE-AMBER", "OX-400", "14B", "隔壁"],
                "mechanics_meta_keywords": ["操作", "キー", "画面", "UI", "ログ"],
                "stat_patterns": [
                    {
                        "key": "dock_shifts_together",
                        "pattern": r"dock_shifts_together\s*[:=]\s*(\d+)",
                        "label_ja": "共同シフト",
                        "unit_ja": "回",
                    }
                ],
                "story_locks": [
                    {
                        "lock_id": "lock_polaris_incident",
                        "system_patterns": [r"polaris_incident_occurred\s*[:=]\s*false"],
                        "unoccurred_query_keywords": ["ポラリス爆発事故", "ドック崩落"],
                        "fallback_topic_id": "polaris_not_happened",
                        "forbidden_reply_patterns": [r"ポラリスが爆発した"],
                    }
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return lore_md, chars_csv, spec_json


# =============================================================================
# 1. Studio v3 Pack 1: `knowledge` (AST-aware Python + Markdown + Checkpoint)
# =============================================================================


def test_studio_v3_knowledge_ast_and_checkpoint_resume(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_docs"
    src_dir.mkdir()
    (src_dir / "scheduler.py").write_text(
        '"""Deterministic priority queue module for orbital dock telemetry."""\n\n'
        "class TelemetryScheduler:\n"
        '    """Schedules sensor sweeps with priority lanes P0, P1, and P2."""\n'
        "    def enqueue_sweep(self, sensor_id: str, priority: int = 1) -> str:\n"
        '        """Enqueue a telemetry sweep frame with bounded latency."""\n'
        '        return f"{sensor_id}:{priority}"\n\n'
        "def compute_checksum_v4(payload: bytes) -> int:\n"
        '    """Compute deterministic 32-bit dock frame checksum."""\n'
        "    return sum(payload) & 0xFFFFFFFF\n",
        encoding="utf-8",
    )
    (src_dir / "protocol.md").write_text(
        "# ドック計器プロトコル V4\n\n"
        "## フレーム構成\n"
        "全フレームは先頭マジック DOCK4 と 32-bit チェックサムを持つ。\n\n"
        "## 異常通知\n"
        "温度センサ T-90 が 85.0 度を超えると P0 緊急アラートが発報される。\n",
        encoding="utf-8",
    )

    ckpt = tmp_path / "ckpt.jsonl"
    out_dir = tmp_path / "dock_knowledge.aimod"
    res1 = forge_knowledge_pack(
        mod_id="user.docs.dock_telemetry",
        display_name="Dock Telemetry Spec",
        out_mod_dir=out_dir,
        input_paths=[src_dir],
        topics=["センサ校正手順", "緊急停止シーケンス"],
        keywords=["TelemetryScheduler", "DOCK4", "T-90"],
        checkpoint_jsonl=ckpt,
        export_zip=True,
    )
    assert res1["status"] == "ok"
    assert res1["lint_report"]["passed"] is True
    assert res1["lint_report"]["gates_passed"] == 8
    assert res1["topics_distilled"] == 2
    assert res1["topics_resumed"] == 0
    assert res1["zip_package"] is not None
    zip_p = Path(res1["zip_package"]["path"])
    assert zip_p.is_file()

    # Lint the exported `.aimod.zip` directly -> 8/8 PASS + SHA-256 manifest
    z_lint = lint_aimod(zip_p)
    assert z_lint["passed"] is True, z_lint["errors"]
    assert z_lint["source_kind"] == "zip"
    assert len(z_lint["sha256_manifest"]["cartridge_sha256"]) == 64
    assert len(z_lint["sha256_manifest"]["archive_sha256"]) == 64

    # Re-run with same checkpoint -> 0 re-distill, 2 resumed
    out_dir2 = tmp_path / "dock_knowledge_resumed.aimod"
    res2 = forge_knowledge_pack(
        mod_id="user.docs.dock_telemetry",
        display_name="Dock Telemetry Spec",
        out_mod_dir=out_dir2,
        input_paths=[src_dir],
        topics=["センサ校正手順", "緊急停止シーケンス"],
        checkpoint_jsonl=ckpt,
    )
    assert res2["topics_resumed"] == 2
    assert res2["topics_distilled"] == 0
    assert res2["lint_report"]["passed"] is True


# =============================================================================
# 2. Studio v3 Pack 2: `roleplay_world` Turnkey E2E + Live Engine Verification
# =============================================================================


def test_studio_v3_roleplay_world_turnkey_e2e_and_runtime(tmp_path: Path) -> None:
    lore_md, chars_csv, spec_json = _sample_neutral_rp_sources(tmp_path)
    out_dir = tmp_path / "stellar_dock_rp.aimod"

    res = forge_roleplay_world_pack(
        mod_id="user.rp.stellar_dock",
        display_name="ステラ・ドック7",
        out_mod_dir=out_dir,
        lore_paths=[lore_md],
        characters_path=chars_csv,
        world_spec_path=spec_json,
        export_zip=True,
    )
    assert res["status"] == "ok"
    assert res["character_count"] == 3
    lint_r = res["lint_report"]
    assert lint_r["passed"] is True, lint_r["errors"]
    assert lint_r["gates_passed"] == 8
    g7 = next(g for g in lint_r["gates"] if g["gate_id"] == 7)
    assert g7["details"]["aggregate_recall"] >= 0.90

    # Verify root placement of persona_rules.json for mtime caching
    assert (out_dir / "persona_rules.json").is_file()
    assert (out_dir / "utterance_bridge.json").is_file()
    assert (out_dir / "dialogue_bank.json").is_file()

    # Mount in Layer-0 AimodLoader and exercise RoleplayWorldEngine live
    loader = AimodLoader()
    try:
        loader.register_mod(out_dir)
        loader.activate_profile(
            ProfileConfig(
                profile_name="rp_test",
                load_order=("user.rp.stellar_dock",),
                active_core_family="qwen3-1.7b-52k",
            )
        )
        class _StubCore:
            def __init__(self) -> None:
                self.calls = 0

            def generate_direct_chat(self, **kwargs: object) -> dict[str, object]:
                self.calls += 1
                return {
                    "text": "[happy] 今日も問題なく動いているよ。あんたも無理しないでね。",
                    "ttft_ms": 1.0,
                    "tpot_ms": 1.0,
                    "tokens_generated": 16,
                    "throughput_tok_s": 50.0,
                }

        engine = RoleplayWorldEngine()
        manifest_obj = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        dbs = list(getattr(loader.active_mount, "l2_dbs", ())) if loader.active_mount is not None else []
        stub_s = _StubCore()

        # Small Tier-S core -> hybrid_bank_first + dynamic stat slot expansion (0 LLM calls!)
        sys_prompt = (
            "You are talking to ハルカ (haruka), 整備主任.\n"
            "sorties_together: 14\n"
            "polaris_incident_occurred: false\n"
        )
        turn_s = engine.run_turn(
            core_adapter=stub_s,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "How many sorties have we flown together?"},
            ],
            active_mod_id="user.rp.stellar_dock",
            mod_dir=out_dir,
            manifest=manifest_obj,
            dbs=dbs,
            active_core_family="qwen3-1.7b-52k",
            active_model_id="qwen3-1.7b-52k",
        )
        assert turn_s.dialogue_source == "bank_direct"
        assert "14" in turn_s.reply_text
        assert "{" not in turn_s.reply_text and "}" not in turn_s.reply_text
        assert stub_s.calls == 0

        # Story-lock guard: unoccurred incident query routes to fallback without hallucination
        turn_lock = engine.run_turn(
            core_adapter=stub_s,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "ポラリス爆発事故のときどうだった？"},
            ],
            active_mod_id="user.rp.stellar_dock",
            mod_dir=out_dir,
            manifest=manifest_obj,
            dbs=dbs,
            active_core_family="qwen3-1.7b-52k",
            active_model_id="qwen3-1.7b-52k",
        )
        assert "まだ確認された報告" in turn_lock.reply_text
        assert "{" not in turn_lock.reply_text and "}" not in turn_lock.reply_text

        # Tier-M (4B) -> automatic anchor_only promotion with same untouched cartridge
        stub_m = _StubCore()
        turn_m = engine.run_turn(
            core_adapter=stub_m,
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "How are you holding up?"},
            ],
            active_mod_id="user.rp.stellar_dock",
            mod_dir=out_dir,
            manifest=manifest_obj,
            dbs=dbs,
            active_core_family="qwen3-4b",
            active_model_id="qwen3-4b-int4-ov",
        )
        assert turn_m.dialogue_source != "bank_direct"
        assert stub_m.calls >= 1
    finally:
        loader.close()

    # Optional multi-tier LoRA attachment (`cpu-fast`, `include_tier_m=True`)
    out_lora = tmp_path / "stellar_dock_rp_lora.aimod"
    res_lora = forge_roleplay_world_pack(
        mod_id="user.rp.stellar_dock_lora",
        display_name="ステラ・ドック7 LoRA",
        out_mod_dir=out_lora,
        lore_paths=[lore_md],
        characters_path=chars_csv,
        world_spec_path=spec_json,
        with_lora=True,
        lora_backend="cpu-fast",
        include_tier_m=True,
    )
    assert res_lora["lint_report"]["passed"] is True, res_lora["lint_report"]["errors"]
    g8 = next(g for g in res_lora["lint_report"]["gates"] if g["gate_id"] == 8)
    assert "qwen3-4b" in g8["details"]["adapter_families_checked"]
    assert "qwen3-1.7b-52k" in g8["details"]["adapter_families_checked"]


# =============================================================================
# 3. Studio v3 Pack 3 (`persona_skill`) & Pack 4 (`model_roster`)
# =============================================================================


def test_studio_v3_persona_skill_and_model_roster(tmp_path: Path) -> None:
    # Pack 3: persona_skill
    recipe_p = POC_ROOT / "studio_recipes" / "persona_tactical_navigator.json"
    out_skill = tmp_path / "tactical_nav.aimod"
    res_s = forge_persona_skill_pack(
        recipe_path=recipe_p,
        out_mod_dir=out_skill,
        backend="cpu-fast",
        expand_count=0,
        train_steps=16,
        export_zip=True,
    )
    assert res_s["status"] == "ok"
    assert res_s["lint_report"]["passed"] is True, res_s["lint_report"]["errors"]

    # Pack 4: model_roster from CSV
    workers_csv = tmp_path / "workers.csv"
    workers_csv.write_text(
        "agent_id,display_name,tier,protocol,endpoint,privacy_level,domains,modalities_in,modalities_out,max_context_tokens,quality_tier,cost_per_1k_tokens_usd,wake_on_demand\n"
        "local_npu,Local NPU Core,1,openai_chat_v1,http://127.0.0.1:18080/v1,LOCAL_STRICT,general|chat,text,text,4096,2,0.0,false\n"
        "gpu_coder,Local GPU Coder,2,openai_chat_v1,http://127.0.0.1:8080/v1,LOCAL_STRICT,code|math,text,text,16384,4,0.0,true\n",
        encoding="utf-8",
    )
    out_roster = tmp_path / "my_roster.aimod"
    res_r = forge_model_roster_pack(
        mod_id="user.roster.local_team",
        out_mod_dir=out_roster,
        workers_path=workers_csv,
        export_zip=True,
    )
    assert res_r["status"] == "ok"
    assert res_r["worker_count"] == 2
    assert res_r["lint_report"]["passed"] is True, res_r["lint_report"]["errors"]
    cards = load_model_roster_aimod(out_roster)
    assert [c.agent_id for c in cards] == ["local_npu", "gpu_coder"]


# =============================================================================
# 4. All 8 Linter Failure Modes (Negative Security & Quality Quarantine)
# =============================================================================


def test_lint_mod_catches_all_8_gate_violations(tmp_path: Path) -> None:
    lore_md, chars_csv, spec_json = _sample_neutral_rp_sources(tmp_path)
    base_dir = tmp_path / "good_base.aimod"
    forge_roleplay_world_pack(
        mod_id="user.rp.lint_base",
        display_name="Lint Base Pack",
        out_mod_dir=base_dir,
        lore_paths=[lore_md],
        characters_path=chars_csv,
        world_spec_path=spec_json,
        with_lora=True,
        lora_backend="cpu-fast",
    )
    assert lint_aimod(base_dir)["passed"] is True

    # Gate 1A: Forbidden executable file (.py) & SQLite WAL sidecar
    g1_dir = tmp_path / "bad_g1.aimod"
    import shutil
    shutil.copytree(base_dir, g1_dir)
    (g1_dir / "payload.py").write_text("print('evil')\n", encoding="utf-8")
    (g1_dir / "memory" / "docs.db-wal").write_bytes(b"wal")
    r_g1 = lint_aimod(g1_dir)
    assert not r_g1["passed"]
    assert not r_g1["gates"][0]["passed"]

    # Gate 1B: Pre-extract Zip-Slip & `.ps1` quarantine on `.aimod.zip`
    evil_zip = tmp_path / "evil_slip.aimod.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.json", "{}")
        zf.writestr("mod/run.ps1", "Write-Host hi")
    r_zip = lint_aimod(evil_zip)
    assert not r_zip["passed"]
    assert not r_zip["gates"][0]["passed"]
    assert any("Zip-Slip" in e for e in r_zip["errors"])

    # Gate 2: Corrupt `.egm` magic & truncated size
    g2_dir = tmp_path / "bad_g2.aimod"
    shutil.copytree(base_dir, g2_dir)
    (g2_dir / "memory" / "knowledge.egm").write_bytes(b"BAD!" + b"\x00" * 80)
    r_g2 = lint_aimod(g2_dir)
    assert not r_g2["gates"][1]["passed"]

    # Gate 3: Broken regex in persona_rules & invalid intimacy range in dialogue_bank
    g3_dir = tmp_path / "bad_g3.aimod"
    shutil.copytree(base_dir, g3_dir)
    pr = json.loads((g3_dir / "persona_rules.json").read_text(encoding="utf-8"))
    pr["name_patterns"] = ["[unclosed_regex("]
    (g3_dir / "persona_rules.json").write_text(json.dumps(pr, ensure_ascii=False), encoding="utf-8")
    dbj = json.loads((g3_dir / "dialogue_bank.json").read_text(encoding="utf-8"))
    dbj["entries"][0]["intimacy_min"] = 3
    dbj["entries"][0]["intimacy_max"] = 1
    (g3_dir / "dialogue_bank.json").write_text(json.dumps(dbj, ensure_ascii=False), encoding="utf-8")
    r_g3 = lint_aimod(g3_dir)
    assert not r_g3["gates"][2]["passed"]

    # Gate 4: Unknown `{slot}`, `{...}` in `fallback_contextual`, and `TODO`
    g4_dir = tmp_path / "bad_g4.aimod"
    shutil.copytree(base_dir, g4_dir)
    dbj4 = json.loads((g4_dir / "dialogue_bank.json").read_text(encoding="utf-8"))
    dbj4["entries"][0]["text"] = "[happy] こんにちは {nonexistent_secret_slot} TODO"
    dbj4["fallback_contextual"]["default"].append("Fallback with {second_person}")
    (g4_dir / "dialogue_bank.json").write_text(json.dumps(dbj4, ensure_ascii=False), encoding="utf-8")
    r_g4 = lint_aimod(g4_dir)
    assert not r_g4["gates"][3]["passed"]
    assert any("nonexistent_secret_slot" in e for e in r_g4["gates"][3]["errors"])
    assert any("fallback_contextual" in e for e in r_g4["gates"][3]["errors"])

    # Gate 5: Simplified-Chinese contamination (constructed via escapes to keep source 100% pure)
    g5_dir = tmp_path / "bad_g5.aimod"
    shutil.copytree(base_dir, g5_dir)
    pr5 = json.loads((g5_dir / "persona_rules.json").read_text(encoding="utf-8"))
    pr5["world_brief_ja"] = "\u8fd9\u662f\u4e00\u4e2a\u7b80\u4f53\u4e2d\u6587\u6d4b\u8bd5\u53e5\u5b50\u3002"
    (g5_dir / "persona_rules.json").write_text(json.dumps(pr5, ensure_ascii=False), encoding="utf-8")
    r_g5 = lint_aimod(g5_dir)
    assert not r_g5["gates"][4]["passed"]

    # Gate 6: Private LAN IP + Windows user path + secret token (built dynamically for public-repo hygiene)
    g6_dir = tmp_path / "bad_g6.aimod"
    shutil.copytree(base_dir, g6_dir)
    mf6 = json.loads((g6_dir / "manifest.json").read_text(encoding="utf-8"))
    fake_lan_ip = ".".join(("192", "168", "44", "12"))
    fake_user_path = "C:" + "\\Users\\" + "bob\\proj"
    fake_secret = "sk-proj-" + "1234567890abcdef1234"
    mf6["description"] = f"Host {fake_lan_ip} path {fake_user_path} key {fake_secret}"
    (g6_dir / "manifest.json").write_text(json.dumps(mf6, ensure_ascii=False), encoding="utf-8")
    r_g6 = lint_aimod(g6_dir)
    assert not r_g6["gates"][5]["passed"]
    assert len(r_g6["gates"][5]["errors"]) >= 3

    # Gate 7: SQLite WAL mode rejected
    g7_dir = tmp_path / "bad_g7.aimod"
    shutil.copytree(base_dir, g7_dir)
    conn = sqlite3.connect(str(g7_dir / "memory" / "docs.db"))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.commit()
    finally:
        conn.close()
    # Remove sidecars so Gate 1 passes while DB header still records WAL mode
    for suf in ("-wal", "-shm"):
        sp = g7_dir / "memory" / f"docs.db{suf}"
        if sp.exists():
            sp.unlink()
    r_g7 = lint_aimod(g7_dir)
    assert not r_g7["gates"][6]["passed"]

    # Gate 8: NaN tensor inside `.safetensors`
    g8_dir = tmp_path / "bad_g8.aimod"
    shutil.copytree(base_dir, g8_dir)
    cvec_p = g8_dir / "adapters" / "qwen3-1.7b-52k" / "persona_cvec.safetensors"
    bad_arr = np.zeros((2048,), dtype=np.float16)
    bad_arr[0] = np.float16(np.nan)
    np_save_safetensors({"layer_20": bad_arr}, str(cvec_p))
    r_g8 = lint_aimod(g8_dir)
    assert not r_g8["gates"][7]["passed"]
    assert "FAIL" in format_lint_report_text(r_g8)


# =============================================================================
# 5. Unified Crystallized Overlay Promotion (`99_user_crystallized`)
# =============================================================================


def test_crystallized_overlay_promoter_unifies_sources_and_scrubs_pii(tmp_path: Path) -> None:
    overlay_dir = tmp_path / "99_user_crystallized.aimod"
    mem_dir = overlay_dir / "memory"
    mem_dir.mkdir(parents=True)
    db_path = mem_dir / "verified.db"
    db = SlimHybridDB(db_path, readonly=False, mod_id="99_user_crystallized")
    enc = HashedCharNgramEncoder256()
    try:
        # Source 1: Deep Vault structured chunks
        payload = VaultExtractionPayload(
            topic_slug="orbital_cooling",
            topic_title="軌道冷却ループ仕様",
            answer_points=("冷却ループCL-7は毎分42.0リットル循環する。",),
            knowledge_chunks=(
                VaultKnowledgeChunk(
                    heading="冷却ポンプ CL-7 仕様",
                    keywords=("CL-7", "冷却"),
                    body_facts="冷却ポンプCL-7は定格流量42.0 L/min、異常停止しきい値 95.0 度で動作する。",
                ),
            ),
        )
        c_res = crystallize_vault_payload(db, payload, overlay_mod_dir=overlay_dir, refresh_egm=False)
        assert c_res.ok

        # Source 2: Verified delegation containing PII / LAN IP / user path (must be re-scrubbed!)
        fake_ip2 = ".".join(("192", "168", "77", "8"))
        fake_path2 = "C:" + "\\Users\\" + "operator\\backup_v2"
        db.record_verified_delegation(
            query_text="バックアップ経路はどこか？",
            distilled_answer=f"ノード {fake_ip2} の {fake_path2} に保存される。プロトコル BK-300 使用。",
            worker_agent_id="gpu_coder",
            domain_tag="backup_ops",
            vec_256=enc("backup_ops", "プロトコル BK-300"),
        )

        # Source 3: General chunk with Simplified-CN taint (to test CJK block vs skip)
        db.upsert_chunk(
            chunk_id="chunk_tainted_01",
            title="汚染トピック",
            content="\u8fd9\u662f\u4e00\u4e2a\u7b80\u4f53\u4e2d\u6587\u6c61\u67d3\u6761\u76ee\u3002",
            tags=["topic:tainted_cn"],
            vec_256=enc("tainted_cn", "contaminated"),
        )

        topics = list_promotable_topics(db)
        slugs = {t["topic_slug"] for t in topics}
        assert {"orbital_cooling", "backup_ops", "tainted_cn"}.issubset(slugs)

        # Tainted topic must be rejected by default
        with pytest.raises(ValueError, match="CJK purity"):
            promote_crystallized_to_aimod(
                db,
                topics="tainted_cn",
                out_mod_dir=tmp_path / "fail_tainted.aimod",
            )

        # Promote both clean topics (with PII re-scrub + ZIP + shelf install)
        out_mod = tmp_path / "promoted_ops.aimod"
        shelf_dir = tmp_path / "shelf"
        p_res = promote_crystallized_to_aimod(
            db,
            topics=["orbital_cooling", "backup_ops", "tainted_cn"],
            out_mod_dir=out_mod,
            mod_id="user.promoted.ops_bundle",
            display_name="Promoted Ops Knowledge",
            export_zip=True,
            include_zip_base64=True,
            skip_tainted_cjk=True,
            install_shelf_dir=shelf_dir,
        )
        assert p_res["status"] == "ok"
        assert p_res["skipped_cjk_entries"] == 1
        assert p_res["pii_scrubbed_entries"] >= 1
        assert p_res["lint_report"]["passed"] is True
        assert (shelf_dir / "promoted_ops.aimod" / "manifest.json").is_file()
        assert p_res["zip_package"] is not None
        assert Path(p_res["zip_package"]["path"]).is_file()
        assert lint_aimod(p_res["zip_package"]["path"])["passed"] is True
    finally:
        db.close()


# =============================================================================
# 6. CLI (`ek_cli.py lint-mod` & `studio ...`) + Hard Invariants
# =============================================================================


def test_cli_lint_mod_and_studio_v3_commands(tmp_path: Path) -> None:
    lore_md, chars_csv, spec_json = _sample_neutral_rp_sources(tmp_path)
    out_rp = tmp_path / "cli_rp.aimod"

    proc_forge = subprocess.run(
        [
            sys.executable,
            str(POC_ROOT / "ek_cli.py"),
            "studio",
            "forge-roleplay",
            "--lore",
            str(lore_md),
            "--characters",
            str(chars_csv),
            "--world-spec",
            str(spec_json),
            "--mod-id",
            "user.rp.cli_test",
            "--name",
            "CLI RP World",
            "--out",
            str(out_rp),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_forge.returncode == 0, proc_forge.stderr

    proc_lint = subprocess.run(
        [
            sys.executable,
            str(POC_ROOT / "ek_cli.py"),
            "lint-mod",
            str(out_rp),
            "--json",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_lint.returncode == 0, proc_lint.stderr
    lint_json = json.loads(proc_lint.stdout)
    assert lint_json["passed"] is True
    assert lint_json["gates_passed"] == 8

    # Inject forbidden file -> CLI exits with code 1
    (out_rp / "bad.dll").write_bytes(b"MZ")
    proc_fail = subprocess.run(
        [sys.executable, str(POC_ROOT / "ek_cli.py"), "lint-mod", str(out_rp), "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc_fail.returncode == 1
    assert json.loads(proc_fail.stdout)["passed"] is False


def test_stage34_hard_invariants_zero_torch_layer0_and_cockpit() -> None:
    # 1. Layer-0 `poc/ek_core/` untouched vs v0.2.0
    diff = subprocess.check_output(
        ["git", "diff", "v0.2.0", "--", "poc/ek_core/"],
        cwd=str(REPO_ROOT),
    )
    assert len(diff) == 0, f"Layer-0 poc/ek_core/ modified ({len(diff)} bytes)!"

    # 2. Zero `torch` import in new runtime modules
    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; sys.path.insert(0, r'" + str(POC_ROOT) + "'); "
                "import poc_a_router.aimod_linter, poc_a_router.crystallized_promoter; "
                "assert 'torch' not in sys.modules, 'torch leaked into runtime!'"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, chk.stderr

    # 3. `ui_cockpit.html` size < 122,880 B, zero external http(s)://, Stage-34 buttons wired
    cockpit_p = POC_ROOT / "poc_a_router" / "ui_cockpit.html"
    raw = cockpit_p.read_bytes()
    txt = raw.decode("utf-8")
    assert len(raw) < 122_880, f"ui_cockpit.html exceeded budget ({len(raw)} B)"
    assert "http://" not in txt and "https://" not in txt
    assert "/v1/crystallized/promote" in txt
    assert "/v1/mods/lint" in txt


def test_stage34_security_hardening_m1_through_m6(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression suite covering Carbon-High audit findings M1..M6 & S1..S5."""
    import shutil
    import urllib.error
    import urllib.request
    from poc_a_router import aimod_linter as al
    from poc_a_router.crystallized_promoter import validate_safe_aimod_out_dir
    from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
    from scripts.studio_v3_forge import _validate_teacher_url

    lore_md, chars_csv, spec_json = _sample_neutral_rp_sources(tmp_path)
    good_dir = tmp_path / "hardened_base.aimod"
    forge_roleplay_world_pack(
        mod_id="user.rp.hardened",
        display_name="Hardened Base",
        out_mod_dir=good_dir,
        lore_paths=[lore_md],
        characters_path=chars_csv,
        world_spec_path=spec_json,
        with_lora=True,
        lora_backend="cpu-fast",
    )

    # [M4] Canonical DialogueBank archetype keys, no voice_profiles clobber, custom stat & multibeat
    pr = json.loads((good_dir / "persona_rules.json").read_text(encoding="utf-8"))
    assert "voice_profiles" not in pr  # preserves built-in 5-personality voice profiles
    dbj = json.loads((good_dir / "dialogue_bank.json").read_text(encoding="utf-8"))
    all_archs = {a for e in dbj["entries"] for a in e.get("archetypes", [])}
    assert {"female_default_casual", "male_nervous_polite", "neutral_trainee_polite"}.issubset(all_archs)
    assert "stat_dock_shifts_together" in dbj["topic_triggers"]
    assert any(e.get("multibeat") is True for e in dbj["entries"])

    # [M3] Gate 8 exercised real LoRA A@B pairs & real populated `.egm` slot 0-ULP check
    good_lint = lint_aimod(good_dir)
    assert good_lint["passed"] is True, good_lint["errors"]
    g8_det = good_lint["gates"][7]["details"]
    assert g8_det["egm_zero_ulp_checked"] is True
    assert g8_det["lora_pairs_verified"] >= 1

    # Explicitly verify populated `.egm` slot dequantization + alpha=0.0 0-ULP path
    from ek_core.egm_mmap import AnchorRecord, build_egm_file

    pop_egm_dir = tmp_path / "pop_egm_check.aimod"
    shutil.copytree(good_dir, pop_egm_dir)
    build_egm_file(
        pop_egm_dir / "memory" / "knowledge.egm",
        [AnchorRecord(anchor="CODE-AMBER", vector_256=[0.25] * 256, salience=1.0)],
    )
    pop_lint = lint_aimod(pop_egm_dir)
    assert pop_lint["passed"] is True, pop_lint["errors"]
    assert pop_lint["gates"][7]["details"]["egm_populated_slot_zero_ulp_checked"] is True

    # [M3] Unpaired LoRA B missing / empty adapter dir must fail Gate 8
    bad_lora_dir = tmp_path / "bad_lora_pair.aimod"
    shutil.copytree(good_dir, bad_lora_dir)
    side_p = bad_lora_dir / "adapters" / "qwen3-1.7b-52k" / "sidecar_lora.safetensors"
    np_save_safetensors({"layer_24.A": np.zeros((2048, 16), dtype=np.float16)}, str(side_p))
    r_pair = lint_aimod(bad_lora_dir)
    assert not r_pair["gates"][7]["passed"]
    assert any("unpaired" in e for e in r_pair["gates"][7]["errors"])

    # [M1] NTFS ADS (`:`), Windows reserved device name (`CON.json`), and streaming ZIP bomb cap
    ads_zip = tmp_path / "ads_and_con.aimod.zip"
    with zipfile.ZipFile(ads_zip, "w") as zf:
        zf.writestr("mod/manifest.json:hidden.json", "{}")
        zf.writestr("mod/CON.json", "{}")
    r_ads = lint_aimod(ads_zip)
    assert not r_ads["passed"]
    assert any("colon" in e or "reserved device" in e for e in r_ads["errors"])

    bomb_zip = tmp_path / "stream_cap.aimod.zip"
    with zipfile.ZipFile(bomb_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("mod/manifest.json", json.dumps({"mod_id": "x.y", "pad": "A" * 4096}))
    monkeypatch.setattr(al, "MAX_ZIP_UNCOMPRESSED_BYTES", 512)
    r_bomb = lint_aimod(bomb_zip)
    assert not r_bomb["passed"]
    assert not r_bomb["gates"][0]["passed"]
    monkeypatch.undo()

    # [M2] Safe output directory guard blocks arbitrary dirs & preserves existing files
    for bad_out in (
        tmp_path / "not_an_aimod_dir",
        tmp_path / "99_user_crystallized.aimod",
        REPO_ROOT,
    ):
        with pytest.raises(ValueError):
            validate_safe_aimod_out_dir(bad_out)
    non_empty_no_manifest = tmp_path / "user_files.aimod"
    non_empty_no_manifest.mkdir()
    keep_file = non_empty_no_manifest / "precious.txt"
    keep_file.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest.json"):
        forge_knowledge_pack(
            mod_id="user.test.safe",
            display_name="Safe",
            out_mod_dir=non_empty_no_manifest,
            inline_markdown="# Test\nBody",
        )
    assert keep_file.read_text(encoding="utf-8") == "keep"

    # [M5] Corrupt SQLite DB does not crash lint_aimod; Gate 4/5/6 catch new blind spots
    corrupt_dir = tmp_path / "corrupt_db.aimod"
    shutil.copytree(good_dir, corrupt_dir)
    (corrupt_dir / "memory" / "docs.db").write_bytes(b"NOT A VALID SQLITE DATABASE!!!")
    r_corrupt = lint_aimod(corrupt_dir)
    assert not r_corrupt["passed"]
    assert not r_corrupt["gates"][6]["passed"]

    blind_dir = tmp_path / "blind_spots.aimod"
    shutil.copytree(good_dir, blind_dir)
    pr_b = json.loads((blind_dir / "persona_rules.json").read_text(encoding="utf-8"))
    pr_b["world_brief_ja"] = "説明文 TODO `\u8fd9\u662f\u7b80\u4f53`"
    (blind_dir / "persona_rules.json").write_text(json.dumps(pr_b, ensure_ascii=False), encoding="utf-8")
    dbj_b = json.loads((blind_dir / "dialogue_bank.json").read_text(encoding="utf-8"))
    dbj_b["entries"][0]["text"] = "[happy] テスト {} と {bad-slot}"
    (blind_dir / "dialogue_bank.json").write_text(json.dumps(dbj_b, ensure_ascii=False), encoding="utf-8")
    conn = sqlite3.connect(str(blind_dir / "memory" / "docs.db"))
    try:
        fake_uri = "C:" + "\\Users\\" + "alice\\secret.md"
        conn.execute("UPDATE chunks SET source_uri = ?", (fake_uri,))
        conn.commit()
    finally:
        conn.close()
    r_blind = lint_aimod(blind_dir)
    assert not r_blind["gates"][3]["passed"]  # Gate 4: {}, {bad-slot}, persona_rules TODO
    assert not r_blind["gates"][4]["passed"]  # Gate 5: backtick-hidden Simplified-CN
    assert not r_blind["gates"][5]["passed"]  # Gate 6: chunks.source_uri user path

    # [S1] Teacher URL scheme & IMDS block
    with pytest.raises(ValueError):
        _validate_teacher_url("file:///etc/passwd")
    imds_host = ".".join(("169", "254", "169", "254"))
    with pytest.raises(ValueError):
        _validate_teacher_url(f"http://{imds_host}/latest/meta-data/")

    # [M6] Cross-Origin loopback CSRF protection (Origin header check)
    class _MiniCore:
        def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 16) -> str:
            return "OK"

        def close(self) -> None:
            return None

    rt = ResidentKernelRuntime(core_adapter=_MiniCore(), check_worker_health=False)
    srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0)
    srv.start_background()
    try:
        base = f"http://127.0.0.1:{srv.bound_port}"
        req_evil = urllib.request.Request(
            f"{base}/v1/crystallized/topics",
            headers={"Origin": "https://evil.example"},
            method="GET",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_evil, timeout=5)
        assert exc_info.value.code == 403

        req_local = urllib.request.Request(
            f"{base}/v1/crystallized/topics",
            headers={"Origin": base},
            method="GET",
        )
        with urllib.request.urlopen(req_local, timeout=5) as resp_ok:
            assert resp_ok.status == 200
    finally:
        srv.stop()
        rt.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
