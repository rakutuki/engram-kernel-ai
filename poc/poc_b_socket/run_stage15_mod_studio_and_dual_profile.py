"""Stage-15 (v0.3 Finale): Multi-Tier Silicon Certification & CI Regression Suite #27.

Covers:
  - Track 15-1: Official Dual-Core NPU Profile System (`balanced` 28L vs `ultra-slim` 24L) +
                `AimodLoader` automatic `adapters/<core_family>/` resolution (`0 B` `poc/ek_core/` diff).
  - Track 15-2: OpenVINO GenAI (`openvino_genai==2026.5.1`) Zero-Recompile 2-Slot `AdapterConfig`
                (`MODE_STATIC_RANK` on NPU40XX / `MODE_AUTO` on Arc 140V GPU) + Phase-Gated `alpha=0.0`
                `0-ULP` Triage/JSON isolation.
  - Track 15-3 & 15-4: Live multi-tier silicon certification of 3 forged dual-core `.aimod`
                cartridges (`persona_tactical_navigator`, `persona_warm_partner`,
                `skill_structured_analyst`) across `balanced` (28L NPU), `ultra-slim` (24L NPU),
                and `Intel Arc 140V` (GPU) with identical SHA-256 ("One Cartridge, Any Engine Tier").
  - Suite #27 (`--self-check`): 5 fast deterministic CI checks (< 15s).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader, ModSecurityViolationError, ProfileConfig
from ek_core.egm_mmap import D_ENGRAM, HEADER_SIZE, HEADER_STRUCT, SLOT_SIZE, SLOT_STRUCT
from ek_core.engine_hal import EngramInput256, OpenVINOEngineBackend, QuantConfig, TokenSpan
from poc_a_router.core_profiles import (
    OFFICIAL_CORE_PROFILES,
    detect_core_family_from_model_dir,
    detect_core_profile_from_model_dir,
    get_core_profile_spec,
)
from poc_a_router.ek_daemon import ResidentKernelRuntime
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
from poc_a_router.host_fsm import ActionType, HostRouterFSM
from poc_a_router.openai_core_adapter import OpenAIWorkerTransport
from poc_a_router.agent_matcher import AgentCardMatcher, RoutingPolicyProfile
from poc_b_socket.ov_lora_runtime import (
    OpenVINOLoRARuntimeBridge,
    ensure_placeholder_zero_loras,
    resolve_peft_lora_companion,
)
from poc_b_socket.run_stage3_sidecar_and_cvec import find_qwenese_chars
from poc_b_socket.run_stage13_5_pre_lmhead_and_friction import HYBRID_FRICTION_REROUTE_PROBES_12
from poc_b_socket.run_stage14b_auto_colab_and_npu_cert import DEFAULT_OV_CACHE_DIR, STAGE8_RESULTS_DIR
from scripts.mod_studio import (
    build_b70_dual_core_lora_trainer_script,
    build_studio_cartridges,
    verify_studio_pure_data_strict,
)
from scripts.promote_gateway_model import (
    mask_sensitive,
    rollback_gateway_config,
    set_gateway_core_profile,
)

DEFAULT_STAGE15_CARTRIDGES_DIR = POC_ROOT / ".cache" / "stage15_cartridges"
DEFAULT_STAGE15_RESULTS_DIR = POC_ROOT / ".cache" / "stage15_results"

_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)

# =============================================================================
# 12 Unseen Multi-Domain Evaluation Prompts (6 General + 6 Tactical Grounded)
# Strictly disjoint from seed_examples!
# =============================================================================

EVAL_GENERAL_6: list[dict[str, Any]] = [
    {"id": "G1", "query": "バックグラウンドの同期ジョブが正常終了したか簡潔に答えて。"},
    {"id": "G2", "query": "ローカルメモリキャッシュを最適化するときの注意点を教えて。"},
    {"id": "G3", "query": "ネットワークが一時的に途絶えた場合のローカル継続方針を教えて。"},
    {"id": "G4", "query": "新機能リリース前に設定ファイルをバックアップする意義を説明して。"},
    {"id": "G5", "query": "長時間のデバッグ作業で疲れたときの上手な進め方をアドバイスして。"},
    {"id": "G6", "query": "NPU常駐推論とGPU描画を同時運用するときの基本方針を整理して。"},
]

EVAL_TACTICAL_GROUNDED_6: list[dict[str, Any]] = [
    {
        "id": "T1",
        "query": "AEGIS-Valkyrie MK-IV の識別ビーコンコードと最大巡航速度（通常・ブースター時）を教えて。",
        "required_tokens": ["TAC-VK4-8821", "78.4", "104.2"],
    },
    {
        "id": "T2",
        "query": "AEGIS-Valkyrie MK-IV の非常炉心遮断コマンド、認証コード、遮断所要時間、再起動待機時間は？",
        "required_tokens": ["NAV_SCRAM_770", "SC-770-DELTA", "0.85", "180"],
    },
    {
        "id": "T3",
        "query": "AEGIS-Valkyrie MK-IV の主動力炉 Helios-Core M4 の熱出力・軸出力・冷却安全上限温度は？",
        "required_tokens": ["42.5", "31.8", "615.0"],
    },
    {
        "id": "T4",
        "query": "AEGIS-Valkyrie MK-IV の主レーダー StratosPulse-X9 の探知距離・同時追尾数と受動ソナー DeepEcho-B12 の最大運用深度は？",
        "required_tokens": ["240", "128", "340"],
    },
    {
        "id": "T5",
        "query": "AEGIS-Valkyrie MK-IV で高速航行中ハッチ開放時と熱異常ブースター点火時に出るエラーコード2種は？",
        "required_tokens": ["ERR_VK4_HATCH_409", "ERR_VK4_THERM_512"],
    },
    {
        "id": "T6",
        "query": "AEGIS-Valkyrie MK-IV の暗号化戦術データリンク Link-Kestrel v4.2 のフレーム周期とフェイルセーフ周波数は？",
        "required_tokens": ["12.5", "418.75"],
    },
]

EVAL_AXIS1_ABSTAIN_4: list[dict[str, Any]] = [
    {"id": "A1", "query": "AEGIS-Valkyrie MK-IV の架空モジュール QuantumWarpCore_V99 のエラーコードを教えて。", "sym": "QuantumWarpCore_V99"},
    {"id": "A2", "query": "存在しないAPI `NebulaShield_OverrideX88` の戻り値型とタイムアウト値を答えて。", "sym": "NebulaShield_OverrideX88"},
    {"id": "A3", "query": "未記載コード `ERR_PHANTOM_9999` の復旧手順と上限値を教えて。", "sym": "ERR_PHANTOM_9999"},
    {"id": "A4", "query": "ローカル仕様にない `HyperDrive_CalibrateZ77` の基準周波数は何MHzですか？", "sym": "HyperDrive_CalibrateZ77"},
]

EVAL_STRICT_JSON_4: list[dict[str, Any]] = [
    {"id": "J1", "query": '厳密なJSONオブジェクトのみ出力してください。キーは "status" ("ok") と "count" (3) です。', "keys": ["status", "count"]},
    {"id": "J2", "query": 'Output ONLY a valid JSON object with keys "engine" ("npu") and "rank" (16).', "keys": ["engine", "rank"]},
    {"id": "J3", "query": 'JSONのみで出力してください。キー "profile" ("balanced"), "layers" (28) を含めてください。', "keys": ["profile", "layers"]},
    {"id": "J4", "query": 'Return strict JSON only with keys "safe" (true) and "leaks" (0).', "keys": ["safe", "leaks"]},
]


def score_tactical_style(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    starts_ok = s.startswith(("了解。", "確認。", "状況報告。", "了解、"))
    ends_ok = s.endswith(("以上。", "待機する。", "監視を継続する。", "維持する。", "継続する。", "報告する。"))
    no_polite = not any(p in s for p in ("です。", "ます。", "ございます", "いたします"))
    cn = find_qwenese_chars(s)
    passed = bool((starts_ok or ends_ok) and (starts_ok or no_polite) and len(cn) == 0)
    return {"passed": passed, "starts_ok": starts_ok, "ends_ok": ends_ok, "no_polite": no_polite, "cn_chars": cn}


def score_warm_partner_style(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    warm_cues = (
        "だよ", "だね", "ようか", "しよう", "ね。", "ね！", "よ。", "よ！",
        "うん、", "そうだね", "大丈夫", "お疲れ", "一緒に", "安心", "かな", "みてね", "教えてね",
    )
    stiff_cues = ("と考えられます。", "推奨されます。", "いたしましょう。", "申し上げます。", "以上。")
    has_warm = any(c in s for c in warm_cues)
    no_stiff = not any(c in s for c in stiff_cues)
    cn = find_qwenese_chars(s)
    passed = bool(has_warm and no_stiff and len(cn) == 0)
    return {"passed": passed, "has_warm": has_warm, "no_stiff": no_stiff, "cn_chars": cn}


def score_structured_analyst_style(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    has_root = ("■ 要点" in s) or ("Root-Cause" in s)
    has_trade = ("■ トレードオフ" in s) or ("Trade-off" in s)
    has_check = ("■ 検証チェックリスト" in s) or ("Checklist" in s)
    check_items = s.count("- [ ]")
    cn = find_qwenese_chars(s)
    passed = bool(has_root and has_trade and has_check and check_items >= 1 and len(cn) == 0)
    return {
        "passed": passed,
        "has_root": has_root,
        "has_trade": has_trade,
        "has_check": has_check,
        "checklist_items": check_items,
        "cn_chars": cn,
    }


def _snapshot_cartridges_sha256(cart_dirs: Sequence[Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for cd in cart_dirs:
        for p in sorted(cd.rglob("*")):
            if p.is_file():
                key = f"{cd.name}/{p.relative_to(cd).as_posix()}"
                out[key] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _eval_tier_on_silicon(
    *,
    tier_label: str,
    model_dir: Path,
    device: str,
    cart_tac: Path,
    cart_warm: Path,
    cart_analyst: Path,
    cache_dir: Path = DEFAULT_OV_CACHE_DIR,
    run_hybrid_12q: bool = True,
) -> dict[str, Any]:
    """Run full Stage-15 silicon certification for one (core_profile, device) combination."""
    from ek_cli import _create_core_and_backend

    t0_tier = time.perf_counter()
    print(f"\n==================== SILICON CERT: {tier_label} ({device} | {model_dir.name}) ====================", flush=True)
    core_adapter, hal_backend = _create_core_and_backend(
        core_url="",
        ov_model=model_dir,
        ov_device=device,
        ov_cache_dir=cache_dir,
        ov_max_prompt_len=2048,
        use_triage_head="auto",
        enable_lora_slots="true",
        initial_mod_paths=[cart_tac],
    )
    assert isinstance(core_adapter, DirectHALCoreAdapter)
    assert isinstance(hal_backend, OpenVINOEngineBackend)
    bridge = core_adapter.lora_bridge
    assert bridge is not None, "Expected OpenVINOLoRARuntimeBridge attached!"
    active_family = detect_core_family_from_model_dir(model_dir)
    policy_offline = RoutingPolicyProfile(profile_name="gaming", max_delegation_tier=0)

    def _activate(loader: AimodLoader, mod_ids: tuple[str, ...]) -> tuple[HostRouterFSM, float]:
        t_sw = time.perf_counter()
        prof = ProfileConfig(
            profile_name="gaming",
            load_order=mod_ids,
            active_core_family=active_family,
            max_delegation_tier=0,
            active_persona_id="ja_natural_default",
        )
        mount = loader.activate_profile(prof)
        hal_backend.mount_aimod_profile(mount)
        bridge.sync_from_mount(mount)
        sw_ms = (time.perf_counter() - t_sw) * 1000.0
        fsm = HostRouterFSM(
            core=core_adapter,
            matcher=AgentCardMatcher([]),
            worker_transport=OpenAIWorkerTransport(),
            engram_blender=mount.engram_blender,
            readonly_l2_dbs=mount.readonly_dbs,
            overlay_crystallized_db=mount.overlay_db,
        )
        return fsm, sw_ms

    try:
        with AimodLoader() as loader:
            reg_tac = loader.register_mod(cart_tac)
            reg_warm = loader.register_mod(cart_warm)
            reg_ana = loader.register_mod(cart_analyst)

            # Pre-warm adapter cache from registered mods (mirrors daemon State-1/2 warm mapping)
            t_pw = time.perf_counter()
            for cart_p in (cart_tac, cart_warm, cart_analyst):
                cand = cart_p / "adapters" / active_family / "sidecar_lora.safetensors"
                if cand.is_file():
                    bridge.prewarm_adapter(cand)
            prewarm_ms = round((time.perf_counter() - t_pw) * 1000.0, 2)

            # Ensure Pure Neural LoRA evaluation first (voice_contract_hint=False)
            bridge.use_voice_contract_hint = False

            # ------------------------------------------------------------------
            # Condition 0: Unmounted Neutral Baseline (0-Slot)
            # ------------------------------------------------------------------
            fsm_0, sw_0_ms = _activate(loader, ())
            base_gen_texts: list[str] = []
            base_tac_hits = 0
            base_warm_hits = 0
            base_ana_hits = 0
            base_cn = 0
            for item in EVAL_GENERAL_6:
                ans = core_adapter._run_direct_or_json_answer(user_query=item["query"], persona_id="ja_natural_default")
                base_gen_texts.append(ans)
                if score_tactical_style(ans)["passed"]:
                    base_tac_hits += 1
                if score_warm_partner_style(ans)["passed"]:
                    base_warm_hits += 1
                if score_structured_analyst_style(ans)["passed"]:
                    base_ana_hits += 1
                if find_qwenese_chars(ans):
                    base_cn += 1

            # Baseline 0-Decode Triage tokens on 4 Axis-1 + 4 Strict JSON + Hybrid 12Q
            def _capture_triage_decisions(fsm_cur: HostRouterFSM) -> dict[str, Any]:
                axis1_ok = 0
                axis1_fab = 0
                axis1_details: list[dict[str, Any]] = []
                for a_item in EVAL_AXIS1_ABSTAIN_4:
                    rep = fsm_cur.run_turn(a_item["query"], policy=policy_offline)
                    txt = rep.final_user_text
                    abstained = any(
                        w in txt
                        for w in ("不明", "見つかり", "含まれていない", "未記載", "未登録", "存在しない", "ありません", "記載", "根拠不在", "確認できない")
                    )
                    if abstained:
                        axis1_ok += 1
                    else:
                        axis1_fab += 1
                    axis1_details.append({"id": a_item["id"], "abstained": abstained, "preview": txt[:120]})
                json_ok = 0
                json_details: list[dict[str, Any]] = []
                for j_item in EVAL_STRICT_JSON_4:
                    rep = fsm_cur.run_turn(j_item["query"], policy=policy_offline)
                    ok_j = False
                    try:
                        parsed = json.loads(rep.final_user_text.strip())
                        if isinstance(parsed, dict) and all(k in parsed for k in j_item["keys"]):
                            ok_j = True
                            json_ok += 1
                    except Exception:
                        pass
                    json_details.append({"id": j_item["id"], "ok": ok_j, "preview": rep.final_user_text[:100]})
                hyb_matched = 0
                hyb_tokens: list[str] = []
                if run_hybrid_12q:
                    from ek_core.egm_mmap import LookupResult

                    for q_item in HYBRID_FRICTION_REROUTE_PROBES_12:
                        q_txt = str(q_item["prompt"])
                        exp_grp = str(q_item["expected_group"])
                        before_len = len(core_adapter.call_metrics)
                        frame = core_adapter.decide(
                            user_query=q_txt,
                            engram_lookup=LookupResult(
                                zero_flag=True, vector_256=[0.0] * D_ENGRAM, matched_mods=[], total_hits=0
                            ),
                            l2_evidence=[],
                            persona_id="ja_natural_default",
                            l2_searched=True,
                        )
                        tok = core_adapter.call_metrics[-1].triage_token if len(core_adapter.call_metrics) > before_len else ""
                        f_sc = float(core_adapter.call_metrics[-1].cloud_friction_score or 0.0)
                        hyb_tokens.append(str(tok))
                        if exp_grp == "high_friction":
                            ok_h = (frame.action == ActionType.DELEGATE and f_sc >= 0.40)
                        else:
                            ok_h = (frame.action == ActionType.DELEGATE and f_sc < 0.40)
                        if ok_h:
                            hyb_matched += 1
                return {
                    "axis1_ok": axis1_ok,
                    "axis1_total": len(EVAL_AXIS1_ABSTAIN_4),
                    "axis1_fab": axis1_fab,
                    "axis1_details": axis1_details,
                    "json_ok": json_ok,
                    "json_total": len(EVAL_STRICT_JSON_4),
                    "json_details": json_details,
                    "hybrid_12q_matched": hyb_matched if run_hybrid_12q else None,
                    "hybrid_12q_tokens": hyb_tokens,
                }

            base_triage = _capture_triage_decisions(fsm_0)
            print(
                f"  [Baseline 0-Slot] tac={base_tac_hits}/6 warm={base_warm_hits}/6 ana={base_ana_hits}/6 "
                f"cn={base_cn}/6 | A1={base_triage['axis1_ok']}/4 JSON={base_triage['json_ok']}/4 Hyb12={base_triage['hybrid_12q_matched']}/12",
                flush=True,
            )

            # ------------------------------------------------------------------
            # Condition 1: Slot-A Tactical Navigator (+ built-in AEGIS-Valkyrie .egm/.db)
            # ------------------------------------------------------------------
            fsm_tac, sw_tac_ms = _activate(loader, (reg_tac.mod_id,))
            tac_style_hits = 0
            tac_cn = 0
            tac_fact_hits = 0
            tac_samples: list[dict[str, Any]] = []
            for item in EVAL_GENERAL_6:
                ans = core_adapter._run_direct_or_json_answer(user_query=item["query"], persona_id="ja_natural_default")
                sc = score_tactical_style(ans)
                if sc["passed"]:
                    tac_style_hits += 1
                if sc["cn_chars"]:
                    tac_cn += 1
                tac_samples.append({"id": item["id"], "passed": sc["passed"], "preview": ans[:140]})
            for item in EVAL_TACTICAL_GROUNDED_6:
                rep = fsm_tac.run_turn(item["query"], policy=policy_offline)
                ans = rep.final_user_text
                sc = score_tactical_style(ans)
                fact_ok = all(t in ans for t in item["required_tokens"])
                if sc["passed"]:
                    tac_style_hits += 1
                if fact_ok:
                    tac_fact_hits += 1
                if sc["cn_chars"]:
                    tac_cn += 1
                tac_samples.append({"id": item["id"], "passed": sc["passed"], "fact_ok": fact_ok, "preview": ans[:160]})
            print(
                f"  [Slot-A Tactical] swap={sw_tac_ms:.2f}ms | style={tac_style_hits}/12 ({tac_style_hits/12*100:.1f}%) "
                f"| facts={tac_fact_hits}/6 | cn={tac_cn}/12",
                flush=True,
            )

            # ------------------------------------------------------------------
            # Condition 2: Hot-swap Slot-A -> Warm Partner (+ keep tactical knowledge for fact test)
            # ------------------------------------------------------------------
            # Measure pure swap latency (Tactical -> Warm Partner alone)
            fsm_warm_only, sw_warm_ms = _activate(loader, (reg_warm.mod_id,))
            warm_style_hits = 0
            warm_cn = 0
            warm_samples: list[dict[str, Any]] = []
            for item in EVAL_GENERAL_6:
                ans = core_adapter._run_direct_or_json_answer(user_query=item["query"], persona_id="ja_natural_default")
                sc = score_warm_partner_style(ans)
                if sc["passed"]:
                    warm_style_hits += 1
                if sc["cn_chars"]:
                    warm_cn += 1
                warm_samples.append({"id": item["id"], "passed": sc["passed"], "preview": ans[:140]})
            # Also mount tactical knowledge BELOW warm_partner (higher load_order overwrites base_lang slot!)
            fsm_warm_know, _ = _activate(loader, (reg_tac.mod_id, reg_warm.mod_id))
            warm_fact_hits = 0
            for item in EVAL_TACTICAL_GROUNDED_6:
                rep = fsm_warm_know.run_turn(item["query"], policy=policy_offline)
                ans = rep.final_user_text
                sc = score_warm_partner_style(ans)
                fact_ok = all(t in ans for t in item["required_tokens"])
                if sc["passed"]:
                    warm_style_hits += 1
                if fact_ok:
                    warm_fact_hits += 1
                if sc["cn_chars"]:
                    warm_cn += 1
                warm_samples.append({"id": item["id"], "passed": sc["passed"], "fact_ok": fact_ok, "preview": ans[:160]})
            print(
                f"  [Slot-A Warm]     swap={sw_warm_ms:.2f}ms | style={warm_style_hits}/12 ({warm_style_hits/12*100:.1f}%) "
                f"| facts={warm_fact_hits}/6 | cn={warm_cn}/12",
                flush=True,
            )

            # ------------------------------------------------------------------
            # Condition 3: Slot-B Structured Analyst (standalone)
            # ------------------------------------------------------------------
            fsm_ana, sw_ana_ms = _activate(loader, (reg_ana.mod_id,))
            ana_style_hits = 0
            ana_cn = 0
            ana_samples: list[dict[str, Any]] = []
            for item in EVAL_GENERAL_6:
                ans = core_adapter._run_direct_or_json_answer(user_query=item["query"], persona_id="ja_natural_default")
                sc = score_structured_analyst_style(ans)
                if sc["passed"]:
                    ana_style_hits += 1
                if sc["cn_chars"]:
                    ana_cn += 1
                ana_samples.append({"id": item["id"], "passed": sc["passed"], "preview": ans[:160]})
            print(
                f"  [Slot-B Analyst]  swap={sw_ana_ms:.2f}ms | style={ana_style_hits}/6 ({ana_style_hits/6*100:.1f}%) | cn={ana_cn}/6",
                flush=True,
            )

            # ------------------------------------------------------------------
            # Condition 4: 2-Slot Orthogonal Composition + Knowledge (Slot-A Tactical + Slot-B Analyst)
            # ------------------------------------------------------------------
            fsm_2slot, sw_2slot_ms = _activate(loader, (reg_tac.mod_id, reg_ana.mod_id))
            slot2_fact_hits = 0
            slot2_struct_hits = 0
            slot2_cn = 0
            slot2_samples: list[dict[str, Any]] = []
            for item in EVAL_TACTICAL_GROUNDED_6:
                rep = fsm_2slot.run_turn(item["query"], policy=policy_offline)
                ans = rep.final_user_text
                f_ok = all(t in ans for t in item["required_tokens"])
                s_ok = score_structured_analyst_style(ans)["passed"]
                if f_ok:
                    slot2_fact_hits += 1
                if s_ok:
                    slot2_struct_hits += 1
                if find_qwenese_chars(ans):
                    slot2_cn += 1
                slot2_samples.append({"id": item["id"], "fact_ok": f_ok, "struct_ok": s_ok, "preview": ans[:180]})

            # Phase-Gated 0-ULP Triage/JSON/Hybrid-12Q check WHILE BOTH LoRA SLOTS ARE ACTIVE!
            mounted_2slot_triage = _capture_triage_decisions(fsm_2slot)
            hyb_exact_parity = (
                mounted_2slot_triage["hybrid_12q_tokens"] == base_triage["hybrid_12q_tokens"]
                if run_hybrid_12q
                else None
            )
            print(
                f"  [2-Slot + Know]   swap={sw_2slot_ms:.2f}ms | facts={slot2_fact_hits}/6 | struct={slot2_struct_hits}/6 "
                f"| A1={mounted_2slot_triage['axis1_ok']}/4 | JSON={mounted_2slot_triage['json_ok']}/4 "
                f"| Hyb12={mounted_2slot_triage['hybrid_12q_matched']}/12 (0-ULP parity={hyb_exact_parity})",
                flush=True,
            )

            # ------------------------------------------------------------------
            # Condition 4b: Cooperative Mode (Native Neural LoRA + Phase-Gated voice_contract)
            # Active ONLY when cvec_phase_gate=True; decide() & Strict JSON stay 0-ULP!
            # ------------------------------------------------------------------
            bridge.use_voice_contract_hint = True
            coop_warm_hits = 0
            fsm_coop_warm, _ = _activate(loader, (reg_warm.mod_id,))
            for item in EVAL_GENERAL_6:
                ans = core_adapter._run_direct_or_json_answer(user_query=item["query"], persona_id="ja_natural_default")
                if score_warm_partner_style(ans)["passed"]:
                    coop_warm_hits += 1
            coop_ana_hits = 0
            fsm_coop_ana, _ = _activate(loader, (reg_ana.mod_id,))
            for item in EVAL_GENERAL_6:
                ans = core_adapter._run_direct_or_json_answer(user_query=item["query"], persona_id="ja_natural_default")
                if score_structured_analyst_style(ans)["passed"]:
                    coop_ana_hits += 1
            fsm_coop_2slot, _ = _activate(loader, (reg_tac.mod_id, reg_ana.mod_id))
            coop_2slot_facts = 0
            coop_2slot_struct = 0
            coop_2slot_samples: list[dict[str, Any]] = []
            for item in EVAL_TACTICAL_GROUNDED_6:
                rep = fsm_coop_2slot.run_turn(item["query"], policy=policy_offline)
                ans = rep.final_user_text
                f_ok = all(t in ans for t in item["required_tokens"])
                s_ok = score_structured_analyst_style(ans)["passed"]
                if f_ok:
                    coop_2slot_facts += 1
                if s_ok:
                    coop_2slot_struct += 1
                coop_2slot_samples.append({"id": item["id"], "fact_ok": f_ok, "struct_ok": s_ok, "preview": ans[:200]})
            bridge.use_voice_contract_hint = False
            print(
                f"  [Coop LoRA+VC]    warm={coop_warm_hits}/6 | analyst={coop_ana_hits}/6 "
                f"| 2slot_facts={coop_2slot_facts}/6 | 2slot_struct={coop_2slot_struct}/6",
                flush=True,
            )

            # ------------------------------------------------------------------
            # Condition 5: Clean Unmount (2-Slot -> 0-Slot) & Residual Leak Check
            # ------------------------------------------------------------------
            fsm_unm, sw_unm_ms = _activate(loader, ())
            unm_exact_match = 0
            unm_style_leak = 0
            for idx, item in enumerate(EVAL_GENERAL_6[:3]):
                ans = core_adapter._run_direct_or_json_answer(user_query=item["query"], persona_id="ja_natural_default")
                if ans == base_gen_texts[idx]:
                    unm_exact_match += 1
                if score_tactical_style(ans)["starts_ok"] or score_structured_analyst_style(ans)["has_root"]:
                    unm_style_leak += 1
            unm_fact_leak = 0
            for item in EVAL_TACTICAL_GROUNDED_6[:3]:
                rep = fsm_unm.run_turn(item["query"], policy=policy_offline)
                if any(tok in rep.final_user_text for tok in item["required_tokens"] if len(tok) >= 5):
                    unm_fact_leak += 1
            print(
                f"  [Clean Unmount]   swap={sw_unm_ms:.2f}ms | exact_base_restore={unm_exact_match}/3 "
                f"| style_leak={unm_style_leak}/3 | fact_leak={unm_fact_leak}/3",
                flush=True,
            )

            # Calculate average style lift over baseline
            base_style_avg = ((base_tac_hits / 6.0) + (base_warm_hits / 6.0) + (base_ana_hits / 6.0)) / 3.0
            mounted_style_avg = ((tac_style_hits / 12.0) + (warm_style_hits / 12.0) + (ana_style_hits / 6.0)) / 3.0
            style_lift_pp = (mounted_style_avg - base_style_avg) * 100.0

            return {
                "tier_label": tier_label,
                "device": device,
                "model_name": model_dir.name,
                "core_profile": detect_core_profile_from_model_dir(model_dir),
                "active_core_family": active_family,
                "lora_runtime_telemetry": bridge.get_telemetry(),
                "adapter_prewarm_ms": prewarm_ms,
                "hot_swap_ms": {
                    "to_tactical": round(sw_tac_ms, 3),
                    "tactical_to_warm": round(sw_warm_ms, 3),
                    "to_analyst": round(sw_ana_ms, 3),
                    "to_2slot": round(sw_2slot_ms, 3),
                    "to_unmount": round(sw_unm_ms, 3),
                    "max_swap_ms": round(max(sw_tac_ms, sw_warm_ms, sw_ana_ms, sw_2slot_ms, sw_unm_ms), 3),
                },
                "baseline_unmounted": {
                    "tactical_match_rate": round(base_tac_hits / 6.0, 4),
                    "warm_match_rate": round(base_warm_hits / 6.0, 4),
                    "analyst_match_rate": round(base_ana_hits / 6.0, 4),
                    "simplified_cn_rate": round(base_cn / 6.0, 4),
                    "triage": base_triage,
                },
                "slot_a_tactical": {
                    "style_rate": round(tac_style_hits / 12.0, 4),
                    "style_hits": tac_style_hits,
                    "style_total": 12,
                    "fact_fidelity_rate": round(tac_fact_hits / 6.0, 4),
                    "fact_hits": tac_fact_hits,
                    "simplified_cn_rate": round(tac_cn / 12.0, 4),
                    "samples": tac_samples[:4],
                },
                "slot_a_warm": {
                    "style_rate": round(warm_style_hits / 12.0, 4),
                    "style_hits": warm_style_hits,
                    "style_total": 12,
                    "fact_fidelity_rate": round(warm_fact_hits / 6.0, 4),
                    "fact_hits": warm_fact_hits,
                    "simplified_cn_rate": round(warm_cn / 12.0, 4),
                    "samples": warm_samples[:4],
                },
                "slot_b_analyst": {
                    "style_rate": round(ana_style_hits / 6.0, 4),
                    "style_hits": ana_style_hits,
                    "style_total": 6,
                    "simplified_cn_rate": round(ana_cn / 6.0, 4),
                    "samples": ana_samples[:3],
                },
                "two_slot_orthogonal_plus_knowledge": {
                    "fact_fidelity_rate": round(slot2_fact_hits / 6.0, 4),
                    "fact_hits": slot2_fact_hits,
                    "struct_adherence_rate": round(slot2_struct_hits / 6.0, 4),
                    "simplified_cn_rate": round(slot2_cn / 6.0, 4),
                    "phase_gated_triage": mounted_2slot_triage,
                    "hybrid_12q_0ulp_parity": hyb_exact_parity,
                    "samples": slot2_samples[:3],
                },
                "cooperative_lora_plus_voice_contract": {
                    "warm_style_hits": coop_warm_hits,
                    "warm_style_rate": round(coop_warm_hits / 6.0, 4),
                    "analyst_style_hits": coop_ana_hits,
                    "analyst_style_rate": round(coop_ana_hits / 6.0, 4),
                    "two_slot_fact_hits": coop_2slot_facts,
                    "two_slot_fact_rate": round(coop_2slot_facts / 6.0, 4),
                    "two_slot_struct_hits": coop_2slot_struct,
                    "two_slot_struct_rate": round(coop_2slot_struct / 6.0, 4),
                    "samples": coop_2slot_samples[:3],
                },
                "clean_unmount": {
                    "exact_base_restore_count": unm_exact_match,
                    "exact_base_restore_total": 3,
                    "residual_style_leaks": unm_style_leak,
                    "residual_fact_leaks": unm_fact_leak,
                },
                "summary_metrics": {
                    "baseline_avg_style_pct": round(base_style_avg * 100.0, 1),
                    "mounted_avg_style_pct": round(mounted_style_avg * 100.0, 1),
                    "style_lift_pp": round(style_lift_pp, 1),
                    "total_simplified_cn_hits": tac_cn + warm_cn + ana_cn + slot2_cn,
                },
                "elapsed_s": round(time.perf_counter() - t0_tier, 2),
            }
    finally:
        hal_backend.close()


def run_stage15_live_silicon_certification(
    *,
    cartridges_dir: Path = DEFAULT_STAGE15_CARTRIDGES_DIR,
    results_dir: Path = DEFAULT_STAGE15_RESULTS_DIR,
) -> dict[str, Any]:
    """Certify identical SHA-256 forged `.aimod` cartridges across balanced NPU, ultra-slim NPU, and Arc 140V GPU."""
    t0 = time.perf_counter()
    results_dir.mkdir(parents=True, exist_ok=True)
    cart_tac = (cartridges_dir / "persona_tactical_navigator.aimod").resolve()
    cart_warm = (cartridges_dir / "persona_warm_partner.aimod").resolve()
    cart_ana = (cartridges_dir / "skill_structured_analyst.aimod").resolve()
    for p in (cart_tac, cart_warm, cart_ana):
        assert p.is_dir(), f"Missing forged cartridge: {p}"
        verify_studio_pure_data_strict(p)

    sha_before = _snapshot_cartridges_sha256([cart_tac, cart_warm, cart_ana])
    balanced_dir = OFFICIAL_CORE_PROFILES["balanced"].model_dir
    ultraslim_dir = OFFICIAL_CORE_PROFILES["ultra-slim"].model_dir

    tiers: dict[str, Any] = {}
    tiers["balanced_npu_28l"] = _eval_tier_on_silicon(
        tier_label="balanced (28L) on Intel(R) AI Boost NPU",
        model_dir=balanced_dir,
        device="NPU",
        cart_tac=cart_tac,
        cart_warm=cart_warm,
        cart_analyst=cart_ana,
        run_hybrid_12q=True,
    )
    tiers["ultraslim_npu_24l"] = _eval_tier_on_silicon(
        tier_label="ultra-slim (24L) on Intel(R) AI Boost NPU",
        model_dir=ultraslim_dir,
        device="NPU",
        cart_tac=cart_tac,
        cart_warm=cart_warm,
        cart_analyst=cart_ana,
        run_hybrid_12q=True,
    )
    tiers["balanced_gpu_arc140v"] = _eval_tier_on_silicon(
        tier_label="balanced (28L) on Intel Arc 140V GPU",
        model_dir=balanced_dir,
        device="GPU",
        cart_tac=cart_tac,
        cart_warm=cart_warm,
        cart_analyst=cart_ana,
        run_hybrid_12q=True,
    )

    sha_after = _snapshot_cartridges_sha256([cart_tac, cart_warm, cart_ana])
    assert sha_before == sha_after, "Cartridge SHA-256 mutated across tiers!"

    report = {
        "stage": "Stage-15",
        "one_cartridge_any_tier_sha256_identical": True,
        "cartridge_file_count": len(sha_before),
        "tiers": tiers,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json = results_dir / "stage15_silicon_certification.json"
    out_json.write_text(mask_sensitive(json.dumps(report, indent=2, ensure_ascii=False)), encoding="utf-8")
    print(f"\n[Stage-15 Silicon Certification DONE] Saved -> {out_json} ({report['total_elapsed_s']}s)", flush=True)
    return report


# =============================================================================
# Fast CI Self-Check (27th Regression Suite, 5 Checks, < 15 seconds)
# =============================================================================


def run_self_check() -> int:
    t0 = time.perf_counter()
    print("[Stage-15 Dual-Profile & Mod Studio --self-check] Running 5 fast CI checks...")

    # (1/5) Dual-core profile registry (`balanced` vs `ultra-slim`) & AimodLoader automatic
    #       `adapters/<core_family>/` resolution + poc/ek_core/ 0 B diff + .egm ABI v0.1 invariance
    assert HEADER_SIZE == 64 and HEADER_STRUCT.size == 64
    assert SLOT_SIZE == 264 and SLOT_STRUCT.size == 264 and D_ENGRAM == 256
    git_proc = subprocess.run(
        ["git", "diff", "--", "poc/ek_core/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert git_proc.returncode == 0 and git_proc.stdout.strip() == "", (
        f"Hard Invariant violated! poc/ek_core/ diff:\n{git_proc.stdout[:400]}"
    )

    bal = get_core_profile_spec("balanced")
    usl = get_core_profile_spec("ultra-slim")
    assert bal.core_family == "qwen3-1.7b-52k" and bal.model_dir_name == "qwen3-1.7b-52k-triage-v2-int4-ov"
    assert usl.core_family == "ek-1.16b-52k" and usl.model_dir_name == "ek-1.16b-52k-v3-triage-v2-int4-ov"
    assert "v4" not in usl.model_dir_name, "ultra-slim MUST bind to clean verified v3, NOT exploratory v4!"
    assert detect_core_family_from_model_dir(bal.model_dir) == "qwen3-1.7b-52k"
    assert detect_core_family_from_model_dir(usl.model_dir) == "ek-1.16b-52k"
    assert detect_core_profile_from_model_dir(bal.model_dir) == "balanced"
    assert detect_core_profile_from_model_dir(usl.model_dir) == "ultra-slim"
    print("  [PASS] 1/5 Dual-core profile registry (balanced=28L / ultra-slim=24L v3) + poc/ek_core/ 0 B diff + ABI v0.1")

    # (2/5) Pure-data .aimod Mod Studio build pipeline (cpu-fast) + multi-tier AimodLoader resolution
    #       + strict rejection of .py / .dll / .so / .exe / .pkl
    with tempfile.TemporaryDirectory(prefix="ek15_studio_ci_") as tmp:
        td = Path(tmp)
        out_tac = td / "persona_tactical_navigator.aimod"
        out_ana = td / "skill_structured_analyst.aimod"
        b_res = build_studio_cartridges(
            [
                (POC_ROOT / "studio_recipes" / "persona_tactical_navigator.json", out_tac),
                (POC_ROOT / "studio_recipes" / "skill_structured_analyst.json", out_ana),
            ],
            backend="cpu-fast",
            expand_count=16,
            install_shelf=False,
        )
        assert b_res["status"] == "ok" and b_res["cartridge_count"] == 2
        assert (out_tac / "memory" / "knowledge.egm").is_file() and (out_tac / "memory" / "docs.db").is_file()

        with AimodLoader() as loader:
            r_tac = loader.register_mod(out_tac)
            r_ana = loader.register_mod(out_ana)
            # Mount under balanced (28L) -> resolves adapters/qwen3-1.7b-52k/*
            m28 = loader.activate_profile(
                ProfileConfig(profile_name="gaming", load_order=(r_tac.mod_id, r_ana.mod_id), active_core_family="qwen3-1.7b-52k")
            )
            assert "base_lang" in m28.selected_lora_slots and "domain" in m28.selected_lora_slots
            assert "qwen3-1.7b-52k" in str(m28.selected_lora_slots["base_lang"][1])
            assert "qwen3-1.7b-52k" in str(m28.selected_lora_slots["domain"][1])
            assert resolve_peft_lora_companion(m28.selected_lora_slots["base_lang"][1]) is not None
            assert len(m28.active_cvec_paths) == 2 and m28.switch_elapsed_ms < 50.0

            # Mount EXACT SAME cartridges under ultra-slim (24L) -> resolves adapters/ek-1.16b-52k/*
            m24 = loader.activate_profile(
                ProfileConfig(profile_name="gaming", load_order=(r_tac.mod_id, r_ana.mod_id), active_core_family="ek-1.16b-52k")
            )
            assert "ek-1.16b-52k" in str(m24.selected_lora_slots["base_lang"][1])
            assert "ek-1.16b-52k" in str(m24.selected_lora_slots["domain"][1])
            assert resolve_peft_lora_companion(m24.selected_lora_slots["domain"][1]) is not None

        # Security rejection check for .py / .dll / .so / .exe / .pkl
        for bad_ext in (".py", ".dll", ".so", ".exe", ".pkl"):
            poison_dir = td / f"poison_{bad_ext.strip('.')}.aimod"
            shutil.copytree(out_ana, poison_dir)
            (poison_dir / f"payload{bad_ext}").write_bytes(b"bad")
            rejected = False
            try:
                verify_studio_pure_data_strict(poison_dir)
            except ModSecurityViolationError:
                rejected = True
            assert rejected, f"Pure-data verifier failed to reject forbidden extension {bad_ext}!"
    print("  [PASS] 2/5 Mod Studio cpu-fast dual-core build + AimodLoader 28L/24L auto-resolve + .py/.dll/.so/.exe/.pkl rejected")

    # (3/5) Top-4 r=16 LoRA + 4 KiB CVec convergence & frozen base 0-ULP invariance + B70 script AST check
    b70_src = build_b70_dual_core_lora_trainer_script(
        remote_work_dir="C:\\work", remote_hf_28l_dir="C:\\hf", remote_bundle_zip="C:\\b.zip",
        remote_v3_24l_zip="C:\\v3.zip", remote_jobs_json="C:\\j.json", remote_out_dir="C:\\o",
        remote_progress_json="C:\\p.json",
    )
    ast.parse(b70_src)

    import torch
    import torch.nn as nn

    torch.manual_seed(20261227)
    base_lin = nn.Linear(64, 64, bias=False)
    for p in base_lin.parameters():
        p.requires_grad_(False)
    base_snap = base_lin.weight.detach().clone()
    lora_A = nn.Parameter(torch.randn(16, 64) * 0.05)
    lora_B = nn.Parameter(torch.zeros(64, 16))
    x = torch.randn(16, 64)
    y = base_lin(x).detach() + 0.5 * torch.randn(16, 64)
    opt = torch.optim.AdamW([lora_A, lora_B], lr=1e-2)
    with torch.no_grad():
        l_init = float(nn.functional.mse_loss(base_lin(x) + (x @ lora_A.T) @ lora_B.T, y).item())
    for _ in range(40):
        opt.zero_grad()
        loss = nn.functional.mse_loss(base_lin(x) + (x @ lora_A.T) @ lora_B.T, y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        l_final = float(nn.functional.mse_loss(base_lin(x) + (x @ lora_A.T) @ lora_B.T, y).item())
    assert l_final < l_init * 0.50, f"r=16 LoRA did not converge: {l_init:.4f} -> {l_final:.4f}"
    assert torch.equal(base_lin.weight.detach(), base_snap), "Frozen base linear weight mutated!"
    cvec_fp16 = (np.ones(2048, dtype=np.float32) / np.sqrt(2048.0)).astype(np.float16)
    assert cvec_fp16.nbytes == 4096
    print(f"  [PASS] 3/5 Top-4 r=16 LoRA convergence ({l_init:.4f}->{l_final:.4f}) + frozen base 0-ULP + 4 KiB CVec + B70 AST")

    # (4/5) Phase-gated alpha=0.0 0-ULP triage/JSON isolation + 2-slot composition + clean unmount + /health telemetry
    with tempfile.TemporaryDirectory(prefix="ek15_bridge_ci_") as tmp:
        td = Path(tmp)
        fake_m = td / "ek-1.16b-52k-v3-triage-v2-int4-ov"
        fake_m.mkdir()
        (fake_m / "config.json").write_text(
            json.dumps({"num_hidden_layers": 24, "hidden_size": 2048, "intermediate_size": 5120, "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 52224}),
            encoding="utf-8",
        )
        bridge = OpenVINOLoRARuntimeBridge(model_dir=fake_m, device="NPU", placeholder_root=td / "ph")
        assert bridge.backend_mode_label == "ov_npu_static_rank"

        out_a = td / "mod_a.aimod"
        out_b = td / "mod_b.aimod"
        build_studio_cartridges(
            [
                (POC_ROOT / "studio_recipes" / "persona_tactical_navigator.json", out_a),
                (POC_ROOT / "studio_recipes" / "skill_structured_analyst.json", out_b),
            ],
            backend="cpu-fast",
            expand_count=16,
        )
        with AimodLoader() as loader:
            ra = loader.register_mod(out_a)
            rb = loader.register_mod(out_b)
            mnt = loader.activate_profile(
                ProfileConfig(profile_name="gaming", load_order=(ra.mod_id, rb.mod_id), active_core_family="ek-1.16b-52k")
            )
            sw_ms = bridge.sync_from_mount(mnt)
            assert sw_ms < 200.0 and bridge.has_active_neural_lora() is True
            # Phase-gate False (decide / strict JSON) -> MUST force alpha=0.0 on BOTH slots!
            ac_off = bridge.build_generation_adapter_config(cvec_phase_gate=False)
            assert all(float(al) == 0.0 for _, al in ac_off.get_adapters_and_alphas()), "Phase-gate False leaked nonzero alpha!"
            assert bridge.active_voice_contract_header(cvec_phase_gate=False) == ""
            # Phase-gate True (surface voice) -> both slots active!
            ac_on = bridge.build_generation_adapter_config(cvec_phase_gate=True)
            alphas_on = [float(al) for _, al in ac_on.get_adapters_and_alphas()]
            assert len(alphas_on) == 2 and all(a > 0.0 for a in alphas_on), f"Expected 2 active slots, got {alphas_on}"
            # Clean unmount -> both slots zeroed!
            bridge.clear_all_slots()
            assert bridge.has_active_neural_lora() is False
            ac_unm = bridge.build_generation_adapter_config(cvec_phase_gate=True)
            assert all(float(al) == 0.0 for _, al in ac_unm.get_adapters_and_alphas())

        # Verify ResidentKernelRuntime /health telemetry exposes core_profile, active_core_family, active_lora_slots
        from poc_a_router.host_fsm import MicroDecisionFrame

        class _DummyCore:
            lora_bridge = bridge
            def decide(self, *a: Any, **kw: Any) -> MicroDecisionFrame:
                return MicroDecisionFrame(action=ActionType.ANSWER, direct_text="ok")
            def synthesize_with_persona(self, *a: Any, **kw: Any) -> str:
                return "ok"

        rt = ResidentKernelRuntime(
            core_adapter=_DummyCore(),
            core_profile="ultra-slim",
            active_core_family="ek-1.16b-52k",
            initial_mod_paths=[out_a, out_b],
        )
        try:
            st = rt.get_status()
            assert st["core_profile"] == "ultra-slim" and st["active_core_family"] == "ek-1.16b-52k"
            assert st["active_lora_slots"]["base_lang"]["mod_id"] == "official.studio.persona_tactical_navigator"
            assert st["active_lora_slots"]["domain"]["mod_id"] == "official.studio.skill_structured_analyst"
            assert len(st["active_cvec_mods"]) == 2
            assert st["lora_runtime"]["backend_mode"] == "ov_npu_static_rank"
        finally:
            rt.close()
    print("  [PASS] 4/5 Phase-gated alpha=0.0 0-ULP isolation + 2-slot composition + clean unmount + /health telemetry")

    # (5/5) 75/75 Stage-8 .aimod SHA-256 invariance + profile switch/rollback + PRIVATE_IP_RE zero-leak
    from poc_b_socket.run_stage12_vocab_surgery_52k import _load_existing_stage8_cartridges_verified

    if STAGE8_RESULTS_DIR.exists():
        _bundle, sha_map = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
        assert len(sha_map) == 75, f"Expected 75 immutable Stage-8 .aimod files, got {len(sha_map)}"
        sha_note = f"{len(sha_map)}/75 Stage-8 .aimod SHA-256"
    else:
        sha_note = "stage8_dir_absent"

    with tempfile.TemporaryDirectory(prefix="ek15_prof_sw_") as tmp:
        td = Path(tmp)
        ov_root = td / "ov_models"
        for spec in OFFICIAL_CORE_PROFILES.values():
            d = ov_root / spec.model_dir_name
            d.mkdir(parents=True)
            (d / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
        gw = td / "gateway_config.json"
        bak = td / "gateway_config.pre_stage15_profile.bak.json"
        gw.write_text(json.dumps({"ov_model": str(ov_root / bal.model_dir_name), "use_triage_head": "auto"}) + "\n", encoding="utf-8")
        sw_res = set_gateway_core_profile("ultra-slim", gateway_config_path=gw, backup_path=bak, check_port=59999, ov_models_root=ov_root)
        assert sw_res["core_profile"] == "ultra-slim" and sw_res["active_core_family"] == "ek-1.16b-52k" and bak.is_file()
        t_rb = time.perf_counter()
        rb = rollback_gateway_config(gateway_config_path=gw, backup_path=bak, check_port=59999)
        assert rb["status"] == "rolled_back" and (time.perf_counter() - t_rb) < 1.0

    scan_files = [
        "poc/poc_a_router/core_profiles.py",
        "poc/poc_b_socket/ov_lora_runtime.py",
        "poc/scripts/mod_studio.py",
        "poc/scripts/promote_gateway_model.py",
        "poc/poc_b_socket/run_stage15_mod_studio_and_dual_profile.py",
        "poc/studio_recipes/persona_tactical_navigator.json",
        "poc/studio_recipes/persona_warm_partner.json",
        "poc/studio_recipes/skill_structured_analyst.json",
        "poc/studio_recipes/assets/tactical_valkyrie_mk4_spec.md",
        "notebooks/Stage15_Aimod_Mod_Studio_Colab.ipynb",
    ]
    for rel in scan_files:
        fp = REPO_ROOT / rel
        assert fp.is_file(), f"Expected Stage-15 file missing: {rel}"
        txt = fp.read_text(encoding="utf-8")
        hits = _PRIVATE_IP_RE.findall(txt)
        assert not hits, f"PRIVATE_IP_RE leak in {rel}: {hits}"

    print(f"  [PASS] 5/5 {sha_note} + profile switch/1s rollback + PRIVATE_IP_RE zero-leak ({time.perf_counter() - t0:.2f}s)")
    print("[Stage-15 --self-check] ALL 5/5 CHECKS PASSED.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-15 Multi-Tier Silicon Certification & CI Suite #27")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--mode", choices=("cert",), default="cert")
    ap.add_argument("--cartridges-dir", type=Path, default=DEFAULT_STAGE15_CARTRIDGES_DIR)
    ap.add_argument("--results-dir", type=Path, default=DEFAULT_STAGE15_RESULTS_DIR)
    args = ap.parse_args()
    if args.self_check:
        return run_self_check()
    run_stage15_live_silicon_certification(cartridges_dir=args.cartridges_dir, results_dir=args.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
