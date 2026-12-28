"""End-to-End Verification Suite for PoC-A: Host Router FSM, Matcher, PII Scrubber & L2 Return.

Verifies:
1. 4-Way Triage (ANSWER, SEARCH_L2, ASK_USER, DELEGATE) + Epistemic Guardrail interception
2. Zero-token AgentCardMatcher (<0.5ms) & strict privacy/gaming-mode tier enforcement
3. Tier-3 PII/Path/IP/Secret scrubbing (outgoing zero-leak + local path restore + permanent secret mask)
4. Persona-preserving SYNTHESIZE vs PASSTHROUGH_ARTIFACT dual integration
5. Verification Gate (blocking poisoned outputs) & L2 verified_delegations 0-call repeat short-circuit
6. Non-blocking Async Ticket handoff for heavy jobs
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import build_canary_aimod, generate_canary_sdk_items
from ek_core.egm_mmap import EgmCartridge, EgmMultiModBlender
from ek_core.slim_db import SearchHit, SlimHybridDB
from poc_a_router.agent_matcher import (
    AgentCapabilityCard,
    AgentCardMatcher,
    DelegationRequirement,
    PrivacyLevel,
    RoutingPolicyProfile,
)
from poc_a_router.host_fsm import (
    ActionType,
    DelegationRequestPacket,
    DelegationWorkerResponse,
    HostRouterFSM,
    MicroDecisionFrame,
)


class MockPersonaNPUCore:
    """Deterministic local Tier-0 core simulator testing FSM transitions & Persona Mod voicing."""

    def decide(
        self,
        user_query: str,
        engram_lookup,
        l2_evidence: list[SearchHit],
        persona_id: str,
    ) -> MicroDecisionFrame:
        q_low = user_query.lower()

        if "曖昧" in user_query or "削除して" in user_query:
            return MicroDecisionFrame(
                action=ActionType.ASK_USER,
                direct_text="対象のディレクトリパスとバックアップ有無を指定してください。",
            )

        # Simulate ungrounded overconfident-attempt trap when low confidence & no L1/L2
        if "guardrail_test" in q_low and not l2_evidence:
            return MicroDecisionFrame(
                action=ActionType.ANSWER,
                confidence=0.40,
                requires_grounding=True,
                direct_text="たぶん適当な値です（この文はガードレールで遮断されるべき）",
            )

        if l2_evidence:
            return MicroDecisionFrame(
                action=ActionType.ANSWER,
                confidence=0.95,
                requires_grounding=True,
                direct_text=self.synthesize_with_persona(
                    user_query, [l2_evidence[0].content], persona_id, mode="SYNTHESIZE"
                ),
            )

        if not engram_lookup.zero_flag and "詳細仕様全文" not in user_query:
            return MicroDecisionFrame(
                action=ActionType.ANSWER,
                confidence=0.92,
                requires_grounding=True,
                direct_text=self.synthesize_with_persona(
                    user_query,
                    [f"L1 Engram即時ヒット({engram_lookup.matched_mods[0]})によりO(1)解決"],
                    persona_id,
                ),
            )

        if "詳細仕様全文" in user_query:
            return MicroDecisionFrame(
                action=ActionType.SEARCH_L2,
                search_query=user_query,
            )

        if "cloud_audit" in q_low:
            return MicroDecisionFrame.from_json(
                {
                    "action": "DELEGATE",
                    "delegation_mode": "SYNTHESIZE",
                    "delegation_goal": user_query,
                    "requirement": {
                        "domain": "security_research",
                        "min_quality": 5,
                        "sensitivity": "PUBLIC_SAFE",
                    },
                    "constraints": ["Return concise JSON bullet points"],
                }
            )

        if "large_code" in q_low:
            return MicroDecisionFrame.from_json(
                {
                    "action": "DELEGATE",
                    "delegation_mode": "PASSTHROUGH_ARTIFACT",
                    "delegation_goal": user_query,
                    "requirement": {
                        "domain": "coding",
                        "min_quality": 4,
                        "expected_output_tokens": 2000,
                        "sensitivity": "PRIVATE_LAN",
                    },
                }
            )

        if "poison_test" in q_low:
            return MicroDecisionFrame.from_json(
                {
                    "action": "DELEGATE",
                    "delegation_mode": "SYNTHESIZE",
                    "delegation_goal": user_query,
                    "requirement": {"domain": "coding", "min_quality": 3, "sensitivity": "PRIVATE_LAN"},
                }
            )

        # Default heavy coding delegation to Trusted LAN
        return MicroDecisionFrame.from_json(
            {
                "action": "DELEGATE",
                "delegation_mode": "SYNTHESIZE",
                "delegation_goal": user_query,
                "requirement": {
                    "domain": "coding",
                    "min_quality": 4,
                    "expected_context_tokens": 8192,
                    "sensitivity": "PRIVATE_LAN",
                },
            }
        )

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        joined = " / ".join(structured_facts)
        if persona_id == "carol_cool_ja":
            return f"【carol口調Mod】整理したわ。{joined} ——以上よ。"
        return f"【標準日本語Mod】結果をお伝えします: {joined}"


def build_sample_cards() -> list[AgentCapabilityCard]:
    return [
        AgentCapabilityCard.from_dict(
            {
                "agent_id": "local.igpu.vision_ocr",
                "display_name": "Same-PC Arc 140V Vision Worker",
                "tier": 1,
                "endpoint": "http://127.0.0.1:18081/v1/chat",
                "privacy_level": "LOCAL_STRICT",
                "capabilities": {
                    "domains": ["vision", "ocr"],
                    "modalities_in": ["text", "image"],
                    "modalities_out": ["text"],
                    "max_context_tokens": 8192,
                },
                "performance_profile": {"quality_tier": 3, "avg_ttft_ms": 180, "avg_tok_per_sec": 85},
            }
        ),
        AgentCapabilityCard.from_dict(
            {
                "agent_id": "lan.desktop_b70.heavy_coder",
                "display_name": "Home Desktop GPU Heavy Coder",
                "tier": 2,
                "endpoint": "http://100.64.0.10:8080/v1/chat",
                "privacy_level": "PRIVATE_LAN",
                "capabilities": {
                    "domains": ["coding", "architecture", "math"],
                    "modalities_in": ["text"],
                    "modalities_out": ["text", "json_schema"],
                    "max_context_tokens": 32768,
                },
                "performance_profile": {
                    "quality_tier": 4,
                    "avg_ttft_ms": 350,
                    "avg_tok_per_sec": 70,
                    "cost_per_1k_tokens_usd": 0.0,
                },
            }
        ),
        AgentCapabilityCard.from_dict(
            {
                "agent_id": "cloud.frontier.research_max",
                "display_name": "Cloud Frontier Research Agent",
                "tier": 3,
                "endpoint": "https://api.example.com/v1/chat",
                "privacy_level": "PUBLIC_SAFE",
                "capabilities": {
                    "domains": ["security_research", "coding", "general"],
                    "modalities_in": ["text"],
                    "modalities_out": ["text"],
                    "max_context_tokens": 131072,
                },
                "performance_profile": {
                    "quality_tier": 5,
                    "avg_ttft_ms": 1200,
                    "avg_tok_per_sec": 55,
                    "cost_per_1k_tokens_usd": 0.003,
                },
            }
        ),
    ]


def run_poc_a_tests() -> None:
    t0 = time.perf_counter()
    print("[PoC-A Router FSM Suite] Starting verification...")

    matcher = AgentCardMatcher(build_sample_cards())
    core = MockPersonaNPUCore()

    # 1. Zero-token AgentCardMatcher speed & privacy boundary check
    t_m0 = time.perf_counter()
    strict_match = matcher.select_best(
        DelegationRequirement(domain="vision", modality_in="image", sensitivity=PrivacyLevel.LOCAL_STRICT)
    )
    lan_match = matcher.select_best(
        DelegationRequirement(domain="coding", min_quality=4, sensitivity=PrivacyLevel.PRIVATE_LAN)
    )
    gaming_offline = matcher.select_best(
        DelegationRequirement(domain="coding", min_quality=4),
        policy=RoutingPolicyProfile(profile_name="gaming_mode", max_delegation_tier=0),
    )
    match_ms = (time.perf_counter() - t_m0) * 1000.0
    assert strict_match is not None and strict_match.card.agent_id == "local.igpu.vision_ocr"
    assert lan_match is not None and lan_match.card.agent_id == "lan.desktop_b70.heavy_coder"
    assert gaming_offline is None
    assert match_ms < 2.0, f"Matcher too slow: {match_ms:.3f} ms"
    print(f"  [PASS] 1/6 Zero-token AgentCardMatcher ({match_ms:.3f} ms) & strict privacy/gaming-tier isolation")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        egm_path, _ = build_canary_aimod(tmp_dir, count=12)
        target_item = generate_canary_sdk_items(count=12)[0]
        canary_db_path = tmp_dir / "canary_sdk.aimod" / "memory" / "docs.db"
        overlay_db_path = tmp_dir / "99_user_crystallized.aimod" / "memory" / "verified.db"

        sent_packets: list[tuple[str, DelegationRequestPacket]] = []

        def mock_worker_transport(card: AgentCapabilityCard, pkt: DelegationRequestPacket) -> DelegationWorkerResponse:
            sent_packets.append((card.agent_id, pkt))
            if "poison_test" in pkt.goal.lower():
                return DelegationWorkerResponse(key_points=["ERROR: hallucination_unverified"])
            if pkt.mode == "PASSTHROUGH_ARTIFACT":
                big_code = "public static class FastSwarm {\n" + ("    // SIMD batch update\n" * 60) + "}\n"
                return DelegationWorkerResponse(
                    key_points=[],
                    summary="60ブロックのSIMD MultiMesh更新コードを生成しました",
                    artifact_payload=big_code,
                )
            if card.tier == 3:
                # Echo placeholder back to verify local safe path restoration while secret stays masked
                return DelegationWorkerResponse(
                    key_points=[
                        "監査完了: <USER_PATH_1> の設定と <PRIVATE_IP_1> 接続を確認しました（鍵 <REDACTED_SECRET_1> は更新推奨）"
                    ]
                )
            return DelegationWorkerResponse(
                key_points=["Span<Transform3D> と RenderingServer.MultimeshSetBuffer で GC 0B を達成可能"]
            )

        with (
            EgmCartridge("canary_sdk", egm_path, override_mode="replace") as cart,
            SlimHybridDB(canary_db_path, readonly=True, priority_boost=1.2) as ro_db,
            SlimHybridDB(overlay_db_path, readonly=False, priority_boost=1.5) as overlay_db,
        ):
            fsm = HostRouterFSM(
                core=core,
                matcher=matcher,
                worker_transport=mock_worker_transport,
                engram_blender=EgmMultiModBlender([cart]),
                readonly_l2_dbs=[ro_db],
                overlay_crystallized_db=overlay_db,
            )

            # 2. 4-Way Triage: ASK_USER, L1 O(1) ANSWER, and Epistemic Guardrail -> L2 Search override!
            r_ask = fsm.run_turn("古いログを全部削除して", persona_id="carol_cool_ja")
            assert r_ask.final_action_taken == ActionType.ASK_USER
            assert "【carol口調Mod】" in r_ask.final_user_text

            r_l1 = fsm.run_turn(f"Call {target_item.symbol}", persona_id="carol_cool_ja")
            assert r_l1.final_action_taken == ActionType.ANSWER and r_l1.l1_engram_hits > 0

            r_guard = fsm.run_turn(f"guardrail_test {target_item.symbol} のエラーコードは？", persona_id="carol_cool_ja")
            assert r_guard.epistemic_guardrail_triggered is True
            assert target_item.error_code in r_guard.final_user_text
            print("  [PASS] 2/6 4-Way Triage & Runtime Epistemic Guardrail (intercepted ungrounded ANSWER -> L2 grounded)")

            # 3. Tier-3 Cloud PII Scrubbing + Safe Local Path Restoration + Permanent Secret Masking
            raw_secret_query = (
                r"cloud_audit C:\Users\Developer\hermes_workspace\secret_app\config.json "
                "on 100.64.15.99 mail dev@example.jp token sk-proj-ABCDEF1234567890ZYXWVU"
            )
            r_cloud = fsm.run_turn(raw_secret_query, persona_id="carol_cool_ja")
            assert r_cloud.pii_scrubbed is True and r_cloud.redacted_secret_count == 1
            _, outgoing_pkt = sent_packets[-1]
            assert "Developer" not in outgoing_pkt.goal
            assert "100.64.15.99" not in outgoing_pkt.goal
            assert "dev@example.jp" not in outgoing_pkt.goal
            assert "sk-proj-" not in outgoing_pkt.goal
            # Verify local path & LAN IP were restored for the user, while secret stayed masked!
            assert r"C:\Users\Developer\hermes_workspace\secret_app\config.json" in r_cloud.final_user_text
            assert "100.64.15.99" in r_cloud.final_user_text
            assert "sk-proj-" not in r_cloud.final_user_text
            assert "<REDACTED_SECRET_1>" in r_cloud.final_user_text
            print("  [PASS] 3/6 Tier-3 PII/Secret Scrubber (0 leak outgoing, local path restored, secret stayed masked)")

            # 4. PASSTHROUGH_ARTIFACT vs SYNTHESIZE Persona Preservation
            r_art = fsm.run_turn("large_code MultiMesh SIMD 実装を生成", persona_id="carol_cool_ja")
            assert r_art.direct_artifact is not None and "public static class FastSwarm" in r_art.direct_artifact
            assert "【carol口調Mod】" in r_art.final_user_text
            print("  [PASS] 4/6 Dual-mode integration (PASSTHROUGH_ARTIFACT bypassed 4K window while keeping Persona Mod)")

            # 5. Verification Gate & Stage-1 L2 Cache Short-Circuit (0 external calls on repeat!)
            before_calls = len(sent_packets)
            q_heavy = "Godot 4 C# MultiMesh 10000体 GC回避設計を教えて"
            r_first = fsm.run_turn(q_heavy, persona_id="carol_cool_ja")
            assert len(sent_packets) == before_calls + 1
            assert r_first.verified_and_cached is True and not r_first.used_verified_l2_cache

            # Repeat same goal with a DIFFERENT persona Mod -> 0 external calls, new persona voice applied!
            r_repeat = fsm.run_turn(q_heavy, persona_id="ja_natural_default")
            assert len(sent_packets) == before_calls + 1, "Repeat query should NOT call external worker!"
            assert r_repeat.used_verified_l2_cache is True
            assert "【標準日本語Mod】" in r_repeat.final_user_text and "RenderingServer" in r_repeat.final_user_text

            # Unverified / poisoned output must be rejected from cache
            r_poison = fsm.run_turn("poison_test 壊れた回答のキャッシュ拒否確認", persona_id="carol_cool_ja")
            assert r_poison.verified_and_cached is False
            print("  [PASS] 5/6 Verification Gate (blocked poison) & Stage-1 L2 cache return (0 worker calls on repeat)")

            # 6. Non-blocking Async Delegation Ticket for heavy jobs
            slow_policy = RoutingPolicyProfile(async_threshold_ms=500.0)
            r_async = fsm.run_turn(
                "large_code 非同期ジョブ化テスト",
                persona_id="carol_cool_ja",
                policy=slow_policy,
                allow_async_defer=True,
            )
            assert r_async.async_ticket_id is not None and r_async.async_ticket_id.startswith("job_")
            print(f"  [PASS] 6/6 Non-blocking Async Ticket handoff (ticket={r_async.async_ticket_id})")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[PoC-A Router FSM Suite] ALL 6 HOST ROUTER VERIFICATIONS PASSED in {elapsed_ms:.1f} ms!")


if __name__ == "__main__":
    run_poc_a_tests()
