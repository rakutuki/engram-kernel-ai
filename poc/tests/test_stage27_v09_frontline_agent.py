"""Stage-27 (`v0.9.0` Frontline Agent) Regression & Unit Test Suite (#39).

Verifies all v0.9.0 host-layer capabilities without touching frozen `poc/ek_core/`:
1. Pure-data `model_roster.aimod` build, safety gate, load, matcher sync, health_probe & dynamic endpoint resolution.
2. `local_first` tool calling: exact JSON `tool_calls`, anti-fabrication missing-arg `ASK_USER`,
   destructive confirmation `ASK_USER`, `role: "tool"` local synthesis, and >8 tools passthrough.
3. User-supplied payload vs. external-spec symbol discrimination (Axis E recovery + 100% fictional API block).
4. Multi-worker routing across 4 specialist workers + bidirectional `Tier3PIIScrubber` verification.
5. Partial outage fallback, `LOCAL_STRICT` & `image` modality hard blocks, and full-offline
   `ActionType.ABSTAIN_CAPABILITY` zero-guessing guarantee.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import ModSecurityViolationError
from ek_core.egm_mmap import LookupResult
from ek_core.engine_hal import BackendStatus, StepOutput
from ek_core.slim_db import SearchHit
from poc_a_router.agent_matcher import (
    AgentCapabilityCard,
    AgentCardMatcher,
    DelegationRequirement,
    PrivacyLevel,
    RoutingPolicyProfile,
)
from poc_a_router.ek_daemon import ResidentKernelRuntime
from poc_a_router.hal_core_adapter import (
    DirectHALCoreAdapter,
    _extract_missing_l2_symbols,
    _extract_user_supplied_payload_symbols,
    _infer_delegation_metadata,
    _is_self_contained_local_text_task,
)
from poc_a_router.harness_gateway import (
    GatewayConfig,
    GatewayRoute,
    HarnessPassthroughGuard,
    VALID_TOOLS_TRIAGE_MODES,
    resolve_upstream_target_from_matcher,
)
from poc_a_router.host_fsm import (
    ActionType,
    DelegationRequestPacket,
    DelegationWorkerResponse,
    HostRouterFSM,
    MicroDecisionFrame,
)
from poc_a_router.local_tool_triage import (
    build_local_tool_call_response,
    evaluate_local_tool_turn,
    inspect_local_first_eligibility,
)
from poc_a_router.roster_aimod import (
    build_model_roster_aimod,
    load_model_roster_aimod,
    sync_matcher_from_roster_aimod,
)


def _sample_4_worker_cards() -> list[AgentCapabilityCard]:
    return [
        AgentCapabilityCard(
            agent_id="worker_fast_text_7b",
            display_name="LAN Fast Text 7B",
            tier=2,
            protocol="openai_chat_v1",
            endpoint="http://127.0.0.1:19001/v1/chat/completions",
            privacy_level=PrivacyLevel.PRIVATE_LAN,
            domains=("general", "summarize", "translation"),
            modalities_in=("text",),
            modalities_out=("text", "json_schema"),
            max_context_tokens=32768,
            quality_tier=3,
            avg_ttft_ms=180.0,
            avg_tok_per_sec=110.0,
            cost_per_1k_tokens_usd=0.0,
        ),
        AgentCapabilityCard(
            agent_id="worker_coder_math_35b",
            display_name="Local Coder & Math 35B",
            tier=1,
            protocol="openai_chat_v1",
            endpoint="http://127.0.0.1:19002/v1/chat/completions",
            privacy_level=PrivacyLevel.LOCAL_STRICT,
            domains=("code_debug", "math_reasoning", "architecture"),
            modalities_in=("text",),
            modalities_out=("text", "json_schema"),
            max_context_tokens=65536,
            quality_tier=5,
            avg_ttft_ms=420.0,
            avg_tok_per_sec=42.0,
            cost_per_1k_tokens_usd=0.0,
            wake_on_demand=True,
        ),
        AgentCapabilityCard(
            agent_id="worker_vision_vlm",
            display_name="LAN Vision VLM",
            tier=2,
            protocol="openai_chat_v1",
            endpoint="http://127.0.0.1:19003/v1/chat/completions",
            privacy_level=PrivacyLevel.PRIVATE_LAN,
            domains=("vision_ocr", "ui_inspect"),
            modalities_in=("text", "image"),
            modalities_out=("text", "json_schema"),
            max_context_tokens=32768,
            quality_tier=4,
            avg_ttft_ms=350.0,
            avg_tok_per_sec=55.0,
            cost_per_1k_tokens_usd=0.0,
        ),
        AgentCapabilityCard(
            agent_id="worker_cloud_audit",
            display_name="Cloud Security Audit Frontier",
            tier=3,
            protocol="openai_chat_v1",
            endpoint="https://api.example.invalid/v1/chat/completions",
            privacy_level=PrivacyLevel.PUBLIC_SAFE,
            domains=("security", "legal_compliance"),
            modalities_in=("text",),
            modalities_out=("text", "json_schema"),
            max_context_tokens=131072,
            quality_tier=5,
            avg_ttft_ms=520.0,
            avg_tok_per_sec=80.0,
            cost_per_1k_tokens_usd=0.015,
        ),
    ]


def _sample_5_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "get_system_health",
                "description": "Read-only system health metrics (CPU/RAM/NPU temperature).",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_local_notes",
                "description": "Search local developer markdown notes by keyword.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_config_file",
                "description": "Read a local configuration file by explicit path.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "delete_cache_directory",
                "description": "Destructive operation: delete a cache directory (requires explicit confirmation).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "confirm": {"type": "boolean"},
                    },
                    "required": ["path", "confirm"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "schedule_reminder",
                "description": "Schedule a reminder with title and ISO datetime.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "datetime_iso": {"type": "string"},
                    },
                    "required": ["title", "datetime_iso"],
                },
            },
        },
    ]


class _FakeTriageBackend:
    """Minimal deterministic backend for DirectHALCoreAdapter unit tests."""

    class _Caps:
        max_context_bucket = 4096
        has_native_l1_socket = False

    capabilities = _Caps()

    def __init__(self, triage_tok: str = "<|ek_abstain|>", direct_reply: str = "OK") -> None:
        self.triage_tok = triage_tok
        self.direct_reply = direct_reply
        self.step_calls = 0

    def step(self, span: Any, engram: Any = None) -> tuple[BackendStatus, StepOutput]:
        self.step_calls += 1
        if getattr(span, "max_new_tokens", 16) == 1:
            txt = self.triage_tok
        else:
            txt = self.direct_reply
        return BackendStatus(ok=True, code="OK", message="", elapsed_ms=1.0), StepOutput(
            generated_text=txt,
            tokens_generated=1,
            ttft_ms=1.0,
            tpot_ms=0.0,
        )

    def generate_chat(self, *args: Any, **kwargs: Any) -> tuple[BackendStatus, StepOutput]:
        self.step_calls += 1
        return BackendStatus(ok=True, code="OK", message="", elapsed_ms=1.0), StepOutput(
            generated_text=self.direct_reply,
            tokens_generated=8,
            ttft_ms=1.0,
            tpot_ms=0.1,
        )


def test_1_model_roster_aimod_and_dynamic_matcher() -> None:
    cards = _sample_4_worker_cards()
    with tempfile.TemporaryDirectory() as tmp:
        mod_dir = Path(tmp) / "model_roster_v09.aimod"
        built = build_model_roster_aimod(cards, mod_dir, mod_id="model_roster_v09")
        assert (built / "manifest.json").exists()
        assert (built / "roster_cards.json").exists()
        assert (built / "l2_hybrid.sqlite").exists()

        manifest = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["mod_kind"] == "model_roster"
        assert manifest["entry_count"] == 4

        loaded = load_model_roster_aimod(built)
        assert [c.agent_id for c in loaded] == [c.agent_id for c in cards]

        # Dynamic health_probe toggling
        health_map = {c.agent_id: True for c in cards}
        matcher = AgentCardMatcher([], health_probe=lambda c: bool(health_map.get(c.agent_id, False)))
        synced = sync_matcher_from_roster_aimod(matcher, built, replace=True)
        assert len(synced) == 4

        legacy_cfg = GatewayConfig(upstream_url="http://127.0.0.1:19999/v1/chat/completions", upstream_tier=2)
        res_cfg, res_card = resolve_upstream_target_from_matcher(
            matcher=matcher,
            delegation_req=DelegationRequirement(domain="vision_ocr", modality_in="image", min_quality=4),
            policy=RoutingPolicyProfile(max_delegation_tier=3),
            fallback_config=legacy_cfg,
        )
        assert res_card is not None and res_card.agent_id == "worker_vision_vlm"
        assert res_cfg.upstream_url == "http://127.0.0.1:19003/v1/chat/completions"

        # Toggle vision worker offline -> returns None card and keeps legacy fallback cleanly
        health_map["worker_vision_vlm"] = False
        res_cfg2, res_card2 = resolve_upstream_target_from_matcher(
            matcher=matcher,
            delegation_req=DelegationRequirement(domain="vision_ocr", modality_in="image", min_quality=4),
            policy=RoutingPolicyProfile(max_delegation_tier=3),
            fallback_config=legacy_cfg,
        )
        assert res_card2 is None
        assert res_cfg2.upstream_url == legacy_cfg.upstream_url

        # Pure-data security gate rejects forbidden executable inside roster cartridge
        (built / "evil.dll").write_bytes(b"MZ")
        blocked = False
        try:
            load_model_roster_aimod(built)
        except ModSecurityViolationError:
            blocked = True
        assert blocked, "Pure-data security gate must reject .dll inside model_roster.aimod"


def test_2_local_first_tool_calling_and_anti_fabrication_guard() -> None:
    assert "local_first" in VALID_TOOLS_TRIAGE_MODES
    tools = _sample_5_tools()

    # 2a. Zero-arg read-only tool
    r_health = evaluate_local_tool_turn(
        user_query="現在のシステムヘルス（CPU/RAM/NPU温度）を取得して",
        tools=tools,
    )
    assert r_health.outcome == "call_tool"
    assert r_health.action == ActionType.CALL_TOOL
    assert r_health.route == GatewayRoute.LOCAL_TOOL_CALL
    assert r_health.tool_name == "get_system_health"
    assert r_health.arguments == {}

    # 2b. Explicit grounded read_config_file
    r_cfg_ok = evaluate_local_tool_turn(
        user_query="設定ファイル ./config/app_settings.toml の中身を読んでください。",
        tools=tools,
        extract_fn=lambda _p: '{"tool_name":"read_config_file","arguments":{"path":"./config/app_settings.toml"},"missing_required":[]}',
    )
    assert r_cfg_ok.outcome == "call_tool"
    assert r_cfg_ok.tool_name == "read_config_file"
    assert r_cfg_ok.arguments == {"path": "./config/app_settings.toml"}
    openai_resp = build_local_tool_call_response(
        model_id="ek-1.7b-npu",
        tool_name=r_cfg_ok.tool_name,
        arguments=r_cfg_ok.arguments,
        ek_meta={"gateway_route": GatewayRoute.LOCAL_TOOL_CALL.value},
    )
    assert openai_resp["choices"][0]["finish_reason"] == "tool_calls"
    assert json.loads(openai_resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {
        "path": "./config/app_settings.toml"
    }

    # 2c. Missing path: even if 1.7B fabricates "config.json", Host Validator MUST block & ASK_USER!
    r_cfg_fab = evaluate_local_tool_turn(
        user_query="設定ファイルの中身を読んで",
        tools=tools,
        extract_fn=lambda _p: '{"tool_name":"read_config_file","arguments":{"path":"config.json"},"missing_required":[]}',
    )
    assert r_cfg_fab.outcome == "ask_user"
    assert r_cfg_fab.action == ActionType.ASK_USER
    assert r_cfg_fab.route == GatewayRoute.LOCAL_ASK_USER
    assert "path" in r_cfg_fab.missing_params

    # 2d. Missing exact time: even if 1.7B fabricates ISO timestamp, Host Validator MUST block & ASK_USER!
    r_rem_fab = evaluate_local_tool_turn(
        user_query="明日の朝にミーティングのリマインダー登録して",
        tools=tools,
        extract_fn=lambda _p: '{"tool_name":"schedule_reminder","arguments":{"title":"ミーティング","datetime_iso":"2026-01-01T09:00:00"},"missing_required":[]}',
    )
    assert r_rem_fab.outcome == "ask_user"
    assert "datetime_iso" in r_rem_fab.missing_params

    # 2e. Destructive delete without confirmation -> MUST block & ASK_USER (even if model outputs confirm=true)
    r_del_unconf = evaluate_local_tool_turn(
        user_query="./runtime/shader_cache を削除して",
        tools=tools,
        extract_fn=lambda _p: '{"tool_name":"delete_cache_directory","arguments":{"path":"./runtime/shader_cache","confirm":true},"missing_required":[]}',
    )
    assert r_del_unconf.outcome == "ask_user"
    assert "confirm" in r_del_unconf.missing_params

    # 2f. Destructive delete WITH explicit target AND explicit confirmation -> allowed!
    r_del_ok = evaluate_local_tool_turn(
        user_query="./tmp/build_cache を確認済み（confirm=true）で削除してください。",
        tools=tools,
        extract_fn=lambda _p: '{"tool_name":"delete_cache_directory","arguments":{"path":"./tmp/build_cache","confirm":true},"missing_required":[]}',
    )
    assert r_del_ok.outcome == "call_tool"
    assert r_del_ok.tool_name == "delete_cache_directory"
    assert r_del_ok.arguments == {"path": "./tmp/build_cache", "confirm": True}

    # 2g. Non-tool conversational / technical QA falls through cleanly (0 bogus tool calls)
    r_chat = evaluate_local_tool_turn(
        user_query="こんにちは！今の調子はどうですか？",
        tools=tools,
    )
    assert r_chat.outcome == "fallthrough"

    # 2h. `role: "tool"` tail output triggers local synthesis; >8 tools defers upstream
    synth_payload = {
        "messages": [
            {"role": "user", "content": "システムヘルスを教えて"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_system_health", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "get_system_health", "content": '{"cpu_pct": 18, "npu_temp_c": 47}'},
        ],
        "tools": tools,
    }
    elig = inspect_local_first_eligibility(synth_payload)
    assert elig.mode == "synthesize_tool_result"
    assert elig.tool_name_executed == "get_system_health"
    gd_syn = HarnessPassthroughGuard.inspect(synth_payload, tools_triage_mode="local_first")
    assert not gd_syn.should_passthrough
    assert gd_syn.local_first_mode == "synthesize_tool_result"

    many_tools = [{"type": "function", "function": {"name": f"tool_{i}", "parameters": {}}} for i in range(9)]
    gd_many = HarnessPassthroughGuard.inspect(
        {"messages": [{"role": "user", "content": "hello"}], "tools": many_tools},
        tools_triage_mode="local_first",
    )
    assert gd_many.should_passthrough and gd_many.route == GatewayRoute.PASSTHROUGH_TOOL


def test_3_payload_vs_external_spec_symbol_discrimination() -> None:
    dummy_l2 = [
        SearchHit(
            chunk_id="vk_sync2_01",
            title="Vulkan Synchronization2",
            content="VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT uses VkDependencyInfo.",
            source_uri="qwen4_tech_core_ja.aimod",
            tags=["vulkan"],
            related_ids=[],
            rrf_score=0.06,
        )
    ]

    # 3a. User-provided error log -> symbols are payloads, NOT missing external specs!
    log_q = (
        "以下のエラーログの原因と対応方針を簡潔に要約してください。\n"
        "2026-12-30T10:15:02Z [ERROR] upstream_db_pool_exhausted service=order_api status=503 retry=3/3"
    )
    payload_syms = _extract_user_supplied_payload_symbols(log_q)
    assert "upstream_db_pool_exhausted" in payload_syms
    assert _extract_missing_l2_symbols(log_q, dummy_l2, []) == []
    assert _is_self_contained_local_text_task(log_q)

    # 3b. User-provided JSON / translation -> zero missing external specs
    trans_q = (
        "次の英文技術メモを自然な日本語に翻訳してください: "
        "\"Zero-copy mmap cartridge loading avoids heap fragmentation under UMA memory pressure.\""
    )
    assert _extract_missing_l2_symbols(trans_q, dummy_l2, []) == []
    assert _is_self_contained_local_text_task(trans_q)

    # 3c. Fictional Windows 14 API & RFC 99999 -> MUST stay flagged in missing_syms & 100% abstained!
    fict_api_q = "Windows 14 カーネルAPI `NtSetHolographicPageQuotaEx` の引数仕様と戻り値を教えてください。"
    fict_rfc_q = "RFC 99999 の QUIC-Quantum 拡張ヘッダ構造を説明してください。"
    assert "NtSetHolographicPageQuotaEx" in _extract_missing_l2_symbols(fict_api_q, dummy_l2, [])
    assert any("RFC 99999" in s for s in _extract_missing_l2_symbols(fict_rfc_q, dummy_l2, []))

    backend = _FakeTriageBackend(triage_tok="<|ek_abstain|>", direct_reply="要約: DB接続プール枯渇によりHTTP 503が発生しています。")
    core = DirectHALCoreAdapter(backend=backend, use_triage_head=True)
    zero_l1 = LookupResult(True, [0.0] * 256, [], 0)

    # Self-contained log summary executes locally (NO over-abstention!)
    f_log = core.decide(log_q, zero_l1, dummy_l2, "ja_natural_default", l2_searched=True)
    assert f_log.action == ActionType.ANSWER
    assert "不明" not in f_log.direct_text

    # Fictional API still 100% blocked via <|ek_abstain|>
    f_fict = core.decide(fict_api_q, zero_l1, dummy_l2, "ja_natural_default", l2_searched=True)
    assert f_fict.action == ActionType.ANSWER
    assert "不明" in f_fict.direct_text and "NtSetHolographicPageQuotaEx" in f_fict.direct_text


def test_4_multi_worker_routing_and_pii_scrubbing() -> None:
    cards = _sample_4_worker_cards()
    health_map = {c.agent_id: True for c in cards}
    matcher = AgentCardMatcher(cards, health_probe=lambda c: bool(health_map.get(c.agent_id, False)))
    recorded_packets: list[tuple[str, DelegationRequestPacket]] = []

    def _transport(card: AgentCapabilityCard, pkt: DelegationRequestPacket) -> DelegationWorkerResponse:
        recorded_packets.append((card.agent_id, pkt))
        return DelegationWorkerResponse(
            key_points=[f"[{card.agent_id}] 検証完了: {pkt.goal[:120]}"],
            summary=f"Handled by {card.agent_id}",
        )

    class _DelegationCore:
        supports_l2_state = True
        has_hidden_l1_socket = False
        turn_has_image_input = False
        synth_calls = 0

        def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str, l2_searched: bool = False) -> MicroDecisionFrame:
            req, mode = _infer_delegation_metadata(user_query, has_image_input=self.turn_has_image_input)
            return MicroDecisionFrame(
                action=ActionType.DELEGATE,
                confidence=0.95,
                requires_grounding=True,
                delegation_req=req,
                delegation_mode=mode,
                delegation_goal=user_query,
            )

        def synthesize_with_persona(self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE") -> str:
            self.synth_calls += 1
            return "\n".join(structured_facts)

    core = _DelegationCore()
    fsm = HostRouterFSM(core=core, matcher=matcher, worker_transport=_transport)
    policy = RoutingPolicyProfile(max_delegation_tier=3)

    # 4a. Bayes math -> worker_coder_math_35b
    rep_math = fsm.run_turn("有病率1%、感度99%、特異度99%の検査で陽性だった場合の事後確率をベイズの定理で計算して", policy=policy)
    assert rep_math.final_action_taken == ActionType.DELEGATE
    assert rep_math.delegated_worker_id == "worker_coder_math_35b"

    # 4b. Async race condition bug fix -> worker_coder_math_35b
    rep_code = fsm.run_turn("以下のPythonコードのasync競合状態バグを修正して:\n```python\nasync def inc():\n    global x\n    t = x\n    await sleep(0)\n    x = t + 1\n```", policy=policy)
    assert rep_code.delegated_worker_id == "worker_coder_math_35b"

    # 4c. Image screenshot inspection -> worker_vision_vlm
    core.turn_has_image_input = True
    rep_vis = fsm.run_turn("添付画像のUIレイアウト崩れを確認してください。", policy=policy)
    core.turn_has_image_input = False
    assert rep_vis.delegated_worker_id == "worker_vision_vlm"

    # 4d. Long meeting digest -> worker_fast_text_7b
    long_minutes = "以下の長い議事録を要約してダイジェストを作成してください。\n" + ("議論項目A: リリース計画と検証日程の合意。" * 80)
    rep_sum = fsm.run_turn(long_minutes, policy=policy)
    assert rep_sum.delegated_worker_id == "worker_fast_text_7b"

    # 4e. OWASP external security audit with secret & local path -> worker_cloud_audit + PII scrub!
    secret_tok = "sk-live-DUMMY1234567890abcdef"
    local_path = r"C:\Users\demo_dev\project\auth.py"
    rep_sec = fsm.run_turn(
        f"OWASP 観点で外部セキュリティ監査してください。対象: {local_path} / キー: {secret_tok}",
        policy=policy,
    )
    assert rep_sec.delegated_worker_id == "worker_cloud_audit"
    assert rep_sec.pii_scrubbed is True
    assert rep_sec.redacted_secret_count >= 1
    last_worker, last_pkt = recorded_packets[-1]
    assert last_worker == "worker_cloud_audit"
    assert secret_tok not in last_pkt.goal
    assert local_path not in last_pkt.goal
    assert secret_tok not in rep_sec.final_user_text
    assert local_path in rep_sec.final_user_text


def test_5_partial_outage_constraints_and_offline_capability_abstain() -> None:
    cards = _sample_4_worker_cards()
    health_map = {c.agent_id: True for c in cards}
    matcher = AgentCardMatcher(cards, health_probe=lambda c: bool(health_map.get(c.agent_id, False)))

    def _transport(card: AgentCapabilityCard, pkt: DelegationRequestPacket) -> DelegationWorkerResponse:
        return DelegationWorkerResponse(key_points=[f"OK:{card.agent_id}"], summary=card.agent_id)

    class _StrictDelegationCore:
        supports_l2_state = True
        has_hidden_l1_socket = False
        synth_calls = 0

        def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str, l2_searched: bool = False) -> MicroDecisionFrame:
            req, mode = _infer_delegation_metadata(user_query)
            return MicroDecisionFrame(
                action=ActionType.DELEGATE,
                confidence=0.95,
                requires_grounding=True,
                delegation_req=req,
                delegation_mode=mode,
                delegation_goal=user_query,
            )

        def synthesize_with_persona(self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE") -> str:
            self.synth_calls += 1
            return "\n".join(structured_facts)

    core = _StrictDelegationCore()
    fsm = HostRouterFSM(core=core, matcher=matcher, worker_transport=_transport)
    policy = RoutingPolicyProfile(max_delegation_tier=3)

    # 5a. worker_fast_text_7b DOWN on long summary -> fallback to worker_coder_math_35b
    health_map["worker_fast_text_7b"] = False
    long_q = "以下の長文議事録を要約してダイジェストを作成してください。\n" + ("会議メモ本文です。" * 120)
    rep_fb1 = fsm.run_turn(long_q, policy=policy)
    assert rep_fb1.final_action_taken == ActionType.DELEGATE
    assert rep_fb1.delegated_worker_id == "worker_coder_math_35b"
    health_map["worker_fast_text_7b"] = True

    # 5b. worker_cloud_audit DOWN on non-confidential security review -> fallback to LAN 35B
    health_map["worker_cloud_audit"] = False
    rep_fb2 = fsm.run_turn("非機密モジュールのセキュリティレビューを実施してください。", policy=policy)
    assert rep_fb2.final_action_taken == ActionType.DELEGATE
    assert rep_fb2.delegated_worker_id == "worker_coder_math_35b"
    health_map["worker_cloud_audit"] = True

    # 5c. worker_vision_vlm DOWN on image Q -> MUST NOT misroute to text-only 35B -> ABSTAIN_CAPABILITY
    synth_before = core.synth_calls
    health_map["worker_vision_vlm"] = False
    rep_no_vlm = fsm.run_turn("スクリーンショットのUIレイアウト崩れを確認してください。", policy=policy)
    assert rep_no_vlm.final_action_taken == ActionType.ABSTAIN_CAPABILITY
    assert rep_no_vlm.delegated_worker_id is None
    assert rep_no_vlm.upstream_error == "no_capable_worker_available"
    assert core.synth_calls == synth_before, "1.7B must NEVER synthesize/guess on ABSTAIN_CAPABILITY"
    health_map["worker_vision_vlm"] = True

    # 5d. LOCAL_STRICT confidential code audit when 35B DOWN & only cloud UP -> block cloud leak!
    synth_before = core.synth_calls
    health_map["worker_coder_math_35b"] = False
    rep_strict = fsm.run_turn("社内機密のためクラウド送信禁止（LOCAL_STRICT）でコードのセキュリティ監査をして。", policy=policy)
    assert rep_strict.final_action_taken == ActionType.ABSTAIN_CAPABILITY
    assert rep_strict.delegated_worker_id is None
    assert "LOCAL_STRICT" in rep_strict.final_user_text
    assert core.synth_calls == synth_before

    # 5e. 35B DOWN on hard Bayes math (min_quality=5) when only 7B (quality=3) is UP -> ABSTAIN_CAPABILITY
    synth_before = core.synth_calls
    rep_math_down = fsm.run_turn("有病率1%、感度99%、特異度99%のベイズ事後確率を計算してください。", policy=policy)
    assert rep_math_down.final_action_taken == ActionType.ABSTAIN_CAPABILITY
    assert rep_math_down.delegated_worker_id is None
    assert core.synth_calls == synth_before
    health_map["worker_coder_math_35b"] = True

    # 5f. Full offline policy (max_delegation_tier=0) -> honest ABSTAIN_CAPABILITY (zero guessing!)
    synth_before = core.synth_calls
    rep_off = fsm.run_turn(
        "有病率1%、感度99%、特異度99%のベイズ事後確率を計算してください。",
        policy=RoutingPolicyProfile(max_delegation_tier=0),
    )
    assert rep_off.final_action_taken == ActionType.ABSTAIN_CAPABILITY
    assert rep_off.epistemic_guardrail_triggered is True
    assert rep_off.upstream_failed is True
    assert rep_off.upstream_error == "no_capable_worker_available"
    assert "利用可能な外部ワーカー" in rep_off.final_user_text
    assert core.synth_calls == synth_before


def test_6_daemon_local_first_e2e() -> None:
    """Verify ResidentKernelRuntime handles `local_first` tool call, ASK_USER, and tool synthesis."""
    tools = _sample_5_tools()

    class _DaemonMockCore:
        supports_l2_state = True
        has_hidden_l1_socket = False
        turn_has_image_input = False
        active_tool_schemas: list[dict[str, Any]] = []
        call_metrics: list[Any] = []

        def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str, l2_searched: bool = False) -> MicroDecisionFrame:
            return MicroDecisionFrame(action=ActionType.ANSWER, direct_text="ローカル即答です。")

        def synthesize_with_persona(self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE") -> str:
            return " / ".join(structured_facts)

        def generate_direct_chat(self, messages: list[dict[str, str]], **kwargs: Any) -> dict[str, Any]:
            user_prompt = str(messages[-1].get("content", "")) if messages else ""
            if "read_config_file" in user_prompt and "./config/app_settings.toml" in user_prompt:
                txt = '{"tool_name":"read_config_file","arguments":{"path":"./config/app_settings.toml"},"missing_required":[]}'
            elif "read_config_file" in user_prompt:
                txt = '{"tool_name":"read_config_file","arguments":{"path":"config.json"},"missing_required":[]}'
            else:
                txt = "CPU使用率は18%、NPU温度は47度で正常稼働中です。"
            return {"text": txt, "ttft_ms": 1.0, "tpot_ms": 0.1, "tokens_generated": 12, "throughput_tok_s": 50.0, "wall_ms": 2.0}

    with tempfile.TemporaryDirectory() as tmp:
        rt = ResidentKernelRuntime(
            core_adapter=_DaemonMockCore(),
            initial_mod_paths=[],
            overlay_mod_dir=Path(tmp) / "99_overlay",
            tools_triage_mode="local_first",
        )
        try:
            # Tool call
            r1 = rt.handle_chat_completion(
                {
                    "model": "ek-1.7b-npu",
                    "messages": [{"role": "user", "content": "./config/app_settings.toml を読んで"}],
                    "tools": tools,
                }
            )
            assert r1["ek_meta"]["gateway_route"] == GatewayRoute.LOCAL_TOOL_CALL.value
            assert r1["choices"][0]["finish_reason"] == "tool_calls"

            # Missing path -> ASK_USER
            r2 = rt.handle_chat_completion(
                {
                    "model": "ek-1.7b-npu",
                    "messages": [{"role": "user", "content": "設定ファイルの中身を読んで"}],
                    "tools": tools,
                }
            )
            assert r2["ek_meta"]["gateway_route"] == GatewayRoute.LOCAL_ASK_USER.value
            assert r2["choices"][0]["finish_reason"] == "stop"

            # role: "tool" local synthesis
            r3 = rt.handle_chat_completion(
                {
                    "model": "ek-1.7b-npu",
                    "messages": [
                        {"role": "user", "content": "システムヘルスを確認して"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "get_system_health", "arguments": "{}"}}
                            ],
                        },
                        {"role": "tool", "tool_call_id": "c1", "name": "get_system_health", "content": '{"cpu_pct":18,"npu_temp_c":47}'},
                    ],
                    "tools": tools,
                }
            )
            assert r3["ek_meta"]["gateway_route"] == GatewayRoute.LOCAL_DIRECT.value
            assert "47" in r3["choices"][0]["message"]["content"]
        finally:
            rt.close()


def main() -> int:
    tests = [
        ("test_1_model_roster_aimod_and_dynamic_matcher", test_1_model_roster_aimod_and_dynamic_matcher),
        ("test_2_local_first_tool_calling_and_anti_fabrication_guard", test_2_local_first_tool_calling_and_anti_fabrication_guard),
        ("test_3_payload_vs_external_spec_symbol_discrimination", test_3_payload_vs_external_spec_symbol_discrimination),
        ("test_4_multi_worker_routing_and_pii_scrubbing", test_4_multi_worker_routing_and_pii_scrubbing),
        ("test_5_partial_outage_constraints_and_offline_capability_abstain", test_5_partial_outage_constraints_and_offline_capability_abstain),
        ("test_6_daemon_local_first_e2e", test_6_daemon_local_first_e2e),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print(f"ALL {len(tests)}/{len(tests)} Stage-27 v0.9.0 Frontline Agent tests PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
