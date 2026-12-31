"""PoC-A: 4-Way Epistemic Host FSM, Zero-Token Agent Matcher, OpenAI HTTP Adapter & PII Scrubber.

Package-level re-exports are loaded lazily via PEP 562 `__getattr__` so importing a
lightweight submodule (e.g. `poc_a_router.cjk_purity_gate`, `poc_a_router.agent_matcher`,
`poc_a_router.game_launcher_gui`) does not eagerly import `ek_daemon` or unrelated
subsystems, keeping CLI startup fast and runtime dependencies cleanly isolated.
"""

from __future__ import annotations

import importlib
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # agent_matcher
    "AgentCapabilityCard": ("agent_matcher", "AgentCapabilityCard"),
    "AgentCardMatcher": ("agent_matcher", "AgentCardMatcher"),
    "DelegationRequirement": ("agent_matcher", "DelegationRequirement"),
    "PrivacyLevel": ("agent_matcher", "PrivacyLevel"),
    "RoutingPolicyProfile": ("agent_matcher", "RoutingPolicyProfile"),
    # ek_daemon
    "DaemonRuntimeStats": ("ek_daemon", "DaemonRuntimeStats"),
    "ResidentKernelRuntime": ("ek_daemon", "ResidentKernelRuntime"),
    "ResidentMicroDaemonServer": ("ek_daemon", "ResidentMicroDaemonServer"),
    # ek_mcp_server
    "DaemonHttpMcpBackend": ("ek_mcp_server", "DaemonHttpMcpBackend"),
    "EngramKernelMcpServer": ("ek_mcp_server", "EngramKernelMcpServer"),
    "InProcessMcpBackend": ("ek_mcp_server", "InProcessMcpBackend"),
    "MCP_TOOL_DEFINITIONS": ("ek_mcp_server", "MCP_TOOL_DEFINITIONS"),
    "McpToolError": ("ek_mcp_server", "McpToolError"),
    # hal_core_adapter
    "DirectHALCoreAdapter": ("hal_core_adapter", "DirectHALCoreAdapter"),
    "HALCallMetrics": ("hal_core_adapter", "HALCallMetrics"),
    # harness_gateway
    "GatewayConfig": ("harness_gateway", "GatewayConfig"),
    "GatewayROIStats": ("harness_gateway", "GatewayROIStats"),
    "GatewayRoute": ("harness_gateway", "GatewayRoute"),
    "HarnessPassthroughGuard": ("harness_gateway", "HarnessPassthroughGuard"),
    "PassthroughDecision": ("harness_gateway", "PassthroughDecision"),
    "build_gateway_headers": ("harness_gateway", "build_gateway_headers"),
    "encode_openai_sse_chunks": ("harness_gateway", "encode_openai_sse_chunks"),
    "has_multimodal_image_input": ("harness_gateway", "has_multimodal_image_input"),
    "resolve_upstream_target_from_matcher": ("harness_gateway", "resolve_upstream_target_from_matcher"),
    "restore_openai_response": ("harness_gateway", "restore_openai_response"),
    "scrub_openai_payload": ("harness_gateway", "scrub_openai_payload"),
    # local_tool_triage
    "LocalToolTriageOutcome": ("local_tool_triage", "LocalToolTriageOutcome"),
    "ToolEligibilityResult": ("local_tool_triage", "ToolEligibilityResult"),
    "build_local_ask_user_response": ("local_tool_triage", "build_local_ask_user_response"),
    "build_local_tool_call_response": ("local_tool_triage", "build_local_tool_call_response"),
    "build_tool_result_synthesis_prompt": ("local_tool_triage", "build_tool_result_synthesis_prompt"),
    "evaluate_local_tool_turn": ("local_tool_triage", "evaluate_local_tool_turn"),
    "inspect_local_first_eligibility": ("local_tool_triage", "inspect_local_first_eligibility"),
    "validate_tool_arguments": ("local_tool_triage", "validate_tool_arguments"),
    # roster_aimod
    "build_model_roster_aimod": ("roster_aimod", "build_model_roster_aimod"),
    "card_to_roster_dict": ("roster_aimod", "card_to_roster_dict"),
    "load_model_roster_aimod": ("roster_aimod", "load_model_roster_aimod"),
    "sync_matcher_from_roster_aimod": ("roster_aimod", "sync_matcher_from_roster_aimod"),
    # host_fsm
    "ActionType": ("host_fsm", "ActionType"),
    "DelegationRequestPacket": ("host_fsm", "DelegationRequestPacket"),
    "DelegationWorkerResponse": ("host_fsm", "DelegationWorkerResponse"),
    "HostRouterFSM": ("host_fsm", "HostRouterFSM"),
    "MicroDecisionFrame": ("host_fsm", "MicroDecisionFrame"),
    "TurnExecutionReport": ("host_fsm", "TurnExecutionReport"),
    # openai_core_adapter
    "DEFAULT_PERSONA_MODS": ("openai_core_adapter", "DEFAULT_PERSONA_MODS"),
    "MICRO_DECISION_JSON_SCHEMA": ("openai_core_adapter", "MICRO_DECISION_JSON_SCHEMA"),
    "OpenAICompatibleCoreAdapter": ("openai_core_adapter", "OpenAICompatibleCoreAdapter"),
    "OpenAIWorkerTransport": ("openai_core_adapter", "OpenAIWorkerTransport"),
    "extract_clean_json_object": ("openai_core_adapter", "extract_clean_json_object"),
    "make_http_health_probe": ("openai_core_adapter", "make_http_health_probe"),
    "strip_think_tags": ("openai_core_adapter", "strip_think_tags"),
    # device_resolver
    "GameSafePlan": ("device_resolver", "GameSafePlan"),
    "apply_below_normal_process_priority": ("device_resolver", "apply_below_normal_process_priority"),
    "compute_game_safe_cpu_threads": ("device_resolver", "compute_game_safe_cpu_threads"),
    "resolve_game_safe_profile": ("device_resolver", "resolve_game_safe_profile"),
    # dialogue_bank
    "DialogueBank": ("dialogue_bank", "DialogueBank"),
    "DialogueBankEntry": ("dialogue_bank", "DialogueBankEntry"),
    "DialogueBankLookupResult": ("dialogue_bank", "DialogueBankLookupResult"),
    "DialogueBankRotationState": ("dialogue_bank", "DialogueBankRotationState"),
    "load_dialogue_bank": ("dialogue_bank", "load_dialogue_bank"),
    "resolve_dialogue_bank_spec": ("dialogue_bank", "resolve_dialogue_bank_spec"),
    "resolve_effective_bank_mode": ("dialogue_bank", "resolve_effective_bank_mode"),
    # persona_bridge
    "DistilledPersona": ("persona_bridge", "DistilledPersona"),
    "GenderResolution": ("persona_bridge", "GenderResolution"),
    "PersonaBridge": ("persona_bridge", "PersonaBridge"),
    "load_persona_rules": ("persona_bridge", "load_persona_rules"),
    # roleplay_engine
    "RoleplayTurnResult": ("roleplay_engine", "RoleplayTurnResult"),
    "RoleplayWorldEngine": ("roleplay_engine", "RoleplayWorldEngine"),
    "detect_connection_test_probe": ("roleplay_engine", "detect_connection_test_probe"),
    "is_roleplay_world_manifest": ("roleplay_engine", "is_roleplay_world_manifest"),
    "sanitize_roleplay_reply": ("roleplay_engine", "sanitize_roleplay_reply"),
    # pii_scrubber
    "ScrubSession": ("pii_scrubber", "ScrubSession"),
    "Tier3PIIScrubber": ("pii_scrubber", "Tier3PIIScrubber"),
}

__all__ = [
    "ActionType",
    "MicroDecisionFrame",
    "DelegationRequestPacket",
    "DelegationWorkerResponse",
    "TurnExecutionReport",
    "HostRouterFSM",
    "PrivacyLevel",
    "AgentCapabilityCard",
    "DelegationRequirement",
    "RoutingPolicyProfile",
    "AgentCardMatcher",
    "ScrubSession",
    "Tier3PIIScrubber",
    "DEFAULT_PERSONA_MODS",
    "MICRO_DECISION_JSON_SCHEMA",
    "OpenAICompatibleCoreAdapter",
    "OpenAIWorkerTransport",
    "extract_clean_json_object",
    "make_http_health_probe",
    "strip_think_tags",
    "DirectHALCoreAdapter",
    "HALCallMetrics",
    "DaemonRuntimeStats",
    "ResidentKernelRuntime",
    "ResidentMicroDaemonServer",
    "DaemonHttpMcpBackend",
    "InProcessMcpBackend",
    "EngramKernelMcpServer",
    "MCP_TOOL_DEFINITIONS",
    "McpToolError",
    "GatewayRoute",
    "GatewayConfig",
    "GatewayROIStats",
    "HarnessPassthroughGuard",
    "PassthroughDecision",
    "build_gateway_headers",
    "encode_openai_sse_chunks",
    "has_multimodal_image_input",
    "resolve_upstream_target_from_matcher",
    "scrub_openai_payload",
    "restore_openai_response",
    "LocalToolTriageOutcome",
    "ToolEligibilityResult",
    "build_local_ask_user_response",
    "build_local_tool_call_response",
    "build_tool_result_synthesis_prompt",
    "evaluate_local_tool_turn",
    "inspect_local_first_eligibility",
    "validate_tool_arguments",
    "build_model_roster_aimod",
    "card_to_roster_dict",
    "load_model_roster_aimod",
    "sync_matcher_from_roster_aimod",
    "GameSafePlan",
    "compute_game_safe_cpu_threads",
    "resolve_game_safe_profile",
    "apply_below_normal_process_priority",
    "GenderResolution",
    "DistilledPersona",
    "PersonaBridge",
    "load_persona_rules",
    "RoleplayTurnResult",
    "RoleplayWorldEngine",
    "is_roleplay_world_manifest",
    "detect_connection_test_probe",
    "sanitize_roleplay_reply",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = importlib.import_module(f".{mod_name}", __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
