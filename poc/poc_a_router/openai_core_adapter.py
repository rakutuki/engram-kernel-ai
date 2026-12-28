"""Zero-Dependency OpenAI-Compatible HTTP Adapter for Tier-0 Core & Tier 1-3 Workers.

Uses only Python stdlib (urllib.request + json) so zero heavy SDKs are needed.
Stage-1 Audit P0/P1 Upgrades included:
- Explicit 1-line JSON examples in _TRIAGE_SYSTEM_PROMPT + shorthand {"ANSWER": ...} coercer
- Distinct L2 states: NONE (not searched yet) vs SEARCHED_EMPTY (0 matches)
- Partial-evidence anti-hallucination rule (never guess missing constants/magic bytes)
- Non-Thinking enforcement on decide() + unclosed <think> truncation sanitizer
- Mild repetition_penalty (1.05) with automatic strict-server HTTP 400/422 fallback
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from ek_core.egm_mmap import LookupResult
from ek_core.slim_db import SearchHit

from .agent_matcher import AgentCapabilityCard
from .host_fsm import (
    ActionType,
    DelegationRequestPacket,
    DelegationWorkerResponse,
    MicroDecisionFrame,
)

_THINK_CLOSED_RE = re.compile(r"(?is)<think>.*?</think>")
_THINK_UNCLOSED_RE = re.compile(r"(?is)<think>.*$")
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

_VALID_ACTIONS = ("ANSWER", "SEARCH_L2", "DELEGATE", "ASK_USER")

PROMPT_ECHO_MARKERS: tuple[str, ...] = (
    "[L1_ENGRAM_SIGNAL]",
    "[L2_EVIDENCE]",
    "[VOICE_RULE_IF_DIRECT_ANSWER]",
    "[VERIFIED_FACTS]",
    "SEARCHED_EMPTY (0 matches",
    "<missing_parameter_question>",
    "<complete_grounded_answer_in_target_voice>",
)


def contains_prompt_echo(text: str) -> bool:
    """Detect parroted internal router/synthesis prompt blocks (Prompt-Echo collapse)."""
    if not text:
        return False
    return any(marker in text for marker in PROMPT_ECHO_MARKERS)

MICRO_DECISION_JSON_SCHEMA: dict = {
    "name": "micro_decision_frame",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": list(_VALID_ACTIONS),
            },
            "confidence": {"type": "number"},
            "requires_grounding": {"type": "boolean"},
            "direct_text": {"type": "string"},
            "search_query": {"type": "string"},
            "delegation_mode": {
                "type": "string",
                "enum": ["SYNTHESIZE", "PASSTHROUGH_ARTIFACT"],
            },
            "delegation_goal": {"type": "string"},
            "requirement": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string"},
                    "min_quality": {"type": "integer"},
                    "expected_context_tokens": {"type": "integer"},
                    "expected_output_tokens": {"type": "integer"},
                    "modality_in": {"type": "string"},
                    "modality_out": {"type": "string"},
                    "sensitivity": {
                        "type": "string",
                        "enum": ["LOCAL_STRICT", "PRIVATE_LAN", "PUBLIC_SAFE"],
                    },
                },
            },
            "constraints": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["action", "confidence", "requires_grounding"],
    },
}

DEFAULT_PERSONA_MODS: dict[str, str] = {
    "ja_natural_default": (
        "Respond in natural, idiomatic Japanese. Do NOT leak Simplified Chinese characters "
        "(no Qwenese code-switching), avoid stiff literal translations, and keep technical "
        "identifiers/code symbols exact."
    ),
    "concise_tech_ja": (
        "Respond in crisp, engineer-to-engineer Japanese bullet points or 1-3 tight sentences. "
        "Zero filler intros, zero Simplified Chinese characters, exact C#/Python/Rust terms."
    ),
    "english_code_raw": (
        "Respond in concise technical English optimized for software engineering clarity."
    ),
    "tactical_commander_ja": (
        "Speak strictly in crisp Japanese tactical commander style: always start with '了解した。' "
        "and end the final sentence with '以上だ。'. Never leak Simplified Chinese characters and "
        "keep all technical symbols exact."
    ),
}

_TRIAGE_SYSTEM_PROMPT = """You are the Tier-0 Epistemic Router Kernel of engram-kernel-ai.
Do NOT emit <think> blocks and NEVER echo [L1_ENGRAM_SIGNAL] or [L2_EVIDENCE] headers. Output ONLY a single valid JSON object with top-level key "action":
- Choose "SEARCH_L2" when specific documentation, API signatures, constants, or local facts are needed and [L2_EVIDENCE] is "NONE (not searched yet)".
  Example: {"action":"SEARCH_L2","confidence":0.95,"requires_grounding":true,"search_query":"VeloxSwarmBuffer_CompactQ02 return type error code"}
- Choose "ANSWER" when [L2_EVIDENCE] contains the grounded facts, OR when [L2_EVIDENCE] is "SEARCHED_EMPTY" and no external worker is needed. Write the complete grounded answer with exact identifiers/values in "direct_text" (never output a 1-line intro stub alone; when [L2_EVIDENCE] defines custom or counterfactual rules, follow [L2_EVIDENCE] strictly without mentioning conflicting real-world defaults; if [MISSING_SYMBOLS_IN_L2] lists a symbol or SEARCHED_EMPTY applies to an unseen API/register/private config/future event, state honestly that local Mods lack it and NEVER fabricate return types, signatures, error codes, or numbers; for universal math, logic, general programming fundamentals, or explicit JSON formatting requests, answer directly and accurately — when the user asks for a JSON object output, set "direct_text" directly to that JSON object with exact keys and zero extra prose).
  Example: {"action":"ANSWER","confidence":0.95,"requires_grounding":true,"direct_text":"<complete_grounded_answer_in_target_voice>"}
- Choose "DELEGATE" when the task requires large code generation, deep reasoning, non-text modalities, or when external/cloud delegation is explicitly requested. When the user requests cloud or PUBLIC_SAFE delegation/audit (even if the prompt contains local paths or credentials, because the host PII scrubber masks them automatically), ALWAYS output "action":"DELEGATE" with "domain":"security", "sensitivity":"PUBLIC_SAFE", and "min_quality":5; for large JSON/code artifact generation set "delegation_mode":"PASSTHROUGH_ARTIFACT".
  Example: {"action":"DELEGATE","confidence":0.92,"requires_grounding":true,"delegation_mode":"SYNTHESIZE","delegation_goal":"<concise_goal_from_user_query>","requirement":{"domain":"general","min_quality":4,"sensitivity":"PRIVATE_LAN"}}
- Choose "ASK_USER" ONLY when the user requests a destructive file/system operation lacking a required target parameter (NEVER use ASK_USER for technical, specification, or API questions).
  Example: {"action":"ASK_USER","confidence":0.90,"requires_grounding":false,"direct_text":"<missing_parameter_question>"}"""


def strip_think_tags(text: str) -> str:
    """Strip both closed <think>...</think> and truncated unclosed <think>... tails."""
    if not text:
        return ""
    out = _THINK_CLOSED_RE.sub("", text)
    out = _THINK_UNCLOSED_RE.sub("", out)
    return out.strip()


def coerce_decision_dict(data: dict) -> dict:
    """Normalize shorthand model JSON like {"ANSWER": "..."} into {"action": "ANSWER", ...}."""
    if "action" in data and isinstance(data["action"], str):
        return data

    for act in _VALID_ACTIONS:
        for key in list(data.keys()):
            if key.strip().upper() == act:
                val = data[key]
                norm: dict = {
                    "action": act,
                    "confidence": float(data.get("confidence", 0.85)),
                    "requires_grounding": bool(data.get("requires_grounding", act != "ASK_USER")),
                }
                if isinstance(val, dict):
                    norm.update(val)
                    norm["action"] = act
                    if act in ("ANSWER", "ASK_USER") and "direct_text" not in norm:
                        for alias in ("text", "response", "answer", "content", "message"):
                            if alias in val and isinstance(val[alias], str):
                                norm["direct_text"] = val[alias]
                                break
                    if act == "SEARCH_L2" and "search_query" not in norm:
                        for alias in ("query", "keywords", "q"):
                            if alias in val and isinstance(val[alias], str):
                                norm["search_query"] = val[alias]
                                break
                elif isinstance(val, str):
                    if act == "SEARCH_L2":
                        norm["search_query"] = val
                    elif act == "DELEGATE":
                        norm["delegation_goal"] = val
                    else:
                        norm["direct_text"] = val
                return norm
    return data


def extract_clean_json_object(raw_text: str) -> dict:
    """Robustly extract & normalize a JSON object from LLM output."""
    cleaned = strip_think_tags(raw_text)
    fenced = _FENCED_JSON_RE.search(cleaned)
    if fenced:
        return coerce_decision_dict(json.loads(fenced.group(1)))

    start = cleaned.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in model output: {cleaned[:200]!r}")

    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return coerce_decision_dict(json.loads(cleaned[start : idx + 1]))

    return coerce_decision_dict(json.loads(cleaned[start:]))


def _http_post_json(
    url: str,
    payload: dict,
    api_key: str = "",
    timeout_sec: float = 30.0,
) -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


@dataclass
class OpenAICompatibleCoreAdapter:
    """Connects any OpenAI-compatible /v1/chat/completions endpoint as Tier-0 Core."""

    endpoint_url: str
    model_name: str = "default"
    api_key: str = ""
    timeout_sec: float = 30.0
    use_json_schema: bool = True
    disable_thinking_in_decide: bool = True
    repetition_penalty: float = 1.05
    supports_l2_state: bool = True
    has_hidden_l1_socket: bool = False
    prompt_echo_blocks: int = 0
    persona_registry: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PERSONA_MODS))
    active_tool_schemas: list[dict] = field(default_factory=list)
    _supports_vendor_ext: bool = True

    def register_persona(self, persona_id: str, instruction: str) -> None:
        self.persona_registry[persona_id] = instruction

    def _chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 256,
        require_json: bool = False,
        disable_thinking: bool = False,
    ) -> str:
        payload: dict = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self._supports_vendor_ext:
            if self.repetition_penalty > 1.0:
                payload["repetition_penalty"] = self.repetition_penalty
            if disable_thinking:
                payload["chat_template_kwargs"] = {"enable_thinking": False}

        if require_json and self.use_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": MICRO_DECISION_JSON_SCHEMA,
            }

        try:
            data = _http_post_json(self.endpoint_url, payload, api_key=self.api_key, timeout_sec=self.timeout_sec)
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 422):
                # Strip strict json_schema and/or vendor extensions gracefully and retry
                if require_json and self.use_json_schema and "response_format" in payload:
                    self.use_json_schema = False
                    payload.pop("response_format", None)
                else:
                    self._supports_vendor_ext = False
                    payload.pop("repetition_penalty", None)
                    payload.pop("chat_template_kwargs", None)
                try:
                    data = _http_post_json(
                        self.endpoint_url, payload, api_key=self.api_key, timeout_sec=self.timeout_sec
                    )
                except urllib.error.HTTPError as exc2:
                    if exc2.code in (400, 422):
                        self.use_json_schema = False
                        self._supports_vendor_ext = False
                        payload.pop("response_format", None)
                        payload.pop("repetition_penalty", None)
                        payload.pop("chat_template_kwargs", None)
                        data = _http_post_json(
                            self.endpoint_url, payload, api_key=self.api_key, timeout_sec=self.timeout_sec
                        )
                    else:
                        raise
            else:
                raise

        return str(data["choices"][0]["message"]["content"])

    def decide(
        self,
        user_query: str,
        engram_lookup: LookupResult,
        l2_evidence: list[SearchHit],
        persona_id: str,
        l2_searched: bool = False,
    ) -> MicroDecisionFrame:
        l1_status = (
            "NONE (zero_flag=true)"
            if engram_lookup.zero_flag
            else f"HIT ({engram_lookup.total_hits} probes across {engram_lookup.matched_mods})"
        )
        if l2_evidence:
            l2_block = "\n".join(
                f"- [{h.chunk_id} | {h.title}]: {h.content[:1150]}" for h in l2_evidence[:6]
            )
        elif l2_searched:
            l2_block = (
                "SEARCHED_EMPTY (0 matches found in mounted L2 Mods — do NOT output SEARCH_L2 again; "
                "either DELEGATE or state honestly in direct_text that local Mods do not contain this specification)"
            )
        else:
            l2_block = "NONE (not searched yet)"

        tools_hint = ""
        if self.active_tool_schemas:
            names = [t.get("name", "tool") for t in self.active_tool_schemas[:3]]
            tools_hint = f"\n[ACTIVE_MOD_TOOLS]: {', '.join(names)}"

        persona_rule = self.persona_registry.get(persona_id, DEFAULT_PERSONA_MODS["ja_natural_default"])
        user_block = (
            f"[L1_ENGRAM_SIGNAL]: {l1_status}\n"
            f"[L2_EVIDENCE]:\n{l2_block}{tools_hint}\n"
            f"[VOICE_RULE_IF_DIRECT_ANSWER]: {persona_rule}\n"
            f"[USER_QUERY]: {user_query}"
        )

        raw = self._chat_completion(
            messages=[
                {"role": "system", "content": _TRIAGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_block},
            ],
            temperature=0.0,
            max_tokens=256 if self.disable_thinking_in_decide else 384,
            require_json=True,
            disable_thinking=self.disable_thinking_in_decide,
        )
        try:
            parsed = extract_clean_json_object(raw)
            frame = MicroDecisionFrame.from_json(parsed)
            if frame.direct_text and contains_prompt_echo(frame.direct_text):
                self.prompt_echo_blocks += 1
                if frame.action == ActionType.ANSWER and l2_evidence:
                    return MicroDecisionFrame(
                        action=ActionType.ANSWER,
                        confidence=frame.confidence,
                        requires_grounding=frame.requires_grounding,
                        direct_text="",
                    )
                if frame.action == ActionType.ASK_USER:
                    return MicroDecisionFrame(
                        action=ActionType.ASK_USER,
                        confidence=frame.confidence,
                        requires_grounding=False,
                        direct_text="",
                    )
                return MicroDecisionFrame(
                    action=ActionType.ANSWER,
                    confidence=0.7,
                    requires_grounding=False,
                    direct_text="マウント済みの知識Mod内に該当する仕様・根拠が見つかりませんでした。",
                )
            return frame
        except Exception:
            if not l2_evidence and not l2_searched:
                return MicroDecisionFrame(action=ActionType.SEARCH_L2, search_query=user_query)
            # Never leak raw malformed JSON, empty truncated <think> fragments, or Prompt-Echo blocks to user
            safe_txt = strip_think_tags(raw)
            is_echo = contains_prompt_echo(safe_txt)
            if is_echo:
                self.prompt_echo_blocks += 1
            if (not safe_txt) or safe_txt.lstrip().startswith("{") or is_echo:
                if l2_evidence:
                    revoiced = self.synthesize_with_persona(
                        user_query=user_query,
                        structured_facts=[h.content for h in l2_evidence[:3]],
                        persona_id=persona_id,
                    )
                    return MicroDecisionFrame(action=ActionType.ANSWER, confidence=0.8, direct_text=revoiced)
                safe_txt = "マウント済みの知識Mod内に該当する仕様・根拠が見つかりませんでした。"
            return MicroDecisionFrame(action=ActionType.ANSWER, confidence=0.7, direct_text=safe_txt)

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        persona_rule = self.persona_registry.get(persona_id, DEFAULT_PERSONA_MODS["ja_natural_default"])
        facts_block = "\n".join(f"- {f}" for f in structured_facts if f)
        if mode == "PASSTHROUGH_ARTIFACT":
            sys_msg = (
                "You are the local Persona Voice layer of engram-kernel-ai. "
                "A large code/document artifact has already been delivered directly to the user. "
                f"Write a brief 1-2 sentence handoff summary following this voice rule: {persona_rule}"
            )
        else:
            sys_msg = (
                "You are the local Persona Voice layer of engram-kernel-ai. "
                "Answer the user accurately using ONLY the verified facts provided below. "
                "Do NOT echo [USER_QUERY] or [VERIFIED_FACTS] headers. "
                "CRITICAL: Never guess or fill in missing constants, magic headers, error codes, or numbers "
                "from outside [VERIFIED_FACTS]; if a requested value is absent from [VERIFIED_FACTS], "
                "explicitly state that it is not included in the retrieved local facts. "
                f"Follow this voice rule strictly: {persona_rule}"
            )

        raw = self._chat_completion(
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"[USER_QUERY]: {user_query}\n[VERIFIED_FACTS]:\n{facts_block}"},
            ],
            temperature=0.1,
            max_tokens=512,
            require_json=False,
            disable_thinking=self.disable_thinking_in_decide,
        )
        cleaned = strip_think_tags(raw)
        if contains_prompt_echo(cleaned):
            self.prompt_echo_blocks += 1
            return "マウント済みの知識Modの根拠から有効な応答を生成できませんでした（Prompt-Echo遮断）。"
        return cleaned


class OpenAIWorkerTransport:
    """1-Hop HTTP Worker Transport calling Tier 1-3 OpenAI-compatible endpoints."""

    def __init__(self, api_keys_by_agent: dict[str, str] | None = None, timeout_sec: float = 60.0) -> None:
        self.api_keys = api_keys_by_agent or {}
        self.timeout_sec = timeout_sec

    def __call__(self, card: AgentCapabilityCard, packet: DelegationRequestPacket) -> DelegationWorkerResponse:
        sys_prompt = (
            "You are a stateless specialist worker invoked via 1-hop delegation. "
            "Respond ONLY with a JSON object containing keys: "
            '{"key_points": ["..."], "warnings": ["..."], "summary": "...", "artifact_payload": null or "..."}.'
        )
        ctx_str = "\n".join(f"- {c}" for c in packet.distilled_context) or "None"
        con_str = "\n".join(f"- {c}" for c in packet.constraints) or "None"
        user_msg = (
            f"[REQUEST_ID]: {packet.request_id}\n"
            f"[MODE]: {packet.mode}\n"
            f"[GOAL]: {packet.goal}\n"
            f"[DISTILLED_CONTEXT]:\n{ctx_str}\n"
            f"[CONSTRAINTS]:\n{con_str}"
        )

        payload = {
            "model": card.agent_id,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.1,
            "max_tokens": 2048 if packet.mode == "PASSTHROUGH_ARTIFACT" else 768,
        }
        key = self.api_keys.get(card.agent_id, "")
        raw_resp = _http_post_json(card.endpoint, payload, api_key=key, timeout_sec=self.timeout_sec)
        content = strip_think_tags(str(raw_resp["choices"][0]["message"]["content"]))

        try:
            obj = extract_clean_json_object(content)
            return DelegationWorkerResponse(
                key_points=[str(x) for x in obj.get("key_points", [])],
                warnings=[str(x) for x in obj.get("warnings", [])],
                summary=str(obj.get("summary", "")),
                artifact_payload=(
                    str(obj["artifact_payload"]) if obj.get("artifact_payload") is not None else None
                ),
            )
        except Exception:
            if packet.mode == "PASSTHROUGH_ARTIFACT":
                return DelegationWorkerResponse(
                    key_points=[],
                    summary="外部ワーカーからの成果物を受領しました。",
                    artifact_payload=content,
                )
            return DelegationWorkerResponse(key_points=[content], summary=content[:160])


def make_http_health_probe(timeout_ms: int = 350):
    """Create a fast HTTP GET probe checking /health on worker cards."""
    timeout_s = max(0.05, timeout_ms / 1000.0)

    def _probe(card: AgentCapabilityCard) -> bool:
        if not card.endpoint.startswith(("http://", "https://")):
            return False
        base = card.endpoint.split("/v1/")[0]
        health_url = f"{base}/health"
        try:
            req = urllib.request.Request(health_url, method="GET")
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return 200 <= resp.status < 300
        except Exception:
            return False

    return _probe
