"""Agent Harness First-Line Triage Gateway Outer Shell (Stage-10 Track 10-A).

Strict Layer-0 Embedded Purity:
- Lives exclusively under `poc/poc_a_router/` (zero bytes touched in `poc/ek_core/`).
- Zero external frameworks or packages (Python stdlib + existing `poc_a_router` only).
- Protects multi-turn agent `tools` loops and large-context diffs via 0-token `< 0.5 ms`
  `HarnessPassthroughGuard` (`PASSTHROUGH_TOOL` / `PASSTHROUGH_COMPLEX`).
- Enforces bidirectional `Tier3PIIScrubber` on every outbound passthrough/escalation packet
  (irreversible secret redaction for API keys / Bearer / PEM + reversible `<LOCAL_PATH_N>`
  restoration across both `choices[*].message.content` and JSON-encoded
  `choices[*].message.tool_calls[*].function.arguments`).
- Provides 6-category `GatewayRoute` classification, OpenAI `stream: true` SSE encoding,
  diagnostic `X-EK-*` HTTP headers, and live Gateway ROI statistics.
"""

from __future__ import annotations

import copy
import json
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from .agent_matcher import (
    AgentCapabilityCard,
    AgentCardMatcher,
    DelegationRequirement,
    PrivacyLevel,
    RoutingPolicyProfile,
)
from .pii_scrubber import ScrubSession, Tier3PIIScrubber

VALID_TOOLS_TRIAGE_MODES: frozenset[str] = frozenset({"strict_passthrough", "qa_intercept", "local_first"})

_JA_ACTION_VERB_RE = re.compile(
    r"(?:"
    r"編集して|修正して|書き換えて|書き出して|作成して|作って(?:くれ|くだ|み)|"
    r"削除して|消して|上書きして|変更して|更新して|実装して|追加して|パッチを当て|リファクタ(?:リング)?して|"
    r"開いて|読んで|読み込んで|保存して|直して|書き込んで|"
    r"実行して|動かして|走らせて|ビルドして|コンパイルして|テストして|テストを(?:実行|回し|走らせ)|"
    r"インストールして|起動して|停止して|デプロイして|"
    r"コミットして|プッシュして|プルして|マージして|チェックアウトして|ブランチを(?:切|作成|変更)|"
    r"検索して|ググって|調べてきて|アクセスして|ダウンロードして|スクレイピングして|"
    r"一覧を(?:表示|出して|見せて)|中身を(?:見せて|確認して|表示して)|差分を(?:見て|確認して|出して)"
    r")"
)
_JA_PATH_ACTION_RE = re.compile(
    r"(?:[A-Za-z]:\\|/(?:home|etc|var|usr|opt|tmp|Users)/|\./|\b[A-Za-z0-9_.-]+\.(?:py|cs|md|json|yaml|yml|bat|ps1|sh|ts|js|cpp|h|txt|toml|cfg|ini)\b)"
    r"[^\n]{0,24}(?:を確認して|を見て|をチェックして|を開|を読|を編集|を修正|を直|を作成|を削除|を実行|を書き|に追加|を更新)"
)
_EN_GIT_OR_CLI_ACTION_RE = re.compile(
    r"\b(?:"
    r"git\s+(?:status|diff|log|commit|push|pull|add|checkout|branch|merge|rebase|stash|reset|clone)|"
    r"pytest\b|npm\s+(?:run|test|install|build)|pip\s+install|uv\s+(?:run|pip|sync)|"
    r"cargo\s+(?:test|build|run)|dotnet\s+(?:build|test|run)|"
    r"(?:run|execute)\s+(?:the\s+)?(?:tests?|command|script|shell|build|pytest|benchmark)|"
    r"(?:edit|modify|update|patch|refactor|fix|create|write|delete|remove|open|read|inspect)\s+(?:the\s+)?(?:file|code|script|config|repo|directory|folder|readme)|"
    r"(?:list|show)\s+(?:all\s+)?files|"
    r"(?:search|browse)\s+(?:the\s+)?(?:web|internet|online)|"
    r"fetch\s+https?://|curl\s+"
    r")",
    re.IGNORECASE,
)
_EN_IMPERATIVE_LEAD_RE = re.compile(
    r"^\s*(?:please\s+|can you\s+|could you\s+)?(?:edit|modify|write|create|delete|remove|rm|patch|refactor|implement|run|execute|build|install|commit|push|pull|open|read|browse|fetch|download)\b",
    re.IGNORECASE,
)


def is_action_or_mutation_query(text: str) -> bool:
    """0-token (<0.1 ms) detector for file/command/git/web execution or mutation requests."""
    s = (text or "").strip()
    if not s:
        return True
    if _JA_ACTION_VERB_RE.search(s):
        return True
    if _JA_PATH_ACTION_RE.search(s):
        return True
    if _EN_GIT_OR_CLI_ACTION_RE.search(s):
        return True
    if _EN_IMPERATIVE_LEAD_RE.search(s):
        return True
    return False


class GatewayRoute(str, Enum):
    """Canonical first-line triage route labels emitted in ek_meta and X-EK-Route."""

    LOCAL_DIRECT = "LOCAL_DIRECT"
    SHELF_RECALLED = "SHELF_RECALLED"
    CRYSTALLIZED_HIT = "CRYSTALLIZED_HIT"
    ROLEPLAY_WORLD = "ROLEPLAY_WORLD"
    LOCAL_TOOL_CALL = "LOCAL_TOOL_CALL"
    LOCAL_ASK_USER = "LOCAL_ASK_USER"
    DELEGATED_UPSTREAM = "DELEGATED_UPSTREAM"
    PASSTHROUGH_TOOL = "PASSTHROUGH_TOOL"
    PASSTHROUGH_COMPLEX = "PASSTHROUGH_COMPLEX"
    FAILSAFE_ABSTAIN = "FAILSAFE_ABSTAIN"
    CAPABILITY_ABSTAIN = "CAPABILITY_ABSTAIN"


LOCAL_OFFLOAD_ROUTES: frozenset[GatewayRoute] = frozenset(
    {
        GatewayRoute.LOCAL_DIRECT,
        GatewayRoute.SHELF_RECALLED,
        GatewayRoute.CRYSTALLIZED_HIT,
        GatewayRoute.ROLEPLAY_WORLD,
        GatewayRoute.LOCAL_TOOL_CALL,
        GatewayRoute.LOCAL_ASK_USER,
    }
)

UPSTREAM_CALLED_ROUTES: frozenset[GatewayRoute] = frozenset(
    {
        GatewayRoute.DELEGATED_UPSTREAM,
        GatewayRoute.PASSTHROUGH_TOOL,
        GatewayRoute.PASSTHROUGH_COMPLEX,
    }
)

_ABSTENTION_CUES: tuple[str, ...] = (
    "該当する仕様",
    "該当仕様が存在しない",
    "ローカル知識",
    "マウント済みの知識",
    "根拠が見つかりませんでした",
    "根拠が存在しない",
    "回答を控えます",
    "記載されていません",
    "含まれていません",
    "確認できません",
    "情報がありません",
    "仕様が見つかりません",
    "利用可能な外部ワーカー",
    "一時的に利用不能",
    "能力外辞退",
    "精度保証範囲を超える",
    "推測による誤答を防ぐ",
    "not found in local",
    "no local evidence",
    "not defined in mounted",
    "cannot verify",
    "absent from local",
)


def is_abstention_answer(text: str) -> bool:
    """Detect honest epistemic abstention / missing-evidence local responses."""
    s = (text or "").strip().lower()
    if not s:
        return True
    return any(cue in s for cue in _ABSTENTION_CUES)


def extract_message_text(content: Any) -> str:
    """Flatten OpenAI string or content-part array into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("text", None):
                txt = item.get("text")
                if isinstance(txt, str) and txt:
                    parts.append(txt)
            elif isinstance(item, str) and item:
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def compute_messages_char_count(messages: Any) -> int:
    """Compute total character volume across all messages (including tool call arguments)."""
    if not isinstance(messages, list):
        return 0
    total = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        total += len(extract_message_text(msg.get("content")))
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if isinstance(tc, dict):
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        total += len(str(fn.get("name") or ""))
                        total += len(str(fn.get("arguments") or ""))
        fc = msg.get("function_call")
        if isinstance(fc, dict):
            total += len(str(fc.get("name") or ""))
            total += len(str(fc.get("arguments") or ""))
    return total


def has_multimodal_image_input(messages: Any) -> bool:
    """Detect whether OpenAI `messages` contains any `image_url` / `input_image` content part."""
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and str(item.get("type", "")).lower() in (
                    "image_url",
                    "input_image",
                    "image",
                ):
                    return True
    return False


def extract_last_user_query(messages: Any) -> str:
    """Extract the most recent non-empty user message text (returns '' if only tool/system messages)."""
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "user":
            txt = extract_message_text(msg.get("content")).strip()
            if txt:
                return txt
    return ""


@dataclass
class GatewayConfig:
    """Live configuration for the Agent Harness First-Line Triage Gateway."""

    upstream_url: str | None = None
    upstream_model: str = "upstream-default"
    upstream_tier: int = 3
    upstream_api_key: str = ""
    force_pii_scrub: bool = False
    passthrough_char_threshold: int = 3200
    upstream_timeout_sec: float = 60.0
    direct_delegate: bool = False
    tools_triage_mode: str = "strict_passthrough"

    @property
    def upstream_configured(self) -> bool:
        return bool(self.upstream_url and self.upstream_url.strip())

    @property
    def should_scrub_pii(self) -> bool:
        return bool(self.force_pii_scrub or int(self.upstream_tier) >= 3)

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "upstream_configured": self.upstream_configured,
            "upstream_url": self.upstream_url,
            "upstream_model": self.upstream_model,
            "upstream_tier": int(self.upstream_tier),
            "force_pii_scrub": bool(self.force_pii_scrub),
            "pii_scrub_active": self.should_scrub_pii,
            "passthrough_char_threshold": int(self.passthrough_char_threshold),
            "upstream_timeout_sec": float(self.upstream_timeout_sec),
            "direct_delegate": bool(self.direct_delegate),
            "tools_triage_mode": str(self.tools_triage_mode),
        }


@dataclass(frozen=True)
class PassthroughDecision:
    should_passthrough: bool
    route: GatewayRoute | None
    reason: str
    total_message_chars: int
    inspect_ms: float
    qa_intercept_tools_attached: bool = False
    local_first_mode: str = ""  # "" | "local_tool_candidate" | "synthesize_tool_result"


class HarnessPassthroughGuard:
    """0-token `< 0.5 ms` structural guard protecting agent `tools` loops and large diffs."""

    @staticmethod
    def _has_tail_tool_continuation(messages: Any) -> bool:
        """Detect active tool execution loop at the tail of `messages`."""
        if not isinstance(messages, list) or not messages:
            return False

        # Find the most recent user message index
        last_user_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            m = messages[idx]
            if isinstance(m, dict) and str(m.get("role", "")).lower() == "user":
                last_user_idx = idx
                break

        # If there is no user message or any message at/after the last user is a tool turn / tool_call
        tail_start = max(0, last_user_idx)
        for idx in range(tail_start, len(messages)):
            m = messages[idx]
            if not isinstance(m, dict):
                continue
            role = str(m.get("role", "")).lower()
            if role in ("tool", "function"):
                return True
            tcs = m.get("tool_calls")
            if isinstance(tcs, list) and len(tcs) > 0:
                return True
            if m.get("function_call"):
                return True

        # Also check the immediately preceding message before the latest user message
        if last_user_idx > 0:
            prev = messages[last_user_idx - 1]
            if isinstance(prev, dict):
                prev_role = str(prev.get("role", "")).lower()
                if prev_role in ("tool", "function"):
                    return True
                prev_tcs = prev.get("tool_calls")
                if isinstance(prev_tcs, list) and len(prev_tcs) > 0:
                    return True
                if prev.get("function_call"):
                    return True
        return False

    @staticmethod
    def inspect(
        payload: dict[str, Any],
        *,
        char_threshold: int = 3200,
        has_clear_local_l1_hit: Callable[[str], bool] | None = None,
        tools_triage_mode: str = "strict_passthrough",
    ) -> PassthroughDecision:
        t0 = time.perf_counter()
        messages = payload.get("messages")
        total_chars = compute_messages_char_count(messages)
        mode = str(tools_triage_mode or "strict_passthrough").strip().lower()

        # 1. PASSTHROUGH_TOOL: protect OpenAI tool-calling loops & multi-turn tool continuations
        tools = payload.get("tools")
        functions = payload.get("functions")
        tool_choice = payload.get("tool_choice")
        has_tools_schema = (isinstance(tools, list) and len(tools) > 0) or (
            isinstance(functions, list) and len(functions) > 0
        )
        has_active_tool_choice = (
            tool_choice is not None
            and not (isinstance(tool_choice, str) and tool_choice.strip().lower() == "none")
        )
        has_forced_tool_choice = isinstance(tool_choice, dict) or (
            isinstance(tool_choice, str) and tool_choice.strip().lower() in ("required", "any")
        )
        has_tool_history = False
        if isinstance(messages, list):
            for msg in messages:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", "")).lower()
                if role in ("tool", "function"):
                    has_tool_history = True
                    break
                tcs = msg.get("tool_calls")
                if isinstance(tcs, list) and len(tcs) > 0:
                    has_tool_history = True
                    break
                if msg.get("function_call"):
                    has_tool_history = True
                    break

        if mode == "local_first" and (has_tools_schema or has_active_tool_choice or has_tool_history):
            tools_count = len(tools) if isinstance(tools, list) else (len(functions) if isinstance(functions, list) else 0)
            # Check if tail is a completed role="tool" output eligible for local 1.7B synthesis
            tail_tool_chars = 0
            has_tail_tool_output = False
            if isinstance(messages, list) and messages:
                idx_t = len(messages) - 1
                while idx_t >= 0 and isinstance(messages[idx_t], dict) and str(messages[idx_t].get("role", "")).lower() in ("tool", "function"):
                    has_tail_tool_output = True
                    tail_tool_chars += len(extract_message_text(messages[idx_t].get("content")))
                    idx_t -= 1
            if has_tail_tool_output:
                if tail_tool_chars <= 2400 and (char_threshold <= 0 or total_chars <= max(char_threshold, 4096)):
                    return PassthroughDecision(
                        should_passthrough=False,
                        route=None,
                        reason="local_first_tail_tool_synthesis",
                        total_message_chars=total_chars,
                        inspect_ms=(time.perf_counter() - t0) * 1000.0,
                        local_first_mode="synthesize_tool_result",
                    )
                return PassthroughDecision(
                    should_passthrough=True,
                    route=GatewayRoute.PASSTHROUGH_TOOL,
                    reason=f"local_first_tail_tool_chars({tail_tool_chars})>2400",
                    total_message_chars=total_chars,
                    inspect_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if tools_count > 8:
                return PassthroughDecision(
                    should_passthrough=True,
                    route=GatewayRoute.PASSTHROUGH_TOOL,
                    reason=f"local_first_tools_count({tools_count})>8",
                    total_message_chars=total_chars,
                    inspect_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if char_threshold > 0 and total_chars > char_threshold:
                return PassthroughDecision(
                    should_passthrough=True,
                    route=GatewayRoute.PASSTHROUGH_TOOL,
                    reason=f"local_first_chars({total_chars})>threshold({char_threshold})",
                    total_message_chars=total_chars,
                    inspect_ms=(time.perf_counter() - t0) * 1000.0,
                )
            return PassthroughDecision(
                should_passthrough=False,
                route=None,
                reason="local_first_candidate",
                total_message_chars=total_chars,
                inspect_ms=(time.perf_counter() - t0) * 1000.0,
                local_first_mode="local_tool_candidate",
            )

        if mode == "qa_intercept" and (has_tools_schema or has_active_tool_choice or has_tool_history):
            # Strict protection conditions -> immediate 0-token PASSTHROUGH_TOOL
            if HarnessPassthroughGuard._has_tail_tool_continuation(messages):
                return PassthroughDecision(
                    should_passthrough=True,
                    route=GatewayRoute.PASSTHROUGH_TOOL,
                    reason="qa_intercept_tail_tool_continuation",
                    total_message_chars=total_chars,
                    inspect_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if has_forced_tool_choice:
                return PassthroughDecision(
                    should_passthrough=True,
                    route=GatewayRoute.PASSTHROUGH_TOOL,
                    reason="qa_intercept_forced_tool_choice",
                    total_message_chars=total_chars,
                    inspect_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if char_threshold > 0 and total_chars > char_threshold:
                return PassthroughDecision(
                    should_passthrough=True,
                    route=GatewayRoute.PASSTHROUGH_TOOL,
                    reason=f"qa_intercept_chars({total_chars})>threshold({char_threshold})",
                    total_message_chars=total_chars,
                    inspect_ms=(time.perf_counter() - t0) * 1000.0,
                )
            last_user = extract_last_user_query(messages)
            if (not last_user) or is_action_or_mutation_query(last_user):
                return PassthroughDecision(
                    should_passthrough=True,
                    route=GatewayRoute.PASSTHROUGH_TOOL,
                    reason="qa_intercept_action_query",
                    total_message_chars=total_chars,
                    inspect_ms=(time.perf_counter() - t0) * 1000.0,
                )
            # Pure knowledge/spec QA turn with ambient tools schema -> eligible for high-confidence
            # local QA intercept (falls back seamlessly to PASSTHROUGH_TOOL if ungrounded/abstained).
            return PassthroughDecision(
                should_passthrough=False,
                route=None,
                reason="qa_intercept_candidate",
                total_message_chars=total_chars,
                inspect_ms=(time.perf_counter() - t0) * 1000.0,
                qa_intercept_tools_attached=True,
            )

        if has_tools_schema or has_active_tool_choice or has_tool_history:
            reason_parts = []
            if has_tools_schema:
                reason_parts.append("tools_schema")
            if has_active_tool_choice:
                reason_parts.append("tool_choice")
            if has_tool_history:
                reason_parts.append("tool_history")
            return PassthroughDecision(
                should_passthrough=True,
                route=GatewayRoute.PASSTHROUGH_TOOL,
                reason="+".join(reason_parts),
                total_message_chars=total_chars,
                inspect_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # 2. PASSTHROUGH_COMPLEX: protect large multi-file diffs / long contexts beyond 2K NPU bucket
        if char_threshold > 0 and total_chars > char_threshold:
            last_user = extract_last_user_query(messages)
            clear_l1 = False
            if has_clear_local_l1_hit is not None and last_user:
                try:
                    clear_l1 = bool(has_clear_local_l1_hit(last_user))
                except Exception:
                    clear_l1 = False
            if not clear_l1:
                return PassthroughDecision(
                    should_passthrough=True,
                    route=GatewayRoute.PASSTHROUGH_COMPLEX,
                    reason=f"chars({total_chars})>threshold({char_threshold})_no_l1_hit",
                    total_message_chars=total_chars,
                    inspect_ms=(time.perf_counter() - t0) * 1000.0,
                )

        return PassthroughDecision(
            should_passthrough=False,
            route=None,
            reason="local_triage_eligible",
            total_message_chars=total_chars,
            inspect_ms=(time.perf_counter() - t0) * 1000.0,
        )


def _scrub_json_obj_recursive(obj: Any, scrubber: Tier3PIIScrubber, sess: ScrubSession) -> Any:
    if isinstance(obj, str):
        s_out, _ = scrubber.scrub_text(obj, sess)
        return s_out
    if isinstance(obj, list):
        return [_scrub_json_obj_recursive(x, scrubber, sess) for x in obj]
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            new_k = scrubber.scrub_text(k, sess)[0] if isinstance(k, str) else k
            out[new_k] = _scrub_json_obj_recursive(v, scrubber, sess)
        return out
    return obj


def _scrub_json_string(raw_str: str, scrubber: Tier3PIIScrubber, sess: ScrubSession) -> str:
    if not raw_str:
        return raw_str
    try:
        parsed = json.loads(raw_str)
        scrubbed_obj = _scrub_json_obj_recursive(parsed, scrubber, sess)
        return json.dumps(scrubbed_obj, ensure_ascii=False)
    except Exception:
        s_out, _ = scrubber.scrub_text(raw_str, sess)
        return s_out


def _restore_json_obj_recursive(obj: Any, sess: ScrubSession) -> Any:
    if isinstance(obj, str):
        return sess.restore_safe(obj)
    if isinstance(obj, list):
        return [_restore_json_obj_recursive(x, sess) for x in obj]
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            new_k = sess.restore_safe(k) if isinstance(k, str) else k
            out[new_k] = _restore_json_obj_recursive(v, sess)
        return out
    return obj


def restore_json_arguments_string(raw_args: str, sess: ScrubSession) -> str:
    """Restore `<LOCAL_PATH_N>` inside JSON-encoded tool_calls arguments without breaking escaping."""
    if not raw_args or not sess.reversible_map:
        return raw_args
    try:
        parsed = json.loads(raw_args)
        restored_obj = _restore_json_obj_recursive(parsed, sess)
        return json.dumps(restored_obj, ensure_ascii=False)
    except Exception:
        # Fallback for partial/non-JSON strings: JSON-escape Windows backslashes before replacing
        out = raw_args
        for placeholder, original in sess.reversible_map.items():
            escaped = json.dumps(original, ensure_ascii=False)[1:-1]
            out = out.replace(placeholder, escaped)
        return out


def scrub_openai_payload(
    payload: dict[str, Any],
    scrubber: Tier3PIIScrubber | None = None,
) -> tuple[dict[str, Any], ScrubSession]:
    """Deep-copy and PII-scrub an outbound OpenAI chat/completions payload (preserving tools schema)."""
    active_scrubber = scrubber if scrubber is not None else Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")
    sess = ScrubSession()
    out = copy.deepcopy(payload)
    # Strip internal gateway-only keys before forwarding upstream
    for internal_key in ("persona", "profile", "ek_allow_upstream"):
        out.pop(internal_key, None)

    messages = out.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"], sess = active_scrubber.scrub_text(content, sess)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        item["text"], sess = active_scrubber.scrub_text(item["text"], sess)

            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                        fn = tc["function"]
                        if isinstance(fn.get("arguments"), str):
                            fn["arguments"] = _scrub_json_string(fn["arguments"], active_scrubber, sess)

            func_call = msg.get("function_call")
            if isinstance(func_call, dict) and isinstance(func_call.get("arguments"), str):
                func_call["arguments"] = _scrub_json_string(func_call["arguments"], active_scrubber, sess)

    return out, sess


def restore_openai_response(resp: dict[str, Any], sess: ScrubSession | None) -> dict[str, Any]:
    """Bidirectionally restore safe local paths in both message content and tool_calls arguments."""
    if sess is None or not sess.reversible_map:
        return resp
    out = copy.deepcopy(resp)
    choices = out.get("choices")
    if isinstance(choices, list):
        for ch in choices:
            if not isinstance(ch, dict):
                continue
            msg = ch.get("message")
            if not isinstance(msg, dict):
                continue
            if isinstance(msg.get("content"), str):
                msg["content"] = sess.restore_safe(msg["content"])
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                        fn = tc["function"]
                        if isinstance(fn.get("arguments"), str):
                            fn["arguments"] = restore_json_arguments_string(fn["arguments"], sess)
            func_call = msg.get("function_call")
            if isinstance(func_call, dict) and isinstance(func_call.get("arguments"), str):
                func_call["arguments"] = restore_json_arguments_string(func_call["arguments"], sess)
    return out


def build_failsafe_abstain_response(
    *,
    model_id: str,
    reason_text: str,
    ek_meta: dict[str, Any],
) -> dict[str, Any]:
    """Construct a zero-fabrication, non-hanging OpenAI-compatible fail-safe response."""
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": reason_text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "ek_meta": ek_meta,
    }


def resolve_upstream_target_from_matcher(
    *,
    matcher: AgentCardMatcher | None,
    delegation_req: DelegationRequirement | None,
    policy: RoutingPolicyProfile | None,
    fallback_config: GatewayConfig,
) -> tuple[GatewayConfig, AgentCapabilityCard | None]:
    """Dynamically resolve a matched worker's endpoint/tier/privacy via `AgentCardMatcher`.

    Preserves 100% backward compatibility when `matcher` is None or holds no matching cards
    and only legacy single `GatewayConfig.upstream_url` is configured.
    """
    if matcher is None or not matcher.cards:
        return fallback_config, None
    req = delegation_req or DelegationRequirement(domain="general")
    pol = policy or RoutingPolicyProfile()
    matched = matcher.select_best(req, policy=pol)
    if matched is None:
        return fallback_config, None
    card = matched.card
    resolved_endpoint = (card.endpoint or "").strip() or (fallback_config.upstream_url or "")
    resolved_cfg = GatewayConfig(
        upstream_url=resolved_endpoint or None,
        upstream_model=card.agent_id,
        upstream_tier=int(card.tier),
        upstream_api_key=fallback_config.upstream_api_key,
        force_pii_scrub=bool(fallback_config.force_pii_scrub or matched.requires_pii_scrub),
        passthrough_char_threshold=fallback_config.passthrough_char_threshold,
        upstream_timeout_sec=fallback_config.upstream_timeout_sec,
        direct_delegate=fallback_config.direct_delegate,
        tools_triage_mode=fallback_config.tools_triage_mode,
    )
    return resolved_cfg, card


def forward_passthrough_to_upstream(
    *,
    payload: dict[str, Any],
    config: GatewayConfig,
    guard_decision: PassthroughDecision,
    model_id: str,
    profile_name: str,
    persona_id: str,
    allow_upstream: bool = True,
    matcher: AgentCardMatcher | None = None,
    delegation_req: DelegationRequirement | None = None,
    policy: RoutingPolicyProfile | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute 1-hop scrubbed passthrough to upstream worker (or instant fail-safe degradation)."""
    t0 = time.perf_counter()
    target_route = guard_decision.route or GatewayRoute.PASSTHROUGH_TOOL
    effective_cfg, resolved_card = resolve_upstream_target_from_matcher(
        matcher=matcher,
        delegation_req=delegation_req,
        policy=policy,
        fallback_config=config,
    )
    config = effective_cfg

    if (not allow_upstream) or (not config.upstream_configured):
        wall_ms = (time.perf_counter() - t0) * 1000.0
        reason = (
            "上位ワーカーへの通信がオフラインポリシーにより禁止されているため、複雑なツール/長文要求のローカル推測を控え安全に縮退応答しました。"
            if not allow_upstream
            else "上位ワーカー (--upstream-url) が未設定のため、未検証のツール実行・長文推測を行わず安全に縮退応答しました。"
        )
        ek_meta = {
            "action": "ABSTAIN",
            "gateway_route": GatewayRoute.FAILSAFE_ABSTAIN.value,
            "passthrough_reason": guard_decision.reason,
            "guard_inspect_ms": round(guard_decision.inspect_ms, 3),
            "fsm_steps": 0,
            "l1_engram_hits": 0,
            "l2_chunks_used": [],
            "used_verified_l2_cache": False,
            "verified_and_cached": False,
            "pii_scrubbed": False,
            "redacted_secret_count": 0,
            "epistemic_guardrail_triggered": True,
            "delegated_worker_id": None,
            "upstream_called": False,
            "upstream_status": None,
            "upstream_error": "upstream_disabled_or_unconfigured",
            "degraded": True,
            "direct_artifact": None,
            "turn_wall_ms": round(wall_ms, 2),
            "ttft_ms": 0.0,
            "tpot_ms": 0.0,
            "throughput_tok_s": 0.0,
            "tokens_generated": 0,
            "profile": profile_name,
            "persona": persona_id,
            "l2_auto_prefetched": False,
            "auto_recalled_mods": [],
            "evicted_auto_mods": [],
            "shelf_lookup_ms": 0.0,
            "auto_recall_enabled": False,
        }
        return build_failsafe_abstain_response(model_id=model_id, reason_text=reason, ek_meta=ek_meta), ek_meta

    scrubber = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")
    scrub_sess: ScrubSession | None = None
    if config.should_scrub_pii:
        outbound, scrub_sess = scrub_openai_payload(payload, scrubber)
    else:
        outbound = copy.deepcopy(payload)
        for internal_key in ("persona", "profile", "ek_allow_upstream"):
            outbound.pop(internal_key, None)

    outbound["model"] = config.upstream_model or str(payload.get("model") or model_id)
    # Always collect full upstream JSON so bidirectional tool_calls path restoration is atomic;
    # if the caller requested stream=True, the gateway streams standard SSE chunks back cleanly.
    outbound["stream"] = False

    req_bytes = json.dumps(outbound, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if config.upstream_api_key:
        headers["Authorization"] = f"Bearer {config.upstream_api_key}"

    req = urllib.request.Request(
        str(config.upstream_url),
        data=req_bytes,
        headers=headers,
        method="POST",
    )

    pii_scrubbed = bool(config.should_scrub_pii)
    redacted_secrets = int(scrub_sess.redacted_secret_count) if scrub_sess is not None else 0
    restored_paths_count = len(scrub_sess.reversible_map) if scrub_sess is not None else 0

    try:
        with urllib.request.urlopen(req, timeout=float(config.upstream_timeout_sec)) as resp:
            raw_body = resp.read().decode("utf-8", errors="replace")
            upstream_status = int(resp.status)
        parsed = json.loads(raw_body)
        if not isinstance(parsed, dict) or not isinstance(parsed.get("choices"), list):
            raise ValueError("Malformed upstream OpenAI response: missing 'choices'")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:240]
        wall_ms = (time.perf_counter() - t0) * 1000.0
        ek_meta = {
            "action": "ABSTAIN",
            "gateway_route": GatewayRoute.FAILSAFE_ABSTAIN.value,
            "passthrough_reason": guard_decision.reason,
            "guard_inspect_ms": round(guard_decision.inspect_ms, 3),
            "fsm_steps": 0,
            "l1_engram_hits": 0,
            "l2_chunks_used": [],
            "used_verified_l2_cache": False,
            "verified_and_cached": False,
            "pii_scrubbed": pii_scrubbed,
            "redacted_secret_count": redacted_secrets,
            "epistemic_guardrail_triggered": True,
            "delegated_worker_id": None,
            "upstream_called": True,
            "upstream_status": int(exc.code),
            "upstream_error": f"HTTP {exc.code}: {err_body}",
            "degraded": True,
            "direct_artifact": None,
            "turn_wall_ms": round(wall_ms, 2),
            "ttft_ms": 0.0,
            "tpot_ms": 0.0,
            "throughput_tok_s": 0.0,
            "tokens_generated": 0,
            "profile": profile_name,
            "persona": persona_id,
            "l2_auto_prefetched": False,
            "auto_recalled_mods": [],
            "evicted_auto_mods": [],
            "shelf_lookup_ms": 0.0,
            "auto_recall_enabled": False,
        }
        msg = (
            f"上位ワーカーが一時的に利用不能（HTTP {exc.code}）のため、透過委任を中断し安全に縮退応答しました。"
            "未検証のツール呼び出しや推測回答は生成しません。"
        )
        return build_failsafe_abstain_response(model_id=model_id, reason_text=msg, ek_meta=ek_meta), ek_meta
    except Exception as exc:
        wall_ms = (time.perf_counter() - t0) * 1000.0
        ek_meta = {
            "action": "ABSTAIN",
            "gateway_route": GatewayRoute.FAILSAFE_ABSTAIN.value,
            "passthrough_reason": guard_decision.reason,
            "guard_inspect_ms": round(guard_decision.inspect_ms, 3),
            "fsm_steps": 0,
            "l1_engram_hits": 0,
            "l2_chunks_used": [],
            "used_verified_l2_cache": False,
            "verified_and_cached": False,
            "pii_scrubbed": pii_scrubbed,
            "redacted_secret_count": redacted_secrets,
            "epistemic_guardrail_triggered": True,
            "delegated_worker_id": None,
            "upstream_called": True,
            "upstream_status": 503,
            "upstream_error": f"{type(exc).__name__}: {exc}",
            "degraded": True,
            "direct_artifact": None,
            "turn_wall_ms": round(wall_ms, 2),
            "ttft_ms": 0.0,
            "tpot_ms": 0.0,
            "throughput_tok_s": 0.0,
            "tokens_generated": 0,
            "profile": profile_name,
            "persona": persona_id,
            "l2_auto_prefetched": False,
            "auto_recalled_mods": [],
            "evicted_auto_mods": [],
            "shelf_lookup_ms": 0.0,
            "auto_recall_enabled": False,
        }
        msg = (
            f"上位ワーカーへ接続できませんでした（{type(exc).__name__}）。"
            "未検証のツール呼び出しや推測回答を避け安全に縮退応答しました。"
        )
        return build_failsafe_abstain_response(model_id=model_id, reason_text=msg, ek_meta=ek_meta), ek_meta

    restored = restore_openai_response(parsed, scrub_sess)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    usage = restored.get("usage") if isinstance(restored.get("usage"), dict) else {}
    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_toks = int(usage.get("prompt_tokens") or 0)

    ek_meta = {
        "action": "PASSTHROUGH",
        "gateway_route": target_route.value,
        "passthrough_reason": guard_decision.reason,
        "guard_inspect_ms": round(guard_decision.inspect_ms, 3),
        "fsm_steps": 0,
        "l1_engram_hits": 0,
        "l2_chunks_used": [],
        "used_verified_l2_cache": False,
        "verified_and_cached": False,
        "pii_scrubbed": pii_scrubbed,
        "redacted_secret_count": redacted_secrets,
        "restored_local_paths": restored_paths_count,
        "epistemic_guardrail_triggered": False,
        "delegated_worker_id": config.upstream_model,
        "upstream_called": True,
        "upstream_status": upstream_status,
        "upstream_error": None,
        "degraded": False,
        "direct_artifact": None,
        "turn_wall_ms": round(wall_ms, 2),
        "ttft_ms": round(wall_ms, 2),
        "tpot_ms": 0.0,
        "throughput_tok_s": round(comp_toks / max(wall_ms / 1000.0, 1e-3), 2) if comp_toks > 0 else 0.0,
        "tokens_generated": comp_toks,
        "upstream_prompt_tokens": prompt_toks,
        "upstream_completion_tokens": comp_toks,
        "profile": profile_name,
        "persona": persona_id,
        "l2_auto_prefetched": False,
        "auto_recalled_mods": [],
        "evicted_auto_mods": [],
        "shelf_lookup_ms": 0.0,
        "auto_recall_enabled": False,
    }
    restored["ek_meta"] = ek_meta
    return restored, ek_meta


def build_gateway_headers(ek_meta: dict[str, Any] | None) -> dict[str, str]:
    """Build standard diagnostic X-EK-* HTTP response headers from ek_meta."""
    meta = ek_meta if isinstance(ek_meta, dict) else {}
    recalled = meta.get("auto_recalled_mods") or []
    recalled_csv = ",".join(str(m) for m in recalled if m)
    return {
        "X-EK-Route": str(meta.get("gateway_route") or GatewayRoute.LOCAL_DIRECT.value),
        "X-EK-Recalled-Mods": recalled_csv,
        "X-EK-PII-Scrubbed": "true" if bool(meta.get("pii_scrubbed", False)) else "false",
        "X-EK-Upstream-Called": "true" if bool(meta.get("upstream_called", False)) else "false",
    }


def encode_openai_sse_chunks(chat_resp: dict[str, Any], *, chunk_chars: int = 64) -> list[bytes]:
    """Encode an OpenAI chat.completion payload into spec-compliant `text/event-stream` chunks."""
    cmpl_id = str(chat_resp.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}")
    created = int(chat_resp.get("created") or time.time())
    model = str(chat_resp.get("model") or "ek-1.5b-resident")
    choices = chat_resp.get("choices") or []
    ch0 = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = ch0.get("message") if isinstance(ch0.get("message"), dict) else {}
    content = msg.get("content")
    tool_calls = msg.get("tool_calls")
    finish_reason = str(ch0.get("finish_reason") or ("tool_calls" if tool_calls else "stop"))
    ek_meta = chat_resp.get("ek_meta")

    frames: list[bytes] = []

    def _emit(delta: dict[str, Any], fin: str | None = None, *, include_meta: bool = False) -> None:
        obj: dict[str, Any] = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": fin,
                }
            ],
        }
        if include_meta and isinstance(ek_meta, dict):
            obj["ek_meta"] = ek_meta
        frames.append(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))

    if isinstance(tool_calls, list) and tool_calls:
        # Initial role + optional content + tool_calls delta chunks following OpenAI SSE spec
        indexed_tcs: list[dict[str, Any]] = []
        for idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            indexed_tcs.append(
                {
                    "index": int(tc.get("index", idx)),
                    "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:10]}"),
                    "type": str(tc.get("type") or "function"),
                    "function": {
                        "name": str(fn.get("name") or ""),
                        "arguments": str(fn.get("arguments") or ""),
                    },
                }
            )
        _emit({"role": "assistant", "content": content if isinstance(content, str) and content else None, "tool_calls": indexed_tcs}, None)
        _emit({}, finish_reason or "tool_calls", include_meta=True)
    else:
        text = str(content or "")
        _emit({"role": "assistant", "content": ""}, None)
        step = max(8, int(chunk_chars))
        for pos in range(0, len(text), step):
            _emit({"content": text[pos : pos + step]}, None)
        _emit({}, finish_reason or "stop", include_meta=True)

    frames.append(b"data: [DONE]\n\n")
    return frames


@dataclass
class GatewayROIStats:
    """Thread-safe (caller-locked) live ROI metrics for the First-Line Triage Gateway."""

    total_turns: int = 0
    route_counts: dict[str, int] = field(
        default_factory=lambda: {r.value: 0 for r in GatewayRoute}
    )
    local_offload_turns: int = 0
    upstream_called_turns: int = 0
    avoided_upstream_calls: int = 0
    estimated_saved_tokens: int = 0
    pii_scrub_events: int = 0
    redacted_secrets_total: int = 0
    crystallized_hits: int = 0
    shelf_recalled_hits: int = 0
    failsafe_abstains: int = 0
    capability_abstains: int = 0
    local_tool_calls: int = 0
    local_ask_users: int = 0
    passthrough_tool_turns: int = 0
    passthrough_complex_turns: int = 0

    def reset(self) -> None:
        self.total_turns = 0
        self.route_counts = {r.value: 0 for r in GatewayRoute}
        self.local_offload_turns = 0
        self.upstream_called_turns = 0
        self.avoided_upstream_calls = 0
        self.estimated_saved_tokens = 0
        self.pii_scrub_events = 0
        self.redacted_secrets_total = 0
        self.crystallized_hits = 0
        self.shelf_recalled_hits = 0
        self.failsafe_abstains = 0
        self.capability_abstains = 0
        self.local_tool_calls = 0
        self.local_ask_users = 0
        self.passthrough_tool_turns = 0
        self.passthrough_complex_turns = 0

    def record(
        self,
        *,
        route: GatewayRoute,
        upstream_called: bool,
        pii_scrubbed: bool,
        redacted_secret_count: int,
        query_chars: int,
        answer_chars: int,
        tokens_generated: int,
    ) -> None:
        self.total_turns += 1
        self.route_counts[route.value] = self.route_counts.get(route.value, 0) + 1

        if route in LOCAL_OFFLOAD_ROUTES:
            self.local_offload_turns += 1
            self.avoided_upstream_calls += 1
            # Conservative estimate of upstream harness tokens avoided (system/tool framing + prompt + completion)
            est_prompt = max(120, int(query_chars * 0.75) + 280)
            est_comp = max(int(tokens_generated), int(answer_chars * 0.75), 64)
            self.estimated_saved_tokens += est_prompt + est_comp

        if upstream_called:
            self.upstream_called_turns += 1
        if pii_scrubbed:
            self.pii_scrub_events += 1
        self.redacted_secrets_total += max(0, int(redacted_secret_count))

        if route == GatewayRoute.CRYSTALLIZED_HIT:
            self.crystallized_hits += 1
        elif route == GatewayRoute.SHELF_RECALLED:
            self.shelf_recalled_hits += 1
        elif route == GatewayRoute.FAILSAFE_ABSTAIN:
            self.failsafe_abstains += 1
        elif route == GatewayRoute.CAPABILITY_ABSTAIN:
            self.capability_abstains += 1
        elif route == GatewayRoute.LOCAL_TOOL_CALL:
            self.local_tool_calls += 1
        elif route == GatewayRoute.LOCAL_ASK_USER:
            self.local_ask_users += 1
        elif route == GatewayRoute.PASSTHROUGH_TOOL:
            self.passthrough_tool_turns += 1
        elif route == GatewayRoute.PASSTHROUGH_COMPLEX:
            self.passthrough_complex_turns += 1

    def to_dict(self, *, config: GatewayConfig | None = None) -> dict[str, Any]:
        offload_rate = (self.local_offload_turns / self.total_turns) if self.total_turns > 0 else 0.0
        out: dict[str, Any] = {
            "status": "ok",
            "total_turns": self.total_turns,
            "route_counts": dict(self.route_counts),
            "local_offload_turns": self.local_offload_turns,
            "local_offload_rate": round(offload_rate, 4),
            "local_offload_pct": round(offload_rate * 100.0, 2),
            "upstream_called_turns": self.upstream_called_turns,
            "avoided_upstream_calls": self.avoided_upstream_calls,
            "estimated_saved_tokens": self.estimated_saved_tokens,
            "pii_scrub_events": self.pii_scrub_events,
            "redacted_secrets_total": self.redacted_secrets_total,
            "crystallized_hits": self.crystallized_hits,
            "shelf_recalled_hits": self.shelf_recalled_hits,
            "failsafe_abstains": self.failsafe_abstains,
            "capability_abstains": self.capability_abstains,
            "local_tool_calls": self.local_tool_calls,
            "local_ask_users": self.local_ask_users,
            "passthrough_tool_turns": self.passthrough_tool_turns,
            "passthrough_complex_turns": self.passthrough_complex_turns,
        }
        if config is not None:
            out["config"] = config.to_public_dict()
        return out
