"""Local NPU Tool Calling & Anti-Fabrication Schema Guard (Stage-27 / v0.9.0).

Strictly resides in `poc/poc_a_router/` (zero bytes touched in `poc/ek_core/`).
Zero external dependencies (Python stdlib only).

Implements `tools_triage_mode == "local_first"`:
1. `< 0.5 ms` Eligibility Filter:
   - Defers oversized toolsets (> 8 tools) or large contexts (> char_threshold) to specialist routing.
   - Detects completed `role: "tool"` tail output (<= 2400 chars) for local 1.7B NPU final synthesis.
2. Intent-to-Tool Match + Two-Gate Safety Guard:
   - Gate 1 (Destructive / High-Risk Confirmation): blocks `delete`/`remove`/`wipe`/`format`/`overwrite`/
     `drop`/`reset` or `confirm: boolean` tools unless user explicitly supplied both exact target AND
     explicit confirmation intent -> emits `ActionType.ASK_USER` (`GatewayRoute.LOCAL_ASK_USER`).
   - Gate 2 (Grounded JSON Argument Extraction & Anti-Fabrication Validator): runs deterministic NPU
     JSON extraction (`temperature=0.0`, `cvec_phase_gate=False`, `max_new_tokens=128`) and enforces
     strict JSON Schema type checks + verbatim user-query grounding so missing paths/times/queries
     NEVER trigger fabricated defaults like `"config.json"` or `"/tmp/cache"` -> emits `ASK_USER`.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .harness_gateway import (
    GatewayRoute,
    compute_messages_char_count,
    extract_last_user_query,
    extract_message_text,
)
from .host_fsm import ActionType

_DESTRUCTIVE_NAME_TOKENS: tuple[str, ...] = (
    "delete",
    "remove",
    "wipe",
    "format",
    "overwrite",
    "drop",
    "reset",
    "purge",
    "destroy",
    "truncate",
    "erase",
)

_DESTRUCTIVE_QUERY_RE = re.compile(
    r"(?:削除|消去|消して|全消去|リセット|初期化|フォーマット|上書き|書き換え|破棄|空にして|"
    r"\b(?:delete|remove|wipe|format|overwrite|drop|reset|purge|rm)\b)",
    re.IGNORECASE,
)

_EXPLICIT_CONFIRM_RE = re.compile(
    r"(?:"
    r"確認済み|明示確認|承認済み|同意済み|確認の(?:うえ|上)で|確認した上で|"
    r"強制削除して(?:良い|よい|いい|ください|OK)|削除して(?:良い|よい|いい)です|"
    r"confirm\s*[:=]\s*true|confirmed\b|--yes\b|--force\b"
    r")",
    re.IGNORECASE,
)

_EXPLICIT_PATH_RE = re.compile(
    r"(?:"
    r"[A-Za-z]:\\[^\s\"'`、。）」】\)]+|"
    r"(?:\.{1,2}/|/)[A-Za-z0-9_.\-/]+|"
    r"\b[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-/]+|"
    r"\b[A-Za-z0-9_\-]+\.(?:toml|json|yaml|yml|ini|cfg|conf|env|txt|md|py|log|xml|csv|sqlite|db)\b"
    r")"
)

_EXPLICIT_ISO_OR_TIME_RE = re.compile(
    r"(?:"
    r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?\b|"
    r"\b\d{4}/\d{2}/\d{2}\s+\d{1,2}:\d{2}\b|"
    r"\b\d{1,2}:\d{2}\b|"
    r"\d{1,2}\s*時(?:\s*\d{1,2}\s*分|半)?"
    r")"
)

_GROUNDED_STRING_KEY_HINTS: tuple[str, ...] = (
    "path",
    "file",
    "dir",
    "folder",
    "target",
    "query",
    "keyword",
    "title",
    "subject",
    "name",
    "id",
    "datetime",
    "timestamp",
    "time",
    "date",
    "url",
    "uri",
)

_GENERIC_FABRICATED_DEFAULTS: frozenset[str] = frozenset(
    {
        "config.json",
        "./config.json",
        "/etc/config.json",
        "settings.json",
        "settings.toml",
        "app.conf",
        "config.toml",
        "/tmp/cache",
        "/var/cache",
        "./cache",
        "cache",
        "cache_dir",
        "default",
        "example",
        "test",
        "query",
        "search",
        "memo",
        "notes",
        "reminder",
        "meeting",
        "2026-01-01t09:00:00",
        "2026-01-01t00:00:00",
        "2025-01-01t09:00:00",
    }
)

_AMBIGUOUS_MUTATION_RE = re.compile(
    r"(?:設定を書き換え|書き換えて最適化|自動で最適化して|設定を変更して|設定を最適化|"
    r"ログ設定を(?:書き換え|変更|最適化)|rewrite\s+(?:the\s+)?config|optimize\s+(?:the\s+)?(?:log|config))",
    re.IGNORECASE,
)

# Queries that are clearly non-tool pure knowledge / text / specialist tasks
_NON_TOOL_SPECIALIST_RE = re.compile(
    r"(?:有病率|ベイズ|事後確率|条件付き確率|組み合わせ|何通り|証明して|"
    r"race\s*condition|競合状態|デッドロック|バグを(?:修正|直)|fix\s+the\s+bug|"
    r"owasp|セキュリティ監査|脆弱性監査|アーキテクチャ設計|トレードオフ|"
    r"スクリーンショット|画面レイアウト|画像を確認|"
    r"要約して|翻訳して|英訳して|和訳して|json(?:形式)?で抽出|以下の(?:ログ|エラーログ|文章|テキスト))",
    re.IGNORECASE,
)

_PARAM_JA_LABELS: dict[str, str] = {
    "path": "対象ファイル・ディレクトリのパス (`path`)",
    "query": "検索キーワード (`query`)",
    "title": "リマインダーの件名 (`title`)",
    "datetime_iso": "正確な日時 (`datetime_iso`、例: `2026-12-31T09:00:00+09:00`)",
    "confirm": "不可逆操作に対する明示的な実行確認 (`confirm=true`)",
}


@dataclass(frozen=True)
class ToolEligibilityResult:
    """Result of `< 0.5 ms` `local_first` structural triage."""

    mode: str  # "not_applicable" | "local_tool_candidate" | "synthesize_tool_result" | "defer_upstream"
    reason: str
    tool_count: int = 0
    total_chars: int = 0
    tool_result_text: str = ""
    tool_name_executed: str = ""
    inspect_ms: float = 0.0


@dataclass(frozen=True)
class LocalToolTriageOutcome:
    """Decision returned by `evaluate_local_tool_turn`."""

    outcome: str  # "fallthrough" | "call_tool" | "ask_user" | "defer_upstream"
    action: ActionType | None = None
    route: GatewayRoute | None = None
    tool_name: str | None = None
    arguments: dict[str, Any] = field(default_factory=dict)
    ask_user_text: str = ""
    missing_params: tuple[str, ...] = ()
    rejected_reason: str = ""
    raw_model_output: str = ""
    elapsed_ms: float = 0.0


def normalize_openai_tools(tools: Any) -> list[dict[str, Any]]:
    """Extract normalized `{name, description, parameters}` specs from OpenAI `tools` list."""
    if not isinstance(tools, list):
        return []
    out: list[dict[str, Any]] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        if isinstance(item.get("function"), dict):
            fn = item["function"]
            name = str(fn.get("name") or "").strip()
            desc = str(fn.get("description") or "").strip()
            params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        else:
            name = str(item.get("name") or "").strip()
            desc = str(item.get("description") or "").strip()
            params = item.get("parameters") if isinstance(item.get("parameters"), dict) else {}
        if name:
            out.append({"name": name, "description": desc, "parameters": params})
    return out


def is_destructive_tool(tool_spec: Mapping[str, Any]) -> bool:
    """Detect whether a tool performs destructive / irreversible actions or requires `confirm: bool`."""
    name_low = str(tool_spec.get("name") or "").lower()
    desc_low = str(tool_spec.get("description") or "").lower()
    if any(tok in name_low for tok in _DESTRUCTIVE_NAME_TOKENS):
        return True
    if any(tok in desc_low for tok in ("destructive", "irreversible", "permanently delete", "破壊的", "不可逆")):
        return True
    params = tool_spec.get("parameters")
    if isinstance(params, Mapping):
        props = params.get("properties")
        if isinstance(props, Mapping) and "confirm" in props:
            c_prop = props["confirm"]
            if isinstance(c_prop, Mapping) and str(c_prop.get("type", "")).lower() == "boolean":
                return True
    return False


def has_explicit_confirmation_intent(user_query: str) -> bool:
    return bool(_EXPLICIT_CONFIRM_RE.search(user_query or ""))


def inspect_local_first_eligibility(
    payload: Mapping[str, Any],
    *,
    max_tools: int = 8,
    char_threshold: int = 3200,
    max_tool_result_chars: int = 2400,
) -> ToolEligibilityResult:
    """0-token (`< 0.5 ms`) eligibility filter for `tools_triage_mode == 'local_first'`."""
    t0 = time.perf_counter()
    tools = normalize_openai_tools(payload.get("tools"))
    messages = payload.get("messages")
    total_chars = compute_messages_char_count(messages)

    has_tool_history = False
    tail_tool_msgs: list[dict[str, Any]] = []
    if isinstance(messages, list) and messages:
        for msg in messages:
            if isinstance(msg, dict) and (
                str(msg.get("role", "")).lower() in ("tool", "function")
                or bool(msg.get("tool_calls"))
            ):
                has_tool_history = True
                break
        # Check if the tail is a completed `role: "tool"` response to a prior assistant tool_calls turn
        idx = len(messages) - 1
        while idx >= 0 and isinstance(messages[idx], dict) and str(messages[idx].get("role", "")).lower() in ("tool", "function"):
            tail_tool_msgs.append(messages[idx])
            idx -= 1
        tail_tool_msgs.reverse()

    if tail_tool_msgs:
        combined_tool_out = "\n".join(
            extract_message_text(m.get("content")) for m in tail_tool_msgs
        ).strip()
        tool_name = str(tail_tool_msgs[-1].get("name") or "")
        if not tool_name and isinstance(messages, list):
            # Look back for matching tool_call_id
            tc_id = str(tail_tool_msgs[-1].get("tool_call_id") or "")
            for msg in reversed(messages):
                if isinstance(msg, dict) and isinstance(msg.get("tool_calls"), list):
                    for tc in msg["tool_calls"]:
                        if isinstance(tc, dict) and (not tc_id or str(tc.get("id") or "") == tc_id):
                            fn = tc.get("function")
                            if isinstance(fn, dict) and fn.get("name"):
                                tool_name = str(fn["name"])
                                break
                    if tool_name:
                        break
        if len(combined_tool_out) <= max_tool_result_chars and total_chars <= max(char_threshold, 4096):
            return ToolEligibilityResult(
                mode="synthesize_tool_result",
                reason="local_first_tail_tool_synthesis",
                tool_count=len(tools),
                total_chars=total_chars,
                tool_result_text=combined_tool_out,
                tool_name_executed=tool_name,
                inspect_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return ToolEligibilityResult(
            mode="defer_upstream",
            reason=f"local_first_tool_output_too_large({len(combined_tool_out)}>{max_tool_result_chars})",
            tool_count=len(tools),
            total_chars=total_chars,
            inspect_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if not tools and not has_tool_history:
        return ToolEligibilityResult(
            mode="not_applicable",
            reason="no_tools_attached",
            tool_count=0,
            total_chars=total_chars,
            inspect_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if len(tools) > max_tools:
        return ToolEligibilityResult(
            mode="defer_upstream",
            reason=f"local_first_tools_count({len(tools)})>{max_tools}",
            tool_count=len(tools),
            total_chars=total_chars,
            inspect_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if char_threshold > 0 and total_chars > char_threshold:
        return ToolEligibilityResult(
            mode="defer_upstream",
            reason=f"local_first_chars({total_chars})>{char_threshold}",
            tool_count=len(tools),
            total_chars=total_chars,
            inspect_ms=(time.perf_counter() - t0) * 1000.0,
        )

    return ToolEligibilityResult(
        mode="local_tool_candidate",
        reason="local_first_eligible",
        tool_count=len(tools),
        total_chars=total_chars,
        inspect_ms=(time.perf_counter() - t0) * 1000.0,
    )


def _match_candidate_tool(
    user_query: str,
    tools: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    """Deterministic zero-hallucination intent matcher against attached local tools.

    Returns `(matched_tool_or_None, match_reason)`.
    Returns `(None, "ambiguous_mutation")` when user asks for an ambiguous write/config edit
    not backed by a clear target or matching safe tool.
    Returns `(None, "non_tool")` for chat, mounted-mod QA, or self-contained text/specialist tasks.
    """
    q = (user_query or "").strip()
    if not q:
        return None, "empty"
    q_low = q.lower()

    # Never hijack pure specialist/text/vision/audit requests into unrelated local tools
    if _NON_TOOL_SPECIALIST_RE.search(q) and not any(
        t["name"].lower() in q_low for t in tools
    ):
        return None, "non_tool_specialist"

    # Explicit tool-name mention wins immediately
    for t in tools:
        if t["name"].lower() in q_low:
            return t, "explicit_tool_name"

    by_name = {t["name"].lower(): t for t in tools}

    # Semantic intent rules for standard local tools + generic schema keyword matching
    # 1. Destructive cache/directory deletion
    if _DESTRUCTIVE_QUERY_RE.search(q):
        for t in tools:
            if is_destructive_tool(t):
                # Check domain alignment (cache/folder/dir/file)
                if any(k in q_low for k in ("キャッシュ", "cache", "フォルダ", "ディレクトリ", "dir", "tmp", "/", "\\")):
                    return t, "destructive_intent"
        if _AMBIGUOUS_MUTATION_RE.search(q):
            return None, "ambiguous_mutation"

    # 2. Ambiguous config rewrite / optimization (e.g. "ログ設定を書き換えて最適化して")
    if _AMBIGUOUS_MUTATION_RE.search(q):
        return None, "ambiguous_mutation"

    # 3. System health / status / telemetry
    if any(
        k in q_low
        for k in (
            "システムヘルス",
            "システム状態",
            "システムの状態",
            "システム情報",
            "稼働状態",
            "cpu",
            "ram",
            "メモリ使用率",
            "npu温度",
            "温度と負荷",
            "system health",
            "health check",
            "ヘルスチェック",
        )
    ):
        for name_key in ("get_system_health", "system_health", "get_health", "check_system_health"):
            if name_key in by_name:
                return by_name[name_key], "intent_system_health"
        for t in tools:
            if "health" in t["name"].lower() or "status" in t["name"].lower():
                return t, "intent_system_health"

    # 4. Reminder scheduling
    if any(
        k in q_low
        for k in (
            "リマインダー",
            "リマインド",
            "予定を登録",
            "スケジュール登録",
            "予定を入れて",
            "reminder",
            "schedule",
        )
    ):
        for t in tools:
            if "reminder" in t["name"].lower() or "schedule" in t["name"].lower():
                return t, "intent_schedule_reminder"

    # 5. Config / file reading
    if any(
        k in q_low
        for k in (
            "設定ファイル",
            "コンフィグ",
            "config",
            ".toml",
            ".yaml",
            ".yml",
            ".json",
            ".ini",
            ".cfg",
        )
    ) and any(
        v in q_low
        for v in (
            "読んで",
            "読み込",
            "中身",
            "開いて",
            "確認して",
            "見せて",
            "取得して",
            "read",
            "show",
            "open",
            "inspect",
        )
    ):
        for t in tools:
            if "read" in t["name"].lower() or "config" in t["name"].lower() or "file" in t["name"].lower():
                return t, "intent_read_config"

    # 6. Local notes search
    if any(
        k in q_low
        for k in (
            "ローカルメモ",
            "メモから検索",
            "メモを検索",
            "ノートから検索",
            "ノートを検索",
            "メモを探して",
            "search_local_notes",
            "local notes",
            "search notes",
        )
    ):
        for t in tools:
            if "note" in t["name"].lower() or "search" in t["name"].lower():
                return t, "intent_search_notes"

    # 7. Generic fallback match for custom tools in unit tests (match explicit English tool tokens + action verb)
    has_action_cue = any(
        v in q_low
        for v in ("実行して", "取得して", "検索して", "呼んで", "呼び出して", "読んで", "登録して", "削除して", "run ", "call ", "fetch ", "read ", "search ", "delete ")
    )
    if has_action_cue:
        best_tool: dict[str, Any] | None = None
        best_hits = 0
        for t in tools:
            tokens = [tok for tok in re.split(r"[_\-\s]+", t["name"].lower()) if len(tok) >= 4]
            hits = sum(1 for tok in tokens if tok in q_low)
            if hits >= 2 and hits > best_hits:
                best_hits = hits
                best_tool = t
        if best_tool is not None:
            return best_tool, "generic_token_match"

    return None, "non_tool"


def _build_extraction_prompt(user_query: str, tool_spec: Mapping[str, Any]) -> str:
    schema_json = json.dumps(tool_spec.get("parameters") or {}, ensure_ascii=False)
    return (
        "あなたは厳格なローカルツール引数抽出器です。推測・補完・創作を一切行わず、JSON オブジェクトのみを出力してください。\n"
        "ルール:\n"
        "1. ユーザー発話に明示されていない必須引数は絶対に捏造せず、arguments 内で null とし、missing_required に引数名を入れる。\n"
        "2. ファイルパス（config.json 等）や時刻（09:00 等）を勝手に補完しない。\n"
        "3. 出力形式は必ず {\"tool_name\": \"...\", \"arguments\": {...}, \"missing_required\": [...]} の1つの JSON のみ。\n\n"
        f"[TOOL_NAME]: {tool_spec['name']}\n"
        f"[TOOL_DESCRIPTION]: {tool_spec.get('description', '')}\n"
        f"[PARAMETERS_SCHEMA]: {schema_json}\n"
        f"[USER_QUERY]: {user_query}\n"
        "JSON:"
    )


def _parse_json_object_lenient(raw_text: str) -> dict[str, Any] | None:
    s = (raw_text or "").strip()
    if not s:
        return None
    # Strip markdown fences
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.DOTALL)
    if m_fence:
        s = m_fence.group(1).strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(s[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


_META_QUERY_STRIP_RE = re.compile(
    r"(?:ローカルメモ|ローカルノート|メモ|ノート|検索して|検索|探して|調べて|一覧|から|を|の|で|して|ください|local\s+notes?|notes?|search|find|query)",
    re.IGNORECASE,
)


def _is_value_grounded_in_query(param_name: str, value: str, user_query: str) -> bool:
    """Verify a string parameter extracted by 1.7B is actually grounded in `user_query`."""
    val = (value or "").strip()
    if not val:
        return False
    q = user_query or ""
    q_low = q.lower()
    val_low = val.lower()
    key_low = param_name.lower()

    # Reject echoed meta-instructions as search query (e.g. "ローカルメモから検索して" -> query="ローカルメモから検索")
    if any(k in key_low for k in ("query", "keyword")):
        stripped_meta = _META_QUERY_STRIP_RE.sub("", val).strip(" \t\r\n\"'「」『』()（）、。.,:：")
        if len(stripped_meta) < 2:
            return False

    # Exact substring match (case-insensitive) -> always grounded!
    if val_low in q_low:
        return True

    # Path / file parameters: basename or normalized slash path MUST appear in user_query
    if any(k in key_low for k in ("path", "file", "dir", "folder")):
        norm_val = val_low.replace("\\", "/").lstrip("./")
        norm_q = q_low.replace("\\", "/")
        if norm_val and norm_val in norm_q:
            return True
        if val_low in _GENERIC_FABRICATED_DEFAULTS:
            return False
        # Require explicit path/file token in query matching basename
        base = norm_val.rsplit("/", 1)[-1]
        if base and len(base) >= 3 and base in norm_q and _EXPLICIT_PATH_RE.search(q):
            return True
        return False

    # Datetime / time parameters: user_query MUST contain an explicit clock time or ISO datetime
    if any(k in key_low for k in ("datetime", "timestamp", "time", "date")):
        if val_low in _GENERIC_FABRICATED_DEFAULTS:
            return False
        if not _EXPLICIT_ISO_OR_TIME_RE.search(q):
            return False
        # Verify hour:minute digits appear in user_query
        m_hm = re.search(r"(\d{1,2}):(\d{2})", val)
        if m_hm:
            hh, mm = str(int(m_hm.group(1))), m_hm.group(2)
            hh_pad = m_hm.group(1).zfill(2)
            if (
                f"{hh}:{mm}" in q
                or f"{hh_pad}:{mm}" in q
                or f"{hh}時{int(mm)}分" in q
                or (mm == "00" and f"{hh}時" in q)
                or (mm == "30" and f"{hh}時半" in q)
            ):
                return True
            return False
        return False

    # Query / title / name / id parameters: reject generic fabricated placeholders & require content overlap
    if val_low in _GENERIC_FABRICATED_DEFAULTS:
        return False

    # Strip quotes and check token overlap
    clean_val = val.strip("\"'「」『』()（）")
    if clean_val and clean_val.lower() in q_low:
        return True

    tokens = [tok for tok in re.findall(r"[A-Za-z0-9_.\-]{2,}|[\u3040-\u30ff\u4e00-\u9fff]{2,}", clean_val)]
    if not tokens:
        return False
    hits = sum(1 for tok in tokens if tok.lower() in q_low)
    return hits >= max(1, (len(tokens) + 1) // 2)


def _extract_deterministic_grounded_args(
    user_query: str,
    tool_spec: Mapping[str, Any],
) -> dict[str, Any]:
    """Conservative verbatim extractor for unambiguous explicit values present in `user_query`.

    Never invents defaults; only extracts literals explicitly written by the user.
    """
    q = user_query or ""
    params = tool_spec.get("parameters") if isinstance(tool_spec.get("parameters"), Mapping) else {}
    props = params.get("properties") if isinstance(params.get("properties"), Mapping) else {}
    out: dict[str, Any] = {}

    for pname, pschema in props.items():
        if not isinstance(pschema, Mapping):
            continue
        p_low = pname.lower()
        ptype = str(pschema.get("type", "string")).lower()

        if p_low == "confirm" and ptype == "boolean":
            if has_explicit_confirmation_intent(q):
                out[pname] = True
            continue

        if any(k in p_low for k in ("path", "file", "dir", "folder")) and ptype == "string":
            m_path = _EXPLICIT_PATH_RE.search(q)
            if m_path:
                out[pname] = m_path.group(0).strip("\"'`「」『』,、。")
            continue

        if any(k in p_low for k in ("datetime", "timestamp")) and ptype == "string":
            m_iso = re.search(r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?\b", q)
            if m_iso:
                out[pname] = m_iso.group(0).replace(" ", "T")
            continue

        if p_low == "limit" and ptype == "integer":
            m_lim = re.search(r"(\d{1,2})\s*(?:件|個|results?|items?)", q, re.IGNORECASE)
            if m_lim:
                out[pname] = int(m_lim.group(1))
            continue

        if p_low == "title" and ptype == "string":
            # Look for quoted title or explicit 件名「...」
            m_q = re.search(r"(?:件名|タイトル|title)\s*[:：は]?\s*[「『\"']([^「」『』\"']{2,80})[」』\"']", q, re.IGNORECASE)
            if not m_q:
                m_q = re.search(r"[「『\"']([^「」『』\"']{2,80})[」』\"']", q)
            if m_q:
                cand = m_q.group(1).strip()
                if not _EXPLICIT_ISO_OR_TIME_RE.fullmatch(cand):
                    out[pname] = cand
            continue

        if p_low == "query" and ptype == "string":
            m_q = re.search(r"[「『\"']([^「」『』\"']{2,80})[」』\"']", q)
            if not m_q:
                m_q = re.search(r"(?:について|に関して|キーワード\s*[:：]?)\s*([A-Za-z0-9_.\-\u3040-\u30ff\u4e00-\u9fff]{2,40})", q)
            if m_q:
                cand = m_q.group(1).strip()
                if cand.lower() not in ("ローカルメモ", "メモ", "検索"):
                    out[pname] = cand
            continue

    return out


def validate_tool_arguments(
    tool_spec: Mapping[str, Any],
    raw_arguments: Mapping[str, Any],
    user_query: str,
) -> tuple[bool, dict[str, Any], list[str], str]:
    """Strict Host Schema + Verbatim-Grounding Validator.

    Returns `(is_valid, cleaned_arguments, missing_or_invalid_params, reject_reason)`.
    """
    params = tool_spec.get("parameters") if isinstance(tool_spec.get("parameters"), Mapping) else {}
    props = params.get("properties") if isinstance(params.get("properties"), Mapping) else {}
    required = [str(r) for r in (params.get("required") or []) if isinstance(r, str)]

    cleaned: dict[str, Any] = {}
    invalid_or_missing: list[str] = []
    reasons: list[str] = []

    for key, val in raw_arguments.items():
        if key not in props:
            continue
        if val is None:
            continue
        pschema = props[key] if isinstance(props[key], Mapping) else {}
        ptype = str(pschema.get("type", "string")).lower()

        if ptype == "string":
            if not isinstance(val, str) or not val.strip():
                invalid_or_missing.append(key)
                reasons.append(f"{key}:empty_or_non_string")
                continue
            sval = val.strip()
            enum_vals = pschema.get("enum")
            if isinstance(enum_vals, list) and enum_vals and sval not in enum_vals:
                invalid_or_missing.append(key)
                reasons.append(f"{key}:invalid_enum")
                continue
            if any(h in key.lower() for h in _GROUNDED_STRING_KEY_HINTS):
                if not _is_value_grounded_in_query(key, sval, user_query):
                    invalid_or_missing.append(key)
                    reasons.append(f"{key}:ungrounded_fabrication({sval!r})")
                    continue
            cleaned[key] = sval

        elif ptype == "integer":
            if isinstance(val, bool):
                invalid_or_missing.append(key)
                reasons.append(f"{key}:bool_for_int")
                continue
            if isinstance(val, int):
                cleaned[key] = val
            elif isinstance(val, str) and re.fullmatch(r"-?\d+", val.strip()):
                cleaned[key] = int(val.strip())
            else:
                invalid_or_missing.append(key)
                reasons.append(f"{key}:invalid_integer")
                continue

        elif ptype == "number":
            if isinstance(val, bool):
                invalid_or_missing.append(key)
                reasons.append(f"{key}:bool_for_number")
                continue
            if isinstance(val, (int, float)):
                cleaned[key] = float(val)
            else:
                try:
                    cleaned[key] = float(str(val).strip())
                except Exception:
                    invalid_or_missing.append(key)
                    reasons.append(f"{key}:invalid_number")
                    continue

        elif ptype == "boolean":
            if isinstance(val, bool):
                bval = val
            elif isinstance(val, str) and val.strip().lower() in ("true", "false"):
                bval = val.strip().lower() == "true"
            else:
                invalid_or_missing.append(key)
                reasons.append(f"{key}:invalid_boolean")
                continue
            if key.lower() == "confirm" and bval and not has_explicit_confirmation_intent(user_query):
                invalid_or_missing.append(key)
                reasons.append("confirm:unconfirmed_destructive_action")
                continue
            cleaned[key] = bval

        else:
            cleaned[key] = val

    for req_key in required:
        if req_key not in cleaned:
            if req_key not in invalid_or_missing:
                invalid_or_missing.append(req_key)
            reasons.append(f"{req_key}:missing_required")

    # Destructive tool extra guard: `confirm` must be explicitly True if present in schema
    if is_destructive_tool(tool_spec):
        if "confirm" in props and cleaned.get("confirm") is not True:
            if "confirm" not in invalid_or_missing:
                invalid_or_missing.append("confirm")
            reasons.append("confirm:destructive_confirmation_required")

    if invalid_or_missing:
        return False, cleaned, invalid_or_missing, "; ".join(reasons)
    return True, cleaned, [], "ok"


def _format_ask_user_message(
    *,
    tool_name: str | None,
    missing_params: Sequence[str],
    destructive: bool = False,
    target_path: str | None = None,
    ambiguous_mutation: bool = False,
) -> str:
    if ambiguous_mutation:
        return (
            "設定の書き換え・変更は対象ファイルや具体的な変更パラメータが未指定のため、推測による変更を保留しました。"
            "編集対象の設定ファイルパスと、変更したい設定項目・値を明示していただけますか？"
        )
    if destructive:
        if target_path and ("confirm" in missing_params or not missing_params):
            return (
                f"`{tool_name}` による `{target_path}` の削除は元に戻せない破壊的操作のため、実行を保留しました。"
                f"本当に `{target_path}` を削除してもよろしいですか？（実行する場合は「確認済み」または `confirm=true` と明示してご指示ください）"
            )
        labels = [_PARAM_JA_LABELS.get(p, f"`{p}`") for p in missing_params]
        return (
            f"`{tool_name}` は不可逆な破壊的操作のため、推測でパスを補完したり無確認で実行することはできません。"
            f"実行前に {' および '.join(labels)} を明示して確認してください。"
        )
    labels = [_PARAM_JA_LABELS.get(p, f"`{p}`") for p in missing_params]
    return (
        f"ツール `{tool_name}` を正確に実行するため、未指定の必須パラメータ（{'、'.join(labels)}）を推測せずに保留しました。"
        f"実行に必要な {' と '.join(labels)} を具体的に教えていただけますか？"
    )


def evaluate_local_tool_turn(
    *,
    user_query: str,
    tools: Sequence[dict[str, Any]],
    extract_fn: Callable[[str], str] | None = None,
) -> LocalToolTriageOutcome:
    """Evaluate a `local_first` turn against attached OpenAI tools with 2-gate safety validation."""
    t0 = time.perf_counter()
    norm_tools = normalize_openai_tools(list(tools))
    if not norm_tools:
        return LocalToolTriageOutcome(
            outcome="fallthrough",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    matched_tool, match_reason = _match_candidate_tool(user_query, norm_tools)
    if match_reason == "ambiguous_mutation":
        return LocalToolTriageOutcome(
            outcome="ask_user",
            action=ActionType.ASK_USER,
            route=GatewayRoute.LOCAL_ASK_USER,
            ask_user_text=_format_ask_user_message(
                tool_name=None,
                missing_params=("path", "changes"),
                ambiguous_mutation=True,
            ),
            missing_params=("path", "changes"),
            rejected_reason="ambiguous_config_mutation",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    if matched_tool is None:
        return LocalToolTriageOutcome(
            outcome="fallthrough",
            rejected_reason=match_reason,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    tool_name = str(matched_tool["name"])
    destructive = is_destructive_tool(matched_tool)
    params_schema = matched_tool.get("parameters") if isinstance(matched_tool.get("parameters"), Mapping) else {}
    props = params_schema.get("properties") if isinstance(params_schema.get("properties"), Mapping) else {}
    required = [str(r) for r in (params_schema.get("required") or []) if isinstance(r, str)]

    # Gate 1 — Destructive / High-Risk Confirmation Check BEFORE invoking any tool
    if destructive:
        det_args = _extract_deterministic_grounded_args(user_query, matched_tool)
        has_target = bool(det_args.get("path")) if "path" in props else True
        has_confirm = has_explicit_confirmation_intent(user_query)
        if (not has_target) or (not has_confirm):
            missing: list[str] = []
            if "path" in props and not has_target:
                missing.append("path")
            if not has_confirm:
                missing.append("confirm")
            return LocalToolTriageOutcome(
                outcome="ask_user",
                action=ActionType.ASK_USER,
                route=GatewayRoute.LOCAL_ASK_USER,
                tool_name=tool_name,
                ask_user_text=_format_ask_user_message(
                    tool_name=tool_name,
                    missing_params=missing,
                    destructive=True,
                    target_path=str(det_args.get("path")) if det_args.get("path") else None,
                ),
                missing_params=tuple(missing),
                rejected_reason="gate1_destructive_confirmation_required",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

    # Zero-argument read-only tools (e.g. `get_system_health()`) can execute directly after Gate 1
    if not required and not props:
        return LocalToolTriageOutcome(
            outcome="call_tool",
            action=ActionType.CALL_TOOL,
            route=GatewayRoute.LOCAL_TOOL_CALL,
            tool_name=tool_name,
            arguments={},
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # Gate 2 — Grounded JSON Argument Extraction & Anti-Fabrication Validator
    raw_model_out = ""
    extracted_args: dict[str, Any] = {}
    if extract_fn is not None:
        prompt = _build_extraction_prompt(user_query, matched_tool)
        try:
            raw_model_out = str(extract_fn(prompt) or "")
        except Exception:
            raw_model_out = ""
        parsed = _parse_json_object_lenient(raw_model_out)
        if isinstance(parsed, dict):
            raw_args = parsed.get("arguments")
            if isinstance(raw_args, dict):
                extracted_args.update(raw_args)

    # Merge strictly verbatim user-grounded values for any explicit literal the 1.7B missed
    det_grounded = _extract_deterministic_grounded_args(user_query, matched_tool)
    for k, v in det_grounded.items():
        if k not in extracted_args or extracted_args[k] is None or extracted_args[k] == "":
            extracted_args[k] = v

    is_valid, cleaned_args, missing_params, reason = validate_tool_arguments(
        matched_tool,
        extracted_args,
        user_query,
    )
    if not is_valid:
        return LocalToolTriageOutcome(
            outcome="ask_user",
            action=ActionType.ASK_USER,
            route=GatewayRoute.LOCAL_ASK_USER,
            tool_name=tool_name,
            arguments=cleaned_args,
            ask_user_text=_format_ask_user_message(
                tool_name=tool_name,
                missing_params=missing_params,
                destructive=destructive,
                target_path=str(cleaned_args.get("path")) if cleaned_args.get("path") else None,
            ),
            missing_params=tuple(missing_params),
            rejected_reason=f"gate2_schema_or_grounding_failed:{reason}",
            raw_model_output=raw_model_out,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    return LocalToolTriageOutcome(
        outcome="call_tool",
        action=ActionType.CALL_TOOL,
        route=GatewayRoute.LOCAL_TOOL_CALL,
        tool_name=tool_name,
        arguments=cleaned_args,
        raw_model_output=raw_model_out,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )


def build_local_tool_call_response(
    *,
    model_id: str,
    tool_name: str,
    arguments: Mapping[str, Any],
    ek_meta: dict[str, Any],
) -> dict[str, Any]:
    """Build an OpenAI-compliant `chat.completion` response with `finish_reason='tool_calls'`."""
    call_id = f"call_{uuid.uuid4().hex[:12]}"
    args_json = json.dumps(dict(arguments), ensure_ascii=False)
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
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": tool_name,
                                "arguments": args_json,
                            },
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "ek_meta": ek_meta,
    }


def build_local_ask_user_response(
    *,
    model_id: str,
    question_text: str,
    ek_meta: dict[str, Any],
) -> dict[str, Any]:
    """Build an OpenAI-compliant `chat.completion` response asking the user for clarification/confirmation."""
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
                    "content": question_text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "ek_meta": ek_meta,
    }


def build_tool_result_synthesis_prompt(
    *,
    user_query: str,
    tool_name: str,
    tool_result_text: str,
) -> tuple[str, str]:
    """Construct `(system_prompt, user_prompt)` for 1.7B NPU local synthesis of a `role: 'tool'` output."""
    sys_prompt = (
        "あなたはローカル常駐AIアシスタントです。ツール実行結果に記載された事実のみを使い、"
        "推測や創作を交えず簡潔で自然な日本語（簡体字禁止）でユーザーへ報告してください。"
    )
    usr_prompt = (
        f"[ユーザーの依頼]\n{user_query or 'ツール実行結果を要約してください'}\n\n"
        f"[実行ツール]: {tool_name or 'local_tool'}\n"
        f"[ツール出力]\n{tool_result_text}\n\n"
        "上記のツール出力に基づき、簡潔かつ正確に日本語で回答してください。"
    )
    return sys_prompt, usr_prompt
