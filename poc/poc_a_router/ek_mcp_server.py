"""Zero-Dependency Local MCP (Model Context Protocol) JSON-RPC 2.0 stdio Bridge.

Implements Stage-7 Track 7-B:
- Strictly Python standard library (`json`, `sys`, `urllib.request`, `pathlib`) plus
  existing `ek_core` / `poc_a_router` (zero external `mcp` or web packages).
- Dual-framing JSON-RPC 2.0 stdio transport:
  1) Standard MCP stdio newline-delimited JSON (1 JSON object per line)
  2) Auto-detected `Content-Length: <bytes>\\r\\n\\r\\n<json>` framing (responds in same mode)
- `stdout` is strictly reserved for JSON-RPC frames; all diagnostic messages go to `stderr`.
- Connects either to a running resident micro-daemon (`--daemon-url`, default
  `http://127.0.0.1:18080`) or directly to an in-process `ResidentKernelRuntime`.
- Exposes 6 MCP tools with full JSON Schemas:
  1. `ek_status`
  2. `ek_ask`
  3. `ek_mount_mod`
  4. `ek_switch_profile`
  5. `ek_compile_mod`
  6. `ek_triage_query`
"""

from __future__ import annotations

import io
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, BinaryIO, Protocol

from ek_core.aimod_loader import ModSecurityViolationError
from ek_core.ek_compile_fast import compile_aimod_fast
from poc_a_router.async_dual_brain_jobs import JobCapacityError
from poc_a_router.ek_daemon import DAEMON_PRESET_POLICIES, ResidentKernelRuntime
from poc_a_router.harness_gateway import GatewayRoute, is_abstention_answer

MCP_SERVER_NAME = "engram-kernel-ai"
MCP_SERVER_VERSION = "1.0.0"
DEFAULT_MCP_PROTOCOL_VERSION = "2024-11-05"
SUPPORTED_MCP_PROTOCOL_VERSIONS = frozenset({"2024-11-05", "2025-03-26", "2025-06-18"})
_MAX_CONTENT_LENGTH_BYTES = 8 * 1024 * 1024  # 8 MiB safety cap


class McpToolError(RuntimeError):
    """Structured tool-level error returned to the MCP client with `isError: true`."""

    def __init__(self, code: str, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.code = str(code)
        self.message = str(message)
        self.status_code = status_code

    def to_payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"error": self.code, "message": self.message}
        if self.status_code is not None:
            out["status_code"] = self.status_code
        return out


class McpKernelBackend(Protocol):
    """Unified backend interface for HTTP-bridged or in-process ResidentKernelRuntime."""

    def get_status(self) -> dict[str, Any]: ...

    def ask(
        self,
        *,
        query: str,
        persona: str | None = None,
        profile: str | None = None,
    ) -> dict[str, Any]: ...

    def mount_mod(self, *, path: str, activate: bool = True) -> dict[str, Any]: ...

    def switch_profile(
        self,
        *,
        profile: str | None = None,
        persona: str | None = None,
        load_order: list[str] | None = None,
    ) -> dict[str, Any]: ...

    def triage_query(
        self,
        *,
        query: str,
        allow_upstream: bool = False,
    ) -> dict[str, Any]: ...

    def submit_job(
        self,
        *,
        query: str,
        title: str | None = None,
        worker_lane: str | None = None,
        persona: str | None = None,
        npc_id: str | None = None,
    ) -> dict[str, Any]: ...

    def list_jobs(self, *, state: str | None = None, limit: int = 50) -> dict[str, Any]: ...

    def get_job(self, *, job_id: str) -> dict[str, Any]: ...

    def cancel_job(self, *, job_id: str) -> dict[str, Any]: ...

    def ready_notifications(
        self,
        *,
        flush: bool = True,
        consume: bool = False,
        presence_mode: str | None = None,
    ) -> dict[str, Any]: ...

    def introspect_mods(
        self,
        *,
        mod_id: str | None = None,
        include_shelf: bool = True,
    ) -> dict[str, Any]: ...


class DaemonHttpMcpBackend:
    """Relays MCP tool calls to a running `ek_cli.py serve` resident micro-daemon."""

    def __init__(self, daemon_url: str = "http://127.0.0.1:18080", timeout_sec: float = 180.0) -> None:
        cleaned = str(daemon_url).strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError(f"Invalid daemon URL (must be http:// or https://): {daemon_url!r}")
        self.base_url = cleaned
        self.timeout_sec = float(timeout_sec)

    def _request_json(
        self,
        method: str,
        endpoint: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{endpoint}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise McpToolError("invalid_daemon_response", f"Expected JSON object from {endpoint}")
                return parsed
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            err_code = "daemon_http_error"
            err_msg = raw or f"HTTP {exc.code}"
            try:
                body = json.loads(raw)
                if isinstance(body, dict):
                    err_code = str(body.get("error") or err_code)
                    err_msg = str(body.get("message") or err_msg)
            except Exception:
                pass
            raise McpToolError(err_code, err_msg, status_code=int(exc.code)) from exc
        except urllib.error.URLError as exc:
            raise McpToolError(
                "daemon_unreachable",
                f"Cannot connect to resident micro-daemon at {self.base_url}: {exc.reason}",
            ) from exc
        except Exception as exc:
            if isinstance(exc, McpToolError):
                raise
            raise McpToolError("daemon_bridge_error", f"{type(exc).__name__}: {exc}") from exc

    def get_status(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/status")

    def ask(
        self,
        *,
        query: str,
        persona: str | None = None,
        profile: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"messages": [{"role": "user", "content": query}]}
        if persona is not None:
            body["persona"] = persona
        if profile is not None:
            body["profile"] = profile
        resp = self._request_json("POST", "/v1/chat/completions", body)
        return _format_ask_result(resp)

    def mount_mod(self, *, path: str, activate: bool = True) -> dict[str, Any]:
        return self._request_json("POST", "/v1/mods/mount", {"path": path, "activate": bool(activate)})

    def switch_profile(
        self,
        *,
        profile: str | None = None,
        persona: str | None = None,
        load_order: list[str] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {}
        if profile is not None:
            body["profile"] = profile
        if persona is not None:
            body["persona"] = persona
        if load_order is not None:
            body["load_order"] = list(load_order)
        return self._request_json("POST", "/v1/mods/profile", body)

    def triage_query(
        self,
        *,
        query: str,
        allow_upstream: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "messages": [{"role": "user", "content": query}],
            "ek_allow_upstream": bool(allow_upstream),
        }
        if not allow_upstream:
            body["profile"] = "gaming"
        resp = self._request_json("POST", "/v1/chat/completions", body)
        return _format_triage_result(resp, allow_upstream=bool(allow_upstream))

    def submit_job(
        self,
        *,
        query: str,
        title: str | None = None,
        worker_lane: str | None = None,
        persona: str | None = None,
        npc_id: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"query": query}
        if title is not None:
            body["title"] = title
        if worker_lane is not None:
            body["worker_lane"] = worker_lane
        if persona is not None:
            body["persona"] = persona
        if npc_id is not None:
            body["npc_id"] = npc_id
        return self._request_json("POST", "/v1/jobs", body)

    def list_jobs(self, *, state: str | None = None, limit: int = 50) -> dict[str, Any]:
        qs = f"?limit={int(limit)}"
        if state:
            qs += f"&state={urllib.parse.quote(str(state), safe='')}"
        return self._request_json("GET", f"/v1/jobs{qs}")

    def get_job(self, *, job_id: str) -> dict[str, Any]:
        jid = urllib.parse.quote(str(job_id).strip(), safe="")
        return self._request_json("GET", f"/v1/jobs/{jid}")

    def cancel_job(self, *, job_id: str) -> dict[str, Any]:
        jid = urllib.parse.quote(str(job_id).strip(), safe="")
        return self._request_json("POST", f"/v1/jobs/{jid}/cancel", {})

    def ready_notifications(
        self,
        *,
        flush: bool = True,
        consume: bool = False,
        presence_mode: str | None = None,
    ) -> dict[str, Any]:
        if presence_mode is not None:
            self._request_json("POST", "/v1/jobs/turn_taking", {"presence_mode": presence_mode, "flush": False})
        qs = f"?flush={'1' if flush else '0'}&consume={'1' if consume else '0'}"
        return self._request_json("GET", f"/v1/jobs/ready_notifications{qs}")

    def introspect_mods(
        self,
        *,
        mod_id: str | None = None,
        include_shelf: bool = True,
    ) -> dict[str, Any]:
        qs = f"?include_shelf={'1' if include_shelf else '0'}"
        if mod_id:
            qs += f"&mod_id={urllib.parse.quote(str(mod_id), safe='')}"
        return self._request_json("GET", f"/v1/mods/introspect{qs}")


class InProcessMcpBackend:
    """Executes MCP tool calls directly against an in-process `ResidentKernelRuntime`."""

    def __init__(self, runtime: ResidentKernelRuntime) -> None:
        self.runtime = runtime

    def get_status(self) -> dict[str, Any]:
        return self.runtime.get_status()

    def ask(
        self,
        *,
        query: str,
        persona: str | None = None,
        profile: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"messages": [{"role": "user", "content": query}]}
        if persona is not None:
            payload["persona"] = persona
        if profile is not None:
            payload["profile"] = profile
        try:
            resp = self.runtime.handle_chat_completion(payload)
        except JobCapacityError as exc:
            raise McpToolError("job_capacity_exceeded", str(exc), status_code=429) from exc
        except ValueError as exc:
            raise McpToolError("bad_request", str(exc), status_code=400) from exc
        return _format_ask_result(resp)

    def mount_mod(self, *, path: str, activate: bool = True) -> dict[str, Any]:
        try:
            return self.runtime.mount_mod(path, activate=bool(activate))
        except ModSecurityViolationError as exc:
            raise McpToolError("mod_security_violation", str(exc), status_code=403) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise McpToolError("bad_request", str(exc), status_code=400) from exc

    def switch_profile(
        self,
        *,
        profile: str | None = None,
        persona: str | None = None,
        load_order: list[str] | None = None,
    ) -> dict[str, Any]:
        try:
            return self.runtime.switch_profile(
                profile=profile,
                persona=persona,
                load_order=load_order,
            )
        except ValueError as exc:
            raise McpToolError("bad_request", str(exc), status_code=400) from exc

    def triage_query(
        self,
        *,
        query: str,
        allow_upstream: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": [{"role": "user", "content": query}],
            "ek_allow_upstream": bool(allow_upstream),
        }
        if not allow_upstream:
            payload["profile"] = "gaming"
        try:
            resp = self.runtime.handle_chat_completion(payload)
        except JobCapacityError as exc:
            raise McpToolError("job_capacity_exceeded", str(exc), status_code=429) from exc
        except ValueError as exc:
            raise McpToolError("bad_request", str(exc), status_code=400) from exc
        return _format_triage_result(resp, allow_upstream=bool(allow_upstream))

    def submit_job(
        self,
        *,
        query: str,
        title: str | None = None,
        worker_lane: str | None = None,
        persona: str | None = None,
        npc_id: str | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"query": query}
        if title is not None:
            body["title"] = title
        if worker_lane is not None:
            body["worker_lane"] = worker_lane
        if persona is not None:
            body["persona"] = persona
        if npc_id is not None:
            body["npc_id"] = npc_id
        try:
            return self.runtime.submit_async_job(body)
        except JobCapacityError as exc:
            raise McpToolError("job_capacity_exceeded", str(exc), status_code=429) from exc
        except ValueError as exc:
            raise McpToolError("bad_request", str(exc), status_code=400) from exc

    def list_jobs(self, *, state: str | None = None, limit: int = 50) -> dict[str, Any]:
        try:
            return self.runtime.list_async_jobs(state=state, limit=limit)
        except ValueError as exc:
            raise McpToolError("bad_request", str(exc), status_code=400) from exc

    def get_job(self, *, job_id: str) -> dict[str, Any]:
        try:
            return self.runtime.get_async_job(job_id)
        except KeyError as exc:
            raise McpToolError("not_found", str(exc), status_code=404) from exc

    def cancel_job(self, *, job_id: str) -> dict[str, Any]:
        try:
            return self.runtime.cancel_async_job(job_id)
        except KeyError as exc:
            raise McpToolError("not_found", str(exc), status_code=404) from exc

    def ready_notifications(
        self,
        *,
        flush: bool = True,
        consume: bool = False,
        presence_mode: str | None = None,
    ) -> dict[str, Any]:
        if presence_mode is not None:
            try:
                self.runtime.update_turn_taking_state({"presence_mode": presence_mode, "flush": False})
            except ValueError as exc:
                raise McpToolError("bad_request", str(exc), status_code=400) from exc
        return self.runtime.get_ready_job_notifications(flush=flush, consume=consume)

    def introspect_mods(
        self,
        *,
        mod_id: str | None = None,
        include_shelf: bool = True,
    ) -> dict[str, Any]:
        try:
            return self.runtime.introspect_mods(mod_id=mod_id, include_shelf=include_shelf)
        except KeyError as exc:
            raise McpToolError("not_found", str(exc), status_code=404) from exc


def _format_ask_result(chat_resp: dict[str, Any]) -> dict[str, Any]:
    choices = chat_resp.get("choices") or []
    answer_text = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        if isinstance(msg, dict):
            answer_text = str(msg.get("content") or "")
    meta = chat_resp.get("ek_meta") or {}
    if not isinstance(meta, dict):
        meta = {}
    return {
        "answer": answer_text,
        "action": str(meta.get("action") or ""),
        "gateway_route": str(meta.get("gateway_route") or ""),
        "steps": int(meta.get("fsm_steps") or 0),
        "l1_hits": int(meta.get("l1_engram_hits") or 0),
        "l2_chunks": list(meta.get("l2_chunks_used") or []),
        "tok_s": float(meta.get("throughput_tok_s") or 0.0),
        "ttft_ms": float(meta.get("ttft_ms") or 0.0),
        "turn_wall_ms": float(meta.get("turn_wall_ms") or 0.0),
        "used_verified_l2_cache": bool(meta.get("used_verified_l2_cache", False)),
        "delegated_worker_id": meta.get("delegated_worker_id"),
        "direct_artifact": meta.get("direct_artifact"),
        "profile": str(meta.get("profile") or ""),
        "persona": str(meta.get("persona") or ""),
    }


def _format_triage_result(chat_resp: dict[str, Any], *, allow_upstream: bool) -> dict[str, Any]:
    choices = chat_resp.get("choices") or []
    answer_text = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        if isinstance(msg, dict):
            answer_text = str(msg.get("content") or "")
    meta = chat_resp.get("ek_meta") or {}
    if not isinstance(meta, dict):
        meta = {}

    l1_hits = int(meta.get("l1_engram_hits") or 0)
    l2_chunks = list(meta.get("l2_chunks_used") or [])
    recalled_mods = list(meta.get("auto_recalled_mods") or [])
    used_cache = bool(meta.get("used_verified_l2_cache", False))
    route = str(meta.get("gateway_route") or GatewayRoute.LOCAL_DIRECT.value)
    upstream_called = bool(meta.get("upstream_called", False))
    abstained = is_abstention_answer(answer_text) or route == GatewayRoute.FAILSAFE_ABSTAIN.value
    has_local_evidence = (l1_hits > 0) or bool(l2_chunks) or used_cache or bool(recalled_mods)

    if has_local_evidence and (not abstained) and (not upstream_called):
        confidence_tier = "grounded_local"
    elif upstream_called and (not abstained) and allow_upstream:
        confidence_tier = "delegated_upstream"
    else:
        confidence_tier = "needs_upstream"
        if not abstained:
            answer_text = (
                "ローカル NPU・ModShelf・結晶化知識に十分な根拠が見つからないため、"
                "上位モデルまたは外部検索での確認を推奨します。"
            )

    return {
        "confidence_tier": confidence_tier,
        "answer": answer_text,
        "gateway_route": route,
        "recalled_mods": recalled_mods,
        "l1_hits": l1_hits,
        "l2_chunks": l2_chunks,
        "used_verified_l2_cache": used_cache,
        "upstream_called": upstream_called,
        "delegated_worker_id": meta.get("delegated_worker_id"),
        "turn_wall_ms": float(meta.get("turn_wall_ms") or 0.0),
    }


MCP_TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "ek_status",
        "description": (
            "Query the resident engram-kernel-ai micro-daemon status: active device (NPU/GPU), "
            "engine mode, mounted .aimod packages, profile, persona, counters, and RAM usage."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "ek_ask",
        "description": (
            "Ask the resident NPU micro-kernel a question using currently mounted L1/L2 .aimod "
            "knowledge packs and return the grounded answer with routing statistics."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Question or instruction to send to the resident micro-kernel.",
                },
                "persona": {
                    "type": "string",
                    "description": "Optional per-turn persona ID override (e.g., ja_natural_default, concise_tech_ja).",
                },
                "profile": {
                    "type": "string",
                    "enum": sorted(DAEMON_PRESET_POLICIES.keys()),
                    "description": "Optional per-turn routing policy profile override.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ek_mount_mod",
        "description": (
            "Dynamically register and mount a pure-data .aimod directory into the resident kernel. "
            "Enforces pure-data security (rejects .dll/.exe/.so/.pyd/.ps1/.bat safely with isError=true)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Filesystem path to the .aimod package directory.",
                },
                "activate": {
                    "type": "boolean",
                    "default": True,
                    "description": "Whether to activate the mounted Mod immediately (default: true).",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ek_switch_profile",
        "description": (
            "Hot-switch active routing profile, persona, and/or Mod load_order in <5 ms with zero "
            "NPU recompilation. Pass load_order=[] to unmount all active Mods."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "profile": {
                    "type": "string",
                    "enum": sorted(DAEMON_PRESET_POLICIES.keys()),
                    "description": "Target routing profile (gaming, dev_lan, cloud_max).",
                },
                "persona": {
                    "type": "string",
                    "description": "Target persona ID.",
                },
                "load_order": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered list of registered mod_ids (low-to-high priority; [] unmounts all).",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ek_compile_mod",
        "description": (
            "Compile local Markdown or source code files/directories (C#, Python, Rust, C++, etc.) "
            "into a pure-data .aimod cartridge on the fly and optionally mount it immediately."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "input_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "description": "List of source files or directories to compile.",
                },
                "out_dir": {
                    "type": "string",
                    "description": "Output directory path for the compiled .aimod package.",
                },
                "mod_id": {
                    "type": "string",
                    "default": "user.mcp.compiled_pack",
                    "description": "Unique Mod identifier.",
                },
                "display_name": {
                    "type": "string",
                    "default": "MCP Compiled Knowledge Pack",
                    "description": "Human-readable display name.",
                },
                "override_mode": {
                    "type": "string",
                    "enum": ["blend", "replace"],
                    "default": "blend",
                    "description": "L1/L2 conflict resolution mode (blend or replace).",
                },
                "auto_mount": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, immediately mount and activate the newly compiled .aimod.",
                },
            },
            "required": ["input_paths", "out_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ek_triage_query",
        "description": (
            "0-Network first-line local triage query against resident NPU, ModShelf, and "
            "99_user_crystallized knowledge before calling cloud LLMs. Returns "
            "confidence_tier='grounded_local' with grounded answer & citations when local "
            "evidence is sufficient, or confidence_tier='needs_upstream' without fabrication."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Technical question or specification query to triage locally first.",
                },
                "allow_upstream": {
                    "type": "boolean",
                    "default": False,
                    "description": "If false (default), enforces strict 0-Network local triage.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ek_submit_job",
        "description": (
            "Submit a Track C asynchronous dual-brain background job ticket (`/v1/jobs`). "
            "Returns a fast acknowledgment (<650 ms) and `job_id` immediately while executing "
            "1-hop background work with Tier3PIIScrubber protection."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Background research or deep analysis task description.",
                },
                "title": {
                    "type": "string",
                    "description": "Optional short label for progress & HUD card display.",
                },
                "worker_lane": {
                    "type": "string",
                    "enum": ["auto", "lan_worker", "local_igpu", "npu_p2_slice", "ssd_deep_vault"],
                    "default": "auto",
                    "description": "Preferred background worker lane (game-safe 0%-GPU auto-demotion applies).",
                },
                "persona": {
                    "type": "string",
                    "description": "Optional persona ID for acknowledgment and completion summary.",
                },
                "npc_id": {
                    "type": "string",
                    "description": "Optional NPC or session identifier.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ek_job_status",
        "description": (
            "Inspect a specific Track C async job ticket by `job_id`, or list active/recent "
            "background jobs with live 1-line progress summaries and Turn-Taking Gate state."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {
                    "type": "string",
                    "description": "Optional specific job_id to inspect; omit to list jobs.",
                },
                "state": {
                    "type": "string",
                    "enum": ["queued", "running_step", "completed", "failed", "cancelled"],
                    "description": "Optional state filter when listing jobs.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 128,
                    "default": 20,
                    "description": "Maximum number of jobs to return when listing.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ek_cancel_job",
        "description": "Cancel a queued or running Track C async background job by `job_id`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {
                    "type": "string",
                    "description": "Identifier of the job to cancel.",
                },
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "ek_ready_notifications",
        "description": (
            "Evaluate the Track C Turn-Taking Gate and retrieve ready or held job completion "
            "notifications (respecting VAD active speech, TTS playback, and strict_silence)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "flush": {
                    "type": "boolean",
                    "default": True,
                    "description": "Evaluate and flush newly deliverable notifications under the Turn-Taking Gate.",
                },
                "consume": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, clear returned delivered notifications from the buffer.",
                },
                "presence_mode": {
                    "type": "string",
                    "enum": ["active", "quiet", "strict_silence"],
                    "description": "Optional presence_mode override before evaluating the gate.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ek_introspect_mods",
        "description": (
            "Introspect pure-data .aimod cartridges currently registered, mounted, or indexed on "
            "the ModShelf (mod_kind, components, override_mode, active/pinned state; PII-scrubbed)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "mod_id": {
                    "type": "string",
                    "description": "Optional specific mod_id to inspect; omit to inspect all mods.",
                },
                "include_shelf": {
                    "type": "boolean",
                    "default": True,
                    "description": "Include unmounted ModShelf entries in the introspection result.",
                },
            },
            "additionalProperties": False,
        },
    },
)


class EngramKernelMcpServer:
    """Zero-dependency JSON-RPC 2.0 MCP server supporting NDJSON and Content-Length stdio."""

    def __init__(self, backend: McpKernelBackend) -> None:
        self.backend = backend
        self._initialized = False

    def handle_request_obj(self, msg: Any) -> dict[str, Any] | None:
        """Process a single parsed JSON-RPC 2.0 object. Returns None for notifications."""
        if not isinstance(msg, dict):
            return self._jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")

        req_id = msg.get("id")
        is_notification = "id" not in msg
        method = msg.get("method")
        if not isinstance(method, str) or not method:
            if is_notification:
                return None
            return self._jsonrpc_error(req_id, -32600, "Invalid Request: missing string 'method'")

        params = msg.get("params")
        if params is None:
            params = {}
        if not isinstance(params, dict):
            if is_notification:
                return None
            return self._jsonrpc_error(req_id, -32602, "Invalid params: expected JSON object")

        if method == "notifications/initialized":
            self._initialized = True
            return None

        if method.startswith("notifications/"):
            return None

        if is_notification:
            return None

        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or DEFAULT_MCP_PROTOCOL_VERSION)
            negotiated_ver = (
                client_ver if client_ver in SUPPORTED_MCP_PROTOCOL_VERSIONS else DEFAULT_MCP_PROTOCOL_VERSION
            )
            return self._jsonrpc_result(
                req_id,
                {
                    "protocolVersion": negotiated_ver,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": MCP_SERVER_NAME,
                        "version": MCP_SERVER_VERSION,
                    },
                },
            )

        if method == "ping":
            return self._jsonrpc_result(req_id, {})

        if method == "tools/list":
            return self._jsonrpc_result(req_id, {"tools": list(MCP_TOOL_DEFINITIONS)})

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(tool_name, str) or not tool_name:
                return self._jsonrpc_error(req_id, -32602, "Invalid params: missing tool 'name'")
            if not isinstance(arguments, dict):
                return self._jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be an object")
            result = self._dispatch_tool_call(tool_name, arguments)
            return self._jsonrpc_result(req_id, result)

        return self._jsonrpc_error(req_id, -32601, f"Method not found: {method}")

    def _dispatch_tool_call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if tool_name == "ek_status":
                data = self.backend.get_status()
                return self._tool_ok(data)

            if tool_name == "ek_ask":
                query = str(args.get("query") or "").strip()
                if not query:
                    raise McpToolError("invalid_arguments", "Field 'query' is required and must be non-empty")
                persona = str(args["persona"]).strip() if args.get("persona") is not None else None
                profile = str(args["profile"]).strip() if args.get("profile") is not None else None
                data = self.backend.ask(query=query, persona=persona or None, profile=profile or None)
                return self._tool_ok(data)

            if tool_name == "ek_mount_mod":
                mod_path = str(args.get("path") or "").strip()
                if not mod_path:
                    raise McpToolError("invalid_arguments", "Field 'path' is required")
                activate = bool(args.get("activate", True))
                data = self.backend.mount_mod(path=mod_path, activate=activate)
                return self._tool_ok(data)

            if tool_name == "ek_switch_profile":
                profile = str(args["profile"]).strip() if args.get("profile") is not None else None
                persona = str(args["persona"]).strip() if args.get("persona") is not None else None
                load_order_raw = args.get("load_order")
                load_order: list[str] | None = None
                if load_order_raw is not None:
                    if not isinstance(load_order_raw, list):
                        raise McpToolError("invalid_arguments", "Field 'load_order' must be an array of strings")
                    load_order = [str(m) for m in load_order_raw]
                data = self.backend.switch_profile(
                    profile=profile,
                    persona=persona,
                    load_order=load_order,
                )
                return self._tool_ok(data)

            if tool_name == "ek_compile_mod":
                return self._tool_ok(self._run_compile_mod(args))

            if tool_name == "ek_triage_query":
                query = str(args.get("query") or "").strip()
                if not query:
                    raise McpToolError("invalid_arguments", "Field 'query' is required and must be non-empty")
                allow_up = bool(args.get("allow_upstream", False))
                data = self.backend.triage_query(query=query, allow_upstream=allow_up)
                return self._tool_ok(data)

            if tool_name == "ek_submit_job":
                query = str(args.get("query") or "").strip()
                if not query:
                    raise McpToolError("invalid_arguments", "Field 'query' is required and must be non-empty")
                data = self.backend.submit_job(
                    query=query,
                    title=str(args["title"]).strip() if args.get("title") is not None else None,
                    worker_lane=str(args["worker_lane"]).strip() if args.get("worker_lane") is not None else None,
                    persona=str(args["persona"]).strip() if args.get("persona") is not None else None,
                    npc_id=str(args["npc_id"]).strip() if args.get("npc_id") is not None else None,
                )
                return self._tool_ok(data)

            if tool_name == "ek_job_status":
                jid = str(args.get("job_id") or "").strip()
                if jid:
                    data = self.backend.get_job(job_id=jid)
                else:
                    state = str(args["state"]).strip() if args.get("state") is not None else None
                    limit = int(args.get("limit", 20))
                    data = self.backend.list_jobs(state=state or None, limit=limit)
                return self._tool_ok(data)

            if tool_name == "ek_cancel_job":
                jid = str(args.get("job_id") or "").strip()
                if not jid:
                    raise McpToolError("invalid_arguments", "Field 'job_id' is required and must be non-empty")
                data = self.backend.cancel_job(job_id=jid)
                return self._tool_ok(data)

            if tool_name == "ek_ready_notifications":
                data = self.backend.ready_notifications(
                    flush=bool(args.get("flush", True)),
                    consume=bool(args.get("consume", False)),
                    presence_mode=str(args["presence_mode"]).strip() if args.get("presence_mode") is not None else None,
                )
                return self._tool_ok(data)

            if tool_name == "ek_introspect_mods":
                mid = str(args["mod_id"]).strip() if args.get("mod_id") is not None else None
                inc_shelf = bool(args.get("include_shelf", True))
                data = self.backend.introspect_mods(mod_id=mid or None, include_shelf=inc_shelf)
                return self._tool_ok(data)

            raise McpToolError("unknown_tool", f"Unknown tool: {tool_name!r}")
        except McpToolError as exc:
            return self._tool_error(exc.to_payload())
        except ModSecurityViolationError as exc:
            return self._tool_error({"error": "mod_security_violation", "message": str(exc), "status_code": 403})
        except Exception as exc:
            return self._tool_error({"error": type(exc).__name__, "message": str(exc)})

    def _run_compile_mod(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_inputs = args.get("input_paths")
        if not isinstance(raw_inputs, list) or not raw_inputs:
            raise McpToolError("invalid_arguments", "Field 'input_paths' must be a non-empty array of paths")
        input_paths: list[Path] = []
        for item in raw_inputs:
            p = Path(str(item))
            if not p.exists():
                raise McpToolError("file_not_found", f"Input path does not exist: '{p}'")
            input_paths.append(p)

        out_dir_str = str(args.get("out_dir") or "").strip()
        if not out_dir_str:
            raise McpToolError("invalid_arguments", "Field 'out_dir' is required")
        out_dir = Path(out_dir_str)

        mod_id = str(args.get("mod_id") or "user.mcp.compiled_pack").strip()
        display_name = str(args.get("display_name") or "MCP Compiled Knowledge Pack").strip()
        override_mode = str(args.get("override_mode") or "blend").strip().lower()
        if override_mode not in ("blend", "replace"):
            raise McpToolError("invalid_arguments", f"Invalid override_mode {override_mode!r}; expected 'blend' or 'replace'")
        auto_mount = bool(args.get("auto_mount", False))

        rep = compile_aimod_fast(
            input_paths=input_paths,
            out_mod_dir=out_dir,
            mod_id=mod_id,
            display_name=display_name,
            override_mode=override_mode,
        )
        result: dict[str, Any] = {
            "status": "ok",
            "out_dir": str(out_dir.resolve()),
            "compile_report": dict(rep.__dict__),
            "auto_mounted": False,
        }
        if auto_mount:
            mount_res = self.backend.mount_mod(path=str(out_dir.resolve()), activate=True)
            result["auto_mounted"] = True
            result["mount"] = mount_res
        return result

    @staticmethod
    def _tool_ok(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "isError": False,
        }

    @staticmethod
    def _tool_error(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
            "isError": True,
        }

    @staticmethod
    def _jsonrpc_result(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": int(code), "message": str(message)}}

    def serve_stdio(
        self,
        in_stream: BinaryIO | None = None,
        out_stream: BinaryIO | None = None,
    ) -> int:
        """Run the blocking JSON-RPC 2.0 loop over binary stdio streams."""
        src = in_stream if in_stream is not None else sys.stdin.buffer
        dst = out_stream if out_stream is not None else sys.stdout.buffer

        while True:
            frame = _read_stdio_frame(src)
            if frame is None:
                return 0
            raw_payload, framing_mode = frame
            try:
                parsed = json.loads(raw_payload.decode("utf-8"))
            except Exception as exc:
                err_resp = self._jsonrpc_error(None, -32700, f"Parse error: {exc}")
                _write_stdio_frame(dst, err_resp, framing_mode)
                continue

            resp = self.handle_request_obj(parsed)
            if resp is not None:
                _write_stdio_frame(dst, resp, framing_mode)


def _read_stdio_frame(stream: BinaryIO) -> tuple[bytes, str] | None:
    """Read one JSON-RPC message in either NDJSON ('ndjson') or Content-Length ('lsp') mode."""
    while True:
        line = stream.readline()
        if not line:
            return None
        stripped = line.strip()
        if not stripped:
            continue

        # Auto-detect HTTP/LSP-style Content-Length framing
        if stripped.lower().startswith(b"content-length:"):
            try:
                content_length = int(stripped.split(b":", 1)[1].strip())
            except ValueError:
                return b"", "lsp"
            # Consume remaining headers until blank line
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            if content_length < 0 or content_length > _MAX_CONTENT_LENGTH_BYTES:
                return b"", "lsp"
            payload = _read_exact(stream, content_length)
            if payload is None:
                return None
            return payload, "lsp"

        # Default standard MCP stdio framing: 1 line = 1 JSON message
        return stripped, "ndjson"


def _read_exact(stream: BinaryIO, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _write_stdio_frame(stream: BinaryIO, obj: dict[str, Any], framing_mode: str) -> None:
    body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if framing_mode == "lsp":
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        stream.write(header + body)
    else:
        stream.write(body + b"\n")
    stream.flush()


def encode_lsp_frame(obj: dict[str, Any]) -> bytes:
    """Helper for tests/clients constructing Content-Length framed JSON-RPC messages."""
    body = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body


def run_mcp_in_memory_roundtrip(
    server: EngramKernelMcpServer,
    messages: list[dict[str, Any]],
    *,
    framing_mode: str = "ndjson",
) -> list[dict[str, Any]]:
    """In-memory stdio roundtrip helper for unit tests and CI self-checks."""
    in_buf = io.BytesIO()
    for m in messages:
        if framing_mode == "lsp":
            in_buf.write(encode_lsp_frame(m))
        else:
            in_buf.write((json.dumps(m, ensure_ascii=False) + "\n").encode("utf-8"))
    in_buf.seek(0)
    out_buf = io.BytesIO()
    server.serve_stdio(in_buf, out_buf)
    out_buf.seek(0)
    responses: list[dict[str, Any]] = []
    while True:
        fr = _read_stdio_frame(out_buf)
        if fr is None:
            break
        raw_b, mode = fr
        assert mode == framing_mode, f"Expected response framing {framing_mode!r}, got {mode!r}"
        responses.append(json.loads(raw_b.decode("utf-8")))
    return responses
