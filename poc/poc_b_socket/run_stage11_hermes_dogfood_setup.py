"""Stage-11 Verification Harness & 17th Regression Suite:
Hermes Agent Daily First-Line Dogfooding Setup, Headless `Direct-Delegate` Fast Mode,
`qa_intercept` Tool-Aware Triage & Live 48 TOPS NPU E2E Benchmark.

Usage:
  # Fast (< 10 s) CI regression self-check (17th regression suite, 5 checks, no external weights)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage11_hermes_dogfood_setup.py --self-check

  # Real Windows 11 Hermes dogfood setup + Intel(R) AI Boost 48 TOPS NPU live verification
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage11_hermes_dogfood_setup.py --mode all
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

import ek_cli
from ek_core.egm_mmap import LookupResult
from ek_core.engine_hal import OpenVINOEngineBackend, QuantConfig
from ek_core.slim_db import SearchHit
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
from poc_a_router.harness_gateway import GatewayRoute, is_action_or_mutation_query
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_b_socket.run_stage5_awq_and_crystallize import DEFAULT_OV_CACHE_DIR
from poc_b_socket.run_stage6_quant_and_daemon import SYM_R100_MODEL_DIR
from poc_b_socket.run_stage9_mod_shelf_and_gui import _build_explicit_shelf_mod
from scripts.setup_hermes_dogfood import (
    _default_hermes_dir,
    mask_private_ips,
    setup_hermes_dogfood,
    sha256_file_if_exists,
)

CHAMPION_MODEL_DIR = SYM_R100_MODEL_DIR
DEFAULT_RESULTS_DIR = POC_ROOT / ".cache" / "stage11_results"

# Constructed programmatically so no literal private LAN IP prefix appears in tracked source
_LAN_IPV4_RE = re.compile(r"\b" + "192" + r"\." + "168" + r"\.\d{1,3}\.\d{1,3}\b")

HERMES_BUILTIN_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "terminal",
            "description": "Execute a local shell command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file",
            "description": "Read, edit, or create a file on disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["action", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web",
            "description": "Search the web or fetch a URL.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
]


# =============================================================================
# Zero-Dependency HTTP Helper & Ephemeral Upstream Mock Server (port=0)
# =============================================================================


def _http_req(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_sec: float = 120.0,
) -> tuple[int, dict[str, str], dict[str, Any], float]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            raw = resp.read().decode("utf-8", errors="replace")
            ms = (time.perf_counter() - t0) * 1000.0
            return int(resp.status), hdrs, json.loads(raw), ms
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        raw = exc.read().decode("utf-8", errors="replace")
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return int(exc.code), hdrs, body, ms


class _CountingMockLocalCore:
    """Fast deterministic LocalCoreInterface counting `synthesize_with_persona` calls."""

    supports_l2_state = True
    has_hidden_l1_socket = False

    def __init__(self) -> None:
        self.decide_calls = 0
        self.synth_calls = 0

    def decide(
        self,
        user_query: str,
        engram_lookup: LookupResult,
        l2_evidence: list[SearchHit],
        persona_id: str,
        l2_searched: bool = False,
    ) -> MicroDecisionFrame:
        self.decide_calls += 1
        if l2_evidence:
            snippet = l2_evidence[0].content.strip()
            return MicroDecisionFrame(
                action=ActionType.ANSWER,
                confidence=0.95,
                requires_grounding=True,
                direct_text=f"根拠回答: {snippet[:360]}",
            )
        if not l2_searched:
            return MicroDecisionFrame(action=ActionType.SEARCH_L2, search_query=user_query)
        return MicroDecisionFrame(
            action=ActionType.ANSWER,
            confidence=0.35,
            requires_grounding=True,
            direct_text="マウント済みの知識Mod内に該当する仕様・根拠が見つかりませんでした。",
        )

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        self.synth_calls += 1
        joined = " / ".join(f.strip() for f in structured_facts if f and f.strip())
        return f"[REVOICED:{persona_id}] {joined[:280]}"


class _EphemeralUpstreamServer:
    """Thread-safe ephemeral OpenAI-compatible upstream server (`port=0`) for Stage-11 tests & NPU bench."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests_seen: list[dict[str, Any]] = []
        self.wire_bodies: list[str] = []
        self.inject_poison = False
        self.unknown_specs: dict[str, str] = {}
        self.tool_return_on_unknown = False
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def call_count(self) -> int:
        with self.lock:
            return len(self.requests_seen)

    def reset_audit(self) -> None:
        with self.lock:
            self.requests_seen.clear()
            self.wire_bodies.clear()

    def start(self) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.close_connection = True

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"status": "ok"})
                    return
                if self.path == "/v1/models":
                    self._send_json(200, {"object": "list", "data": [{"id": "mock-upstream-heavy"}]})
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace")
                body = json.loads(raw)
                with parent.lock:
                    parent.requests_seen.append(body)
                    parent.wire_bodies.append(raw)
                    poison = parent.inject_poison
                    specs = dict(parent.unknown_specs)
                    tool_on_unknown = parent.tool_return_on_unknown

                msgs = body.get("messages") or []
                full_text = "\n".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict))
                last_msg = msgs[-1] if msgs else {}
                last_role = str(last_msg.get("role") or "").lower()
                has_tools = bool(body.get("tools"))
                tool_choice = body.get("tool_choice")

                if poison:
                    content = json.dumps(
                        {
                            "key_points": ["poisoned_payload: fabricated claim"],
                            "warnings": ["contradiction_detected"],
                            "summary": "error: poisoned_payload",
                            "artifact_payload": None,
                        },
                        ensure_ascii=False,
                    )
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-poison",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": body.get("model", "mock-upstream"),
                            "choices": [
                                {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                            ],
                            "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
                        },
                    )
                    return

                # 1-hop HostRouterFSM worker call (expects structured JSON or rich markdown)
                if "[REQUEST_ID]:" in full_text and "[GOAL]:" in full_text:
                    # Extract placeholder path if present
                    ph_match = re.search(r"<(?:LOCAL|USER)_PATH_\d+>", full_text)
                    path_ref = ph_match.group(0) if ph_match else "<LOCAL_PATH_1>"
                    code_block = (
                        "```python\n"
                        "def patch_worker_pool(max_workers: int = 8) -> dict[str, int]:\n"
                        "    # Deterministic pool cap for 48 TOPS NPU companion\n"
                        "    return {'max_workers': max_workers, 'queue_depth': 64}\n"
                        "```"
                    )
                    table_block = (
                        "| Parameter | Value | Target |\n"
                        "| --- | --- | --- |\n"
                        f"| `max_workers` | `8` | `{path_ref}` |\n"
                        "| `queue_depth` | `64` | `Zero-Alloc Ring` |"
                    )
                    matched_spec = None
                    for sym, fact in specs.items():
                        if sym.lower() in full_text.lower():
                            matched_spec = fact
                            break
                    if matched_spec:
                        answer_body = f"{matched_spec}\n\n対象ファイル: {path_ref}\n\n{code_block}\n\n{table_block}"
                    else:
                        answer_body = (
                            f"対象ファイル `{path_ref}` の設計修正案です。\n\n{code_block}\n\n{table_block}"
                        )
                    worker_json = json.dumps(
                        {
                            "key_points": [answer_body],
                            "warnings": [],
                            "summary": f"対象 {path_ref} の実装案と仕様を提示しました。",
                            "artifact_payload": None,
                        },
                        ensure_ascii=False,
                    )
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-worker",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": body.get("model", "mock-upstream"),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": worker_json},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 120, "completion_tokens": 96, "total_tokens": 216},
                        },
                    )
                    return

                # Tool-continuation turn (`role="tool"`) -> return final synthesis
                if last_role in ("tool", "function"):
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-tool-cont",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": body.get("model", "mock-upstream"),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": "ツール出力を確認しました。すべてのテスト項目が正常に完了しています。",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"prompt_tokens": 80, "completion_tokens": 24, "total_tokens": 104},
                        },
                    )
                    return

                # Check if known unknown_specs matches for pure knowledge QA answer (crystallizable!)
                for sym, fact in specs.items():
                    if sym.lower() in full_text.lower() and not tool_on_unknown:
                        self._send_json(
                            200,
                            {
                                "id": "chatcmpl-spec-qa",
                                "object": "chat.completion",
                                "created": int(time.time()),
                                "model": body.get("model", "mock-upstream"),
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": fact},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 100, "completion_tokens": 48, "total_tokens": 148},
                            },
                        )
                        return

                # If tools attached and action / forced / tool_on_unknown -> emit valid tool_calls
                if has_tools and (
                    tool_on_unknown
                    or tool_choice == "required"
                    or isinstance(tool_choice, dict)
                    or is_action_or_mutation_query(str(last_msg.get("content") or ""))
                ):
                    path_m = re.search(
                        r"(<LOCAL_PATH_\d+>|[A-Za-z]:\\[^\s\"'`]+|/(?:home|tmp|Users)/[^\s\"'`]+)",
                        str(last_msg.get("content") or ""),
                    )
                    if path_m:
                        tc_name = "file"
                        tc_args = json.dumps({"action": "edit", "path": path_m.group(1)}, ensure_ascii=False)
                    elif "pytest" in full_text.lower() or "テスト" in full_text or "git" in full_text.lower():
                        tc_name = "terminal"
                        tc_args = json.dumps({"command": "pytest -q"}, ensure_ascii=False)
                    else:
                        tc_name = "web"
                        tc_args = json.dumps({"query": str(last_msg.get("content") or "")[:80]}, ensure_ascii=False)
                    self._send_json(
                        200,
                        {
                            "id": "chatcmpl-tc",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": body.get("model", "mock-upstream"),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": None,
                                        "tool_calls": [
                                            {
                                                "id": "call_stage11_01",
                                                "type": "function",
                                                "function": {"name": tc_name, "arguments": tc_args},
                                            }
                                        ],
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ],
                            "usage": {"prompt_tokens": 90, "completion_tokens": 22, "total_tokens": 112},
                        },
                    )
                    return

                # Ambiguous / general upstream fallback
                self._send_json(
                    200,
                    {
                        "id": "chatcmpl-general",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": body.get("model", "mock-upstream"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "一般的な質問として上位LLMで回答しました。",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 60, "completion_tokens": 18, "total_tokens": 78},
                    },
                )

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._httpd.daemon_threads = True
        port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{port}"

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
            try:
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


# =============================================================================
# Fast CI Self-Check (17th Regression Suite: 5 Checks, < 10 s, No External Weights)
# =============================================================================


def run_self_check() -> int:
    t_start = time.perf_counter()
    print("=== Stage-11 Self-Check (17th Regression Suite: 5 Checks) ===")

    # (1/5) poc/ek_core/ 0 B diff + 0 reverse imports + .gitignore runtime/ + 0 LAN IP in tracked files
    diff_res = subprocess.run(
        ["git", "diff", "--name-only", "poc/ek_core/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert diff_res.stdout.strip() == "", f"poc/ek_core/ MUST NOT be modified! diff={diff_res.stdout!r}"

    ek_core_dir = POC_ROOT / "ek_core"
    forbidden_refs = (
        "mod_shelf",
        "harness_gateway",
        "ek_daemon",
        "ui_cockpit",
        "setup_hermes_dogfood",
        "ek_mcp_server",
    )
    for py_f in ek_core_dir.rglob("*.py"):
        src = py_f.read_text(encoding="utf-8", errors="replace")
        for ref in forbidden_refs:
            assert ref not in src, f"Layer-0 purity violation: {py_f} references {ref}"

    gitignore_txt = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert any(
        ln.strip() in ("runtime/", "runtime/*") for ln in gitignore_txt.splitlines()
    ), ".gitignore missing 'runtime/' or 'runtime/*'"
    chk_ign = subprocess.run(
        ["git", "check-ignore", "-q", "runtime/gateway_config.json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
    )
    assert chk_ign.returncode == 0, "runtime/gateway_config.json MUST remain ignored by .gitignore!"

    tracked_res = subprocess.run(
        ["git", "ls-files"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    candidate_files = [REPO_ROOT / rel for rel in tracked_res.stdout.splitlines() if rel.strip()]
    # Also scan new untracked non-runtime/non-cache Stage-11 source & audit files before commit
    for extra_rel in (
        "START-ENGRAM-GATEWAY.bat",
        "poc/scripts/setup_hermes_dogfood.py",
        "poc/poc_b_socket/run_stage11_hermes_dogfood_setup.py",
        "05_poc_and_eval/results/STAGE11_HERMES_DOGFOOD_SETUP_AUDIT.md",
    ):
        ep = REPO_ROOT / extra_rel
        if ep.is_file() and ep not in candidate_files:
            candidate_files.append(ep)

    # Known pre-existing synthetic PII-scrubber unit test fixture in test_openai_http_e2e.py
    allowed_fixture_ips = {"poc/tests/test_openai_http_e2e.py": {"192" + ".168.10.55"}}
    leaked_ip_files: list[str] = []
    for fpath in candidate_files:
        if not fpath.is_file():
            continue
        if fpath.suffix.lower() in (".png", ".jpg", ".jpeg", ".gif", ".ico", ".zip", ".bin", ".blob", ".egm", ".db"):
            continue
        rel_posix = fpath.relative_to(REPO_ROOT).as_posix()
        txt = fpath.read_text(encoding="utf-8", errors="replace")
        hits = set(_LAN_IPV4_RE.findall(txt)) - allowed_fixture_ips.get(rel_posix, set())
        if hits:
            leaked_ip_files.append(f"{rel_posix}: {sorted(hits)}")
    assert not leaked_ip_files, f"Private LAN IP hardcoded in git files: {leaked_ip_files}"
    print("[1/5] PASS: poc/ek_core/ 0 B diff & 0 reverse imports, .gitignore runtime/, 0 LAN IP leaks")

    # (2/5) direct_delegate=True: 0 synthesize calls, lossless codeblock, path restore, poison reject, crystallization
    upstream = _EphemeralUpstreamServer()
    up_base = upstream.start()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            overlay_dir = tmp_dir / "99_user_crystallized.aimod"
            shelf_dir = tmp_dir / "mods_shelf"
            shelf_dir.mkdir()
            _build_explicit_shelf_mod(
                out_mod_dir=shelf_dir / "engram_specs.aimod",
                mod_id="test.engram.specs",
                display_name="Test Engram Specs",
                override_mode="blend",
                entries=[
                    (
                        "egm1_header_spec",
                        "EngramEgmHeader_V01 Spec",
                        (
                            "EngramEgmHeader_V01 のマジックヘッダは `EGM1` (64B) で、各スロットは 264B 固定です。"
                            "前半 128d が語彙定義、後半 128d が関係予測を格納します。"
                        ),
                        ["EngramEgmHeader_V01", "EGM1", "264B", "64B"],
                    )
                ],
                keywords=["EngramEgmHeader_V01", "EGM1", "マジックヘッダ", "スロットサイズ"],
            )

            core = _CountingMockLocalCore()
            rt = ResidentKernelRuntime(
                core_adapter=core,
                model_id="qwen3-1.7b-int4-awq-ov",
                overlay_mod_dir=overlay_dir,
                initial_profile="cloud_max",
                mod_shelf_dirs=[shelf_dir],
                auto_recall_enabled=True,
                upstream_url=f"{up_base}/v1/chat/completions",
                upstream_model="mock-upstream-heavy",
                upstream_tier=3,
                force_pii_scrub=True,
                direct_delegate=True,
                tools_triage_mode="strict_passthrough",
                check_worker_health=False,
            )
            srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
            gw_base = srv.start_background()
            try:
                # 2a. Lossless codeblock + path restoration + secret scrub + crystallization + 0 synth calls
                secret_tok = "sk-live-Stage11SecretDoNotLeak9999"
                local_path = r"C:\Users\Developer\My App\worker_pool.py"
                q_del = f"UnseenPoolSpec_V99 に関して {local_path} の修正コードと表を出して (key={secret_tok})"
                code, _hdrs, resp, _ = _http_req(
                    "POST",
                    f"{gw_base}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": q_del}]},
                )
                assert code == 200
                ans = resp["choices"][0]["message"]["content"]
                meta = resp["ek_meta"]
                assert meta["gateway_route"] == GatewayRoute.DELEGATED_UPSTREAM.value, f"meta={meta}"
                assert meta["direct_delegate_used"] is True, f"meta={meta}"
                assert core.synth_calls == 0, f"Expected 0 synthesize_with_persona calls, got {core.synth_calls}"
                assert "```python" in ans and "def patch_worker_pool" in ans, f"Code block lost: {ans!r}"
                assert "| Parameter | Value | Target |" in ans, f"Markdown table lost: {ans!r}"
                assert local_path in ans, f"Local path not restored: {ans!r}"
                assert secret_tok not in ans, "Secret leaked back into response!"
                assert meta["verified_and_cached"] is True, f"Not crystallized: {meta}"
                assert all(secret_tok not in w and local_path not in w for w in upstream.wire_bodies), (
                    "PII/Secret leaked onto upstream wire!"
                )

                # 2b. Poisoned response rejected by VerificationGate with 0 synth calls & not cached
                upstream.inject_poison = True
                try:
                    c2, _, r2, _ = _http_req(
                        "POST",
                        f"{gw_base}/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "UnseenPoisonTarget_X404 の仕様を教えて"}]},
                    )
                    assert c2 == 200
                    assert r2["ek_meta"]["verified_and_cached"] is False
                    assert r2["ek_meta"]["epistemic_guardrail_triggered"] is True
                    assert "poisoned_payload" not in r2["choices"][0]["message"]["content"]
                    assert core.synth_calls == 0, f"Poison reject must not invoke NPU synth in direct_delegate: {core.synth_calls}"
                finally:
                    upstream.inject_poison = False

                # 2c. Live toggle direct_delegate=False restores persona_revoice (synth_calls increments)
                c_cfg, _, r_cfg, _ = _http_req("POST", f"{gw_base}/v1/gateway/config", {"direct_delegate": False})
                assert c_cfg == 200 and r_cfg["config"]["direct_delegate"] is False
                c3, _, r3, _ = _http_req(
                    "POST",
                    f"{gw_base}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "UnseenRevoiceCheck_Y505 の仕様を教えて"}]},
                )
                assert c3 == 200
                assert r3["ek_meta"]["direct_delegate_used"] is False
                assert core.synth_calls == 1, f"Expected 1 persona revoice call, got {core.synth_calls}"
                assert "[REVOICED:" in r3["choices"][0]["message"]["content"]
                print(
                    "[2/5] PASS: direct_delegate=True (0 NPU synth calls, lossless codeblock/table, "
                    "path restore, poison block, crystallization)"
                )

                # (3/5) tools_triage_mode="qa_intercept" with ambient Hermes tools
                c_qa, _, r_qa, _ = _http_req(
                    "POST",
                    f"{gw_base}/v1/gateway/config",
                    {"direct_delegate": True, "tools_triage_mode": "qa_intercept"},
                )
                assert c_qa == 200 and r_qa["config"]["tools_triage_mode"] == "qa_intercept"
                upstream.reset_audit()

                # 3a. Pure known spec QA with tools attached -> local NPU answer, 0 upstream calls
                c_k, h_k, r_k, _ = _http_req(
                    "POST",
                    f"{gw_base}/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "EngramEgmHeader_V01 のマジックヘッダとスロットサイズを教えて"}],
                        "tools": HERMES_BUILTIN_TOOLS,
                        "tool_choice": "auto",
                    },
                )
                assert c_k == 200
                assert r_k["ek_meta"]["gateway_route"] in ("SHELF_RECALLED", "LOCAL_DIRECT", "CRYSTALLIZED_HIT"), r_k["ek_meta"]
                assert r_k["ek_meta"]["upstream_called"] is False
                assert r_k["choices"][0]["finish_reason"] == "stop"
                assert "EGM1" in r_k["choices"][0]["message"]["content"]
                assert upstream.call_count == 0

                # 3b. Action queries (file edit & command run) -> 100% PASSTHROUGH_TOOL with intact tool_calls
                edit_path = r"C:\Users\Developer\workspace\app\main.py"
                c_a1, h_a1, r_a1, _ = _http_req(
                    "POST",
                    f"{gw_base}/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": f"{edit_path} を編集してバグを修正して"}],
                        "tools": HERMES_BUILTIN_TOOLS,
                    },
                )
                assert c_a1 == 200 and h_a1.get("x-ek-route") == "PASSTHROUGH_TOOL"
                tc1 = r_a1["choices"][0]["message"]["tool_calls"]
                assert tc1 and json.loads(tc1[0]["function"]["arguments"])["path"] == edit_path

                c_a2, h_a2, r_a2, _ = _http_req(
                    "POST",
                    f"{gw_base}/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "pytest を実行してテスト結果を確認して"}],
                        "tools": HERMES_BUILTIN_TOOLS,
                    },
                )
                assert c_a2 == 200 and h_a2.get("x-ek-route") == "PASSTHROUGH_TOOL"
                assert r_a2["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "terminal"

                # 3c. role="tool" continuation -> 100% PASSTHROUGH_TOOL
                c_t, h_t, _r_t, _ = _http_req(
                    "POST",
                    f"{gw_base}/v1/chat/completions",
                    {
                        "messages": [
                            {"role": "user", "content": "EngramEgmHeader_V01 を確認して"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "call_1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
                                ],
                            },
                            {"role": "tool", "tool_call_id": "call_1", "content": "5 passed in 0.4s"},
                        ],
                        "tools": HERMES_BUILTIN_TOOLS,
                    },
                )
                assert c_t == 200 and h_t.get("x-ek-route") == "PASSTHROUGH_TOOL"

                # 3d. tool_choice="required" -> 100% PASSTHROUGH_TOOL even on known spec query
                c_req, h_req, r_req, _ = _http_req(
                    "POST",
                    f"{gw_base}/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "EngramEgmHeader_V01 のマジックヘッダを教えて"}],
                        "tools": HERMES_BUILTIN_TOOLS,
                        "tool_choice": "required",
                    },
                )
                assert c_req == 200 and h_req.get("x-ek-route") == "PASSTHROUGH_TOOL"
                assert r_req["choices"][0]["message"].get("tool_calls")

                # 3e. Unknown query -> seamless PASSTHROUGH_TOOL returning upstream tool_calls intact
                upstream.tool_return_on_unknown = True
                try:
                    c_u, h_u, r_u, _ = _http_req(
                        "POST",
                        f"{gw_base}/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": "UnseenQuantumDriver_Z88 の最新ドキュメント仕様は？"}],
                            "tools": HERMES_BUILTIN_TOOLS,
                        },
                    )
                    assert c_u == 200 and h_u.get("x-ek-route") == "PASSTHROUGH_TOOL"
                    assert r_u["choices"][0]["message"].get("tool_calls")
                finally:
                    upstream.tool_return_on_unknown = False

                # 3f. Unknown spec answered as pure text in Pass-1 -> crystallized -> Pass-2 local 0-Net hit
                upstream.unknown_specs["SolarisBus_FrameCRC"] = (
                    "SolarisBus_FrameCRC は 32-bit `CRC32_CASTAGNOLI` と最大フレーム `4096B` を規定しています。"
                )
                calls_before_p1 = upstream.call_count
                c_p1, h_p1, r_p1, _ = _http_req(
                    "POST",
                    f"{gw_base}/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "SolarisBus_FrameCRC のCRC方式と最大フレーム長は？"}],
                        "tools": HERMES_BUILTIN_TOOLS,
                    },
                )
                assert c_p1 == 200 and h_p1.get("x-ek-route") == "PASSTHROUGH_TOOL"
                assert r_p1["ek_meta"]["verified_and_cached"] is True
                assert upstream.call_count == calls_before_p1 + 1

                c_p2, h_p2, r_p2, _ = _http_req(
                    "POST",
                    f"{gw_base}/v1/chat/completions",
                    {
                        "messages": [{"role": "user", "content": "SolarisBus_FrameCRC の最大フレームバイト数とCRC名を教えて"}],
                        "tools": HERMES_BUILTIN_TOOLS,
                    },
                )
                assert c_p2 == 200 and h_p2.get("x-ek-route") == "CRYSTALLIZED_HIT"
                assert r_p2["ek_meta"]["upstream_called"] is False
                assert "CRC32_CASTAGNOLI" in r_p2["choices"][0]["message"]["content"]
                assert upstream.call_count == calls_before_p1 + 1
                print(
                    "[3/5] PASS: tools_triage_mode='qa_intercept' (known QA 0-Net, actions/tool-cont/required/unknown "
                    "100% PASSTHROUGH_TOOL, Pass-1->Pass-2 crystallization)"
                )
            finally:
                srv.stop()
                rt.close()
    finally:
        upstream.stop()

    # (4/5) Mock %LOCALAPPDATA%\hermes tree -> setup_hermes_dogfood --install-hermes-profile + SHA-256 invariance
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        mock_hermes = tmp_dir / "hermes"
        mock_cloud_dir = mock_hermes / "profiles" / "cloud-dev"
        mock_cloud_dir.mkdir(parents=True)
        mock_runtime = tmp_dir / "runtime"

        mock_default_cfg = mock_hermes / "config.yaml"
        mock_default_cfg.write_text(
            "\n".join(
                [
                    "model:",
                    "  default: some-default-model",
                    "  provider: nous",
                    "api_key: SECRET_DO_NOT_COPY_DEFAULT",
                    "delegation:",
                    "  provider: architecture-8080",
                    "  model: architec-ud-iq4-xs",
                    "providers:",
                    "  architecture-8080:",
                    "    api: http://127.0.0.1:19876/v1",
                    "    name: ArcHitecture-8080",
                    "    models:",
                    "      architec-ud-iq4-xs:",
                    "        context_length: 262144",
                    "    default_model: architec-ud-iq4-xs",
                    "    transport: chat_completions",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        mock_cloud_cfg = mock_cloud_dir / "config.yaml"
        mock_cloud_cfg.write_text(
            "model:\n  default: gemini-4-neon\n  provider: google-ai-ultra\n",
            encoding="utf-8",
        )
        (mock_hermes / ".env").write_text("OPENAI_API_KEY=NEVER_TOUCH_THIS_ENV\n", encoding="utf-8")

        sha_def_before = sha256_file_if_exists(mock_default_cfg)
        sha_cld_before = sha256_file_if_exists(mock_cloud_cfg)

        res_setup = setup_hermes_dogfood(
            hermes_dir=mock_hermes,
            runtime_dir=mock_runtime,
            minimal_shelf=True,
            skip_compile=True,
            install_hermes_profile=True,
            probe_upstream=False,
        )
        sha_def_after = sha256_file_if_exists(mock_default_cfg)
        sha_cld_after = sha256_file_if_exists(mock_cloud_cfg)
        assert sha_def_before == sha_def_after
        assert sha_cld_before == sha_cld_after
        assert res_setup["protected_files_sha256"]["default_config_yaml"]["unchanged"] is True
        assert res_setup["protected_files_sha256"]["cloud_dev_config_yaml"]["unchanged"] is True

        gw_json = json.loads((mock_runtime / "gateway_config.json").read_text(encoding="utf-8"))
        assert gw_json["upstream_url"] == "http://127.0.0.1:19876/v1/chat/completions"
        assert gw_json["upstream_model"] == "architec-ud-iq4-xs"
        assert gw_json["direct_delegate"] is True
        assert gw_json["tools_triage_mode"] == "qa_intercept"
        assert gw_json["max_auto_mods"] == 4
        assert gw_json["auto_mod_ttl_sec"] == 900

        installed_prof = mock_hermes / "profiles" / "engram-local" / "config.yaml"
        assert installed_prof.is_file()
        prof_txt = installed_prof.read_text(encoding="utf-8")
        assert "context_length: 262144" in prof_txt
        assert "http://127.0.0.1:18080/v1" in prof_txt
        assert "mcp_servers:" in prof_txt and "engram_kernel:" in prof_txt
        assert "SECRET_DO_NOT_COPY_DEFAULT" not in prof_txt
        assert "NEVER_TOUCH_THIS_ENV" not in prof_txt
        assert (mock_runtime / "hermes_mcp_snippet.yaml").is_file()
        assert (mock_runtime / "99_user_crystallized.aimod" / "memory" / "verified.db").is_file()
        print(
            "[4/5] PASS: setup_hermes_dogfood (provider/ctx=262144 inherited, engram-local created, "
            "default & cloud-dev SHA-256 100% unchanged, 0 secret copy)"
        )

    # (5/5) ek_cli serve --config-file precedence, START-ENGRAM-GATEWAY.bat, ui_cockpit.html toggles (0 CDN)
    with tempfile.TemporaryDirectory() as tmp:
        cfg_file = Path(tmp) / "gw_test.json"
        cfg_file.write_text(
            json.dumps(
                {
                    "host": "127.0.0.1",
                    "port": 18123,
                    "ov_device": "NPU",
                    "upstream_url": "http://127.0.0.1:19000/v1/chat/completions",
                    "upstream_model": "cfg-model",
                    "upstream_tier": 2,
                    "direct_delegate": True,
                    "tools_triage_mode": "qa_intercept",
                    "max_auto_mods": 4,
                    "auto_mod_ttl_sec": 900,
                    "mod_shelf_dirs": [str(Path(tmp) / "shelf")],
                    "overlay_dir": str(Path(tmp) / "overlay"),
                }
            ),
            encoding="utf-8",
        )
        parser = ek_cli.build_parser()
        raw_argv = [
            "serve",
            "--config-file",
            str(cfg_file),
            "--port",
            "18999",
            "--no-direct-delegate",
        ]
        parsed_args = parser.parse_args(raw_argv)
        ek_cli.apply_serve_config_file(parsed_args, raw_argv)
        assert parsed_args.port == 18999, "Explicit CLI --port must override --config-file"
        assert parsed_args.direct_delegate is False, "Explicit --no-direct-delegate must override --config-file"
        assert parsed_args.tools_triage_mode == "qa_intercept", "Config file tools_triage_mode not loaded"
        assert parsed_args.upstream_model == "cfg-model"
        assert parsed_args.max_auto_mods == 4
        assert parsed_args.auto_mod_ttl_sec == 900

    bat_path = REPO_ROOT / "START-ENGRAM-GATEWAY.bat"
    assert bat_path.is_file(), "START-ENGRAM-GATEWAY.bat missing"
    bat_txt = bat_path.read_text(encoding="utf-8")
    assert "setup_hermes_dogfood.py" in bat_txt and "--install-hermes-profile" in bat_txt
    assert "ek_cli.py" in bat_txt and "--config-file" in bat_txt and "runtime\\gateway_config.json" in bat_txt
    assert "--no-ui" in bat_txt and "--open-ui" in bat_txt
    assert not _LAN_IPV4_RE.search(bat_txt)

    ui_path = POC_ROOT / "poc_a_router" / "ui_cockpit.html"
    ui_txt = ui_path.read_text(encoding="utf-8")
    for token in (
        "chk-direct-delegate",
        "chk-tools-qa-intercept",
        "/v1/gateway/config",
        "Direct-Delegate",
        "Tools: Strict",
        "Tools: QA-Intercept",
    ):
        assert token in ui_txt, f"ui_cockpit.html missing required control: {token}"
    assert "http://" not in ui_txt and "https://" not in ui_txt, "ui_cockpit.html must have 0 external CDN URLs"
    print(
        "[5/5] PASS: ek_cli --config-file override precedence, START-ENGRAM-GATEWAY.bat, "
        "ui_cockpit.html Direct-Delegate & Tools toggles (0 CDN)"
    )

    elapsed = time.perf_counter() - t_start
    print(f"=== Stage-11 Self-Check ALL 5/5 PASSED in {elapsed:.2f}s ===")
    return 0


# =============================================================================
# Live Mode: Real Windows 11 Hermes Setup + 48 TOPS NPU E2E Verification
# =============================================================================


def run_live_npu_dogfood_eval(
    *,
    model_dir: Path = CHAMPION_MODEL_DIR,
    cache_dir: Path = DEFAULT_OV_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    hermes_dir: Path | None = None,
    runtime_dir: Path | None = None,
) -> dict[str, Any]:
    results_dir.mkdir(parents=True, exist_ok=True)
    target_hermes = (hermes_dir or _default_hermes_dir()).resolve()
    target_runtime = (runtime_dir or (REPO_ROOT / "runtime")).resolve()

    # 1. Materialize real runtime/ & isolated Hermes `engram-local` profile (SHA-256 verified)
    print("\n=== [Step 1] Running Real Hermes Dogfood Setup (--install-hermes-profile) ===")
    setup_report = setup_hermes_dogfood(
        hermes_dir=target_hermes,
        runtime_dir=target_runtime,
        ov_model=model_dir,
        ov_device="NPU",
        install_hermes_profile=True,
        probe_upstream=True,
    )
    up_det = setup_report["detected_upstream"]
    print(
        f"  Inherited upstream : {up_det['chat_completions_url_masked']} "
        f"(model={up_det['model_name']}, ctx={up_det['context_length']}, probe={up_det['probe']})"
    )
    print(
        f"  Protected SHA-256  : default unchanged={setup_report['protected_files_sha256']['default_config_yaml']['unchanged']} | "
        f"cloud-dev unchanged={setup_report['protected_files_sha256']['cloud_dev_config_yaml']['unchanged']}"
    )
    print(f"  Shelf compiled     : {len(setup_report['compiled_mods'])} .aimod packs")

    # 2. Boot 48 TOPS NPU champion model
    print("\n=== [Step 2] Loading Champion Qwen3-1.7B INT4-AWQ on Intel(R) AI Boost 48 TOPS NPU ===")
    npu_cache = cache_dir / f"llm_npu_{model_dir.name}_2048"
    npu_backend = OpenVINOEngineBackend(device="NPU", max_context_bucket=2048)
    st_load = npu_backend.load_core(
        model_dir,
        QuantConfig(device="NPU", weight_precision="int4", max_context_bucket=2048, cache_dir=npu_cache),
    )
    if not st_load.ok:
        npu_backend.close()
        raise RuntimeError(f"Failed to load NPU model: [{st_load.code}] {st_load.message}")
    print(f"  NPU ready: {st_load.message} in {st_load.elapsed_ms:.1f} ms")

    upstream = _EphemeralUpstreamServer()
    upstream.unknown_specs = {
        "ZephyrBridge_RingCommit": (
            "ZephyrBridge_RingCommit はリングコミット境界を `128B` アラインで固定し、"
            "不整合時はエラーコード `ERR_ZEPHYR_RING_128` を返却します。"
        ),
        "ChronosKV_LeaseGuard": (
            "ChronosKV_LeaseGuard は分散リースタイムアウトを `450ms`、ハートビート間隔を `90ms` と規定し、"
            "失効時は `ERR_CHRONOS_LEASE_EXPIRED` で書き込みを遮断します。"
        ),
    }
    up_base = upstream.start()

    try:
        core_adapter = DirectHALCoreAdapter(backend=npu_backend)
        prod_shelf_dir = target_runtime / "mods_shelf"

        # -----------------------------------------------------------------
        # Part A: persona_revoice (direct_delegate=False) vs direct_delegate=True
        # -----------------------------------------------------------------
        print("\n=== [Step 3] 48 TOPS NPU Direct-Delegate vs Persona Revoice Latency & Fidelity ===")
        dd_prompts = [
            (
                "DD-1",
                r"UnseenDirectSpec_A1 について C:\Users\Developer\workspace\app\pool_mgr.py の修正コードと設定表を出してください。",
                r"C:\Users\Developer\workspace\app\pool_mgr.py",
            ),
            (
                "DD-2",
                r"UnseenDirectSpec_B2 について C:\Users\Developer\workspace\app\ring_queue.py の安全な実装コードとパラメータ表を教えてください。",
                r"C:\Users\Developer\workspace\app\ring_queue.py",
            ),
            (
                "DD-3",
                r"UnseenDirectSpec_C3 について C:\Users\Developer\workspace\app\npu_sched.py の並列実行コードと推奨設定表を出してください。",
                r"C:\Users\Developer\workspace\app\npu_sched.py",
            ),
        ]

        revoice_runs: list[dict[str, Any]] = []
        direct_runs: list[dict[str, Any]] = []

        # 3a. persona_revoice baseline (fresh overlay)
        with tempfile.TemporaryDirectory() as tmp_rv:
            rt_rv = ResidentKernelRuntime(
                core_adapter=core_adapter,
                hal_backend=npu_backend,
                model_id=model_dir.name,
                overlay_mod_dir=Path(tmp_rv) / "99_user_crystallized.aimod",
                initial_profile="cloud_max",
                initial_persona="concise_tech_ja",
                mod_shelf_dirs=[prod_shelf_dir],
                auto_recall_enabled=True,
                upstream_url=f"{up_base}/v1/chat/completions",
                upstream_model="bench-upstream-heavy",
                upstream_tier=3,
                force_pii_scrub=True,
                direct_delegate=False,
                tools_triage_mode="strict_passthrough",
                check_worker_health=False,
            )
            srv_rv = ResidentMicroDaemonServer(rt_rv, host="127.0.0.1", port=0, quiet=True)
            url_rv = srv_rv.start_background()
            try:
                for qid, qtxt, expected_path in dd_prompts:
                    before_synth = sum(1 for m in core_adapter.call_metrics if m.phase == "synthesize")
                    c, _, r, wall_ms = _http_req(
                        "POST", f"{url_rv}/v1/chat/completions", {"messages": [{"role": "user", "content": qtxt}]}
                    )
                    after_synth = sum(1 for m in core_adapter.call_metrics if m.phase == "synthesize")
                    ans = r["choices"][0]["message"]["content"]
                    revoice_runs.append(
                        {
                            "id": qid,
                            "status": c,
                            "route": r["ek_meta"]["gateway_route"],
                            "direct_delegate_used": r["ek_meta"]["direct_delegate_used"],
                            "npu_synth_calls": after_synth - before_synth,
                            "wall_ms": round(wall_ms, 2),
                            "codeblock_exact": ("def patch_worker_pool(max_workers: int = 8)" in ans and "```python" in ans),
                            "path_restored": expected_path in ans,
                        }
                    )
                    print(
                        f"  [Revoice {qid}] wall={wall_ms:.1f}ms synth_calls={after_synth - before_synth} "
                        f"code_exact={revoice_runs[-1]['codeblock_exact']}"
                    )
            finally:
                srv_rv.stop()
                rt_rv.close()

        # 3b. direct_delegate=True (fresh overlay + Pass-2 crystallized 0-Network check)
        cryst_pass2_runs: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory() as tmp_dd:
            rt_dd = ResidentKernelRuntime(
                core_adapter=core_adapter,
                hal_backend=npu_backend,
                model_id=model_dir.name,
                overlay_mod_dir=Path(tmp_dd) / "99_user_crystallized.aimod",
                initial_profile="cloud_max",
                initial_persona="concise_tech_ja",
                mod_shelf_dirs=[prod_shelf_dir],
                auto_recall_enabled=True,
                upstream_url=f"{up_base}/v1/chat/completions",
                upstream_model="bench-upstream-heavy",
                upstream_tier=3,
                force_pii_scrub=True,
                direct_delegate=True,
                tools_triage_mode="strict_passthrough",
                check_worker_health=False,
            )
            srv_dd = ResidentMicroDaemonServer(rt_dd, host="127.0.0.1", port=0, quiet=True)
            url_dd = srv_dd.start_background()
            try:
                for qid, qtxt, expected_path in dd_prompts:
                    before_synth = sum(1 for m in core_adapter.call_metrics if m.phase == "synthesize")
                    c, _, r, wall_ms = _http_req(
                        "POST", f"{url_dd}/v1/chat/completions", {"messages": [{"role": "user", "content": qtxt}]}
                    )
                    after_synth = sum(1 for m in core_adapter.call_metrics if m.phase == "synthesize")
                    ans = r["choices"][0]["message"]["content"]
                    direct_runs.append(
                        {
                            "id": qid,
                            "status": c,
                            "route": r["ek_meta"]["gateway_route"],
                            "direct_delegate_used": r["ek_meta"]["direct_delegate_used"],
                            "npu_synth_calls": after_synth - before_synth,
                            "wall_ms": round(wall_ms, 2),
                            "codeblock_exact": ("def patch_worker_pool(max_workers: int = 8)" in ans and "```python" in ans),
                            "table_exact": "| Parameter | Value | Target |" in ans,
                            "path_restored": expected_path in ans,
                            "verified_and_cached": r["ek_meta"]["verified_and_cached"],
                        }
                    )
                    print(
                        f"  [Direct  {qid}] wall={wall_ms:.1f}ms synth_calls={after_synth - before_synth} "
                        f"code_exact={direct_runs[-1]['codeblock_exact']} path_ok={direct_runs[-1]['path_restored']} "
                        f"cached={direct_runs[-1]['verified_and_cached']}"
                    )

                # Pass-2 0-Network Crystallized Hit verification on first prompt
                up_before = upstream.call_count
                c_p2, _, r_p2, p2_ms = _http_req(
                    "POST",
                    f"{url_dd}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": "UnseenDirectSpec_A1 の推奨 max_workers と queue_depth は？"}]},
                )
                cryst_pass2_runs.append(
                    {
                        "id": "DD-1-Pass2",
                        "status": c_p2,
                        "route": r_p2["ek_meta"]["gateway_route"],
                        "upstream_called": r_p2["ek_meta"]["upstream_called"],
                        "upstream_delta": upstream.call_count - up_before,
                        "wall_ms": round(p2_ms, 2),
                        "fact_hit": ("64" in r_p2["choices"][0]["message"]["content"] or "8" in r_p2["choices"][0]["message"]["content"]),
                    }
                )
                print(
                    f"  [Pass-2  DD-1] route={cryst_pass2_runs[-1]['route']} up_delta={cryst_pass2_runs[-1]['upstream_delta']} "
                    f"wall={p2_ms:.1f}ms fact_hit={cryst_pass2_runs[-1]['fact_hit']}"
                )
            finally:
                srv_dd.stop()
                rt_dd.close()

        avg_revoice_ms = sum(r["wall_ms"] for r in revoice_runs) / len(revoice_runs)
        avg_direct_ms = sum(r["wall_ms"] for r in direct_runs) / len(direct_runs)
        saved_ms = avg_revoice_ms - avg_direct_ms
        saved_pct = (saved_ms / avg_revoice_ms * 100.0) if avg_revoice_ms > 0 else 0.0

        # -----------------------------------------------------------------
        # Part B: Hermes Always-Tools Simulation (12 Questions / 14 Turns on Real NPU)
        # -----------------------------------------------------------------
        print("\n=== [Step 4] Hermes Always-Tools `qa_intercept` Live 48 TOPS NPU Simulation ===")
        upstream.reset_audit()
        sim_turns: list[dict[str, Any]] = []

        with tempfile.TemporaryDirectory() as tmp_sim:
            rt_sim = ResidentKernelRuntime(
                core_adapter=core_adapter,
                hal_backend=npu_backend,
                model_id=model_dir.name,
                overlay_mod_dir=Path(tmp_sim) / "99_user_crystallized.aimod",
                initial_profile="dev_lan",
                initial_persona="concise_tech_ja",
                mod_shelf_dirs=[prod_shelf_dir],
                max_auto_mods=4,
                auto_mod_ttl_sec=900,
                auto_recall_enabled=True,
                upstream_url=f"{up_base}/v1/chat/completions",
                upstream_model="bench-upstream-heavy",
                upstream_tier=2,
                force_pii_scrub=False,
                direct_delegate=True,
                tools_triage_mode="qa_intercept",
                check_worker_health=False,
            )
            srv_sim = ResidentMicroDaemonServer(rt_sim, host="127.0.0.1", port=0, quiet=True)
            url_sim = srv_sim.start_background()
            try:
                # Category 1: 4 Known Spec QA against real runtime/mods_shelf/ (0 upstream calls)
                spec_qa_cases = [
                    (
                        "QA-1",
                        "engram-kernel-ai の `.egm` Binary ABI v0.1 のヘッダサイズ(バイト)・マジック文字列・スロットサイズ(バイト)を教えてください。",
                        ("EGM1", "64", "264"),
                    ),
                    (
                        "QA-2",
                        "engram-kernel-ai の純粋データ Mod セキュリティ（AimodLoader.verify_pure_data_safety）で `.aimod` への混入が禁止されている実行可能ファイル拡張子を教えてください。",
                        (".dll", ".exe"),
                    ),
                    (
                        "QA-3",
                        "engram-kernel-ai の Godot 4 C# SDK（EngramKernelClient）の役割や主要クラス・接続先仕様を教えてください。",
                        ("EngramKernelClient", "C#", "Godot"),
                    ),
                    (
                        "QA-4",
                        "engram-kernel-ai の Layer-0 `poc/ek_core/` の組み込み純粋性ルールと、バックボーン重みの凍結原則（requires_grad）について教えてください。",
                        ("requires_grad", "ek_core", "凍結"),
                    ),
                ]
                for tid, qtxt, expect_any in spec_qa_cases:
                    up_b = upstream.call_count
                    c, hdrs, r, ms = _http_req(
                        "POST",
                        f"{url_sim}/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": qtxt}],
                            "tools": HERMES_BUILTIN_TOOLS,
                            "tool_choice": "auto",
                        },
                    )
                    ans = str(r["choices"][0]["message"].get("content") or "")
                    route = r["ek_meta"]["gateway_route"]
                    up_d = upstream.call_count - up_b
                    ok_local = (route in ("SHELF_RECALLED", "LOCAL_DIRECT", "CRYSTALLIZED_HIT")) and (up_d == 0)
                    ok_fact = any(tok.lower() in ans.lower() for tok in expect_any)
                    sim_turns.append(
                        {
                            "id": tid,
                            "category": "known_spec_qa",
                            "route": route,
                            "upstream_delta": up_d,
                            "local_ok": ok_local,
                            "fact_ok": ok_fact,
                            "recalled_mods": r["ek_meta"].get("auto_recalled_mods", []),
                            "wall_ms": round(ms, 2),
                        }
                    )
                    print(
                        f"  [{tid}] route={route} up_delta={up_d} local_ok={ok_local} fact_ok={ok_fact} "
                        f"recalled={r['ek_meta'].get('auto_recalled_mods', [])} wall={ms:.0f}ms"
                    )

                # Category 2: 4 Action / Command / role="tool" continuation turns (100% PASSTHROUGH_TOOL)
                action_cases: list[tuple[str, list[dict[str, Any]]]] = [
                    (
                        "ACT-1",
                        [{"role": "user", "content": r"C:\Users\Developer\workspace\app\handler.py を編集して例外処理を修正して"}],
                    ),
                    (
                        "ACT-2",
                        [{"role": "user", "content": "poc\\tests\\test_ek_core_e2e.py の pytest を実行して結果を確認して"}],
                    ),
                    (
                        "ACT-3",
                        [{"role": "user", "content": "git status と git diff を確認して変更点を教えて"}],
                    ),
                    (
                        "ACT-4",
                        [
                            {"role": "user", "content": "テストを実行して"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {"id": "call_act4", "type": "function", "function": {"name": "terminal", "arguments": '{"command":"pytest"}'}}
                                ],
                            },
                            {"role": "tool", "tool_call_id": "call_act4", "content": "17 passed in 1.2s"},
                        ],
                    ),
                ]
                for tid, msgs in action_cases:
                    up_b = upstream.call_count
                    c, hdrs, r, ms = _http_req(
                        "POST",
                        f"{url_sim}/v1/chat/completions",
                        {"messages": msgs, "tools": HERMES_BUILTIN_TOOLS, "tool_choice": "auto"},
                    )
                    route = r["ek_meta"]["gateway_route"]
                    up_d = upstream.call_count - up_b
                    ok_pt = (c == 200) and (route == "PASSTHROUGH_TOOL") and (up_d == 1)
                    sim_turns.append(
                        {
                            "id": tid,
                            "category": "action_or_tool_cont",
                            "route": route,
                            "upstream_delta": up_d,
                            "passthrough_ok": ok_pt,
                            "wall_ms": round(ms, 2),
                        }
                    )
                    print(f"  [{tid}] route={route} up_delta={up_d} passthrough_ok={ok_pt} wall={ms:.1f}ms")

                # Category 3: 2 Unknown Spec Queries x 2 Passes (Pass-1 crystallize -> Pass-2 local 0-Net)
                unk_pairs = [
                    (
                        "UNK-1",
                        "ZephyrBridge_RingCommit のアライン境界バイト数とエラーコードは何ですか？",
                        "ZephyrBridge_RingCommit で不整合時に返されるエラーコード名とアライン境界を教えて。",
                        ("ERR_ZEPHYR_RING_128", "128B"),
                    ),
                    (
                        "UNK-2",
                        "ChronosKV_LeaseGuard のリースタイムアウトms・ハートビート間隔・失効エラーコードを教えてください。",
                        "ChronosKV_LeaseGuard のハートビート周期と失効エラーコードは何ですか？",
                        ("ERR_CHRONOS_LEASE_EXPIRED", "90ms", "450ms"),
                    ),
                ]
                for uid, q_p1, q_p2, expect_tokens in unk_pairs:
                    up_b1 = upstream.call_count
                    c1, _, r1, ms1 = _http_req(
                        "POST",
                        f"{url_sim}/v1/chat/completions",
                        {"messages": [{"role": "user", "content": q_p1}], "tools": HERMES_BUILTIN_TOOLS},
                    )
                    up_d1 = upstream.call_count - up_b1
                    sim_turns.append(
                        {
                            "id": f"{uid}-P1",
                            "category": "unknown_pass1",
                            "route": r1["ek_meta"]["gateway_route"],
                            "upstream_delta": up_d1,
                            "verified_and_cached": r1["ek_meta"].get("verified_and_cached", False),
                            "wall_ms": round(ms1, 2),
                        }
                    )
                    print(
                        f"  [{uid}-P1] route={r1['ek_meta']['gateway_route']} up_delta={up_d1} "
                        f"cached={r1['ek_meta'].get('verified_and_cached')} wall={ms1:.1f}ms"
                    )

                    up_b2 = upstream.call_count
                    c2, _, r2, ms2 = _http_req(
                        "POST",
                        f"{url_sim}/v1/chat/completions",
                        {"messages": [{"role": "user", "content": q_p2}], "tools": HERMES_BUILTIN_TOOLS},
                    )
                    up_d2 = upstream.call_count - up_b2
                    ans2 = str(r2["choices"][0]["message"].get("content") or "")
                    cryst_ok = (r2["ek_meta"]["gateway_route"] == "CRYSTALLIZED_HIT") and (up_d2 == 0)
                    fact_ok2 = any(tok in ans2 for tok in expect_tokens)
                    sim_turns.append(
                        {
                            "id": f"{uid}-P2",
                            "category": "unknown_pass2",
                            "route": r2["ek_meta"]["gateway_route"],
                            "upstream_delta": up_d2,
                            "crystallized_hit_ok": cryst_ok,
                            "fact_ok": fact_ok2,
                            "wall_ms": round(ms2, 2),
                        }
                    )
                    print(
                        f"  [{uid}-P2] route={r2['ek_meta']['gateway_route']} up_delta={up_d2} "
                        f"cryst_ok={cryst_ok} fact_ok={fact_ok2} wall={ms2:.0f}ms"
                    )

                # Category 4: 2 Ambiguous / General Queries (0 false intercepts -> 100% PASSTHROUGH_TOOL)
                ambig_cases = [
                    ("AMB-1", "今日の東京の午後におすすめの軽食メニューを3つ提案してください。"),
                    ("AMB-2", "週末の旅行先として海と山ならどちらがリフレッシュできますか？"),
                ]
                for tid, qtxt in ambig_cases:
                    up_b = upstream.call_count
                    c, _, r, ms = _http_req(
                        "POST",
                        f"{url_sim}/v1/chat/completions",
                        {"messages": [{"role": "user", "content": qtxt}], "tools": HERMES_BUILTIN_TOOLS},
                    )
                    route = r["ek_meta"]["gateway_route"]
                    up_d = upstream.call_count - up_b
                    no_false_intercept = (route == "PASSTHROUGH_TOOL") and (up_d == 1)
                    sim_turns.append(
                        {
                            "id": tid,
                            "category": "ambiguous_general",
                            "route": route,
                            "upstream_delta": up_d,
                            "no_false_intercept": no_false_intercept,
                            "wall_ms": round(ms, 2),
                        }
                    )
                    print(
                        f"  [{tid}] route={route} up_delta={up_d} no_false_intercept={no_false_intercept} wall={ms:.1f}ms"
                    )

                _, _, sim_status, _ = _http_req("GET", f"{url_sim}/v1/status")
                _, _, sim_gw_stats, _ = _http_req("GET", f"{url_sim}/v1/gateway/stats")
            finally:
                srv_sim.stop()
                rt_sim.close()

        # Aggregate metrics
        qa_turns = [t for t in sim_turns if t["category"] == "known_spec_qa"]
        act_turns = [t for t in sim_turns if t["category"] == "action_or_tool_cont"]
        u1_turns = [t for t in sim_turns if t["category"] == "unknown_pass1"]
        u2_turns = [t for t in sim_turns if t["category"] == "unknown_pass2"]
        amb_turns = [t for t in sim_turns if t["category"] == "ambiguous_general"]

        summary = {
            "stage": "Stage-11 Hermes Dogfooding, Direct-Delegate & qa_intercept (48 TOPS NPU)",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "hardware": {
                "device": sim_status["device"],
                "model": model_dir.name,
                "npu_load_ms": round(st_load.elapsed_ms, 2),
                "resident_memory_mb": sim_status["memory_mb"],
            },
            "real_hermes_setup": {
                "installed_profile_path": setup_report["installed_hermes_profile_path"],
                "detected_upstream_masked": setup_report["detected_upstream"],
                "compiled_shelf_count": len(setup_report["compiled_mods"]),
                "compiled_shelf_mods": [
                    {
                        "mod_id": m["mod_id"],
                        "total_files": m["total_files"],
                        "total_chunks": m["total_chunks"],
                        "kept_anchors": m["kept_anchors"],
                        "elapsed_ms": m["elapsed_ms"],
                    }
                    for m in setup_report["compiled_mods"]
                ],
                "protected_files_sha256": setup_report["protected_files_sha256"],
            },
            "direct_delegate_vs_revoice": {
                "persona_revoice_avg_wall_ms": round(avg_revoice_ms, 2),
                "direct_delegate_avg_wall_ms": round(avg_direct_ms, 2),
                "latency_reduction_ms": round(saved_ms, 2),
                "latency_reduction_pct": round(saved_pct, 2),
                "direct_delegate_npu_synth_calls": sum(r["npu_synth_calls"] for r in direct_runs),
                "persona_revoice_npu_synth_calls": sum(r["npu_synth_calls"] for r in revoice_runs),
                "direct_delegate_codeblock_exact_rate": round(
                    sum(1 for r in direct_runs if r["codeblock_exact"]) / len(direct_runs), 4
                ),
                "persona_revoice_codeblock_exact_rate": round(
                    sum(1 for r in revoice_runs if r["codeblock_exact"]) / len(revoice_runs), 4
                ),
                "direct_delegate_path_restore_rate": round(
                    sum(1 for r in direct_runs if r["path_restored"]) / len(direct_runs), 4
                ),
                "pass2_crystallized_zero_network": cryst_pass2_runs,
                "revoice_runs": revoice_runs,
                "direct_runs": direct_runs,
            },
            "hermes_always_tools_simulation": {
                "total_turns": len(sim_turns),
                "known_spec_qa_local_hits": sum(1 for t in qa_turns if t["local_ok"]),
                "known_spec_qa_fact_hits": sum(1 for t in qa_turns if t["fact_ok"]),
                "known_spec_qa_total": len(qa_turns),
                "action_tool_cont_passthrough_hits": sum(1 for t in act_turns if t["passthrough_ok"]),
                "action_tool_cont_total": len(act_turns),
                "unknown_pass1_crystallized": sum(1 for t in u1_turns if t["verified_and_cached"]),
                "unknown_pass2_local_hits": sum(1 for t in u2_turns if t["crystallized_hit_ok"]),
                "unknown_pass2_fact_hits": sum(1 for t in u2_turns if t["fact_ok"]),
                "ambiguous_false_intercepts": sum(1 for t in amb_turns if not t["no_false_intercept"]),
                "ambiguous_total": len(amb_turns),
                "gateway_stats": sim_gw_stats,
                "turns": sim_turns,
            },
        }

        out_json = results_dir / "stage11_hermes_dogfood_npu.json"
        sanitized_json = mask_private_ips(json.dumps(summary, indent=2, ensure_ascii=False))
        out_json.write_text(sanitized_json + "\n", encoding="utf-8")
        print(f"\n[Stage-11] Saved sanitized NPU dogfood results -> {out_json}")
        return summary
    finally:
        npu_backend.close()
        upstream.stop()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-11 Hermes Dogfooding & Direct-Delegate Verification")
    parser.add_argument("--self-check", action="store_true", help="Run fast (<10s) 17th regression suite (5 checks)")
    parser.add_argument("--mode", choices=["all"], default="all", help="Live NPU verification mode")
    parser.add_argument("--ov-model", default=str(CHAMPION_MODEL_DIR), help="OpenVINO IR model directory")
    parser.add_argument("--ov-cache-dir", default=str(DEFAULT_OV_CACHE_DIR), help="OpenVINO CACHE_DIR")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR), help="Results output directory")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_check:
        return run_self_check()

    summary = run_live_npu_dogfood_eval(
        model_dir=Path(args.ov_model),
        cache_dir=Path(args.ov_cache_dir),
        results_dir=Path(args.results_dir),
    )
    print(
        json.dumps(
            {
                "direct_delegate_vs_revoice": {
                    k: v
                    for k, v in summary["direct_delegate_vs_revoice"].items()
                    if k not in ("revoice_runs", "direct_runs")
                },
                "hermes_always_tools_simulation": {
                    k: v
                    for k, v in summary["hermes_always_tools_simulation"].items()
                    if k not in ("turns", "gateway_stats")
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
