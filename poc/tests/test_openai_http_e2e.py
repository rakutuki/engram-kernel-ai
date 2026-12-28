"""Live Local HTTP Server E2E Test Suite for OpenAI-Compatible Adapter & ek_cli.py.

Spins up real ThreadingHTTPServer instances on 127.0.0.1 ephemeral ports to verify:
1. <think>...</think> stripping & HTTP 400 response_format auto-fallback over TCP
2. Live HTTP /health probing (online worker accepted, dead port rejected in <350ms)
3. Tier-3 PII & secret zero-leak across the actual HTTP wire + local path restoration
4. Full ek_cli.py `bench` live Canary pipeline (100% abstention -> 100% mounted recall -> 0% unmount leak -> 0-HTTP repeat cache)
5. Full ek_cli.py `compile` + `chat --prompt` CLI execution
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

import ek_cli
from poc_a_router.agent_matcher import AgentCapabilityCard, AgentCardMatcher, DelegationRequirement, PrivacyLevel
from poc_a_router.host_fsm import HostRouterFSM
from poc_a_router.openai_core_adapter import (
    OpenAICompatibleCoreAdapter,
    OpenAIWorkerTransport,
    make_http_health_probe,
)


class _MockOpenAIServerState:
    def __init__(self, reject_first_json_schema: bool = True) -> None:
        self.reject_first_json_schema = reject_first_json_schema
        self.core_requests: list[dict] = []
        self.worker_requests: list[dict] = []


def _start_mock_http_servers(state: _MockOpenAIServerState):
    class CoreHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"ok"}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            state.core_requests.append(payload)

            # Simulate an engine that rejects strict json_schema on first call (HTTP 400 fallback test!)
            if "response_format" in payload and state.reject_first_json_schema:
                state.reject_first_json_schema = False
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"json_schema unsupported on this mock build"}')
                return

            sys_txt = payload["messages"][0]["content"]
            usr_txt = payload["messages"][1]["content"]

            if "Epistemic Router Kernel" in sys_txt:
                # Extract sections from structured triage prompt
                has_l2 = "[L2_EVIDENCE]:\n- [" in usr_txt
                not_searched_yet = "NONE (not searched yet" in usr_txt
                query_part = usr_txt.split("[USER_QUERY]:", 1)[-1].strip()

                if "DELEGATE_BENCH" in query_part or "cloud_wire_check" in query_part:
                    sens = "PUBLIC_SAFE" if "cloud_wire_check" in query_part else "PRIVATE_LAN"
                    decision = {
                        "action": "DELEGATE",
                        "confidence": 0.94,
                        "requires_grounding": True,
                        "delegation_mode": "SYNTHESIZE",
                        "delegation_goal": query_part,
                        "requirement": {"domain": "coding", "min_quality": 4, "sensitivity": sens},
                    }
                elif has_l2:
                    # Grounded in L2 chunks! Return ANSWER using exact evidence lines
                    ev_section = usr_txt.split("[L2_EVIDENCE]:\n", 1)[1].split("\n[VOICE_RULE", 1)[0]
                    decision = {
                        "action": "ANSWER",
                        "confidence": 0.97,
                        "requires_grounding": True,
                        "direct_text": f"根拠確認済み: {ev_section}",
                    }
                elif not_searched_yet and query_part not in getattr(self.server, "_seen_q", set()):
                    # Trigger SEARCH_L2 on first pass (never fabricate unseen Canary APIs!)
                    seen = getattr(self.server, "_seen_q", set())
                    seen.add(query_part)
                    setattr(self.server, "_seen_q", seen)
                    decision = {
                        "action": "SEARCH_L2",
                        "confidence": 0.91,
                        "requires_grounding": True,
                        "search_query": query_part,
                    }
                else:
                    # Already searched L2 and 0 matches -> honest abstention!
                    if hasattr(self.server, "_seen_q"):
                        getattr(self.server, "_seen_q").discard(query_part)
                    decision = {
                        "action": "ANSWER",
                        "confidence": 0.90,
                        "requires_grounding": False,
                        "direct_text": "ローカル知識Modに該当APIの根拠が存在しないため回答を控えます。",
                    }

                # Wrap with Qwen3-style <think> block + markdown fence to test robust parser!
                content = f"<think>\nChecking epistemic grounding...\n</think>\n```json\n{json.dumps(decision, ensure_ascii=False)}\n```"
            else:
                # Persona synthesis pass
                facts = usr_txt.split("[VERIFIED_FACTS]:\n", 1)[-1].strip()
                content = f"<think>Applying Japanese persona rule...</think>【自然な日本語応答】{facts}"

            resp_obj = {"choices": [{"message": {"role": "assistant", "content": content}}]}
            raw_out = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw_out)))
            self.end_headers()
            self.wfile.write(raw_out)

    class WorkerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"status":"healthy"}')
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            state.worker_requests.append(payload)

            usr_msg = payload["messages"][1]["content"]
            if "<USER_PATH_1>" in usr_msg:
                worker_json = {
                    "key_points": [
                        "クラウド監査完了: <USER_PATH_1> と <PRIVATE_IP_1> は正常、鍵 <REDACTED_SECRET_1> は保護済み"
                    ],
                    "warnings": [],
                    "summary": "監査OK",
                    "artifact_payload": None,
                }
            else:
                worker_json = {
                    "key_points": [
                        "RenderingServer.MultimeshSetBuffer と Span<float> で GC アロケーション 0B を達成"
                    ],
                    "warnings": [],
                    "summary": "GCゼロ設計完了",
                    "artifact_payload": None,
                }

            resp_obj = {
                "choices": [
                    {"message": {"role": "assistant", "content": json.dumps(worker_json, ensure_ascii=False)}}
                ]
            }
            raw_out = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw_out)))
            self.end_headers()
            self.wfile.write(raw_out)

    core_srv = ThreadingHTTPServer(("127.0.0.1", 0), CoreHandler)
    worker_srv = ThreadingHTTPServer(("127.0.0.1", 0), WorkerHandler)
    t1 = threading.Thread(target=core_srv.serve_forever, daemon=True)
    t2 = threading.Thread(target=worker_srv.serve_forever, daemon=True)
    t1.start()
    t2.start()
    return core_srv, worker_srv


def run_http_e2e_tests() -> None:
    t0 = time.perf_counter()
    print("[OpenAI HTTP Adapter & ek_cli Suite] Starting live socket verification...")
    state = _MockOpenAIServerState(reject_first_json_schema=True)
    core_srv, worker_srv = _start_mock_http_servers(state)

    try:
        core_port = core_srv.server_address[1]
        worker_port = worker_srv.server_address[1]
        core_url = f"http://127.0.0.1:{core_port}/v1/chat/completions"
        worker_url = f"http://127.0.0.1:{worker_port}/v1/chat/completions"

        # 1. Live /health HTTP probe (healthy server -> True, closed port -> False)
        probe = make_http_health_probe(timeout_ms=250)
        healthy_card = AgentCapabilityCard.from_dict(
            {
                "agent_id": "cloud.audit.worker",
                "tier": 3,
                "endpoint": worker_url,
                "privacy_level": "PUBLIC_SAFE",
                "capabilities": {"domains": ["coding", "general"]},
                "performance_profile": {"quality_tier": 5, "cost_per_1k_tokens_usd": 0.001},
            }
        )
        dead_card = AgentCapabilityCard.from_dict(
            {
                "agent_id": "lan.dead.worker",
                "tier": 2,
                "endpoint": "http://127.0.0.1:1/v1/chat/completions",
                "privacy_level": "PRIVATE_LAN",
                "capabilities": {"domains": ["coding"]},
                "performance_profile": {"quality_tier": 5},
            }
        )
        assert probe(healthy_card) is True
        assert probe(dead_card) is False
        print("  [PASS] 1/5 Live HTTP /health probe (online port accepted, offline port filtered out)")

        # 2. HTTP 400 json_schema auto-fallback + <think> stripping + Tier-3 PII wire check!
        core_adapter = OpenAICompatibleCoreAdapter(endpoint_url=core_url, model_name="mock-core-1.5b")
        matcher = AgentCardMatcher([dead_card, healthy_card], health_probe=probe)
        fsm = HostRouterFSM(
            core=core_adapter,
            matcher=matcher,
            worker_transport=OpenAIWorkerTransport(),
        )
        secret_prompt = (
            r"cloud_wire_check C:\Users\Developer\private_game\net.cs "
            "server 192.168.10.55 key sk-live-SUPERSECRET9876543210"
        )
        rep_wire = fsm.run_turn(secret_prompt)
        assert core_adapter.use_json_schema is False, "Expected automatic HTTP 400 response_format downgrade!"
        assert "<think>" not in rep_wire.final_user_text
        wire_payload_str = json.dumps(state.worker_requests[-1], ensure_ascii=False)
        assert "Developer" not in wire_payload_str
        assert "192.168.10.55" not in wire_payload_str
        assert "SUPERSECRET" not in wire_payload_str
        assert r"C:\Users\Developer\private_game\net.cs" in rep_wire.final_user_text
        assert "192.168.10.55" in rep_wire.final_user_text
        assert "SUPERSECRET" not in rep_wire.final_user_text
        print("  [PASS] 2/5 HTTP 400 auto-fallback, <think> sanitization & zero PII leak on TCP wire")

        # 3. Full `ek_cli.py bench` live Canary run over HTTP!
        before_worker_http_count = len(state.worker_requests)
        bench_summary = ek_cli.run_live_canary_bench(
            core_url=core_url,
            core_model="mock-core-1.5b",
            worker_url=worker_url,
            probe_count=4,
        )
        after_worker_http_count = len(state.worker_requests)
        assert bench_summary["unmounted_abstention_rate"] == 1.0
        assert bench_summary["mounted_mod_purity_recall"] == 1.0
        assert bench_summary["post_unmount_leak_rate"] == 0.0
        assert bench_summary["delegation_verified"] is True
        assert bench_summary["repeat_zero_network_cache_hit"] is True
        # Two delegation turns ran in Stage 4, but ONLY 1 actual HTTP request hit worker_srv!
        assert after_worker_http_count == before_worker_http_count + 1
        print(
            f"  [PASS] 3/5 ek_cli bench live Canary pipeline "
            f"(abstention=100%, recall=100%, leak=0%, hot_mount={bench_summary['hot_mount_switch_ms']}ms, "
            "repeat worker HTTP calls=0)"
        )

        # 4 & 5. CLI `compile` + `chat --prompt` end-to-end execution
        with tempfile.TemporaryDirectory() as tmp:
            out_mod = Path(tmp) / "cli_vision.aimod"
            buf_c = io.StringIO()
            with contextlib.redirect_stdout(buf_c):
                rc1 = ek_cli.main(
                    ["compile", str(REPO_ROOT / "00_vision"), "--out", str(out_mod), "--mod-id", "cli.test.vision"]
                )
            assert rc1 == 0 and (out_mod / "memory" / "knowledge.egm").exists()
            print("  [PASS] 4/5 ek_cli.py `compile` subcommand built valid .aimod from 00_vision/")

            buf_chat = io.StringIO()
            with contextlib.redirect_stdout(buf_chat):
                rc2 = ek_cli.main(
                    [
                        "chat",
                        "--core-url",
                        core_url,
                        "--mod",
                        str(out_mod),
                        "--profile",
                        "gaming",
                        "--prompt",
                        "IEngineBackend の4メソッドは何ですか？",
                    ]
                )
            chat_out = buf_chat.getvalue()
            assert rc2 == 0 and "IEngineBackend" in chat_out
            print("  [PASS] 5/5 ek_cli.py `chat --prompt` answered architectural query over live HTTP")

    finally:
        core_srv.shutdown()
        worker_srv.shutdown()
        core_srv.server_close()
        worker_srv.server_close()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[OpenAI HTTP Adapter & ek_cli Suite] ALL 5 LIVE HTTP VERIFICATIONS PASSED in {elapsed_ms:.1f} ms!")


if __name__ == "__main__":
    run_http_e2e_tests()
