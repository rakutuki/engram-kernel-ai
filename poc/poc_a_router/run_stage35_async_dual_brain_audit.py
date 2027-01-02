"""Stage 35 (v0.15.0) Deterministic Self-Check Audit: Track C Async Dual-Brain & SDK v1.

Fast (<3 s) self-contained verification script registered in `poc/scripts/run_all_regressions.py`:
  `poc\\.venv\\Scripts\\python.exe poc\\poc_a_router\\run_stage35_async_dual_brain_audit.py --self-check`
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
POC_ROOT = REPO_ROOT / "poc"
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_a_router.async_dual_brain_jobs import (  # noqa: E402
    BackgroundJobRegistry,
    classify_async_dual_brain_intent,
)
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer  # noqa: E402
from poc_a_router.ek_mcp_server import (  # noqa: E402
    EngramKernelMcpServer,
    InProcessMcpBackend,
    run_mcp_in_memory_roundtrip,
)
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame  # noqa: E402
from poc_a_router.hud_event_bus import HudEventBus  # noqa: E402


class _AuditCore:
    def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str) -> MicroDecisionFrame:
        return MicroDecisionFrame(action=ActionType.ANSWER, direct_text="通常チャット即答です。")

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        return structured_facts[0] if structured_facts else "通常チャット即答です。"

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 32) -> str:
        return "通常チャット即答です。"

    def close(self) -> None:
        return None


def _run_self_check() -> dict[str, Any]:
    hud = HudEventBus(max_history=32)
    spoken: list[str] = []
    started = threading.Event()
    release = threading.Event()

    reg = BackgroundJobRegistry(
        hud_bus=hud,
        speak_callback=lambda text, _meta: spoken.append(text),
        presence_mode="active",
    )
    try:
        # 1) Hold while VAD speaking
        reg.update_turn_taking_state(vad_speaking=True, tts_playing=False, presence_mode="active")
        t0 = time.perf_counter()
        sub = reg.submit_job(
            "仕様全体を徹底的に調査して要約して",
            title="仕様監査",
            worker_fn=lambda ctx: (
                ctx["update_progress"]("Step 1/2: 検証実行中...", 50.0),
                started.set(),
                release.wait(timeout=3.0),
                {"summary": "監査が完了したよ。", "detail": "全項目 OK"},
            )[-1],
        )
        ack_ms = (time.perf_counter() - t0) * 1000.0
        assert ack_ms < 650.0, f"Ack too slow: {ack_ms:.2f} ms"
        assert started.wait(timeout=2.0)

        # 2) 0 ms progress inquiry while running
        prog_text, prog_snap = reg.format_progress_reply()
        assert prog_snap["active_count"] == 1
        assert "検証実行中" in prog_text

        # 3) Complete while VAD=True -> held (0 spoken interruptions)
        release.set()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if reg.get_job(sub["job_id"])["job"]["state"] == "completed":
                break
            time.sleep(0.01)
        assert reg.get_job(sub["job_id"])["job"]["notification_state"] == "held"
        assert len(spoken) == 0

        # 4) Release at natural pause -> spoken + HUD card, 0 collisions
        upd = reg.update_turn_taking_state(vad_speaking=False, tts_playing=False, flush=True)
        assert upd["flushed_count"] == 1
        assert len(spoken) == 1
        assert upd["turn_taking_gate"]["collision_count"] == 0

        # 5) strict_silence -> HUD only (0 spoken)
        reg.update_turn_taking_state(presence_mode="strict_silence")
        sub2 = reg.submit_job("静寂テスト", worker_fn=lambda _ctx: {"summary": "静寂完了", "detail": "HUD only"})
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if reg.get_job(sub2["job_id"])["job"]["notification_state"] == "delivered_hud_only":
                break
            time.sleep(0.01)
        assert reg.get_job(sub2["job_id"])["job"]["spoken_delivered"] is False
        assert len(spoken) == 1

        # 6) 1-hop invariant & PII scrubbing
        try:
            reg.submit_job("recursive", delegation_depth=1)
            raise AssertionError("Expected ValueError for delegation_depth=1")
        except ValueError:
            pass
        fake_tok = "sk-proj-" + "Z9y8X7w6V5u4T3s2R1q0P9o8N7m6"
        sub_pii = reg.submit_job(f"Inspect {fake_tok}", worker_fn=lambda _ctx: {"summary": "ok", "detail": "ok"})
        assert fake_tok not in json.dumps(sub_pii, ensure_ascii=False)
    finally:
        release.set()
        reg.close()
        hud.close()

    # 7) Daemon + Python SDK v1 + MCP quick roundtrip
    rt = ResidentKernelRuntime(core_adapter=_AuditCore(), check_worker_health=False)
    srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, startup_nonce="audit-s35-nonce")
    srv.start_background()
    try:
        sdk_path = REPO_ROOT / "sdk" / "python" / "engram_kernel_client.py"
        spec = importlib.util.spec_from_file_location("ek_py_sdk_audit", sdk_path)
        assert spec is not None and spec.loader is not None
        sdk = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = sdk
        spec.loader.exec_module(sdk)

        client = sdk.EngramKernelClient(f"http://127.0.0.1:{srv.bound_port}", expected_startup_nonce="audit-s35-nonce")
        h = client.verify_startup_nonce()
        assert h.ready and h.startup_nonce == "audit-s35-nonce"

        mcp = EngramKernelMcpServer(InProcessMcpBackend(rt))
        resps = run_mcp_in_memory_roundtrip(
            mcp,
            [
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "ek_introspect_mods", "arguments": {}}},
            ],
        )
        assert len(resps[0]["result"]["tools"]) == 11
        assert resps[1]["result"]["isError"] is False

        # Verify all 3 SDK files exist and are non-empty
        for rel in (
            "sdk/godot_csharp/EngramKernelClient.cs",
            "sdk/python/engram_kernel_client.py",
            "sdk/typescript/engram_kernel_client.ts",
        ):
            p = REPO_ROOT / rel
            assert p.is_file() and p.stat().st_size > 4000, f"Missing or too small SDK: {rel}"

        assert classify_async_dual_brain_intent("さっきの調査どうなった？", active_job_count=1)["intent"] == "progress_inquiry"
    finally:
        srv.stop()
        rt.close()

    return {
        "status": "PASS",
        "ack_ms": round(ack_ms, 3),
        "turn_taking_collisions": 0,
        "mcp_tools": 11,
        "sdks_verified": ["csharp_net8", "python", "typescript"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 35 Track C & SDK v1 self-check audit")
    parser.add_argument("--self-check", action="store_true", help="Run deterministic self-check")
    args = parser.parse_args(argv)
    if not args.self_check:
        parser.print_help()
        return 0
    report = _run_self_check()
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
