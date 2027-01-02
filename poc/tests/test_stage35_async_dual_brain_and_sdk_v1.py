"""Stage 35 (v0.15.0) E2E Test Suite: Track C Async Dual-Brain & Zero-Dependency Multi-Language SDK v1.

Verifies:
1. Track C Async Dual-Brain (`/v1/jobs/*`):
   - `< 650 ms` fast acknowledgment + immediate `job_id` issuance.
   - `0 ms` worker blocking for concurrent chat and live progress inquiry ("さっきの調査どうなった？").
   - Worker lane priority (`lan_worker` -> `local_igpu` non-gaming -> game-safe demotion -> `npu_p2_slice`).
   - Turn-Taking Gate: hold during VAD speaking & TTS playing, `strict_silence` HUD-only (0 spoken),
     natural pause release, and `collision_count == 0`.
2. Security & Hard Invariants:
   - 1-hop delegation guard (`delegation_depth >= 1` / `parent_job_id` rejected).
   - `Tier3PIIScrubber` irreversible secret masking in job tickets, progress summaries, and HUD events.
   - Loopback-only & Cross-Origin `Origin` 403 protection on `/v1/jobs*` and `/v1/mods/introspect`.
3. MCP Server Extensions (`ek_submit_job`, `ek_job_status`, `ek_cancel_job`, `ek_ready_notifications`, `ek_introspect_mods`)
   across both `InProcessMcpBackend` and live HTTP `DaemonHttpMcpBackend`.
4. Zero-Dependency Multi-Language SDK v1 Live HTTP E2E:
   - Python SDK (`sdk/python/engram_kernel_client.py`)
   - TypeScript SDK (`sdk/typescript/engram_kernel_client.ts` via Node.js 22 native TS execution)
   - C# `.NET 8` SDK (`sdk/godot_csharp/EngramKernelClient.cs` compiled & run via `dotnet run`)
5. Layer-0 freeze (`poc/ek_core/` diff == 0 bytes), zero `torch` in `poc/poc_a_router/`, `ui_cockpit.html`
   size/URL budget, and public hygiene audit (zero private LAN IP / username / Simplified Chinese).
"""

from __future__ import annotations

import ast
import getpass
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
POC_ROOT = REPO_ROOT / "poc"
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_a_router.async_dual_brain_jobs import (  # noqa: E402
    BackgroundJobRegistry,
    classify_async_dual_brain_intent,
)
from poc_a_router.ek_daemon import (  # noqa: E402
    ResidentKernelRuntime,
    ResidentMicroDaemonServer,
)
from poc_a_router.ek_mcp_server import (  # noqa: E402
    MCP_TOOL_DEFINITIONS,
    DaemonHttpMcpBackend,
    EngramKernelMcpServer,
    InProcessMcpBackend,
    run_mcp_in_memory_roundtrip,
)
from poc_a_router.hud_event_bus import HudEventBus  # noqa: E402
from poc_a_router.npu_preempt_scheduler import NPUPriority, PreemptibleNPUScheduler  # noqa: E402


from poc_a_router.host_fsm import ActionType, MicroDecisionFrame  # noqa: E402


class _MiniCore:
    """Zero-weight deterministic core adapter for HTTP & Track C E2E tests."""

    def decide(
        self,
        user_query: str,
        engram_lookup: Any,
        l2_evidence: list[Any],
        persona_id: str,
    ) -> MicroDecisionFrame:
        return MicroDecisionFrame(
            action=ActionType.ANSWER,
            direct_text="了解しました。通常チャット応答です。",
        )

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        return structured_facts[0] if structured_facts else "了解しました。通常チャット応答です。"

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 32) -> str:
        if "mood" in (system_prompt or "").lower() or "roleplay" in (user_prompt or "").lower():
            return "[happy] 了解だよ、一緒に進めよう。"
        return "了解しました。通常チャット応答です。"

    def close(self) -> None:
        return None


def _load_python_sdk_module() -> Any:
    sdk_path = REPO_ROOT / "sdk" / "python" / "engram_kernel_client.py"
    spec = importlib.util.spec_from_file_location("engram_kernel_client_sdk_v1", sdk_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_roleplay_test_mod(tmp_path: Path) -> Path:
    mod_dir = tmp_path / "sample_rp_world.aimod"
    mod_dir.mkdir(parents=True, exist_ok=True)
    (mod_dir / "manifest.json").write_text(
        json.dumps(
            {
                "mod_id": "test.stage35.rp_world",
                "display_name": "Stage 35 Sample World",
                "version": "1.0.0",
                "manifest_version": "1.0",
                "mod_kind": "roleplay_world",
                "override_mode": "blend",
                "roleplay": {
                    "dialogue_bank_mode": "hybrid_bank_first",
                    "default_character": "aria",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (mod_dir / "persona_rules.json").write_text(
        json.dumps(
            {
                "mood_tag_mode": "always",
                "allowed_mood_tags": ["neutral", "happy", "shy", "serious"],
                "default_persona": {
                    "name": "アリア",
                    "mood_tag_mode": "always",
                    "allowed_mood_tags": ["neutral", "happy", "shy", "serious"],
                },
                "character_overrides": {
                    "aria": {
                        "name": "アリア",
                        "aliases": ["Aria", "アリア"],
                        "mood_tag_mode": "always",
                    }
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (mod_dir / "dialogue_bank.json").write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "entries": [
                    {
                        "topic_id": "greeting_morning",
                        "priority": 10,
                        "triggers": ["おはよう", "good morning", "挨拶"],
                        "responses": ["[happy] おはよう！今日も調子はどう？"],
                    }
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return mod_dir


# =============================================================================
# 1. Track C Async Dual-Brain: Fast Ack, 0 ms Progress Inquiry & Parallel Chat
# =============================================================================


def test_stage35_track_c_fast_ack_and_zero_blocking_parallel_chat() -> None:
    rt = ResidentKernelRuntime(core_adapter=_MiniCore(), check_worker_health=False)
    worker_started = threading.Event()
    release_worker = threading.Event()

    def _slow_worker(ctx: dict[str, Any]) -> dict[str, Any]:
        ctx["update_progress"]("Step 1/2: 仕様書とベンチマーク値を突合中...", 45.0)
        worker_started.set()
        release_worker.wait(timeout=5.0)
        ctx["update_progress"]("Step 2/2: 要約を仕上げ中...", 90.0)
        return {
            "summary": "さっきの仕様比較が終わったよ。Tier-M と Tier-S の整合は 100% だよ。",
            "detail": "詳細レポート: 全 8 ゲート整合確認済み。",
        }

    try:
        t0 = time.perf_counter()
        sub = rt.job_registry.submit_job(
            "仕様書とベンチマークを徹底的に調査して比較して",
            title="仕様書ベンチマーク比較",
            worker_fn=_slow_worker,
        )
        wall_ack_ms = (time.perf_counter() - t0) * 1000.0
        assert wall_ack_ms < 650.0, f"Ack exceeded 650 ms budget: {wall_ack_ms:.2f} ms"
        assert sub["ack_latency_ms"] < 650.0
        assert sub["job_id"].startswith("job_")
        assert len(sub["ack_text"]) >= 4

        assert worker_started.wait(timeout=2.0), "Background worker did not start"

        # Progress inquiry while slow worker is still blocked -> 0 ms worker blocking!
        t_prog = time.perf_counter()
        prog_resp = rt.handle_chat_completion(
            {"messages": [{"role": "user", "content": "さっきの調査どうなった？"}]}
        )
        prog_wall_ms = (time.perf_counter() - t_prog) * 1000.0
        assert prog_wall_ms < 200.0
        assert prog_resp["ek_meta"]["gateway_route"] == "async_job_progress"
        assert prog_resp["ek_meta"]["job_blocking_ms"] == 0.0
        assert "突合中" in prog_resp["choices"][0]["message"]["content"]

        # Unrelated realtime chat while slow worker is still running -> zero blocking!
        t_chat = time.perf_counter()
        chat_resp = rt.handle_chat_completion(
            {"messages": [{"role": "user", "content": "こんにちは、今日の調子は？"}]},
            header_priority="p0",
        )
        chat_wall_ms = (time.perf_counter() - t_chat) * 1000.0
        assert chat_wall_ms < 500.0
        assert chat_resp["choices"][0]["message"]["content"]

        # Worker is STILL running (was never blocked or stopped by progress inquiry / chat)
        mid_job = rt.get_async_job(sub["job_id"])["job"]
        assert mid_job["state"] == "running_step"

        # Release worker and wait for completion
        release_worker.set()
        deadline = time.monotonic() + 3.0
        final_job = mid_job
        while time.monotonic() < deadline:
            final_job = rt.get_async_job(sub["job_id"])["job"]
            if final_job["state"] == "completed":
                break
            time.sleep(0.02)
        assert final_job["state"] == "completed"
        assert "100%" in final_job["result_summary"]
    finally:
        release_worker.set()
        rt.close()


# =============================================================================
# 2. Worker Lane Priority, Game-Safe Auto-Demotion & P2 Preemption
# =============================================================================


def test_stage35_worker_lane_selection_and_p2_preemption() -> None:
    game_active = {"flag": False}
    has_igpu = {"flag": True}
    roster_hit = {"worker": "arc-pro-b70-lan"}
    sched = PreemptibleNPUScheduler()

    reg = BackgroundJobRegistry(
        scheduler=sched,
        is_game_active_fn=lambda: game_active["flag"],
        has_local_igpu_fn=lambda: has_igpu["flag"],
        roster_worker_selector_fn=lambda _q: roster_hit["worker"],
        deep_vault_executor_fn=lambda _q: "vault-hit",
    )
    try:
        # 1) Primary: LAN roster worker
        lane1, wid1 = reg.select_worker_lane("deep architecture audit")
        assert lane1 == "lan_worker" and wid1 == "arc-pro-b70-lan"

        # 2) Secondary: Local iGPU when no LAN worker & non-gaming
        roster_hit["worker"] = None
        lane2, _ = reg.select_worker_lane("local benchmark")
        assert lane2 == "local_igpu"

        # 3) Game-safe protection: requesting local_igpu during 3D gaming auto-demotes!
        game_active["flag"] = True
        lane3, _ = reg.select_worker_lane("in-game check", preferred_lane="local_igpu")
        assert lane3 in ("ssd_deep_vault", "npu_p2_slice")
        assert lane3 != "local_igpu"

        # 4) P2_BACKGROUND preemption test: P0 waiter triggers cooperative yield
        yield_observed = threading.Event()
        with sched.p0_arrival_guard():
            sub = reg.submit_job(
                "background p2 slice work",
                preferred_lane="npu_p2_slice",
                worker_fn=lambda _ctx: {"summary": "p2 done", "detail": "ok"},
            )
            time.sleep(0.05)
            # Release P0 guard so P2 job finishes
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            j = reg.get_job(sub["job_id"])["job"]
            if j["state"] == "completed":
                if j["preempt_yields"] >= 1:
                    yield_observed.set()
                break
            time.sleep(0.02)
        assert reg.get_job(sub["job_id"])["job"]["state"] == "completed"
        assert yield_observed.is_set(), "Expected P2 slice to yield at least once while P0 waiter was active"
    finally:
        reg.close()


# =============================================================================
# 3. Turn-Taking Gate: VAD Hold, TTS Hold, strict_silence & Zero Collisions
# =============================================================================


def test_stage35_turn_taking_gate_zero_collisions_and_strict_silence() -> None:
    hud = HudEventBus(max_history=32)
    spoken_log: list[str] = []

    reg = BackgroundJobRegistry(
        hud_bus=hud,
        speak_callback=lambda text, _meta: spoken_log.append(text),
        presence_mode="active",
        min_silence_gap_sec=0.05,
    )
    try:
        # Hold Case 1: User is actively speaking (VAD=True)
        reg.update_turn_taking_state(vad_speaking=True, tts_playing=False, presence_mode="active")
        sub1 = reg.submit_job(
            "VAD 発話中に完了する調査",
            worker_fn=lambda _ctx: {"summary": "調査1の完了報告だよ。", "detail": "詳細1"},
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if reg.get_job(sub1["job_id"])["job"]["state"] == "completed":
                break
            time.sleep(0.01)

        j1 = reg.get_job(sub1["job_id"])["job"]
        assert j1["state"] == "completed"
        assert j1["notification_state"] == "held"
        assert j1["hold_reason"] == "vad_speaking"
        assert j1["spoken_delivered"] is False
        assert j1["badge_emitted"] is True
        assert len(spoken_log) == 0

        # Hold Case 2: VAD ends, but TTS is still speaking
        reg.update_turn_taking_state(vad_speaking=False, tts_playing=True)
        notifs_tts = reg.get_ready_notifications(flush=True)
        assert notifs_tts["held_count"] == 1
        assert notifs_tts["held_jobs"][0]["hold_reason"] == "tts_playing"
        assert len(spoken_log) == 0

        # Release after TTS stops and natural silence gap elapses
        time.sleep(0.07)
        upd = reg.update_turn_taking_state(vad_speaking=False, tts_playing=False, flush=True)
        assert upd["flushed_count"] == 1
        assert upd["flushed_notifications"][0]["delivery_mode"] == "spoken_and_hud"
        assert upd["flushed_notifications"][0]["spoken_allowed"] is True
        assert len(spoken_log) == 1
        assert "調査1" in spoken_log[0]
        assert upd["turn_taking_gate"]["collision_count"] == 0

        # Case 3: strict_silence -> HUD card ONLY, zero spoken audio
        reg.update_turn_taking_state(presence_mode="strict_silence", vad_speaking=False, tts_playing=False)
        sub2 = reg.submit_job(
            "strict_silence 中の調査",
            worker_fn=lambda _ctx: {"summary": "静寂モード調査の結論。", "detail": "詳細2"},
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if reg.get_job(sub2["job_id"])["job"]["notification_state"] == "delivered_hud_only":
                break
            time.sleep(0.01)

        j2 = reg.get_job(sub2["job_id"])["job"]
        assert j2["notification_state"] == "delivered_hud_only"
        assert j2["spoken_delivered"] is False
        assert j2["hud_card_delivered"] is True
        assert len(spoken_log) == 1  # Strictly NO spoken output added!

        gate = reg.turn_taking_gate.get_state()
        assert gate["collision_count"] == 0
        assert gate["spoken_deliveries"] == 1
        assert gate["hud_only_deliveries"] == 1

        # Verify HUD events contain badge + both completion cards
        recent = hud.get_recent(limit=20)
        ev_types = [e["event_type"] for e in recent]
        assert "job_ready_badge" in ev_types
        assert ev_types.count("job_completed_card") == 2
    finally:
        reg.close()
        hud.close()


# =============================================================================
# 4. Security: 1-Hop Guard, Tier3PIIScrubber, Loopback & Cross-Origin 403
# =============================================================================


def test_stage35_security_1hop_pii_and_cross_origin_403() -> None:
    rt = ResidentKernelRuntime(core_adapter=_MiniCore(), check_worker_health=False)
    srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, startup_nonce="s35-sec-nonce")
    srv.start_background()
    base = f"http://127.0.0.1:{srv.bound_port}"

    try:
        # 1) Cross-Origin 403 on all Track C & introspection endpoints
        for method, path, body in (
            ("GET", "/v1/jobs", None),
            ("GET", "/v1/jobs/ready_notifications", None),
            ("GET", "/v1/jobs/turn_taking", None),
            ("GET", "/v1/mods/introspect", None),
            ("POST", "/v1/jobs", {"query": "hello"}),
            ("POST", "/v1/jobs/turn_taking", {"presence_mode": "quiet"}),
        ):
            data = json.dumps(body).encode("utf-8") if body is not None else None
            hdrs = {"Origin": "https://evil.example"}
            if data is not None:
                hdrs["Content-Type"] = "application/json"
            req = urllib.request.Request(f"{base}{path}", data=data, headers=hdrs, method=method)
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req, timeout=5)
            assert exc_info.value.code == 403, f"Expected 403 for evil Origin on {method} {path}"
            err_json = json.loads(exc_info.value.read().decode("utf-8"))
            assert err_json["error"] == "forbidden_cross_origin"

        # 2) Same-origin loopback succeeds (200/202)
        req_ok = urllib.request.Request(
            f"{base}/v1/jobs",
            headers={"Origin": base},
            method="GET",
        )
        with urllib.request.urlopen(req_ok, timeout=5) as resp_ok:
            assert resp_ok.status == 200

        # 3) OPTIONS preflight omits wildcard ACAO for evil origin & allows X-Engram-NPC-ID
        req_opt = urllib.request.Request(
            f"{base}/v1/jobs",
            headers={"Origin": "https://evil.example"},
            method="OPTIONS",
        )
        with urllib.request.urlopen(req_opt, timeout=5) as resp_opt:
            assert resp_opt.status == 204
            assert resp_opt.headers.get("Access-Control-Allow-Origin") is None
            assert "X-Engram-NPC-ID" in (resp_opt.headers.get("Access-Control-Allow-Headers") or "")

        # 4) 1-hop delegation guard rejects delegation_depth >= 1 and parent_job_id
        for bad_payload in (
            {"query": "nested attempt", "delegation_depth": 1},
            {"query": "nested attempt", "parent_job_id": "job_parent123"},
        ):
            req_bad = urllib.request.Request(
                f"{base}/v1/jobs",
                data=json.dumps(bad_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_bad:
                urllib.request.urlopen(req_bad, timeout=5)
            assert exc_bad.value.code == 400

        # 5) Tier3PIIScrubber masks secrets irreversibly across job ticket & HUD events
        fake_secret = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4"
        req_pii = urllib.request.Request(
            f"{base}/v1/jobs",
            data=json.dumps({"query": f"Audit token {fake_secret} for config"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_pii, timeout=5) as resp_pii:
            assert resp_pii.status == 202
            created = json.loads(resp_pii.read().decode("utf-8"))
        assert fake_secret not in json.dumps(created, ensure_ascii=False)
        assert "REDACTED_SECRET" in created["job"]["query_scrubbed"]
        assert created["job"]["pii_scrubbed_count"] >= 1

        # Wait briefly and verify HUD recent events also have 0 leaked secrets
        time.sleep(0.15)
        recent_dump = json.dumps(rt.get_hud_recent(limit=20), ensure_ascii=False)
        assert fake_secret not in recent_dump

        # 6) Job cancellation endpoint works cleanly
        cancel_gate = threading.Event()
        sub_c = rt.job_registry.submit_job(
            "cancellable task",
            worker_fn=lambda ctx: (ctx["cancel_event"].wait(timeout=5.0), {"summary": "done", "detail": "done"})[1],
        )
        req_can = urllib.request.Request(
            f"{base}/v1/jobs/{sub_c['job_id']}/cancel",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_can, timeout=5) as resp_can:
            assert resp_can.status == 200
            can_json = json.loads(resp_can.read().decode("utf-8"))
        assert can_json["job"]["state"] == "cancelled"
        cancel_gate.set()
    finally:
        srv.stop()
        rt.close()


# =============================================================================
# 5. MCP Server Extensions (In-Process & Live HTTP DaemonHttpMcpBackend)
# =============================================================================


def test_stage35_mcp_job_and_mod_introspection_tools(tmp_path: Path) -> None:
    rp_mod = _make_roleplay_test_mod(tmp_path)
    rt = ResidentKernelRuntime(
        core_adapter=_MiniCore(),
        initial_mod_paths=[rp_mod],
        check_worker_health=False,
    )
    srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, startup_nonce="s35-mcp-nonce")
    srv.start_background()
    base = f"http://127.0.0.1:{srv.bound_port}"

    try:
        # Verify schema definitions
        names = {t["name"] for t in MCP_TOOL_DEFINITIONS}
        expected_new = {
            "ek_submit_job",
            "ek_job_status",
            "ek_cancel_job",
            "ek_ready_notifications",
            "ek_introspect_mods",
        }
        assert expected_new.issubset(names)
        assert len(MCP_TOOL_DEFINITIONS) == 11
        for td in MCP_TOOL_DEFINITIONS:
            assert td["inputSchema"].get("additionalProperties") is False

        for mode, backend in (
            ("ndjson", InProcessMcpBackend(rt)),
            ("lsp", DaemonHttpMcpBackend(daemon_url=base, timeout_sec=15.0)),
        ):
            mcp = EngramKernelMcpServer(backend)
            responses = run_mcp_in_memory_roundtrip(
                mcp,
                [
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {"name": "ek_introspect_mods", "arguments": {"mod_id": "test.stage35.rp_world"}},
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "ek_submit_job",
                            "arguments": {"query": "MCP経由のバックグラウンド調査", "title": "MCP調査"},
                        },
                    },
                ],
                framing_mode=mode,
            )
            assert len(responses) == 4
            assert len(responses[1]["result"]["tools"]) == 11

            intro_res = responses[2]["result"]
            assert intro_res["isError"] is False
            intro_data = json.loads(intro_res["content"][0]["text"])
            assert intro_data["total"] == 1
            assert intro_data["mods"][0]["mod_kind"] == "roleplay_world"
            assert intro_data["mods"][0]["components"]["has_dialogue_bank"] is True

            sub_res = responses[3]["result"]
            assert sub_res["isError"] is False
            sub_data = json.loads(sub_res["content"][0]["text"])
            jid = sub_data["job_id"]
            assert jid.startswith("job_")

            # Wait briefly then check ek_job_status, ek_ready_notifications, ek_cancel_job
            time.sleep(0.12)
            follow = run_mcp_in_memory_roundtrip(
                mcp,
                [
                    {
                        "jsonrpc": "2.0",
                        "id": 5,
                        "method": "tools/call",
                        "params": {"name": "ek_job_status", "arguments": {"job_id": jid}},
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 6,
                        "method": "tools/call",
                        "params": {"name": "ek_ready_notifications", "arguments": {"flush": True, "consume": False}},
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 7,
                        "method": "tools/call",
                        "params": {"name": "ek_cancel_job", "arguments": {"job_id": "job_nonexistent"}},
                    },
                ],
                framing_mode=mode,
            )
            assert follow[0]["result"]["isError"] is False
            st_data = json.loads(follow[0]["result"]["content"][0]["text"])
            assert st_data["job"]["job_id"] == jid

            notif_data = json.loads(follow[1]["result"]["content"][0]["text"])
            assert notif_data["turn_taking_gate"]["collision_count"] == 0

            # Non-existent job cancel must safely return isError=True (not crash)
            assert follow[2]["result"]["isError"] is True
    finally:
        srv.stop()
        rt.close()


# =============================================================================
# 6. Python SDK v1 Live HTTP + 50 Hz Lip-Sync SSE E2E
# =============================================================================


def test_stage35_python_sdk_v1_live_e2e(tmp_path: Path) -> None:
    sdk = _load_python_sdk_module()
    rp_mod = _make_roleplay_test_mod(tmp_path)
    rt = ResidentKernelRuntime(
        core_adapter=_MiniCore(),
        initial_mod_paths=[rp_mod],
        check_worker_health=False,
    )
    nonce = "s35-nonce-py-001"
    srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, startup_nonce=nonce)
    srv.start_background()
    base = f"http://127.0.0.1:{srv.bound_port}"

    try:
        client = sdk.EngramKernelClient(base_url=base, expected_startup_nonce=nonce)

        # 1) --startup-nonce handshake pass & mismatch guard
        health = client.verify_startup_nonce()
        assert health.ready is True
        assert health.service_id == "engram-kernel-ai"
        assert health.startup_nonce == nonce
        with pytest.raises(sdk.StartupNonceMismatchError):
            client.verify_startup_nonce("wrong-nonce-xyz")

        # 2) Chat with X-Engram-Priority, X-Engram-NPC-ID, roleplay_world metadata
        rp_chat = client.chat(
            "おはよう",
            model="test.stage35.rp_world",
            priority=sdk.EngramPriority.P0,
            npc_id="aria_01",
            dialogue_bank_mode="hybrid_bank_first",
        )
        assert rp_chat.content
        assert rp_chat.roleplay.mood_tag in ("neutral", "happy", "shy", "serious")
        assert rp_chat.roleplay.dialogue_source in ("bank_direct", "bank_fallback", "llm_freeform", "bypass_route")
        assert rp_chat.roleplay.dialogue_bank_mode == "hybrid_bank_first"

        # 3) Publish a 50 Hz lip-sync tts_speech_chunk & subscribe via SSE
        rt.hud_bus.publish(
            event_type="tts_speech_chunk",
            committed_text="テスト発話です。",
            utterance_id="utt_s35_py",
            chunk_index=0,
            is_final_chunk=True,
            audio_meta={
                "duration_ms": 420.0,
                "sample_rate": 24000,
                "peak_dbfs": -3.5,
                "active_ratio": 0.78,
                "rms_envelope_50hz": [0.1, 0.55, 0.82, 0.25],
                "viseme_peaks": [{"t_ms": 40, "level": 0.82, "viseme": "aa"}],
            },
        )
        events = list(client.stream_hud_events(replay=1, max_events=1, timeout_sec=3.0))
        assert len(events) == 1
        ev = events[0]
        assert ev.event_type == "tts_speech_chunk"
        assert ev.utterance_id == "utt_s35_py"
        assert ev.chunk_index == 0
        assert ev.is_final_chunk is True
        assert ev.audio_meta is not None
        assert len(ev.audio_meta.rms_envelope_50hz) == 4
        assert ev.audio_meta.viseme_peaks[0].viseme == "aa"

        # 4) Track C Async Job lifecycle & Turn-Taking Gate via Python SDK
        job = client.submit_job("Python SDK 非同期調査テスト", title="PySDK調査", npc_id="aria_01")
        assert job.job_id.startswith("job_")
        assert job.ack_latency_ms < 650.0
        done = client.wait_for_job(job.job_id, poll_interval_sec=0.02, timeout_sec=5.0)
        assert done.state == "completed"

        jobs_list, gate = client.list_jobs()
        assert any(j.job_id == job.job_id for j in jobs_list)
        assert gate.collision_count == 0

        notifs = client.get_ready_notifications(flush=True)
        assert notifs.delivered_count >= 1
        assert notifs.turn_taking_gate.collision_count == 0

        # 5) Mod introspection
        intro = client.introspect_mods()
        assert intro["total"] >= 1
    finally:
        srv.stop()
        rt.close()


# =============================================================================
# 7. TypeScript SDK v1 Live HTTP E2E (Node.js 22 native TS execution)
# =============================================================================


def test_stage35_typescript_sdk_v1_live_e2e(tmp_path: Path) -> None:
    node_exe = shutil.which("node")
    assert node_exe is not None, "node.exe is required for TypeScript SDK v1 E2E verification"

    rp_mod = _make_roleplay_test_mod(tmp_path)
    rt = ResidentKernelRuntime(
        core_adapter=_MiniCore(),
        initial_mod_paths=[rp_mod],
        check_worker_health=False,
    )
    nonce = "s35-nonce-ts-001"
    srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, startup_nonce=nonce)
    srv.start_background()
    base = f"http://127.0.0.1:{srv.bound_port}"

    # Pre-publish a 50 Hz lip-sync event so replay=1 delivers immediately over SSE
    rt.hud_bus.publish(
        event_type="tts_speech_chunk",
        committed_text="TS 50Hz test",
        utterance_id="utt_s35_ts",
        chunk_index=0,
        is_final_chunk=True,
        audio_meta={
            "duration_ms": 300.0,
            "sample_rate": 24000,
            "peak_dbfs": -4.0,
            "active_ratio": 0.65,
            "rms_envelope_50hz": [0.2, 0.7, 0.4],
            "viseme_peaks": [{"t_ms": 20, "level": 0.7, "viseme": "oo"}],
        },
    )

    ts_sdk_uri = (REPO_ROOT / "sdk" / "typescript" / "engram_kernel_client.ts").resolve().as_uri()
    runner = tmp_path / "run_ts_sdk_e2e.ts"
    runner.write_text(
        f"""
import {{ EngramKernelClient, StartupNonceMismatchError }} from "{ts_sdk_uri}";

const baseUrl = {json.dumps(base)};
const expectedNonce = {json.dumps(nonce)};

async function main() {{
  const client = new EngramKernelClient({{ baseUrl, expectedStartupNonce: expectedNonce }});

  const health = await client.verifyStartupNonce();
  if (!health.ready || health.startupNonce !== expectedNonce) {{
    throw new Error("Handshake failed");
  }}

  let mismatchCaught = false;
  try {{
    await client.verifyStartupNonce("wrong-nonce-ts");
  }} catch (err) {{
    mismatchCaught = err instanceof StartupNonceMismatchError;
  }}
  if (!mismatchCaught) throw new Error("Expected StartupNonceMismatchError");

  const rp = await client.chat({{
    userPrompt: "おはよう",
    model: "test.stage35.rp_world",
    priority: "p0",
    npcId: "aria_ts",
    dialogueBankMode: "hybrid_bank_first",
  }});
  if (!["neutral", "happy", "shy", "serious"].includes(rp.roleplay.moodTag ?? "")) {{
    throw new Error(`Expected valid moodTag, got ${{rp.roleplay.moodTag}}`);
  }}
  if (rp.roleplay.dialogueBankMode !== "hybrid_bank_first") {{
    throw new Error(`Expected dialogueBankMode=hybrid_bank_first, got ${{rp.roleplay.dialogueBankMode}}`);
  }}

  let lipSyncOk = false;
  for await (const ev of client.streamHudEvents({{ replay: 1, maxEvents: 1, timeoutSec: 3 }})) {{
    if (
      ev.eventType === "tts_speech_chunk" &&
      ev.utteranceId === "utt_s35_ts" &&
      ev.audioMeta &&
      ev.audioMeta.rmsEnvelope50hz.length === 3 &&
      ev.audioMeta.visemePeaks[0].viseme === "oo"
    ) {{
      lipSyncOk = true;
    }}
  }}
  if (!lipSyncOk) throw new Error("50Hz lip-sync SSE check failed");

  const job = await client.submitJob({{ query: "TypeScript SDK async job", title: "TS Job", npcId: "aria_ts" }});
  if (!job.jobId.startsWith("job_") || job.ackLatencyMs >= 650) {{
    throw new Error("Job submission check failed");
  }}
  const done = await client.waitForJob(job.jobId, {{ pollIntervalMs: 20, timeoutMs: 5000 }});
  if (done.state !== "completed") throw new Error(`Expected completed, got ${{done.state}}`);

  const notifs = await client.getReadyNotifications({{ flush: true }});
  if (notifs.deliveredCount < 1 || notifs.turnTakingGate.collisionCount !== 0) {{
    throw new Error("Ready notifications check failed");
  }}

  const intro = await client.introspectMods();
  if (Number(intro.total) < 1) throw new Error("Introspect mods check failed");

  console.log("TS_SDK_V1_E2E_OK");
}}

main().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
""",
        encoding="utf-8",
    )

    try:
        proc = subprocess.run(
            [node_exe, "--experimental-strip-types", str(runner)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )
        assert proc.returncode == 0, f"TypeScript SDK E2E failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "TS_SDK_V1_E2E_OK" in proc.stdout
    finally:
        srv.stop()
        rt.close()


# =============================================================================
# 8. C# (.NET 8) SDK v1 Live HTTP E2E (Real dotnet build & run)
# =============================================================================


def test_stage35_csharp_sdk_v1_live_e2e(tmp_path: Path) -> None:
    dotnet_exe = shutil.which("dotnet")
    assert dotnet_exe is not None, "dotnet.exe (.NET 8 SDK) is required for C# SDK v1 E2E verification"

    rp_mod = _make_roleplay_test_mod(tmp_path)
    rt = ResidentKernelRuntime(
        core_adapter=_MiniCore(),
        initial_mod_paths=[rp_mod],
        check_worker_health=False,
    )
    nonce = "s35-nonce-cs-001"
    srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, startup_nonce=nonce)
    srv.start_background()
    base = f"http://127.0.0.1:{srv.bound_port}"

    rt.hud_bus.publish(
        event_type="tts_speech_chunk",
        committed_text="CSharp 50Hz test",
        utterance_id="utt_s35_cs",
        chunk_index=0,
        is_final_chunk=True,
        audio_meta={
            "duration_ms": 360.0,
            "sample_rate": 24000,
            "peak_dbfs": -3.0,
            "active_ratio": 0.72,
            "rms_envelope_50hz": [0.15, 0.62, 0.91, 0.3],
            "viseme_peaks": [{"t_ms": 60, "level": 0.91, "viseme": "ee"}],
        },
    )

    proj_dir = tmp_path / "cs_sdk_e2e"
    proj_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO_ROOT / "sdk" / "godot_csharp" / "EngramKernelClient.cs", proj_dir / "EngramKernelClient.cs")
    (proj_dir / "CsSdkE2E.csproj").write_text(
        """<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net8.0</TargetFramework>
    <Nullable>enable</Nullable>
    <ImplicitUsings>disable</ImplicitUsings>
  </PropertyGroup>
</Project>
""",
        encoding="utf-8",
    )
    (proj_dir / "Program.cs").write_text(
        f"""using System;
using System.Threading.Tasks;
using EngramKernel.Client;

public static class Program
{{
    public static async Task<int> Main()
    {{
        using var client = new EngramKernelClient("{base}");

        // 1) --startup-nonce handshake pass + mismatch guard
        KernelHealthResponse health = await client.VerifyStartupNonceAsync("{nonce}");
        if (!health.Ready || health.StartupNonce != "{nonce}")
            throw new Exception("Handshake failed");

        bool mismatchCaught = false;
        try
        {{
            await client.VerifyStartupNonceAsync("wrong-nonce-cs");
        }}
        catch (StartupNonceMismatchException)
        {{
            mismatchCaught = true;
        }}
        if (!mismatchCaught) throw new Exception("Expected StartupNonceMismatchException");

        // 2) Backward-compatible v0.1..v0.14 GetStatusAsync & 5-arg ChatAsync
        KernelStatusResponse st = await client.GetStatusAsync();
        if (st.Status != "ok") throw new Exception($"Unexpected status: {{st.Status}}");
        KernelChatResponse legacyChat = await client.ChatAsync("こんにちは", persona: null, profile: null, systemPrompt: null);
        if (string.IsNullOrEmpty(legacyChat.Content)) throw new Exception("Legacy ChatAsync returned empty");

        // 3) SDK v1 ChatAsync(KernelChatOptions) with Priority, NpcId, roleplay_world metadata
        KernelChatResponse rp = await client.ChatAsync(new KernelChatOptions(
            UserPrompt: "おはよう",
            Model: "test.stage35.rp_world",
            Priority: EngramPriority.P0,
            NpcId: "aria_cs",
            DialogueBankMode: "hybrid_bank_first"));
        if (rp.MoodTag is not ("neutral" or "happy" or "shy" or "serious"))
            throw new Exception($"Expected valid MoodTag, got {{rp.MoodTag}}");
        if (rp.DialogueBankMode != "hybrid_bank_first")
            throw new Exception($"Expected DialogueBankMode=hybrid_bank_first, got {{rp.DialogueBankMode}}");

        // 4) 50 Hz lip-sync SSE subscription
        bool lipSyncOk = false;
        await foreach (HudOverlayEvent ev in client.StreamHudEventsAsync(replay: 1, maxEvents: 1, timeoutSec: 3.0))
        {{
            if (ev.EventType == "tts_speech_chunk"
                && ev.UtteranceId == "utt_s35_cs"
                && ev.AudioMeta is not null
                && ev.AudioMeta.RmsEnvelope50Hz.Count == 4
                && ev.AudioMeta.VisemePeaks[0].Viseme == "ee")
            {{
                lipSyncOk = true;
            }}
        }}
        if (!lipSyncOk) throw new Exception("C# 50Hz lip-sync SSE check failed");

        // 5) Track C Async Job + Turn-Taking Gate + Mod Introspection
        AsyncJobTicket job = await client.SubmitJobAsync("C# SDK async job", title: "CS Job", npcId: "aria_cs");
        if (!job.JobId.StartsWith("job_") || job.AckLatencyMs >= 650.0)
            throw new Exception("C# SubmitJobAsync failed");
        AsyncJobTicket done = await client.WaitForJobAsync(job.JobId, TimeSpan.FromMilliseconds(20), TimeSpan.FromSeconds(5));
        if (done.State != "completed") throw new Exception($"Expected completed, got {{done.State}}");

        JobNotificationsResponse notifs = await client.GetReadyNotificationsAsync(flush: true);
        if (notifs.DeliveredCount < 1 || notifs.TurnTakingGate.CollisionCount != 0)
            throw new Exception("C# ReadyNotifications check failed");

        ModIntrospectionResponse intro = await client.IntrospectModsAsync();
        if (intro.Total < 1) throw new Exception("C# IntrospectModsAsync check failed");

        Console.WriteLine("CS_SDK_V1_E2E_OK");
        return 0;
    }}
}}
""",
        encoding="utf-8",
    )

    try:
        env = dict(os.environ)
        env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
        env["DOTNET_NOLOGO"] = "1"
        proc = subprocess.run(
            [dotnet_exe, "run", "--project", str(proj_dir / "CsSdkE2E.csproj"), "--verbosity", "quiet"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=90,
        )
        assert proc.returncode == 0, f"C# SDK E2E failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "CS_SDK_V1_E2E_OK" in proc.stdout
    finally:
        srv.stop()
        rt.close()


# =============================================================================
# 9. Hard Invariants & Stage-21 Public Hygiene Verification
# =============================================================================


def test_stage35_hard_invariants_and_hygiene() -> None:
    # 1) Layer-0 freeze: git diff v0.2.0 -- poc/ek_core/ == 0 bytes
    diff_proc = subprocess.run(
        ["git", "diff", "v0.2.0", "--", "poc/ek_core/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=15,
    )
    assert diff_proc.returncode == 0
    assert diff_proc.stdout == "", f"Layer-0 poc/ek_core/ was modified!\n{diff_proc.stdout[:400]}"

    # 2) Zero `torch` imports in poc/poc_a_router/async_dual_brain_jobs.py, ek_mcp_server.py, ek_daemon.py
    for rel in (
        "poc/poc_a_router/async_dual_brain_jobs.py",
        "poc/poc_a_router/ek_mcp_server.py",
        "poc/poc_a_router/ek_daemon.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"Forbidden torch import in {rel}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("torch"), f"Forbidden torch import in {rel}"

    # 3) ui_cockpit.html budget (< 122,880 B & zero external URLs)
    cockpit = REPO_ROOT / "poc" / "poc_a_router" / "ui_cockpit.html"
    raw_bytes = cockpit.read_bytes()
    assert len(raw_bytes) < 122_880
    cockpit_text = raw_bytes.decode("utf-8")
    assert "http://" not in cockpit_text and "https://" not in cockpit_text

    # 4) Public hygiene scan across Stage 35 deliverables
    priv_ip_re = re.compile(
        r"(?<![0-9.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?![0-9.])"
    )
    user_re = re.compile(re.escape(getpass.getuser()), re.IGNORECASE)
    beta_re = re.compile(r"\bB\x45TA\b")
    for rel in (
        "poc/poc_a_router/async_dual_brain_jobs.py",
        "poc/poc_a_router/hud_event_bus.py",
        "poc/poc_a_router/ek_mcp_server.py",
        "poc/poc_a_router/run_stage35_async_dual_brain_audit.py",
        "poc/tests/test_stage35_async_dual_brain_and_sdk_v1.py",
        "sdk/python/engram_kernel_client.py",
        "sdk/typescript/engram_kernel_client.ts",
        "sdk/godot_csharp/EngramKernelClient.cs",
        "sdk/godot_csharp/README.md",
        "sdk/README.md",
        "docs/STAGE35_ASYNC_DUAL_BRAIN_AND_SDK_V1_JA.md",
        "docs/V1_0_ROADMAP_JA.md",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert priv_ip_re.search(txt) is None, f"Private LAN IP literal found in {rel}"
        assert user_re.search(txt) is None, f"OS username literal found in {rel}"
        assert beta_re.search(txt) is None, f"Forbidden uppercase B\\x45TA token found in {rel}"

    # 5) Zero-decode intent classifier sanity
    c_prog = classify_async_dual_brain_intent("さっきの調査どうなった？", active_job_count=1)
    assert c_prog["intent"] == "progress_inquiry" and c_prog["triage_ms"] < 5.0
    c_heavy = classify_async_dual_brain_intent("複数ファイルの仕様全体を徹底的に調査して比較してください")
    assert c_heavy["intent"] == "heavy_async_task" and c_heavy["triage_ms"] < 5.0


# =============================================================================
# 10. Audit Hardening Regression Suite (P1-1..P1-4, P2-2..P2-5)
# =============================================================================


def test_stage35_audit_hardening_boundaries_pii_races_and_sdk_validation() -> None:
    sdk = _load_python_sdk_module()
    rt = ResidentKernelRuntime(core_adapter=_MiniCore(), check_worker_health=False)
    srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, startup_nonce="s35-harden-nonce")
    srv.start_background()
    base = f"http://127.0.0.1:{srv.bound_port}"

    try:
        # [P1-1] Cross-origin /v1/chat/completions cannot submit async_job or read host job progress
        for bad_chat in (
            {"messages": [{"role": "user", "content": "bg job"}], "async_job": True},
            {"messages": [{"role": "user", "content": "deep research"}], "auto_async_triage": True},
        ):
            req_x = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(bad_chat).encode("utf-8"),
                headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_x:
                urllib.request.urlopen(req_x, timeout=5)
            assert exc_x.value.code == 403

        # Seed a host job, then send cross-origin "job status" -> must NOT trigger async_job_progress!
        host_sub = rt.job_registry.submit_job(
            "secret host benchmark",
            title="ホスト専用ベンチマーク",
            worker_fn=lambda _ctx: {"summary": "完了", "detail": "ok"},
        )
        req_leak = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "job status"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        with urllib.request.urlopen(req_leak, timeout=5) as resp_leak:
            leak_data = json.loads(resp_leak.read().decode("utf-8"))
        assert leak_data["ek_meta"].get("gateway_route") != "async_job_progress"
        assert "ホスト専用ベンチマーク" not in json.dumps(leak_data, ensure_ascii=False)

        # [P1-2] Secrets in title, progress, exception, and metadata never leak to API or HUD
        sec_title = "sk-proj-" + "T1t2L3e4S5e6C7r8E9t0A1b2C3d4"
        sec_step = "ghp_" + "StepSecretToken9876543210abcdef"
        sec_err = "AIza" + "SyErrSecretToken1234567890abcdef123"
        def _failing_secret_worker(ctx: dict[str, Any]) -> dict[str, Any]:
            ctx["update_progress"](f"checking {sec_step} /home/alice/secrets.env", 50.0)
            raise RuntimeError(f"upstream failed with {sec_err}")

        sub_s = rt.job_registry.submit_job(
            "check config",
            title=f"Key {sec_title}",
            metadata={"token": sec_title, "unix_path": "/home/alice/key.pem"},
            worker_fn=_failing_secret_worker,
        )
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if rt.get_async_job(sub_s["job_id"])["job"]["state"] == "failed":
                break
            time.sleep(0.01)
        dumped_job = json.dumps(rt.get_async_job(sub_s["job_id"]), ensure_ascii=False)
        dumped_hud = json.dumps(rt.get_hud_recent(limit=32), ensure_ascii=False)
        for forbidden in (sec_title, sec_step, sec_err, "/home/alice/"):
            assert forbidden not in dumped_job
            assert forbidden not in dumped_hud

        # [P1-3] NaN / Inf / out-of-range min_silence_gap_sec & string booleans rejected with HTTP 400
        for bad_tt in (
            {"min_silence_gap_sec": "inf"},
            {"min_silence_gap_sec": "nan"},
            {"min_silence_gap_sec": -1.0},
            {"min_silence_gap_sec": 120.0},
            {"vad_speaking": "false"},
        ):
            req_tt = urllib.request.Request(
                f"{base}/v1/jobs/turn_taking",
                data=json.dumps(bad_tt).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(urllib.error.HTTPError) as exc_tt:
                urllib.request.urlopen(req_tt, timeout=5)
            assert exc_tt.value.code == 400

        # [P2-2] Negative delegation_depth -> 400; cancel unknown job -> 404 with error=="not_found"
        req_neg = urllib.request.Request(
            f"{base}/v1/jobs",
            data=json.dumps({"query": "neg depth", "delegation_depth": -1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_neg:
            urllib.request.urlopen(req_neg, timeout=5)
        assert exc_neg.value.code == 400

        req_404 = urllib.request.Request(
            f"{base}/v1/jobs/job_does_not_exist/cancel",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_404:
            urllib.request.urlopen(req_404, timeout=5)
        assert exc_404.value.code == 404
        assert json.loads(exc_404.value.read().decode("utf-8"))["error"] == "not_found"

        # [P2-5] Python SDK rejects empty / reserved job_id instead of returning fake queued ticket
        client = sdk.EngramKernelClient(base_url=base, expected_startup_nonce="s35-harden-nonce")
        for bad_jid in ("", "   ", "turn_taking", "ready_notifications", "a/b"):
            with pytest.raises(ValueError):
                client.get_job(bad_jid)
            with pytest.raises(ValueError):
                client.cancel_job(bad_jid)
        with pytest.raises(ValueError):
            client.submit_job("   ")

        # [P1-4] & [P2-3] Multi-job flush (at most 1 spoken per flush) & cancel held job -> 0 ghost speech
        hud2 = HudEventBus(max_history=32)
        spoken2: list[str] = []
        reg2 = BackgroundJobRegistry(
            hud_bus=hud2,
            speak_callback=lambda text, _m: (
                spoken2.append(text),
                reg2.update_turn_taking_state(tts_playing=True, flush=False),
            ),
            max_concurrent_jobs=4,
        )
        try:
            reg2.update_turn_taking_state(vad_speaking=True, tts_playing=False, flush=False)
            a = reg2.submit_job("job A", worker_fn=lambda _c: {"summary": "A完了", "detail": "A"})
            b = reg2.submit_job("job B", worker_fn=lambda _c: {"summary": "B完了", "detail": "B"})
            c = reg2.submit_job("job C", worker_fn=lambda _c: {"summary": "C完了", "detail": "C"})
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if all(reg2.get_job(x["job_id"])["job"]["state"] == "completed" for x in (a, b, c)):
                    break
                time.sleep(0.01)

            # Cancel held job C before VAD ends -> must NEVER speak when VAD clears!
            reg2.cancel_job(c["job_id"])
            assert reg2.get_job(c["job_id"])["job"]["notification_state"] == "dismissed"

            # Release VAD -> only job A speaks (cb sets tts_playing=True), job B stays held, C dismissed!
            reg2.update_turn_taking_state(vad_speaking=False, tts_playing=False, flush=True)
            assert len(spoken2) == 1
            assert "A完了" in spoken2[0]
            assert reg2.get_job(b["job_id"])["job"]["notification_state"] == "held"
            assert reg2.turn_taking_gate.get_state()["collision_count"] == 0

            # End TTS -> job B now speaks cleanly; job C never speaks!
            reg2.update_turn_taking_state(tts_playing=False, flush=True)
            assert len(spoken2) == 2
            assert "B完了" in spoken2[1]
            assert all("C完了" not in s for s in spoken2)
            assert reg2.turn_taking_gate.get_state()["collision_count"] == 0
        finally:
            reg2.close()
            hud2.close()

        # [P2-4] P2 slice yields past 600 ms P0 guard without barging in while P0 active
        sched_p2 = PreemptibleNPUScheduler()
        reg_p2 = BackgroundJobRegistry(scheduler=sched_p2)
        p0_active = {"flag": True}
        barged_in = {"flag": False}
        try:
            def _check_worker(_ctx: dict[str, Any]) -> dict[str, Any]:
                if p0_active["flag"]:
                    barged_in["flag"] = True
                return {"summary": "p2 clean", "detail": "ok"}

            with sched_p2.p0_arrival_guard():
                sub_p2 = reg_p2.submit_job("p2 sustained wait", preferred_lane="npu_p2_slice", worker_fn=_check_worker)
                time.sleep(0.55)  # Longer than previous 480 ms timeout!
                p0_active["flag"] = False
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if reg_p2.get_job(sub_p2["job_id"])["job"]["state"] == "completed":
                    break
                time.sleep(0.02)
            assert reg_p2.get_job(sub_p2["job_id"])["job"]["state"] == "completed"
            assert barged_in["flag"] is False, "P2 worker barged in while P0 was still active!"
        finally:
            reg_p2.close()
    finally:
        srv.stop()
        rt.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
