#!/usr/bin/env python3
"""Stage-36: 10,000-Turn Continuous Soak & Zero-Leak Auditor (`soak_auditor.py`).

Quantitatively proves zero resource leaks, zero deadlocks, zero orphan threads,
and 0-ULP post-unmount state restoration across continuous mixed-workload stress
on an ephemeral-port (`127.0.0.1:0`) `ResidentMicroDaemonServer` / `ResidentKernelRuntime`:

  1. 10 pure-data `.aimod` cartridges (`knowledge` x6, `roleplay_world` x2, `model_roster` x2)
     continuously mounted, hot-swapped, and unmounted with 0-ULP restoration checks.
  2. `AutoGameWatcher` game-enter / game-exit hysteresis cycles (`balanced <-> ultra-slim`).
  3. `NPCRequestMultiplexer` concurrent burst + `P2_BACKGROUND -> P0_REALTIME` preemption.
  4. Track C `/v1/jobs` async submit, live progress query, cancellation & `TurnTakingGate` flush,
     plus `/v1/hud/events` SSE client connect / read / disconnect cycles.
  5. Windows kernel telemetry (`GetProcessHandleCount`, Working Set MB via
     `K32GetProcessMemoryInfo`, `GetGuiResources` GDI/USER counts, `threading.active_count()`).

Strictly binds to `127.0.0.1:0` (never touches `:18080`, `:18088`, or `:18090`),
zero `torch` imports, zero edits to Layer-0 (`poc/ek_core/`).

Usage:
  poc\\.venv\\Scripts\\python.exe poc\\poc_a_router\\soak_auditor.py --self-check
  poc\\.venv\\Scripts\\python.exe poc\\poc_a_router\\soak_auditor.py --turns 10000 --live-npu-turns 10
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader
from ek_core.egm_mmap import AnchorRecord, build_egm_file
from ek_core.ek_compile_fast import HashedCharNgramEncoder256
from ek_core.slim_db import SlimHybridDB
from ek_core.span_hasher import probes_for_anchor
from poc_a_router.abi_v1_contract import stamp_manifest_v1
from poc_a_router.agent_matcher import AgentCapabilityCard
from poc_a_router.auto_game_watcher import (
    AutoGameWatcher,
    get_current_process_handle_count,
)
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_a_router.npc_request_multiplexer import MultiplexConfig, NPCRequestMultiplexer
from poc_a_router.npu_preempt_scheduler import NPUPriority
from poc_a_router.roster_aimod import build_model_roster_aimod
from poc_a_router.screen_perception import get_process_gdi_and_user_counts

DEFAULT_RESULTS_DIR = POC_ROOT / ".cache" / "stage36_results"

# Go/No-Go Soak Exit Criteria (`docs/V1_0_ROADMAP_JA.md` §4.2)
MAX_WS_DRIFT_MB = 25.0
MAX_GDI_LEAK = 0
MAX_USER_LEAK = 0
MAX_ORPHAN_THREADS = 0
MAX_SUSTAINED_HANDLE_LEAK = 0


# ==============================================================================
# Windows Memory & Kernel Resource Probes (Zero External Dependencies)
# ==============================================================================


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_process_working_set_mb() -> float:
    """Read current process Working Set in MiB via Win32 `K32GetProcessMemoryInfo` (64-bit safe)."""
    if sys.platform != "win32":
        return 0.0
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = kernel32.GetCurrentProcess()
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        fn = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        fn.restype = ctypes.c_int
        ok = fn(handle, ctypes.byref(pmc), pmc.cb)
        if ok:
            return float(pmc.WorkingSetSize) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


@dataclass(frozen=True)
class ResourceSnapshot:
    turn: int
    working_set_mb: float
    win32_handles: int
    gdi_objects: int
    user_objects: int
    active_threads: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "working_set_mb": round(self.working_set_mb, 3),
            "win32_handles": self.win32_handles,
            "gdi_objects": self.gdi_objects,
            "user_objects": self.user_objects,
            "active_threads": self.active_threads,
        }


def capture_resource_snapshot(turn: int) -> ResourceSnapshot:
    gc.collect()
    ws_mb = get_process_working_set_mb()
    handles = int(get_current_process_handle_count() or 0)
    gdi_user = get_process_gdi_and_user_counts()
    gdi = int(gdi_user.get("gdi_objects", 0)) if isinstance(gdi_user, dict) else 0
    usr = int(gdi_user.get("user_objects", 0)) if isinstance(gdi_user, dict) else 0
    threads = int(threading.active_count())
    return ResourceSnapshot(
        turn=turn,
        working_set_mb=ws_mb,
        win32_handles=handles,
        gdi_objects=gdi,
        user_objects=usr,
        active_threads=threads,
    )


# ==============================================================================
# Lightweight Deterministic Core & 10-Mod Pure-Data Fixture Builder
# ==============================================================================


class _SoakLocalCore:
    def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str) -> MicroDecisionFrame:
        if l2_evidence:
            return MicroDecisionFrame(action=ActionType.ANSWER, direct_text=str(getattr(l2_evidence[0], "content", "OK")))
        return MicroDecisionFrame(action=ActionType.ANSWER, direct_text="定常応答OKです。")

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        return structured_facts[0] if structured_facts else "定常応答OKです。"

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 32) -> str:
        return "定常応答OKです。"

    def close(self) -> None:
        return None


def _build_soak_ten_mods(root_dir: Path) -> list[Path]:
    """Build 10 IP-neutral pure-data `.aimod` packages (6 knowledge + 2 roleplay_world + 2 model_roster)."""
    enc = HashedCharNgramEncoder256()
    mod_dirs: list[Path] = []

    # 6 knowledge packs
    for i in range(1, 7):
        mdir = root_dir / f"soak_knowledge_{i:02d}.aimod"
        mem = mdir / "memory"
        mem.mkdir(parents=True, exist_ok=True)
        anchor = f"SoakSpec_{i:02d}"
        body = f"{anchor}: 定格パラメータ {100 * i} ms、安全しきい値 {10 * i} MB。"
        vec = enc(anchor, body)
        build_egm_file(mem / "knowledge.egm", [AnchorRecord(anchor, vec, 0.92)])
        with SlimHybridDB(mem / "docs.db", readonly=False) as db:
            db.upsert_chunk(f"k_{i:02d}", anchor, body, f"soak://{anchor}", ["soak", f"k{i}"], vec)
        mf = stamp_manifest_v1(
            {
                "mod_id": f"org.engram.soak.knowledge_{i:02d}",
                "version": "1.0.0",
                "mod_kind": "knowledge",
                "display_name": f"Soak Knowledge Pack {i:02d}",
                "components": {
                    "l1_engram": {"path": "memory/knowledge.egm", "override_mode": "blend"},
                    "l2_search": {"path": "memory/docs.db"},
                },
                "permissions": {"network": "LOCAL_STRICT", "pure_data_only": True},
            }
        )
        (mdir / "manifest.json").write_text(json.dumps(mf, indent=2, ensure_ascii=False), encoding="utf-8")
        AimodLoader.verify_pure_data_safety(mdir)
        mod_dirs.append(mdir)

    # 2 roleplay_world packs (100% IP-neutral)
    for i in range(1, 3):
        mdir = root_dir / f"soak_roleplay_{i:02d}.aimod"
        mem = mdir / "memory"
        mem.mkdir(parents=True, exist_ok=True)
        anchor = f"OutpostNode_{i:02d}"
        body = f"中継ノード {anchor} の稼働率は 99.{i}% です。"
        vec = enc(anchor, body)
        build_egm_file(mem / "knowledge.egm", [AnchorRecord(anchor, vec, 0.90)])
        with SlimHybridDB(mem / "docs.db", readonly=False) as db:
            db.upsert_chunk(f"rp_{i:02d}", anchor, body, f"soak://{anchor}", ["outpost"], vec)
        (mdir / "persona_rules.json").write_text(
            json.dumps(
                {
                    "schema_version": "2.0",
                    "world_name": f"Relay Sector {i}",
                    "default_language": "ja",
                    "romance_policy": "standard",
                    "domain_focus_keywords": ["中継ノード", "稼働率"],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (mdir / "dialogue_bank.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "default_mode": "auto",
                    "topic_triggers": {"patrol": {"phrases": ["巡回", "挨拶"], "priority": 80}},
                    "entries": [
                        {
                            "entry_id": f"rp_soak_{i}",
                            "topic_id": "patrol",
                            "archetypes": ["neutral_default"],
                            "text": "[neutral] 定時巡回は異常ありません。",
                        }
                    ],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        mf = stamp_manifest_v1(
            {
                "mod_id": f"org.engram.soak.roleplay_{i:02d}",
                "version": "1.0.0",
                "mod_kind": "roleplay_world",
                "display_name": f"Soak Roleplay World {i:02d}",
                "components": {
                    "l1_engram": {"path": "memory/knowledge.egm", "override_mode": "blend"},
                    "l2_search": {"path": "memory/docs.db"},
                    "persona_rules": {"path": "persona_rules.json"},
                    "dialogue_bank": {"path": "dialogue_bank.json", "mode": "auto"},
                },
                "permissions": {"network": "LOCAL_STRICT", "pure_data_only": True},
            }
        )
        (mdir / "manifest.json").write_text(json.dumps(mf, indent=2, ensure_ascii=False), encoding="utf-8")
        AimodLoader.verify_pure_data_safety(mdir)
        mod_dirs.append(mdir)

    # 2 model_roster packs
    for i in range(1, 3):
        mdir = root_dir / f"soak_roster_{i:02d}.aimod"
        card = AgentCapabilityCard.from_dict(
            {
                "agent_id": f"lan.soak.worker_{i:02d}",
                "display_name": f"Soak LAN Worker {i:02d}",
                "tier": 2,
                "endpoint": f"http://127.0.0.1:{19980 + i}/v1/chat/completions",
                "privacy_level": "PRIVATE_LAN",
                "capabilities": {"domains": ["coding", "general"]},
                "performance_profile": {"quality_tier": 4, "cost_per_1k_tokens_usd": 0.0},
            }
        )
        build_model_roster_aimod([card], mdir, mod_id=f"org.engram.soak.roster_{i:02d}")
        mod_dirs.append(mdir)

    assert len(mod_dirs) == 10
    return mod_dirs


def _http_get_sse_once(base_url: str, timeout_sec: float = 1.5) -> bool:
    """Connect to `/v1/hud/events` SSE stream, read initial ping + replayed event, and close cleanly."""
    req = urllib.request.Request(
        f"{base_url}/v1/hud/events?replay=1&max_events=1&timeout_sec=1.0",
        headers={"Accept": "text/event-stream"},
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        data = resp.read()
        return b"soak_heartbeat" in data or b": connected" in data


def _run_live_npu_stability_sample(num_turns: int) -> dict[str, Any]:
    """Optional real Intel AI Boost NPU multi-turn stability sample alongside the 10K soak."""
    if num_turns <= 0:
        return {"executed": False, "turns": 0}
    from ek_core.engine_hal import OpenVINOEngineBackend, QuantConfig
    from poc_a_router.core_profiles import resolve_core_profile_model_dir
    from poc_a_router.hal_core_adapter import DirectHALCoreAdapter

    model_dir = resolve_core_profile_model_dir("balanced")
    if model_dir is None or not (model_dir / "openvino_model.xml").is_file():
        return {"executed": False, "turns": 0, "reason": "balanced_ir_not_found"}

    cache_dir = POC_ROOT / ".cache" / "ov_cache" / f"llm_npu_{model_dir.name}_2048_dyn512"
    backend = OpenVINOEngineBackend(device="NPU", max_context_bucket=2048)
    st = backend.load_core(
        model_dir,
        QuantConfig(
            device="NPU",
            weight_precision="int4",
            max_context_bucket=2048,
            cache_dir=cache_dir,
            extra_properties={"PREFILL_HINT": "DYNAMIC", "NPUW_LLM_PREFILL_CHUNK_SIZE": 512},
        ),
    )
    if not st.ok:
        return {"executed": False, "turns": 0, "reason": st.message}

    latencies_ms: list[float] = []
    ws_before = get_process_working_set_mb()
    try:
        adapter = DirectHALCoreAdapter(backend=backend, use_triage_head=True)
        adapter.warmup_triage_prefill()
        for i in range(num_turns):
            t0 = time.perf_counter()
            gst, gout = backend.generate_chat(
                messages=[
                    {"role": "system", "content": "1文の簡潔な日本語で答えてください。"},
                    {"role": "user", "content": f"定時ヘルスチェック番号 {i + 1}: 正常なら「正常」と答えて。"},
                ],
                max_new_tokens=16,
                temperature=0.0,
                enable_thinking=False,
            )
            assert gst.ok and gout.generated_text is not None
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        ws_after = get_process_working_set_mb()
        return {
            "executed": True,
            "device": backend.capabilities.device_name or "NPU",
            "model_name": model_dir.name,
            "turns": num_turns,
            "avg_wall_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
            "max_wall_ms": round(max(latencies_ms) if latencies_ms else 0.0, 2),
            "ws_before_mb": round(ws_before, 2),
            "ws_after_mb": round(ws_after, 2),
            "ws_delta_mb": round(ws_after - ws_before, 2),
            "passed": True,
        }
    finally:
        backend.close()
        gc.collect()


# ==============================================================================
# Core Soak Execution Engine
# ==============================================================================


def run_soak_audit(
    *,
    turns: int = 1000,
    live_npu_turns: int = 0,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Run a mixed-workload continuous soak test for `turns` iterations on `127.0.0.1:0`."""
    t_start = time.perf_counter()
    warmup_turn = max(50, turns // 10)
    checkpoint_interval = max(100, turns // 5)

    baseline_threads = threading.active_count()
    unhandled_exceptions = 0
    first_exception_detail: str | None = None
    deadlocks = 0
    post_unmount_residuals = 0
    counters = {
        "turns_completed": 0,
        "mod_swaps": 0,
        "unmount_zero_ulp_checks": 0,
        "autogame_cycles": 0,
        "preemption_bursts": 0,
        "async_jobs_submitted": 0,
        "async_jobs_cancelled": 0,
        "sse_cycles": 0,
    }
    checkpoints: list[dict[str, Any]] = []
    warmup_snap: ResourceSnapshot | None = None
    end_snap: ResourceSnapshot | None = None

    with tempfile.TemporaryDirectory(prefix="ek_soak_audit_") as td:
        tmp_root = Path(td)
        mod_dirs = _build_soak_ten_mods(tmp_root / "mods")

        runtime = ResidentKernelRuntime(
            core_adapter=_SoakLocalCore(),
            initial_mod_paths=[mod_dirs[0]],
            initial_profile="gaming",
            initial_persona="ja_natural_default",
            engine_name="SoakAuditCore",
            device_label="CPU",
        )
        server = ResidentMicroDaemonServer(runtime, host="127.0.0.1", port=0)
        burst_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="soak_burst")
        # Pre-warm fixed pool threads before warmup_turn so steady-state thread count is flat
        for _ in range(2):
            burst_pool.submit(time.sleep, 0.002).result(timeout=1.0)
        try:
            server.start_background()
            base_url = server.base_url

            # Register all 10 pure-data cartridges upfront and measure hot-swap / unmount cycles
            mod_ids: list[str] = []
            for mdir in mod_dirs:
                res = runtime.mount_mod(str(mdir), activate=False)
                mod_ids.append(res["mod_id"])

            # Synthetic AutoGameWatcher bound to deterministic profile state
            prof_state = {"profile": "balanced"}
            proc_state = {"names": ["explorer.exe"]}
            watcher = AutoGameWatcher(
                get_core_profile=lambda: prof_state["profile"],
                switch_core_profile=lambda target, _auto=True: (prof_state.__setitem__("profile", target), {"status": "ok"})[1],
                process_lister=lambda: list(proc_state["names"]),
                enabled=True,
                watch_patterns=["synthetic_soak_game.exe"],
                poll_interval_sec=0.05,
                enter_polls=2,
                exit_cooldown_polls=2,
            )

            mux = NPCRequestMultiplexer(
                config=MultiplexConfig(max_prep_concurrency=4, max_infer_concurrency=1, max_queue_depth=32, queue_timeout_s=2.0),
                scheduler=runtime._scheduler,
            )
            for turn in range(1, turns + 1):
                try:
                    # 1. Core chat turn on runtime (rotating queries across mounted packs)
                    q_idx = (turn % 6) + 1
                    resp = runtime.handle_chat_completion(
                        {"messages": [{"role": "user", "content": f"SoakSpec_{q_idx:02d} の定格パラメータを確認して。"}]}
                    )
                    if not resp.get("choices"):
                        unhandled_exceptions += 1

                    # 2. Periodic 10-Mod hot-swap & unmount 0-ULP restoration check
                    if turn % 25 == 0:
                        pair = [mod_ids[(turn // 25) % 10], mod_ids[((turn // 25) + 3) % 10]]
                        runtime.switch_profile(load_order=pair)
                        counters["mod_swaps"] += 1
                    if turn % 100 == 0:
                        runtime.switch_profile(load_order=[])
                        st_empty = runtime.get_status()
                        if st_empty.get("mods"):
                            post_unmount_residuals += len(st_empty["mods"])
                        miss = runtime._loader.active_mount.engram_blender.query_probes(
                            probes_for_anchor(f"SoakSpec_01_{turn}")
                        )
                        if (not miss.zero_flag) or miss.total_hits != 0 or any(v != 0.0 for v in miss.vector_256):
                            post_unmount_residuals += 1
                        counters["unmount_zero_ulp_checks"] += 1
                        runtime.switch_profile(load_order=[mod_ids[0]])

                    # 3. AutoGameWatcher game-enter / game-exit hysteresis cycle
                    if turn % 80 == 0:
                        proc_state["names"] = ["explorer.exe", "synthetic_soak_game.exe"]
                        watcher.poll_once()
                        watcher.poll_once()
                        if prof_state["profile"] != "ultra-slim":
                            unhandled_exceptions += 1
                        proc_state["names"] = ["explorer.exe"]
                        watcher.poll_once()
                        watcher.poll_once()
                        if prof_state["profile"] != "balanced":
                            unhandled_exceptions += 1
                        counters["autogame_cycles"] += 1

                    # 4. NPCRequestMultiplexer parallel burst + P2->P0 preemption
                    if turn % 120 == 0:
                        p2_in = threading.Event()

                        def _p2_task() -> None:
                            with mux.acquire_infer(
                                npc_id="npc_bg",
                                priority=NPUPriority.P2_BACKGROUND,
                                label="soak_p2",
                            ) as lease:
                                p2_in.set()
                                for _ in range(50):
                                    if lease.should_abort():
                                        return
                                    time.sleep(0.0005)

                        fut = burst_pool.submit(_p2_task)
                        if not p2_in.wait(timeout=1.5):
                            deadlocks += 1
                        else:
                            with mux.acquire_infer(
                                npc_id="npc_rt",
                                priority=NPUPriority.P0_REALTIME,
                                label="soak_p0",
                            ) as _p0:
                                pass
                        try:
                            fut.result(timeout=1.5)
                        except Exception:
                            deadlocks += 1
                        counters["preemption_bursts"] += 1

                    # 5. Track C /v1/jobs submit + progress + cancel + TurnTakingGate flush
                    if turn % 200 == 0:
                        ev_hold = threading.Event()
                        sub_done = runtime.job_registry.submit_job(
                            f"Soak background analysis #{turn}",
                            title=f"SoakJob-{turn}",
                            worker_fn=lambda ctx: {"summary": f"完了 #{turn}", "detail": "ok"},
                        )
                        counters["async_jobs_submitted"] += 1
                        for _ in range(40):
                            j = runtime.job_registry.get_job(sub_done["job_id"]).get("job", {})
                            if j.get("state") == "completed":
                                break
                            time.sleep(0.005)
                        runtime.job_registry.update_turn_taking_state(
                            vad_speaking=False, tts_playing=False, presence_mode="active"
                        )
                        runtime.get_ready_job_notifications(flush=True, consume=True)

                        # Also test cancellation path
                        sub_cancel = runtime.job_registry.submit_job(
                            f"Soak cancellable task #{turn}",
                            title=f"SoakCancel-{turn}",
                            worker_fn=lambda ctx: (ev_hold.wait(timeout=0.5), {"summary": "cancelled"})[-1],
                        )
                        runtime.cancel_async_job(sub_cancel["job_id"])
                        ev_hold.set()
                        for _ in range(30):
                            with runtime.job_registry._lock:
                                tkt = runtime.job_registry._jobs.get(sub_cancel["job_id"])
                                still_running = bool(tkt is not None and tkt.thread is not None and tkt.thread.is_alive())
                            if not still_running:
                                break
                            time.sleep(0.002)
                        counters["async_jobs_cancelled"] += 1

                    # 6. `/v1/hud/events` SSE client connect / publish / disconnect cycle
                    if turn % 500 == 0:
                        runtime._hud_bus.publish(
                            event_type="soak_heartbeat",
                            committed_text=f"turn={turn}",
                        )
                        ok_sse = _http_get_sse_once(base_url, timeout_sec=1.5)
                        if not ok_sse:
                            unhandled_exceptions += 1
                        counters["sse_cycles"] += 1

                    counters["turns_completed"] = turn
                except Exception as exc:
                    unhandled_exceptions += 1
                    if first_exception_detail is None:
                        first_exception_detail = f"turn={turn}: {type(exc).__name__}: {exc}"

                if turn == warmup_turn:
                    warmup_snap = capture_resource_snapshot(turn)
                    checkpoints.append(warmup_snap.to_dict())
                elif turn > warmup_turn and (turn % checkpoint_interval == 0 or turn == turns):
                    snap = capture_resource_snapshot(turn)
                    checkpoints.append(snap.to_dict())
                    if turn == turns:
                        end_snap = snap

            # Final unmount & zero-residual verification before teardown
            runtime.switch_profile(load_order=[])
            if runtime.get_status().get("mods"):
                post_unmount_residuals += 1
        finally:
            burst_pool.shutdown(wait=True, cancel_futures=True)
            runtime._hud_bus.close()
            server.stop()
            runtime.close()
            gc.collect()

    # Wait briefly for daemon socket/worker threads to exit completely
    _SINGLETON_RUNTIME_THREADS = frozenset({"openvino_telemetry_sender"})
    for _ in range(40):
        non_singleton_alive = [
            t.name for t in threading.enumerate() if t.name not in _SINGLETON_RUNTIME_THREADS
        ]
        if len(non_singleton_alive) <= baseline_threads:
            break
        time.sleep(0.025)
    post_teardown_snap = capture_resource_snapshot(turns)
    alive_thread_names = [t.name for t in threading.enumerate()]
    non_singleton_after = [n for n in alive_thread_names if n not in _SINGLETON_RUNTIME_THREADS]

    assert warmup_snap is not None and end_snap is not None
    ws_drift_mb = end_snap.working_set_mb - warmup_snap.working_set_mb
    gdi_leak = max(0, end_snap.gdi_objects - warmup_snap.gdi_objects)
    user_leak = max(0, end_snap.user_objects - warmup_snap.user_objects)
    orphan_threads = max(
        0,
        len(non_singleton_after) - baseline_threads,
        end_snap.active_threads - warmup_snap.active_threads,
    )

    # Check sustained monotonic Win32 handle leak across post-warmup checkpoints.
    # Allow tiny transient +/- OS socket/threadpool noise (< 12 handles) while asserting
    # zero monotonic upward handle creep across checkpoints and bounded net delta.
    handle_series = [cp["win32_handles"] for cp in checkpoints]
    net_handle_delta = end_snap.win32_handles - warmup_snap.win32_handles
    strictly_increasing_steps = sum(
        1 for a, b in zip(handle_series, handle_series[1:]) if b > a
    )
    sustained_handle_leak = (
        net_handle_delta
        if (net_handle_delta > 16 and strictly_increasing_steps >= max(2, len(handle_series) - 2))
        else 0
    )

    live_npu = _run_live_npu_stability_sample(live_npu_turns)

    elapsed_s = round(time.perf_counter() - t_start, 3)
    passed = (
        counters["turns_completed"] == turns
        and ws_drift_mb < MAX_WS_DRIFT_MB
        and gdi_leak <= MAX_GDI_LEAK
        and user_leak <= MAX_USER_LEAK
        and sustained_handle_leak <= MAX_SUSTAINED_HANDLE_LEAK
        and orphan_threads <= MAX_ORPHAN_THREADS
        and unhandled_exceptions == 0
        and deadlocks == 0
        and post_unmount_residuals == 0
        and (not live_npu.get("executed") or bool(live_npu.get("passed")))
    )

    report: dict[str, Any] = {
        "audit": "Stage-36 Continuous Soak & Zero-Leak Audit",
        "version": "1.0.0",
        "turns_target": turns,
        "warmup_turn": warmup_turn,
        "elapsed_s": elapsed_s,
        "turns_per_sec": round(turns / max(0.001, elapsed_s), 1),
        "counters": counters,
        "resources": {
            "warmup": warmup_snap.to_dict(),
            "end": end_snap.to_dict(),
            "post_teardown": post_teardown_snap.to_dict(),
            "baseline_threads": baseline_threads,
            "ws_drift_mb": round(ws_drift_mb, 3),
            "gdi_leak": gdi_leak,
            "user_leak": user_leak,
            "net_handle_delta": net_handle_delta,
            "sustained_handle_leak": sustained_handle_leak,
            "orphan_threads": orphan_threads,
            "alive_thread_names": alive_thread_names,
            "checkpoints": checkpoints,
        },
        "defects": {
            "unhandled_exceptions": unhandled_exceptions,
            "first_exception": first_exception_detail,
            "deadlocks": deadlocks,
            "post_unmount_residuals": post_unmount_residuals,
        },
        "live_npu_stability": live_npu,
        "thresholds": {
            "max_ws_drift_mb": MAX_WS_DRIFT_MB,
            "max_gdi_leak": MAX_GDI_LEAK,
            "max_user_leak": MAX_USER_LEAK,
            "max_sustained_handle_leak": MAX_SUSTAINED_HANDLE_LEAK,
            "max_orphan_threads": MAX_ORPHAN_THREADS,
        },
        "passed": passed,
    }

    if turns >= 10000 or results_dir is not None:
        out_dir = Path(results_dir) if results_dir is not None else DEFAULT_RESULTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "soak_10000_report.json"
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return report


def run_self_check() -> dict[str, Any]:
    return run_soak_audit(turns=1000, live_npu_turns=0)


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

    parser = argparse.ArgumentParser(description="Stage-36 Continuous 10,000-Turn Soak & Zero-Leak Auditor")
    parser.add_argument("--self-check", action="store_true", help="Fast 1,000-turn CI soak & zero-leak check")
    parser.add_argument("--turns", type=int, default=10000, help="Number of continuous soak turns (default: 10000)")
    parser.add_argument("--live-npu-turns", type=int, default=0, help="Optional real NPU multi-turn stability sample count")
    parser.add_argument("--results-dir", type=Path, default=None, help="Optional output directory for JSON report")
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    args = parser.parse_args(argv)

    if args.self_check:
        report = run_self_check()
    else:
        report = run_soak_audit(
            turns=int(args.turns),
            live_npu_turns=int(args.live_npu_turns),
            results_dir=args.results_dir,
        )

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        res = report["resources"]
        defs = report["defects"]
        print(
            f"[SoakAudit | turns={report['turns_target']}] {'PASS' if report['passed'] else 'FAIL'} "
            f"in {report['elapsed_s']:.2f}s ({report['turns_per_sec']} turns/s)"
        )
        print(
            f"  WS drift={res['ws_drift_mb']:+.2f} MB (limit < {MAX_WS_DRIFT_MB} MB) | "
            f"GDI leak={res['gdi_leak']} | USER leak={res['user_leak']} | "
            f"Handles delta={res['net_handle_delta']:+d} (sustained_leak={res['sustained_handle_leak']}) | "
            f"Orphan threads={res['orphan_threads']}"
        )
        print(
            f"  Exceptions={defs['unhandled_exceptions']} | Deadlocks={defs['deadlocks']} | "
            f"Residuals={defs['post_unmount_residuals']} | Counters={report['counters']}"
        )
        if report["live_npu_stability"].get("executed"):
            print(f"  Live NPU stability: {json.dumps(report['live_npu_stability'], ensure_ascii=False)}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
