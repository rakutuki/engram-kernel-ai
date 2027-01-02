#!/usr/bin/env python3
"""Stage 33-C Benchmark: VRAM-Pinned Engram Acceleration, Concurrent NPC Multiplexing & Multi-Tier Forge.

Validates all three Stage 33-C pillars on live Intel Core Ultra / Arc 140V GPU hardware
(or deterministically offline with `--self-check`):
  1. VRAM-Pinned Engram lookup latency & OpenVINO GPU Gather kernel speedup + exact numerical parity
     against frozen Layer-0 `EgmMultiModBlender.query_probes()`.
  2. Concurrent multi-NPC request multiplexing (`P0_REALTIME` overtake, per-NPC fairness, `fast_lane`
     bypass, zero crashes / zero crosstalk) on live `tier-m-4b` GPU.
  3. Multi-tier `.aimod` simultaneous forging (`balanced` + `ultra-slim` + `tier-m-4b`) via
     `mod_studio.py --backend local-xpu` using exact dequantized Top-4 weights from `qwen3-4b-int4-ov`,
     followed by cross-tier adapter resolution on Tier-S (28L) and live dynamic LoRA binding on
     Tier-M (`tier-m-4b` / Arc 140V GPU, `ov_gpu_auto`).

Hard Invariants:
- Zero modifications to `poc/ek_core/` (`0 bytes` diff vs `v0.2.0`).
- Zero LAN IP, OS username, or third-party game IP leakage.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import hashlib
import json
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader, ProfileConfig
from ek_core.egm_mmap import EgmCartridge, EgmMultiModBlender
from ek_core.ek_compile_fast import compile_aimod_fast
from ek_core.engine_hal import EngineCapabilities, OpenVINOEngineBackend, QuantConfig
from ek_core.span_hasher import RollingSpanHasher
from poc_a_router.core_profiles import OFFICIAL_CORE_PROFILES
from poc_a_router.device_resolver import resolve_device_for_profile
from poc_a_router.ek_daemon import ResidentKernelRuntime
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
from poc_a_router.npc_request_multiplexer import MultiplexConfig, NPCRequestMultiplexer
from poc_a_router.npu_preempt_scheduler import NPUPriority
from poc_a_router.vram_engram_accelerator import VRAMPinnedEngramBlender


def _compute_dir_sha256(mod_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(mod_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.name.endswith((".db-shm", ".db-wal", ".db-journal")):
            continue
        rel = p.relative_to(mod_dir).as_posix().encode("utf-8")
        h.update(rel + b"\x00" + p.read_bytes())
    return h.hexdigest()


def _build_synthetic_engram_mods(work_dir: Path, num_docs: int = 96) -> tuple[Path, Path, list[str]]:
    base_dir = work_dir / "bench_base_lore.aimod"
    patch_dir = work_dir / "bench_patch_lore.aimod"
    docs_dir = work_dir / "src_docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    base_sections: list[str] = []
    queries: list[str] = []
    for i in range(num_docs):
        code = f"KRYPT-{i:04d}"
        city = f"ValoriaSector{i:03d}"
        base_sections.append(
            f"# Archive Entry {code}\n"
            f"{code} in {city} operates an optical relay at {100 + i} MHz with cooling fluid "
            f"Alpha-{i:03d} and orbital docking permit Tier-{i % 7}.\n"
        )
        queries.append(f"Explain optical relay {code} in {city} and cooling fluid Alpha-{i:03d}")

    base_md = docs_dir / "base_lore.md"
    base_md.write_text("\n".join(base_sections), encoding="utf-8")

    patch_md = docs_dir / "patch_lore.md"
    patch_md.write_text(
        "# Hotfix KRYPT-0001\n"
        "KRYPT-0001 in ValoriaSector001 now uses Helium-3 superconducting coolant at 420 MHz.\n\n"
        "# Hotfix KRYPT-0002\n"
        "KRYPT-0002 in ValoriaSector002 was upgraded to Photon-7 relay architecture.\n",
        encoding="utf-8",
    )

    compile_aimod_fast(
        [base_md],
        base_dir,
        mod_id="bench.stage33c.base_lore",
        display_name="Bench Base Lore",
        override_mode="blend",
    )
    compile_aimod_fast(
        [patch_md],
        patch_dir,
        mod_id="bench.stage33c.patch_lore",
        display_name="Bench Patch Lore",
        override_mode="replace",
    )
    return base_dir, patch_dir, queries


def run_vram_engram_benchmark(
    work_dir: Path,
    *,
    enable_gpu_kernel: bool = True,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Benchmark Layer-0 mmap blender vs Layer-3 VRAMPinnedEngramBlender (cold/hot/batch/GPU Gather)."""
    base_dir, patch_dir, queries = _build_synthetic_engram_mods(work_dir, num_docs=96)
    c_base = EgmCartridge(
        mod_id="bench.stage33c.base_lore",
        path=base_dir / "memory" / "knowledge.egm",
        override_mode="blend",
        base_weight=1.0,
    )
    c_patch = EgmCartridge(
        mod_id="bench.stage33c.patch_lore",
        path=patch_dir / "memory" / "knowledge.egm",
        override_mode="replace",
        base_weight=1.0,
    )
    try:
        ref_blender = EgmMultiModBlender([c_base, c_patch])
        accel = VRAMPinnedEngramBlender(
            [c_base, c_patch],
            cache_max_entries=512,
            enable_gpu_kernel=enable_gpu_kernel,
            gpu_device="GPU",
            gpu_batch_min_hits=4,
        )

        hasher = RollingSpanHasher(prefer_xxh3=c_base.prefer_xxh3)
        eval_queries = (queries * ((batch_size // len(queries)) + 1))[:batch_size]
        probes_list = [hasher.scan_prompt_text(q) for q in eval_queries]

        # 1. Layer-0 baseline
        t0 = time.perf_counter()
        ref_results = [ref_blender.query_probes(p) for p in probes_list]
        t_ref_us = ((time.perf_counter() - t0) * 1e6) / max(1, len(probes_list))

        # 2. Layer-3 single cold (cache miss)
        accel.invalidate_cache()
        t0 = time.perf_counter()
        cold_results = [accel.query_probes(p) for p in probes_list]
        t_cold_us = ((time.perf_counter() - t0) * 1e6) / max(1, len(probes_list))

        # 3. Layer-3 single hot (cache hit)
        t0 = time.perf_counter()
        hot_results = [accel.query_probes(p) for p in probes_list]
        t_hot_us = ((time.perf_counter() - t0) * 1e6) / max(1, len(probes_list))

        # 4. Layer-3 batch vectorized NumPy
        t0 = time.perf_counter()
        batch_np_results = accel.query_probes_batch(probes_list, use_gpu_gather=False)
        t_batch_np_us = ((time.perf_counter() - t0) * 1e6) / max(1, len(probes_list))

        # 5. Layer-3 batch OpenVINO GPU Gather kernel (if GPU available)
        t_batch_gpu_us: float | None = None
        batch_gpu_results = None
        gpu_ready = bool(accel.get_stats()["gpu_kernel_ready"])
        if gpu_ready:
            # Warmup 1 call to amortize first-infer setup
            _ = accel.query_probes_batch(probes_list[:16], use_gpu_gather=True)
            t0 = time.perf_counter()
            batch_gpu_results = accel.query_probes_batch(probes_list, use_gpu_gather=True)
            t_batch_gpu_us = ((time.perf_counter() - t0) * 1e6) / max(1, len(probes_list))

        # Strict numerical & semantic parity checks
        max_abs_diff = 0.0
        for label, cand_list in (
            ("cold", cold_results),
            ("hot", hot_results),
            ("batch_np", batch_np_results),
            ("batch_gpu", batch_gpu_results),
        ):
            if cand_list is None:
                continue
            assert len(cand_list) == len(ref_results)
            for ref_r, got_r in zip(ref_results, cand_list):
                assert got_r.zero_flag == ref_r.zero_flag, f"{label}: zero_flag mismatch"
                assert got_r.matched_mods == ref_r.matched_mods, f"{label}: matched_mods mismatch"
                assert got_r.total_hits == ref_r.total_hits, f"{label}: total_hits mismatch"
                diff = float(np.max(np.abs(np.asarray(got_r.vector_256) - np.asarray(ref_r.vector_256))))
                if diff > max_abs_diff:
                    max_abs_diff = diff
        assert max_abs_diff <= 1e-5, f"Parity drift too large: {max_abs_diff}"

        non_zero_hits = sum(1 for r in ref_results if not r.zero_flag)
        stats = accel.get_stats()
        return {
            "status": "pass",
            "batch_size": len(probes_list),
            "non_zero_hits": non_zero_hits,
            "indexed_slots": stats["indexed_slots"],
            "indexed_bytes": stats["indexed_bytes"],
            "gpu_kernel_ready": gpu_ready,
            "gpu_gather_calls": stats["gpu_gather_calls"],
            "max_abs_diff": round(max_abs_diff, 8),
            "baseline_mmap_us_per_query": round(t_ref_us, 2),
            "vram_cold_us_per_query": round(t_cold_us, 2),
            "vram_hot_cache_us_per_query": round(t_hot_us, 2),
            "vram_batch_np_us_per_query": round(t_batch_np_us, 2),
            "vram_batch_gpu_gather_us_per_query": round(t_batch_gpu_us, 2) if t_batch_gpu_us is not None else None,
            "speedup_cold_vs_mmap": round(t_ref_us / max(0.01, t_cold_us), 2),
            "speedup_hot_vs_mmap": round(t_ref_us / max(0.01, t_hot_us), 2),
            "speedup_batch_np_vs_mmap": round(t_ref_us / max(0.01, t_batch_np_us), 2),
            "speedup_batch_gpu_vs_mmap": round(t_ref_us / max(0.01, t_batch_gpu_us), 2) if t_batch_gpu_us else None,
        }
    finally:
        c_base.close()
        c_patch.close()


def run_concurrent_npc_multiplex_benchmark(
    *,
    live_gpu: bool,
    model_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Benchmark concurrent multi-NPC multiplexing (P0 overtake + NPC fairness + fast_lane)."""
    if not live_gpu:
        mux = NPCRequestMultiplexer(
            MultiplexConfig.from_capabilities(
                EngineCapabilities(
                    supports_device_resident_engram=True,
                    supports_dynamic_batching=True,
                    max_context_bucket=16384,
                    device_name="GPU",
                    tier="M",
                    supports_zero_recompile_adapters=True,
                ),
                tier="M",
            )
        )
        order: list[tuple[str, str]] = []
        order_lock = threading.Lock()
        started_p2 = threading.Event()
        release_p2 = threading.Event()

        def _p2_worker() -> str:
            with mux.acquire_infer(npc_id="bg_archivist", priority=NPUPriority.P2_BACKGROUND, label="bg"):
                started_p2.set()
                release_p2.wait(timeout=2.0)
                with order_lock:
                    order.append(("bg_archivist", "p2"))
                return "ok_bg"

        def _npc_worker(npc_id: str, prio: NPUPriority, sleep_s: float = 0.01) -> str:
            with mux.acquire_infer(npc_id=npc_id, priority=prio, label="npc"):
                time.sleep(sleep_s)
                with order_lock:
                    order.append((npc_id, prio.label))
                return f"ok_{npc_id}"

        def _fast_lane_worker(npc_id: str) -> str:
            with mux.acquire_fast_lane(npc_id=npc_id, priority=NPUPriority.P1_INTERACTIVE):
                time.sleep(0.005)
                return f"fast_{npc_id}"

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            f_bg = ex.submit(_p2_worker)
            assert started_p2.wait(timeout=2.0)
            # Queue 3 requests for NPC-A, 1 for NPC-B, and 1 P0 hero while P2 holds the infer slot
            f_a1 = ex.submit(_npc_worker, "npc_smith", NPUPriority.P1_INTERACTIVE)
            time.sleep(0.005)
            f_a2 = ex.submit(_npc_worker, "npc_smith", NPUPriority.P1_INTERACTIVE)
            f_b1 = ex.submit(_npc_worker, "npc_mage", NPUPriority.P1_INTERACTIVE)
            f_p0 = ex.submit(_npc_worker, "npc_hero", NPUPriority.P0_REALTIME)
            # Fast-lane DialogueBank requests finish WITHOUT waiting for release_p2!
            f_fast = [ex.submit(_fast_lane_worker, f"npc_bank_{i}") for i in range(4)]
            fast_res = [f.result(timeout=2.0) for f in f_fast]
            assert len(fast_res) == 4
            time.sleep(0.02)
            release_p2.set()
            all_res = [f.result(timeout=5.0) for f in (f_bg, f_a1, f_a2, f_b1, f_p0)]
            assert len(all_res) == 5

        assert order[0] == ("bg_archivist", "p2")
        assert order[1] == ("npc_hero", "p0"), f"Expected P0 overtake right after P2, got {order}"
        st = mux.get_status()
        assert st["p0_overtakes"] >= 1
        assert st["fast_lane_bypasses"] == 4
        assert st["error_requests"] == 0
        return {
            "status": "pass",
            "mode": "offline_self_check",
            "dispatch_order": order,
            "multiplexer_status": st,
        }

    # Live GPU Tier-M (`tier-m-4b` on Arc 140V) concurrent multi-NPC test
    assert model_dir is not None and model_dir.is_dir()
    spec = OFFICIAL_CORE_PROFILES["tier-m-4b"]
    dev_res = resolve_device_for_profile(spec, requested_device="AUTO")
    backend = OpenVINOEngineBackend(
        device=dev_res.resolved_device,
        max_context_bucket=dev_res.recommended_context_bucket,
    )
    qcfg = QuantConfig(
        device=dev_res.resolved_device,
        weight_precision="int4",
        max_context_bucket=dev_res.recommended_context_bucket,
        cache_dir=cache_dir,
    )
    st_load = backend.load_core(model_dir, qcfg)
    assert st_load.ok, f"Failed to load Tier-M core: {st_load}"
    rt = None
    try:
        core_adapter = DirectHALCoreAdapter(
            backend=backend,
            decide_max_tokens=96,
            synth_max_tokens=96,
            use_triage_head=False,
            device_info=dev_res.to_dict(),
        )
        rt = ResidentKernelRuntime(
            core_adapter=core_adapter,
            hal_backend=backend,
            ov_device=dev_res.resolved_device,
            ov_max_prompt_len=dev_res.recommended_context_bucket,
            core_profile="tier-m-4b",
            active_core_family="qwen3-4b",
        )

        # Verify Tier-M multiplexer automatically activated dynamic concurrency
        mux_init = rt.get_scheduler_status()["multiplexer"]
        assert mux_init["tier"] == "M" and mux_init["max_prep_concurrency"] == 4

        requests_spec = [
            ("bg_chronicler", "p2", "Summarize three short principles of orbital maintenance in one sentence."),
            ("npc_smith", "p1", "Greet the traveler in one brief sentence as a blacksmith."),
            ("npc_mage", "p1", "Greet the traveler in one brief sentence as a scholar."),
            ("npc_hero", "p0", "Alert the party in one short sentence!"),
            ("npc_guard", "p1", "Report gate status in one brief sentence."),
        ]

        results_log: list[dict[str, Any]] = []
        log_lock = threading.Lock()
        t_all = time.perf_counter()

        def _send_one(idx: int, npc_id: str, prio: str, prompt: str) -> dict[str, Any]:
            if idx > 0:
                # Let P2 enter GPU first, then burst P1 + P0 concurrently
                time.sleep(0.08 + (0.01 if prio == "p0" else 0.0))
            t_req = time.perf_counter()
            resp = rt.handle_chat_completion(
                {
                    "model": "qwen3-4b",
                    "messages": [{"role": "user", "content": prompt}],
                    "priority": prio,
                    "npc_id": npc_id,
                    "max_tokens": 48,
                },
                header_priority=prio,
                header_npc_id=npc_id,
            )
            dt_ms = (time.perf_counter() - t_req) * 1000.0
            txt = str(resp["choices"][0]["message"]["content"]).strip()
            rec = {
                "npc_id": npc_id,
                "priority": prio,
                "latency_ms": round(dt_ms, 2),
                "chars": len(txt),
                "preview": txt[:80],
            }
            with log_lock:
                results_log.append(rec)
            return rec

        def _fast_probe(npc_id: str) -> dict[str, Any]:
            t_f = time.perf_counter()
            with rt.multiplexer.acquire_fast_lane(npc_id=npc_id, priority=NPUPriority.P1_INTERACTIVE):
                time.sleep(0.002)
            return {"npc_id": npc_id, "fast_lane_ms": round((time.perf_counter() - t_f) * 1000.0, 2)}

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_send_one, i, n, p, q) for i, (n, p, q) in enumerate(requests_spec)]
            fast_futs = [ex.submit(_fast_probe, f"npc_bank_{i}") for i in range(4)]
            fast_out = [f.result(timeout=5.0) for f in fast_futs]
            llm_out = [f.result(timeout=180.0) for f in futs]

        wall_ms = (time.perf_counter() - t_all) * 1000.0
        assert all(r["chars"] > 0 for r in llm_out), f"Empty response in {llm_out}"
        sched_st = rt.get_scheduler_status()
        mux_st = sched_st["multiplexer"]
        assert mux_st["error_requests"] == 0
        assert mux_st["fast_lane_bypasses"] == 4
        return {
            "status": "pass",
            "mode": "live_arc_140v_gpu",
            "resolved_device": dev_res.resolved_device,
            "wall_clock_ms": round(wall_ms, 2),
            "concurrent_llm_requests": len(llm_out),
            "fast_lane_requests": fast_out,
            "completion_order": results_log,
            "multiplexer_status": mux_st,
        }
    finally:
        if rt is not None:
            rt.close()
        backend.close()
        gc.collect()


def run_multitier_forge_and_cross_tier_bind_benchmark(
    work_dir: Path,
    *,
    live_xpu_and_gpu: bool,
    tier_m_model_dir: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Forge a single multi-tier `.aimod` (Tier-S + Tier-M) and verify cross-tier adapter binding."""
    from safetensors.numpy import load_file as np_load_file
    from scripts.mod_studio import build_studio_cartridges

    work_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = work_dir / "stage33c_multitier_recipe.json"
    lore_md = work_dir / "guild_lore.md"
    lore_md.write_text(
        "# Aegis Beacon Protocol\n"
        "Aegis Beacon Protocol uses frequency 777 MHz and emerald crystal keys.\n",
        encoding="utf-8",
    )
    out_mod = work_dir / "stage33c_multitier_guild.aimod"
    recipe = {
        "mod_id": "bench.stage33c.multitier_guild",
        "display_name": "Stage 33-C Multi-Tier Guild",
        "version": "1.0.0",
        "slot_role": "base_lang",
        "default_alpha": 0.65,
        "cvec_weight": 0.04,
        "override_mode": "blend",
        "persona_prompt": "Calm, concise archive keeper who speaks clearly.",
        "seed_examples": [
            {
                "user": "こんにちは",
                "assistant_target": "ようこそ。記録庫の案内を任せたまえ。",
                "assistant_neutral_contrast": "こんにちは。記録庫をご案内します。",
            },
            {
                "user": "今の状況を教えて",
                "assistant_target": "観測盤は正常だ。次の座標を指示してくれたまえ。",
                "assistant_neutral_contrast": "現在の状況は正常です。次の座標を教えてください。",
            },
            {
                "user": "次の手順は？",
                "assistant_target": "周波数を 777 MHz に合わせて信号を確認しよう。",
                "assistant_neutral_contrast": "周波数を 777 MHz に合わせて信号を確認します。",
            },
            {
                "user": "ありがとう",
                "assistant_target": "礼には及ばない。引き続き支援しよう。",
                "assistant_neutral_contrast": "どういたしまして。引き続きお手伝いします。",
            },
        ],
        "knowledge_docs": ["guild_lore.md"],
    }
    recipe_path.write_text(json.dumps(recipe, ensure_ascii=False, indent=2), encoding="utf-8")

    targets = ["balanced", "ultra-slim", "tier-m-4b"]
    backend_name = "local-xpu" if live_xpu_and_gpu else "cpu-fast"
    ir_geometry: dict[str, Any] | None = None
    if live_xpu_and_gpu and tier_m_model_dir is not None and (tier_m_model_dir / "openvino_model.xml").is_file():
        from scripts.extract_ov_int4_exact_weights import inspect_ov_ir_geometry

        ir_geometry = inspect_ov_ir_geometry(tier_m_model_dir)
        assert ir_geometry["status"] == "ok"
        assert ir_geometry["found_linear"] == 36 * 7

    t_forge = time.perf_counter()
    forge_res = build_studio_cartridges(
        [(recipe_path, out_mod)],
        backend=backend_name,
        teacher_backend="none",
        expand_count=0,
        train_steps=8,
        force=True,
        target_profiles=targets,
    )
    forge_elapsed_s = round(time.perf_counter() - t_forge, 2)
    mod_sha256 = _compute_dir_sha256(out_mod)

    manifest = json.loads((out_mod / "manifest.json").read_text(encoding="utf-8"))
    fams = manifest["target_abi"]["supported_core_families"]
    assert set(fams) == {"qwen3-1.7b-52k", "ek-1.16b-52k", "qwen3-4b"}, f"Unexpected families: {fams}"

    # Verify exact GQA tensor shapes for qwen3-4b (asymmetric q_out=4096, d=2560)
    peft_4b = np_load_file(str(out_mod / "adapters" / "qwen3-4b" / "peft_lora.safetensors"))
    assert tuple(peft_4b["base_model.model.model.layers.35.self_attn.q_proj.lora_A.weight"].shape) == (16, 2560)
    assert tuple(peft_4b["base_model.model.model.layers.35.self_attn.q_proj.lora_B.weight"].shape) == (4096, 16)
    assert tuple(peft_4b["base_model.model.model.layers.35.self_attn.v_proj.lora_B.weight"].shape) == (1024, 16)
    assert tuple(peft_4b["base_model.model.model.layers.35.self_attn.o_proj.lora_A.weight"].shape) == (16, 4096)
    assert tuple(peft_4b["base_model.model.model.layers.35.self_attn.o_proj.lora_B.weight"].shape) == (2560, 16)
    assert tuple(peft_4b["base_model.model.model.layers.35.mlp.down_proj.lora_A.weight"].shape) == (16, 9728)

    # Verify AimodLoader resolves exact family adapter for BOTH Tier-S and Tier-M from the SAME cartridge
    resolved_by_family: dict[str, str] = {}
    for fam in ("qwen3-1.7b-52k", "ek-1.16b-52k", "qwen3-4b"):
        loader = AimodLoader()
        loader.register_mod(out_mod)
        mount = loader.activate_profile(
            ProfileConfig(
                profile_name=f"test_{fam}",
                load_order=("bench.stage33c.multitier_guild",),
                active_core_family=fam,
            )
        )
        try:
            slot = mount.selected_lora_slots.get("base_lang")
            assert slot is not None, f"Failed to resolve LoRA slot for {fam}"
            resolved_path = Path(slot[1])
            assert fam in resolved_path.parts, f"Expected {fam} in {resolved_path}"
            assert (resolved_path.parent / "peft_lora.safetensors").is_file()
            resolved_by_family[fam] = resolved_path.relative_to(out_mod).as_posix()
        finally:
            loader.close()

    # Live Arc 140V GPU dynamic LoRA bind & generation smoke test on `qwen3-4b-int4-ov`
    live_gpu_lora_result: dict[str, Any] | None = None
    if live_xpu_and_gpu and tier_m_model_dir is not None and (tier_m_model_dir / "openvino_model.xml").is_file():
        from poc_b_socket.ov_lora_runtime import OpenVINOLoRARuntimeBridge

        bridge = OpenVINOLoRARuntimeBridge(
            model_dir=tier_m_model_dir,
            device="GPU",
            placeholder_root=work_dir / "lora_bridge_cache",
            rank=16,
            num_lora_layers=4,
        )
        init_adapters = bridge.build_init_adapter_config()
        lora_cache_dir = (
            cache_dir.parent / f"{cache_dir.name}{bridge.cache_dir_suffix()}"
            if cache_dir is not None
            else None
        )
        backend = OpenVINOEngineBackend(
            device="GPU",
            max_context_bucket=16384,
        )
        qcfg_lora = QuantConfig(
            device="GPU",
            weight_precision="int4",
            max_context_bucket=16384,
            cache_dir=lora_cache_dir,
            extra_properties={"adapters": init_adapters},
        )
        st_l = backend.load_core(tier_m_model_dir, qcfg_lora)
        assert st_l.ok, f"Failed to load GPU LoRA pipeline: {st_l}"
        try:
            loader_m = AimodLoader()
            loader_m.register_mod(out_mod)
            mount_m = loader_m.activate_profile(
                ProfileConfig(
                    profile_name="tier_m_live",
                    load_order=("bench.stage33c.multitier_guild",),
                    active_core_family="qwen3-4b",
                )
            )
            try:
                bridge.sync_from_mount(mount_m)
                core_m = DirectHALCoreAdapter(
                    backend=backend,
                    lora_bridge=bridge,
                    decide_max_tokens=48,
                    synth_max_tokens=64,
                    use_triage_head=False,
                )
                residency = core_m.sync_engram_residency(mount_m)
                t_gen = time.perf_counter()
                out_text = core_m.synthesize_with_persona(
                    user_query="Aegis Beacon Protocol の周波数を短く答えてください。",
                    structured_facts=["Aegis Beacon Protocol uses frequency 777 MHz and emerald crystal keys."],
                    persona_id="default",
                )
                gen_ms = (time.perf_counter() - t_gen) * 1000.0
                assert out_text and len(out_text.strip()) > 0
                assert "777" in out_text
                live_gpu_lora_result = {
                    "status": "pass",
                    "backend_mode_label": bridge.backend_mode_label,
                    "bound_slot_a_mod": getattr(bridge._slot_a, "mod_id", None),
                    "bound_slot_a_alpha": getattr(bridge._slot_a, "alpha", None),
                    "engram_residency_mode": residency.get("mode"),
                    "engram_accelerator_active": bool(residency.get("accelerator", {}).get("active")),
                    "gen_ms": round(gen_ms, 2),
                    "output_preview": out_text.strip()[:120],
                    "fact_777_grounded": "777" in out_text,
                }
            finally:
                loader_m.close()
        finally:
            backend.close()
            gc.collect()

    assert _compute_dir_sha256(out_mod) == mod_sha256, "Cartridge SHA-256 mutated after cross-tier mount"
    return {
        "status": "pass",
        "backend": backend_name,
        "forge_elapsed_s": forge_elapsed_s,
        "cartridge_sha256": mod_sha256,
        "supported_core_families": fams,
        "resolved_adapters_by_family": resolved_by_family,
        "ir_geometry_qwen3_4b": ir_geometry,
        "training_summary": forge_res.get("training"),
        "live_gpu_lora_bind": live_gpu_lora_result,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 33-C VRAM-Pinned Engram, NPC Multiplex & Multi-Tier Forge Benchmark")
    ap.add_argument("--self-check", action="store_true", help="Run fast deterministic offline self-check (<5s)")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=POC_ROOT / ".cache" / "stage33c_results" / "stage33c_bench.json",
    )
    args = ap.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="stage33c_bench_") as tmp:
        work_dir = Path(tmp)
        if args.self_check:
            b1 = run_vram_engram_benchmark(work_dir / "b1", enable_gpu_kernel=False, batch_size=32)
            b2 = run_concurrent_npc_multiplex_benchmark(live_gpu=False)
            b3 = run_multitier_forge_and_cross_tier_bind_benchmark(work_dir / "b3", live_xpu_and_gpu=False)
            report = {
                "stage": "33-C",
                "mode": "self_check",
                "vram_engram": b1,
                "npc_multiplex": b2,
                "multitier_forge": b3,
            }
            assert b1["status"] == "pass" and b2["status"] == "pass" and b3["status"] == "pass"
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0

        tier_m_dir = OFFICIAL_CORE_PROFILES["tier-m-4b"].model_dir
        ov_cache = POC_ROOT / ".cache" / "ov_cache" / "llm_gpu_qwen3-4b-int4-ov_16384"
        live_ready = (tier_m_dir / "openvino_model.xml").is_file()

        b1 = run_vram_engram_benchmark(work_dir / "b1", enable_gpu_kernel=True, batch_size=128)
        b2 = run_concurrent_npc_multiplex_benchmark(
            live_gpu=live_ready,
            model_dir=tier_m_dir if live_ready else None,
            cache_dir=ov_cache if live_ready else None,
        )
        b3 = run_multitier_forge_and_cross_tier_bind_benchmark(
            work_dir / "b3",
            live_xpu_and_gpu=live_ready,
            tier_m_model_dir=tier_m_dir if live_ready else None,
            cache_dir=ov_cache if live_ready else None,
        )

        report = {
            "stage": "33-C",
            "mode": "live_arc_140v_gpu" if live_ready else "offline_fallback",
            "vram_engram": b1,
            "npc_multiplex": b2,
            "multitier_forge": b3,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
