"""Stage 33-C Offline Regression Suite: VRAM-Pinned Engram, NPC Multiplexing & Multi-Tier Forge.

Deterministic, zero-network, zero-model-weight tests verifying:
  1. `VRAMPinnedEngramBlender` numerical & semantic parity with frozen `EgmMultiModBlender`.
  2. `DirectHALCoreAdapter.sync_engram_residency()` activates accelerator on GPU only (0 overhead on NPU)
     and isolates `_pending_focused_facts` per thread.
  3. `NPCRequestMultiplexer` Tier-S vs Tier-M capability auto-config, P0 overtake, per-NPC fairness,
     fast-lane bypass, queue-full backpressure, and `ResidentKernelRuntime` integration.
  4. `CoreProfileSpec.lora_projection_dims()` exact GQA geometry (Qwen3-4B asymmetric `q_out=4096, d=2560`).
  5. `mod_studio.py` preserves default Dual-Core Tier-S loop unchanged while supporting opt-in
     multi-tier (`--include-tier-m` / `--target-profiles`) forging across `cpu-fast` & `local-xpu`
     with 100% frozen base-weight fingerprint verification and cross-tier `AimodLoader` resolution.
  6. Zero `torch` import in new Layer-3 runtime modules.
"""

from __future__ import annotations

import ast
import concurrent.futures
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader, ProfileConfig
from ek_core.egm_mmap import EgmCartridge, EgmMultiModBlender
from ek_core.ek_compile_fast import compile_aimod_fast
from ek_core.engine_hal import BackendStatus, EngineCapabilities, IEngineBackend, StepOutput, TokenSpan
from ek_core.span_hasher import RollingSpanHasher
from poc_a_router.core_profiles import OFFICIAL_CORE_PROFILES
from poc_a_router.ek_daemon import ResidentKernelRuntime
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_a_router.npc_request_multiplexer import (
    MultiplexConfig,
    MultiplexQueueFullError,
    NPCRequestMultiplexer,
)
from poc_a_router.npu_preempt_scheduler import NPUPriority
from poc_a_router.vram_engram_accelerator import VRAMPinnedEngramBlender


class _StubBackend(IEngineBackend):
    def __init__(self, *, device: str, tier: str, supports_vram: bool, dynamic_batch: bool) -> None:
        self._device = device
        self._pinned_engrams: dict[str, Any] = {}
        self._caps = EngineCapabilities(
            supports_device_resident_engram=supports_vram,
            supports_dynamic_batching=dynamic_batch,
            max_context_bucket=16384 if tier == "M" else 4096,
            device_name=device,
            tier=tier,
            supports_zero_recompile_adapters=True,
        )

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._caps

    def init_engine(self, model_path: str | Path, quant_config: Any | None = None) -> BackendStatus:
        return BackendStatus(ok=True, code="OK", message="stub")

    def load_core(self, model_path: str | Path, quant_config: Any | None = None) -> BackendStatus:
        return BackendStatus(ok=True, code="OK", message="stub")

    def bind_adapters(self, adapter_specs: Any) -> BackendStatus:
        return BackendStatus(ok=True, code="OK", message="stub")

    def pin_engram_to_device(
        self,
        mod_id: str,
        egm_source: Any,
        num_bytes: int | None = None,
    ) -> BackendStatus:
        if not self._caps.supports_device_resident_engram:
            return BackendStatus(ok=False, code="UNSUPPORTED_USE_CPU_PREFETCH", message="npu")
        mm = getattr(egm_source, "_mm", None)
        if mm is not None:
            self._pinned_engrams[mod_id] = np.frombuffer(mm, dtype=np.uint8).copy()
        else:
            self._pinned_engrams[mod_id] = b""
        return BackendStatus(ok=True, code="PINNED", message="pinned")

    def step(self, tokens: TokenSpan, engram: Any = None) -> tuple[BackendStatus, StepOutput]:
        return (
            BackendStatus(ok=True, code="OK", message="ok"),
            StepOutput(
                text="ok",
                ttft_ms=1.0,
                tpot_ms=1.0,
                tokens_generated=2,
                throughput_tok_s=100.0,
                used_device_resident_engram=bool(self._pinned_engrams),
            ),
        )

    def close(self) -> None:
        self._pinned_engrams.clear()


class _FastStubCore:
    supports_l2_state = True
    has_hidden_l1_socket = False

    def decide(
        self,
        user_query: str,
        engram_lookup: Any,
        l2_evidence: list[Any],
        persona_id: str = "default",
        l2_searched: bool = True,
        **kwargs: Any,
    ) -> MicroDecisionFrame:
        return MicroDecisionFrame(action=ActionType.ANSWER, confidence=0.95, direct_text=f"ans:{user_query[:24]}")

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        return f"synth:{user_query[:24]}"


def _compile_two_layer_egm(tmp_path: Path) -> tuple[EgmCartridge, EgmCartridge, list[str]]:
    base_dir = tmp_path / "base.aimod"
    patch_dir = tmp_path / "patch.aimod"
    src_dir = tmp_path / "src_docs"
    src_dir.mkdir(parents=True, exist_ok=True)
    base_md = src_dir / "base_lore.md"
    patch_md = src_dir / "patch_lore.md"
    base_md.write_text(
        "# Relay Alpha\nRelay Alpha-901 runs at 150 MHz in Sector-A.\n\n"
        "# Relay Beta\nRelay Beta-902 runs at 250 MHz in Sector-B.\n",
        encoding="utf-8",
    )
    patch_md.write_text(
        "# Override Alpha\nRelay Alpha-901 now runs at 999 MHz with Helium-3.\n",
        encoding="utf-8",
    )
    compile_aimod_fast(
        [base_md],
        base_dir,
        mod_id="test.base",
        display_name="Test Base",
        override_mode="blend",
    )
    compile_aimod_fast(
        [patch_md],
        patch_dir,
        mod_id="test.patch",
        display_name="Test Patch",
        override_mode="replace",
    )
    c_base = EgmCartridge(mod_id="test.base", path=base_dir / "memory" / "knowledge.egm", override_mode="blend")
    c_patch = EgmCartridge(mod_id="test.patch", path=patch_dir / "memory" / "knowledge.egm", override_mode="replace")
    queries = [
        "Tell me about Relay Alpha-901 in Sector-A",
        "Tell me about Relay Beta-902 in Sector-B",
        "Completely unrelated query with zero hits XYZ987",
    ]
    return c_base, c_patch, queries


def test_vram_engram_accelerator_exact_parity_with_frozen_blender(tmp_path: Path) -> None:
    c_base, c_patch, queries = _compile_two_layer_egm(tmp_path)
    try:
        ref = EgmMultiModBlender([c_base, c_patch])
        accel = VRAMPinnedEngramBlender([c_base, c_patch], cache_max_entries=32, enable_gpu_kernel=False)
        hasher = RollingSpanHasher(prefer_xxh3=c_base.prefer_xxh3)
        probes_list = [hasher.scan_prompt_text(q) for q in queries]

        ref_out = [ref.query_probes(p) for p in probes_list]
        got_cold = [accel.query_probes(p) for p in probes_list]
        got_hot = [accel.query_probes(p) for p in probes_list]
        got_batch = accel.query_probes_batch(probes_list, use_gpu_gather=False)

        for cand in (got_cold, got_hot, got_batch):
            for r, g in zip(ref_out, cand):
                assert g.zero_flag == r.zero_flag
                assert g.matched_mods == r.matched_mods
                assert g.total_hits == r.total_hits
                assert np.allclose(g.vector_256, r.vector_256, atol=1e-5)

        st = accel.get_stats()
        assert st["active"] is True
        assert st["cache_hits"] == len(queries)
        assert st["cache_misses"] == len(queries)
        assert st["batch_queries"] == 1
        assert st["indexed_slots"] == c_base.num_slots + c_patch.num_slots
    finally:
        c_base.close()
        c_patch.close()


def test_hal_adapter_sync_engram_residency_activates_accelerator_only_on_gpu(tmp_path: Path) -> None:
    c_base, c_patch, _ = _compile_two_layer_egm(tmp_path)
    try:
        class _MountStub:
            engram_blender = EgmMultiModBlender([c_base, c_patch])

        # Tier-S NPU: dram_prefetch -> accelerator must stay disabled (0 overhead)
        npu_backend = _StubBackend(device="NPU", tier="S", supports_vram=False, dynamic_batch=False)
        npu_adapter = DirectHALCoreAdapter(backend=npu_backend)
        res_npu = npu_adapter.sync_engram_residency(_MountStub())
        assert res_npu["mode"] == "dram_prefetch"
        assert npu_adapter.get_engram_accelerator() is None
        assert res_npu["accelerator"]["active"] is False

        # Tier-M GPU: vram_pinned -> accelerator auto-constructed from pinned buffers
        gpu_backend = _StubBackend(device="GPU", tier="M", supports_vram=True, dynamic_batch=True)
        gpu_adapter = DirectHALCoreAdapter(backend=gpu_backend)
        res_gpu = gpu_adapter.sync_engram_residency(_MountStub())
        assert res_gpu["mode"] == "vram_pinned"
        assert gpu_adapter.get_engram_accelerator() is not None
        assert res_gpu["accelerator"]["active"] is True
        assert set(res_gpu["accelerator"]["indexed_mods"]) == {"test.base", "test.patch"}
    finally:
        c_base.close()
        c_patch.close()


def test_hal_adapter_pending_focused_facts_thread_isolation() -> None:
    gpu_backend = _StubBackend(device="GPU", tier="M", supports_vram=True, dynamic_batch=True)
    adapter = DirectHALCoreAdapter(backend=gpu_backend)
    barrier = threading.Barrier(2)
    seen: dict[str, Any] = {}

    def _worker(tag: str) -> None:
        adapter._pending_focused_facts = (f"q_{tag}", [f"fact_{tag}"])
        barrier.wait(timeout=2.0)
        seen[tag] = adapter._pending_focused_facts

    t1 = threading.Thread(target=_worker, args=("npc_a",))
    t2 = threading.Thread(target=_worker, args=("npc_b",))
    t1.start()
    t2.start()
    t1.join(timeout=3.0)
    t2.join(timeout=3.0)
    assert seen["npc_a"] == ("q_npc_a", ["fact_npc_a"])
    assert seen["npc_b"] == ("q_npc_b", ["fact_npc_b"])


def test_npc_multiplexer_tier_s_vs_tier_m_capability_config() -> None:
    cfg_s = MultiplexConfig.from_capabilities(
        EngineCapabilities(False, False, 4096, "NPU", "S", True), tier="S"
    )
    assert (cfg_s.max_prep_concurrency, cfg_s.max_fast_lane_concurrency, cfg_s.max_infer_concurrency) == (1, 1, 1)

    cfg_m = MultiplexConfig.from_capabilities(
        EngineCapabilities(True, True, 16384, "GPU", "M", True), tier="M"
    )
    assert (cfg_m.max_prep_concurrency, cfg_m.max_fast_lane_concurrency, cfg_m.max_infer_concurrency) == (4, 4, 1)
    assert cfg_m.supports_dynamic_batching is True


def test_npc_multiplexer_priority_overtake_and_per_npc_fairness() -> None:
    mux = NPCRequestMultiplexer(
        MultiplexConfig(
            tier="M",
            supports_dynamic_batching=True,
            max_prep_concurrency=4,
            max_fast_lane_concurrency=4,
            max_infer_concurrency=1,
            max_queue_depth=16,
            fair_npc_scheduling=True,
        )
    )
    order: list[str] = []
    lock = threading.Lock()
    entered_p2 = threading.Event()
    release_p2 = threading.Event()

    def _run(npc: str, prio: NPUPriority, block: bool = False) -> None:
        with mux.acquire_infer(npc_id=npc, priority=prio):
            if block:
                entered_p2.set()
                release_p2.wait(timeout=2.0)
            with lock:
                order.append(f"{npc}:{prio.label}")
            time.sleep(0.005)

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        f_p2 = ex.submit(_run, "bg", NPUPriority.P2_BACKGROUND, True)
        assert entered_p2.wait(timeout=2.0)
        # Burst 2 requests for npc_a, then 1 for npc_b, then 1 P0 hero
        f_a1 = ex.submit(_run, "npc_a", NPUPriority.P1_INTERACTIVE)
        time.sleep(0.01)
        f_a2 = ex.submit(_run, "npc_a", NPUPriority.P1_INTERACTIVE)
        time.sleep(0.01)
        f_b1 = ex.submit(_run, "npc_b", NPUPriority.P1_INTERACTIVE)
        time.sleep(0.01)
        f_p0 = ex.submit(_run, "npc_hero", NPUPriority.P0_REALTIME)
        time.sleep(0.02)
        release_p2.set()
        for f in (f_p2, f_a1, f_a2, f_b1, f_p0):
            f.result(timeout=5.0)

    assert order[0] == "bg:p2"
    assert order[1] == "npc_hero:p0", f"Expected P0 overtake first, got {order}"
    # Fairness check: npc_b must run BEFORE npc_a's 2nd queued request
    idx_b1 = order.index("npc_b:p1")
    a_positions = [i for i, x in enumerate(order) if x == "npc_a:p1"]
    assert idx_b1 < a_positions[1], f"Per-NPC fairness failed: {order}"
    st = mux.get_status()
    assert st["p0_overtakes"] >= 1
    assert st["completed_requests"] == 5


def test_npc_multiplexer_fast_lane_bypass_and_backpressure() -> None:
    mux = NPCRequestMultiplexer(
        MultiplexConfig(
            tier="M",
            supports_dynamic_batching=True,
            max_fast_lane_concurrency=4,
            max_infer_concurrency=1,
            max_queue_depth=1,
            queue_timeout_s=2.0,
        )
    )
    entered = threading.Event()
    release = threading.Event()

    def _holder() -> None:
        with mux.acquire_infer(npc_id="npc_busy", priority=NPUPriority.P1_INTERACTIVE):
            entered.set()
            release.wait(timeout=2.0)

    def _waiter() -> None:
        with mux.acquire_infer(npc_id="npc_wait", priority=NPUPriority.P1_INTERACTIVE):
            pass

    t_hold = threading.Thread(target=_holder)
    t_hold.start()
    assert entered.wait(timeout=2.0)

    # Fast lane completes immediately while infer lane is blocked
    t0 = time.perf_counter()
    with mux.acquire_fast_lane(npc_id="npc_bank", priority=NPUPriority.P1_INTERACTIVE):
        pass
    assert (time.perf_counter() - t0) < 0.25

    # Queue 1 waiter (fills max_queue_depth=1), then next request must trigger MultiplexQueueFullError
    t_wait = threading.Thread(target=_waiter)
    t_wait.start()
    time.sleep(0.03)
    with pytest.raises(MultiplexQueueFullError):
        with mux.acquire_infer(npc_id="npc_overflow", priority=NPUPriority.P1_INTERACTIVE):
            pass

    release.set()
    t_hold.join(timeout=3.0)
    t_wait.join(timeout=3.0)
    st = mux.get_status()
    assert st["fast_lane_bypasses"] == 1
    assert st["rejected_queue_full"] == 1


def test_ek_daemon_scheduler_status_exposes_multiplexer_and_npc_id() -> None:
    rt = ResidentKernelRuntime(
        core_adapter=_FastStubCore(),  # type: ignore[arg-type]
        core_profile="tier-m-4b",
        active_core_family="qwen3-4b",
    )
    try:
        resp = rt.handle_chat_completion(
            {"model": "qwen3-4b", "messages": [{"role": "user", "content": "Hello guild"}]},
            header_priority="p0",
            header_npc_id="npc_aria",
        )
        assert resp["choices"][0]["message"]["content"]
        sched = rt.get_scheduler_status()
        assert "multiplexer" in sched
        mux = sched["multiplexer"]
        assert mux["tier"] == "M"
        assert mux["per_npc"]["npc_aria"]["completed"] >= 1
    finally:
        rt.close()


def test_core_profiles_exact_gqa_lora_projection_dims() -> None:
    d_bal = OFFICIAL_CORE_PROFILES["balanced"].lora_projection_dims()
    assert d_bal == {
        "self_attn.q_proj": (2048, 2048),
        "self_attn.v_proj": (2048, 1024),
        "self_attn.o_proj": (2048, 2048),
        "mlp.down_proj": (6144, 2048),
    }
    d_4b = OFFICIAL_CORE_PROFILES["tier-m-4b"].lora_projection_dims()
    assert d_4b == {
        "self_attn.q_proj": (2560, 4096),
        "self_attn.v_proj": (2560, 1024),
        "self_attn.o_proj": (4096, 2560),
        "mlp.down_proj": (9728, 2560),
    }
    d_8b = OFFICIAL_CORE_PROFILES["tier-m-8b"].lora_projection_dims()
    assert d_8b == {
        "self_attn.q_proj": (4096, 4096),
        "self_attn.v_proj": (4096, 1024),
        "self_attn.o_proj": (4096, 4096),
        "mlp.down_proj": (12288, 4096),
    }


def test_mod_studio_default_dual_core_unchanged_and_opt_in_multitier_cpu_fast(tmp_path: Path) -> None:
    from safetensors.numpy import load_file as np_load_file
    from scripts.mod_studio import build_studio_cartridges, resolve_studio_target_profiles

    # Default MUST remain Tier-S Dual-Core only (balanced + ultra-slim)
    default_specs = resolve_studio_target_profiles()
    assert [s.profile_name for s in default_specs] == ["balanced", "ultra-slim"]

    # Opt-in include_tier_m includes all 4 official profiles
    all_specs = resolve_studio_target_profiles(include_tier_m=True)
    assert [s.profile_name for s in all_specs] == ["balanced", "ultra-slim", "tier-m-4b", "tier-m-8b"]

    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(
        json.dumps(
            {
                "mod_id": "test.stage33c.multitier",
                "display_name": "Stage 33-C MultiTier",
                "version": "1.0.0",
                "slot_role": "base_lang",
                "seed_examples": [
                    {
                        "user": "こんにちは",
                        "assistant_target": "ようこそ。案内を任せたまえ。",
                        "assistant_neutral_contrast": "こんにちは。ご案内します。",
                    },
                    {
                        "user": "調子はどう？",
                        "assistant_target": "良好だ。準備は整っている。",
                        "assistant_neutral_contrast": "順調です。準備できています。",
                    },
                    {
                        "user": "次の予定は？",
                        "assistant_target": "観測座標の確認が残っている。",
                        "assistant_neutral_contrast": "次は観測座標を確認します。",
                    },
                    {
                        "user": "ありがとう",
                        "assistant_target": "礼には及ばない。引き続き支援しよう。",
                        "assistant_neutral_contrast": "どういたしまして。引き続きお手伝いします。",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    out_mod = tmp_path / "multitier.aimod"
    res = build_studio_cartridges(
        [(recipe_path, out_mod)],
        backend="cpu-fast",
        teacher_backend="none",
        expand_count=0,
        force=True,
        include_tier_m=True,
    )
    assert res["status"] == "ok"
    manifest = json.loads((out_mod / "manifest.json").read_text(encoding="utf-8"))
    fams = manifest["target_abi"]["supported_core_families"]
    assert set(fams) == {"qwen3-1.7b-52k", "ek-1.16b-52k", "qwen3-4b", "qwen3-8b"}

    # Verify Qwen3-4B asymmetric GQA LoRA + sidecar + CVec tensor shapes
    peft_4b = np_load_file(str(out_mod / "adapters" / "qwen3-4b" / "peft_lora.safetensors"))
    assert tuple(peft_4b["base_model.model.model.layers.32.self_attn.q_proj.lora_A.weight"].shape) == (16, 2560)
    assert tuple(peft_4b["base_model.model.model.layers.32.self_attn.q_proj.lora_B.weight"].shape) == (4096, 16)
    assert tuple(peft_4b["base_model.model.model.layers.35.self_attn.o_proj.lora_A.weight"].shape) == (16, 4096)
    assert tuple(peft_4b["base_model.model.model.layers.35.self_attn.o_proj.lora_B.weight"].shape) == (2560, 16)
    sidecar_4b = np_load_file(str(out_mod / "adapters" / "qwen3-4b" / "sidecar_lora.safetensors"))
    assert tuple(sidecar_4b["layer_35.A"].shape) == (4096, 16)
    assert tuple(sidecar_4b["layer_35.B"].shape) == (16, 2560)
    cvec_4b = np_load_file(str(out_mod / "adapters" / "qwen3-4b" / "persona_cvec.safetensors"))
    assert tuple(cvec_4b["layer_34"].shape) == (2560,)

    # Verify AimodLoader resolves distinct adapter dirs per active core_family from the SAME cartridge
    for fam in ("qwen3-1.7b-52k", "ek-1.16b-52k", "qwen3-4b", "qwen3-8b"):
        loader = AimodLoader()
        loader.register_mod(out_mod)
        mount = loader.activate_profile(
            ProfileConfig(
                profile_name=f"p_{fam}",
                load_order=("test.stage33c.multitier",),
                active_core_family=fam,
            )
        )
        try:
            slot = mount.selected_lora_slots.get("base_lang")
            assert slot is not None
            assert fam in Path(slot[1]).parts
        finally:
            loader.close()


def test_mod_studio_local_xpu_backend_forges_with_frozen_base_weights(tmp_path: Path) -> None:
    from safetensors.numpy import load_file as np_load_file
    from scripts.mod_studio import forge_adapters_local_xpu

    out_root = tmp_path / "xpu_adapters"
    res = forge_adapters_local_xpu(
        mod_slug="stage33c_unit",
        dataset={"pairs": [{"user": "hello", "assistant": "greetings"}]},
        out_adapters_root=out_root,
        train_steps=6,
        target_profiles=["tier-m-4b"],
    )
    assert len(res["results"]) == 1
    r0 = res["results"][0]
    assert r0["core_family"] == "qwen3-4b"
    assert r0["frozen_fingerprint_match"] is True
    assert r0["final_loss"] <= r0["init_loss"]
    peft = np_load_file(str(out_root / "qwen3-4b" / "peft_lora.safetensors"))
    assert tuple(peft["base_model.model.model.layers.35.self_attn.q_proj.lora_B.weight"].shape) == (4096, 16)


def test_stage33c_runtime_modules_never_import_torch() -> None:
    for rel in (
        "poc_a_router/vram_engram_accelerator.py",
        "poc_a_router/npc_request_multiplexer.py",
    ):
        tree = ast.parse((POC_ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "torch" and not alias.name.startswith("torch."), f"torch import in {rel}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "torch" and not mod.startswith("torch."), f"torch import in {rel}"


def test_npc_multiplexer_stfq_prevents_veteran_starvation_under_newcomer_burst() -> None:
    """Audit MUST-FIX #1: Veteran NPC with prior dispatches must not starve under newcomer bursts."""
    mux = NPCRequestMultiplexer(
        MultiplexConfig(
            tier="M",
            supports_dynamic_batching=True,
            max_infer_concurrency=1,
            max_queue_depth=32,
            fair_npc_scheduling=True,
        ),
        max_tracked_npcs=32,
    )
    # Give npc_veteran 20 prior dispatches so its historical epoch is far above 0
    for _ in range(20):
        with mux.acquire_infer(npc_id="npc_veteran", priority=NPUPriority.P1_INTERACTIVE):
            pass

    order: list[str] = []
    lock = threading.Lock()
    entered = threading.Event()
    release = threading.Event()

    def _run(npc: str, block: bool = False) -> None:
        with mux.acquire_infer(npc_id=npc, priority=NPUPriority.P1_INTERACTIVE):
            if block:
                entered.set()
                release.wait(timeout=2.0)
            with lock:
                order.append(npc)
            time.sleep(0.004)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        f_hold = ex.submit(_run, "holder", True)
        assert entered.wait(timeout=2.0)
        # Veteran queues FIRST, then 4 brand-new NPC IDs arrive after it
        f_vet = ex.submit(_run, "npc_veteran")
        time.sleep(0.015)
        f_new = [ex.submit(_run, f"npc_new_{i}") for i in range(4)]
        time.sleep(0.02)
        release.set()
        for f in [f_hold, f_vet, *f_new]:
            f.result(timeout=5.0)

    # Because newcomers are floored at virtual epoch V(t), veteran (queued earlier at V(t)) runs BEFORE newcomers
    assert order[0] == "holder"
    assert order[1] == "npc_veteran", f"Veteran NPC starved by newcomers: {order}"

    # Verify bounded memory for dynamic NPC IDs
    for i in range(60):
        with mux.acquire_fast_lane(npc_id=f"ephemeral_{i}", priority=NPUPriority.P1_INTERACTIVE):
            pass
    assert len(mux.get_status()["per_npc"]) <= 32


def test_npc_multiplexer_base_exception_cleans_up_queue_and_p0_guard() -> None:
    """Audit MUST-FIX #2: BaseException (e.g. KeyboardInterrupt) must not livelock queue or leak P0 guard."""
    from poc_a_router.npu_preempt_scheduler import PreemptibleNPUScheduler

    sched = PreemptibleNPUScheduler()
    mux = NPCRequestMultiplexer(
        MultiplexConfig(tier="M", supports_dynamic_batching=True, max_infer_concurrency=1),
        scheduler=sched,
    )

    with pytest.raises(KeyboardInterrupt):
        with mux.acquire_infer(npc_id="npc_abort", priority=NPUPriority.P0_REALTIME):
            raise KeyboardInterrupt("simulated interrupt")

    # P0 guard must not leak and subsequent requests must pass cleanly
    assert not sched.has_p0_waiter()
    with mux.acquire_infer(npc_id="npc_after", priority=NPUPriority.P1_INTERACTIVE) as lease:
        assert lease.npc_id == "npc_after"
    st = mux.get_status()
    assert st["active_infer"] == 0
    assert st["queued_infer"] == 0


def test_vram_engram_single_slot_owns_data_and_allows_cartridge_close(tmp_path: Path) -> None:
    """Audit MUST-FIX #3: num_slots==1 mmap must not raise BufferError on EgmCartridge.close()."""
    import struct
    from ek_core.egm_mmap import HEADER_STRUCT, SLOT_STRUCT

    egm_path = tmp_path / "one_slot.egm"
    hdr = HEADER_STRUCT.pack(b"EGM1", 1, 256, 2, 1, 3, 1, 0x1234, 1)
    slot = SLOT_STRUCT.pack(42, 0.25, 0.9, *([1] * 256))
    egm_path.write_bytes(hdr + slot)

    # Bypass num_slots>=64 check via mmap wrapper to exercise exact num_slots==1 OWNDATA edge case
    import mmap

    with egm_path.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            class _SingleSlotCart:
                mod_id = "single.slot"
                override_mode = "blend"
                base_weight = 1.0
                byte_offset = 0
                num_slots = 1
                prefer_xxh3 = True
                _mm = mm
                path = egm_path

            blender = VRAMPinnedEngramBlender([_SingleSlotCart()], enable_gpu_kernel=False)
            tbl = blender._tables[0]
            assert tbl.verify_tags.flags.owndata is True
            assert tbl.payloads.flags.owndata is True
            assert tbl.scales.flags.owndata is True
            assert tbl.salience.flags.owndata is True
            # Closing mmap MUST NOT raise BufferError!
            mm.close()
        finally:
            if not mm.closed:
                mm.close()


def test_hal_adapter_hybrid_vram_dram_cumulative_limit_and_stale_eviction(tmp_path: Path) -> None:
    """Audit MUST-FIX #4: Cumulative vram_pin_max_bytes enforcement, no oversize heap copy, stale eviction."""
    c_base, c_patch, _ = _compile_two_layer_egm(tmp_path)
    try:
        base_size = c_base.path.stat().st_size
        patch_size = c_patch.path.stat().st_size

        class _MountBoth:
            engram_blender = EgmMultiModBlender([c_base, c_patch])

        class _MountOne:
            engram_blender = EgmMultiModBlender([c_base])

        # Budget allows first cartridge only (cumulative sum exceeds budget -> hybrid_vram_dram)
        gpu_backend = _StubBackend(device="GPU", tier="M", supports_vram=True, dynamic_batch=True)
        adapter = DirectHALCoreAdapter(backend=gpu_backend, vram_pin_max_bytes=base_size)
        assert base_size + patch_size > base_size
        res_hybrid = adapter.sync_engram_residency(_MountBoth())
        assert res_hybrid["mode"] == "hybrid_vram_dram"
        assert res_hybrid["pinned_mods"] == ["test.base"]
        assert res_hybrid["dram_prefetch_mods"] == ["test.patch"]
        assert res_hybrid["skipped_oversize_mods"] == ["test.patch"]
        # Hybrid mode must NOT copy oversize cartridge into heap via VRAMPinnedEngramBlender
        assert adapter.get_engram_accelerator() is None

        # Pre-seed stale entry and verify eviction on subsequent sync
        gpu_backend._pinned_engrams["stale.unmounted"] = b"stale"
        res_one = adapter.sync_engram_residency(_MountOne())
        assert res_one["mode"] == "vram_pinned"
        assert adapter.get_engram_accelerator() is not None
        assert "stale.unmounted" not in gpu_backend._pinned_engrams
    finally:
        c_base.close()
        c_patch.close()


def test_mod_studio_cache_isolation_between_multitier_and_default_rebuild(tmp_path: Path) -> None:
    """Audit MUST-FIX #5 + NICE-TO-HAVE #2: Rebuilding default Tier-S must not leak cached Tier-M adapters."""
    from scripts.mod_studio import build_studio_cartridges, validate_studio_recipe

    # Path traversal mod_id must be rejected
    bad_recipe = tmp_path / "bad_recipe.json"
    bad_recipe.write_text(
        json.dumps(
            {
                "mod_id": "bad..traversal/evil",
                "display_name": "Bad",
                "slot_role": "none",
                "seed_examples": [],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        validate_studio_recipe(bad_recipe)

    recipe_path = tmp_path / "iso_recipe.json"
    recipe_path.write_text(
        json.dumps(
            {
                "mod_id": "test.stage33c.cache_iso",
                "display_name": "Cache Isolation Test",
                "version": "1.0.0",
                "slot_role": "base_lang",
                "seed_examples": [
                    {"user": "a", "assistant_target": "あ", "assistant_neutral_contrast": "ア"},
                    {"user": "b", "assistant_target": "い", "assistant_neutral_contrast": "イ"},
                    {"user": "c", "assistant_target": "う", "assistant_neutral_contrast": "ウ"},
                    {"user": "d", "assistant_target": "え", "assistant_neutral_contrast": "エ"},
                ],
            }
        ),
        encoding="utf-8",
    )

    # First build WITH Tier-M
    out_multi = tmp_path / "out_multi.aimod"
    build_studio_cartridges(
        [(recipe_path, out_multi)],
        backend="cpu-fast",
        teacher_backend="none",
        expand_count=0,
        force=True,
        include_tier_m=True,
    )
    m_multi = json.loads((out_multi / "manifest.json").read_text(encoding="utf-8"))
    assert "qwen3-4b" in m_multi["target_abi"]["supported_core_families"]

    # Second build of the SAME mod_slug with DEFAULT Tier-S only -> MUST NOT inherit stale Tier-M!
    out_default = tmp_path / "out_default.aimod"
    build_studio_cartridges(
        [(recipe_path, out_default)],
        backend="cpu-fast",
        teacher_backend="none",
        expand_count=0,
        force=True,
        include_tier_m=False,
    )
    m_def = json.loads((out_default / "manifest.json").read_text(encoding="utf-8"))
    assert m_def["target_abi"]["supported_core_families"] == ["qwen3-1.7b-52k", "ek-1.16b-52k"]
    assert not (out_default / "adapters" / "qwen3-4b").exists()
    assert not (out_default / "adapters" / "qwen3-8b").exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
