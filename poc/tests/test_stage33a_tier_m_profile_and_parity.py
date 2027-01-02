"""Stage 33-A Regression Suite (#47): Tier-M (4B-8B GPU) Profile Skeleton & Cross-Tier Parity.

Verifies all Stage 33-A architecture contracts without downloading multi-GB weights:
1. Official Tier-S (`balanced`, `ultra-slim`) invariants preserved + Opt-In Tier-M (`tier-m-4b`, `tier-m-8b`).
2. `detect_core_family_from_model_dir` / `detect_core_profile_from_model_dir` across Tier-S & Tier-M geometries.
3. GPU VRAM probe (`GpuMemoryInfo`) & Tier-aware `resolve_device_for_profile` (DISCRETE > INTEGRATED, NPU guard, VRAM floor).
4. `DialogueBank` `is_small_core_family` concat-order bugfix & `>= 3B` automatic `anchor_only` promotion.
5. Same `.aimod` cartridge running unmodified on Tier-S (`hybrid_bank_first`) vs Tier-M (`anchor_only`).
6. Cross-tier LoRA mismatch quarantine in both `AimodLoader` and `ek_daemon._resolve_roleplay_mod_lora_spec_locked`.
7. L3 100 MB hybrid VRAM-Pinned Engram residency tracking (`sync_engram_residency`) with 0 B diff in `poc/ek_core/`.
8. Opt-in isolation in `setup_doctor`, `bootstrap_models`, `AutoGameWatcher`, and `switch_core_profile` preflight.
9. Pure-runtime invariants (`torch` not imported, Layer-0 0 B diff vs `v0.2.0`, `ui_cockpit.html` size/hygiene).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import pytest

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
for _p in (str(REPO_ROOT), str(POC_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ek_core.aimod_loader import AimodLoader, ProfileConfig
from ek_core.egm_mmap import EgmCartridge
from ek_core.ek_compile_fast import compile_aimod_fast
from ek_core.engine_hal import BackendStatus, EngineCapabilities, EngramInput256, IEngineBackend, QuantConfig, StepOutput, TokenSpan
from poc_a_router.auto_game_watcher import AutoGameWatcher
from poc_a_router.core_profiles import (
    DEFAULT_INSTALL_PROFILES,
    OFFICIAL_CORE_PROFILES,
    TIER_M_PROFILES,
    VALID_CORE_PROFILES,
    detect_core_family_from_model_dir,
    detect_core_profile_from_model_dir,
    get_core_profile_by_family,
    get_core_profile_spec,
    get_profiles_by_tier,
    get_required_core_profiles,
)
from poc_a_router.device_resolver import (
    GpuMemoryInfo,
    pick_best_gpu_device,
    probe_gpu_memory_info,
    resolve_device_for_profile,
    resolve_openvino_device,
)
from poc_a_router.dialogue_bank import (
    is_small_core_family,
    is_small_tier_model,
    resolve_effective_bank_mode,
)
from poc_a_router.ek_daemon import ResidentKernelRuntime
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
from poc_a_router.roleplay_engine import RoleplayWorldEngine
from poc_a_router.setup_doctor import run_setup_doctor
from poc_b_socket.backbone_profiles import BACKBONE_PROFILES


class _StubBackend(IEngineBackend):
    """Minimal in-memory IEngineBackend stub for testing L3 VRAM-Pinned Engram & daemon lifecycle."""

    def __init__(self, device: str = "GPU", supports_vram: bool = True) -> None:
        self._device = device
        self._supports_vram = supports_vram
        self.pinned: dict[str, int] = {}
        self.closed = False
        self._model_path = Path("qwen3-1.7b-52k-triage-v2-int4-ov")

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            supports_device_resident_engram=self._supports_vram,
            supports_dynamic_batching=self._supports_vram,
            max_context_bucket=16384 if self._supports_vram else 4096,
            device_name=self._device,
            tier="Tier-M (GPU)" if self._supports_vram else "Tier-S (NPU)",
            supports_zero_recompile_adapters=True,
        )

    def load_core(self, model_path: str | Path, cfg: QuantConfig | None = None) -> BackendStatus:
        self._model_path = Path(model_path)
        return BackendStatus(ok=True, code="OK")

    def bind_adapters(self, lora_slot_a=None, lora_slot_b=None, merged_persona_cvec=None, **kwargs) -> BackendStatus:
        return BackendStatus(ok=True, code="OK")

    def pin_engram_to_device(self, mod_id: str, egm_source, num_bytes: int | None = None) -> BackendStatus:
        if not self._supports_vram:
            return BackendStatus(ok=True, code="UNSUPPORTED_USE_CPU_PREFETCH")
        self.pinned[mod_id] = int(num_bytes or 0)
        return BackendStatus(ok=True, code="PINNED")

    def step(self, tokens: TokenSpan, engram: EngramInput256 | None = None) -> tuple[BackendStatus, StepOutput]:
        return BackendStatus(ok=True, code="OK"), StepOutput(generated_text="ok", tokens_generated=1)

    def close(self) -> None:
        self.closed = True


def _build_minimal_rp_aimod(
    mod_dir: Path,
    *,
    target_core_family: str = "qwen3-1.7b-52k",
    include_tier_s_adapter: bool = True,
    include_tier_m_adapter: bool = False,
    direct_lora_path: str | None = None,
) -> Path:
    """Create a 100% IP-neutral pure-data roleplay_world .aimod cartridge for cross-tier tests."""
    src_md = mod_dir.parent / f"{mod_dir.name}_src.md"
    src_md.write_text(
        "# Orbit-7 Relay\nOrbit-7 Relay operates on 420 MHz encrypted pulse channels.\n",
        encoding="utf-8",
    )
    compile_aimod_fast(
        input_paths=[src_md],
        out_mod_dir=mod_dir,
        mod_id="stage33a_rp_world",
        display_name="Stage 33-A Test RP World",
    )
    egm_files = sorted((mod_dir / "memory").glob("*.egm"))
    db_files = sorted((mod_dir / "memory").glob("*.db"))
    assert egm_files and db_files
    egm_rel = f"memory/{egm_files[0].name}"
    db_rel = f"memory/{db_files[0].name}"

    persona_rules = {
        "schema_version": "1.0",
        "world_id": "stage33a_test_world",
        "default_language": "ja",
        "speech_profiles": {
            "calm_engineer": {
                "first_person": "私",
                "tone": "落ち着いた技術者口調",
                "endings": ["だよ", "だね", "かな"],
                "forbidden_phrases": ["了解いたしました"],
            }
        },
        "character_overrides": {
            "kestrel": {
                "display_name": "ケストレル",
                "aliases": ["Kestrel", "ケストレル"],
                "speech_profile": "calm_engineer",
                "traits": ["整備主任", "冷静"],
            }
        },
    }
    (mod_dir / "persona_rules.json").write_text(
        json.dumps(persona_rules, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    dialogue_bank = {
        "schema_version": "1.0",
        "pack_id": "stage33a.generic.rp",
        "default_mode": "auto",
        "topic_triggers": {
            "holding_up": {
                "phrases": ["おはよう", "調子はどう", "調子はどうですか"],
                "keywords": ["調子はどう", "おはよう"],
                "min_ngram_sim": 0.68,
            }
        },
        "entries": [
            {
                "id": "kestrel_hold_1",
                "topic_id": "holding_up",
                "character_ids": ["kestrel"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[calm] おはよう。今朝の整備状況は良好だよ。",
            },
            {
                "id": "kestrel_hold_2",
                "topic_id": "holding_up",
                "character_ids": ["kestrel"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[warm] 調子は上々だね。計器も安定しているよ。",
            },
        ],
    }
    (mod_dir / "dialogue_bank.json").write_text(
        json.dumps(dialogue_bank, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    components: dict[str, Any] = {
        "l1_engram": {"path": egm_rel, "override_mode": "blend", "base_weight": 1.0},
        "l2_search": {"path": db_rel},
        "persona_rules": {"path": "persona_rules.json"},
        "dialogue_bank": {"path": "dialogue_bank.json"},
    }

    import numpy as np
    from safetensors.numpy import save_file as np_save_file

    def _write_valid_safetensors(p: Path, layer_idx: int) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        np_save_file(
            {
                f"layer_{layer_idx}.A": np.zeros((4, 2), dtype=np.float16),
                f"layer_{layer_idx}.B": np.zeros((2, 4), dtype=np.float16),
            },
            str(p),
        )

    if include_tier_s_adapter:
        s_dir = mod_dir / "adapters" / "qwen3-1.7b-52k"
        _write_valid_safetensors(s_dir / "peft_lora.safetensors", 24)
        _write_valid_safetensors(s_dir / "sidecar_lora.safetensors", 24)
        components["sidecar_lora"] = {
            "path": "adapters/sidecar_lora.safetensors",
            "slot_role": "base_lang",
            "default_alpha": 0.75,
        }

    if include_tier_m_adapter:
        m_dir = mod_dir / "adapters" / "qwen3-4b"
        _write_valid_safetensors(m_dir / "peft_lora.safetensors", 32)
        _write_valid_safetensors(m_dir / "sidecar_lora.safetensors", 32)

    if direct_lora_path:
        dp = mod_dir / direct_lora_path
        _write_valid_safetensors(dp, 24)
        components["sidecar_lora"] = {
            "path": direct_lora_path,
            "slot_role": "base_lang",
            "default_alpha": 0.75,
        }

    manifest = {
        "manifest_version": "0.3",
        "mod_id": "stage33a_rp_world",
        "display_name": "Stage 33-A Test RP World",
        "mod_kind": "roleplay_world",
        "target_abi": {"engram_abi": "0.1", "core_family": target_core_family},
        "permissions": {"network": "LOCAL_STRICT"},
        "components": components,
    }
    (mod_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return mod_dir


def test_tier_m_profile_registry_and_legacy_invariants() -> None:
    assert "balanced" in OFFICIAL_CORE_PROFILES
    assert "ultra-slim" in OFFICIAL_CORE_PROFILES
    assert "tier-m-4b" in OFFICIAL_CORE_PROFILES
    assert "tier-m-8b" in OFFICIAL_CORE_PROFILES
    assert DEFAULT_INSTALL_PROFILES == ("balanced", "ultra-slim")
    assert set(TIER_M_PROFILES) == {"tier-m-4b", "tier-m-8b"}
    assert set(get_required_core_profiles().keys()) == {"balanced", "ultra-slim"}
    assert set(get_profiles_by_tier("M").keys()) == {"tier-m-4b", "tier-m-8b"}

    bal = get_core_profile_spec("balanced")
    assert bal.core_family == "qwen3-1.7b-52k"
    assert bal.tier == "S" and not bal.opt_in and bal.preferred_device == "NPU"

    slim = get_core_profile_spec("ultra-slim")
    assert slim.core_family == "ek-1.16b-52k"
    assert "v4" not in slim.model_dir_name
    assert slim.tier == "S" and not slim.opt_in

    m4 = get_core_profile_spec("tier-m-4b")
    assert m4.tier == "M" and m4.opt_in is True
    assert m4.core_family == "qwen3-4b"
    assert m4.num_layers == 36 and m4.hidden_size == 2560 and m4.params_b > 3.5
    assert m4.preferred_device == "GPU" and "NPU" not in m4.allowed_devices
    assert m4.min_vram_gb == 4.5 and m4.max_context_tokens == 16384
    assert m4.supports_vram_engram is True and m4.default_dialogue_bank_mode == "anchor_only"

    m8 = get_core_profile_spec("tier-m-8b")
    assert m8.tier == "M" and m8.opt_in is True
    assert m8.core_family == "qwen3-8b"
    assert m8.num_layers == 36 and m8.hidden_size == 4096 and m8.params_b > 7.5
    assert m8.min_vram_gb == 8.0 and m8.max_context_tokens == 16384

    assert get_core_profile_by_family("qwen3-4b") == m4
    assert get_core_profile_by_family("qwen3-4b-52k") == m4
    assert get_core_profile_by_family("qwen3-8b") == m8
    assert "qwen3-4b" in BACKBONE_PROFILES and "qwen3-8b" in BACKBONE_PROFILES
    assert len(set(p.model_dir_name for p in OFFICIAL_CORE_PROFILES.values())) == len(VALID_CORE_PROFILES)


def test_detect_core_family_and_profile_across_tiers(tmp_path: Path) -> None:
    cases = [
        ("qwen3-1.7b-52k-triage-v2-int4-ov", {"num_hidden_layers": 28, "hidden_size": 2048, "vocab_size": 52224}, "qwen3-1.7b-52k", "balanced"),
        ("ek-1.16b-52k-v3-triage-v2-int4-ov", {"num_hidden_layers": 24, "hidden_size": 2048, "vocab_size": 52224}, "ek-1.16b-52k", "ultra-slim"),
        ("qwen3-4b-int4-ov", {"num_hidden_layers": 36, "hidden_size": 2560, "vocab_size": 151936}, "qwen3-4b", "tier-m-4b"),
        ("qwen3-4b-52k-int4-ov", {"num_hidden_layers": 36, "hidden_size": 2560, "vocab_size": 52224}, "qwen3-4b-52k", "tier-m-4b"),
        ("qwen3-8b-int4-ov", {"num_hidden_layers": 36, "hidden_size": 4096, "vocab_size": 151936}, "qwen3-8b", "tier-m-8b"),
        ("qwen3-8b-52k-int4-ov", {"num_hidden_layers": 36, "hidden_size": 4096, "vocab_size": 52224}, "qwen3-8b-52k", "tier-m-8b"),
        ("gemma-3-4b-int4-ov", {"num_hidden_layers": 34, "hidden_size": 2560, "vocab_size": 262144}, "gemma-3-4b-it", "custom"),
    ]
    for dirname, cfg, exp_fam, exp_prof in cases:
        d = tmp_path / dirname
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        assert detect_core_family_from_model_dir(d) == exp_fam
        assert detect_core_profile_from_model_dir(d) == exp_prof


def test_device_resolver_tier_s_unchanged_and_tier_m_gpu_priority() -> None:
    avail = ["CPU", "GPU.0", "GPU.1", "NPU"]
    gpu_mem = {
        "GPU.0": GpuMemoryInfo("GPU.0", True, "Integrated iGPU", "INTEGRATED", 16 * 1024**3, 16.0, True),
        "GPU.1": GpuMemoryInfo("GPU.1", True, "Discrete dGPU 32GB", "DISCRETE", 32 * 1024**3, 32.0, True),
    }

    # Tier-S auto MUST still prefer NPU -> GPU -> CPU
    base_s = resolve_openvino_device("auto", available_devices=avail)
    assert base_s.resolved_device == "NPU"
    prof_s = resolve_device_for_profile(get_core_profile_spec("balanced"), "auto", available_devices=avail, gpu_mem_override=gpu_mem)
    assert prof_s.resolved_device == "NPU" and prof_s.tier == "S"

    # Tier-M auto MUST prefer DISCRETE GPU over INTEGRATED GPU and never select NPU
    best_gpu, best_info = pick_best_gpu_device(avail, gpu_mem)
    assert best_gpu == "GPU.1" and best_info is not None and best_info.device_type == "DISCRETE"

    prof_m8 = resolve_device_for_profile(get_core_profile_spec("tier-m-8b"), "auto", available_devices=avail, gpu_mem_override=gpu_mem)
    assert prof_m8.resolved_device == "GPU.1"
    assert prof_m8.fallback_active is False
    assert prof_m8.vram_sufficient is True
    assert prof_m8.recommended_context_bucket == 16384


def test_device_resolver_tier_m_vram_guard_and_npu_rejection() -> None:
    avail = ["CPU", "GPU", "NPU"]
    low_vram = {
        "GPU": GpuMemoryInfo("GPU", True, "Small 4GB GPU", "DISCRETE", 4 * 1024**3, 4.0, True),
    }
    tight_vram = {
        "GPU": GpuMemoryInfo("GPU", True, "Tight 5GB GPU", "DISCRETE", 5 * 1024**3, 5.0, True),
    }

    # 4.0 GB GPU < 8.0 GB min_vram_gb -> auto safely falls back to CPU
    res_low = resolve_device_for_profile(get_core_profile_spec("tier-m-8b"), "auto", available_devices=avail, gpu_mem_override=low_vram)
    assert res_low.resolved_device == "CPU"
    assert res_low.fallback_active is True
    assert res_low.vram_sufficient is False
    assert res_low.recommended_context_bucket == 4096

    # Tight VRAM (5.0 GB for 4.5 GB min) -> stays on GPU with safe 8192 context bucket
    res_tight = resolve_device_for_profile(get_core_profile_spec("tier-m-4b"), "auto", available_devices=avail, gpu_mem_override=tight_vram)
    assert res_tight.resolved_device == "GPU"
    assert res_tight.vram_sufficient is True
    assert res_tight.recommended_context_bucket == 8192

    # Explicit NPU on Tier-M: strict raises, non-strict falls back to GPU
    with pytest.raises(RuntimeError):
        resolve_device_for_profile(get_core_profile_spec("tier-m-4b"), "NPU", strict_device=True, available_devices=avail, gpu_mem_override=tight_vram)
    res_npu_fb = resolve_device_for_profile(get_core_profile_spec("tier-m-4b"), "NPU", strict_device=False, available_devices=avail, gpu_mem_override=tight_vram)
    assert res_npu_fb.resolved_device == "GPU" and res_npu_fb.fallback_active is True

    # Live OpenVINO GPU probe must never raise
    live_info = probe_gpu_memory_info("GPU")
    assert isinstance(live_info.to_dict(), dict)


def test_dialogue_bank_cross_tier_auto_promotion_and_concat_bugfix() -> None:
    # Concat-order bugfix: generic fallback "EK-1.5B-v1" MUST NOT mask concrete Tier-M model_id
    assert is_small_core_family("EK-1.5B-v1", "qwen3-8b-int4-ov") is False
    assert is_small_core_family("EK-1.5B-v1", "qwen3-4b-int4-ov") is False
    assert is_small_core_family("qwen3-4b", "") is False
    assert is_small_core_family("qwen3-8b", "") is False
    assert is_small_core_family("tier-m-4b", "") is False
    assert is_small_core_family("tier-m-8b", "") is False
    assert is_small_tier_model("tier-m") is False

    # Tier-S legacy expectations preserved 100%
    assert is_small_core_family("qwen3-1.7b-52k", "") is True
    assert is_small_core_family("ek-1.16b-52k", "") is True
    assert is_small_core_family("", "") is True

    assert resolve_effective_bank_mode("auto", active_core_family="qwen3-1.7b-52k") == "hybrid_bank_first"
    assert resolve_effective_bank_mode("auto", active_core_family="EK-1.5B-v1", active_model_id="qwen3-8b-int4-ov") == "anchor_only"
    assert resolve_effective_bank_mode("auto", active_core_family="qwen3-4b") == "anchor_only"


def test_roleplay_world_same_aimod_tier_s_vs_tier_m_parity(tmp_path: Path) -> None:
    mod_dir = _build_minimal_rp_aimod(tmp_path / "same_world.aimod")
    manifest = json.loads((mod_dir / "manifest.json").read_text(encoding="utf-8"))
    engine = RoleplayWorldEngine()

    class _MockRPAdapter:
        def __init__(self) -> None:
            self.calls: list[list[dict[str, str]]] = []
            self.lora_bridge = type("_LB", (), {"has_active_neural_lora": lambda self: False})()

        def generate_direct_chat(
            self,
            *,
            messages: list[dict[str, str]],
            max_new_tokens: int,
            temperature: float,
            cvec_phase_gate: bool,
            token_callback: Any = None,
        ) -> dict[str, Any]:
            self.calls.append(list(messages))
            return {
                "text": "[calm] おはよう。整備状況は問題ないし、今日も落ち着いて行こうか。",
                "ttft_ms": 5.0,
                "tpot_ms": 1.0,
                "tokens_generated": 20,
                "throughput_tok_s": 80.0,
            }

    mock_core = _MockRPAdapter()
    messages = [
        {"role": "system", "content": "You are Kestrel (ケストレル). Role: Chief Engineer. Scene: Hangar morning check."},
        {"role": "user", "content": "おはよう、調子はどう？"},
    ]

    # Run 1: Tier-S (1.5B) -> hybrid_bank_first (instant bank_direct, 0 LLM calls)
    res_s = engine.run_turn(
        core_adapter=mock_core,
        messages=messages,
        active_mod_id="stage33a_rp_world",
        mod_dir=mod_dir,
        manifest=manifest,
        dbs=(),
        active_core_family="qwen3-1.7b-52k",
        active_model_id="qwen3-1.7b-52k-triage-v2-int4-ov",
        dialogue_bank_mode="auto",
    )
    assert res_s.dialogue_source == "bank_direct"
    assert res_s.lora_bypassed is True
    assert res_s.matched_topic_id == "holding_up"
    assert len(mock_core.calls) == 0

    # Run 2: EXACT SAME .aimod on Tier-M (4B) -> anchor_only (injects style_anchors & calls LLM)
    res_m = engine.run_turn(
        core_adapter=mock_core,
        messages=messages,
        active_mod_id="stage33a_rp_world",
        mod_dir=mod_dir,
        manifest=manifest,
        dbs=(),
        active_core_family="qwen3-4b",
        active_model_id="qwen3-4b-int4-ov",
        dialogue_bank_mode="auto",
    )
    assert res_m.dialogue_source != "bank_direct"
    assert len(mock_core.calls) >= 1
    sys_sent = "\n".join(m.get("content", "") for m in mock_core.calls[0] if m.get("role") == "system")
    assert "今朝の整備状況は良好だよ" in sys_sent or "調子は上々だね" in sys_sent


def test_cross_tier_lora_mismatch_quarantine_in_loader_and_daemon(tmp_path: Path) -> None:
    # Case A: Tier-S-only .aimod (including direct path fallback with target_abi=qwen3-1.7b-52k)
    mod_s_only = _build_minimal_rp_aimod(
        tmp_path / "tier_s_only.aimod",
        target_core_family="qwen3-1.7b-52k",
        include_tier_s_adapter=True,
        include_tier_m_adapter=False,
        direct_lora_path="adapters/direct_tier_s_peft.safetensors",
    )
    manifest_s = json.loads((mod_s_only / "manifest.json").read_text(encoding="utf-8"))

    # AimodLoader on Tier-M MUST skip incompatible LoRA while mounting L1/L2 cleanly
    loader = AimodLoader()
    loader.register_mod(mod_s_only)
    mount_m = loader.activate_profile(
        ProfileConfig(profile_name="dev_lan", load_order=("stage33a_rp_world",), active_core_family="qwen3-4b")
    )
    assert mount_m.selected_lora_slots == {}
    assert len(mount_m.readonly_dbs) == 1
    loader.close()

    # Daemon RP LoRA resolver on Tier-M MUST return None (no cross-dim misbind!)
    stub_hal = _StubBackend(device="GPU", supports_vram=True)
    adapter = DirectHALCoreAdapter(backend=stub_hal)
    rt = ResidentKernelRuntime(
        core_adapter=adapter,
        hal_backend=stub_hal,
        model_id="qwen3-4b-int4-ov",
        core_profile="tier-m-4b",
        active_core_family="qwen3-4b",
        initial_mod_paths=(mod_s_only,),
    )
    try:
        spec_m = rt._resolve_roleplay_mod_lora_spec_locked("stage33a_rp_world", mod_s_only, manifest_s)
        assert spec_m is None
        st = rt.get_status()
        assert st["core_tier"] == "M"
        assert any(p["profile_name"] == "tier-m-4b" for p in st["available_core_profiles"])
    finally:
        rt.close()

    # Case B: Multi-tier .aimod bundling adapters/qwen3-4b/ MUST resolve on Tier-M
    mod_multi = _build_minimal_rp_aimod(
        tmp_path / "multi_tier.aimod",
        target_core_family="qwen3-1.7b-52k",
        include_tier_s_adapter=True,
        include_tier_m_adapter=True,
    )
    manifest_multi = json.loads((mod_multi / "manifest.json").read_text(encoding="utf-8"))
    rt2 = ResidentKernelRuntime(
        core_adapter=DirectHALCoreAdapter(backend=_StubBackend(device="GPU", supports_vram=True)),
        hal_backend=_StubBackend(device="GPU", supports_vram=True),
        model_id="qwen3-4b-int4-ov",
        core_profile="tier-m-4b",
        active_core_family="qwen3-4b",
        initial_mod_paths=(mod_multi,),
    )
    try:
        spec_multi = rt2._resolve_roleplay_mod_lora_spec_locked("stage33a_rp_world", mod_multi, manifest_multi)
        assert spec_multi is not None
        assert "qwen3-4b" in str(spec_multi[0][1])
    finally:
        rt2.close()


def test_l3_vram_engram_residency_100mb_hybrid_policy(tmp_path: Path) -> None:
    src_md = tmp_path / "pulse.md"
    src_md.write_text("# Pulse Relay\nPulse runs at 420 MHz.\n", encoding="utf-8")
    out_mod = tmp_path / "pulse.aimod"
    compile_aimod_fast(
        input_paths=[src_md],
        out_mod_dir=out_mod,
        mod_id="mod_small",
        display_name="Pulse Small",
    )
    egm_path = sorted((out_mod / "memory").glob("*.egm"))[0]
    cart = EgmCartridge("mod_small", egm_path)
    try:
        class _DummyBlender:
            def __init__(self, layers):
                self._layers = layers

        class _DummyMount:
            def __init__(self, layers):
                self.engram_blender = _DummyBlender(layers)

        # GPU backend with default 100 MB cap -> small .egm is vram_pinned
        gpu_be = _StubBackend(device="GPU", supports_vram=True)
        gpu_ad = DirectHALCoreAdapter(backend=gpu_be)
        res_gpu = gpu_ad.sync_engram_residency(_DummyMount([("mod_small", cart)]))
        assert res_gpu["mode"] == "vram_pinned"
        assert res_gpu["pinned_mods"] == ["mod_small"]
        assert res_gpu["pinned_total_bytes"] > 0

        # Tiny threshold (1 byte) simulates >100 MB oversize .egm -> falls back to dram_prefetch
        gpu_ad.vram_pin_max_bytes = 1
        res_over = gpu_ad.sync_engram_residency(_DummyMount([("mod_huge", cart)]))
        assert res_over["mode"] == "dram_prefetch"
        assert res_over["skipped_oversize_mods"] == ["mod_huge"]

        # NPU backend -> always dram_prefetch
        npu_be = _StubBackend(device="NPU", supports_vram=False)
        npu_ad = DirectHALCoreAdapter(backend=npu_be)
        res_npu = npu_ad.sync_engram_residency(_DummyMount([("mod_small", cart)]))
        assert res_npu["mode"] == "dram_prefetch"
        assert res_npu["pinned_mods"] == []
    finally:
        cart.close()


def test_setup_doctor_opt_in_tier_m_never_breaks_healthy(tmp_path: Path) -> None:
    models_root = tmp_path / "ov_models"
    cache_dir = tmp_path / "ov_cache"
    cache_dir.mkdir(parents=True)
    (cache_dir / "dummy.blob").write_bytes(b"BLOB")

    # Populate ONLY baseline Tier-S models (Tier-M intentionally absent)
    for prof_name in ("balanced", "ultra-slim"):
        spec = get_core_profile_spec(prof_name)
        mdir = models_root / spec.model_dir_name
        mdir.mkdir(parents=True)
        (mdir / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
        (mdir / "openvino_model.bin").write_bytes(b"WEIGHTS")
        (mdir / "triage_v2_manifest.json").write_text("{}", encoding="utf-8")

    stub_hal = _StubBackend(device="NPU", supports_vram=False)
    rt = ResidentKernelRuntime(
        core_adapter=DirectHALCoreAdapter(backend=stub_hal),
        hal_backend=stub_hal,
        model_id="qwen3-1.7b-52k-triage-v2-int4-ov",
        core_profile="balanced",
        active_core_family="qwen3-1.7b-52k",
    )
    try:
        diag = run_setup_doctor(
            runtime=rt,
            repo_root=tmp_path,
            ov_models_root=models_root,
            ov_cache_dir=cache_dir,
        )
    finally:
        rt.close()
    models_chk = diag["checks"]["dual_core_models"]
    assert models_chk["status"] == "ok"
    assert models_chk["profiles"]["balanced"]["status"] == "ok"
    assert models_chk["profiles"]["ultra-slim"]["status"] == "ok"
    assert models_chk["profiles"]["tier-m-4b"]["status"] == "not_installed"
    assert models_chk["profiles"]["tier-m-8b"]["status"] == "not_installed"


def test_bootstrap_models_opt_in_isolation_and_manifest_schema(tmp_path: Path) -> None:
    from poc.scripts import bootstrap_models as bm

    manifest = bm.load_manifest(REPO_ROOT / "runtime" / "models_manifest.json")
    assert manifest["base_model"] == "Qwen/Qwen3-1.7B"
    assert manifest["profiles"]["balanced"]["opt_in"] is False
    assert manifest["profiles"]["ultra-slim"]["opt_in"] is False
    assert manifest["profiles"]["tier-m-4b"]["opt_in"] is True
    assert manifest["profiles"]["tier-m-8b"]["opt_in"] is True

    # Per-profile hf_repo_id override works cleanly
    url = bm.resolve_download_url(
        "openvino_model.xml",
        "qwen3-4b-int4-ov",
        manifest=manifest,
        profile_spec={"hf_repo_id": "example-org/engram-tier-m-ov"},
    )
    assert "example-org/engram-tier-m-ov" in url

    # Explicit download of local_build_required Tier-M fails cleanly with guidance
    with pytest.raises(RuntimeError, match="local OpenVINO IR conversion"):
        bm.download_profile(
            "tier-m-4b",
            manifest_path=REPO_ROOT / "runtime" / "models_manifest.json",
            models_dir=tmp_path / "models",
            quiet=True,
        )

    # Check report marks Tier-M as opt_in & local_build_required without breaking schema
    rep = bm.check_local_bootstrap(
        repo_root=tmp_path,
        models_dir=tmp_path / "models",
        manifest_path=REPO_ROOT / "runtime" / "models_manifest.json",
        ensure_config=False,
        ensure_shelf_dir=False,
    )
    assert rep["profiles"]["tier-m-4b"]["opt_in"] is True
    assert rep["profiles"]["tier-m-4b"]["tier"] == "M"
    assert rep["profiles"]["tier-m-4b"]["status"] == "local_build_required"


def test_auto_game_watcher_skips_downgrade_on_tier_m() -> None:
    switches: list[str] = []
    cur_prof = {"v": "tier-m-4b"}

    watcher = AutoGameWatcher(
        get_core_profile=lambda: cur_prof["v"],
        switch_core_profile=lambda prof, persist: (switches.append(prof), cur_prof.__setitem__("v", prof)) or {},
        process_lister=lambda: ["cyberpunk2077.exe"],
        watch_patterns=["cyberpunk2077.exe"],
        enabled=True,
        enter_polls=1,
        exit_cooldown_polls=1,
    )
    st = watcher.poll_once()
    assert switches == []
    assert cur_prof["v"] == "tier-m-4b"
    assert st["last_action"] == "skipped_on_tier_m"

    # Baseline balanced profile still switches to ultra-slim as before
    cur_prof["v"] = "balanced"
    st2 = watcher.poll_once()
    assert switches == ["ultra-slim"]
    assert st2["auto_switched_active"] is True


def test_switch_core_profile_preflight_protects_running_core_when_tier_m_missing(tmp_path: Path) -> None:
    stub_hal = _StubBackend(device="NPU", supports_vram=False)
    rt = ResidentKernelRuntime(
        core_adapter=DirectHALCoreAdapter(backend=stub_hal),
        hal_backend=stub_hal,
        model_id="qwen3-1.7b-52k-triage-v2-int4-ov",
        core_profile="balanced",
        active_core_family="qwen3-1.7b-52k",
        core_factory=lambda **kw: (_ for _ in ()).throw(AssertionError("Factory should not run before preflight")),
    )
    try:
        with pytest.raises(FileNotFoundError, match="tier-m-4b"):
            rt.switch_core_profile("tier-m-4b", persist_config=False, ov_models_root=tmp_path)
        assert stub_hal.closed is False
        assert rt.get_status()["core_profile"] == "balanced"
    finally:
        rt.close()


def test_layer0_zero_diff_no_torch_and_ui_cockpit_budget() -> None:
    assert "torch" not in sys.modules
    diff = subprocess.run(
        ["git", "diff", "v0.2.0", "--", "poc/ek_core/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert diff.stdout == "", f"Layer-0 poc/ek_core/ must have 0 bytes diff from v0.2.0, got {len(diff.stdout)} chars"

    cockpit_p = REPO_ROOT / "poc" / "poc_a_router" / "ui_cockpit.html"
    cockpit_bytes = cockpit_p.read_bytes()
    assert len(cockpit_bytes) < 122_880, f"ui_cockpit.html size {len(cockpit_bytes)} exceeds 122,880 B budget"
    cockpit_txt = cockpit_bytes.decode("utf-8")
    assert "http://" not in cockpit_txt and "https://" not in cockpit_txt
    assert "core-tier-m-chips" in cockpit_txt


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
