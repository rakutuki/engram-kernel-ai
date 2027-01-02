#!/usr/bin/env python3
"""Stage 33-B Regression Tests: Tier-M OpenVINO INT4 IR Builder, Runtime Polish & Cross-Tier Parity."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
POC_ROOT = REPO_ROOT / "poc"
for _p in (str(REPO_ROOT), str(POC_ROOT), str(POC_ROOT / "poc_a_router"), str(POC_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ek_core.engine_hal import (  # noqa: E402
    BackendStatus,
    EngineCapabilities,
    EngramInput256,
    IEngineBackend,
    QuantConfig,
    StepOutput,
    TokenSpan,
)
from poc.scripts.build_tier_m_ov_ir import (  # noqa: E402
    OFFICIAL_PREBUILT_REPOS,
    REQUIRED_OV_FILES,
    build_local_nncf_tier_m_ir,
    build_manifest_snippet,
    check_venv_health,
    copy_file_inheriting_acl,
    fetch_prebuilt_tier_m_ir,
    resolve_safe_output_dir,
    validate_safe_filename,
    validate_tier_m_model_dir,
)
from poc_a_router.core_profiles import (  # noqa: E402
    detect_core_family_from_model_dir,
    detect_core_profile_from_model_dir,
)
from poc_a_router.game_launcher_gui import GameLauncherController  # noqa: E402
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter  # noqa: E402
from poc_a_router.run_stage33b_tier_m_gpu_parity_bench import (  # noqa: E402
    compute_aimod_directory_sha256,
    run_benchmark,
)


class _CapturingStubBackend(IEngineBackend):
    def __init__(self, *, device: str, max_context_bucket: int) -> None:
        self._device = device
        self._max_context_bucket = max_context_bucket
        self.last_prompt: str = ""

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            supports_device_resident_engram=self._device.upper().startswith("GPU"),
            supports_dynamic_batching=self._device.upper().startswith("GPU"),
            max_context_bucket=self._max_context_bucket,
            device_name=self._device,
            tier="Tier-M" if self._max_context_bucket >= 8192 else "Tier-S",
            supports_zero_recompile_adapters=True,
        )

    def load_core(self, model_path: str | Path, cfg: QuantConfig | None = None) -> BackendStatus:
        return BackendStatus(ok=True, code="OK")

    def bind_adapters(
        self,
        lora_slot_a: Any = None,
        lora_slot_b: Any = None,
        merged_persona_cvec: Any = None,
        **kwargs: Any,
    ) -> BackendStatus:
        return BackendStatus(ok=True, code="OK")

    def pin_engram_to_device(
        self, mod_id: str, egm_source: Any, num_bytes: int | None = None
    ) -> BackendStatus:
        return BackendStatus(ok=True, code="PINNED")

    def step(
        self, tokens: TokenSpan, engram: EngramInput256 | None = None
    ) -> tuple[BackendStatus, StepOutput]:
        self.last_prompt = str(tokens.prompt_text or "")
        return BackendStatus(ok=True, code="OK"), StepOutput(generated_text="OK", tokens_generated=1)

    def close(self) -> None:
        return None


def test_builder_target_resolution_and_path_traversal_guard(tmp_path: Path) -> None:
    models_dir = tmp_path / "ov_models"

    for unsafe in ("../escape.bin", "sub/model.xml", "a\\b.json", "..", "", "file with space.bin"):
        with pytest.raises(ValueError):
            validate_safe_filename(unsafe)

    with pytest.raises(ValueError):
        resolve_safe_output_dir("balanced", models_dir=models_dir)
    with pytest.raises(ValueError):
        resolve_safe_output_dir("ultra-slim", models_dir=models_dir)

    t4 = resolve_safe_output_dir("tier-m-4b", models_dir=models_dir)
    assert t4.output_dir == (models_dir / "qwen3-4b-int4-ov").resolve()
    assert t4.prebuilt_hf_repo == OFFICIAL_PREBUILT_REPOS["tier-m-4b"]

    t8 = resolve_safe_output_dir("tier-m-8b", models_dir=models_dir)
    assert t8.output_dir == (models_dir / "qwen3-8b-int4-ov").resolve()
    assert t8.prebuilt_hf_repo == OFFICIAL_PREBUILT_REPOS["tier-m-8b"]

    src = tmp_path / "src.bin"
    dst = tmp_path / "nested" / "dst.bin"
    src.write_bytes(b"stage33b-acl-safe-payload")
    copy_file_inheriting_acl(src, dst)
    assert dst.read_bytes() == b"stage33b-acl-safe-payload"
    assert not list(dst.parent.glob("*.copying.tmp"))


def test_builder_prebuilt_staging_validation_and_manifest_snippet(tmp_path: Path) -> None:
    models_dir = tmp_path / "ov_models"
    fake_cache = tmp_path / "hf_cache"
    fake_cache.mkdir(parents=True, exist_ok=True)

    t4 = resolve_safe_output_dir("tier-m-4b", models_dir=models_dir)
    cfg = {
        "model_type": "qwen3",
        "architectures": ["Qwen3ForCausalLM"],
        "num_hidden_layers": 36,
        "hidden_size": 2560,
        "vocab_size": 151936,
        "max_position_embeddings": 40960,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
    }
    for fname in REQUIRED_OV_FILES:
        p = fake_cache / fname
        p.write_text(json.dumps(cfg) if fname == "config.json" else f"payload:{fname}", encoding="utf-8")

    def _fake_dl(*, repo_id: str, filename: str, revision: str | None = None) -> str:
        return str(fake_cache / filename)

    meta1 = fetch_prebuilt_tier_m_ir(t4, downloader=_fake_dl, quiet=True)
    assert len(meta1["copied_files"]) == len(REQUIRED_OV_FILES)
    assert meta1["skipped_existing_files"] == []

    # Second run without force must reuse existing staged files without re-downloading.
    meta2 = fetch_prebuilt_tier_m_ir(t4, downloader=_fake_dl, quiet=True, force=False)
    assert meta2["copied_files"] == []
    assert len(meta2["skipped_existing_files"]) == len(REQUIRED_OV_FILES)

    ok, missing, cfg_sum, entries, total_b = validate_tier_m_model_dir(
        t4.output_dir, t4.spec, compute_hashes=True
    )
    assert ok and not missing
    assert cfg_sum["num_hidden_layers"] == 36
    assert cfg_sum["hidden_size"] == 2560
    assert detect_core_family_from_model_dir(t4.output_dir) == "qwen3-4b"
    assert detect_core_profile_from_model_dir(t4.output_dir) == "tier-m-4b"
    assert len(entries) == len(REQUIRED_OV_FILES)
    assert all(len(e["sha256"]) == 64 for e in entries)

    snippet = build_manifest_snippet(
        t4, hf_repo_id=t4.prebuilt_hf_repo, file_entries=entries, total_bytes=total_b
    )
    entry = snippet["tier-m-4b"]
    assert entry["tier"] == "M" and entry["opt_in"] is True
    assert entry["num_layers"] == 36 and entry["min_vram_gb"] == 4.5

    # Corrupted layer count must fail validation.
    (t4.output_dir / "config.json").write_text(
        json.dumps(dict(cfg, num_hidden_layers=28)), encoding="utf-8"
    )
    ok_bad, missing_bad, _, _, _ = validate_tier_m_model_dir(
        t4.output_dir, t4.spec, compute_hashes=False
    )
    assert not ok_bad
    assert any("num_hidden_layers" in m for m in missing_bad)


def test_builder_local_nncf_error_guards_and_venv_health(tmp_path: Path) -> None:
    t4 = resolve_safe_output_dir("tier-m-4b", models_dir=tmp_path / "ov_models")

    with pytest.raises(FileNotFoundError):
        build_local_nncf_tier_m_ir(t4, fp16_ir_dir=tmp_path / "missing_fp16", quiet=True)

    dummy_fp16 = tmp_path / "dummy_fp16"
    dummy_fp16.mkdir()
    (dummy_fp16 / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
    with pytest.raises(ValueError):
        build_local_nncf_tier_m_ir(t4, fp16_ir_dir=dummy_fp16, quant_mode="fp8_invalid", quiet=True)

    health = check_venv_health()
    assert isinstance(health.get("packages"), dict)
    assert health["openvino_ready"] is True


def test_runtime_polish_16k_synth_window_and_launcher_36l_pill(tmp_path: Path) -> None:
    long_query = "A" * 2400 + "UNIQUE_TAIL_MARKER"

    # Tier-S (2K context) preserves existing 1000-char truncation guard.
    be_2k = _CapturingStubBackend(device="NPU", max_context_bucket=2048)
    ad_2k = DirectHALCoreAdapter(backend=be_2k)
    ad_2k.synthesize_with_persona(long_query, ["Fact: X=1"], "default")
    assert "[TRUNCATED_FOR_2K_SYNTH]" in be_2k.last_prompt

    # Tier-M (16K context) preserves the full 2.4K query without premature 2K truncation.
    be_16k = _CapturingStubBackend(device="GPU", max_context_bucket=16384)
    ad_16k = DirectHALCoreAdapter(backend=be_16k)
    ad_16k.synthesize_with_persona(long_query, ["Fact: X=1"], "default")
    assert "[TRUNCATED_FOR_" not in be_16k.last_prompt
    assert "UNIQUE_TAIL_MARKER" in be_16k.last_prompt

    # Launcher status pill dynamically shows 36L on Tier-M while keeping 28L/24L on Tier-S.
    ctrl = GameLauncherController(
        prefs_file=tmp_path / "prefs.json",
        available_devices=("CPU", "GPU", "NPU"),
        register_atexit=False,
    )
    ctrl.state = "running"
    ctrl.runtime_device = "GPU"
    ctrl.runtime_core_profile = "tier-m-4b"
    pill_m, st_m = ctrl.status_pill_text()
    assert st_m == "running" and "36L" in pill_m

    ctrl.runtime_device = "NPU"
    ctrl.runtime_core_profile = "balanced"
    pill_s, _ = ctrl.status_pill_text()
    assert "28L" in pill_s

    ctrl.runtime_core_profile = "ultra-slim"
    pill_slim, _ = ctrl.status_pill_text()
    assert "24L" in pill_slim


def test_stage33b_cross_tier_parity_benchmark_stub_e2e(tmp_path: Path) -> None:
    report = run_benchmark(stub_mode=True, out_json=None)
    assert report["all_parity_checks_passed"] is True
    checks = report["parity_checks"]
    assert checks["same_knowledge_aimod_sha256"] is True
    assert checks["same_rp_aimod_sha256"] is True
    assert checks["tier_s_dialogue_bank_hybrid"] is True
    assert checks["tier_m_dialogue_bank_anchor_only"] is True
    assert checks["tier_s_lora_matched"] is True
    assert checks["tier_m_lora_safely_isolated"] is True
    assert checks["tier_m_vram_engram_pinned"] is True
    assert checks["tier_m_gpu_device_used"] is True
    assert checks["tier_m_expanded_context"] is True
    assert report["tier_s"]["knowledge_hit_rate"] == 1.0
    assert report["tier_m"]["knowledge_hit_rate"] == 1.0

    # Directory SHA-256 helper is deterministic.
    d = tmp_path / "sample.aimod"
    d.mkdir()
    (d / "manifest.json").write_text('{"mod_id":"x"}', encoding="utf-8")
    h1 = compute_aimod_directory_sha256(d)
    h2 = compute_aimod_directory_sha256(d)
    assert h1 == h2 and len(h1) == 64


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-q", __file__]))
