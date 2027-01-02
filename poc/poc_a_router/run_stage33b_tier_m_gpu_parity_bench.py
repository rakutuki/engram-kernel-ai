#!/usr/bin/env python3
"""Stage 33-B: Cross-Tier Zero-Conversion `.aimod` Parity Benchmark (Tier-S NPU vs Tier-M GPU).

Verifies "One Cartridge, Any Engine Tier" on live hardware (and via deterministic
`--self-check` stub mode):
  1. Identical SHA-256 Knowledge `.aimod` cartridge mounted without conversion on both
     Tier-S (`balanced` on NPU) and Tier-M (`tier-m-4b` on GPU).
  2. Identical SHA-256 `roleplay_world` `.aimod` cartridge bundling a Tier-S-only LoRA
     and DialogueBank:
     - Tier-S resolves `hybrid_bank_first` and matches the Tier-S LoRA.
     - Tier-M auto-promotes DialogueBank to `anchor_only` and safely isolates the
       Tier-S LoRA (`lora_spec is None`, 0 crashes).
  3. L3 Hybrid VRAM-Pinned Engram residency (`vram_pinned` on GPU for <= 100 MB `.egm`).
  4. Real TTFT, TPOT, throughput (tok/s), context window (16K), and `setup_doctor` status.

Usage:
    poc\\.venv\\Scripts\\python.exe poc\\poc_a_router\\run_stage33b_tier_m_gpu_parity_bench.py --self-check
    poc\\.venv\\Scripts\\python.exe poc\\poc_a_router\\run_stage33b_tier_m_gpu_parity_bench.py --tier-m-profile tier-m-4b
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import struct
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent

for _p in (str(REPO_ROOT), str(POC_ROOT), str(SCRIPT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ek_core.ek_compile_fast import compile_aimod_fast  # noqa: E402
from ek_core.engine_hal import (  # noqa: E402
    BackendStatus,
    EngineCapabilities,
    EngramInput256,
    IEngineBackend,
    QuantConfig,
    StepOutput,
    TokenSpan,
)
from poc_a_router.core_profiles import (  # noqa: E402
    detect_core_family_from_model_dir,
    get_core_profile_spec,
)
from poc_a_router.device_resolver import (  # noqa: E402
    probe_gpu_memory_info,
    resolve_device_for_profile,
)
from poc_a_router.dialogue_bank import (  # noqa: E402
    is_small_tier_model,
    resolve_effective_bank_mode,
)
from poc_a_router.ek_daemon import ResidentKernelRuntime  # noqa: E402
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter  # noqa: E402
from poc_a_router.setup_doctor import run_setup_doctor  # noqa: E402

DEFAULT_RESULTS_PATH = (
    POC_ROOT / ".cache" / "stage33b_results" / "stage33b_gpu_parity_bench.json"
)
DEFAULT_MODELS_DIR = POC_ROOT / ".cache" / "ov_models"

# Counterfactual facts impossible for base LLM weights to guess without .aimod.
BENCH_KNOWLEDGE_DOC = """# Project Astral Core Specification (Internal Technical Record)

- Codename: Project Astral Relay-9
- Resonance Clock Frequency: 742 MHz (strict hardware lock)
- Cryogenic Loop Medium: Helium-3 Closed Loop
- Lead Systems Architect: Dr. Haruka Kurosawa
- Failover Bus Latency Budget: 1.85 ms per hop
"""

BENCH_KNOWLEDGE_QUERIES: tuple[dict[str, Any], ...] = (
    {
        "id": "astral_clock",
        "query": "Project Astral Relay-9 の共振クロック周波数（Resonance Clock Frequency）と冷却媒体は何ですか？",
        "expected_tokens": ["742", ("Helium-3", "ヘリウム-3", "ヘリウム3")],
    },
    {
        "id": "astral_architect",
        "query": "Project Astral Relay-9 のリードシステムアーキテクトとフェイルオーバーバスの遅延予算は？",
        "expected_tokens": ["Kurosawa", "1.85"],
    },
)


def compute_aimod_directory_sha256(mod_dir: Path) -> str:
    """Compute a deterministic SHA-256 fingerprint over all immutable files in an `.aimod` directory."""
    base = Path(mod_dir).resolve()
    h = hashlib.sha256()
    files = sorted(
        p
        for p in base.rglob("*")
        if p.is_file()
        and not p.name.endswith((".db-shm", ".db-wal", ".db-journal"))
    )
    for fp in files:
        rel = fp.relative_to(base).as_posix().encode("utf-8")
        h.update(rel + b"\x00")
        with fp.open("rb") as f:
            while True:
                buf = f.read(65536)
                if not buf:
                    break
                h.update(buf)
        h.update(b"\x00")
    return h.hexdigest().lower()


def _write_minimal_safetensors(path: Path) -> None:
    """Write a structurally valid minimal safetensors file (zero external deps)."""
    tensor_bytes = b"\x00" * 16  # 4 float32 zeros
    header = json.dumps(
        {"lora_a": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}
    ).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        f.write(tensor_bytes)


def build_parity_test_aimods(work_dir: Path) -> tuple[Path, Path, str, str]:
    """Create one Knowledge `.aimod` and one `roleplay_world` `.aimod` with Tier-S LoRA."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Knowledge .aimod compiled via real fast compiler (.egm + .db + manifest.json)
    src_md = work_dir / "project_astral_spec.md"
    src_md.write_text(BENCH_KNOWLEDGE_DOC, encoding="utf-8")
    knowledge_mod = work_dir / "stage33b_knowledge_parity.aimod"
    compile_aimod_fast(
        input_paths=[src_md],
        out_mod_dir=knowledge_mod,
        mod_id="stage33b.knowledge.astral",
        display_name="Stage 33-B Project Astral Knowledge Pack",
    )

    # 2. Roleplay World .aimod (manifest v0.3) bundling Tier-S-only LoRA + DialogueBank
    rp_mod = work_dir / "stage33b_rp_parity.aimod"
    rp_src_md = work_dir / "stage33b_rp_world_lore.md"
    rp_src_md.write_text(
        "# Orbital Command Deck\nOrbital Command Deck relays status telemetry over channel 7.\n",
        encoding="utf-8",
    )
    compile_aimod_fast(
        input_paths=[rp_src_md],
        out_mod_dir=rp_mod,
        mod_id="stage33b.rp.tactical_partner",
        display_name="Stage 33-B Tactical Partner RP",
    )
    rp_egm_files = sorted((rp_mod / "memory").glob("*.egm"))
    rp_db_files = sorted((rp_mod / "memory").glob("*.db"))
    assert rp_egm_files and rp_db_files
    rp_egm_rel = f"memory/{rp_egm_files[0].name}"
    rp_db_rel = f"memory/{rp_db_files[0].name}"

    s_dir = rp_mod / "adapters" / "qwen3-1.7b-52k"
    _write_minimal_safetensors(s_dir / "peft_lora.safetensors")
    _write_minimal_safetensors(s_dir / "sidecar_lora.safetensors")

    persona_rules = {
        "schema_version": "1.0",
        "world_id": "stage33b_tactical_world",
        "default_language": "ja",
        "speech_profiles": {
            "tactical_partner": {
                "first_person": "私",
                "tone": "落ち着いて明快な戦術パートナー口調",
                "endings": ["だよ", "だね", "かな"],
                "forbidden_phrases": ["了解いたしました"],
            }
        },
        "character_overrides": {
            "aoi": {
                "display_name": "アオイ",
                "aliases": ["Aoi", "アオイ"],
                "speech_profile": "tactical_partner",
                "traits": ["通信担当", "冷静"],
            }
        },
    }
    (rp_mod / "persona_rules.json").write_text(
        json.dumps(persona_rules, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    bank_payload = {
        "schema_version": "1.0",
        "pack_id": "stage33b.rp.tactical_partner",
        "default_mode": "auto",
        "topic_triggers": {
            "briefing_greeting": {
                "phrases": ["おはよう", "調子はどう", "作戦室の状況は"],
                "keywords": ["おはよう", "状況", "調子"],
                "min_ngram_sim": 0.68,
            }
        },
        "entries": [
            {
                "id": "aoi_greet_1",
                "topic_id": "briefing_greeting",
                "character_ids": ["aoi"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[calm] 作戦室へようこそ、指揮官。通信リンクは安定しているよ。",
            },
            {
                "id": "aoi_status_2",
                "topic_id": "briefing_greeting",
                "character_ids": ["aoi"],
                "archetypes": [],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": "[warm] 全センサー正常だよ。次の指示を待っているね。",
            },
        ],
    }
    (rp_mod / "dialogue_bank.json").write_text(
        json.dumps(bank_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (rp_mod / "manifest.json").write_text(
        json.dumps(
            {
                "manifest_version": "0.3",
                "mod_id": "stage33b.rp.tactical_partner",
                "display_name": "Stage 33-B Tactical Partner RP",
                "mod_kind": "roleplay_world",
                "target_abi": {
                    "engram_abi": "0.1",
                    "core_family": "qwen3-1.7b-52k",
                },
                "permissions": {"network": "LOCAL_STRICT"},
                "components": {
                    "l1_engram": {
                        "path": rp_egm_rel,
                        "override_mode": "blend",
                        "base_weight": 1.0,
                    },
                    "l2_search": {"path": rp_db_rel},
                    "persona_rules": {"path": "persona_rules.json"},
                    "dialogue_bank": {"path": "dialogue_bank.json"},
                    "sidecar_lora": {
                        "path": "adapters/sidecar_lora.safetensors",
                        "slot_role": "base_lang",
                        "default_alpha": 0.75,
                    },
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    k_sha = compute_aimod_directory_sha256(knowledge_mod)
    rp_sha = compute_aimod_directory_sha256(rp_mod)
    return knowledge_mod, rp_mod, k_sha, rp_sha


class _StubParityBackend(IEngineBackend):
    """Deterministic IEngineBackend stub used by `--self-check`."""

    def __init__(self, *, device: str, max_context_bucket: int, tier: str) -> None:
        self._device = device
        self._max_context_bucket = max_context_bucket
        self._tier = tier
        self._supports_vram = device.upper().startswith("GPU")
        self._pinned: dict[str, int] = {}
        self.closed = False

    @property
    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            supports_device_resident_engram=self._supports_vram,
            supports_dynamic_batching=self._supports_vram,
            max_context_bucket=self._max_context_bucket,
            device_name=self._device,
            tier=f"Tier-{self._tier} ({self._device})",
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
        if self._supports_vram:
            self._pinned[mod_id] = int(num_bytes or 0)
            return BackendStatus(ok=True, code="PINNED", message=f"pinned {num_bytes}B")
        return BackendStatus(ok=True, code="UNSUPPORTED_USE_CPU_PREFETCH", message="NPU DRAM mmap")

    def step(
        self, tokens: TokenSpan, engram: EngramInput256 | None = None
    ) -> tuple[BackendStatus, StepOutput]:
        prompt = str(tokens.prompt_text or "")
        is_clock_q = "共振クロック" in prompt or "冷却媒体" in prompt
        is_arch_q = "アーキテクト" in prompt or "遅延予算" in prompt
        # Handle JSON triage requests cleanly when use_triage_head=False
        if "Return STRICT JSON" in prompt or '"action"' in prompt:
            if is_arch_q:
                payload = {
                    "action": "ANSWER",
                    "confidence": 0.95,
                    "direct_text": "リードシステムアーキテクトは Dr. Haruka Kurosawa、フェイルオーバー遅延予算は 1.85 ms です。",
                }
            elif is_clock_q:
                payload = {
                    "action": "ANSWER",
                    "confidence": 0.95,
                    "direct_text": "Project Astral Relay-9 の共振クロック周波数は 742 MHz、冷却媒体は Helium-3 Closed Loop です。",
                }
            else:
                payload = {
                    "action": "ANSWER",
                    "confidence": 0.9,
                    "direct_text": f"[{self._tier}/{self._device}] 作戦室は正常です。",
                }
            txt = json.dumps(payload, ensure_ascii=False)
        elif is_arch_q:
            txt = "リードシステムアーキテクトは Dr. Haruka Kurosawa、フェイルオーバー遅延予算は 1.85 ms です。"
        elif is_clock_q:
            txt = "Project Astral Relay-9 の共振クロック周波数は 742 MHz、冷却媒体は Helium-3 Closed Loop です。"
        else:
            txt = f"[{self._tier}/{self._device}] ローカル処理により低遅延とプライバシー保護を両立できます。"
        return (
            BackendStatus(ok=True, code="OK"),
            StepOutput(
                generated_text=txt,
                ttft_ms=12.5,
                tpot_ms=18.0,
                tokens_generated=24,
                throughput_tok_s=55.5,
                used_device_resident_engram=bool(self._pinned),
            ),
        )

    def close(self) -> None:
        self.closed = True
        self._pinned.clear()


@dataclass
class TierBenchmarkResult:
    profile_name: str
    core_tier: str
    core_family: str
    resolved_device: str
    max_context_bucket: int
    model_dir: str
    model_load_sec: float
    knowledge_aimod_sha256: str
    rp_aimod_sha256: str
    engram_residency: dict[str, Any]
    dialogue_bank_mode: str
    dialogue_bank_is_small_tier: bool
    rp_lora_resolved: bool
    rp_lora_path: str | None
    knowledge_results: list[dict[str, Any]]
    knowledge_hit_rate: float
    raw_throughput: dict[str, Any]
    status_snapshot: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_answer_text(resp: dict[str, Any]) -> str:
    choices = resp.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message") or {}
        if isinstance(msg, dict) and msg.get("content") is not None:
            return str(msg.get("content"))
    return str(resp.get("text") or resp.get("answer") or "")


def _measure_tier(
    *,
    profile_name: str,
    knowledge_mod: Path,
    rp_mod: Path,
    k_sha: str,
    rp_sha: str,
    models_dir: Path,
    requested_device: str = "auto",
    stub_mode: bool = False,
) -> TierBenchmarkResult:
    """Mount identical `.aimod` packs on a single tier, measure parity & throughput, then cleanly close."""
    spec = get_core_profile_spec(profile_name)
    if spec is None:
        raise ValueError(f"Unknown core profile: {profile_name!r}")

    rp_manifest = json.loads((rp_mod / "manifest.json").read_text(encoding="utf-8"))
    assert compute_aimod_directory_sha256(knowledge_mod) == k_sha
    assert compute_aimod_directory_sha256(rp_mod) == rp_sha

    t_load0 = time.perf_counter()
    if stub_mode:
        dev = "NPU" if spec.tier == "S" else "GPU.0"
        max_ctx = spec.max_context_tokens
        hal_backend: IEngineBackend = _StubParityBackend(
            device=dev, max_context_bucket=max_ctx, tier=spec.tier
        )
        core_adapter = DirectHALCoreAdapter(
            backend=hal_backend, use_triage_head=(spec.tier == "S")
        )
        model_dir = models_dir / spec.model_dir_name
        core_family = spec.core_family
        load_sec = 0.001
    else:
        from poc.ek_cli import _create_core_and_backend  # noqa: E402

        model_dir = (models_dir / spec.model_dir_name).resolve()
        if not (model_dir / "openvino_model.xml").is_file():
            raise FileNotFoundError(
                f"Model IR missing for profile {profile_name!r}: {model_dir / 'openvino_model.xml'}"
            )
        core_family = detect_core_family_from_model_dir(model_dir)
        dev_res = resolve_device_for_profile(spec, requested_device)
        dev = dev_res.resolved_device
        max_ctx = dev_res.recommended_context_bucket
        core_adapter, hal_backend = _create_core_and_backend(
            core_url="http://127.0.0.1:18080/v1",
            core_model=model_dir.name,
            api_key="",
            ov_model=str(model_dir),
            core_profile=profile_name,
            ov_device=requested_device,
            strict_device=False,
            ov_cache_dir=str(POC_ROOT / ".cache" / "ov_cache"),
            ov_max_prompt_len=2048,
            use_triage_head="auto",
            enable_lora_slots="auto",
            speculative_mode="off",
        )
        assert hal_backend is not None
        load_sec = time.perf_counter() - t_load0

    rt = ResidentKernelRuntime(
        core_adapter=core_adapter,
        hal_backend=hal_backend,
        model_id=model_dir.name,
        core_profile=profile_name,
        active_core_family=core_family,
        initial_mod_paths=(knowledge_mod,),
    )

    doctor_snap: dict[str, Any] = {}
    rp_turn_result: dict[str, Any] = {}
    try:
        st = rt.get_status()
        engram_res = dict(st.get("engram_residency") or {})

        # Phase A: Knowledge cartridge grounded Q&A verification via OpenAI endpoint
        knowledge_results: list[dict[str, Any]] = []
        hits = 0
        for q_item in BENCH_KNOWLEDGE_QUERIES:
            t_q0 = time.perf_counter()
            resp = rt.handle_chat_completion(
                {
                    "model": model_dir.name,
                    "messages": [{"role": "user", "content": q_item["query"]}],
                    "max_tokens": 96,
                    "temperature": 0.0,
                }
            )
            q_ms = (time.perf_counter() - t_q0) * 1000.0
            ans = _extract_answer_text(resp)
            ans_low = ans.lower()
            matched: list[str] = []
            for spec_tok in q_item["expected_tokens"]:
                variants = spec_tok if isinstance(spec_tok, (tuple, list)) else (spec_tok,)
                hit_var = next((v for v in variants if str(v).lower() in ans_low), None)
                if hit_var is not None:
                    matched.append(str(hit_var))
            passed = len(matched) == len(q_item["expected_tokens"])
            if passed:
                hits += 1
            meta = resp.get("ek_meta") or {}
            knowledge_results.append(
                {
                    "id": q_item["id"],
                    "latency_ms": round(q_ms, 2),
                    "expected_tokens": [
                        list(t) if isinstance(t, tuple) else t for t in q_item["expected_tokens"]
                    ],
                    "matched_tokens": matched,
                    "passed": passed,
                    "route": meta.get("route") or meta.get("action"),
                    "answer_preview": ans[:240],
                }
            )
        hit_rate = hits / max(1, len(BENCH_KNOWLEDGE_QUERIES))

        # Phase B: Mount identical roleplay_world .aimod & verify DialogueBank + LoRA isolation
        db_mode = resolve_effective_bank_mode(
            "auto",
            active_core_family=core_family,
            active_model_id=model_dir.name,
        )
        db_small = is_small_tier_model(core_family or model_dir.name)

        lora_spec = rt._resolve_roleplay_mod_lora_spec_locked(
            "stage33b.rp.tactical_partner", rp_mod, rp_manifest
        )
        lora_resolved = lora_spec is not None
        lora_path = str(lora_spec[0][1]) if lora_spec else None

        rt.mount_mod(rp_mod)
        t_rp0 = time.perf_counter()
        rp_resp = rt.handle_chat_completion(
            {
                "model": model_dir.name,
                "messages": [{"role": "user", "content": "アオイ、おはよう。作戦室の調子はどう？"}],
                "max_tokens": 64,
                "temperature": 0.0,
            }
        )
        rp_ms = (time.perf_counter() - t_rp0) * 1000.0
        rp_turn_result = {
            "latency_ms": round(rp_ms, 2),
            "answer_preview": _extract_answer_text(rp_resp)[:200],
            "dialogue_bank_mode": str(db_mode),
        }
        # Refresh residency after mounting both cartridges
        st_after = rt.get_status()
        engram_res = dict(st_after.get("engram_residency") or engram_res)

        # Raw generation throughput probe (64-token short response)
        raw_prompt = (
            "<|im_start|>user\n"
            "Write 3 concise Japanese bullet points about why local NPU/GPU AI cartridges "
            "improve privacy and latency.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n"
        )
        t_raw0 = time.perf_counter()
        raw_status, raw_out = hal_backend.step(
            TokenSpan(prompt_text=raw_prompt, max_new_tokens=64, temperature=0.0)
        )
        raw_sec = max(1e-6, time.perf_counter() - t_raw0)
        raw_text = str(raw_out.generated_text or "").strip()
        tok_count = int(raw_out.tokens_generated or 0)
        if tok_count <= 0 and raw_text:
            tok_count = max(1, len(raw_text) // 2)
        tok_per_sec = (
            float(raw_out.throughput_tok_s)
            if float(raw_out.throughput_tok_s or 0.0) > 0.0
            else (tok_count / raw_sec if tok_count > 0 else 0.0)
        )

        # Capture setup_doctor on Tier-M live run while runtime is active
        if not stub_mode and spec.tier == "M":
            try:
                doc = run_setup_doctor(rt, ov_models_root=models_dir)
                doctor_snap = {
                    "overall_status": doc.get("overall_status") or doc.get("status"),
                    "checks": [
                        {
                            "id": c.get("id") or c.get("name"),
                            "status": c.get("status"),
                            "detail": str(c.get("detail") or c.get("summary") or "")[:160],
                        }
                        for c in (doc.get("checks") or [])
                        if isinstance(c, dict)
                    ],
                }
            except Exception as exc:
                doctor_snap = {"error": f"{type(exc).__name__}: {exc}"}

        result = TierBenchmarkResult(
            profile_name=profile_name,
            core_tier=str(st.get("core_tier") or spec.tier),
            core_family=core_family,
            resolved_device=dev,
            max_context_bucket=int(hal_backend.capabilities.max_context_bucket),
            model_dir=str(model_dir),
            model_load_sec=round(load_sec, 3),
            knowledge_aimod_sha256=k_sha,
            rp_aimod_sha256=rp_sha,
            engram_residency=engram_res,
            dialogue_bank_mode=str(db_mode),
            dialogue_bank_is_small_tier=bool(db_small),
            rp_lora_resolved=lora_resolved,
            rp_lora_path=lora_path,
            knowledge_results=knowledge_results,
            knowledge_hit_rate=round(hit_rate, 3),
            raw_throughput={
                "ok": bool(raw_status.ok),
                "elapsed_sec": round(raw_sec, 3),
                "ttft_ms": round(float(raw_out.ttft_ms or 0.0), 2),
                "tpot_ms": round(float(raw_out.tpot_ms or 0.0), 2),
                "tokens_generated": tok_count,
                "tok_per_sec": round(tok_per_sec, 2),
                "used_device_resident_engram": bool(raw_out.used_device_resident_engram),
                "output_preview": raw_text[:200],
            },
            status_snapshot={
                "core_tier": st.get("core_tier"),
                "core_profile": st.get("core_profile"),
                "mounted_mods": st_after.get("mounted_mods"),
                "gpu_memory": st.get("gpu_memory"),
                "rp_turn": rp_turn_result,
                "setup_doctor": doctor_snap or None,
            },
        )
    finally:
        rt.close()
        try:
            hal_backend.close()
        except Exception:
            pass
        gc.collect()

    # Verify cartridge immutable files were never modified after close (zero-conversion parity)
    assert compute_aimod_directory_sha256(knowledge_mod) == k_sha
    assert compute_aimod_directory_sha256(rp_mod) == rp_sha
    return result


def run_benchmark(
    *,
    tier_s_profile: str = "balanced",
    tier_m_profile: str = "tier-m-4b",
    models_dir: Path = DEFAULT_MODELS_DIR,
    tier_s_device: str = "auto",
    tier_m_device: str = "auto",
    out_json: Path | None = DEFAULT_RESULTS_PATH,
    stub_mode: bool = False,
) -> dict[str, Any]:
    """Run full cross-tier parity comparison and return structured report."""
    with tempfile.TemporaryDirectory(prefix="stage33b_parity_") as td:
        work = Path(td)
        k_mod, rp_mod, k_sha, rp_sha = build_parity_test_aimods(work)

        res_s = _measure_tier(
            profile_name=tier_s_profile,
            knowledge_mod=k_mod,
            rp_mod=rp_mod,
            k_sha=k_sha,
            rp_sha=rp_sha,
            models_dir=models_dir,
            requested_device=tier_s_device,
            stub_mode=stub_mode,
        )
        res_m = _measure_tier(
            profile_name=tier_m_profile,
            knowledge_mod=k_mod,
            rp_mod=rp_mod,
            k_sha=k_sha,
            rp_sha=rp_sha,
            models_dir=models_dir,
            requested_device=tier_m_device,
            stub_mode=stub_mode,
        )

    checks = {
        "same_knowledge_aimod_sha256": res_s.knowledge_aimod_sha256 == res_m.knowledge_aimod_sha256 == k_sha,
        "same_rp_aimod_sha256": res_s.rp_aimod_sha256 == res_m.rp_aimod_sha256 == rp_sha,
        "tier_s_dialogue_bank_hybrid": res_s.dialogue_bank_mode == "hybrid_bank_first",
        "tier_m_dialogue_bank_anchor_only": res_m.dialogue_bank_mode == "anchor_only",
        "tier_s_lora_matched": res_s.rp_lora_resolved is True,
        "tier_m_lora_safely_isolated": res_m.rp_lora_resolved is False,
        "tier_m_vram_engram_pinned": res_m.engram_residency.get("mode") == "vram_pinned",
        "tier_m_gpu_device_used": res_m.resolved_device.upper().startswith("GPU"),
        "tier_m_expanded_context": res_m.max_context_bucket >= 8192,
    }
    all_passed = all(checks.values())

    report = {
        "stage": "33-B",
        "mode": "self_check_stub" if stub_mode else "live_hardware",
        "all_parity_checks_passed": all_passed,
        "parity_checks": checks,
        "gpu_probe": probe_gpu_memory_info("GPU").to_dict() if not stub_mode else None,
        "tier_s": res_s.to_dict(),
        "tier_m": res_m.to_dict(),
    }

    if out_json is not None and not stub_mode:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return report


def run_self_check() -> int:
    report = run_benchmark(stub_mode=True, out_json=None)
    assert report["all_parity_checks_passed"], f"Parity checks failed: {report['parity_checks']}"
    assert report["tier_s"]["knowledge_hit_rate"] == 1.0
    assert report["tier_m"]["knowledge_hit_rate"] == 1.0
    print(
        json.dumps(
            {
                "self_check": "PASS",
                "parity_checks": report["parity_checks"],
                "knowledge_sha256": report["tier_m"]["knowledge_aimod_sha256"][:16],
                "rp_sha256": report["tier_m"]["rp_aimod_sha256"][:16],
            },
            ensure_ascii=False,
        )
    )
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 33-B Cross-Tier Zero-Conversion .aimod Parity Benchmark (Tier-S NPU vs Tier-M GPU)."
    )
    p.add_argument("--tier-s-profile", default="balanced")
    p.add_argument("--tier-m-profile", default="tier-m-4b")
    p.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    p.add_argument("--tier-s-device", default="auto")
    p.add_argument("--tier-m-device", default="auto")
    p.add_argument("--out-json", type=Path, default=DEFAULT_RESULTS_PATH)
    p.add_argument("--self-check", action="store_true")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_check:
        return run_self_check()
    report = run_benchmark(
        tier_s_profile=args.tier_s_profile,
        tier_m_profile=args.tier_m_profile,
        models_dir=args.models_dir,
        tier_s_device=args.tier_s_device,
        tier_m_device=args.tier_m_device,
        out_json=args.out_json,
        stub_mode=False,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_parity_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
