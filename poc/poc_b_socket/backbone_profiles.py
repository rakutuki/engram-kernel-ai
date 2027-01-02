"""Backbone-agnostic profile registry for PoC-B Socket Grafting & PoC-A Routing.

Because ek_core uses tokenizer-agnostic UTF-8 span hashing and a canonical
256d bottleneck (d_engram=256), the exact same .egm and .db cartridges can be
tested across Gemma, English/Code-first Llama/SmolLM, and Qwen3 backbones
without recompiling any knowledge Mod.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BackboneProfile:
    key: str
    hf_repo_id: str
    num_layers: int
    d_model: int
    hook1_layer: int               # ~1/6 depth: Lexical & Entity Grounding
    hook2_layer: int               # ~3/5 depth: Relational & Idiom Priming
    sidecar_lora_layers: tuple[int, ...]  # Top 4 layers: Language & Syntax Adapter
    persona_cvec_layers: tuple[int, ...]  # Upper-mid layers: Tone / Anti-Qwenese CV
    needs_early_ja_mod: bool       # Whether an early Japanese Language Mod is advised
    notes: str


BACKBONE_PROFILES: dict[str, BackboneProfile] = {
    "gemma-3-1b-it": BackboneProfile(
        key="gemma-3-1b-it",
        hf_repo_id="google/gemma-3-1b-it",
        num_layers=26,
        d_model=1152,
        hook1_layer=4,
        hook2_layer=15,
        sidecar_lora_layers=(22, 23, 24, 25),
        persona_cvec_layers=(19, 20, 21, 22, 23),
        needs_early_ja_mod=False,
        notes="Ultra-light (~0.7GB INT4), clean Japanese phrasing without Qwenese bleed, strong instruction fidelity.",
    ),
    "smollm2-1.7b-instruct": BackboneProfile(
        key="smollm2-1.7b-instruct",
        hf_repo_id="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        num_layers=24,
        d_model=2048,
        hook1_layer=4,
        hook2_layer=14,
        sidecar_lora_layers=(20, 21, 22, 23),
        persona_cvec_layers=(18, 19, 20, 21, 22),
        needs_early_ja_mod=True,
        notes="English & code-centric Apache-2.0 dense model; ideal showcase for attaching ja_natural.aimod language Mod.",
    ),
    "llama-3.2-1b-instruct": BackboneProfile(
        key="llama-3.2-1b-instruct",
        hf_repo_id="meta-llama/Llama-3.2-1B-Instruct",
        num_layers=16,
        d_model=2048,
        hook1_layer=3,
        hook2_layer=10,
        sidecar_lora_layers=(12, 13, 14, 15),
        persona_cvec_layers=(10, 11, 12, 13, 14),
        needs_early_ja_mod=True,
        notes="Strong English reasoning/code skeleton; benefits immediately from Japanese Sidecar LoRA Mod.",
    ),
    "qwen3-1.7b": BackboneProfile(
        key="qwen3-1.7b",
        hf_repo_id="Qwen/Qwen3-1.7B",
        num_layers=28,
        d_model=2048,
        hook1_layer=4,
        hook2_layer=16,
        sidecar_lora_layers=(24, 25, 26, 27),
        persona_cvec_layers=(21, 22, 23, 24, 25),
        needs_early_ja_mod=True,
        notes="High raw coding/tool score, but benefits from CFG JSON constraint + anti-Qwenese Japanese Control Vector Mod.",
    ),
    "gemma-3-4b-it": BackboneProfile(
        key="gemma-3-4b-it",
        hf_repo_id="google/gemma-3-4b-it",
        num_layers=34,
        d_model=2560,
        hook1_layer=5,
        hook2_layer=20,
        sidecar_lora_layers=(30, 31, 32, 33),
        persona_cvec_layers=(26, 27, 28, 29, 30),
        needs_early_ja_mod=False,
        notes="Tier-M GPU reference candidate: excellent native Japanese & structured schema stability.",
    ),
    "qwen3-4b": BackboneProfile(
        key="qwen3-4b",
        hf_repo_id="Qwen/Qwen3-4B",
        num_layers=36,
        d_model=2560,
        hook1_layer=6,
        hook2_layer=21,
        sidecar_lora_layers=(32, 33, 34, 35),
        persona_cvec_layers=(28, 29, 30, 31, 32, 33),
        needs_early_ja_mod=False,
        notes="Tier-M 4B GPU reference profile for high-bandwidth iGPU (16GB UMA) & 8GB+ dGPU; 16K context & anchor_only RP.",
    ),
    "qwen3-8b": BackboneProfile(
        key="qwen3-8b",
        hf_repo_id="Qwen/Qwen3-8B",
        num_layers=36,
        d_model=4096,
        hook1_layer=6,
        hook2_layer=21,
        sidecar_lora_layers=(32, 33, 34, 35),
        persona_cvec_layers=(28, 29, 30, 31, 32, 33),
        needs_early_ja_mod=False,
        notes="Tier-M 8B Pro GPU reference profile for 12-32GB dGPU; 16K context, VRAM-Pinned Engram & multi-step reasoning.",
    ),
}


def resolve_profile_from_config(num_layers: int, d_model: int, name: str = "custom") -> BackboneProfile:
    """Auto-derive canonical Hook-1 (~1/6) and Hook-2 (~3/5) layers for any HuggingFace CausalLM."""
    h1 = max(1, round(num_layers / 6))
    h2 = max(h1 + 2, round(num_layers * 0.58))
    top4 = tuple(range(max(0, num_layers - 4), num_layers))
    cvec = tuple(range(max(0, num_layers - 6), max(1, num_layers - 1)))
    return BackboneProfile(
        key=name,
        hf_repo_id=name,
        num_layers=num_layers,
        d_model=d_model,
        hook1_layer=h1,
        hook2_layer=h2,
        sidecar_lora_layers=top4,
        persona_cvec_layers=cvec,
        needs_early_ja_mod=True,
        notes="Auto-derived proportional hook layout.",
    )
