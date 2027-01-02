"""Stage-15 / Stage-33 Official Core Profile Registry (Tier-S NPU + Opt-In Tier-M GPU).

Maps official Tier-S 48 TOPS Intel(R) AI Boost NPU profiles (`balanced`, `ultra-slim`) and
opt-in Tier-M 4B-8B GPU profiles (`tier-m-4b`, `tier-m-8b`) to their verified OpenVINO IR
directories and `core_family` slugs so `AimodLoader._resolve_adapter_path()` automatically
resolves `adapters/<core_family>/` from multi-tier `.aimod` cartridges with 0 B diff in `poc/ek_core/`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
DEFAULT_OV_MODELS_DIR = POC_ROOT / ".cache" / "ov_models"


@dataclass(frozen=True)
class CoreProfileSpec:
    """Immutable metadata for an official engram-kernel-ai core profile (Tier-S / Tier-M)."""

    profile_name: str
    core_family: str
    model_dir_name: str
    num_layers: int
    hidden_size: int
    ffn_size: int
    vocab_size: int
    params_b: float
    top4_lora_layers: tuple[int, ...]
    cvec_layers: tuple[int, ...]
    sensor_layer: str
    recommended_role: str
    # Stage-33 forward-compatible scaling tier metadata (defaults preserve Tier-S)
    tier: str = "S"
    opt_in: bool = False
    preferred_device: str = "NPU"
    allowed_devices: tuple[str, ...] = ("NPU", "GPU", "CPU")
    min_vram_gb: float = 0.0
    max_context_tokens: int = 4096
    supports_vram_engram: bool = False
    default_dialogue_bank_mode: str = "hybrid_bank_first"
    hf_source_model: str = "Qwen/Qwen3-1.7B"
    # Stage 33-C GQA attention geometry (required for exact multi-tier LoRA forging)
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128

    @property
    def model_dir(self) -> Path:
        return (DEFAULT_OV_MODELS_DIR / self.model_dir_name).resolve()

    @property
    def is_tier_m_or_above(self) -> bool:
        return self.tier.upper() in ("M", "L") or self.params_b > 2.5

    def lora_projection_dims(self) -> dict[str, tuple[int, int]]:
        """Return exact `(in_features, out_features)` for Top-4 Sidecar LoRA target projections.

        Handles asymmetric GQA architectures such as Qwen3-4B (`hidden_size=2560`,
        `num_attention_heads=32`, `num_key_value_heads=8`, `head_dim=128` ->
        `q_proj=(2560, 4096)`, `v_proj=(2560, 1024)`, `o_proj=(4096, 2560)`).
        """
        q_out = int(self.num_attention_heads) * int(self.head_dim)
        v_out = int(self.num_key_value_heads) * int(self.head_dim)
        return {
            "self_attn.q_proj": (int(self.hidden_size), q_out),
            "self_attn.v_proj": (int(self.hidden_size), v_out),
            "self_attn.o_proj": (q_out, int(self.hidden_size)),
            "mlp.down_proj": (int(self.ffn_size), int(self.hidden_size)),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "core_family": self.core_family,
            "model_dir_name": self.model_dir_name,
            "model_dir": str(self.model_dir),
            "model_exists": (self.model_dir / "openvino_model.xml").is_file(),
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "ffn_size": self.ffn_size,
            "vocab_size": self.vocab_size,
            "params_b": self.params_b,
            "top4_lora_layers": list(self.top4_lora_layers),
            "cvec_layers": list(self.cvec_layers),
            "sensor_layer": self.sensor_layer,
            "recommended_role": self.recommended_role,
            "tier": self.tier,
            "opt_in": bool(self.opt_in),
            "preferred_device": self.preferred_device,
            "allowed_devices": list(self.allowed_devices),
            "min_vram_gb": self.min_vram_gb,
            "max_context_tokens": self.max_context_tokens,
            "supports_vram_engram": bool(self.supports_vram_engram),
            "default_dialogue_bank_mode": self.default_dialogue_bank_mode,
            "hf_source_model": self.hf_source_model,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
        }


# Official core profiles:
#   Tier-S (default install, opt_in=False):
#     - balanced   : Default :18080 Universal Standard Core (28L / 1.516B / 52K)
#     - ultra-slim : 3D-Game Coexistence High-Speed Core (24L / 1.164B / 52K — clean verified v3!)
#   Tier-M (GPU scaling opt-in, opt_in=True):
#     - tier-m-4b  : High-Bandwidth iGPU / 8GB dGPU Core (36L / 4.02B / 16K ctx)
#     - tier-m-8b  : Desktop 12-32GB dGPU Pro Core (36L / 8.19B / 16K ctx)
OFFICIAL_CORE_PROFILES: dict[str, CoreProfileSpec] = {
    "balanced": CoreProfileSpec(
        profile_name="balanced",
        core_family="qwen3-1.7b-52k",
        model_dir_name="qwen3-1.7b-52k-triage-v2-int4-ov",
        num_layers=28,
        hidden_size=2048,
        ffn_size=6144,
        vocab_size=52224,
        params_b=1.516,
        top4_lora_layers=(24, 25, 26, 27),
        cvec_layers=(20, 21, 22, 23, 24, 25, 26),
        sensor_layer="layer_18",
        recommended_role="Default :18080 Universal Standard Core (100% mental arithmetic, 12/12 friction, 1.51s NPU load)",
        tier="S",
        opt_in=False,
        preferred_device="NPU",
        allowed_devices=("NPU", "GPU", "CPU"),
        min_vram_gb=0.0,
        max_context_tokens=4096,
        supports_vram_engram=False,
        default_dialogue_bank_mode="hybrid_bank_first",
        hf_source_model="Qwen/Qwen3-1.7B",
    ),
    "ultra-slim": CoreProfileSpec(
        profile_name="ultra-slim",
        core_family="ek-1.16b-52k",
        model_dir_name="ek-1.16b-52k-v3-triage-v2-int4-ov",
        num_layers=24,
        hidden_size=2048,
        ffn_size=5120,
        vocab_size=52224,
        params_b=1.164,
        top4_lora_layers=(20, 21, 22, 23),
        cvec_layers=(16, 17, 18, 19, 20, 21, 22),
        sensor_layer="layer_16",
        recommended_role="3D-Game Coexistence High-Speed Core (~39.4 tok/s, ~300 ms decide(), ~1.70 GB Warm WS)",
        tier="S",
        opt_in=False,
        preferred_device="NPU",
        allowed_devices=("NPU", "GPU", "CPU"),
        min_vram_gb=0.0,
        max_context_tokens=4096,
        supports_vram_engram=False,
        default_dialogue_bank_mode="hybrid_bank_first",
        hf_source_model="Qwen/Qwen3-1.7B",
    ),
    "tier-m-4b": CoreProfileSpec(
        profile_name="tier-m-4b",
        core_family="qwen3-4b",
        model_dir_name="qwen3-4b-int4-ov",
        num_layers=36,
        hidden_size=2560,
        ffn_size=9728,
        vocab_size=151936,
        params_b=4.02,
        top4_lora_layers=(32, 33, 34, 35),
        cvec_layers=(28, 29, 30, 31, 32, 33, 34),
        sensor_layer="layer_22",
        recommended_role="Tier-M 4B GPU Core for High-Bandwidth iGPU / 8GB+ dGPU (16K ctx, DialogueBank anchor_only)",
        tier="M",
        opt_in=True,
        preferred_device="GPU",
        allowed_devices=("GPU", "CPU"),
        min_vram_gb=4.5,
        max_context_tokens=16384,
        supports_vram_engram=True,
        default_dialogue_bank_mode="anchor_only",
        hf_source_model="Qwen/Qwen3-4B",
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
    ),
    "tier-m-8b": CoreProfileSpec(
        profile_name="tier-m-8b",
        core_family="qwen3-8b",
        model_dir_name="qwen3-8b-int4-ov",
        num_layers=36,
        hidden_size=4096,
        ffn_size=12288,
        vocab_size=151936,
        params_b=8.19,
        top4_lora_layers=(32, 33, 34, 35),
        cvec_layers=(28, 29, 30, 31, 32, 33, 34),
        sensor_layer="layer_22",
        recommended_role="Tier-M 8B Pro GPU Core for 12-32GB dGPU (16K ctx, VRAM-Pinned Engram, DialogueBank anchor_only)",
        tier="M",
        opt_in=True,
        preferred_device="GPU",
        allowed_devices=("GPU", "CPU"),
        min_vram_gb=8.0,
        max_context_tokens=16384,
        supports_vram_engram=True,
        default_dialogue_bank_mode="anchor_only",
        hf_source_model="Qwen/Qwen3-8B",
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
    ),
}

DEFAULT_CORE_PROFILE = "balanced"
VALID_CORE_PROFILES: tuple[str, ...] = tuple(OFFICIAL_CORE_PROFILES.keys())
DEFAULT_INSTALL_PROFILES: tuple[str, ...] = tuple(
    k for k, v in OFFICIAL_CORE_PROFILES.items() if not v.opt_in
)
TIER_M_PROFILES: tuple[str, ...] = tuple(
    k for k, v in OFFICIAL_CORE_PROFILES.items() if v.tier.upper() == "M"
)


def get_core_profile_spec(profile_name: str) -> CoreProfileSpec:
    key = str(profile_name or "").strip().lower()
    if key not in OFFICIAL_CORE_PROFILES:
        raise ValueError(
            f"Unknown core_profile {profile_name!r}; expected one of {list(OFFICIAL_CORE_PROFILES.keys())}"
        )
    return OFFICIAL_CORE_PROFILES[key]


def get_required_core_profiles() -> dict[str, CoreProfileSpec]:
    """Return non-opt-in baseline Tier-S profiles (`balanced`, `ultra-slim`)."""
    return {k: v for k, v in OFFICIAL_CORE_PROFILES.items() if not v.opt_in}


def get_profiles_by_tier(tier: str) -> dict[str, CoreProfileSpec]:
    """Return official profiles filtered by tier (`S`, `M`, `L`)."""
    t = str(tier or "").strip().upper()
    return {k: v for k, v in OFFICIAL_CORE_PROFILES.items() if v.tier.upper() == t}


def get_core_profile_by_family(core_family: str | None) -> CoreProfileSpec | None:
    """Lookup an official `CoreProfileSpec` by its `core_family` slug (accepts `-52k` suffix variants)."""
    slug = str(core_family or "").strip().lower().replace("_", "-")
    if not slug:
        return None
    for spec in OFFICIAL_CORE_PROFILES.values():
        if spec.core_family.lower() == slug:
            return spec
    if slug.endswith("-52k"):
        base_slug = slug[:-4]
        for spec in OFFICIAL_CORE_PROFILES.values():
            if spec.core_family.lower() == base_slug:
                return spec
    return None


def resolve_core_profile_model_dir(profile_name: str, *, ov_models_root: Path | None = None) -> Path:
    spec = get_core_profile_spec(profile_name)
    root = Path(ov_models_root).resolve() if ov_models_root is not None else DEFAULT_OV_MODELS_DIR
    return (root / spec.model_dir_name).resolve()


def detect_core_family_from_model_dir(model_dir: str | Path | None) -> str:
    """Auto-detect `core_family` slug across Tier-S (`qwen3-1.7b-52k`, `ek-1.16b-52k`, `ek-1.0b-52k`)
    and Tier-M (`qwen3-4b`, `qwen3-4b-52k`, `qwen3-8b`, `qwen3-8b-52k`, `gemma-3-4b-it`)."""
    if model_dir is None:
        return "EK-1.5B-v1"
    mp = Path(model_dir)
    name_low = mp.name.lower()

    num_layers: int | None = None
    hidden_size: int | None = None
    vocab_size: int | None = None
    ffn_size: int | None = None
    cfg_path = mp / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg.get("num_hidden_layers") is not None:
                num_layers = int(cfg["num_hidden_layers"])
            if cfg.get("hidden_size") is not None:
                hidden_size = int(cfg["hidden_size"])
            if cfg.get("vocab_size") is not None:
                vocab_size = int(cfg["vocab_size"])
            if cfg.get("intermediate_size") is not None:
                ffn_size = int(cfg["intermediate_size"])
        except Exception:
            pass

    is_52k = (vocab_size is not None and vocab_size <= 65536) or ("52k" in name_low)

    # Tier-S verified profiles (exact legacy precedence preserved)
    if num_layers == 24 or "ek-1.16b" in name_low or "ek_116b" in name_low:
        return "ek-1.16b-52k"
    if num_layers == 22 or "ek-1.0b" in name_low or "ek_1b" in name_low:
        return "ek-1.0b-52k"
    if num_layers == 28 and is_52k:
        return "qwen3-1.7b-52k"
    if "qwen3-1.7b-52k" in name_low:
        return "qwen3-1.7b-52k"
    if num_layers == 28 and ffn_size == 6144:
        return "qwen3-1.7b"

    # Tier-M (4B-8B GPU) detection via config.json geometry or directory name
    if (num_layers == 36 and hidden_size == 4096) or "qwen3-8b" in name_low or "qwen3_8b" in name_low:
        return "qwen3-8b-52k" if is_52k else "qwen3-8b"
    if (num_layers == 36 and hidden_size == 2560) or "qwen3-4b" in name_low or "qwen3_4b" in name_low:
        return "qwen3-4b-52k" if is_52k else "qwen3-4b"
    if (num_layers == 34 and hidden_size == 2560) or "gemma-3-4b" in name_low or "gemma3-4b" in name_low:
        return "gemma-3-4b-it"
    if num_layers is not None and num_layers >= 32 and hidden_size is not None and hidden_size >= 2560:
        if hidden_size >= 3840:
            return "tier-m-8b-custom"
        return "tier-m-4b-custom"

    return "EK-1.5B-v1"


def detect_core_profile_from_model_dir(model_dir: str | Path | None) -> str:
    """Return official profile name (`balanced` / `ultra-slim` / `tier-m-4b` / `tier-m-8b`) or `custom`."""
    if model_dir is None:
        return "custom"
    mp = Path(model_dir)
    name_low = mp.name.lower()
    for prof_name, spec in OFFICIAL_CORE_PROFILES.items():
        if name_low == spec.model_dir_name.lower():
            return prof_name
    fam = detect_core_family_from_model_dir(mp)
    if fam == "qwen3-1.7b-52k":
        return "balanced"
    if fam == "ek-1.16b-52k":
        return "ultra-slim"
    if fam in ("qwen3-4b", "qwen3-4b-52k"):
        return "tier-m-4b"
    if fam in ("qwen3-8b", "qwen3-8b-52k"):
        return "tier-m-8b"
    return "custom"
