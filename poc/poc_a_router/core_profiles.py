"""Stage-15 Official Dual-Core NPU Profile Registry (`balanced` vs `ultra-slim`).

Maps official v0.3 48 TOPS Intel(R) AI Boost NPU profiles to their verified OpenVINO IR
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
    """Immutable metadata for an official engram-kernel-ai v0.3 NPU core profile."""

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

    @property
    def model_dir(self) -> Path:
        return (DEFAULT_OV_MODELS_DIR / self.model_dir_name).resolve()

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
        }


# Official v0.3 dual-core NPU profiles:
#   - balanced   : Default :18080 Universal Standard Core (28L / 1.516B / 52K)
#   - ultra-slim : 3D-Game Coexistence High-Speed Core (24L / 1.164B / 52K — clean verified v3!)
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
    ),
}

DEFAULT_CORE_PROFILE = "balanced"
VALID_CORE_PROFILES: tuple[str, ...] = tuple(OFFICIAL_CORE_PROFILES.keys())


def get_core_profile_spec(profile_name: str) -> CoreProfileSpec:
    key = str(profile_name or "").strip().lower()
    if key not in OFFICIAL_CORE_PROFILES:
        raise ValueError(
            f"Unknown core_profile {profile_name!r}; expected one of {list(OFFICIAL_CORE_PROFILES.keys())}"
        )
    return OFFICIAL_CORE_PROFILES[key]


def resolve_core_profile_model_dir(profile_name: str, *, ov_models_root: Path | None = None) -> Path:
    spec = get_core_profile_spec(profile_name)
    root = Path(ov_models_root).resolve() if ov_models_root is not None else DEFAULT_OV_MODELS_DIR
    return (root / spec.model_dir_name).resolve()


def detect_core_family_from_model_dir(model_dir: str | Path | None) -> str:
    """Auto-detect `core_family` slug (`qwen3-1.7b-52k`, `ek-1.16b-52k`, `ek-1.0b-52k`, or fallback)."""
    if model_dir is None:
        return "EK-1.5B-v1"
    mp = Path(model_dir)
    name_low = mp.name.lower()

    num_layers: int | None = None
    vocab_size: int | None = None
    ffn_size: int | None = None
    cfg_path = mp / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if cfg.get("num_hidden_layers") is not None:
                num_layers = int(cfg["num_hidden_layers"])
            if cfg.get("vocab_size") is not None:
                vocab_size = int(cfg["vocab_size"])
            if cfg.get("intermediate_size") is not None:
                ffn_size = int(cfg["intermediate_size"])
        except Exception:
            pass

    is_52k = (vocab_size is not None and vocab_size <= 65536) or ("52k" in name_low)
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
    return "EK-1.5B-v1"


def detect_core_profile_from_model_dir(model_dir: str | Path | None) -> str:
    """Return official profile name (`balanced` / `ultra-slim`) or `custom` for a model directory."""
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
    return "custom"
