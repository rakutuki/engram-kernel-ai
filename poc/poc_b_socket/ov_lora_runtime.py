"""Stage-15 Track 15-2: OpenVINO GenAI Native Zero-Recompile LoRA Runtime Bridge & Phase-Gate.

Bridges `openvino_genai==2026.5.1` (`Adapter` + `AdapterConfig` with `MODE_STATIC_RANK` on NPU40XX
and `MODE_AUTO` on Intel Arc GPU / CPU) directly into `OpenVINOEngineBackend` + `DirectHALCoreAdapter`
with **0 bytes diff inside `poc/ek_core/`**.

Key guarantees:
  1. Zero-recompile 2-slot hot-swap (`Slot-A: base_lang` + `Slot-B: domain`, Top-4 layers `r=16`,
     `self_attn.{q_proj,v_proj,o_proj}` + `mlp.down_proj`) on both `Intel(R) AI Boost` (`NPU40XX`)
     and `Intel Arc 140V` (`GPU`).
  2. Strict `MODE_STATIC_RANK` rank-shape invariance on `NPU40XX`: always supplies a fixed 2-slot
     `(slot_a_or_zero, alpha_a), (slot_b_or_zero, alpha_b)` tuple (`rank = 16 + 16 = 32`) using
     pre-cached zero FP16 placeholder adapters whenever a slot is empty or phase-gated off.
  3. Phase-gated `0-ULP` Triage & JSON isolation: when `cvec_phase_gate=False` (`decide()` 0-Decode
     Triage or strict JSON generation), forces `alpha_a = 0.0, alpha_b = 0.0` (and suppresses any
     `voice_contract` micro-header), guaranteeing zero interference with routing, abstention,
     friction sensing, and JSON validity.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as np_save_file

from poc_a_router.core_profiles import detect_core_family_from_model_dir

if TYPE_CHECKING:
    from ek_core.aimod_loader import ActiveProfileMount
    from ek_core.engine_hal import BackendStatus, EngramInput256, OpenVINOEngineBackend, StepOutput, TokenSpan

DEFAULT_LORA_RANK = 16
DEFAULT_LORA_LAYER_COUNT = 4
NPU_MAX_STATIC_LORA_LAYERS = 8
_PEFT_LAYER_KEY_RE = re.compile(r"\.layers\.(\d+)\.")
PEFT_TARGET_PROJS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.down_proj",
)


def inspect_peft_lora_layers(peft_path: str | Path) -> tuple[int, ...]:
    """Return sorted unique transformer layer indices present in a PEFT `.safetensors` adapter."""
    p = Path(peft_path)
    if not p.is_file():
        return ()
    layers: set[int] = set()
    try:
        with safe_open(str(p), framework="numpy") as f:
            for k in f.keys():
                m = _PEFT_LAYER_KEY_RE.search(k)
                if m:
                    layers.add(int(m.group(1)))
    except Exception:
        return ()
    return tuple(sorted(layers))


def detect_max_lora_layer_count(
    mod_paths: Sequence[str | Path] = (),
    mod_shelf_dirs: Sequence[str | Path] = (),
    *,
    core_family: str | None = None,
    device: str = "NPU",
    default_layers: int = DEFAULT_LORA_LAYER_COUNT,
) -> int:
    """Scan mounted/shelf `.aimod` cartridges and return the required LoRA layer count `K` (>=4)."""
    max_k = int(default_layers)
    roots: list[Path] = []
    for raw in mod_paths:
        p = Path(raw)
        if p.is_dir():
            roots.append(p)
    for raw_sd in mod_shelf_dirs:
        sd = Path(raw_sd)
        if sd.is_dir():
            for child in sd.iterdir():
                if child.is_dir() and (child / "manifest.json").is_file():
                    roots.append(child)

    for mdir in roots:
        mf_p = mdir / "manifest.json"
        if mf_p.is_file():
            try:
                mf = json.loads(mf_p.read_text(encoding="utf-8"))
                sc = (mf.get("components") or {}).get("sidecar_lora")
                if isinstance(sc, Mapping):
                    ll = sc.get("lora_layers") or sc.get("num_lora_layers")
                    if isinstance(ll, int) and ll > max_k:
                        max_k = ll
                    elif isinstance(ll, Sequence) and not isinstance(ll, (str, bytes)) and len(ll) > max_k:
                        max_k = len(ll)
            except Exception:
                pass
        ad_root = mdir / "adapters"
        if ad_root.is_dir():
            fam_dirs = [ad_root / core_family] if (core_family and (ad_root / core_family).is_dir()) else [
                d for d in ad_root.iterdir() if d.is_dir()
            ]
            for fdir in fam_dirs:
                for cand in ("peft_lora.safetensors", "adapter_model.safetensors"):
                    cp = fdir / cand
                    if cp.is_file():
                        lyrs = inspect_peft_lora_layers(cp)
                        if len(lyrs) > max_k:
                            max_k = len(lyrs)
                        break

    if str(device).upper().startswith("NPU") and max_k > NPU_MAX_STATIC_LORA_LAYERS:
        max_k = NPU_MAX_STATIC_LORA_LAYERS
    return max(DEFAULT_LORA_LAYER_COUNT, max_k)


@dataclass(frozen=True)
class ModelLoRAShapeSpec:
    core_family: str
    num_layers: int
    top4_layers: tuple[int, ...]
    hidden_size: int
    q_out_dim: int
    v_out_dim: int
    o_in_dim: int
    ffn_size: int
    rank: int = DEFAULT_LORA_RANK
    num_lora_layers: int = DEFAULT_LORA_LAYER_COUNT

    @property
    def lora_layers(self) -> tuple[int, ...]:
        """Active LoRA target layer indices (supports K=4, K=8, K=12, etc.)."""
        return self.top4_layers

    @classmethod
    def from_model_dir(
        cls,
        model_dir: str | Path,
        rank: int = DEFAULT_LORA_RANK,
        num_lora_layers: int = DEFAULT_LORA_LAYER_COUNT,
    ) -> "ModelLoRAShapeSpec":
        mp = Path(model_dir).resolve()
        cfg_p = mp / "config.json"
        if cfg_p.is_file():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        else:
            cfg = {}
        num_layers = int(cfg.get("num_hidden_layers", 28))
        hidden_size = int(cfg.get("hidden_size", 2048))
        ffn_size = int(cfg.get("intermediate_size", 6144 if num_layers >= 28 else 5120))
        num_heads = int(cfg.get("num_attention_heads", 16))
        num_kv_heads = int(cfg.get("num_key_value_heads", 8))
        head_dim = int(cfg.get("head_dim", hidden_size // max(1, num_heads)))
        q_out = num_heads * head_dim
        v_out = num_kv_heads * head_dim
        eff_k = max(1, min(num_layers, int(num_lora_layers)))
        target_layers = tuple(range(max(0, num_layers - eff_k), num_layers))
        fam = detect_core_family_from_model_dir(mp)
        return cls(
            core_family=fam,
            num_layers=num_layers,
            top4_layers=target_layers,
            hidden_size=hidden_size,
            q_out_dim=q_out,
            v_out_dim=v_out,
            o_in_dim=q_out,
            ffn_size=ffn_size,
            rank=int(rank),
            num_lora_layers=eff_k,
        )

    def projection_dims(self) -> tuple[tuple[str, int, int], ...]:
        return (
            ("self_attn.q_proj", self.hidden_size, self.q_out_dim),
            ("self_attn.v_proj", self.hidden_size, self.v_out_dim),
            ("self_attn.o_proj", self.o_in_dim, self.hidden_size),
            ("mlp.down_proj", self.ffn_size, self.hidden_size),
        )


def write_zero_placeholder_peft_lora(out_path: Path, spec: ModelLoRAShapeSpec) -> Path:
    """Create a deterministic all-zero FP16 PEFT LoRA `.safetensors` matching `spec.lora_layers`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, np.ndarray] = {}
    for l_idx in spec.lora_layers:
        for proj, in_dim, out_dim in spec.projection_dims():
            prefix = f"base_model.model.model.layers.{l_idx}.{proj}"
            tensors[f"{prefix}.lora_A.weight"] = np.zeros((spec.rank, in_dim), dtype=np.float16)
            tensors[f"{prefix}.lora_B.weight"] = np.zeros((out_dim, spec.rank), dtype=np.float16)
    np_save_file(tensors, str(out_path))
    return out_path


def ensure_placeholder_zero_loras(
    model_dir: str | Path,
    placeholder_root: str | Path,
    rank: int = DEFAULT_LORA_RANK,
    num_lora_layers: int = DEFAULT_LORA_LAYER_COUNT,
) -> tuple[ModelLoRAShapeSpec, Path, Path]:
    """Ensure Slot-A and Slot-B zero placeholder `.safetensors` exist for `model_dir` & `num_lora_layers`."""
    spec = ModelLoRAShapeSpec.from_model_dir(model_dir, rank=rank, num_lora_layers=num_lora_layers)
    k_suffix = "" if spec.num_lora_layers == DEFAULT_LORA_LAYER_COUNT else f"_K{spec.num_lora_layers}"
    fam_dir = (
        Path(placeholder_root).resolve()
        / f"{spec.core_family}_L{spec.num_layers}_F{spec.ffn_size}_r{spec.rank}{k_suffix}"
    )
    slot_a = fam_dir / "slot_a_zero.safetensors"
    slot_b = fam_dir / "slot_b_zero.safetensors"
    if not slot_a.is_file():
        write_zero_placeholder_peft_lora(slot_a, spec)
    if not slot_b.is_file():
        write_zero_placeholder_peft_lora(slot_b, spec)
    return spec, slot_a, slot_b


def ensure_layer_padded_peft_lora(
    peft_path: Path,
    spec: ModelLoRAShapeSpec,
    cache_dir: Path,
) -> Path:
    """Pad a smaller-layer-count adapter (e.g. Stage-15 Top-4) with FP16 zero tensors to match `spec.lora_layers`.

    Preserves 100% `MODE_STATIC_RANK` shape invariance on NPU when mixing 4-layer and 8/12-layer `.aimod` packs.
    Returns `peft_path` unchanged when all target layers are already present.
    """
    src_layers = set(inspect_peft_lora_layers(peft_path))
    target_layers = set(spec.lora_layers)
    if not src_layers or target_layers.issubset(src_layers):
        return peft_path

    st = peft_path.stat()
    sig = hashlib.sha256(
        f"{peft_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{spec.lora_layers}|{spec.rank}".encode("utf-8")
    ).hexdigest()[:16]
    padded_dir = cache_dir / "padded_adapters"
    padded_dir.mkdir(parents=True, exist_ok=True)
    padded_path = padded_dir / f"{peft_path.stem}_{sig}_K{spec.num_lora_layers}.safetensors"
    if padded_path.is_file():
        return padded_path

    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(peft_path), framework="numpy") as f:
        for k in f.keys():
            tensors[k] = f.get_tensor(k)

    # Detect prefix convention used by source tensors (default PEFT `base_model.model.model.layers.`)
    prefix_base = "base_model.model.model.layers."
    for k in tensors.keys():
        idx_l = k.find(".layers.")
        if idx_l != -1:
            prefix_base = k[: idx_l + len(".layers.")]
            break

    for l_idx in spec.lora_layers:
        for proj, in_dim, out_dim in spec.projection_dims():
            key_a = f"{prefix_base}{l_idx}.{proj}.lora_A.weight"
            key_b = f"{prefix_base}{l_idx}.{proj}.lora_B.weight"
            if key_a not in tensors:
                tensors[key_a] = np.zeros((spec.rank, in_dim), dtype=np.float16)
            if key_b not in tensors:
                tensors[key_b] = np.zeros((out_dim, spec.rank), dtype=np.float16)

    tmp_path = padded_path.with_suffix(".tmp.safetensors")
    np_save_file(tensors, str(tmp_path))
    tmp_path.replace(padded_path)
    return padded_path


def resolve_peft_lora_companion(resolved_sidecar_path: Path) -> Path | None:
    """Resolve the PEFT-format `.safetensors` file accompanying an AimodLoader-resolved adapter path.

    Supports:
      - `peft_lora.safetensors` / `adapter_model.safetensors` directly or in the same `adapters/<family>/` folder
      - Inspects keys if `resolved_sidecar_path` itself already uses PEFT `lora_A.weight` naming.
    """
    parent = resolved_sidecar_path.parent
    for cand_name in ("peft_lora.safetensors", "adapter_model.safetensors"):
        cand = parent / cand_name
        if cand.is_file():
            return cand
    if resolved_sidecar_path.is_file() and resolved_sidecar_path.suffix.lower() == ".safetensors":
        try:
            from safetensors import safe_open

            with safe_open(str(resolved_sidecar_path), framework="numpy") as f:
                keys = list(f.keys())
            if any("lora_A.weight" in k for k in keys):
                return resolved_sidecar_path
        except Exception:
            pass
    return None


def load_voice_contract_companion(resolved_adapter_path: Path) -> dict[str, Any] | None:
    """Load optional compact `voice_contract.json` located beside an adapter inside `adapters/<family>/`."""
    cand = resolved_adapter_path.parent / "voice_contract.json"
    if not cand.is_file():
        return None
    try:
        data = json.loads(cand.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


@dataclass
class BoundSlotInfo:
    slot_role: str
    mod_id: str | None = None
    peft_path: Path | None = None
    alpha: float = 0.0
    voice_contract: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any] | None:
        if self.mod_id is None:
            return None
        return {
            "slot_role": self.slot_role,
            "mod_id": self.mod_id,
            "peft_path": str(self.peft_path) if self.peft_path else None,
            "alpha": round(float(self.alpha), 4),
            "has_voice_contract": self.voice_contract is not None,
        }


class OpenVINOLoRARuntimeBridge:
    """Zero-recompile 2-slot OpenVINO GenAI LoRA runtime controller with `0-ULP` phase gating."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        device: str = "NPU",
        placeholder_root: str | Path | None = None,
        rank: int = DEFAULT_LORA_RANK,
        num_lora_layers: int = DEFAULT_LORA_LAYER_COUNT,
        use_voice_contract_hint: bool = False,
    ) -> None:
        import openvino_genai as ov_genai

        self._ov_genai = ov_genai
        self.model_dir = Path(model_dir).resolve()
        self.device = str(device).upper()
        self.rank = int(rank)
        self.num_lora_layers = int(num_lora_layers)
        if self.device.startswith("NPU") and self.num_lora_layers > NPU_MAX_STATIC_LORA_LAYERS:
            self.num_lora_layers = NPU_MAX_STATIC_LORA_LAYERS
        self.use_voice_contract_hint = bool(use_voice_contract_hint)

        ph_root = (
            Path(placeholder_root).resolve()
            if placeholder_root is not None
            else (self.model_dir.parent.parent / "ov_cache" / "lora_placeholders")
        )
        self._placeholder_root = ph_root
        self.shape_spec, self._zero_a_path, self._zero_b_path = ensure_placeholder_zero_loras(
            self.model_dir, ph_root, rank=self.rank, num_lora_layers=self.num_lora_layers
        )
        self._zero_a = ov_genai.Adapter(str(self._zero_a_path))
        self._zero_b = ov_genai.Adapter(str(self._zero_b_path))

        # NPU40XX requires MODE_STATIC_RANK for zero-recompile 2-slot static shapes;
        # Intel Arc GPU & CPU use MODE_AUTO seamlessly.
        if self.device.startswith("NPU"):
            self.adapter_mode = ov_genai.AdapterConfig.Mode.MODE_STATIC_RANK
            self.backend_mode_label = "ov_npu_static_rank"
        else:
            self.adapter_mode = ov_genai.AdapterConfig.Mode.MODE_AUTO
            dev_slug = self.device.split(".")[0].lower() if self.device else "cpu"
            self.backend_mode_label = f"ov_{dev_slug}_auto"

        self._adapter_cache: dict[str, Any] = {}
        self._companion_cache: dict[str, tuple[Path | None, dict[str, Any] | None]] = {}
        self._slot_a = BoundSlotInfo(slot_role="base_lang")
        self._slot_b = BoundSlotInfo(slot_role="domain")
        self._native_enabled: bool = True
        self._fallback_reason: str | None = None
        self._compile_count: int = 1
        self._swap_count: int = 0
        self._last_swap_ms: float = 0.0
        self._phase_gate_bypass_count: int = 0
        self._phase_gate_active_count: int = 0

    def build_init_adapter_config(self) -> Any:
        """Return the 2-slot AdapterConfig to pass to `LLMPipeline(..., adapters=...)` once."""
        return self._ov_genai.AdapterConfig(
            [(self._zero_a, 0.0), (self._zero_b, 0.0)],
            self.adapter_mode,
        )

    def mark_fallback(self, reason: str) -> None:
        """Record a graceful driver/compiler fallback (e.g. voice_contract mode) if native init fails."""
        self._native_enabled = False
        self._fallback_reason = str(reason)
        self.backend_mode_label = f"{self.device.lower()}_voice_contract_fallback"

    @property
    def native_enabled(self) -> bool:
        return self._native_enabled

    def cache_dir_suffix(self) -> str:
        """Return OpenVINO CACHE_DIR suffix isolated by LoRA layer count (`_lora2slot` for K=4, `_lora2slot_L8` for K=8)."""
        if self.shape_spec.num_lora_layers == DEFAULT_LORA_LAYER_COUNT:
            return "_lora2slot"
        return f"_lora2slot_L{self.shape_spec.num_lora_layers}"

    def _load_adapter_cached(self, peft_path: Path) -> Any:
        eff_path = ensure_layer_padded_peft_lora(peft_path, self.shape_spec, self._placeholder_root)
        key = str(eff_path.resolve())
        ad = self._adapter_cache.get(key)
        if ad is None:
            ad = self._ov_genai.Adapter(key)
            self._adapter_cache[key] = ad
        return ad

    def prewarm_adapter(self, resolved_adapter_path: Path) -> bool:
        """Pre-load an adapter `.safetensors` into RAM cache so hot-swaps stay strictly < 1 ms."""
        peft_p = resolve_peft_lora_companion(Path(resolved_adapter_path))
        if peft_p is None:
            return False
        self._load_adapter_cached(peft_p)
        return True

    def _resolve_companions_cached(self, path: Path) -> tuple[Path | None, dict[str, Any] | None]:
        key = str(path)
        cached = self._companion_cache.get(key)
        if cached is not None:
            return cached
        peft_p = resolve_peft_lora_companion(path)
        if peft_p is not None:
            self._load_adapter_cached(peft_p)
        vc = load_voice_contract_companion(path)
        pair = (peft_p, vc)
        self._companion_cache[key] = pair
        return pair

    def bind_slots(
        self,
        *,
        slot_a: tuple[str, Path, float] | None = None,
        slot_b: tuple[str, Path, float] | None = None,
        voice_contract_a: dict[str, Any] | None = None,
        voice_contract_b: dict[str, Any] | None = None,
    ) -> float:
        """Hot-swap Slot-A (`base_lang`) and/or Slot-B (`domain`) with zero graph recompilation."""
        t0 = time.perf_counter()

        if slot_a is not None:
            mod_id_a, path_a, alpha_a = slot_a
            peft_a, cached_vc_a = self._resolve_companions_cached(Path(path_a))
            vc_a = voice_contract_a if voice_contract_a is not None else cached_vc_a
            self._slot_a = BoundSlotInfo(
                slot_role="base_lang",
                mod_id=str(mod_id_a),
                peft_path=peft_a,
                alpha=float(alpha_a),
                voice_contract=vc_a,
            )
        else:
            self._slot_a = BoundSlotInfo(slot_role="base_lang")

        if slot_b is not None:
            mod_id_b, path_b, alpha_b = slot_b
            peft_b, cached_vc_b = self._resolve_companions_cached(Path(path_b))
            vc_b = voice_contract_b if voice_contract_b is not None else cached_vc_b
            self._slot_b = BoundSlotInfo(
                slot_role="domain",
                mod_id=str(mod_id_b),
                peft_path=peft_b,
                alpha=float(alpha_b),
                voice_contract=vc_b,
            )
        else:
            self._slot_b = BoundSlotInfo(slot_role="domain")

        self._swap_count += 1
        self._last_swap_ms = (time.perf_counter() - t0) * 1000.0
        return self._last_swap_ms

    def sync_from_mount(self, mount: "ActiveProfileMount") -> float:
        """Synchronize active LoRA slots directly from `AimodLoader.ActiveProfileMount` (< 5 ms)."""
        slot_a = mount.selected_lora_slots.get("base_lang")
        slot_b = mount.selected_lora_slots.get("domain")
        return self.bind_slots(slot_a=slot_a, slot_b=slot_b)

    def clear_all_slots(self) -> float:
        return self.bind_slots(slot_a=None, slot_b=None)

    def build_generation_adapter_config(self, *, cvec_phase_gate: bool) -> Any:
        """Return per-call `AdapterConfig` enforcing `alpha=0.0` `0-ULP` isolation when gate is False."""
        if (not cvec_phase_gate) or (not self._native_enabled):
            self._phase_gate_bypass_count += 1
            return self._ov_genai.AdapterConfig(
                [(self._zero_a, 0.0), (self._zero_b, 0.0)],
                self.adapter_mode,
            )

        ad_a = self._load_adapter_cached(self._slot_a.peft_path) if self._slot_a.peft_path else self._zero_a
        al_a = float(self._slot_a.alpha) if self._slot_a.peft_path else 0.0
        ad_b = self._load_adapter_cached(self._slot_b.peft_path) if self._slot_b.peft_path else self._zero_b
        al_b = float(self._slot_b.alpha) if self._slot_b.peft_path else 0.0

        if al_a != 0.0 or al_b != 0.0:
            self._phase_gate_active_count += 1
        else:
            self._phase_gate_bypass_count += 1
        return self._ov_genai.AdapterConfig([(ad_a, al_a), (ad_b, al_b)], self.adapter_mode)

    def active_voice_contract_header(self, *, cvec_phase_gate: bool) -> str:
        """Return optional compact style header ONLY when `cvec_phase_gate=True` (never during triage/JSON)."""
        if not cvec_phase_gate:
            return ""
        if self._native_enabled and (not self.use_voice_contract_hint):
            return ""
        parts: list[str] = []
        for slot in (self._slot_a, self._slot_b):
            if slot.voice_contract and slot.voice_contract.get("compact_header"):
                parts.append(str(slot.voice_contract["compact_header"]).strip())
        return "\n".join(parts)

    def has_active_neural_lora(self) -> bool:
        return self._native_enabled and (
            (self._slot_a.peft_path is not None and self._slot_a.alpha != 0.0)
            or (self._slot_b.peft_path is not None and self._slot_b.alpha != 0.0)
        )

    def run_step_with_phase_gate(
        self,
        backend: "OpenVINOEngineBackend",
        tokens: "TokenSpan",
        engram: "EngramInput256 | None" = None,
        *,
        turbo_controller: Any | None = None,
        prefer_prompt_lookup: bool = False,
        token_callback: Callable[[str], bool] | None = None,
    ) -> tuple["BackendStatus", "StepOutput"]:
        """Execute `backend._pipe.generate()` with per-call `GenerationConfig.adapters` phase-gating."""
        from ek_core.engine_hal import BackendStatus, StepOutput

        pipe = getattr(backend, "_pipe", None)
        if pipe is None:
            return BackendStatus(ok=False, code="NOT_LOADED", message="OpenVINO pipeline not loaded"), StepOutput()

        hf_tok = getattr(backend, "_hf_tokenizer", None)
        prompt = tokens.prompt_text
        if prompt is None and tokens.token_ids is not None and hf_tok is not None:
            prompt = hf_tok.decode(list(tokens.token_ids), skip_special_tokens=False)
        if prompt is None:
            return BackendStatus(ok=False, code="INVALID_INPUT", message="Missing prompt_text/token_ids"), StepOutput()

        t0 = time.perf_counter()
        gen_cfg = self._ov_genai.GenerationConfig()
        gen_cfg.max_new_tokens = max(1, int(tokens.max_new_tokens))
        if hasattr(gen_cfg, "apply_chat_template"):
            gen_cfg.apply_chat_template = False
        if tokens.temperature <= 0.0:
            gen_cfg.do_sample = False
        else:
            import random as _random

            gen_cfg.do_sample = True
            gen_cfg.temperature = float(tokens.temperature)
            if hasattr(gen_cfg, "top_p"):
                gen_cfg.top_p = 0.80
            if hasattr(gen_cfg, "top_k"):
                gen_cfg.top_k = 24
            if hasattr(gen_cfg, "rng_seed"):
                gen_cfg.rng_seed = _random.SystemRandom().randint(1, 2**31 - 1)
        eff_rep = max(float(tokens.repetition_penalty), 1.15) if tokens.temperature > 0.0 else float(tokens.repetition_penalty)
        if eff_rep > 1.0:
            gen_cfg.repetition_penalty = eff_rep
        if tokens.stop_strings:
            gen_cfg.stop_strings = set(tokens.stop_strings)

        if self._native_enabled:
            gen_cfg.adapters = self.build_generation_adapter_config(cvec_phase_gate=bool(tokens.cvec_phase_gate))

        turbo_used = "off"
        if turbo_controller is not None and hasattr(turbo_controller, "apply_to_generation_config"):
            turbo_used = str(
                turbo_controller.apply_to_generation_config(
                    gen_cfg,
                    cvec_phase_gate=bool(tokens.cvec_phase_gate),
                    prefer_prompt_lookup=bool(prefer_prompt_lookup),
                    lora_active=bool(tokens.cvec_phase_gate and self.has_active_neural_lora()),
                )
            )

        aborted = False
        live_ttft_ms = 0.0
        streamed_chunks: list[str] = []

        if token_callback is not None:
            ov_running = getattr(self._ov_genai.StreamingStatus, "RUNNING", 0)
            ov_stop = getattr(self._ov_genai.StreamingStatus, "STOP", 1)

            def _ov_streamer(subword: str) -> Any:
                nonlocal aborted, live_ttft_ms
                if subword:
                    if live_ttft_ms <= 0.0:
                        live_ttft_ms = (time.perf_counter() - t0) * 1000.0
                    streamed_chunks.append(subword)
                if aborted:
                    return ov_stop
                try:
                    keep_going = bool(token_callback(subword))
                except Exception:
                    aborted = True
                    return ov_stop
                if not keep_going:
                    aborted = True
                    return ov_stop
                return ov_running

            decoded = pipe.generate([prompt], gen_cfg, _ov_streamer)
        else:
            decoded = pipe.generate([prompt], gen_cfg)

        wall_ms = (time.perf_counter() - t0) * 1000.0
        text = str(decoded.texts[0]) if getattr(decoded, "texts", None) else str(decoded)
        if not text and streamed_chunks:
            text = "".join(streamed_chunks)

        ttft_ms = 0.0
        tpot_ms = 0.0
        throughput = 0.0
        n_gen = 0
        perf = getattr(decoded, "perf_metrics", None)
        if perf is not None:
            try:
                ttft_ms = float(perf.get_ttft().mean)
                tpot_ms = float(perf.get_tpot().mean)
                throughput = float(perf.get_throughput().mean)
                n_gen = int(perf.get_num_generated_tokens())
            except Exception:
                pass
        if live_ttft_ms > 0.0:
            ttft_ms = live_ttft_ms
        if n_gen == 0 and hf_tok is not None:
            n_gen = max(1, len(hf_tok.encode(text, add_special_tokens=False))) if text else 0
        if throughput <= 0.0 and wall_ms > 0.0 and n_gen > 0:
            throughput = n_gen / (wall_ms / 1000.0)

        out = StepOutput(
            generated_text=text,
            ttft_ms=ttft_ms if ttft_ms > 0 else wall_ms,
            tpot_ms=tpot_ms,
            tokens_generated=n_gen,
            throughput_tok_s=throughput,
            used_device_resident_engram=bool(getattr(backend, "_pinned_engrams", None)),
        )
        return (
            BackendStatus(
                ok=True,
                code="ABORTED" if aborted else "OK",
                elapsed_ms=wall_ms,
                details={
                    "engram_zero_flag": True if engram is None else engram.zero_flag,
                    "cvec_phase_gate": bool(tokens.cvec_phase_gate),
                    "lora_native_enabled": self._native_enabled,
                    "lora_applied": bool(tokens.cvec_phase_gate and self.has_active_neural_lora()),
                    "turbo_used": turbo_used,
                    "aborted": aborted,
                },
            ),
            out,
        )

    def get_telemetry(self) -> dict[str, Any]:
        return {
            "backend_mode": self.backend_mode_label,
            "adapter_hw_mode": self.backend_mode_label,
            "device": self.device,
            "core_family": self.shape_spec.core_family,
            "lora_num_layers": self.shape_spec.num_lora_layers,
            "lora_layers": list(self.shape_spec.lora_layers),
            "native_lora_enabled": self._native_enabled,
            "fallback_reason": self._fallback_reason,
            "compile_count": self._compile_count,
            "swap_count": self._swap_count,
            "last_swap_ms": round(self._last_swap_ms, 3),
            "phase_gate_bypass_count": self._phase_gate_bypass_count,
            "phase_gate_active_count": self._phase_gate_active_count,
            "use_voice_contract_hint": self.use_voice_contract_hint,
            "slot_a": self._slot_a.to_dict(),
            "slot_b": self._slot_b.to_dict(),
        }
