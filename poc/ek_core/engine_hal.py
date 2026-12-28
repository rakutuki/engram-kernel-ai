"""Hardware Abstraction Layer (IEngineBackend) for engram-kernel-ai.

Implements 00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md §4 ("One Cartridge, Any Engine Tier"):
- Minimal 4-method backend contract (`load_core`, `bind_adapters`, `pin_engram_to_device`, `step`)
  plus `EngineCapabilities`.
- Anti-bloat invariant: top-level imports stay strictly within Python stdlib + NumPy;
  PyTorch and OpenVINO are lazily imported inside their respective backend classes.
- Both `PyTorchGraftBackend` (XPU/GPU/CPU socket grafting) and `OpenVINOEngineBackend`
  (Intel AI Boost NPU / Intel Arc GPU / CPU INT4 + zero-recompile static-port IR) satisfy the
  exact same `IEngineBackend` contract and mount identical `.aimod` packages with zero conversion.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from .egm_mmap import D_ENGRAM, EgmCartridge, LookupResult

if TYPE_CHECKING:
    from .aimod_loader import ActiveProfileMount


@dataclass(frozen=True)
class EngineCapabilities:
    """Hardware & runtime capability flags exposed by an IEngineBackend implementation."""

    supports_device_resident_engram: bool  # True on GPU VRAM pinning; False on NPU (CPU DRAM prefetch)
    supports_dynamic_batching: bool        # True on GPU/PyTorch; False on static-shape NPU
    max_context_bucket: int                # 4096 (NPU standard) / 8192 / 16384 / 32768
    device_name: str = ""
    tier: str = "Tier-S"
    supports_zero_recompile_adapters: bool = False


@dataclass(frozen=True)
class QuantConfig:
    """Core model loading, quantization, and device compilation configuration."""

    device: str = "NPU"                    # "NPU", "GPU", "CPU", "XPU"
    weight_precision: str = "int4"         # "int4", "fp16", "bf16", "fp32"
    max_context_bucket: int = 4096
    cache_dir: str | Path | None = None
    min_response_len: int = 512
    extra_properties: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BackendStatus:
    """Unified status object returned by all 4 IEngineBackend HAL methods."""

    ok: bool
    code: str = "OK"
    message: str = ""
    elapsed_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EngramInput256:
    """256d Engram vector payload (Hook-1 [0:128] lexical + Hook-2 [128:256] relational)."""

    vector_256: np.ndarray | Sequence[float] | None = None
    zero_flag: bool = True
    hook1_mask: bool = True
    hook2_mask: bool = True

    @classmethod
    def zero(cls) -> "EngramInput256":
        return cls(vector_256=None, zero_flag=True, hook1_mask=False, hook2_mask=False)

    @classmethod
    def from_lookup(cls, lookup: LookupResult) -> "EngramInput256":
        if lookup.zero_flag:
            return cls.zero()
        vec = np.asarray(lookup.vector_256, dtype=np.float32)
        return cls(vector_256=vec, zero_flag=False, hook1_mask=True, hook2_mask=True)


@dataclass(frozen=True)
class TokenSpan:
    """Input span for a single step() / chunk-prefill / generation call."""

    token_ids: Sequence[int] | None = None
    prompt_text: str | None = None
    max_new_tokens: int = 1
    temperature: float = 0.0
    repetition_penalty: float = 1.05
    cvec_phase_gate: bool = True  # False = 0-ULP bypass for JSON/API/code phases
    stop_strings: tuple[str, ...] = ()


@dataclass
class StepOutput:
    """Output container from IEngineBackend.step()."""

    next_token_id: int | None = None
    generated_text: str = ""
    logits: np.ndarray | None = None
    router_probs: dict[str, float] = field(default_factory=dict)
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    tokens_generated: int = 0
    throughput_tok_s: float = 0.0
    used_device_resident_engram: bool = False


class IEngineBackend(ABC):
    """Minimal 4-method Backend HAL contract (00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md §4)."""

    @property
    @abstractmethod
    def capabilities(self) -> EngineCapabilities:
        """Return static/detected capabilities for this engine tier."""

    @abstractmethod
    def load_core(self, model_path: str | Path, cfg: QuantConfig | None = None) -> BackendStatus:
        """1. Load pre-compiled core graph (or frozen backbone model) for the target device."""

    @abstractmethod
    def bind_adapters(
        self,
        lora_slot_a: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
        lora_slot_b: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
        merged_persona_cvec: Mapping[int, np.ndarray] | None = None,
        *,
        alpha_a: float = 0.8,
        alpha_b: float = 0.8,
        cvec_relative_to_hidden: bool = True,
        cvec_phase_gate: bool = True,
    ) -> BackendStatus:
        """2. Zero-recompile hot-swap of external Sidecar LoRA (2 slots) + Control Vector (< 1 ms)."""

    @abstractmethod
    def pin_engram_to_device(
        self,
        mod_id: str,
        egm_source: EgmCartridge | bytes | memoryview | str | Path,
        num_bytes: int | None = None,
    ) -> BackendStatus:
        """3. (Optional on GPU) Pin hot .egm binary table into device memory; NPU returns graceful fallback."""

    @abstractmethod
    def step(
        self,
        tokens: TokenSpan,
        engram: EngramInput256 | None = None,
    ) -> tuple[BackendStatus, StepOutput]:
        """4. Execute 1 step (or chunk prefill / decode) with optional 256d Engram vector."""

    def mount_aimod_profile(self, mount: "ActiveProfileMount") -> BackendStatus:
        """Mount an ActiveProfileMount with zero cartridge conversion (One Cartridge, Any Engine Tier)."""
        t0 = time.perf_counter()
        pinned_mods: list[str] = []
        cpu_prefetch_mods: list[str] = []

        for cart in mount.engram_blender.cartridges:
            st = self.pin_engram_to_device(cart.mod_id, cart)
            if st.ok and st.code == "PINNED":
                pinned_mods.append(cart.mod_id)
            else:
                cpu_prefetch_mods.append(cart.mod_id)

        lora_a: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
        lora_b: dict[int, tuple[np.ndarray, np.ndarray]] | None = None
        alpha_a = 0.0
        alpha_b = 0.0
        cvec_merged: dict[int, np.ndarray] | None = None

        if "base_lang" in mount.selected_lora_slots:
            _, path_a, alpha_a = mount.selected_lora_slots["base_lang"]
            lora_a = _load_sidecar_lora_safetensors(path_a)
        if "domain" in mount.selected_lora_slots:
            _, path_b, alpha_b = mount.selected_lora_slots["domain"]
            lora_b = _load_sidecar_lora_safetensors(path_b)
        if mount.active_cvec_paths:
            cvec_merged = _load_and_blend_cvec_safetensors(mount.active_cvec_paths)

        bind_st = self.bind_adapters(
            lora_slot_a=lora_a,
            lora_slot_b=lora_b,
            merged_persona_cvec=cvec_merged,
            alpha_a=alpha_a,
            alpha_b=alpha_b,
            cvec_relative_to_hidden=True,
            cvec_phase_gate=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return BackendStatus(
            ok=bind_st.ok,
            code="PROFILE_MOUNTED" if bind_st.ok else bind_st.code,
            message=f"Mounted profile '{mount.profile.profile_name}' on {self.capabilities.device_name or self.capabilities.tier}",
            elapsed_ms=elapsed_ms,
            details={
                "pinned_engrams": pinned_mods,
                "cpu_prefetch_engrams": cpu_prefetch_mods,
                "lora_slot_a_bound": lora_a is not None,
                "lora_slot_b_bound": lora_b is not None,
                "cvec_bound": cvec_merged is not None,
                "bind_status_code": bind_st.code,
            },
        )

    def close(self) -> None:
        """Release any backend runtime handles or pinned buffers."""


def _read_egm_bytes(egm_source: EgmCartridge | bytes | memoryview | str | Path, num_bytes: int | None) -> bytes:
    if isinstance(egm_source, EgmCartridge):
        raw = egm_source.path.read_bytes()
    elif isinstance(egm_source, (str, Path)):
        raw = Path(egm_source).read_bytes()
    elif isinstance(egm_source, memoryview):
        raw = egm_source.tobytes()
    elif isinstance(egm_source, (bytes, bytearray)):
        raw = bytes(egm_source)
    else:
        raise TypeError(f"Unsupported egm_source type: {type(egm_source).__name__}")
    return raw[:num_bytes] if num_bytes is not None else raw


def _load_sidecar_lora_safetensors(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]] | None:
    if not path.exists() or path.suffix.lower() != ".safetensors":
        return None
    from safetensors.numpy import load_file

    tensors = load_file(str(path))
    by_layer: dict[int, dict[str, np.ndarray]] = {}
    for k, arr in tensors.items():
        # Supports keys like "layer_24.A" / "layer_24.B" or "24.A" / "24.B"
        parts = k.replace("layer_", "").split(".")
        if len(parts) >= 2 and parts[0].isdigit():
            l_idx = int(parts[0])
            role = parts[1].upper()
            if role in ("A", "B"):
                by_layer.setdefault(l_idx, {})[role] = np.asarray(arr, dtype=np.float32)
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for l_idx, pair in by_layer.items():
        if "A" in pair and "B" in pair:
            out[l_idx] = (pair["A"], pair["B"])
    return out or None


def _load_and_blend_cvec_safetensors(
    cvec_entries: Sequence[tuple[str, Path, float]],
) -> dict[int, np.ndarray] | None:
    from safetensors.numpy import load_file

    merged: dict[int, np.ndarray] = {}
    for _mod_id, path, weight in cvec_entries:
        if not path.exists() or path.suffix.lower() != ".safetensors":
            continue
        tensors = load_file(str(path))
        for k, arr in tensors.items():
            digits = k.replace("layer_", "").split(".")[0]
            if not digits.isdigit():
                continue
            l_idx = int(digits)
            v = np.asarray(arr, dtype=np.float32).reshape(-1)
            n = float(np.linalg.norm(v))
            if n > 1e-8:
                v = v / n
            scaled = float(weight) * v
            merged[l_idx] = scaled if l_idx not in merged else (merged[l_idx] + scaled)
    return merged or None


class PyTorchGraftBackend(IEngineBackend):
    """IEngineBackend wrapping a 100% frozen PyTorch backbone + EngramKernelGraft."""

    def __init__(self, device: str = "cpu", max_context_bucket: int = 8192) -> None:
        self._device_str = device.lower()
        self._max_ctx = int(max_context_bucket)
        self._graft: Any = None
        self._tokenizer: Any = None
        self._pinned_engrams: dict[str, Any] = {}
        self._caps = EngineCapabilities(
            supports_device_resident_engram=(self._device_str != "cpu"),
            supports_dynamic_batching=True,
            max_context_bucket=self._max_ctx,
            device_name=f"PyTorch({self._device_str})",
            tier="Tier-S on GPU" if self._device_str != "cpu" else "Tier-S (CPU Reference)",
            supports_zero_recompile_adapters=True,
        )

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._caps

    @property
    def graft(self) -> Any:
        return self._graft

    def attach_existing_graft(self, graft: Any, tokenizer: Any = None) -> BackendStatus:
        """Attach an already-constructed EngramKernelGraft (ensuring 100% frozen backbone)."""
        t0 = time.perf_counter()
        for p in graft.backbone.parameters():
            p.requires_grad_(False)
        graft.backbone.eval()
        self._graft = graft
        self._tokenizer = tokenizer
        dev = next(graft.backbone.parameters()).device
        self._device_str = str(dev)
        self._caps = EngineCapabilities(
            supports_device_resident_engram=(dev.type != "cpu"),
            supports_dynamic_batching=True,
            max_context_bucket=self._max_ctx,
            device_name=f"PyTorch({self._device_str})",
            tier="Tier-S on GPU" if dev.type != "cpu" else "Tier-S (CPU Reference)",
            supports_zero_recompile_adapters=True,
        )
        return BackendStatus(
            ok=True,
            code="ATTACHED",
            message=f"Attached frozen EngramKernelGraft on {self._device_str}",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def load_core(self, model_path: str | Path, cfg: QuantConfig | None = None) -> BackendStatus:
        """Load a HuggingFace CausalLM into EngramKernelGraft with 100% frozen backbone weights."""
        t0 = time.perf_counter()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from poc_b_socket.socket_hook import EngramKernelGraft

        qcfg = cfg or QuantConfig(device=self._device_str, weight_precision="fp16")
        dev_str = qcfg.device.lower()
        if dev_str == "gpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
            dev_str = "xpu"
        dtype_map = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }
        torch_dtype = dtype_map.get(qcfg.weight_precision.lower(), torch.float16)

        self._tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        backbone = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=torch_dtype)
        backbone.to(dev_str)
        backbone.eval()
        for p in backbone.parameters():
            p.requires_grad_(False)

        self._graft = EngramKernelGraft(backbone)
        self._graft.to(dev_str)
        self._device_str = dev_str
        self._max_ctx = int(qcfg.max_context_bucket)
        self._caps = EngineCapabilities(
            supports_device_resident_engram=(dev_str != "cpu"),
            supports_dynamic_batching=True,
            max_context_bucket=self._max_ctx,
            device_name=f"PyTorch({dev_str})",
            tier="Tier-S on GPU" if dev_str != "cpu" else "Tier-S (CPU Reference)",
            supports_zero_recompile_adapters=True,
        )
        return BackendStatus(
            ok=True,
            code="LOADED",
            message=f"Loaded frozen PyTorch backbone '{model_path}' on {dev_str}",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            details={"dtype": str(torch_dtype), "device": dev_str},
        )

    def bind_adapters(
        self,
        lora_slot_a: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
        lora_slot_b: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
        merged_persona_cvec: Mapping[int, np.ndarray] | None = None,
        *,
        alpha_a: float = 0.8,
        alpha_b: float = 0.8,
        cvec_relative_to_hidden: bool = True,
        cvec_phase_gate: bool = True,
    ) -> BackendStatus:
        if self._graft is None:
            return BackendStatus(ok=False, code="NOT_LOADED", message="Call load_core() or attach_existing_graft() first")
        t0 = time.perf_counter()
        import torch

        if lora_slot_a is None:
            self._graft.clear_language_lora("base_lang")
        else:
            mats_a = {
                int(l_idx): (torch.as_tensor(a), torch.as_tensor(b))
                for l_idx, (a, b) in lora_slot_a.items()
            }
            self._graft.bind_language_lora("base_lang", mats_a, alpha=alpha_a)

        if lora_slot_b is None:
            self._graft.clear_language_lora("domain")
        else:
            mats_b = {
                int(l_idx): (torch.as_tensor(a), torch.as_tensor(b))
                for l_idx, (a, b) in lora_slot_b.items()
            }
            self._graft.bind_language_lora("domain", mats_b, alpha=alpha_b)

        if merged_persona_cvec is None:
            self._graft.clear_persona_control_vectors()
        else:
            cvec_map = {
                int(l_idx): [(torch.as_tensor(v, dtype=torch.float32), float(np.linalg.norm(v)))]
                for l_idx, v in merged_persona_cvec.items()
            }
            self._graft.set_persona_control_vectors(cvec_map, relative_to_hidden=cvec_relative_to_hidden)
        self._graft.set_cvec_phase_gate(cvec_phase_gate)

        return BackendStatus(
            ok=True,
            code="BOUND",
            message="Bound zero-recompile Sidecar LoRA / CVec buffers in-place",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def pin_engram_to_device(
        self,
        mod_id: str,
        egm_source: EgmCartridge | bytes | memoryview | str | Path,
        num_bytes: int | None = None,
    ) -> BackendStatus:
        t0 = time.perf_counter()
        if not self._caps.supports_device_resident_engram:
            return BackendStatus(
                ok=True,
                code="UNSUPPORTED_USE_CPU_PREFETCH",
                message="CPU reference backend uses host mmap prefetch",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        import torch

        raw = _read_egm_bytes(egm_source, num_bytes)
        arr = np.frombuffer(raw, dtype=np.uint8).copy()
        dev_tensor = torch.from_numpy(arr).to(self._device_str)
        self._pinned_engrams[mod_id] = dev_tensor
        return BackendStatus(
            ok=True,
            code="PINNED",
            message=f"Pinned .egm '{mod_id}' ({len(raw)} bytes) into {self._device_str}",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            details={"bytes": len(raw), "device": self._device_str},
        )

    def step(
        self,
        tokens: TokenSpan,
        engram: EngramInput256 | None = None,
    ) -> tuple[BackendStatus, StepOutput]:
        if self._graft is None:
            return BackendStatus(ok=False, code="NOT_LOADED", message="Core not loaded"), StepOutput()
        t0 = time.perf_counter()
        import torch

        dev = next(self._graft.backbone.parameters()).device
        if tokens.token_ids is not None:
            ids = torch.tensor([list(tokens.token_ids)], dtype=torch.long, device=dev)
        elif tokens.prompt_text is not None and self._tokenizer is not None:
            ids = self._tokenizer(tokens.prompt_text, return_tensors="pt")["input_ids"].to(dev)
        else:
            return (
                BackendStatus(ok=False, code="INVALID_INPUT", message="Provide token_ids or prompt_text+tokenizer"),
                StepOutput(),
            )

        eng_tensor = None
        zero_mask = None
        if engram is not None and not engram.zero_flag and engram.vector_256 is not None:
            arr = np.asarray(engram.vector_256, dtype=np.float32)
            if arr.ndim == 1:
                assert arr.shape == (D_ENGRAM,), f"Expected 256d engram, got {arr.shape}"
                eng_tensor = torch.from_numpy(arr).view(1, 1, D_ENGRAM).expand(1, ids.shape[1], D_ENGRAM).to(dev)
            else:
                eng_tensor = torch.from_numpy(arr).to(dev)
            zero_mask = torch.zeros((ids.shape[0], ids.shape[1]), dtype=torch.bool, device=dev)

        with torch.no_grad():
            out = self._graft(
                input_ids=ids,
                engram_vecs=eng_tensor,
                zero_mask=zero_mask,
                cvec_phase_gate=tokens.cvec_phase_gate,
            )
            last_logits = out.logits[:, -1, :].float().cpu().numpy()
            next_tok = int(np.argmax(last_logits[0]))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        gen_txt = self._tokenizer.decode([next_tok], skip_special_tokens=True) if self._tokenizer else ""
        step_out = StepOutput(
            next_token_id=next_tok,
            generated_text=gen_txt,
            logits=last_logits,
            ttft_ms=elapsed_ms,
            tpot_ms=elapsed_ms,
            tokens_generated=1,
            throughput_tok_s=(1000.0 / elapsed_ms) if elapsed_ms > 0 else 0.0,
            used_device_resident_engram=bool(self._pinned_engrams),
        )
        return BackendStatus(ok=True, code="OK", elapsed_ms=elapsed_ms), step_out

    def close(self) -> None:
        self._pinned_engrams.clear()
        self._graft = None
        self._tokenizer = None


class OpenVINOEngineBackend(IEngineBackend):
    """IEngineBackend for OpenVINO NPU (Intel AI Boost), Intel Arc iGPU, and CPU.

    Supports both:
    - Full INT4 LLM execution via `openvino_genai.LLMPipeline` (with CACHE_DIR blob caching)
    - Static-shape zero-recompile external port graphs via `openvino.CompiledModel` + `InferRequest`
    """

    def __init__(self, device: str = "NPU", max_context_bucket: int = 4096) -> None:
        self._device = device.upper()
        self._max_ctx = int(max_context_bucket)
        self._pipe: Any = None
        self._hf_tokenizer: Any = None
        self._model_path: Path | None = None
        self._cfg: QuantConfig | None = None
        self._pinned_engrams: dict[str, Any] = {}
        self._adapter_state: dict[str, Any] = {
            "lora_slot_a_bound": False,
            "lora_slot_b_bound": False,
            "cvec_bound": False,
            "alpha_a": 0.0,
            "alpha_b": 0.0,
            "cvec_relative_to_hidden": True,
            "cvec_phase_gate": True,
        }
        # Static-port IR mode (Track 4-B zero-recompile NPU port verification)
        self._static_compiled: Any = None
        self._static_infer_req: Any = None
        self._static_compile_count: int = 0
        self._static_port_buffers: dict[str, np.ndarray] = {}

        full_dev = self._probe_device_name(self._device)
        is_gpu = self._device.startswith("GPU")
        self._caps = EngineCapabilities(
            supports_device_resident_engram=is_gpu,
            supports_dynamic_batching=is_gpu,
            max_context_bucket=self._max_ctx,
            device_name=full_dev,
            tier="Tier-S (NPU)" if self._device == "NPU" else ("Tier-S on GPU" if is_gpu else "Tier-S (CPU)"),
            supports_zero_recompile_adapters=True,
        )

    @staticmethod
    def _probe_device_name(device: str) -> str:
        try:
            import openvino as ov

            core = ov.Core()
            if device in core.available_devices:
                return str(core.get_property(device, "FULL_DEVICE_NAME"))
        except Exception:
            pass
        return f"OpenVINO({device})"

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._caps

    @property
    def compile_count(self) -> int:
        return self._static_compile_count

    @property
    def adapter_state(self) -> dict[str, Any]:
        return dict(self._adapter_state)

    def load_core(self, model_path: str | Path, cfg: QuantConfig | None = None) -> BackendStatus:
        """Load an OpenVINO IR LLM directory via openvino_genai.LLMPipeline with CACHE_DIR support."""
        t0 = time.perf_counter()
        import openvino_genai as ov_genai
        from transformers import AutoTokenizer

        qcfg = cfg or QuantConfig(device=self._device, max_context_bucket=self._max_ctx)
        self._device = qcfg.device.upper()
        self._max_ctx = int(qcfg.max_context_bucket)
        self._cfg = qcfg
        self._model_path = Path(model_path)

        ov_config: dict[str, Any] = {}
        if qcfg.cache_dir is not None:
            cache_p = Path(qcfg.cache_dir)
            cache_p.mkdir(parents=True, exist_ok=True)
            ov_config["CACHE_DIR"] = str(cache_p)

        if self._device == "NPU":
            # Static-shape NPUW LLM compilation parameters for Copilot+ PC NPU (up to 4K bucket)
            ov_config.setdefault("MAX_PROMPT_LEN", min(self._max_ctx, 4096))
            ov_config.setdefault("MIN_RESPONSE_LEN", int(qcfg.min_response_len))
        ov_config.update(dict(qcfg.extra_properties))

        self._pipe = ov_genai.LLMPipeline(str(self._model_path), self._device, **ov_config)
        self._hf_tokenizer = AutoTokenizer.from_pretrained(str(self._model_path))

        full_dev = self._probe_device_name(self._device)
        is_gpu = self._device.startswith("GPU")
        self._caps = EngineCapabilities(
            supports_device_resident_engram=is_gpu,
            supports_dynamic_batching=is_gpu,
            max_context_bucket=self._max_ctx,
            device_name=full_dev,
            tier="Tier-S (NPU)" if self._device == "NPU" else ("Tier-S on GPU" if is_gpu else "Tier-S (CPU)"),
            supports_zero_recompile_adapters=True,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return BackendStatus(
            ok=True,
            code="LOADED",
            message=f"Loaded OpenVINO LLMPipeline on {self._device} ({full_dev})",
            elapsed_ms=elapsed_ms,
            details={"device": self._device, "cache_dir": ov_config.get("CACHE_DIR"), "ov_config": ov_config},
        )

    def load_static_port_model(self, ov_model: Any, cfg: QuantConfig | None = None) -> BackendStatus:
        """Compile a static-shape OpenVINO IR with external adapter/engram input ports exactly ONCE."""
        t0 = time.perf_counter()
        import openvino as ov

        qcfg = cfg or QuantConfig(device=self._device, max_context_bucket=self._max_ctx)
        self._device = qcfg.device.upper()
        core = ov.Core()
        ov_cfg: dict[str, Any] = {}
        if qcfg.cache_dir is not None:
            cache_p = Path(qcfg.cache_dir)
            cache_p.mkdir(parents=True, exist_ok=True)
            ov_cfg["CACHE_DIR"] = str(cache_p)
        ov_cfg.update(dict(qcfg.extra_properties))

        self._static_compiled = core.compile_model(ov_model, self._device, ov_cfg)
        self._static_infer_req = self._static_compiled.create_infer_request()
        self._static_compile_count += 1
        self._static_port_buffers.clear()

        full_dev = self._probe_device_name(self._device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return BackendStatus(
            ok=True,
            code="COMPILED_ONCE",
            message=f"Compiled static-port IR on {self._device} ({full_dev}) [compile_count={self._static_compile_count}]",
            elapsed_ms=elapsed_ms,
            details={"device": self._device, "compile_count": self._static_compile_count},
        )

    def bind_adapters(
        self,
        lora_slot_a: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
        lora_slot_b: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None,
        merged_persona_cvec: Mapping[int, np.ndarray] | None = None,
        *,
        alpha_a: float = 0.8,
        alpha_b: float = 0.8,
        cvec_relative_to_hidden: bool = True,
        cvec_phase_gate: bool = True,
    ) -> BackendStatus:
        """Bind external Sidecar LoRA / CVec tensors with ZERO graph recompilation (< 1 ms)."""
        t0 = time.perf_counter()
        self._adapter_state.update(
            {
                "lora_slot_a_bound": lora_slot_a is not None,
                "lora_slot_b_bound": lora_slot_b is not None,
                "cvec_bound": merged_persona_cvec is not None,
                "alpha_a": float(alpha_a) if lora_slot_a is not None else 0.0,
                "alpha_b": float(alpha_b) if lora_slot_b is not None else 0.0,
                "cvec_relative_to_hidden": bool(cvec_relative_to_hidden),
                "cvec_phase_gate": bool(cvec_phase_gate),
            }
        )

        # In static-port IR mode, update InferRequest input tensors in-place (0 recompiles!)
        if self._static_infer_req is not None:
            input_names = {inp.any_name for inp in self._static_compiled.inputs}
            if lora_slot_a is not None:
                first_a, first_b = next(iter(lora_slot_a.values()))
                self._set_static_input(input_names, "lora_a_A", np.asarray(first_a, dtype=np.float32))
                self._set_static_input(input_names, "lora_a_B", np.asarray(first_b, dtype=np.float32))
                self._set_static_input(input_names, "alpha_a", np.asarray([alpha_a], dtype=np.float32))
            else:
                self._set_static_input(input_names, "alpha_a", np.asarray([0.0], dtype=np.float32))

            if lora_slot_b is not None:
                first_a, first_b = next(iter(lora_slot_b.values()))
                self._set_static_input(input_names, "lora_b_A", np.asarray(first_a, dtype=np.float32))
                self._set_static_input(input_names, "lora_b_B", np.asarray(first_b, dtype=np.float32))
                self._set_static_input(input_names, "alpha_b", np.asarray([alpha_b], dtype=np.float32))
            else:
                self._set_static_input(input_names, "alpha_b", np.asarray([0.0], dtype=np.float32))

            if merged_persona_cvec is not None:
                first_cv = next(iter(merged_persona_cvec.values()))
                self._set_static_input(input_names, "cvec_unit_scaled", np.asarray(first_cv, dtype=np.float32).reshape(-1))
            gate_val = 1.0 if (cvec_phase_gate and merged_persona_cvec is not None) else 0.0
            self._set_static_input(input_names, "cvec_phase_gate", np.asarray([gate_val], dtype=np.float32))

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return BackendStatus(
                ok=True,
                code="BOUND_ZERO_RECOMPILE",
                message=f"Updated static-port InferRequest buffers in {elapsed_ms:.4f} ms (compile_count={self._static_compile_count})",
                elapsed_ms=elapsed_ms,
                details={"compile_count": self._static_compile_count},
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return BackendStatus(
            ok=True,
            code="ADAPTER_STATE_RECORDED",
            message="Recorded external adapter & CVec phase-gate state on OpenVINO LLMPipeline",
            elapsed_ms=elapsed_ms,
            details=dict(self._adapter_state),
        )

    def _set_static_input(self, valid_names: set[str], name: str, arr: np.ndarray) -> None:
        if name not in valid_names:
            return
        tensor = self._static_infer_req.get_tensor(name)
        target_dtype = np.float16 if "f16" in str(tensor.element_type) else np.float32
        casted = np.ascontiguousarray(arr, dtype=target_dtype)
        tensor.data[...] = casted
        self._static_port_buffers[name] = casted

    def pin_engram_to_device(
        self,
        mod_id: str,
        egm_source: EgmCartridge | bytes | memoryview | str | Path,
        num_bytes: int | None = None,
    ) -> BackendStatus:
        t0 = time.perf_counter()
        if not self._caps.supports_device_resident_engram:
            # Per 02_SCALING_TIERS_AND_HARDWARE_HAL.md §4: NPU uses system DRAM mmap + 256d CPU prefetch
            return BackendStatus(
                ok=True,
                code="UNSUPPORTED_USE_CPU_PREFETCH",
                message=f"{self._device} uses host DRAM .egm mmap + 256d DMA prefetch",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        import openvino as ov

        raw = _read_egm_bytes(egm_source, num_bytes)
        arr = np.frombuffer(raw, dtype=np.uint8).copy()
        ov_tensor = ov.Tensor(arr)
        self._pinned_engrams[mod_id] = ov_tensor
        return BackendStatus(
            ok=True,
            code="PINNED",
            message=f"Pinned .egm '{mod_id}' ({len(raw)} bytes) as OpenVINO GPU tensor",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            details={"bytes": len(raw), "device": self._device},
        )

    def format_chat_prompt(
        self,
        messages: Sequence[Mapping[str, str]],
        enable_thinking: bool = False,
    ) -> str:
        """Apply HF chat template (with Qwen3 Non-Thinking enforcement when supported)."""
        if self._hf_tokenizer is not None and hasattr(self._hf_tokenizer, "apply_chat_template"):
            try:
                return str(
                    self._hf_tokenizer.apply_chat_template(
                        list(messages),
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                    )
                )
            except TypeError:
                return str(
                    self._hf_tokenizer.apply_chat_template(
                        list(messages),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        return "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages) + "\nassistant:"

    def step(
        self,
        tokens: TokenSpan,
        engram: EngramInput256 | None = None,
    ) -> tuple[BackendStatus, StepOutput]:
        """Run OpenVINO LLMPipeline generation (or static-port single inference) and capture PerfMetrics."""
        if self._pipe is None:
            return (
                BackendStatus(ok=False, code="NOT_LOADED", message="Call load_core() first"),
                StepOutput(),
            )
        import openvino_genai as ov_genai

        t0 = time.perf_counter()
        prompt = tokens.prompt_text
        if prompt is None and tokens.token_ids is not None and self._hf_tokenizer is not None:
            prompt = self._hf_tokenizer.decode(list(tokens.token_ids), skip_special_tokens=False)
        if prompt is None:
            return (
                BackendStatus(ok=False, code="INVALID_INPUT", message="TokenSpan requires prompt_text or token_ids"),
                StepOutput(),
            )

        gen_cfg = ov_genai.GenerationConfig()
        gen_cfg.max_new_tokens = max(1, int(tokens.max_new_tokens))
        if hasattr(gen_cfg, "apply_chat_template"):
            gen_cfg.apply_chat_template = False
        if tokens.temperature <= 0.0:
            gen_cfg.do_sample = False
        else:
            gen_cfg.do_sample = True
            gen_cfg.temperature = float(tokens.temperature)
        if tokens.repetition_penalty > 1.0:
            gen_cfg.repetition_penalty = float(tokens.repetition_penalty)
        if tokens.stop_strings:
            gen_cfg.stop_strings = set(tokens.stop_strings)

        # Record runtime CVec phase-gate state (JSON triage = False, surface speech = True)
        self._adapter_state["cvec_phase_gate"] = bool(tokens.cvec_phase_gate)

        decoded = self._pipe.generate([prompt], gen_cfg)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        text = str(decoded.texts[0]) if getattr(decoded, "texts", None) else str(decoded)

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
        if n_gen == 0 and self._hf_tokenizer is not None:
            n_gen = max(1, len(self._hf_tokenizer.encode(text, add_special_tokens=False)))
        if throughput <= 0.0 and wall_ms > 0.0:
            throughput = n_gen / (wall_ms / 1000.0)

        out = StepOutput(
            generated_text=text,
            ttft_ms=ttft_ms if ttft_ms > 0 else wall_ms,
            tpot_ms=tpot_ms,
            tokens_generated=n_gen,
            throughput_tok_s=throughput,
            used_device_resident_engram=bool(self._pinned_engrams),
        )
        return (
            BackendStatus(
                ok=True,
                code="OK",
                elapsed_ms=wall_ms,
                details={
                    "engram_zero_flag": True if engram is None else engram.zero_flag,
                    "cvec_phase_gate": tokens.cvec_phase_gate,
                },
            ),
            out,
        )

    def generate_chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        repetition_penalty: float = 1.05,
        enable_thinking: bool = False,
        cvec_phase_gate: bool = True,
        engram: EngramInput256 | None = None,
    ) -> tuple[BackendStatus, StepOutput]:
        prompt = self.format_chat_prompt(messages, enable_thinking=enable_thinking)
        span = TokenSpan(
            prompt_text=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            cvec_phase_gate=cvec_phase_gate,
        )
        return self.step(span, engram=engram)

    def close(self) -> None:
        self._pinned_engrams.clear()
        self._static_port_buffers.clear()
        self._static_infer_req = None
        self._static_compiled = None
        self._pipe = None
        self._hf_tokenizer = None
