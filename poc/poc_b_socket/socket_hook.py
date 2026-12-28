"""Backbone-agnostic 256d Engram Socket + Null-Safe Gate + Zero-Recompile Mod Ports.

Implements:
- 01_MEMORY_AND_ENGRAM_SPEC.md §3.3: 3-stage Null-Safe Zero Gate (FP32/FP16 protected)
- 02_NPU_CORE_AND_LANGUAGE_MOD_SPEC.md §4 & §5:
    * Hook-1 (~1/6 depth, Lexical [0:128] focus) & Hook-2 (~3/5 depth, Relational [128:256] focus)
    * Zero-Recompile Sidecar LoRA Port (Top 4 layers, r=16, max 2 exclusive slots:
      Slot-A 'base_lang' e.g. ja_natural.aimod + Slot-B 'domain')
    * Norm-Clamped Persona / Anti-Qwenese Control Vector Port
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone_profiles import BackboneProfile, resolve_profile_from_config

D_ENGRAM = 256
SIDECAR_RANK = 16


def discover_decoder_layers(backbone: nn.Module) -> nn.ModuleList:
    """Locate the decoder block ModuleList across Gemma, Llama, SmolLM, Qwen, or custom models."""
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("layers",),
    ]
    for path in candidates:
        cur: object = backbone
        ok = True
        for attr in path:
            if hasattr(cur, attr):
                cur = getattr(cur, attr)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise ValueError(
        f"Could not auto-discover decoder ModuleList on {type(backbone).__name__}. "
        "Expected model.layers, transformer.h, or layers."
    )


class EngramNullSafeSocket(nn.Module):
    """Universal 256d Memory Socket with ReLU Threshold Null-Safe Gate (Stage 3 Gate).

    Equation:
        v_t = W_proj(e_t)
        g_t = ReLU(sigmoid(w_g^T h_t + u_g^T e_t + b_g) - tau) * (~zero_mask_t)
        h_t <- h_t + g_t * v_t

    When zero_mask is True for the whole batch/step, returns h unchanged (0-ULP exact).
    When sigmoid(...) <= tau, ReLU clamps g_t to exact 0.0.
    """

    def __init__(
        self,
        d_model: int,
        d_engram: int = D_ENGRAM,
        d_gate: int = 64,
        tau: float = 0.15,
        role: str = "lexical",
    ) -> None:
        super().__init__()
        if not (0.0 < tau < 0.9):
            raise ValueError(f"tau must be in (0, 0.9), got {tau}")
        self.d_model = d_model
        self.d_engram = d_engram
        self.d_gate = d_gate
        self.tau = float(tau)
        self.role = role

        self.w_proj = nn.Linear(d_engram, d_model, bias=False)
        # Bilinear Context-Key Alignment Gate: prevents additive XOR collapse on distractors!
        self.gate_q = nn.Linear(d_model, d_gate, bias=False)
        self.gate_k = nn.Linear(d_engram, d_gate, bias=False)
        self.gate_temp = nn.Parameter(torch.tensor(4.0))
        self.gate_bias = nn.Parameter(torch.tensor(0.0))

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.normal_(self.w_proj.weight, mean=0.0, std=0.02)
        if self.role == "lexical":
            with torch.no_grad():
                self.w_proj.weight[:, 128:] *= 0.25
        elif self.role == "relational":
            with torch.no_grad():
                self.w_proj.weight[:, :128] *= 0.25

        nn.init.orthogonal_(self.gate_q.weight)
        nn.init.orthogonal_(self.gate_k.weight)
        nn.init.constant_(self.gate_temp, 4.0)
        # Bias 0.0 => sigmoid(0)=0.5 > tau(0.15) so gradients flow cleanly on step 0
        nn.init.zeros_(self.gate_bias)

    def forward(
        self,
        h: torch.Tensor,
        engram_vec: torch.Tensor | None,
        zero_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Inject gated memory into hidden state h: [B, S, d_model].

        Returns (updated_h, active_gate_values).
        """
        if engram_vec is None:
            return h, None
        if zero_mask is not None and bool(torch.all(zero_mask)):
            return h, None

        # Compute bilinear cosine gate in FP32 to protect threshold tau precision
        orig_dtype = h.dtype
        h_f32 = h.float()
        e_f32 = engram_vec.to(device=h.device, dtype=torch.float32)

        q = F.normalize(self.gate_q(h_f32), p=2, dim=-1)  # [B, S, d_gate]
        k = F.normalize(self.gate_k(e_f32), p=2, dim=-1)  # [B, S, d_gate]
        cos_align = (q * k).sum(dim=-1, keepdim=True)     # [B, S, 1] in [-1, 1]

        raw_score = torch.sigmoid(self.gate_temp * cos_align + self.gate_bias)
        gate = F.relu(raw_score - self.tau) / (1.0 - self.tau)

        if zero_mask is not None:
            active_mask = (~zero_mask.to(device=h.device)).unsqueeze(-1).float()
            gate = gate * active_mask

        if not self.training and float(gate.max().item()) == 0.0:
            return h, gate

        v = self.w_proj(e_f32)
        out = h_f32 + gate * v
        return out.to(orig_dtype), gate


class ZeroRecompileSidecarLoRA(nn.Module):
    """Pre-bound external buffer Sidecar LoRA Port (max 2 exclusive slots, r=16).

    Buffers (A, B, alpha) are registered as non-trainable persistent/runtime buffers
    that hot-swap via in-place memcpy (.copy_()) in < 0.1 ms without NPU graph recompile.
    """

    def __init__(self, d_model: int, rank: int = SIDECAR_RANK) -> None:
        super().__init__()
        self.d_model = d_model
        self.rank = rank

        # Slot A: Base Language (e.g., ja_natural.aimod)
        self.register_buffer("slot_a_A", torch.zeros(d_model, rank))
        self.register_buffer("slot_a_B", torch.zeros(rank, d_model))
        self.alpha_a: float = 0.0

        # Slot B: Domain Syntax (e.g., csharp_godot.aimod)
        self.register_buffer("slot_b_A", torch.zeros(d_model, rank))
        self.register_buffer("slot_b_B", torch.zeros(rank, d_model))
        self.alpha_b: float = 0.0

    @torch.no_grad()
    def bind_slot(self, slot_role: str, mat_a: torch.Tensor, mat_b: torch.Tensor, alpha: float = 0.8) -> None:
        if mat_a.shape != (self.d_model, self.rank) or mat_b.shape != (self.rank, self.d_model):
            raise ValueError(f"Expected ({self.d_model},{self.rank}) & ({self.rank},{self.d_model})")
        if slot_role == "base_lang":
            self.slot_a_A.copy_(mat_a.to(self.slot_a_A.device, self.slot_a_A.dtype))
            self.slot_a_B.copy_(mat_b.to(self.slot_a_B.device, self.slot_a_B.dtype))
            self.alpha_a = float(alpha)
        elif slot_role == "domain":
            self.slot_b_A.copy_(mat_a.to(self.slot_b_A.device, self.slot_b_A.dtype))
            self.slot_b_B.copy_(mat_b.to(self.slot_b_B.device, self.slot_b_B.dtype))
            self.alpha_b = float(alpha)
        else:
            raise ValueError(f"Unknown slot_role={slot_role!r}; use 'base_lang' or 'domain'")

    @torch.no_grad()
    def clear_slot(self, slot_role: str | None = None) -> None:
        if slot_role in (None, "base_lang"):
            self.slot_a_A.zero_()
            self.slot_a_B.zero_()
            self.alpha_a = 0.0
        if slot_role in (None, "domain"):
            self.slot_b_A.zero_()
            self.slot_b_B.zero_()
            self.alpha_b = 0.0

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if self.alpha_a == 0.0 and self.alpha_b == 0.0:
            return h  # Exact 0-ULP passthrough when unbound

        orig_dtype = h.dtype
        hf = h.float()
        delta = torch.zeros_like(hf)
        if self.alpha_a != 0.0:
            delta = delta + self.alpha_a * ((hf @ self.slot_a_A.float()) @ self.slot_a_B.float())
        if self.alpha_b != 0.0:
            delta = delta + self.alpha_b * ((hf @ self.slot_b_A.float()) @ self.slot_b_B.float())
        return (hf + delta).to(orig_dtype)


class PersonaControlVectorPort(nn.Module):
    """Norm-clamped linear superposition port for Persona & Anti-Qwenese Control Vectors.

    Stage-3 Real-Model Upgrades:
    - Dynamic hidden-norm-relative mode (`relative_to_hidden=True`, clamped by `max_rel_norm`,
      default 0.12 based on Qwen3-1.7B sweet-spot 0.05..0.08 & collapse >= 0.28 where
      ||h||_2 ~= 1,167..2,536 makes fixed max_l2_norm=2.5 a 0.14% no-op).
    - Explicit `phase_gate` support: when `phase_gate=False` (JSON triage / strict API & code
      identifier emission), bypasses with exact 0-ULP so unconditional constant steering never
      displaces factual .egm token recall.
    """

    def __init__(
        self,
        d_model: int,
        max_l2_norm: float = 2.5,
        max_rel_norm: float = 0.12,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_l2_norm = float(max_l2_norm)
        self.max_rel_norm = float(max_rel_norm)
        self.register_buffer("merged_vec", torch.zeros(d_model))
        self.is_active: bool = False
        self.relative_to_hidden: bool = False

    @torch.no_grad()
    def set_vectors(
        self,
        weighted_vectors: Sequence[tuple[torch.Tensor, float]],
        relative_to_hidden: bool = False,
    ) -> float:
        """Blend multiple persona/language steering vectors with L2 or relative-norm clamping.

        When `relative_to_hidden=True`, weights `beta` represent target fractions of the runtime
        hidden-state L2 norm `||h||_2` (e.g. 0.06), clamped to `self.max_rel_norm`.
        Returns the resulting clamped norm (or clamped relative ratio).
        """
        if not weighted_vectors:
            self.clear()
            return 0.0

        acc = torch.zeros(self.d_model, device=self.merged_vec.device, dtype=torch.float32)
        for vec, beta in weighted_vectors:
            if vec.shape != (self.d_model,):
                raise ValueError(f"Expected ({self.d_model},), got {tuple(vec.shape)}")
            v_f32 = vec.to(acc.device, torch.float32)
            if relative_to_hidden:
                v_norm = float(torch.linalg.vector_norm(v_f32).item())
                if v_norm > 1e-8:
                    v_f32 = v_f32 / v_norm
            acc = acc + float(beta) * v_f32

        norm = float(torch.linalg.vector_norm(acc).item())
        if norm < 1e-8:
            self.clear()
            return 0.0

        cap = self.max_rel_norm if relative_to_hidden else self.max_l2_norm
        if norm > cap:
            acc = acc * (cap / norm)
            norm = cap

        self.merged_vec.copy_(acc.to(self.merged_vec.dtype))
        self.is_active = True
        self.relative_to_hidden = bool(relative_to_hidden)
        return norm

    @torch.no_grad()
    def clear(self) -> None:
        self.merged_vec.zero_()
        self.is_active = False
        self.relative_to_hidden = False

    def forward(self, h: torch.Tensor, phase_gate: bool = True) -> torch.Tensor:
        if (not self.is_active) or (not phase_gate):
            return h  # Exact 0-ULP passthrough
        orig_dtype = h.dtype
        hf = h.float()
        mv = self.merged_vec.float().view(1, 1, -1)
        if self.relative_to_hidden:
            h_norm = torch.linalg.vector_norm(hf, dim=-1, keepdim=True).clamp(min=1e-6)
            return (hf + h_norm * mv).to(orig_dtype)
        return (hf + mv).to(orig_dtype)


class EngramKernelGraft(nn.Module):
    """Non-invasive graft attaching 256d Engram Sockets + Language/Persona Ports to any frozen CausalLM."""

    def __init__(
        self,
        backbone: nn.Module,
        profile: BackboneProfile | None = None,
        tau: float = 0.15,
        sidecar_rank: int = SIDECAR_RANK,
        cvec_max_norm: float = 2.5,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        # Strictly freeze 100% of base backbone weights!
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        self._layers = discover_decoder_layers(self.backbone)
        num_layers = len(self._layers)

        if profile is None:
            d_model = self._infer_d_model()
            profile = resolve_profile_from_config(num_layers=num_layers, d_model=d_model)
        self.profile = profile

        # 1. Trainable 256d Universal Memory Sockets (Hook-1 & Hook-2)
        self.hook1_socket = EngramNullSafeSocket(profile.d_model, D_ENGRAM, tau=tau, role="lexical")
        self.hook2_socket = EngramNullSafeSocket(profile.d_model, D_ENGRAM, tau=tau, role="relational")

        # 2. Zero-Recompile Runtime Mod Ports (Sidecar LoRA & Control Vector)
        self.sidecar_ports = nn.ModuleDict(
            {str(l_idx): ZeroRecompileSidecarLoRA(profile.d_model, rank=sidecar_rank) for l_idx in profile.sidecar_lora_layers}
        )
        self.cvec_ports = nn.ModuleDict(
            {str(l_idx): PersonaControlVectorPort(profile.d_model, max_l2_norm=cvec_max_norm) for l_idx in profile.persona_cvec_layers}
        )

        # Transient per-step state populated during forward()
        self._current_engram: torch.Tensor | None = None
        self._current_zero_mask: torch.Tensor | None = None
        self.cvec_phase_gate: bool = True
        self._current_cvec_phase_gate: bool = True
        self.last_hook1_gate: torch.Tensor | None = None
        self.last_hook2_gate: torch.Tensor | None = None
        self._hook_handles: list[torch.utils.hooks.RemovableHandle] = []

        self._register_hooks()

    def _infer_d_model(self) -> int:
        if hasattr(self.backbone, "config") and hasattr(self.backbone.config, "hidden_size"):
            return int(self.backbone.config.hidden_size)
        for p in self._layers[0].parameters():
            if p.ndim >= 1:
                return int(p.shape[-1])
        raise ValueError("Unable to infer d_model from backbone")

    def _register_hooks(self) -> None:
        all_target_layers = sorted(
            set(
                [self.profile.hook1_layer, self.profile.hook2_layer]
                + list(self.profile.sidecar_lora_layers)
                + list(self.profile.persona_cvec_layers)
            )
        )
        for l_idx in all_target_layers:
            handle = self._layers[l_idx].register_forward_hook(self._make_layer_hook(l_idx))
            self._hook_handles.append(handle)

    def _make_layer_hook(self, layer_idx: int):
        key = str(layer_idx)

        def _hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor | tuple):
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            modified = False

            if layer_idx == self.profile.hook1_layer:
                h_new, g1 = self.hook1_socket(h, self._current_engram, self._current_zero_mask)
                self.last_hook1_gate = g1
                if h_new is not h:
                    h = h_new
                    modified = True

            if layer_idx == self.profile.hook2_layer:
                h_new, g2 = self.hook2_socket(h, self._current_engram, self._current_zero_mask)
                self.last_hook2_gate = g2
                if h_new is not h:
                    h = h_new
                    modified = True

            if key in self.cvec_ports:
                h_new = self.cvec_ports[key](h, phase_gate=self._current_cvec_phase_gate)
                if h_new is not h:
                    h = h_new
                    modified = True

            if key in self.sidecar_ports:
                h_new = self.sidecar_ports[key](h)
                if h_new is not h:
                    h = h_new
                    modified = True

            if not modified:
                return output
            if is_tuple:
                return (h,) + output[1:]
            return h

        return _hook

    def trainable_socket_parameters(self) -> list[nn.Parameter]:
        """Return ONLY the ~1-3M socket parameters (backbone remains 100% frozen)."""
        return list(self.hook1_socket.parameters()) + list(self.hook2_socket.parameters())

    def bind_language_lora(
        self,
        slot_role: str,
        layer_matrices: dict[int, tuple[torch.Tensor, torch.Tensor]],
        alpha: float = 0.8,
    ) -> None:
        """Hot-swap language/domain Sidecar LoRA buffers in < 1 ms without graph recompile."""
        for l_idx, (mat_a, mat_b) in layer_matrices.items():
            key = str(l_idx)
            if key in self.sidecar_ports:
                self.sidecar_ports[key].bind_slot(slot_role, mat_a, mat_b, alpha=alpha)

    def clear_language_lora(self, slot_role: str | None = None) -> None:
        for port in self.sidecar_ports.values():
            port.clear_slot(slot_role)

    def set_persona_control_vectors(
        self,
        layer_weighted_vectors: dict[int, Sequence[tuple[torch.Tensor, float]]],
        relative_to_hidden: bool = False,
    ) -> None:
        """Apply/blend persona or anti-Qwenese steering vectors across upper-mid layers."""
        for l_idx, vecs in layer_weighted_vectors.items():
            key = str(l_idx)
            if key in self.cvec_ports:
                self.cvec_ports[key].set_vectors(vecs, relative_to_hidden=relative_to_hidden)

    def set_cvec_phase_gate(self, enabled: bool) -> None:
        """Enable CVec for surface persona speech; set False (0-ULP bypass) for JSON/API/code phases."""
        self.cvec_phase_gate = bool(enabled)

    def clear_persona_control_vectors(self) -> None:
        for port in self.cvec_ports.values():
            port.clear()
        self.cvec_phase_gate = True

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def forward(
        self,
        input_ids: torch.Tensor,
        engram_vecs: torch.Tensor | None = None,
        zero_mask: torch.Tensor | None = None,
        cvec_phase_gate: bool | None = None,
        **kwargs,
    ):
        """Run backbone forward pass with optional [B, S, 256] Engram stream injected."""
        self._current_engram = engram_vecs
        self._current_zero_mask = zero_mask
        self._current_cvec_phase_gate = self.cvec_phase_gate if cvec_phase_gate is None else bool(cvec_phase_gate)
        self.last_hook1_gate = None
        self.last_hook2_gate = None
        try:
            return self.backbone(input_ids=input_ids, **kwargs)
        finally:
            self._current_engram = None
            self._current_zero_mask = None
            self._current_cvec_phase_gate = self.cvec_phase_gate
