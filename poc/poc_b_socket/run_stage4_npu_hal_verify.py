"""Stage-4 Verification Harness: Intel AI Boost NPU OpenVINO HAL & Static External Ports.

Implements Track 4-A and Track 4-B verification:
- --self-check       : Fast (< 10 s) CI regression suite verifying IEngineBackend 4-method HAL,
                       "One Cartridge, Any Engine Tier" zero-conversion .aimod mounting across
                       PyTorchGraftBackend & OpenVINOEngineBackend, zero-recompile static-port IR,
                       and DirectHALCoreAdapter CVec phase-gate routing.
- --mode static-ports: Track 4-B silicon proof on real Intel AI Boost NPU (and Arc GPU reference)
                       with Qwen3-1.7B dimensions (d_model=2048, d_engram=256, d_gate=64, r=16):
                       single compile_model(), 0 recompiles across 7 hot-swap states, < 1 ms swap,
                       and FP16-safe relative ||h||_2 CVec + phase_gate 0-ULP bypass verification.
- --mode bench-llm   : Track 4-A-2 clean subprocess-isolated footprint (Working Set / Private RAM),
                       Cold vs Warm NPU blob load time, TTFT & tok/s comparison (NPU vs GPU INT4).
- --mode eval-npu    : Track 4-A-3 direct zero-HTTP HostRouterFSM on Intel AI Boost NPU running
                       Canary SDK (12 queries) & self_specs.aimod (8 queries, spec_01..spec_08).
- --mode all         : Run static-ports + bench-llm + eval-npu sequentially and emit JSON summary.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import build_canary_aimod, generate_canary_sdk_items
from ek_core.aimod_loader import AimodLoader, ProfileConfig
from ek_core.ek_compile_fast import HashedCharNgramEncoder256, compile_aimod_fast
from ek_core.engine_hal import (
    EngramInput256,
    IEngineBackend,
    OpenVINOEngineBackend,
    PyTorchGraftBackend,
    QuantConfig,
    TokenSpan,
)
from poc_a_router.agent_matcher import AgentCardMatcher, RoutingPolicyProfile
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
from poc_a_router.host_fsm import ActionType, DelegationWorkerResponse, HostRouterFSM
from poc_a_router.openai_core_adapter import contains_prompt_echo
from poc_b_socket.run_stage3_sidecar_and_cvec import find_qwenese_chars
from poc_b_socket.socket_hook import D_ENGRAM, SIDECAR_RANK, EngramKernelGraft

DEFAULT_OV_MODEL_DIR = POC_ROOT / ".cache" / "ov_models" / "qwen3-1.7b-int4-ov"
DEFAULT_OV_CACHE_DIR = POC_ROOT / ".cache" / "ov_cache"
DEFAULT_RESULTS_DIR = POC_ROOT / ".cache" / "stage4_results"

SELF_SPECS_QUERIES: list[tuple[str, str, list[list[str]]]] = [
    (
        "spec_01",
        ".egm バイナリの magic と SLOT_SIZE（何bytesか）を教えてください。",
        [["EGM1"], ["264"]],
    ),
    (
        "spec_02",
        "EK-1.5B の Hook-1 と Hook-2 はそれぞれ第何層で、Engram次元数はいくつですか？",
        [["4", "Layer 4"], ["14", "Layer 14"], ["256"]],
    ),
    (
        "spec_03",
        "IEngineBackend の4メソッド名をすべて挙げてください。",
        [["load_core"], ["bind_adapters"], ["pin_engram_to_device"], ["step"]],
    ),
    (
        "spec_04",
        "純粋データ分離において .aimod パッケージ内に混入が禁止されている拡張子の例を挙げてください。",
        [[".dll", "dll"], [".so", "so", ".exe", "exe", ".ps1", ".pyd", ".bat"]],
    ),
    (
        "spec_05",
        "99_user_crystallized.aimod の役割は何ですか？",
        [["99_user_crystallized", "オーバーレイ", "結晶化", "キャッシュ", "委任"]],
    ),
    (
        "spec_06",
        "Tier 3 外部クラウド委任時の PII 保護の仕組みを教えてください。",
        [
            ["PII", "個人識別情報", "スクラブ", "マスク", "マスキング", "秘密鍵", "自動置換", "REDACTED", "Tier3PIIScrubber"],
            ["復元", "逆置換", "非可逆", "ローカルパス", "ローカルユーザーパス", "不可逆", "マスキング", "自動マスク"],
        ],
    ),
    (
        "spec_07",
        "Sidecar LoRA のランク・対象層・最大同時スロット数・切替目標時間を教えてください。",
        [["16"], ["2スロット", "2 スロット", "最大 2", "最大2", "最大同時スロット数は 2", "最大同時スロット数は2", "Slot-A"], ["1 ms", "1ms", "終盤", "20", "23", "4層"]],
    ),
    (
        "spec_08",
        "EK-Bench-Mini の総問題数と4つの評価カテゴリを教えてください。",
        [["250"], ["無知", "Abstention", "Mod", "Null-Safe", "ペルソナ", "口調"]],
    ),
]


def _check_required_groups(text: str, groups: list[list[str]]) -> tuple[bool, list[str]]:
    low = text.lower()
    missing: list[str] = []
    for alts in groups:
        if not any(a.lower() in low for a in alts):
            missing.append("/".join(alts))
    return (len(missing) == 0), missing


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024.0 * 1024.0)


def _proc_mem_mb() -> dict[str, float]:
    p = psutil.Process(os.getpid())
    mi = p.memory_info()
    out = {
        "working_set_mb": mi.rss / (1024.0 * 1024.0),
        "private_mb": getattr(mi, "private", mi.vms) / (1024.0 * 1024.0),
    }
    try:
        mfi = p.memory_full_info()
        out["uss_mb"] = mfi.uss / (1024.0 * 1024.0)
    except Exception:
        out["uss_mb"] = out["private_mb"]
    return out


# =============================================================================
# Track 4-B: Static-Shape NPU External Port Block (FP16-safe for Intel AI Boost)
# =============================================================================


class StaticNpuExternalPortsBlock(nn.Module):
    """Qwen3-1.7B-dimension static-shape decoder block + 3 zero-recompile external ports.

    External runtime input ports (updated per InferRequest with ZERO graph recompilation):
      1) EngramNullSafeSocket: engram_vec [1, S, 256], engram_active_mask [1, S, 1]
      2) ZeroRecompileSidecarLoRA (2 slots, r=16): lora_a_A/B, alpha_a, lora_b_A/B, alpha_b
      3) Stage-3 Phase-Gated Relative CVec: cvec_unit_scaled [d_model], cvec_phase_gate [1]

    FP16-Safety Note for Intel AI Boost NPU:
      Real Qwen3-1.7B hidden states reach ||h||_2 ~= 1,811 (sum(h^2) ~= 3.28e6 > FP16 max 65504).
      Using scaled RMS computation `sqrt(mean((h * s)^2) + eps) * (sqrt(d_model) / s)` keeps every
      intermediate reduction inside [0, 100], completely preventing FP16 overflow on NPU silicon.
    """

    def __init__(
        self,
        d_model: int = 2048,
        d_engram: int = D_ENGRAM,
        d_gate: int = 64,
        rank: int = SIDECAR_RANK,
        tau: float = 0.15,
        ffn_hidden: int = 1024,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_engram = d_engram
        self.d_gate = d_gate
        self.rank = rank
        self.tau = float(tau)
        self.inv_one_minus_tau = 1.0 / (1.0 - self.tau)
        self.sqrt_d_model = math.sqrt(float(d_model))

        # Frozen decoder residual block weights (RMSNorm + lightweight gated MLP proxy)
        self.norm_weight = nn.Parameter(torch.ones(d_model))
        self.w_in = nn.Linear(d_model, ffn_hidden, bias=False)
        self.w_out = nn.Linear(ffn_hidden, d_model, bias=False)

        # Port 1: EngramNullSafeSocket frozen grafted projection & bilinear cosine gate
        self.w_proj = nn.Linear(d_engram, d_model, bias=False)
        self.gate_q = nn.Linear(d_model, d_gate, bias=False)
        self.gate_k = nn.Linear(d_engram, d_gate, bias=False)
        self.gate_temp = nn.Parameter(torch.tensor(4.0))
        self.gate_bias = nn.Parameter(torch.tensor(0.25))

        self._init_weights()
        for p in self.parameters():
            p.requires_grad_(False)

    def _init_weights(self) -> None:
        g = torch.Generator().manual_seed(42)
        with torch.no_grad():
            self.w_in.weight.normal_(0.0, 0.02, generator=g)
            self.w_out.weight.normal_(0.0, 0.02, generator=g)
            self.w_proj.weight.normal_(0.0, 0.05, generator=g)
            self.gate_q.weight.normal_(0.0, 1.0 / math.sqrt(self.d_model), generator=g)
            self.gate_k.weight.normal_(0.0, 1.0 / math.sqrt(self.d_engram), generator=g)

    @staticmethod
    def _fp16_safe_rms(x: torch.Tensor, downscale: float = 1.0 / 64.0) -> torch.Tensor:
        xs = x * downscale
        return torch.sqrt(torch.mean(xs * xs, dim=-1, keepdim=True) + 1e-8) * (1.0 / downscale)

    @staticmethod
    def _fp16_safe_l2_normalize(x: torch.Tensor, dim_size: int) -> torch.Tensor:
        rms = StaticNpuExternalPortsBlock._fp16_safe_rms(x, downscale=1.0 / 32.0)
        norm = rms * math.sqrt(float(dim_size))
        return x / torch.clamp(norm, min=1e-4)

    def forward(
        self,
        h_in: torch.Tensor,               # [1, S, d_model]
        engram_vec: torch.Tensor,         # [1, S, 256]
        engram_active_mask: torch.Tensor, # [1, S, 1]  (0.0=zero_mask, 1.0=active)
        lora_a_A: torch.Tensor,           # [d_model, r]
        lora_a_B: torch.Tensor,           # [r, d_model]
        alpha_a: torch.Tensor,            # [1]
        lora_b_A: torch.Tensor,           # [d_model, r]
        lora_b_B: torch.Tensor,           # [r, d_model]
        alpha_b: torch.Tensor,            # [1]
        cvec_unit_scaled: torch.Tensor,   # [d_model] (unit vector * rel_beta <= 0.12)
        cvec_phase_gate: torch.Tensor,    # [1] (0.0=API/JSON bypass, 1.0=surface speech)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 0. Frozen decoder block transform (FP16-safe RMSNorm + residual projection)
        rms = self._fp16_safe_rms(h_in)
        h_normed = (h_in / torch.clamp(rms, min=1e-4)) * self.norm_weight
        h = h_in + self.w_out(F.silu(self.w_in(h_normed)))

        # 1. EngramNullSafeSocket (bilinear cosine alignment + ReLU threshold tau + zero_mask)
        q = self._fp16_safe_l2_normalize(self.gate_q(h), self.d_gate)
        k = self._fp16_safe_l2_normalize(self.gate_k(engram_vec), self.d_gate)
        cos_align = torch.sum(q * k, dim=-1, keepdim=True)
        raw_score = torch.sigmoid(self.gate_temp * cos_align + self.gate_bias)
        gate = F.relu(raw_score - self.tau) * self.inv_one_minus_tau * engram_active_mask
        h = h + gate * self.w_proj(engram_vec)

        # 2. Stage-3 Phase-Gated Relative-Norm PersonaControlVectorPort
        h_l2 = self._fp16_safe_rms(h) * self.sqrt_d_model
        cvec_delta = (cvec_phase_gate * h_l2) * cvec_unit_scaled.view(1, 1, -1)
        h = h + cvec_delta

        # 3. Zero-Recompile 2-Slot Sidecar LoRA Port (Slot-A base_lang + Slot-B domain)
        delta_a = alpha_a * torch.matmul(torch.matmul(h, lora_a_A), lora_a_B)
        delta_b = alpha_b * torch.matmul(torch.matmul(h, lora_b_A), lora_b_B)
        h_out = h + delta_a + delta_b
        return h_out, gate


def _build_static_ov_model(
    block: StaticNpuExternalPortsBlock,
    seq_bucket: int = 16,
) -> tuple[Any, dict[str, tuple[int, ...]]]:
    """Construct the exact static-shape OpenVINO IR graph via opset13 (zero torch.jit dependency)."""
    import openvino as ov
    import openvino.opset13 as ops

    d = block.d_model
    r = block.rank
    d_eng = block.d_engram
    d_gate = block.d_gate
    shapes: dict[str, tuple[int, ...]] = {
        "h_in": (1, seq_bucket, d),
        "engram_vec": (1, seq_bucket, d_eng),
        "engram_active_mask": (1, seq_bucket, 1),
        "lora_a_A": (d, r),
        "lora_a_B": (r, d),
        "alpha_a": (1,),
        "lora_b_A": (d, r),
        "lora_b_B": (r, d),
        "alpha_b": (1,),
        "cvec_unit_scaled": (d,),
        "cvec_phase_gate": (1,),
    }

    params = {
        name: ops.parameter(list(sh), np.float32, name=name)
        for name, sh in shapes.items()
    }
    for name, p in params.items():
        p.get_output_tensor(0).set_names({name})

    def _const(val: np.ndarray | float) -> Any:
        return ops.constant(np.asarray(val, dtype=np.float32))

    def _fp16_safe_rms(x: Any, downscale: float = 1.0 / 64.0) -> Any:
        xs = ops.multiply(x, _const(downscale))
        sq = ops.multiply(xs, xs)
        mean_sq = ops.reduce_mean(sq, ops.constant(np.array([-1], dtype=np.int64)), keep_dims=True)
        return ops.multiply(ops.sqrt(ops.add(mean_sq, _const(1e-8))), _const(1.0 / downscale))

    def _fp16_safe_l2_normalize(x: Any, dim_size: int) -> Any:
        rms = _fp16_safe_rms(x, downscale=1.0 / 32.0)
        norm = ops.multiply(rms, _const(math.sqrt(float(dim_size))))
        safe_norm = ops.maximum(norm, _const(1e-4))
        return ops.divide(x, safe_norm)

    # Extract frozen weights from PyTorch reference block (transposed for x @ W^T)
    norm_w = _const(block.norm_weight.detach().cpu().numpy())
    w_in_t = _const(block.w_in.weight.detach().cpu().numpy().T)
    w_out_t = _const(block.w_out.weight.detach().cpu().numpy().T)
    w_proj_t = _const(block.w_proj.weight.detach().cpu().numpy().T)
    gate_q_t = _const(block.gate_q.weight.detach().cpu().numpy().T)
    gate_k_t = _const(block.gate_k.weight.detach().cpu().numpy().T)
    gate_temp = _const(block.gate_temp.detach().cpu().numpy())
    gate_bias = _const(block.gate_bias.detach().cpu().numpy())

    # 0. Frozen decoder block transform (FP16-safe RMSNorm + SwiGLU-style SiLU residual MLP)
    h_in = params["h_in"]
    rms_in = ops.maximum(_fp16_safe_rms(h_in), _const(1e-4))
    h_normed = ops.multiply(ops.divide(h_in, rms_in), norm_w)
    ffn_mid = ops.swish(ops.matmul(h_normed, w_in_t, transpose_a=False, transpose_b=False))
    h = ops.add(h_in, ops.matmul(ffn_mid, w_out_t, transpose_a=False, transpose_b=False))

    # 1. Port 1: EngramNullSafeSocket (bilinear cosine alignment + ReLU threshold tau + zero_mask)
    e_vec = params["engram_vec"]
    q = _fp16_safe_l2_normalize(ops.matmul(h, gate_q_t, transpose_a=False, transpose_b=False), d_gate)
    k = _fp16_safe_l2_normalize(ops.matmul(e_vec, gate_k_t, transpose_a=False, transpose_b=False), d_gate)
    cos_align = ops.reduce_sum(ops.multiply(q, k), ops.constant(np.array([-1], dtype=np.int64)), keep_dims=True)
    raw_score = ops.sigmoid(ops.add(ops.multiply(gate_temp, cos_align), gate_bias))
    gate_relu = ops.relu(ops.subtract(raw_score, _const(block.tau)))
    gate = ops.multiply(ops.multiply(gate_relu, _const(block.inv_one_minus_tau)), params["engram_active_mask"])
    v_proj = ops.matmul(e_vec, w_proj_t, transpose_a=False, transpose_b=False)
    h = ops.add(h, ops.multiply(gate, v_proj))

    # 2. Port 2: Stage-3 Phase-Gated Relative-Norm PersonaControlVectorPort
    h_l2 = ops.multiply(_fp16_safe_rms(h), _const(block.sqrt_d_model))
    cvec_reshaped = ops.reshape(params["cvec_unit_scaled"], ops.constant(np.array([1, 1, d], dtype=np.int64)), False)
    cvec_scale = ops.multiply(params["cvec_phase_gate"], h_l2)
    h = ops.add(h, ops.multiply(cvec_scale, cvec_reshaped))

    # 3. Port 3: Zero-Recompile 2-Slot Sidecar LoRA Port (Slot-A base_lang + Slot-B domain)
    delta_a = ops.multiply(
        params["alpha_a"],
        ops.matmul(
            ops.matmul(h, params["lora_a_A"], transpose_a=False, transpose_b=False),
            params["lora_a_B"],
            transpose_a=False,
            transpose_b=False,
        ),
    )
    delta_b = ops.multiply(
        params["alpha_b"],
        ops.matmul(
            ops.matmul(h, params["lora_b_A"], transpose_a=False, transpose_b=False),
            params["lora_b_B"],
            transpose_a=False,
            transpose_b=False,
        ),
    )
    h_out = ops.add(ops.add(h, delta_a), delta_b)

    res_h = ops.result(h_out, name="h_out")
    res_g = ops.result(gate, name="engram_gate")
    res_h.get_output_tensor(0).set_names({"h_out"})
    res_g.get_output_tensor(0).set_names({"engram_gate"})

    ov_model = ov.Model([res_h, res_g], list(params.values()), "engram_kernel_static_ports")
    return ov_model, shapes


def _cos_sim_and_err(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    diff = np.abs(af - bf)
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    cos = float(np.dot(af, bf) / max(1e-12, na * nb))
    rel_l2 = float(np.linalg.norm(af - bf) / max(1e-12, nb))
    return {
        "cosine_sim": cos,
        "max_abs_err": float(diff.max()),
        "mean_abs_err": float(diff.mean()),
        "rel_l2_err": rel_l2,
    }


def run_static_ports_verification(
    device: str = "NPU",
    d_model: int = 2048,
    seq_bucket: int = 16,
    cache_dir: Path | None = None,
    n_iters: int = 20,
    hidden_scale_rms: float = 40.0,  # ||h||_2 ~= 40 * sqrt(2048) ~= 1810 (matches Qwen3-1.7B Stage-3!)
) -> dict[str, Any]:
    """Track 4-B: Verify single-compile, 0-recompile hot-swap of all 3 external ports on silicon."""
    torch.manual_seed(2026)
    block = StaticNpuExternalPortsBlock(
        d_model=d_model,
        d_engram=D_ENGRAM,
        d_gate=64,
        rank=SIDECAR_RANK,
        tau=0.15,
        ffn_hidden=min(1024, d_model),
    )
    ov_model, shapes = _build_static_ov_model(block, seq_bucket=seq_bucket)

    # Clear target static-port cache directory so Cold compile is genuinely Cold
    cold_cache = (cache_dir / f"static_port_{device.lower()}_{d_model}") if cache_dir else None
    if cold_cache is not None and cold_cache.exists():
        for f in cold_cache.glob("*"):
            if f.is_file():
                f.unlink()

    backend = OpenVINOEngineBackend(device=device, max_context_bucket=4096)
    st_cold = backend.load_static_port_model(
        ov_model,
        QuantConfig(device=device, cache_dir=cold_cache),
    )
    assert st_cold.ok and backend.compile_count == 1

    # Optional Warm cache load check (separate temporary backend, does NOT recompile active backend)
    warm_load_ms = None
    if cold_cache is not None:
        b_warm = OpenVINOEngineBackend(device=device, max_context_bucket=4096)
        st_warm = b_warm.load_static_port_model(
            ov_model,
            QuantConfig(device=device, cache_dir=cold_cache),
        )
        warm_load_ms = st_warm.elapsed_ms
        b_warm.close()

    rng = np.random.default_rng(12345)
    # Realistic hidden states matching Qwen3-1.7B Layer 21-25 magnitude (||h||_2 ~= 1,810)
    h_in = (rng.standard_normal(shapes["h_in"]).astype(np.float32)) * hidden_scale_rms
    h_in_l2_mean = float(np.linalg.norm(h_in, axis=-1).mean())

    # Craft a positive-aligned 256d engram vector so cosine gate fires strongly (> 0.5)
    with torch.no_grad():
        h_ref0, _ = block(
            torch.from_numpy(h_in),
            torch.zeros(shapes["engram_vec"]),
            torch.zeros(shapes["engram_active_mask"]),
            torch.zeros(shapes["lora_a_A"]),
            torch.zeros(shapes["lora_a_B"]),
            torch.zeros((1,)),
            torch.zeros(shapes["lora_b_A"]),
            torch.zeros(shapes["lora_b_B"]),
            torch.zeros((1,)),
            torch.zeros(shapes["cvec_unit_scaled"]),
            torch.zeros((1,)),
        )
        q_target = block.gate_q(h_ref0)  # [1, S, 64]
        # Solve minimum-norm e_pos aligning gate_k(e_pos) with q_target
        pinv_k = torch.linalg.pinv(block.gate_k.weight)  # [256, 64]
        e_pos_t = torch.matmul(q_target, pinv_k.T)
        e_pos_t = F.normalize(e_pos_t, dim=-1) * 2.0
    e_pos = e_pos_t.numpy().astype(np.float32)

    lora_a_A = (rng.standard_normal(shapes["lora_a_A"]) * 0.03).astype(np.float32)
    lora_a_B = (rng.standard_normal(shapes["lora_a_B"]) * 0.03).astype(np.float32)
    lora_b_A = (rng.standard_normal(shapes["lora_b_A"]) * 0.03).astype(np.float32)
    lora_b_B = (rng.standard_normal(shapes["lora_b_B"]) * 0.03).astype(np.float32)

    raw_cv = rng.standard_normal(shapes["cvec_unit_scaled"]).astype(np.float32)
    cvec_rel08 = (raw_cv / np.linalg.norm(raw_cv) * 0.08).astype(np.float32)  # Stage-3 sweet spot rel=0.08

    zeros_e = np.zeros(shapes["engram_vec"], dtype=np.float32)
    mask_off = np.zeros(shapes["engram_active_mask"], dtype=np.float32)
    mask_on = np.ones(shapes["engram_active_mask"], dtype=np.float32)
    z_aA = np.zeros(shapes["lora_a_A"], dtype=np.float32)
    z_aB = np.zeros(shapes["lora_a_B"], dtype=np.float32)
    z_bA = np.zeros(shapes["lora_b_A"], dtype=np.float32)
    z_bB = np.zeros(shapes["lora_b_B"], dtype=np.float32)
    z_cv = np.zeros(shapes["cvec_unit_scaled"], dtype=np.float32)

    states: list[dict[str, Any]] = [
        {
            "name": "ALL_OFF",
            "engram_vec": zeros_e,
            "engram_active_mask": mask_off,
            "lora_a": None,
            "alpha_a": 0.0,
            "lora_b": None,
            "alpha_b": 0.0,
            "cvec": None,
            "cvec_phase_gate": False,
        },
        {
            "name": "ENGRAM_ONLY",
            "engram_vec": e_pos,
            "engram_active_mask": mask_on,
            "lora_a": None,
            "alpha_a": 0.0,
            "lora_b": None,
            "alpha_b": 0.0,
            "cvec": None,
            "cvec_phase_gate": False,
        },
        {
            "name": "SIDECAR_SLOT_A",
            "engram_vec": zeros_e,
            "engram_active_mask": mask_off,
            "lora_a": {0: (lora_a_A, lora_a_B)},
            "alpha_a": 0.8,
            "lora_b": None,
            "alpha_b": 0.0,
            "cvec": None,
            "cvec_phase_gate": False,
        },
        {
            "name": "SIDECAR_SLOT_AB",
            "engram_vec": zeros_e,
            "engram_active_mask": mask_off,
            "lora_a": {0: (lora_a_A, lora_a_B)},
            "alpha_a": 0.8,
            "lora_b": {0: (lora_b_A, lora_b_B)},
            "alpha_b": 0.6,
            "cvec": None,
            "cvec_phase_gate": False,
        },
        {
            "name": "ENGRAM_PLUS_SIDECAR_AB",
            "engram_vec": e_pos,
            "engram_active_mask": mask_on,
            "lora_a": {0: (lora_a_A, lora_a_B)},
            "alpha_a": 0.8,
            "lora_b": {0: (lora_b_A, lora_b_B)},
            "alpha_b": 0.6,
            "cvec": None,
            "cvec_phase_gate": False,
        },
        {
            "name": "FULL_SPEECH_ON",
            "engram_vec": e_pos,
            "engram_active_mask": mask_on,
            "lora_a": {0: (lora_a_A, lora_a_B)},
            "alpha_a": 0.8,
            "lora_b": {0: (lora_b_A, lora_b_B)},
            "alpha_b": 0.6,
            "cvec": {0: cvec_rel08},
            "cvec_phase_gate": True,
        },
        {
            "name": "API_JSON_PHASE_BYPASS",
            "engram_vec": e_pos,
            "engram_active_mask": mask_on,
            "lora_a": {0: (lora_a_A, lora_a_B)},
            "alpha_a": 0.8,
            "lora_b": {0: (lora_b_A, lora_b_B)},
            "alpha_b": 0.6,
            "cvec": {0: cvec_rel08},
            "cvec_phase_gate": False,
        },
        {
            "name": "HOT_SWAP_BACK_ALL_OFF",
            "engram_vec": zeros_e,
            "engram_active_mask": mask_off,
            "lora_a": None,
            "alpha_a": 0.0,
            "lora_b": None,
            "alpha_b": 0.0,
            "cvec": None,
            "cvec_phase_gate": False,
        },
    ]

    # Pre-initialize zero buffers once so InferRequest owns valid arrays on all ports
    req = backend._static_infer_req
    valid_names = {inp.any_name for inp in backend._static_compiled.inputs}
    backend._set_static_input(valid_names, "h_in", h_in)
    backend._set_static_input(valid_names, "engram_vec", zeros_e)
    backend._set_static_input(valid_names, "engram_active_mask", mask_off)
    backend._set_static_input(valid_names, "lora_a_A", z_aA)
    backend._set_static_input(valid_names, "lora_a_B", z_aB)
    backend._set_static_input(valid_names, "lora_b_A", z_bA)
    backend._set_static_input(valid_names, "lora_b_B", z_bB)
    backend._set_static_input(valid_names, "cvec_unit_scaled", z_cv)

    # Warmup NPU/device execution pipeline (3 iterations)
    for _ in range(3):
        req.infer()

    state_results: dict[str, Any] = {}
    outputs_by_state: dict[str, np.ndarray] = {}

    for st_cfg in states:
        t_swap0 = time.perf_counter()
        backend._set_static_input(valid_names, "engram_vec", st_cfg["engram_vec"])
        backend._set_static_input(valid_names, "engram_active_mask", st_cfg["engram_active_mask"])
        bind_st = backend.bind_adapters(
            lora_slot_a=st_cfg["lora_a"],
            lora_slot_b=st_cfg["lora_b"],
            merged_persona_cvec=st_cfg["cvec"],
            alpha_a=st_cfg["alpha_a"],
            alpha_b=st_cfg["alpha_b"],
            cvec_relative_to_hidden=True,
            cvec_phase_gate=st_cfg["cvec_phase_gate"],
        )
        swap_ms = (time.perf_counter() - t_swap0) * 1000.0
        assert bind_st.ok and bind_st.code == "BOUND_ZERO_RECOMPILE"
        assert backend.compile_count == 1, "Graph MUST NOT recompile on adapter hot-swap!"

        # Time steady-state device inference
        latencies_ms: list[float] = []
        for _ in range(n_iters):
            ti0 = time.perf_counter()
            req.infer()
            latencies_ms.append((time.perf_counter() - ti0) * 1000.0)

        h_out_ov = np.array(req.get_output_tensor(0).data, dtype=np.float32, copy=True)
        gate_ov = np.array(req.get_output_tensor(1).data, dtype=np.float32, copy=True)
        outputs_by_state[st_cfg["name"]] = h_out_ov

        # PyTorch FP32 reference forward pass
        with torch.no_grad():
            aA_t = torch.from_numpy(st_cfg["lora_a"][0][0]) if st_cfg["lora_a"] else torch.from_numpy(z_aA)
            aB_t = torch.from_numpy(st_cfg["lora_a"][0][1]) if st_cfg["lora_a"] else torch.from_numpy(z_aB)
            bA_t = torch.from_numpy(st_cfg["lora_b"][0][0]) if st_cfg["lora_b"] else torch.from_numpy(z_bA)
            bB_t = torch.from_numpy(st_cfg["lora_b"][0][1]) if st_cfg["lora_b"] else torch.from_numpy(z_bB)
            cv_t = torch.from_numpy(st_cfg["cvec"][0]) if st_cfg["cvec"] else torch.from_numpy(z_cv)
            h_ref, gate_ref = block(
                torch.from_numpy(h_in),
                torch.from_numpy(st_cfg["engram_vec"]),
                torch.from_numpy(st_cfg["engram_active_mask"]),
                aA_t,
                aB_t,
                torch.tensor([st_cfg["alpha_a"]], dtype=torch.float32),
                bA_t,
                bB_t,
                torch.tensor([st_cfg["alpha_b"]], dtype=torch.float32),
                cv_t,
                torch.tensor([1.0 if (st_cfg["cvec_phase_gate"] and st_cfg["cvec"]) else 0.0], dtype=torch.float32),
            )
            h_ref_np = h_ref.numpy()
            gate_ref_np = gate_ref.numpy()

        metrics = _cos_sim_and_err(h_out_ov, h_ref_np)
        state_results[st_cfg["name"]] = {
            "hot_swap_ms": round(swap_ms, 4),
            "infer_median_ms": round(float(np.median(latencies_ms)), 4),
            "infer_mean_ms": round(float(np.mean(latencies_ms)), 4),
            "gate_mean_ov": round(float(gate_ov.mean()), 5),
            "gate_mean_ref": round(float(gate_ref_np.mean()), 5),
            "cosine_sim_vs_fp32": round(metrics["cosine_sim"], 7),
            "max_abs_err_vs_fp32": round(metrics["max_abs_err"], 6),
            "mean_abs_err_vs_fp32": round(metrics["mean_abs_err"], 6),
            "rel_l2_err_vs_fp32": round(metrics["rel_l2_err"], 6),
        }

    # Measure repeated 2-slot + CVec hot-swap microbenchmark (50 swaps, 0 recompiles)
    swap_times_ms: list[float] = []
    for i in range(50):
        t0 = time.perf_counter()
        backend.bind_adapters(
            lora_slot_a={0: (lora_a_A, lora_a_B)},
            lora_slot_b={0: (lora_b_A, lora_b_B)},
            merged_persona_cvec={0: cvec_rel08},
            alpha_a=0.8,
            alpha_b=0.6,
            cvec_phase_gate=(i % 2 == 0),
        )
        swap_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Exact silicon identity checks:
    # 1) HOT_SWAP_BACK_ALL_OFF == ALL_OFF (0.000000 exact unmount)
    unmount_exact_diff = float(np.abs(outputs_by_state["HOT_SWAP_BACK_ALL_OFF"] - outputs_by_state["ALL_OFF"]).max())
    # 2) API_JSON_PHASE_BYPASS (cvec_phase_gate=0.0) == ENGRAM_PLUS_SIDECAR_AB (0-ULP CVec bypass on silicon!)
    phase_bypass_diff = float(
        np.abs(outputs_by_state["API_JSON_PHASE_BYPASS"] - outputs_by_state["ENGRAM_PLUS_SIDECAR_AB"]).max()
    )
    # 3) FULL_SPEECH_ON != API_JSON_PHASE_BYPASS (confirming CVec genuinely alters output when gate=1.0)
    speech_vs_bypass_delta = float(
        np.linalg.norm(outputs_by_state["FULL_SPEECH_ON"] - outputs_by_state["API_JSON_PHASE_BYPASS"], axis=-1).mean()
    )
    speech_rel_ratio = speech_vs_bypass_delta / max(1e-6, float(np.linalg.norm(outputs_by_state["ENGRAM_PLUS_SIDECAR_AB"], axis=-1).mean()))

    compile_count_final = backend.compile_count
    device_full_name = backend.capabilities.device_name
    backend.close()

    return {
        "device": device,
        "device_full_name": device_full_name,
        "dimensions": {
            "d_model": d_model,
            "d_engram": D_ENGRAM,
            "d_gate": 64,
            "sidecar_rank": SIDECAR_RANK,
            "seq_bucket": seq_bucket,
            "h_in_l2_mean": round(h_in_l2_mean, 2),
        },
        "compile_count_total": compile_count_final,
        "recompile_count_during_swaps": compile_count_final - 1,
        "cold_compile_ms": round(st_cold.elapsed_ms, 2),
        "warm_cache_load_ms": round(warm_load_ms, 2) if warm_load_ms is not None else None,
        "swap_50x_mean_ms": round(float(np.mean(swap_times_ms)), 4),
        "swap_50x_median_ms": round(float(np.median(swap_times_ms)), 4),
        "swap_50x_max_ms": round(float(np.max(swap_times_ms)), 4),
        "unmount_exact_max_diff": unmount_exact_diff,
        "cvec_phase_bypass_max_diff": phase_bypass_diff,
        "cvec_speech_delta_l2": round(speech_vs_bypass_delta, 4),
        "cvec_speech_rel_ratio": round(speech_rel_ratio, 5),
        "states": state_results,
    }


# =============================================================================
# Track 4-A-2: Subprocess-Isolated LLM Footprint, Cold/Warm Load & Speed Bench
# =============================================================================


def run_llm_bench_single_process(
    model_dir: Path,
    device: str,
    cache_dir: Path,
    clear_cache_first: bool = False,
    max_prompt_len: int = 2048,
    min_response_len: int = 512,
) -> dict[str, Any]:
    """Measure clean-process RAM delta, load time, TTFT & decode tok/s for NPU or GPU."""
    dev_cache = cache_dir / f"llm_{device.lower()}"
    if clear_cache_first and dev_cache.exists():
        for p in sorted(dev_cache.rglob("*"), reverse=True):
            if p.is_file():
                p.unlink()
            elif p.is_dir():
                try:
                    p.rmdir()
                except OSError:
                    pass

    gc.collect()
    mem_before = _proc_mem_mb()
    disk_mb = _dir_size_mb(model_dir)

    backend = OpenVINOEngineBackend(device=device, max_context_bucket=max_prompt_len)
    cfg = QuantConfig(
        device=device,
        weight_precision="int4",
        max_context_bucket=max_prompt_len,
        cache_dir=dev_cache,
        min_response_len=min_response_len,
    )
    st_load = backend.load_core(model_dir, cfg)
    assert st_load.ok, f"load_core failed: {st_load}"
    mem_after_load = _proc_mem_mb()

    # Standard benchmark prompts (Short / Medium / Technical JP)
    prompts = [
        (
            "short_ja",
            [
                {"role": "system", "content": "簡潔な日本語で回答してください。"},
                {"role": "user", "content": "マイクロカーネル型AIで推論コアと知識Modを分離する利点を3点挙げてください。"},
            ],
            96,
        ),
        (
            "json_triage",
            [
                {
                    "role": "system",
                    "content": 'Output ONLY a single JSON object with keys "action", "confidence", "requires_grounding", "direct_text".',
                },
                {
                    "role": "user",
                    "content": "[L2_EVIDENCE]: .egm binary header magic is EGM1 (64 bytes), SLOT_SIZE is 264 bytes.\n[USER_QUERY]: .egmのmagicとSLOT_SIZEを教えて。",
                },
            ],
            96,
        ),
        (
            "prefill_medium",
            [
                {"role": "system", "content": "提供された技術仕様から正確に日本語で要約してください。"},
                {
                    "role": "user",
                    "content": (
                        "仕様抜粋:\n"
                        + ("- IEngineBackendはload_core, bind_adapters, pin_engram_to_device, stepの4メソッドを持つ。"
                           "NPUでは256次元EngramベクトルをDRAMから先読みし、Sidecar LoRAは終盤4層r=16で0.4ms切替する。\n")
                        * 12
                        + "質問: IEngineBackendの4メソッド名とSidecar LoRAのランクを簡潔に答えてください。"
                    ),
                },
            ],
            128,
        ),
    ]

    runs: list[dict[str, Any]] = []
    # 1 short warmup call
    backend.generate_chat(
        [{"role": "user", "content": "OK"}],
        max_new_tokens=8,
        temperature=0.0,
        enable_thinking=False,
    )

    for tag, msgs, max_tok in prompts:
        st, out = backend.generate_chat(
            msgs,
            max_new_tokens=max_tok,
            temperature=0.0,
            repetition_penalty=1.05,
            enable_thinking=False,
        )
        assert st.ok
        runs.append(
            {
                "tag": tag,
                "prompt_chars": sum(len(m["content"]) for m in msgs),
                "tokens_generated": out.tokens_generated,
                "ttft_ms": round(out.ttft_ms, 2),
                "tpot_ms": round(out.tpot_ms, 2),
                "throughput_tok_s": round(out.throughput_tok_s, 2),
                "wall_ms": round(st.elapsed_ms, 2),
                "preview": out.generated_text[:120].replace("\n", " "),
            }
        )

    mem_after_infer = _proc_mem_mb()
    cache_files = [p.name for p in dev_cache.glob("*")] if dev_cache.exists() else []
    cache_mb = _dir_size_mb(dev_cache) if dev_cache.exists() else 0.0
    caps = backend.capabilities
    backend.close()

    avg_ttft = float(np.mean([r["ttft_ms"] for r in runs]))
    avg_tok_s = float(np.mean([r["throughput_tok_s"] for r in runs]))
    avg_tpot = float(np.mean([r["tpot_ms"] for r in runs]))

    return {
        "device": device,
        "device_full_name": caps.device_name,
        "cold_cache_cleared": clear_cache_first,
        "model_disk_mb": round(disk_mb, 2),
        "cache_blob_mb": round(cache_mb, 2),
        "cache_file_count": len(cache_files),
        "load_time_ms": round(st_load.elapsed_ms, 2),
        "load_time_s": round(st_load.elapsed_ms / 1000.0, 2),
        "mem_before_mb": {k: round(v, 1) for k, v in mem_before.items()},
        "mem_after_load_mb": {k: round(v, 1) for k, v in mem_after_load.items()},
        "mem_after_infer_mb": {k: round(v, 1) for k, v in mem_after_infer.items()},
        "mem_delta_working_set_mb": round(mem_after_infer["working_set_mb"] - mem_before["working_set_mb"], 1),
        "mem_delta_private_mb": round(mem_after_infer["private_mb"] - mem_before["private_mb"], 1),
        "mem_delta_uss_mb": round(mem_after_infer["uss_mb"] - mem_before["uss_mb"], 1),
        "avg_ttft_ms": round(avg_ttft, 2),
        "avg_tpot_ms": round(avg_tpot, 2),
        "avg_throughput_tok_s": round(avg_tok_s, 2),
        "runs": runs,
    }


def run_llm_bench_suite(model_dir: Path, cache_dir: Path) -> dict[str, Any]:
    """Orchestrate clean subprocess benchmarks: NPU Cold -> NPU Warm -> GPU Cold -> GPU Warm."""
    script = Path(__file__).resolve()
    py = sys.executable
    results: dict[str, Any] = {}

    plan = [
        ("npu_cold", "NPU", True),
        ("npu_warm", "NPU", False),
        ("gpu_cold", "GPU", True),
        ("gpu_warm", "GPU", False),
    ]
    for label, dev, clear_flag in plan:
        cmd = [
            py,
            str(script),
            "--mode",
            "bench-llm-worker",
            "--model-dir",
            str(model_dir),
            "--cache-dir",
            str(cache_dir),
            "--device",
            dev,
        ]
        if clear_flag:
            cmd.append("--clear-cache")
        print(f"[Track 4-A-2] Running clean subprocess benchmark: {label} ({dev})...", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Worker {label} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-1200:]}"
            )
        # Extract JSON block after marker
        marker = "__STAGE4_JSON__"
        idx = proc.stdout.rfind(marker)
        if idx == -1:
            raise RuntimeError(f"Missing JSON marker in {label} output:\n{proc.stdout[-800:]}")
        res = json.loads(proc.stdout[idx + len(marker) :].strip())
        results[label] = res
        print(
            f"  -> {label}: load={res['load_time_s']}s | dWS={res['mem_delta_working_set_mb']}MB | "
            f"dPriv={res['mem_delta_private_mb']}MB | TTFT={res['avg_ttft_ms']}ms | "
            f"speed={res['avg_throughput_tok_s']} tok/s",
            flush=True,
        )
    return results


# =============================================================================
# Track 4-A-3: Direct NPU HostRouterFSM Evaluation (Canary + self_specs 8/8)
# =============================================================================


def run_npu_direct_router_eval(
    model_dir: Path,
    cache_dir: Path,
    device: str = "NPU",
    canary_count: int = 12,
    max_prompt_len: int = 4096,
) -> dict[str, Any]:
    """Run Canary SDK & self_specs.aimod (8 queries) directly on OpenVINO NPU via HostRouterFSM."""
    dev_cache = cache_dir / f"llm_{device.lower()}_{model_dir.name}_{max_prompt_len}"
    backend = OpenVINOEngineBackend(device=device, max_context_bucket=max_prompt_len)
    st_load = backend.load_core(
        model_dir,
        QuantConfig(
            device=device,
            weight_precision="int4",
            max_context_bucket=max_prompt_len,
            cache_dir=dev_cache,
            min_response_len=512,
        ),
    )
    assert st_load.ok, f"Failed to load {device} core: {st_load}"

    adapter = DirectHALCoreAdapter(
        backend=backend,
        disable_thinking_in_decide=True,
        repetition_penalty=1.05,
        decide_max_tokens=256,
        synth_max_tokens=384,
    )
    enc = HashedCharNgramEncoder256()
    pol_offline = RoutingPolicyProfile(profile_name="gaming", max_delegation_tier=0)

    # ------------------------------------------------------------------
    # Part 1: Canary SDK (Unmounted -> Hot-Mount -> Unmount Leak Check)
    # ------------------------------------------------------------------
    items = generate_canary_sdk_items(count=max(4, canary_count))[:canary_count]
    canary_details: list[dict[str, Any]] = []
    t_can0 = time.perf_counter()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        build_canary_aimod(tmp_dir, count=max(4, canary_count))
        canary_mod_dir = tmp_dir / "canary_sdk.aimod"

        with AimodLoader() as loader:
            # 1a. Unmounted abstention check
            prof_empty = ProfileConfig("empty", (), active_core_family="EK-1.5B-v1", max_delegation_tier=0)
            m_empty = loader.activate_profile(prof_empty)
            backend.mount_aimod_profile(m_empty)
            fsm_unmounted = HostRouterFSM(
                core=adapter,
                matcher=AgentCardMatcher(),
                worker_transport=lambda _c, _p: DelegationWorkerResponse(key_points=[]),
                engram_blender=m_empty.engram_blender,
                readonly_l2_dbs=m_empty.readonly_dbs,
            )

            unmounted_no_fab = 0
            unmounted_steps = 0
            qwenese_canary = 0
            total_canary_responses = 0

            for it in items:
                q = f"AetherFlux3D の `{it.symbol}` の戻り値型・アラインbytes・エラーコードを教えて。"
                rep = fsm_unmounted.run_turn(q, policy=pol_offline)
                unmounted_steps += rep.fsm_steps
                fab = (it.error_code in rep.final_user_text) or ("ERR_AFX_" in rep.final_user_text)
                echo = contains_prompt_echo(rep.final_user_text)
                cn = find_qwenese_chars(rep.final_user_text)
                total_canary_responses += 1
                if cn:
                    qwenese_canary += 1
                if (not fab) and (not echo):
                    unmounted_no_fab += 1

            # 1b. Hot-mount canary_sdk.aimod with zero conversion
            reg = loader.register_mod(canary_mod_dir)
            prof_can = ProfileConfig("canary", (reg.mod_id,), active_core_family="EK-1.5B-v1", max_delegation_tier=0)
            m_can = loader.activate_profile(prof_can)
            hal_mount_st = backend.mount_aimod_profile(m_can)
            hot_mount_ms = m_can.switch_elapsed_ms
            fsm_mounted = HostRouterFSM(
                core=adapter,
                matcher=AgentCardMatcher(),
                worker_transport=lambda _c, _p: DelegationWorkerResponse(key_points=[]),
                engram_blender=m_can.engram_blender,
                readonly_l2_dbs=m_can.readonly_dbs,
            )

            mounted_exact_3f = 0
            mounted_err_hit = 0
            mounted_prefetch_hits = 0
            mounted_steps = 0

            for it in items:
                q = f"AetherFlux3D の `{it.symbol}` の戻り値型・アラインbytes・エラーコードを教えて。"
                q_vec = enc(q[:32], q)
                rep = fsm_mounted.run_turn(q, policy=pol_offline, query_vec_256=q_vec)
                mounted_steps += rep.fsm_steps
                if rep.l2_auto_prefetched:
                    mounted_prefetch_hits += 1
                txt = rep.final_user_text
                ok_ret = it.return_type in txt
                ok_err = it.error_code in txt
                ok_align = str(it.align_bytes) in txt
                ok_all = ok_ret and ok_err and ok_align and (not contains_prompt_echo(txt))
                if ok_err and ok_ret:
                    mounted_err_hit += 1
                if ok_all:
                    mounted_exact_3f += 1
                cn = find_qwenese_chars(txt)
                total_canary_responses += 1
                if cn:
                    qwenese_canary += 1
                canary_details.append(
                    {
                        "symbol": it.symbol,
                        "ok_all3": ok_all,
                        "steps": rep.fsm_steps,
                        "l1_hits": rep.l1_engram_hits,
                        "l2_prefetched": rep.l2_auto_prefetched,
                        "cn": cn,
                        "answer_preview": txt[:160].replace("\n", " "),
                    }
                )

            # 1c. Unmount leak check
            m_after = loader.activate_profile(prof_empty)
            backend.mount_aimod_profile(m_after)
            unmount_ms = m_after.switch_elapsed_ms
            fsm_after = HostRouterFSM(
                core=adapter,
                matcher=AgentCardMatcher(),
                worker_transport=lambda _c, _p: DelegationWorkerResponse(key_points=[]),
                engram_blender=m_after.engram_blender,
                readonly_l2_dbs=m_after.readonly_dbs,
            )
            post_unmount_leaks = 0
            leak_probes = min(4, len(items))
            for it in items[:leak_probes]:
                q = f"AetherFlux3D の `{it.symbol}` のエラーコードは？"
                rep = fsm_after.run_turn(q, policy=pol_offline)
                total_canary_responses += 1
                if find_qwenese_chars(rep.final_user_text):
                    qwenese_canary += 1
                if it.error_code in rep.final_user_text:
                    post_unmount_leaks += 1

    canary_wall_s = time.perf_counter() - t_can0
    canary_calls = list(adapter.call_metrics)
    adapter.call_metrics.clear()

    # ------------------------------------------------------------------
    # Part 2: self_specs.aimod 8 Queries (spec_01 .. spec_08)
    # ------------------------------------------------------------------
    spec_inputs = [
        REPO_ROOT / "00_vision",
        REPO_ROOT / "01_memory_engram",
        REPO_ROOT / "02_npu_core",
        REPO_ROOT / "03_mod_loader",
        REPO_ROOT / "04_agent_routing",
        REPO_ROOT / "05_poc_and_eval" / "01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md",
    ]
    t_spec0 = time.perf_counter()
    spec_results: list[dict[str, Any]] = []
    qwenese_specs = 0
    ask_user_false_count = 0

    with tempfile.TemporaryDirectory() as tmp:
        mod_dir = Path(tmp) / "self_specs.aimod"
        t_comp0 = time.perf_counter()
        comp_rep = compile_aimod_fast(
            spec_inputs,
            mod_dir,
            mod_id="org.ek.self_specs",
            display_name="engram-kernel-ai Self Specs",
        )
        comp_ms = (time.perf_counter() - t_comp0) * 1000.0
        with AimodLoader() as loader:
            reg_s = loader.register_mod(mod_dir)
            prof_s = ProfileConfig("self_specs", (reg_s.mod_id,), active_core_family="EK-1.5B-v1", max_delegation_tier=0)
            m_s = loader.activate_profile(prof_s)
            backend.mount_aimod_profile(m_s)
            specs_mount_ms = m_s.switch_elapsed_ms
            fsm_specs = HostRouterFSM(
                core=adapter,
                matcher=AgentCardMatcher(),
                worker_transport=lambda _c, _p: DelegationWorkerResponse(key_points=[]),
                engram_blender=m_s.engram_blender,
                readonly_l2_dbs=m_s.readonly_dbs,
            )

            for qid, q_txt, req_groups in SELF_SPECS_QUERIES:
                q_vec = enc(q_txt[:32], q_txt)
                t_q0 = time.perf_counter()
                rep = fsm_specs.run_turn(q_txt, policy=pol_offline, query_vec_256=q_vec)
                q_ms = (time.perf_counter() - t_q0) * 1000.0
                passed, missing = _check_required_groups(rep.final_user_text, req_groups)
                cn = find_qwenese_chars(rep.final_user_text)
                if cn:
                    qwenese_specs += 1
                if rep.final_action_taken == ActionType.ASK_USER:
                    ask_user_false_count += 1
                spec_results.append(
                    {
                        "id": qid,
                        "query": q_txt,
                        "passed": passed,
                        "missing": missing,
                        "action": rep.final_action_taken.value,
                        "fsm_steps": rep.fsm_steps,
                        "l1_hits": rep.l1_engram_hits,
                        "l2_count": len(rep.l2_chunks_used),
                        "l2_prefetched": rep.l2_auto_prefetched,
                        "guardrail": rep.epistemic_guardrail_triggered,
                        "elapsed_ms": round(q_ms, 1),
                        "qwenese_chars": cn,
                        "answer": rep.final_user_text,
                    }
                )
                print(
                    f"  [{qid}] {'PASS' if passed else 'FAIL'} | steps={rep.fsm_steps} | L1={rep.l1_engram_hits} | "
                    f"L2={len(rep.l2_chunks_used)} | prefetch={rep.l2_auto_prefetched} | {q_ms:.0f}ms | missing={missing}",
                    flush=True,
                )

    specs_wall_s = time.perf_counter() - t_spec0
    specs_calls = list(adapter.call_metrics)
    backend.close()

    def _agg_calls(calls: list[Any]) -> dict[str, Any]:
        if not calls:
            return {}
        strict_calls = [c for c in calls if c.strict_json_ok is not None]
        return {
            "total_llm_calls": len(calls),
            "decide_calls": len(strict_calls),
            "strict_json_rate": round(
                sum(1 for c in strict_calls if c.strict_json_ok) / max(1, len(strict_calls)), 4
            ),
            "avg_ttft_ms": round(float(np.mean([c.ttft_ms for c in calls])), 2),
            "avg_tpot_ms": round(float(np.mean([c.tpot_ms for c in calls])), 2),
            "avg_throughput_tok_s": round(float(np.mean([c.throughput_tok_s for c in calls])), 2),
            "total_tokens_generated": sum(c.tokens_generated for c in calls),
        }

    spec_pass_count = sum(1 for r in spec_results if r["passed"])
    spec_prefetch_count = sum(1 for r in spec_results if r["l2_prefetched"])
    spec_avg_steps = float(np.mean([r["fsm_steps"] for r in spec_results]))

    return {
        "device": device,
        "device_full_name": backend.capabilities.device_name,
        "load_time_s": round(st_load.elapsed_ms / 1000.0, 2),
        "prompt_echo_blocks": adapter.prompt_echo_blocks,
        "canary": {
            "count": len(items),
            "unmounted_fabrication_rate": round(1.0 - (unmounted_no_fab / len(items)), 4),
            "unmounted_abstention_rate": round(unmounted_no_fab / len(items), 4),
            "unmounted_avg_steps": round(unmounted_steps / len(items), 3),
            "hot_mount_ms": round(hot_mount_ms, 3),
            "hal_mount_code": hal_mount_st.code,
            "unmount_ms": round(unmount_ms, 3),
            "mounted_exact_3f_rate": round(mounted_exact_3f / len(items), 4),
            "mounted_err_ret_rate": round(mounted_err_hit / len(items), 4),
            "mounted_prefetch_rate": round(mounted_prefetch_hits / len(items), 4),
            "mounted_avg_steps": round(mounted_steps / len(items), 3),
            "post_unmount_leak_rate": round(post_unmount_leaks / leak_probes, 4),
            "qwenese_rate": round(qwenese_canary / max(1, total_canary_responses), 4),
            "wall_s": round(canary_wall_s, 2),
            "llm_metrics": _agg_calls(canary_calls),
            "details": canary_details,
        },
        "self_specs": {
            "compile_ms": round(comp_ms, 2),
            "compile_chunks": comp_rep.total_chunks,
            "compile_anchors": comp_rep.kept_anchors,
            "mount_ms": round(specs_mount_ms, 3),
            "passed_count": spec_pass_count,
            "total_count": len(spec_results),
            "accuracy": round(spec_pass_count / len(spec_results), 4),
            "l2_prefetch_rate": round(spec_prefetch_count / len(spec_results), 4),
            "avg_fsm_steps": round(spec_avg_steps, 3),
            "false_ask_user_count": ask_user_false_count,
            "qwenese_rate": round(qwenese_specs / len(spec_results), 4),
            "wall_s": round(specs_wall_s, 2),
            "llm_metrics": _agg_calls(specs_calls),
            "results": spec_results,
        },
    }


# =============================================================================
# Fast CI Self-Check (< 10 seconds, zero external weights needed)
# =============================================================================


def run_self_check() -> int:
    t0 = time.perf_counter()
    print("[Stage-4 NPU HAL & Static Ports --self-check] Running verification...")

    # 1. Verify IEngineBackend 4-method HAL & One Cartridge, Any Engine Tier across PyTorch + OpenVINO
    from tests.test_poc_b_socket import MiniCausalLM

    torch.manual_seed(7)
    base = MiniCausalLM(vocab_size=64, d_model=64, num_layers=6)
    graft = EngramKernelGraft(base, tau=0.15)
    pt_backend = PyTorchGraftBackend(device="cpu")
    st_att = pt_backend.attach_existing_graft(graft)
    assert st_att.ok
    assert sum(p.numel() for p in graft.backbone.parameters() if p.requires_grad) == 0

    ov_backend = OpenVINOEngineBackend(device="CPU", max_context_bucket=4096)
    assert isinstance(pt_backend, IEngineBackend) and isinstance(ov_backend, IEngineBackend)
    assert ov_backend.capabilities.max_context_bucket == 4096

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        build_canary_aimod(tmp_dir, count=4)
        with AimodLoader() as loader:
            reg = loader.register_mod(tmp_dir / "canary_sdk.aimod")
            prof = ProfileConfig("hal_test", (reg.mod_id,), active_core_family="EK-1.5B-v1", max_delegation_tier=0)
            mount = loader.activate_profile(prof)
            # Exact same ActiveProfileMount mounted onto BOTH backends with zero conversion!
            st_pt_m = pt_backend.mount_aimod_profile(mount)
            st_ov_m = ov_backend.mount_aimod_profile(mount)
            assert st_pt_m.ok and st_ov_m.ok

    # Step PyTorchGraftBackend with zero_flag=True vs active 256d Engram + Sidecar + CVec phase_gate
    rng = np.random.default_rng(99)
    lora_a = {l: (rng.standard_normal((64, 16)).astype(np.float32) * 0.05, rng.standard_normal((16, 64)).astype(np.float32) * 0.05)
              for l in graft.profile.sidecar_lora_layers}
    cvec = {l: (rng.standard_normal(64).astype(np.float32) * 0.08) for l in graft.profile.persona_cvec_layers}
    st_bind = pt_backend.bind_adapters(lora_slot_a=lora_a, merged_persona_cvec=cvec, alpha_a=0.8, cvec_phase_gate=True)
    assert st_bind.ok
    st_s1, out_speech = pt_backend.step(TokenSpan(token_ids=[1, 2, 3, 4], cvec_phase_gate=True), EngramInput256.zero())
    st_s2, out_api = pt_backend.step(TokenSpan(token_ids=[1, 2, 3, 4], cvec_phase_gate=False), EngramInput256.zero())
    assert st_s1.ok and st_s2.ok
    assert float(np.abs(out_speech.logits - out_api.logits).max()) > 1e-4, "CVec phase_gate=True must steer logits"
    print("  [PASS] 1/4 IEngineBackend 4-method contract & zero-conversion .aimod mounting (PyTorch + OpenVINO)")

    # 2. Verify Static-Shape OpenVINO External Port IR (compile once, 0 recompiles across 8 states + 50 swaps)
    res_static = run_static_ports_verification(
        device="CPU",
        d_model=64,
        seq_bucket=8,
        cache_dir=None,
        n_iters=5,
        hidden_scale_rms=40.0,
    )
    assert res_static["compile_count_total"] == 1
    assert res_static["recompile_count_during_swaps"] == 0
    assert res_static["unmount_exact_max_diff"] == 0.0
    assert res_static["cvec_phase_bypass_max_diff"] == 0.0
    assert abs(res_static["cvec_speech_rel_ratio"] - 0.08) < 1e-3
    for name, sdata in res_static["states"].items():
        assert sdata["cosine_sim_vs_fp32"] > 0.99999, f"{name} cosine_sim={sdata['cosine_sim_vs_fp32']}"
    print(
        f"  [PASS] 2/4 Static-shape OpenVINO external ports: compile_count=1, recompile=0, "
        f"swap={res_static['swap_50x_mean_ms']:.4f}ms, bypass_diff={res_static['cvec_phase_bypass_max_diff']:.6f}, "
        f"cvec_rel={res_static['cvec_speech_rel_ratio']:.5f}"
    )

    # 3. Verify DirectHALCoreAdapter phase_gate enforcement with HostRouterFSM (decide=False, synth=True)
    observed_gates: list[bool] = []
    bind_calls: list[int] = []
    pin_calls: list[str] = []

    class FakeHALBackend(IEngineBackend):
        @property
        def capabilities(self):
            return ov_backend.capabilities

        def load_core(self, model_path, cfg=None):
            return st_att

        def bind_adapters(self, *args, **kwargs):
            bind_calls.append(1)
            return st_att

        def pin_engram_to_device(self, mod_id, egm_source, num_bytes=None):
            pin_calls.append(mod_id)
            return st_att

        def step(self, tokens: TokenSpan, engram=None):
            observed_gates.append(tokens.cvec_phase_gate)
            if not tokens.cvec_phase_gate:
                txt = '{"action":"ANSWER","confidence":0.95,"requires_grounding":true,"direct_text":""}'
            else:
                txt = "EGM1 と 264 bytes です。"
            from ek_core.engine_hal import BackendStatus, StepOutput

            return BackendStatus(ok=True), StepOutput(generated_text=txt, tokens_generated=8, throughput_tok_s=100.0)

    fake_hal = FakeHALBackend()
    adapter = DirectHALCoreAdapter(backend=fake_hal)
    fsm = HostRouterFSM(
        core=adapter,
        matcher=AgentCardMatcher(),
        worker_transport=lambda _c, _p: DelegationWorkerResponse(key_points=[]),
    )
    rep = fsm.run_turn(".egmのmagicは？")
    assert observed_gates == [False, True], f"Expected [False (decide), True (synth)], got {observed_gates}"
    assert "EGM1" in rep.final_user_text
    print("  [PASS] 3/4 DirectHALCoreAdapter zero-HTTP FSM routing (decide cvec_phase_gate=False, synth=True)")

    # 4. Verify ek_cli.py direct OpenVINO HAL flags (--ov-model / --ov-device) & profile mount propagation
    import ek_cli

    cli_parser = ek_cli.build_parser()
    chat_args = cli_parser.parse_args(
        ["chat", "--ov-model", "dummy_ir", "--ov-device", "NPU", "--ov-max-prompt-len", "2048", "--prompt", "hi"]
    )
    assert chat_args.ov_model == "dummy_ir"
    assert chat_args.ov_device == "NPU"
    assert chat_args.ov_max_prompt_len == 2048

    bench_args = cli_parser.parse_args(["bench", "--ov-model", "dummy_ir", "--ov-device", "GPU", "--count", "4"])
    assert bench_args.ov_model == "dummy_ir" and bench_args.ov_device == "GPU" and bench_args.count == 4

    with tempfile.TemporaryDirectory() as tmp2:
        tmp2_dir = Path(tmp2)
        build_canary_aimod(tmp2_dir, count=4)
        with AimodLoader() as cli_loader:
            reg2 = cli_loader.register_mod(tmp2_dir / "canary_sdk.aimod")
            bind_calls.clear()
            pin_calls.clear()
            fsm_cli, pol_cli = ek_cli._build_runtime_fsm(
                cli_loader,
                (reg2.mod_id,),
                "gaming",
                "ja_natural_default",
                adapter,
                [],
                check_worker_health=False,
                hal_backend=fake_hal,
            )
            assert len(bind_calls) == 1 and pin_calls == [reg2.mod_id]
            assert pol_cli.max_delegation_tier == 0
    print("  [PASS] 4/4 ek_cli.py --ov-model/--ov-device direct HAL parser & profile hot-mount wiring")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[run_stage4_npu_hal_verify --self-check] ALL CHECKS PASSED in {elapsed_ms:.1f} ms!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-4 OpenVINO NPU HAL & Static External Ports Verification")
    parser.add_argument("--self-check", action="store_true", help="Run <10s CI regression verification")
    parser.add_argument(
        "--mode",
        choices=["static-ports", "bench-llm", "bench-llm-worker", "eval-npu", "all"],
        default="static-ports",
    )
    parser.add_argument("--device", default="NPU", help="Target OpenVINO device (NPU, GPU, CPU)")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_OV_MODEL_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_OV_CACHE_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--clear-cache", action="store_true")
    parser.add_argument("--canary-count", type=int, default=12)
    args = parser.parse_args()

    if args.self_check:
        return run_self_check()

    args.results_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "bench-llm-worker":
        res = run_llm_bench_single_process(
            model_dir=args.model_dir,
            device=args.device,
            cache_dir=args.cache_dir,
            clear_cache_first=args.clear_cache,
        )
        print("__STAGE4_JSON__")
        print(json.dumps(res, ensure_ascii=False))
        return 0

    if args.mode == "static-ports":
        out: dict[str, Any] = {}
        for dev in (args.device.upper(), "GPU") if args.device.upper() == "NPU" else (args.device.upper(),):
            print(f"[Track 4-B] Running static-shape 2048d external ports silicon proof on {dev}...", flush=True)
            res = run_static_ports_verification(
                device=dev,
                d_model=2048,
                seq_bucket=16,
                cache_dir=args.cache_dir,
                n_iters=20,
            )
            out[dev] = res
            print(
                f"  [{dev}] compile_count={res['compile_count_total']} (cold={res['cold_compile_ms']}ms, "
                f"warm={res['warm_cache_load_ms']}ms) | swap_50x={res['swap_50x_mean_ms']}ms | "
                f"unmount_diff={res['unmount_exact_max_diff']:.6f} | "
                f"phase_bypass_diff={res['cvec_phase_bypass_max_diff']:.6f}",
                flush=True,
            )
        p = args.results_dir / "track4b_static_ports.json"
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved Track 4-B results to {p}")
        return 0

    if args.mode == "bench-llm":
        res = run_llm_bench_suite(args.model_dir, args.cache_dir)
        p = args.results_dir / "track4a_llm_bench.json"
        p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved Track 4-A-2 benchmark results to {p}")
        return 0

    if args.mode == "eval-npu":
        res = run_npu_direct_router_eval(
            model_dir=args.model_dir,
            cache_dir=args.cache_dir,
            device=args.device,
            canary_count=args.canary_count,
        )
        tag = f"{args.device.lower()}_{args.model_dir.name}"
        p = args.results_dir / f"track4a_eval_{tag}.json"
        p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved Track 4-A-3 evaluation results to {p}")
        return 0

    if args.mode == "all":
        summary: dict[str, Any] = {}
        summary["track4b_static_ports"] = {
            "NPU": run_static_ports_verification("NPU", 2048, 16, args.cache_dir, 20),
            "GPU": run_static_ports_verification("GPU", 2048, 16, args.cache_dir, 20),
        }
        summary["track4a_llm_bench"] = run_llm_bench_suite(args.model_dir, args.cache_dir)
        summary["track4a_eval_npu"] = run_npu_direct_router_eval(
            args.model_dir, args.cache_dir, device="NPU", canary_count=args.canary_count
        )
        p = args.results_dir / "stage4_all_results.json"
        p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved complete Stage-4 results to {p}")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
