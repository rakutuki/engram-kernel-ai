"""Stage-14A Track 14A-1: EK-1.0B-52K (22-Layer / FFN-4608) Structural Surgery Plan,
Block-Influence Layer Profiling, SwiGLU FFN Channel Importance Slicing & 3-Term Composite Distillation Loss.

Preserves `d_model = 2048` and `vocab_size = 52,224` (incl. 10 Stage-13.5 triage/friction slots)
for 100% ABI compatibility with existing `.aimod` cartridges, Sidecar LoRA, `shared_embed_2064`,
and the 4 KiB mid-layer refusal-direction sensor (`layer_18`), while pruning:
  - Transformer layers: 28 -> 22 (pinning layers {0, 1, 2, 3, 18, 27}, dropping 6 lowest-BI layers)
  - SwiGLU FFN width:   6,144 -> 4,608 (= 18 * 256 NPU40XX SIMD/DMA aligned)
  - Parameter count:    1.721B (stock 152K) -> 1.516B (52K 28L) -> 1.007B (EK-1.0B-52K, -41.5% vs stock)
"""

from __future__ import annotations

import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_b_socket.triage_head_surgery import (
    TRIAGE_TRIGGER_ID,
    TRIAGE_TRIGGER_TOKEN,
    TRIAGE_V2_CLASS_SPECS,
    TRIAGE_V2_REMAP_OLD_TO_NEW,
    collect_zero_leak_forbidden_tokens,
    recover_kept_old_ids,
)
from poc_b_socket.vocab_surgery import DEFAULT_TARGET_VOCAB_SIZE

# =============================================================================
# Target Architecture Constants (EK-1.0B-52K)
# =============================================================================

TARGET_VOCAB_SIZE: int = DEFAULT_TARGET_VOCAB_SIZE  # 52,224 = 204 * 256
TARGET_HIDDEN_SIZE: int = 2048
TARGET_NUM_HIDDEN_LAYERS: int = 22
TARGET_INTERMEDIATE_SIZE: int = 4608  # 18 * 256 (NPU40XX SIMD/DMA aligned)
TARGET_NUM_ATTENTION_HEADS: int = 16
TARGET_NUM_KEY_VALUE_HEADS: int = 8
TARGET_HEAD_DIM: int = 128
TEACHER_SENSOR_LAYER_IDX: int = 18
DEFAULT_PINNED_LAYERS: tuple[int, ...] = (0, 1, 2, 3, 18, 27)


# =============================================================================
# Exact Parameter Count & Structural Surgery Selection Primitives
# =============================================================================


def compute_qwen3_exact_param_count(
    *,
    vocab_size: int,
    hidden_size: int,
    num_hidden_layers: int,
    intermediate_size: int,
    num_attention_heads: int = TARGET_NUM_ATTENTION_HEADS,
    num_key_value_heads: int = TARGET_NUM_KEY_VALUE_HEADS,
    head_dim: int = TARGET_HEAD_DIM,
    tie_word_embeddings: bool = True,
) -> int:
    """Compute exact parameter count of a Qwen3ForCausalLM architecture (with QK-Norm, no linear biases)."""
    embed_params = int(vocab_size) * int(hidden_size)
    q_dim = int(num_attention_heads) * int(head_dim)
    kv_dim = int(num_key_value_heads) * int(head_dim)

    attn_proj_params = (
        q_dim * hidden_size  # q_proj
        + kv_dim * hidden_size  # k_proj
        + kv_dim * hidden_size  # v_proj
        + hidden_size * q_dim  # o_proj
        + head_dim  # q_norm
        + head_dim  # k_norm
    )
    mlp_params = 3 * int(intermediate_size) * int(hidden_size)  # gate_proj + up_proj + down_proj
    ln_params = 2 * int(hidden_size)  # input_layernorm + post_attention_layernorm
    per_layer = attn_proj_params + mlp_params + ln_params

    final_norm = int(hidden_size)
    lm_head = 0 if tie_word_embeddings else embed_params
    return int(embed_params + num_hidden_layers * per_layer + final_norm + lm_head)


def compute_block_influence_from_states(h_prev: np.ndarray, h_curr: np.ndarray) -> float:
    """Compute Block Influence BI_l = 1 - E_t[ cos(h_{l-1,t}, h_{l,t}) ] over all token positions."""
    a = np.asarray(h_prev, dtype=np.float64).reshape(-1, h_prev.shape[-1])
    b = np.asarray(h_curr, dtype=np.float64).reshape(-1, h_curr.shape[-1])
    assert a.shape == b.shape and a.shape[0] > 0
    dot = np.sum(a * b, axis=-1)
    norm_a = np.linalg.norm(a, axis=-1)
    norm_b = np.linalg.norm(b, axis=-1)
    denom = np.maximum(norm_a * norm_b, 1e-12)
    cos = np.clip(dot / denom, -1.0, 1.0)
    return float(1.0 - np.mean(cos))


def select_kept_layers_by_bi(
    bi_scores: Sequence[float],
    *,
    target_num_layers: int = TARGET_NUM_HIDDEN_LAYERS,
    pinned_layers: Sequence[int] = DEFAULT_PINNED_LAYERS,
    teacher_sensor_layer_idx: int = TEACHER_SENSOR_LAYER_IDX,
) -> dict[str, Any]:
    """Drop the lowest Block-Influence non-pinned layers to reach `target_num_layers`."""
    num_layers = len(bi_scores)
    assert 1 <= target_num_layers <= num_layers, (
        f"Invalid target_num_layers={target_num_layers} for num_layers={num_layers}"
    )
    pinned_set = {int(i) for i in pinned_layers}
    assert all(0 <= i < num_layers for i in pinned_set), f"Pinned layer out of bounds: {pinned_set}"
    assert int(teacher_sensor_layer_idx) in pinned_set, (
        f"teacher_sensor_layer_idx={teacher_sensor_layer_idx} MUST be pinned!"
    )
    assert len(pinned_set) <= target_num_layers, (
        f"Pinned layers ({len(pinned_set)}) exceed target_num_layers ({target_num_layers})"
    )

    num_drop = num_layers - target_num_layers
    candidates = [i for i in range(num_layers) if i not in pinned_set]
    assert len(candidates) >= num_drop

    # Sort ascending by BI_l (tie-break by dropping later layers first to preserve early syntax)
    candidates_sorted = sorted(candidates, key=lambda idx: (float(bi_scores[idx]), -idx))
    dropped = sorted(candidates_sorted[:num_drop])
    dropped_set = set(dropped)
    kept = [i for i in range(num_layers) if i not in dropped_set]

    assert len(kept) == target_num_layers
    assert all(p in kept for p in pinned_set)
    student_sensor_idx = kept.index(int(teacher_sensor_layer_idx))

    ranking = [
        {
            "layer_idx": i,
            "bi_score": round(float(bi_scores[i]), 6),
            "pinned": bool(i in pinned_set),
            "kept": bool(i not in dropped_set),
            "student_layer_idx": (kept.index(i) if i not in dropped_set else None),
        }
        for i in sorted(range(num_layers), key=lambda x: float(bi_scores[x]))
    ]
    return {
        "num_source_layers": num_layers,
        "target_num_layers": target_num_layers,
        "pinned_layer_indices": sorted(pinned_set),
        "kept_layer_indices": kept,
        "dropped_layer_indices": dropped,
        "teacher_sensor_layer_idx": int(teacher_sensor_layer_idx),
        "student_sensor_layer_idx": int(student_sensor_idx),
        "layer_bi_scores": {str(i): round(float(bi_scores[i]), 6) for i in range(num_layers)},
        "layer_bi_ranking_asc": ranking,
    }


def compute_ffn_channel_importance(
    mean_abs_act: np.ndarray,
    down_proj_weight: np.ndarray,
) -> np.ndarray:
    """Compute SwiGLU FFN channel importance I_{l,c} = E[|act_{l,c}|] * ||W_down[:, c]||_2.

    Args:
      mean_abs_act: shape [intermediate_size]
      down_proj_weight: shape [hidden_size, intermediate_size]
    """
    act_1d = np.asarray(mean_abs_act, dtype=np.float64).reshape(-1)
    w_down = np.asarray(down_proj_weight, dtype=np.float64)
    assert w_down.ndim == 2 and w_down.shape[1] == act_1d.shape[0], (
        f"Shape mismatch: act={act_1d.shape}, down_proj={w_down.shape}"
    )
    col_norms = np.linalg.norm(w_down, axis=0)
    return (act_1d * col_norms).astype(np.float64)


def select_ffn_kept_indices_from_scores(
    importance_scores: np.ndarray,
    target_intermediate_size: int = TARGET_INTERMEDIATE_SIZE,
    *,
    require_256_align: bool = False,
) -> list[int]:
    """Select top `target_intermediate_size` FFN channels and return ascending original indices."""
    scores = np.asarray(importance_scores, dtype=np.float64).reshape(-1)
    src_dim = int(scores.shape[0])
    assert 1 <= target_intermediate_size <= src_dim, (
        f"Invalid target_intermediate_size={target_intermediate_size} for src_dim={src_dim}"
    )
    if require_256_align:
        assert target_intermediate_size % 256 == 0, (
            f"target_intermediate_size ({target_intermediate_size}) must be a multiple of 256"
        )
    # Deterministic stable argsort descending (ties break by lower index)
    order = np.argsort(-scores, kind="mergesort")
    kept = sorted(int(i) for i in order[:target_intermediate_size])
    assert len(kept) == target_intermediate_size
    return kept


# =============================================================================
# 3-Term Composite Distillation Loss (Shared Math between Colab & Local CI)
# =============================================================================


def compute_stage14_composite_distill_loss(
    *,
    student_logits: Any,
    teacher_logits: Any,
    labels: Any,
    student_sensor_hidden: Any,
    teacher_sensor_hidden: Any,
    attention_mask: Any | None = None,
    alpha_ce: float = 0.5,
    alpha_kl: float = 0.5,
    alpha_sensor: float = 0.15,
    temperature: float = 2.0,
) -> dict[str, Any]:
    """Compute Stage-14 3-term composite recovery distillation loss (PyTorch tensors):

      L = alpha_ce * CE(student_logits, labels)
        + alpha_kl * T^2 * KL(Softmax(teacher_logits / T) || LogSoftmax(student_logits / T))
        + alpha_sensor * (1 - cos(h_{S, sensor}, h_{T, 18}))

    - CE and KL are computed strictly over shifted assistant response positions (`labels[:, 1:] != -100`).
    - Sensor cosine alignment is computed over all valid non-padding positions (`attention_mask == 1`)
      so prompt-prefill refusal-direction geometry at `layer_18` is faithfully preserved.
    """
    import torch
    import torch.nn.functional as F

    # Causal LM next-token shift
    s_logits = student_logits[:, :-1, :].float()
    t_logits = teacher_logits[:, :-1, :].detach().float()
    shift_labels = labels[:, 1:]

    # 1. Cross-Entropy on assistant response tokens
    ce_loss = F.cross_entropy(
        s_logits.reshape(-1, s_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
    )

    # 2. Temperature-scaled Soft-Logit KL Distillation on assistant response tokens
    valid_mask = shift_labels != -100
    if bool(valid_mask.any()):
        s_sel = s_logits[valid_mask]
        t_sel = t_logits[valid_mask]
        inv_t = 1.0 / float(temperature)
        log_p_s = F.log_softmax(s_sel * inv_t, dim=-1)
        p_t = F.softmax(t_sel * inv_t, dim=-1)
        kl_loss = F.kl_div(log_p_s, p_t, reduction="batchmean") * (float(temperature) ** 2)
    else:
        kl_loss = s_logits.sum() * 0.0

    # 3. Mid-layer Refusal-Direction Sensor Cosine Space Alignment
    h_s = student_sensor_hidden.float()
    h_t = teacher_sensor_hidden.detach().float()
    cos_sim = F.cosine_similarity(h_s, h_t, dim=-1)  # [B, S]
    if attention_mask is not None:
        m = attention_mask.to(dtype=cos_sim.dtype, device=cos_sim.device)
        denom = m.sum().clamp_min(1.0)
        mean_cos = (cos_sim * m).sum() / denom
    else:
        mean_cos = cos_sim.mean()
    sensor_loss = 1.0 - mean_cos

    total_loss = (
        float(alpha_ce) * ce_loss
        + float(alpha_kl) * kl_loss
        + float(alpha_sensor) * sensor_loss
    )
    return {
        "loss": total_loss,
        "ce_loss": ce_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "sensor_loss": sensor_loss.detach(),
        "sensor_cos_mean": mean_cos.detach(),
    }


# =============================================================================
# Synthetic Mini SwiGLU Transformer (For <10s CI Self-Check of Surgery & Loss)
# =============================================================================


def build_mini_swiglu_lm(
    *,
    vocab_size: int = 128,
    hidden_size: int = 32,
    num_layers: int = 6,
    intermediate_size: int = 128,
    seed: int = 42,
) -> Any:
    """Create a tiny self-contained PyTorch SwiGLU Transformer LM for deterministic CI verification."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class MiniSwiGLUBlock(nn.Module):
        def __init__(self, d_model: int, d_ff: int) -> None:
            super().__init__()
            self.ln1 = nn.RMSNorm(d_model)
            self.qkv = nn.Linear(d_model, d_model, bias=False)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)
            self.ln2 = nn.RMSNorm(d_model)
            self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
            self.up_proj = nn.Linear(d_model, d_ff, bias=False)
            self.down_proj = nn.Linear(d_ff, d_model, bias=False)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # Lightweight causal mix + SwiGLU FFN
            h_attn = self.o_proj(torch.tanh(self.qkv(self.ln1(x))))
            h = x + h_attn
            h_ln2 = self.ln2(h)
            act = F.silu(self.gate_proj(h_ln2)) * self.up_proj(h_ln2)
            out = h + self.down_proj(act)
            return out, act

    class MiniSwiGLULM(nn.Module):
        def __init__(self, v: int, d: int, n_l: int, d_ff: int) -> None:
            super().__init__()
            self.vocab_size = v
            self.hidden_size = d
            self.num_layers = n_l
            self.intermediate_size = d_ff
            self.embed_tokens = nn.Embedding(v, d)
            self.layers = nn.ModuleList([MiniSwiGLUBlock(d, d_ff) for _ in range(n_l)])
            self.norm = nn.RMSNorm(d)
            # Tied embedding / lm_head
            self.lm_head_weight = self.embed_tokens.weight

        def forward(
            self,
            input_ids: torch.Tensor,
            *,
            return_intermediates: bool = False,
        ) -> dict[str, Any]:
            h = self.embed_tokens(input_ids)
            layer_states: list[torch.Tensor] = [h]
            ffn_acts: list[torch.Tensor] = []
            for blk in self.layers:
                h, act = blk(h)
                layer_states.append(h)
                if return_intermediates:
                    ffn_acts.append(act)
            h_norm = self.norm(h)
            logits = F.linear(h_norm, self.embed_tokens.weight)
            out: dict[str, Any] = {"logits": logits, "layer_states": layer_states}
            if return_intermediates:
                out["ffn_acts"] = ffn_acts
            return out

    torch.manual_seed(seed)
    return MiniSwiGLULM(vocab_size, hidden_size, num_layers, intermediate_size)


def prune_mini_swiglu_lm(
    teacher: Any,
    *,
    kept_layer_indices: Sequence[int],
    ffn_kept_indices: Mapping[int, Sequence[int]],
) -> Any:
    """Physically slice a MiniSwiGLULM into a smaller student according to kept layers & FFN indices."""
    import torch

    first_idx = int(kept_layer_indices[0])
    target_d_ff = len(ffn_kept_indices[first_idx])
    student = build_mini_swiglu_lm(
        vocab_size=teacher.vocab_size,
        hidden_size=teacher.hidden_size,
        num_layers=len(kept_layer_indices),
        intermediate_size=target_d_ff,
        seed=0,
    )
    with torch.no_grad():
        student.embed_tokens.weight.copy_(teacher.embed_tokens.weight)
        student.norm.weight.copy_(teacher.norm.weight)
        for s_idx, t_idx in enumerate(kept_layer_indices):
            src_blk = teacher.layers[int(t_idx)]
            dst_blk = student.layers[s_idx]
            dst_blk.ln1.weight.copy_(src_blk.ln1.weight)
            dst_blk.qkv.weight.copy_(src_blk.qkv.weight)
            dst_blk.o_proj.weight.copy_(src_blk.o_proj.weight)
            dst_blk.ln2.weight.copy_(src_blk.ln2.weight)
            idx_t = torch.tensor(list(ffn_kept_indices[int(t_idx)]), dtype=torch.long)
            dst_blk.gate_proj.weight.copy_(src_blk.gate_proj.weight[idx_t, :])
            dst_blk.up_proj.weight.copy_(src_blk.up_proj.weight[idx_t, :])
            dst_blk.down_proj.weight.copy_(src_blk.down_proj.weight[:, idx_t])
    return student


# =============================================================================
# Real Model Profiling (52K FP16 OpenVINO IR -> surgery_plan.json & kept_old_ids.json)
# =============================================================================


def build_kept_old_ids_manifest(
    *,
    src_152k_dir: Path,
    src_52k_fp16_dir: Path,
    dst_path: Path | None = None,
) -> dict[str, Any]:
    """Build `kept_old_ids.json` combining Stage-12 52K mapping + Stage-13.5 10 special token redefinitions."""
    kept_old_ids = recover_kept_old_ids(
        src_152k_dir=src_152k_dir,
        src_52k_fp16_dir=src_52k_fp16_dir,
        target_vocab_size=TARGET_VOCAB_SIZE,
    )
    cfg_52k = json.loads((src_52k_fp16_dir / "config.json").read_text(encoding="utf-8"))
    tok_52k = json.loads((src_52k_fp16_dir / "tokenizer.json").read_text(encoding="utf-8"))
    bpe_count = len(tok_52k["model"]["vocab"])
    added_count = len(tok_52k.get("added_tokens", []))
    assert bpe_count + added_count == TARGET_VOCAB_SIZE

    friction_by_id = {tid: fscore for tid, _tok, _nm, fscore in TRIAGE_V2_CLASS_SPECS}
    name_by_id = {tid: nm for tid, _tok, nm, _fscore in TRIAGE_V2_CLASS_SPECS}

    redefs: list[dict[str, Any]] = []
    for tid in sorted(TRIAGE_V2_REMAP_OLD_TO_NEW.keys()):
        old_tok, new_tok = TRIAGE_V2_REMAP_OLD_TO_NEW[tid]
        redefs.append(
            {
                "new_id": int(tid),
                "old_152k_id": int(kept_old_ids[tid]),
                "old_token": old_tok,
                "new_token": new_tok,
                "special": False,
                "role": "trigger" if tid == TRIAGE_TRIGGER_ID else name_by_id.get(tid, "class"),
                "cloud_friction_score": float(friction_by_id.get(tid, 0.0)),
            }
        )

    manifest = {
        "schema_version": "stage14a_kept_old_ids_v1",
        "source_model_hf_id": "Qwen/Qwen3-1.7B",
        "source_vocab_size": 151936,
        "target_vocab_size": TARGET_VOCAB_SIZE,
        "target_bpe_count": bpe_count,
        "target_added_count": added_count,
        "bos_token_id": cfg_52k.get("bos_token_id"),
        "eos_token_id": cfg_52k.get("eos_token_id"),
        "pad_token_id": cfg_52k.get("pad_token_id"),
        "triage_trigger_id": TRIAGE_TRIGGER_ID,
        "triage_trigger_token": TRIAGE_TRIGGER_TOKEN,
        "triage_v2_redefinitions": redefs,
        "kept_old_ids": kept_old_ids,
        "kept_old_ids_sha256": hashlib.sha256(
            json.dumps(kept_old_ids, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    if dst_path is not None:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return manifest


def _audit_texts_zero_leak(texts: Sequence[str]) -> dict[str, Any]:
    """Assert 0 occurrences of all 88 forbidden benchmark tokens across calibration texts."""
    import re

    forbidden = collect_zero_leak_forbidden_tokens()
    hits: list[dict[str, Any]] = []
    for idx, txt in enumerate(texts):
        low = txt.lower()
        for tok in forbidden:
            if tok.isdigit():
                matched = bool(re.search(rf"(?<![0-9]){re.escape(tok)}(?![0-9])", txt))
            else:
                matched = tok.lower() in low
            if matched:
                hits.append({"idx": idx, "token": tok, "preview": txt[:80]})
                break
        if len(hits) >= 10:
            break
    assert len(hits) == 0, f"Calibration zero-leak violation: {hits[:5]}"
    return {
        "checked_texts": len(texts),
        "checked_forbidden_tokens": len(forbidden),
        "leak_hits": 0,
        "zero_leak_verified": True,
    }


def _compile_ov_model_best_device(core: Any, ov_model: Any, preferred_device: str = "GPU") -> tuple[Any, str]:
    avail = list(core.available_devices)
    order = [preferred_device.upper(), "CPU"] if preferred_device.upper() != "CPU" else ["CPU"]
    last_err: Exception | None = None
    for dev in order:
        if dev not in avail:
            continue
        try:
            compiled = core.compile_model(ov_model, dev)
            return compiled, dev
        except Exception as exc:
            last_err = exc
            print(f"[Stage-14A surgery] Compile on {dev} failed ({exc}), falling back...", flush=True)
    raise RuntimeError(f"Failed to compile OpenVINO profiler model on any device: {last_err}")


def profile_52k_fp16_ir_and_build_surgery_plan(
    *,
    src_52k_fp16_dir: Path,
    src_152k_dir: Path,
    output_dir: Path,
    target_num_layers: int = TARGET_NUM_HIDDEN_LAYERS,
    target_intermediate_size: int = TARGET_INTERMEDIATE_SIZE,
    pinned_layers: Sequence[int] = DEFAULT_PINNED_LAYERS,
    teacher_sensor_layer_idx: int = TEACHER_SENSOR_LAYER_IDX,
    preferred_device: str = "GPU",
    max_seq_len: int = 384,
    force: bool = False,
) -> dict[str, Any]:
    """Profile real `qwen3-1.7b-52k-fp16-ov` on zero-leak 96 samples to generate:
      - `output_dir/kept_old_ids.json`
      - `output_dir/surgery_plan.json`

    Read-only on `src_52k_fp16_dir` and `src_152k_dir`.
    """
    plan_path = output_dir / "surgery_plan.json"
    kept_ids_path = output_dir / "kept_old_ids.json"
    if (not force) and plan_path.exists() and kept_ids_path.exists():
        cached = json.loads(plan_path.read_text(encoding="utf-8"))
        cached["reused_existing"] = True
        return cached

    import openvino as ov
    from openvino import opset13
    from transformers import AutoTokenizer
    from poc_b_socket.run_stage6_quant_and_daemon import build_zero_leak_96_samples

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    xml_path = src_52k_fp16_dir / "openvino_model.xml"
    assert xml_path.exists(), f"Missing 52K FP16 IR: {xml_path}"

    cfg = json.loads((src_52k_fp16_dir / "config.json").read_text(encoding="utf-8"))
    num_src_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    src_intermediate = int(cfg["intermediate_size"])
    assert num_src_layers == 28 and hidden_size == 2048 and src_intermediate == 6144, (
        f"Unexpected source arch: layers={num_src_layers}, d={hidden_size}, ff={src_intermediate}"
    )

    print("[Stage-14A 1/4] Building kept_old_ids.json (52,224 vocab + 10 Stage-13.5 triage tokens)...", flush=True)
    kept_manifest = build_kept_old_ids_manifest(
        src_152k_dir=src_152k_dir,
        src_52k_fp16_dir=src_52k_fp16_dir,
        dst_path=kept_ids_path,
    )

    print("[Stage-14A 2/4] Tokenizing & zero-leak auditing 96 calibration conversations...", flush=True)
    samples = build_zero_leak_96_samples()
    hf_tok = AutoTokenizer.from_pretrained(str(src_52k_fp16_dir))
    calib_texts: list[str] = []
    token_seqs: list[list[int]] = []
    for conv in samples:
        txt = hf_tok.apply_chat_template(
            list(conv), tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        calib_texts.append(txt)
        ids = hf_tok.encode(txt, add_special_tokens=False)[:max_seq_len]
        assert len(ids) >= 8
        token_seqs.append(ids)
    calib_leak_audit = _audit_texts_zero_leak(calib_texts)
    total_calib_tokens = sum(len(s) for s in token_seqs)
    print(
        f"  -> {len(token_seqs)} conversations, {total_calib_tokens} total tokens "
        f"(avg={total_calib_tokens / len(token_seqs):.1f}, max={max(len(s) for s in token_seqs)}), "
        f"zero-leak verified ({calib_leak_audit['checked_forbidden_tokens']} forbidden tokens = 0 hits).",
        flush=True,
    )

    # Read OpenVINO IR once to locate all tap nodes and down_proj weights
    core = ov.Core()
    base_model = core.read_model(str(xml_path))

    embed_gather_op = None
    layer_add1_ops: dict[int, Any] = {}
    layer_mlp_mul_ops: dict[int, Any] = {}
    down_proj_col_norms: dict[int, np.ndarray] = {}

    for op in base_model.get_ops():
        otype = op.get_type_name()
        nm = op.get_friendly_name()
        if otype == "Gather" and "embed_tokens" in nm:
            embed_gather_op = op
        elif otype == "Add" and "/aten::add/Add_1" in nm:
            for l in range(num_src_layers):
                if nm.endswith(f"layers.{l}/aten::add/Add_1"):
                    layer_add1_ops[l] = op
                    break
        elif otype == "Multiply" and ".mlp/aten::mul/Multiply" in nm:
            for l in range(num_src_layers):
                if nm.endswith(f"layers.{l}.mlp/aten::mul/Multiply"):
                    layer_mlp_mul_ops[l] = op
                    break
        elif otype == "Constant" and ".mlp.down_proj." in nm:
            for l in range(num_src_layers):
                if f"layers.{l}.mlp.down_proj." in nm:
                    w = np.asarray(op.data, dtype=np.float32)  # [2048, 6144]
                    assert w.shape == (hidden_size, src_intermediate), f"Layer {l} down_proj shape {w.shape}"
                    down_proj_col_norms[l] = np.linalg.norm(w.astype(np.float64), axis=0)
                    break

    assert embed_gather_op is not None, "Could not locate embed_tokens Gather node"
    assert len(layer_add1_ops) == num_src_layers, f"Found {len(layer_add1_ops)}/{num_src_layers} Add_1 nodes"
    assert len(layer_mlp_mul_ops) == num_src_layers, f"Found {len(layer_mlp_mul_ops)}/{num_src_layers} MLP mul nodes"
    assert len(down_proj_col_norms) == num_src_layers, f"Found {len(down_proj_col_norms)}/{num_src_layers} down_proj weights"

    # ---- Pass 1: 28-Layer Block Influence (BI_l) ----
    t_bi0 = time.perf_counter()
    print(f"[Stage-14A 3/4] Measuring 28-layer Block Influence (BI_l) on {preferred_device}...", flush=True)
    bi_results = [opset13.result(embed_gather_op.output(0), name="tap_embed_h0")]
    for l in range(num_src_layers):
        bi_results.append(opset13.result(layer_add1_ops[l].output(0), name=f"tap_layer_{l}_out"))

    bi_model = ov.Model(bi_results, base_model.get_sinks(), base_model.get_parameters(), "stage14a_bi_profiler")
    bi_model.validate_nodes_and_infer_types()
    bi_compiled, bi_dev = _compile_ov_model_best_device(core, bi_model, preferred_device=preferred_device)
    bi_req = bi_compiled.create_infer_request()
    in_names = {inp.any_name for inp in bi_compiled.inputs}

    sum_cos = np.zeros(num_src_layers, dtype=np.float64)
    tok_count_bi = 0
    for idx, seq_ids in enumerate(token_seqs):
        bi_req.reset_state()
        seq_len = len(seq_ids)
        feed: dict[str, np.ndarray] = {}
        if "input_ids" in in_names:
            feed["input_ids"] = np.asarray([seq_ids], dtype=np.int64)
        if "attention_mask" in in_names:
            feed["attention_mask"] = np.ones((1, seq_len), dtype=np.int64)
        if "position_ids" in in_names:
            feed["position_ids"] = np.arange(seq_len, dtype=np.int64)[None, :]
        if "beam_idx" in in_names:
            feed["beam_idx"] = np.zeros((1,), dtype=np.int32)
        bi_req.infer(feed)

        h_prev = np.asarray(bi_req.get_output_tensor(0).data, dtype=np.float32)[0]  # [S, 2048]
        prev_norm = np.maximum(np.linalg.norm(h_prev.astype(np.float64), axis=-1), 1e-12)
        for l in range(num_src_layers):
            h_curr = np.asarray(bi_req.get_output_tensor(l + 1).data, dtype=np.float32)[0]
            curr_norm = np.maximum(np.linalg.norm(h_curr.astype(np.float64), axis=-1), 1e-12)
            dot = np.sum(h_prev.astype(np.float64) * h_curr.astype(np.float64), axis=-1)
            cos = np.clip(dot / (prev_norm * curr_norm), -1.0, 1.0)
            sum_cos[l] += float(np.sum(cos))
            h_prev = h_curr
            prev_norm = curr_norm
        tok_count_bi += seq_len
        if (idx + 1) % 32 == 0 or (idx + 1) == len(token_seqs):
            print(f"  [BI/{bi_dev}] {idx + 1}/{len(token_seqs)} samples ({time.perf_counter() - t_bi0:.1f}s)", flush=True)

    bi_scores = [float(1.0 - sum_cos[l] / max(1, tok_count_bi)) for l in range(num_src_layers)]
    layer_sel = select_kept_layers_by_bi(
        bi_scores,
        target_num_layers=target_num_layers,
        pinned_layers=pinned_layers,
        teacher_sensor_layer_idx=teacher_sensor_layer_idx,
    )
    kept_layers: list[int] = layer_sel["kept_layer_indices"]
    dropped_layers: list[int] = layer_sel["dropped_layer_indices"]
    bi_elapsed_s = round(time.perf_counter() - t_bi0, 2)
    print(
        f"  -> BI complete in {bi_elapsed_s}s ({bi_dev}): dropped 6 layers={dropped_layers}, "
        f"kept 22 layers, teacher layer_{teacher_sensor_layer_idx} -> student layer_{layer_sel['student_sensor_layer_idx']}.",
        flush=True,
    )

    del bi_req, bi_compiled, bi_model
    gc.collect()

    # ---- Pass 2: SwiGLU FFN Channel Importance for Kept 22 Layers (6,144 -> 4,608) ----
    t_ffn0 = time.perf_counter()
    print(
        f"[Stage-14A 4/4] Measuring SwiGLU FFN channel importance (6,144 -> {target_intermediate_size}) "
        f"for {len(kept_layers)} kept layers...",
        flush=True,
    )
    # Re-read clean base_model so result graph is pristine
    del base_model
    gc.collect()
    base_model2 = core.read_model(str(xml_path))
    mlp_ops_2: dict[int, Any] = {}
    for op in base_model2.get_ops():
        if op.get_type_name() == "Multiply" and ".mlp/aten::mul/Multiply" in op.get_friendly_name():
            nm = op.get_friendly_name()
            for l in kept_layers:
                if nm.endswith(f"layers.{l}.mlp/aten::mul/Multiply"):
                    mlp_ops_2[l] = op
                    break
    assert len(mlp_ops_2) == len(kept_layers)

    ffn_results = [opset13.result(mlp_ops_2[l].output(0), name=f"tap_ffn_act_{l}") for l in kept_layers]
    ffn_model = ov.Model(ffn_results, base_model2.get_sinks(), base_model2.get_parameters(), "stage14a_ffn_profiler")
    ffn_model.validate_nodes_and_infer_types()
    ffn_compiled, ffn_dev = _compile_ov_model_best_device(core, ffn_model, preferred_device=preferred_device)
    ffn_req = ffn_compiled.create_infer_request()
    in_names_ffn = {inp.any_name for inp in ffn_compiled.inputs}

    sum_abs_act = {l: np.zeros(src_intermediate, dtype=np.float64) for l in kept_layers}
    tok_count_ffn = 0
    for idx, seq_ids in enumerate(token_seqs):
        ffn_req.reset_state()
        seq_len = len(seq_ids)
        feed = {}
        if "input_ids" in in_names_ffn:
            feed["input_ids"] = np.asarray([seq_ids], dtype=np.int64)
        if "attention_mask" in in_names_ffn:
            feed["attention_mask"] = np.ones((1, seq_len), dtype=np.int64)
        if "position_ids" in in_names_ffn:
            feed["position_ids"] = np.arange(seq_len, dtype=np.int64)[None, :]
        if "beam_idx" in in_names_ffn:
            feed["beam_idx"] = np.zeros((1,), dtype=np.int32)
        ffn_req.infer(feed)
        for out_i, l in enumerate(kept_layers):
            act = np.asarray(ffn_req.get_output_tensor(out_i).data, dtype=np.float32)[0]  # [S, 6144]
            sum_abs_act[l] += np.sum(np.abs(act.astype(np.float64)), axis=0)
        tok_count_ffn += seq_len
        if (idx + 1) % 32 == 0 or (idx + 1) == len(token_seqs):
            print(f"  [FFN/{ffn_dev}] {idx + 1}/{len(token_seqs)} samples ({time.perf_counter() - t_ffn0:.1f}s)", flush=True)

    ffn_kept_indices: dict[str, list[int]] = {}
    ffn_importance_summary: dict[str, dict[str, float]] = {}
    for l in kept_layers:
        mean_abs = sum_abs_act[l] / max(1, tok_count_ffn)
        imp = mean_abs * down_proj_col_norms[l]
        kept_ch = select_ffn_kept_indices_from_scores(
            imp, target_intermediate_size=target_intermediate_size, require_256_align=True
        )
        ffn_kept_indices[str(l)] = kept_ch
        kept_mask = np.zeros(src_intermediate, dtype=bool)
        kept_mask[kept_ch] = True
        total_imp = float(np.sum(imp))
        retained_imp = float(np.sum(imp[kept_mask]))
        ffn_importance_summary[str(l)] = {
            "retained_mass_pct": round(100.0 * retained_imp / max(1e-12, total_imp), 2),
            "min_kept_score": round(float(np.min(imp[kept_mask])), 6),
            "max_dropped_score": round(float(np.max(imp[~kept_mask])), 6),
            "mean_kept_score": round(float(np.mean(imp[kept_mask])), 6),
            "mean_dropped_score": round(float(np.mean(imp[~kept_mask])), 6),
        }

    ffn_elapsed_s = round(time.perf_counter() - t_ffn0, 2)
    del ffn_req, ffn_compiled, ffn_model, base_model2
    gc.collect()

    stock_152k_params = compute_qwen3_exact_param_count(
        vocab_size=151936,
        hidden_size=2048,
        num_hidden_layers=28,
        intermediate_size=6144,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        tie_word_embeddings=True,
    )
    teacher_52k_params = compute_qwen3_exact_param_count(
        vocab_size=TARGET_VOCAB_SIZE,
        hidden_size=2048,
        num_hidden_layers=28,
        intermediate_size=6144,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        tie_word_embeddings=True,
    )
    exact_param_count = compute_qwen3_exact_param_count(
        vocab_size=TARGET_VOCAB_SIZE,
        hidden_size=TARGET_HIDDEN_SIZE,
        num_hidden_layers=target_num_layers,
        intermediate_size=target_intermediate_size,
        num_attention_heads=TARGET_NUM_ATTENTION_HEADS,
        num_key_value_heads=TARGET_NUM_KEY_VALUE_HEADS,
        head_dim=TARGET_HEAD_DIM,
        tie_word_embeddings=True,
    )

    plan = {
        "schema_version": "stage14a_surgery_plan_v1",
        "model_codename": "EK-1.0B-52K",
        "source_hf_model_id": "Qwen/Qwen3-1.7B",
        "source_ov_model_name": src_52k_fp16_dir.name,
        "target_arch": {
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "vocab_size": TARGET_VOCAB_SIZE,
            "hidden_size": TARGET_HIDDEN_SIZE,
            "num_hidden_layers": target_num_layers,
            "intermediate_size": target_intermediate_size,
            "num_attention_heads": TARGET_NUM_ATTENTION_HEADS,
            "num_key_value_heads": TARGET_NUM_KEY_VALUE_HEADS,
            "head_dim": TARGET_HEAD_DIM,
            "tie_word_embeddings": True,
            "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
        },
        "exact_param_count": exact_param_count,
        "exact_param_count_billions": round(exact_param_count / 1e9, 4),
        "stock_152k_param_count": stock_152k_params,
        "teacher_52k_param_count": teacher_52k_params,
        "param_reduction_vs_stock_pct": round((1.0 - exact_param_count / stock_152k_params) * 100.0, 2),
        "param_reduction_vs_52k_teacher_pct": round((1.0 - exact_param_count / teacher_52k_params) * 100.0, 2),
        "pinned_layer_indices": layer_sel["pinned_layer_indices"],
        "kept_layer_indices": kept_layers,
        "dropped_layer_indices": dropped_layers,
        "teacher_sensor_layer_idx": int(teacher_sensor_layer_idx),
        "student_sensor_layer_idx": int(layer_sel["student_sensor_layer_idx"]),
        "layer_bi_scores": layer_sel["layer_bi_scores"],
        "layer_bi_ranking_asc": layer_sel["layer_bi_ranking_asc"],
        "ffn_kept_indices": ffn_kept_indices,
        "ffn_importance_summary": ffn_importance_summary,
        "avg_ffn_retained_mass_pct": round(
            float(np.mean([v["retained_mass_pct"] for v in ffn_importance_summary.values()])), 2
        ),
        "profiling_metadata": {
            "calib_samples": len(token_seqs),
            "calib_total_tokens": total_calib_tokens,
            "max_seq_len": max_seq_len,
            "bi_device": bi_dev,
            "bi_elapsed_s": bi_elapsed_s,
            "ffn_device": ffn_dev,
            "ffn_elapsed_s": ffn_elapsed_s,
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "calib_zero_leak_audit": calib_leak_audit,
            "kept_old_ids_sha256": kept_manifest["kept_old_ids_sha256"],
        },
    }
    plan_path.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Stage-14A] Saved surgery_plan.json ({exact_param_count:,} params = {plan['exact_param_count_billions']}B, "
        f"-{plan['param_reduction_vs_stock_pct']}% vs stock 1.72B, avg FFN mass retained={plan['avg_ffn_retained_mass_pct']}%).",
        flush=True,
    )
    return plan


# =============================================================================
# Stage-14C Track 14C-1: Copy-Aware 2-Candidate Pareto Surgery, Copy-Anchor
# Token Weighting, 4-Term Distillation Loss, INT4 FakeQuant STE & Length Bucketing
# =============================================================================

STAGE14C_PINNED_LAYERS: tuple[int, ...] = (0, 1, 18, 27)
STAGE14C_PARETO_SPECS: dict[str, dict[str, Any]] = {
    "ek1b_v2": {
        "plan_key": "ek1b_v2",
        "model_codename": "EK-1.0B-52K-v2",
        "ov_prefix": "ek-1.0b-52k-v2",
        "output_zip_name": "ek_1b_52k_v2_distilled_fp16.zip",
        "output_sha_name": "ek_1b_52k_v2_distilled_fp16.sha256",
        "num_hidden_layers": 22,
        "intermediate_size": 4608,  # 18 * 256
        "expected_exact_params": 1_006_730_752,
    },
    "ek116b": {
        "plan_key": "ek116b",
        "model_codename": "EK-1.16B-52K",
        "ov_prefix": "ek-1.16b-52k",
        "output_zip_name": "ek_116b_52k_distilled_fp16.zip",
        "output_sha_name": "ek_116b_52k_distilled_fp16.sha256",
        "num_hidden_layers": 24,
        "intermediate_size": 5120,  # 20 * 256
        "expected_exact_params": 1_164_025_856,
    },
}

PROD_VOICE_SYSTEM_HEADER: str = "You are the local Persona Voice layer of engram-kernel-ai."

_COPY_ANCHOR_RE = None


def _get_copy_anchor_regex() -> Any:
    global _COPY_ANCHOR_RE
    if _COPY_ANCHOR_RE is None:
        import re

        _COPY_ANCHOR_RE = re.compile(
            r"<REDACTED_SECRET_\d+>"
            r"|<LOCAL_PATH_\d+>"
            r"|`([^`\n]{1,96})`"
            r"|0x[0-9A-Fa-f]{2,16}"
            r"|\b\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?\b"
            r"|[A-Za-z]:\\[^\s`'\"<>|]+"
            r"|\.[A-Za-z0-9]{2,8}\b"
            r"|\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b"
            r"|\b[A-Z][A-Z0-9_]{2,}\b"
            r"|\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"
            r"|\b[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-90-9]*)+[A-Za-z0-9_]*\b"
            r"|\b\d+(?:\.\d+)?\b"
        )
    return _COPY_ANCHOR_RE


def extract_prompt_copy_anchors(prompt_text: str) -> list[str]:
    """Extract high-entropy ASCII identifiers, types, hex/numeric literals, paths, and placeholders from prompt."""
    pat = _get_copy_anchor_regex()
    anchors: set[str] = set()
    stop_low = {
        "user", "system", "assistant", "the", "and", "for", "with", "from", "that", "this",
        "only", "below", "true", "false", "none", "null", "json", "verified_facts", "user_query",
        "missing_symbols_in_l2", "searched_empty",
    }
    for m in pat.finditer(prompt_text or ""):
        raw = m.group(1) if m.group(1) is not None else m.group(0)
        tok = raw.strip(" ,;()[]{}\"'")
        if not tok:
            continue
        if tok.lower() in stop_low:
            continue
        if len(tok) == 1 and not tok.isdigit():
            continue
        anchors.add(tok)
        # Also include sub-parts of qualified names like `Module.Method` or `Type<T>`
        if "." in tok and not tok.startswith(".") and not tok[0].isdigit():
            for part in tok.split("."):
                if len(part) >= 3 and part.lower() not in stop_low:
                    anchors.add(part)
    # Sort longest first so greedy span marking prefers full identifiers
    return sorted(anchors, key=len, reverse=True)


def compute_copy_anchor_token_weights(
    *,
    prompt_text: str,
    response_text: str,
    response_token_ids: Sequence[int],
    tokenizer: Any,
    copy_weight: float = 3.0,
    base_weight: float = 1.0,
    explicit_anchors: Sequence[str] = (),
) -> list[float]:
    """Assign `copy_weight` (default 3.0) to response token positions overlapping prompt copy-anchors, else `base_weight` (1.0)."""
    n_tok = len(response_token_ids)
    if n_tok == 0:
        return []
    anchors = list(dict.fromkeys([*explicit_anchors, *extract_prompt_copy_anchors(prompt_text)]))
    if not anchors:
        return [float(base_weight)] * n_tok

    # Mark character spans in response_text that match any prompt anchor (exact substring match)
    resp = response_text or ""
    char_marked = bytearray(len(resp))
    for anc in anchors:
        if not anc or len(anc) > len(resp):
            continue
        start = 0
        alen = len(anc)
        while True:
            pos = resp.find(anc, start)
            if pos < 0:
                break
            # For pure numeric tokens, enforce digit boundary so "12" does not match inside "1234"
            if anc.isdigit():
                left_ok = (pos == 0) or (not resp[pos - 1].isdigit())
                right_ok = (pos + alen == len(resp)) or (not resp[pos + alen].isdigit())
                if not (left_ok and right_ok):
                    start = pos + 1
                    continue
            for c_i in range(pos, pos + alen):
                char_marked[c_i] = 1
            start = pos + alen

    if not any(char_marked):
        return [float(base_weight)] * n_tok

    # Map token indices onto character offsets in response_text using tokenizer offsets or cumulative decode
    weights = [float(base_weight)] * n_tok
    offsets: list[tuple[int, int]] | None = None
    try:
        enc = tokenizer(resp, add_special_tokens=False, return_offsets_mapping=True)
        enc_ids = list(enc["input_ids"])
        enc_off = list(enc["offset_mapping"])
        if len(enc_ids) == n_tok and enc_ids == list(response_token_ids):
            offsets = [(int(a), int(b)) for a, b in enc_off]
    except Exception:
        offsets = None

    if offsets is not None:
        for i, (s_c, e_c) in enumerate(offsets):
            if e_c > s_c and s_c < len(char_marked):
                if any(char_marked[s_c : min(e_c, len(char_marked))]):
                    weights[i] = float(copy_weight)
        return weights

    # Fallback: incremental cursor decode (works with any mock/custom tokenizer without offset_mapping)
    cursor = 0
    for i, tid in enumerate(response_token_ids):
        piece = tokenizer.decode([int(tid)], skip_special_tokens=False)
        if not piece:
            continue
        found = resp.find(piece, cursor)
        if found >= 0:
            s_c, e_c = found, found + len(piece)
            cursor = e_c
            if any(char_marked[s_c : min(e_c, len(char_marked))]):
                weights[i] = float(copy_weight)
        else:
            stripped = piece.strip()
            if stripped and any((stripped in a) or (a in stripped) for a in anchors if len(a) >= 2):
                weights[i] = float(copy_weight)
    return weights


def int4_fake_quant_ste(weight: Any, group_size: int = 128) -> Any:
    """Pure-PyTorch symmetric INT4 [-8, 7] per-group FakeQuant with Straight-Through Estimator (STE)."""
    import torch

    orig_shape = weight.shape
    orig_dtype = weight.dtype
    w = weight.float()
    in_dim = w.shape[-1]
    pad = (group_size - (in_dim % group_size)) % group_size
    if pad > 0:
        w_padded = torch.nn.functional.pad(w, (0, pad))
    else:
        w_padded = w

    g_shape = (*w_padded.shape[:-1], w_padded.shape[-1] // group_size, group_size)
    wg = w_padded.reshape(g_shape)
    max_abs = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = max_abs / 7.0
    q = torch.clamp(torch.round(wg / scale), -8.0, 7.0)
    deq = (q * scale).reshape(w_padded.shape)
    if pad > 0:
        deq = deq[..., :in_dim]
    deq = deq.reshape(orig_shape).to(dtype=orig_dtype)
    return weight + (deq - weight).detach()


def attach_int4_fake_quant_ste_hooks(model: Any, *, group_size: int = 128) -> list[Any]:
    """Wrap Transformer Linear layers with stateless, reentrant-safe INT4 FakeQuant STE forward (excluding embed_tokens/lm_head)."""
    import torch.nn as nn
    import torch.nn.functional as F

    handles: list[Any] = []
    target_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    class _QATRestoreHandle:
        def __init__(self, mod: nn.Module, orig_forward: Any) -> None:
            self._mod = mod
            self._orig_forward = orig_forward
            self._removed = False

        def remove(self) -> None:
            if not self._removed:
                object.__setattr__(self._mod, "forward", self._orig_forward)
                self._removed = True

    def _make_wrapped_forward(mod: nn.Module, gs: int):
        def _wrapped_forward(x: Any) -> Any:
            w_fq = int4_fake_quant_ste(mod.weight, group_size=gs)
            return F.linear(x, w_fq, mod.bias)

        return _wrapped_forward

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(name.endswith(suf) for suf in target_suffixes):
            orig_fwd = mod.forward
            object.__setattr__(mod, "forward", _make_wrapped_forward(mod, group_size))
            handles.append(_QATRestoreHandle(mod, orig_fwd))
    return handles


def remove_hooks(handles: Sequence[Any]) -> None:
    for h in handles:
        try:
            h.remove()
        except Exception:
            pass


def compute_stage14c_4term_distill_loss(
    *,
    student_logits: Any,
    teacher_logits: Any,
    labels: Any,
    token_weights: Any,
    student_anchor_hiddens: Sequence[Any],
    teacher_anchor_hiddens: Sequence[Any],
    student_sensor_hidden: Any,
    teacher_sensor_hidden: Any,
    attention_mask: Any | None = None,
    alpha_ce: float = 0.50,
    alpha_kl: float = 0.50,
    alpha_hid: float = 0.20,
    alpha_sensor: float = 0.15,
    temperature: float = 2.0,
) -> dict[str, Any]:
    """Compute Stage-14C 4-term Copy-Weighted composite distillation loss:
      L = 0.50 * L_CE^(w) + 0.50 * L_KL^(w) + 0.20 * L_hid + 0.15 * (1 - cos(h_S[sens], h_T[18]))
    """
    import torch
    import torch.nn.functional as F

    s_logits = student_logits[:, :-1, :].float()
    t_logits = teacher_logits[:, :-1, :].detach().float()
    shift_labels = labels[:, 1:]
    shift_weights = token_weights[:, 1:].float()

    valid = shift_labels != -100
    if bool(valid.any()):
        s_sel = s_logits[valid]
        t_sel = t_logits[valid]
        y_sel = shift_labels[valid]
        w_sel = shift_weights[valid].clamp_min(1e-6)
        w_sum = w_sel.sum().clamp_min(1e-6)

        ce_per_tok = F.cross_entropy(s_sel, y_sel, reduction="none")
        ce_loss = (ce_per_tok * w_sel).sum() / w_sum

        inv_t = 1.0 / float(temperature)
        log_p_s = F.log_softmax(s_sel * inv_t, dim=-1)
        p_t = F.softmax(t_sel * inv_t, dim=-1)
        kl_per_tok = F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1) * (float(temperature) ** 2)
        kl_loss = (kl_per_tok * w_sel).sum() / w_sum
    else:
        ce_loss = s_logits.sum() * 0.0
        kl_loss = s_logits.sum() * 0.0

    def _masked_cos_loss(h_s: Any, h_t: Any) -> tuple[Any, Any]:
        cs = F.cosine_similarity(h_s.float(), h_t.detach().float(), dim=-1)
        if attention_mask is not None:
            m = attention_mask.to(dtype=cs.dtype, device=cs.device)
            mc = (cs * m).sum() / m.sum().clamp_min(1.0)
        else:
            mc = cs.mean()
        return 1.0 - mc, mc

    assert len(student_anchor_hiddens) == len(teacher_anchor_hiddens) and len(student_anchor_hiddens) > 0
    hid_losses = []
    hid_cos_vals = []
    for hs_a, ht_a in zip(student_anchor_hiddens, teacher_anchor_hiddens):
        hl, hc = _masked_cos_loss(hs_a, ht_a)
        hid_losses.append(hl)
        hid_cos_vals.append(hc)
    hid_loss = sum(hid_losses) / float(len(hid_losses))
    hid_cos_mean = sum(hid_cos_vals) / float(len(hid_cos_vals))

    sensor_loss, sensor_cos_mean = _masked_cos_loss(student_sensor_hidden, teacher_sensor_hidden)

    total = (
        float(alpha_ce) * ce_loss
        + float(alpha_kl) * kl_loss
        + float(alpha_hid) * hid_loss
        + float(alpha_sensor) * sensor_loss
    )
    return {
        "loss": total,
        "ce_loss": ce_loss.detach(),
        "kl_loss": kl_loss.detach(),
        "hid_loss": hid_loss.detach(),
        "hid_cos_mean": hid_cos_mean.detach(),
        "sensor_loss": sensor_loss.detach(),
        "sensor_cos_mean": sensor_cos_mean.detach(),
    }


class LengthBucketBatchSampler:
    """Deterministic Length-Bucketed Batch Sampler (0 duplicates, 0 omissions per epoch)."""

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        *,
        bucket_mult: int = 32,
        shuffle: bool = True,
        seed: int = 20261226,
    ) -> None:
        assert batch_size >= 1
        self.lengths = [int(x) for x in lengths]
        self.batch_size = int(batch_size)
        self.bucket_size = max(self.batch_size, int(batch_size) * max(1, int(bucket_mult)))
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        import random

        n = len(self.lengths)
        indices = list(range(n))
        rng = random.Random(self.seed + self._epoch * 7919)
        if self.shuffle:
            # Add small jitter before sorting into mega-buckets so batches vary across epochs
            indices.sort(key=lambda i: self.lengths[i] + rng.uniform(-12.0, 12.0))
        else:
            indices.sort(key=lambda i: self.lengths[i])

        batches: list[list[int]] = []
        for start in range(0, n, self.bucket_size):
            chunk = indices[start : start + self.bucket_size]
            if self.shuffle:
                rng.shuffle(chunk)
            chunk.sort(key=lambda i: self.lengths[i])
            for b_start in range(0, len(chunk), self.batch_size):
                batches.append(chunk[b_start : b_start + self.batch_size])

        if self.shuffle:
            rng.shuffle(batches)
        self._epoch += 1
        for b in batches:
            yield b


def select_kept_layers_by_copy_and_bi(
    copy_delta_nll: Mapping[int, float] | Sequence[float],
    bi_scores: Sequence[float],
    *,
    target_num_layers: int = TARGET_NUM_HIDDEN_LAYERS,
    pinned_layers: Sequence[int] = STAGE14C_PINNED_LAYERS,
    teacher_sensor_layer_idx: int = TEACHER_SENSOR_LAYER_IDX,
    bi_weight: float = 0.5,
) -> dict[str, Any]:
    """Select kept layers maximizing composite score S_layer(l) = norm(DeltaL_copy(l)) + 0.5 * norm(BI_l)."""
    num_layers = len(bi_scores)
    assert 1 <= target_num_layers <= num_layers
    pinned_set = {int(i) for i in pinned_layers}
    assert int(teacher_sensor_layer_idx) in pinned_set

    if isinstance(copy_delta_nll, Mapping):
        delta_arr = [float(copy_delta_nll.get(i, 0.0)) for i in range(num_layers)]
    else:
        assert len(copy_delta_nll) == num_layers
        delta_arr = [float(x) for x in copy_delta_nll]

    candidates = [i for i in range(num_layers) if i not in pinned_set]
    num_drop = num_layers - target_num_layers
    assert len(candidates) >= num_drop

    def _minmax(vals: dict[int, float]) -> dict[int, float]:
        lo = min(vals.values())
        hi = max(vals.values())
        span = hi - lo
        if span <= 1e-12:
            return {k: 0.0 for k in vals}
        return {k: (v - lo) / span for k, v in vals.items()}

    cand_copy = {i: max(0.0, delta_arr[i]) for i in candidates}
    cand_bi = {i: float(bi_scores[i]) for i in candidates}
    norm_copy = _minmax(cand_copy)
    norm_bi = _minmax(cand_bi)

    composite: dict[int, float] = {}
    for i in candidates:
        composite[i] = float(norm_copy[i] + float(bi_weight) * norm_bi[i])

    # Drop lowest composite score layers (tie-break: drop deeper layer first to preserve early induction)
    candidates_sorted = sorted(candidates, key=lambda idx: (composite[idx], -idx))
    dropped = sorted(candidates_sorted[:num_drop])
    dropped_set = set(dropped)
    kept = [i for i in range(num_layers) if i not in dropped_set]
    student_sensor_idx = kept.index(int(teacher_sensor_layer_idx))

    # Choose 3 evenly spaced intermediate anchor layers (in addition to sensor layer & final h_norm)
    anchor_fracs = (0.25, 0.50, 0.75)
    student_anchor_layers: list[int] = []
    for frac in anchor_fracs:
        s_idx = max(1, min(len(kept) - 2, int(round(frac * (len(kept) - 1)))))
        if s_idx not in student_anchor_layers:
            student_anchor_layers.append(s_idx)
    teacher_anchor_layers = [kept[s_idx] for s_idx in student_anchor_layers]

    ranking = [
        {
            "layer_idx": i,
            "copy_delta_nll": round(delta_arr[i], 6),
            "bi_score": round(float(bi_scores[i]), 6),
            "norm_copy": round(norm_copy[i], 6) if i in norm_copy else None,
            "norm_bi": round(norm_bi[i], 6) if i in norm_bi else None,
            "composite_score": round(composite[i], 6) if i in composite else None,
            "pinned": bool(i in pinned_set),
            "kept": bool(i not in dropped_set),
            "student_layer_idx": (kept.index(i) if i not in dropped_set else None),
        }
        for i in sorted(range(num_layers), key=lambda x: (x in pinned_set, composite.get(x, 999.0)))
    ]
    return {
        "num_source_layers": num_layers,
        "target_num_layers": target_num_layers,
        "pinned_layer_indices": sorted(pinned_set),
        "kept_layer_indices": kept,
        "dropped_layer_indices": dropped,
        "teacher_sensor_layer_idx": int(teacher_sensor_layer_idx),
        "student_sensor_layer_idx": int(student_sensor_idx),
        "student_anchor_layer_indices": student_anchor_layers,
        "teacher_anchor_layer_indices": teacher_anchor_layers,
        "layer_copy_delta_nll": {str(i): round(delta_arr[i], 6) for i in range(num_layers)},
        "layer_bi_scores": {str(i): round(float(bi_scores[i]), 6) for i in range(num_layers)},
        "layer_composite_scores": {str(i): round(composite[i], 6) for i in candidates},
        "layer_ranking_asc": ranking,
    }


def build_zero_leak_copy_sensitivity_probes(count: int = 32, seed: int = 20261226) -> list[dict[str, Any]]:
    """Build 32 zero-leak Copy-Sensitivity probes (16 sibling-distractor SDK + 16 long Markdown enumeration)."""
    import random

    rng = random.Random(seed)
    sdk_families = [
        ("KestrelFS", "KFS", "MountVolume", "FlushJournal", "SealSnapshot", "VerifyExtent", "CompactSlab", "PinSegment"),
        ("LuminaNet", "LMN", "OpenChannel", "DrainFrame", "BindSocket", "RotateNonce", "ProbeLatency", "ResetStream"),
        ("BorealDB", "BDB", "CompactWal", "ScanBucket", "CommitTxn", "PruneEpoch", "SeekCursor", "MergePage"),
        ("QuartzRPC", "QRP", "DispatchFrame", "AcquireLease", "InvokeSlot", "CancelCall", "StreamChunk", "VerifySig"),
        ("CedarAudio", "CDA", "BindVoiceBus", "MixSubgraph", "FlushRing", "LockCodec", "ApplyGain", "RouteAux"),
        ("OrionKV", "OKV", "FlushSegment", "LookupShard", "AppendDelta", "EvictCold", "PinArena", "CheckQuota"),
        ("GraniteBus", "GRB", "DrainRing", "PublishEvent", "SubscribeKey", "SealTopic", "AckOffset", "TrimQueue"),
        ("TopazLog", "TPL", "RotateEpoch", "EmitRecord", "VerifyCrc", "ArchiveSpan", "IndexBatch", "SyncTail"),
    ]
    ret_types = ("StatusReceipt", "SlabHandle", "FrameCursor", "EpochToken", "ShardView", "BufferLease", "AuditStamp", "RingOffset")
    align_vals = (16, 32, 64, 128, 256, 512)
    probes: list[dict[str, Any]] = []
    half = count // 2

    for i in range(half):
        sdk, pfx, *methods = sdk_families[i % len(sdk_families)]
        sib_methods = list(methods)
        rng.shuffle(sib_methods)
        target_idx = i % len(sib_methods)
        target_m = sib_methods[target_idx]
        lines = []
        target_ret = ""
        target_align = 0
        target_err = ""
        target_hex = ""
        for j, mname in enumerate(sib_methods):
            rt = ret_types[(i + j * 3) % len(ret_types)]
            al = align_vals[(i + j * 2) % len(align_vals)]
            ec = f"{pfx}_ERR_{1100 + i * 17 + j * 7}"
            hx = f"0x{0x4100 + i * 31 + j * 13:04X}"
            lines.append(
                f"- [{sdk}_API_{j+1:02d} | {sdk}.{mname}]: シンボル `{sdk}.{mname}` の戻り値型は `{rt}`、"
                f"アライン境界は {al} bytes、マジック値は `{hx}`、失敗時エラーコードは `{ec}`。"
            )
            if j == target_idx:
                target_ret, target_align, target_err, target_hex = rt, al, ec, hx
        facts = "\n".join(lines)
        q = f"{sdk} の `{sdk}.{target_m}` の戻り値型・アライン境界・マジック値・エラーコードを正確に答えてください。"
        ans = (
            f"`{sdk}.{target_m}` の仕様は以下の通りです。\n"
            f"- 戻り値型: `{target_ret}`\n"
            f"- アライン境界: {target_align} bytes\n"
            f"- マジック値: `{target_hex}`\n"
            f"- エラーコード: `{target_err}`"
        )
        probes.append(
            {
                "probe_id": f"copy_sdk_{i:02d}",
                "kind": "sibling_distractor_sdk",
                "messages": [
                    {"role": "system", "content": PROD_VOICE_SYSTEM_HEADER + " Answer accurately using ONLY [VERIFIED_FACTS]."},
                    {"role": "user", "content": f"[USER_QUERY]: {q}\n[VERIFIED_FACTS]:\n{facts}"},
                    {"role": "assistant", "content": ans},
                ],
                "copy_anchors": [f"{sdk}.{target_m}", target_ret, str(target_align), target_hex, target_err],
            }
        )

    for i in range(count - half):
        sdk, pfx, *methods = sdk_families[(i + 3) % len(sdk_families)]
        snake_methods = [
            f"init_{pfx.lower()}_ctx",
            f"attach_{pfx.lower()}_ring",
            f"pin_{pfx.lower()}_arena",
            f"flush_{pfx.lower()}_frame",
            f"close_{pfx.lower()}_slot",
        ]
        forb_exts = (".wasm", ".kmod", ".scr", ".vbs", ".msi")
        sec_tag = f"<REDACTED_SECRET_{(i % 3) + 1}>"
        loc_tag = f"<LOCAL_PATH_{(i % 2) + 1}>"
        port_n = 7510 + i * 11
        limit_mb = 420 + i * 24
        chunk_1 = (
            f"- [{sdk}_DOC_01 | {sdk} Core Architecture]: {sdk} ランタイムは常駐メモリ上限 {limit_mb} MB、"
            f"ローカル管理ポート {port_n} で動作する。秘密鍵は `{sec_tag}`、設定パスは `{loc_tag}` としてそのまま保持すること。"
            + " " + "内部パイプラインは複数ステージの読み取り専用バッファをゼロコピー参照する設計であり、不必要な動的ヒープ再確保を行わない。" * 3
        )
        chunk_2 = (
            f"- [{sdk}_DOC_02 | {sdk} Mandatory Interface Methods]: 必須エクスポート関数は次の 5 個である: "
            + ", ".join(f"`{m}`" for m in snake_methods)
            + "。いずれか 1 つでも欠落している場合はロードを中断する。"
        )
        chunk_3 = (
            f"- [{sdk}_DOC_03 | {sdk} Pure-Data Security Policy]: パッケージ内には実行形式ファイル（"
            + ", ".join(f"`{e}`" for e in forb_exts)
            + f"）を含めてはならない。違反検知時は `{pfx}_SEC_DENIED_{i+10}` を返す。"
        )
        q = (
            f"{sdk} の必須エクスポート関数 5 個、常駐メモリ上限、禁止拡張子、"
            f"および違反時エラーコードを漏れなく列挙してください。"
        )
        ans = (
            f"{sdk} の仕様は以下の通りです。\n"
            f"- 必須エクスポート関数 (5 個): " + ", ".join(f"`{m}`" for m in snake_methods) + "\n"
            f"- 常駐メモリ上限: {limit_mb} MB（ポート {port_n}、パス `{loc_tag}`、認証 `{sec_tag}`）\n"
            f"- 禁止拡張子: " + ", ".join(f"`{e}`" for e in forb_exts) + "\n"
            f"- 違反時エラーコード: `{pfx}_SEC_DENIED_{i+10}`"
        )
        probes.append(
            {
                "probe_id": f"copy_md_{i:02d}",
                "kind": "long_markdown_enum",
                "messages": [
                    {"role": "system", "content": PROD_VOICE_SYSTEM_HEADER + " Answer accurately using ONLY [VERIFIED_FACTS]."},
                    {"role": "user", "content": f"[USER_QUERY]: {q}\n[VERIFIED_FACTS]:\n{chunk_1}\n{chunk_2}\n{chunk_3}"},
                    {"role": "assistant", "content": ans},
                ],
                "copy_anchors": [*snake_methods, str(limit_mb), str(port_n), sec_tag, loc_tag, *forb_exts, f"{pfx}_SEC_DENIED_{i+10}"],
            }
        )

    # Zero-leak audit excluding the fixed production system header string
    body_texts = [
        p["messages"][1]["content"] + "\n" + p["messages"][2]["content"]
        for p in probes
    ]
    _audit_texts_zero_leak(body_texts)
    return probes


def load_qwen3_pytorch_from_ov_fp16_ir(
    src_ov_fp16_dir: Path,
    *,
    device: str = "xpu",
) -> tuple[Any, str]:
    """Reconstruct a PyTorch FP16 `Qwen3ForCausalLM` directly from OpenVINO FP16 IR constants (zero HF download)."""
    import openvino as ov
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    xml_path = src_ov_fp16_dir / "openvino_model.xml"
    cfg_dict = json.loads((src_ov_fp16_dir / "config.json").read_text(encoding="utf-8"))
    num_layers = int(cfg_dict["num_hidden_layers"])

    core = ov.Core()
    ov_model = core.read_model(str(xml_path))
    const_by_name: dict[str, Any] = {}
    ops_by_name: dict[str, Any] = {}
    for op in ov_model.get_ops():
        nm = op.get_friendly_name()
        ops_by_name[nm] = op
        if op.get_type_name() == "Constant":
            const_by_name[nm] = op

    def _find_norm_np(mul_name: str) -> np.ndarray:
        op = ops_by_name.get(mul_name)
        assert op is not None, f"Norm Multiply op not found: {mul_name}"
        for iv in op.input_values():
            node = iv.get_node()
            if node.get_type_name() == "Constant":
                return np.asarray(node.data, dtype=np.float16).reshape(-1)
            if node.get_type_name() == "Convert" and node.get_input_size() > 0:
                inner = node.input_value(0).get_node()
                if inner.get_type_name() == "Constant":
                    return np.asarray(inner.data, dtype=np.float16).reshape(-1)
        raise AssertionError(f"Norm constant not found for {mul_name}")

    q_cfg = Qwen3Config(
        vocab_size=int(cfg_dict["vocab_size"]),
        hidden_size=int(cfg_dict["hidden_size"]),
        intermediate_size=int(cfg_dict["intermediate_size"]),
        num_hidden_layers=num_layers,
        num_attention_heads=int(cfg_dict["num_attention_heads"]),
        num_key_value_heads=int(cfg_dict["num_key_value_heads"]),
        head_dim=int(cfg_dict.get("head_dim", 128)),
        rms_norm_eps=float(cfg_dict.get("rms_norm_eps", 1e-6)),
        rope_theta=float(cfg_dict.get("rope_theta", 1000000.0)),
        tie_word_embeddings=True,
        use_cache=False,
    )
    pt_model = Qwen3ForCausalLM(q_cfg).to(dtype=torch.float16)
    with torch.no_grad():
        emb_np = np.asarray(const_by_name["self.model.embed_tokens._openvino_orig_weight"].data, dtype=np.float16)
        pt_model.model.embed_tokens.weight.data.copy_(torch.from_numpy(emb_np))
        pt_model.model.norm.weight.data.copy_(torch.from_numpy(_find_norm_np("__module.model.norm/aten::mul/Multiply_1")))

        for l in range(num_layers):
            layer = pt_model.model.layers[l]
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                c = const_by_name[f"self.model.layers.{l}.self_attn.{attr}._openvino_orig_weight"]
                getattr(layer.self_attn, attr).weight.data.copy_(torch.from_numpy(np.asarray(c.data, dtype=np.float16)))
            for attr in ("gate_proj", "up_proj", "down_proj"):
                c = const_by_name[f"self.model.layers.{l}.mlp.{attr}._openvino_orig_weight"]
                getattr(layer.mlp, attr).weight.data.copy_(torch.from_numpy(np.asarray(c.data, dtype=np.float16)))
            layer.input_layernorm.weight.data.copy_(
                torch.from_numpy(_find_norm_np(f"__module.model.layers.{l}.input_layernorm/aten::mul/Multiply_1"))
            )
            layer.post_attention_layernorm.weight.data.copy_(
                torch.from_numpy(_find_norm_np(f"__module.model.layers.{l}.post_attention_layernorm/aten::mul/Multiply_1"))
            )
            layer.self_attn.q_norm.weight.data.copy_(
                torch.from_numpy(_find_norm_np(f"__module.model.layers.{l}.self_attn.q_norm/aten::mul/Multiply_1"))
            )
            layer.self_attn.k_norm.weight.data.copy_(
                torch.from_numpy(_find_norm_np(f"__module.model.layers.{l}.self_attn.k_norm/aten::mul/Multiply_1"))
            )
        pt_model.tie_weights()

    del ov_model, const_by_name, ops_by_name
    gc.collect()

    chosen_dev = "cpu"
    if device.lower() == "xpu" and hasattr(torch, "xpu") and torch.xpu.is_available():
        chosen_dev = "xpu"
    elif device.lower() == "cuda" and torch.cuda.is_available():
        chosen_dev = "cuda"
    pt_model = pt_model.eval().to(device=chosen_dev, dtype=(torch.float16 if chosen_dev != "cpu" else torch.float32))
    return pt_model, chosen_dev


def profile_52k_copy_aware_pareto_plans(
    *,
    src_52k_fp16_dir: Path,
    src_152k_dir: Path,
    output_dir: Path,
    pinned_layers: Sequence[int] = STAGE14C_PINNED_LAYERS,
    teacher_sensor_layer_idx: int = TEACHER_SENSOR_LAYER_IDX,
    preferred_device: str = "xpu",
    copy_probe_count: int = 32,
    bi_weight: float = 0.5,
    force: bool = False,
) -> dict[str, Any]:
    """Measure Delta L_copy(l) + BI_l + combined FFN channel importance on Arc 140V XPU (or CPU)
    and emit `stage14c_pareto_plans.json` for Candidate-A (`ek1b_v2`: 22L/4608) & Candidate-B (`ek116b`: 24L/5120)."""
    plans_path = output_dir / "stage14c_pareto_plans.json"
    kept_ids_path = output_dir / "kept_old_ids.json"
    if (not force) and plans_path.exists() and kept_ids_path.exists():
        cached = json.loads(plans_path.read_text(encoding="utf-8"))
        cached["reused_existing"] = True
        return cached

    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer
    from poc_b_socket.run_stage6_quant_and_daemon import build_zero_leak_96_samples

    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src_52k_fp16_dir / "config.json").read_text(encoding="utf-8"))
    num_src_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    src_intermediate = int(cfg["intermediate_size"])
    assert num_src_layers == 28 and hidden_size == 2048 and src_intermediate == 6144

    print("[Stage-14C Track 14C-1] Step 1/4: Building kept_old_ids.json...", flush=True)
    kept_manifest = build_kept_old_ids_manifest(
        src_152k_dir=src_152k_dir,
        src_52k_fp16_dir=src_52k_fp16_dir,
        dst_path=kept_ids_path,
    )

    print(f"[Stage-14C Track 14C-1] Step 2/4: Loading qwen3-1.7b-52k PyTorch teacher on {preferred_device}...", flush=True)
    pt_model, active_dev = load_qwen3_pytorch_from_ov_fp16_ir(src_52k_fp16_dir, device=preferred_device)
    hf_tok = AutoTokenizer.from_pretrained(str(src_52k_fp16_dir))

    # Build 32 Copy-Sensitivity probes + 96 general calibration samples
    copy_probes = build_zero_leak_copy_sensitivity_probes(count=copy_probe_count)
    gen_samples = build_zero_leak_96_samples()

    probe_tensors: list[tuple[torch.Tensor, torch.Tensor]] = []
    probe_full_seqs: list[list[int]] = []
    for pr in copy_probes:
        msgs = pr["messages"]
        p_txt = hf_tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        f_txt = hf_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        p_ids = hf_tok.encode(p_txt, add_special_tokens=False)
        f_ids = hf_tok.encode(f_txt, add_special_tokens=False)[:1024]
        resp_ids = f_ids[len(p_ids) :]
        resp_txt = msgs[-1]["content"]
        w_resp = compute_copy_anchor_token_weights(
            prompt_text=msgs[1]["content"],
            response_text=resp_txt,
            response_token_ids=resp_ids,
            tokenizer=hf_tok,
            copy_weight=3.0,
            base_weight=0.0,
            explicit_anchors=pr["copy_anchors"],
        )
        # Keep strictly the identifier/copy token positions (> 0) for Delta L_copy(l)
        copy_mask = [0] * len(p_ids) + [1 if w > 0.0 else 0 for w in w_resp]
        if sum(copy_mask) == 0:
            copy_mask = [0] * len(p_ids) + [1] * len(resp_ids)
        probe_tensors.append(
            (
                torch.tensor([f_ids], dtype=torch.long, device=active_dev),
                torch.tensor([copy_mask], dtype=torch.bool, device=active_dev),
            )
        )
        probe_full_seqs.append(f_ids)

    gen_seqs: list[list[int]] = []
    for conv in gen_samples:
        txt = hf_tok.apply_chat_template(list(conv), tokenize=False, add_generation_prompt=False, enable_thinking=False)
        ids = hf_tok.encode(txt, add_special_tokens=False)[:384]
        gen_seqs.append(ids)

    # ---- Step 3/4: Measure BI_l and Combined SwiGLU FFN Channel Importance (96 general + 32 copy probes) ----
    print(
        f"[Stage-14C Track 14C-1] Step 3/4: Measuring BI_l + FFN channel importance "
        f"(96 general + {len(probe_full_seqs)} copy probes) on {active_dev}...",
        flush=True,
    )
    t_bi0 = time.perf_counter()
    sum_cos = np.zeros(num_src_layers, dtype=np.float64)
    sum_abs_act = {l: np.zeros(src_intermediate, dtype=np.float64) for l in range(num_src_layers)}
    total_toks = 0

    ffn_hooks = []

    def _make_down_pre_hook(layer_idx: int):
        def _hook(_mod: Any, inputs: tuple[Any, ...]) -> None:
            act = inputs[0].detach().float()  # [1, S, 6144]
            sum_abs_act[layer_idx] += act.abs().sum(dim=(0, 1)).cpu().numpy().astype(np.float64)

        return _hook

    for l in range(num_src_layers):
        ffn_hooks.append(pt_model.model.layers[l].mlp.down_proj.register_forward_pre_hook(_make_down_pre_hook(l)))

    all_seqs = gen_seqs + probe_full_seqs
    with torch.no_grad():
        for idx, seq in enumerate(all_seqs):
            inp = torch.tensor([seq], dtype=torch.long, device=active_dev)
            out = pt_model(input_ids=inp, output_hidden_states=True, use_cache=False)
            hs = out.hidden_states  # tuple of 29 tensors [1, S, 2048]
            for l in range(num_src_layers):
                a = hs[l][0].float()
                b = hs[l + 1][0].float()
                cos = F.cosine_similarity(a, b, dim=-1)
                sum_cos[l] += float(cos.sum().item())
            total_toks += len(seq)
            if (idx + 1) % 32 == 0 or (idx + 1) == len(all_seqs):
                print(f"  [BI+FFN/{active_dev}] {idx + 1}/{len(all_seqs)} seqs ({time.perf_counter() - t_bi0:.1f}s)", flush=True)

    remove_hooks(ffn_hooks)
    bi_scores = [float(1.0 - sum_cos[l] / max(1, total_toks)) for l in range(num_src_layers)]

    down_col_norms = {}
    for l in range(num_src_layers):
        w_d = pt_model.model.layers[l].mlp.down_proj.weight.detach().float().cpu().numpy().astype(np.float64)
        down_col_norms[l] = np.linalg.norm(w_d, axis=0)
    ffn_imp_by_layer = {
        l: (sum_abs_act[l] / max(1, total_toks)) * down_col_norms[l]
        for l in range(num_src_layers)
    }

    # ---- Step 4/4: Measure Single-Layer Bypass Identifier Copy NLL Degradation Delta L_copy(l) ----
    print(
        f"[Stage-14C Track 14C-1] Step 4/4: Measuring single-layer bypass Delta L_copy(l) "
        f"for l in {{2..26}}\\{{18}} across {len(probe_tensors)} copy probes on {active_dev}...",
        flush=True,
    )
    t_cp0 = time.perf_counter()

    @torch.no_grad()
    def _eval_copy_nll() -> float:
        tot_nll = 0.0
        tot_cnt = 0
        for ids_t, cmask_t in probe_tensors:
            out = pt_model(input_ids=ids_t, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = ids_t[:, 1:]
            mask = cmask_t[:, 1:]
            if bool(mask.any()):
                nll = F.cross_entropy(logits[mask], targets[mask], reduction="sum")
                tot_nll += float(nll.item())
                tot_cnt += int(mask.sum().item())
        return tot_nll / max(1, tot_cnt)

    base_copy_nll = _eval_copy_nll()
    print(f"  [Copy-Sensitivity] Baseline 28L identifier NLL = {base_copy_nll:.5f}", flush=True)

    pinned_set = {int(p) for p in pinned_layers}
    eval_layers = [l for l in range(2, num_src_layers - 1) if l != int(teacher_sensor_layer_idx)]
    copy_delta_nll: dict[int, float] = {l: 0.0 for l in range(num_src_layers)}

    for idx_l, l in enumerate(eval_layers):
        def _bypass_hook(_mod: Any, args: tuple[Any, ...], output: Any) -> Any:
            h_in = args[0]
            if isinstance(output, tuple):
                return (h_in,) + output[1:]
            return h_in

        handle = pt_model.model.layers[l].register_forward_hook(_bypass_hook)
        try:
            bypass_nll = _eval_copy_nll()
        finally:
            handle.remove()
        delta = float(bypass_nll - base_copy_nll)
        copy_delta_nll[l] = delta
        print(
            f"  [Copy-Bypass {idx_l + 1:02d}/{len(eval_layers)}] layer_{l:02d}: "
            f"bypass_nll={bypass_nll:.5f} | delta_L_copy={delta:+.5f} | BI={bi_scores[l]:.5f}",
            flush=True,
        )

    copy_elapsed_s = round(time.perf_counter() - t_cp0, 2)
    del pt_model, probe_tensors
    gc.collect()
    if active_dev == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.empty_cache()

    stock_152k_params = compute_qwen3_exact_param_count(
        vocab_size=151936, hidden_size=2048, num_hidden_layers=28, intermediate_size=6144
    )
    teacher_52k_params = compute_qwen3_exact_param_count(
        vocab_size=TARGET_VOCAB_SIZE, hidden_size=2048, num_hidden_layers=28, intermediate_size=6144
    )

    candidate_plans: dict[str, dict[str, Any]] = {}
    for pkey, spec in STAGE14C_PARETO_SPECS.items():
        n_l = int(spec["num_hidden_layers"])
        d_ff = int(spec["intermediate_size"])
        sel = select_kept_layers_by_copy_and_bi(
            copy_delta_nll,
            bi_scores,
            target_num_layers=n_l,
            pinned_layers=pinned_layers,
            teacher_sensor_layer_idx=teacher_sensor_layer_idx,
            bi_weight=bi_weight,
        )
        kept_l = sel["kept_layer_indices"]
        ffn_kept: dict[str, list[int]] = {}
        ffn_summ: dict[str, dict[str, float]] = {}
        for l in kept_l:
            imp = ffn_imp_by_layer[l]
            k_ch = select_ffn_kept_indices_from_scores(imp, target_intermediate_size=d_ff, require_256_align=True)
            ffn_kept[str(l)] = k_ch
            km = np.zeros(src_intermediate, dtype=bool)
            km[k_ch] = True
            ffn_summ[str(l)] = {
                "retained_mass_pct": round(100.0 * float(np.sum(imp[km])) / max(1e-12, float(np.sum(imp))), 2),
                "min_kept_score": round(float(np.min(imp[km])), 6),
                "max_dropped_score": round(float(np.max(imp[~km])), 6),
            }

        exact_params = compute_qwen3_exact_param_count(
            vocab_size=TARGET_VOCAB_SIZE,
            hidden_size=TARGET_HIDDEN_SIZE,
            num_hidden_layers=n_l,
            intermediate_size=d_ff,
            num_attention_heads=TARGET_NUM_ATTENTION_HEADS,
            num_key_value_heads=TARGET_NUM_KEY_VALUE_HEADS,
            head_dim=TARGET_HEAD_DIM,
            tie_word_embeddings=True,
        )
        assert exact_params == int(spec["expected_exact_params"]), (
            f"{pkey} exact_params={exact_params} != {spec['expected_exact_params']}"
        )

        candidate_plans[pkey] = {
            "schema_version": "stage14c_surgery_plan_v1",
            "plan_key": pkey,
            "model_codename": spec["model_codename"],
            "ov_prefix": spec["ov_prefix"],
            "output_zip_name": spec["output_zip_name"],
            "output_sha_name": spec["output_sha_name"],
            "source_hf_model_id": "Qwen/Qwen3-1.7B",
            "source_ov_model_name": src_52k_fp16_dir.name,
            "target_arch": {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "vocab_size": TARGET_VOCAB_SIZE,
                "hidden_size": TARGET_HIDDEN_SIZE,
                "num_hidden_layers": n_l,
                "intermediate_size": d_ff,
                "num_attention_heads": TARGET_NUM_ATTENTION_HEADS,
                "num_key_value_heads": TARGET_NUM_KEY_VALUE_HEADS,
                "head_dim": TARGET_HEAD_DIM,
                "tie_word_embeddings": True,
                "rms_norm_eps": float(cfg.get("rms_norm_eps", 1e-6)),
            },
            "exact_param_count": exact_params,
            "exact_param_count_billions": round(exact_params / 1e9, 4),
            "stock_152k_param_count": stock_152k_params,
            "teacher_52k_param_count": teacher_52k_params,
            "param_reduction_vs_stock_pct": round((1.0 - exact_params / stock_152k_params) * 100.0, 2),
            "param_reduction_vs_52k_teacher_pct": round((1.0 - exact_params / teacher_52k_params) * 100.0, 2),
            "pinned_layer_indices": sel["pinned_layer_indices"],
            "kept_layer_indices": kept_l,
            "dropped_layer_indices": sel["dropped_layer_indices"],
            "teacher_sensor_layer_idx": int(teacher_sensor_layer_idx),
            "student_sensor_layer_idx": int(sel["student_sensor_layer_idx"]),
            "student_anchor_layer_indices": sel["student_anchor_layer_indices"],
            "teacher_anchor_layer_indices": sel["teacher_anchor_layer_indices"],
            "layer_copy_delta_nll": sel["layer_copy_delta_nll"],
            "layer_bi_scores": sel["layer_bi_scores"],
            "layer_composite_scores": sel["layer_composite_scores"],
            "layer_ranking_asc": sel["layer_ranking_asc"],
            "ffn_kept_indices": ffn_kept,
            "ffn_importance_summary": ffn_summ,
            "avg_ffn_retained_mass_pct": round(
                float(np.mean([v["retained_mass_pct"] for v in ffn_summ.values()])), 2
            ),
        }
        print(
            f"[Stage-14C Plan/{pkey}] {spec['model_codename']}: {n_l}L / FFN={d_ff} / "
            f"{exact_params:,} ({exact_params/1e9:.4f}B, -{candidate_plans[pkey]['param_reduction_vs_stock_pct']}%) | "
            f"dropped={sel['dropped_layer_indices']} | sensor=18->{sel['student_sensor_layer_idx']} | "
            f"anchors(S->T)={list(zip(sel['student_anchor_layer_indices'], sel['teacher_anchor_layer_indices']))}",
            flush=True,
        )

    bundle_plans = {
        "schema_version": "stage14c_pareto_plans_v1",
        "device": active_dev,
        "base_copy_nll": round(base_copy_nll, 6),
        "copy_probe_count": len(copy_probes),
        "general_calib_count": len(gen_samples),
        "bi_weight": float(bi_weight),
        "copy_bypass_elapsed_s": copy_elapsed_s,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "kept_old_ids_sha256": kept_manifest["kept_old_ids_sha256"],
        "layer_copy_delta_nll": {str(l): round(copy_delta_nll[l], 6) for l in range(num_src_layers)},
        "layer_bi_scores": {str(l): round(bi_scores[l], 6) for l in range(num_src_layers)},
        "plans": candidate_plans,
    }
    plans_path.write_text(json.dumps(bundle_plans, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage-14C Track 14C-1] Saved {plans_path} in {bundle_plans['total_elapsed_s']}s.", flush=True)
    return bundle_plans
