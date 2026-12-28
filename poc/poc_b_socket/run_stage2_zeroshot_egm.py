"""Stage-2 Track B: Frozen Real Encoder + Unseen .egm Zero-Shot Generalization & Multi-Mod Overlay Audit.

Verifies the core Modding AI hypothesis without retraining backbone OR socket weights:
  1. Frozen Backbone (100% requires_grad=False, 0-bit mutation verified) + Frozen Real Text Encoder
     (e.g. intfloat/multilingual-e5-small via transformers AutoModel, mean-pool + L2 norm).
  2. Strict Train (Seed-A: 72 APIs across 4 namespaces) vs Completely Unseen Eval
     (Seed-B: 20 APIs across 2 disjoint namespaces, disjoint symbols, disjoint 3-tuples).
  3. Three-Way Comparison on Unseen Seed-B (zero backbone updates, zero socket updates):
       (a) Unmounted baseline
       (b) Zero-Shot Fast .egm (ek-compile equivalent: 1 encoder+projector forward, 0 grad steps)
       (c) Pro-Mode Slot-Only .egm (ek-compile --pro equivalent: 15-25 grad steps on ONLY the
           20x256 .egm slot vectors while backbone & socket stay 100% frozen)
  4. Multi-Mod Overlay Stack (6 simultaneous .egm cartridges via AimodLoader + EgmMultiModBlender):
       - Upper hotfix patch Mod (override_mode="replace") overriding 4 Seed-B APIs -> 0% old-value leak
       - 50 unrelated general sentences E2E Null-Safe check (< 0.5% false gate fire rate)
       - Full unmount 0-ULP exact restoration (max_logit_diff == 0.000000)

Usage:
  # Fast offline self-check (< 10s, synthetic MiniCausalLM + synthetic frozen encoder)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage2_zeroshot_egm.py --self-check

  # Full Stage-2 real-model experiment on Intel Arc 140V XPU (bfloat16)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage2_zeroshot_egm.py ^
      --model Qwen/Qwen3-1.7B --encoder intfloat/multilingual-e5-small --device xpu --dtype bfloat16
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader, ProfileConfig
from ek_core.egm_mmap import AnchorRecord, EgmCartridge, EgmMultiModBlender, build_egm_file
from ek_core.span_hasher import RollingSpanHasher
from poc_b_socket.run_hf_grafting_mini import (
    EVAL_GENERAL_50,
    _CharByteTokenizer,
    _decode_single_token,
    _find_symbol_hit_positions,
    _resolve_profile,
    compute_backbone_fingerprint,
    select_device,
)
from poc_b_socket.socket_hook import D_ENGRAM, EngramKernelGraft
from poc_b_socket.train_grafting import TinyEncProjector, ste_int8_quantize

# Strictly disjoint from EVAL_GENERAL_50; used ONLY for Phase-2 Stage-3 gate-closing regularization.
STAGE2_TRAIN_DISTRACTORS: list[str] = [
    "昨日の晩ご飯はカレーライスを作り、サラダと一緒に食べました。",
    "朝のニュースで来週から気温が下がると予報していました。",
    "近所のカフェで紅茶を飲みながらノートをまとめました。",
    "天気の良い休日は公園のベンチで本を読むのが心地よいです。",
    "Fresh apples and oranges were stacked neatly at the farmers market stall.",
    "The train arrived on platform three just as the station clock struck eight.",
    "Careful experiment design separates signal from background noise reliably.",
    "Simple unit tests make refactoring legacy modules much safer and faster.",
    "会議室のホワイトボードに次の四半期の計画を書き出しました。",
    "A gentle breeze moved across the harbor while small boats prepared to depart.",
    "for i in range(10): total += i * i",
    "The recipe calls for olive oil, garlic, sea salt, and fresh basil leaves.",
]

SHARED_RETURN_TYPES: tuple[str, ...] = (
    "FluxStatus",
    "SpanTicket64",
    "DeviceFenceId",
    "TileHandle32",
    "BufferLease",
    "SyncReceipt",
)

SHARED_ERROR_CODES: tuple[str, ...] = (
    "ERR_ALIGN_412",
    "ERR_FENCE_503",
    "ERR_OOM_507",
    "ERR_TIMEOUT_408",
    "ERR_QUOTA_429",
    "ERR_STALE_410",
    "ERR_CRC_422",
    "ERR_BUSY_423",
)

SHARED_ALIGNMENTS: tuple[int, ...] = (32, 64, 128, 256)

SEED_A_NAMESPACES: tuple[str, ...] = ("AetherFlux", "VortexGrid", "KuroganeIO", "NebulaCore")
SEED_B_NAMESPACES: tuple[str, ...] = ("HeliosNav", "ChronoWeave")


@dataclass(frozen=True)
class Stage2ApiItem:
    namespace: str
    symbol: str
    return_type: str
    error_code: str
    align_bytes: int

    @property
    def prompt_text(self) -> str:
        # Ends directly on {symbol} so RollingSpanHasher fires on the exact final prompt token
        return f"{self.namespace} API specification for {self.symbol}"

    @property
    def continuation_text(self) -> str:
        return f" {self.return_type} {self.error_code} {self.align_bytes}"

    @property
    def anchor_doc(self) -> str:
        return f"passage: {self.namespace} {self.symbol}"

    @property
    def spec_doc(self) -> str:
        return f"passage: {self.return_type} {self.error_code} {self.align_bytes}"


def generate_disjoint_seed_a_and_b(
    seed: int = 20261223,
    n_train: int = 72,
    n_eval: int = 20,
    n_patch: int = 4,
) -> tuple[list[Stage2ApiItem], list[Stage2ApiItem], list[Stage2ApiItem]]:
    """Generate strictly disjoint Seed-A (train), Seed-B (unseen eval), and Seed-B hotfix overrides.

    Invariants enforced:
      - Seed-A namespaces ∩ Seed-B namespaces == empty
      - Seed-A symbols ∩ Seed-B symbols == empty
      - Seed-A exact (return_type, error_code, align_bytes) 3-tuples ∩ Seed-B 3-tuples == empty
      - Each hotfix patch item keeps the exact Seed-B symbol but changes ALL 3 fields (ret, err, align)
    """
    rng = random.Random(seed)
    all_tuples = [
        (rt, ec, al)
        for rt in SHARED_RETURN_TYPES
        for ec in SHARED_ERROR_CODES
        for al in SHARED_ALIGNMENTS
    ]
    rng.shuffle(all_tuples)
    if n_train + n_eval > len(all_tuples):
        raise ValueError(f"Requested {n_train + n_eval} tuples, max unique is {len(all_tuples)}")

    train_tuples = all_tuples[:n_train]
    eval_tuples = all_tuples[n_train : n_train + n_eval]

    a_nouns = ("SwarmBuf", "VoxelPage", "MeshRing", "PipeQueue", "ShardMap", "CacheSlot")
    a_verbs = ("Commit", "Compact", "Dispatch", "Pin", "Flush", "Bind")
    b_nouns = ("RouteNode", "EpochGate", "BeaconArc", "PathCell", "DriftSpan", "OrbitDock")
    b_verbs = ("Resolve", "Calibrate", "Anchor", "Trace", "Seal", "Bridge")

    seed_a: list[Stage2ApiItem] = []
    for i, (rt, ec, al) in enumerate(train_tuples):
        ns = SEED_A_NAMESPACES[i % len(SEED_A_NAMESPACES)]
        sym = f"{ns}_{a_nouns[i % len(a_nouns)]}{a_verbs[(i // len(a_nouns)) % len(a_verbs)]}A{i + 1:02d}"
        seed_a.append(Stage2ApiItem(ns, sym, rt, ec, al))

    seed_b: list[Stage2ApiItem] = []
    for i, (rt, ec, al) in enumerate(eval_tuples):
        ns = SEED_B_NAMESPACES[i % len(SEED_B_NAMESPACES)]
        sym = f"{ns}_{b_nouns[i % len(b_nouns)]}{b_verbs[(i // len(b_nouns)) % len(b_verbs)]}B{i + 1:02d}"
        seed_b.append(Stage2ApiItem(ns, sym, rt, ec, al))

    # Build n_patch hotfix overrides for the first n_patch Seed-B items with ALL 3 fields strictly changed
    patch_items: list[Stage2ApiItem] = []
    for i in range(min(n_patch, len(seed_b))):
        orig = seed_b[i]
        new_rt = SHARED_RETURN_TYPES[(SHARED_RETURN_TYPES.index(orig.return_type) + 2) % len(SHARED_RETURN_TYPES)]
        new_ec = SHARED_ERROR_CODES[(SHARED_ERROR_CODES.index(orig.error_code) + 3) % len(SHARED_ERROR_CODES)]
        new_al = SHARED_ALIGNMENTS[(SHARED_ALIGNMENTS.index(orig.align_bytes) + 1) % len(SHARED_ALIGNMENTS)]
        assert new_rt != orig.return_type and new_ec != orig.error_code and new_al != orig.align_bytes
        patch_items.append(Stage2ApiItem(orig.namespace, orig.symbol, new_rt, new_ec, new_al))

    # Hard assertions on disjointness
    assert set(x.namespace for x in seed_a).isdisjoint(x.namespace for x in seed_b)
    assert set(x.symbol for x in seed_a).isdisjoint(x.symbol for x in seed_b)
    assert set((x.return_type, x.error_code, x.align_bytes) for x in seed_a).isdisjoint(
        (x.return_type, x.error_code, x.align_bytes) for x in seed_b
    )
    return seed_a, seed_b, patch_items


class FrozenTextEncoder(Protocol):
    d_enc: int

    def encode(self, texts: Sequence[str]) -> torch.Tensor: ...


class HFFrozenMeanPoolEncoder:
    """Frozen transformers AutoModel encoder (mean-pooling + L2 norm, requires_grad=False)."""

    def __init__(self, encoder_id: str, device: torch.device) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.encoder_id = encoder_id
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_id, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(encoder_id, trust_remote_code=False).to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.d_enc = int(getattr(self.model.config, "hidden_size", 384))

    @torch.no_grad()
    def encode(self, texts: Sequence[str], batch_size: int = 32) -> torch.Tensor:
        chunks: list[torch.Tensor] = []
        for start in range(0, len(texts), batch_size):
            sub = list(texts[start : start + batch_size])
            enc = self.tokenizer(sub, padding=True, truncation=True, max_length=128, return_tensors="pt").to(
                self.device
            )
            out = self.model(**enc)
            hidden = out.last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            normed = F.normalize(pooled, p=2, dim=-1)
            chunks.append(normed.cpu())
        return torch.cat(chunks, dim=0)


class SyntheticFrozenTokenEncoder:
    """Deterministic zero-download frozen compositional encoder for --self-check (< 1s)."""

    def __init__(self, d_enc: int = 64) -> None:
        self.d_enc = d_enc

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        vecs = torch.zeros((len(texts), self.d_enc), dtype=torch.float32)
        for row_i, txt in enumerate(texts):
            tokens = [t.strip(" ;,:") for t in txt.replace("=", " ").split() if t.strip(" ;,:")]
            acc = torch.zeros(self.d_enc, dtype=torch.float32)
            for tok in tokens:
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=16).digest()
                seed_i = int.from_bytes(digest[:8], "little")
                g = torch.Generator().manual_seed(seed_i)
                acc += torch.randn(self.d_enc, generator=g)
            vecs[row_i] = F.normalize(acc, p=2, dim=-1)
        return vecs


@dataclass
class PreparedStage2Batch:
    items: list[Stage2ApiItem]
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    target_ids: torch.Tensor
    first_tok_pos: list[int]
    inject_pos_mask: torch.Tensor
    prompt_lens: list[int]
    cont_lens: list[int]
    anchor_feats: torch.Tensor
    context_feats: torch.Tensor


def prepare_stage2_batch(
    items: Sequence[Stage2ApiItem],
    tokenizer,
    encoder: FrozenTextEncoder,
    device: torch.device,
    anchor_mean: torch.Tensor | None = None,
    context_mean: torch.Tensor | None = None,
) -> PreparedStage2Batch:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    seq_inputs: list[list[int]] = []
    seq_targets: list[list[int]] = []
    prompt_lens: list[int] = []
    cont_lens: list[int] = []
    first_tok_pos: list[int] = []

    for it in items:
        p_ids = tokenizer.encode(it.prompt_text, add_special_tokens=True)
        c_ids = tokenizer.encode(it.continuation_text, add_special_tokens=False)
        full = p_ids + c_ids
        seq_inputs.append(full[:-1])
        seq_targets.append([-100] * (len(p_ids) - 1) + c_ids)
        prompt_lens.append(len(p_ids))
        cont_lens.append(len(c_ids))
        first_tok_pos.append(len(p_ids) - 1)

    max_len = max(len(s) for s in seq_inputs)
    bsz = len(items)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    target_ids = torch.full((bsz, max_len), -100, dtype=torch.long)
    inject_pos_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    for i in range(bsz):
        li = len(seq_inputs[i])
        input_ids[i, :li] = torch.tensor(seq_inputs[i], dtype=torch.long)
        attention_mask[i, :li] = 1
        target_ids[i, :li] = torch.tensor(seq_targets[i], dtype=torch.long)
        inject_pos_mask[i, prompt_lens[i] - 1] = True

    a_feats = encoder.encode([it.anchor_doc for it in items]).to(device)
    c_feats = encoder.encode([it.spec_doc for it in items]).to(device)
    if anchor_mean is not None:
        a_feats = F.normalize(a_feats - anchor_mean.to(device), p=2, dim=-1)
    if context_mean is not None:
        c_feats = F.normalize(c_feats - context_mean.to(device), p=2, dim=-1)

    return PreparedStage2Batch(
        items=list(items),
        input_ids=input_ids.to(device),
        attention_mask=attention_mask.to(device),
        target_ids=target_ids.to(device),
        first_tok_pos=first_tok_pos,
        inject_pos_mask=inject_pos_mask.to(device),
        prompt_lens=prompt_lens,
        cont_lens=cont_lens,
        anchor_feats=a_feats,
        context_feats=c_feats,
    )


@dataclass
class EvalMetrics:
    token_acc: float
    avg_nll: float
    first_tok_acc: float
    first_tok_nll: float
    exact_3field_rate: float
    return_type_match_rate: float
    error_code_match_rate: float
    align_match_rate: float
    mean_active_gate: float
    egm_hit_items: int
    samples: list[dict]


def _graft_forward(
    graft: EngramKernelGraft,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    engram_vecs: torch.Tensor | None = None,
    zero_mask: torch.Tensor | None = None,
):
    if attention_mask is not None and hasattr(graft.backbone, "config"):
        return graft(
            input_ids=input_ids,
            attention_mask=attention_mask,
            engram_vecs=engram_vecs,
            zero_mask=zero_mask,
        )
    return graft(input_ids=input_ids, engram_vecs=engram_vecs, zero_mask=zero_mask)


@torch.no_grad()
def evaluate_batch_with_blender(
    graft: EngramKernelGraft,
    batch: PreparedStage2Batch,
    tokenizer,
    blender: EgmMultiModBlender | None,
    prefer_xxh3: bool = True,
    collect_n: int = 6,
) -> tuple[EvalMetrics, torch.Tensor]:
    """Evaluate a PreparedStage2Batch with optional mounted .egm blender (0 extra prompt tokens)."""
    device = batch.input_ids.device
    bsz, seq_len = batch.input_ids.shape
    egm_hits = 0

    if blender is None:
        out = _graft_forward(graft, batch.input_ids, batch.attention_mask, engram_vecs=None)
        logits = out.logits.detach()
        mean_gate = 0.0
    else:
        stream = torch.zeros(bsz, seq_len, D_ENGRAM, dtype=torch.float32)
        z_mask = torch.ones(bsz, seq_len, dtype=torch.bool)
        for i in range(bsz):
            rlen = int(batch.attention_mask[i].sum().item())
            rids = batch.input_ids[i, :rlen].cpu().tolist()
            hpos, hvecs = _find_symbol_hit_positions(rids, tokenizer, blender, prefer_xxh3=prefer_xxh3)
            if hpos:
                egm_hits += 1
                for p in hpos:
                    stream[i, p] = torch.tensor(hvecs[p], dtype=torch.float32)
                    z_mask[i, p] = False
        out = _graft_forward(
            graft,
            batch.input_ids,
            batch.attention_mask,
            engram_vecs=stream.to(device),
            zero_mask=z_mask.to(device),
        )
        logits = out.logits.detach()
        g_vals = []
        for g in (graft.last_hook1_gate, graft.last_hook2_gate):
            if g is not None:
                v = g.squeeze(-1)[batch.inject_pos_mask]
                if v.numel() > 0:
                    g_vals.append(float(v.mean().item()))
        mean_gate = sum(g_vals) / len(g_vals) if g_vals else 0.0

    logits_f32 = logits.float()
    targets = batch.target_ids
    valid_mask = targets != -100
    nll_all = float(
        F.cross_entropy(
            logits_f32.reshape(-1, logits_f32.size(-1)),
            targets.reshape(-1),
            ignore_index=-100,
            reduction="mean",
        ).item()
    )
    preds_all = logits_f32.argmax(dim=-1)
    tok_acc = float((preds_all[valid_mask] == targets[valid_mask]).float().mean().item())

    first_nlls: list[float] = []
    first_hits = 0
    exact_3 = 0
    ret_hits = 0
    err_hits = 0
    aln_hits = 0
    samples: list[dict] = []

    for i, pos in enumerate(batch.first_tok_pos):
        t_id = int(targets[i, pos].item())
        row_logits = logits_f32[i, pos]
        nll_i = float(F.cross_entropy(row_logits.unsqueeze(0), torch.tensor([t_id], device=device)).item())
        pred_i = int(row_logits.argmax().item())
        first_nlls.append(nll_i)
        if pred_i == t_id:
            first_hits += 1

        cont_slice = slice(pos, pos + batch.cont_lens[i])
        pred_txt = tokenizer.decode(preds_all[i, cont_slice].tolist(), skip_special_tokens=True)
        tgt_txt = tokenizer.decode(targets[i, cont_slice].tolist(), skip_special_tokens=True)
        it = batch.items[i]
        ok_r = it.return_type in pred_txt
        ok_e = it.error_code in pred_txt
        ok_a = str(it.align_bytes) in pred_txt
        ret_hits += int(ok_r)
        err_hits += int(ok_e)
        aln_hits += int(ok_a)
        exact_3 += int(ok_r and ok_e and ok_a)

        if i < collect_n:
            samples.append(
                {
                    "symbol": it.symbol,
                    "target_text": tgt_txt.strip(),
                    "predicted_text": pred_txt.strip(),
                    "first_tok_match": pred_i == t_id,
                    "exact_3field": ok_r and ok_e and ok_a,
                    "first_tok_nll": round(nll_i, 4),
                }
            )

    metrics = EvalMetrics(
        token_acc=round(tok_acc, 4),
        avg_nll=round(nll_all, 4),
        first_tok_acc=round(first_hits / bsz, 4),
        first_tok_nll=round(sum(first_nlls) / bsz, 4),
        exact_3field_rate=round(exact_3 / bsz, 4),
        return_type_match_rate=round(ret_hits / bsz, 4),
        error_code_match_rate=round(err_hits / bsz, 4),
        align_match_rate=round(aln_hits / bsz, 4),
        mean_active_gate=round(mean_gate, 4),
        egm_hit_items=egm_hits,
        samples=samples,
    )
    return metrics, logits


def _normalize_abi_256d(raw_slots: torch.Tensor, simulate_int8: bool = True) -> torch.Tensor:
    z_lex = F.normalize(raw_slots[:, :128], p=2, dim=-1) * (1.0 / math.sqrt(2.0))
    z_rel = F.normalize(raw_slots[:, 128:], p=2, dim=-1) * (1.0 / math.sqrt(2.0))
    z = torch.cat([z_lex, z_rel], dim=-1)
    if simulate_int8:
        z = ste_int8_quantize(z)
    return z


def compile_pro_mode_slot_only(
    graft: EngramKernelGraft,
    batch: PreparedStage2Batch,
    init_vecs_256: torch.Tensor,
    pro_steps: int = 25,
    pro_lr: float = 0.02,
) -> tuple[list[list[float]], float, float]:
    """ek-compile --pro: Optimize ONLY the N x 256 .egm slot tensor while backbone & socket stay 100% frozen."""
    device = batch.input_ids.device

    # Lock socket parameters strictly frozen & clear any prior gradients before Pro-mode
    socket_params = graft.trainable_socket_parameters()
    prev_req = [p.requires_grad for p in socket_params]
    for p in socket_params:
        p.requires_grad_(False)
        p.grad = None
    graft.training = False
    graft.hook1_socket.eval()
    graft.hook2_socket.eval()

    # Fingerprint socket params to prove 0-bit socket mutation during Pro-mode
    sock_fp_before = {
        f"s{idx}": hashlib.blake2b(p.detach().to("cpu", torch.float32).numpy().tobytes(), digest_size=12).hexdigest()
        for idx, p in enumerate(socket_params)
    }

    t0 = time.perf_counter()
    slot_param = nn.Parameter(init_vecs_256.detach().clone().to(device, dtype=torch.float32))
    opt = torch.optim.Adam([slot_param], lr=pro_lr, foreach=(device.type != "cpu"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, pro_steps), eta_min=pro_lr * 0.25)
    pos_mask_3d = batch.inject_pos_mask.unsqueeze(-1).float()
    zero_mask = ~batch.inject_pos_mask

    best_loss = float("inf")
    best_slots = slot_param.detach().clone()
    last_loss = 0.0
    for _step in range(1, pro_steps + 1):
        opt.zero_grad(set_to_none=True)
        z_slots = _normalize_abi_256d(slot_param, simulate_int8=True)
        stream = pos_mask_3d * z_slots.unsqueeze(1)
        out = _graft_forward(
            graft,
            batch.input_ids,
            batch.attention_mask,
            engram_vecs=stream,
            zero_mask=zero_mask,
        )
        lm_loss = F.cross_entropy(
            out.logits.float().reshape(-1, out.logits.size(-1)),
            batch.target_ids.reshape(-1),
            ignore_index=-100,
        )
        # Per-slot gate survival margin prevents any single slot from drifting into Dead-ReLU
        g_margins = []
        for g in (graft.last_hook1_gate, graft.last_hook2_gate):
            if g is not None:
                v = g.squeeze(-1)[batch.inject_pos_mask]
                if v.numel() > 0:
                    g_margins.append(F.relu(0.80 - v).mean())
        g_margin = torch.stack(g_margins).mean() if g_margins else torch.tensor(0.0, device=device)
        loss = lm_loss + 2.0 * g_margin
        loss.backward()
        torch.nn.utils.clip_grad_norm_([slot_param], max_norm=1.0)
        opt.step()
        sched.step()
        last_loss = float(lm_loss.item())
        if last_loss < best_loss:
            best_loss = last_loss
            best_slots = slot_param.detach().clone()

    elapsed_sec = time.perf_counter() - t0
    with torch.no_grad():
        final_vecs = _normalize_abi_256d(best_slots, simulate_int8=False).cpu().tolist()

    sock_fp_after = {
        f"s{idx}": hashlib.blake2b(p.detach().to("cpu", torch.float32).numpy().tobytes(), digest_size=12).hexdigest()
        for idx, p in enumerate(socket_params)
    }
    assert sock_fp_before == sock_fp_after, "Pro-mode violated frozen-socket invariant!"
    assert all(p.grad is None for p in socket_params), "Socket accumulated gradient during Pro-mode!"

    for p, req in zip(socket_params, prev_req):
        p.requires_grad_(req)
    return final_vecs, elapsed_sec, last_loss


def _write_minimal_egm_aimod(
    mod_dir: Path,
    mod_id: str,
    display_name: str,
    records: Sequence[AnchorRecord],
    override_mode: str = "blend",
    base_weight: float = 1.0,
) -> Path:
    mem_dir = mod_dir / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    egm_path = build_egm_file(mem_dir / "knowledge.egm", records)
    manifest = {
        "mod_id": mod_id,
        "version": "0.1.0",
        "display_name": display_name,
        "target_abi": {"engram_abi": "0.1", "core_required_for_adapters_only": True},
        "components": {
            "l1_engram": {
                "path": "memory/knowledge.egm",
                "override_mode": override_mode,
                "base_weight": base_weight,
            }
        },
    }
    (mod_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return egm_path


def run_stage2_experiment(
    model_id: str,
    encoder_id: str = "intfloat/multilingual-e5-small",
    n_train: int = 72,
    n_eval: int = 20,
    n_patch: int = 4,
    train_steps: int = 140,
    warmup_steps: int = 45,
    pro_steps: int = 20,
    lr: float = 4e-3,
    device_str: str = "auto",
    dtype_str: str = "bfloat16",
    seed: int = 20261223,
    save_json_path: Path | None = None,
    _synthetic_mode: bool = False,
) -> dict:
    torch.manual_seed(seed)
    device = torch.device("cpu") if _synthetic_mode else select_device(device_str)
    dtype = torch.float32 if _synthetic_mode else {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype_str]

    if _synthetic_mode:
        from tests.test_poc_b_socket import MiniCausalLM

        tokenizer = _CharByteTokenizer()
        backbone: nn.Module = MiniCausalLM(vocab_size=260, d_model=96, num_layers=6).to(device)
        encoder: FrozenTextEncoder = SyntheticFrozenTokenEncoder(d_enc=64)
        enc_name = "synthetic-frozen-64d"
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[Stage-2] Loading backbone={model_id} ({dtype_str}) & encoder={encoder_id} on {device}...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        backbone = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        ).to(device)
        encoder = HFFrozenMeanPoolEncoder(encoder_id, device=device)
        enc_name = encoder_id

    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone_total_params = sum(p.numel() for p in backbone.parameters())
    fp_backbone_before = compute_backbone_fingerprint(backbone)

    profile = None if _synthetic_mode else _resolve_profile(model_id, backbone)
    graft = EngramKernelGraft(backbone, profile=profile, tau=0.15)
    profile = graft.profile
    graft.hook1_socket.to(device)
    graft.hook2_socket.to(device)
    graft.sidecar_ports.to(device)
    graft.cvec_ports.to(device)

    projector = TinyEncProjector(d_enc=encoder.d_enc).to(device)
    trainable_params = graft.trainable_socket_parameters() + list(projector.parameters())
    socket_trainable_params = sum(p.numel() for p in trainable_params)

    print(
        f"[Stage-2] Profile={profile.key} (L={profile.num_layers}, d={profile.d_model}, "
        f"Hook1=L{profile.hook1_layer}, Hook2=L{profile.hook2_layer}) | "
        f"Encoder={enc_name} (d_enc={encoder.d_enc}) | "
        f"Backbone={backbone_total_params:,} (0 trainable) | Socket+Proj={socket_trainable_params:,}",
        flush=True,
    )

    seed_a, seed_b, patch_b = generate_disjoint_seed_a_and_b(
        seed=seed, n_train=n_train, n_eval=n_eval, n_patch=n_patch
    )
    # Fit built-in anisotropy mean-centering buffers STRICTLY on Seed-A (zero test leakage!)
    raw_a_anc = encoder.encode([it.anchor_doc for it in seed_a])
    raw_a_ctx = encoder.encode([it.spec_doc for it in seed_a])
    projector.fit_centering_stats(raw_a_anc, raw_a_ctx)

    batch_a = prepare_stage2_batch(seed_a, tokenizer, encoder, device)
    batch_b = prepare_stage2_batch(seed_b, tokenizer, encoder, device)
    batch_patch = prepare_stage2_batch(patch_b, tokenizer, encoder, device)

    # Tokenize training distractors (strictly disjoint from EVAL_GENERAL_50)
    train_dists = STAGE2_TRAIN_DISTRACTORS[:4] if _synthetic_mode else STAGE2_TRAIN_DISTRACTORS
    dist_seqs = [tokenizer.encode(s, add_special_tokens=True)[:48] for s in train_dists]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    d_max = max(len(s) for s in dist_seqs)
    dist_input_ids = torch.full((len(dist_seqs), d_max), int(pad_id), dtype=torch.long, device=device)
    dist_attn_mask = torch.zeros((len(dist_seqs), d_max), dtype=torch.long, device=device)
    for i, s in enumerate(dist_seqs):
        dist_input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        dist_attn_mask[i, : len(s)] = 1

    def _set_socket_train(mode: bool) -> None:
        graft.training = mode
        graft.hook1_socket.train(mode)
        graft.hook2_socket.train(mode)
        projector.train(mode)

    # 1. Baseline Unmounted Evaluation on Unseen Seed-B
    _set_socket_train(False)
    unm_b_metrics, base_b_logits = evaluate_batch_with_blender(graft, batch_b, tokenizer, blender=None)
    print(
        f"[Stage-2] Seed-B Unmounted Baseline: first_tok_acc={unm_b_metrics.first_tok_acc:.2%}, "
        f"tok_acc={unm_b_metrics.token_acc:.2%}, exact_3f={unm_b_metrics.exact_3field_rate:.2%}, "
        f"avg_nll={unm_b_metrics.avg_nll:.4f}",
        flush=True,
    )

    # 2. Two-Phase Socket Grafting on Seed-A ONLY (Seed-B is NEVER touched during training!)
    gate_params = [
        p
        for sock in (graft.hook1_socket, graft.hook2_socket)
        for name, p in sock.named_parameters()
        if name.startswith("gate_")
    ]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_steps, eta_min=lr * 0.15)

    mb_size = min(18, n_train)
    t_train0 = time.perf_counter()
    last_lm = 0.0
    last_pos_g = 0.0
    last_neg_g = 0.0

    for step in range(1, train_steps + 1):
        in_warmup = step <= warmup_steps
        for gp in gate_params:
            gp.requires_grad_(not in_warmup)

        _set_socket_train(True)
        optimizer.zero_grad(set_to_none=True)

        idx_slice = torch.randperm(n_train, device=device)[:mb_size]
        mb_in = batch_a.input_ids[idx_slice]
        mb_am = batch_a.attention_mask[idx_slice]
        mb_tg = batch_a.target_ids[idx_slice]
        mb_pm = batch_a.inject_pos_mask[idx_slice]
        mb_af = batch_a.anchor_feats[idx_slice]
        mb_cf = batch_a.context_feats[idx_slice]

        # Anchor-feature permutation regularization (85%): prevents TinyEncProjector from
        # memorizing Seed-A symbol names and forces true compositional encoding of context_feats!
        perm_af = batch_a.anchor_feats[torch.randint(0, n_train, (mb_size,), device=device)]
        use_perm = (torch.rand(mb_size, 1, device=device) < 0.85).float()
        af_reg = use_perm * perm_af + (1.0 - use_perm) * mb_af

        z_pos = projector.encode_to_256d(af_reg, mb_cf, simulate_int8=True)
        pos_mask_3d = mb_pm.unsqueeze(-1).to(z_pos.dtype)
        engram_stream = pos_mask_3d * z_pos.unsqueeze(1)
        zero_mask = ~mb_pm

        out_pos = _graft_forward(
            graft,
            mb_in,
            mb_am,
            engram_vecs=engram_stream,
            zero_mask=zero_mask,
        )
        lm_loss = F.cross_entropy(
            out_pos.logits.float().reshape(-1, out_pos.logits.size(-1)),
            mb_tg.reshape(-1),
            ignore_index=-100,
        )

        pg_list = []
        for g in (graft.last_hook1_gate, graft.last_hook2_gate):
            if g is not None:
                v = g.squeeze(-1)[mb_pm]
                if v.numel() > 0:
                    pg_list.append(v.mean())
        pos_gate_t = torch.stack(pg_list).mean() if pg_list else torch.tensor(0.0, device=device)
        last_pos_g = float(pos_gate_t.detach().item())

        if in_warmup:
            loss = lm_loss
            last_neg_g = 0.0
        else:
            pos_margin_loss = F.relu(0.75 - pos_gate_t)

            # Forced Stage-3 collision on unrelated general training sentences -> gate must close to 0.0
            d_bsz, d_seq = dist_input_ids.shape
            z_col = z_pos[: min(d_bsz, mb_size)].detach()
            if z_col.size(0) < d_bsz:
                z_col = z_col.repeat(math.ceil(d_bsz / z_col.size(0)), 1)[:d_bsz]
            col_stream = z_col.unsqueeze(1).expand(d_bsz, d_seq, D_ENGRAM)
            col_zero = dist_attn_mask == 0
            _ = _graft_forward(
                graft,
                dist_input_ids,
                dist_attn_mask,
                engram_vecs=col_stream,
                zero_mask=col_zero,
            )
            valid_d = dist_attn_mask.bool()
            ng_penalties = []
            ng_means = []
            for g in (graft.last_hook1_gate, graft.last_hook2_gate):
                if g is not None:
                    cv = g.squeeze(-1)[valid_d]
                    if cv.numel() > 0:
                        ng_penalties.append((cv ** 2).mean())
                        ng_means.append(float(cv.detach().mean().item()))
            null_loss = torch.stack(ng_penalties).mean() if ng_penalties else torch.tensor(0.0, device=device)
            last_neg_g = sum(ng_means) / max(1, len(ng_means))
            loss = lm_loss + 1.5 * pos_margin_loss + 4.0 * null_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
        optimizer.step()
        scheduler.step()
        last_lm = float(lm_loss.item())

        if step == 1 or step == warmup_steps or step % 25 == 0 or step == train_steps:
            ptag = "P1-Warmup" if in_warmup else "P2-Joint "
            print(
                f"  [Seed-A Train] step {step:3d}/{train_steps} [{ptag}]: "
                f"lm_loss={last_lm:.4f}, pos_gate={last_pos_g:.3f}, neg_gate={last_neg_g:.5f}",
                flush=True,
            )

    for gp in gate_params:
        gp.requires_grad_(True)
    train_elapsed_sec = time.perf_counter() - t_train0

    # Verify 100% Frozen Backbone Invariant after Seed-A training
    backbone_trainable_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    fp_backbone_after_train = compute_backbone_fingerprint(backbone)
    backbone_mutated_train = sum(1 for k in fp_backbone_before if fp_backbone_before[k] != fp_backbone_after_train[k])
    assert backbone_trainable_params == 0
    assert backbone_mutated_train == 0
    assert all(p.grad is None for p in backbone.parameters())
    assert backbone.training is False

    # Freeze socket & projector completely for all Seed-B evaluations!
    _set_socket_train(False)
    for p in trainable_params:
        p.requires_grad_(False)
    fp_socket_frozen = {
        f"sp{i}": hashlib.blake2b(p.detach().to("cpu", torch.float32).numpy().tobytes(), digest_size=12).hexdigest()
        for i, p in enumerate(trainable_params)
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # 3A. Zero-Shot Fast .egm (ek-compile: 1 forward pass, 0 grad steps; built-in centering buffer applied!)
        t_fast0 = time.perf_counter()
        with torch.no_grad():
            seed_b_a_feat = encoder.encode([it.anchor_doc for it in seed_b]).to(device)
            seed_b_c_feat = encoder.encode([it.spec_doc for it in seed_b]).to(device)
            z_b_fast = projector.encode_to_256d(seed_b_a_feat, seed_b_c_feat, simulate_int8=False)
        fast_records = [
            AnchorRecord(anchor=seed_b[i].symbol, vector_256=z_b_fast[i].cpu().tolist(), salience=1.0)
            for i in range(n_eval)
        ]
        fast_egm_path = build_egm_file(tmp_dir / "seed_b_fast.egm", fast_records)
        fast_compile_ms = (time.perf_counter() - t_fast0) * 1000.0
        fast_egm_bytes = fast_egm_path.stat().st_size

        t_fm0 = time.perf_counter()
        with EgmCartridge("seed_b_fast", fast_egm_path, override_mode="replace") as cart_fast:
            fast_mount_ms = (time.perf_counter() - t_fm0) * 1000.0
            fast_b_metrics, _ = evaluate_batch_with_blender(
                graft, batch_b, tokenizer, EgmMultiModBlender([cart_fast]), prefer_xxh3=cart_fast.prefer_xxh3
            )
        print(
            f"[Stage-2] Seed-B Zero-Shot Fast .egm (0 grad, compile={fast_compile_ms:.1f}ms, mount={fast_mount_ms:.2f}ms): "
            f"first_tok_acc={fast_b_metrics.first_tok_acc:.2%}, tok_acc={fast_b_metrics.token_acc:.2%}, "
            f"exact_3f={fast_b_metrics.exact_3field_rate:.2%}, avg_nll={fast_b_metrics.avg_nll:.4f}, "
            f"gate={fast_b_metrics.mean_active_gate:.3f}",
            flush=True,
        )

        # 3B. Pro-Mode Slot-Only .egm (ek-compile --pro: optimize ONLY 20x256 slots, backbone & socket 100% frozen)
        pro_vecs, pro_compile_sec, pro_final_loss = compile_pro_mode_slot_only(
            graft=graft,
            batch=batch_b,
            init_vecs_256=z_b_fast,
            pro_steps=pro_steps,
            pro_lr=0.02,
        )
        pro_records = [
            AnchorRecord(anchor=seed_b[i].symbol, vector_256=pro_vecs[i], salience=1.0) for i in range(n_eval)
        ]
        pro_egm_path = build_egm_file(tmp_dir / "seed_b_pro.egm", pro_records)
        pro_egm_bytes = pro_egm_path.stat().st_size

        t_pm0 = time.perf_counter()
        with EgmCartridge("seed_b_pro", pro_egm_path, override_mode="replace") as cart_pro:
            pro_mount_ms = (time.perf_counter() - t_pm0) * 1000.0
            pro_b_metrics, _ = evaluate_batch_with_blender(
                graft, batch_b, tokenizer, EgmMultiModBlender([cart_pro]), prefer_xxh3=cart_pro.prefer_xxh3
            )
        print(
            f"[Stage-2] Seed-B Pro-Mode Slot-Only .egm ({pro_steps} steps, compile={pro_compile_sec:.2f}s, mount={pro_mount_ms:.2f}ms): "
            f"first_tok_acc={pro_b_metrics.first_tok_acc:.2%}, tok_acc={pro_b_metrics.token_acc:.2%}, "
            f"exact_3f={pro_b_metrics.exact_3field_rate:.2%}, avg_nll={pro_b_metrics.avg_nll:.4f}, "
            f"gate={pro_b_metrics.mean_active_gate:.3f}",
            flush=True,
        )

        # Verify BOTH backbone AND socket remained 0-bit mutated through Fast + Pro compilation!
        fp_backbone_after_pro = compute_backbone_fingerprint(backbone)
        backbone_mutated_total = sum(1 for k in fp_backbone_before if fp_backbone_before[k] != fp_backbone_after_pro[k])
        fp_socket_after_pro = {
            f"sp{i}": hashlib.blake2b(p.detach().to("cpu", torch.float32).numpy().tobytes(), digest_size=12).hexdigest()
            for i, p in enumerate(trainable_params)
        }
        socket_mutated_pro = sum(1 for k in fp_socket_frozen if fp_socket_frozen[k] != fp_socket_after_pro[k])
        assert backbone_mutated_total == 0, "Backbone mutated during Stage-2 eval/Pro!"
        assert socket_mutated_pro == 0, "Socket/Projector mutated during Seed-B Fast/Pro!"

        # 4. Multi-Mod Simultaneous Overlay Stack (6 .egm Mods via AimodLoader + upper replace patch on 4 Seed-B APIs)
        with torch.no_grad():
            z_a_all = projector.encode_to_256d(batch_a.anchor_feats, batch_a.context_feats, simulate_int8=False).cpu().tolist()
            z_patch_fast = projector.encode_to_256d(
                batch_patch.anchor_feats, batch_patch.context_feats, simulate_int8=False
            )

        # Also prepare Pro-mode slots for the 4 patch items (so patch reflects clean hotfix values even if Fast has minor error)
        patch_pro_vecs, patch_pro_sec, _ = compile_pro_mode_slot_only(
            graft=graft,
            batch=batch_patch,
            init_vecs_256=z_patch_fast,
            pro_steps=pro_steps,
            pro_lr=0.02,
        )

        # Build 6 .aimod directories: 4 Seed-A namespace packs + 1 Seed-B base pack + 1 Seed-B hotfix replace patch
        mod_dirs: list[tuple[str, Path]] = []
        for ns_idx, ns in enumerate(SEED_A_NAMESPACES):
            ns_recs = [
                AnchorRecord(anchor=seed_a[i].symbol, vector_256=z_a_all[i], salience=1.0)
                for i in range(n_train)
                if seed_a[i].namespace == ns
            ]
            mid = f"org.ek.stage2.base_{ns.lower()}"
            mdir = tmp_dir / f"0{ns_idx + 1}_{ns.lower()}.aimod"
            _write_minimal_egm_aimod(mdir, mid, f"Seed-A {ns}", ns_recs, override_mode="blend")
            mod_dirs.append((mid, mdir))

        base_b_id = "org.ek.stage2.seed_b_base"
        base_b_dir = tmp_dir / "05_seed_b_base.aimod"
        _write_minimal_egm_aimod(base_b_dir, base_b_id, "Seed-B Base", pro_records, override_mode="blend")
        mod_dirs.append((base_b_id, base_b_dir))

        patch_fast_id = "org.ek.stage2.seed_b_patch_fast"
        patch_fast_dir = tmp_dir / "06_seed_b_patch_fast.aimod"
        _write_minimal_egm_aimod(
            patch_fast_dir,
            patch_fast_id,
            "Seed-B Hotfix Patch (Fast Replace)",
            [AnchorRecord(anchor=patch_b[i].symbol, vector_256=z_patch_fast[i].cpu().tolist(), salience=1.0) for i in range(len(patch_b))],
            override_mode="replace",
        )

        patch_pro_id = "org.ek.stage2.seed_b_patch_pro"
        patch_pro_dir = tmp_dir / "06_seed_b_patch_pro.aimod"
        _write_minimal_egm_aimod(
            patch_pro_dir,
            patch_pro_id,
            "Seed-B Hotfix Patch (Pro Replace)",
            [AnchorRecord(anchor=patch_b[i].symbol, vector_256=patch_pro_vecs[i], salience=1.0) for i in range(len(patch_b))],
            override_mode="replace",
        )

        with AimodLoader() as loader:
            for _mid, mdir in mod_dirs:
                loader.register_mod(mdir)
            loader.register_mod(patch_fast_dir)
            loader.register_mod(patch_pro_dir)

            load_order_6_pro = tuple(mid for mid, _ in mod_dirs) + (patch_pro_id,)
            mount_6 = loader.activate_profile(
                ProfileConfig(profile_name="stage2_6mod_overlay", load_order=load_order_6_pro, max_delegation_tier=0)
            )
            multi_mod_mount_ms = mount_6.switch_elapsed_ms
            prefer_xxh3 = mount_6.engram_blender.cartridges[0].prefer_xxh3

            # Evaluate 4 patched items against NEW patch ground truth AND check old-value leak!
            patch_pro_eval, patch_pro_logits = evaluate_batch_with_blender(
                graft, batch_patch, tokenizer, mount_6.engram_blender, prefer_xxh3=prefer_xxh3, collect_n=4
            )
            # Check old-value leak on the 4 patched items
            old_leak_ret = 0
            old_leak_err = 0
            old_leak_any = 0
            preds_patch = patch_pro_logits.float().argmax(dim=-1)
            for i, pos in enumerate(batch_patch.first_tok_pos):
                cont_slice = slice(pos, pos + batch_patch.cont_lens[i])
                pred_txt = tokenizer.decode(preds_patch[i, cont_slice].tolist(), skip_special_tokens=True)
                orig_it = seed_b[i]
                lr_old = orig_it.return_type in pred_txt
                le_old = orig_it.error_code in pred_txt
                old_leak_ret += int(lr_old)
                old_leak_err += int(le_old)
                old_leak_any += int(lr_old or le_old)

            # Evaluate the other 16 unpatched Seed-B items inside the 6-Mod stack
            unpatched_batch_b = prepare_stage2_batch(
                seed_b[len(patch_b) :],
                tokenizer,
                encoder,
                device,
            )
            unpatched_eval, _ = evaluate_batch_with_blender(
                graft, unpatched_batch_b, tokenizer, mount_6.engram_blender, prefer_xxh3=prefer_xxh3, collect_n=4
            )

            # Also check Fast-mode replace patch on the 4 items for completeness
            load_order_6_fast = tuple(mid for mid, _ in mod_dirs) + (patch_fast_id,)
            mount_6_fast = loader.activate_profile(
                ProfileConfig(profile_name="stage2_6mod_fast_patch", load_order=load_order_6_fast, max_delegation_tier=0)
            )
            patch_fast_eval, patch_fast_logits = evaluate_batch_with_blender(
                graft, batch_patch, tokenizer, mount_6_fast.engram_blender, prefer_xxh3=prefer_xxh3, collect_n=4
            )
            fast_old_leak_any = 0
            preds_pf = patch_fast_logits.float().argmax(dim=-1)
            for i, pos in enumerate(batch_patch.first_tok_pos):
                cont_slice = slice(pos, pos + batch_patch.cont_lens[i])
                pred_txt = tokenizer.decode(preds_pf[i, cont_slice].tolist(), skip_special_tokens=True)
                orig_it = seed_b[i]
                if (orig_it.return_type in pred_txt) or (orig_it.error_code in pred_txt):
                    fast_old_leak_any += 1

            # Restore the 6-mod Pro stack and run 50 general sentences Null-Safe E2E + Forced Collision test
            mount_6 = loader.activate_profile(
                ProfileConfig(profile_name="stage2_6mod_overlay", load_order=load_order_6_pro, max_delegation_tier=0)
            )
            eval_general = EVAL_GENERAL_50[:10] if _synthetic_mode else EVAL_GENERAL_50
            g_total_tok = 0
            g_tag_hits = 0
            g_e2e_fires = 0
            g_e2e_max_diff = 0.0
            g_forced_fires = 0
            g_forced_sum = 0.0
            g_forced_cnt = 0
            col_vec_t = torch.tensor(pro_vecs[0], dtype=torch.float32, device=device)

            with torch.no_grad():
                for sent in eval_general:
                    s_ids = tokenizer.encode(sent, add_special_tokens=True)
                    t_ids = torch.tensor([s_ids], dtype=torch.long, device=device)
                    s_len = len(s_ids)
                    g_total_tok += s_len

                    ref_logits = graft(input_ids=t_ids, engram_vecs=None).logits
                    hpos, hvecs = _find_symbol_hit_positions(
                        s_ids, tokenizer, mount_6.engram_blender, prefer_xxh3=prefer_xxh3
                    )
                    g_tag_hits += len(hpos)
                    e_stream = torch.zeros(1, s_len, D_ENGRAM, dtype=torch.float32, device=device)
                    z_m = torch.ones(1, s_len, dtype=torch.bool, device=device)
                    for p in hpos:
                        e_stream[0, p] = torch.tensor(hvecs[p], dtype=torch.float32, device=device)
                        z_m[0, p] = False
                    e2e_logits = graft(input_ids=t_ids, engram_vecs=e_stream, zero_mask=z_m).logits
                    g_e2e_max_diff = max(g_e2e_max_diff, float((e2e_logits.float() - ref_logits.float()).abs().max().item()))
                    for g in (graft.last_hook1_gate, graft.last_hook2_gate):
                        if g is not None:
                            g_e2e_fires += int((g > 0.0).sum().item())

                    col_stream = col_vec_t.view(1, 1, D_ENGRAM).expand(1, s_len, D_ENGRAM)
                    col_zero = torch.zeros(1, s_len, dtype=torch.bool, device=device)
                    _ = graft(input_ids=t_ids, engram_vecs=col_stream, zero_mask=col_zero)
                    for g in (graft.last_hook1_gate, graft.last_hook2_gate):
                        if g is not None:
                            g_forced_fires += int((g > 0.0).sum().item())
                            g_forced_sum += float(g.sum().item())
                            g_forced_cnt += int(g.numel())

            # Full unmount 0-ULP exact restoration check
            loader.activate_profile(ProfileConfig(profile_name="unmounted", load_order=(), max_delegation_tier=0))
            _, unm_after_logits = evaluate_batch_with_blender(graft, batch_b, tokenizer, blender=None)
            unmount_max_diff = float((unm_after_logits.float() - base_b_logits.float()).abs().max().item())

    e2e_false_rate = g_e2e_fires / max(1, g_total_tok * 2)
    forced_false_rate = g_forced_fires / max(1, g_forced_cnt)
    forced_mean_gate = g_forced_sum / max(1, g_forced_cnt)

    print(
        f"[Stage-2] 6-Mod Overlay ({multi_mod_mount_ms:.2f}ms): "
        f"Patch4(Pro) new_3f={patch_pro_eval.exact_3field_rate:.2%}, old_leak={old_leak_any / len(patch_b):.2%} | "
        f"Patch4(Fast) new_first={patch_fast_eval.first_tok_acc:.2%}, old_leak={fast_old_leak_any / len(patch_b):.2%} | "
        f"Unpatched16 exact_3f={unpatched_eval.exact_3field_rate:.2%} | "
        f"Gen50 E2E false_gate={e2e_false_rate:.4%} (max_diff={g_e2e_max_diff:.6f}) | "
        f"Unmount max_diff={unmount_max_diff:.6f}",
        flush=True,
    )

    result = {
        "model_id": model_id,
        "encoder_id": enc_name,
        "encoder_d_enc": encoder.d_enc,
        "device": str(device),
        "dtype": dtype_str if not _synthetic_mode else "float32",
        "num_layers": profile.num_layers,
        "d_model": profile.d_model,
        "hook1_layer": profile.hook1_layer,
        "hook2_layer": profile.hook2_layer,
        "backbone_total_params": backbone_total_params,
        "backbone_trainable_params": backbone_trainable_params,
        "backbone_mutated_tensors": backbone_mutated_total,
        "socket_trainable_params": socket_trainable_params,
        "socket_mutated_during_seed_b_pro": socket_mutated_pro,
        "seed_a_count": n_train,
        "seed_b_count": n_eval,
        "seed_a_namespaces": list(SEED_A_NAMESPACES),
        "seed_b_namespaces": list(SEED_B_NAMESPACES),
        "train_steps": train_steps,
        "warmup_steps": warmup_steps,
        "train_elapsed_sec": round(train_elapsed_sec, 2),
        "final_train_lm_loss": round(last_lm, 4),
        "final_train_pos_gate": round(last_pos_g, 4),
        "final_train_neg_gate": round(last_neg_g, 5),
        "seed_b_unmounted": asdict(unm_b_metrics),
        "seed_b_fast_egm": {
            "compile_ms": round(fast_compile_ms, 2),
            "mount_ms": round(fast_mount_ms, 3),
            "egm_bytes": fast_egm_bytes,
            "grad_steps": 0,
            "metrics": asdict(fast_b_metrics),
        },
        "seed_b_pro_egm": {
            "compile_sec": round(pro_compile_sec, 2),
            "mount_ms": round(pro_mount_ms, 3),
            "egm_bytes": pro_egm_bytes,
            "grad_steps": pro_steps,
            "final_slot_lm_loss": round(pro_final_loss, 4),
            "metrics": asdict(pro_b_metrics),
        },
        "multi_mod_overlay_6mods": {
            "num_simultaneous_mods": len(load_order_6_pro),
            "mount_switch_ms": round(multi_mod_mount_ms, 3),
            "patch_count": len(patch_b),
            "patch_pro_compile_sec": round(patch_pro_sec, 2),
            "patch_pro_metrics": asdict(patch_pro_eval),
            "patch_pro_old_return_leak_rate": round(old_leak_ret / len(patch_b), 4),
            "patch_pro_old_error_leak_rate": round(old_leak_err / len(patch_b), 4),
            "patch_pro_old_any_leak_rate": round(old_leak_any / len(patch_b), 4),
            "patch_fast_metrics": asdict(patch_fast_eval),
            "patch_fast_old_any_leak_rate": round(fast_old_leak_any / len(patch_b), 4),
            "unpatched_16_metrics": asdict(unpatched_eval),
            "general_sentences_count": len(eval_general),
            "general_total_tokens": g_total_tok,
            "general_verify_tag_false_hits": g_tag_hits,
            "general_e2e_false_gate_rate": round(e2e_false_rate, 6),
            "general_e2e_max_logit_diff": g_e2e_max_diff,
            "general_forced_collision_false_gate_rate": round(forced_false_rate, 6),
            "general_forced_collision_mean_gate": round(forced_mean_gate, 6),
            "unmount_max_logit_diff": unmount_max_diff,
        },
    }

    if save_json_path is not None:
        save_json_path.parent.mkdir(parents=True, exist_ok=True)
        save_json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_self_check() -> int:
    """Fast offline verification (< 10s) of Stage-2 pipeline invariants."""
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    res = run_stage2_experiment(
        model_id="synthetic-mini-6L",
        encoder_id="synthetic-frozen-64d",
        n_train=16,
        n_eval=6,
        n_patch=4,
        train_steps=10,
        warmup_steps=4,
        pro_steps=6,
        lr=8e-3,
        device_str="cpu",
        dtype_str="float32",
        seed=42,
        _synthetic_mode=True,
    )
    assert res["backbone_trainable_params"] == 0
    assert res["backbone_mutated_tensors"] == 0
    assert res["socket_mutated_during_seed_b_pro"] == 0
    assert res["seed_b_fast_egm"]["metrics"]["egm_hit_items"] == 6
    assert res["seed_b_pro_egm"]["metrics"]["egm_hit_items"] == 6
    assert res["seed_b_pro_egm"]["metrics"]["avg_nll"] < res["seed_b_unmounted"]["avg_nll"]
    ov = res["multi_mod_overlay_6mods"]
    assert ov["num_simultaneous_mods"] == 6
    assert ov["general_verify_tag_false_hits"] == 0
    assert ov["general_e2e_false_gate_rate"] == 0.0
    assert ov["general_e2e_max_logit_diff"] == 0.0
    assert ov["unmount_max_logit_diff"] == 0.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[run_stage2_zeroshot_egm --self-check] ALL CHECKS PASSED in {elapsed_ms:.1f} ms!")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-2 Zero-Shot .egm Generalization & Multi-Mod Overlay Harness")
    ap.add_argument("--self-check", action="store_true", help="Run fast synthetic self-check (< 10s)")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--encoder", default="intfloat/multilingual-e5-small")
    ap.add_argument("--n-train", type=int, default=72)
    ap.add_argument("--n-eval", type=int, default=20)
    ap.add_argument("--n-patch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--warmup-steps", type=int, default=45)
    ap.add_argument("--pro-steps", type=int, default=20)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--seed", type=int, default=20261223)
    ap.add_argument("--save-json", default=None)
    args = ap.parse_args(argv)

    if args.self_check:
        return run_self_check()

    save_p = Path(args.save_json) if args.save_json else None
    run_stage2_experiment(
        model_id=args.model,
        encoder_id=args.encoder,
        n_train=args.n_train,
        n_eval=args.n_eval,
        n_patch=args.n_patch,
        train_steps=args.steps,
        warmup_steps=args.warmup_steps,
        pro_steps=args.pro_steps,
        lr=args.lr,
        device_str=args.device,
        dtype_str=args.dtype,
        seed=args.seed,
        save_json_path=save_p,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
