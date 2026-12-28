"""Stage-1 Track B: Frozen-Backbone 256d Memory Socket Grafting on Real Small HF CausalLM.

Strictly enforces engram-kernel-ai hard invariants:
1. 100% Frozen Backbone (requires_grad=False; verified bit-identical before & after training).
2. Canonical .egm Binary ABI v0.1 (64B EGM1 header + 264B INT8/FP16-scale slots) via mmap.
3. Tokenizer-agnostic UTF-8 RollingSpanHasher (3/6/12-char spans, XXH3_64).
4. Bilinear Cosine Null-Safe ReLU Gate (d_gate=64, tau=0.15) with 0-ULP passthrough guarantee.

Usage:
  # Self-check (fast synthetic mini-model verification, < 2s)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_hf_grafting_mini.py --self-check

  # Real HF small model grafting experiment (default: Qwen/Qwen3-1.7B)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_hf_grafting_mini.py --model Qwen/Qwen3-1.7B --count 20 --steps 80
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import CanarySpecItem, generate_canary_sdk_items
from ek_core.egm_mmap import AnchorRecord, EgmCartridge, EgmMultiModBlender, build_egm_file
from ek_core.ek_compile_fast import HashedCharNgramEncoder256
from ek_core.span_hasher import RollingSpanHasher
from poc_b_socket.backbone_profiles import BACKBONE_PROFILES, BackboneProfile, resolve_profile_from_config
from poc_b_socket.socket_hook import D_ENGRAM, EngramKernelGraft
from poc_b_socket.train_grafting import SocketGraftTrainer, TinyEncProjector

# 50 completely unrelated general sentences (Japanese + English + code/math) for Null-Safe testing.
# Strictly disjoint from any training distractor sentences.
EVAL_GENERAL_50: list[str] = [
    "今日の東京は朝から快晴で、洗濯物がよく乾きそうです。",
    "駅前のパン屋で焼きたてのクロワッサンとコーヒーを買いました。",
    "週末は友人と一緒に山登りへ行く予定なので、雨具を準備しています。",
    "冷蔵庫に残っていた野菜を使って、具だくさんの味噌汁を作りました。",
    "図書館で借りた歴史小説の返却期限が明後日に迫っています。",
    "新しいスニーカーは軽くてクッション性が高く、散歩が楽しくなります。",
    "夕方の公園では子どもたちがブランコや滑り台で元気に遊んでいました。",
    "冬の寒い朝は温かいほうじ茶を飲むと体がじんわり温まります。",
    "電車が少し遅れていたため、待ち合わせ場所には五分遅れて到着しました。",
    "庭のプランターに植えたバジルが順調に育ち、パスタに使えそうです。",
    "映画館で最新のアニメーション作品を観て、音楽の美しさに感動しました。",
    "机の引き出しを整理していたら、懐かしい旅行の写真が出てきました。",
    "来月の連休に向けて、温泉旅館の予約サイトを比較しています。",
    "雨の日は部屋で静かにクラシック音楽を聴きながら読書するのが好きです。",
    "自転車のタイヤの空気が減っていたので、近所の自転車屋で入れてもらいました。",
    "夏祭りの夜空に打ち上がった花火の音が遠くまで響いていました。",
    "健康のために毎朝二十分ほどストレッチと軽いウォーキングを続けています。",
    "スーパーで旬のサンマが安く売っていたので、今夜は塩焼きにします。",
    "猫が日当たりの良い窓辺で丸くなって気持ちよさそうに眠っています。",
    "古いノートパソコンの画面を柔らかい布で拭いたら、見やすくなりました。",
    "The quick brown fox jumps over the lazy dog near the quiet river bank.",
    "Baking sourdough bread requires patience, a healthy starter, and steady oven heat.",
    "Astronomers observed a faint comet passing through the outer solar system last week.",
    "Public transit schedules often change slightly on national holidays and weekends.",
    "A balanced diet includes fresh vegetables, whole grains, and adequate hydration.",
    "Classical piano sonatas demand both technical precision and expressive dynamics.",
    "Coastal towns rely heavily on accurate tide charts for safe morning fishing trips.",
    "Migratory birds travel thousands of kilometers each autumn to warmer climates.",
    "Regular backups protect personal photographs and documents from unexpected hardware failure.",
    "Botanical gardens preserve rare plant species from diverse ecosystems around the world.",
    "In elementary arithmetic, the sum of the first ten positive integers equals fifty-five.",
    "Water boils at approximately one hundred degrees Celsius at standard sea level pressure.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
    "The Pythagorean theorem relates the three sides of any Euclidean right triangle.",
    "Mount Fuji is the highest volcanic mountain in Japan and an iconic cultural landmark.",
    "Ocean currents play a major role in regulating regional temperatures across continents.",
    "Renewable energy sources such as solar and wind continue to decrease in generation cost.",
    "def fibonacci(n: int) -> int: return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "SELECT department, COUNT(*) FROM employees GROUP BY department ORDER BY COUNT(*) DESC;",
    "git status && git diff --stat helps developers inspect uncommitted workspace changes.",
    "日本の四季は春・夏・秋・冬それぞれに独自の行事や旬の食材があります。",
    "手紙を万年筆で書くと、キーボード入力とは違う落ち着いた気持ちになります。",
    "美術館の特別展では江戸時代の浮世絵版画が多数展示されていました。",
    "早朝のジョギングコースには桜並木が続いており、春先は見事な景色になります。",
    "料理のレシピを少しアレンジして、生姜を多めに入れたら風味が引き立ちました。",
    "Understanding basic probability helps evaluate everyday risks more objectively.",
    "Clean code prioritizes readability, small cohesive functions, and clear variable names.",
    "Libraries remain vital community spaces for quiet study and lifelong learning.",
    "Careful proofreading catches subtle typos before an important document is published.",
    "A short afternoon walk often refreshes concentration during long desk work sessions.",
]

# Separate general sentences used ONLY for distractor gate-closing regularization during training.
TRAIN_DISTRACTOR_SENTENCES: list[str] = [
    "昨日の晩ご飯はカレーライスを作り、サラダと一緒に食べました。",
    "朝のニュースで来週から気温が下がると予報していました。",
    "近所のカフェで紅茶を飲みながらノートをまとめました。",
    "天気の良い休日は公園のベンチで本を読むのが心地よいです。",
    "Fresh apples and oranges were stacked neatly at the farmers market stall.",
    "The train arrived on platform three just as the station clock struck eight.",
    "Careful experiment design separates signal from background noise reliably.",
    "Simple unit tests make refactoring legacy modules much safer and faster.",
]


@dataclass
class GraftingAuditMetrics:
    model_id: str
    device: str
    backbone_dtype: str
    num_layers: int
    d_model: int
    hook1_layer: int
    hook2_layer: int
    backbone_total_params: int
    backbone_trainable_params: int
    backbone_mutated_params: int
    socket_trainable_params: int
    num_canary_items: int
    train_steps: int
    train_elapsed_sec: float
    final_train_lm_loss: float
    final_train_pos_gate: float
    final_train_neg_gate: float
    egm_file_bytes: int
    egm_mount_ms: float
    egm_hit_items: int
    unmounted_token_acc: float
    unmounted_avg_nll: float
    unmounted_first_tok_acc: float
    unmounted_first_tok_nll: float
    mounted_token_acc: float
    mounted_avg_nll: float
    mounted_first_tok_acc: float
    mounted_first_tok_nll: float
    delta_token_acc: float
    delta_avg_nll: float
    delta_first_tok_acc: float
    delta_first_tok_nll: float
    unmount_max_logit_diff: float
    general50_total_tokens: int
    general50_verify_tag_false_hits: int
    general50_e2e_false_gate_rate: float
    general50_e2e_max_logit_diff: float
    general50_forced_collision_false_gate_rate: float
    general50_forced_collision_mean_gate: float
    general50_forced_collision_max_logit_diff: float
    sample_predictions: list[dict]


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def compute_backbone_fingerprint(backbone: nn.Module) -> dict[str, str]:
    """Hash a deterministic sample of every backbone parameter tensor to verify 0-bit mutation."""
    fp: dict[str, str] = {}
    for name, p in backbone.named_parameters():
        flat = p.detach().reshape(-1)
        if flat.numel() > 256:
            # Sample start, middle, end slices (fast even for 1.7B params)
            mid = flat.numel() // 2
            sample = torch.cat([flat[:64], flat[mid : mid + 64], flat[-64:]]).to("cpu", torch.float32)
        else:
            sample = flat.to("cpu", torch.float32)
        fp[name] = hashlib.blake2b(sample.numpy().tobytes(), digest_size=12).hexdigest()
    return fp


def _resolve_profile(model_id: str, backbone: nn.Module) -> BackboneProfile:
    low = model_id.lower()
    for key, prof in BACKBONE_PROFILES.items():
        if key in low or prof.hf_repo_id.lower() == low:
            return prof
    num_layers = int(getattr(backbone.config, "num_hidden_layers", 24))
    d_model = int(getattr(backbone.config, "hidden_size", 2048))
    return resolve_profile_from_config(num_layers=num_layers, d_model=d_model, name=model_id)


def _decode_single_token(tokenizer, token_id: int) -> str:
    return tokenizer.decode([int(token_id)], skip_special_tokens=False, clean_up_tokenization_spaces=False)


def _find_symbol_hit_positions(
    token_ids: Sequence[int],
    tokenizer,
    blender: EgmMultiModBlender,
    prefer_xxh3: bool = True,
) -> tuple[list[int], dict[int, list[float]]]:
    """Run real RollingSpanHasher token-by-token against an .egm mmap blender."""
    hasher = RollingSpanHasher(prefer_xxh3=prefer_xxh3)
    hit_positions: list[int] = []
    hit_vecs: dict[int, list[float]] = {}
    for pos, tid in enumerate(token_ids):
        tok_txt = _decode_single_token(tokenizer, tid)
        probes = hasher.push_token_text(tok_txt)
        lookup = blender.query_probes(probes)
        if not lookup.zero_flag:
            hit_positions.append(pos)
            hit_vecs[pos] = lookup.vector_256
    return hit_positions, hit_vecs


@dataclass
class PreparedCanaryBatch:
    items: list[CanarySpecItem]
    input_ids: torch.Tensor       # [N, S]
    attention_mask: torch.Tensor  # [N, S]
    target_ids: torch.Tensor      # [N, S] (-100 except continuation tokens)
    first_tok_pos: list[int]      # index of first target token (right at symbol tail)
    inject_pos_mask: torch.Tensor # [N, S] bool: exact symbol-tail position(s)
    prompt_lens: list[int]
    cont_lens: list[int]
    anchor_feats: torch.Tensor    # [N, 256]
    context_feats: torch.Tensor   # [N, 256]
    distractor_feats: torch.Tensor # [N, 256]


def prepare_canary_batch(
    items: Sequence[CanarySpecItem],
    tokenizer,
    device: torch.device,
) -> PreparedCanaryBatch:
    """Build padded CausalLM next-token prediction tensors aligned to exact anchor tail tokens."""
    enc = HashedCharNgramEncoder256()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)

    seq_inputs: list[list[int]] = []
    seq_targets: list[list[int]] = []
    prompt_lens: list[int] = []
    cont_lens: list[int] = []
    first_tok_pos: list[int] = []

    a_feats: list[list[float]] = []
    c_feats: list[list[float]] = []
    d_feats: list[list[float]] = []

    for idx, it in enumerate(items):
        # Prompt ends directly on `{it.symbol}` so RollingSpanHasher fires on the exact final prompt token!
        prompt_text = f"AetherFlux3D API specification for {it.symbol}"
        cont_text = f" {it.return_type} {it.error_code} {it.align_bytes}"

        p_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
        c_ids = tokenizer.encode(cont_text, add_special_tokens=False)
        full = p_ids + c_ids

        # Standard CausalLM shift: position t predicts full[t + 1]
        inp = full[:-1]
        tgt = [-100] * (len(p_ids) - 1) + c_ids
        assert len(inp) == len(tgt)

        seq_inputs.append(inp)
        seq_targets.append(tgt)
        prompt_lens.append(len(p_ids))
        cont_lens.append(len(c_ids))
        first_tok_pos.append(len(p_ids) - 1)

        a_feats.append(enc(it.symbol, it.symbol))
        c_feats.append(
            enc(
                it.symbol,
                f"return_type={it.return_type} align={it.align_bytes} error_code={it.error_code} {it.signature}",
            )
        )
        dist_sent = TRAIN_DISTRACTOR_SENTENCES[idx % len(TRAIN_DISTRACTOR_SENTENCES)]
        d_feats.append(enc(dist_sent[:16], dist_sent))

    max_len = max(len(s) for s in seq_inputs)
    bsz = len(items)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    target_ids = torch.full((bsz, max_len), -100, dtype=torch.long)
    inject_pos_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    for i in range(bsz):
        l_i = len(seq_inputs[i])
        input_ids[i, :l_i] = torch.tensor(seq_inputs[i], dtype=torch.long)
        attention_mask[i, :l_i] = 1
        target_ids[i, :l_i] = torch.tensor(seq_targets[i], dtype=torch.long)
        # Anchor ends at prompt_lens[i] - 1 (exact token where RollingSpanHasher matches symbol suffix)
        inject_pos_mask[i, prompt_lens[i] - 1] = True

    return PreparedCanaryBatch(
        items=list(items),
        input_ids=input_ids.to(device),
        attention_mask=attention_mask.to(device),
        target_ids=target_ids.to(device),
        first_tok_pos=first_tok_pos,
        inject_pos_mask=inject_pos_mask.to(device),
        prompt_lens=prompt_lens,
        cont_lens=cont_lens,
        anchor_feats=torch.tensor(a_feats, dtype=torch.float32, device=device),
        context_feats=torch.tensor(c_feats, dtype=torch.float32, device=device),
        distractor_feats=torch.tensor(d_feats, dtype=torch.float32, device=device),
    )


@torch.no_grad()
def evaluate_logits_on_canary(
    logits: torch.Tensor,
    batch: PreparedCanaryBatch,
    tokenizer,
    collect_samples: bool = False,
) -> tuple[float, float, float, float, list[dict]]:
    """Compute (token_acc, avg_nll, first_tok_acc, first_tok_nll, samples)."""
    logits_f32 = logits.float()
    targets = batch.target_ids

    valid_mask = targets != -100
    nll_all = F.cross_entropy(
        logits_f32.reshape(-1, logits_f32.size(-1)),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    preds_all = logits_f32.argmax(dim=-1)
    tok_acc = float((preds_all[valid_mask] == targets[valid_mask]).float().mean().item())

    first_nlls: list[float] = []
    first_hits: list[float] = []
    samples: list[dict] = []

    for i, pos in enumerate(batch.first_tok_pos):
        t_id = int(targets[i, pos].item())
        row_logits = logits_f32[i, pos]
        nll_i = float(F.cross_entropy(row_logits.unsqueeze(0), torch.tensor([t_id], device=row_logits.device)).item())
        pred_i = int(row_logits.argmax().item())
        first_nlls.append(nll_i)
        first_hits.append(1.0 if pred_i == t_id else 0.0)

        if collect_samples and i < 6:
            cont_slice = slice(pos, pos + batch.cont_lens[i])
            pred_cont_ids = preds_all[i, cont_slice].tolist()
            tgt_cont_ids = targets[i, cont_slice].tolist()
            samples.append(
                {
                    "symbol": batch.items[i].symbol,
                    "target_text": tokenizer.decode(tgt_cont_ids, skip_special_tokens=True),
                    "predicted_text": tokenizer.decode(pred_cont_ids, skip_special_tokens=True),
                    "first_token_match": pred_i == t_id,
                    "first_token_nll": round(nll_i, 4),
                }
            )

    return (
        tok_acc,
        float(nll_all.item()),
        sum(first_hits) / len(first_hits),
        sum(first_nlls) / len(first_nlls),
        samples,
    )


def run_grafting_experiment(
    model_id: str,
    count: int = 20,
    steps: int = 80,
    warmup_steps: int = 25,
    lr: float = 5e-3,
    device_str: str = "auto",
    dtype_str: str = "bfloat16",
    seed: int = 20261223,
    save_json_path: Path | None = None,
) -> GraftingAuditMetrics:
    torch.manual_seed(seed)
    device = select_device(device_str)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_str]

    print(f"[Track B] Loading tokenizer & model: {model_id} on {device} ({dtype_str})")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    backbone = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
    )
    backbone.to(device)
    backbone.eval()

    # Enforce 100% frozen backbone BEFORE snapshot
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone_total_params = sum(p.numel() for p in backbone.parameters())
    fp_before = compute_backbone_fingerprint(backbone)

    profile = _resolve_profile(model_id, backbone)
    graft = EngramKernelGraft(backbone, profile=profile, tau=0.15)
    graft.hook1_socket.to(device)
    graft.hook2_socket.to(device)
    graft.sidecar_ports.to(device)
    graft.cvec_ports.to(device)

    projector = TinyEncProjector(d_enc=D_ENGRAM).to(device)
    trainer = SocketGraftTrainer(
        graft=graft,
        projector=projector,
        lr=lr,
        weight_decay=1e-4,
        null_gate_penalty=3.5,
    )
    socket_trainable_params = trainer.count_trainable_parameters()

    print(
        f"[Track B] Profile: {profile.key} (L={profile.num_layers}, d={profile.d_model}, "
        f"Hook1=L{profile.hook1_layer}, Hook2=L{profile.hook2_layer})"
    )
    print(
        f"[Track B] Backbone params: {backbone_total_params:,} (0 trainable) | "
        f"Socket+Projector trainable: {socket_trainable_params:,} ({socket_trainable_params / backbone_total_params:.3%})"
    )

    items = generate_canary_sdk_items(seed=seed, count=count)
    batch = prepare_canary_batch(items, tokenizer, device)

    # Also tokenize training distractor sentences for explicit general-text gate-closing regularization
    dist_enc = tokenizer(
        TRAIN_DISTRACTOR_SENTENCES,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=48,
    )
    dist_input_ids = dist_enc["input_ids"].to(device)
    dist_attn_mask = dist_enc["attention_mask"].to(device)

    # Keep frozen backbone permanently in .eval() so transformers v5 kernels never re-kernelize per step
    def _set_socket_train(mode: bool) -> None:
        graft.training = mode
        graft.hook1_socket.train(mode)
        graft.hook2_socket.train(mode)
        projector.train(mode)

    _set_socket_train(False)
    with torch.no_grad():
        base_out = graft(input_ids=batch.input_ids, attention_mask=batch.attention_mask, engram_vecs=None)
        base_logits = base_out.logits.detach().clone()
    unm_tok_acc, unm_nll, unm_f_acc, unm_f_nll, _ = evaluate_logits_on_canary(
        base_logits, batch, tokenizer, collect_samples=False
    )
    print(
        f"[Track B] Baseline (Unmounted): tok_acc={unm_tok_acc:.2%}, avg_nll={unm_nll:.4f}, "
        f"first_tok_acc={unm_f_acc:.2%}, first_tok_nll={unm_f_nll:.4f}"
    )

    # 2. Two-Phase Socket Grafting (prevents Dead-ReLU Gate Collapse on frozen 1.7B backbones!)
    # Phase 1 (step <= warmup_steps): freeze gate params open so W_proj & TinyEncProjector learn useful recall first.
    # Phase 2 (step >  warmup_steps): unfreeze bilinear cosine gate and jointly optimize LM loss + pos margin + null suppression.
    gate_params = [
        p
        for sock in (graft.hook1_socket, graft.hook2_socket)
        for name, p in sock.named_parameters()
        if name.startswith("gate_")
    ]

    t_train0 = time.perf_counter()
    last_lm_loss = 0.0
    last_pos_gate = 0.0
    last_neg_gate = 0.0

    mb_size = min(10, count)
    for step in range(1, steps + 1):
        in_warmup = step <= warmup_steps
        for gp in gate_params:
            gp.requires_grad_(not in_warmup)

        _set_socket_train(True)
        trainer.optimizer.zero_grad(set_to_none=True)

        perm = torch.randperm(count, device=device)
        step_lm_losses: list[float] = []
        step_pos_gates: list[float] = []
        step_neg_gates: list[float] = []

        num_chunks = math.ceil(count / mb_size)
        for c_start in range(0, count, mb_size):
            idx_slice = perm[c_start : c_start + mb_size]
            mb_in = batch.input_ids[idx_slice]
            mb_am = batch.attention_mask[idx_slice]
            mb_tg = batch.target_ids[idx_slice]
            mb_pm = batch.inject_pos_mask[idx_slice]
            mb_af = batch.anchor_feats[idx_slice]
            mb_cf = batch.context_feats[idx_slice]
            mb_df = batch.distractor_feats[idx_slice]

            bsz_m, seq_m = mb_in.shape
            z_pos = projector.encode_to_256d(mb_af, mb_cf, simulate_int8=True)
            pos_mask_3d = mb_pm.unsqueeze(-1).to(z_pos.dtype)
            engram_stream = pos_mask_3d * z_pos.unsqueeze(1)
            zero_mask = ~mb_pm

            out_pos = graft(
                input_ids=mb_in,
                attention_mask=mb_am,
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
                    vals = g.squeeze(-1)[mb_pm]
                    if vals.numel() > 0:
                        pg_list.append(vals.mean())
            pos_gate_tensor = torch.stack(pg_list).mean() if pg_list else torch.tensor(0.0, device=device)
            step_pos_gates.append(float(pos_gate_tensor.detach().item()))

            if in_warmup:
                loss = lm_loss / num_chunks
            else:
                # Positive survival margin keeps true-anchor gate healthy above tau while distractors close to 0.0
                pos_margin_loss = F.relu(0.55 - pos_gate_tensor)

                # Negative 1: Mismatched .egm vector on Canary prompts
                z_neg = projector.encode_to_256d(mb_af.roll(shifts=1, dims=0), mb_df, simulate_int8=True)
                neg_stream = pos_mask_3d * z_neg.unsqueeze(1)
                _ = graft(
                    input_ids=mb_in,
                    attention_mask=mb_am,
                    engram_vecs=neg_stream,
                    zero_mask=zero_mask,
                )
                ng_penalties = []
                for g in (graft.last_hook1_gate, graft.last_hook2_gate):
                    if g is not None:
                        nvals = g.squeeze(-1)[mb_pm]
                        if nvals.numel() > 0:
                            ng_penalties.append((nvals ** 2).mean())
                            step_neg_gates.append(float(nvals.detach().mean().item()))

                # Negative 2: Forced collision on unrelated general training sentences (once per step)
                if c_start == 0:
                    d_bsz, d_seq = dist_input_ids.shape
                    z_col = z_pos[: min(d_bsz, bsz_m)].detach()
                    if z_col.size(0) < d_bsz:
                        reps = math.ceil(d_bsz / z_col.size(0))
                        z_col = z_col.repeat(reps, 1)[:d_bsz]
                    col_stream = z_col.unsqueeze(1).expand(d_bsz, d_seq, D_ENGRAM)
                    col_zero = dist_attn_mask == 0
                    _ = graft(
                        input_ids=dist_input_ids,
                        attention_mask=dist_attn_mask,
                        engram_vecs=col_stream,
                        zero_mask=col_zero,
                    )
                    valid_d = dist_attn_mask.bool()
                    for g in (graft.last_hook1_gate, graft.last_hook2_gate):
                        if g is not None:
                            cvals = g.squeeze(-1)[valid_d]
                            if cvals.numel() > 0:
                                ng_penalties.append((cvals ** 2).mean())
                                step_neg_gates.append(float(cvals.detach().mean().item()))

                null_loss = torch.stack(ng_penalties).mean() if ng_penalties else torch.tensor(0.0, device=device)
                loss = (lm_loss + 1.5 * pos_margin_loss + trainer.null_gate_penalty * null_loss) / num_chunks

            loss.backward()
            step_lm_losses.append(float(lm_loss.item()))

        torch.nn.utils.clip_grad_norm_(trainer.trainable_params, max_norm=1.0)
        trainer.optimizer.step()

        last_lm_loss = sum(step_lm_losses) / len(step_lm_losses)
        last_pos_gate = sum(step_pos_gates) / max(1, len(step_pos_gates))
        last_neg_gate = sum(step_neg_gates) / max(1, len(step_neg_gates)) if step_neg_gates else 0.0
        if step == 1 or step == warmup_steps or step % 15 == 0 or step == steps:
            phase_tag = "P1-Warmup" if in_warmup else "P2-Joint "
            print(
                f"  step {step:3d}/{steps} [{phase_tag}]: lm_loss={last_lm_loss:.4f}, "
                f"pos_gate={last_pos_gate:.3f}, neg_gate={last_neg_gate:.4f}",
                flush=True,
            )

    for gp in gate_params:
        gp.requires_grad_(True)

    train_elapsed_sec = time.perf_counter() - t_train0

    # Verify 100% Frozen Backbone Invariant after training!
    backbone_trainable_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    fp_after = compute_backbone_fingerprint(backbone)
    backbone_mutated_params = sum(1 for k in fp_before if fp_before[k] != fp_after[k])
    assert backbone_trainable_params == 0, f"Freeze violation: {backbone_trainable_params} trainable backbone params!"
    assert backbone_mutated_params == 0, f"Freeze violation: {backbone_mutated_params} backbone tensors mutated!"
    assert all(p.grad is None for p in backbone.parameters()), "Backbone parameter accumulated gradient!"
    print("[Track B] Verified 100% Frozen Backbone invariant: 0 trainable params, 0 mutated tensors, all grads None.")

    # 3. Export learned 256d vectors into real .egm ABI v0.1 file & mount via mmap + RollingSpanHasher!
    _set_socket_train(False)
    with torch.no_grad():
        compiled_vecs = projector.encode_to_256d(
            batch.anchor_feats, batch.context_feats, simulate_int8=False
        ).cpu().tolist()

    records = [AnchorRecord(anchor=items[i].symbol, vector_256=compiled_vecs[i], salience=1.0) for i in range(count)]

    with tempfile.TemporaryDirectory() as tmp:
        egm_path = build_egm_file(Path(tmp) / "grafted_canary_sdk.egm", records)
        egm_file_bytes = egm_path.stat().st_size

        t_m0 = time.perf_counter()
        with EgmCartridge("grafted_canary_sdk", egm_path, override_mode="replace") as cart:
            blender = EgmMultiModBlender([cart])
            egm_mount_ms = (time.perf_counter() - t_m0) * 1000.0

            # Build mounted engram stream strictly via RollingSpanHasher + mmap lookup (0 extra prompt tokens!)
            bsz, seq_len = batch.input_ids.shape
            mounted_stream = torch.zeros(bsz, seq_len, D_ENGRAM, dtype=torch.float32)
            mounted_zero_mask = torch.ones(bsz, seq_len, dtype=torch.bool)
            egm_hit_items = 0

            for i in range(bsz):
                row_len = int(batch.attention_mask[i].sum().item())
                row_ids = batch.input_ids[i, :row_len].cpu().tolist()
                hit_positions, hit_vecs = _find_symbol_hit_positions(
                    row_ids, tokenizer, blender, prefer_xxh3=cart.prefer_xxh3
                )
                if hit_positions:
                    egm_hit_items += 1
                    for pos in hit_positions:
                        mounted_stream[i, pos] = torch.tensor(hit_vecs[pos], dtype=torch.float32)
                        mounted_zero_mask[i, pos] = False

            with torch.no_grad():
                mounted_out = graft(
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    engram_vecs=mounted_stream.to(device),
                    zero_mask=mounted_zero_mask.to(device),
                )
                mounted_logits = mounted_out.logits.detach()

            mnt_tok_acc, mnt_nll, mnt_f_acc, mnt_f_nll, sample_preds = evaluate_logits_on_canary(
                mounted_logits, batch, tokenizer, collect_samples=True
            )
            print(
                f"[Track B] Mounted (.egm mmap, 0 extra tokens, hits={egm_hit_items}/{count}): "
                f"tok_acc={mnt_tok_acc:.2%} (+{mnt_tok_acc - unm_tok_acc:.2%}), "
                f"avg_nll={mnt_nll:.4f} ({mnt_nll - unm_nll:+.4f}), "
                f"first_tok_acc={mnt_f_acc:.2%} (+{mnt_f_acc - unm_f_acc:.2%}), "
                f"first_tok_nll={mnt_f_nll:.4f} ({mnt_f_nll - unm_f_nll:+.4f})"
            )

            # 4. Null-Safe Evaluation on 50 Unrelated General Sentences
            g50_total_tokens = 0
            g50_tag_hits = 0
            g50_e2e_gate_fires = 0
            g50_e2e_max_diff = 0.0

            g50_forced_gate_fires = 0
            g50_forced_gate_sum = 0.0
            g50_forced_gate_cnt = 0
            g50_forced_max_diff = 0.0

            # Sample one compiled .egm vector for forced Stage-3 collision stress test
            collision_vec_t = torch.tensor(compiled_vecs[0], dtype=torch.float32, device=device)

            with torch.no_grad():
                for sent in EVAL_GENERAL_50:
                    s_ids = tokenizer.encode(sent, add_special_tokens=True)
                    t_ids = torch.tensor([s_ids], dtype=torch.long, device=device)
                    s_len = len(s_ids)
                    g50_total_tokens += s_len

                    ref_g_logits = graft(input_ids=t_ids, engram_vecs=None).logits

                    # (D-1) End-to-end via real .egm mmap + RollingSpanHasher
                    hit_pos, hit_vecs = _find_symbol_hit_positions(
                        s_ids, tokenizer, blender, prefer_xxh3=cart.prefer_xxh3
                    )
                    g50_tag_hits += len(hit_pos)

                    e_stream = torch.zeros(1, s_len, D_ENGRAM, dtype=torch.float32, device=device)
                    z_mask = torch.ones(1, s_len, dtype=torch.bool, device=device)
                    for pos in hit_pos:
                        e_stream[0, pos] = torch.tensor(hit_vecs[pos], dtype=torch.float32, device=device)
                        z_mask[0, pos] = False

                    e2e_logits = graft(input_ids=t_ids, engram_vecs=e_stream, zero_mask=z_mask).logits
                    diff_e2e = float((e2e_logits.float() - ref_g_logits.float()).abs().max().item())
                    g50_e2e_max_diff = max(g50_e2e_max_diff, diff_e2e)
                    for g in (graft.last_hook1_gate, graft.last_hook2_gate):
                        if g is not None:
                            g50_e2e_gate_fires += int((g > 0.0).sum().item())

                    # (D-2) Adversarial Stage-3 Forced Collision Stress Test (zero_mask=False everywhere!)
                    col_stream = collision_vec_t.view(1, 1, D_ENGRAM).expand(1, s_len, D_ENGRAM)
                    col_zero = torch.zeros(1, s_len, dtype=torch.bool, device=device)
                    col_logits = graft(input_ids=t_ids, engram_vecs=col_stream, zero_mask=col_zero).logits
                    diff_col = float((col_logits.float() - ref_g_logits.float()).abs().max().item())
                    g50_forced_max_diff = max(g50_forced_max_diff, diff_col)
                    for g in (graft.last_hook1_gate, graft.last_hook2_gate):
                        if g is not None:
                            g50_forced_gate_fires += int((g > 0.0).sum().item())
                            g50_forced_gate_sum += float(g.sum().item())
                            g50_forced_gate_cnt += int(g.numel())

        # 5. Unmount leak check (bit-exact passthrough to baseline logits)
        with torch.no_grad():
            unm_after_logits = graft(
                input_ids=batch.input_ids, attention_mask=batch.attention_mask, engram_vecs=None
            ).logits
            unmount_max_logit_diff = float((unm_after_logits.float() - base_logits.float()).abs().max().item())

    e2e_false_rate = g50_e2e_gate_fires / max(1, g50_total_tokens * 2)
    forced_false_rate = g50_forced_gate_fires / max(1, g50_forced_gate_cnt)
    forced_mean_gate = g50_forced_gate_sum / max(1, g50_forced_gate_cnt)

    print(
        f"[Track B] Null-Safe 50 general sentences ({g50_total_tokens} tokens): "
        f"E2E verify_tag_hits={g50_tag_hits}, E2E false_gate_rate={e2e_false_rate:.4%}, "
        f"E2E max_logit_diff={g50_e2e_max_diff:.6f} | "
        f"Forced-Collision Stage-3 gate_fire_rate={forced_false_rate:.4%}, mean_gate={forced_mean_gate:.5f}"
    )
    print(f"[Track B] Unmount check: max_logit_diff={unmount_max_logit_diff:.6f}")

    metrics = GraftingAuditMetrics(
        model_id=model_id,
        device=str(device),
        backbone_dtype=dtype_str,
        num_layers=profile.num_layers,
        d_model=profile.d_model,
        hook1_layer=profile.hook1_layer,
        hook2_layer=profile.hook2_layer,
        backbone_total_params=backbone_total_params,
        backbone_trainable_params=backbone_trainable_params,
        backbone_mutated_params=backbone_mutated_params,
        socket_trainable_params=socket_trainable_params,
        num_canary_items=count,
        train_steps=steps,
        train_elapsed_sec=round(train_elapsed_sec, 2),
        final_train_lm_loss=round(last_lm_loss, 4),
        final_train_pos_gate=round(last_pos_gate, 4),
        final_train_neg_gate=round(last_neg_gate, 5),
        egm_file_bytes=egm_file_bytes,
        egm_mount_ms=round(egm_mount_ms, 3),
        egm_hit_items=egm_hit_items,
        unmounted_token_acc=round(unm_tok_acc, 4),
        unmounted_avg_nll=round(unm_nll, 4),
        unmounted_first_tok_acc=round(unm_f_acc, 4),
        unmounted_first_tok_nll=round(unm_f_nll, 4),
        mounted_token_acc=round(mnt_tok_acc, 4),
        mounted_avg_nll=round(mnt_nll, 4),
        mounted_first_tok_acc=round(mnt_f_acc, 4),
        mounted_first_tok_nll=round(mnt_f_nll, 4),
        delta_token_acc=round(mnt_tok_acc - unm_tok_acc, 4),
        delta_avg_nll=round(mnt_nll - unm_nll, 4),
        delta_first_tok_acc=round(mnt_f_acc - unm_f_acc, 4),
        delta_first_tok_nll=round(mnt_f_nll - unm_f_nll, 4),
        unmount_max_logit_diff=unmount_max_logit_diff,
        general50_total_tokens=g50_total_tokens,
        general50_verify_tag_false_hits=g50_tag_hits,
        general50_e2e_false_gate_rate=round(e2e_false_rate, 6),
        general50_e2e_max_logit_diff=g50_e2e_max_diff,
        general50_forced_collision_false_gate_rate=round(forced_false_rate, 6),
        general50_forced_collision_mean_gate=round(forced_mean_gate, 6),
        general50_forced_collision_max_logit_diff=round(g50_forced_max_diff, 6),
        sample_predictions=sample_preds,
    )
    if save_json_path is not None:
        save_json_path.parent.mkdir(parents=True, exist_ok=True)
        save_json_path.write_text(json.dumps(asdict(metrics), indent=2, ensure_ascii=False), encoding="utf-8")
    return metrics


class _CharByteTokenizer:
    """Zero-download deterministic tokenizer for --self-check offline verification."""

    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        raw = [b + 4 for b in text.encode("utf-8")]
        return ([2] + raw) if add_special_tokens else raw

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True, **_kwargs) -> str:
        bs = bytearray()
        for i in ids:
            if i >= 4:
                bs.append(i - 4)
            elif not skip_special_tokens:
                continue
        return bs.decode("utf-8", errors="ignore")


class _SelfCheckDecoderLayer(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, 4, batch_first=True)
        self.norm2 = nn.RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2, bias=False),
            nn.SiLU(),
            nn.Linear(d_model * 2, d_model, bias=False),
        )

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, None]:
        n = self.norm1(h)
        a, _ = self.attn(n, n, n, attn_mask=mask, need_weights=False)
        h = h + a
        h = h + self.ffn(self.norm2(h))
        return (h, None)


class _SelfCheckCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 264, d_model: int = 96, num_layers: int = 6) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"hidden_size": d_model, "num_hidden_layers": num_layers})()
        self.model = nn.Module()
        self.model.embed = nn.Embedding(vocab_size, d_model)
        self.model.layers = nn.ModuleList([_SelfCheckDecoderLayer(d_model) for _ in range(num_layers)])
        self.model.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        s = input_ids.size(1)
        mask = torch.triu(torch.full((s, s), float("-inf"), device=input_ids.device), diagonal=1)
        h = self.model.embed(input_ids)
        for layer in self.model.layers:
            h, _ = layer(h, mask)
        logits = self.lm_head(self.model.norm(h))
        return type("Out", (), {"logits": logits})()


def run_self_check() -> None:
    """Fast offline self-check verifying alignment, .egm mmap lookup, freezing & 0-ULP passthrough."""
    t0 = time.perf_counter()
    torch.manual_seed(123)
    tok = _CharByteTokenizer()
    backbone = _SelfCheckCausalLM().eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    fp_before = compute_backbone_fingerprint(backbone)

    graft = EngramKernelGraft(backbone, tau=0.15)
    proj = TinyEncProjector(d_enc=D_ENGRAM)
    trainer = SocketGraftTrainer(graft, proj, lr=1e-2, null_gate_penalty=2.5)

    items = generate_canary_sdk_items(count=4)
    batch = prepare_canary_batch(items, tok, torch.device("cpu"))

    for _ in range(15):
        trainer.train_step(
            batch.input_ids,
            batch.target_ids,
            batch.inject_pos_mask,
            batch.anchor_feats,
            batch.context_feats,
            distractor_feat=batch.distractor_feats,
        )

    fp_after = compute_backbone_fingerprint(backbone)
    assert fp_before == fp_after, "Self-check backbone fingerprint mutated!"

    graft.eval()
    proj.eval()
    with torch.no_grad():
        vecs = proj.encode_to_256d(batch.anchor_feats, batch.context_feats, simulate_int8=False).tolist()
        base_logits = graft(batch.input_ids, engram_vecs=None).logits

    records = [AnchorRecord(anchor=items[i].symbol, vector_256=vecs[i], salience=1.0) for i in range(len(items))]
    with tempfile.TemporaryDirectory() as tmp:
        egm_path = build_egm_file(Path(tmp) / "self_check.egm", records)
        with EgmCartridge("self_check", egm_path, override_mode="replace") as cart:
            blender = EgmMultiModBlender([cart])
            for i in range(len(items)):
                row_len = int(batch.attention_mask[i].sum().item())
                row_ids = batch.input_ids[i, :row_len].tolist()
                hits, _ = _find_symbol_hit_positions(row_ids, tok, blender, prefer_xxh3=cart.prefer_xxh3)
                assert batch.first_tok_pos[i] in hits, f"Expected hit at {batch.first_tok_pos[i]}, got {hits}"
            # Verify 0 false hits on general 50 sentences
            false_hits = 0
            for sent in EVAL_GENERAL_50:
                hits, _ = _find_symbol_hit_positions(tok.encode(sent), tok, blender, prefer_xxh3=cart.prefer_xxh3)
                false_hits += len(hits)
            assert false_hits == 0, f"Unexpected false hits on EVAL_GENERAL_50: {false_hits}"

    with torch.no_grad():
        after_logits = graft(batch.input_ids, engram_vecs=None).logits
    assert torch.equal(base_logits, after_logits), "Unmount passthrough not 0-ULP bit-exact!"
    print(f"[run_hf_grafting_mini --self-check] ALL CHECKS PASSED in {(time.perf_counter() - t0)*1000:.1f} ms!")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-1 Track B: HF Frozen-Backbone 256d Socket Grafting")
    parser.add_argument("--self-check", action="store_true", help="Run fast offline self-check and exit")
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B", help="HuggingFace model ID (no auth token required)")
    parser.add_argument("--count", type=int, default=20, help="Number of AetherFlux3D canary API pairs (16-24)")
    parser.add_argument("--steps", type=int, default=80, help="Socket grafting training steps")
    parser.add_argument("--warmup-steps", type=int, default=25, help="Phase-1 content warmup steps (gate frozen open)")
    parser.add_argument("--lr", type=float, default=5e-3, help="AdamW learning rate for socket+projector")
    parser.add_argument("--device", default="auto", choices=["auto", "xpu", "cpu"], help="Execution device")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--save-json", type=Path, default=None, help="Optional path to save raw JSON metrics")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_check:
        run_self_check()
        return 0

    metrics = run_grafting_experiment(
        model_id=args.model,
        count=args.count,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        lr=args.lr,
        device_str=args.device,
        dtype_str=args.dtype,
        save_json_path=args.save_json,
    )
    print(json.dumps(asdict(metrics), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
