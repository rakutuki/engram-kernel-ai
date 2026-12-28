"""Stage-14E Track 14E-2: ~10-Minute Desktop Intel Arc Pro B70 Warm-Start Real-LR `INT4_SYM` QAT Polish.

Root-cause fix for Stage-14D's ineffective Tail-15% QAT (`lr=1.5e-6`, `val_loss 0.2533 -> 1.3809`):
  - Warm-starts directly from the verified winning FP16 checkpoint
    (`poc/.cache/stage14d_colab_out/ek_116b_52k_v2_distilled_fp16.zip`).
  - Strictly freezes `embed_tokens` (`requires_grad=False`, asserting `embed_tokens_max_abs_drift == 0.0`
    exact 0-ULP invariance).
  - Activates **100%-step symmetric `INT4_SYM` FakeQuant STE from Step 0** across all 168 Transformer
    Linear layers using the exact NPU40XX deployment `group_size` (`128` or `64`).
  - Runs `240` optimizer steps (~10 min on B70 31.16 GB GDDR6 at `micro_bs=4, accum=4, grad_ckpt=False`)
    with **real QAT learning rate `lr = 1.5e-5 -> 2.0e-6`** (20-step linear warmup + cosine decay,
    `wd = 0.002`, `0.85 KL(T=1.5) + 0.15 CE + 0.20 HID + 0.15 SENS`, `w_copy = 3.0`), upsampling
    exact-symbol Grounded-Synthesis, Counterfactual/Replace, and Persona-Wrapped `PASSTHROUGH_ARTIFACT`.
  - Runs `evaluate_student()` **WITH `INT4_SYM` FakeQuant hooks ENABLED** at Step 0, Step 120, and
    Step 240, saving the FP16 master weights from the step with the **lowest quantized validation loss**.
  - Guarantees detached restoration of Desktop `:8080` (`START-HERE59.bat`, `HTTP 200 OK`,
    `{"loaded": true, "status": "ok"}`) inside `finally:` via `b70_xpu_offload.restore_b70_port8080`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from scripts.b70_xpu_offload import (
    B70SshTarget,
    check_b70_port8080_health,
    discover_b70_ssh_target,
    ensure_b70_xpu_venv_and_stage_files,
    launch_b70_detached_worker,
    pause_b70_port8080,
    poll_b70_worker_status,
    pull_b70_staging_outputs,
    redact_b70_text,
    restore_b70_port8080,
    run_b70_powershell,
    scp_to_b70,
    stop_b70_worker_and_cleanup_temp,
)

DEFAULT_STAGE14D_BUNDLE_ZIP = POC_ROOT / ".cache" / "stage14d_colab_bundle" / "stage14d_colab_bundle.zip"
DEFAULT_STAGE14D_FP16_ZIP = POC_ROOT / ".cache" / "stage14d_colab_out" / "ek_116b_52k_v2_distilled_fp16.zip"
DEFAULT_STAGE14E_QAT_OUT_DIR = POC_ROOT / ".cache" / "stage14e_qat_out"

STAGE14E_QAT_OUTPUT_SPEC: dict[str, Any] = {
    "plan_key": "ek116b_v3_qat",
    "zip_name": "ek_116b_52k_v3_qat_fp16.zip",
    "sha_name": "ek_116b_52k_v3_qat_fp16.sha256",
    "report_name": "qat_polish_report_ek116b_v3.json",
    "min_zip_bytes": 1_500_000_000,
}


def build_stage14e_b70_qat_polish_script(
    *,
    remote_bundle_zip: str,
    remote_warm_fp16_zip: str,
    local_hf_model_dir: str,
    direct_out_dir: str,
    refresh_cache_path: str,
    progress_json_path: str,
    local_workdir: str,
    qat_group_size: int = 128,
    total_opt_steps: int = 240,
    warmup_steps: int = 20,
    lr_peak: float = 1.5e-5,
    lr_min: float = 2.0e-6,
    weight_decay: float = 0.002,
    effective_batch_size: int = 16,
    max_seq_len: int = 1024,
    copy_weight: float = 3.0,
    alpha_kl: float = 0.85,
    alpha_ce: float = 0.15,
    alpha_hid: float = 0.20,
    alpha_sensor: float = 0.15,
    distill_temp: float = 1.5,
    eval_steps: tuple[int, ...] = (0, 120, 240),
    seed: int = 20261227,
) -> str:
    """Build self-contained remote Intel Arc Pro B70 (32GB XPU) Real-LR 100%-step `INT4_SYM` QAT Polish script."""
    sp = STAGE14E_QAT_OUTPUT_SPEC
    min_lr_ratio = max(0.01, float(lr_min) / max(1e-9, float(lr_peak)))
    return f'''#!/usr/bin/env python3
"""Auto-generated Stage-14E Track 14E-2 B70 Warm-Start Real-LR INT4_SYM QAT Polish Worker."""
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["USE_KERNELS"] = "0"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, Qwen3ForCausalLM

REMOTE_BUNDLE_ZIP = Path({remote_bundle_zip!r})
REMOTE_WARM_FP16_ZIP = Path({remote_warm_fp16_zip!r})
LOCAL_HF_MODEL_DIR = Path({local_hf_model_dir!r})
DIRECT_OUT_DIR = Path({direct_out_dir!r})
REFRESH_CACHE_PATH = Path({refresh_cache_path!r})
PROGRESS_JSON_PATH = Path({progress_json_path!r})
LOCAL_WORKDIR = Path({local_workdir!r})

OUTPUT_ZIP_NAME = {sp["zip_name"]!r}
OUTPUT_SHA_NAME = {sp["sha_name"]!r}
OUTPUT_REP_NAME = {sp["report_name"]!r}
MIN_ZIP_BYTES = {int(sp["min_zip_bytes"])}

QAT_GROUP_SIZE = {int(qat_group_size)}
TOTAL_OPT_STEPS = {int(total_opt_steps)}
WARMUP_STEPS = {int(warmup_steps)}
LR_PEAK = {float(lr_peak)!r}
LR_MIN = {float(lr_min)!r}
MIN_LR_RATIO = {float(min_lr_ratio)!r}
WEIGHT_DECAY = {float(weight_decay)!r}
EFFECTIVE_BATCH_SIZE = {int(effective_batch_size)}
MAX_SEQ_LEN = {int(max_seq_len)}
COPY_WEIGHT = {float(copy_weight)!r}
ALPHA_KL = {float(alpha_kl)!r}
ALPHA_CE = {float(alpha_ce)!r}
ALPHA_HID = {float(alpha_hid)!r}
ALPHA_SENSOR = {float(alpha_sensor)!r}
DISTILL_TEMP = {float(distill_temp)!r}
EVAL_STEPS = set({list(eval_steps)!r})
SEED = {int(seed)}

LOG_TAG = "[Stage-14E B70-QAT]"
t_global0 = time.perf_counter()

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

assert hasattr(torch, "xpu") and torch.xpu.is_available(), "Intel XPU not available on Desktop B70!"
DEVICE = torch.device("xpu:0")
torch.xpu.manual_seed_all(SEED)
props = torch.xpu.get_device_properties(0)
gpu_name = torch.xpu.get_device_name(0)
vram_gb = round(props.total_memory / (1024 ** 3), 2)
AMP_DTYPE = torch.bfloat16
MICRO_BS = 4 if vram_gb >= 24.0 else 2
GRAD_ACCUM = max(1, EFFECTIVE_BATCH_SIZE // MICRO_BS)
VAL_BS = 8 if vram_gb >= 24.0 else 2

def _empty_cache():
    try:
        torch.xpu.empty_cache()
    except Exception:
        pass

def _write_progress(phase, **kw):
    payload = {{"phase": phase, "ts": round(time.time(), 2), "backend": "desktop_arc_pro_b70_xpu", **kw}}
    try:
        PROGRESS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = PROGRESS_JSON_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(PROGRESS_JSON_PATH)
    except Exception:
        pass

print(f"{{LOG_TAG}} Device={{gpu_name}} ({{vram_gb}} GB) | micro_bs={{MICRO_BS}} accum={{GRAD_ACCUM}} | g={{QAT_GROUP_SIZE}} | steps={{TOTAL_OPT_STEPS}} lr={{LR_PEAK}}->{{LR_MIN}}", flush=True)
_write_progress("init", gpu_name=gpu_name, vram_gb=vram_gb, total_opt_steps=TOTAL_OPT_STEPS)

# 1. Extract bundle + warm-start FP16 student checkpoint
work_sub = LOCAL_WORKDIR / "stage14e_qat_work"
if work_sub.exists():
    shutil.rmtree(work_sub)
work_sub.mkdir(parents=True, exist_ok=True)

bundle_dir = work_sub / "bundle"
with zipfile.ZipFile(REMOTE_BUNDLE_ZIP, "r") as zf:
    zf.extractall(bundle_dir)

warm_dir = work_sub / "warm_student"
with zipfile.ZipFile(REMOTE_WARM_FP16_ZIP, "r") as zf:
    zf.extractall(warm_dir)

student_warm_hf = warm_dir / "best_student_hf"
assert (student_warm_hf / "config.json").exists(), f"Missing warm-start best_student_hf in {{REMOTE_WARM_FP16_ZIP}}"

plan_path = bundle_dir / "surgery_plan_ek116b_v2.json"
if not plan_path.exists():
    plan_path = warm_dir / "surgery_plan.json"
sp = json.loads(plan_path.read_text(encoding="utf-8"))
kept_ids_obj = json.loads((bundle_dir / "kept_old_ids.json").read_text(encoding="utf-8"))
KEPT_OLD_IDS = [int(x) for x in kept_ids_obj["kept_old_ids"]]
STUDENT_SENSOR_IDX = int(sp["student_sensor_layer_idx"])
TEACHER_SENSOR_IDX = int(sp["teacher_sensor_layer_idx"])
STUDENT_ANCHOR_IDXS = [int(x) for x in sp["student_anchor_layer_indices"]]
TEACHER_ANCHOR_IDXS = [int(x) for x in sp["teacher_anchor_layer_indices"]]

tok_52k = AutoTokenizer.from_pretrained(str(student_warm_hf))
assert len(tok_52k) == 52224

# 2. Load corpus (prefer already-refreshed Step 3.5 cache on B70, else bundle train.jsonl)
def _load_jsonl(p):
    return [json.loads(ln) for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]

raw_train = []
if REFRESH_CACHE_PATH.exists():
    cache_obj = json.loads(REFRESH_CACHE_PATH.read_text(encoding="utf-8"))
    if isinstance(cache_obj, list):
        raw_train = list(cache_obj)
    elif isinstance(cache_obj, dict):
        for k in ("train_records", "refreshed_train", "records", "train_rows", "items"):
            if isinstance(cache_obj.get(k), list) and len(cache_obj[k]) > 0:
                raw_train = list(cache_obj[k])
                break
    if raw_train:
        print(f"{{LOG_TAG}} Reused Step-3.5 refreshed corpus cache ({{len(raw_train)}} records)!", flush=True)
if not raw_train:
    raw_train = _load_jsonl(bundle_dir / "stage14d_distill_train.jsonl")
    print(f"{{LOG_TAG}} Loaded bundle stage14d_distill_train.jsonl ({{len(raw_train)}} records).", flush=True)
assert len(raw_train) >= 1000, f"Unexpectedly small raw_train={{len(raw_train)}}"
raw_val = _load_jsonl(bundle_dir / "stage14d_distill_val.jsonl")

# Upsample exact-symbol Grounded-Synthesis, Counterfactual/Replace, and Persona-Wrapped PASSTHROUGH_ARTIFACT (2x)
upsampled_train = []
cat_counts = Counter()
for rec in raw_train:
    cat = str(rec.get("category", ""))
    txt_all = " ".join(str(m.get("content", "")) for m in rec.get("messages", []))
    is_priority_copy = (
        ("grounded" in cat.lower())
        or ("copy" in cat.lower())
        or ("counterfactual" in cat.lower())
        or ("replace" in cat.lower())
        or ("persona" in cat.lower())
        or ("passthrough" in cat.lower())
        or ("PASSTHROUGH_ARTIFACT" in txt_all)
        or ("VERIFIED_FACTS" in txt_all)
        or ("ERR_" in txt_all)
    )
    upsampled_train.append(rec)
    cat_counts[cat] += 1
    if is_priority_copy:
        upsampled_train.append(rec)
        cat_counts[cat + "_up"] += 1

print(f"{{LOG_TAG}} QAT dataset: raw_train={{len(raw_train)}} -> upsampled={{len(upsampled_train)}} | val={{len(raw_val)}}", flush=True)

# 3. Tokenize with exact w_copy=3.0 span weighting (code/symbols/numbers/JSON)
COPY_SPAN_RE = re.compile(r"`[^`]+`|\\b[A-Z][A-Za-z0-9_]{3,}\\b|\\bERR_[A-Z0-9_]+\\b|0x[0-9A-Fa-f]+|\\b\\d+(?:\\.\\d+)?\\b|\\{{[^{{}}]*\\}}")

def _encode_rec(rec):
    msgs = rec["messages"]
    prompt_msgs = msgs[:-1]
    asst_text = str(msgs[-1]["content"])
    prompt_str = tok_52k.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full_str = tok_52k.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    p_ids = tok_52k.encode(prompt_str, add_special_tokens=False)
    f_ids = tok_52k.encode(full_str, add_special_tokens=False)
    if len(f_ids) > MAX_SEQ_LEN:
        f_ids = f_ids[:MAX_SEQ_LEN]
    p_len = min(len(p_ids), max(0, len(f_ids) - 1))
    labels = [-100] * p_len + f_ids[p_len:]
    weights = [0.0] * p_len + [1.0] * (len(f_ids) - p_len)

    # Boost exact-symbol / numeric / JSON tokens inside assistant completion by COPY_WEIGHT (3.0)
    if COPY_WEIGHT > 1.0 and p_len < len(f_ids):
        special_spans = [m.group(0) for m in COPY_SPAN_RE.finditer(asst_text)]
        boost_tok_ids = set()
        for sp_s in special_spans:
            for tid in tok_52k.encode(sp_s, add_special_tokens=False):
                boost_tok_ids.add(int(tid))
        for idx in range(p_len, len(f_ids)):
            if int(f_ids[idx]) in boost_tok_ids:
                weights[idx] = COPY_WEIGHT
    return {{"input_ids": f_ids, "labels": labels, "weights": weights}}

class _EncDS(Dataset):
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        return self.items[i]

PAD_ID = int(tok_52k.pad_token_id if tok_52k.pad_token_id is not None else 52198)
def _collate(batch):
    ml = max(len(x["input_ids"]) for x in batch)
    ml = ((ml + 7) // 8) * 8
    inp, att, lab, wgt = [], [], [], []
    for x in batch:
        n = len(x["input_ids"])
        pad = ml - n
        inp.append(x["input_ids"] + [PAD_ID] * pad)
        att.append([1] * n + [0] * pad)
        lab.append(x["labels"] + [-100] * pad)
        wgt.append(x["weights"] + [0.0] * pad)
    return (
        torch.tensor(inp, dtype=torch.long),
        torch.tensor(att, dtype=torch.long),
        torch.tensor(lab, dtype=torch.long),
        torch.tensor(wgt, dtype=torch.float32),
    )

t_tok0 = time.perf_counter()
enc_train = [_encode_rec(r) for r in upsampled_train]
enc_val = [_encode_rec(r) for r in raw_val]
print(f"{{LOG_TAG}} Tokenized train={{len(enc_train)}} val={{len(enc_val)}} in {{time.perf_counter()-t_tok0:.1f}}s", flush=True)

# 4. Load Frozen 28L 52K Teacher & Warm-Start 24L Student (embed_tokens strictly frozen!)
_write_progress("loading_models", total_opt_steps=TOTAL_OPT_STEPS)
print(f"{{LOG_TAG}} Loading frozen 28L teacher from {{LOCAL_HF_MODEL_DIR}} and warm-start student...", flush=True)
teacher = Qwen3ForCausalLM.from_pretrained(str(LOCAL_HF_MODEL_DIR), torch_dtype=torch.bfloat16)
# Project teacher embed_tokens / lm_head to 52K exactly like Stage-14D
idx_t = torch.tensor(KEPT_OLD_IDS, dtype=torch.long)
with torch.no_grad():
    w_emb_52k = teacher.model.embed_tokens.weight.detach()[idx_t].clone()
    teacher.resize_token_embeddings(len(KEPT_OLD_IDS))
    teacher.model.embed_tokens.weight.copy_(w_emb_52k)
    if hasattr(teacher, "lm_head") and teacher.lm_head.weight.data_ptr() != teacher.model.embed_tokens.weight.data_ptr():
        teacher.lm_head.weight.copy_(w_emb_52k)
teacher.config.vocab_size = len(KEPT_OLD_IDS)
teacher.config.use_cache = False
for p in teacher.parameters():
    p.requires_grad = False
teacher.eval().to(DEVICE)

student = Qwen3ForCausalLM.from_pretrained(str(student_warm_hf), torch_dtype=torch.bfloat16)
student.config.use_cache = False
# Snapshot initial embed_tokens in FP16/BF16 exact bytes for 0-ULP invariance proof
emb_init_cpu = student.model.embed_tokens.weight.detach().cpu().clone()
for p in student.parameters():
    p.requires_grad = True
student.model.embed_tokens.weight.requires_grad = False
if hasattr(student, "lm_head"):
    student.lm_head.weight.requires_grad = False
trainable_params = [p for p in student.parameters() if p.requires_grad]
student.to(DEVICE)
print(f"{{LOG_TAG}} Student trainable params={{sum(p.numel() for p in trainable_params):,}} | embed_tokens FROZEN ({{emb_init_cpu.numel():,}})", flush=True)

# 5. Attach 100%-step INT4_SYM FakeQuant STE hooks from Step 0 across all 168 Linear layers!
def int4_sym_fake_quant_ste(weight, group_size=128):
    # Compute dequantized tensor strictly under torch.no_grad() so autograd retains ZERO
    # intermediate FP32 reshape/clamp/scale tensors (~20 GB GDDR6 saved on B70!).
    with torch.no_grad():
        orig_shape = weight.shape
        orig_dtype = weight.dtype
        in_dim = orig_shape[-1]
        pad = (group_size - (in_dim % group_size)) % group_size
        w_fp32 = weight.detach().float()
        if pad > 0:
            w_fp32 = F.pad(w_fp32, (0, pad))
        wg = w_fp32.reshape(-1, group_size)
        max_abs = wg.abs().amax(dim=-1, keepdim=True)
        scale = torch.clamp(max_abs / 7.0, min=1e-8)
        q = torch.clamp(torch.round(wg / scale), -8.0, 7.0)
        deq = (q * scale).reshape(w_fp32.shape)
        if pad > 0:
            deq = deq[..., :in_dim]
        deq = deq.reshape(orig_shape).to(dtype=orig_dtype)
    return weight + (deq - weight.detach())

TARGET_SUFFIXES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
qat_handles = []
class _QATHandle:
    def __init__(self, mod, orig_fwd):
        self._mod = mod
        self._orig = orig_fwd
    def remove(self):
        object.__setattr__(self._mod, "forward", self._orig)

def _wrap_linear(mod, gs):
    def _fwd(x):
        return F.linear(x, int4_sym_fake_quant_ste(mod.weight, group_size=gs), mod.bias)
    return _fwd

for nm, mod in student.named_modules():
    if isinstance(mod, nn.Linear) and any(nm.endswith(suf) for suf in TARGET_SUFFIXES):
        orig_fwd = mod.forward
        object.__setattr__(mod, "forward", _wrap_linear(mod, QAT_GROUP_SIZE))
        qat_handles.append(_QATHandle(mod, orig_fwd))

assert len(qat_handles) == 168, f"Expected 168 Linear QAT hooks for 24L model, got {{len(qat_handles)}}"
print(f"{{LOG_TAG}} Attached 100%-step INT4_SYM (g={{QAT_GROUP_SIZE}}) FakeQuant STE hooks to {{len(qat_handles)}} Linear layers from Step 0!", flush=True)

# 6. Loss + Quantized Validation Evaluator (WITH INT4_SYM FakeQuant hooks ENABLED!)
def compute_4term_loss(inp, att, lab, wgt):
    with torch.no_grad():
        t_out = teacher(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
        t_logits = t_out.logits[:, :-1, :].float()
        t_anchors = [t_out.hidden_states[i + 1].detach() for i in TEACHER_ANCHOR_IDXS] + [t_out.hidden_states[-1].detach()]
        t_sens = t_out.hidden_states[TEACHER_SENSOR_IDX + 1].detach()

    s_out = student(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
    s_logits = s_out.logits[:, :-1, :].float()
    shift_lab = lab[:, 1:]
    shift_wgt = wgt[:, 1:]
    valid_mask = (shift_lab != -100)
    w_eff = shift_wgt * valid_mask.float()
    w_denom = torch.clamp(w_eff.sum(), min=1.0)

    ce_tok = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), shift_lab.reshape(-1), ignore_index=-100, reduction="none").reshape_as(shift_lab)
    ce_loss = (ce_tok * w_eff).sum() / w_denom

    s_logp = F.log_softmax(s_logits / DISTILL_TEMP, dim=-1)
    t_prob = F.softmax(t_logits / DISTILL_TEMP, dim=-1)
    kl_tok = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1) * (DISTILL_TEMP ** 2)
    kl_loss = (kl_tok * w_eff).sum() / w_denom

    tok_mask = att.float()
    def _cos_l(hs, ht):
        c = F.cosine_similarity(hs.float(), ht.float(), dim=-1)
        mc = (c * tok_mask).sum() / torch.clamp(tok_mask.sum(), min=1.0)
        return 1.0 - mc, mc

    s_anchors = [s_out.hidden_states[i + 1] for i in STUDENT_ANCHOR_IDXS] + [s_out.hidden_states[-1]]
    h_losses = []
    for hs_a, ht_a in zip(s_anchors, t_anchors):
        hl, _ = _cos_l(hs_a, ht_a)
        h_losses.append(hl)
    hid_loss = sum(h_losses) / float(len(h_losses))
    sens_loss, sens_cos = _cos_l(s_out.hidden_states[STUDENT_SENSOR_IDX + 1], t_sens)

    total = ALPHA_KL * kl_loss + ALPHA_CE * ce_loss + ALPHA_HID * hid_loss + ALPHA_SENSOR * sens_loss
    return total, ce_loss.detach(), kl_loss.detach(), hid_loss.detach(), sens_cos.detach()

val_loader = DataLoader(_EncDS(enc_val), batch_size=VAL_BS, shuffle=False, collate_fn=_collate)

@torch.no_grad()
def evaluate_student():
    student.eval()
    tot = ce = kl = hid = sc = 0.0
    nb = 0
    for inp, att, lab, wgt in val_loader:
        inp, att, lab, wgt = inp.to(DEVICE), att.to(DEVICE), lab.to(DEVICE), wgt.to(DEVICE)
        with torch.amp.autocast("xpu", dtype=AMP_DTYPE):
            l, lce, lkl, lhid, lsc = compute_4term_loss(inp, att, lab, wgt)
        tot += float(l.item())
        ce += float(lce.item())
        kl += float(lkl.item())
        hid += float(lhid.item())
        sc += float(lsc.item())
        nb += 1
    student.train()
    return {{
        "val_loss": round(tot / max(1, nb), 4),
        "val_ce": round(ce / max(1, nb), 4),
        "val_kl": round(kl / max(1, nb), 4),
        "val_hid_loss": round(hid / max(1, nb), 4),
        "val_sensor_cos": round(sc / max(1, nb), 4),
    }}

# 7. Real-LR Optimizer & Scheduler (lr = 1.5e-5 -> 2.0e-6)
optimizer = torch.optim.AdamW(trainable_params, lr=LR_PEAK, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))
def _lr_lambda(step_idx):
    if step_idx < WARMUP_STEPS:
        return float(step_idx + 1) / float(max(1, WARMUP_STEPS))
    prog = float(step_idx - WARMUP_STEPS) / float(max(1, TOTAL_OPT_STEPS - WARMUP_STEPS))
    cos_v = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cos_v
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

best_student_dir = work_sub / "best_student_hf"
best_qat_val_loss = 1e9
best_qat_step = -1
best_state_cpu = None
qat_eval_history = []
train_history = []

def _snapshot_best_cpu():
    return {{k: v.detach().cpu().clone() for k, v in student.state_dict().items()}}

# Step 0 quantized validation baseline!
ev0 = evaluate_student()
qat_eval_history.append({{"step": 0, "qat_hooks_enabled": True, **ev0}})
print(f"{{LOG_TAG}} Step 0 Quantized Val (INT4_SYM g={{QAT_GROUP_SIZE}}): val_loss={{ev0['val_loss']:.4f}} | kl={{ev0['val_kl']:.4f}} | ce={{ev0['val_ce']:.4f}} | sens_cos={{ev0['val_sensor_cos']:.4f}}", flush=True)
if ev0["val_loss"] < best_qat_val_loss:
    best_qat_val_loss = ev0["val_loss"]
    best_qat_step = 0
    best_state_cpu = _snapshot_best_cpu()

# Training loop: exactly TOTAL_OPT_STEPS optimizer steps
t_train0 = time.perf_counter()
train_loader = DataLoader(_EncDS(enc_train), batch_size=MICRO_BS, shuffle=True, collate_fn=_collate, drop_last=True)
data_iter = iter(train_loader)
optimizer.zero_grad(set_to_none=True)
acc_l = acc_ce = acc_kl = acc_hl = acc_sc = 0.0
acc_n = 0

for global_step in range(1, TOTAL_OPT_STEPS + 1):
    student.train()
    step_l = step_ce = step_kl = step_hl = step_sc = 0.0
    for micro_i in range(GRAD_ACCUM):
        try:
            inp, att, lab, wgt = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            inp, att, lab, wgt = next(data_iter)
        seq_len_b = int(inp.shape[1])
        sub_bs = MICRO_BS if seq_len_b <= 640 else (2 if seq_len_b <= 896 else 1)
        n_subs = math.ceil(inp.shape[0] / float(sub_bs))
        for si in range(0, inp.shape[0], sub_bs):
            s_inp = inp[si : si + sub_bs].to(DEVICE)
            s_att = att[si : si + sub_bs].to(DEVICE)
            s_lab = lab[si : si + sub_bs].to(DEVICE)
            s_wgt = wgt[si : si + sub_bs].to(DEVICE)
            frac = float(s_inp.shape[0]) / float(inp.shape[0] * GRAD_ACCUM)
            with torch.amp.autocast("xpu", dtype=AMP_DTYPE):
                loss, lce, lkl, lhid, lsc = compute_4term_loss(s_inp, s_att, s_lab, s_wgt)
                (loss * frac).backward()
            step_l += float(loss.item()) * frac
            step_ce += float(lce.item()) * frac
            step_kl += float(lkl.item()) * frac
            step_hl += float(lhid.item()) * frac
            step_sc += float(lsc.item()) * frac

    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)

    acc_l += step_l; acc_ce += step_ce; acc_kl += step_kl; acc_hl += step_hl; acc_sc += step_sc; acc_n += 1
    if global_step % 20 == 0 or global_step == TOTAL_OPT_STEPS:
        el_min = (time.perf_counter() - t_train0) / 60.0
        eta_min = el_min * (TOTAL_OPT_STEPS - global_step) / float(global_step)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        rec_log = {{
            "step": global_step,
            "loss": round(acc_l / max(1, acc_n), 4),
            "ce": round(acc_ce / max(1, acc_n), 4),
            "kl": round(acc_kl / max(1, acc_n), 4),
            "hid": round(acc_hl / max(1, acc_n), 4),
            "sensor_cos": round(acc_sc / max(1, acc_n), 4),
            "lr": round(cur_lr, 8),
            "elapsed_min": round(el_min, 2),
        }}
        train_history.append(rec_log)
        print(
            f"  [QAT-g{{QAT_GROUP_SIZE}} | Step {{global_step}}/{{TOTAL_OPT_STEPS}}] "
            f"loss={{rec_log['loss']:.4f}} ce={{rec_log['ce']:.4f}} kl={{rec_log['kl']:.4f}} "
            f"hid={{rec_log['hid']:.4f}} sens_cos={{rec_log['sensor_cos']:.4f}} lr={{cur_lr:.2e}} "
            f"({{el_min:.2f}}m, eta={{eta_min:.2f}}m)",
            flush=True,
        )
        _write_progress("training", global_step=global_step, total_opt_steps=TOTAL_OPT_STEPS, elapsed_min=round(el_min, 2), eta_min=round(eta_min, 2), latest_loss=rec_log["loss"])
        acc_l = acc_ce = acc_kl = acc_hl = acc_sc = 0.0
        acc_n = 0

    if global_step in EVAL_STEPS:
        ev = evaluate_student()
        qat_eval_history.append({{"step": global_step, "qat_hooks_enabled": True, **ev}})
        is_best = ev["val_loss"] < best_qat_val_loss
        print(
            f"{{LOG_TAG}} Step {{global_step}} Quantized Val (INT4_SYM g={{QAT_GROUP_SIZE}}): "
            f"val_loss={{ev['val_loss']:.4f}} | kl={{ev['val_kl']:.4f}} | ce={{ev['val_ce']:.4f}} | "
            f"sens_cos={{ev['val_sensor_cos']:.4f}} | best={{is_best}}",
            flush=True,
        )
        if is_best:
            best_qat_val_loss = ev["val_loss"]
            best_qat_step = global_step
            best_state_cpu = _snapshot_best_cpu()

# 8. Remove QAT hooks, restore best quantized-val weights in-memory (no HF Hub kernel reload!), prove 0-ULP embed_tokens, save FP16 ZIP!
for h in qat_handles:
    h.remove()
qat_handles.clear()

assert best_state_cpu is not None
student.load_state_dict(best_state_cpu)
emb_after_cpu = student.model.embed_tokens.weight.detach().cpu()
emb_zero_ulp = bool(torch.equal(emb_after_cpu, emb_init_cpu))
emb_max_abs_drift = float((emb_after_cpu.float() - emb_init_cpu.float()).abs().max().item())
assert emb_zero_ulp and emb_max_abs_drift == 0.0, f"Frozen embed_tokens drifted! max={{emb_max_abs_drift}}"
print(f"{{LOG_TAG}} Frozen embed_tokens 0-ULP PROOF PASS: max_abs_drift={{emb_max_abs_drift}}", flush=True)

# Evaluate best checkpoint in FP mode for comparison
final_eval_fp = evaluate_student()
print(f"{{LOG_TAG}} Best (Step {{best_qat_step}}) Post-QAT FP Val: val_loss={{final_eval_fp['val_loss']:.4f}} | kl={{final_eval_fp['val_kl']:.4f}} | sens_cos={{final_eval_fp['val_sensor_cos']:.4f}}", flush=True)

# Save clean FP16 safetensors directly from CPU copy
best_fp16_dir = work_sub / "best_student_fp16_pack" / "best_student_hf"
best_fp16_dir.mkdir(parents=True, exist_ok=True)
student.eval().to(device="cpu", dtype=torch.float16)
student.save_pretrained(str(best_fp16_dir), safe_serialization=True)
tok_52k.save_pretrained(str(best_fp16_dir))
shutil.copyfile(plan_path, best_fp16_dir.parent / "surgery_plan.json")

train_elapsed_min = round((time.perf_counter() - t_train0) / 60.0, 2)
total_elapsed_min = round((time.perf_counter() - t_global0) / 60.0, 2)

DIRECT_OUT_DIR.mkdir(parents=True, exist_ok=True)
out_zip = DIRECT_OUT_DIR / OUTPUT_ZIP_NAME
out_sha = DIRECT_OUT_DIR / OUTPUT_SHA_NAME
out_rep = DIRECT_OUT_DIR / OUTPUT_REP_NAME

report = {{
    "stage": "Stage-14E-Track-14E-2-B70-QAT-Polish",
    "execution_backend": "desktop_arc_pro_b70_xpu",
    "gpu_name": gpu_name,
    "vram_gb": vram_gb,
    "qat_group_size": QAT_GROUP_SIZE,
    "total_opt_steps": TOTAL_OPT_STEPS,
    "warmup_steps": WARMUP_STEPS,
    "lr_peak": LR_PEAK,
    "lr_min": LR_MIN,
    "weight_decay": WEIGHT_DECAY,
    "micro_batch_size": MICRO_BS,
    "grad_accum_steps": GRAD_ACCUM,
    "embed_tokens_zero_ulp_unchanged": emb_zero_ulp,
    "embed_tokens_max_abs_drift": emb_max_abs_drift,
    "step0_qat_val": ev0,
    "best_qat_step": best_qat_step,
    "best_qat_val_loss": best_qat_val_loss,
    "qat_val_drop": round(ev0["val_loss"] - best_qat_val_loss, 4),
    "best_post_qat_fp_val": final_eval_fp,
    "qat_eval_history": qat_eval_history,
    "train_history": train_history,
    "train_elapsed_min": train_elapsed_min,
    "total_elapsed_min": total_elapsed_min,
}}
out_rep.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
shutil.copyfile(out_rep, best_fp16_dir.parent / OUTPUT_REP_NAME)

# Pack uncompressed ZIP for ultra-fast LAN transfer
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
    for p in sorted(best_fp16_dir.parent.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(best_fp16_dir.parent).as_posix())

h = hashlib.sha256()
with out_zip.open("rb") as f:
    for blk in iter(lambda: f.read(8 * 1024 * 1024), b""):
        h.update(blk)
zip_sha = h.hexdigest()
zip_sz = out_zip.stat().st_size
assert zip_sz >= MIN_ZIP_BYTES, f"Output ZIP too small: {{zip_sz}} < {{MIN_ZIP_BYTES}}"
out_sha.write_text(f"{{zip_sha}}  {{OUTPUT_ZIP_NAME}}\\n", encoding="utf-8")

_write_progress("done", global_step=TOTAL_OPT_STEPS, total_opt_steps=TOTAL_OPT_STEPS, best_qat_step=best_qat_step, best_qat_val_loss=best_qat_val_loss, elapsed_min=total_elapsed_min)
print(f"STAGE14E_QAT_DONE=1 PLAN=ek116b_v3_qat SIZE_BYTES={{zip_sz}} SHA256={{zip_sha}} EMB_ZERO_ULP=1 BEST_STEP={{best_qat_step}} BEST_QAT_VAL={{best_qat_val_loss}}", flush=True)
'''


def run_stage14e_b70_qat_polish(
    *,
    qat_group_size: int = 128,
    total_opt_steps: int = 240,
    lr_peak: float = 1.5e-5,
    lr_min: float = 2.0e-6,
    bundle_zip: Path = DEFAULT_STAGE14D_BUNDLE_ZIP,
    warm_fp16_zip: Path = DEFAULT_STAGE14D_FP16_ZIP,
    out_dir: Path = DEFAULT_STAGE14E_QAT_OUT_DIR,
    poll_interval_sec: float = 20.0,
    max_wait_sec: float = 3600.0,
) -> dict[str, Any]:
    """Execute Stage-14E Track 14E-2 on Desktop Arc Pro B70 with mandatory `finally:` `:8080` restoration."""
    assert bundle_zip.is_file(), f"Missing Stage-14D bundle: {bundle_zip}"
    assert warm_fp16_zip.is_file(), f"Missing warm-start FP16 ZIP: {warm_fp16_zip}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    target: B70SshTarget = discover_b70_ssh_target()
    print(f"[Track 14E-2] Discovered Desktop B70 target ({target.safe_summary()})", flush=True)

    # 1. Preflight while :8080 stays online (reuses existing .venv_xpu & Qwen3-1.7B teacher!)
    pre = ensure_b70_xpu_venv_and_stage_files(
        target,
        bundle_zip=bundle_zip,
        local_hf_dir=POC_ROOT / ".cache" / "hf_source_qwen3_1_7b",
    )
    work_dir = str(pre["work_dir"])
    venv_py = str(pre["venv_py"])
    remote_bundle = str(pre["remote_bundle"])
    remote_hf_dir = str(pre["remote_hf_dir"])
    remote_warm_zip = f"{work_dir}\\ek_116b_52k_v2_distilled_fp16.zip"
    remote_out_dir = f"{work_dir}\\out_stage14e_qat"
    remote_refresh_cache = f"{work_dir}\\refreshed_corpus_cache.json"
    remote_progress = f"{work_dir}\\b70_progress.json"

    # Stage warm-start FP16 ZIP (skip if matching size already on Desktop B70)
    local_warm_sz = warm_fp16_zip.stat().st_size
    r_sz = run_b70_powershell(
        target,
        f"if (Test-Path '{remote_warm_zip}') {{ (Get-Item '{remote_warm_zip}').Length }} else {{ 0 }}",
        timeout_sec=20.0,
    )
    rem_sz = int(re.sub(r"[^0-9]", "", r_sz.stdout or "0") or "0")
    if rem_sz != local_warm_sz:
        print(f"[Track 14E-2] Staging warm-start FP16 checkpoint ({local_warm_sz / (1024**3):.2f} GB) over LAN...", flush=True)
        t_scp = time.perf_counter()
        r_up = scp_to_b70(target, warm_fp16_zip, remote_warm_zip, timeout_sec=600.0)
        if r_up.returncode != 0:
            raise RuntimeError(f"SCP warm-start ZIP failed: {redact_b70_text(r_up.stderr or r_up.stdout, target.secret_tokens())}")
        print(f"  -> Staged in {time.perf_counter() - t_scp:.1f}s", flush=True)
    else:
        print("[Track 14E-2] Warm-start FP16 checkpoint already staged on B70 (exact size match).", flush=True)

    script_src = build_stage14e_b70_qat_polish_script(
        remote_bundle_zip=remote_bundle,
        remote_warm_fp16_zip=remote_warm_zip,
        local_hf_model_dir=remote_hf_dir,
        direct_out_dir=remote_out_dir,
        refresh_cache_path=remote_refresh_cache,
        progress_json_path=remote_progress,
        local_workdir=work_dir,
        qat_group_size=qat_group_size,
        total_opt_steps=total_opt_steps,
        lr_peak=lr_peak,
        lr_min=lr_min,
    )

    pause_info: dict[str, Any] = {}
    restore_info: dict[str, Any] = {}
    pull_info: dict[str, Any] = {}
    qat_report: dict[str, Any] = {}
    paused_8080 = False

    try:
        # Stop any stale worker before pausing :8080 so GDDR6 is 100% clean
        stop_b70_worker_and_cleanup_temp(target, work_dir=work_dir, keep_venv=True, keep_hf_cache=True)
        pause_info = pause_b70_port8080(target, venv_py=venv_py)
        paused_8080 = True
        print(
            f"[Track 14E-2] Desktop :8080 safely paused in {pause_info['pause_elapsed_s']}s | "
            f"GPU={pause_info['xpu_device_name']} ({pause_info['xpu_total_memory_gb']} GB)",
            flush=True,
        )

        launch_info = launch_b70_detached_worker(
            target,
            work_dir=work_dir,
            venv_py=venv_py,
            script_content=script_src,
        )
        print(f"[Track 14E-2] Launched detached B70 QAT worker (PID={launch_info['worker_pid']})", flush=True)

        # Poll until STAGE14E_QAT_DONE=1 or worker exit
        deadline = time.perf_counter() + float(max_wait_sec)
        last_line = ""
        done_ok = False
        while time.perf_counter() < deadline:
            time.sleep(float(poll_interval_sec))
            st = poll_b70_worker_status(target, work_dir=work_dir, tail_lines=10)
            raw_tail = st.get("log_tail") or []
            if isinstance(raw_tail, (str, dict)):
                raw_tail = [raw_tail]
            tail = [str(x["value"]) if isinstance(x, dict) and "value" in x else str(x) for x in raw_tail]
            for ln in tail:
                if "STAGE14E_QAT_DONE=1" in ln:
                    done_ok = True
            cur_last = tail[-1] if tail else ""
            if cur_last and cur_last != last_line:
                print(f"  [B70] {redact_b70_text(cur_last, target.secret_tokens())}", flush=True)
                last_line = cur_last
            if done_ok:
                break
            if not st.get("alive", True):
                # Re-check log tail once more for completion marker
                st2 = poll_b70_worker_status(target, work_dir=work_dir, tail_lines=25)
                raw_tail2 = st2.get("log_tail") or []
                if isinstance(raw_tail2, (str, dict)):
                    raw_tail2 = [raw_tail2]
                tail2 = [str(x["value"]) if isinstance(x, dict) and "value" in x else str(x) for x in raw_tail2]
                if any("STAGE14E_QAT_DONE=1" in x for x in tail2):
                    done_ok = True
                    break
                raise RuntimeError(
                    "B70 QAT worker exited without STAGE14E_QAT_DONE=1:\n"
                    + redact_b70_text("\n".join(tail2[-20:]), target.secret_tokens())
                )

        if not done_ok:
            raise TimeoutError(f"B70 QAT worker timed out after {max_wait_sec:.0f}s")

        sp = STAGE14E_QAT_OUTPUT_SPEC
        pull_info = pull_b70_staging_outputs(
            target,
            remote_out_dir=remote_out_dir,
            local_staging_dir=out_dir,
            file_names=(sp["zip_name"], sp["sha_name"], sp["report_name"]),
        )
        # Verify SHA-256 locally
        zpath = out_dir / sp["zip_name"]
        expected_sha = (out_dir / sp["sha_name"]).read_text(encoding="utf-8").strip().split()[0]
        h = hashlib.sha256()
        with zpath.open("rb") as f:
            for blk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(blk)
        actual_sha = h.hexdigest()
        assert actual_sha == expected_sha, f"Pulled QAT ZIP SHA-256 mismatch: {actual_sha} != {expected_sha}"
        qat_report = json.loads((out_dir / sp["report_name"]).read_text(encoding="utf-8"))
        assert qat_report.get("embed_tokens_zero_ulp_unchanged") is True
        assert float(qat_report.get("embed_tokens_max_abs_drift", 1.0)) == 0.0
        print(
            f"[Track 14E-2] Pulled & SHA-256 verified {zpath.name} ({zpath.stat().st_size / (1024**3):.2f} GB) | "
            f"Step0 QAT val={qat_report['step0_qat_val']['val_loss']} -> Best(Step {qat_report['best_qat_step']})={qat_report['best_qat_val_loss']}",
            flush=True,
        )
    finally:
        # Clean temporary QAT build artifacts on Desktop B70 (keep .venv_xpu & hf cache)
        try:
            stop_b70_worker_and_cleanup_temp(target, work_dir=work_dir, keep_venv=True, keep_hf_cache=True)
            run_b70_powershell(
                target,
                f"Remove-Item -Recurse -Force '{work_dir}\\stage14e_qat_work','{remote_out_dir}' -ErrorAction SilentlyContinue",
                timeout_sec=30.0,
            )
        except Exception as clean_exc:
            print(f"[Track 14E-2 WARN] Cleanup warning: {redact_b70_text(str(clean_exc), target.secret_tokens())}", flush=True)
        # MANDATORY: Always restore Desktop :8080 detached and verify HTTP 200 OK!
        if paused_8080:
            restore_info = restore_b70_port8080(target, timeout_sec=240.0)
            ok_h, code_h, body_h = check_b70_port8080_health(target, via_ssh_localhost=True)
            assert ok_h and code_h == 200, f"Desktop :8080 restore verification failed: {code_h} {body_h}"

    audit = {
        "track": "Track-14E-2-B70-QAT-Polish",
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "target_summary": target.safe_summary(),
        "pause_info": pause_info,
        "restore_info": restore_info,
        "pull_info": pull_info,
        "qat_report": qat_report,
    }
    audit_p = out_dir / "stage14e_b70_qat_audit.json"
    audit_p.write_text(redact_b70_text(json.dumps(audit, indent=2, ensure_ascii=False), target.secret_tokens()), encoding="utf-8")
    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-14E Track 14E-2 Desktop Arc Pro B70 Real-LR INT4_SYM QAT Polish")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--lr-peak", type=float, default=1.5e-5)
    ap.add_argument("--lr-min", type=float, default=2.0e-6)
    args = ap.parse_args()
    res = run_stage14e_b70_qat_polish(
        qat_group_size=args.group_size,
        total_opt_steps=args.steps,
        lr_peak=args.lr_peak,
        lr_min=args.lr_min,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
