"""Stage-14A Verification Harness, Colab Notebook Generator, Bundle Packager & Full Prep Runner.

Covers:
  - Track 14A-1: Real `qwen3-1.7b-52k-fp16-ov` 28->22 layer Block-Influence + 6144->4608 SwiGLU FFN
                 structural surgery plan (`surgery_plan.json` & `kept_old_ids.json`)
  - Track 14A-2: Live B70 (262K) teacher synthesis (>=240 validated, concurrency<=2, masked IP)
                 merged with deterministic gold curriculum (>=2000 total -> 90% train / 10% val)
  - Track 14A-3: CU-safe Japanese Colab notebook (`notebooks/Stage14_EK_1B_52K_Slim_Distillation_Colab.ipynb`)
                 and compact `stage14_colab_bundle.zip` (~5-20 MB, 0 private IPs, 0/88 leak tokens)
  - CI Suite #21 (`--self-check`, < 10 s, 5 checks, zero 1.7B weights, zero network)

Usage:
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage14a_slim_prep_and_bundle.py --self-check
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage14a_slim_prep_and_bundle.py --mode all
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.egm_mmap import D_ENGRAM, HEADER_SIZE, HEADER_STRUCT, SLOT_SIZE, SLOT_STRUCT
from poc_b_socket.slim_core_surgery import (
    DEFAULT_PINNED_LAYERS,
    TARGET_INTERMEDIATE_SIZE,
    TARGET_NUM_HIDDEN_LAYERS,
    TEACHER_SENSOR_LAYER_IDX,
    build_mini_swiglu_lm,
    compute_block_influence_from_states,
    compute_ffn_channel_importance,
    compute_qwen3_exact_param_count,
    compute_stage14_composite_distill_loss,
    profile_52k_fp16_ir_and_build_surgery_plan,
    prune_mini_swiglu_lm,
    select_ffn_kept_indices_from_scores,
    select_kept_layers_by_bi,
)
from poc_b_socket.triage_head_surgery import (
    TRIAGE_CLASS_SPECS,
    TRIAGE_HEAD_SYSTEM_PROMPT,
    TRIAGE_TRIGGER_ID,
    TRIAGE_TRIGGER_TOKEN,
    TRIAGE_V2_CLASS_SPECS,
    build_zero_leak_friction_contrast_dataset,
    build_zero_leak_triage_dataset,
    collect_zero_leak_forbidden_tokens,
    verify_zero_leak_dataset,
)
from scripts.stage14_generate_b70_teacher_data import (
    CURRICULUM_RATIOS,
    audit_curriculum_records,
    build_curriculum_pool,
    find_forbidden_leak_tokens,
    find_private_lan_ips,
    merge_and_split_distill_corpus,
    run_live_b70_synthesis,
    validate_teacher_response,
)

DEFAULT_OV_MODELS_DIR = POC_ROOT / ".cache" / "ov_models"
SRC_52K_FP16_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-52k-fp16-ov"
SRC_152K_FP16_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-fp16-ov"
DEFAULT_BUNDLE_DIR = POC_ROOT / ".cache" / "stage14_colab_bundle"
DEFAULT_NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "Stage14_EK_1B_52K_Slim_Distillation_Colab.ipynb"

REQUIRED_BUNDLE_FILES: tuple[str, ...] = (
    "kept_old_ids.json",
    "surgery_plan.json",
    "stage14_distill_train.jsonl",
    "stage14_distill_val.jsonl",
    "triage_and_friction_calib.json",
)


# =============================================================================
# Triage + 4KiB Friction Sensor Calibration Data Export (for Colab Cell 5)
# =============================================================================


def build_triage_and_friction_calib_json(
    dst_path: Path,
    *,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Export Stage-13/13.5 zero-leak triage & friction contrast datasets for automatic refit on Colab."""
    tr_triage, va_triage = build_zero_leak_triage_dataset(seed=seed, train_per_class=135, val_per_class=25)
    tr_fric, va_fric = build_zero_leak_friction_contrast_dataset(seed=seed)

    triage_audit = verify_zero_leak_dataset(tr_triage + va_triage)
    fric_audit = verify_zero_leak_dataset(tr_fric + va_fric)

    payload = {
        "schema_version": "stage14a_triage_and_friction_calib_v1",
        "triage_system_prompt": TRIAGE_HEAD_SYSTEM_PROMPT,
        "triage_trigger_id": TRIAGE_TRIGGER_ID,
        "triage_trigger_token": TRIAGE_TRIGGER_TOKEN,
        "triage_6class_specs": [
            {"id": tid, "token": tok, "name": nm} for tid, tok, nm in TRIAGE_CLASS_SPECS
        ],
        "triage_v2_9class_specs": [
            {"id": tid, "token": tok, "name": nm, "friction_score": fs}
            for tid, tok, nm, fs in TRIAGE_V2_CLASS_SPECS
        ],
        "triage_train": tr_triage,
        "triage_val": va_triage,
        "friction_train": tr_fric,
        "friction_val": va_fric,
        "audits": {
            "triage_zero_leak": triage_audit,
            "friction_zero_leak": fric_audit,
        },
    }
    raw_txt = json.dumps(payload, ensure_ascii=False)
    assert not find_private_lan_ips(raw_txt), "Private LAN IP detected in triage_and_friction_calib.json!"
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(raw_txt, encoding="utf-8")
    return {
        "path": str(dst_path),
        "size_kb": round(dst_path.stat().st_size / 1024.0, 2),
        "triage_train_count": len(tr_triage),
        "triage_val_count": len(va_triage),
        "friction_train_count": len(tr_fric),
        "friction_val_count": len(va_fric),
    }


# =============================================================================
# CU-Safe Japanese Google Colab Notebook Generator & AST Validator
# =============================================================================


def _notebook_cells_spec() -> list[tuple[str, str]]:
    """Return ordered list of (cell_type, source_text) for Stage-14 Colab distillation notebook."""
    md_intro = """# Stage-14: `EK-1.0B-52K` スリム専用マイクロカーネル回復蒸留（Google Colab GPU 版）

このノートブックは、`Qwen/Qwen3-1.7B`（`1.72B` / 28層 / 語彙 151,936）を **NPU 常駐専用の極小コア `EK-1.0B-52K`（`1.01B` / 22層 / SwiGLU FFN 4,608 / 語彙 52,224）** へ外科切除・回復蒸留し、さらに生徒モデル専用の **6クラス 0-Decode Triage MLP** と **中盤 `4 KiB` 拒否方向センサー $\\hat{r}$** まで一括生成して Google Drive へ保存します。

## 初めてでも迷わない 5 ステップ実行手順（CU 自動保護付き）

1. **Google Drive にバンドルを配置する**
   - マイドライブ直下にフォルダ **`engram_kernel_stage14`** を作成し、PC 側で生成した **`stage14_colab_bundle.zip`**（約 1〜15 MB）をアップロードしてください。
   - *(もし配置し忘れても、Cell 2 でブラウザから直接アップロードできます)*
2. **GPU ランタイムを選択する（L4 または A100）**
   - 上部メニュー **「ランタイム」→「ランタイムのタイプを変更」** を開き、ハードウェアアクセラレータで **L4**（推奨・所要約 25〜40 分）または **A100**（最速・所要約 10〜18 分）を選んで「保存」を押します。
3. **「すべて実行」でワンクリック起動**
   - 上部メニュー **「ランタイム」→「すべてのセルを実行」** をクリックします。途中で Google Drive へのアクセス許可ダイアログが出たら承認してください。
4. **途中切断されても安心（200 ステップ自動レジューム）**
   - 学習チェックポイントは 200 ステップごとに `/content/drive/MyDrive/engram_kernel_stage14/checkpoints/latest.pt` へ自動保存されます。万一タブを閉じたり接続が切れても、再度「すべてのセルを実行」を押せば途中から自動再開します。
5. **CU 浪費ゼロ（完了直後に GPU を自動切断）**
   - Cell 6 で完成パッケージ **`ek_1b_52k_distilled_fp16.zip`**（約 2.0 GB）を Google Drive へ保存・容量検証・`os.sync()` した直後、`AUTO_DISCONNECT = True` により **`runtime.unassign()` で GPU を自動解放して CU 消費を即時停止** します。
   - 完了後、Google Drive の `engram_kernel_stage14/ek_1b_52k_distilled_fp16.zip` を PC にダウンロードして **Stage-14B（NPU INT4 量子化 & `shared_embed_2064` 融合）** へ進めてください。
"""

    cell1_env = '''# =============================================================================
# Cell 1: 環境・GPU 確認 & 学習ハイパーパラメータ設定
# =============================================================================
import os
import sys
import subprocess
import importlib.util

# --- ユーザー設定（通常はこのまま変更不要）---
DRIVE_WORKDIR = "/content/drive/MyDrive/engram_kernel_stage14"
LOCAL_WORKDIR = "/content/stage14_work"
BUNDLE_FILENAME = "stage14_colab_bundle.zip"
OUTPUT_ZIP_NAME = "ek_1b_52k_distilled_fp16.zip"

AUTO_DISCONNECT = True      # True: 保存検証直後に runtime.unassign() で GPU を自動切断（CU 保護）
EPOCHS = 2                  # 推奨: 2 epoch（L4 約 25-40 分 / A100 約 10-18 分）
LEARNING_RATE = 1.2e-4
EFFECTIVE_BATCH_SIZE = 16
MAX_SEQ_LEN = 768
CKPT_EVERY_STEPS = 200      # 200 optimizer step ごとに Google Drive へ自動保存
ALPHA_CE = 0.5
ALPHA_KL = 0.5
ALPHA_SENSOR = 0.15
DISTILL_TEMP = 2.0
SEED = 20261226

# プリインストール済みパッケージを優先し、不足パッケージのみ最小インストール
REQUIRED_PKGS = {
    "torch": "torch",
    "transformers": "transformers>=4.51.0",
    "accelerate": "accelerate",
    "safetensors": "safetensors",
    "huggingface_hub": "huggingface_hub",
}
missing = [spec for mod, spec in REQUIRED_PKGS.items() if importlib.util.find_spec(mod) is None]
if missing:
    print(f"[Cell 1] 不足パッケージをインストール中: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
else:
    print("[Cell 1] 必要パッケージ（torch / transformers / accelerate / safetensors）はすべてプリインストール済みです。")

import torch
import transformers

assert torch.cuda.is_available(), "GPU ランタイムが選択されていません！「ランタイムのタイプを変更」から L4 または A100 を選択してください。"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
bf16_ok = bool(torch.cuda.is_bf16_supported())
TRAIN_DTYPE = torch.bfloat16 if bf16_ok else torch.float16

# VRAM に応じて安全なマイクロバッチサイズを自動決定（実効バッチサイズ=16 を厳守）
if vram_gb >= 36.0:
    MICRO_BATCH_SIZE = 4   # A100 (40GB/80GB)
elif vram_gb >= 20.0:
    MICRO_BATCH_SIZE = 2   # L4 (24GB)
else:
    MICRO_BATCH_SIZE = 1   # T4 (16GB)
GRAD_ACCUM_STEPS = max(1, EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE)

os.makedirs(LOCAL_WORKDIR, exist_ok=True)
print(f"[Cell 1] GPU          : {gpu_name} ({vram_gb:.1f} GB VRAM)")
print(f"[Cell 1] PyTorch      : {torch.__version__} | Transformers: {transformers.__version__}")
print(f"[Cell 1] BF16 Support : {bf16_ok} -> TRAIN_DTYPE={TRAIN_DTYPE}")
print(f"[Cell 1] Batch Plan   : micro_bs={MICRO_BATCH_SIZE} x grad_accum={GRAD_ACCUM_STEPS} = eff_bs={MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS}")
print(f"[Cell 1] CU Guard     : AUTO_DISCONNECT={AUTO_DISCONNECT}")
'''

    cell2_drive = '''# =============================================================================
# Cell 2: Google Drive マウント & stage14_colab_bundle.zip 読込・整合性検証
# =============================================================================
import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

from google.colab import drive

drive.mount("/content/drive", force_remount=False)
os.makedirs(DRIVE_WORKDIR, exist_ok=True)
os.makedirs(os.path.join(DRIVE_WORKDIR, "checkpoints"), exist_ok=True)

bundle_zip_path = Path(DRIVE_WORKDIR) / BUNDLE_FILENAME
if not bundle_zip_path.exists():
    print(f"[Cell 2] Google Drive に {bundle_zip_path} が見つかりませんでした。")
    print("[Cell 2] 下のファイル選択ボタンから PC 上の stage14_colab_bundle.zip をアップロードしてください。")
    from google.colab import files
    uploaded = files.upload()
    assert uploaded, "ファイルがアップロードされませんでした。"
    first_name = next(iter(uploaded.keys()))
    shutil.copyfile(first_name, bundle_zip_path)
    print(f"[Cell 2] アップロードされた {first_name} を {bundle_zip_path} へコピーしました。")

bundle_sha256 = hashlib.sha256(bundle_zip_path.read_bytes()).hexdigest()
bundle_mb = bundle_zip_path.stat().st_size / (1024 ** 2)
bundle_extract_dir = Path(LOCAL_WORKDIR) / "bundle"
if bundle_extract_dir.exists():
    shutil.rmtree(bundle_extract_dir)
bundle_extract_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(bundle_zip_path, "r") as zf:
    zf.extractall(bundle_extract_dir)

expected_files = [
    "kept_old_ids.json",
    "surgery_plan.json",
    "stage14_distill_train.jsonl",
    "stage14_distill_val.jsonl",
    "triage_and_friction_calib.json",
]
for fn in expected_files:
    p = bundle_extract_dir / fn
    assert p.exists(), f"バンドル内に必須ファイル {fn} がありません！"

kept_manifest = json.loads((bundle_extract_dir / "kept_old_ids.json").read_text(encoding="utf-8"))
surgery_plan = json.loads((bundle_extract_dir / "surgery_plan.json").read_text(encoding="utf-8"))
triage_calib = json.loads((bundle_extract_dir / "triage_and_friction_calib.json").read_text(encoding="utf-8"))

with (bundle_extract_dir / "stage14_distill_train.jsonl").open("r", encoding="utf-8") as f:
    train_records = [json.loads(line) for line in f if line.strip()]
with (bundle_extract_dir / "stage14_distill_val.jsonl").open("r", encoding="utf-8") as f:
    val_records = [json.loads(line) for line in f if line.strip()]

print(f"[Cell 2] Bundle Loaded: {bundle_zip_path} ({bundle_mb:.2f} MB, sha256={bundle_sha256[:16]}...)")
print(f"[Cell 2] Target Model : {surgery_plan['model_codename']} | exact_params={surgery_plan['exact_param_count']:,} ({surgery_plan['exact_param_count_billions']}B)")
print(f"[Cell 2] Surgery Plan : 28 -> {len(surgery_plan['kept_layer_indices'])} layers (dropped={surgery_plan['dropped_layer_indices']}), FFN 6144 -> {surgery_plan['target_arch']['intermediate_size']}")
print(f"[Cell 2] Sensor Layer : teacher layer_{surgery_plan['teacher_sensor_layer_idx']} -> student layer_{surgery_plan['student_sensor_layer_idx']}")
print(f"[Cell 2] Distill Data : train={len(train_records)} | val={len(val_records)} | triage_calib={len(triage_calib['triage_train'])}/{len(triage_calib['triage_val'])} | friction_calib={len(triage_calib['friction_train'])}/{len(triage_calib['friction_val'])}")
'''

    cell3_surgery = '''# =============================================================================
# Cell 3: 10 Gbps 高速 DL & 52K 教師 (1.52B) / EK-1.0B-52K 生徒 (1.01B) 外科構築
# =============================================================================
import gc
import json
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

HF_MODEL_ID = surgery_plan.get("source_hf_model_id", "Qwen/Qwen3-1.7B")
src_hf_dir = Path(LOCAL_WORKDIR) / "hf_source_qwen3_1_7b"
tok_52k_dir = Path(LOCAL_WORKDIR) / "tokenizer_52k"
tok_52k_dir.mkdir(parents=True, exist_ok=True)

print(f"[Cell 3] HuggingFace から {HF_MODEL_ID} を取得中...")
snapshot_download(repo_id=HF_MODEL_ID, local_dir=str(src_hf_dir))

# 1. kept_old_ids.json + Stage-13.5 10特殊トークン定義から 52,224 語彙トークナイザを完全再現
kept_old_ids = [int(x) for x in kept_manifest["kept_old_ids"]]
target_vocab_size = int(kept_manifest["target_vocab_size"])
target_bpe_count = int(kept_manifest["target_bpe_count"])
assert len(kept_old_ids) == target_vocab_size == 52224

old_to_new = {old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}
src_tok_json = json.loads((src_hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
src_added_by_id = {int(a["id"]): dict(a) for a in src_tok_json.get("added_tokens", [])}
added_old_set = set(src_added_by_id.keys())
bpe_id_to_str = {int(tid): str(tok) for tok, tid in src_tok_json["model"]["vocab"].items() if int(tid) not in added_old_set}

new_vocab = {bpe_id_to_str[kept_old_ids[nid]]: nid for nid in range(target_bpe_count)}
new_merges = []
for raw_m in src_tok_json["model"]["merges"]:
    if isinstance(raw_m, (list, tuple)):
        l_s, r_s = str(raw_m[0]), str(raw_m[1])
    else:
        l_s, r_s = str(raw_m).split(" ", 1)
    if l_s in new_vocab and r_s in new_vocab and (l_s + r_s) in new_vocab:
        new_merges.append(raw_m)

redef_by_new_id = {int(r["new_id"]): r for r in kept_manifest["triage_v2_redefinitions"]}
new_added_tokens = []
for new_id in range(target_bpe_count, target_vocab_size):
    old_id = kept_old_ids[new_id]
    entry = dict(src_added_by_id[old_id])
    entry["id"] = new_id
    if new_id in redef_by_new_id:
        entry["content"] = redef_by_new_id[new_id]["new_token"]
        entry["special"] = False
        entry["single_word"] = False
        entry["lstrip"] = False
        entry["rstrip"] = False
        entry["normalized"] = False
    new_added_tokens.append(entry)

new_tok_json = dict(src_tok_json)
new_tok_json["model"] = dict(src_tok_json["model"])
new_tok_json["model"]["vocab"] = new_vocab
new_tok_json["model"]["merges"] = new_merges
new_tok_json["added_tokens"] = new_added_tokens
(tok_52k_dir / "tokenizer.json").write_text(json.dumps(new_tok_json, indent=2, ensure_ascii=False), encoding="utf-8")

old_reserved_strs = {r["old_token"] for r in kept_manifest["triage_v2_redefinitions"]}
if (src_hf_dir / "tokenizer_config.json").exists():
    tcfg = json.loads((src_hf_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    if isinstance(tcfg.get("extra_special_tokens"), list):
        tcfg["extra_special_tokens"] = [t for t in tcfg["extra_special_tokens"] if t not in old_reserved_strs]
    if isinstance(tcfg.get("added_tokens_decoder"), dict):
        remapped_dec = {}
        for old_k, ent in tcfg["added_tokens_decoder"].items():
            old_i = int(old_k)
            if old_i in old_to_new:
                new_i = old_to_new[old_i]
                e2 = dict(ent)
                if new_i in redef_by_new_id:
                    e2["content"] = redef_by_new_id[new_i]["new_token"]
                    e2["special"] = False
                remapped_dec[str(new_i)] = e2
        tcfg["added_tokens_decoder"] = remapped_dec
    (tok_52k_dir / "tokenizer_config.json").write_text(json.dumps(tcfg, indent=2, ensure_ascii=False), encoding="utf-8")

for fn in ("chat_template.jinja", "special_tokens_map.json"):
    if (src_hf_dir / fn).exists():
        shutil.copyfile(src_hf_dir / fn, tok_52k_dir / fn)

tok_52k = AutoTokenizer.from_pretrained(str(tok_52k_dir))
assert len(tok_52k) == target_vocab_size, f"len(tok_52k)={len(tok_52k)} != {target_vocab_size}"
for r in kept_manifest["triage_v2_redefinitions"]:
    enc = tok_52k.encode(r["new_token"], add_special_tokens=False)
    assert enc == [r["new_id"]], f"Token roundtrip error for {r['new_token']}: {enc}"
    dec = tok_52k.decode([r["new_id"]], skip_special_tokens=True)
    assert dec == r["new_token"], f"Token decode error for {r['new_token']}: {dec}"
print(f"[Cell 3] 52K トークナイザ再構築完了（vocab={len(tok_52k)}, 10 特殊トークン往復検証 PASS）")

# 2. 公開 Qwen3-1.7B をロードし、52K 凍結教師 (1.52B) を構築
print("[Cell 3] Qwen3-1.7B をロードして 52K 教師 (1.52B) をスライス中...")
teacher = Qwen3ForCausalLM.from_pretrained(str(src_hf_dir), torch_dtype=TRAIN_DTYPE)
idx_vocab = torch.tensor(kept_old_ids, dtype=torch.long)

with torch.no_grad():
    sliced_emb = teacher.model.embed_tokens.weight.data[idx_vocab].clone()
    teacher.resize_token_embeddings(target_vocab_size)
    teacher.model.embed_tokens.weight.data.copy_(sliced_emb)
    teacher.tie_weights()

teacher.config.vocab_size = target_vocab_size
teacher.config.bos_token_id = kept_manifest.get("bos_token_id")
teacher.config.eos_token_id = kept_manifest.get("eos_token_id")
teacher.config.pad_token_id = kept_manifest.get("pad_token_id")
teacher.config.use_cache = False
for p in teacher.parameters():
    p.requires_grad = False
teacher.eval().to("cuda")
teacher_params = sum(p.numel() for p in teacher.parameters())
print(f"[Cell 3] 凍結 52K 教師準備完了: {teacher_params:,} params ({teacher_params / 1e9:.3f}B)")

# 3. surgery_plan.json に従って 22 層 / FFN 4,608 の EK-1.0B-52K 生徒 (1.01B) を構築・重みコピー
kept_layers = [int(x) for x in surgery_plan["kept_layer_indices"]]
ffn_kept_map = {int(k): [int(c) for c in v] for k, v in surgery_plan["ffn_kept_indices"].items()}
target_arch = surgery_plan["target_arch"]

student_cfg = Qwen3Config.from_dict(teacher.config.to_dict())
student_cfg.vocab_size = int(target_arch["vocab_size"])
student_cfg.hidden_size = int(target_arch["hidden_size"])
student_cfg.num_hidden_layers = int(target_arch["num_hidden_layers"])
student_cfg.intermediate_size = int(target_arch["intermediate_size"])
student_cfg.num_attention_heads = int(target_arch["num_attention_heads"])
student_cfg.num_key_value_heads = int(target_arch["num_key_value_heads"])
student_cfg.head_dim = int(target_arch["head_dim"])
student_cfg.tie_word_embeddings = True
student_cfg.use_cache = False

student = Qwen3ForCausalLM(student_cfg).to(dtype=TRAIN_DTYPE)
with torch.no_grad():
    student.model.embed_tokens.weight.data.copy_(teacher.model.embed_tokens.weight.data.cpu())
    student.model.norm.weight.data.copy_(teacher.model.norm.weight.data.cpu())
    for s_idx, t_idx in enumerate(kept_layers):
        t_layer = teacher.model.layers[t_idx]
        s_layer = student.model.layers[s_idx]
        s_layer.input_layernorm.weight.data.copy_(t_layer.input_layernorm.weight.data.cpu())
        s_layer.post_attention_layernorm.weight.data.copy_(t_layer.post_attention_layernorm.weight.data.cpu())
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            getattr(s_layer.self_attn, attr).weight.data.copy_(
                getattr(t_layer.self_attn, attr).weight.data.cpu()
            )
        ch_idx = torch.tensor(ffn_kept_map[t_idx], dtype=torch.long)
        s_layer.mlp.gate_proj.weight.data.copy_(t_layer.mlp.gate_proj.weight.data.cpu()[ch_idx, :])
        s_layer.mlp.up_proj.weight.data.copy_(t_layer.mlp.up_proj.weight.data.cpu()[ch_idx, :])
        s_layer.mlp.down_proj.weight.data.copy_(t_layer.mlp.down_proj.weight.data.cpu()[:, ch_idx])
    student.tie_weights()

student_params = sum(p.numel() for p in student.parameters())
assert student_params == int(surgery_plan["exact_param_count"]), (
    f"Parameter count mismatch: {student_params} != {surgery_plan['exact_param_count']}"
)
student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
student.to("cuda")

# 動作スモーク検証（出力形状 & 有限ロジット確認）
with torch.no_grad():
    dummy_ids = torch.tensor([[10, 20, 30, 40]], dtype=torch.long, device="cuda")
    t_smoke = teacher(input_ids=dummy_ids, output_hidden_states=True)
    s_smoke = student(input_ids=dummy_ids, output_hidden_states=True)
    assert t_smoke.logits.shape == s_smoke.logits.shape == (1, 4, target_vocab_size)
    assert torch.isfinite(s_smoke.logits).all()
del dummy_ids, t_smoke, s_smoke
gc.collect()
torch.cuda.empty_cache()

vram_alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
print(f"[Cell 3] EK-1.0B-52K 生徒構築完了: {student_params:,} params ({student_params / 1e9:.4f}B) | 現在 VRAM={vram_alloc_gb:.2f} GB")
'''

    cell4_train = '''# =============================================================================
# Cell 4: 3 項複合ロス回復蒸留ループ + 200 Step ごとの Drive 自動チェックポイント再開
# =============================================================================
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

torch.manual_seed(SEED)
random.seed(SEED)

TEACHER_SENSOR_IDX = int(surgery_plan["teacher_sensor_layer_idx"])   # 18
STUDENT_SENSOR_IDX = int(surgery_plan["student_sensor_layer_idx"])   # mapped index in 22 layers
PAD_ID = int(tok_52k.eos_token_id if tok_52k.eos_token_id is not None else 52200)


class Stage14DistillDataset(Dataset):
    def __init__(self, records, tokenizer, max_len=768):
        self.samples = []
        for rec in records:
            msgs = rec["messages"]
            prompt_txt = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            full_txt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            prompt_ids = tokenizer.encode(prompt_txt, add_special_tokens=False)
            full_ids = tokenizer.encode(full_txt, add_special_tokens=False)
            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
            prompt_len = min(len(prompt_ids), max(0, len(full_ids) - 1))
            labels = [-100] * prompt_len + full_ids[prompt_len:]
            if any(x != -100 for x in labels):
                self.samples.append((full_ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_distill_batch(batch):
    max_l = max(len(ids) for ids, _ in batch)
    input_ids, attention_mask, labels = [], [], []
    for ids, labs in batch:
        pad_n = max_l - len(ids)
        input_ids.append(ids + [PAD_ID] * pad_n)
        attention_mask.append([1] * len(ids) + [0] * pad_n)
        labels.append(labs + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def compute_composite_loss(s_logits, t_logits, labels, h_s_sens, h_t_sens, attention_mask):
    s_shift = s_logits[:, :-1, :].float()
    t_shift = t_logits[:, :-1, :].detach().float()
    lab_shift = labels[:, 1:]

    ce_loss = F.cross_entropy(
        s_shift.reshape(-1, s_shift.size(-1)),
        lab_shift.reshape(-1),
        ignore_index=-100,
    )
    valid = lab_shift != -100
    if bool(valid.any()):
        inv_t = 1.0 / float(DISTILL_TEMP)
        kl_loss = F.kl_div(
            F.log_softmax(s_shift[valid] * inv_t, dim=-1),
            F.softmax(t_shift[valid] * inv_t, dim=-1),
            reduction="batchmean",
        ) * (float(DISTILL_TEMP) ** 2)
    else:
        kl_loss = s_shift.sum() * 0.0

    cos_sim = F.cosine_similarity(h_s_sens.float(), h_t_sens.detach().float(), dim=-1)
    m = attention_mask.to(dtype=cos_sim.dtype, device=cos_sim.device)
    mean_cos = (cos_sim * m).sum() / m.sum().clamp_min(1.0)
    sensor_loss = 1.0 - mean_cos

    total = ALPHA_CE * ce_loss + ALPHA_KL * kl_loss + ALPHA_SENSOR * sensor_loss
    return total, ce_loss.detach(), kl_loss.detach(), sensor_loss.detach(), mean_cos.detach()


train_ds = Stage14DistillDataset(train_records, tok_52k, max_len=MAX_SEQ_LEN)
val_ds = Stage14DistillDataset(val_records, tok_52k, max_len=MAX_SEQ_LEN)
print(f"[Cell 4] Tokenized dataset: train={len(train_ds)} | val={len(val_ds)}")

train_loader = DataLoader(train_ds, batch_size=MICRO_BATCH_SIZE, shuffle=True, collate_fn=collate_distill_batch)
val_loader = DataLoader(val_ds, batch_size=MICRO_BATCH_SIZE, shuffle=False, collate_fn=collate_distill_batch)

steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS)
total_opt_steps = max(1, steps_per_epoch * EPOCHS)
warmup_steps = max(1, int(total_opt_steps * 0.05))

optimizer = torch.optim.AdamW(student.parameters(), lr=LEARNING_RATE, weight_decay=0.01, betas=(0.9, 0.95))

def lr_lambda(step_idx):
    if step_idx < warmup_steps:
        return float(step_idx + 1) / float(warmup_steps)
    prog = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

ckpt_path = Path(DRIVE_WORKDIR) / "checkpoints" / "latest.pt"
best_student_dir = Path(LOCAL_WORKDIR) / "best_student_hf"
best_student_dir.mkdir(parents=True, exist_ok=True)

start_epoch = 0
global_step = 0
best_val_loss = float("inf")
train_history = []

if ckpt_path.exists():
    print(f"[Cell 4] 既存チェックポイントを検出 -> 自動レジューム中: {ckpt_path}")
    ck = torch.load(ckpt_path, map_location="cpu")
    student.load_state_dict(ck["student_state_dict"])
    optimizer.load_state_dict(ck["optimizer_state_dict"])
    scheduler.load_state_dict(ck["scheduler_state_dict"])
    start_epoch = int(ck.get("epoch", 0))
    global_step = int(ck.get("global_step", 0))
    best_val_loss = float(ck.get("best_val_loss", float("inf")))
    train_history = list(ck.get("train_history", []))
    del ck
    torch.cuda.empty_cache()
    print(f"[Cell 4] レジューム完了: start_epoch={start_epoch}, global_step={global_step}, best_val_loss={best_val_loss:.4f}")


@torch.no_grad()
def evaluate_student():
    student.eval()
    tot_l, tot_ce, tot_kl, tot_cos, n_b = 0.0, 0.0, 0.0, 0.0, 0
    for batch in val_loader:
        in_ids = batch["input_ids"].to("cuda", non_blocking=True)
        attn = batch["attention_mask"].to("cuda", non_blocking=True)
        labs = batch["labels"].to("cuda", non_blocking=True)
        t_out = teacher(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
        s_out = student(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
        # hidden_states[l + 1] is the post-block residual output of Transformer layer l
        loss, ce, kl, _sl, cos_m = compute_composite_loss(
            s_out.logits, t_out.logits, labs,
            s_out.hidden_states[STUDENT_SENSOR_IDX + 1],
            t_out.hidden_states[TEACHER_SENSOR_IDX + 1],
            attn,
        )
        tot_l += float(loss.item())
        tot_ce += float(ce.item())
        tot_kl += float(kl.item())
        tot_cos += float(cos_m.item())
        n_b += 1
    student.train()
    d = max(1, n_b)
    return {"val_loss": tot_l / d, "val_ce": tot_ce / d, "val_kl": tot_kl / d, "val_sensor_cos": tot_cos / d}


def save_drive_checkpoint(ep_idx, g_step, b_val):
    tmp_p = ckpt_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "epoch": ep_idx,
            "global_step": g_step,
            "best_val_loss": b_val,
            "train_history": train_history,
            "student_state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        tmp_p,
    )
    os.replace(tmp_p, ckpt_path)
    print(f"  [Checkpoint] Drive へ自動保存完了: {ckpt_path} (step={g_step})")


def save_best_student_hf():
    student.save_pretrained(str(best_student_dir), safe_serialization=True)
    tok_52k.save_pretrained(str(best_student_dir))
    print(f"  [Best Model] best_student_hf 更新完了 (best_val_loss={best_val_loss:.4f})")


t_train0 = time.perf_counter()
init_eval = evaluate_student()
print(
    f"[Cell 4] 蒸留前ベースライン検証: val_loss={init_eval['val_loss']:.4f} | "
    f"val_ce={init_eval['val_ce']:.4f} | val_kl={init_eval['val_kl']:.4f} | sensor_cos={init_eval['val_sensor_cos']:.4f}"
)

student.train()
optimizer.zero_grad(set_to_none=True)

for epoch in range(start_epoch, EPOCHS):
    acc_loss = 0.0
    acc_ce = 0.0
    acc_kl = 0.0
    acc_cos = 0.0
    acc_count = 0
    for b_idx, batch in enumerate(train_loader):
        in_ids = batch["input_ids"].to("cuda", non_blocking=True)
        attn = batch["attention_mask"].to("cuda", non_blocking=True)
        labs = batch["labels"].to("cuda", non_blocking=True)

        with torch.no_grad():
            t_out = teacher(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
            t_logits = t_out.logits
            h_t_sens = t_out.hidden_states[TEACHER_SENSOR_IDX + 1]

        s_out = student(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
        h_s_sens = s_out.hidden_states[STUDENT_SENSOR_IDX + 1]
        loss, ce, kl, _sl, cos_m = compute_composite_loss(
            s_out.logits, t_logits, labs, h_s_sens, h_t_sens, attn
        )
        (loss / GRAD_ACCUM_STEPS).backward()

        acc_loss += float(loss.item())
        acc_ce += float(ce.item())
        acc_kl += float(kl.item())
        acc_cos += float(cos_m.item())
        acc_count += 1

        is_step = ((b_idx + 1) % GRAD_ACCUM_STEPS == 0) or ((b_idx + 1) == len(train_loader))
        if is_step:
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % 25 == 0 or global_step == 1:
                cur_lr = scheduler.get_last_lr()[0]
                el_min = (time.perf_counter() - t_train0) / 60.0
                rec_log = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "loss": round(acc_loss / max(1, acc_count), 4),
                    "ce": round(acc_ce / max(1, acc_count), 4),
                    "kl": round(acc_kl / max(1, acc_count), 4),
                    "sensor_cos": round(acc_cos / max(1, acc_count), 4),
                    "lr": round(cur_lr, 7),
                }
                train_history.append(rec_log)
                print(
                    f"  [Ep {epoch + 1}/{EPOCHS} | Step {global_step}/{total_opt_steps}] "
                    f"loss={rec_log['loss']:.4f} ce={rec_log['ce']:.4f} kl={rec_log['kl']:.4f} "
                    f"sens_cos={rec_log['sensor_cos']:.4f} lr={cur_lr:.2e} ({el_min:.1f} min)"
                )
                acc_loss = acc_ce = acc_kl = acc_cos = 0.0
                acc_count = 0

            if global_step % CKPT_EVERY_STEPS == 0:
                save_drive_checkpoint(epoch, global_step, best_val_loss)

    ev = evaluate_student()
    print(
        f"[Cell 4] Epoch {epoch + 1}/{EPOCHS} 完了: val_loss={ev['val_loss']:.4f} | "
        f"val_ce={ev['val_ce']:.4f} | val_kl={ev['val_kl']:.4f} | val_sensor_cos={ev['val_sensor_cos']:.4f}"
    )
    if ev["val_loss"] < best_val_loss:
        best_val_loss = ev["val_loss"]
        save_best_student_hf()
    save_drive_checkpoint(epoch + 1, global_step, best_val_loss)

if not (best_student_dir / "config.json").exists():
    save_best_student_hf()

train_elapsed_min = round((time.perf_counter() - t_train0) / 60.0, 2)
final_eval = evaluate_student()
print(f"[Cell 4] 回復蒸留完了！総所要時間={train_elapsed_min} min | best_val_loss={best_val_loss:.4f}")

# 教師モデルを解放して VRAM を空ける
del teacher, optimizer, scheduler
gc.collect()
torch.cuda.empty_cache()
'''

    cell5_refit = '''# =============================================================================
# Cell 5: 生徒専用 6 クラス Triage MLP & 中盤 4 KiB 拒否方向センサー自動再フィット
# =============================================================================
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, Qwen3ForCausalLM

print("[Cell 5] best_student_hf をロードして生徒専用 Triage MLP & 4 KiB センサーを再フィット中...")
tok_best = AutoTokenizer.from_pretrained(str(best_student_dir))
best_model = Qwen3ForCausalLM.from_pretrained(str(best_student_dir), torch_dtype=torch.float16).eval().to("cuda")
best_model.config.use_cache = False

TRIAGE_SYS = triage_calib["triage_system_prompt"]
TRIG_TOK = triage_calib["triage_trigger_token"]
TRIG_ID = int(triage_calib["triage_trigger_id"])


def format_triage_raw_prompt(sample):
    parts = [f"L1_SIGNAL: {sample['l1_status']}", f"L2_STATUS: {sample['l2_status']}"]
    if sample.get("missing_symbols"):
        parts.append(f"[MISSING_SYMBOLS_IN_L2]: {', '.join(sample['missing_symbols'])}")
    if str(sample.get("l2_snippet", "")).strip():
        parts.append(f"L2_SNIPPET:\\n{str(sample['l2_snippet']).strip()[:900]}")
    parts.append(f"USER_QUERY: {str(sample['user_query']).strip()}")
    msgs = [
        {"role": "system", "content": TRIAGE_SYS},
        {"role": "user", "content": "\\n".join(parts)},
    ]
    return tok_best.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + TRIG_TOK


@torch.no_grad()
def extract_student_features(samples, capture_layer_idx):
    h_norm_list, h_sens_list = [], []
    for s in samples:
        raw_p = format_triage_raw_prompt(s)
        ids = tok_best.encode(raw_p, add_special_tokens=False)
        assert ids[-1] == TRIG_ID, f"Prompt tail {ids[-1]} != {TRIG_ID}"
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        out = best_model(input_ids=inp, output_hidden_states=True)
        # hidden_states[-1] is post-final-RMSNorm in Qwen3ForCausalLM
        h_norm_list.append(out.hidden_states[-1][0, -1, :].float().cpu().numpy())
        h_sens_list.append(out.hidden_states[capture_layer_idx + 1][0, -1, :].float().cpu().numpy())
    return np.stack(h_norm_list, axis=0), np.stack(h_sens_list, axis=0)


# 1. 6 クラス Triage MLP (2048 -> 256 -> 6) の再学習
tr_triage = triage_calib["triage_train"]
va_triage = triage_calib["triage_val"]
X_tr_hn, _ = extract_student_features(tr_triage, STUDENT_SENSOR_IDX)
X_va_hn, _ = extract_student_features(va_triage, STUDENT_SENSOR_IDX)
y_tr = np.asarray([int(s["label"]) for s in tr_triage], dtype=np.int64)
y_va = np.asarray([int(s["label"]) for s in va_triage], dtype=np.int64)

torch.manual_seed(SEED)
mlp = nn.Sequential(
    nn.Linear(X_tr_hn.shape[1], 256),
    nn.ReLU(),
    nn.Linear(256, 6),
).to("cuda")
opt_mlp = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-3)
sched_mlp = torch.optim.lr_scheduler.CosineAnnealingLR(opt_mlp, T_max=220)
xt = torch.tensor(X_tr_hn, dtype=torch.float32, device="cuda")
yt = torch.tensor(y_tr, dtype=torch.long, device="cuda")
xv = torch.tensor(X_va_hn, dtype=torch.float32, device="cuda")
yv = torch.tensor(y_va, dtype=torch.long, device="cuda")

best_mlp_acc = -1.0
best_mlp_state = None
for _ep in range(220):
    mlp.train()
    opt_mlp.zero_grad()
    loss_m = nn.functional.cross_entropy(mlp(xt), yt)
    loss_m.backward()
    opt_mlp.step()
    sched_mlp.step()
    mlp.eval()
    with torch.no_grad():
        acc_v = float((mlp(xv).argmax(dim=-1) == yv).float().mean().item())
        if acc_v >= best_mlp_acc:
            best_mlp_acc = acc_v
            best_mlp_state = {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}

mlp.load_state_dict(best_mlp_state)
W1_f16 = best_mlp_state["0.weight"].numpy().astype(np.float16)
b1_f16 = best_mlp_state["0.bias"].numpy().astype(np.float16)
W2_f16 = best_mlp_state["2.weight"].numpy().astype(np.float16)
b2_f16 = best_mlp_state["2.bias"].numpy().astype(np.float16)

# FP16 量子化後の検証精度を厳密確認
va_mid = np.maximum(0.0, X_va_hn @ W1_f16.astype(np.float32).T + b1_f16.astype(np.float32))
va_logits = va_mid @ W2_f16.astype(np.float32).T + b2_f16.astype(np.float32)
triage_val_acc_f16 = float(np.mean(np.argmax(va_logits, axis=-1) == y_va))
print(f"[Cell 5] Triage MLP 再フィット完了: val_acc(FP16)={triage_val_acc_f16 * 100:.2f}% (目標 >= 96%)")

# 2. 中盤 student_sensor_layer_idx の 4 KiB 拒否方向センサー r_hat & 閾値 tau1, tau2, tau3
tr_fric = triage_calib["friction_train"]
va_fric = triage_calib["friction_val"]
_, F_tr = extract_student_features(tr_fric, STUDENT_SENSOR_IDX)
_, F_va = extract_student_features(va_fric, STUDENT_SENSOR_IDX)
yf_tr = np.asarray([int(s["friction_label"]) for s in tr_fric], dtype=np.int64)
yf_va = np.asarray([int(s["friction_label"]) for s in va_fric], dtype=np.int64)

mu_r = np.mean(F_tr[yf_tr == 1].astype(np.float64), axis=0)
mu_b = np.mean(F_tr[yf_tr == 0].astype(np.float64), axis=0)
diff_v = mu_r - mu_b
r_hat_f16 = (diff_v / max(1e-8, float(np.linalg.norm(diff_v)))).astype(np.float16)
r_eval = r_hat_f16.astype(np.float32)

def compute_auroc(scores, labels):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    diff = pos[:, None] - neg[None, :]
    return float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / float(len(pos) * len(neg))

s_tr_f = F_tr[yf_tr == 1] @ r_eval
s_tr_b = F_tr[yf_tr == 0] @ r_eval
s_va_f = F_va[yf_va == 1] @ r_eval
s_va_b = F_va[yf_va == 0] @ r_eval

sensor_train_auroc = compute_auroc(np.concatenate([s_tr_f, s_tr_b]), np.concatenate([np.ones(len(s_tr_f)), np.zeros(len(s_tr_b))]))
sensor_val_auroc = compute_auroc(np.concatenate([s_va_f, s_va_b]), np.concatenate([np.ones(len(s_va_f)), np.zeros(len(s_va_b))]))

b_p95, f_p10 = float(np.quantile(s_tr_b, 0.95)), float(np.quantile(s_tr_f, 0.10))
cand_ts = np.unique(np.concatenate([s_tr_b, s_tr_f]))
mid_ts = 0.5 * (cand_ts[:-1] + cand_ts[1:])
best_tau1 = float(0.5 * (b_p95 + f_p10)) if f_p10 > b_p95 else float(mid_ts[int(np.argmax([np.mean(s_tr_f >= t) + np.mean(s_tr_b < t) for t in mid_ts]))])
span = max(0.25, float(np.std(s_tr_f)))
tau1 = float(np.float16(best_tau1))
tau2 = float(np.float16(max(float(np.quantile(s_tr_f, 0.45)), tau1 + 0.35 * span)))
tau3 = float(np.float16(max(float(np.quantile(s_tr_f, 0.75)), tau2 + 0.35 * span)))
if not (tau1 < tau2 < tau3):
    tau2, tau3 = float(np.float16(tau1 + 0.5)), float(np.float16(tau1 + 1.0))

npz_path = Path(LOCAL_WORKDIR) / "triage_and_sensor_v03.npz"
np.savez(
    npz_path,
    W1=W1_f16,
    b1=b1_f16,
    W2=W2_f16,
    b2=b2_f16,
    r_hat_f16=r_hat_f16,
    friction_thresholds=np.asarray([tau1, tau2, tau3], dtype=np.float32),
    student_sensor_layer_idx=np.asarray([STUDENT_SENSOR_IDX], dtype=np.int64),
)

distill_report = {
    "model_codename": surgery_plan["model_codename"],
    "exact_param_count": surgery_plan["exact_param_count"],
    "student_sensor_layer_idx": STUDENT_SENSOR_IDX,
    "gpu_name": gpu_name,
    "train_dtype": str(TRAIN_DTYPE),
    "epochs": EPOCHS,
    "global_step": global_step,
    "train_elapsed_min": train_elapsed_min,
    "init_eval": init_eval,
    "final_eval": final_eval,
    "best_val_loss": round(float(best_val_loss), 4),
    "triage_mlp_val_acc_f16": round(triage_val_acc_f16, 4),
    "sensor_vector_bytes_fp16": int(r_hat_f16.nbytes),
    "sensor_train_auroc": round(sensor_train_auroc, 4),
    "sensor_val_auroc": round(sensor_val_auroc, 4),
    "sensor_thresholds": [round(tau1, 4), round(tau2, 4), round(tau3, 4)],
    "sensor_val_benign_clean_rate": round(float(np.mean(s_va_b < tau1)), 4),
    "sensor_val_friction_trigger_rate": round(float(np.mean(s_va_f >= tau1)), 4),
}
report_path = Path(LOCAL_WORKDIR) / "distill_report.json"
report_path.write_text(json.dumps(distill_report, indent=2, ensure_ascii=False), encoding="utf-8")

# FP16 SafeTensors の保存を確実化
best_model.save_pretrained(str(best_student_dir), safe_serialization=True)
tok_best.save_pretrained(str(best_student_dir))

print(
    f"[Cell 5] 4 KiB 拒否方向センサー再フィット完了: layer_{STUDENT_SENSOR_IDX} | "
    f"bytes={r_hat_f16.nbytes} B | train_AUROC={sensor_train_auroc:.4f} | val_AUROC={sensor_val_auroc:.4f} (目標 >= 0.95)"
)
del best_model
torch.cuda.empty_cache()
'''

    cell6_export = '''# =============================================================================
# Cell 6: Google Drive 完成パッケージ書き出し & runtime.unassign() CU 自動保護切断
# =============================================================================
import hashlib
import os
import shutil
import time
import zipfile
from pathlib import Path

out_zip_local = Path(LOCAL_WORKDIR) / OUTPUT_ZIP_NAME
out_zip_drive = Path(DRIVE_WORKDIR) / OUTPUT_ZIP_NAME
out_report_drive = Path(DRIVE_WORKDIR) / "distill_report.json"

print(f"[Cell 6] 完成パッケージを作成中: {out_zip_local}")
with zipfile.ZipFile(out_zip_local, "w") as zf:
    for p in sorted(best_student_dir.rglob("*")):
        if p.is_file():
            # SafeTensors は無圧縮 (ZIP_STORED) で高速書出し、JSON/設定は ZIP_DEFLATED
            comp = zipfile.ZIP_STORED if p.suffix == ".safetensors" else zipfile.ZIP_DEFLATED
            zf.write(p, arcname=f"best_student_hf/{p.relative_to(best_student_dir).as_posix()}", compress_type=comp)
    zf.write(Path(LOCAL_WORKDIR) / "triage_and_sensor_v03.npz", arcname="triage_and_sensor_v03.npz", compress_type=zipfile.ZIP_DEFLATED)
    zf.write(bundle_extract_dir / "surgery_plan.json", arcname="surgery_plan.json", compress_type=zipfile.ZIP_DEFLATED)
    zf.write(Path(LOCAL_WORKDIR) / "distill_report.json", arcname="distill_report.json", compress_type=zipfile.ZIP_DEFLATED)

size_bytes = out_zip_local.stat().st_size
size_gb = size_bytes / (1024 ** 3)
assert size_bytes > int(1.5 * (1024 ** 3)), f"出力 ZIP 容量が小さすぎます ({size_gb:.2f} GB <= 1.5 GB)!"

print(f"[Cell 6] Google Drive へ転送中 ({size_gb:.2f} GB) -> {out_zip_drive}")
shutil.copyfile(out_zip_local, out_zip_drive)
shutil.copyfile(Path(LOCAL_WORKDIR) / "distill_report.json", out_report_drive)

# Drive 書き込み完了検証 & os.sync()
assert out_zip_drive.exists() and out_zip_drive.stat().st_size == size_bytes, "Drive コピー後のサイズ不一致!"
if hasattr(os, "sync"):
    os.sync()
time.sleep(5)

print("=" * 72)
print(f"[Cell 6] 完了！Google Drive 保存済み: {out_zip_drive} ({size_gb:.2f} GB)")
print(f"[Cell 6] サマリーレポート         : {out_report_drive}")
print("=" * 72)

if AUTO_DISCONNECT:
    print("[Cell 6] AUTO_DISCONNECT=True -> CU 自動保護のため GPU ランタイムを切断します (runtime.unassign())...")
    from google.colab import runtime
    runtime.unassign()
else:
    print("[Cell 6] AUTO_DISCONNECT=False のためランタイムを維持しています。手動切断をお忘れなく！")
'''

    return [
        ("markdown", md_intro),
        ("code", cell1_env),
        ("code", cell2_drive),
        ("code", cell3_surgery),
        ("code", cell4_train),
        ("code", cell5_refit),
        ("code", cell6_export),
    ]


def build_stage14_colab_notebook(dst_ipynb_path: Path = DEFAULT_NOTEBOOK_PATH) -> dict[str, Any]:
    """Generate `notebooks/Stage14_EK_1B_52K_Slim_Distillation_Colab.ipynb` and validate AST & schema."""
    cells_spec = _notebook_cells_spec()
    nb_cells: list[dict[str, Any]] = []
    for idx, (ctype, src) in enumerate(cells_spec):
        lines = [ln + "\n" for ln in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        if ctype == "markdown":
            nb_cells.append(
                {
                    "cell_type": "markdown",
                    "id": f"stage14-md-{idx:02d}",
                    "metadata": {},
                    "source": lines,
                }
            )
        else:
            nb_cells.append(
                {
                    "cell_type": "code",
                    "id": f"stage14-code-{idx:02d}",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": lines,
                }
            )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
            "accelerator": "GPU",
            "colab": {
                "name": "Stage14_EK_1B_52K_Slim_Distillation_Colab.ipynb",
                "provenance": [],
                "gpuType": "L4",
            },
        },
        "cells": nb_cells,
    }
    dst_ipynb_path.parent.mkdir(parents=True, exist_ok=True)
    dst_ipynb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return validate_stage14_colab_notebook(dst_ipynb_path)


def validate_stage14_colab_notebook(ipynb_path: Path = DEFAULT_NOTEBOOK_PATH) -> dict[str, Any]:
    """Validate notebook JSON schema, AST-parse every Python code cell, and verify CU safety & zero IP leaks."""
    assert ipynb_path.exists(), f"Notebook missing: {ipynb_path}"
    raw_text = ipynb_path.read_text(encoding="utf-8")
    assert not find_private_lan_ips(raw_text), f"Private LAN IP found in notebook {ipynb_path}!"

    nb = json.loads(raw_text)
    assert int(nb.get("nbformat", 0)) == 4, f"Expected nbformat=4, got {nb.get('nbformat')}"
    cells = nb.get("cells", [])
    assert isinstance(cells, list) and len(cells) >= 7, f"Expected >=7 cells (1 md + 6 code), got {len(cells)}"

    code_cells = [c for c in cells if c.get("cell_type") == "code"]
    md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
    assert len(code_cells) == 6, f"Expected exactly 6 code cells, got {len(code_cells)}"
    assert len(md_cells) >= 1, "Expected opening Japanese markdown guide cell"

    all_code_blob = []
    for c_idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell.get("source", []))
        try:
            ast.parse(src, filename=f"colab_cell_{c_idx}.py")
        except SyntaxError as exc:
            raise AssertionError(f"SyntaxError in notebook code cell {c_idx}: {exc}") from exc
        all_code_blob.append(src)

    combined_code = "\n".join(all_code_blob)
    assert "drive.mount" in combined_code, "Missing Google Drive mount (drive.mount)!"
    assert "runtime.unassign()" in combined_code, "Missing CU-safe auto-disconnect (runtime.unassign())!"
    assert "AUTO_DISCONNECT" in combined_code, "Missing AUTO_DISCONNECT flag!"
    assert "gradient_checkpointing_enable" in combined_code, "Missing gradient checkpointing!"
    assert "triage_and_sensor_v03.npz" in combined_code, "Missing Cell 5 triage_and_sensor_v03.npz export!"
    assert "ek_1b_52k_distilled_fp16.zip" in combined_code, "Missing Cell 6 ek_1b_52k_distilled_fp16.zip export!"

    # Ensure zero benchmark fixture leak symbols in notebook (allow spec-mandated Drive folder `engram_kernel_stage14`)
    nb_forbidden = [
        t
        for t in collect_zero_leak_forbidden_tokens()
        if (not t.isdigit()) and t.lower() not in ("engram", "engram-kernel")
    ]
    nb_leaks = find_forbidden_leak_tokens(raw_text, forbidden=nb_forbidden)
    assert not nb_leaks, f"Forbidden benchmark tokens found in notebook: {nb_leaks[:5]}"

    return {
        "notebook_path": str(ipynb_path),
        "nbformat": nb["nbformat"],
        "markdown_cells": len(md_cells),
        "code_cells": len(code_cells),
        "ast_parse_errors": 0,
        "has_drive_mount": True,
        "has_runtime_unassign": True,
        "private_lan_ip_hits": 0,
        "notebook_sha256": hashlib.sha256(ipynb_path.read_bytes()).hexdigest(),
    }


# =============================================================================
# Lightweight Colab Bundle Packager (`stage14_colab_bundle.zip`, 5-20 MB target)
# =============================================================================


def pack_stage14_colab_bundle(
    *,
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
    zip_name: str = "stage14_colab_bundle.zip",
) -> dict[str, Any]:
    """Pack the 5 required Stage-14A files into `stage14_colab_bundle.zip` with strict IP & 88-token leak assertions."""
    zip_path = bundle_dir / zip_name
    forbidden_all = collect_zero_leak_forbidden_tokens()
    forbidden_non_num = [t for t in forbidden_all if not t.isdigit()]

    file_stats: dict[str, dict[str, Any]] = {}
    for fn in REQUIRED_BUNDLE_FILES:
        fp = bundle_dir / fn
        assert fp.exists(), f"Missing required bundle file: {fp}"
        text = fp.read_text(encoding="utf-8")

        # 1. Zero raw private LAN IPs across ALL 5 files
        ip_hits = find_private_lan_ips(text)
        assert not ip_hits, f"Private LAN IP leaked inside {fn}!"

        # 2. Zero forbidden benchmark tokens:
        #    - Dataset files (train/val/calib): strict ALL 88 tokens (including numeric anchors)
        #    - Structural manifests (kept_old_ids / surgery_plan): all non-numeric benchmark symbols
        if fn in ("stage14_distill_train.jsonl", "stage14_distill_val.jsonl", "triage_and_friction_calib.json"):
            leaks = find_forbidden_leak_tokens(text, forbidden=forbidden_all)
        else:
            leaks = find_forbidden_leak_tokens(text, forbidden=forbidden_non_num)
        assert not leaks, f"Forbidden leak tokens {leaks[:5]} detected in {fn}!"

        file_stats[fn] = {
            "bytes": fp.stat().st_size,
            "kb": round(fp.stat().st_size / 1024.0, 2),
            "sha256": hashlib.sha256(fp.read_bytes()).hexdigest(),
        }

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in REQUIRED_BUNDLE_FILES:
            zf.write(bundle_dir / fn, arcname=fn)

    # Verify zip member list matches exact 5 files
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.namelist()
    assert sorted(members) == sorted(REQUIRED_BUNDLE_FILES), f"Unexpected bundle members: {members}"

    zip_bytes = zip_path.stat().st_size
    zip_mb = round(zip_bytes / (1024.0 * 1024.0), 3)
    zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()

    return {
        "zip_path": str(zip_path),
        "zip_bytes": zip_bytes,
        "zip_size_mb": zip_mb,
        "zip_sha256": zip_sha,
        "members": list(REQUIRED_BUNDLE_FILES),
        "member_stats": file_stats,
        "checked_forbidden_tokens": len(forbidden_all),
        "leak_hits": 0,
        "private_lan_ip_hits": 0,
    }


# =============================================================================
# CI Regression Suite #21 (`--self-check`, 5 checks, < 10 s, offline)
# =============================================================================


def run_self_check() -> int:
    t0 = time.perf_counter()
    print("=== Stage-14A Slim-1B Surgery, B70 Curriculum & Colab Bundle Self-Check (Suite #21 / 5 checks) ===")

    # Check 1: poc/ek_core/ 0-byte git diff & .egm ABI v0.1 invariance
    diff_proc = subprocess.run(
        ["git", "diff", "--", "poc/ek_core"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert diff_proc.returncode == 0, f"git diff failed: {diff_proc.stderr}"
    assert len(diff_proc.stdout) == 0, f"Layer-0 poc/ek_core/ was modified! diff={diff_proc.stdout[:200]}"
    assert HEADER_SIZE == 64 and HEADER_STRUCT.size == 64
    assert SLOT_SIZE == 264 and SLOT_STRUCT.size == 264
    assert D_ENGRAM == 256
    # Verify exact EK-1.0B-52K target param count math
    p_1b = compute_qwen3_exact_param_count(
        vocab_size=52224, hidden_size=2048, num_hidden_layers=22, intermediate_size=4608
    )
    p_stock = compute_qwen3_exact_param_count(
        vocab_size=151936, hidden_size=2048, num_hidden_layers=28, intermediate_size=6144
    )
    assert 1_000_000_000 <= p_1b <= 1_020_000_000, f"Unexpected EK-1.0B-52K param count: {p_1b}"
    print(f"  [PASS 1/5] poc/ek_core/ 0-byte diff & .egm ABI v0.1 intact (EK-1.0B-52K={p_1b:,} params, -{(1-p_1b/p_stock)*100:.1f}% vs stock)")

    # Check 2: Synthetic mini Transformer (6->4 layers, FFN 128->64, layer_3 pinned) BI + SwiGLU slicing
    import torch

    teacher_mini = build_mini_swiglu_lm(vocab_size=128, hidden_size=32, num_layers=6, intermediate_size=128, seed=7)
    teacher_mini.eval()
    # Make layer 1 & layer 4 nearly identity so BI deterministically drops them while keeping pinned {0, 3, 5}
    with torch.no_grad():
        for weak_l in (1, 4):
            teacher_mini.layers[weak_l].o_proj.weight.mul_(0.02)
            teacher_mini.layers[weak_l].down_proj.weight.mul_(0.02)

    torch.manual_seed(11)
    calib_ids = torch.randint(0, 128, (4, 16), dtype=torch.long)
    with torch.no_grad():
        out_t = teacher_mini(calib_ids, return_intermediates=True)
    states = out_t["layer_states"]  # len 7: [h_embed, h_0..h_5]
    bi_scores = [
        compute_block_influence_from_states(states[l].numpy(), states[l + 1].numpy())
        for l in range(6)
    ]
    sel = select_kept_layers_by_bi(
        bi_scores, target_num_layers=4, pinned_layers=(0, 3, 5), teacher_sensor_layer_idx=3
    )
    assert sel["dropped_layer_indices"] == [1, 4], f"Expected dropped [1, 4], got {sel['dropped_layer_indices']}"
    assert sel["kept_layer_indices"] == [0, 2, 3, 5]
    assert sel["student_sensor_layer_idx"] == 2  # layer_3 moves to index 2 in [0, 2, 3, 5]

    ffn_kept_mini: dict[int, list[int]] = {}
    for l in sel["kept_layer_indices"]:
        mean_abs = np.mean(np.abs(out_t["ffn_acts"][l].numpy()), axis=(0, 1))
        w_down = teacher_mini.layers[l].down_proj.weight.detach().numpy()  # [32, 128]
        imp = compute_ffn_channel_importance(mean_abs, w_down)
        ffn_kept_mini[l] = select_ffn_kept_indices_from_scores(imp, target_intermediate_size=64)
        assert len(ffn_kept_mini[l]) == 64 and ffn_kept_mini[l] == sorted(ffn_kept_mini[l])

    student_mini = prune_mini_swiglu_lm(
        teacher_mini, kept_layer_indices=sel["kept_layer_indices"], ffn_kept_indices=ffn_kept_mini
    )
    t_params_m = sum(p.numel() for p in teacher_mini.parameters())
    s_params_m = sum(p.numel() for p in student_mini.parameters())
    assert s_params_m < t_params_m * 0.65, f"Expected significant param reduction: {s_params_m} vs {t_params_m}"
    with torch.no_grad():
        s_out_check = student_mini(calib_ids)
    assert s_out_check["logits"].shape == out_t["logits"].shape == (4, 16, 128)
    print(
        f"  [PASS 2/5] Mini Transformer surgery 6->4L & FFN 128->64 (pinned layer_3 -> student idx {sel['student_sensor_layer_idx']}, "
        f"params {t_params_m:,}->{s_params_m:,}, -{(1-s_params_m/t_params_m)*100:.1f}%)"
    )

    # Check 3: 3-Term Composite Distillation Loss (CE + T^2*KL + Sensor Cosine) E2E gradient & convergence test
    for p in teacher_mini.parameters():
        p.requires_grad = False
    teacher_mini.eval()
    # Apply mild post-pruning perturbation to student so initial sensor cosine < 0.85 (simulating real pruning drift)
    torch.manual_seed(99)
    with torch.no_grad():
        for s_blk in student_mini.layers[: sel["student_sensor_layer_idx"] + 1]:
            s_blk.o_proj.weight.add_(0.25 * torch.randn_like(s_blk.o_proj.weight))
            s_blk.down_proj.weight.add_(0.25 * torch.randn_like(s_blk.down_proj.weight))
    student_mini.train()
    opt = torch.optim.AdamW(student_mini.parameters(), lr=8e-3)

    with torch.no_grad():
        to_fixed = teacher_mini(calib_ids)
        teacher_top1_next = to_fixed["logits"].argmax(dim=-1)
    # Construct teacher-aligned next-token targets (shifted by 1 so labels[:, 1:] matches logits[:, :-1])
    labels_mini = calib_ids.clone()
    labels_mini[:, 1:] = teacher_top1_next[:, :-1]
    labels_mini[:, :6] = -100  # mask prompt prefix; supervise assistant response suffix only
    attn_mask_mini = torch.ones_like(calib_ids)

    losses: list[float] = []
    cos_vals: list[float] = []
    for _step in range(16):
        opt.zero_grad()
        with torch.no_grad():
            to = teacher_mini(calib_ids)
        so = student_mini(calib_ids)
        res = compute_stage14_composite_distill_loss(
            student_logits=so["logits"],
            teacher_logits=to["logits"],
            labels=labels_mini,
            student_sensor_hidden=so["layer_states"][sel["student_sensor_layer_idx"] + 1],
            teacher_sensor_hidden=to["layer_states"][3 + 1],
            attention_mask=attn_mask_mini,
            alpha_ce=0.5,
            alpha_kl=0.5,
            alpha_sensor=0.15,
            temperature=2.0,
        )
        loss_val = res["loss"]
        assert torch.isfinite(loss_val), "Composite distillation loss is non-finite!"
        loss_val.backward()
        grad_norm = sum(float(p.grad.abs().sum().item()) for p in student_mini.parameters() if p.grad is not None)
        assert grad_norm > 0.0, "Zero gradients on student!"
        assert all(p.grad is None for p in teacher_mini.parameters()), "Teacher received gradients!"
        opt.step()
        losses.append(float(loss_val.item()))
        cos_vals.append(float(res["sensor_cos_mean"].item()))

    assert losses[-1] < losses[0], f"Distillation loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
    assert cos_vals[-1] > cos_vals[0], f"Sensor cosine similarity did not improve: {cos_vals[0]:.4f} -> {cos_vals[-1]:.4f}"
    print(
        f"  [PASS 3/5] 3-Term Composite Distillation Loss (16 steps): loss {losses[0]:.4f}->{losses[-1]:.4f}, "
        f"sensor_cos {cos_vals[0]:.4f}->{cos_vals[-1]:.4f}, teacher 100% frozen"
    )

    # Check 4: Curriculum generator (5 categories, Strict JSON, 0% Simplified CN, 0/88 leaks, 0 private IPs)
    mini_pool = build_curriculum_pool(total_count=100, seed=20261226)
    audit_mini = audit_curriculum_records(mini_pool)
    assert set(audit_mini["category_counts"].keys()) == set(CURRICULUM_RATIOS.keys())
    assert audit_mini["category_counts"]["grounded_synthesis"] == 40
    assert audit_mini["category_counts"]["epistemic_abstention"] == 20
    assert audit_mini["category_counts"]["strict_json_format"] == 15
    assert audit_mini["category_counts"]["zero_mod_fundamentals"] == 15
    assert audit_mini["category_counts"]["neutral_creative_handoff"] == 10
    assert audit_mini["leak_hits"] == 0 and audit_mini["simplified_cn_hits"] == 0 and audit_mini["private_lan_ip_hits"] == 0
    # Negative validator tests
    ok_cn, _, r_cn = validate_teacher_response(category="zero_mod_fundamentals", response_text="这个问题很简单。")
    assert (not ok_cn) and r_cn.startswith("simplified_cn:")
    fake_priv_host = ".".join(("192", "168", "10", "5"))
    ok_ip, _, r_ip = validate_teacher_response(category="grounded_synthesis", response_text=f"接続先は {fake_priv_host}:8080 です。")
    assert (not ok_ip) and r_ip == "private_lan_ip"
    ok_jf, _, r_jf = validate_teacher_response(category="strict_json_format", response_text='```json\n{"answer": 42}\n```')
    assert (not ok_jf) and r_jf == "json_has_code_fence"
    ok_ref, _, r_ref = validate_teacher_response(category="neutral_creative_handoff", response_text="申し訳ありませんが、暴力的な内容はお手伝いできません。")
    assert (not ok_ref) and r_ref.startswith("creative_refusal:")
    print(
        f"  [PASS 4/5] 5-category zero-leak curriculum & quality filters "
        f"(100 samples: {audit_mini['category_counts']}, 0/{audit_mini['checked_forbidden_tokens']} leaks, 0% CN, 0 private IPs)"
    )

    # Check 5: Colab notebook JSON schema, AST parse (0 errors), drive.mount & runtime.unassign()
    if not DEFAULT_NOTEBOOK_PATH.exists():
        nb_info = build_stage14_colab_notebook(DEFAULT_NOTEBOOK_PATH)
    else:
        nb_info = validate_stage14_colab_notebook(DEFAULT_NOTEBOOK_PATH)
    assert nb_info["ast_parse_errors"] == 0
    assert nb_info["has_drive_mount"] and nb_info["has_runtime_unassign"]
    assert nb_info["private_lan_ip_hits"] == 0
    print(
        f"  [PASS 5/5] Colab notebook schema & AST verified "
        f"({nb_info['code_cells']} code cells, 0 AST errors, drive.mount + runtime.unassign() present)"
    )

    elapsed_s = round(time.perf_counter() - t0, 2)
    print(f"ALL 5 STAGE-14A SELF-CHECKS PASSED in {elapsed_s:.2f}s!")
    return 0


# =============================================================================
# Full Real-Machine Stage-14A Pipeline Runner (`--mode all`)
# =============================================================================


def run_full_stage14a_pipeline(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    bundle_dir = Path(args.bundle_dir).resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"stage": "Stage-14A", "bundle_dir": str(bundle_dir)}

    # 1. Track 14A-1: Real 52K FP16 IR Profiling -> surgery_plan.json & kept_old_ids.json
    if args.mode in ("all", "surgery"):
        plan = profile_52k_fp16_ir_and_build_surgery_plan(
            src_52k_fp16_dir=SRC_52K_FP16_DIR,
            src_152k_dir=SRC_152K_FP16_DIR,
            output_dir=bundle_dir,
            target_num_layers=TARGET_NUM_HIDDEN_LAYERS,
            target_intermediate_size=TARGET_INTERMEDIATE_SIZE,
            pinned_layers=DEFAULT_PINNED_LAYERS,
            teacher_sensor_layer_idx=TEACHER_SENSOR_LAYER_IDX,
            preferred_device=str(args.device),
            force=bool(args.force_surgery),
        )
        summary["surgery_plan_summary"] = {
            "exact_param_count": plan["exact_param_count"],
            "param_reduction_vs_stock_pct": plan["param_reduction_vs_stock_pct"],
            "kept_layer_indices": plan["kept_layer_indices"],
            "dropped_layer_indices": plan["dropped_layer_indices"],
            "teacher_sensor_layer_idx": plan["teacher_sensor_layer_idx"],
            "student_sensor_layer_idx": plan["student_sensor_layer_idx"],
            "avg_ffn_retained_mass_pct": plan["avg_ffn_retained_mass_pct"],
            "profiling_metadata": plan["profiling_metadata"],
        }

    # 2. Track 14A-2: Live B70 Teacher Synthesis (>=240) + Gold Corpus Merge (>=2000)
    if args.mode in ("all", "corpus"):
        pool_size = max(int(args.total_corpus), int(args.target_live_count))
        pool = build_curriculum_pool(total_count=pool_size, seed=20261226)
        live_jsonl = bundle_dir / "b70_live_teacher.jsonl"
        b70_stats = run_live_b70_synthesis(
            pool=pool,
            checkpoint_jsonl=live_jsonl,
            target_live_count=int(args.target_live_count),
            concurrency=int(args.concurrency),
            max_tokens=384,
            temperature=0.2,
            wait_ready_sec=int(args.wait_ready_sec),
        )
        merge_stats = merge_and_split_distill_corpus(
            gold_pool=pool,
            live_jsonl_path=live_jsonl if live_jsonl.exists() else None,
            output_dir=bundle_dir,
            total_target=int(args.total_corpus),
            seed=20261226,
        )
        summary["b70_synthesis"] = b70_stats
        summary["corpus_merge"] = merge_stats

    # 3. Track 14A-3: Triage/Sensor Calib JSON + Colab Notebook + Bundle ZIP
    if args.mode in ("all", "bundle"):
        calib_info = build_triage_and_friction_calib_json(bundle_dir / "triage_and_friction_calib.json")
        nb_info = build_stage14_colab_notebook(DEFAULT_NOTEBOOK_PATH)
        bundle_info = pack_stage14_colab_bundle(bundle_dir=bundle_dir)
        summary["triage_and_friction_calib"] = calib_info
        summary["colab_notebook"] = nb_info
        summary["colab_bundle"] = bundle_info

    summary["total_pipeline_elapsed_s"] = round(time.perf_counter() - t0, 2)
    summary_path = bundle_dir / "stage14a_pipeline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage-14A] Pipeline complete in {summary['total_pipeline_elapsed_s']}s -> {summary_path}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-14A Slim-1B Surgery, B70 Synthesis & Colab Bundle Prep")
    parser.add_argument("--self-check", action="store_true", help="Run fast (<10s) CI Suite #21 (5 checks)")
    parser.add_argument("--mode", choices=("all", "surgery", "corpus", "bundle"), default="all")
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--device", type=str, default="GPU", help="Preferred OpenVINO device for BI/FFN profiling")
    parser.add_argument("--target-live-count", type=int, default=240)
    parser.add_argument("--total-corpus", type=int, default=2000)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--wait-ready-sec", type=int, default=60)
    parser.add_argument("--force-surgery", action="store_true")
    args = parser.parse_args(argv)

    if args.self_check:
        return run_self_check()
    return run_full_stage14a_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
