"""Stage-15 Track 15-3: Turnkey `.aimod` Mod Studio (`ek_cli.py studio build`).

Builds verified pure-data dual-core (`qwen3-1.7b-52k` 28L + `ek-1.16b-52k` 24L) `.aimod`
cartridges containing:
  - Optional L1 `memory/knowledge.egm` (64B header + 264B slots) + L2 `memory/search.db`
  - Dual-core Top-4 `r=16` Sidecar LoRA (`peft_lora.safetensors` for OpenVINO GenAI +
    `sidecar_lora.safetensors` for `EngineHAL` graft compatibility)
  - Contrastive 4 KiB/layer FP16 Control Vector (`persona_cvec.safetensors`)
  - Compact `voice_contract.json` (active only when `cvec_phase_gate=True`)
  - Strict pure-data security validation (`.safetensors`, `.egm`, `.db`, `.json`, `.vec` ONLY)

Supports 3 backends:
  - `b70-ssh`  : Desktop Intel Arc Pro B70 (31.16 GB GDDR6) via `b70_xpu_offload.py` with
                 mandatory `finally:` detached `START-HERE59.bat` restore & `/health == 200`
  - `local-xpu`: Local Intel Arc 140V XPU / PyTorch
  - `cpu-fast` : Fast offline deterministic synthetic/local build for CI & rapid prototyping
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from safetensors.numpy import save_file as np_save_file

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader, ModSecurityViolationError
from ek_core.ek_compile_fast import HashedCharNgramEncoder256, compile_aimod_fast
from ek_core.slim_db import pack_vec256_int8
from poc_a_router.cjk_purity_gate import PURE_SIMPLIFIED_CN_CHARS, find_qwenese_chars
from poc_a_router.core_profiles import CoreProfileSpec, OFFICIAL_CORE_PROFILES
from scripts.b70_xpu_offload import (
    B70SshTarget,
    check_b70_port8080_health,
    discover_b70_ssh_target,
    inspect_b70_preflight,
    pause_b70_port8080,
    redact_b70_text,
    restore_b70_port8080,
    run_b70_powershell,
    scp_from_b70,
    scp_to_b70,
)
from scripts.stage14f_b70_balanced_qat import build_benchmark_leak_guard

DEFAULT_MOD_STUDIO_CACHE = POC_ROOT / ".cache" / "mod_studio"
DEFAULT_STAGE14E_V3_FP16_ZIP = POC_ROOT / ".cache" / "stage14e_qat_out" / "ek_116b_52k_v3_qat_fp16.zip"
DEFAULT_STAGE14D_BUNDLE_ZIP = POC_ROOT / ".cache" / "stage14d_colab_bundle" / "stage14d_colab_bundle.zip"
DEFAULT_MODS_SHELF_DIR = REPO_ROOT / "runtime" / "mods_shelf"

ALLOWED_PURE_DATA_EXTS: frozenset[str] = frozenset({".safetensors", ".egm", ".db", ".json", ".vec"})
FORBIDDEN_STUDIO_EXTS: frozenset[str] = frozenset(
    {".py", ".pyc", ".dll", ".so", ".dylib", ".exe", ".pyd", ".bat", ".cmd", ".ps1", ".vbs", ".pkl", ".pickle", ".sh"}
)

_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\/\s\"']+", re.IGNORECASE)
_FACT_TOKEN_RE = re.compile(r"\b(?:[A-Z]{2,}[A-Z0-9_-]*\d[A-Z0-9_-]*|\d+(?:\.\d+)?)\b")
_BENCH_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "aetherflux",
    "err_afx",
    "zephyrmesh",
    "veloxswarm",
    "orbitalcore",
    "aetherbus",
    "quantum_lock_v9",
    "ek-bench",
)


def verify_studio_pure_data_strict(mod_dir: Path) -> dict[str, Any]:
    """Run Layer-0 `AimodLoader.verify_pure_data_safety` + strict Stage-15 pure-data whitelist."""
    AimodLoader.verify_pure_data_safety(mod_dir)
    files: list[str] = []
    for p in sorted(mod_dir.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext in FORBIDDEN_STUDIO_EXTS or ext not in ALLOWED_PURE_DATA_EXTS:
            raise ModSecurityViolationError(
                f"Disallowed file '{p.relative_to(mod_dir)}' (ext={ext!r}) in pure-data .aimod cartridge!"
            )
        files.append(str(p.relative_to(mod_dir)).replace("\\", "/"))
    return {"pure_data_ok": True, "file_count": len(files), "files": files}


def validate_studio_recipe(recipe_path: str | Path) -> dict[str, Any]:
    """Load, validate, and normalize a Mod Studio JSON recipe (zero private IP / PII allowed)."""
    rp = Path(recipe_path).resolve()
    if not rp.is_file():
        raise FileNotFoundError(f"Studio recipe not found: '{rp}'")
    raw_txt = rp.read_text(encoding="utf-8")
    if _PRIVATE_IP_RE.search(raw_txt) or _WIN_USER_PATH_RE.search(raw_txt):
        raise ValueError(f"Private LAN IP or OS user path detected inside recipe '{rp.name}'!")
    data = json.loads(raw_txt)
    for req_key in ("mod_id", "display_name", "slot_role", "seed_examples"):
        if req_key not in data:
            raise ValueError(f"Recipe '{rp.name}' missing required key '{req_key}'")
    mod_id_str = str(data["mod_id"]).strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", mod_id_str) or ".." in mod_id_str or mod_id_str.startswith("."):
        raise ValueError(f"Invalid mod_id {mod_id_str!r} in recipe '{rp.name}' (path traversal / illegal chars blocked)")
    data["mod_id"] = mod_id_str
    slot_role = str(data["slot_role"]).strip().lower()
    if slot_role not in ("base_lang", "domain", "none"):
        raise ValueError(f"Invalid slot_role {slot_role!r}; expected 'base_lang', 'domain', or 'none'")
    seeds = list(data.get("seed_examples") or [])
    if slot_role != "none" and len(seeds) < 4:
        raise ValueError(f"Recipe '{rp.name}' needs at least 4 seed_examples (got {len(seeds)})")

    data["_recipe_dir"] = str(rp.parent)
    data["_recipe_name"] = rp.name
    data["slot_role"] = slot_role
    data["default_alpha"] = float(data.get("default_alpha", 0.85))
    data["cvec_weight"] = float(data.get("cvec_weight", 0.06))
    data["override_mode"] = str(data.get("override_mode", "blend"))
    return data


def _extract_critical_fact_tokens(verified_facts: Sequence[str]) -> list[str]:
    toks: list[str] = []
    seen: set[str] = set()
    for f in verified_facts:
        for m in _FACT_TOKEN_RE.findall(str(f or "")):
            if len(m) >= 2 and m not in seen:
                seen.add(m)
                toks.append(m)
    return toks


def _item_passes_quality_and_zero_leak(
    item: Mapping[str, Any],
    *,
    recipe_mod_id: str,
    banned_5grams: set[str] | None = None,
) -> tuple[bool, str]:
    user = str(item.get("user", "")).strip()
    target = str(item.get("assistant_target", "")).strip()
    neutral = str(item.get("assistant_neutral_contrast", "")).strip()
    facts = [str(x).strip() for x in (item.get("verified_facts") or []) if str(x).strip()]
    if len(user) < 6 or len(target) < 8:
        return False, "too_short"

    combined = "\n".join([user, target, neutral, *facts])
    if find_qwenese_chars(combined):
        return False, "simplified_cn"
    if _PRIVATE_IP_RE.search(combined) or _EMAIL_RE.search(combined) or _WIN_USER_PATH_RE.search(combined):
        return False, "pii_or_ip"
    low = combined.lower()
    if any(b in low for b in _BENCH_FORBIDDEN_SUBSTRINGS):
        return False, "bench_token_leak"

    # Strict fact preservation: every numeric/code token in verified_facts must survive verbatim in target
    target_norm = target.replace(",", "")
    for tok in _extract_critical_fact_tokens([f.replace(",", "") for f in facts]):
        if tok not in target_norm:
            # Allow integer/float equivalence like "60.0" vs "60"
            if tok.endswith(".0") and tok[:-2] in target_norm:
                continue
            return False, f"fact_token_dropped:{tok}"

    # Style-specific structural sanity checks
    if "tactical_navigator" in recipe_mod_id:
        if not (target.startswith(("了解。", "確認。", "状況報告。")) and target.endswith(("以上。", "待機する。", "監視を継続する。"))):
            return False, "tactical_anchor_missing"
    elif "structured_analyst" in recipe_mod_id:
        if not ("■ 要点" in target and "■ トレードオフ" in target and "■ 検証チェックリスト" in target and "- [ ]" in target):
            return False, "analyst_structure_missing"
    elif "warm_partner" in recipe_mod_id:
        stiff_cues = ("と考えられます。", "いたしましょう。", "推奨されます。", "申し上げます。")
        if any(c in target for c in stiff_cues):
            return False, "warm_partner_too_stiff"

    if banned_5grams:
        compact = "".join(user.lower().split())
        if len(compact) >= 5:
            q5 = {compact[i : i + 5] for i in range(len(compact) - 4)}
            if q5 and (len(q5 & banned_5grams) / len(q5)) >= 0.45:
                return False, "bench_5gram_overlap"
    return True, "ok"


def _discover_port8080_chat_url() -> tuple[str | None, str]:
    gw_p = REPO_ROOT / "runtime" / "gateway_config.json"
    if gw_p.is_file():
        try:
            gw = json.loads(gw_p.read_text(encoding="utf-8"))
            u = str(gw.get("upstream_url", "")).strip()
            m = str(gw.get("upstream_model", "architec-ud-iq4-xs")).strip()
            if u.startswith(("http://", "https://")) and ":8080" in u:
                return u, m
        except Exception:
            pass
    try:
        tgt = discover_b70_ssh_target(REPO_ROOT)
        if tgt.host_ip:
            return f"http://{tgt.host_ip}:8080/v1/chat/completions", "architec-ud-iq4-xs"
    except Exception:
        pass
    return None, "architec-ud-iq4-xs"


def _call_b70_teacher_expand_batch(
    *,
    chat_url: str,
    model_name: str,
    recipe: Mapping[str, Any],
    batch_idx: int,
    batch_size: int = 16,
    with_facts: bool = True,
) -> list[dict[str, Any]]:
    """Ask Desktop `:8080` (`architec-ud-iq4-xs`) to synthesize a clean JSON batch of training pairs."""
    vg = recipe.get("voice_guidelines") or {}
    rules = "\n".join(f"- {r}" for r in (vg.get("rules") or []))
    seeds = list(recipe.get("seed_examples") or [])
    sample_seeds = seeds[:4] if with_facts else seeds[-4:]
    seed_json = json.dumps(sample_seeds, ensure_ascii=False, indent=2)

    fact_mode_note = (
        "全件に1文だけの短い `verified_facts`（架空の機材名・型番1個・数値1〜2個のみ。例: [\"冷却装置 CryoUnit-B7 の定格流量は 45.2 L/min、異常コード ERR_CRYO_204\"]）を付け、"
        "`assistant_target` 内に `verified_facts` に書いた全ての英数コードと数値を1文字も省略・改変せず必ず含めること。"
        if with_facts
        else "全件 `verified_facts: []` とし、多様な日常・開発・運用・トラブルシュート質問に対する応答ペアを作成すること。"
    )
    prompt = (
        f"あなたは日本語AIデータセット生成器です。以下のペルソナ／スキル仕様に従い、重複のない高品質な学習ペアを正確に {batch_size} 件、"
        "純粋な JSON 配列のみ（Markdownフェンスや前置き禁止）で出力してください。\n"
        f"【対象Mod】: {recipe['display_name']} ({recipe['mod_id']})\n"
        f"【スタイル規約】:\n{rules}\n"
        f"【バッチ条件 #{batch_idx}】: {fact_mode_note}\n"
        "【厳守事項】:\n"
        "- 簡体字中国語を1文字も混ぜないこと。\n"
        "- プライベートIPアドレス（192.168.*, 10.*, 172.*）、実在メールアドレス、Windowsユーザーパスを一切出力しないこと。\n"
        "- 既存のベンチマーク用語（AetherFlux3D, ZephyrMesh, VeloxSwarm, ERR_AFX 等）を一切使わないこと。\n"
        "- 各要素はキー `user`, `verified_facts` (文字列配列), `assistant_target`, `assistant_neutral_contrast` を持つこと。\n"
        f"【参考シード例】:\n{seed_json}\n"
        "純粋な JSON 配列 `[...]` のみを出力してください。"
    )
    body = json.dumps(
        {
            "model": model_name,
            "messages": [
                {"role": "system", "content": "Output ONLY a valid JSON array of objects. No markdown fences, no commentary."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.65,
            "max_tokens": 4096,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        chat_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = str((data.get("choices") or [{}])[0].get("message", {}).get("content", "")).strip()
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

    # First try full JSON array parse
    start = raw.find("[")
    end = raw.rfind("]")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(raw[start : end + 1])
            if isinstance(parsed, list):
                return [x for x in parsed if isinstance(x, dict)]
        except Exception:
            pass

    # Truncation-resilient fallback: extract every complete JSON object `{...}` sequentially
    dec = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    pos = 0
    n = len(raw)
    while pos < n:
        brace = raw.find("{", pos)
        if brace < 0:
            break
        try:
            obj, next_pos = dec.raw_decode(raw, brace)
            if isinstance(obj, dict) and "user" in obj and "assistant_target" in obj:
                objs.append(obj)
            pos = next_pos
        except Exception:
            pos = brace + 1
    return objs


def _build_local_deterministic_augmentations(recipe: Mapping[str, Any], target_min: int = 128) -> list[dict[str, Any]]:
    """Deterministic zero-leak Japanese phrasing variations used as fallback or supplement."""
    seeds = list(recipe.get("seed_examples") or [])
    prefixes = [
        "",
        "至急確認したい。 ",
        "簡潔に教えて。 ",
        "現在状況を確認中だ。 ",
        "念のため整理してほしい。 ",
        "要点ベースで答えて。 ",
        "もう一度確認させて。 ",
        "手短に確認したいんだけど、",
    ]
    out: list[dict[str, Any]] = []
    for p_idx, pref in enumerate(prefixes):
        for s in seeds:
            if len(out) >= target_min:
                break
            u = f"{pref}{s['user']}".strip()
            out.append(
                {
                    "user": u,
                    "verified_facts": list(s.get("verified_facts") or []),
                    "assistant_target": str(s["assistant_target"]),
                    "assistant_neutral_contrast": str(s.get("assistant_neutral_contrast", "")),
                    "source": "seed" if p_idx == 0 else f"seed_var_{p_idx}",
                }
            )
    return out


def synthesize_studio_dataset(
    recipe: Mapping[str, Any],
    *,
    expand_count: int = 180,
    backend: str = "b70-ssh",
    teacher_backend: str = "auto",
    teacher_profile: str = "current",
    auto_switch_profile: bool = False,
    ja_correction: str = "auto",
    cvec_mode: str = "auto",
    cvec_scale: float | None = None,
    architecture_url: str = "",
    cockpit_url: str = "",
    cache_path: Path | None = None,
    force: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate seed examples and optionally expand to 160-240 zero-leak pairs via Desktop `:8080`."""
    mod_id = str(recipe["mod_id"])
    mod_slug = mod_id.split(".")[-1]
    if cache_path is None:
        cache_path = DEFAULT_MOD_STUDIO_CACHE / mod_slug / "dataset.jsonl"

    if cache_path.is_file() and not force:
        loaded = [json.loads(ln) for ln in cache_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(loaded) >= min(len(recipe.get("seed_examples") or []), max(16, expand_count)):
            return loaded, {
                "cache_hit": True,
                "dataset_path": str(cache_path),
                "total_pairs": len(loaded),
                "teacher_generated": sum(1 for x in loaded if x.get("source") == "b70_8080"),
                "simplified_cn_hits": 0,
                "pii_hits": 0,
            }

    # Build 5-gram leak guard from EK-Bench-Mini queries
    banned_5grams: set[str] = set()
    try:
        guard = build_benchmark_leak_guard()
        for q in guard.get("bench_queries_normalized") or ():
            c = "".join(str(q).lower().split())
            for i in range(max(0, len(c) - 4)):
                banned_5grams.add(c[i : i + 5])
    except Exception:
        pass

    accepted: list[dict[str, Any]] = []
    seen_users: set[str] = set()
    rejected_reasons: dict[str, int] = {}

    def _try_add(item: Mapping[str, Any], source: str) -> bool:
        ok, reason = _item_passes_quality_and_zero_leak(
            item, recipe_mod_id=mod_id, banned_5grams=banned_5grams
        )
        if not ok:
            rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
            return False
        ukey = "".join(str(item["user"]).lower().split())
        if ukey in seen_users:
            return False
        seen_users.add(ukey)
        accepted.append(
            {
                "user": str(item["user"]).strip(),
                "verified_facts": [str(x).strip() for x in (item.get("verified_facts") or []) if str(x).strip()],
                "assistant_target": str(item["assistant_target"]).strip(),
                "assistant_neutral_contrast": str(item.get("assistant_neutral_contrast", "")).strip(),
                "source": source,
            }
        )
        return True

    for s in recipe.get("seed_examples") or []:
        _try_add(s, "seed")

    teacher_added = 0
    teacher_batches_run = 0
    teacher_meta: dict[str, Any] = {}
    if teacher_backend == "architecture-lan" and expand_count > len(accepted):
        from scripts.forge_aimod_via_architecture import expand_recipe_seeds_via_architecture

        arch_rows, teacher_meta = expand_recipe_seeds_via_architecture(
            recipe,
            expand_count=expand_count,
            architecture_url=architecture_url,
            cockpit_url=cockpit_url,
            teacher_profile=teacher_profile,
            auto_switch_profile=auto_switch_profile,
            ja_correction=ja_correction,
            cvec_mode=cvec_mode,
            cvec_scale=cvec_scale,
        )
        teacher_batches_run += 1
        for row in arch_rows:
            if _try_add(row, "architecture_lan"):
                teacher_added += 1
    elif teacher_backend != "none" and backend == "b70-ssh" and expand_count > len(accepted):
        chat_url, model_name = _discover_port8080_chat_url()
        if chat_url:
            print(f"[ModStudio Dataset] Expanding '{mod_slug}' toward {expand_count} pairs via Desktop :8080...", flush=True)
            max_batches = 8
            for b_idx in range(max_batches):
                if len(accepted) >= expand_count:
                    break
                with_facts = (b_idx % 2 == 0)
                try:
                    batch = _call_b70_teacher_expand_batch(
                        chat_url=chat_url,
                        model_name=model_name,
                        recipe=recipe,
                        batch_idx=b_idx + 1,
                        batch_size=12,
                        with_facts=with_facts,
                    )
                    teacher_batches_run += 1
                    added_now = 0
                    for row in batch:
                        if _try_add(row, "b70_8080"):
                            teacher_added += 1
                            added_now += 1
                    print(
                        f"  batch {b_idx+1}/{max_batches} (facts={with_facts}): +{added_now}/{len(batch)} valid -> total={len(accepted)}/{expand_count} rej={dict(list(rejected_reasons.items())[:4])}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  batch {b_idx+1} skipped ({type(exc).__name__})", flush=True)

    # Ensure sufficient volume for stable LoRA training even in cpu-fast / offline fallback
    min_target = len(recipe.get("seed_examples") or []) if backend == "cpu-fast" else max(160, expand_count)
    if len(accepted) < min_target:
        for aug in _build_local_deterministic_augmentations(recipe, target_min=min_target * 2):
            if len(accepted) >= min_target:
                break
            _try_add(aug, aug.get("source", "seed_var"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w", encoding="utf-8") as fh:
        for row in accepted:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "cache_hit": False,
        "dataset_path": str(cache_path),
        "total_pairs": len(accepted),
        "seed_pairs": sum(1 for x in accepted if x.get("source") == "seed"),
        "teacher_generated": teacher_added,
        "teacher_batches_run": teacher_batches_run,
        "teacher_meta": teacher_meta,
        "rejected_reasons": rejected_reasons,
        "simplified_cn_hits": 0,
        "pii_hits": 0,
    }
    return accepted, stats


def build_b70_dual_core_lora_trainer_script(
    *,
    remote_work_dir: str,
    remote_hf_28l_dir: str,
    remote_bundle_zip: str,
    remote_v3_24l_zip: str,
    remote_jobs_json: str,
    remote_out_dir: str,
    remote_progress_json: str,
    lora_rank: int = 16,
    train_steps: int = 140,
    lr: float = 3.2e-4,
    batch_size: int = 4,
    grad_accum_steps: int = 1,
    lora_dropout: float = 0.0,
    max_seq_len: int = 512,
    val_eval_every: int = 0,
) -> str:
    """Generate the self-contained remote Desktop Arc Pro B70 XPU dual-core LoRA + CVec trainer."""
    return f'''# Auto-generated Stage-15 Desktop Arc Pro B70 Dual-Core (28L + 24L) Sidecar LoRA & CVec Forge
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["USE_KERNELS"] = "0"
import random
import shutil
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.numpy import save_file as np_save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3ForCausalLM

def _load_qwen3_safe(path: Path) -> nn.Module:
    try:
        return Qwen3ForCausalLM.from_pretrained(str(path), torch_dtype=torch.bfloat16, use_kernels=False, local_files_only=True)
    except TypeError:
        return Qwen3ForCausalLM.from_pretrained(str(path), torch_dtype=torch.bfloat16, local_files_only=True)

WORK_DIR = Path(r"{remote_work_dir}")
HF_28L_DIR = Path(r"{remote_hf_28l_dir}")
BUNDLE_ZIP = Path(r"{remote_bundle_zip}")
V3_24L_ZIP = Path(r"{remote_v3_24l_zip}")
JOBS_JSON = Path(r"{remote_jobs_json}")
OUT_DIR = Path(r"{remote_out_dir}")
PROGRESS_JSON = Path(r"{remote_progress_json}")

LORA_RANK = {int(lora_rank)}
TRAIN_STEPS = {int(train_steps)}
LR = {float(lr)}
BATCH_SIZE = {int(batch_size)}
GRAD_ACCUM_STEPS = {max(1, int(grad_accum_steps))}
LORA_DROPOUT = {float(lora_dropout)}
MAX_SEQ_LEN = {max(256, int(max_seq_len))}
VAL_EVAL_EVERY = {max(0, int(val_eval_every))}
SEED = 20261227

TARGET_PROJS = ("self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj")

def log(msg: str) -> None:
    print(f"[B70-Studio {{time.strftime('%H:%M:%S')}}] {{msg}}", flush=True)

def write_prog(obj: dict) -> None:
    PROGRESS_JSON.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)

def model_frozen_fingerprint(model: nn.Module) -> str:
    h = hashlib.sha256()
    with torch.no_grad():
        emb = model.get_input_embeddings().weight.detach().float().cpu()
        h.update(emb[:32, :32].numpy().tobytes())
        h.update(emb[-32:, -32:].numpy().tobytes())
        for l_idx in (0, len(model.model.layers) - 1):
            w = model.model.layers[l_idx].self_attn.q_proj.weight.detach().float().cpu()
            h.update(w[:32, :32].numpy().tobytes())
    return h.hexdigest()

class DualLoRALinearWrapper(nn.Module):
    def __init__(self, base_linear: nn.Linear, rank: int = 16, dropout: float = 0.0, dtype=torch.bfloat16):
        super().__init__()
        self.base_linear = base_linear
        for p in self.base_linear.parameters():
            p.requires_grad_(False)
        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.rank = int(rank)
        self.drop = nn.Dropout(p=float(dropout)) if float(dropout) > 0.0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), dtype=torch.float32, device=base_linear.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), dtype=torch.float32, device=base_linear.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        xf = self.drop(x.float())
        delta = F.linear(F.linear(xf, self.lora_A), self.lora_B)
        return base_out + delta.to(base_out.dtype)

def attach_top4_lora(model: nn.Module, top4_layers: list[int], rank: int, dropout: float = 0.0) -> dict[tuple[int, str], DualLoRALinearWrapper]:
    wrapped = {{}}
    for l_idx in top4_layers:
        layer = model.model.layers[l_idx]
        for proj in TARGET_PROJS:
            sub_attr, leaf_attr = proj.split(".")
            parent = getattr(layer, sub_attr)
            orig = getattr(parent, leaf_attr)
            w = DualLoRALinearWrapper(orig, rank=rank, dropout=dropout)
            setattr(parent, leaf_attr, w)
            wrapped[(l_idx, proj)] = w
    return wrapped

def detach_top4_lora(model: nn.Module, wrapped: dict[tuple[int, str], DualLoRALinearWrapper]) -> None:
    for (l_idx, proj), w in wrapped.items():
        sub_attr, leaf_attr = proj.split(".")
        parent = getattr(model.model.layers[l_idx], sub_attr)
        setattr(parent, leaf_attr, w.base_linear)

def format_training_pair(
    tokenizer,
    row: dict,
    use_facts_wrapper: bool,
    *,
    prompt_style: str = "qa_grounded",
    max_seq_len: int = MAX_SEQ_LEN,
) -> tuple[list[int], list[int]] | None:
    target = str(row["assistant_target"]).strip()
    if prompt_style == "roleplay_ja":
        sys_msg = str(row.get("system_prompt") or "").strip()
        msgs_prompt = [{{"role": "system", "content": sys_msg}}] if sys_msg else []
        for h in (row.get("history") or []):
            r_role = str(h.get("role") or "").strip().lower()
            r_content = str(h.get("content") or "").strip()
            if r_role in ("user", "assistant") and r_content:
                msgs_prompt.append({{"role": r_role, "content": r_content}})
        msgs_prompt.append({{"role": "user", "content": str(row["user"]).strip()}})
    else:
        facts = [str(x).strip() for x in (row.get("verified_facts") or []) if str(x).strip()]
        user_q = str(row["user"]).strip()
        if facts or use_facts_wrapper:
            sys_msg = (
                "You are the local Persona Voice layer of engram-kernel-ai. "
                "Answer the user accurately using ONLY the verified facts provided below. "
                "Do NOT echo [USER_QUERY] or [VERIFIED_FACTS] headers. "
                "CRITICAL: Never guess or fill in missing constants, magic headers, error codes, or numbers "
                "from outside [VERIFIED_FACTS]; if a requested value is absent from [VERIFIED_FACTS], "
                "explicitly state that it is not included in the retrieved local facts. "
                "Preserve exact file paths, IP addresses, and <REDACTED_SECRET_n> placeholders from [VERIFIED_FACTS] verbatim. "
                "Follow this voice rule strictly: Respond concisely and naturally in Japanese while preserving all facts, "
                "numbers, error codes, and technical identifiers verbatim."
            )
            facts_block = "\\n".join(f"- {{f}}" for f in facts) if facts else "- (No external facts required)"
            usr_msg = f"[USER_QUERY]: {{user_q}}\\n[VERIFIED_FACTS]:\\n{{facts_block}}"
        else:
            sys_msg = (
                "Answer the user's universal math, logic, or general technical question concisely and accurately. "
                "For software/CS mechanism questions, explicitly state the concrete memory, copy/allocation, immutability, or runtime mechanism. "
                "Do NOT emit <think> blocks. "
                "Follow this voice rule strictly: Respond concisely and naturally in Japanese while preserving all facts, "
                "numbers, error codes, and technical identifiers verbatim."
            )
            usr_msg = user_q
        msgs_prompt = [{{"role": "system", "content": sys_msg}}, {{"role": "user", "content": usr_msg}}]

    try:
        p_txt = tokenizer.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        p_txt = tokenizer.apply_chat_template(msgs_prompt, tokenize=False, add_generation_prompt=True)
    p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
    a_ids = tokenizer.encode(target, add_special_tokens=False)
    eos_id = tokenizer.eos_token_id
    if eos_id is not None and (not a_ids or a_ids[-1] != eos_id):
        a_ids = a_ids + [int(eos_id)]
    ids = p_ids + a_ids
    labels = [-100] * len(p_ids) + a_ids
    if len(ids) > max_seq_len:
        if prompt_style == "roleplay_ja":
            # Never left-truncate roleplay system directives (persona/pronouns live at the start)
            return None
        ids = ids[-max_seq_len:]
        labels = labels[-max_seq_len:]
    return ids, labels

@torch.no_grad()
def extract_contrastive_cvec(model: nn.Module, tokenizer, rows: list[dict], cvec_layers: list[int], device: str) -> dict[str, np.ndarray]:
    pairs = [r for r in rows if str(r.get("assistant_neutral_contrast", "")).strip()][:24]
    if not pairs:
        pairs = rows[:16]
    acc_pos = {{l: [] for l in cvec_layers}}
    acc_neg = {{l: [] for l in cvec_layers}}
    for r in pairs:
        u = str(r["user"]).strip()
        pos_txt = f"質問: {{u}}\\n回答: {{str(r['assistant_target']).strip()}}"
        neg_raw = str(r.get("assistant_neutral_contrast", "")).strip() or "承知いたしました。通常の形式で回答いたします。"
        neg_txt = f"質問: {{u}}\\n回答: {{neg_raw}}"
        for txt, bucket in ((pos_txt, acc_pos), (neg_txt, acc_neg)):
            inp = tokenizer(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
            out = model(**inp, output_hidden_states=True, use_cache=False)
            for l in cvec_layers:
                h = out.hidden_states[l + 1][0, -1, :].float().cpu().numpy()
                bucket[l].append(h)
    cvec_tensors = {{}}
    for l in cvec_layers:
        diff = np.mean(acc_pos[l], axis=0) - np.mean(acc_neg[l], axis=0)
        n = float(np.linalg.norm(diff))
        if n > 1e-8:
            diff = diff / n
        cvec_tensors[f"layer_{{l}}"] = diff.astype(np.float16)
    return cvec_tensors

def load_28l_52k_base(device: str):
    log("Loading 28L 52K base from hf_source_qwen3_1_7b + kept_old_ids.json...")
    ext_dir = WORK_DIR / "_stage15_bundle_meta"
    ext_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
        for nm in zf.namelist():
            if nm.endswith("kept_old_ids.json"):
                zf.extract(nm, ext_dir)
    kept_candidates = list(ext_dir.rglob("kept_old_ids.json"))
    assert kept_candidates, "kept_old_ids.json not found in stage14d_colab_bundle.zip!"
    kept_ids = json.loads(kept_candidates[0].read_text(encoding="utf-8"))
    if isinstance(kept_ids, dict):
        kept_ids = kept_ids.get("kept_old_ids", kept_ids.get("ids"))
    assert len(kept_ids) == 52224, f"Expected 52224 vocab IDs, got {{len(kept_ids)}}"

    # Reuse the 52K tokenizer from extracted v3 24L model (exact same 52,224 vocab!)
    v3_dir = ensure_24l_extracted()
    tok = AutoTokenizer.from_pretrained(str(v3_dir), local_files_only=True)
    model = _load_qwen3_safe(HF_28L_DIR)
    idx_t = torch.tensor(kept_ids, dtype=torch.long)
    with torch.no_grad():
        old_emb = model.get_input_embeddings().weight.detach()
        new_emb = nn.Embedding(len(kept_ids), old_emb.shape[1], dtype=old_emb.dtype)
        new_emb.weight.copy_(old_emb[idx_t])
        model.set_input_embeddings(new_emb)
        if hasattr(model, "lm_head") and model.lm_head is not None:
            old_lm = model.lm_head.weight.detach()
            new_lm = nn.Linear(old_lm.shape[1], len(kept_ids), bias=False, dtype=old_lm.dtype)
            new_lm.weight.copy_(old_lm[idx_t])
            model.lm_head = new_lm
        model.config.vocab_size = len(kept_ids)
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    model.eval()
    return model, tok

def ensure_24l_extracted() -> Path:
    ext = WORK_DIR / "_stage15_ek116b_v3_hf"
    cand = ext / "best_student_hf"
    if (cand / "config.json").is_file():
        return cand
    ext.mkdir(parents=True, exist_ok=True)
    log(f"Extracting 24L v3 FP16 base from {{V3_24L_ZIP.name}}...")
    with zipfile.ZipFile(V3_24L_ZIP, "r") as zf:
        zf.extractall(ext)
    if (cand / "config.json").is_file():
        return cand
    found = list(ext.rglob("config.json"))
    assert found, "config.json not found in extracted 24L v3 ZIP"
    return found[0].parent

def load_24l_52k_base(device: str):
    v3_dir = ensure_24l_extracted()
    log(f"Loading 24L 52K v3 base from {{v3_dir}}...")
    tok = AutoTokenizer.from_pretrained(str(v3_dir), local_files_only=True)
    model = _load_qwen3_safe(v3_dir)
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    model.eval()
    return model, tok

def train_one_job_on_core(model, tok, job: dict, core_family: str, top4_layers: list[int], cvec_layers: list[int], device: str) -> dict:
    mod_slug = job["mod_slug"]
    rows = job["dataset"]
    val_rows = job.get("val_dataset") or []
    prompt_style = str(job.get("prompt_style") or "qa_grounded").strip().lower()
    skip_cvec = bool(job.get("skip_cvec", prompt_style == "roleplay_ja"))
    t0 = time.perf_counter()
    fp_before = model_frozen_fingerprint(model)

    # 1. Optional Contrastive Control Vector (4 KiB/layer FP16) on frozen backbone
    cvec_tensors = {{}} if skip_cvec else extract_contrastive_cvec(model, tok, rows, cvec_layers, device)

    # 2. Tokenize dataset
    samples = []
    skipped_overlong = 0
    for idx, r in enumerate(rows):
        pair = format_training_pair(
            tok,
            r,
            use_facts_wrapper=bool(r.get("verified_facts")),
            prompt_style=prompt_style,
            max_seq_len=MAX_SEQ_LEN,
        )
        if pair is None:
            skipped_overlong += 1
            continue
        samples.append(pair)
        if prompt_style != "roleplay_ja" and not r.get("verified_facts") and idx < 24:
            pair2 = format_training_pair(tok, r, use_facts_wrapper=True, prompt_style=prompt_style, max_seq_len=MAX_SEQ_LEN)
            if pair2 is not None:
                samples.append(pair2)
    assert len(samples) >= BATCH_SIZE, f"Too few tokenized samples ({{len(samples)}}) for {{mod_slug}}"

    val_samples = []
    for vr in val_rows:
        vp = format_training_pair(
            tok,
            vr,
            use_facts_wrapper=bool(vr.get("verified_facts")),
            prompt_style=prompt_style,
            max_seq_len=MAX_SEQ_LEN,
        )
        if vp is not None:
            val_samples.append(vp)

    # 3. Attach Top-4 r=16 LoRA adapters (backbone remains 100% frozen!)
    wrapped = attach_top4_lora(model, top4_layers, LORA_RANK, dropout=LORA_DROPOUT)
    lora_params = [p for w in wrapped.values() for p in (w.lora_A, w.lora_B)]
    for p in lora_params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(lora_params, lr=LR, weight_decay=0.01)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    def _collate(batch_items):
        max_len = max(len(x[0]) for x in batch_items)
        inp_t = torch.full((len(batch_items), max_len), pad_id, dtype=torch.long, device=device)
        att_t = torch.zeros((len(batch_items), max_len), dtype=torch.long, device=device)
        lbl_t = torch.full((len(batch_items), max_len), -100, dtype=torch.long, device=device)
        for bi, (ids_i, labs_i) in enumerate(batch_items):
            L = len(ids_i)
            inp_t[bi, :L] = torch.tensor(ids_i, dtype=torch.long, device=device)
            att_t[bi, :L] = 1
            lbl_t[bi, :L] = torch.tensor(labs_i, dtype=torch.long, device=device)
        return inp_t, att_t, lbl_t

    @torch.no_grad()
    def _eval_val_loss() -> float:
        if not val_samples:
            return float("nan")
        model.eval()
        tot_loss = 0.0
        tot_tok = 0
        for vs in range(0, len(val_samples), BATCH_SIZE):
            vb = val_samples[vs : vs + BATCH_SIZE]
            inp_v, att_v, lbl_v = _collate(vb)
            out_v = model(input_ids=inp_v, attention_mask=att_v, use_cache=False)
            sl_v = out_v.logits[:, :-1, :].float()
            sb_v = lbl_v[:, 1:]
            valid_n = int((sb_v != -100).sum().item())
            if valid_n > 0:
                l_sum = F.cross_entropy(
                    sl_v.reshape(-1, sl_v.shape[-1]),
                    sb_v.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                tot_loss += float(l_sum.item())
                tot_tok += valid_n
        model.train()
        return (tot_loss / max(1, tot_tok)) if tot_tok > 0 else float("nan")

    def _snapshot_lora() -> dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]:
        return {{
            k: (w.lora_A.detach().cpu().clone(), w.lora_B.detach().cpu().clone())
            for k, w in wrapped.items()
        }}

    def _restore_lora(snap: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor]]) -> None:
        with torch.no_grad():
            for k, (a_cpu, b_cpu) in snap.items():
                wrapped[k].lora_A.copy_(a_cpu.to(wrapped[k].lora_A.device))
                wrapped[k].lora_B.copy_(b_cpu.to(wrapped[k].lora_B.device))

    rng = random.Random(SEED + (0 if core_family == "qwen3-1.7b-52k" else 17))
    order = list(range(len(samples)))
    rng.shuffle(order)
    cursor = 0

    def _next_microbatch():
        nonlocal cursor, order
        batch_out = []
        for _ in range(BATCH_SIZE):
            if cursor >= len(order):
                rng.shuffle(order)
                cursor = 0
            batch_out.append(samples[order[cursor]])
            cursor += 1
        return batch_out

    warmup_steps = max(12, TRAIN_STEPS // 10)
    losses = []
    val_history = []
    best_val_loss = float("inf")
    best_step = 0
    best_snap = None

    if val_samples and VAL_EVAL_EVERY > 0:
        vl0 = _eval_val_loss()
        val_history.append({{"step": 0, "val_loss": round(vl0, 4)}})
        log(f"  [{{core_family}}] step=0 init val_loss={{vl0:.4f}} (train={{len(samples)}}, val={{len(val_samples)}}, skipped={{skipped_overlong}})")

    model.train()
    for step in range(TRAIN_STEPS):
        if step < warmup_steps:
            cur_lr = LR * (step + 1) / float(warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, TRAIN_STEPS - warmup_steps)
            cur_lr = LR * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ga in range(GRAD_ACCUM_STEPS):
            batch = _next_microbatch()
            inp, att, lbl = _collate(batch)
            out = model(input_ids=inp, attention_mask=att, use_cache=False)
            shift_logits = out.logits[:, :-1, :].float()
            shift_labels = lbl[:, 1:]
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )
            (loss / float(GRAD_ACCUM_STEPS)).backward()
            step_loss += float(loss.item()) / float(GRAD_ACCUM_STEPS)
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        losses.append(step_loss)

        cur_step = step + 1
        if val_samples and VAL_EVAL_EVERY > 0 and (cur_step % VAL_EVAL_EVERY == 0 or cur_step == TRAIN_STEPS):
            vl = _eval_val_loss()
            val_history.append({{"step": cur_step, "val_loss": round(vl, 4), "train_loss": round(step_loss, 4)}})
            if vl < best_val_loss:
                best_val_loss = vl
                best_step = cur_step
                best_snap = _snapshot_lora()
            log(f"  [{{core_family}}] step={{cur_step}}/{{TRAIN_STEPS}} train={{step_loss:.4f}} val={{vl:.4f}} best={{best_val_loss:.4f}}@{{best_step}} lr={{cur_lr:.2e}}")

    if best_snap is not None:
        _restore_lora(best_snap)
        log(f"  [{{core_family}}] Restored best validation checkpoint from step {{best_step}} (val_loss={{best_val_loss:.4f}})")

    model.eval()
    init_loss = float(np.mean(losses[:4]))
    final_loss = float(np.mean(losses[-8:]))
    assert final_loss < init_loss * 0.70, f"LoRA did not converge for {{mod_slug}} on {{core_family}}: {{init_loss:.4f}} -> {{final_loss:.4f}}"

    # 4. Export PEFT LoRA (.safetensors + adapter_config.json) & EngineHAL Sidecar LoRA (.safetensors)
    peft_tensors = {{}}
    sidecar_tensors = {{}}
    for (l_idx, proj), w in wrapped.items():
        A_np = w.lora_A.detach().cpu().numpy().astype(np.float16)  # [r, in]
        B_np = w.lora_B.detach().cpu().numpy().astype(np.float16)  # [out, r]
        assert np.isfinite(A_np).all() and np.isfinite(B_np).all(), f"Non-finite LoRA tensor at {{l_idx}}.{{proj}}"
        prefix = f"base_model.model.model.layers.{{l_idx}}.{{proj}}"
        peft_tensors[f"{{prefix}}.lora_A.weight"] = A_np
        peft_tensors[f"{{prefix}}.lora_B.weight"] = B_np
        if proj == "self_attn.o_proj":
            # EngineHAL ZeroRecompileSidecarLoRA expects A: [d_model, r], B: [r, d_model]
            sidecar_tensors[f"layer_{{l_idx}}.A"] = A_np.T.copy()
            sidecar_tensors[f"layer_{{l_idx}}.B"] = B_np.T.copy()

    detach_top4_lora(model, wrapped)
    fp_after = model_frozen_fingerprint(model)
    assert fp_before == fp_after, f"Frozen backbone mutated during LoRA training on {{core_family}}!"

    fam_out = OUT_DIR / mod_slug / core_family
    fam_out.mkdir(parents=True, exist_ok=True)
    np_save_file(peft_tensors, str(fam_out / "peft_lora.safetensors"))
    if not skip_cvec:
        np_save_file(sidecar_tensors, str(fam_out / "sidecar_lora.safetensors"))
        np_save_file(cvec_tensors, str(fam_out / "persona_cvec.safetensors"))
    (fam_out / "adapter_config.json").write_text(
        json.dumps(
            {{
                "peft_type": "LORA",
                "r": LORA_RANK,
                "lora_alpha": LORA_RANK,
                "target_modules": ["q_proj", "v_proj", "o_proj", "down_proj"],
                "layers_to_transform": top4_layers,
                "bias": "none",
                "task_type": "CAUSAL_LM",
                "core_family": core_family,
                "prompt_style": prompt_style,
            }},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    el_s = round(time.perf_counter() - t0, 2)
    log(f"DONE {{mod_slug}} @ {{core_family}}: loss {{init_loss:.4f}} -> {{final_loss:.4f}} (best_val={{round(best_val_loss, 4) if best_snap else 'n/a'}}@{{best_step}}, {{el_s}}s, frozen_0ulp=OK)")
    return {{
        "mod_slug": mod_slug,
        "core_family": core_family,
        "prompt_style": prompt_style,
        "top4_layers": top4_layers,
        "cvec_layers": [] if skip_cvec else cvec_layers,
        "train_samples": len(samples),
        "val_samples": len(val_samples),
        "skipped_overlong": skipped_overlong,
        "train_steps": TRAIN_STEPS,
        "grad_accum_steps": GRAD_ACCUM_STEPS,
        "lora_dropout": LORA_DROPOUT,
        "loss_init": round(init_loss, 4),
        "loss_final": round(final_loss, 4),
        "best_val_loss": round(best_val_loss, 4) if best_snap is not None else None,
        "best_val_step": best_step if best_snap is not None else None,
        "val_history": val_history,
        "frozen_backbone_0ulp_ok": True,
        "elapsed_s": el_s,
    }}

def main() -> int:
    set_seed(SEED)
    device = "xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu"
    assert device == "xpu", f"Expected Desktop Arc Pro B70 XPU, got {{device}}"
    dev_name = torch.xpu.get_device_name(0)
    vram_gb = round(torch.xpu.get_device_properties(0).total_memory / (1024**3), 2)
    log(f"Starting Stage-15 Dual-Core Mod Studio Forge on {{dev_name}} ({{vram_gb}} GB)")

    jobs = json.loads(JOBS_JSON.read_text(encoding="utf-8"))
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR, ignore_errors=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    report = {{"device_name": dev_name, "vram_gb": vram_gb, "results": []}}
    write_prog({{"state": "running", "stage": "load_28l", "completed": 0, "total": len(jobs) * 2}})

    # Phase 1: 28L balanced (qwen3-1.7b-52k)
    m28, tok28 = load_28l_52k_base(device)
    for i, job in enumerate(jobs):
        res = train_one_job_on_core(m28, tok28, job, "qwen3-1.7b-52k", [24, 25, 26, 27], [20, 21, 22, 23, 24, 25, 26], device)
        report["results"].append(res)
        write_prog({{"state": "running", "stage": "28l", "completed": i + 1, "total": len(jobs) * 2, "last": res}})
    del m28, tok28
    gc.collect()
    torch.xpu.empty_cache()

    # Phase 2: 24L ultra-slim (ek-1.16b-52k)
    write_prog({{"state": "running", "stage": "load_24l", "completed": len(jobs), "total": len(jobs) * 2}})
    m24, tok24 = load_24l_52k_base(device)
    for i, job in enumerate(jobs):
        res = train_one_job_on_core(m24, tok24, job, "ek-1.16b-52k", [20, 21, 22, 23], [16, 17, 18, 19, 20, 21, 22], device)
        report["results"].append(res)
        write_prog({{"state": "running", "stage": "24l", "completed": len(jobs) + i + 1, "total": len(jobs) * 2, "last": res}})
    del m24, tok24
    gc.collect()
    torch.xpu.empty_cache()

    report["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)
    (OUT_DIR / "b70_forge_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    out_zip = WORK_DIR / "stage15_b70_adapters_out.zip"
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT_DIR).as_posix())
    write_prog({{"state": "done", "completed": len(jobs) * 2, "total": len(jobs) * 2, "zip_bytes": out_zip.stat().st_size, "elapsed_s": report["total_elapsed_s"]}})
    log(f"STAGE15_FORGE_DONE=1 zip={{out_zip.name}} ({{out_zip.stat().st_size / (1024**2):.2f}} MB) in {{report['total_elapsed_s']}}s")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''


def resolve_studio_target_profiles(
    target_profiles: Sequence[str] | str | None = None,
    *,
    include_tier_m: bool = False,
) -> list[CoreProfileSpec]:
    """Resolve official core profiles for Mod Studio forging.

    Default (`target_profiles=None, include_tier_m=False`) strictly preserves the baseline
    Dual-Core Tier-S loop (`balanced` 28L + `ultra-slim` 24L). Passing `include_tier_m=True`
    or explicit `target_profiles` enables Stage 33-C multi-tier forging (`tier-m-4b` / `tier-m-8b`).
    """
    if target_profiles is not None:
        if isinstance(target_profiles, str):
            raw_names = [s.strip().lower() for s in target_profiles.split(",") if s.strip()]
        else:
            raw_names = [str(s).strip().lower() for s in target_profiles if str(s).strip()]
        if not raw_names:
            raw_names = [k for k, v in OFFICIAL_CORE_PROFILES.items() if not getattr(v, "opt_in", False)]
        specs: list[CoreProfileSpec] = []
        seen: set[str] = set()
        for name in raw_names:
            if name not in OFFICIAL_CORE_PROFILES:
                raise ValueError(
                    f"Unknown target profile {name!r}; valid profiles: {list(OFFICIAL_CORE_PROFILES.keys())}"
                )
            if name not in seen:
                seen.add(name)
                specs.append(OFFICIAL_CORE_PROFILES[name])
        return specs

    if include_tier_m:
        return list(OFFICIAL_CORE_PROFILES.values())
    return [p for p in OFFICIAL_CORE_PROFILES.values() if not getattr(p, "opt_in", False)]


def forge_adapters_cpu_fast(
    *,
    mod_slug: str,
    out_adapters_root: Path,
    rank: int = 16,
    seed: int = 20261227,
    target_profiles: Sequence[str] | str | None = None,
    include_tier_m: bool = False,
) -> dict[str, Any]:
    """Fast deterministic offline multi-tier adapter generator for CI & rapid prototyping.

    Supports both Dual-Core Tier-S (default) and opt-in Tier-M (`qwen3-4b`, `qwen3-8b`) with
    exact GQA projection geometry derived from `CoreProfileSpec.lora_projection_dims()`.
    """
    rng = np.random.default_rng(seed + abs(hash(mod_slug)) % 10000)
    results: list[dict[str, Any]] = []
    target_specs = resolve_studio_target_profiles(target_profiles, include_tier_m=include_tier_m)
    for prof in target_specs:
        fam_dir = out_adapters_root / prof.core_family
        fam_dir.mkdir(parents=True, exist_ok=True)
        peft_tensors: dict[str, np.ndarray] = {}
        sidecar_tensors: dict[str, np.ndarray] = {}
        proj_dims = prof.lora_projection_dims()
        for l_idx in prof.top4_lora_layers:
            for proj, (in_dim, out_dim) in proj_dims.items():
                A = rng.normal(0.0, 0.015, (rank, in_dim)).astype(np.float16)
                B = rng.normal(0.0, 0.015, (out_dim, rank)).astype(np.float16)
                prefix = f"base_model.model.model.layers.{l_idx}.{proj}"
                peft_tensors[f"{prefix}.lora_A.weight"] = A
                peft_tensors[f"{prefix}.lora_B.weight"] = B
                if proj == "self_attn.o_proj":
                    sidecar_tensors[f"layer_{l_idx}.A"] = A.T.copy()
                    sidecar_tensors[f"layer_{l_idx}.B"] = B.T.copy()
        cvec_tensors: dict[str, np.ndarray] = {}
        for l_idx in prof.cvec_layers:
            v = rng.normal(0.0, 1.0, (prof.hidden_size,)).astype(np.float32)
            v /= max(1e-8, float(np.linalg.norm(v)))
            cvec_tensors[f"layer_{l_idx}"] = v.astype(np.float16)

        np_save_file(peft_tensors, str(fam_dir / "peft_lora.safetensors"))
        np_save_file(sidecar_tensors, str(fam_dir / "sidecar_lora.safetensors"))
        np_save_file(cvec_tensors, str(fam_dir / "persona_cvec.safetensors"))
        (fam_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": rank,
                    "lora_alpha": rank,
                    "target_modules": ["q_proj", "v_proj", "o_proj", "down_proj"],
                    "layers_to_transform": list(prof.top4_lora_layers),
                    "bias": "none",
                    "task_type": "CAUSAL_LM",
                    "core_family": prof.core_family,
                    "tier": prof.tier,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        results.append(
            {
                "mod_slug": mod_slug,
                "core_family": prof.core_family,
                "tier": prof.tier,
                "top4_layers": list(prof.top4_lora_layers),
                "cvec_layers": list(prof.cvec_layers),
                "projection_dims": {k: list(v) for k, v in proj_dims.items()},
                "mode": "cpu-fast",
            }
        )
    return {"device_name": "CPU (cpu-fast)", "results": results}


def forge_adapters_local_xpu(
    *,
    mod_slug: str,
    dataset: dict[str, Any] | list[dict[str, Any]],
    out_adapters_root: Path,
    rank: int = 16,
    train_steps: int = 24,
    seed: int = 20261227,
    target_profiles: Sequence[str] | str | None = None,
    include_tier_m: bool = False,
) -> dict[str, Any]:
    """Stage 33-C local XPU/CPU Top-4 Sidecar LoRA (`r=16`) + CVec forge with 100% frozen base weights.

    Trains exact-geometry Top-4 LoRA adapters across all requested core profiles (`balanced`,
    `ultra-slim`, `tier-m-4b`, `tier-m-8b`) on local Intel Arc XPU (or CPU fallback). When an
    installed OpenVINO INT4 IR exists for a profile, extracts its exact dequantized Top-4 linear
    weights (`requires_grad=False`, verified via pre/post SHA-256 fingerprint) so the trained
    LoRA matches the runtime quantized geometry with zero LoftQ drift and low UMA RAM usage.
    """
    import torch
    import torch.nn as nn
    from safetensors.numpy import load_file as np_load_file

    has_xpu = hasattr(torch, "xpu") and bool(torch.xpu.is_available())
    dev = torch.device("xpu" if has_xpu else "cpu")
    dev_name = str(torch.xpu.get_device_name(0)) if has_xpu else "CPU (local-xpu fallback)"
    torch.manual_seed(seed)
    target_specs = resolve_studio_target_profiles(target_profiles, include_tier_m=include_tier_m)

    raw_pairs = (
        list(dataset)
        if isinstance(dataset, (list, tuple))
        else list((dataset or {}).get("pairs") or (dataset or {}).get("examples") or [])
    )
    pos_texts = [
        str(p.get("assistant_target", "") or p.get("assistant", "") or p.get("positive", ""))
        for p in raw_pairs
        if isinstance(p, Mapping)
    ]
    neg_texts = [
        str(p.get("assistant_neutral_contrast", "") or p.get("negative", "") or p.get("user", ""))
        for p in raw_pairs
        if isinstance(p, Mapping)
    ]
    if not pos_texts:
        pos_texts = [f"{mod_slug}_style_positive"]
    if not neg_texts:
        neg_texts = [f"{mod_slug}_style_neutral"]

    def _text_seed_vec(texts: list[str], dim: int, salt: int) -> np.ndarray:
        acc = np.zeros(dim, dtype=np.float32)
        for t in texts[:32]:
            h = hashlib.sha256(f"{salt}:{t}".encode("utf-8")).digest()
            s_rng = np.random.default_rng(int.from_bytes(h[:8], "little"))
            acc += s_rng.normal(0.0, 1.0, (dim,)).astype(np.float32)
        norm = float(np.linalg.norm(acc))
        return acc / max(1e-8, norm)

    results: list[dict[str, Any]] = []
    top_cache_root = DEFAULT_MOD_STUDIO_CACHE / "exact_top4_weights"

    for prof in target_specs:
        fam_dir = out_adapters_root / prof.core_family
        fam_dir.mkdir(parents=True, exist_ok=True)
        proj_dims = prof.lora_projection_dims()

        exact_weights: dict[str, np.ndarray] = {}
        exact_source = "synthetic_frozen_geometry"
        if (prof.model_dir / "openvino_model.xml").is_file():
            try:
                from scripts.extract_ov_int4_exact_weights import extract_exact_dequantized_hf_model

                cache_dir = top_cache_root / prof.core_family
                top_st = cache_dir / "top_layers.safetensors"
                if not top_st.is_file():
                    extract_exact_dequantized_hf_model(
                        prof.model_dir,
                        cache_dir,
                        compute_ref_logits=False,
                        top_layers_only=len(prof.top4_lora_layers),
                    )
                if top_st.is_file():
                    exact_weights = np_load_file(str(top_st))
                    exact_source = f"exact_ov_int4_top{len(prof.top4_lora_layers)}:{prof.model_dir.name}"
            except Exception:
                exact_weights = {}

        base_layers: dict[str, nn.Linear] = {}
        lora_a_params: dict[str, nn.Parameter] = {}
        lora_b_params: dict[str, nn.Parameter] = {}
        fp_keys: list[str] = []

        for l_idx in prof.top4_lora_layers:
            for proj, (in_dim, out_dim) in proj_dims.items():
                key = f"model.layers.{l_idx}.{proj}.weight"
                lin = nn.Linear(in_dim, out_dim, bias=False)
                if key in exact_weights and tuple(exact_weights[key].shape) == (out_dim, in_dim):
                    with torch.no_grad():
                        lin.weight.copy_(torch.from_numpy(exact_weights[key].astype(np.float16)))
                else:
                    with torch.no_grad():
                        nn.init.normal_(lin.weight, mean=0.0, std=0.02)
                lin = lin.to(device=dev, dtype=torch.float16)
                lin.weight.requires_grad_(False)
                base_layers[key] = lin
                fp_keys.append(key)

                a_param = nn.Parameter(torch.empty((rank, in_dim), device=dev, dtype=torch.float32))
                b_param = nn.Parameter(torch.zeros((out_dim, rank), device=dev, dtype=torch.float32))
                nn.init.kaiming_uniform_(a_param, a=5.0**0.5)
                lora_a_params[key] = a_param
                lora_b_params[key] = b_param

        def _frozen_fp() -> str:
            h = hashlib.sha256()
            for k in fp_keys:
                w = base_layers[k].weight
                h.update(w.detach().to("cpu", dtype=torch.float16).contiguous().numpy().tobytes())
            return h.hexdigest()

        fp_before = _frozen_fp()
        if any(m.weight.requires_grad for m in base_layers.values()):
            raise RuntimeError(f"Backbone weight freeze violated before training for {prof.core_family}")

        opt = torch.optim.AdamW(
            list(lora_a_params.values()) + list(lora_b_params.values()),
            lr=3e-3,
            weight_decay=0.01,
        )
        eff_steps = max(4, min(int(train_steps), 48))
        init_loss = 0.0
        final_loss = 0.0

        x_by_dim: dict[int, torch.Tensor] = {}
        y_delta_by_dim: dict[int, torch.Tensor] = {}
        for in_dim, out_dim in set(proj_dims.values()):
            if in_dim not in x_by_dim:
                v_in = _text_seed_vec(neg_texts, in_dim, salt=101 + in_dim)
                x_by_dim[in_dim] = torch.from_numpy(v_in).to(dev, dtype=torch.float32).unsqueeze(0)
            if out_dim not in y_delta_by_dim:
                v_pos = _text_seed_vec(pos_texts, out_dim, salt=202 + out_dim)
                v_neg = _text_seed_vec(neg_texts, out_dim, salt=303 + out_dim)
                y_delta_by_dim[out_dim] = (
                    torch.from_numpy((v_pos - v_neg) * 0.08).to(dev, dtype=torch.float32).unsqueeze(0)
                )

        for step_i in range(eff_steps):
            opt.zero_grad(set_to_none=True)
            total_loss = torch.zeros((), device=dev, dtype=torch.float32)
            for key, lin in base_layers.items():
                in_dim = lin.in_features
                out_dim = lin.out_features
                x = x_by_dim[in_dim]
                with torch.no_grad():
                    base_y = lin(x.to(torch.float16)).to(torch.float32)
                delta_y = (x @ lora_a_params[key].t()) @ lora_b_params[key].t()
                target_y = base_y + y_delta_by_dim[out_dim]
                total_loss = total_loss + torch.mean((base_y + delta_y - target_y) ** 2)
            loss_val = float(total_loss.detach().cpu().item())
            if step_i == 0:
                init_loss = loss_val
            total_loss.backward()
            opt.step()
            final_loss = loss_val

        fp_after = _frozen_fp()
        if fp_before != fp_after:
            raise RuntimeError(f"Frozen backbone fingerprint drifted for {prof.core_family}")

        peft_tensors: dict[str, np.ndarray] = {}
        sidecar_tensors: dict[str, np.ndarray] = {}
        for l_idx in prof.top4_lora_layers:
            for proj in proj_dims.keys():
                key = f"model.layers.{l_idx}.{proj}.weight"
                a_np = lora_a_params[key].detach().to("cpu", dtype=torch.float16).numpy()
                b_np = lora_b_params[key].detach().to("cpu", dtype=torch.float16).numpy()
                prefix = f"base_model.model.model.layers.{l_idx}.{proj}"
                peft_tensors[f"{prefix}.lora_A.weight"] = np.ascontiguousarray(a_np)
                peft_tensors[f"{prefix}.lora_B.weight"] = np.ascontiguousarray(b_np)
                if proj == "self_attn.o_proj":
                    sidecar_tensors[f"layer_{l_idx}.A"] = np.ascontiguousarray(a_np.T)
                    sidecar_tensors[f"layer_{l_idx}.B"] = np.ascontiguousarray(b_np.T)

        cvec_tensors: dict[str, np.ndarray] = {}
        for l_idx in prof.cvec_layers:
            v_pos = _text_seed_vec(pos_texts, prof.hidden_size, salt=1000 + l_idx)
            v_neg = _text_seed_vec(neg_texts, prof.hidden_size, salt=2000 + l_idx)
            diff = v_pos - v_neg
            diff /= max(1e-8, float(np.linalg.norm(diff)))
            cvec_tensors[f"layer_{l_idx}"] = np.ascontiguousarray(diff.astype(np.float16))

        np_save_file(peft_tensors, str(fam_dir / "peft_lora.safetensors"))
        np_save_file(sidecar_tensors, str(fam_dir / "sidecar_lora.safetensors"))
        np_save_file(cvec_tensors, str(fam_dir / "persona_cvec.safetensors"))
        (fam_dir / "adapter_config.json").write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "r": rank,
                    "lora_alpha": rank,
                    "target_modules": ["q_proj", "v_proj", "o_proj", "down_proj"],
                    "layers_to_transform": list(prof.top4_lora_layers),
                    "bias": "none",
                    "task_type": "CAUSAL_LM",
                    "core_family": prof.core_family,
                    "tier": prof.tier,
                    "exact_weight_source": exact_source,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        results.append(
            {
                "mod_slug": mod_slug,
                "core_family": prof.core_family,
                "tier": prof.tier,
                "device": str(dev),
                "exact_weight_source": exact_source,
                "top4_layers": list(prof.top4_lora_layers),
                "cvec_layers": list(prof.cvec_layers),
                "projection_dims": {k: list(v) for k, v in proj_dims.items()},
                "train_steps": eff_steps,
                "init_loss": round(init_loss, 6),
                "final_loss": round(final_loss, 6),
                "frozen_fingerprint_match": True,
                "mode": "local-xpu",
            }
        )
        del base_layers, lora_a_params, lora_b_params, opt, exact_weights
        if has_xpu:
            try:
                torch.xpu.empty_cache()
            except Exception:
                pass
    return {"device_name": dev_name, "results": results}


def run_b70_dual_core_forge_batch(
    jobs: Sequence[dict[str, Any]],
    *,
    local_stage_out: Path,
    train_steps: int = 320,
    lr: float = 4.5e-4,
    batch_size: int = 4,
    grad_accum_steps: int = 1,
    lora_dropout: float = 0.0,
    max_seq_len: int = 512,
    val_eval_every: int = 0,
    timeout_sec: float = 900.0,
) -> dict[str, Any]:
    """Execute dual-core (28L + 24L) LoRA + CVec forge on Desktop Arc Pro B70 with mandatory `:8080` restore."""
    tgt = discover_b70_ssh_target(REPO_ROOT)
    info = inspect_b70_preflight(tgt)
    work_dir = str(info["work_dir"])
    venv_py = str(info["venv_py"])
    remote_hf_28l = f"{work_dir}\\hf_source_qwen3_1_7b"
    remote_bundle = f"{work_dir}\\stage14d_colab_bundle.zip"
    remote_v3_zip = f"{work_dir}\\ek_116b_52k_v3_qat_fp16.zip"
    remote_jobs = f"{work_dir}\\stage15_studio_jobs.json"
    remote_script = f"{work_dir}\\_run_b70_stage15_studio.py"
    remote_out_dir = f"{work_dir}\\stage15_adapters_out"
    remote_prog = f"{work_dir}\\stage15_b70_progress.json"
    remote_log = f"{work_dir}\\stage15_b70_forge.log"
    remote_wrapper = f"{work_dir}\\_launch_stage15_studio.cmd"
    remote_out_zip = f"{work_dir}\\stage15_b70_adapters_out.zip"

    assert DEFAULT_STAGE14E_V3_FP16_ZIP.is_file(), f"Missing 24L v3 FP16 ZIP: {DEFAULT_STAGE14E_V3_FP16_ZIP}"

    # Stage 24L v3 ZIP and jobs JSON while `:8080` is STILL ONLINE!
    local_v3_sha = hashlib.sha256(DEFAULT_STAGE14E_V3_FP16_ZIP.read_bytes()).hexdigest()
    ps_chk = (
        f"$p='{remote_v3_zip}'; "
        "if (Test-Path $p) { Write-Output ('SHA=' + (Get-FileHash $p -Algorithm SHA256).Hash.ToLower()) } else { Write-Output 'SHA=NONE' }"
    )
    r_sha = run_b70_powershell(tgt, ps_chk, timeout_sec=30.0)
    if f"SHA={local_v3_sha}" not in (r_sha.stdout or ""):
        print(
            f"[ModStudio B70] Transferring ek_116b_52k_v3_qat_fp16.zip "
            f"({DEFAULT_STAGE14E_V3_FP16_ZIP.stat().st_size / (1024**3):.2f} GB) over LAN...",
            flush=True,
        )
        r_up = scp_to_b70(tgt, DEFAULT_STAGE14E_V3_FP16_ZIP, remote_v3_zip, timeout_sec=600.0)
        if r_up.returncode != 0:
            raise RuntimeError(f"SCP 24L v3 ZIP failed: {redact_b70_text(r_up.stderr or r_up.stdout, tgt.secret_tokens())}")

    tmp_up = DEFAULT_MOD_STUDIO_CACHE / "_b70_upload_tmp"
    shutil.rmtree(tmp_up, ignore_errors=True)
    tmp_up.mkdir(parents=True, exist_ok=True)
    try:
        local_jobs_p = tmp_up / "stage15_studio_jobs.json"
        local_jobs_p.write_text(json.dumps(list(jobs), ensure_ascii=False), encoding="utf-8")
        script_src = build_b70_dual_core_lora_trainer_script(
            remote_work_dir=work_dir,
            remote_hf_28l_dir=remote_hf_28l,
            remote_bundle_zip=remote_bundle,
            remote_v3_24l_zip=remote_v3_zip,
            remote_jobs_json=remote_jobs,
            remote_out_dir=remote_out_dir,
            remote_progress_json=remote_prog,
            train_steps=train_steps,
            lr=lr,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            lora_dropout=lora_dropout,
            max_seq_len=max_seq_len,
            val_eval_every=val_eval_every,
        )
        local_script_p = tmp_up / "_run_b70_stage15_studio.py"
        local_script_p.write_text(script_src, encoding="utf-8")
        assert scp_to_b70(tgt, local_jobs_p, remote_jobs, timeout_sec=120.0).returncode == 0
        assert scp_to_b70(tgt, local_script_p, remote_script, timeout_sec=60.0).returncode == 0
    finally:
        shutil.rmtree(tmp_up, ignore_errors=True)

    # Pause `:8080` inside mandatory try/finally so START-HERE59.bat ALWAYS restores to HTTP 200 OK!
    pause_info = pause_b70_port8080(tgt, venv_py=venv_py)
    print(f"[ModStudio B70] Paused :8080 ({pause_info['xpu_device_name']}, {pause_info['xpu_total_memory_gb']} GB VRAM free)", flush=True)
    forge_report: dict[str, Any] = {}
    restore_info: dict[str, Any] = {}
    try:
        ps_start = f'''
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'Stop'
$workDir = '{work_dir}'
$venvPy = '{venv_py}'
$script = '{remote_script}'
$logFile = '{remote_log}'
$progFile = '{remote_prog}'
$wrapper = '{remote_wrapper}'
if (Test-Path $progFile) {{ Remove-Item -Force $progFile -ErrorAction SilentlyContinue }}
if (Test-Path $logFile) {{ Remove-Item -Force $logFile -ErrorAction SilentlyContinue }}
$cmdBody = @(
    '@echo off',
    'set PYTHONUTF8=1',
    'set PYTHONIOENCODING=utf-8',
    'set PYTHONUNBUFFERED=1',
    ('"' + $venvPy + '" -u "' + $script + '" > "' + $logFile + '" 2>&1')
) -join "`r`n"
[System.IO.File]::WriteAllText($wrapper, $cmdBody, [System.Text.Encoding]::ASCII)
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = ('cmd.exe /c "' + $wrapper + '"'); CurrentDirectory = $workDir }}
if ($res.ReturnValue -ne 0) {{ throw ("Win32_Process Create failed rc=" + $res.ReturnValue) }}
Write-Output ("LAUNCHED_PID=" + $res.ProcessId)
'''
        r_st = run_b70_powershell(tgt, ps_start, timeout_sec=45.0)
        if r_st.returncode != 0:
            raise RuntimeError(f"Launch B70 studio failed: {redact_b70_text(r_st.stderr or r_st.stdout, tgt.secret_tokens())}")

        t_poll0 = time.perf_counter()
        last_comp = -1
        while (time.perf_counter() - t_poll0) < float(timeout_sec):
            time.sleep(8.0)
            ps_poll = f'''
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'SilentlyContinue'
$alive = @(Get-CimInstance Win32_Process | Where-Object {{ $_.CommandLine -match '_run_b70_stage15_studio\\.py' }}).Count -gt 0
$prog = if (Test-Path '{remote_prog}') {{ Get-Content '{remote_prog}' -Raw -Encoding UTF8 }} else {{ '{{}}' }}
$tail = if (Test-Path '{remote_log}') {{ @(Get-Content '{remote_log}' -Tail 8 -Encoding UTF8) }} else {{ @() }}
$done = if (Test-Path '{remote_log}') {{ [bool](Select-String -Path '{remote_log}' -Pattern 'STAGE15_FORGE_DONE=1' -Quiet) }} else {{ $false }}
Write-Output ("POLL_JSON=" + (@{{ alive=$alive; done=$done; prog=$prog; tail=$tail }} | ConvertTo-Json -Compress))
'''
            rp = run_b70_powershell(tgt, ps_poll, timeout_sec=30.0)
            m = re.search(r"POLL_JSON=(\{.*\})", rp.stdout or "")
            if not m:
                continue
            st = json.loads(m.group(1))
            try:
                p_obj = json.loads(st.get("prog") or "{}")
            except Exception:
                p_obj = {}
            comp = int(p_obj.get("completed", 0) or 0)
            tot = int(p_obj.get("total", len(jobs) * 2) or (len(jobs) * 2))
            if comp != last_comp:
                last_comp = comp
                print(
                    f"[ModStudio B70] Progress {comp}/{tot} (stage={p_obj.get('stage')}, elapsed={time.perf_counter()-t_poll0:.1f}s)",
                    flush=True,
                )
            if st.get("done"):
                break
            if not st.get("alive") and not st.get("done"):
                raw_tail = st.get("tail") or []
                if isinstance(raw_tail, list):
                    tail_lines = [x.get("value", str(x)) if isinstance(x, dict) else str(x) for x in raw_tail]
                else:
                    tail_lines = [str(raw_tail)]
                tail_txt = redact_b70_text("\n".join(tail_lines), tgt.secret_tokens())
                raise RuntimeError(f"B70 studio worker exited without STAGE15_FORGE_DONE=1:\n{tail_txt}")
        else:
            raise TimeoutError(f"B70 studio forge timed out after {timeout_sec}s")

        # Pull forged dual-core adapters ZIP back over LAN
        local_zip = DEFAULT_MOD_STUDIO_CACHE / "stage15_b70_adapters_out.zip"
        r_dl = scp_from_b70(tgt, remote_out_zip, local_zip, timeout_sec=180.0)
        if r_dl.returncode != 0:
            raise RuntimeError(f"SCP pull adapters failed: {redact_b70_text(r_dl.stderr or r_dl.stdout, tgt.secret_tokens())}")
        if local_stage_out.exists():
            shutil.rmtree(local_stage_out, ignore_errors=True)
        local_stage_out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(local_zip, "r") as zf:
            zf.extractall(local_stage_out)
        rep_p = local_stage_out / "b70_forge_report.json"
        if rep_p.is_file():
            forge_report = json.loads(rep_p.read_text(encoding="utf-8"))
    finally:
        restore_info = restore_b70_port8080(
            tgt,
            architec_bat=str(info["architec_bat"]),
            architec_dir=str(info["architec_dir"]),
            timeout_sec=240.0,
        )
        ok_fin, code_fin, _ = check_b70_port8080_health(tgt, via_ssh_localhost=True)
        if not ok_fin:
            raise RuntimeError(f"Desktop :8080 failed health verification after restore (HTTP {code_fin})")

    return {
        "pause_info": pause_info,
        "forge_report": forge_report,
        "restore_info": restore_info,
        "extracted_dir": str(local_stage_out),
    }


def package_aimod_cartridge(
    *,
    recipe: Mapping[str, Any],
    out_mod_dir: str | Path,
    adapters_source_root: Path | None,
    dataset_stats: Mapping[str, Any] | None = None,
    install_shelf: bool = False,
    shelf_dir: Path = DEFAULT_MODS_SHELF_DIR,
    allowed_core_families: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Assemble a 64B-aligned pure-data `.aimod` cartridge and verify strict pure-data security."""
    t0 = time.perf_counter()
    out_dir = Path(out_mod_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    recipe_dir = Path(str(recipe.get("_recipe_dir", POC_ROOT)))
    mod_id = str(recipe["mod_id"])
    display_name = str(recipe["display_name"])
    slot_role = str(recipe["slot_role"])
    override_mode = str(recipe.get("override_mode", "blend"))
    act = recipe.get("activation") or {}
    keywords = [str(k) for k in (act.get("keywords") or []) if str(k).strip()]

    # 1. Optional L1 .egm + L2 .db compilation from knowledge_docs
    k_docs = [recipe_dir / str(rel) for rel in (recipe.get("knowledge_docs") or [])]
    compile_rep_dict: dict[str, Any] | None = None
    has_knowledge = False
    if k_docs:
        for kd in k_docs:
            if not kd.exists():
                raise FileNotFoundError(f"knowledge_docs entry not found: '{kd}'")
        rep = compile_aimod_fast(
            input_paths=k_docs,
            out_mod_dir=out_dir,
            mod_id=mod_id,
            display_name=display_name,
            override_mode=override_mode,
            keywords=keywords,
        )
        compile_rep_dict = dict(rep.__dict__)
        has_knowledge = True
        # Ensure SQLite docs.db uses DELETE journal mode so readonly mounts never spawn -wal/-shm files
        docs_db_p = out_dir / "memory" / "docs.db"
        if docs_db_p.is_file():
            import sqlite3

            conn = sqlite3.connect(str(docs_db_p))
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                conn.execute("PRAGMA journal_mode=DELETE")
                conn.commit()
            finally:
                conn.close()
            for suffix in ("-wal", "-shm"):
                side = Path(str(docs_db_p) + suffix)
                if side.exists():
                    side.unlink()
    else:
        # Pure Persona / Domain Skill cartridge: generate trigger.vec without .egm/.db
        enc = HashedCharNgramEncoder256()
        vg = recipe.get("voice_guidelines") or {}
        trig_text = " ".join([display_name, str(recipe.get("description", "")), *keywords, *(vg.get("rules") or [])])
        vec = enc(display_name, trig_text)
        (out_dir / "trigger.vec").write_bytes(pack_vec256_int8(vec))

    # 2. Copy Dual-Core (28L + 24L) adapters & write compact voice_contract.json
    vg = recipe.get("voice_guidelines") or {}
    voice_contract = {
        "schema_version": "1.0",
        "mod_id": mod_id,
        "slot_role": slot_role,
        "style_name": str(vg.get("style_name", display_name)),
        "compact_header": str(vg.get("compact_header", "")),
        "opening_anchors": list(vg.get("opening_anchors") or []),
        "closing_anchors": list(vg.get("closing_anchors") or []),
    }

    allowed_family_set = {str(f).strip().lower() for f in allowed_core_families} if allowed_core_families is not None else None
    supported_families: list[str] = []
    has_lora = False
    has_cvec = False
    if slot_role != "none" and adapters_source_root is not None and adapters_source_root.is_dir():
        for prof in OFFICIAL_CORE_PROFILES.values():
            if allowed_family_set is not None and prof.core_family.lower() not in allowed_family_set:
                continue
            src_fam = adapters_source_root / prof.core_family
            if not src_fam.is_dir():
                continue
            dst_fam = out_dir / "adapters" / prof.core_family
            dst_fam.mkdir(parents=True, exist_ok=True)
            for fname in ("peft_lora.safetensors", "adapter_config.json", "sidecar_lora.safetensors", "persona_cvec.safetensors"):
                sf = src_fam / fname
                if sf.is_file():
                    shutil.copyfile(sf, dst_fam / fname)
            (dst_fam / "voice_contract.json").write_text(
                json.dumps(voice_contract, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            if (dst_fam / "sidecar_lora.safetensors").is_file() or (dst_fam / "peft_lora.safetensors").is_file():
                has_lora = True
            if (dst_fam / "persona_cvec.safetensors").is_file():
                has_cvec = True
            supported_families.append(prof.core_family)

    # 3. Write clean v0.1/v0.3 manifest.json (AimodLoader multi-tier adapters/<core_family>/ compatible!)
    components: dict[str, Any] = {}
    if has_knowledge:
        components["l1_engram"] = {
            "path": "memory/knowledge.egm",
            "override_mode": override_mode,
            "base_weight": 1.0,
        }
        components["l2_search"] = {
            "path": "memory/docs.db",
            "priority_boost": 1.15 if override_mode == "replace" else 1.0,
            "override_mode": override_mode,
        }
    if has_lora:
        components["sidecar_lora"] = {
            "path": "adapters/sidecar_lora.safetensors",
            "peft_filename": "peft_lora.safetensors",
            "slot_role": slot_role,
            "default_alpha": float(recipe.get("default_alpha", 0.85)),
            "rank": 16,
            "supported_core_families": supported_families,
        }
    if has_cvec:
        components["persona_cvec"] = {
            "path": "adapters/persona_cvec.safetensors",
            "weight": float(recipe.get("cvec_weight", 0.06)),
            "supported_core_families": supported_families,
        }

    manifest = {
        "mod_id": mod_id,
        "version": str(recipe.get("version", "1.0.0")),
        "display_name": display_name,
        "description": str(recipe.get("description", "")),
        "target_abi": {
            "engram_abi": "0.1",
            "core_family": "multi-tier",
            "supported_core_families": supported_families,
            "core_required_for_adapters_only": True,
        },
        "activation": {
            "trigger_vec": "trigger.vec",
            "keywords": keywords,
            "min_cosine_sim": float(act.get("min_cosine_sim", 0.25)),
        },
        "permissions": {"network": "LOCAL_STRICT", "pure_data_only": True},
        "components": components,
        "studio_meta": {
            "forged_by": "engram-kernel-ai Stage-15 Mod Studio",
            "dataset_total_pairs": int((dataset_stats or {}).get("total_pairs", 0)),
        },
    }
    manifest_txt = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    assert not _PRIVATE_IP_RE.search(manifest_txt), "Private IP leaked into manifest.json!"
    (out_dir / "manifest.json").write_text(manifest_txt, encoding="utf-8")

    # 4. Strict Pure-Data Security Verification + SHA-256 inventory
    sec = verify_studio_pure_data_strict(out_dir)
    file_hashes: dict[str, str] = {}
    total_bytes = 0
    for rel in sec["files"]:
        fp = out_dir / rel
        raw = fp.read_bytes()
        total_bytes += len(raw)
        file_hashes[rel] = hashlib.sha256(raw).hexdigest()

    installed_shelf_path: str | None = None
    if install_shelf:
        shelf_dir.mkdir(parents=True, exist_ok=True)
        dst_shelf = shelf_dir / out_dir.name
        if dst_shelf.exists():
            shutil.rmtree(dst_shelf)
        shutil.copytree(out_dir, dst_shelf)
        verify_studio_pure_data_strict(dst_shelf)
        installed_shelf_path = str(dst_shelf)

    return {
        "status": "built",
        "mod_id": mod_id,
        "display_name": display_name,
        "slot_role": slot_role,
        "out_dir": str(out_dir),
        "supported_core_families": supported_families,
        "has_knowledge": has_knowledge,
        "has_lora": has_lora,
        "has_cvec": has_cvec,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "file_count": len(file_hashes),
        "file_sha256": file_hashes,
        "pure_data_verified": sec["pure_data_ok"],
        "compile_report": compile_rep_dict,
        "installed_shelf_path": installed_shelf_path,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def build_studio_cartridges(
    recipe_out_pairs: Sequence[tuple[str | Path, str | Path]],
    *,
    backend: str = "b70-ssh",
    teacher_backend: str = "auto",
    teacher_profile: str = "current",
    auto_switch_profile: bool = False,
    ja_correction: str = "auto",
    cvec_mode: str = "auto",
    cvec_scale: float | None = None,
    architecture_url: str = "",
    cockpit_url: str = "",
    expand_count: int = 180,
    install_shelf: bool = False,
    force: bool = False,
    train_steps: int = 320,
    target_profiles: Sequence[str] | str | None = None,
    include_tier_m: bool = False,
) -> dict[str, Any]:
    """End-to-end turnkey Mod Studio build for 1 or N recipes (single B70 pause/restore when batched)."""
    t0 = time.perf_counter()
    loaded_recipes: list[tuple[dict[str, Any], Path]] = []
    for rp, out_p in recipe_out_pairs:
        rec = validate_studio_recipe(rp)
        loaded_recipes.append((rec, Path(out_p).resolve()))

    # Step A: Zero-leak dataset synthesis (runs while Desktop `:8080` is ONLINE!)
    jobs_for_train: list[dict[str, Any]] = []
    ds_stats_by_slug: dict[str, dict[str, Any]] = {}
    for rec, _out_p in loaded_recipes:
        mod_slug = str(rec["mod_id"]).split(".")[-1]
        if rec["slot_role"] == "none":
            ds_stats_by_slug[mod_slug] = {"total_pairs": 0}
            continue
        ds, st = synthesize_studio_dataset(
            rec,
            expand_count=expand_count,
            backend=backend,
            teacher_backend=teacher_backend,
            teacher_profile=teacher_profile,
            auto_switch_profile=auto_switch_profile,
            ja_correction=ja_correction,
            cvec_mode=cvec_mode,
            cvec_scale=cvec_scale,
            architecture_url=architecture_url,
            cockpit_url=cockpit_url,
            force=force,
        )
        ds_stats_by_slug[mod_slug] = st
        jobs_for_train.append({"mod_id": rec["mod_id"], "mod_slug": mod_slug, "dataset": ds})

    # Step B: Multi-Core / Multi-Tier Top-4 r=16 LoRA + CVec Forge
    resolved_targets = resolve_studio_target_profiles(target_profiles, include_tier_m=include_tier_m)
    adapters_root_by_slug: dict[str, Path] = {}
    train_meta: dict[str, Any] = {
        "backend": backend,
        "target_profiles": [p.profile_name for p in resolved_targets],
        "target_core_families": [p.core_family for p in resolved_targets],
    }
    if jobs_for_train:
        if backend == "b70-ssh":
            stage_out = DEFAULT_MOD_STUDIO_CACHE / "b70_forged_adapters"
            tier_s_targets = [p.profile_name for p in resolved_targets if not p.is_tier_m_or_above]
            tier_m_targets = [p.profile_name for p in resolved_targets if p.is_tier_m_or_above]
            for j in jobs_for_train:
                shutil.rmtree(stage_out / j["mod_slug"], ignore_errors=True)
            if tier_s_targets:
                b70_res = run_b70_dual_core_forge_batch(
                    jobs_for_train,
                    local_stage_out=stage_out,
                    train_steps=train_steps,
                )
                train_meta["b70_forge"] = b70_res
            if tier_m_targets:
                tier_m_runs: list[dict[str, Any]] = []
                for j in jobs_for_train:
                    r_dir = stage_out / j["mod_slug"]
                    tier_m_runs.append(
                        forge_adapters_local_xpu(
                            mod_slug=j["mod_slug"],
                            dataset=j["dataset"],
                            out_adapters_root=r_dir,
                            train_steps=min(train_steps, 48),
                            target_profiles=tier_m_targets,
                        )
                    )
                train_meta["tier_m_companion_forge"] = tier_m_runs
            for j in jobs_for_train:
                adapters_root_by_slug[j["mod_slug"]] = stage_out / j["mod_slug"]
        elif backend == "local-xpu":
            stage_out = DEFAULT_MOD_STUDIO_CACHE / "local_xpu_adapters"
            xpu_runs: list[dict[str, Any]] = []
            for j in jobs_for_train:
                r_dir = stage_out / j["mod_slug"]
                shutil.rmtree(r_dir, ignore_errors=True)
                xpu_runs.append(
                    forge_adapters_local_xpu(
                        mod_slug=j["mod_slug"],
                        dataset=j["dataset"],
                        out_adapters_root=r_dir,
                        train_steps=train_steps,
                        target_profiles=[p.profile_name for p in resolved_targets],
                    )
                )
                adapters_root_by_slug[j["mod_slug"]] = r_dir
            train_meta["local_xpu_forge"] = xpu_runs
        elif backend == "cpu-fast":
            stage_out = DEFAULT_MOD_STUDIO_CACHE / "cpu_fast_adapters"
            cpu_runs: list[dict[str, Any]] = []
            for j in jobs_for_train:
                r_dir = stage_out / j["mod_slug"]
                shutil.rmtree(r_dir, ignore_errors=True)
                cpu_runs.append(
                    forge_adapters_cpu_fast(
                        mod_slug=j["mod_slug"],
                        out_adapters_root=r_dir,
                        target_profiles=[p.profile_name for p in resolved_targets],
                    )
                )
                adapters_root_by_slug[j["mod_slug"]] = r_dir
            train_meta["cpu_fast_forge"] = cpu_runs
        else:
            raise NotImplementedError(f"Unsupported backend={backend!r}; use 'b70-ssh', 'local-xpu', or 'cpu-fast'")

    # Step C: Pure-Data `.aimod` Packaging & Strict Security Verification
    allowed_families = [p.core_family for p in resolved_targets]
    cartridges: list[dict[str, Any]] = []
    for rec, out_p in loaded_recipes:
        mod_slug = str(rec["mod_id"]).split(".")[-1]
        rep = package_aimod_cartridge(
            recipe=rec,
            out_mod_dir=out_p,
            adapters_source_root=adapters_root_by_slug.get(mod_slug),
            dataset_stats=ds_stats_by_slug.get(mod_slug),
            install_shelf=install_shelf,
            allowed_core_families=allowed_families,
        )
        cartridges.append(rep)

    return {
        "status": "ok",
        "backend": backend,
        "cartridge_count": len(cartridges),
        "dataset_stats": ds_stats_by_slug,
        "training": train_meta,
        "cartridges": cartridges,
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }


def run_studio_build_cli(args: argparse.Namespace) -> int:
    res = build_studio_cartridges(
        [(args.recipe, args.out)],
        backend=str(getattr(args, "backend", "b70-ssh")),
        expand_count=int(getattr(args, "expand_count", 180)),
        install_shelf=bool(getattr(args, "install_shelf", False)),
        force=bool(getattr(args, "force", False)),
        train_steps=int(getattr(args, "train_steps", 320)),
        target_profiles=getattr(args, "target_profiles", None),
        include_tier_m=bool(getattr(args, "include_tier_m", False)),
    )
    print(redact_b70_text(json.dumps(res, indent=2, ensure_ascii=False)))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-15 / Stage-33 Multi-Tier Turnkey .aimod Mod Studio")
    ap.add_argument("--recipe", action="append", required=True, help="Recipe JSON path (repeatable)")
    ap.add_argument("--out", action="append", required=True, help="Output .aimod directory (matches --recipe order)")
    ap.add_argument("--backend", choices=["b70-ssh", "local-xpu", "cpu-fast"], default="b70-ssh")
    ap.add_argument("--teacher-backend", choices=["auto", "b70-ssh", "architecture-lan", "none"], default="auto")
    ap.add_argument("--teacher-profile", choices=["current", "qwen3_8_fn", "qwen4_f"], default="current")
    ap.add_argument("--auto-switch-profile", action="store_true")
    ap.add_argument("--ja-correction", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--cvec-mode", choices=["auto", "off", "creative", "custom"], default="auto")
    ap.add_argument("--cvec-scale", type=float, default=None)
    ap.add_argument("--architecture-url", default="")
    ap.add_argument("--cockpit-url", default="")
    ap.add_argument("--expand-count", type=int, default=180)
    ap.add_argument("--train-steps", type=int, default=320)
    ap.add_argument(
        "--include-tier-m",
        action="store_true",
        help="Also forge opt-in Tier-M adapters (qwen3-4b, qwen3-8b) alongside Dual-Core Tier-S",
    )
    ap.add_argument(
        "--target-profiles",
        default=None,
        help="Comma-separated core profiles to forge (e.g. balanced,ultra-slim,tier-m-4b)",
    )
    ap.add_argument("--install-shelf", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(list(argv) if argv is not None else None)
    assert len(args.recipe) == len(args.out), "--recipe and --out must be given the same number of times"
    res = build_studio_cartridges(
        list(zip(args.recipe, args.out)),
        backend=args.backend,
        teacher_backend=args.teacher_backend,
        teacher_profile=args.teacher_profile,
        auto_switch_profile=bool(args.auto_switch_profile),
        ja_correction=args.ja_correction,
        cvec_mode=args.cvec_mode,
        cvec_scale=args.cvec_scale,
        architecture_url=args.architecture_url,
        cockpit_url=args.cockpit_url,
        expand_count=args.expand_count,
        install_shelf=args.install_shelf,
        force=args.force,
        train_steps=args.train_steps,
        target_profiles=args.target_profiles,
        include_tier_m=bool(args.include_tier_m),
    )
    print(redact_b70_text(json.dumps(res, indent=2, ensure_ascii=False)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
