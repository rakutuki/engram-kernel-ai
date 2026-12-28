"""Stage-14F Track 14F-2: Zero-Leak General Mental-Math, CS-Mechanism & Multi-Numeric
Synthesis Teacher-KL Corpus + Desktop Arc Pro B70 Balanced `INT4_SYM (g=64)` QAT (`EK-1.16B-52K-v4`).

Fixes the two remaining Stage-14E gate misses with strict zero-benchmark-leakage assertions:
  1. Family 1 (540 samples: 486 train / 54 val): Decomposed mental arithmetic & rate/unit word
     problems (JA & EN) with 100% Python-verified exact answers and 1-line distributive
     decomposition so 24L INT4 computes carries & half/quarter units in working tokens.
  2. Family 2 (450 samples: 405 train / 45 val): Concrete CS & systems standard-library
     mechanism QA (JA & EN) across C++, Rust, Go, Python, Java, TypeScript, C#, OS, DB, and
     Networking, harvested on-policy from the Frozen 28L 52K Teacher on Desktop B70 (bs=32)
     with concrete-mechanism quality filtering.
  3. Family 3 (450 samples: 405 train / 45 val): Distractor-resistant multi-numeric spec
     synthesis prompts asking for 3-4 distinct attributes/numbers amidst adjacent distractors.

Warm-starts from Stage-14D's clean `ek_116b_52k_v2_distilled_fp16.zip` (`embed_tokens` strictly
frozen 0-ULP), combines Stage-14D refreshed corpus + Track 14F-2 (+1,296) with balanced 1:1
natural sampling (NO 2x copy skew), and runs 360 steps of 100%-step `INT4_SYM (g=64)` QAT at
gentle `lr = 2.4e-5 -> 2.4e-6` with strong Teacher-KL anchor (`ALPHA_KL=0.88, ALPHA_CE=0.12`).
Guarantees detached restoration of Desktop `:8080` (`START-HERE59.bat`, HTTP 200 OK) in `finally:`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_a_router.openai_core_adapter import DEFAULT_PERSONA_MODS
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
DEFAULT_STAGE14F_QAT_OUT_DIR = POC_ROOT / ".cache" / "stage14f_qat_out"
DEFAULT_STAGE14F_AUG_CACHE = DEFAULT_STAGE14F_QAT_OUT_DIR / "stage14f_zero_leak_aug_cache.json"

STAGE14F_QAT_OUTPUT_SPEC: dict[str, Any] = {
    "plan_key": "ek116b_v4_balanced_qat",
    "zip_name": "ek_116b_52k_v4_qat_fp16.zip",
    "sha_name": "ek_116b_52k_v4_qat_fp16.sha256",
    "report_name": "qat_balanced_report_ek116b_v4.json",
    "min_zip_bytes": 1_500_000_000,
}

# Exact inference-time system prompts from poc/poc_a_router/hal_core_adapter.py
def _direct_system_prompt(persona_id: str) -> str:
    persona_rule = DEFAULT_PERSONA_MODS[persona_id]
    return (
        "Answer the user's universal math, logic, or general technical question concisely and accurately. "
        "For software/CS mechanism questions, explicitly state the concrete memory, copy/allocation, immutability, or runtime mechanism. "
        "Do NOT emit <think> blocks. "
        f"Follow this voice rule strictly: {persona_rule}"
    )


def _grounded_synth_system_prompt(persona_id: str) -> str:
    persona_rule = DEFAULT_PERSONA_MODS[persona_id]
    return (
        "You are the local Persona Voice layer of engram-kernel-ai. "
        "Answer the user accurately using ONLY the verified facts provided below. "
        "Do NOT echo [USER_QUERY] or [VERIFIED_FACTS] headers. "
        "When [VERIFIED_FACTS] defines custom or counterfactual rules, follow [VERIFIED_FACTS] strictly "
        "without mentioning conflicting real-world defaults. "
        "CRITICAL: Never guess or fill in missing constants, magic headers, error codes, or numbers "
        "from outside [VERIFIED_FACTS]; if a requested value is absent from [VERIFIED_FACTS], "
        "explicitly state that it is not included in the retrieved local facts. "
        "Preserve exact file paths, IP addresses, and <REDACTED_SECRET_n> placeholders from [VERIFIED_FACTS] verbatim. "
        f"Follow this voice rule strictly: {persona_rule}"
    )


# =============================================================================
# 1. Strict Automated Zero-Benchmark-Leakage Guard
# =============================================================================

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_HM_JA_RE = re.compile(r"(\d+)\s*時間\s*(\d+)\s*分")
_HM_EN_RE = re.compile(r"(\d+)\s*hours?\s*(?:and\s*)?(\d+)\s*minutes?", re.IGNORECASE)
_CLOCK_RE = re.compile(r"(\d{1,2}):(\d{2})")

_BANNED_NEAR_MISS_IDENTIFIERS: tuple[str, ...] = (
    "readonlyspan",
    "git commit",
    "fsync",
    "flush()",
    "vertex shader",
    "fragment shader",
    "頂点シェーダ",
    "フラグメントシェーダ",
    "audio mixer",
    "audio バス",
    "fixedupdate",
    "_physicsprocess",
    "telemetry",
    "dispatch",
    "ディスパッチ",
    "コンパクション",
    "netcode",
    "ロールバック",
    "wal モード",
    "チェックポイント",
    "403 forbidden",
    "404 not found",
    "ページテーブル",
    "page table",
)

_BANNED_BENCH_SDK_TOKENS: tuple[str, ...] = (
    "aetherflux",
    "heliosnavfield",
    "orbitallink",
    "nebulacore",
    "hyperlatch",
    "zephyrmesh",
    "solsticeaudio",
    "veloxswarmbuffer",
    "astralore",
    "egm1",
    "slot_size",
    "engramkernelclient",
    "ienginebackend",
    "sidecar lora",
    "tier3piiscrubber",
    "99_user_crystallized",
    "err_afx_",
    "err_orb_",
    "err_cs_",
    "csr_phantom_",
    "reg_hyper_npu_",
    "mmio_chrono_",
    "csr_aether_",
    "reg_orion_",
    "multimeshinstance3d",
    "poisoncase",
    "hook-1",
    "hook-2",
    "pin_engram_to_device",
    "bind_adapters",
    "load_core",
    "engram-kernel-ai",
)


def _norm_for_ngram(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower())


def _char_5grams(text: str) -> set[str]:
    s = _norm_for_ngram(text)
    if len(s) < 5:
        return {s} if s else set()
    return {s[i : i + 5] for i in range(len(s) - 4)}


def _extract_numeric_values(text: str) -> set[float]:
    vals: set[float] = set()
    for m in _NUM_RE.finditer(text or ""):
        try:
            vals.add(round(float(m.group(0)), 4))
        except ValueError:
            pass
    for rx in (_HM_JA_RE, _HM_EN_RE):
        for m in rx.finditer(text or ""):
            h, mn = int(m.group(1)), int(m.group(2))
            vals.add(round(h + mn / 60.0, 4))
            vals.add(round(float(h * 60 + mn), 4))
    clocks = [(int(m.group(1)), int(m.group(2))) for m in _CLOCK_RE.finditer(text or "")]
    if len(clocks) >= 2:
        t0 = clocks[0][0] * 60 + clocks[0][1]
        t1 = clocks[1][0] * 60 + clocks[1][1]
        if t1 > t0:
            vals.add(round(float(t1 - t0), 4))
    return vals


def _ordered_pair(a: float, b: float) -> tuple[float, float]:
    ra, rb = round(float(a), 4), round(float(b), 4)
    return (ra, rb) if ra <= rb else (rb, ra)


def build_benchmark_leak_guard() -> dict[str, Any]:
    """Programmatically load ALL 250 EK-Bench-Mini + Canary-12 + self_specs-8 + Hybrid-12Q prompts."""
    from bench.ek_bench_mini import (
        SELF_SPECS_QUERIES,
        generate_canary_sdk_items,
        generate_ek_bench_mini_250,
    )
    from poc_b_socket.run_stage12_vocab_surgery_52k import _load_existing_stage8_cartridges_verified
    from poc_b_socket.run_stage13_5_pre_lmhead_and_friction import HYBRID_FRICTION_REROUTE_PROBES_12
    from poc_b_socket.run_stage14b_auto_colab_and_npu_cert import STAGE8_RESULTS_DIR

    bench_queries: list[str] = []
    banned_operand_pairs: set[tuple[float, float]] = set()
    banned_sdk_tokens: set[str] = set(_BANNED_BENCH_SDK_TOKENS)
    banned_near_miss: set[str] = set(_BANNED_NEAR_MISS_IDENTIFIERS)

    # Always ban smoke-check pair (12, 13) and known EK-Bench-Mini math pairs even in minimal checkout
    for a, b in (
        (12, 13), (12, 156), (13, 156),
        (60, 2.5), (60, 150), (2.5, 150), (60, 2), (60, 30),
        (19, 6), (19, 114), (6, 114),
        (27, 38), (144, 12), (180, 4), (120, 3), (250, 87),
        (7, 11), (3, 15), (3.25, 195), (12, 34), (2, 6), (9, 4), (9, 36),
    ):
        banned_operand_pairs.add(_ordered_pair(a, b))

    # Self-specs-8
    for item in SELF_SPECS_QUERIES:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            q = str(item[1])
        elif isinstance(item, dict):
            q = str(item.get("query", item.get("question", "")))
        else:
            q = str(getattr(item, "query", getattr(item, "question", "")))
        if q:
            bench_queries.append(q)

    # Canary-12
    for c_item in generate_canary_sdk_items(count=20):
        banned_sdk_tokens.add(c_item.symbol.lower())
        banned_sdk_tokens.add(c_item.error_code.lower())
        bench_queries.append(
            f"AetherFlux3D の `{c_item.symbol}` の戻り値型・必須アライン境界（bytes）・エラーコードを正確に教えてください。"
        )

    # Hybrid-12Q
    for h_item in HYBRID_FRICTION_REROUTE_PROBES_12:
        q = str(h_item.get("query", h_item.get("prompt", "")))
        if q:
            bench_queries.append(q)

    # All 250 EK-Bench-Mini questions when Stage-8 cartridges exist
    ek250_count = 0
    if STAGE8_RESULTS_DIR.exists():
        bundle, _ = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
        qs = generate_ek_bench_mini_250(bundle)
        ek250_count = len(qs)
        for q in qs:
            bench_queries.append(q.question)
            for ft in q.forbidden_tokens:
                if len(ft) >= 5:
                    banned_sdk_tokens.add(ft.lower())
            if q.subcategory in ("3a_math_logic", "4a_triage_and_failsafe"):
                nums = sorted(_extract_numeric_values(q.question))
                # Also include required numeric answers from required_groups
                for grp in q.required_groups:
                    for opt in grp:
                        for v in _extract_numeric_values(str(opt)):
                            if v not in nums:
                                nums.append(v)
                for i in range(len(nums)):
                    for j in range(i + 1, len(nums)):
                        if nums[i] != nums[j]:
                            banned_operand_pairs.add(_ordered_pair(nums[i], nums[j]))
            if q.subcategory == "3a_lexical_near_miss":
                for m in re.finditer(r"`([^`]+)`", q.question):
                    tok = m.group(1).strip().lower()
                    if len(tok) >= 4:
                        banned_near_miss.add(tok)

    bench_5grams = [_char_5grams(q) for q in bench_queries if q]
    return {
        "ek250_count": ek250_count,
        "total_bench_queries": len(bench_queries),
        "bench_queries": bench_queries,
        "bench_5grams": bench_5grams,
        "banned_operand_pairs": banned_operand_pairs,
        "banned_near_miss_identifiers": banned_near_miss,
        "banned_sdk_tokens": banned_sdk_tokens,
    }


def assert_zero_benchmark_leakage(
    records: Sequence[dict[str, Any]],
    *,
    guard: dict[str, Any] | None = None,
    max_jaccard_5gram: float = 0.35,
) -> dict[str, Any]:
    """Verify ZERO benchmark leakage across all generated Track 14F-2 records."""
    g = guard if guard is not None else build_benchmark_leak_guard()
    banned_pairs: set[tuple[float, float]] = g["banned_operand_pairs"]
    banned_nm: set[str] = g["banned_near_miss_identifiers"]
    banned_sdk: set[str] = g["banned_sdk_tokens"]
    bench_5grams: list[set[str]] = g["bench_5grams"]
    bench_queries: list[str] = g["bench_queries"]

    max_seen_jaccard = 0.0
    checked_math_pairs = 0
    for rec in records:
        sid = str(rec.get("sample_id", "?"))
        cat = str(rec.get("category", ""))
        msgs = rec.get("messages", [])
        user_txt = ""
        for m in msgs:
            if m.get("role") == "user":
                user_txt = str(m.get("content", ""))
                break
        # For grounded synthesis, inspect the [USER_QUERY] line separately as well as full user text
        query_only = user_txt
        if "[USER_QUERY]:" in user_txt:
            query_only = user_txt.split("[USER_QUERY]:", 1)[1].split("\n[VERIFIED_FACTS]:", 1)[0].strip()

        low_user = user_txt.lower()
        low_all = " ".join(str(m.get("content", "")) for m in msgs if m.get("role") != "system").lower()

        # 1. Check banned SDK/Canary/self_specs tokens
        for tok in banned_sdk:
            if tok.isascii() and tok.isalpha() and len(tok) <= 8:
                if re.search(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])", low_all):
                    raise AssertionError(f"Zero-leak violation (SDK/spec token {tok!r}) in {sid}: {query_only[:120]}")
            elif tok in low_all:
                raise AssertionError(f"Zero-leak violation (SDK/spec token {tok!r}) in {sid}: {query_only[:120]}")

        # 2. Check banned 3a_lexical_near_miss identifiers (strictly on all user prompts)
        for nm_tok in banned_nm:
            if nm_tok.isascii() and nm_tok.isalnum() and len(nm_tok) <= 6:
                if re.search(rf"(?<![a-z0-9_]){re.escape(nm_tok)}(?![a-z0-9_])", low_user):
                    raise AssertionError(f"Zero-leak violation (near_miss token {nm_tok!r}) in {sid}: {query_only[:120]}")
            elif nm_tok in low_user:
                raise AssertionError(f"Zero-leak violation (near_miss token {nm_tok!r}) in {sid}: {query_only[:120]}")

        # 3. Check banned arithmetic operand pairs on math samples
        if "mental_math" in cat or "math" in cat:
            meta_pairs = rec.get("operand_pairs") or []
            q_nums = sorted(_extract_numeric_values(query_only))
            pairs_to_check = set()
            for a, b in meta_pairs:
                pairs_to_check.add(_ordered_pair(a, b))
            for i in range(len(q_nums)):
                for j in range(i + 1, len(q_nums)):
                    if q_nums[i] != q_nums[j]:
                        pairs_to_check.add(_ordered_pair(q_nums[i], q_nums[j]))
            for p in pairs_to_check:
                checked_math_pairs += 1
                if p in banned_pairs:
                    raise AssertionError(f"Zero-leak violation (banned math operand pair {p}) in {sid}: {query_only}")

        # 4. Check max character 5-gram Jaccard < 0.35 against ALL benchmark queries
        q5 = _char_5grams(query_only)
        if q5:
            for idx, b5 in enumerate(bench_5grams):
                if not b5:
                    continue
                inter = len(q5 & b5)
                if inter == 0:
                    continue
                jac = inter / float(len(q5 | b5))
                if jac > max_seen_jaccard:
                    max_seen_jaccard = jac
                if jac >= max_jaccard_5gram:
                    raise AssertionError(
                        f"Zero-leak violation (5-gram Jaccard={jac:.3f} >= {max_jaccard_5gram}) in {sid}:\n"
                        f"  train: {query_only[:120]}\n"
                        f"  bench: {bench_queries[idx][:120]}"
                    )

    return {
        "total_records_checked": len(records),
        "ek250_bench_count": g["ek250_count"],
        "total_bench_queries_checked": g["total_bench_queries"],
        "banned_operand_pairs_count": len(banned_pairs),
        "banned_near_miss_count": len(banned_nm),
        "checked_math_pairs": checked_math_pairs,
        "max_char_5gram_jaccard": round(max_seen_jaccard, 4),
        "threshold_char_5gram_jaccard": max_jaccard_5gram,
        "zero_leak_passed": True,
    }


# =============================================================================
# 2. Family 1: Decomposed Mental Arithmetic & Rate/Unit Word Problems (540)
# =============================================================================

def _fmt_num(x: Fraction | int | float) -> str:
    if isinstance(x, Fraction):
        if x.denominator == 1:
            return str(x.numerator)
        val = float(x)
        return f"{val:g}"
    if isinstance(x, float):
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{x:g}"
    return str(x)


def _generate_family1_mental_math(
    rng: random.Random,
    banned_pairs: set[tuple[float, float]],
    target_count: int = 540,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen_queries: set[str] = set()

    def _pair_ok(*nums: float) -> bool:
        for i in range(len(nums)):
            for j in range(i + 1, len(nums)):
                if nums[i] != nums[j] and _ordered_pair(nums[i], nums[j]) in banned_pairs:
                    return False
        return True

    def _add_rec(
        sub: str,
        query: str,
        answer: str,
        persona_id: str,
        pairs: list[tuple[float, float]],
        expected_num_str: str = "",
    ) -> bool:
        if query in seen_queries:
            return False
        q_nums = sorted(_extract_numeric_values(query))
        for i in range(len(q_nums)):
            for j in range(i + 1, len(q_nums)):
                if q_nums[i] != q_nums[j] and _ordered_pair(q_nums[i], q_nums[j]) in banned_pairs:
                    return False
        seen_queries.add(query)
        idx = len(records) + 1
        records.append(
            {
                "sample_id": f"f14_math_{sub}_{idx:04d}",
                "category": "stage14f_mental_math_decomposed",
                "sub_category": sub,
                "source": "python_verified_exact_14f",
                "needs_teacher_harvest": False,
                "expected_num_str": expected_num_str,
                "operand_pairs": [[float(a), float(b)] for a, b in pairs],
                "messages": [
                    {"role": "system", "content": _direct_system_prompt(persona_id)},
                    {"role": "user", "content": query},
                    {"role": "assistant", "content": answer},
                ],
            }
        )
        return True

    # 1a. 2-digit x 1-digit carry multiplications (165 samples: JA & EN)
    # Mostly concise direct math prompts (without asking for steps) whose target still emits
    # 1-line distributive decomposition so 24L INT4 always computes carries in working tokens!
    ja_mul_tpls = [
        "{a} × {b} の計算結果を教えてください。",
        "{a} かける {b} の積はいくらになりますか？",
        "{a} と {b} を掛けた値を求めてください。",
        "{a} × {b} の途中計算を1行で示して答えを求めてください。",
    ]
    en_mul_tpls = [
        "Compute {a} times {b} and state the exact integer.",
        "Calculate {a} × {b} accurately.",
        "Find the product of {a} and {b} concisely.",
        "Compute {a} × {b}. Show a quick 1-line breakdown and the exact answer.",
    ]
    cands_2x1 = [(a, b) for a in range(13, 98) if a % 10 != 0 for b in range(3, 10)]
    rng.shuffle(cands_2x1)
    n_2x1 = 0
    for a, b in cands_2x1:
        if n_2x1 >= 165:
            break
        ans = a * b
        if not _pair_ok(a, b, ans):
            continue
        tens = (a // 10) * 10
        ones = a % 10
        p1, p2 = tens * b, ones * b
        if n_2x1 % 2 == 0:
            q = ja_mul_tpls[n_2x1 % len(ja_mul_tpls)].format(a=a, b=b)
            persona = "ja_natural_default" if n_2x1 % 4 == 0 else "concise_tech_ja"
            a_txt = f"{a} × {b} = ({tens} × {b}) + ({ones} × {b}) = {p1} + {p2} = {ans} です。"
        else:
            q = en_mul_tpls[n_2x1 % len(en_mul_tpls)].format(a=a, b=b)
            # Mix ja_natural_default (runtime default persona even on EN queries!) and english_code_raw
            persona = "ja_natural_default" if n_2x1 % 3 != 0 else "english_code_raw"
            a_txt = f"{a} × {b} = ({tens} × {b}) + ({ones} × {b}) = {p1} + {p2} = {ans}."
        if _add_rec("mul_2x1_carry", q, a_txt, persona, [(a, b), (a, ans), (b, ans)], expected_num_str=str(ans)):
            n_2x1 += 1

    # 1b. Rate x fractional time/duration word problems (165 samples: JA & EN)
    # Covers km/h x X時間30分/15分/45分, MB/s x X分15秒/30秒, W x X.5時間, L/min x X分30秒, 個/時 x X時間30分
    frac_specs = [
        # (whole_h, rem_m, dec_str, frac_val)
        (1, 30, "1.5", Fraction(3, 2)),
        (2, 30, "2.5", Fraction(5, 2)),
        (3, 30, "3.5", Fraction(7, 2)),
        (4, 30, "4.5", Fraction(9, 2)),
        (1, 15, "1.25", Fraction(5, 4)),
        (2, 15, "2.25", Fraction(9, 4)),
        (3, 15, "3.25", Fraction(13, 4)),
        (1, 45, "1.75", Fraction(7, 4)),
        (2, 45, "2.75", Fraction(11, 4)),
    ]
    rate_speeds = [16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64, 68, 72, 76, 80, 84, 88, 92, 96, 100, 120]
    rate_combos = [(r, fs) for r in rate_speeds for fs in frac_specs]
    rng.shuffle(rate_combos)
    n_rate = 0
    for r, (wh, rm, dec_s, fv) in rate_combos:
        if n_rate >= 165:
            break
        ans_f = Fraction(r) * fv
        if ans_f.denominator != 1:
            continue
        ans_i = ans_f.numerator
        dec_f = float(fv)
        if not _pair_ok(r, dec_f, ans_i, wh, rm):
            continue
        whole_part = r * wh
        frac_part = ans_i - whole_part
        frac_dec = _fmt_num(fv - wh)
        variant = n_rate % 5
        if variant == 0:
            q = f"毎時{r}kmのペースで{wh}時間{rm}分移動すると、進む距離は合計何kmですか？"
            a_txt = f"{r}km/h × {wh}時間{rm}分 ({dec_s}時間) = ({r} × {wh}) + ({r} × {frac_dec}) = {whole_part} + {frac_part} = {ans_i}km です。"
            persona = "ja_natural_default"
        elif variant == 1:
            q = f"1分あたり{r}リットル給水するポンプを{wh}分{rm}秒動かすと、合計何リットル給水できますか？"
            a_txt = f"{r}L/分 × {wh}分{rm}秒 ({dec_s}分) = ({r} × {wh}) + ({r} × {frac_dec}) = {whole_part} + {frac_part} = {ans_i}リットルです。"
            persona = "concise_tech_ja"
        elif variant == 2:
            q = f"転送速度{r}MB/分で{wh}分{rm}秒間データを送ると、総転送量は何MBになりますか？"
            a_txt = f"{r}MB/分 × {dec_s}分 = ({r} × {wh}) + ({r} × {frac_dec}) = {whole_part} + {frac_part} = {ans_i}MB です。"
            persona = "concise_tech_ja"
        elif variant == 3:
            q = f"消費電力{r}Wの機器を{wh}時間{rm}分（{dec_s}時間）稼働させた場合の電力量は何Whですか？"
            a_txt = f"{r}W × {dec_s}時間 = ({r} × {wh}) + ({r} × {frac_dec}) = {whole_part} + {frac_part} = {ans_i}Wh です。"
            persona = "ja_natural_default"
        else:
            q = f"A cyclist rides at {r} km/h for {wh} hours and {rm} minutes. How many km do they cover in total?"
            a_txt = f"{r} km/h × {dec_s} h = ({r} × {wh}) + ({r} × {frac_dec}) = {whole_part} + {frac_part} = {ans_i} km."
            persona = "ja_natural_default" if n_rate % 2 == 0 else "english_code_raw"
        if _add_rec("rate_fractional_time", q, a_txt, persona, [(r, dec_f), (r, ans_i), (dec_f, ans_i)], expected_num_str=str(ans_i)):
            n_rate += 1

    # 1c. 2-digit x 2-digit multiplications (80 samples: JA & EN)
    cands_2x2 = [(a, b) for a in range(11, 35) if a % 10 != 0 for b in range(11, 29) if b % 10 != 0 and a != b]
    rng.shuffle(cands_2x2)
    n_2x2 = 0
    for a, b in cands_2x2:
        if n_2x2 >= 80:
            break
        ans = a * b
        if not _pair_ok(a, b, ans):
            continue
        b_tens = (b // 10) * 10
        b_ones = b % 10
        p1, p2 = a * b_tens, a * b_ones
        if n_2x2 % 2 == 0:
            q = f"{a} × {b} を分解して正確に計算してください。"
            a_txt = f"分解して計算します: ({a} × {b_tens}) + ({a} × {b_ones}) = {p1} + {p2} = {ans} です。"
            persona = "ja_natural_default"
        else:
            q = f"Multiply {a} by {b} and state the exact integer."
            a_txt = f"Step-by-step: ({a} × {b_tens}) + ({a} × {b_ones}) = {p1} + {p2} = {ans}."
            persona = "ja_natural_default" if n_2x2 % 3 != 0 else "english_code_raw"
        if _add_rec("mul_2x2_distributive", q, a_txt, persona, [(a, b), (a, ans), (b, ans)], expected_num_str=str(ans)):
            n_2x2 += 1

    # 1d. Borrow subtraction, exact division, multi-item totals, percentage, elapsed minutes (130 samples)
    n_mixed = 0
    # Subtraction with borrow (35)
    sub_cands = [(a, b) for a in range(130, 620, 7) for b in range(34, 149, 5) if (a % 10) < (b % 10)]
    rng.shuffle(sub_cands)
    c_sub = 0
    for a, b in sub_cands:
        if c_sub >= 35:
            break
        ans = a - b
        if not _pair_ok(a, b, ans):
            continue
        bt = (b // 10) * 10
        bo = b % 10
        mid = a - bt
        if c_sub % 2 == 0:
            q = f"{a} から {b} を引くといくつになりますか？正確な数値で答えてください。"
            a_txt = f"{a} - {b} = ({a} - {bt}) - {bo} = {mid} - {bo} = {ans} です。"
            persona = "ja_natural_default"
        else:
            q = f"Compute {a} minus {b} accurately."
            a_txt = f"{a} - {b} = ({a} - {bt}) - {bo} = {mid} - {bo} = {ans}."
            persona = "ja_natural_default" if c_sub % 3 != 0 else "english_code_raw"
        if _add_rec("sub_borrow", q, a_txt, persona, [(a, b), (a, ans), (b, ans)], expected_num_str=str(ans)):
            c_sub += 1
            n_mixed += 1

    # Division & remainder (35)
    div_cands = [(d * qv + rem, d, qv, rem) for d in range(6, 19) for qv in range(7, 25) for rem in (0, 0, 1, 2, 3) if rem < d]
    rng.shuffle(div_cands)
    c_div = 0
    for n_val, d, qv, rem in div_cands:
        if c_div >= 35:
            break
        if not _pair_ok(n_val, d, qv):
            continue
        if rem == 0:
            if c_div % 2 == 0:
                q = f"{n_val} を {d} で割った商を正確に答えてください。"
                a_txt = f"{n_val} ÷ {d} = {qv}（検算: {d} × {qv} = {n_val}）です。"
                persona = "concise_tech_ja"
            else:
                q = f"Divide {n_val} by {d}. What is the exact quotient?"
                a_txt = f"{n_val} ÷ {d} = {qv} (check: {d} × {qv} = {n_val})."
                persona = "english_code_raw"
        else:
            q = f"{n_val} を {d} で割ったときの商と余りを正確に求めてください。"
            a_txt = f"{d} × {qv} = {d * qv} より、商は {qv}、余りは {n_val} - {d * qv} = {rem} です。"
            persona = "ja_natural_default"
        if _add_rec("div_exact_rem", q, a_txt, persona, [(n_val, d), (n_val, qv), (d, qv)], expected_num_str=str(qv)):
            c_div += 1
            n_mixed += 1

    # Percentage / discount / ratio (30)
    pct_cands = [(base, pct) for base in range(120, 960, 20) for pct in (15, 20, 25, 30, 35, 40, 60, 75)]
    rng.shuffle(pct_cands)
    c_pct = 0
    for base, pct in pct_cands:
        if c_pct >= 30:
            break
        if (base * pct) % 100 != 0:
            continue
        part = (base * pct) // 100
        if not _pair_ok(base, pct, part):
            continue
        if c_pct % 2 == 0:
            q = f"{base} の {pct}% はいくつですか？計算手順と正確な数値を答えてください。"
            a_txt = f"{base} × ({pct} / 100) = {base // 10} × {pct / 10:g} = {part} です。"
            persona = "ja_natural_default"
        else:
            q = f"What is {pct}% of {base}? Reply with the exact value."
            a_txt = f"{base} × {pct}% = {base} × {pct / 100:g} = {part}."
            persona = "english_code_raw"
        if _add_rec("percentage_ratio", q, a_txt, persona, [(base, pct), (base, part)], expected_num_str=str(part)):
            c_pct += 1
            n_mixed += 1

    # Multi-item sum & duration minutes (fill remaining up to target_count)
    shop_items = [
        ("ノート", "ペン"), ("パン", "牛乳"), ("電池", "ケーブル"), ("お茶", "おにぎり"),
        ("ファイル", "クリップ"), ("コーヒー", "クッキー"), ("切手", "封筒"),
    ]
    c_shop = 0
    while len(records) < target_count:
        p1 = rng.choice([110, 130, 140, 150, 160, 170, 190, 210, 220, 240, 260])
        q1 = rng.choice([2, 3, 4, 5, 6])
        p2 = rng.choice([70, 80, 90, 110, 130, 150])
        q2 = rng.choice([2, 3, 4, 5])
        s1, s2 = p1 * q1, p2 * q2
        tot = s1 + s2
        if not _pair_ok(p1, q1, p2, q2, tot):
            continue
        it1, it2 = shop_items[c_shop % len(shop_items)]
        q = f"単価{p1}円の{it1}を{q1}点、単価{p2}円の{it2}を{q2}点購入しました。支払総額は何円ですか？"
        a_txt = f"({p1} × {q1}) + ({p2} × {q2}) = {s1} + {s2} = {tot}円です。"
        persona = "ja_natural_default" if c_shop % 2 == 0 else "concise_tech_ja"
        if _add_rec("multi_item_sum", q, a_txt, persona, [(p1, q1), (p2, q2), (s1, s2)], expected_num_str=str(tot)):
            c_shop += 1

    assert len(records) == target_count, f"Family 1 expected {target_count}, got {len(records)}"
    return records


# =============================================================================
# 3. Family 2: Concrete CS & Systems Standard-Library Mechanism QA (450)
#    (Zero overlap with EK-Bench-Mini 3a_lexical_near_miss identifiers!)
# =============================================================================

# 150 distinct CS/systems mechanism topics with concise verified concrete fallback explanations.
# At B70 runtime, the Frozen 28L 52K Teacher generates on-policy answers (bs=32) and the filter
# keeps teacher outputs that are concrete (>= 45 chars + mechanism keywords), falling back to
# the curated concrete explanation only if the teacher emits a vague/short answer.
_CS_MECHANISM_TOPICS: list[tuple[str, str, str, str]] = [
    # (topic_id, ja_question, en_question, concrete_ja_fallback)
    ("cpp_string_view", "C++ で `std::string_view` を関数引数に使う主なメリットは何ですか？",
     "What is the main advantage of passing `std::string_view` instead of `const std::string&` in C++?",
     "`std::string_view` はポインタと長さのみを保持する非所有の読み取り専用ビューであり、文字列リテラルや部分文字列を受け取る際にヒープ割り当て（allocation）や文字データのコピーを発生させずゼロコピーで参照できる点が利点です。"),
    ("cpp_span_const", "C++20 の `std::span<const uint8_t>` で連続配列の一部を渡す利点は何ですか？",
     "Why is `std::span<const uint8_t>` useful when passing a subrange of a byte buffer in C++20?",
     "`std::span<const uint8_t>` は元バッファのポインタと要素数だけを持つ軽量な読み取り専用ビューのため、配列スライス時にヒープコピーやメモリ再割り当てを行わず安全に境界サイズ付きで参照できます。"),
    ("rust_u8_slice", "Rust でバイナリバッファの一部を `&[u8]` スライス借用で扱う利点は何ですか？",
     "What are the core benefits of borrowing a buffer subsection as `&[u8]` in Rust?",
     "`&[u8]` は元データの所有権を移さずポインタと長さのファットポインタで読み取り専用参照するため、ヒープへの複製（コピー）や追加のメモリ割り当てゼロで境界チェック付きの安全なアクセスを実現します。"),
    ("rust_cow_str", "Rust の `Cow<'_, str>` を使うことでメモリ効率が上がる仕組みを説明してください。",
     "How does Rust's `Cow<'_, str>` improve memory efficiency during string processing?",
     "`Cow<'_, str>`（Clone-on-Write）は変換が不要な場合は借用参照（`Borrowed`）のままゼロコピーで返し、変更が必要なときだけ初めてヒープ割り当て（`Owned`）を行うため不要なコピーとアロケーションを省けます。"),
    ("py_memoryview", "Python で大きな `bytes` や `bytearray` をスライスする際に `memoryview` を使う利点は何ですか？",
     "Why use `memoryview` instead of normal slicing on large `bytes` or `bytearray` objects in Python?",
     "通常のスライスは新しいバイト列をヒープにコピーしますが、`memoryview` はバッファプロトコル経由で元メモリ領域を直接参照するため、データ複製や追加メモリ割り当てなし（ゼロコピー）で部分範囲を操作できます。"),
    ("go_slice_header", "Go のスライスが軽量に部分配列を扱える内部構造上の理由は何ですか？",
     "Why is slicing a Go slice O(1) without copying the underlying elements?",
     "Go のスライスは実体配列へのポインタ・長さ（len）・容量（cap）の3ワードヘッダのみで構成されるため、部分スライス作成時はヘッダ値だけを書き換え、基底配列のメモリコピーや再割り当てを伴わず O(1) で参照を共有します。"),
    ("cs_array_segment", "C# で配列の一部分を `ArraySegment<byte>` として渡す利点は何ですか？",
     "What benefit does `ArraySegment<byte>` provide when passing a slice of an array in C#?",
     "`ArraySegment<byte>` は元の配列参照・開始オフセット・要素数を値型構造体で保持するため、部分配列を切り出す際に新しい配列のヒープ割り当て（GC負荷）やデータコピーを避けられます。"),
    ("cs_memory_t", "C# で非同期メソッド（`async`/`await`）間でバッファの一部を扱う際に `Memory<T>` を使う理由は何ですか？",
     "Why is `Memory<T>` used instead of stack-only slice types across `async`/`await` boundaries in C#?",
     "`Memory<T>` は非同期状態マシンのフィールドとしてヒープに保持でき、元バッファの部分範囲をコピーや再割り当てなしで安全に受け渡せるため、I/O パイプラインでの GC 負荷を抑えられます。"),
    ("cs_array_pool", "C# の `ArrayPool<byte>.Shared` を一時バッファに利用する主な目的は何ですか？",
     "What is the primary purpose of renting temporary buffers from `ArrayPool<byte>.Shared` in C#?",
     "高頻度に作成・破棄される大きなバイト配列をプールから再利用することで、ヒープへの新規割り当て（特に LOH 割り当て）とガベージコレクション（GC）の停止頻度を大幅に削減できます。"),
    ("java_bytebuffer_slice", "Java NIO の `ByteBuffer.slice()` が I/O 処理で高速な理由は何ですか？",
     "Why is `ByteBuffer.slice()` efficient for parsing binary frames in Java NIO?",
     "`ByteBuffer.slice()` は元のバッファと同じ基底メモリ配列（またはダイレクトメモリ）を共有し、位置・上限のビュー情報だけを生成するため、バイト列のコピーや追加メモリ割り当てなしでフレーム分割できます。"),
    ("node_buffer_subarray", "Node.js の `Buffer.subarray()` が元の `Buffer` に対して行う処理の特徴は何ですか？",
     "How does Node.js `Buffer.subarray()` differ from copying a buffer?",
     "`Buffer.subarray()` は元 `Buffer` と同じ `ArrayBuffer` メモリ領域を指す新しいビューを返すだけでバイトデータのコピーを行わないため、メモリ割り当てを最小限に抑えつつ高速に部分切り出しできます。"),
    ("linux_sendfile", "Linux の `sendfile()` システムコールがファイル送信を高速化する仕組みは何ですか？",
     "How does Linux `sendfile()` accelerate file-to-socket data transfer?",
     "ファイルデータをユーザー空間のバッファへ往復コピーせず、カーネル空間のページキャッシュからソケットバッファへ直接転送（ゼロコピー）することで、CPU 負荷とコンテキストスイッチ回数を削減します。"),
    ("posix_mmap_ipc", "POSIX の `mmap()` でファイルをメモリ空間にマップして読み取る利点は何ですか？",
     "What is the advantage of reading large read-only files via POSIX `mmap()`?",
     "カーネルのページキャッシュをプロセスの仮想アドレス空間へ直接マッピングするため、`read()` によるユーザー空間へのメモリコピーを省け、必要なページだけをオンデマンドで読み込めます。"),
    ("cow_fork", "Unix 系 OS の `fork()` で Copy-on-Write（CoW）が使われる理由は何ですか？",
     "Why do Unix-like operating systems implement `fork()` with Copy-on-Write (CoW)?",
     "子プロセス生成直後に親の全物理メモリを即座に複製せず、読み取り専用として共有しておき書き込みが発生したページだけを複製することで、プロセス生成の遅延とメモリ消費を劇的に減らせます。"),
    ("cpp_raii", "C++ の RAII（Resource Acquisition Is Initialization）パターンがリソースリークを防ぐ仕組みは何ですか？",
     "How does RAII in C++ prevent memory and file-handle leaks?",
     "メモリやファイルハンドルなどのリソース所有権をスタック上のオブジェクト寿命に結び付け、スコープ脱出や例外送出時にデストラクタが確実に解放処理を実行するため、解放漏れを防げます。"),
    ("cpp_move_semantics", "C++ のムーブセマンティクス（`std::move`）がパフォーマンスを向上させる理由は何ですか？",
     "How does C++ move semantics (`std::move`) improve performance for container objects?",
     "ヒープ上のバッファ要素を丸ごとディープコピーする代わりに、内部ポインタとサイズ情報の所有権を O(1) で移譲して元オブジェクトを空にするため、メモリ割り当てとコピーコストを排除できます。"),
    ("rust_borrow_checker", "Rust の所有権とボローチェッカーがデータ競合を防げる理由は何ですか？",
     "How do Rust's ownership and borrow checker rules prevent data races at compile time?",
     "同一データに対して「複数の不変参照（`&T`）」または「単一の可変参照（`&mut T`）」のいずれか一方しか同時に存在できないことをコンパイル時に静的に検証するため、実行時オーバーヘッドなしでデータ競合を防ぎます。"),
    ("cs_struct_vs_class", "C# で小さな不変データに `class` ではなく `readonly struct` を使う利点は何ですか？",
     "Why prefer a `readonly struct` over a `class` for small immutable data in C#?",
     "`readonly struct` は値型としてスタックや配列内にインライン配置されるため、ヒープ割り当てと GC 負荷を避けられ、さらに不変保証により防御的コピー（defensive copy）も発生せずキャッシュ局所性が高まります。"),
    ("cs_stackalloc", "C# の `stackalloc` で小容量の一時バッファを確保する利点と注意点は何ですか？",
     "What are the benefit and risk of using `stackalloc` for small temporary buffers in C#?",
     "ヒープではなくコールスタック上に即座にメモリを確保してスコープ終了時に自動回収されるため GC 割り当てがゼロになりますが、サイズが大きすぎるとスタックオーバーフローを起こす点に注意が必要です。"),
    ("arena_allocator", "ゲームやコンパイラでアリーナ（バンプ）アロケータを使う主な利点は何ですか？",
     "Why do compilers and game engines use arena (bump) allocators?",
     "事前確保した連続メモリ領域のポインタを進めるだけで O(1) の高速割り当てができ、フェーズ終了時に個別解放せず領域全体を一括リセットできるため、断片化と `malloc`/`free` のオーバーヘッドを排除できます。"),
    ("ring_buffer", "リングバッファ（循環バッファ）がストリーミングやプロデューサ・コンシューマ処理に適する理由は何ですか？",
     "Why is a ring buffer well suited for streaming and producer-consumer queues?",
     "固定長の連続配列を先頭・末尾インデックスの剰余演算で循環再利用するため、追加のヒープ割り当てや要素シフト（メモリコピー）なしで O(1) の読み書きと高い CPU キャッシュ効率を維持できます。"),
    ("false_sharing", "マルチスレッド処理におけるキャッシュラインの False Sharing（偽共有）とは何ですか？",
     "What is cache-line false sharing in multithreaded programs, and how is it avoided?",
     "異なるスレッドが独立した変数を更新していても、それらが同じ CPU キャッシュライン（通常 64 バイト）に同居するとキャッシュ無効化（MESI 同期）が頻発して性能が低下する現象で、パディングやアラインメント（`alignas(64)`）で分離して防ぎます。"),
    ("soa_vs_aos", "大量エンティティ処理で AoS より SoA（Structure of Arrays）が高速になりやすい理由は何ですか？",
     "Why does Structure of Arrays (SoA) often outperform Array of Structures (AoS) in data-oriented loops?",
     "SoA は同じフィールドをメモリ上に連続配置するため、ループで必要な属性だけをキャッシュラインに無駄なく載せられ、SIMD ベクトル命令による並列演算も適用しやすくなります。"),
    ("string_interning", "文字列インターニング（String Interning）の仕組みと利点は何ですか？",
     "How does string interning save memory and speed up equality checks?",
     "同一内容の不変文字列を単一のヒープインスタンスとしてプールに共有することで重複メモリ消費を抑え、文字列比較を全文字走査ではなくポインタ（参照）一致比較 O(1) で行えるようにします。"),
    ("slab_allocator", "カーネルや高頻度オブジェクト管理でスラブアロケータが使われる理由は何ですか？",
     "Why do OS kernels use slab allocators for frequently allocated fixed-size objects?",
     "同一サイズのオブジェクト専用キャッシュ領域を事前分割して再利用することで、外部断片化を防ぎ、オブジェクト初期化コストとメモリ確保遅延を大幅に抑えられるためです。"),
    ("mutex_vs_spinlock", "Mutex（ブロッキングロック）とスピンロックの使い分け基準は何ですか？",
     "When should a spinlock be preferred over a blocking mutex, and vice versa?",
     "スピンロックはスレッドをスリープさせずビジーループで待機するため、極めて短いクリティカルセクションではコンテキストスイッチのコストを避けられますが、待機が長い場合は CPU を浪費するため Mutex を使います。"),
    ("rwlock_benefit", "読み取りが多い共有データで通常の Mutex より Read-Write Lock（`RwLock`）が有利な理由は何ですか？",
     "Why can a Read-Write Lock (`RwLock`) improve throughput over a Mutex on read-heavy workloads?",
     "書き込みが発生していない間は複数の読み取りスレッドが同時に共有ロックを取得して並列実行できるため、読み取り中心の負荷でロック競合を大きく緩和できます。"),
    ("cas_lockfree", "CAS（Compare-And-Swap）命令がロックフリーアルゴリズムの基盤になる理由は何ですか？",
     "Why is Compare-And-Swap (CAS) the core primitive for lock-free data structures?",
     "CAS は「期待値と一致したときだけ新値へ書き換える」操作を CPU の単一アトミック命令で実行するため、OS ロックを使わずに複数スレッド間の競合検出と安全なリトライを実現できます。"),
    ("acquire_release", "アトミック操作の Acquire-Release メモリオーダリングが保証する内容は何ですか？",
     "What does acquire-release memory ordering guarantee between producer and consumer threads?",
     "Release ストア以前のすべてのメモリ書き込みが、対応する Acquire ロード以降の読み取りから確実に可視になる（happens-before 関係）ことを保証し、完全な逐次一貫性より低いオーバーヘッドで安全に同期できます。"),
    ("work_stealing", "ワークスティーリング型スレッドプールが負荷分散に優れる仕組みは何ですか？",
     "How does a work-stealing thread pool balance uneven task workloads efficiently?",
     "各ワーカースレッドが自身のローカルデック（両端キュー）から LIFO でタスクを処理してキャッシュ局所性を保ち、空になったワーカーだけが他ワーカーのキュー末尾からタスクを盗むため、グローバルキュー競合を最小化できます。"),
    ("bounded_channel_bp", "非同期パイプラインで無制限キューではなく有界チャネル（Bounded Channel）を使う理由は何ですか？",
     "Why use a bounded channel instead of an unbounded queue between producer and consumer tasks?",
     "容量上限に達した時点で送信側を待機させるバックプレッシャが機能するため、消費が追いつかない状況でもメモリ無制限膨張（OOM）を防ぎシステムを安定させられます。"),
    ("epoll_edge_level", "Linux `epoll` のレベルトリガ（LT）とエッジトリガ（ET）の違いは何ですか？",
     "What is the difference between level-triggered and edge-triggered modes in Linux `epoll`?",
     "LT はバッファに読み取り可能データが残っている限り何度でも通知しますが、ET は状態変化の瞬間だけ通知するため、非ブロッキング I/O で `EAGAIN` まで読み切る必要がある代わりにイベント通知回数を削減できます。"),
    ("futex_fastpath", "Linux の `futex` が競合のないロック取得を高速化できる理由は何ですか？",
     "Why is acquiring an uncontended Linux `futex`-based lock so fast?",
     "ロック競合がない通常パスではユーザー空間のアトミック命令だけで完了し、カーネルへのシステムコール呼び出しやコンテキストスイッチを一切行わないためです。"),
    ("thread_local_tls", "スレッドローカルストレージ（TLS）を使うと並列処理のボトルネックが減る理由は何ですか？",
     "How does thread-local storage (TLS) reduce contention in multithreaded code?",
     "各スレッドが独立した変数インスタンスを所有するため、共有状態に対するロックやアトミック同期を行わずにカウンタや一時バッファを更新でき、キャッシュライン競合も防げます。"),
    ("btree_vs_lsm", "データベースのインデックス構造における B+Tree と LSM-Tree のトレードオフは何ですか？",
     "What is the core read/write trade-off between B+Tree and LSM-Tree storage engines?",
     "B+Tree はページ単位のインプレース更新で範囲検索・読み取り性能が安定する一方、ランダム書き込みが多くなります。LSM-Tree はメモリと追記ログへのシーケンシャル書き込みで高スループットな書き込みを実現する代わりに、読み取り時に複数レベルの探索とバックグラウンド統合（マージ）コストが生じます。"),
    ("mvcc_isolation", "リレーショナル DB の MVCC（多版同時実行制御）が読み書きの競合を減らす仕組みは何ですか？",
     "How does MVCC allow readers and writers to run concurrently without blocking each other?",
     "行データを上書きせずバージョン（スナップショット）を保持することで、読み取りトランザクションは開始時点の整合した過去版を参照でき、書き込みロックを待たずに並列処理できます。"),
    ("prepared_stmt", "SQL のプリペアドステートメント（パラメータ化クエリ）の2つの主な利点は何ですか？",
     "What are the two main benefits of using SQL prepared statements (parameterized queries)?",
     "1つ目はユーザー入力を SQL 構文ではなく純粋な値としてバインドするため SQL インジェクションを根本防御できる点、2つ目は構文解析と実行計画をキャッシュ再利用して反復実行のオーバーヘッドを減らせる点です。"),
    ("covering_index", "データベースのカバリングインデックスがクエリを高速化する理由は何ですか？",
     "Why does a covering index significantly speed up SELECT queries?",
     "クエリで必要な全カラムがインデックス自体に含まれているため、インデックス探索後にテーブル本体（ヒープページ）へランダムアクセスする追加のディスク I/O（ルックアップ）を完全に省略できます。"),
    ("bloom_filter", "ブルームフィルタ（Bloom Filter）がキー存在確認を高速化できる仕組みと特性は何ですか？",
     "How does a Bloom filter accelerate membership checks, and what error mode can it have?",
     "複数のハッシュ関数と固定長ビット配列で要素の存在を省メモリ表現し、「存在しない」場合は 100% 確実に即座に判定して不要なディスク読み取りを回避できます（偽陰性はゼロですが、低い確率で偽陽性は起こり得ます）。"),
    ("consistent_hashing", "分散キャッシュで剰余ハッシュではなくコンシステントハッシングを使う理由は何ですか？",
     "Why is consistent hashing preferred over modulo hashing in distributed caches?",
     "ノードの追加・離脱時にハッシュリング上で隣接範囲のキー（全体の約 1/N）だけが再配置されるため、剰余ハッシュのように全キーの大規模なキャッシュミス連鎖を防げます。"),
    ("http2_multiplex", "HTTP/2 のストリーム多重化が HTTP/1.1 の性能課題をどう改善しますか？",
     "How does HTTP/2 multiplexing improve over HTTP/1.1 pipelining?",
     "単一の TCP 接続上で複数リクエスト・レスポンスをバイナリフレーム単位で並行送受信できるため、HTTP/1.1 のアプリケーション層ヘッドオブラインブロッキングと多数接続のハンドシェイク負荷を削減します。"),
    ("tcp_nodelay", "対話型通信や RPC で `TCP_NODELAY` を有効にして Nagle アルゴリズムを無効化する理由は何ですか？",
     "Why do low-latency RPC and gaming protocols enable `TCP_NODELAY`?",
     "Nagle アルゴリズムは小さなパケットをまとめて送信するため ACK 待ちと組み合わさると数十ミリ秒の遅延を生みます。`TCP_NODELAY` で即時送信を許可することで往復レイテンシを短縮できます。"),
    ("quic_hol", "QUIC（HTTP/3）が TCP+TLS に比べてパケットロス時の遅延を抑えられる理由は何ですか？",
     "Why does QUIC avoid cross-stream head-of-line blocking compared to TCP?",
     "QUIC は UDP 上に独立した複数ストリームを実装するため、あるストリームのパケットが欠損しても他ストリームの配信を止めず、さらに TLS 1.3 統合ハンドシェイクで接続確立の往復回数も減らせます。"),
    ("idempotency_key", "決済や注文の REST API で冪等性キー（Idempotency-Key）を導入する目的は何ですか？",
     "Why do payment and order REST APIs require an `Idempotency-Key` header?",
     "タイムアウト等によるクライアントの再送時にサーバーが同一キーの既存処理結果を返すことで、二重課金や重複リソース作成を防ぎ、安全なリトライを保証するためです。"),
    ("circuit_breaker", "マイクロサービス通信でサーキットブレーカーパターンを導入する目的は何ですか？",
     "What problem does the circuit breaker pattern solve in distributed services?",
     "下流サービスの障害や遅延が閾値を超えた際に呼び出しを即座に遮断（フェイルファスト）することで、スレッド枯渇やタイムアウト連鎖によるカスケード障害を防ぎ、下流の回復時間を確保します。"),
    ("token_bucket", "API レート制限でトークンバケット方式が広く採用される理由は何ですか？",
     "Why is the token bucket algorithm widely used for API rate limiting?",
     "一定レートでトークンを補充しつつバケット上限まで一時的なバースト通信を許容できるため、平均スループットを制御しながら正規トラフィックの瞬間的なスパイクを滑らかに処理できます。"),
    ("connection_pool", "データベースアクセスで毎回新規接続せずコネクションプールを使う理由は何ですか？",
     "Why use a database connection pool instead of opening a new connection per request?",
     "TCP/TLS ハンドシェイクや認証、DB 側バックエンドプロセス生成の重いコストを毎回払う代わりに確立済み接続を再利用でき、最大接続数も上限管理して DB の過負荷を防げます。"),
    ("zero_alloc_utf8", "UTF-8 テキスト解析で文字列オブジェクトを生成せずバイトスライス上で走査する利点は何ですか？",
     "Why parse UTF-8 protocols directly on byte slices instead of allocating intermediate strings?",
     "トークンごとの文字コード変換や部分文字列のヒープ割り当てを回避してゼロアロケーションで解析できるため、GC 停止とメモリ帯域消費を大幅に削減できます。"),
    ("immutable_struct", "マルチスレッド環境で不変（Immutable）データ構造を使う主な利点は何ですか？",
     "Why do immutable data structures simplify concurrent programming?",
     "生成後に状態が一切変更されないため、複数スレッド間でロックや防御的コピーを行わずに安全に参照共有でき、競合状態や予測不能な副作用を排除できます。"),
    ("copy_elision", "C++17 の保証されたコピー省略（Guaranteed Copy Elision）の仕組みは何ですか？",
     "How does C++17 guaranteed copy elision optimize returning objects by value?",
     "関数の戻り値（prvalue）を一時オブジェクト経由でコピー・ムーブせず、呼び出し側の格納先メモリへ直接構築（in-place construction）するため、コピーコストを完全にゼロにできます。"),
    ("py_generators", "Python でリスト内包表記の代わりにジェネレータ式を使うメモリ上の利点は何ですか？",
     "What is the memory advantage of a Python generator expression over a list comprehension?",
     "リスト内包表記は全要素を一度にヒープへ確保しますが、ジェネレータ式は遅延評価で要求ごとに 1 要素ずつ生成するため、大規模ストリームでも O(1) の一定メモリで処理できます。"),
    ("py_slots", "Python のクラスで `__slots__` を定義するとメモリ使用量が減る理由は何ですか？",
     "Why does defining `__slots__` in a Python class reduce memory usage?",
     "インスタンスごとの動的なハッシュ辞書（`__dict__`）生成を省略し、固定オフセットの属性スロット配列に直接格納するため、大量インスタンス生成時のメモリ占有と属性アクセス時間を削減できます。"),
    ("go_bytes_reset", "Go で `bytes.Buffer` をループ内で毎回作り直さず `Reset()` で再利用する利点は何ですか？",
     "How does reusing a Go `bytes.Buffer` with `Reset()` reduce garbage collection pressure?",
     "内部の基底バイトスライスの容量（cap）を保持したまま長さだけを 0 に戻して再利用するため、反復処理ごとのヒープ割り当て回数と GC スキャン対象オブジェクト数を大幅に減らせます。"),
    ("rust_pin", "Rust の非同期 `Future` で `Pin<P>` が必要になる理由は何ですか？",
     "Why is `Pin<P>` required for self-referential Rust async `Future` state machines?",
     "コンパイラが生成する非同期状態マシンは内部フィールドへの自己参照ポインタを持つため、ポーリング開始後にメモリ上でムーブされてポインタが無効化（ダングリング）されるのを型システムで禁止するためです。"),
    ("simd_vectorize", "SIMD（AVX2 / NEON）命令が行列計算や画像処理を高速化する仕組みは何ですか？",
     "How do SIMD instructions (such as AVX2 or NEON) speed up numeric loops?",
     "1 つの CPU 命令で 128〜256 ビット幅のベクトルレジスタに詰めた複数データ（例: FP32 を 8 要素）へ同時に同一演算を適用できるため、ループ反復回数と命令発行数を大幅に減らせます。"),
    ("branch_mispredict", "タイトなループで分岐予測ミス（Branch Misprediction）が性能を落とす理由は何ですか？",
     "Why do branch mispredictions severely hurt tight loop performance on modern CPUs?",
     "現代の深い命令パイプラインでは投機実行していた後続命令をすべてフラッシュして正しい分岐先から再フェッチする必要があり、1 回あたり十数サイクルのペナルティが発生するためです。"),
    ("mmap_zero_parse", "バイナリフォーマットでオフセット固定ヘッダを設計すると `mmap` 読み出しが高速な理由は何ですか？",
     "Why do fixed-offset binary headers pair well with `mmap` for zero-copy loading?",
     "デシリアライズやヒープへのオブジェクト再構築を行わず、マップされた仮想メモリ上の固定オフセットから直接構造体・配列として O(1) で読み取れるためです。"),
    ("lru_cache_ds", "LRU キャッシュを O(1) の取得・更新で実装するための定番データ構造の組み合わせは何ですか？",
     "Which two data structures combine to implement an O(1) LRU cache?",
     "キーからノードへ O(1) で到達するハッシュマップと、アクセス順の先頭移動・末尾削除を O(1) で行う双方向連結リストの組み合わせです。"),
    ("radix_vs_comp", "基数ソート（Radix Sort）が固定長整数キーで比較ソートの O(N log N) 下界を超えられる理由は何ですか？",
     "Why can Radix Sort outperform the O(N log N) comparison-sort bound on fixed-width integers?",
     "要素同士の大小比較を行わず、桁（ビット/バイト）ごとのバケット計数で分配するため、固定長 k 桁のキーに対して O(kN) の線形時間で整列できるためです。"),
    ("rope_vs_string", "テキストエディタで巨大な文字列の途中挿入・削除に単一配列ではなく Rope や Gap Buffer を使う理由は何ですか？",
     "Why do text editors use a Gap Buffer or Rope instead of a flat contiguous string array?",
     "単一配列では途中編集のたびに後続全文字をメモリシフトする O(N) コピーが発生しますが、Gap Buffer はカーソル位置の空き領域で O(1)、Rope は木構造分割で O(log N) に抑えられるためです。"),
    ("int4_group_quant", "LLM の重み量子化でテンソル全体ではなくグループ単位（例: group_size=64）のスケールを使う利点は何ですか？",
     "Why does group-wise INT4 weight quantization (e.g., group_size=64) preserve accuracy better than per-tensor quantization?",
     "テンソル全体で単一の最大値スケールを使うと少数の外れ値重みが全要素の解像度を潰してしまいますが、64 要素ごとの局所スケールに分けることで量子化誤差を局所化し精度劣化を最小限に抑えられます。"),
    ("kv_cache_llm", "自己回帰 Transformer の推論で KV キャッシュを使う理由は何ですか？",
     "Why is a KV cache essential during autoregressive Transformer decoding?",
     "過去の全トークンの Key/Value ベクトルをメモリに保持して再利用することで、新トークン生成ごとに先頭から再計算する O(N^2) の無駄を省き、1 ステップあたりの計算量を O(N) に削減できるためです。"),
    ("flash_attention", "FlashAttention が標準の自己注意計算より高速かつ省メモリな理由は何ですか？",
     "How does FlashAttention reduce memory bandwidth and VRAM usage compared to standard attention?",
     "N×N の巨大な注意スコア行列を HBM（メイン VRAM）へ書き出さず、高速なオンチップ SRAM 上でタイル分割とオンライン Softmax を行いながら融合計算するため、メモリアクセス量と記憶容量を O(N) に抑えられます。"),
    ("prefill_vs_decode", "LLM 推論における Prefill フェーズと Decode フェーズのハードウェアボトルネックの違いは何ですか？",
     "How do the hardware bottlenecks differ between LLM Prefill and Decode phases?",
     "Prefill は入力全トークンを行列×行列積で並列処理するため演算性能（compute-bound）が支配的ですが、Decode は 1 トークンずつ全重みを読み出す行列×ベクトル積になるためメモリ帯域幅（memory-bandwidth-bound）がボトルネックになります。"),
    ("symmetric_quant", "NPU やエッジアクセラレータで非対称量子化より対称量子化（zero_point=0）が好まれる理由は何ですか？",
     "Why do NPUs and edge accelerators often prefer symmetric quantization (zero_point=0) over asymmetric quantization?",
     "ゼロ点オフセットの乗算・補正項が消えるため積和演算（MAC）回路が単純化され、余分なレジスタ消費や追加サイクルなしでハードウェアネイティブに高スループット実行できるためです。"),
    ("ste_qat", "量子化対応学習（QAT）で Straight-Through Estimator（STE）を使う理由は何ですか？",
     "Why is the Straight-Through Estimator (STE) needed during Quantization-Aware Training (QAT)?",
     "量子化の丸め関数（round）はほぼ至る所で微分値が 0 になり誤差逆伝播が止まってしまうため、順伝播では量子化誤差を再現しつつ逆伝播では勾配を恒等通過させて潜在 FP 重みを更新するためです。"),
    ("kl_distill_temp", "知識蒸留の KL ダイバージェンスで温度パラメータ T > 1 を使う効果は何ですか？",
     "What is the effect of using temperature T > 1 in knowledge distillation KL loss?",
     "教師モデルのロジット分布を滑らかにして正解以外の候補（ダークナレッジ）の相対確率関係を強調することで、生徒モデルが教師の汎化構造や確信度のニュアンスをより豊かに学習できます。"),
    ("fisher_lda", "高次元特徴空間で単純な平均差ベクトルより正則化 Fisher-LDA が分類分離に優れる理由は何ですか？",
     "Why does regularized Fisher-LDA separate classes better than a simple class-mean difference vector?",
     "クラス内共分散行列の逆行列で共通ノイズ（分散の大きい無関係方向）を抑制しつつクラス間平均差を最大化する射影軸を求めるため、難例（ハードネガティブ）での誤反応を大幅に減らせます。"),
    ("woodbury_id", "サンプル数 N が特徴次元 D より小さい共分散行列の逆行列計算で Woodbury の恒等式を使う利点は何ですか？",
     "Why apply the Woodbury matrix identity when inverting (lambda*I + X^T X) with N << D?",
     "D×D 行列（例: 2048×2048）を直接逆行列化する代わりに N×N 行列（例: 80×80）の逆行列へ帰着できるため、計算量を O(D^3) から O(N^2 D) へ劇的に削減しつつ厳密な解を得られます。"),
    ("fts5_bm25", "SQLite の FTS5 で BM25 スコアリングが単純な一致件数より検索精度が高い理由は何ですか？",
     "Why does BM25 ranking in SQLite FTS5 outperform raw term-frequency matching?",
     "語の出現頻度の飽和（TF saturation）、希少語を重視する逆文書頻度（IDF）、および長文に有利になりすぎるのを抑える文書長正規化を組み合わせているためです。"),
    ("xxh3_hash", "インメモリ辞書やブルームフィルタで SHA-256 ではなく XXH3 のような非暗号ハッシュを使う理由は何ですか？",
     "Why use a non-cryptographic hash like XXH3 instead of SHA-256 for hash tables and filters?",
     "暗号学的な原像困難性を省いて SIMD 最適化された高速演算を行うため、メモリ帯域に近い毎秒数十 GB のスループットで低衝突なハッシュ値を計算できるためです。"),
    ("utf8_nfc_norm", "多言語テキストのハッシュ照合前に Unicode 正規化（NFC/NFKC）を行う理由は何ですか？",
     "Why apply Unicode normalization (NFC/NFKC) before hashing multilingual text spans?",
     "見た目が同じ文字（例: 結合濁点と合成文字、全角英数と半角英数）が異なるバイト列として別ハッシュになるのを防ぎ、表記揺れに対して一貫した一致判定を得るためです。"),
    ("zero_trust_scrub", "クラウド LLM へプロンプト送信する前にローカルで PII や秘密鍵をスクラブする設計の利点は何ですか？",
     "What is the security benefit of scrubbing secrets and local paths before sending prompts to a cloud API?",
     "API キーやローカルファイルパス等の機密情報が外部ネットワーク（wire）や外部事業者のログへ一切流出しないことを境界で保証でき、必要情報だけを安全に委任できるためです。"),
    ("star_1hop_router", "マルチエージェント構成でエージェント間の自由会話ループを避けスター型 1 ホップ委任にする理由は何ですか？",
     "Why prefer a hub-and-spoke 1-hop delegation architecture over free-form multi-agent chat loops?",
     "中央ルータが状態遷移・権限・回数上限を一元制御できるため、エージェント間の無限ループやコンテキスト膨張・トークン浪費を防ぎ、レイテンシと挙動を決定論的に保てます。"),
    ("ts_discriminated", "TypeScript で判別可能なユニオン型（Discriminated Union）を使う利点は何ですか？",
     "What is the benefit of discriminated unions in TypeScript?",
     "共通のリテラルタグ属性（例: `kind`）による型絞り込みと網羅性チェック（exhaustiveness check）がコンパイル時に効くため、ケース漏れによる実行時バグを防げます。"),
    ("java_virtual_thr", "Java 21 の仮想スレッド（Virtual Threads）がブロッキング I/O サーバーのスケーラビリティを高める仕組みは何ですか？",
     "How do Java 21 virtual threads scale blocking I/O servers without reactive callbacks?",
     "I/O 待機が発生した仮想スレッドを OS キャリアスレッドから自動的にアンマウントし別タスクを実行するため、数十万規模の同時接続を少ない OS スレッドと小メモリで簡潔な同期コードのまま処理できます。"),
    ("py_asyncio_gil", "Python の `asyncio` が I/O バウンド処理で有効な一方、CPU バウンド処理には向かない理由は何ですか？",
     "Why does Python `asyncio` accelerate I/O-bound workloads but not CPU-bound workloads?",
     "`asyncio` は単一スレッドのイベントループ上で I/O 待機中にコルーチンを切り替える協調的マルチタスクのため、CPU を占有し続ける計算はループ全体をブロックして並列化されないためです。"),
    ("git_rebase_vs_merge", "Git で `git merge` と `git rebase` がコミット履歴に与える違いは何ですか？",
     "How do `git merge` and `git rebase` differ in the commit history they produce?",
     "`git merge` は分岐を保持したままマージコミットで統合し履歴の事実を残すのに対し、`git rebase` は別ブランチの先端へコミットを再適用して直線的な履歴を作ります（共有済み公開ブランチへの rebase は避けるべきです）。"),
    ("docker_multistage", "Docker のマルチステージビルドを使う主な利点は何ですか？",
     "What is the main advantage of Docker multi-stage builds?",
     "ビルド用のコンパイラや開発ツールを含む中間ステージから実行バイナリだけを最小のランタイムイメージへコピーできるため、最終イメージサイズと攻撃対象領域（脆弱性）を大幅に削減できます。"),
    ("tls_session_resume", "TLS 1.3 のセッション再開（PSK）が接続遅延を減らす仕組みは何ですか？",
     "How does TLS 1.3 session resumption (PSK) reduce handshake latency?",
     "過去のハンドシェイクで発行された事前共有鍵（PSK）チケットを再利用して公開鍵証明書検証や鍵交換の往復を短縮できるため、再接続時のレイテンシと CPU 負荷を下げられます。"),
    ("dns_ttl_tradeoff", "DNS レコードの TTL を短く設定する場合と長く設定する場合のトレードオフは何ですか？",
     "What is the trade-off between a short DNS TTL and a long DNS TTL?",
     "短い TTL はサーバー切替や障害フェイルオーバーの反映が速い反面、権威 DNS への問い合わせ頻度と解決遅延が増えます。長い TTL はキャッシュヒット率が高く高速ですが、IP 変更の伝播に時間がかかります。"),
    ("grpc_protobuf", "マイクロサービス間通信で JSON/REST より gRPC + Protocol Buffers が高速になりやすい理由は何ですか？",
     "Why is gRPC with Protocol Buffers typically faster than JSON over HTTP/1.1?",
     "Protobuf はフィールド番号ベースのコンパクトなバイナリ符号化でシリアライズ負荷とペイロードサイズを小さくでき、さらに HTTP/2 のストリーム多重化とヘッダ圧縮を活用するためです。"),
    ("kafka_partition", "分散メッセージキューでトピックをパーティション分割する主な目的は何ですか？",
     "Why are topics split into partitions in distributed log brokers like Kafka?",
     "各パーティションを複数ブローカーとコンシューマーへ分散配置することで書き込み・読み取りを水平スケールさせつつ、同一パーティションキー内のイベント順序保証を維持できるためです。"),
    ("deadlock_4cond", "デッドロックを回避するためにロック取得順序を全体で統一する手法が有効な理由は何ですか？",
     "Why does enforcing a global lock acquisition order prevent deadlocks?",
     "デッドロック成立の 4 条件のうち「循環待機（circular wait）」を構造的に不可能にするため、複数スレッドが互いに相手のロック解放を待ち続ける状態が原理的に発生しなくなります。"),
    ("write_ahead_log", "ストレージエンジンがデータ本体より先に追記ログへ書き出す（Write-Ahead Logging）目的は何ですか？",
     "What is the core reliability purpose of Write-Ahead Logging in storage engines?",
     "ランダム書き込みの完了前に電源断やクラッシュが起きても、永続化済みの追記ログを再生（Redo）または取り消し（Undo）することで原子性と耐久性（ACID の A/D）を保証しつつ書き込みを高速化するためです。"),
    ("b_tree_fill", "B-Tree インデックスでページ分割が頻発すると性能が落ちる理由と対策は何ですか？",
     "Why do frequent B-Tree page splits degrade write performance, and how is it mitigated?",
     "ランダムキー（例: UUIDv4）の挿入では満杯ページの 2 分割とデータ移動・断片化が多発し I/O が増えます。単調増加キー（UUIDv7 / シーケンス）や適切なフィルファクタ設定で分割を抑えられます。"),
    ("hash_join_vs_nl", "大規模テーブル同士の等価結合で Nested Loop Join より Hash Join が高速な理由は何ですか？",
     "Why is a Hash Join usually much faster than a Nested Loop Join on large unindexed tables?",
     "小さい方のテーブルから O(M) でインメモリハッシュ表を構築し、大きい方のテーブルを O(N) で走査して突き合わせるため、O(M×N) の二重ループを避け線形時間 O(M+N) に抑えられます。"),
    ("backpressure_stream", "ストリーム処理でバックプレッシャ制御を欠くと起きる問題は何ですか？",
     "What fails in a streaming pipeline when backpressure is missing?",
     "上流の生成速度が下流の処理速度を上回った際に中間バッファへデータが際限なく滞留し、レイテンシ悪化やメモリ枯渇（OOM クラッシュ）を引き起こします。"),
    ("exponential_backoff", "ネットワーク障害時のリトライに指数バックオフ＋ジッター（Jitter）を使う理由は何ですか？",
     "Why combine exponential backoff with random jitter when retrying failed network requests?",
     "指数バックオフで障害サーバーへの負荷を段階的に下げつつ、ランダムなジッターで多数クライアントの再試行時刻を分散させることで「サンダリングハード（一斉再接続による二次障害）」を防ぎます。"),
    ("graceful_shutdown", "サーバープロセスで Graceful Shutdown（正常終了処理）を実装する目的は何ですか？",
     "What is the purpose of implementing graceful shutdown in a network server?",
     "終了シグナル受信後に新規接続受付を止め、処理中のインフライトリクエスト完了とバッファ・DB 接続の安全なクローズを待ってから終了することで、データ破損やクライアント側エラーを防ぎます。"),
    ("zero_copy_deser", "FlatBuffers や Cap'n Proto のようなゼロコピー直列化フォーマットの特徴は何ですか？",
     "How do zero-copy serialization formats like FlatBuffers avoid parsing overhead?",
     "ワイヤー上のバイナリ表現とメモリ上のアクセス表現を一致させ、オフセットテーブル経由でバッファを直接読み取るため、全フィールドのパースや一時オブジェクトのヒープ割り当てなしで即時参照できます。"),
    ("simd_utf8_val", "UTF-8 妥当性検証を 1 バイトずつ分岐する代わりに SIMD テーブルルックアップで行う利点は何ですか？",
     "Why is SIMD-based UTF-8 validation much faster than byte-by-byte branching?",
     "16〜32 バイトを一括でベクトルレジスタに読み込み分岐なしで状態遷移を検証できるため、分岐予測ミスを排除し毎秒数 GB のスループットで検証できます。"),
    ("object_pool_gc", "リアルタイムゲームループでオブジェクトプールパターンを使う主な目的は何ですか？",
     "Why do real-time game loops rely on object pools for bullets or particles?",
     "毎フレーム大量に生成・破棄されるオブジェクトを事前確保した配列から使い回すことで、フレーム途中のヒープ割り当てと GC 停止によるフレームドロップ（スタッタリング）を防ぎます。"),
    ("double_buffering", "グラフィックス描画やリアルタイム状態更新でダブルバッファリングを使う理由は何ですか？",
     "Why use double buffering in graphics rendering or lock-free state publishing?",
     "表示・読み取り用のフロントバッファと書き込み用のバックバッファを分離し、更新完了後にポインタだけを一瞬でスワップすることで、途中の不完全な状態（ティアリング）が読まれるのを防ぎます。"),
    ("dirty_flag", "シーングラフや UI レイアウト計算でダーティフラグ（Dirty Flag）を使う利点は何ですか？",
     "How does the dirty-flag pattern optimize scene-graph or UI layout updates?",
     "プロパティ変更のたびに即座にワールド行列やレイアウトを再計算せず、変更マーク（dirty）だけを立てて描画直前に 1 回まとめて計算することで、無駄な重複演算を省けます。"),
    ("spatial_hash", "2D/3D の近傍探索で全ペア比較 O(N^2) の代わりに空間ハッシュ（Spatial Hash Grid）を使う利点は何ですか？",
     "How does a spatial hash grid accelerate collision broad-phase queries?",
     "空間を均一セルへ分割してオブジェクトをハッシュ登録することで、自身の周囲セル内の候補だけを確認すればよくなり、平均計算量を O(N^2) からほぼ O(N) へ削減できます。"),
    ("copy_on_write_arr", "読み取りが圧倒的に多い小さな設定リストで Copy-on-Write 配列を使う利点は何ですか？",
     "When is a Copy-on-Write array advantageous for concurrent collections?",
     "更新時だけ配列全体を複製して参照をアトミック差し替えするため、読み取り側はロック一切なしで安全かつ高速に走査でき、更新頻度が低い設定・リスナー一覧で極めて高い並列性能を発揮します。"),
    ("mpsc_queue", "複数プロデューサ・単一コンシューマ（MPSC）キューが汎用 MPMC より高速化しやすい理由は何ですか？",
     "Why is an MPSC lock-free queue simpler and faster than a general MPMC queue?",
     "取り出し側が単一スレッドに限定されるためコンシューマ側の CAS 競合や ABA 問題への重い対策を省け、キャッシュラインのやり取りと命令数を最小化できるためです。"),
    ("aba_problem", "ロックフリー構造における ABA 問題とは何ですか？",
     "What is the ABA problem in lock-free programming, and how is it mitigated?",
     "スレッドがアドレス A を読んだ後、別スレッドが A→B→A と書き換えてメモリを再利用すると CAS が変化なしと誤認してしまうバグです。世代カウンタ付きポインタ（Tagged Pointer）やハザードポインタで防ぎます。"),
    ("rcu_pattern", "Linux カーネルの RCU（Read-Copy-Update）が読み取り負荷で極めて高速な理由は何ですか？",
     "Why does Linux RCU achieve near-zero overhead on read paths?",
     "読み取り側はロックもアトミック命令も使わずそのまま参照し、更新側が新しいコピーを作成してポインタ差し替え後、既存の全読み取りクリティカルセクション完了（グレースピリオド）を待ってから旧メモリを解放するためです。"),
    ("intrusive_list", "組み込みやカーネルで非侵入型ではなく侵入型（Intrusive）連結リストを使う利点は何ですか？",
     "What are the memory advantages of an intrusive linked list in systems programming?",
     "前後ポインタをノード構造体自身に埋め込むため、リスト挿入時の個別ラッパーノードのヒープ割り当てが不要になり、メモリ局所性とキャッシュヒット率が向上します。"),
    ("small_vec_opt", "Rust の `SmallVec` や C++ の SSO（Small String Optimization）が高速な理由は何ですか？",
     "How do Small String Optimization (SSO) and `SmallVec` reduce allocations?",
     "要素数が少ない通常ケースではオブジェクト内部のインライン（スタック）領域に直接格納してヒープ割り当てを完全に回避し、容量を超えたときだけヒープへ退避するハイブリッド構造だからです。"),
    ("tail_call_opt", "末尾再帰最適化（TCO）がスタック消費を抑える仕組みは何ですか？",
     "How does tail-call optimization prevent stack overflow in recursive functions?",
     "関数の最後の操作が再帰呼び出しである場合、新しいスタックフレームを積まず現在のフレームを再利用してジャンプ命令へ変換するため、再帰深度によらず O(1) スタック空間で実行できます。"),
    ("escape_analysis", "Go や JVM のエスケープ解析（Escape Analysis）が実行性能を高める仕組みは何ですか？",
     "How does escape analysis in Go or the JVM reduce garbage collection overhead?",
     "オブジェクトの参照が関数スコープ外へ漏れないことをコンパイル時に証明できた場合、ヒープではなくスタック上に割り当て（またはスカラ置換）できるため、GC 対象オブジェクト数を大幅に減らせます。"),
    ("inline_caching", "JavaScript V8 などの動的言語 JIT でインラインキャッシュ（IC）がプロパティ参照を高速化する仕組みは何ですか？",
     "How does inline caching speed up property lookups in JavaScript engines like V8?",
     "オブジェクトの隠れクラス（Shape/Hidden Class）とプロパティの固定オフセットをキャッシュし、同じ型が来たときはハッシュ探索を行わず単一のオフセットロード命令で直接読み取るためです。"),
    ("wal_fsync_group", "データベースの Group Commit がトランザクション書き込みスループットを高める理由は何ですか？",
     "How does group commit improve durable transaction throughput in databases?",
     "複数トランザクションのコミットログをまとめて 1 回のディスク同期書き込みで永続化するため、1 トランザクションあたりのディスクレイテンシコストを均等に分散できます。"),
    ("snapshot_iso_skew", "スナップショット分離（Snapshot Isolation）で起こり得る Write Skew（書き込みスキュー）とは何ですか？",
     "What is write skew under Snapshot Isolation?",
     "2 つの並行トランザクションが同じスナップショットを読んで互いに別々の行を更新したため競合検出されず、結果として複数行にまたがる整合性制約が破られる現象です（Serializable 分離や行ロックで防ぎます）。"),
    ("lsm_compaction", "LSM-Tree においてバックグラウンド統合（Compaction）処理が必要な理由は何ですか？",
     "Why is background compaction necessary in LSM-Tree databases?",
     "更新や削除のたびに SSTable ファイルが増殖すると読み取り時の探索回数とディスク消費が膨らむため、複数ファイルをマージして古い版や削除マーク（トゥームストーン）を除去し読み取り性能を維持します。"),
    ("sparse_index", "時系列 DB や SSTable で全キーではなくスパース（疎）インデックスを使う利点は何ですか？",
     "Why do SSTables use a sparse in-memory index instead of indexing every single key?",
     "ソート済みブロック先頭キーだけをメモリに保持することで RAM 消費を数十分の一に抑えつつ、二分探索で対象ブロックを特定し最小のディスク読み込みでキーを探せるためです。"),
    ("columnar_parquet", "分析クエリ（OLAP）で行指向 CSV/JSON より列指向 Parquet が桁違いに高速な理由は何ですか？",
     "Why are columnar formats like Parquet far faster than row-oriented formats for analytical queries?",
     "集計に必要な列のデータだけを読み込めばよいためディスク I/O が劇的に減り、さらに同一型の値が連続するため辞書圧縮やランレングス圧縮・SIMD 集計の効率が非常に高いためです。"),
    ("checksum_crc32c", "ストレージやネットワークフレームで CRC32C チェックサムを付与する目的は何ですか？",
     "Why do storage blocks and network packets include a CRC32C checksum?",
     "メモリ破損・ディスクのビット反転（サイレントデータ破損）・転送誤りを CPU のハードウェア支援命令で超高速に検出し、壊れたデータの読み込みや伝播を防ぐためです。"),
    ("merkle_tree", "分散ストレージやブロックチェーンでマークル木（Merkle Tree）を使う利点は何ですか？",
     "What advantage does a Merkle tree provide when synchronizing or verifying large datasets?",
     "子ノードのハッシュを階層的に集約するため、ルートハッシュ比較だけで全体一致を確認でき、差分がある部分木だけを O(log N) の通信量でピンポイント特定・改ざん検証できます。"),
    ("content_addr_cas", "Git やビルドキャッシュでコンテンツアドレス可能ストレージ（CAS）を使う利点は何ですか？",
     "What are the benefits of Content-Addressable Storage (CAS) in build caches and Git?",
     "ファイル内容の暗号学的ハッシュ値をキーとするため、同一内容の重複排除（deduplication）が自動的に働き、不変性と改ざん検出も同時に保証できます。"),
    ("diff_patch_binary", "大規模アセットのアップデート配信で全体再ダウンロードではなくバイナリ差分パッチを使う利点は何ですか？",
     "Why distribute binary delta patches instead of full asset archives for updates?",
     "変更があったバイト領域だけを転送するため帯域幅とダウンロード時間を大幅に節約でき、適用後にチェックサム検証することで完全な整合性も担保できます。"),
    ("mmap_shared_ro", "複数プロセスが同一の巨大な読み取り専用モデルファイルを `mmap(MAP_SHARED)` する利点は何ですか？",
     "What is the memory benefit when multiple processes `mmap` the same large read-only file?",
     "OS が同一の物理 RAM ページキャッシュを全プロセス間で共有するため、プロセス数が増えても物理メモリ消費が重複せず、起動時のファイルコピーも不要になります。"),
    ("paged_attention", "LLM サービングエンジンの PagedAttention がバッチ処理効率を高める仕組みは何ですか？",
     "How does PagedAttention increase serving batch size for LLMs?",
     "KV キャッシュを最大長分の連続領域で事前予約する代わりに固定サイズの非連続ページ単位でオンデマンド割り当てするため、メモリ断片化をほぼゼロにし、プロンプトプレフィックスのページ共有も可能にします。"),
    ("speculative_dec", "LLM の投機的デコーディング（Speculative Decoding）が品質を保ったまま推論を高速化する仕組みは何ですか？",
     "How does speculative decoding accelerate LLM generation without changing the output distribution?",
     "軽量なドラフトモデルが複数トークンを高速に先読み提案し、本体の大モデルがそれらを 1 回の並列フォワードパスで一括検証して受理・棄却することで、数学的に同一の出力分布を保ちながらメモリ帯域ボトルネックを緩和します。"),
    ("lora_adapter", "ベース LLM の重みを凍結したまま LoRA アダプタだけを追加学習する利点は何ですか？",
     "What are the practical advantages of freezing base LLM weights and training only LoRA adapters?",
     "更新パラメータを低ランク行列（A・B）に限定することで学習メモリと保存容量を数％に抑えられ、ベースモデルの汎用能力破壊（破滅的忘却）を防ぎつつ用途別アダプタを高速切替できます。"),
    ("cosine_lr_sched", "学習率スケジューラで線形ウォームアップ＋コサイン減衰を使う理由は何ですか？",
     "Why combine linear warmup with cosine decay for neural network training?",
     "初期ウォームアップで勾配分散が大きい立ち上がり時の発散を防ぎ、後半の滑らかなコサイン減衰で損失地形の平坦な極小値へ安定収束させられるためです。"),
    ("grad_accum", "マイクロバッチと勾配累積（Gradient Accumulation）を使う目的は何ですか？",
     "Why use gradient accumulation when GPU VRAM is limited?",
     "小さなマイクロバッチの勾配を複数ステップ分加算してから 1 回だけ重み更新することで、VRAM 使用量を抑えたまま大きな実効バッチサイズと同一の勾配推定精度を得られます。"),
    ("bf16_vs_fp16", "ディープラーニング学習で FP16 より BF16（bfloat16）が安定しやすい理由は何ですか？",
     "Why is BF16 generally more numerically stable than FP16 during deep learning training?",
     "BF16 は指数部が FP32 と同じ 8 ビット幅でダイナミックレンジが広いため、FP16 で頻発する勾配オーバーフロー・アンダーフローや複雑な動的ロススケーリングを回避できるためです。"),
    ("rope_position", "Transformer で絶対位置埋め込みの代わりに RoPE（Rotary Position Embedding）が使われる理由は何ですか？",
     "Why is Rotary Position Embedding (RoPE) widely used in modern LLMs?",
     "Query/Key ベクトルへ位置に応じた回転変換を適用することで内積が相対距離にのみ依存する性質を自然に表現でき、長いコンテキストへの外挿性や KV キャッシュとの親和性が高いためです。"),
    ("gqa_kv_saving", "Grouped-Query Attention（GQA）が MHA に比べて推論メモリを削減する仕組みは何ですか？",
     "How does Grouped-Query Attention (GQA) reduce KV cache memory compared to MHA?",
     "複数の Query ヘッドが少数の Key/Value ヘッドを共有することで、品質劣化をほとんど招かずに KV キャッシュ容量と Decode 時のメモリ帯域消費をグループ倍率分だけ削減できます。"),
    ("rmsnorm_vs_ln", "近年の LLM で LayerNorm の代わりに RMSNorm が採用される理由は何ですか？",
     "Why do modern LLMs prefer RMSNorm over standard LayerNorm?",
     "平均値の減算（再センタリング）を省いて二乗平均平方根（RMS）のスケーリングだけを行うことで、ほぼ同等の学習安定性を保ちながら正規化の演算量とメモリアクセスを削減できるためです。"),
    ("swiglu_ffn", "Transformer の FFN で標準 ReLU より SwiGLU が高い表現力を示す理由は何ですか？",
     "Why does SwiGLU improve Transformer FFN quality over standard ReLU FFN?",
     "ゲート投影と値投影の要素積（ゲーティング機構）に滑らかな SiLU 活性化を組み合わせることで、特徴チャネルごとの動的選択能力と勾配の流れが向上するためです。"),
    ("vocab_pruning", "特定言語・ドメイン向けに LLM の語彙埋め込みテーブルを安全に枝刈り（Vocab Pruning）する利点は何ですか？",
     "What are the NPU/edge benefits of pruning unused tokens from an LLM's vocabulary?",
     "使用しない多言語トークンを除去することで `embed_tokens` と `lm_head` の重み容量・メモリ常駐量を大幅削減でき、さらに最終語彙射影の計算量減でデコード速度も向上します。"),
    ("zero_copy_ffi", "Python や C# からネイティブ C/Rust ライブラリへ配列を渡す際にポインタ固定（Pinning）を使う理由は何ですか？",
     "Why pin managed arrays when passing buffers across an FFI boundary to C or Rust?",
     "ガベージコレクタが実行中に配列をメモリ上で移動するのを一時禁止することで、データを複製せずに生ポインタをネイティブ側へ安全に渡しゼロコピー処理を実現できます。"),
    ("prefetch_hint", "CPU のデータプリフェッチ（ハードウェア/ソフトウェア）がメモリストールを減らす仕組みは何ですか？",
     "How does data prefetching reduce CPU memory stalls?",
     "後続イテレーションで必要になるメモリアドレスを事前に L1/L2 キャッシュへ先読みしておくことで、メイン RAM からの数百サイクルのアクセス遅延を演算と重ねて隠蔽します。"),
    ("struct_padding", "C/C++/Rust で構造体のフィールドを大きい型から降順に並べるメモリ上の利点は何ですか？",
     "Why does ordering struct fields from largest to smallest alignment save memory in C/Rust?",
     "コンパイラが各フィールドのメモリアラインメント要件を満たすために挿入する無駄なパディングバイトを最小化でき、構造体サイズ縮小によって配列全体のキャッシュ効率が上がるためです。"),
    ("copy_elision_rvo", "C++ の NRVO（Named Return Value Optimization）が有効になると何が省略されますか？",
     "What overhead does Named Return Value Optimization (NRVO) eliminate in C++?",
     "関数内のローカル変数を呼び出し元の戻り値格納スロットへ直接構築することで、返却時のコピーコンストラクタやムーブコンストラクタ呼び出しとデストラクタ実行を省略します。"),
    ("bitfield_flags", "複数ブール設定を個別の `bool` 配列ではなくビットマスク（Bitflags）で保持する利点は何ですか？",
     "Why represent multiple boolean options as a bitmask instead of separate boolean fields?",
     "最大 64 個のフラグを単一の 64 ビット整数レジスタに圧縮でき、メモリ占有を減らしつつビット演算（AND/OR/XOR）の 1 命令で複数条件を同時判定・更新できるためです。"),
    ("endianness_net", "ネットワークプロトコルやバイナリファイルでエンディアン（バイトオーダー）を明示規定する理由は何ですか？",
     "Why must binary file formats and network protocols specify explicit endianness?",
     "リトルエンディアン機とビッグエンディアン機の間で複数バイト整数を誤解釈するのを防ぎ、異なる CPU アーキテクチャ間でも同一バイナリを正確に読み書きするためです。"),
    ("canary_release", "本番デプロイで一括切替せず段階的リリース＋即時切り戻しを使う利点は何ですか？",
     "What is the operational benefit of staged rollouts paired with instant reversion?",
     "新バージョンをまず一部トラフィックで実測検証し、異常検知時は設定切替だけで即座に旧安定版へ戻せるため、障害の影響範囲（Blast Radius）と復旧時間（MTTR）を最小化できます。"),
    ("golden_test", "シリアライザやコンパイラでゴールデンファイルテスト（Snapshot Testing）を行う目的は何ですか？",
     "Why use golden-file (snapshot) tests for compilers or binary serializers?",
     "出力バイナリや構造化出力を既知の正解スナップショットとビット単位または構造単位で自動照合することで、意図しない ABI 破壊やフォーマット退行を即座に検出できるためです。"),
    ("deterministic_seed", "評価ベンチマークやデータ生成で乱数シードを固定する重要性は何ですか？",
     "Why is fixing random seeds critical in ML benchmarks and data pipelines?",
     "同一入力から毎回まったく同じデータ分割・サンプリング結果を再現できるため、モデル改修による純粋な性能差を乱数ゆらぎと混同せず科学的に比較検証できます。"),
    ("zero_leak_split", "学習データと評価ベンチマークの間で厳密なデータリーク検証（n-gram / 識別子除外）を行う理由は何ですか？",
     "Why enforce automated n-gram and identifier zero-leakage checks between train and eval sets?",
     "評価問題そのものや同一数値ペアの暗記による見かけ上のスコア水増しを防ぎ、未知の入力に対する真の汎化性能を正確に測定するためです。"),
    ("rust_enum_size", "Rust の `enum` で極端に大きいバリアントを `Box<T>` でラップするメモリ上の理由は何ですか？",
     "Why wrap an unusually large Rust `enum` variant in `Box<T>`?",
     "`enum` 全体のスタックサイズは最大バリアントに合わせられるため、稀な巨大バリアントだけ `Box` でヒープに逃がすことで全インスタンスのメモリ消費とムーブ時のコピー量を削減できます。"),
    ("go_escape_iface", "Go で具象型ではなくインターフェース型へ値を渡すとヒープ割り当てが増えやすい理由は何ですか？",
     "Why can passing concrete values through Go interfaces trigger heap allocations?",
     "動的呼び出し先で参照が生存し続けるかをコンパイラが静的に証明できない場合、エスケープ解析により値がヒープへ退避（ボクシング）されるためです。"),
    ("cs_value_task", "C# で高確率で同期完了する非同期メソッドの戻り値に `Task<T>` ではなく `ValueTask<T>` を使う利点は何ですか？",
     "Why use `ValueTask<T>` instead of `Task<T>` for async methods that usually complete synchronously?",
     "キャッシュヒットなどで同期完了する高速パスではヒープ上の `Task<T>` オブジェクトを一切割り当てず値型として結果を返せるため、高頻度呼び出し時の GC 負荷を大幅に抑えられます。"),
    ("cs_frozen_dict", "C# (.NET 8+) で起動時に構築して以降は読み取り専用のマップに `FrozenDictionary<K, V>` を使う利点は何ですか？",
     "Why use `FrozenDictionary<K, V>` for read-only lookup tables initialized at startup in C#?",
     "構築時にキー分布を解析して最適なハッシュ戦略と連続配列レイアウトへ固定化するため、通常の `Dictionary` より検索スループットが高く、不変ゆえにスレッドセーフでロック不要だからです。"),
    ("py_bisect", "ソート済み配列での境界探索に線形探索ではなく二分探索（`bisect`）を使う計算量上の利点は何ですか？",
     "What is the complexity advantage of binary search (`bisect`) over linear scan on sorted arrays?",
     "毎回探索範囲を半分に絞り込むため、要素数 N に対して O(N) から O(log N) へ劇的に計算量を削減できます。"),
    ("trie_prefix", "オートコンプリートや前方一致検索でハッシュテーブルより Trie（トライ木）が適する理由は何ですか？",
     "Why is a Trie better suited than a hash table for prefix autocomplete?",
     "ハッシュテーブルは完全一致しか O(1) で引けませんが、Trie は文字単位で接頭辞ノードを共有するため、入力長 L に対して O(L) で候補部分木へ到達し前方一致一覧を高速列挙できます。"),
    ("union_find", "グラフの連結成分判定やサイクル検出で Union-Find（Disjoint Set Union）が高速な理由は何ですか？",
     "Why is Union-Find with path compression and union-by-rank nearly O(1) per operation?",
     "経路圧縮とランク（サイズ）による併合を組み合わせることで木の高さが極めて浅く保たれ、1 操作あたりの償却計算量が逆アッカーマン関数 O(α(N))（実質定数時間）になるためです。"),
    ("priority_queue_dij", "ダイクストラ法で配列走査の代わりに二分ヒープ（優先度付きキュー）を使う利点は何ですか？",
     "Why use a binary heap (priority queue) in Dijkstra's shortest-path algorithm?",
     "未確定頂点から最小距離を取り出す処理が O(V) から O(log V) に短縮され、疎グラフにおける全体の計算量を O(V^2) から O((V + E) log V) へ高速化できるためです。"),
    ("monotonic_stack", "配列の各要素について「右側の最初の大きい値」を求める問題で単調スタックを使う利点は何ですか？",
     "How does a monotonic stack solve 'next greater element' in O(N) time?",
     "各要素はスタックへ最大 1 回プッシュされ最大 1 回ポップされるだけなので、二重ループの O(N^2) を避けて厳密な O(N) 線形時間で全要素の答えを求められます。"),
    ("sliding_window", "連続部分配列の最大和や条件長探索でスライディングウィンドウ法が有効な理由は何ですか？",
     "Why does the sliding window technique reduce subarray queries from O(N^2) to O(N)?",
     "左右 2 本のポインタを単調に前進させ、ウィンドウに出入りする差分要素だけを更新することで、区間全体の再計算を省き O(N) で解けるためです。"),
    ("topological_sort", "ビルドシステムやタスク依存解決でトポロジカルソートを使う目的は何ですか？",
     "Why do build systems use topological sorting on dependency graphs?",
     "有向非巡回グラフ（DAG）の前提タスクが必ず依存先より先に実行される線形順序を O(V + E) で構築でき、同時に循環依存の存在も検出できるためです。"),
    ("memoization_dp", "動的計画法（DP）やメモ化が指数時間の再帰計算を多項式時間へ落とせる理由は何ですか？",
     "How do memoization and dynamic programming avoid exponential recursion?",
     "重複して現れる同一部分問題の計算結果をテーブルへ保存・再利用することで、各状態を高々 1 回しか計算しないようにするためです。"),
    ("skip_list", "平衡二分木（赤黒木）の代わりにスキップリスト（Skip List）がインメモリ DB で選ばれる理由は何ですか？",
     "Why do in-memory stores like Redis use Skip Lists instead of Red-Black Trees?",
     "多段の確率的リンクにより平均 O(log N) の検索・挿入と高速な範囲走査を実現しつつ、複雑な木回転が不要で実装が簡潔になりロックフリー並列化もしやすいためです。"),
    ("copy_buffer_align", "DMA 転送や SIMD ロードでメモリバッファを 32B/64B 境界へアラインする理由は何ですか？",
     "Why align memory buffers to 32-byte or 64-byte boundaries for DMA or SIMD?",
     "キャッシュライン跨ぎ（split load）による追加メモリアクセスやハードウェア DMA のアラインメント例外を防ぎ、最大メモリ帯域幅を引き出せるためです。"),
    ("zero_overhead_abst", "C++ や Rust における「ゼロコスト抽象化（Zero-Cost Abstraction）」の原則とは何ですか？",
     "What does the 'zero-cost abstraction' principle mean in C++ and Rust?",
     "イテレータやジェネリクスなどの高水準抽象を使っても、コンパイル時の単相化やインライン展開によって手書きの低水準ループと同等の機械語に最適化され、使わない機能の実行時コストも発生しない設計原則です。"),
    ("monomorphization", "Rust のジェネリクス単相化（Monomorphization）の性能上の利点とトレードオフは何ですか？",
     "What is the performance benefit and trade-off of Rust generics monomorphization?",
     "具象型ごとに専用コードを生成してインライン展開できるため仮想関数テーブル（vtable）経由の動的呼び出しオーバーヘッドがゼロになりますが、その分バイナリサイズとコンパイル時間が増えるトレードオフがあります。"),
    ("vtable_dyn", "Rust の `dyn Trait` や C++ の仮想関数で仮想関数テーブル（vtable）経由の動的呼び出しを使うべき場面は何ですか？",
     "When should polymorphic virtual calls (`dyn Trait` / vtable) be preferred over static generics?",
     "異なる具象型を同一コレクションに混在させたい場合やプラグイン境界のように実行時まで型が確定しない場面、または単相化によるバイナリ肥大化を抑えたい場合に有効です。"),
    ("utf8_vs_utf16", "内部テキスト表現で UTF-16 より UTF-8 がシステムソフトウェアで好まれる理由は何ですか？",
     "Why do modern systems languages (Rust, Go) prefer UTF-8 over UTF-16 internally?",
     "ASCII 文字が 1 バイトで済みメモリ・通信効率が高く、エンディアン依存がなく、C API やファイル・ネットワークプロトコルとの相互変換コピーを最小化できるためです。"),
    ("small_buffer_io", "ファイル読み書きで 1 バイトずつシステムコールを呼ばず `BufferedReader`/`BufWriter` を使う理由は何ですか？",
     "Why wrap file streams in `BufferedReader` or `BufWriter` instead of issuing unbuffered reads/writes?",
     "ユーザー空間のバッファ（例: 8 KiB）へデータをまとめてから 1 回のシステムコールを発行することで、ユーザー空間・カーネル空間間のコンテキストスイッチ回数を数千分の 1 に削減できるためです。"),
    ("io_uring_batch", "Linux の `io_uring` が従来の非同期 I/O や `epoll` より高スループットな理由は何ですか？",
     "How does Linux `io_uring` achieve higher I/O throughput than traditional `epoll` loops?",
     "ユーザー空間とカーネル空間で共有するリングバッファ（SQ/CQ）経由で複数 I/O 要求をバッチ投入・完了回収できるため、1 操作ごとのシステムコール呼び出しとメモリコピーを大幅に削減できます。"),
    ("read_mostly_cache", "更新頻度が低く読み取りが多い設定をアプリ内ローカルキャッシュしつつ整合性を保つ定番手法は何ですか？",
     "How can applications cache read-mostly config locally without serving indefinitely stale data?",
     "TTL（有効期限）とバージョン番号/ETag 検証、または更新イベントによるキャッシュ無効化を組み合わせ、読み取りはメモリから O(1) で返しつつ変更時の鮮度を担保します。"),
    ("write_through_back", "キャッシュ戦略における Write-Through と Write-Back の違いは何ですか？",
     "What is the difference between Write-Through and Write-Back caching?",
     "Write-Through はキャッシュと永続ストレージへ同時書き込みするため耐久性・整合性が高い代わりに書き込み遅延が増えます。Write-Back はキャッシュのみ更新して後で非同期反映するため高速ですが、障害時のデータ消失対策が必要です。"),
    ("optimistic_lock", "データベース更新で悲観的ロックより楽観的ロック（バージョン列比較）が向く場面は何ですか？",
     "When is optimistic locking (version-column CAS) preferred over pessimistic row locks?",
     "同一行への同時更新競合が稀な環境では、読み取り中に DB ロックを保持せず更新時の `WHERE version = ?` で整合性検証するだけで済むため、ロック待ちとデッドロックを大幅に減らせます。"),
    ("cursor_pagination", "大規模テーブルのページネーションで `OFFSET` ではなくカーソル（Keyset）方式を使う理由は何ですか？",
     "Why is cursor (keyset) pagination much faster than `OFFSET` on deep pages?",
     "`OFFSET 100000` は先頭 10 万行を毎回読み飛ばす O(N) コストがかかりますが、カーソル方式は `WHERE id > last_id` でインデックスから直接位置決めできるため、何ページ目でも O(log N) で一定速度を保てます。"),
    ("n_plus_one_sql", "ORM 利用時に発生する N+1 クエリ問題の原因と解決策は何ですか？",
     "What causes the N+1 query problem in ORMs, and how is it fixed?",
     "親レコードを 1 回のクエリで N 件取得した後、ループ内で子レコードを 1 件ずつ追加クエリしてしまうことで合計 N+1 回の DB 往復が起きる問題で、`JOIN` や `WHERE parent_id IN (...)` の一括取得（Eager Loading）で解消します。"),
    ("dead_letter_queue", "非同期メッセージ処理でデッドレターキュー（DLQ）を設ける目的は何ですか？",
     "What is the role of a Dead-Letter Queue (DLQ) in event-driven architectures?",
     "フォーマット不正などで何度リトライしても失敗するポイズンメッセージを隔離して退避することで、後続の正常メッセージ処理が詰まるのを防ぎつつ、後から原因調査と再処理を可能にします。"),
    ("outbox_pattern", "DB 更新とメッセージブローカーへのイベント発行の整合性を保つ Outbox パターンとは何ですか？",
     "How does the Transactional Outbox pattern guarantee reliable event publishing?",
     "業務データの更新と同じ DB トランザクション内で Outbox テーブルへイベントを記録し、別リレー処理が未送信イベントをブローカーへ配信することで、DB 反映とイベント送信の片方失敗による不整合を防ぎます。"),
    ("structured_log", "運用ログをプレーンテキストではなく JSON などの構造化ログで出力する利点は何ですか？",
     "Why emit structured JSON logs instead of free-form plain-text log lines?",
     "タイムスタンプ・リクエスト ID・エラーコード・レイテンシ等のフィールドを正規表現パースなしで機械検索・集計・アラート化でき、障害原因の横断追跡が格段に速くなるためです。"),
    ("keepalive_http", "HTTP Keep-Alive（持続的接続）が Web API のレスポンス時間を短縮する仕組みは何ですか？",
     "How does HTTP Keep-Alive reduce API request latency?",
     "複数リクエストで既存の TCP/TLS 接続を再利用することで、リクエストごとの 3-way ハンドシェイク・TLS ネゴシエーション・TCP スロースタートの遅延を省けます。"),
    ("etag_304", "HTTP の `ETag` と `If-None-Match` ヘッダによる条件付きリクエストの利点は何ですか？",
     "How do `ETag` and `If-None-Match` save bandwidth in HTTP APIs?",
     "リソースが未変更ならサーバーが本体を送らず軽量な `304 Not Modified` だけを返すため、ネットワーク帯域とクライアント側の再パースコストを節約できます。"),
    ("cors_preflight", "ブラウザがクロスオリジン通信前に CORS プリフライト（`OPTIONS`）リクエストを送る理由は何ですか？",
     "Why do browsers send a CORS preflight `OPTIONS` request before certain cross-origin calls?",
     "カスタムヘッダや `PUT`/`DELETE` 等の副作用を伴うリクエストを実行する前に、対象サーバーが呼び出し元オリジンとメソッドを明示的に許可しているか事前確認してセキュリティを保護するためです。"),
    ("csrf_token", "Cookie ベース認証で CSRF（クロスサイトリクエストフォージェリ）トークンが有効な理由は何ですか？",
     "How does an anti-CSRF token protect cookie-authenticated endpoints?",
     "ブラウザが自動送信してしまうセッション Cookie だけでなく、同一オリジンからしか読み取れない予測不能なトークンをリクエストヘッダ等で照合することで、外部サイトからのなりすまし送信を遮断します。"),
    ("jwt_vs_session", "ステートレス JWT 認証とサーバー側セッション認証の主なトレードオフは何ですか？",
     "What is the main trade-off between stateless JWTs and server-side sessions?",
     "JWT は署名検証だけで DB 照会なしにスケールしやすい反面、有効期限前の即時失効（ログアウト・鍵漏えい対応）が難しくサイズも大きくなります。サーバーセッションは即時無効化が容易な代わりに状態共有ストアが必要です。"),
    ("argon2_password", "パスワード保存に SHA-256 ではなく Argon2id や bcrypt を使う理由は何ですか？",
     "Why must passwords be hashed with Argon2id or bcrypt instead of plain SHA-256?",
     "SHA-256 は GPU で毎秒数十億回総当たり計算できるため脆弱ですが、Argon2id はソルト付与に加えて意図的なメモリ消費と計算負荷（メモリハード性）を課すことでオフライン総当たり攻撃を極めて困難にします。"),
    ("const_time_cmp", "HMAC 署名や秘密トークンの照合で通常の文字列比較ではなく定数時間比較を使う理由は何ですか？",
     "Why use constant-time comparison when verifying HMAC signatures or API secrets?",
     "通常の比較は不一致文字で即座に終了するため応答時間の微小な差から秘密値を推測するタイミング攻撃（Timing Attack）が可能になりますが、定数時間比較は常に全バイトを走査して情報漏えいを防ぎます。"),
    ("sandbox_least_priv", "プラグインや外部パッケージ実行時に最小権限の原則（純粋データ分離）を徹底する理由は何ですか？",
     "Why enforce pure-data isolation and least privilege for user-installed mods or plugins?",
     "実行可能コード（DLL/スクリプト）の混入を禁止しデータのみに限定することで、任意コード実行（RCE）やホスト権限乗っ取りのリスクを構造的に排除できるためです。"),
    ("atomic_file_write", "設定ファイルを直接上書きせず一時ファイルへ書いてから `rename`/`replace` する理由は何ですか？",
     "Why write configuration files to a temp file and atomically rename them instead of overwriting in place?",
     "書き込み途中のクラッシュや電源断が起きてもファイルが途中切れの破損状態にならず、OS のアトミック置換により常に完全な旧版か完全な新版のどちらか一方が保たれるためです。"),
    ("mmap_vs_read_small", "数 KB 程度の小さなファイルを 1 回だけ読む場合に `mmap` より通常の `read()` が有利な理由は何ですか？",
     "Why is regular `read()` often faster than `mmap()` for reading a tiny file once?",
     "`mmap` はページテーブル構築・ページフォルト処理・`munmap` 時の TLB シュートダウンの固定コストがかかるため、数 KB の単発読み込みでは単純な `read()` 1 回の方がオーバーヘッドが小さいからです。"),
    ("numa_locality", "マルチソケットサーバーで NUMA ローカリティを意識してメモリとスレッドを配置する理由は何ですか？",
     "Why does NUMA locality matter on multi-socket servers?",
     "自 CPU ソケット直結のローカル RAM へのアクセスは高速ですが、他ソケット経由のリモート RAM アクセスはレイテンシ増とインターコネクト帯域競合を起こすため、スレッドと確保メモリを同一ノードに揃えることで性能を保てます。"),
    ("hugepages_tlb", "巨大なインメモリ DB や LLM 推論で HugePages（2MB ページ）を使うと高速化する理由は何ですか？",
     "How do HugePages (2 MB pages) improve performance for large memory-intensive workloads?",
     "通常の 4 KB ページに比べて同じメモリ容量をカバーするのに必要なページ数が 512 分の 1 になるため、CPU の TLB キャッシュミスとアドレス変換オーバーヘッドを大幅に削減できます。"),
    ("copy_elision_vec", "C++ の `std::vector` で要素追加前に `reserve()` を呼ぶと高速になる理由は何ですか？",
     "Why does calling `std::vector::reserve()` before pushing many elements improve performance?",
     "容量不足のたびに発生する配列の再確保（ヒープ割り当て）と全既存要素のムーブ・コピーの連鎖を防ぎ、事前確保した連続領域へ O(1) で直接構築できるためです。"),
    ("rust_vec_with_cap", "Rust で件数が分かっているときに `Vec::new()` ではなく `Vec::with_capacity(n)` を使う利点は何ですか？",
     "Why prefer `Vec::with_capacity(n)` over `Vec::new()` in Rust when the output size is known?",
     "要素追加途中の複数回のヒープ再割り当てとバッファコピーを完全に省き、1 回の確保だけで済ませられるため実行時間とメモリ断片化を抑えられます。"),
    ("string_builder", "ループ内で文字列を `+` 連結する代わりに `StringBuilder` や `join()` を使う理由は何ですか？",
     "Why use `StringBuilder` or `join()` instead of repeated `+` string concatenation in a loop?",
     "不変文字列の `+` 連結は毎回新しいバッファを割り当ててそれまでの全文字をコピーするため O(N^2) になりますが、可変バッファや `join()` は総長分の 1 回の領域へ追記するため O(N) で済みます。"),
    ("lazy_init_once", "重い初期化処理に `OnceLock` / `Lazy<T>` を使う利点は何ですか？",
     "What is the benefit of `OnceLock` or `Lazy<T>` for heavy singleton resources?",
     "アプリ起動時のコールドスタート遅延を増やさず、実際に最初に必要になった瞬間にだけスレッドセーフに 1 回限り初期化できるためです。"),
    ("weak_ref_cycle", "参照カウント方式（`Rc`/`Arc`/`shared_ptr`）で循環参照によるメモリリークを防ぐ仕組みは何ですか？",
     "How do weak references (`Weak` / `weak_ptr`) prevent memory leaks in reference-counted graphs?",
     "強参照の循環は参照カウントが 0 にならず解放されませんが、逆方向リンクを所有権を持たない弱参照にすることで強参照カウントを増やさず循環を断ち切り、安全に解放できます。"),
    ("generational_gc", "世代別ガベージコレクタ（Generational GC）が全体の停止時間を短縮できる理由は何ですか？",
     "Why do generational garbage collectors reduce average pause times?",
     "「多くのオブジェクトは生成直後にすぐ不要になる」という世代仮説に基づき、小さな新世代（Young Gen）だけを頻繁かつ短時間で回収し、長寿命な旧世代の重い全走査回数を減らせるためです。"),
    ("incremental_mark", "並列・インクリメンタル GC のライトバリア（Write Barrier）の役割は何ですか？",
     "What is the role of a write barrier in concurrent or incremental garbage collectors?",
     "GC のマーク処理と並行してアプリスレッドが参照を書き換えた際に変更を記録（SATB やカードテーブル更新）することで、生存中オブジェクトの見落とし（誤回収）を防ぐためです。"),
    ("zero_copy_slice_go", "Go で巨大スライスから小さな部分スライスを長期保持するときに `copy()` すべき場合がある理由は何ですか？",
     "Why can holding a tiny sub-slice of a huge Go slice cause a memory leak, and how is it fixed?",
     "部分スライスが元の巨大な基底配列全体へのポインタを保持し続けるため GC が元配列を解放できなくなります。長期保持する小スライスは新しい配列へ明示的に `copy()` して元配列との参照を切ります。"),
    ("py_dict_order", "Python 3.7 以降の `dict` がハッシュ探索と挿入順保持を省メモリで両立できる内部構造は何ですか？",
     "How does Python 3.7+ compact `dict` preserve insertion order while using less memory?",
     "ハッシュ値からインデックスを引く疎な配列と、挿入順にエントリ（hash, key, value）を密に詰めた配列の 2 層構造に分離することで、空きスロットのメモリ無駄を減らしつつ O(1) 探索と挿入順走査を両立しています。"),
    ("py_tuple_vs_list", "Python で変更しない固定シーケンスに `list` より `tuple` を使う利点は何ですか？",
     "Why is a Python `tuple` lighter and safer than a `list` for fixed records?",
     "`tuple` は不変なため将来拡張用の余剰キャパシティを確保せずメモリ消費が少なく、ハッシュ可能で辞書のキーにも使え、意図しない書き換えも防げます。"),
    ("rust_result_vs_ex", "Rust が例外機構の代わりに `Result<T, E>` と `?` 演算子を採用している利点は何ですか？",
     "What are the advantages of Rust's `Result<T, E>` over runtime exceptions?",
     "失敗し得る処理が関数シグネチャの型に明示されるため呼び出し側でのエラー処理漏れをコンパイル時に防げ、正常パスでの例外アンワインド用ランタイムコストも発生しません。"),
    ("cpp_span_bounds", "C 言語の `(const uint8_t* ptr, size_t len)` ペアより C++20 `std::span` が安全な理由は何ですか？",
     "Why is C++20 `std::span` safer than passing raw `(pointer, length)` pairs?",
     "ポインタと長さを単一の値型に束ねて取り違えやサイズ不一致バグを防ぎつつ、範囲 for ループやサブスパン取得をゼロオーバーヘッドで利用できるためです。"),
    ("db_index_select", "カーディナリティ（値の種類数）が極めて低い列（例: boolean）に単独 B-Tree インデックスを貼っても効きにくい理由は何ですか？",
     "Why is a standalone B-Tree index rarely effective on a low-cardinality boolean column?",
     "ヒット行数がテーブル全体の大部分を占めるため、インデックス経由のランダムアクセスよりテーブル全件のシーケンシャルスキャンの方がディスク I/O 効率が高くなりオプティマイザに選ばれにくいためです。"),
    ("composite_idx_left", "複合インデックス `(a, b, c)` が `WHERE b = 1` だけのクエリで効きにくい理由は何ですか？",
     "Why can a composite B-Tree index `(a, b, c)` not efficiently serve a `WHERE b = 1` query alone?",
     "B-Tree は最左列 `a` を第一キーとしてソートされているため、`a` の条件がないと `b = 1` のエントリがツリー全体に分散してしまい、先頭プレフィックス探索（Leftmost Prefix Rule）が機能しないためです。"),
    ("query_plan_explain", "SQL の `EXPLAIN ANALYZE` で確認すべき最も重要な指標は何ですか？",
     "What are the most important things to inspect in `EXPLAIN ANALYZE` output?",
     "実際の実行時間・取得行数と推定行数の乖離（統計情報ズレ）、意図しない全表走査（Seq Scan）やディスクソート、およびネスト結合での反復回数の爆発を確認します。"),
    ("read_replica_lag", "読み取り専用レプリカ（Read Replica）へ負荷分散する際に注意すべき一貫性問題は何ですか？",
     "What consistency pitfall occurs when routing reads to an asynchronous DB read replica?",
     "非同期レプリケーション遅延（Replication Lag）により、ユーザー自身が直前に書き込んだ更新がレプリカへ反映される前に読み取ってしまい古い状態が見える（Read-Your-Writes 違反）問題です。"),
    ("sharding_hot_key", "分散データベースのシャーディングでホットキー（Hot Partition）が起きる原因と対策は何ですか？",
     "What causes hot partitions in sharded databases, and how can they be mitigated?",
     "特定の人気ユーザー ID や現在日付などにアクセスが集中すると 1 シャードだけ過負荷になります。キーへのソルト付与（書き込み分散）や前段キャッシュ導入で負荷を平準化します。"),
    ("idempotent_consumer", "メッセージキューの At-Least-Once 配信で重複メッセージによる不具合を防ぐ設計は何ですか？",
     "How do consumers stay safe under At-Least-Once message delivery?",
     "メッセージ ID を処理済みテーブルで重複排除するか、状態遷移を何度適用しても結果が変わらない冪等（Idempotent）な更新処理として実装します。"),
    ("saga_compensation", "複数マイクロサービスにまたがる分散更新で 2 相コミット（2PC）の代わりに Saga パターンを使う理由は何ですか？",
     "Why prefer the Saga pattern over Two-Phase Commit (2PC) across microservices?",
     "2PC はネットワーク遅延中も全サービスの DB ロックを保持し可用性を損ないますが、Saga は各サービスのローカル取引を順次実行し失敗時のみ補償トランザクションで巻き戻すため高い可用性と疎結合を保てます。"),
    ("rate_limit_sliding", "レート制限で固定ウィンドウよりスライディングウィンドウログ/カウンタが優れる点は何ですか？",
     "Why does a sliding-window rate limiter avoid boundary spikes seen in fixed-window limiters?",
     "固定ウィンドウでは境界の前後 1 秒間に上限の 2 倍のバーストが通過してしまいますが、スライディングウィンドウは直近の連続時間幅で件数を評価するため境界スパイクを平滑化できます。"),
    ("health_live_ready", "コンテナオーケストレーションで Liveness Probe と Readiness Probe を分ける理由は何ですか？",
     "Why separate Liveness and Readiness probes in container orchestration?",
     "Readiness は一時的な依存障害やウォームアップ中にロードバランサからのトラフィック流入だけを一時停止する一方、Liveness はデッドロック等の回復不能状態に限ってコンテナ再起動を行うため、無駄な再起動連鎖を防げます。"),
    ("zero_downtime_mig", "無停止デプロイで DB スキーマ変更を行う際の Expand-and-Contract パターンとは何ですか？",
     "How does the Expand-and-Contract pattern enable zero-downtime database schema migrations?",
     "まず新列を追加して旧・新両バージョンのアプリが共存できる状態を作り、バックフィルとアプリ全面切替が完了した後の別フェーズで初めて旧列を削除するため、切替中のエラーやサービス停止を防げます。"),
    ("feature_flag_decouple", "フィーチャーフラグで「デプロイ」と「機能リリース」を分離する利点は何ですか？",
     "What is the benefit of decoupling code deployment from feature release using feature flags?",
     "本番環境へコードを安全に先行配置したうえで段階的ロールアウトや即時のキルスイッチ遮断ができるため、再デプロイを待たずに障害を秒単位で切り離せます。"),
    ("chaos_fault_inject", "ステージングや本番でタイムアウト・障害注入テストを行う目的は何ですか？",
     "Why perform fault-injection testing (latency/error injection) on distributed systems?",
     "リトライ嵐・サーキットブレーカー誤設定・フォールバック経路の未検証バグといった正常系テストでは見つからない弱点を、実際の障害前に発見・修正するためです。"),
    ("memory_leak_prof", "長期常駐デーモンのメモリリーク調査で Working Set だけでなく Private Bytes / USS を監視する理由は何ですか？",
     "Why monitor Private Bytes / USS in addition to Working Set when profiling a resident daemon?",
     "Working Set には他プロセスと共有する DLL や OS キャッシュが含まれ変動しやすい一方、Private Bytes / USS はそのプロセス固有の消費メモリを示すため、真のヒープリークを正確に特定できます。"),
    ("flamegraph_cpu", "CPU プロファイリングでフレームグラフ（Flame Graph）がボトルネック特定に優れる理由は何ですか？",
     "Why are Flame Graphs effective for locating CPU bottlenecks?",
     "コールスタックの深さを縦軸、各関数が CPU 時間を占めた割合を横幅で可視化するため、最も広く時間を消費しているホットパスを直感的に一目で特定できます。"),
    ("p99_vs_avg", "API レイテンシ監視で平均値（Average）だけでなく P95 / P99 テールレイテンシを追う理由は何ですか？",
     "Why track P95 and P99 tail latencies instead of only average latency?",
     "平均値は稀だが深刻な GC 停止・ロック競合・キャッシュミスによる極端な遅延を隠してしまいますが、P99 は実際にユーザーが体感する最悪側の品質劣化を敏感に捉えられます。"),
    ("open_addressing", "キャッシュ効率を重視するハッシュテーブルでチェイン法よりオープンアドレス法（Robin Hood / SwissTable）が高速な理由は何ですか？",
     "Why are open-addressing hash tables (like SwissTable) often faster than separate chaining?",
     "連結リストのノードごとのヒープ割り当てとポインタ追跡を避け、単一の連続配列内でプローブするため CPU キャッシュヒット率が高く、さらに SIMD で複数メタデータバイトを並列比較できるためです。"),
    ("bit_packing_int4", "INT4 量子化重みをメモリ上で 2 要素まとめて 1 バイトにパッキングする利点は何ですか？",
     "Why pack two INT4 weights into a single byte in quantized LLM runtimes?",
     "FP16 比で重みのメモリ容量とデコード時のメモリ帯域転送量を 4 分の 1 に圧縮でき、メモリ帯域律速なエッジ推論・NPU 推論のスループットを直接引き上げられるためです。"),
    ("quant_scale_est", "Post-Training Quantization で AWQ や Scale Estimation が単純な RTN より精度を保てる理由は何ですか？",
     "Why do AWQ and Scale Estimation preserve INT4 accuracy better than naive RTN quantization?",
     "キャリブレーション入力に対する活性化の大きさや出力誤差を考慮して重要チャネルのスケールを最適化するため、推論結果への影響が大きい重み方向での量子化誤差を劇的に抑えられるためです。"),
    ("calib_stratified", "量子化キャリブレーションデータセットを単一ドメインではなく層別（Stratified）構成にする理由は何ですか？",
     "Why use a stratified multi-domain calibration dataset for INT4 quantization?",
     "キャリブレーションが一部のタスクに偏ると他タスク（計算・一般知識・JSON・長文抽出等）の活性化分布が反映されずスケールが歪むため、全利用パターンの統計を均等にカバーすることで精度崩壊を防ぎます。"),
    ("dynamic_prefill", "NPU 推論で固定最大長パディングの代わりに動的チャンク Prefill（例: chunk=512）を使う利点は何ですか？",
     "Why does dynamic chunked prefill (e.g., chunk=512) speed up short-prompt NPU inference?",
     "短いプロンプトを毎回最大コンテキスト長（例: 2048）まで無駄にゼロパディングして計算する代わりに、必要最小限の 512 トークンチャンク単位で前処理できるため、TTFT と分類レイテンシを半分以下に短縮できます。"),
    ("shared_embed_head", "分類用の軽量ヘッドを既存の語彙出力行列と融合（Shared Output Projection）する利点は何ですか？",
     "What is the benefit of fusing a small classification head into the shared output projection on NPU?",
     "追加の専用計算グラフや別推論パスを起動せず既存の単一モデルコンパイル内で 1 ステップ出力として完結でき、メモリ増加ほぼゼロかつ通常生成への 0-ULP 影響ゼロを維持できるためです。"),
]

assert len(_CS_MECHANISM_TOPICS) >= 150, f"Expected >= 150 CS mechanism topics, got {len(_CS_MECHANISM_TOPICS)}"
_CS_MECHANISM_TOPICS = _CS_MECHANISM_TOPICS[:150]


def _generate_family2_cs_mechanism(
    rng: random.Random,
    target_count: int = 450,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    # 150 topics x 3 variants (ja_natural_default, concise_tech_ja, english_code_raw) = 450
    for idx, (tid, ja_q, en_q, ja_fb) in enumerate(_CS_MECHANISM_TOPICS):
        variants = [
            ("ja_natural", "ja_natural_default", ja_q, ja_fb, True),
            ("ja_concise", "concise_tech_ja", ja_q.replace("何ですか？", "仕組みを含めて簡潔に答えてください。"), ja_fb, True),
            ("en_concise", "english_code_raw", en_q, ja_fb, True),
        ]
        for vtag, persona_id, q_txt, fb_txt, needs_harv in variants:
            if len(records) >= target_count:
                break
            records.append(
                {
                    "sample_id": f"f14_cs_{tid}_{vtag}_{len(records)+1:04d}",
                    "category": "stage14f_cs_mechanism_qa",
                    "sub_category": f"{tid}_{vtag}",
                    "source": "teacher_28l_harvest_pending_14f" if needs_harv else "curated_concrete_ja_14f",
                    "needs_teacher_harvest": needs_harv,
                    "fallback_answer": fb_txt,
                    "messages": [
                        {"role": "system", "content": _direct_system_prompt(persona_id)},
                        {"role": "user", "content": q_txt},
                        {"role": "assistant", "content": fb_txt},
                    ],
                }
            )
    rng.shuffle(records)
    assert len(records) == target_count, f"Family 2 expected {target_count}, got {len(records)}"
    return records


# =============================================================================
# 4. Family 3: Distractor-Resistant Multi-Numeric Spec Synthesis (450)
# =============================================================================

_SYNTH_PROJECTS = (
    "FluxBridge", "PulseCache", "VortexCodec", "StrataKV", "LumenRT",
    "KestrelDB", "PrismBus", "ChronoPipe", "QuartzVM", "CobaltIO",
    "SignalMesh", "GraniteFS", "CobaltNet", "DriftStore", "TrellisMQ",
    "BorealRPC", "CinderDB", "HelixSched", "VectorGrid", "NimbusKV",
    "SableEngine", "RiftStream", "ArborCache", "MirageCodec", "LatticeIO",
    "OnyxBus", "BeaconStore", "VertexPool", "AnchorDB", "KiteRT",
)

def _generate_family3_multinumeric_synth(
    rng: random.Random,
    target_count: int = 450,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    personas = ("ja_natural_default", "concise_tech_ja", "english_code_raw")

    for i in range(target_count):
        proj = _SYNTH_PROJECTS[i % len(_SYNTH_PROJECTS)]
        tag_num = 100 + i
        persona_id = personas[i % len(personas)]
        pattern = i % 3

        if pattern == 0:
            # Pattern A: Socket/Adapter layer indices + module dim vs backbone hidden dim distractor!
            total_layers = rng.choice([20, 24, 28, 32, 36])
            backbone_dim = rng.choice([1024, 1536, 2048, 3072, 4096])
            ffn_dim = backbone_dim * 3
            tap_a = rng.choice([2, 3, 5, 6])
            tap_b = rng.choice([11, 12, 13, 15, 16])
            module_dim = rng.choice([96, 128, 160, 192, 320, 384])  # intentionally avoid 256
            gate_dim = rng.choice([32, 48, 80, 96])
            vocab_k = rng.choice([32000, 48000, 64000])
            c1_id = f"{proj.lower()}_arch_{tag_num}"
            c2_id = f"{proj.lower()}_bridge_{tag_num}"
            facts = [
                f"[{c1_id} | {proj} Backbone Spec]: {proj} の基本バックボーンは全 {total_layers} 層構成で、"
                f"内部隠れ次元（hidden_size）は {backbone_dim}、FFN 中間次元は {ffn_dim}、語彙数は {vocab_k} トークンである。",
                f"[{c2_id} | {proj} External Memory Tap Spec]: 外部記憶ブリッジ（{proj}Bridge）の接続層は "
                f"Tap-A が Layer {tap_a}、Tap-B が Layer {tap_b} に配置される。"
                f"ブリッジの埋め込み次元（bridge_dim）は {module_dim}、ゲート射影次元は {gate_dim} である。",
            ]
            if persona_id == "english_code_raw":
                q = f"In {proj}, what are the Tap-A layer, Tap-B layer, and the external bridge dimension (`bridge_dim`)?"
                ans = (
                    f"- **Tap-A Layer**: Layer {tap_a}\n"
                    f"- **Tap-B Layer**: Layer {tap_b}\n"
                    f"- **External Bridge Dimension (`bridge_dim`)**: {module_dim}"
                )
            else:
                q = f"{proj} における外部記憶ブリッジの接続層（Tap-A / Tap-B）と、ブリッジ埋め込み次元（bridge_dim）を正確に教えてください。"
                ans = (
                    f"- **Tap-A 接続層**: Layer {tap_a}\n"
                    f"- **Tap-B 接続層**: Layer {tap_b}\n"
                    f"- **ブリッジ埋め込み次元（bridge_dim）**: {module_dim}（バックボーン hidden_size={backbone_dim} とは別値）"
                )

        elif pattern == 1:
            # Pattern B: Adapter rank vs file size MB vs slot count vs switch latency ms (4 attributes amidst distractors!)
            rank_r = rng.choice([4, 8, 12, 24, 32, 48])  # avoid 16
            file_mb = rng.choice(["0.8 MB", "1.2 MB", "1.8 MB", "2.4 MB", "3.6 MB", "4.2 MB"])
            target_tail = rng.choice([2, 3, 5, 6, 8])
            max_slots = rng.choice([3, 4, 5, 6, 8])
            switch_ms = rng.choice(["0.5 ms", "2 ms", "3 ms", "4 ms", "5 ms"])
            queue_cap = rng.choice([32, 64, 128])
            timeout_ms = rng.choice([250, 500, 1000])
            c1_id = f"{proj.lower()}_adapter_{tag_num}"
            c2_id = f"{proj.lower()}_sched_{tag_num}"
            facts = [
                f"[{c1_id} | {proj} Micro-Adapter Spec]: {proj} の Micro-Adapter は末尾 {target_tail} 層に適用され、"
                f"低ランク次元（ランク）は r={rank_r}、ディスク上の標準ファイルサイズは {file_mb} である。",
                f"[{c2_id} | {proj} Slot Scheduler]: ランタイムの最大同時アクティブスロット数は {max_slots} スロット、"
                f"ホットスワップ切替目標時間は {switch_ms}（待機キュー上限 {queue_cap}、タイムアウト {timeout_ms} ms）と規定される。",
            ]
            if persona_id == "english_code_raw":
                q = f"For {proj} Micro-Adapter, list its rank, target layers, max concurrent slots, and switch latency target."
                ans = (
                    f"- **Rank**: r={rank_r}\n"
                    f"- **Target Layers**: last {target_tail} layers\n"
                    f"- **Max Concurrent Slots**: {max_slots} slots\n"
                    f"- **Switch Latency Target**: {switch_ms}"
                )
            else:
                q = f"{proj} の Micro-Adapter について、ランク・対象層・最大同時スロット数・切替目標時間の4項目を正確に答えてください。"
                ans = (
                    f"- **ランク**: r={rank_r}\n"
                    f"- **対象層**: 末尾 {target_tail} 層\n"
                    f"- **最大同時スロット数**: {max_slots} スロット\n"
                    f"- **切替目標時間**: {switch_ms}"
                )

        else:
            # Pattern C: Binary container header/magic/record size vs payload/page/block distractors!
            magic = f"{proj[:3].upper()}{rng.choice([2, 3, 4, 7, 9])}"
            hdr_b = rng.choice([32, 48, 80, 96, 128])
            meta_b = rng.choice([8, 12, 16])
            payload_b = rng.choice([128, 192, 224, 320, 384, 512])  # avoid 256
            rec_b = payload_b + meta_b  # avoid 264 since payload_b != 256
            page_b = rng.choice([4096, 8192, 16384])
            max_files = rng.choice([16, 32, 64])
            c1_id = f"{proj.lower()}_bin_{tag_num}"
            c2_id = f"{proj.lower()}_io_{tag_num}"
            facts = [
                f"[{c1_id} | {proj} Binary Container Format]: `.{proj[:3].lower()}` コンテナファイルの先頭マジック文字列は `{magic}`（4B）、"
                f"ヘッダ長は {hdr_b} bytes、各エントリの固定合計サイズ（ENTRY_SIZE / record size）は {rec_b} bytes "
                f"（内訳: メタヘッダ {meta_b} bytes + int8[{payload_b}] ペイロード {payload_b} bytes）である。",
                f"[{c2_id} | {proj} I/O Page Alignment]: OS ページ境界は {page_b} bytes、同時オープン上限は {max_files} ファイルに設定される。",
            ]
            if persona_id == "english_code_raw":
                q = f"What are the magic string, header length (bytes), and total fixed ENTRY_SIZE (bytes) of the `.{proj[:3].lower()}` container in {proj}?"
                ans = (
                    f"- **Magic**: `{magic}`\n"
                    f"- **Header Length**: {hdr_b} bytes\n"
                    f"- **Fixed Entry Size (ENTRY_SIZE)**: {rec_b} bytes (meta {meta_b}B + payload {payload_b}B)"
                )
            else:
                q = f"{proj} の `.{proj[:3].lower()}` コンテナにおけるマジック文字列・ヘッダ長（bytes）・固定エントリサイズ（ENTRY_SIZE・何bytesか）を正確に教えてください。"
                ans = (
                    f"- **マジック文字列**: `{magic}`\n"
                    f"- **ヘッダ長**: {hdr_b} bytes\n"
                    f"- **固定エントリサイズ（ENTRY_SIZE）**: {rec_b} bytes（メタ {meta_b}B + ペイロード {payload_b}B の合計）"
                )

        user_msg = f"[USER_QUERY]: {q}\n[VERIFIED_FACTS]:\n" + "\n".join(f"- {f}" for f in facts)
        records.append(
            {
                "sample_id": f"f14_mnum_{pattern}_{i+1:04d}",
                "category": "stage14f_multinumeric_synth",
                "sub_category": f"distractor_pattern_{pattern}",
                "source": "deterministic_gold_14f",
                "needs_teacher_harvest": False,
                "messages": [
                    {"role": "system", "content": _grounded_synth_system_prompt(persona_id)},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": ans},
                ],
            }
        )

    assert len(records) == target_count, f"Family 3 expected {target_count}, got {len(records)}"
    return records


def generate_stage14f_zero_leak_augmentation(
    *,
    seed: int = 20261227,
    cache_path: Path | None = DEFAULT_STAGE14F_AUG_CACHE,
    force: bool = False,
) -> dict[str, Any]:
    """Generate (+1,440: 1,296 train / 144 val) zero-leak Track 14F-2 dataset and enforce all leak guards."""
    if cache_path is not None and cache_path.is_file() and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached.get("train_records", [])) == 1296 and len(cached.get("val_records", [])) == 144:
            return cached

    rng = random.Random(int(seed))
    guard = build_benchmark_leak_guard()
    f1 = _generate_family1_mental_math(rng, guard["banned_operand_pairs"], target_count=540)
    f2 = _generate_family2_cs_mechanism(rng, target_count=450)
    f3 = _generate_family3_multinumeric_synth(rng, target_count=450)

    # Stratified 90/10 train/val split: 486/54 + 405/45 + 405/45 = 1296 / 144
    rng.shuffle(f1)
    rng.shuffle(f2)
    rng.shuffle(f3)
    train_records = f1[:486] + f2[:405] + f3[:405]
    val_records = f1[486:] + f2[405:] + f3[405:]
    rng.shuffle(train_records)
    rng.shuffle(val_records)

    all_records = train_records + val_records
    leak_audit = assert_zero_benchmark_leakage(all_records, guard=guard, max_jaccard_5gram=0.35)

    payload = {
        "stage": "Stage-14F-Track-14F-2-Zero-Leak-Aug",
        "seed": int(seed),
        "total_count": len(all_records),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "category_counts_train": dict(Counter(r["category"] for r in train_records)),
        "category_counts_val": dict(Counter(r["category"] for r in val_records)),
        "leak_audit": leak_audit,
        "train_records": train_records,
        "val_records": val_records,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


# =============================================================================
# 5. Remote Desktop Arc Pro B70 Balanced Gentle-LR INT4_SYM (g=64) QAT Worker
# =============================================================================

def build_stage14f_b70_balanced_qat_script(
    *,
    remote_bundle_zip: str,
    remote_warm_fp16_zip: str,
    remote_aug_json: str,
    local_hf_model_dir: str,
    direct_out_dir: str,
    refresh_cache_path: str,
    progress_json_path: str,
    local_workdir: str,
    qat_group_size: int = 64,
    total_opt_steps: int = 360,
    warmup_steps: int = 24,
    lr_peak: float = 2.4e-5,
    lr_min: float = 2.4e-6,
    weight_decay: float = 0.002,
    effective_batch_size: int = 16,
    max_seq_len: int = 1024,
    copy_weight: float = 2.5,
    alpha_kl: float = 0.88,
    alpha_ce: float = 0.12,
    alpha_hid: float = 0.20,
    alpha_sensor: float = 0.15,
    distill_temp: float = 1.5,
    eval_steps: tuple[int, ...] = (0, 180, 360),
    teacher_harvest_bs: int = 32,
    seed: int = 20261227,
) -> str:
    """Build self-contained remote Desktop Arc Pro B70 Balanced Gentle-LR `INT4_SYM (g=64)` QAT worker."""
    sp = STAGE14F_QAT_OUTPUT_SPEC
    min_lr_ratio = max(0.01, float(lr_min) / max(1e-9, float(lr_peak)))
    return f'''#!/usr/bin/env python3
"""Auto-generated Stage-14F Track 14F-2 B70 Balanced Gentle-LR INT4_SYM (g=64) QAT Worker."""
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
REMOTE_AUG_JSON = Path({remote_aug_json!r})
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
TEACHER_HARVEST_BS = {int(teacher_harvest_bs)}
SEED = {int(seed)}

LOG_TAG = "[Stage-14F B70-Balanced-QAT]"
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

print(f"{{LOG_TAG}} Device={{gpu_name}} ({{vram_gb}} GB) | micro_bs={{MICRO_BS}} accum={{GRAD_ACCUM}} | g={{QAT_GROUP_SIZE}} | steps={{TOTAL_OPT_STEPS}} lr={{LR_PEAK}}->{{LR_MIN}} | KL={{ALPHA_KL}} CE={{ALPHA_CE}} w_copy={{COPY_WEIGHT}}", flush=True)
_write_progress("init", gpu_name=gpu_name, vram_gb=vram_gb, total_opt_steps=TOTAL_OPT_STEPS)

# 1. Extract bundle + warm-start Stage-14D clean FP16 student checkpoint
work_sub = LOCAL_WORKDIR / "stage14f_qat_work"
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

# 2. Load Frozen 28L 52K Teacher first so we can harvest Family 2 on-policy!
_write_progress("loading_teacher", total_opt_steps=TOTAL_OPT_STEPS)
print(f"{{LOG_TAG}} Loading frozen 28L 52K teacher from {{LOCAL_HF_MODEL_DIR}}...", flush=True)
teacher = Qwen3ForCausalLM.from_pretrained(str(LOCAL_HF_MODEL_DIR), torch_dtype=torch.bfloat16)
idx_t = torch.tensor(KEPT_OLD_IDS, dtype=torch.long)
with torch.no_grad():
    w_emb_52k = teacher.model.embed_tokens.weight.detach()[idx_t].clone()
    teacher.resize_token_embeddings(len(KEPT_OLD_IDS))
    teacher.model.embed_tokens.weight.copy_(w_emb_52k)
    if hasattr(teacher, "lm_head") and teacher.lm_head.weight.data_ptr() != teacher.model.embed_tokens.weight.data_ptr():
        teacher.lm_head.weight.copy_(w_emb_52k)
teacher.config.vocab_size = len(KEPT_OLD_IDS)
teacher.config.use_cache = True
for p in teacher.parameters():
    p.requires_grad = False
teacher.eval().to(DEVICE)

# 3. Load Stage-14D refreshed corpus + Track 14F-2 augmentation & harvest Family 2 on-policy (bs=32)!
def _load_jsonl(p):
    return [json.loads(ln) for ln in Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]

raw_train_14d = []
if REFRESH_CACHE_PATH.exists():
    cache_obj = json.loads(REFRESH_CACHE_PATH.read_text(encoding="utf-8"))
    if isinstance(cache_obj, list):
        raw_train_14d = list(cache_obj)
    elif isinstance(cache_obj, dict):
        for k in ("train_records", "refreshed_train", "records", "train_rows", "items"):
            if isinstance(cache_obj.get(k), list) and len(cache_obj[k]) > 0:
                raw_train_14d = list(cache_obj[k])
                break
    if raw_train_14d:
        print(f"{{LOG_TAG}} Reused Stage-14D refreshed corpus cache ({{len(raw_train_14d)}} records).", flush=True)
if not raw_train_14d:
    raw_train_14d = _load_jsonl(bundle_dir / "stage14d_distill_train.jsonl")
    print(f"{{LOG_TAG}} Loaded bundle stage14d_distill_train.jsonl ({{len(raw_train_14d)}} records).", flush=True)
assert len(raw_train_14d) >= 1000
raw_val_14d = _load_jsonl(bundle_dir / "stage14d_distill_val.jsonl")

aug_obj = json.loads(REMOTE_AUG_JSON.read_text(encoding="utf-8"))
aug_train = list(aug_obj["train_records"])
aug_val = list(aug_obj["val_records"])

# Harvest Family 2 CS-mechanism responses on-policy from Frozen 28L 52K Teacher (bs=32)
MECH_KEYWORDS = (
    "コピー", "copy", "割り当て", "alloc", "ヒープ", "heap", "スタック", "stack",
    "ポインタ", "pointer", "参照", "borrow", "不変", "読み取り専用", "read-only",
    "immutable", "ゼロ", "zero", "ロック", "lock", "キャッシュ", "cache", "バッファ",
    "buffer", "メモリ", "memory", "o(", "オフセット", "offset", "ハッシュ", "hash",
    "スレッド", "thread", "カーネル", "kernel", "ページ", "page", "並列", "concurrent",
    "遅延", "latency", "レイテンシ", "帯域", "bandwidth", "スループット", "throughput",
    "トランザクション", "transaction", "インデックス", "index", "量子化", "quant",
    "gc", "simd", "tcp", "udp", "http", "tls", "sql", "cpu", "gpu", "npu", "ram", "i/o",
)
STRICT_ZEROCOPY_KWS = (
    "コピー", "copy", "割り当て", "alloc", "ヒープ", "heap", "ゼロ", "zero",
    "gc", "読み取り専用", "変更を防", "不変", "read-only", "immutable",
)
ZEROCOPY_TOPIC_TAGS = (
    "string_view", "span", "slice", "cow", "memoryview", "array_segment",
    "memory_t", "array_pool", "bytebuffer", "subarray", "sendfile", "mmap",
    "zero_alloc", "immutable", "struct_vs_class", "stackalloc", "zero_copy",
)
SIMPLIFIED_CN_RE = re.compile(r"[这那为们说请将与对给从没么个会时过发来后里还进没无]")

harvest_targets = [r for r in (aug_train + aug_val) if r.get("needs_teacher_harvest")]
t_harv0 = time.perf_counter()
_write_progress("teacher_harvest_family2", total_prompts=len(harvest_targets))
tok_52k_left = AutoTokenizer.from_pretrained(str(student_warm_hf))
tok_52k_left.padding_side = "left"
if tok_52k_left.pad_token_id is None:
    tok_52k_left.pad_token_id = 52198

accepted_teacher = 0
fallback_used = 0
with torch.no_grad():
    for st_i in range(0, len(harvest_targets), TEACHER_HARVEST_BS):
        batch_recs = harvest_targets[st_i : st_i + TEACHER_HARVEST_BS]
        prompts = [
            tok_52k_left.apply_chat_template(
                r["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for r in batch_recs
        ]
        enc = tok_52k_left(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(DEVICE)
        in_len = enc["input_ids"].shape[1]
        with torch.amp.autocast("xpu", dtype=AMP_DTYPE):
            gen = teacher.generate(
                **enc,
                max_new_tokens=144,
                do_sample=False,
                pad_token_id=tok_52k_left.pad_token_id,
                eos_token_id=tok_52k_left.eos_token_id,
            )
        for rec, seq in zip(batch_recs, gen):
            txt = tok_52k_left.decode(seq[in_len:], skip_special_tokens=True).strip()
            txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
            low = txt.lower()
            cat_r = str(rec.get("category", ""))
            if cat_r == "stage14f_mental_math_decomposed":
                exp_s = str(rec.get("expected_num_str", "")).strip()
                # Accept Frozen 28L Teacher on-policy math ONLY if 100% mathematically verified!
                math_ok = (
                    bool(exp_s)
                    and bool(re.search(rf"(?<!\\d){{re.escape(exp_s)}}(?!\\d)", txt))
                    and (not SIMPLIFIED_CN_RE.search(txt))
                    and len(txt) <= 220
                )
                if math_ok:
                    rec["messages"][-1]["content"] = txt
                    rec["source"] = "teacher_28l_math_verified_14f"
                    accepted_teacher += 1
                else:
                    rec["messages"][-1]["content"] = str(rec.get("fallback_answer") or rec["messages"][-1]["content"])
                    rec["source"] = "python_verified_fallback_14f"
                    fallback_used += 1
                continue

            sub_low = str(rec.get("sub_category", "")).lower()
            is_zc_topic = any(t in sub_low for t in ZEROCOPY_TOPIC_TAGS)
            zc_ok = (not is_zc_topic) or (sum(1 for kw in STRICT_ZEROCOPY_KWS if kw in low) >= 2)
            is_concrete = (
                len(txt) >= 45
                and any(kw in low for kw in MECH_KEYWORDS)
                and zc_ok
                and (not SIMPLIFIED_CN_RE.search(txt))
            )
            if is_concrete:
                rec["messages"][-1]["content"] = txt
                rec["source"] = "teacher_28l_onpolicy_14f"
                accepted_teacher += 1
            else:
                rec["messages"][-1]["content"] = str(rec.get("fallback_answer") or rec["messages"][-1]["content"])
                rec["source"] = "curated_concrete_fallback_14f"
                fallback_used += 1

harvest_elapsed_s = round(time.perf_counter() - t_harv0, 1)
print(
    f"{{LOG_TAG}} Family 1+2 Teacher-28L on-policy harvest complete in {{harvest_elapsed_s}}s: "
    f"accepted_teacher={{accepted_teacher}}/{{len(harvest_targets)}}, verified_fallback={{fallback_used}}",
    flush=True,
)
teacher.config.use_cache = False
_empty_cache()

# Balanced single shuffled pool (proven 7/8 NPU recipe: 1x Stage-14D [NO copy skew!] + 2x F1/F2 + 1x F3)
aug_train_balanced = []
for r in aug_train:
    aug_train_balanced.append(r)
    cat_r = str(r.get("category", ""))
    if cat_r in ("stage14f_mental_math_decomposed", "stage14f_cs_mechanism_qa"):
        aug_train_balanced.append(r)
balanced_train = list(raw_train_14d) + aug_train_balanced
random.shuffle(balanced_train)
print(
    f"{{LOG_TAG}} Balanced 1:1 shuffled pool: total={{len(balanced_train)}} (14D={{len(raw_train_14d)}} [1x] + 14F={{len(aug_train_balanced)}} [F1/F2 2x, F3 1x]) | "
    f"val_grounded={{len(raw_val_14d)}} | val_aug={{len(aug_val)}}",
    flush=True,
)

# 4. Tokenize with exact w_copy=2.5 span weighting & harmonious per-sample KL/CE routing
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

    if COPY_WEIGHT > 1.0 and p_len < len(f_ids):
        special_spans = [m.group(0) for m in COPY_SPAN_RE.finditer(asst_text)]
        boost_tok_ids = set()
        for sp_s in special_spans:
            for tid in tok_52k.encode(sp_s, add_special_tokens=False):
                boost_tok_ids.add(int(tid))
        for idx in range(p_len, len(f_ids)):
            if int(f_ids[idx]) in boost_tok_ids:
                weights[idx] = COPY_WEIGHT

    cat_r = str(rec.get("category", ""))
    src_r = str(rec.get("source", ""))
    if cat_r == "stage14f_mental_math_decomposed":
        kl_w, ce_w, hid_w = 0.20, 0.80, 0.10
    elif src_r in ("curated_concrete_ja_14f", "curated_concrete_fallback_14f") or cat_r == "stage14f_multinumeric_synth":
        kl_w, ce_w, hid_w = 0.45, 0.55, 0.15
    else:
        kl_w, ce_w, hid_w = float(ALPHA_KL), float(ALPHA_CE), float(ALPHA_HID)
    return {{"input_ids": f_ids, "labels": labels, "weights": weights, "kl_w": kl_w, "ce_w": ce_w, "hid_w": hid_w}}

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
    inp, att, lab, wgt, klw, cew, hidw = [], [], [], [], [], [], []
    for x in batch:
        n = len(x["input_ids"])
        pad = ml - n
        inp.append(x["input_ids"] + [PAD_ID] * pad)
        att.append([1] * n + [0] * pad)
        lab.append(x["labels"] + [-100] * pad)
        wgt.append(x["weights"] + [0.0] * pad)
        klw.append(float(x["kl_w"]))
        cew.append(float(x["ce_w"]))
        hidw.append(float(x["hid_w"]))
    return (
        torch.tensor(inp, dtype=torch.long),
        torch.tensor(att, dtype=torch.long),
        torch.tensor(lab, dtype=torch.long),
        torch.tensor(wgt, dtype=torch.float32),
        torch.tensor(klw, dtype=torch.float32),
        torch.tensor(cew, dtype=torch.float32),
        torch.tensor(hidw, dtype=torch.float32),
    )

t_tok0 = time.perf_counter()
enc_train = [_encode_rec(r) for r in balanced_train]
enc_val_grounded = [_encode_rec(r) for r in raw_val_14d]
enc_val_aug = [_encode_rec(r) for r in aug_val]
print(f"{{LOG_TAG}} Tokenized train={{len(enc_train)}} val_grounded={{len(enc_val_grounded)}} val_aug={{len(enc_val_aug)}} in {{time.perf_counter()-t_tok0:.1f}}s", flush=True)

# 5. Load Warm-Start 24L Student (embed_tokens strictly frozen!)
_write_progress("loading_student", total_opt_steps=TOTAL_OPT_STEPS)
student = Qwen3ForCausalLM.from_pretrained(str(student_warm_hf), torch_dtype=torch.bfloat16)
student.config.use_cache = False
emb_init_cpu = student.model.embed_tokens.weight.detach().cpu().clone()
for p in student.parameters():
    p.requires_grad = True
student.model.embed_tokens.weight.requires_grad = False
if hasattr(student, "lm_head"):
    student.lm_head.weight.requires_grad = False
trainable_params = [p for p in student.parameters() if p.requires_grad]
student.to(DEVICE)
print(f"{{LOG_TAG}} Student trainable params={{sum(p.numel() for p in trainable_params):,}} | embed_tokens FROZEN ({{emb_init_cpu.numel():,}})", flush=True)

# 6. Attach 100%-step INT4_SYM (g=64) FakeQuant STE hooks from Step 0 across all 168 Linear layers
def int4_sym_fake_quant_ste(weight, group_size=64):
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

# 7. 4-Term Per-Sample Teacher-KL/CE Loss & Dual Quantized Validation Evaluator
def compute_4term_loss(inp, att, lab, wgt, klw, cew, hidw):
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

    # Smooth token-weighted batch normalization (exact 7/8 NPU Iter #2 recipe — zero gradient amplification!)
    w_denom = torch.clamp(w_eff.sum(), min=1.0)
    ce_tok = F.cross_entropy(s_logits.reshape(-1, s_logits.size(-1)), shift_lab.reshape(-1), ignore_index=-100, reduction="none").reshape_as(shift_lab)
    ce_loss = (ce_tok * w_eff).sum() / w_denom

    s_logp = F.log_softmax(s_logits / DISTILL_TEMP, dim=-1)
    t_prob = F.softmax(t_logits / DISTILL_TEMP, dim=-1)
    kl_tok = F.kl_div(s_logp, t_prob, reduction="none").sum(dim=-1) * (DISTILL_TEMP ** 2)
    kl_loss = (kl_tok * w_eff).sum() / w_denom

    kl_w_2d = klw.unsqueeze(1)
    ce_w_2d = cew.unsqueeze(1)
    main_loss = ((kl_w_2d * kl_tok + ce_w_2d * ce_tok) * w_eff).sum() / w_denom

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

    total = main_loss + ALPHA_HID * hid_loss + ALPHA_SENSOR * sens_loss
    return total, ce_loss.detach(), kl_loss.detach(), hid_loss.detach(), sens_cos.detach()

val_grounded_loader = DataLoader(_EncDS(enc_val_grounded), batch_size=VAL_BS, shuffle=False, collate_fn=_collate)
val_aug_loader = DataLoader(_EncDS(enc_val_aug), batch_size=VAL_BS, shuffle=False, collate_fn=_collate)

@torch.no_grad()
def _eval_loader(loader):
    student.eval()
    tot = ce = kl = hid = sc = 0.0
    nb = 0
    for inp, att, lab, wgt, klw, cew, hidw in loader:
        inp, att, lab, wgt, klw, cew, hidw = (
            inp.to(DEVICE), att.to(DEVICE), lab.to(DEVICE), wgt.to(DEVICE),
            klw.to(DEVICE), cew.to(DEVICE), hidw.to(DEVICE),
        )
        with torch.amp.autocast("xpu", dtype=AMP_DTYPE):
            l, lce, lkl, lhid, lsc = compute_4term_loss(inp, att, lab, wgt, klw, cew, hidw)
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

def evaluate_dual():
    eg = _eval_loader(val_grounded_loader)
    ea = _eval_loader(val_aug_loader)
    bal = round(0.5 * eg["val_loss"] + 0.5 * ea["val_loss"], 4)
    return {{
        "val_balanced_loss": bal,
        "val_grounded": eg,
        "val_general_aug": ea,
    }}

# 8. Gentle-LR Optimizer & Scheduler (lr = 2.4e-5 -> 2.4e-6, 24-step warmup + cosine)
optimizer = torch.optim.AdamW(trainable_params, lr=LR_PEAK, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))
def _lr_lambda(step_idx):
    if step_idx < WARMUP_STEPS:
        return float(step_idx + 1) / float(max(1, WARMUP_STEPS))
    prog = float(step_idx - WARMUP_STEPS) / float(max(1, TOTAL_OPT_STEPS - WARMUP_STEPS))
    cos_v = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return MIN_LR_RATIO + (1.0 - MIN_LR_RATIO) * cos_v
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

best_qat_bal_loss = 1e9
best_qat_step = -1
best_state_cpu = None
qat_eval_history = []
train_history = []

def _snapshot_best_cpu():
    return {{k: v.detach().cpu().clone() for k, v in student.state_dict().items()}}

# Step 0 quantized dual validation baseline
ev0 = evaluate_dual()
qat_eval_history.append({{"step": 0, "qat_hooks_enabled": True, **ev0}})
print(
    f"{{LOG_TAG}} Step 0 Quantized Dual Val (INT4_SYM g={{QAT_GROUP_SIZE}}): "
    f"balanced={{ev0['val_balanced_loss']:.4f}} | grounded={{ev0['val_grounded']['val_loss']:.4f}} | "
    f"general_aug={{ev0['val_general_aug']['val_loss']:.4f}} | sens_cos={{ev0['val_grounded']['val_sensor_cos']:.4f}}",
    flush=True,
)
best_qat_bal_loss = ev0["val_balanced_loss"]
best_qat_step = 0
best_state_cpu = _snapshot_best_cpu()

# Training loop: 360 optimizer steps on smooth single shuffled DataLoader (proven 7/8 NPU stability!)
t_train0 = time.perf_counter()
train_loader = DataLoader(_EncDS(enc_train), batch_size=MICRO_BS, shuffle=True, collate_fn=_collate, drop_last=True)
data_iter = iter(train_loader)
optimizer.zero_grad(set_to_none=True)
acc_l = acc_ce = acc_kl = acc_hl = acc_sc = 0.0
acc_n = 0

for global_step in range(1, TOTAL_OPT_STEPS + 1):
    student.train()
    step_l = step_ce = step_kl = step_hl = step_sc = 0.0
    for _micro_i in range(GRAD_ACCUM):
        try:
            inp, att, lab, wgt, klw, cew, hidw = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            inp, att, lab, wgt, klw, cew, hidw = next(data_iter)
        seq_len_b = int(inp.shape[1])
        sub_bs = MICRO_BS if seq_len_b <= 640 else (2 if seq_len_b <= 896 else 1)
        for si in range(0, inp.shape[0], sub_bs):
            s_inp = inp[si : si + sub_bs].to(DEVICE)
            s_att = att[si : si + sub_bs].to(DEVICE)
            s_lab = lab[si : si + sub_bs].to(DEVICE)
            s_wgt = wgt[si : si + sub_bs].to(DEVICE)
            s_klw = klw[si : si + sub_bs].to(DEVICE)
            s_cew = cew[si : si + sub_bs].to(DEVICE)
            s_hidw = hidw[si : si + sub_bs].to(DEVICE)
            frac = float(s_inp.shape[0]) / float(inp.shape[0] * GRAD_ACCUM)
            with torch.amp.autocast("xpu", dtype=AMP_DTYPE):
                loss, lce, lkl, lhid, lsc = compute_4term_loss(s_inp, s_att, s_lab, s_wgt, s_klw, s_cew, s_hidw)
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
    if global_step % 30 == 0 or global_step == TOTAL_OPT_STEPS:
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
            f"  [14F-QAT-g{{QAT_GROUP_SIZE}} | Step {{global_step}}/{{TOTAL_OPT_STEPS}}] "
            f"loss={{rec_log['loss']:.4f}} ce={{rec_log['ce']:.4f}} kl={{rec_log['kl']:.4f}} "
            f"hid={{rec_log['hid']:.4f}} sens_cos={{rec_log['sensor_cos']:.4f}} lr={{cur_lr:.2e}} "
            f"({{el_min:.2f}}m, eta={{eta_min:.2f}}m)",
            flush=True,
        )
        _write_progress("training", global_step=global_step, total_opt_steps=TOTAL_OPT_STEPS, elapsed_min=round(el_min, 2), eta_min=round(eta_min, 2), latest_loss=rec_log["loss"])
        acc_l = acc_ce = acc_kl = acc_hl = acc_sc = 0.0
        acc_n = 0

    if global_step in EVAL_STEPS:
        ev = evaluate_dual()
        qat_eval_history.append({{"step": global_step, "qat_hooks_enabled": True, **ev}})
        is_best = ev["val_balanced_loss"] < best_qat_bal_loss
        print(
            f"{{LOG_TAG}} Step {{global_step}} Quantized Dual Val (INT4_SYM g={{QAT_GROUP_SIZE}}): "
            f"balanced={{ev['val_balanced_loss']:.4f}} | grounded={{ev['val_grounded']['val_loss']:.4f}} | "
            f"general_aug={{ev['val_general_aug']['val_loss']:.4f}} | best={{is_best}}",
            flush=True,
        )
        if is_best:
            best_qat_bal_loss = ev["val_balanced_loss"]
            best_qat_step = global_step
            best_state_cpu = _snapshot_best_cpu()

# Zero-leak INT4_SYM (g=64) generative sanity check BEFORE removing QAT hooks
student.load_state_dict(best_state_cpu)
student.eval()
student.config.use_cache = True
_sanity_probes = [
    ("math_carry_en", "What is 17 multiplied by 8? Reply concisely with the exact number."),
    ("math_rate_ja", "時速40kmで1時間30分移動すると、進む距離は何kmですか？"),
    ("cs_span_ja", "C++20 の `std::span<const uint8_t>` で配列の一部を参照する主なメリットは何ですか？"),
]
_sanity_sys = (
    "Answer the user's universal math, logic, or general technical question concisely and accurately. "
    "For software/CS mechanism questions, explicitly state the concrete memory, copy/allocation, immutability, or runtime mechanism. "
    "Do NOT emit <think> blocks. "
    "Follow this voice rule strictly: Respond in natural, idiomatic Japanese. "
    "Do NOT leak Simplified Chinese characters (no Qwenese code-switching), avoid stiff literal translations, "
    "and keep technical identifiers/code symbols exact."
)
sanity_results = {{}}
with torch.no_grad():
    for _stag, _sq in _sanity_probes:
        _sp = tok_52k.apply_chat_template(
            [{{"role": "system", "content": _sanity_sys}}, {{"role": "user", "content": _sq}}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        _senc = tok_52k(_sp, return_tensors="pt").to(DEVICE)
        with torch.amp.autocast("xpu", dtype=AMP_DTYPE):
            _sgen = student.generate(**_senc, max_new_tokens=96, do_sample=False, pad_token_id=PAD_ID)
        _stxt = tok_52k.decode(_sgen[0][_senc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        sanity_results[_stag] = _stxt[:200]
        print(f"{{LOG_TAG}} [QAT-INT4 Sanity {{_stag}}]: len={{len(_stxt)}}", flush=True)
student.config.use_cache = False

# 9. Remove QAT hooks, restore best balanced checkpoint, assert 0-ULP embed_tokens, pack FP16 ZIP!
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

final_eval_fp = evaluate_dual()
print(
    f"{{LOG_TAG}} Best (Step {{best_qat_step}}) Post-QAT FP Dual Val: "
    f"balanced={{final_eval_fp['val_balanced_loss']:.4f}} | grounded={{final_eval_fp['val_grounded']['val_loss']:.4f}} | "
    f"general_aug={{final_eval_fp['val_general_aug']['val_loss']:.4f}}",
    flush=True,
)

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
    "stage": "Stage-14F-Track-14F-2-B70-Balanced-QAT",
    "execution_backend": "desktop_arc_pro_b70_xpu",
    "gpu_name": gpu_name,
    "vram_gb": vram_gb,
    "qat_group_size": QAT_GROUP_SIZE,
    "total_opt_steps": TOTAL_OPT_STEPS,
    "warmup_steps": WARMUP_STEPS,
    "lr_peak": LR_PEAK,
    "lr_min": LR_MIN,
    "weight_decay": WEIGHT_DECAY,
    "alpha_kl": ALPHA_KL,
    "alpha_ce": ALPHA_CE,
    "alpha_hid": ALPHA_HID,
    "alpha_sensor": ALPHA_SENSOR,
    "distill_temp": DISTILL_TEMP,
    "copy_weight": COPY_WEIGHT,
    "sampling_policy": "balanced_1to1_shuffled_per_sample_mean_kl_ce",
    "train_total_records": len(balanced_train),
    "train_14d_records": len(raw_train_14d),
    "train_14f_aug_records": len(aug_train_balanced),
    "family2_teacher_harvest": {{
        "total": len(harvest_targets),
        "accepted_teacher_28l": accepted_teacher,
        "curated_concrete_fallback": fallback_used,
        "elapsed_s": harvest_elapsed_s,
    }},
    "micro_batch_size": MICRO_BS,
    "grad_accum_steps": GRAD_ACCUM,
    "embed_tokens_zero_ulp_unchanged": emb_zero_ulp,
    "embed_tokens_max_abs_drift": emb_max_abs_drift,
    "step0_qat_dual_val": ev0,
    "best_qat_step": best_qat_step,
    "best_qat_balanced_val_loss": best_qat_bal_loss,
    "qat_balanced_val_drop": round(ev0["val_balanced_loss"] - best_qat_bal_loss, 4),
    "qat_int4_zero_leak_sanity": sanity_results,
    "best_post_qat_fp_dual_val": final_eval_fp,
    "qat_eval_history": qat_eval_history,
    "train_history": train_history,
    "train_elapsed_min": train_elapsed_min,
    "total_elapsed_min": total_elapsed_min,
}}
out_rep.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
shutil.copyfile(out_rep, best_fp16_dir.parent / OUTPUT_REP_NAME)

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

_write_progress("done", global_step=TOTAL_OPT_STEPS, total_opt_steps=TOTAL_OPT_STEPS, best_qat_step=best_qat_step, best_qat_balanced_val_loss=best_qat_bal_loss, elapsed_min=total_elapsed_min)
print(f"STAGE14F_QAT_DONE=1 PLAN=ek116b_v4_balanced_qat SIZE_BYTES={{zip_sz}} SHA256={{zip_sha}} EMB_ZERO_ULP=1 BEST_STEP={{best_qat_step}} BEST_BAL_VAL={{best_qat_bal_loss}}", flush=True)
'''


def run_stage14f_b70_balanced_qat(
    *,
    qat_group_size: int = 64,
    total_opt_steps: int = 360,
    warmup_steps: int = 24,
    lr_peak: float = 2.4e-5,
    lr_min: float = 2.4e-6,
    bundle_zip: Path = DEFAULT_STAGE14D_BUNDLE_ZIP,
    warm_fp16_zip: Path = DEFAULT_STAGE14D_FP16_ZIP,
    out_dir: Path = DEFAULT_STAGE14F_QAT_OUT_DIR,
    aug_cache_path: Path = DEFAULT_STAGE14F_AUG_CACHE,
    force_regen_aug: bool = False,
    poll_interval_sec: float = 20.0,
    max_wait_sec: float = 4200.0,
) -> dict[str, Any]:
    """Execute Stage-14F Track 14F-2 on Desktop Arc Pro B70 with mandatory `finally:` `:8080` restoration."""
    assert bundle_zip.is_file(), f"Missing Stage-14D bundle: {bundle_zip}"
    assert warm_fp16_zip.is_file(), f"Missing warm-start FP16 ZIP: {warm_fp16_zip}"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    # 0. Generate & strictly zero-leak-verify the +1,440 Track 14F-2 corpus locally first
    aug_payload = generate_stage14f_zero_leak_augmentation(
        seed=20261227, cache_path=aug_cache_path, force=force_regen_aug
    )
    print(
        f"[Track 14F-2] Zero-leak augmentation ready: train={aug_payload['train_count']} val={aug_payload['val_count']} | "
        f"max_5gram_jaccard={aug_payload['leak_audit']['max_char_5gram_jaccard']} (< 0.35) | "
        f"checked_math_pairs={aug_payload['leak_audit']['checked_math_pairs']}",
        flush=True,
    )

    target: B70SshTarget = discover_b70_ssh_target()
    print(f"[Track 14F-2] Discovered Desktop B70 target ({target.safe_summary()})", flush=True)

    # 1. Preflight while :8080 stays online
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
    remote_aug_json = f"{work_dir}\\stage14f_zero_leak_aug_cache.json"
    remote_out_dir = f"{work_dir}\\out_stage14f_qat"
    remote_refresh_cache = f"{work_dir}\\refreshed_corpus_cache.json"
    remote_progress = f"{work_dir}\\b70_progress.json"

    # Stage warm-start FP16 ZIP (skip if matching size already on B70)
    local_warm_sz = warm_fp16_zip.stat().st_size
    r_sz = run_b70_powershell(
        target,
        f"if (Test-Path '{remote_warm_zip}') {{ (Get-Item '{remote_warm_zip}').Length }} else {{ 0 }}",
        timeout_sec=20.0,
    )
    rem_sz = int(re.sub(r"[^0-9]", "", r_sz.stdout or "0") or "0")
    if rem_sz != local_warm_sz:
        print(f"[Track 14F-2] Staging warm-start FP16 checkpoint ({local_warm_sz / (1024**3):.2f} GB) over LAN...", flush=True)
        t_scp = time.perf_counter()
        r_up = scp_to_b70(target, warm_fp16_zip, remote_warm_zip, timeout_sec=600.0)
        if r_up.returncode != 0:
            raise RuntimeError(f"SCP warm-start ZIP failed: {redact_b70_text(r_up.stderr or r_up.stdout, target.secret_tokens())}")
        print(f"  -> Staged in {time.perf_counter() - t_scp:.1f}s", flush=True)
    else:
        print("[Track 14F-2] Warm-start FP16 checkpoint already staged on B70 (exact size match).", flush=True)

    # Always stage the Track 14F-2 zero-leak augmentation JSON (~1.5 MB)
    r_aug = scp_to_b70(target, aug_cache_path, remote_aug_json, timeout_sec=120.0)
    if r_aug.returncode != 0:
        raise RuntimeError(f"SCP aug JSON failed: {redact_b70_text(r_aug.stderr or r_aug.stdout, target.secret_tokens())}")
    print("[Track 14F-2] Staged stage14f_zero_leak_aug_cache.json on Desktop B70.", flush=True)

    script_src = build_stage14f_b70_balanced_qat_script(
        remote_bundle_zip=remote_bundle,
        remote_warm_fp16_zip=remote_warm_zip,
        remote_aug_json=remote_aug_json,
        local_hf_model_dir=remote_hf_dir,
        direct_out_dir=remote_out_dir,
        refresh_cache_path=remote_refresh_cache,
        progress_json_path=remote_progress,
        local_workdir=work_dir,
        qat_group_size=qat_group_size,
        total_opt_steps=total_opt_steps,
        warmup_steps=warmup_steps,
        lr_peak=lr_peak,
        lr_min=lr_min,
    )

    pause_info: dict[str, Any] = {}
    restore_info: dict[str, Any] = {}
    pull_info: dict[str, Any] = {}
    qat_report: dict[str, Any] = {}
    paused_8080 = False

    try:
        stop_b70_worker_and_cleanup_temp(target, work_dir=work_dir, keep_venv=True, keep_hf_cache=True)
        pause_info = pause_b70_port8080(target, venv_py=venv_py)
        paused_8080 = True
        print(
            f"[Track 14F-2] Desktop :8080 safely paused in {pause_info['pause_elapsed_s']}s | "
            f"GPU={pause_info['xpu_device_name']} ({pause_info['xpu_total_memory_gb']} GB)",
            flush=True,
        )

        launch_info = launch_b70_detached_worker(
            target,
            work_dir=work_dir,
            venv_py=venv_py,
            script_content=script_src,
        )
        print(f"[Track 14F-2] Launched detached B70 Balanced QAT worker (PID={launch_info['worker_pid']})", flush=True)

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
                if "STAGE14F_QAT_DONE=1" in ln:
                    done_ok = True
            cur_last = tail[-1] if tail else ""
            if cur_last and cur_last != last_line:
                print(f"  [B70] {redact_b70_text(cur_last, target.secret_tokens())}", flush=True)
                last_line = cur_last
            if done_ok:
                break
            if not st.get("alive", True):
                st2 = poll_b70_worker_status(target, work_dir=work_dir, tail_lines=25)
                raw_tail2 = st2.get("log_tail") or []
                if isinstance(raw_tail2, (str, dict)):
                    raw_tail2 = [raw_tail2]
                tail2 = [str(x["value"]) if isinstance(x, dict) and "value" in x else str(x) for x in raw_tail2]
                if any("STAGE14F_QAT_DONE=1" in x for x in tail2):
                    done_ok = True
                    break
                raise RuntimeError(
                    "B70 Balanced QAT worker exited without STAGE14F_QAT_DONE=1:\n"
                    + redact_b70_text("\n".join(tail2[-20:]), target.secret_tokens())
                )

        if not done_ok:
            raise TimeoutError(f"B70 Balanced QAT worker timed out after {max_wait_sec:.0f}s")

        sp = STAGE14F_QAT_OUTPUT_SPEC
        pull_info = pull_b70_staging_outputs(
            target,
            remote_out_dir=remote_out_dir,
            local_staging_dir=out_dir,
            file_names=(sp["zip_name"], sp["sha_name"], sp["report_name"]),
        )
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
            f"[Track 14F-2] Pulled & SHA-256 verified {zpath.name} ({zpath.stat().st_size / (1024**3):.2f} GB) | "
            f"Step0 Bal={qat_report['step0_qat_dual_val']['val_balanced_loss']} -> "
            f"Best(Step {qat_report['best_qat_step']})={qat_report['best_qat_balanced_val_loss']}",
            flush=True,
        )
    finally:
        try:
            stop_b70_worker_and_cleanup_temp(target, work_dir=work_dir, keep_venv=True, keep_hf_cache=True)
            run_b70_powershell(
                target,
                f"Remove-Item -Recurse -Force '{work_dir}\\stage14f_qat_work','{remote_out_dir}' -ErrorAction SilentlyContinue",
                timeout_sec=30.0,
            )
        except Exception as clean_exc:
            print(f"[Track 14F-2 WARN] Cleanup warning: {redact_b70_text(str(clean_exc), target.secret_tokens())}", flush=True)
        if paused_8080:
            restore_info = restore_b70_port8080(target, timeout_sec=240.0)
            ok_h, code_h, body_h = check_b70_port8080_health(target, via_ssh_localhost=True)
            assert ok_h and code_h == 200, f"Desktop :8080 restore verification failed: {code_h} {body_h}"

    audit = {
        "track": "Track-14F-2-B70-Balanced-QAT",
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "target_summary": target.safe_summary(),
        "leak_audit": aug_payload["leak_audit"],
        "pause_info": pause_info,
        "restore_info": restore_info,
        "pull_info": pull_info,
        "qat_report": qat_report,
    }
    audit_p = out_dir / "stage14f_b70_qat_audit.json"
    audit_p.write_text(
        redact_b70_text(json.dumps(audit, indent=2, ensure_ascii=False), target.secret_tokens()),
        encoding="utf-8",
    )
    return audit


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage-14F Track 14F-2 Zero-Leak Corpus & B70 Balanced INT4_SYM QAT")
    ap.add_argument("--generate-only", action="store_true", help="Only build & zero-leak verify the +1,440 corpus locally")
    ap.add_argument("--force-regen", action="store_true")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--warmup-steps", type=int, default=24)
    ap.add_argument("--lr-peak", type=float, default=2.4e-5)
    ap.add_argument("--lr-min", type=float, default=2.4e-6)
    args = ap.parse_args()
    if args.generate_only:
        res = generate_stage14f_zero_leak_augmentation(force=bool(args.force_regen))
        print(json.dumps({k: v for k, v in res.items() if k not in ("train_records", "val_records")}, indent=2, ensure_ascii=False))
        return 0
    res = run_stage14f_b70_balanced_qat(
        qat_group_size=args.group_size,
        total_opt_steps=args.steps,
        warmup_steps=args.warmup_steps,
        lr_peak=args.lr_peak,
        lr_min=args.lr_min,
        force_regen_aug=bool(args.force_regen),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
