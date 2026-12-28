"""Stage-12 Track 12-A: Zero-Training BPE Vocabulary Surgery (151,936 -> 52,224)
& OpenVINO FP16 IR Slicing + NPU40XX INT4_SYM AWQ + ScaleEst Quantization.

Slices a Byte-Level BPE tokenizer (Qwen3-1.7B) and its tied OpenVINO FP16 IR
embedding/LM-head weight tensor (`[V_old, d_model] -> [52224, d_model]`) with:
  - Zero gradient training (0 seconds, 100% frozen surviving weights)
  - Exact 256-aligned vocabulary size for Intel NPU40XX SIMD/DMA tiling (52,224 = 204 * 256)
  - Strict BPE merge-tree Recursive Ancestor Closure (0 unreachable orphan tokens)
  - Physical elimination (0.00%) of Simplified Chinese-only & non-JA/EN script tokens
  - Full preservation of UTF-8 base 256 byte tokens (crash-free byte fallback for any input)
  - FP16 0-ULP / <1e-3 logit equivalence verification on surviving token subspace
  - Stage-6 Champion identical NNCF INT4_SYM (ratio=1.0, group_size=128, awq=True, scale_estimation=True)
"""

from __future__ import annotations

import gc
import json
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

DEFAULT_TARGET_VOCAB_SIZE = 52224  # 204 * 256 (NPU40XX SIMD/DMA 256-aligned)

# Pure Simplified Chinese characters (matches Stage-3 PURE_SIMPLIFIED_CN_CHARS + Stage-12 spec list,
# including U+4E2A '个' which exists in CP932 as an archaic variant yet causes Simplified Chinese bleed).
PURE_SIMPLIFIED_CN_CHARS: frozenset[str] = frozenset(
    "这们说为进还对时过么请给让现认关问题仅应该须错误码检测库统结构输编译运获显详细资处逻辑执调试报标规权护隐链络务户账钥您咱哪谁吗呢吧啊嗯呗咧"
)
EXPLICIT_SIMPLIFIED_CN_BLOCKLIST: frozenset[str] = frozenset(
    PURE_SIMPLIFIED_CN_CHARS | set("这们个设计实验动语认识")
)


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024.0 * 1024.0)


# =============================================================================
# Byte-Level BPE Helpers & Token Classification
# =============================================================================


def bytes_to_unicode() -> dict[int, str]:
    """Return GPT-2 / Qwen ByteLevel BPE byte (0..255) -> printable unicode char mapping."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def unicode_to_bytes() -> dict[str, int]:
    """Return inverse GPT-2 / Qwen ByteLevel BPE char -> raw byte (0..255) mapping."""
    return {v: k for k, v in bytes_to_unicode().items()}


def decode_bpe_token_bytes(token_str: str, u2b: Mapping[str, int]) -> bytes:
    """Decode a ByteLevel BPE token string into its raw UTF-8 byte sequence."""
    return bytes(u2b[ch] for ch in token_str)


def is_japanese_kana(ch: str) -> bool:
    o = ord(ch)
    return (
        (0x3040 <= o <= 0x309F)  # Hiragana
        or (0x30A0 <= o <= 0x30FF)  # Katakana
        or (0x31F0 <= o <= 0x31FF)  # Katakana Phonetic Extensions
        or (0xFF65 <= o <= 0xFF9F)  # Halfwidth Katakana
    )


def is_ja_en_tech_allowed_text(text: str) -> bool:
    """Return True iff every character in `text` is ASCII, CP932 Japanese, or U+2000..U+27FF tech symbol,
    and NOT in EXPLICIT_SIMPLIFIED_CN_BLOCKLIST.
    """
    for ch in text:
        if ch in EXPLICIT_SIMPLIFIED_CN_BLOCKLIST:
            return False
        o = ord(ch)
        if o < 128:
            continue
        # Explicitly block Cyrillic (JIS X 0208 / CP932 includes Cyrillic in Row 7,
        # but Cyrillic is a non-JA/EN script that must be physically excluded).
        if 0x0400 <= o <= 0x052F:
            return False
        if 0x2000 <= o <= 0x27FF:
            continue
        try:
            ch.encode("cp932")
            continue
        except UnicodeEncodeError:
            return False
    return True


def classify_bpe_token(token_str: str, tid: int, u2b: Mapping[str, int]) -> str:
    """Classify a Byte-Level BPE token into deterministic surgery categories."""
    if tid < 256 and len(token_str) == 1 and token_str in u2b:
        return "base_byte"
    try:
        raw_bytes = decode_bpe_token_bytes(token_str, u2b)
    except KeyError:
        return "excluded_cn_other"
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return "partial_utf8"
    if all(ord(ch) < 128 for ch in text):
        return "ascii_en_code"
    if is_ja_en_tech_allowed_text(text):
        if any(is_japanese_kana(ch) for ch in text):
            return "ja_kana"
        if len(text) == 1:
            return "ja_single"
        return "ja_multi"
    return "excluded_cn_other"


def parse_merge_entry(entry: Any) -> tuple[str, str]:
    """Parse a tokenizer.json `model.merges` item supporting both `[left, right]` and `'left right'`."""
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        return str(entry[0]), str(entry[1])
    if isinstance(entry, str):
        parts = entry.split(" ", 1)
        if len(parts) == 2:
            return parts[0], parts[1]
    raise ValueError(f"Unsupported BPE merge entry format: {entry!r}")


# =============================================================================
# Zero-Leak Corpus Token Collector (Japanese Technical Compounds)
# =============================================================================


def collect_zero_leak_repo_corpus_token_ids(
    src_tokenizer_dir: Path,
    repo_root: Path = REPO_ROOT,
) -> set[int]:
    """Collect token IDs occurring in zero-leak 96 calibration samples and sanitized repo docs/code.

    Strictly excludes `bench/`, `tests/`, `results/`, `.cache/`, `.venv/`, `.git/`, `runtime/`,
    and strips every line containing any benchmark anchor from `FORBIDDEN_CALIB_LEAK_TOKENS`.
    """
    from transformers import AutoTokenizer
    from poc_b_socket.run_stage6_quant_and_daemon import (
        FORBIDDEN_CALIB_LEAK_TOKENS,
        build_zero_leak_96_samples,
    )

    hf_tok = AutoTokenizer.from_pretrained(str(src_tokenizer_dir))
    texts: list[str] = []

    for conv in build_zero_leak_96_samples():
        for msg in conv:
            texts.append(msg["content"])

    skip_dirs = {
        ".git",
        ".venv",
        ".cache",
        "__pycache__",
        "bench",
        "tests",
        "results",
        "bin",
        "obj",
        "runtime",
        "node_modules",
    }
    forbidden_low = tuple(tok.lower() for tok in FORBIDDEN_CALIB_LEAK_TOKENS)

    if repo_root.exists():
        for pattern in ("*.md", "*.py", "*.cs"):
            for p in sorted(repo_root.rglob(pattern)):
                if any(part in skip_dirs for part in p.parts):
                    continue
                try:
                    raw = p.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                safe_lines = [
                    line for line in raw.splitlines()
                    if not any(ft in line.lower() for ft in forbidden_low)
                ]
                joined = "\n".join(safe_lines).strip()
                if joined:
                    texts.append(joined)

    seen_ids: set[int] = set()
    for text in texts:
        if text:
            seen_ids.update(hf_tok.encode(text, add_special_tokens=False))
    return seen_ids


# =============================================================================
# BPE Merge-Tree Recursive Ancestor Closure Selection
# =============================================================================


@dataclass(frozen=True)
class VocabSurgeryPlan:
    source_bpe_count: int
    source_added_count: int
    source_model_vocab_size: int
    target_vocab_size: int
    target_bpe_count: int
    kept_bpe_old_ids: list[int]
    added_old_ids: list[int]
    kept_old_ids: list[int]  # length == target_vocab_size (BPE + added_tokens, 0 dead padding rows)
    old_to_new: dict[int, int]
    orphan_count: int
    excluded_kept_count: int
    excluded_total_count: int
    kept_merges_count: int
    source_merges_count: int
    category_counts_source: dict[str, int]
    category_counts_kept: dict[str, int]
    bucket_additions: dict[str, int]

    def summary_dict(self) -> dict[str, Any]:
        return {
            "source_bpe_count": self.source_bpe_count,
            "source_added_count": self.source_added_count,
            "source_model_vocab_size": self.source_model_vocab_size,
            "target_vocab_size": self.target_vocab_size,
            "target_bpe_count": self.target_bpe_count,
            "vocab_reduction_rows": self.source_model_vocab_size - self.target_vocab_size,
            "vocab_reduction_pct": round(
                (1.0 - self.target_vocab_size / max(1, self.source_model_vocab_size)) * 100.0, 2
            ),
            "orphan_count": self.orphan_count,
            "excluded_kept_count": self.excluded_kept_count,
            "excluded_total_count": self.excluded_total_count,
            "kept_merges_count": self.kept_merges_count,
            "source_merges_count": self.source_merges_count,
            "category_counts_source": self.category_counts_source,
            "category_counts_kept": self.category_counts_kept,
            "bucket_additions": self.bucket_additions,
        }


def select_vocab_with_bpe_closure(
    vocab: Mapping[str, int],
    merges: Sequence[Any],
    added_tokens: Sequence[Mapping[str, Any]],
    *,
    target_vocab_size: int = DEFAULT_TARGET_VOCAB_SIZE,
    source_model_vocab_size: int | None = None,
    priority_corpus_ids: set[int] | None = None,
    require_256_align: bool = True,
) -> VocabSurgeryPlan:
    """Deterministically select exactly `target_vocab_size` tokens with strict BPE ancestor closure.

    Guarantees:
      1. All base UTF-8 byte tokens (single-byte tokens in 0..255) are retained.
      2. Zero excluded (Simplified Chinese-only / other script) tokens survive.
      3. Zero orphan tokens (every retained merged token's left & right parent tokens are retained).
      4. All `added_tokens` are preserved and mapped contiguously to `target_bpe_count .. target_vocab_size - 1`.
    """
    if require_256_align:
        assert target_vocab_size % 256 == 0, f"target_vocab_size ({target_vocab_size}) must be a multiple of 256"

    # Sort added_tokens deterministically by original ID; exclude any already present in vocab from BPE pool
    added_sorted = sorted(added_tokens, key=lambda a: int(a["id"]))
    added_old_ids = [int(a["id"]) for a in added_sorted]
    added_id_set = set(added_old_ids)

    bpe_id_to_str: dict[int, str] = {
        int(tid): str(tok) for tok, tid in vocab.items() if int(tid) not in added_id_set
    }
    bpe_str_to_id: dict[str, int] = {tok: tid for tid, tok in bpe_id_to_str.items()}
    all_bpe_ids_sorted = sorted(bpe_id_to_str.keys())

    target_bpe_count = target_vocab_size - len(added_old_ids)
    assert target_bpe_count >= 256, f"target_bpe_count ({target_bpe_count}) must be >= 256"
    assert target_bpe_count <= len(all_bpe_ids_sorted), (
        f"target_bpe_count ({target_bpe_count}) exceeds source BPE vocab ({len(all_bpe_ids_sorted)})"
    )

    # Build BPE merge parent DAG: merged_tid -> (left_tid, right_tid)
    parents: dict[int, tuple[int, int]] = {}
    parsed_merges: list[tuple[int, int, int, Any]] = []
    for raw_m in merges:
        l_str, r_str = parse_merge_entry(raw_m)
        m_str = l_str + r_str
        if l_str in bpe_str_to_id and r_str in bpe_str_to_id and m_str in bpe_str_to_id:
            lt, rt, mt = bpe_str_to_id[l_str], bpe_str_to_id[r_str], bpe_str_to_id[m_str]
            parsed_merges.append((lt, rt, mt, raw_m))
            if mt not in parents:
                parents[mt] = (lt, rt)

    u2b = unicode_to_bytes()
    cat_by_id: dict[int, str] = {}
    excluded_ids: set[int] = set()
    base_byte_ids: list[int] = []

    for tid in all_bpe_ids_sorted:
        c = classify_bpe_token(bpe_id_to_str[tid], tid, u2b)
        cat_by_id[tid] = c
        if c == "base_byte":
            base_byte_ids.append(tid)
        elif c == "excluded_cn_other":
            excluded_ids.add(tid)

    assert len(base_byte_ids) == 256, f"Expected 256 base UTF-8 byte tokens, found {len(base_byte_ids)}"

    def _compute_closure_delta(tid: int, current_kept: set[int]) -> set[int] | None:
        """Return set of tokens needed to add `tid` while preserving BPE ancestor closure,
        or None if any required ancestor is in `excluded_ids` or lacks a valid merge parent.
        """
        needed: set[int] = set()
        stack = [tid]
        while stack:
            cur = stack.pop()
            if cur in current_kept or cur in needed:
                continue
            if cur in excluded_ids:
                return None
            if cur not in base_byte_set and cur not in parents:
                # Non-base token with no merge rule cannot be formed by BPE merges
                return None
            needed.add(cur)
            if cur in parents:
                lt, rt = parents[cur]
                stack.append(lt)
                stack.append(rt)
        return needed

    base_byte_set = set(base_byte_ids)
    kept: set[int] = set(base_byte_ids)
    bucket_additions: dict[str, int] = {"base_byte_256": len(kept)}

    def _fill_from_candidates(cand_ids: Sequence[int], label: str) -> None:
        added_here = 0
        for tid in cand_ids:
            if len(kept) >= target_bpe_count:
                break
            if tid in kept or tid in excluded_ids:
                continue
            delta = _compute_closure_delta(tid, kept)
            if delta is None:
                continue
            if len(kept) + len(delta) <= target_bpe_count:
                kept.update(delta)
                added_here += len(delta)
        bucket_additions[label] = added_here

    # Priority 1: All Japanese kana-containing tokens (original BPE ID ascending)
    _fill_from_candidates([t for t in all_bpe_ids_sorted if cat_by_id[t] == "ja_kana"], "ja_kana_closure")

    # Priority 2: All CP932 single-kanji / Japanese punctuation / U+2000..U+27FF tech symbols
    _fill_from_candidates([t for t in all_bpe_ids_sorted if cat_by_id[t] == "ja_single"], "ja_single_closure")

    # Priority 3: Japanese multi-char technical compounds appearing in zero-leak corpus + repo docs/code
    if priority_corpus_ids:
        corpus_ja_multi = [
            t for t in all_bpe_ids_sorted
            if t in priority_corpus_ids and cat_by_id[t] == "ja_multi"
        ]
        _fill_from_candidates(corpus_ja_multi, "corpus_ja_multi_closure")
    else:
        bucket_additions["corpus_ja_multi_closure"] = 0

    # Priority 4: Remaining slots filled by original BPE ID ascending (pretraining frequency/merge priority)
    # from ASCII English/code and high-frequency Japanese CP932 compounds
    _fill_from_candidates(
        [t for t in all_bpe_ids_sorted if cat_by_id[t] in ("ascii_en_code", "ja_multi")],
        "priority_ascii_and_ja_multi_closure",
    )

    # Priority 5 (exact-fit fallback for small synthetic vocabularies): allow valid partial_utf8 nodes
    if len(kept) < target_bpe_count:
        _fill_from_candidates(
            [t for t in all_bpe_ids_sorted if cat_by_id[t] == "partial_utf8"],
            "partial_utf8_exact_fit",
        )

    assert len(kept) == target_bpe_count, (
        f"Could not reach exact target_bpe_count={target_bpe_count}; reached {len(kept)} "
        f"(non-excluded pool={len(all_bpe_ids_sorted) - len(excluded_ids)})"
    )

    # Strict invariants verification: 0 orphans & 0 excluded tokens
    orphans = [
        t for t in kept
        if t not in base_byte_set and (t not in parents or parents[t][0] not in kept or parents[t][1] not in kept)
    ]
    excl_kept = kept & excluded_ids
    assert len(orphans) == 0, f"BPE ancestor closure violated: {len(orphans)} orphan tokens found!"
    assert len(excl_kept) == 0, f"Excluded CN/other tokens leaked into kept set: {len(excl_kept)}"

    kept_bpe_old_ids = sorted(kept)
    kept_old_ids = kept_bpe_old_ids + added_old_ids
    assert len(kept_old_ids) == target_vocab_size

    old_to_new: dict[int, int] = {old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}
    kept_merges_count = sum(
        1 for lt, rt, mt, _ in parsed_merges if lt in kept and rt in kept and mt in kept
    )

    src_model_v = int(
        source_model_vocab_size
        if source_model_vocab_size is not None
        else max(max(all_bpe_ids_sorted, default=0), max(added_old_ids, default=0)) + 1
    )

    return VocabSurgeryPlan(
        source_bpe_count=len(all_bpe_ids_sorted),
        source_added_count=len(added_old_ids),
        source_model_vocab_size=src_model_v,
        target_vocab_size=target_vocab_size,
        target_bpe_count=target_bpe_count,
        kept_bpe_old_ids=kept_bpe_old_ids,
        added_old_ids=added_old_ids,
        kept_old_ids=kept_old_ids,
        old_to_new=old_to_new,
        orphan_count=len(orphans),
        excluded_kept_count=len(excl_kept),
        excluded_total_count=len(excluded_ids),
        kept_merges_count=kept_merges_count,
        source_merges_count=len(merges),
        category_counts_source=dict(Counter(cat_by_id.values())),
        category_counts_kept=dict(Counter(cat_by_id[t] for t in kept_bpe_old_ids)),
        bucket_additions=bucket_additions,
    )


# =============================================================================
# Tokenizer, Config, and OpenVINO Tokenizer IR Rebuilder
# =============================================================================


def _remap_id_or_list(value: Any, old_to_new: Mapping[int, int]) -> Any:
    """Remap a single int token ID or a list of int token IDs; preserve None."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        if value not in old_to_new:
            raise KeyError(f"Special token ID {value} missing from old_to_new mapping")
        return int(old_to_new[value])
    if isinstance(value, list):
        return [_remap_id_or_list(v, old_to_new) for v in value]
    return value


def rewrite_tokenizer_and_configs(
    src_dir: Path,
    dst_dir: Path,
    plan: VocabSurgeryPlan,
    *,
    convert_ov_tokenizers: bool = True,
) -> dict[str, Any]:
    """Rewrite tokenizer.json, config.json, generation_config.json, and compile OpenVINO tokenizers."""
    dst_dir.mkdir(parents=True, exist_ok=True)

    # 1. Rebuild tokenizer.json
    tok_raw = json.loads((src_dir / "tokenizer.json").read_text(encoding="utf-8"))
    src_vocab: dict[str, int] = tok_raw["model"]["vocab"]
    added_old_set = set(plan.added_old_ids)
    bpe_id_to_str = {int(tid): str(tok) for tok, tid in src_vocab.items() if int(tid) not in added_old_set}

    new_vocab: dict[str, int] = {}
    kept_bpe_set = set(plan.kept_bpe_old_ids)
    for new_id, old_id in enumerate(plan.kept_bpe_old_ids):
        new_vocab[bpe_id_to_str[old_id]] = new_id
    assert len(new_vocab) == plan.target_bpe_count

    # Filter merges preserving original rank order and original format (list vs str)
    new_merges: list[Any] = []
    for raw_m in tok_raw["model"]["merges"]:
        l_str, r_str = parse_merge_entry(raw_m)
        m_str = l_str + r_str
        if l_str in new_vocab and r_str in new_vocab and m_str in new_vocab:
            new_merges.append(raw_m)
    assert len(new_merges) == plan.kept_merges_count

    # Contiguously remap added_tokens to target_bpe_count .. target_vocab_size - 1
    src_added_by_id = {int(a["id"]): dict(a) for a in tok_raw.get("added_tokens", [])}
    new_added_tokens: list[dict[str, Any]] = []
    for old_aid in plan.added_old_ids:
        entry = dict(src_added_by_id[old_aid])
        entry["id"] = int(plan.old_to_new[old_aid])
        new_added_tokens.append(entry)
    assert [a["id"] for a in new_added_tokens] == list(range(plan.target_bpe_count, plan.target_vocab_size))

    new_tok_json = dict(tok_raw)
    new_tok_json["model"] = dict(tok_raw["model"])
    new_tok_json["model"]["vocab"] = new_vocab
    new_tok_json["model"]["merges"] = new_merges
    new_tok_json["added_tokens"] = new_added_tokens
    (dst_dir / "tokenizer.json").write_text(
        json.dumps(new_tok_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Copy tokenizer_config.json & chat_template.jinja verbatim (uses token strings, not raw IDs)
    for fname in ("tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        src_p = src_dir / fname
        if src_p.exists():
            shutil.copyfile(src_p, dst_dir / fname)

    # 3. Update config.json (vocab_size + bos/eos/pad token IDs)
    remapped_config_fields: dict[str, Any] = {}
    cfg_src = src_dir / "config.json"
    if cfg_src.exists():
        cfg = json.loads(cfg_src.read_text(encoding="utf-8"))
        cfg["vocab_size"] = int(plan.target_vocab_size)
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            if key in cfg and cfg[key] is not None:
                cfg[key] = _remap_id_or_list(cfg[key], plan.old_to_new)
                remapped_config_fields[f"config.{key}"] = cfg[key]
        (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Update generation_config.json (bos/eos/pad token IDs including list eos_token_id)
    gen_src = src_dir / "generation_config.json"
    if gen_src.exists():
        gcfg = json.loads(gen_src.read_text(encoding="utf-8"))
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            if key in gcfg and gcfg[key] is not None:
                gcfg[key] = _remap_id_or_list(gcfg[key], plan.old_to_new)
                remapped_config_fields[f"generation_config.{key}"] = gcfg[key]
        (dst_dir / "generation_config.json").write_text(
            json.dumps(gcfg, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # 5. Validate with HuggingFace AutoTokenizer & convert OpenVINO tokenizer/detokenizer
    ov_tok_converted = False
    hf_vocab_len = None
    if convert_ov_tokenizers:
        import openvino as ov
        import openvino_tokenizers as ov_tok
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(str(dst_dir))
        hf_vocab_len = len(hf_tok)
        assert hf_vocab_len == plan.target_vocab_size, (
            f"AutoTokenizer len ({hf_vocab_len}) != target_vocab_size ({plan.target_vocab_size})"
        )
        # Round-trip smoke check including Japanese, ASCII code, emoji, Simplified Chinese, Arabic
        probe_texts = [
            "設計仕様を確認します。const int x = 42;",
            "UTF-8 バイトフォールバック検証: 🚀 这们个设计 مرحبا Привет",
        ]
        for pt in probe_texts:
            ids = hf_tok.encode(pt, add_special_tokens=False)
            assert all(0 <= i < plan.target_vocab_size for i in ids)
            dec = hf_tok.decode(ids, skip_special_tokens=True)
            assert dec == pt, f"Round-trip mismatch: {pt!r} != {dec!r}"

        ov_tokenizer, ov_detokenizer = ov_tok.convert_tokenizer(hf_tok, with_detokenizer=True)
        ov.save_model(ov_tokenizer, str(dst_dir / "openvino_tokenizer.xml"))
        ov.save_model(ov_detokenizer, str(dst_dir / "openvino_detokenizer.xml"))
        ov_tok_converted = True

    return {
        "new_bpe_vocab_size": len(new_vocab),
        "new_merges_count": len(new_merges),
        "new_added_tokens_count": len(new_added_tokens),
        "hf_tokenizer_len": hf_vocab_len,
        "ov_tokenizers_converted": ov_tok_converted,
        "remapped_config_fields": remapped_config_fields,
    }


# =============================================================================
# OpenVINO FP16 IR Tied Weight Slicing & Logit Equivalence Verification
# =============================================================================


def slice_openvino_vocab_ir(
    src_xml_path: Path,
    dst_xml_path: Path,
    kept_old_ids: Sequence[int],
    *,
    old_vocab_size: int | None = None,
    compress_to_fp16: bool | None = None,
) -> dict[str, Any]:
    """Slice all tied/untied vocabulary Constant weight tensors (`[V_old, D]`) in an OpenVINO IR."""
    import openvino as ov
    from openvino import opset13

    t0 = time.perf_counter()
    core = ov.Core()
    model = core.read_model(str(src_xml_path))

    # Infer old_vocab_size from logits output trailing dim if omitted
    if old_vocab_size is None:
        logits_ps = model.outputs[0].partial_shape
        assert logits_ps[-1].is_static, f"Cannot infer static old_vocab_size from {logits_ps}"
        old_vocab_size = int(logits_ps[-1].get_length())

    idx_arr = np.asarray(kept_old_ids, dtype=np.int64)
    new_vocab_size = int(len(idx_arr))
    assert np.all((idx_arr >= 0) & (idx_arr < old_vocab_size)), "kept_old_ids out of range"

    replaced_nodes: list[dict[str, Any]] = []
    for op in list(model.get_ops()):
        if op.get_type_name() != "Constant":
            continue
        shape = list(op.get_output_shape(0))
        if len(shape) == 2 and shape[0] == old_vocab_size:
            orig_dtype = op.get_element_type()
            orig_name = op.get_friendly_name()
            orig_data = np.asarray(op.data)
            sliced_data = np.ascontiguousarray(orig_data[idx_arr, :])
            new_const = opset13.constant(sliced_data, dtype=orig_dtype, name=orig_name)
            op.output(0).replace(new_const.output(0))
            replaced_nodes.append(
                {
                    "name": orig_name,
                    "old_shape": shape,
                    "new_shape": list(sliced_data.shape),
                    "dtype": str(orig_dtype),
                    "params_removed": int((shape[0] - sliced_data.shape[0]) * shape[1]),
                }
            )

    assert len(replaced_nodes) >= 1, (
        f"No 2D Constant tensor with leading dim old_vocab_size={old_vocab_size} found in {src_xml_path}"
    )

    model.validate_nodes_and_infer_types()
    out_ps = model.outputs[0].partial_shape
    assert out_ps[-1].is_static and int(out_ps[-1].get_length()) == new_vocab_size, (
        f"Expected output logits trailing dim {new_vocab_size}, got {out_ps}"
    )

    dst_xml_path.parent.mkdir(parents=True, exist_ok=True)
    if compress_to_fp16 is None:
        # Preserve original precision: only compress_to_fp16 when replaced weight was already f16
        compress_to_fp16 = all("float16" in n["dtype"] for n in replaced_nodes)
    ov.save_model(model, str(dst_xml_path), compress_to_fp16=bool(compress_to_fp16))
    elapsed_s = time.perf_counter() - t0

    total_params_removed = sum(n["params_removed"] for n in replaced_nodes)
    del model
    gc.collect()
    return {
        "old_vocab_size": int(old_vocab_size),
        "new_vocab_size": new_vocab_size,
        "replaced_constants": replaced_nodes,
        "total_params_removed": int(total_params_removed),
        "output_logits_shape": str(out_ps),
        "elapsed_s": round(elapsed_s, 2),
    }


def verify_fp16_logit_equivalence(
    src_fp16_dir: Path,
    dst_fp16_dir: Path,
    plan: VocabSurgeryPlan,
    *,
    test_text: str | None = None,
    max_abs_tol: float = 1e-3,
) -> dict[str, Any]:
    """Prove FP16 logit equivalence between stock 152K IR and surgical 52K IR on surviving tokens.

    Compiles both OpenVINO IRs on CPU (deterministic FP32/FP16 reference) and verifies that for
    an input text whose every token survives in the 52K vocabulary:
      - `max |logits_152k[:, :, kept_old_ids] - logits_52k| < max_abs_tol` (typically 0.0 / <1e-4)
      - Top-10 next-token ranking on the final position matches 100% identically.
    """
    import openvino as ov
    from transformers import AutoTokenizer

    if test_text is None:
        test_text = (
            "マイクロカーネル型AIの設計では、日本語の仕様書と C# コードを正確に処理する。\n"
            "public sealed class MemoryRouter { public int Route(ReadOnlySpan<byte> buf) => buf.Length; }\n"
            "The latency budget is 1.0 ms."
        )

    tok_old = AutoTokenizer.from_pretrained(str(src_fp16_dir))
    tok_new = AutoTokenizer.from_pretrained(str(dst_fp16_dir))

    old_ids = tok_old.encode(test_text, add_special_tokens=False)
    missing_from_kept = [tid for tid in old_ids if tid not in plan.old_to_new]
    # Ensure every token in the equivalence probe survives in 52K (drop any rare token if needed)
    if missing_from_kept:
        kept_old_seq = [tid for tid in old_ids if tid in plan.old_to_new]
    else:
        kept_old_seq = list(old_ids)
    assert len(kept_old_seq) >= 8, "Probe sequence too short"

    mapped_new_seq = [plan.old_to_new[tid] for tid in kept_old_seq]
    # Also check direct 52K tokenization match on the decoded text of kept_old_seq
    probe_clean_text = tok_old.decode(kept_old_seq, skip_special_tokens=True)
    direct_new_ids = tok_new.encode(probe_clean_text, add_special_tokens=False)
    tokenization_exact_match = (direct_new_ids == mapped_new_seq)

    def _run_ov_logits(xml_path: Path, seq_ids: list[int]) -> np.ndarray:
        core = ov.Core()
        m = core.read_model(str(xml_path))
        compiled = core.compile_model(m, "CPU")
        req = compiled.create_infer_request()
        input_ids = np.asarray([seq_ids], dtype=np.int64)
        seq_len = input_ids.shape[1]
        feed: dict[str, np.ndarray] = {}
        for inp in compiled.inputs:
            nm = inp.any_name
            if nm == "input_ids":
                feed[nm] = input_ids
            elif nm == "attention_mask":
                feed[nm] = np.ones((1, seq_len), dtype=np.int64)
            elif nm == "position_ids":
                feed[nm] = np.arange(seq_len, dtype=np.int64)[None, :]
            elif nm == "beam_idx":
                feed[nm] = np.zeros((1,), dtype=np.int32)
        req.infer(feed)
        logits = np.array(req.get_output_tensor(0).data, copy=True)
        del req, compiled, m
        gc.collect()
        return logits

    logits_old = _run_ov_logits(src_fp16_dir / "openvino_model.xml", kept_old_seq)
    logits_new = _run_ov_logits(dst_fp16_dir / "openvino_model.xml", mapped_new_seq)

    idx_arr = np.asarray(plan.kept_old_ids, dtype=np.int64)
    logits_old_sliced = logits_old[:, :, idx_arr]
    assert logits_old_sliced.shape == logits_new.shape

    abs_diff = np.abs(logits_old_sliced.astype(np.float64) - logits_new.astype(np.float64))
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))

    last_old = logits_old_sliced[0, -1, :]
    last_new = logits_new[0, -1, :]
    top10_old = [int(i) for i in np.argsort(last_old)[-10:][::-1]]
    top10_new = [int(i) for i in np.argsort(last_new)[-10:][::-1]]
    top10_exact_match = (top10_old == top10_new)

    assert max_abs_diff < max_abs_tol, (
        f"FP16 logit equivalence failed: max_abs_diff={max_abs_diff} >= tol={max_abs_tol}"
    )
    assert top10_exact_match, f"Top-10 next-token ranking mismatch: {top10_old} vs {top10_new}"

    return {
        "probe_token_count": len(kept_old_seq),
        "probe_missing_in_52k_before_filter": len(missing_from_kept),
        "tokenization_exact_match": tokenization_exact_match,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "exact_zero_ulp": bool(max_abs_diff == 0.0),
        "top10_old_mapped_ids": top10_old,
        "top10_new_ids": top10_new,
        "top10_exact_match": top10_exact_match,
        "top5_decoded_tokens": [tok_new.decode([tid]) for tid in top10_new[:5]],
    }


# =============================================================================
# Stage-6 Champion Identical NNCF INT4_SYM AWQ + ScaleEst Quantizer for 52K IR
# =============================================================================


def quantize_52k_int4_sym_awq(
    fp16_52k_dir: Path,
    dst_int4_dir: Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Quantize the 52K FP16 IR using the exact Stage-6 Champion NPU40XX recipe:
    INT4_SYM, ratio=1.0, group_size=128, awq=True, scale_estimation=True on zero-leak 96 samples.
    """
    xml_out = dst_int4_dir / "openvino_model.xml"
    cfg_out = dst_int4_dir / "openvino_config.json"
    if (not force) and xml_out.exists() and cfg_out.exists():
        meta = json.loads(cfg_out.read_text(encoding="utf-8"))
        meta["reused_existing"] = True
        return meta

    import nncf
    import openvino as ov
    from transformers import AutoTokenizer
    from poc_b_socket.run_stage6_quant_and_daemon import build_zero_leak_96_samples

    samples = build_zero_leak_96_samples()
    tokenizer = AutoTokenizer.from_pretrained(str(fp16_52k_dir))
    core = ov.Core()

    def _transform(messages: list[dict[str, str]]) -> dict[str, np.ndarray]:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = tokenizer(prompt, return_tensors="np", truncation=True, max_length=512)
        input_ids = enc["input_ids"].astype(np.int64)
        seq_len = input_ids.shape[1]
        return {
            "input_ids": input_ids,
            "attention_mask": enc["attention_mask"].astype(np.int64),
            "position_ids": np.arange(seq_len, dtype=np.int64)[None, :],
            "beam_idx": np.zeros((1,), dtype=np.int32),
        }

    t0 = time.perf_counter()
    ov_model = core.read_model(str(fp16_52k_dir / "openvino_model.xml"))
    compressed = nncf.compress_weights(
        ov_model,
        mode=nncf.CompressWeightsMode.INT4_SYM,
        group_size=128,
        ratio=1.0,
        dataset=nncf.Dataset(samples, _transform),
        subset_size=len(samples),
        awq=True,
        scale_estimation=True,
    )

    dst_int4_dir.mkdir(parents=True, exist_ok=True)
    ov.save_model(compressed, str(xml_out), compress_to_fp16=True)

    # Copy tokenizer / config / OpenVINO tokenizer IR files via shutil.copyfile (preserves workspace NTFS ACL)
    for p in fp16_52k_dir.iterdir():
        if p.is_file() and p.name not in ("openvino_model.xml", "openvino_model.bin", "openvino_config.json"):
            shutil.copyfile(p, dst_int4_dir / p.name)

    elapsed_s = time.perf_counter() - t0
    meta = {
        "dtype": "int4_sym_awq_scale_est_r100_52k",
        "quantization_config": {
            "mode": "INT4_SYM",
            "group_size": 128,
            "ratio": 1.0,
            "awq": True,
            "scale_estimation": True,
            "subset_size": len(samples),
            "zero_leak_verified": True,
            "nncf_version": nncf.__version__,
        },
        "elapsed_s": round(elapsed_s, 2),
        "disk_mb": round(_dir_size_mb(dst_int4_dir), 2),
        "reused_existing": False,
    }
    cfg_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    del compressed, ov_model
    gc.collect()
    return meta


# =============================================================================
# End-to-End Track 12-A Pipeline Orchestrator
# =============================================================================


def run_vocab_surgery_pipeline(
    *,
    src_fp16_dir: Path,
    dst_fp16_dir: Path,
    dst_int4_dir: Path | None = None,
    target_vocab_size: int = DEFAULT_TARGET_VOCAB_SIZE,
    repo_root: Path = REPO_ROOT,
    force: bool = False,
    verify_logits: bool = True,
) -> dict[str, Any]:
    """Build `qwen3-1.7b-52k-fp16-ov` (and optionally `qwen3-1.7b-52k-int4-awq-ov`) from stock FP16 IR."""
    assert src_fp16_dir.resolve() != dst_fp16_dir.resolve(), "Refusing to overwrite source FP16 model directory!"
    if dst_int4_dir is not None:
        assert dst_int4_dir.resolve() != src_fp16_dir.resolve(), "Refusing to overwrite source model directory!"

    manifest_path = dst_fp16_dir / "vocab_surgery_manifest.json"
    fp16_ready = (
        (not force)
        and manifest_path.exists()
        and (dst_fp16_dir / "openvino_model.xml").exists()
        and (dst_fp16_dir / "openvino_tokenizer.xml").exists()
        and (dst_fp16_dir / "openvino_detokenizer.xml").exists()
    )

    if fp16_ready:
        report = json.loads(manifest_path.read_text(encoding="utf-8"))
        report["fp16_reused_existing"] = True
        print(f"[Track 12-A] Reusing existing 52K FP16 IR at {dst_fp16_dir}", flush=True)
    else:
        t0 = time.perf_counter()
        print(f"[Track 12-A] Loading stock tokenizer & config from {src_fp16_dir}...", flush=True)
        tok_raw = json.loads((src_fp16_dir / "tokenizer.json").read_text(encoding="utf-8"))
        cfg_raw = json.loads((src_fp16_dir / "config.json").read_text(encoding="utf-8"))
        src_vocab_size = int(cfg_raw["vocab_size"])

        print("[Track 12-A] Collecting zero-leak Japanese compound token IDs from calibration & sanitized repo...", flush=True)
        corpus_ids = collect_zero_leak_repo_corpus_token_ids(src_fp16_dir, repo_root=repo_root)

        print(f"[Track 12-A] Computing BPE ancestor closure for target_vocab_size={target_vocab_size}...", flush=True)
        plan = select_vocab_with_bpe_closure(
            vocab=tok_raw["model"]["vocab"],
            merges=tok_raw["model"]["merges"],
            added_tokens=tok_raw.get("added_tokens", []),
            target_vocab_size=target_vocab_size,
            source_model_vocab_size=src_vocab_size,
            priority_corpus_ids=corpus_ids,
            require_256_align=True,
        )

        print(
            f"[Track 12-A] Rewriting tokenizer.json/config.json & compiling OpenVINO tokenizers -> {dst_fp16_dir}...",
            flush=True,
        )
        tok_meta = rewrite_tokenizer_and_configs(src_fp16_dir, dst_fp16_dir, plan, convert_ov_tokenizers=True)

        print("[Track 12-A] Slicing OpenVINO FP16 IR tied embedding/LM-head weight tensor...", flush=True)
        ir_meta = slice_openvino_vocab_ir(
            src_fp16_dir / "openvino_model.xml",
            dst_fp16_dir / "openvino_model.xml",
            plan.kept_old_ids,
            old_vocab_size=src_vocab_size,
        )

        logit_eq: dict[str, Any] | None = None
        if verify_logits:
            print("[Track 12-A] Verifying FP16 logit equivalence (152K vs 52K on CPU reference)...", flush=True)
            logit_eq = verify_fp16_logit_equivalence(src_fp16_dir, dst_fp16_dir, plan)
            print(
                f"  -> FP16 Logit Equivalence PASS: max_abs_diff={logit_eq['max_abs_diff']:.6e}, "
                f"top10_match={logit_eq['top10_exact_match']}, tok_match={logit_eq['tokenization_exact_match']}",
                flush=True,
            )

        report = {
            "src_fp16_dir": str(src_fp16_dir),
            "dst_fp16_dir": str(dst_fp16_dir),
            "fp16_reused_existing": False,
            "fp16_surgery_elapsed_s": round(time.perf_counter() - t0, 2),
            "src_fp16_disk_mb": round(_dir_size_mb(src_fp16_dir), 2),
            "dst_fp16_disk_mb": round(_dir_size_mb(dst_fp16_dir), 2),
            "corpus_unique_ids_seen": len(corpus_ids),
            "plan_summary": plan.summary_dict(),
            "tokenizer_rebuild": tok_meta,
            "ir_slice": ir_meta,
            "fp16_logit_equivalence": logit_eq,
        }
        manifest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[Track 12-A] Saved 52K FP16 IR ({report['dst_fp16_disk_mb']} MB vs {report['src_fp16_disk_mb']} MB, "
            f"-{ir_meta['total_params_removed']:,} params) -> {dst_fp16_dir}",
            flush=True,
        )

    if dst_int4_dir is not None:
        print(
            f"[Track 12-A] Quantizing 52K FP16 IR -> INT4_SYM AWQ + ScaleEst ({dst_int4_dir})...",
            flush=True,
        )
        q_meta = quantize_52k_int4_sym_awq(dst_fp16_dir, dst_int4_dir, force=force)
        report["int4_awq"] = q_meta
        report["dst_int4_dir"] = str(dst_int4_dir)
        print(
            f"[Track 12-A] 52K INT4_SYM AWQ ready ({q_meta['disk_mb']} MB, reused={q_meta.get('reused_existing')})",
            flush=True,
        )

    return report
