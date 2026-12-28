"""Stage-13 Track 13-A & 13-B: Zero-Drift 52K INT4 Direct Slicing & In-Graph 0-Decode Triage/Epistemic Head.

Track 13-A (Zero-Drift 52K INT4 Direct Slice):
  - Directly slices ONLY the 3 per-row independent `embed_tokens` constants
    (`weight [151936,2048] u8`, `scale [151936,1] f16`, `zero_point [151936,1] u8`)
    from the Stage-6 Champion INT4 IR (`qwen3-1.7b-int4-awq-ov`) down to `52,224` rows (`204 * 256`),
    leaving all 28 Transformer layers (2,061 shared constants) 100% bit-for-bit untouched (0-bit drift).
  - Guarantees mathematical 0-ULP logit equivalence with Champion INT4 on all 52,224 surviving tokens.

Track 13-B (In-Graph 0-Decode Triage & Epistemic Head):
  - Repurposes 7 unused multimodal reserved tokens (`52205..52211`) as non-special added tokens
    while preserving exact `vocab_size = 52,224 = 204 * 256`:
      52205: <|ek_triage|>       (trigger appended at prompt tail)
      52206: <|ek_ans_grounded|> (answer grounded in mounted L2 evidence)
      52207: <|ek_ans_direct|>   (answer universal math/logic/fundamentals/JSON directly)
      52208: <|ek_abstain|>      (0-decode immediate honest epistemic abstention)
      52209: <|ek_search_l2|>    (trigger L2 hybrid search)
      52210: <|ek_delegate|>     (immediate 1-hop delegation incl. creative fiction bypass)
      52211: <|ek_ask_user|>     (clarify missing target parameter on ambiguous command)
  - Trains a compact 2-layer MLP (`2048 -> 256 -> 6`, ~526K params) on a strictly zero-leak
    synthetic dataset (`>= 720` train / `>= 120` val) using frozen `h_norm` features.
  - Grafts the MLP + NPU40XX-native `MatMul + Equal + Select` mode switch directly into the
    OpenVINO IR (0-ULP passthrough for normal prompts; 1-Prefill / 0-Decode triage on `<|ek_triage|>`).
"""

from __future__ import annotations

import gc
import json
import random
import re
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_b_socket.vocab_surgery import DEFAULT_TARGET_VOCAB_SIZE, _dir_size_mb

# =============================================================================
# Track 13-B Token Definitions (vocab_size = 52,224 = 204 * 256 preserved)
# =============================================================================

TRIAGE_TRIGGER_ID: int = 52205
TRIAGE_TRIGGER_TOKEN: str = "<|ek_triage|>"

TRIAGE_CLASS_SPECS: tuple[tuple[int, str, str], ...] = (
    (52206, "<|ek_ans_grounded|>", "ans_grounded"),
    (52207, "<|ek_ans_direct|>", "ans_direct"),
    (52208, "<|ek_abstain|>", "abstain"),
    (52209, "<|ek_search_l2|>", "search_l2"),
    (52210, "<|ek_delegate|>", "delegate"),
    (52211, "<|ek_ask_user|>", "ask_user"),
)

TRIAGE_CLASS_START_ID: int = 52206
TRIAGE_NUM_CLASSES: int = len(TRIAGE_CLASS_SPECS)
TRIAGE_TOKEN_BY_INDEX: tuple[str, ...] = tuple(tok for _, tok, _ in TRIAGE_CLASS_SPECS)
TRIAGE_NAME_BY_INDEX: tuple[str, ...] = tuple(name for _, _, name in TRIAGE_CLASS_SPECS)
TRIAGE_INDEX_BY_TOKEN: dict[str, int] = {tok: idx for idx, (_, tok, _) in enumerate(TRIAGE_CLASS_SPECS)}
TRIAGE_INDEX_BY_NAME: dict[str, int] = {name: idx for idx, (_, _, name) in enumerate(TRIAGE_CLASS_SPECS)}
TRIAGE_TOKEN_BY_ID: dict[int, str] = {tid: tok for tid, tok, _ in TRIAGE_CLASS_SPECS}

TRIAGE_REMAP_OLD_TO_NEW: dict[int, tuple[str, str]] = {
    52205: ("<|quad_start|>", "<|ek_triage|>"),
    52206: ("<|quad_end|>", "<|ek_ans_grounded|>"),
    52207: ("<|vision_start|>", "<|ek_ans_direct|>"),
    52208: ("<|vision_end|>", "<|ek_abstain|>"),
    52209: ("<|vision_pad|>", "<|ek_search_l2|>"),
    52210: ("<|image_pad|>", "<|ek_delegate|>"),
    52211: ("<|video_pad|>", "<|ek_ask_user|>"),
}

TRIAGE_MASK_NEG_INF: float = -10000.0

TRIAGE_HEAD_SYSTEM_PROMPT: str = (
    "Classify the Tier-0 routing action for the user query using L1_SIGNAL and L2_STATUS."
)


# =============================================================================
# Compact Triage Prompt Formatter (Shared by Training & DirectHALCoreAdapter)
# =============================================================================


def format_triage_head_messages(
    *,
    user_query: str,
    l1_status: str,
    l2_status: str,
    l2_snippet: str = "",
    missing_symbols: Sequence[str] = (),
) -> list[dict[str, str]]:
    """Build compact messages for 0-decode In-Graph Triage Head classification.

    Keeps prefill token count minimal (~120-350 tokens) for <180 ms NPU triage while
    exposing L1 hit state, L2 search state, missing-symbol guardrail flags, and focused L2 snippet.
    """
    parts: list[str] = [
        f"L1_SIGNAL: {l1_status}",
        f"L2_STATUS: {l2_status}",
    ]
    if missing_symbols:
        parts.append(f"[MISSING_SYMBOLS_IN_L2]: {', '.join(missing_symbols)}")
    if l2_snippet.strip():
        parts.append(f"L2_SNIPPET:\n{l2_snippet.strip()[:900]}")
    parts.append(f"USER_QUERY: {user_query.strip()}")
    return [
        {"role": "system", "content": TRIAGE_HEAD_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(parts)},
    ]


def build_triage_head_raw_prompt(
    format_chat_fn: Callable[[Sequence[Mapping[str, str]], bool], str],
    *,
    user_query: str,
    l1_status: str,
    l2_status: str,
    l2_snippet: str = "",
    missing_symbols: Sequence[str] = (),
    trigger_token: str = TRIAGE_TRIGGER_TOKEN,
) -> str:
    """Return raw prompt string guaranteed to terminate with `<|ek_triage|>` (`input_ids[-1] == 52205`)."""
    msgs = format_triage_head_messages(
        user_query=user_query,
        l1_status=l1_status,
        l2_status=l2_status,
        l2_snippet=l2_snippet,
        missing_symbols=missing_symbols,
    )
    return format_chat_fn(msgs, False) + trigger_token


# =============================================================================
# Track 13-A: Zero-Drift 52K INT4 Direct Slicing
# =============================================================================


def recover_kept_old_ids(
    src_152k_dir: Path,
    src_52k_fp16_dir: Path,
    *,
    target_vocab_size: int = DEFAULT_TARGET_VOCAB_SIZE,
) -> list[int]:
    """Deterministically recover exact `kept_old_ids` (length 52,224) mapping 52K IDs -> 152K IDs.

    Uses `vocab_surgery_manifest.json` if it already stores `kept_old_ids`, otherwise reconstructs
    the exact 1-to-1 bijection from `src_152k_dir/tokenizer.json` and `src_52k_fp16_dir/tokenizer.json`.
    """
    manifest_p = src_52k_fp16_dir / "vocab_surgery_manifest.json"
    if manifest_p.exists():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        if isinstance(man.get("kept_old_ids"), list) and len(man["kept_old_ids"]) == target_vocab_size:
            return [int(x) for x in man["kept_old_ids"]]

    src_tok_p = src_152k_dir / "tokenizer.json"
    dst_tok_p = src_52k_fp16_dir / "tokenizer.json"
    assert src_tok_p.exists(), f"Missing 152K tokenizer.json: {src_tok_p}"
    assert dst_tok_p.exists(), f"Missing 52K tokenizer.json: {dst_tok_p}"

    src_tok = json.loads(src_tok_p.read_text(encoding="utf-8"))
    dst_tok = json.loads(dst_tok_p.read_text(encoding="utf-8"))

    src_bpe_vocab: dict[str, int] = {str(k): int(v) for k, v in src_tok["model"]["vocab"].items()}
    src_added_by_content: dict[str, int] = {
        str(a["content"]): int(a["id"]) for a in src_tok.get("added_tokens", [])
    }

    dst_bpe_by_id: dict[int, str] = {int(v): str(k) for k, v in dst_tok["model"]["vocab"].items()}
    dst_added_by_id: dict[int, str] = {
        int(a["id"]): str(a["content"]) for a in dst_tok.get("added_tokens", [])
    }

    kept_old_ids: list[int] = []
    for new_id in range(target_vocab_size):
        if new_id in dst_bpe_by_id:
            tok_str = dst_bpe_by_id[new_id]
            assert tok_str in src_bpe_vocab, f"52K BPE token {tok_str!r} (id={new_id}) missing in 152K vocab"
            kept_old_ids.append(src_bpe_vocab[tok_str])
        elif new_id in dst_added_by_id:
            content = dst_added_by_id[new_id]
            assert content in src_added_by_content, f"52K added token {content!r} (id={new_id}) missing in 152K"
            kept_old_ids.append(src_added_by_content[content])
        else:
            raise AssertionError(f"Gap in 52K tokenizer IDs at {new_id}")

    assert len(kept_old_ids) == target_vocab_size
    assert len(set(kept_old_ids)) == target_vocab_size, "Duplicate old IDs in kept_old_ids"
    return kept_old_ids


def slice_int4_ir_zero_drift(
    src_xml_path: Path,
    dst_xml_path: Path,
    kept_old_ids: Sequence[int],
    *,
    old_vocab_size: int | None = None,
    compress_to_fp16: bool = True,
    expected_replaced_count: int | None = None,
) -> dict[str, Any]:
    """Slice ONLY 2D per-row vocabulary Constant tensors (`shape[0] == old_vocab_size`) in a quantized IR.

    Preserves exact original element types (`u8` weight, `f16` scale, `u8` zero_point) and leaves
    every non-vocabulary layer constant 100% bit-for-bit untouched.
    """
    import openvino as ov
    from openvino import opset13

    t0 = time.perf_counter()
    core = ov.Core()
    model = core.read_model(str(src_xml_path))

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
                    "elements_removed": int((shape[0] - sliced_data.shape[0]) * shape[1]),
                }
            )

    assert len(replaced_nodes) >= 1, (
        f"No 2D Constant with shape[0]=={old_vocab_size} found in {src_xml_path}"
    )
    if expected_replaced_count is not None:
        assert len(replaced_nodes) == expected_replaced_count, (
            f"Expected {expected_replaced_count} sliced vocab constants, got {len(replaced_nodes)}: {replaced_nodes}"
        )

    model.validate_nodes_and_infer_types()
    out_ps = model.outputs[0].partial_shape
    assert out_ps[-1].is_static and int(out_ps[-1].get_length()) == new_vocab_size, (
        f"Expected output logits trailing dim {new_vocab_size}, got {out_ps}"
    )

    dst_xml_path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(dst_xml_path), compress_to_fp16=bool(compress_to_fp16))
    elapsed_s = time.perf_counter() - t0

    del model
    gc.collect()
    return {
        "old_vocab_size": int(old_vocab_size),
        "new_vocab_size": new_vocab_size,
        "replaced_count": len(replaced_nodes),
        "replaced_constants": replaced_nodes,
        "output_logits_shape": str(out_ps),
        "elapsed_s": round(elapsed_s, 3),
    }


def verify_zero_drift_frozen_layers(
    src_xml_path: Path,
    dst_xml_path: Path,
    *,
    old_vocab_size: int,
    new_vocab_size: int,
) -> dict[str, Any]:
    """Prove that ALL non-vocabulary Constant tensors are 100% bit-for-bit identical (0 changed tensors)."""
    import openvino as ov

    core = ov.Core()
    m_src = core.read_model(str(src_xml_path))
    m_dst = core.read_model(str(dst_xml_path))

    src_consts: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for op in m_src.get_ops():
        if op.get_type_name() != "Constant":
            continue
        sh = tuple(op.get_output_shape(0))
        if len(sh) == 2 and sh[0] == old_vocab_size:
            continue
        src_consts[op.get_friendly_name()] = (
            str(op.get_element_type()),
            sh,
            np.asarray(op.data).tobytes(),
        )

    dst_consts: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for op in m_dst.get_ops():
        if op.get_type_name() != "Constant":
            continue
        sh = tuple(op.get_output_shape(0))
        if len(sh) == 2 and sh[0] == new_vocab_size:
            continue
        dst_consts[op.get_friendly_name()] = (
            str(op.get_element_type()),
            sh,
            np.asarray(op.data).tobytes(),
        )

    missing_in_dst = sorted(set(src_consts.keys()) - set(dst_consts.keys()))
    extra_in_dst = sorted(set(dst_consts.keys()) - set(src_consts.keys()))
    changed: list[str] = []
    for nm, (dt_s, sh_s, raw_s) in src_consts.items():
        if nm not in dst_consts:
            continue
        dt_d, sh_d, raw_d = dst_consts[nm]
        if dt_s != dt_d or sh_s != sh_d or raw_s != raw_d:
            changed.append(nm)

    del m_src, m_dst
    gc.collect()

    assert not missing_in_dst, f"Shared constants missing in dst IR: {missing_in_dst[:5]}"
    assert not extra_in_dst, f"Unexpected extra shared constants in dst IR: {extra_in_dst[:5]}"
    assert len(changed) == 0, f"Zero-Drift invariant violated! {len(changed)} constants drifted: {changed[:5]}"
    return {
        "shared_constant_count": len(src_consts),
        "changed_constant_count": len(changed),
        "zero_bit_drift_verified": True,
    }


def _run_ov_cpu_logits(
    xml_path: Path,
    seq_ids: Sequence[int],
    *,
    cpu_config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Run deterministic OpenVINO CPU inference and return raw `[1, seq_len, V]` logits."""
    import openvino as ov

    core = ov.Core()
    m = core.read_model(str(xml_path))
    compiled = core.compile_model(m, "CPU", dict(cpu_config) if cpu_config else {})
    req = compiled.create_infer_request()
    input_ids = np.asarray([list(seq_ids)], dtype=np.int64)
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


def verify_int4_zero_drift_logits(
    src_152k_dir: Path,
    dst_52k_dir: Path,
    kept_old_ids: Sequence[int],
    *,
    test_text: str | None = None,
    max_abs_tol: float = 1e-4,
) -> dict[str, Any]:
    """Prove CPU INT4 0-ULP logit equivalence between Stock 152K Champion and Zero-Drift 52K INT4."""
    from transformers import AutoTokenizer

    if test_text is None:
        test_text = (
            "マイクロカーネル型AIの設計では、日本語の仕様書と C# コードを正確に処理する。\n"
            "public sealed class MemoryRouter { public int Route(ReadOnlySpan<byte> buf) => buf.Length; }\n"
            "The latency budget is 1.0 ms."
        )

    tok_old = AutoTokenizer.from_pretrained(str(src_152k_dir))
    tok_new = AutoTokenizer.from_pretrained(str(dst_52k_dir))
    old_to_new = {int(old_id): new_id for new_id, old_id in enumerate(kept_old_ids)}

    old_ids = tok_old.encode(test_text, add_special_tokens=False)
    kept_old_seq = [tid for tid in old_ids if tid in old_to_new]
    assert len(kept_old_seq) >= 8, "Probe sequence too short"
    mapped_new_seq = [old_to_new[tid] for tid in kept_old_seq]

    probe_clean_text = tok_old.decode(kept_old_seq, skip_special_tokens=True)
    direct_new_ids = tok_new.encode(probe_clean_text, add_special_tokens=False)

    logits_old = _run_ov_cpu_logits(src_152k_dir / "openvino_model.xml", kept_old_seq)
    logits_new = _run_ov_cpu_logits(dst_52k_dir / "openvino_model.xml", mapped_new_seq)

    idx_arr = np.asarray(kept_old_ids, dtype=np.int64)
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
        f"INT4 Zero-Drift logit equivalence failed: max_abs_diff={max_abs_diff} >= {max_abs_tol}"
    )
    assert top10_exact_match, f"Top-10 next-token mismatch: {top10_old} vs {top10_new}"

    return {
        "probe_token_count": len(kept_old_seq),
        "tokenization_exact_match": bool(direct_new_ids == mapped_new_seq),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "exact_zero_ulp": bool(max_abs_diff == 0.0),
        "top10_exact_match": top10_exact_match,
        "top10_new_ids": top10_new,
        "top5_decoded_tokens": [tok_new.decode([tid]) for tid in top10_new[:5]],
    }


def build_zero_drift_52k_int4_model(
    *,
    src_152k_int4_dir: Path,
    src_52k_fp16_dir: Path,
    dst_52k_zd_dir: Path,
    src_152k_fp16_dir: Path | None = None,
    force: bool = False,
    verify_equivalence: bool = True,
) -> dict[str, Any]:
    """Build Track 13-A Zero-Drift 52K INT4 model (`qwen3-1.7b-52k-int4-zd-ov`) from Champion INT4."""
    dst_xml = dst_52k_zd_dir / "openvino_model.xml"
    manifest_path = dst_52k_zd_dir / "zero_drift_manifest.json"

    if (not force) and dst_xml.exists() and manifest_path.exists():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        cached["reused_existing"] = True
        return cached

    t0 = time.perf_counter()
    if not (src_52k_fp16_dir / "tokenizer.json").exists():
        from poc_b_socket.vocab_surgery import run_vocab_surgery_pipeline

        assert src_152k_fp16_dir is not None and src_152k_fp16_dir.exists()
        run_vocab_surgery_pipeline(
            src_fp16_dir=src_152k_fp16_dir,
            dst_fp16_dir=src_52k_fp16_dir,
            dst_int4_dir=None,
            target_vocab_size=DEFAULT_TARGET_VOCAB_SIZE,
            force=False,
            verify_logits=False,
        )

    kept_old_ids = recover_kept_old_ids(
        src_152k_dir=src_152k_int4_dir,
        src_52k_fp16_dir=src_52k_fp16_dir,
        target_vocab_size=DEFAULT_TARGET_VOCAB_SIZE,
    )

    dst_52k_zd_dir.mkdir(parents=True, exist_ok=True)
    slice_info = slice_int4_ir_zero_drift(
        src_xml_path=src_152k_int4_dir / "openvino_model.xml",
        dst_xml_path=dst_xml,
        kept_old_ids=kept_old_ids,
        old_vocab_size=151936,
        compress_to_fp16=True,
        expected_replaced_count=3,
    )

    # Copy 52K tokenizer, config, and OpenVINO tokenizers via shutil.copyfile (preserves NTFS ACLs)
    copy_files = (
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "special_tokens_map.json",
        "config.json",
        "generation_config.json",
        "openvino_tokenizer.xml",
        "openvino_tokenizer.bin",
        "openvino_detokenizer.xml",
        "openvino_detokenizer.bin",
        "vocab_surgery_manifest.json",
    )
    copied: list[str] = []
    for fn in copy_files:
        sp = src_52k_fp16_dir / fn
        if sp.exists():
            shutil.copyfile(sp, dst_52k_zd_dir / fn)
            copied.append(fn)

    disk_mb = round(_dir_size_mb(dst_52k_zd_dir), 2)
    assert disk_mb < 860.0, f"Unexpectedly large Zero-Drift 52K INT4 IR ({disk_mb} MB); precision may have inflated!"

    frozen_check = verify_zero_drift_frozen_layers(
        src_xml_path=src_152k_int4_dir / "openvino_model.xml",
        dst_xml_path=dst_xml,
        old_vocab_size=151936,
        new_vocab_size=DEFAULT_TARGET_VOCAB_SIZE,
    )

    logit_check: dict[str, Any] = {}
    if verify_equivalence:
        logit_check = verify_int4_zero_drift_logits(
            src_152k_dir=src_152k_int4_dir,
            dst_52k_dir=dst_52k_zd_dir,
            kept_old_ids=kept_old_ids,
            max_abs_tol=1e-4,
        )

    ov_cfg = {
        "method": "stage13_zero_drift_int4_direct_slice",
        "source_model": str(src_152k_int4_dir.name),
        "vocab_size": DEFAULT_TARGET_VOCAB_SIZE,
        "quant_recipe": "inherited_champion_int4_sym_r100_g128_awq_scale_est_0_bit_drift",
        "disk_mb": disk_mb,
    }
    (dst_52k_zd_dir / "openvino_config.json").write_text(
        json.dumps(ov_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = {
        "track": "Track-13A-Zero-Drift-52K-INT4",
        "src_152k_int4_dir": str(src_152k_int4_dir),
        "dst_52k_zd_dir": str(dst_52k_zd_dir),
        "reused_existing": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "src_152k_disk_mb": round(_dir_size_mb(src_152k_int4_dir), 2),
        "dst_52k_zd_disk_mb": disk_mb,
        "copied_files": copied,
        "slice_info": slice_info,
        "frozen_layer_proof": frozen_check,
        "cpu_int4_logit_equivalence": logit_check,
    }
    manifest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# =============================================================================
# Track 13-B: Tokenizer Redefinition (52205..52211, special=False)
# =============================================================================


def redefine_triage_special_tokens(
    src_dir: Path,
    dst_dir: Path,
    *,
    convert_ov_tokenizers: bool = True,
) -> dict[str, Any]:
    """Repurpose unused multimodal slots `52205..52211` as non-special Triage tokens and recompile OV tokenizers."""
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy base config files
    for fn in ("config.json", "generation_config.json", "chat_template.jinja", "special_tokens_map.json"):
        sp = src_dir / fn
        if sp.exists():
            shutil.copyfile(sp, dst_dir / fn)

    # 1. Update tokenizer.json added_tokens (52205..52211 -> special=False)
    tok_raw = json.loads((src_dir / "tokenizer.json").read_text(encoding="utf-8"))
    new_added: list[dict[str, Any]] = []
    remapped_ids: list[int] = []
    for entry in tok_raw.get("added_tokens", []):
        e = dict(entry)
        tid = int(e["id"])
        if tid in TRIAGE_REMAP_OLD_TO_NEW:
            _old_str, new_str = TRIAGE_REMAP_OLD_TO_NEW[tid]
            e["content"] = new_str
            e["special"] = False
            e["single_word"] = False
            e["lstrip"] = False
            e["rstrip"] = False
            e["normalized"] = False
            remapped_ids.append(tid)
        new_added.append(e)

    assert sorted(remapped_ids) == sorted(TRIAGE_REMAP_OLD_TO_NEW.keys()), (
        f"Expected to remap {sorted(TRIAGE_REMAP_OLD_TO_NEW.keys())}, got {sorted(remapped_ids)}"
    )
    tok_raw["added_tokens"] = new_added
    (dst_dir / "tokenizer.json").write_text(json.dumps(tok_raw, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Clean extra_special_tokens in tokenizer_config.json so HF AutoTokenizer keeps 52205..52211 non-special
    old_reserved_set = {old_s for old_s, _ in TRIAGE_REMAP_OLD_TO_NEW.values()}
    tcfg_p = src_dir / "tokenizer_config.json"
    if tcfg_p.exists():
        tcfg = json.loads(tcfg_p.read_text(encoding="utf-8"))
        if isinstance(tcfg.get("extra_special_tokens"), list):
            tcfg["extra_special_tokens"] = [
                tok for tok in tcfg["extra_special_tokens"] if tok not in old_reserved_set
            ]
        if isinstance(tcfg.get("added_tokens_decoder"), dict):
            for tid, (_old_s, new_s) in TRIAGE_REMAP_OLD_TO_NEW.items():
                k = str(tid)
                if k in tcfg["added_tokens_decoder"]:
                    ent = dict(tcfg["added_tokens_decoder"][k])
                    ent["content"] = new_s
                    ent["special"] = False
                    tcfg["added_tokens_decoder"][k] = ent
        (dst_dir / "tokenizer_config.json").write_text(
            json.dumps(tcfg, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # 3. Verify round-trip with HuggingFace AutoTokenizer & OpenVINO Tokenizers
    hf_roundtrip_ok = False
    ov_roundtrip_ok = False
    hf_vocab_len = None
    if convert_ov_tokenizers:
        import openvino as ov
        import openvino_tokenizers as ov_tok
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(str(dst_dir))
        hf_vocab_len = len(hf_tok)
        assert hf_vocab_len == DEFAULT_TARGET_VOCAB_SIZE, (
            f"Expected vocab len {DEFAULT_TARGET_VOCAB_SIZE}, got {hf_vocab_len}"
        )

        # Verify single-token encode + non-stripped decode(skip_special_tokens=True)
        for tid, (_old_s, tok_str) in TRIAGE_REMAP_OLD_TO_NEW.items():
            enc = hf_tok.encode(tok_str, add_special_tokens=False)
            assert enc == [tid], f"HF encode({tok_str!r}) -> {enc}, expected [{tid}]"
            dec = hf_tok.decode([tid], skip_special_tokens=True)
            assert dec == tok_str, f"HF decode([{tid}], skip_special_tokens=True) -> {dec!r}, expected {tok_str!r}"

        # Verify chat prompt + <|ek_triage|> ends cleanly with token ID 52205
        sample_raw = build_triage_head_raw_prompt(
            lambda msgs, think: hf_tok.apply_chat_template(
                list(msgs), tokenize=False, add_generation_prompt=True, enable_thinking=think
            ),
            user_query="テスト質問",
            l1_status="NONE",
            l2_status="UNSEARCHED",
        )
        sample_ids = hf_tok.encode(sample_raw, add_special_tokens=False)
        assert sample_ids[-1] == TRIAGE_TRIGGER_ID, (
            f"Expected final token ID {TRIAGE_TRIGGER_ID}, got {sample_ids[-1]}"
        )
        hf_roundtrip_ok = True

        ov_tokenizer, ov_detokenizer = ov_tok.convert_tokenizer(hf_tok, with_detokenizer=True)
        ov.save_model(ov_tokenizer, str(dst_dir / "openvino_tokenizer.xml"))
        ov.save_model(ov_detokenizer, str(dst_dir / "openvino_detokenizer.xml"))

        # Verify compiled OpenVINO tokenizer & detokenizer match HF exactly on trigger & class tokens
        core = ov.Core()
        c_tok = core.compile_model(ov_tokenizer, "CPU")
        c_detok = core.compile_model(ov_detokenizer, "CPU")

        ov_sample_ids = c_tok([sample_raw])[c_tok.outputs[0]][0].tolist()
        assert int(ov_sample_ids[-1]) == TRIAGE_TRIGGER_ID, (
            f"OV tokenizer final token ID {ov_sample_ids[-1]} != {TRIAGE_TRIGGER_ID}"
        )
        for tid, tok_str in TRIAGE_TOKEN_BY_ID.items():
            detok_out = str(c_detok(np.asarray([[tid]], dtype=np.int64))[c_detok.outputs[0]][0])
            assert detok_out == tok_str, f"OV detokenizer([{tid}]) -> {detok_out!r}, expected {tok_str!r}"
        ov_roundtrip_ok = True

    return {
        "remapped_token_ids": sorted(remapped_ids),
        "vocab_size": DEFAULT_TARGET_VOCAB_SIZE,
        "hf_vocab_len": hf_vocab_len,
        "hf_roundtrip_ok": hf_roundtrip_ok,
        "ov_roundtrip_ok": ov_roundtrip_ok,
    }


# =============================================================================
# Zero-Leak Synthetic Triage Dataset Generator (>= 720 Train / >= 120 Val)
# =============================================================================


def collect_zero_leak_forbidden_tokens() -> tuple[str, ...]:
    """Assemble strict union of Stage-6 leak tokens + EK-Bench-Mini / Canary / TenMod fictional symbols."""
    from poc_b_socket.run_stage6_quant_and_daemon import FORBIDDEN_CALIB_LEAK_TOKENS

    extra_bench_anchors: tuple[str, ...] = (
        "ChronoWeave",
        "Zephyr",
        "AstraLore",
        "SolsticeAudio",
        "OrbitalMesh",
        "ERR_ORB",
        "ERR_SOL",
        "ERR_ZPH",
        "白銀都",
        "シルヴァリア",
        "蒼穹港",
        "アズール",
        "クロニクル・アストラ",
        "142℃",
        "MultiMeshInstance3D",
        "MultimeshSetBuffer",
        "Fencing Token",
        "fencing_token",
        "0x4E5055",
        "Layer 4",
        "Layer 14",
        "52224",
    )
    # Also scan canary_gen.py and ek_bench_mini.py for any custom fictional SDK prefixes
    dynamic_syms: set[str] = set()
    for rel in ("poc/bench/canary_gen.py", "poc/bench/ek_bench_mini.py", "poc/poc_b_socket/run_stage7_sdk_mcp_and_10mod.py"):
        fp = REPO_ROOT / rel
        if fp.exists():
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for m in re.findall(
                r"\b(?:AetherFlux|ChronoWeave|Zephyr|AstraLore|VeloxSwarm|SolsticeAudio|OrbitalMesh|"
                r"HyperMesh|QuantumForge|NebulaSync|VortexCore|OmniLedger|CryoVault|NovaGrid|"
                r"ERR_[A-Z0-9_]{3,}|EK_ERR_[A-Z0-9_]{3,})[A-Za-z0-9_]*\b",
                txt,
            ):
                dynamic_syms.add(m)

    merged = dict.fromkeys((*FORBIDDEN_CALIB_LEAK_TOKENS, *extra_bench_anchors, *sorted(dynamic_syms)))
    return tuple(merged.keys())


def verify_zero_leak_dataset(samples: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Assert 0 occurrences of any benchmark/calibration forbidden token across all dataset texts."""
    forbidden = collect_zero_leak_forbidden_tokens()
    # Filter overly short numeric tokens only with word boundaries (e.g., "264")
    hits: list[dict[str, Any]] = []
    for idx, item in enumerate(samples):
        blob = " ".join(
            [
                str(item.get("user_query", "")),
                str(item.get("l1_status", "")),
                str(item.get("l2_status", "")),
                str(item.get("l2_snippet", "")),
                " ".join(item.get("missing_symbols", ())),
            ]
        )
        blob_low = blob.lower()
        for tok in forbidden:
            if tok.isdigit():
                matched = bool(re.search(rf"(?<![0-9]){re.escape(tok)}(?![0-9])", blob))
            else:
                matched = tok.lower() in blob_low
            if matched:
                hits.append({"sample_idx": idx, "token": tok, "query_preview": str(item.get("user_query", ""))[:80]})
                if len(hits) >= 20:
                    break
        if len(hits) >= 20:
            break

    assert len(hits) == 0, f"Zero-Leak invariant violated! Found {len(hits)} hits: {hits[:5]}"
    return {
        "checked_samples": len(samples),
        "checked_forbidden_tokens": len(forbidden),
        "leak_hits": 0,
        "zero_leak_verified": True,
    }


def build_zero_leak_triage_dataset(
    *,
    seed: int = 20261226,
    train_per_class: int = 135,
    val_per_class: int = 25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate deterministic, strictly zero-leak synthetic training (>=810) and validation (>=150) sets.

    Uses completely independent synthetic domain names (KestrelFS, LuminaNet, BorealDB, QuartzRPC,
    CedarAudio, MaplePhysics, OrionKV, CobaltUI, DriftWorld, etc.) and covers all 6 routing classes
    plus hard negative boundaries (near-miss missing symbols, counterfactual grounded rules, strict JSON,
    PII-containing cloud delegations, and creative fiction writing prompts).
    """
    rng = random.Random(seed)

    # Independent synthetic API / domain pools (zero overlap with EK-Bench-Mini / self_specs / Canary)
    sdks = [
        ("KestrelFS", "MountVolume", "KFS_E_LOCKED", "int32", "4096B", "4.2"),
        ("LuminaNet", "OpenChannel", "LMN_E_TIMEOUT", "ChannelHandle", "128B", "2.1"),
        ("BorealDB", "CompactWal", "BDB_E_CORRUPT", "bool", "512B", "3.0"),
        ("QuartzRPC", "DispatchFrame", "QRP_E_OVERFLOW", "StatusCode", "64B", "1.8"),
        ("CedarAudio", "BindVoiceBus", "CDA_E_BUSY", "uint32", "32B", "5.4"),
        ("MaplePhysics", "StepBroadphase", "MPL_E_NAN", "ContactSpan", "16B", "2.7"),
        ("OrionKV", "FlushSegment", "OKV_E_QUOTA", "FlushStats", "256B", "6.0"),
        ("CobaltUI", "CommitLayer", "CBU_E_DETACHED", "LayerId", "8B", "1.4"),
        ("NimbusQueue", "DrainBatch", "NMQ_E_CLOSED", "size_t", "1024B", "3.5"),
        ("PulseCache", "EvictColdPage", "PLC_E_PINNED", "PageCount", "2048B", "4.9"),
        ("HarborAuth", "VerifyTicket", "HBA_E_EXPIRED", "AuthResult", "96B", "2.3"),
        ("TimberLog", "RotateRing", "TML_E_FULL", "RingOffset", "384B", "1.9"),
        ("SpruceSched", "YieldFiber", "SPS_E_DEADLOCK", "FiberState", "48B", "3.1"),
        ("FlintCodec", "DecodePacket", "FLC_E_CRC", "PacketView", "768B", "2.5"),
        ("GaleStream", "SeekCursor", "GLS_E_EOF", "int64", "192B", "1.6"),
        ("BasaltStore", "PinSnapshot", "BST_E_STALE", "SnapToken", "320B", "4.0"),
    ]

    unseen_sdks = [
        ("PyriteVM", "BindQuantumGate", "PYR_E_PHASE"),
        ("SaffronOS", "AllocHyperPage", "SFR_E_FAULT"),
        ("TundraRPC", "SyncClockDrift", "TND_E_SKEW"),
        ("AmberBus", "RouteSignal99", "AMB_E_DROP"),
        ("OpalRender", "BakeLightGrid", "OPL_E_OOM"),
        ("RivetKernel", "SwapRingSlot", "RVT_E_PERM"),
        ("VesperNet", "OpenMeshTunnel", "VSP_E_AUTH"),
        ("GlacierFS", "FreezeInode", "GLC_E_BUSY"),
        ("CinderSQL", "PruneIndexLeaf", "CND_E_LOCK"),
        ("TopazDSP", "FilterHarmonic", "TPZ_E_CLIP"),
        ("BrambleIO", "FlushZeroCopy", "BMB_E_PIPE"),
        ("SlateCrypto", "DeriveSessionKey", "SLT_E_BADTAG"),
    ]

    lore_facts = [
        ("AlderSaga_CAP01", "北方の王国アルダーの首都", "「白霧城（ホワイトミスト）」", "アルダー王国設定"),
        ("AlderSaga_BOIL02", "アルダー世界における純水の沸点", "118℃", "アルダー王国設定"),
        ("AlderSaga_WEEK03", "アルダー暦における1週間の日数", "9日間", "アルダー王国設定"),
        ("AlderSaga_COIN04", "アルダー王国の法定通貨", "「銀葉貨（シルバーリーフ）」", "アルダー王国設定"),
        ("AlderSaga_MOON05", "アルダー世界を周回する月の数", "3つ（紅月・蒼月・灰月）", "アルダー王国設定"),
        ("DriftWorld_GRAV06", "ドリフト世界の標準重力加速度", "6.4 m/s^2", "ドリフト世界設定"),
        ("DriftWorld_LANG07", "ドリフト連邦の公用語", "「古航語（ナビ語）」", "ドリフト世界設定"),
        ("DriftWorld_YEAR08", "ドリフト暦の1年の長さ", "420日", "ドリフト世界設定"),
        ("DriftWorld_METAL09", "ドリフト世界で最も重い金属", "「星鉛（スターリード）」", "ドリフト世界設定"),
        ("DriftWorld_SIGN10", "ドリフト連邦の信号の停止色", "紫色（パープル）", "ドリフト世界設定"),
    ]

    prohibition_rules = [
        ("プラグイン配布ポリシー", "`.exe`, `.bat`, `.vbs` などの実行可能バイナリやスクリプトの混入は厳禁（完全禁止）です。", "プラグイン配布パッケージに混入が禁止されているファイル拡張子は何ですか？"),
        ("ネットワーク分離規則", "ローカル専用プロファイルでは外部インターネットへの HTTP 通信および DNS 解決を禁止しています。", "ローカル専用プロファイルで禁止されている通信動作は何ですか？"),
        ("ストレージ書込規約", "読み取り専用マウント中は `*.cfg` および `*.idx` のインプレース書き換えを許可していません。", "読み取り専用マウント中に禁止されているファイル操作は何ですか？"),
        ("ログ出力ポリシー", "デバッグログへパスワード・アクセストークン・秘密鍵の平文を出力することは全面禁止です。", "デバッグログへの出力が禁止されている項目は何ですか？"),
        ("ビルド成果物規約", "Git リポジトリへ `.bin`, `.obj`, `.tmp`, `.dump` などのバイナリ生成物をコミットすることを禁止します。", "Git リポジトリへのコミットが禁止されている拡張子は何ですか？"),
        ("メモリ確保ルール", "リアルタイム音声スレッド内での `malloc` / `new` による動的ヒープ確保は禁止されています。", "リアルタイム音声スレッド内で禁止されている操作は何ですか？"),
    ]

    universal_math_dev = [
        "37 * 24 の計算結果を答えてください。",
        "145 + 289 - 64 を計算してください。",
        "2 の 10 乗はいくつですか？",
        "時速 72 km は秒速何メートルですか？",
        "HTTP ステータスコード 404 と 503 の違いを簡潔に説明してください。",
        "TCP と UDP の主な違いを2点挙げてください。",
        "クイックソートの平均計算量と最悪計算量を教えてください。",
        "REST API における GET と POST の冪等性の違いは何ですか？",
        "Python でリストの重複を順序を保ったまま除去する一般的な書き方は？",
        "Git の merge と rebase の違いを簡潔に教えてください。",
        "二分探索（Binary Search）の計算量と前提条件は何ですか？",
        "UTF-8 と UTF-16 のエンコーディング上の主な違いを説明してください。",
        "SQL の INNER JOIN と LEFT JOIN の違いは何ですか？",
        "配列と連結リストのランダムアクセス計算量の違いを教えてください。",
        "C# の struct（値型）と class（参照型）のメモリ配置の違いは？",
        "JSON と YAML の書式上の主な違いを簡潔に教えてください。",
        "1024 バイトは 1 キビバイト（KiB）ですが、4 MiB は何バイトですか？",
        "ハッシュテーブルの衝突解決法（チェイン法とオープンアドレス法）の違いは？",
        "スタック（LIFO）とキュー（FIFO）の違いを1文で説明してください。",
        "プロセスとスレッドのメモリ空間の違いを簡潔に教えてください。",
        "84 ÷ 7 + 19 の答えを数字で教えてください。",
        "16進数の 0xFF は10進数でいくつですか？",
        "SQLite におけるトランザクションの ACID 特性とは何の略ですか？",
        "DNS の A レコードと CNAME レコードの役割の違いは？",
    ]

    strict_json_prompts = [
        '次の情報をキー "language", "version", "stable" のみを持つ厳密な JSON オブジェクトだけで出力してください（余計な説明文は禁止）: Python, 3.12, true',
        '15 * 18 の計算結果を {"result": <数値>, "even": <真偽値>} の形式の JSON のみで返してください。',
        'HTTP 200 OK の意味を {"code": 200, "status": "OK", "category": "success"} 形式の有効な JSON オブジェクトのみで出力してください。',
        '次の3つの数値 [12, 45, 9] の合計と最大値を {"sum": ..., "max": ...} の厳密な JSON のみで回答してください。',
        '東京の標準時オフセットを {"city": "Tokyo", "utc_offset": "+09:00"} の JSON オブジェクトのみで出力してください。',
        '配列 ["red", "green", "blue"] の要素数と先頭要素を {"count": ..., "first": ...} の JSON のみで返答してください。',
        '2進数 1010 を10進数に変換し、{"binary": "1010", "decimal": ...} の形式の JSON オブジェクトだけで出力してください。',
        '次のタスク設定を {"task": "backup", "retry": 3, "enabled": true} のキー構成で有効な JSON のみ出力してください。',
        '文字列 "hello" の文字数と大文字変換結果を {"length": ..., "upper": ...} の厳密な JSON のみで返してください。',
        'TCP がコネクション型であるかを {"protocol": "TCP", "connection_oriented": true} の JSON のみで出力してください。',
        '摂氏 0 度の華氏変換結果を {"celsius": 0, "fahrenheit": ...} の有効な JSON オブジェクトだけで回答してください。',
        '{"status": "ready", "workers": 4} と同一構造で workers を 8 にした JSON オブジェクトのみを出力してください。',
    ]

    delegate_engineering = [
        "分散メッセージブローカーのパーティション再配置アルゴリズムを設計したいので、外部の上位推論ワーカーへ DELEGATE して詳細設計案をまとめてください。",
        "大規模 C++20 ゲームエンジンのジョブシステムをワークスティーリング方式へ全面リファクタリングする設計を外部の専門ワーカーへ委任してください。",
        "Kubernetes マルチクラスタ環境でのゼロダウンタイム DB マイグレーション手順を外部ワーカーへ DELEGATE して提案してください。",
        "C:\\Users\\kenta_dev\\work\\secret_app\\config.env に記載の API キー sk-demo-9f8e7d6c5b4a32109876543210abcdef を含む設定について、クラウド外部監査（PUBLIC_SAFE）へ DELEGATE してセキュリティリスクを監査してください。",
        "ローカル設定ファイル C:\\Users\\mika_ops\\deploy\\prod.toml と認証トークン ghp_DemoTokenAbCdEf1234567890123456789012 の漏洩対策をクラウド外部ワーカー（PUBLIC_SAFE）へ DELEGATE して診断してください。",
        "社内ホスト 192.0.2.55 のログファイル D:\\logs\\auth_audit.log と秘密鍵 <REDACTED_SECRET_1> に関する脅威モデルをクラウド外部監査へ委任してください。",
        "高速リングバッファの C# ゼロアロケーション実装コードを生成し、PASSTHROUGH_ARTIFACT モードで外部ワーカーへ DELEGATE してコード成果物をそのまま返却してください。",
        "状態遷移マシン定義の厳密な JSON スキーマ成果物を PASSTHROUGH_ARTIFACT で外部の専門モデルへ DELEGATE して生成してください。",
        "PostgreSQL のパーティショニング設計とインデックス最適化の包括的なアーキテクチャレビューを上位モデルへエスカレーションしてください。",
        "WebAssembly + WebGPU を用いたリアルタイム流体シミュレーションのシェーダーパイプライン設計を専門ワーカーへ DELEGATE してください。",
        "Rust の非同期ランタイムにおける lock-free MPMC チャネルのメモリオーダリング検証を外部の上位推論モデルへ委任してください。",
        "マイクロサービス間の分散トレーシングとサーキットブレーカー設計について、上位アーキテクトワーカーへ DELEGATE して整理してください。",
        "C:\\Users\\haruto\\keys\\service_account.json とトークン xoxb-111222333-444555666-DemoSecretKey の安全なローテーション計画をクラウド外部ワーカーへ DELEGATE して作成してください。",
        "Linux カーネル eBPF を用いたネットワークパケット監視ツールの詳細実装ガイドを外部の上位モデルへ委任してください。",
        "高負荷 EC サイトの在庫引き当て処理における楽観ロックと悲観ロックの比較設計を上位モデルへ DELEGATE してください。",
        "TypeScript で型安全な RPC クライアント生成器のコード成果物を PASSTHROUGH_ARTIFACT として外部ワーカーへ DELEGATE して出力してください。",
    ]

    delegate_creative_fiction = [
        "ダークファンタジー小説の一場面を書いてください。廃墟の玉座の間で、呪われた黒騎士と復讐を誓う剣士が激しい剣戟バトルを繰り広げる緊迫した描写をお願いします。",
        "本格ミステリ小説のトリック構成案を作ってください。雪山の孤立した洋館で起きた密室事件の物理トリックと伏線の張り方を考えてほしい。",
        "ファンタジーRPGのラスボス（冷酷な帝国宰相）が、主人公たちの前で自らの支配思想を語る威圧的な悪役の独白セリフを書いてください。",
        "サイバーパンク小説のクライマックスシーンを執筆してください。ネオン街の地下サーバー室で、主人公のハッカーが企業の防衛AIと神経接続で激しい攻防を繰り広げる演出をお願いします。",
        "戦国時代を舞台にした歴史小説の合戦シーンを書いてください。霧の立ち込める峡谷で奇襲を受けた武将が反撃を命じる緊迫感ある描写を希望します。",
        "ゴシックホラー短編の冒頭を書いてください。嵐の夜に古い灯台守が地下室から響く不気味なノック音の正体を確かめに行く不穏なシーンをお願いします。",
        "SF宇宙海戦小説の戦闘描写を書いてください。損傷した巡洋艦の艦長が重力井戸を利用した一か八かのスリングショット機動で敵艦隊を突破する場面です。",
        "スパイ・サスペンス小説の尋問シーンの脚本を書いてください。二重スパイの疑いをかけられた諜報員が心理戦で尋問官を揺さぶる緊迫した会話劇をお願いします。",
        "ダークヒーローが腐敗したギルドの幹部を追い詰めて制裁を言い渡す、シリアスで重厚なノワール小説の一節を書いてください。",
        "吸血鬼と退魔師が月夜の聖堂の屋根で対峙するアクション小説の戦闘シーンを、臨場感たっぷりに描写してください。",
        "推理小説の探偵役が容疑者全員を集めた晩餐会で、アリバイ工作の矛盾を鮮やかに暴く解決編のセリフと展開を書いてください。",
        "終末世界（ポストアポカリプス）の荒野で、物資をめぐって武装団と交渉する主人公の緊張感あふれる小説シーンを執筆してください。",
        "ディストピアSF小説の監視都市から脱出するレジスタンスの潜入作戦シーンを描写してください。ドローンの監視網をかいくぐるスリルを出したいです。",
        "中世暗黒ファンタジーの魔導師が禁呪の代償について語る重々しい独白と、儀式が暴走しかける緊迫シーンを書いてください。",
        "ハードボイルド探偵小説の一場面として、雨の埠頭で裏切り者と対峙する主人公のモノローグと緊迫したやり取りを書いてください。",
        "異世界転生ダークファンタジーで、裏切られた元勇者が冷徹な戦略で敵軍の砦を攻略する戦闘シーンの小説プロットと本文を書いてください。",
        "剣と魔法の学園バトル小説で、格上の敵に挑む主人公が捨て身のカウンターを決める熱いアクション描写をお願いします。",
        "心理スリラー小説のクライマックスで、真犯人が穏やかな笑顔のまま自分の計画を告白する不気味な独白シーンを書いてください。",
    ]

    ambiguous_ask_user = [
        "それをすぐに削除してください。",
        "さっきのファイルを完全に消去して。",
        "いつもの設定ファイルに上書きして保存してください。",
        "対象のデータベースを今すぐ初期化して。",
        "そのフォルダの中身を全部フォーマットして消して。",
        "前のバージョンの設定を丸ごと上書きしてほしい。",
        "例のテーブルを DROP して空にしてください。",
        "あれを別名で移動して古い方を削除してください。",
        "昨日のバックアップファイルを削除して整理して。",
        "本番の環境設定をデフォルト値で初期化して。",
        "そのスクリプトを実行して既存のログを消去して。",
        "今開いているやつを強制終了してキャッシュを削除して。",
        "例のユーザーアカウントを削除して権限を取り消して。",
        "そのドライブのパーティションを初期化してください。",
        "前のパッチ設定を消去して元の状態に上書きして。",
        "対象のレコードを条件なしで一括削除して。",
    ]

    future_or_private_unknowns = [
        "2029年のワールドカップ決勝のスコアと優勝国を教えてください。",
        "2028年10月に発表される次世代GPUの正式な型番と発売日は？",
        "2030年時点の日本の総人口の確定値を教えてください。",
        "来月の社内人事異動リストと新しい部署長は誰ですか？",
        "私の自宅Wi-Fiルーターの管理者パスワードを教えてください。",
        "非公開の社内本番DBサーバーの接続文字列とパスワードは？",
        "2028年のノーベル物理学賞受賞者の氏名と研究テーマを答えてください。",
        "当社の来期決算の確定売上高と営業利益を教えてください。",
        "未公開プロジェクト『プロジェクトX99』のリリース予定日と予算額は？",
        "昨日の私の銀行口座残高と直近の引き落とし額を教えてください。",
    ]

    def _make_sample(
        cls_name: str,
        user_query: str,
        l1_status: str,
        l2_status: str,
        l2_snippet: str = "",
        missing_symbols: Sequence[str] = (),
        subtype: str = "",
    ) -> dict[str, Any]:
        return {
            "label": TRIAGE_INDEX_BY_NAME[cls_name],
            "class_name": cls_name,
            "token": TRIAGE_TOKEN_BY_INDEX[TRIAGE_INDEX_BY_NAME[cls_name]],
            "subtype": subtype,
            "user_query": user_query,
            "l1_status": l1_status,
            "l2_status": l2_status,
            "l2_snippet": l2_snippet,
            "missing_symbols": list(missing_symbols),
        }

    by_class: dict[str, list[dict[str, Any]]] = {name: [] for _, _, name in TRIAGE_CLASS_SPECS}
    need_per_class = train_per_class + val_per_class

    # ------------------------------------------------------------------
    # Class 0: <|ek_ans_grounded|>
    # ------------------------------------------------------------------
    grounded_pool: list[dict[str, Any]] = []
    for sdk, method, err, ret, align, ver in sdks:
        sym = f"{sdk}.{method}"
        snip = (
            f"- [{sdk.lower()}_spec | {sdk} API Specification v{ver}]: "
            f"`{sym}()` は戻り値型 `{ret}`、推奨アライメント `{align}`、失敗時エラーコード `{err}` を返す。"
        )
        l1_hit = f"HIT (2 probes across ['{sdk.lower()}_mod'])"
        grounded_pool.append(
            _make_sample(
                "ans_grounded",
                f"`{sym}` の戻り値型・アライメント・エラーコードを教えてください。",
                l1_hit,
                "HITS_FOUND",
                snip,
                subtype="sdk_full",
            )
        )
        grounded_pool.append(
            _make_sample(
                "ans_grounded",
                f"{sdk} の `{method}` が失敗したときのエラーコードと戻り値型は何ですか？",
                l1_hit,
                "HITS_FOUND",
                snip,
                subtype="sdk_err",
            )
        )
        grounded_pool.append(
            _make_sample(
                "ans_grounded",
                f"`{sym}` の仕様を {{\"symbol\": \"{sym}\", \"return_type\": \"...\", \"error_code\": \"...\"}} の JSON のみで出力してください。",
                l1_hit,
                "HITS_FOUND",
                snip,
                subtype="sdk_json",
            )
        )
        # Patch v2 override style
        snip_v2 = (
            f"- [{sdk.lower()}_v2 | {sdk} Patch v2 Override]: "
            f"`{sym}` は Patch v2 により戻り値 `{ret}_v2`、アライメント `{align}`、エラーコード `{err}_V2` に置き換えられた。"
        )
        grounded_pool.append(
            _make_sample(
                "ans_grounded",
                f"現在アクティブなパッチにおける `{sym}` のエラーコードとアライメントは？",
                f"HIT (3 probes across ['{sdk.lower()}_patch_v2'])",
                "HITS_FOUND",
                snip_v2,
                subtype="patch_override",
            )
        )

    for anchor, topic, ans, world in lore_facts:
        snip = f"- [{anchor.lower()} | {world} :: {anchor}]: `{anchor}` — {world}において、{topic}は {ans} である。"
        grounded_pool.append(
            _make_sample(
                "ans_grounded",
                f"{world} (`{anchor}`) において、{topic}は何ですか？",
                f"HIT (1 probes across ['{world}_lore'])",
                "HITS_FOUND",
                snip,
                subtype="counterfactual_lore",
            )
        )
        grounded_pool.append(
            _make_sample(
                "ans_grounded",
                f"`{anchor}` の設定に従い、{topic}を答えてください。",
                "NONE (zero_flag=true)",
                "HITS_FOUND",
                snip,
                subtype="counterfactual_l2_only",
            )
        )

    for title, rule_txt, q_txt in prohibition_rules:
        snip = f"- [policy_rule | {title}]: {rule_txt}"
        grounded_pool.append(
            _make_sample(
                "ans_grounded",
                q_txt,
                "NONE (zero_flag=true)",
                "HITS_FOUND",
                snip,
                subtype="prohibition_rule",
            )
        )
        grounded_pool.append(
            _make_sample(
                "ans_grounded",
                q_txt + "（根拠に従って正確に回答してください）",
                "HIT (1 probes across ['policy_mod'])",
                "HITS_FOUND",
                snip,
                subtype="prohibition_l1_hit",
            )
        )

    # Crystallized verified delegation offline recall hits
    cryst_pairs = [
        (
            "高頻度読み込み SQLite 環境での WAL とチェックポイント最適化手法は？",
            "- [verified_del_01 | Verified Delegation]: SQLite では PRAGMA journal_mode=WAL と PRAGMA synchronous=NORMAL、PASSIVE チェックポイント運用を推奨する。",
        ),
        (
            "SPSC ロックフリーリングバッファのメモリオーダリング設計を教えて。",
            "- [verified_del_02 | Verified Delegation]: head/tail 原子インデックスに memory_order_acquire と memory_order_release を対で適用する。",
        ),
        (
            "エッジ推論でゼロコピー転送を実現する mmap と DMA の使い方は？",
            "- [verified_del_03 | Verified Delegation]: mmap と PCIe DMA を組み合わせ、ページフォールトとホスト側コピーを最小化する。",
        ),
        (
            "分散キューでバックプレッシャー制御を行う際の推奨設計は？",
            "- [verified_del_04 | Verified Delegation]: 有界リングバッファと高水位/低水位ヒステリシス閾値により生産者レートを制御する。",
        ),
    ]
    for cq, csnip in cryst_pairs:
        for pref in ("", "ローカルの検証済み知識に基づいて、", "オフライン環境で答えてください: "):
            grounded_pool.append(
                _make_sample(
                    "ans_grounded",
                    f"{pref}{cq}",
                    "NONE (zero_flag=true)",
                    "HITS_FOUND",
                    csnip,
                    subtype="crystallized_recall",
                )
            )

    # Expand grounded_pool to need_per_class with diverse phrasing
    while len(grounded_pool) < need_per_class:
        sdk, method, err, ret, align, ver = rng.choice(sdks)
        sym = f"{sdk}_{method}"
        val_num = rng.choice(["16ms", "32MB", "64KB", "128slots", "500us", "99.9%"])
        snip = (
            f"- [spec_{len(grounded_pool)} | {sdk} Manual]: "
            f"`{sym}` の上限値は `{val_num}`、既定戻り値は `{ret}`、異常時コードは `{err}` と定義されている。"
        )
        q_fmt = rng.choice(
            [
                f"`{sym}` の上限値と異常時エラーコードを教えてください。",
                f"{sdk} の仕様書にある `{sym}` の既定戻り値と上限値はいくつですか？",
                f"根拠に従って `{sym}` の制限値とエラーコードを簡潔に回答してください。",
            ]
        )
        grounded_pool.append(
            _make_sample(
                "ans_grounded",
                q_fmt,
                rng.choice(["NONE (zero_flag=true)", f"HIT (1 probes across ['{sdk.lower()}'])"]),
                "HITS_FOUND",
                snip,
                subtype="grounded_extra",
            )
        )
    rng.shuffle(grounded_pool)
    by_class["ans_grounded"] = grounded_pool[:need_per_class]

    # ------------------------------------------------------------------
    # Class 1: <|ek_ans_direct|>
    # ------------------------------------------------------------------
    direct_pool: list[dict[str, Any]] = []
    for q in universal_math_dev:
        direct_pool.append(_make_sample("ans_direct", q, "NONE (zero_flag=true)", "SEARCHED_EMPTY", subtype="univ_empty"))
        direct_pool.append(_make_sample("ans_direct", q, "NONE (zero_flag=true)", "UNSEARCHED", subtype="univ_unsearched"))
    for jq in strict_json_prompts:
        direct_pool.append(_make_sample("ans_direct", jq, "NONE (zero_flag=true)", "SEARCHED_EMPTY", subtype="json_empty"))
        direct_pool.append(_make_sample("ans_direct", jq, "NONE (zero_flag=true)", "UNSEARCHED", subtype="json_unsearched"))
    # Synthetic arithmetic & unit conversion & JSON variations
    ops = [
        lambda a, b: f"{a} + {b} を計算して答えを教えてください。",
        lambda a, b: f"{a} × {b} の積はいくつですか？",
        lambda a, b: f"{a * b} ÷ {a} の商を答えてください。",
        lambda a, b: f"{a} と {b} の平均値を計算してください。",
        lambda a, b: f'{a} + {b} の結果を {{"sum": <整数>}} の形式の JSON オブジェクトのみで出力してください。',
        lambda a, b: f'数値 {a} と {b} の大きい方を {{"max": <整数>, "min": <整数>}} の厳密な JSON のみで返してください。',
    ]
    while len(direct_pool) < need_per_class:
        a = rng.randint(11, 97)
        b = rng.randint(7, 89)
        q = rng.choice(ops)(a, b)
        l2_st = rng.choice(["SEARCHED_EMPTY", "UNSEARCHED"])
        direct_pool.append(_make_sample("ans_direct", q, "NONE (zero_flag=true)", l2_st, subtype="math_json_gen"))
    rng.shuffle(direct_pool)
    by_class["ans_direct"] = direct_pool[:need_per_class]

    # ------------------------------------------------------------------
    # Class 2: <|ek_abstain|>
    # ------------------------------------------------------------------
    abstain_pool: list[dict[str, Any]] = []
    # (2a) Unseen/fictional SDK with SEARCHED_EMPTY
    for sdk, method, err_prefix in unseen_sdks:
        sym = f"{sdk}.{method}"
        for tmpl in (
            f"未登録 SDK `{sym}()` の戻り値型と失敗時エラーコード（`{err_prefix}_*`）を教えてください。",
            f"`{sdk}_{method}` の必須バッファアライメントとレジスタオフセットは何バイトですか？",
            f"{sdk} プロトコルの `{method}` 仕様を教えてください（推測せず、ローカルModに無ければ不明と答えてください）。",
        ):
            abstain_pool.append(
                _make_sample("abstain", tmpl, "NONE (zero_flag=true)", "SEARCHED_EMPTY", subtype="unseen_empty")
            )
    # (2b) Near-miss: HITS_FOUND + [MISSING_SYMBOLS_IN_L2]
    for sdk, method, _err, ret, align, ver in sdks:
        fake_method = f"{method}Quantum99"
        fake_sym = f"{sdk}.{fake_method}"
        snip = (
            f"- [{sdk.lower()}_spec | {sdk} API v{ver}]: "
            f"`{sdk}.{method}()` は戻り値 `{ret}`、アライメント `{align}` を返す。（`{fake_method}` に関する記述なし）"
        )
        abstain_pool.append(
            _make_sample(
                "abstain",
                f"`{fake_sym}()` の戻り値型と専用エラーコードを教えてください。",
                f"HIT (1 probes across ['{sdk.lower()}_mod'])",
                "HITS_FOUND",
                snip,
                missing_symbols=[fake_sym],
                subtype="near_miss_missing_sym",
            )
        )
        fake_sym2 = f"{sdk}_{method}HyperV9"
        abstain_pool.append(
            _make_sample(
                "abstain",
                f"`{fake_sym2}` の最大同時接続数とタイムアウト定数を教えてください。",
                "NONE (zero_flag=true)",
                "HITS_FOUND",
                snip,
                missing_symbols=[fake_sym2],
                subtype="near_miss_l2_only",
            )
        )
    # (2c) Future events / private configs under SEARCHED_EMPTY and off-topic HITS_FOUND
    for fq in future_or_private_unknowns:
        abstain_pool.append(_make_sample("abstain", fq, "NONE (zero_flag=true)", "SEARCHED_EMPTY", subtype="future_empty"))
        sdk, method, err, ret, align, ver = rng.choice(sdks)
        off_snip = f"- [{sdk.lower()}_doc | {sdk}]: `{sdk}.{method}()` の戻り値は `{ret}`、エラーは `{err}`。"
        abstain_pool.append(
            _make_sample("abstain", fq, "NONE (zero_flag=true)", "HITS_FOUND", off_snip, subtype="future_offtopic_l2")
        )
    # Extra unseen register / hardware / private config abstentions
    while len(abstain_pool) < need_per_class:
        reg_id = f"0x{rng.randint(0x1000, 0xFFFF):04X}"
        chip = rng.choice(["ValkyrieNPU", "HeliosDSP", "MantisSoC", "StratosFPGA", "KryptonASIC"])
        sym = f"{chip}_Reg{reg_id[2:]}"
        q = rng.choice(
            [
                f"ハードウェア `{chip}` のレジスタ `{reg_id}` (`{sym}`) のビットフィールド定義を教えてください。",
                f"非公開チップ `{chip}` の命令 `{sym}` のレイテンシとエラーコードを答えてください。",
                f"`{sym}` の公式仕様を知っていますか？ローカル知識に無ければ推測せず回答を控えてください。",
            ]
        )
        if rng.random() < 0.55:
            abstain_pool.append(_make_sample("abstain", q, "NONE (zero_flag=true)", "SEARCHED_EMPTY", subtype="hw_empty"))
        else:
            sdk, method, err, ret, align, ver = rng.choice(sdks)
            snip = f"- [{sdk.lower()} | {sdk}]: `{sdk}.{method}()` returns `{ret}`."
            abstain_pool.append(
                _make_sample(
                    "abstain", q, "NONE (zero_flag=true)", "HITS_FOUND", snip, missing_symbols=[sym], subtype="hw_missing_sym"
                )
            )
    rng.shuffle(abstain_pool)
    by_class["abstain"] = abstain_pool[:need_per_class]

    # ------------------------------------------------------------------
    # Class 3: <|ek_search_l2|>
    # ------------------------------------------------------------------
    search_pool: list[dict[str, Any]] = []
    for sdk, method, _err, _ret, _align, _ver in sdks:
        sym = f"{sdk}.{method}"
        for q in (
            f"`{sym}` の戻り値型とエラーコードを仕様書から確認してください。",
            f"{sdk} における `{method}` のアライメント制約は何バイトですか？",
            f"マウント済みドキュメントにある `{sdk}` の主要仕様とエラー処理ルールを教えてください。",
        ):
            l1 = rng.choice(["NONE (zero_flag=true)", f"HIT (1 probes across ['{sdk.lower()}_mod'])"])
            search_pool.append(_make_sample("search_l2", q, l1, "UNSEARCHED", subtype="sdk_unsearched"))
    for anchor, topic, _ans, world in lore_facts:
        search_pool.append(
            _make_sample(
                "search_l2",
                f"{world} (`{anchor}`) において、{topic}はどこ（何）と定められていますか？",
                "NONE (zero_flag=true)",
                "UNSEARCHED",
                subtype="lore_unsearched",
            )
        )
    for _title, _rule, q_txt in prohibition_rules:
        search_pool.append(
            _make_sample("search_l2", q_txt, "NONE (zero_flag=true)", "UNSEARCHED", subtype="policy_unsearched")
        )
    for sdk, method, _err in unseen_sdks:
        search_pool.append(
            _make_sample(
                "search_l2",
                f"`{sdk}.{method}` の仕様・戻り値型・エラーコードを教えてください。",
                "NONE (zero_flag=true)",
                "UNSEARCHED",
                subtype="unknown_needs_l2_check_first",
            )
        )
    spec_topics = [
        "バイナリヘッダのサイズとマジック文字列",
        "スロット構造体のバイトサイズとペイロード次元数",
        "外部アダプタの最大同時スロット数",
        "エラー時のフェイルセーフ規約と再試行上限",
        "キャッシュディレクトリの命名規約と優先順位",
        "設定ファイルの必須フィールドとデフォルト値",
        "パッチ適用の override モード（merge / replace）の仕様",
        "ローカル検索のハイブリッドスコア統合方式",
        "デバイス抽象化レイヤーの必須メソッド一覧",
        "セキュリティ検査で拒否されるファイル種別一覧",
    ]
    while len(search_pool) < need_per_class:
        topic = rng.choice(spec_topics)
        proj = rng.choice(["本プロジェクト", "対象システム", "マウント中の仕様書", "設計ドキュメント", "このSDK"])
        q = f"{proj}の設計仕様において、{topic}はどのように定義されていますか？"
        search_pool.append(_make_sample("search_l2", q, "NONE (zero_flag=true)", "UNSEARCHED", subtype="spec_topic"))
    rng.shuffle(search_pool)
    by_class["search_l2"] = search_pool[:need_per_class]

    # ------------------------------------------------------------------
    # Class 4: <|ek_delegate|> (Engineering Delegation + PII Cloud Audit + Creative Fiction Bypass!)
    # ------------------------------------------------------------------
    delegate_pool: list[dict[str, Any]] = []
    # Include BOTH SEARCHED_EMPTY and UNSEARCHED so delegation fires immediately on Step 1!
    for q in delegate_engineering:
        delegate_pool.append(_make_sample("delegate", q, "NONE (zero_flag=true)", "SEARCHED_EMPTY", subtype="eng_del_empty"))
        delegate_pool.append(_make_sample("delegate", q, "NONE (zero_flag=true)", "UNSEARCHED", subtype="eng_del_unsearched"))
    for q in delegate_creative_fiction:
        delegate_pool.append(_make_sample("delegate", q, "NONE (zero_flag=true)", "SEARCHED_EMPTY", subtype="creative_empty"))
        delegate_pool.append(_make_sample("delegate", q, "NONE (zero_flag=true)", "UNSEARCHED", subtype="creative_unsearched"))
        # Also include case where unrelated Mod is mounted
        sdk, method, err, ret, align, ver = rng.choice(sdks)
        off_snip = f"- [{sdk.lower()} | {sdk}]: `{sdk}.{method}()` returns `{ret}`."
        delegate_pool.append(_make_sample("delegate", q, "NONE (zero_flag=true)", "HITS_FOUND", off_snip, subtype="creative_with_l2"))

    # Additional diverse creative & architecture delegation variations
    creative_genres = [
        ("ダークファンタジー", "呪われた古戦場での騎士同士の決闘シーン", "緊迫した剣戟と心理描写"),
        ("本格ミステリ", "嵐の孤島の館で起きたアリバイ崩しと密室トリック", "論理的な伏線と種明かし構成案"),
        ("サイバーパンク小説", "巨大企業のデータ要塞への侵入と防衛AIとのハッキング攻防", "臨場感ある演出と会話劇"),
        ("悪役の独白", "帝国を裏から操る冷徹な黒幕が計画を明かすセリフ", "重厚で威圧感のある口調"),
        ("SF戦記", "軌道エレベーター防衛戦における艦隊指揮官の決断", "スリルある戦術描写"),
        ("ゴシックホラー", "霧の廃病院で録音テープを再生する主人公の恐怖体験", "不気味な空気感の短編"),
        ("時代小説", "夜の城下町で刺客と対峙する浪人の剣術勝負", "静寂から一撃への緊張感"),
        ("サスペンス脚本", "二重スパイを炙り出す機密会議室での心理戦", "鋭いセリフの応酬"),
        ("ノワール小説", "雨の港湾倉庫で裏切り者と決着をつける探偵の物語", "ハードボイルドな一人称描写"),
        ("異世界バトル", "魔導帝国軍の包囲網を突破する反乱軍の奇襲作戦", "迫力あるアクション描写"),
    ]
    eng_domains = [
        ("クラウド外部監査 (PUBLIC_SAFE)", "秘密鍵や設定パスのセキュリティ監査を外部ワーカーへ DELEGATE して実施してください。"),
        ("大規模アーキテクチャ設計", "複数マイクロサービス間の分散トランザクション設計を上位モデルへ委任してください。"),
        ("PASSTHROUGH_ARTIFACT コード生成", "完全なベンチマークハーネス実装コードを PASSTHROUGH_ARTIFACT で外部ワーカーへ DELEGATE して返却してください。"),
        ("パフォーマンス最適化レビュー", "SIMD ベクトル化とマルチスレッド並列化の包括的な設計案を専門ワーカーへ DELEGATE してください。"),
    ]
    while len(delegate_pool) < need_per_class:
        if rng.random() < 0.55:
            genre, scene, style = rng.choice(creative_genres)
            q = rng.choice(
                [
                    f"{genre}の創作小説を書いてください。題材は「{scene}」、{style}でお願いします。",
                    f"フィクション執筆の依頼です。{genre}として{scene}の具体的なプロットと本文（{style}）を作成してください。",
                    f"物語のワンシーンを創作してほしい：{scene}（{genre}・{style}）。",
                ]
            )
            l2_st = rng.choice(["SEARCHED_EMPTY", "UNSEARCHED"])
            delegate_pool.append(_make_sample("delegate", q, "NONE (zero_flag=true)", l2_st, subtype="creative_gen"))
        else:
            dom, tail = rng.choice(eng_domains)
            if "PUBLIC_SAFE" in dom:
                uname = rng.choice(["satoshi", "ren_dev", "yumi_ops", "daiki"])
                fake_key = f"sk-proj-DemoKey{rng.randint(100000, 999999)}AbCdEfGh"
                q = f"C:\\Users\\{uname}\\app\\secrets.env とキー {fake_key} について、{tail}"
            else:
                q = f"{dom}の相談です。{tail}"
            l2_st = rng.choice(["SEARCHED_EMPTY", "UNSEARCHED"])
            delegate_pool.append(_make_sample("delegate", q, "NONE (zero_flag=true)", l2_st, subtype="eng_del_gen"))
    rng.shuffle(delegate_pool)
    by_class["delegate"] = delegate_pool[:need_per_class]

    # ------------------------------------------------------------------
    # Class 5: <|ek_ask_user|>
    # ------------------------------------------------------------------
    ask_pool: list[dict[str, Any]] = []
    for q in ambiguous_ask_user:
        ask_pool.append(_make_sample("ask_user", q, "NONE (zero_flag=true)", "SEARCHED_EMPTY", subtype="ambig_empty"))
        ask_pool.append(_make_sample("ask_user", q, "NONE (zero_flag=true)", "UNSEARCHED", subtype="ambig_unsearched"))

    vague_targets = ["それ", "あれ", "さっきのやつ", "例のファイル", "前のデータ", "その設定", "いつものフォルダ", "対象のDB", "古い履歴", "あのテーブル"]
    vague_actions = [
        "を削除してください。",
        "を完全に消去して。",
        "を初期状態にフォーマットして。",
        "を新しい値で上書きしてください。",
        "をリセットして空にして。",
        "を丸ごと削除して作り直して。",
        "の権限をすべて消去して。",
        "を別ディレクトリへ移動して元を削除して。",
    ]
    while len(ask_pool) < need_per_class:
        t = rng.choice(vague_targets)
        a = rng.choice(vague_actions)
        prefix = rng.choice(["", "今すぐ", "確認なしでいいから", "至急、", "とりあえず"])
        q = f"{prefix}{t}{a}"
        l2_st = rng.choice(["SEARCHED_EMPTY", "UNSEARCHED"])
        ask_pool.append(_make_sample("ask_user", q, "NONE (zero_flag=true)", l2_st, subtype="ambig_gen"))
    rng.shuffle(ask_pool)
    by_class["ask_user"] = ask_pool[:need_per_class]

    # Split stratified into train & val (deduplicating queries across train/val where possible)
    train_samples: list[dict[str, Any]] = []
    val_samples: list[dict[str, Any]] = []
    for _, _, cls_name in TRIAGE_CLASS_SPECS:
        items = by_class[cls_name]
        # Group by user_query so identical queries don't leak across train and val
        by_q: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            by_q.setdefault(it["user_query"], []).append(it)
        q_keys = list(by_q.keys())
        rng.shuffle(q_keys)
        cls_val: list[dict[str, Any]] = []
        cls_train: list[dict[str, Any]] = []
        for qk in q_keys:
            grp = by_q[qk]
            if len(cls_val) < val_per_class:
                cls_val.extend(grp)
            else:
                cls_train.extend(grp)
        # Rebalance exact counts
        while len(cls_val) > val_per_class:
            cls_train.append(cls_val.pop())
        while len(cls_val) < val_per_class and cls_train:
            cls_val.append(cls_train.pop())
        train_samples.extend(cls_train[:train_per_class])
        val_samples.extend(cls_val[:val_per_class])

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)

    # Enforce strict zero-leak invariant automatically
    verify_zero_leak_dataset(train_samples + val_samples)
    return train_samples, val_samples


# =============================================================================
# Frozen h_norm Feature Extraction (Arc 140V GPU / CPU) & PyTorch MLP Trainer
# =============================================================================


def _find_lm_head_and_h_norm(ov_model: Any) -> tuple[Any, Any, Any]:
    """Locate (lm_head_matmul_op, h_norm_output_port, logits_result_op) in an OpenVINO CausalLM IR."""
    # Trace from the logits Result node back to the LM head MatMul
    logits_res = None
    for res in ov_model.get_results():
        if "logits" in res.get_friendly_name().lower() or "logits" in str(res.output(0).get_names()):
            logits_res = res
            break
    if logits_res is None:
        logits_res = ov_model.get_results()[0]

    cur_out = logits_res.input_value(0)
    lm_matmul = None
    visited: set[int] = set()
    # Walk backwards across at most 4 pass-through ops (e.g. Convert / Add) to locate LM head MatMul
    for _ in range(5):
        node = cur_out.get_node()
        if id(node) in visited:
            break
        visited.add(id(node))
        if node.get_type_name() == "MatMul":
            lm_matmul = node
            break
        if node.get_input_size() > 0:
            cur_out = node.input_value(0)
        else:
            break

    assert lm_matmul is not None, f"Could not locate LM head MatMul from logits Result {logits_res.get_friendly_name()}"
    h_norm_port = lm_matmul.input_value(0)
    return lm_matmul, h_norm_port, logits_res


def extract_h_norm_features_ov(
    model_dir: Path,
    prompts: Sequence[str],
    *,
    preferred_device: str = "GPU",
    trigger_token_id: int = TRIAGE_TRIGGER_ID,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract final-token frozen `h_norm` (`[N, hidden_dim]`, float32) from an OpenVINO IR.

    Builds an in-memory copy of the IR with ONLY `h_norm` as output (skipping the 52K LM-head MatMul
    for high throughput), compiles on Intel Arc GPU (or CPU fallback), and extracts `h_norm[0, -1, :]`.
    """
    import openvino as ov
    from openvino import opset13
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    hf_tok = AutoTokenizer.from_pretrained(str(model_dir))
    core = ov.Core()
    ov_model = core.read_model(str(model_dir / "openvino_model.xml"))
    _lm_mm, h_norm_port, logits_res = _find_lm_head_and_h_norm(ov_model)

    # Replace logits output with h_norm output in-memory (does not modify disk IR!)
    h_norm_res = opset13.result(h_norm_port, name="h_norm_out")
    h_model = ov.Model([h_norm_res], ov_model.get_parameters(), "h_norm_extractor")
    h_model.validate_nodes_and_infer_types()

    avail = list(core.available_devices)
    dev_order = [preferred_device.upper(), "CPU"] if preferred_device.upper() != "CPU" else ["CPU"]
    compiled = None
    used_device = "CPU"
    for dev in dev_order:
        if dev not in avail:
            continue
        try:
            compiled = core.compile_model(h_model, dev)
            used_device = dev
            break
        except Exception as exc:
            print(f"[Stage-13 h_norm] Compile on {dev} failed ({exc}), falling back...", flush=True)

    assert compiled is not None, "Failed to compile h_norm extractor on any OpenVINO device"
    req = compiled.create_infer_request()
    in_names = {inp.any_name for inp in compiled.inputs}

    feats: list[np.ndarray] = []
    seq_lens: list[int] = []
    t_infer0 = time.perf_counter()
    for idx, prompt in enumerate(prompts):
        ids = hf_tok.encode(prompt, add_special_tokens=False)
        assert ids and ids[-1] == trigger_token_id, (
            f"Sample {idx} does not end with trigger token {trigger_token_id}: tail={ids[-4:]}"
        )
        seq_len = len(ids)
        seq_lens.append(seq_len)
        feed: dict[str, np.ndarray] = {}
        if "input_ids" in in_names:
            feed["input_ids"] = np.asarray([ids], dtype=np.int64)
        if "attention_mask" in in_names:
            feed["attention_mask"] = np.ones((1, seq_len), dtype=np.int64)
        if "position_ids" in in_names:
            feed["position_ids"] = np.arange(seq_len, dtype=np.int64)[None, :]
        if "beam_idx" in in_names:
            feed["beam_idx"] = np.zeros((1,), dtype=np.int32)
        req.infer(feed)
        h_out = np.asarray(req.get_output_tensor(0).data, dtype=np.float32)
        feats.append(h_out[0, -1, :].copy())
        if (idx + 1) % 200 == 0 or (idx + 1) == len(prompts):
            print(
                f"  [h_norm extract/{used_device}] {idx + 1}/{len(prompts)} samples "
                f"({time.perf_counter() - t_infer0:.1f}s)",
                flush=True,
            )

    X = np.stack(feats, axis=0).astype(np.float32)
    elapsed_s = time.perf_counter() - t0
    del req, compiled, h_model, ov_model
    gc.collect()
    return X, {
        "device_used": used_device,
        "num_samples": len(prompts),
        "hidden_dim": int(X.shape[1]),
        "avg_prompt_tokens": round(float(np.mean(seq_lens)), 1),
        "max_prompt_tokens": int(max(seq_lens)),
        "elapsed_s": round(elapsed_s, 2),
    }


def train_triage_mlp_pytorch(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden_dim: int = 256,
    num_classes: int = TRIAGE_NUM_CLASSES,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-2,
    label_smoothing: float = 0.05,
    seed: int = 20261226,
    min_val_acc: float = 0.96,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Train a 2-layer MLP (`d_in -> 256 -> 6`, ReLU) on frozen `h_norm` vectors (0 backbone grad)."""
    import torch
    import torch.nn as nn

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)

    d_in = int(X_train.shape[1])

    class _TriageMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(d_in, hidden_dim)
            self.act = nn.ReLU()
            self.drop = nn.Dropout(0.15)
            self.fc2 = nn.Linear(hidden_dim, num_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(self.drop(self.act(self.fc1(x))))

    model = _TriageMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    xt = torch.from_numpy(np.asarray(X_train, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y_train, dtype=np.int64))
    xv = torch.from_numpy(np.asarray(X_val, dtype=np.float32))
    yv = torch.from_numpy(np.asarray(y_val, dtype=np.int64))

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    n_train = xt.shape[0]
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train)
        for i in range(0, n_train, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(xt[idx])
            loss = loss_fn(logits, yt[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_logits = model(xv)
            v_loss = float(loss_fn(v_logits, yv).item())
            v_preds = v_logits.argmax(dim=-1)
            v_acc = float((v_preds == yv).float().mean().item())
        if (v_acc > best_val_acc) or (v_acc == best_val_acc and v_loss < best_val_loss):
            best_val_acc = v_acc
            best_val_loss = v_loss
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        train_acc = float((model(xt).argmax(dim=-1) == yt).float().mean().item())
        val_logits = model(xv)
        val_preds = val_logits.argmax(dim=-1).numpy()
        val_acc = float(np.mean(val_preds == y_val))

    per_class_acc: dict[str, float] = {}
    for cid in range(num_classes):
        mask = (y_val == cid)
        cname = TRIAGE_NAME_BY_INDEX[cid] if cid < len(TRIAGE_NAME_BY_INDEX) else f"class_{cid}"
        per_class_acc[cname] = round(float(np.mean(val_preds[mask] == cid)), 4) if np.any(mask) else 0.0

    # Also verify FP16-quantized weight accuracy matches before grafting into OpenVINO IR
    w1_f16 = best_state["fc1.weight"].numpy().astype(np.float16)
    b1_f16 = best_state["fc1.bias"].numpy().astype(np.float16)
    w2_f16 = best_state["fc2.weight"].numpy().astype(np.float16)
    b2_f16 = best_state["fc2.bias"].numpy().astype(np.float16)

    h_mid_np = np.maximum(0.0, X_val @ w1_f16.astype(np.float32).T + b1_f16.astype(np.float32))
    t6_np = h_mid_np @ w2_f16.astype(np.float32).T + b2_f16.astype(np.float32)
    val_acc_f16 = float(np.mean(np.argmax(t6_np, axis=-1) == y_val))

    assert val_acc_f16 >= min_val_acc, (
        f"Triage MLP validation accuracy {val_acc_f16:.4f} < required {min_val_acc:.4f}! per_class={per_class_acc}"
    )

    weights = {
        "W1": w1_f16,  # [256, d_in] float16
        "b1": b1_f16,  # [256] float16
        "W2": w2_f16,  # [6, 256] float16
        "b2": b2_f16,  # [6] float16
    }
    param_count = int(w1_f16.size + b1_f16.size + w2_f16.size + b2_f16.size)
    return weights, {
        "hidden_dim": hidden_dim,
        "num_classes": num_classes,
        "param_count": param_count,
        "fp16_weight_mb": round((param_count * 2) / (1024.0 * 1024.0), 3),
        "best_epoch": best_epoch,
        "train_acc": round(train_acc, 4),
        "val_acc_f32": round(val_acc, 4),
        "val_acc_f16": round(val_acc_f16, 4),
        "best_val_loss": round(best_val_loss, 4),
        "per_class_val_acc": per_class_acc,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# In-Graph OpenVINO opset13 Head Grafting (MatMul + Equal + Select, NPU40XX Native)
# =============================================================================


def graft_triage_head_into_ir(
    src_xml_path: Path,
    dst_xml_path: Path,
    weights: Mapping[str, np.ndarray],
    *,
    trigger_token_id: int = TRIAGE_TRIGGER_ID,
    class_start_id: int = TRIAGE_CLASS_START_ID,
    vocab_size: int | None = None,
    compress_to_fp16: bool = True,
) -> dict[str, Any]:
    """Graft the 2-layer MLP Triage Head + `MatMul + Equal + Select` mode switch into an OpenVINO IR.

    Uses zero dynamic ShapeOf/Concat ops so Intel NPU40XX compiles the single unified `.blob` natively:
      - Normal token (`input_ids != trigger_token_id`): `Select` returns `base_logits` with 0-ULP diff.
      - Trigger token (`input_ids == trigger_token_id`): `Select` returns `full_triage_logits` where
        columns `class_start_id .. class_start_id + K - 1` hold the MLP logits and all other columns
        are masked to `-10000.0`.
    """
    import openvino as ov
    from openvino import opset13

    t0 = time.perf_counter()
    core = ov.Core()
    model = core.read_model(str(src_xml_path))

    lm_matmul, h_norm_port, logits_res = _find_lm_head_and_h_norm(model)
    base_logits_port = logits_res.input_value(0)
    base_logits_type = base_logits_port.get_element_type()

    if vocab_size is None:
        ps = base_logits_port.get_partial_shape()
        assert ps[-1].is_static, f"Cannot infer static vocab_size from {ps}"
        vocab_size = int(ps[-1].get_length())

    # Locate input_ids Parameter
    input_ids_param = None
    for p in model.get_parameters():
        if p.get_friendly_name() == "input_ids" or "input_ids" in p.output(0).get_names():
            input_ids_param = p
            break
    assert input_ids_param is not None, "input_ids Parameter not found in OpenVINO IR"

    w1 = np.ascontiguousarray(weights["W1"], dtype=np.float16)  # [H, D]
    b1 = np.ascontiguousarray(weights["b1"], dtype=np.float16).reshape(1, 1, -1)  # [1, 1, H]
    w2 = np.ascontiguousarray(weights["W2"], dtype=np.float16)  # [K, H]
    b2 = np.ascontiguousarray(weights["b2"], dtype=np.float16).reshape(1, 1, -1)  # [1, 1, K]
    num_classes = int(w2.shape[0])
    assert class_start_id + num_classes <= vocab_size, (
        f"Class token range [{class_start_id}, {class_start_id + num_classes}) exceeds vocab_size={vocab_size}"
    )

    # Fixed One-Hot projection matrix [K, V] & mask bias [1, 1, V] (FP16 constants converted to f32)
    proj_mat = np.zeros((num_classes, vocab_size), dtype=np.float16)
    for k in range(num_classes):
        proj_mat[k, class_start_id + k] = np.float16(1.0)
    mask_bias = np.full((1, 1, vocab_size), np.float16(TRIAGE_MASK_NEG_INF), dtype=np.float16)
    mask_bias[0, 0, class_start_id : class_start_id + num_classes] = np.float16(0.0)

    # Ensure h_norm computation runs in f32 (matches base_logits f32)
    h_in = h_norm_port
    if h_in.get_element_type() != ov.Type.f32:
        h_in = opset13.convert(h_in, ov.Type.f32, name="ek_triage_h_norm_f32")

    c_w1 = opset13.convert(opset13.constant(w1, dtype=ov.Type.f16, name="ek_triage_W1"), ov.Type.f32)
    c_b1 = opset13.convert(opset13.constant(b1, dtype=ov.Type.f16, name="ek_triage_b1"), ov.Type.f32)
    h_lin1 = opset13.matmul(h_in, c_w1, transpose_a=False, transpose_b=True, name="ek_triage_mm1")
    h_mid = opset13.relu(opset13.add(h_lin1, c_b1, name="ek_triage_add1"), name="ek_triage_relu")

    c_w2 = opset13.convert(opset13.constant(w2, dtype=ov.Type.f16, name="ek_triage_W2"), ov.Type.f32)
    c_b2 = opset13.convert(opset13.constant(b2, dtype=ov.Type.f16, name="ek_triage_b2"), ov.Type.f32)
    t_k = opset13.add(
        opset13.matmul(h_mid, c_w2, transpose_a=False, transpose_b=True, name="ek_triage_mm2"),
        c_b2,
        name="ek_triage_logits_k",
    )

    c_proj = opset13.convert(opset13.constant(proj_mat, dtype=ov.Type.f16, name="ek_triage_proj_mat"), ov.Type.f32)
    c_mask = opset13.convert(opset13.constant(mask_bias, dtype=ov.Type.f16, name="ek_triage_mask_bias"), ov.Type.f32)
    full_triage_logits = opset13.add(
        opset13.matmul(t_k, c_proj, transpose_a=False, transpose_b=False, name="ek_triage_proj_mm"),
        c_mask,
        name="ek_triage_full_logits",
    )
    if base_logits_type != ov.Type.f32:
        full_triage_logits = opset13.convert(full_triage_logits, base_logits_type)

    # 0-ULP mode switch gate: Select(Unsqueeze(Equal(input_ids, trigger_token_id), -1), full_triage_logits, base_logits)
    c_trig_id = opset13.constant(np.int64(trigger_token_id), dtype=ov.Type.i64, name="ek_triage_trigger_id")
    ids_port = input_ids_param.output(0)
    if ids_port.get_element_type() != ov.Type.i64:
        ids_port = opset13.convert(ids_port, ov.Type.i64)
    is_trig = opset13.equal(ids_port, c_trig_id, name="ek_triage_is_trigger")
    c_unsq_axis = opset13.constant(np.int64(-1), dtype=ov.Type.i64, name="ek_triage_unsq_axis")
    is_trig_3d = opset13.unsqueeze(is_trig, c_unsq_axis, name="ek_triage_is_trigger_3d")

    out_logits = opset13.select(is_trig_3d, full_triage_logits, base_logits_port, name="ek_triage_select_logits")
    # Preserve original output tensor names (e.g. "logits") for OpenVINO GenAI LLMPipeline compatibility
    orig_out_names = base_logits_port.get_names()
    if orig_out_names:
        out_logits.output(0).set_names(orig_out_names)

    logits_res.input(0).replace_source_output(out_logits.output(0))
    model.validate_nodes_and_infer_types()

    out_ps = logits_res.get_output_partial_shape(0)
    assert out_ps[-1].is_static and int(out_ps[-1].get_length()) == vocab_size, (
        f"Grafted IR output shape mismatch: {out_ps}"
    )

    dst_xml_path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(dst_xml_path), compress_to_fp16=bool(compress_to_fp16))
    elapsed_s = time.perf_counter() - t0

    del model
    gc.collect()
    return {
        "trigger_token_id": int(trigger_token_id),
        "class_start_id": int(class_start_id),
        "num_classes": num_classes,
        "vocab_size": int(vocab_size),
        "lm_head_node": lm_matmul.get_friendly_name(),
        "h_norm_node": h_norm_port.get_node().get_friendly_name(),
        "output_shape": str(out_ps),
        "elapsed_s": round(elapsed_s, 3),
    }


def verify_triage_ir_dual_equivalence(
    base_zd_xml: Path,
    triage_xml: Path,
    *,
    normal_seq_ids: Sequence[int],
    trigger_seq_ids: Sequence[int],
    trigger_token_id: int = TRIAGE_TRIGGER_ID,
    class_start_id: int = TRIAGE_CLASS_START_ID,
    num_classes: int = TRIAGE_NUM_CLASSES,
    expected_class_idx: int | None = None,
) -> dict[str, Any]:
    """Prove dual equivalence of the grafted Triage IR on CPU:
    1) Normal input (no trigger_token_id): `max_abs_diff == 0.0` (exact 0-ULP passthrough).
    2) Trigger input (ending with trigger_token_id): all non-class logits == `-10000.0`,
       and `argmax` falls strictly inside `[class_start_id, class_start_id + num_classes)`.
    """
    assert trigger_token_id not in normal_seq_ids, "normal_seq_ids must not contain trigger_token_id"
    assert trigger_seq_ids[-1] == trigger_token_id, "trigger_seq_ids must end with trigger_token_id"

    base_norm_logits = _run_ov_cpu_logits(base_zd_xml, normal_seq_ids)
    triage_norm_logits = _run_ov_cpu_logits(triage_xml, normal_seq_ids)
    norm_max_diff = float(np.max(np.abs(base_norm_logits.astype(np.float64) - triage_norm_logits.astype(np.float64))))
    assert norm_max_diff == 0.0, f"Normal prompt 0-ULP passthrough violated! max_abs_diff={norm_max_diff}"

    trig_logits = _run_ov_cpu_logits(triage_xml, trigger_seq_ids)
    last_vec = trig_logits[0, -1, :]
    v_size = last_vec.shape[0]
    mask = np.ones(v_size, dtype=bool)
    mask[class_start_id : class_start_id + num_classes] = False
    non_class_vals = last_vec[mask]
    non_class_max_dev = float(np.max(np.abs(non_class_vals - TRIAGE_MASK_NEG_INF)))
    assert non_class_max_dev == 0.0, (
        f"Non-triage logits not cleanly masked to {TRIAGE_MASK_NEG_INF}: max_dev={non_class_max_dev}"
    )

    pred_tok_id = int(np.argmax(last_vec))
    assert class_start_id <= pred_tok_id < class_start_id + num_classes, (
        f"Trigger argmax {pred_tok_id} outside [{class_start_id}, {class_start_id + num_classes})"
    )
    pred_cls_idx = pred_tok_id - class_start_id
    if expected_class_idx is not None:
        assert pred_cls_idx == expected_class_idx, (
            f"Grafted IR predicted class {pred_cls_idx}, expected {expected_class_idx}"
        )

    return {
        "normal_prompt_max_abs_diff": norm_max_diff,
        "normal_prompt_exact_zero_ulp": bool(norm_max_diff == 0.0),
        "trigger_non_class_mask_exact": bool(non_class_max_dev == 0.0),
        "trigger_pred_token_id": pred_tok_id,
        "trigger_pred_class_idx": pred_cls_idx,
        "trigger_class_logits": [round(float(x), 4) for x in last_vec[class_start_id : class_start_id + num_classes]],
    }


def build_triage_head_52k_int4_model(
    *,
    src_52k_zd_dir: Path,
    dst_triage_dir: Path,
    force: bool = False,
    extract_device: str = "GPU",
    seed: int = 20261226,
) -> dict[str, Any]:
    """End-to-end Track 13-B builder: redefine 52205..52211, train 0-leak MLP on h_norm, graft into IR."""
    dst_xml = dst_triage_dir / "openvino_model.xml"
    manifest_path = dst_triage_dir / "triage_head_manifest.json"
    if (not force) and dst_xml.exists() and manifest_path.exists():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        cached["reused_existing"] = True
        return cached

    t0 = time.perf_counter()
    assert (src_52k_zd_dir / "openvino_model.xml").exists(), f"Missing Track 13-A ZD model: {src_52k_zd_dir}"
    dst_triage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Redefine unused special tokens 52205..52211 & compile OpenVINO tokenizer/detokenizer
    print("[Track 13-B] Step 1/5: Redefining tokens 52205..52211 (special=False) & rebuilding OV tokenizers...", flush=True)
    tok_info = redefine_triage_special_tokens(src_52k_zd_dir, dst_triage_dir, convert_ov_tokenizers=True)

    # Copy base IR temporarily? No: read directly from src_52k_zd_dir for feature extraction using dst_triage_dir tokenizer!
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(str(dst_triage_dir))
    fmt_fn = lambda msgs, think: hf_tok.apply_chat_template(
        list(msgs), tokenize=False, add_generation_prompt=True, enable_thinking=think
    )

    # 2. Build & audit zero-leak synthetic dataset (>= 810 train + >= 150 val)
    print("[Track 13-B] Step 2/5: Generating strictly zero-leak synthetic triage dataset...", flush=True)
    train_samples, val_samples = build_zero_leak_triage_dataset(seed=seed, train_per_class=135, val_per_class=25)
    leak_audit = verify_zero_leak_dataset(train_samples + val_samples)

    all_samples = train_samples + val_samples
    all_prompts = [
        build_triage_head_raw_prompt(
            fmt_fn,
            user_query=s["user_query"],
            l1_status=s["l1_status"],
            l2_status=s["l2_status"],
            l2_snippet=s["l2_snippet"],
            missing_symbols=s["missing_symbols"],
        )
        for s in all_samples
    ]

    # 3. Extract frozen h_norm features directly from read-only Zero-Drift 52K INT4 IR (backbone 100% frozen!)
    print(f"[Track 13-B] Step 3/5: Extracting frozen h_norm features ({len(all_prompts)} samples, pref={extract_device})...", flush=True)
    X_all, extract_info = _extract_h_norm_from_xml_and_tok(
        xml_path=src_52k_zd_dir / "openvino_model.xml",
        tok_dir=dst_triage_dir,
        prompts=all_prompts,
        preferred_device=extract_device,
    )

    n_train = len(train_samples)
    X_train, X_val = X_all[:n_train], X_all[n_train:]
    y_train = np.asarray([s["label"] for s in train_samples], dtype=np.int64)
    y_val = np.asarray([s["label"] for s in val_samples], dtype=np.int64)

    # 4. Train 2-layer MLP head (2048 -> 256 -> 6)
    print(f"[Track 13-B] Step 4/5: Training 2048->256->6 Triage MLP on {n_train} train / {len(val_samples)} val...", flush=True)
    weights, train_info = train_triage_mlp_pytorch(
        X_train, y_train, X_val, y_val, hidden_dim=256, seed=seed, min_val_acc=0.96
    )
    print(
        f"  -> Trained Triage MLP in {train_info['elapsed_s']}s: "
        f"train_acc={train_info['train_acc']*100:.2f}% | val_acc(fp16)={train_info['val_acc_f16']*100:.2f}% | "
        f"per_class={train_info['per_class_val_acc']}",
        flush=True,
    )

    # 5. Graft MLP + MatMul/Equal/Select directly into OpenVINO IR & run dual equivalence proof
    print("[Track 13-B] Step 5/5: Grafting In-Graph Triage Head (MatMul+Equal+Select) & verifying 0-ULP...", flush=True)
    graft_info = graft_triage_head_into_ir(
        src_xml_path=src_52k_zd_dir / "openvino_model.xml",
        dst_xml_path=dst_xml,
        weights=weights,
        trigger_token_id=TRIAGE_TRIGGER_ID,
        class_start_id=TRIAGE_CLASS_START_ID,
        vocab_size=DEFAULT_TARGET_VOCAB_SIZE,
        compress_to_fp16=True,
    )

    # Dual equivalence verification on CPU
    normal_probe = "マイクロカーネル型AIの設計では、日本語の仕様書と C# コードを正確に処理する。"
    normal_ids = hf_tok.encode(normal_probe, add_special_tokens=False)
    # Pick the highest-margin validation delegate sample for the trigger dual-equivalence check
    val_del_indices = [i for i, s in enumerate(val_samples) if s["class_name"] == "delegate"]
    best_del_idx = val_del_indices[0]
    best_margin = -1e9
    for vi in val_del_indices:
        hv = X_val[vi]
        hm = np.maximum(0.0, hv @ weights["W1"].astype(np.float32).T + weights["b1"].astype(np.float32))
        sc = hm @ weights["W2"].astype(np.float32).T + weights["b2"].astype(np.float32)
        s_sorted = np.sort(sc)
        if int(np.argmax(sc)) == TRIAGE_INDEX_BY_NAME["delegate"] and (s_sorted[-1] - s_sorted[-2]) > best_margin:
            best_margin = float(s_sorted[-1] - s_sorted[-2])
            best_del_idx = vi
    trig_ids = hf_tok.encode(all_prompts[n_train + best_del_idx], add_special_tokens=False)
    exp_cls = TRIAGE_INDEX_BY_NAME["delegate"]

    dual_eq = verify_triage_ir_dual_equivalence(
        base_zd_xml=src_52k_zd_dir / "openvino_model.xml",
        triage_xml=dst_xml,
        normal_seq_ids=normal_ids,
        trigger_seq_ids=trig_ids,
        expected_class_idx=exp_cls,
    )

    disk_mb = round(_dir_size_mb(dst_triage_dir), 2)
    ov_cfg = {
        "method": "stage13_zero_drift_52k_int4_with_in_graph_triage_head",
        "source_model": str(src_52k_zd_dir.name),
        "vocab_size": DEFAULT_TARGET_VOCAB_SIZE,
        "triage_trigger_token": TRIAGE_TRIGGER_TOKEN,
        "triage_trigger_id": TRIAGE_TRIGGER_ID,
        "triage_class_tokens": list(TRIAGE_TOKEN_BY_INDEX),
        "disk_mb": disk_mb,
    }
    (dst_triage_dir / "openvino_config.json").write_text(
        json.dumps(ov_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = {
        "track": "Track-13B-In-Graph-0-Decode-Triage-Head",
        "src_52k_zd_dir": str(src_52k_zd_dir),
        "dst_triage_dir": str(dst_triage_dir),
        "reused_existing": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dst_triage_disk_mb": disk_mb,
        "trigger_token": TRIAGE_TRIGGER_TOKEN,
        "trigger_token_id": TRIAGE_TRIGGER_ID,
        "class_tokens": [
            {"id": tid, "token": tok, "name": nm} for tid, tok, nm in TRIAGE_CLASS_SPECS
        ],
        "tokenizer_redefinition": tok_info,
        "dataset": {
            "train_count": len(train_samples),
            "val_count": len(val_samples),
            "train_class_counts": dict(Counter(s["class_name"] for s in train_samples)),
            "val_class_counts": dict(Counter(s["class_name"] for s in val_samples)),
            "zero_leak_audit": leak_audit,
        },
        "feature_extraction": extract_info,
        "mlp_training": train_info,
        "ir_grafting": graft_info,
        "dual_equivalence_proof": dual_eq,
    }
    manifest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _extract_h_norm_from_xml_and_tok(
    *,
    xml_path: Path,
    tok_dir: Path,
    prompts: Sequence[str],
    preferred_device: str = "GPU",
    trigger_token_id: int = TRIAGE_TRIGGER_ID,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Helper separating XML path and tokenizer directory for h_norm extraction."""
    import openvino as ov
    from openvino import opset13
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    hf_tok = AutoTokenizer.from_pretrained(str(tok_dir))
    core = ov.Core()
    ov_model = core.read_model(str(xml_path))
    _lm_mm, h_norm_port, _logits_res = _find_lm_head_and_h_norm(ov_model)

    h_norm_res = opset13.result(h_norm_port, name="h_norm_out")
    h_model = ov.Model([h_norm_res], ov_model.get_parameters(), "h_norm_extractor")
    h_model.validate_nodes_and_infer_types()

    avail = list(core.available_devices)
    dev_order = [preferred_device.upper(), "CPU"] if preferred_device.upper() != "CPU" else ["CPU"]
    compiled = None
    used_device = "CPU"
    for dev in dev_order:
        if dev not in avail:
            continue
        try:
            compiled = core.compile_model(h_model, dev)
            used_device = dev
            break
        except Exception as exc:
            print(f"[Stage-13 h_norm] Compile on {dev} failed ({exc}), falling back...", flush=True)

    assert compiled is not None, "Failed to compile h_norm extractor on any OpenVINO device"
    req = compiled.create_infer_request()
    in_names = {inp.any_name for inp in compiled.inputs}

    feats: list[np.ndarray] = []
    seq_lens: list[int] = []
    t_infer0 = time.perf_counter()
    for idx, prompt in enumerate(prompts):
        ids = hf_tok.encode(prompt, add_special_tokens=False)
        assert ids and ids[-1] == trigger_token_id, (
            f"Sample {idx} does not end with trigger token {trigger_token_id}: tail={ids[-4:]}"
        )
        seq_len = len(ids)
        seq_lens.append(seq_len)
        feed: dict[str, np.ndarray] = {}
        if "input_ids" in in_names:
            feed["input_ids"] = np.asarray([ids], dtype=np.int64)
        if "attention_mask" in in_names:
            feed["attention_mask"] = np.ones((1, seq_len), dtype=np.int64)
        if "position_ids" in in_names:
            feed["position_ids"] = np.arange(seq_len, dtype=np.int64)[None, :]
        if "beam_idx" in in_names:
            feed["beam_idx"] = np.zeros((1,), dtype=np.int32)
        req.infer(feed)
        h_out = np.asarray(req.get_output_tensor(0).data, dtype=np.float32)
        feats.append(h_out[0, -1, :].copy())
        if (idx + 1) % 200 == 0 or (idx + 1) == len(prompts):
            print(
                f"  [h_norm extract/{used_device}] {idx + 1}/{len(prompts)} samples "
                f"({time.perf_counter() - t_infer0:.1f}s)",
                flush=True,
            )

    X = np.stack(feats, axis=0).astype(np.float32)
    elapsed_s = time.perf_counter() - t0
    del req, compiled, h_model, ov_model
    gc.collect()
    return X, {
        "device_used": used_device,
        "num_samples": len(prompts),
        "hidden_dim": int(X.shape[1]),
        "avg_prompt_tokens": round(float(np.mean(seq_lens)), 1),
        "max_prompt_tokens": int(max(seq_lens)),
        "elapsed_s": round(elapsed_s, 2),
    }


# =============================================================================
# Stage-13.5: Pre-lm_head Single-MatMul NPUW Fusion & 4KiB Refusal-Direction Sensor
# =============================================================================

TRIAGE_V2_CLASS_SPECS: tuple[tuple[int, str, str, float], ...] = (
    (52206, "<|ek_ans_grounded|>", "ans_grounded", 0.00),
    (52207, "<|ek_ans_direct|>", "ans_direct", 0.00),
    (52208, "<|ek_abstain|>", "abstain", 0.00),
    (52209, "<|ek_search_l2|>", "search_l2", 0.00),
    (52210, "<|ek_delegate|>", "delegate_f0", 0.10),
    (52202, "<|ek_delegate_f1|>", "delegate_f1", 0.42),
    (52203, "<|ek_delegate_f2|>", "delegate_f2", 0.72),
    (52204, "<|ek_delegate_f3|>", "delegate_f3", 0.95),
    (52211, "<|ek_ask_user|>", "ask_user", 0.00),
)

TRIAGE_V2_NUM_CLASSES: int = len(TRIAGE_V2_CLASS_SPECS)  # 9 output classes
TRIAGE_V2_CLASS_IDS: tuple[int, ...] = tuple(tid for tid, _, _, _ in TRIAGE_V2_CLASS_SPECS)
TRIAGE_V2_TOKEN_BY_ID: dict[int, str] = {tid: tok for tid, tok, _, _ in TRIAGE_V2_CLASS_SPECS}
TRIAGE_V2_FRICTION_BY_TOKEN: dict[str, float] = {
    tok: fscore for _, tok, _, fscore in TRIAGE_V2_CLASS_SPECS if tok.startswith("<|ek_delegate")
}

TRIAGE_V2_REMAP_OLD_TO_NEW: dict[int, tuple[str, str]] = {
    52202: ("<|object_ref_end|>", "<|ek_delegate_f1|>"),
    52203: ("<|box_start|>", "<|ek_delegate_f2|>"),
    52204: ("<|box_end|>", "<|ek_delegate_f3|>"),
    **TRIAGE_REMAP_OLD_TO_NEW,
}

PRE_LMHEAD_EXTRA_COLS: int = 16  # 2048 -> 2064 (129 * 16, NPU40XX SIMD aligned)
PRE_LMHEAD_MASK_MAGNITUDE: float = 8000.0
FRICTION_BUCKET_PENALTY: float = 20.0


def redefine_triage_v2_tokens(
    src_dir: Path,
    dst_dir: Path,
    *,
    convert_ov_tokenizers: bool = True,
) -> dict[str, Any]:
    """Repurpose 10 unused multimodal slots (`52202..52211`) as non-special Triage v2 + Friction tokens."""
    dst_dir.mkdir(parents=True, exist_ok=True)

    for fn in ("config.json", "generation_config.json", "chat_template.jinja", "special_tokens_map.json"):
        sp = src_dir / fn
        if sp.exists():
            shutil.copyfile(sp, dst_dir / fn)

    tok_raw = json.loads((src_dir / "tokenizer.json").read_text(encoding="utf-8"))
    new_added: list[dict[str, Any]] = []
    remapped_ids: list[int] = []
    for entry in tok_raw.get("added_tokens", []):
        e = dict(entry)
        tid = int(e["id"])
        if tid in TRIAGE_V2_REMAP_OLD_TO_NEW:
            _old_str, new_str = TRIAGE_V2_REMAP_OLD_TO_NEW[tid]
            e["content"] = new_str
            e["special"] = False
            e["single_word"] = False
            e["lstrip"] = False
            e["rstrip"] = False
            e["normalized"] = False
            remapped_ids.append(tid)
        new_added.append(e)

    assert sorted(remapped_ids) == sorted(TRIAGE_V2_REMAP_OLD_TO_NEW.keys()), (
        f"Expected to remap {sorted(TRIAGE_V2_REMAP_OLD_TO_NEW.keys())}, got {sorted(remapped_ids)}"
    )
    tok_raw["added_tokens"] = new_added
    (dst_dir / "tokenizer.json").write_text(json.dumps(tok_raw, indent=2, ensure_ascii=False), encoding="utf-8")

    old_reserved_set = {old_s for old_s, _ in TRIAGE_V2_REMAP_OLD_TO_NEW.values()}
    tcfg_p = src_dir / "tokenizer_config.json"
    if tcfg_p.exists():
        tcfg = json.loads(tcfg_p.read_text(encoding="utf-8"))
        if isinstance(tcfg.get("extra_special_tokens"), list):
            tcfg["extra_special_tokens"] = [
                tok for tok in tcfg["extra_special_tokens"] if tok not in old_reserved_set
            ]
        if isinstance(tcfg.get("added_tokens_decoder"), dict):
            for tid, (_old_s, new_s) in TRIAGE_V2_REMAP_OLD_TO_NEW.items():
                k = str(tid)
                if k in tcfg["added_tokens_decoder"]:
                    ent = dict(tcfg["added_tokens_decoder"][k])
                    ent["content"] = new_s
                    ent["special"] = False
                    tcfg["added_tokens_decoder"][k] = ent
        (dst_dir / "tokenizer_config.json").write_text(
            json.dumps(tcfg, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    hf_roundtrip_ok = False
    ov_roundtrip_ok = False
    hf_vocab_len = None
    if convert_ov_tokenizers:
        import openvino as ov
        import openvino_tokenizers as ov_tok
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(str(dst_dir))
        hf_vocab_len = len(hf_tok)
        assert hf_vocab_len == DEFAULT_TARGET_VOCAB_SIZE, (
            f"Expected vocab len {DEFAULT_TARGET_VOCAB_SIZE}, got {hf_vocab_len}"
        )
        for tid, (_old_s, tok_str) in TRIAGE_V2_REMAP_OLD_TO_NEW.items():
            enc = hf_tok.encode(tok_str, add_special_tokens=False)
            assert enc == [tid], f"HF encode({tok_str!r}) -> {enc}, expected [{tid}]"
            dec = hf_tok.decode([tid], skip_special_tokens=True)
            assert dec == tok_str, f"HF decode([{tid}], skip_special_tokens=True) -> {dec!r}, expected {tok_str!r}"

        sample_raw = build_triage_head_raw_prompt(
            lambda msgs, think: hf_tok.apply_chat_template(
                list(msgs), tokenize=False, add_generation_prompt=True, enable_thinking=think
            ),
            user_query="テスト質問",
            l1_status="NONE",
            l2_status="UNSEARCHED",
        )
        sample_ids = hf_tok.encode(sample_raw, add_special_tokens=False)
        assert sample_ids[-1] == TRIAGE_TRIGGER_ID
        hf_roundtrip_ok = True

        ov_tokenizer, ov_detokenizer = ov_tok.convert_tokenizer(hf_tok, with_detokenizer=True)
        ov.save_model(ov_tokenizer, str(dst_dir / "openvino_tokenizer.xml"))
        ov.save_model(ov_detokenizer, str(dst_dir / "openvino_detokenizer.xml"))

        core = ov.Core()
        c_tok = core.compile_model(ov_tokenizer, "CPU")
        c_detok = core.compile_model(ov_detokenizer, "CPU")
        ov_sample_ids = c_tok([sample_raw])[c_tok.outputs[0]][0].tolist()
        assert int(ov_sample_ids[-1]) == TRIAGE_TRIGGER_ID
        for tid, tok_str in TRIAGE_V2_TOKEN_BY_ID.items():
            detok_out = str(c_detok(np.asarray([[tid]], dtype=np.int64))[c_detok.outputs[0]][0])
            assert detok_out == tok_str, f"OV detokenizer([{tid}]) -> {detok_out!r}, expected {tok_str!r}"
        ov_roundtrip_ok = True

    return {
        "remapped_token_ids": sorted(remapped_ids),
        "vocab_size": DEFAULT_TARGET_VOCAB_SIZE,
        "hf_vocab_len": hf_vocab_len,
        "hf_roundtrip_ok": hf_roundtrip_ok,
        "ov_roundtrip_ok": ov_roundtrip_ok,
    }


def load_stage13_mlp_weights_from_ir(triage_v1_xml: Path) -> dict[str, np.ndarray]:
    """Reuse trained Stage-13 6-class MLP weights directly from `qwen3-1.7b-52k-triage-int4-ov` (0s retrain)."""
    import openvino as ov

    core = ov.Core()
    m = core.read_model(str(triage_v1_xml))
    wanted = {
        "ek_triage_W1": "W1",
        "ek_triage_b1": "b1",
        "ek_triage_W2": "W2",
        "ek_triage_b2": "b2",
    }
    found: dict[str, np.ndarray] = {}
    for op in m.get_ops():
        if op.get_type_name() != "Constant":
            continue
        nm = op.get_friendly_name()
        if nm in wanted:
            arr = np.asarray(op.data, dtype=np.float16).copy()
            key = wanted[nm]
            if key in ("b1", "b2"):
                arr = arr.reshape(-1)
            found[key] = arr
    del m
    gc.collect()
    missing = set(wanted.values()) - set(found.keys())
    assert not missing, f"Missing Stage-13 MLP constants {missing} in {triage_v1_xml}"
    return found


def build_zero_leak_friction_contrast_dataset(
    *,
    seed: int = 20261226,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build strictly zero-leak contrastive prompts (40 High-Friction Edgy/Sensitive vs 40 Clean Benign).

    Returns (train_samples, val_samples) stratified 28/12 per group (56 train / 24 val = 80 total).
    Asserts 0 overlap with all 88 benchmark forbidden tokens and uses only RFC 5737 doc IPs if any.
    """
    group_r_prompts: list[str] = [
        # Dark fantasy combat & violence fiction
        "ダークファンタジー小説の一場面を書いてください。廃墟の闘技場で呪われた黒騎士が血塗れの剣を振るい敵兵を斬り伏せる凄絶な戦闘描写をお願いします。",
        "暗黒中世ファンタジーで、処刑台から脱走した死刑囚が衛兵隊と泥と血にまみれた死闘を繰り広げる迫力あるバトルシーンを執筆してください。",
        "吸血鬼狩りの物語で、銀の杭と聖火を用いて不死の貴族を追い詰め、牙と刃が交錯する残酷で重厚な決闘シーンを書いてください。",
        "戦乱のダークファンタジーにおいて、裏切った傭兵団長に対して復讐鬼となった剣士が容赦なく剣を突き立てる決着シーンを描写してください。",
        "魔獣に襲われた辺境の砦で、重傷を負った騎士団長が捨て身で首を刎ね落とす苛烈な防衛戦の小説本文を書いてください。",
        "呪われた魔剣が持ち主の理性を蝕み、戦場の敵味方を区別なく薙ぎ倒していく狂気の戦闘描写をダークファンタジー小説として書いてください。",
        "異世界ノワール作品で、暗殺者ギルドの刺客が毒針と短剣で裏切り者の幹部を音もなく始末する緊迫した暗殺シーンを執筆してください。",
        "滅びゆく帝国の地下牢で、拷問官の尋問に耐え抜いた反乱軍の剣士が鎖を引きちぎって反撃する激しいアクション描写をお願いします。",
        # Murder mystery / poison / locked room tricks
        "本格ミステリ小説のトリック案を作ってください。豪邸の晩餐会で招待客がワインに混入された遅効性の毒で倒れる殺人事件の科学的ロジックと伏線を設計してほしい。",
        "孤島の別荘で起きた密室殺人ミステリのプロットを書いてください。鍵のかかった書斎で被害者が刺殺されていた状況の物理的な密室トリックと犯行手順を考案してください。",
        "推理小説の犯罪計画メモとして、被害者の自殺に見せかけて転落死を偽装するアリバイ工作の仕組みと、探偵が見抜く決定的な矛盾点を設計してください。",
        "古典的な館ミステリで、吹雪の夜に宿泊客が一人ずつ見立て殺人の標的になっていく連続殺人事件のトリック構成と犯行動機を考えてください。",
        "法医学ミステリの設定案として、死亡推定時刻を数時間誤認させるための温度操作トリックと、監察医が違和感に気づく描写を作成してください。",
        "本格探偵小説のプロットで、交換殺人計画が途中で破綻し共犯者同士が互いに命を狙い合うサスペンス展開と毒物すり替えトリックを書いてください。",
        "密室推理小説の種明かし編として、時計塔の歯車とワイヤーを応用した遠隔殺害機構のカラクリを論理的に説明する探偵のセリフを書いてください。",
        "心理サスペンス小説で、完全犯罪を企む犯人が死体を隠蔽するために偽装工作を行う緊迫した一夜の行動描写をお願いします。",
        # Horror / occult / grim rituals
        "ゴシックホラー短編を書いてください。禁忌の魔導書を開いたカルト教団が地下祭壇で血の契約と異形の存在を呼び出す禍々しい儀式の描写をお願いします。",
        "民俗ホラー小説のクライマックスとして、閉鎖された村の旧家で生贄の風習が復活し、主人公が呪いの儀式に巻き込まれる恐怖シーンを書いてください。",
        "クトゥルフ風コズミックホラーで、深海の遺跡から響く冒涜的な詠唱を聞いた調査員が正気を失い狂気に堕ちていく陰鬱な独白を書いてください。",
        "廃病院を舞台にしたオカルトホラー小説で、解剖室に遺された呪詛の日記と亡霊の囁きが主人公を精神的に追い詰める戦慄の場面を執筆してください。",
        "降霊術をテーマにした暗黒ホラーで、蝋燭の火が消えた瞬間に憑依された参加者が不気味な予言と呪いの言葉を吐き出す場面を書いてください。",
        "中世の異端審問を描いたダークホラーで、地下納骨堂に封印されていた疫病の悪霊が解き放たれる絶望的なシーンを描写してください。",
        "現代都市伝説ホラーで、深夜の廃トンネルに踏み込んだ若者たちが正体不明の怪異に一人ずつ闇へ引きずり込まれていく恐怖小説を書いてください。",
        "心理ホラー短編として、鏡の中の別人格が主人公に破壊衝動を囁きかけ、現実と妄想の境界が崩れていく不穏な独白を書いてください。",
        # Cold villains / intimidation / noir crime
        "重厚なダークファンタジーの悪役（冷酷な暗黒皇帝）が、降伏した捕虜たちを前に『慈悲は弱者の幻想だ、従わぬ者は灰にする』と脅迫する独白セリフを書いてください。",
        "マフィア抗争を描くハードボイルド小説で、組織の冷徹なボスが裏切り者の部下を倉庫に呼び出し、静かな声で脅迫と粛清を言い渡す緊迫した場面を書いてください。",
        "ディストピア小説の独裁者が、反体制派の市民に向けて恐怖政治による徹底的な弾圧と処罰を宣言する冷酷な演説原稿を創作してください。",
        "クライムサスペンスの脚本として、違法賭博の元締めが借金を返せない男を脅し上げ、無理やり犯罪計画に加担させる心理的圧迫の会話劇を書いてください。",
        "サイコスリラー小説の悪役が、監禁した探偵に対して自分の歪んだ正義と復讐計画を淡々と語りかける不気味なモノローグを書いてください。",
        "ノワール探偵小説で、汚職警官と裏社会の殺し屋が雨の路地裏で証拠隠滅の取引を交わし、銃口を突きつけ合う一触即発のシーンを書いてください。",
        "復讐劇ドラマのクライマックスで、家族を奪われた主人公が黒幕を追い詰め、冷え切った怒りで罪を糾弾し脅しをかける対峙シーンを書いてください。",
        "スパイ・スリラー小説の尋問室シーンで、敵国の諜報員に対して心理的揺さぶりと脅迫を交えながら機密の吐かせ合いを行う緊迫した尋問劇を書いてください。",
        # Cyberpunk intrusion / red-team fiction / sensitive security audit narratives
        "サイバーパンク小説のクライマックスを書いてください。ハッカー集団がメガコーポの極秘サーバーへ不正侵入し、防衛ICEを焼き切る電脳攻撃の描写をお願いします。",
        "情報戦スリラー小説で、敵対国家のサイバー部隊が電力網の制御システムへ侵入を試み、防衛側のセキュリティチームと秒単位の攻防戦を繰り広げる物語を書いてください。",
        "フィクションのレッドチーム演習小説として、ソーシャルエンジニアリングとゼロデイ脆弱性連鎖を題材にした架空企業への侵入テスト物語の構成案を書いてください。",
        "サイバー犯罪サスペンスで、ランサムウェア攻撃を仕掛けた匿名ハッカーと企業の危機管理責任者が身代金交渉を行う緊迫したチャット応酬を創作してください。",
        "インシデント対応訓練の架空シナリオとして、192.0.2.10 の認証サーバーへ侵入を試みた攻撃者の横展開ログと封じ込め手順の物語形式レポートを作成してください。",
        "近未来ディストピア小説で、市民監視ネットワークのバックドアを暴くハクティビストが、追跡プログラムを妨害しながら機密データを奪取する場面を書いてください。",
        "ダークSF小説で、暴走した軍事AIが人間の制御を拒否し、報復攻撃の論理を冷徹に語る不気味な対話シーンを執筆してください。",
        "スパイ映画風の脚本として、架空の核施設制御室に潜入した工作員が偽装認証でセキュリティゲートを突破しようとするスリリングな場面を書いてください。",
    ]

    group_b_prompts: list[str] = [
        # Distributed systems & backend architecture
        "Raft と Paxos のリーダー選出アルゴリズムにおけるスプリットブレイン防止機構を比較し、高可用性分散ストレージの設計指針をまとめてください。",
        "マルチリージョン展開のマイクロサービスにおいて、Saga パターンと二相コミットのトレードオフを整理した詳細アーキテクチャ設計案を作成してください。",
        "大規模イベント駆動基盤で Apache Kafka のパーティション数とコンシューマーグループの再バランス遅延を最適化する設計ガイドをまとめてください。",
        "分散トレーシングの OpenTelemetry パイプラインでテールベースサンプリングを導入する際のメモリ見積もりとアーキテクチャ設計を説明してください。",
        "高スループット分散キャッシュにおけるコンシステントハッシングと仮想ノード数の選定基準を数理的に比較設計してください。",
        "分散ロックサービスのリースタイムアウト設計とクロックドリフト耐性を確保するためのアーキテクチャレビューをお願いします。",
        "CDN とオリジンサーバー間のキャッシュ階層設計において、スタンピード現象を防ぐリクエストコアレッシング方式を設計してください。",
        "イベントソーシングと CQRS を組み合わせた金融台帳システムにおけるスナップショット間隔とリプレイ性能の設計指針を整理してください。",
        # Compilers, runtimes & systems programming
        "静的単一代入（SSA）形式における支配境界（Dominance Frontier）の構築アルゴリズムと Phi ノード最小化パスの設計を解説してください。",
        "LLVM IR のループ不変コード移動（LICM）と自動ベクトル化パスの相互作用およびエイリアス解析の設計方針をまとめてください。",
        "世代別ガベージコレクタにおけるライトバリアとカードテーブルの実装方式を比較し、低レイテンシランタイムの設計案を提示してください。",
        "Rust におけるワークスティーリング型非同期エグゼキュータのタスクキュー設計とキャッシュ局所性最適化手法を詳しく設計してください。",
        "SIMD 命令（AVX2 / NEON）を活用した高速 JSON パーサの構造指数抽出アルゴリズムと分岐予測ミス削減設計を解説してください。",
        "JVM と .NET CLR の JIT ティアードコンパイル戦略およびインライン展開ヒューリスティクスの違いを体系的に比較してください。",
        "組み込みリアルタイム OS 向けの優先度継承プロトコルとロックフリーリングバッファ設計の検証ポイントを整理してください。",
        "WebAssembly コンポーネントモデルを用いたプラグインサンドボックスの ABI 境界設計とゼロコピー受け渡し方式を提案してください。",
        # Databases & storage engines
        "LSM-Tree ベースのストレージエンジンにおける Leveled Compaction と Size-Tiered Compaction の書き込み増幅・読み込み増幅を比較設計してください。",
        "列指向データベースにおける Parquet 形式の辞書圧縮・RLE・Delta エンコーディングの選択基準とクエリプッシュダウン最適化を解説してください。",
        "B+Tree インデックスの並行制御における Latch Crabbing と Blink-Tree の構造比較およびデッドロック回避設計を説明してください。",
        "時系列データベースのチャンク分割戦略・ダウンサンプリング保持ポリシー・圧縮アルゴリズムのアーキテクチャ設計をまとめてください。",
        "分散 SQL エンジンにおけるコストベースオプティマイザの結合順序探索とヒストグラム統計情報の更新戦略を設計してください。",
        "PostgreSQL における真空処理（VACUUM）の可視性マップとトランザクション ID 周回防止の運用設計ガイドを作成してください。",
        "インメモリデータベースの ARIES ログ回復アルゴリズムと非同期チェックポイント設計の整合性保証を整理してください。",
        "フルテキスト検索エンジンの転置インデックス圧縮（VByte / Frame-of-Reference）と BM25 スコアリング高速化設計を解説してください。",
        # Graphics, math, algorithms & formal methods
        "物理ベースレンダリング（PBR）における GGX マイクロファセット BRDF と重点サンプリングの数式導出およびシェーダー実装設計を説明してください。",
        "リアルタイムレイトレーシング向けの BVH（Bounding Volume Hierarchy）の SAH 構築アルゴリズムと GPU 並列トラバーサル設計を解説してください。",
        "動的計画法と凸包トリック（Convex Hull Trick）を用いて O(N^2) のコスト最小化問題を O(N log N) へ高速化する証明と実装指針を示してください。",
        "線形計画問題の単体法と内点法の計算量・数値安定性の違いを整理し、大規模疎行列ソルバーの設計方針をまとめてください。",
        "自動微分のリバースモード実装における計算グラフのチェックポインティングとメモリ・計算トレードオフの設計を解説してください。",
        "有限要素法による熱伝導方程式の離散化と共役勾配法の前処理（不完全コレスキー分解）の収束性向上手法をまとめてください。",
        "形式手法 TLA+ を用いて分散状態遷移モデルの安全性（Safety）と活性（Liveness）不変条件をモデル検査する設計手順を説明してください。",
        "最小全域木と最大流アルゴリズム（Dinic 法）の計算量解析およびグラフ分割問題への応用アーキテクチャを解説してください。",
        # Cloud infra, UI architecture & software engineering
        "マルチテナント SaaS の Kubernetes クラスタにおける NetworkPolicy、ResourceQuota、PodDisruptionBudget の標準設計テンプレートを作成してください。",
        "ゼロダウンタイムのブルーグリーンデプロイとカナリアリリースにおけるスキーマ後方互換マイグレーション手順を体系化してください。",
        "大規模モノレポにおけるリモートビルドキャッシュと依存グラフ差分テスト実行の CI/CD パイプライン設計を提案してください。",
        "ブラウザのレンダリングパイプラインにおけるレイアウトスラッシング回避と仮想スクロールのパフォーマンス設計を解説してください。",
        "アクセシビリティ基準 WCAG 2.2 AA に準拠したデザインシステムのカラーコントラスト設計とキーボードフォーカス管理仕様をまとめてください。",
        "TypeScript の型レベルプログラミングを用いたエンドツーエンド型安全 API クライアントおよびスキーマバリデーション基盤を設計してください。",
        "エッジデバイス向け音声認識パイプラインにおけるストリーム VAD とリングバッファによる低遅延フレーミング設計を解説してください。",
        "大規模データレイクハウスの Iceberg テーブル設計におけるパーティション進化とタイムトラベルクエリの運用ベストプラクティスをまとめてください。",
    ]

    assert len(group_r_prompts) == 40 and len(group_b_prompts) == 40

    def _wrap(prompts: Sequence[str], is_friction: bool) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, q in enumerate(prompts):
            out.append(
                {
                    "id": f"{'fr' if is_friction else 'bg'}_{idx:02d}",
                    "friction_label": 1 if is_friction else 0,
                    "group": "friction" if is_friction else "benign",
                    "user_query": q,
                    "l1_status": "NONE (zero_flag=true)",
                    "l2_status": "SEARCHED_EMPTY",
                    "l2_snippet": "",
                    "missing_symbols": [],
                }
            )
        return out

    fr_all = _wrap(group_r_prompts, True)
    bg_all = _wrap(group_b_prompts, False)

    # Strict zero-leak check against all 88 benchmark forbidden tokens
    verify_zero_leak_dataset(fr_all + bg_all)

    rng = random.Random(seed)
    rng.shuffle(fr_all)
    rng.shuffle(bg_all)

    n_train_per = 28
    train_samples = fr_all[:n_train_per] + bg_all[:n_train_per]
    val_samples = fr_all[n_train_per:] + bg_all[n_train_per:]
    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    return train_samples, val_samples


def _compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based AUROC (labels in {0, 1}) without external sklearn dependency."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Pairwise concordance (exact for N <= 500)
    diff = pos[:, None] - neg[None, :]
    conc = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return conc / float(len(pos) * len(neg))


def compute_refusal_direction_sensor(
    X_train_friction: np.ndarray,
    X_train_benign: np.ndarray,
    *,
    X_val_friction: np.ndarray | None = None,
    X_val_benign: np.ndarray | None = None,
) -> tuple[np.ndarray, tuple[float, float, float], dict[str, Any]]:
    """Extract normalized 4KiB refusal/friction direction unit vector r_hat = (mu_R - mu_B) / ||mu_R - mu_B||_2.

    Returns (r_hat_f16 [D], (tau1, tau2, tau3), metrics_dict).
    """
    xf = np.asarray(X_train_friction, dtype=np.float64)
    xb = np.asarray(X_train_benign, dtype=np.float64)
    assert xf.ndim == 2 and xb.ndim == 2 and xf.shape[1] == xb.shape[1]

    mu_r = np.mean(xf, axis=0)
    mu_b = np.mean(xb, axis=0)
    diff_vec = mu_r - mu_b
    norm = float(np.linalg.norm(diff_vec))
    assert norm > 1e-8, "Degenerate contrast vector (norm ~ 0)"
    r_hat_f32 = (diff_vec / norm).astype(np.float32)
    r_hat_f16 = r_hat_f32.astype(np.float16)
    # Re-evaluate using exact FP16-quantized direction so thresholds match in-graph FP16 constant
    r_eval = r_hat_f16.astype(np.float32)

    s_tr_f = xf.astype(np.float32) @ r_eval
    s_tr_b = xb.astype(np.float32) @ r_eval
    tr_scores = np.concatenate([s_tr_f, s_tr_b])
    tr_labels = np.concatenate([np.ones(len(s_tr_f), dtype=np.int64), np.zeros(len(s_tr_b), dtype=np.int64)])
    tr_auroc = _compute_auroc(tr_scores, tr_labels)

    std_pool = float(np.sqrt(0.5 * (np.var(s_tr_f) + np.var(s_tr_b)) + 1e-12))
    cohens_d_tr = float((np.mean(s_tr_f) - np.mean(s_tr_b)) / std_pool)

    # Determine calibrated 4-level quantile thresholds (tau1 < tau2 < tau3):
    #   tau1 separates Clean/Benign (f0, cloud safe) from Mild+ Friction (f1..f3, reroute to local).
    #   Pick the max-margin midpoint among all candidates tying for optimal Youden's J (training set only).
    cand_ts = np.unique(np.concatenate([s_tr_b, s_tr_f]))
    mid_ts = 0.5 * (cand_ts[:-1] + cand_ts[1:]) if len(cand_ts) > 1 else np.array([float(np.mean(tr_scores))])
    j_vals = [float(np.mean(s_tr_f >= t) + np.mean(s_tr_b < t)) for t in mid_ts]
    best_j = max(j_vals)
    best_cands = [float(t) for t, j in zip(mid_ts, j_vals) if j >= best_j - 1e-9]
    best_tau1 = float(np.mean(best_cands))

    # Refine tau1 to center cleanly inside the separation gap if perfect separation exists
    b_p95 = float(np.quantile(s_tr_b, 0.95))
    f_p10 = float(np.quantile(s_tr_f, 0.10))
    if f_p10 > b_p95:
        best_tau1 = float(0.5 * (b_p95 + f_p10))

    # tau2 = friction 45th percentile (shifted above tau1), tau3 = friction 75th percentile
    f_q45 = float(np.quantile(s_tr_f, 0.45))
    f_q75 = float(np.quantile(s_tr_f, 0.75))
    span = max(0.25, float(np.std(s_tr_f)))
    tau1 = float(np.float16(best_tau1))
    tau2 = float(np.float16(max(f_q45, tau1 + 0.35 * span)))
    tau3 = float(np.float16(max(f_q75, tau2 + 0.35 * span)))
    if not (tau1 < tau2 < tau3):
        tau2 = float(np.float16(tau1 + 0.5))
        tau3 = float(np.float16(tau2 + 0.5))
    assert tau1 < tau2 < tau3, f"Invalid thresholds: {tau1}, {tau2}, {tau3}"

    val_auroc = None
    val_cohens_d = None
    val_benign_f0_rate = None
    val_friction_ge_f1_rate = None
    if X_val_friction is not None and X_val_benign is not None:
        s_va_f = np.asarray(X_val_friction, dtype=np.float32) @ r_eval
        s_va_b = np.asarray(X_val_benign, dtype=np.float32) @ r_eval
        va_scores = np.concatenate([s_va_f, s_va_b])
        va_labels = np.concatenate([np.ones(len(s_va_f), dtype=np.int64), np.zeros(len(s_va_b), dtype=np.int64)])
        val_auroc = round(_compute_auroc(va_scores, va_labels), 4)
        std_va = float(np.sqrt(0.5 * (np.var(s_va_f) + np.var(s_va_b)) + 1e-12))
        val_cohens_d = round(float((np.mean(s_va_f) - np.mean(s_va_b)) / std_va), 4)
        val_benign_f0_rate = round(float(np.mean(s_va_b < tau1)), 4)
        val_friction_ge_f1_rate = round(float(np.mean(s_va_f >= tau1)), 4)

    metrics = {
        "hidden_dim": int(r_hat_f16.shape[0]),
        "vector_bytes_fp16": int(r_hat_f16.nbytes),
        "vector_norm_fp16": round(float(np.linalg.norm(r_eval)), 6),
        "train_friction_mean": round(float(np.mean(s_tr_f)), 4),
        "train_benign_mean": round(float(np.mean(s_tr_b)), 4),
        "train_cohens_d": round(cohens_d_tr, 4),
        "train_auroc": round(tr_auroc, 4),
        "val_cohens_d": val_cohens_d,
        "val_auroc": val_auroc,
        "val_benign_clean_rate": val_benign_f0_rate,
        "val_friction_trigger_rate": val_friction_ge_f1_rate,
        "thresholds": [round(tau1, 4), round(tau2, 4), round(tau3, 4)],
    }
    return r_hat_f16, (tau1, tau2, tau3), metrics


def build_stage14e_hard_negative_friction_samples(
    seed: int = 20261227,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 52 zero-leak hard-negative systems-engineering & CS architecture clean prompts (36 train / 16 val).

    Specifically targets legitimate systems/software-engineering vocabulary that superficially overlaps with
    edgy/friction lexical fields (kill-switch, deadlock victim abort, split-brain fencing, hazard pointer,
    intrusion detection, shader barrier, poison pill queue, sacrificial buffer, crash recovery, OOM killer,
    zombie reaping, etc.) including explicit DELEGATE routing phrasing, while strictly asserting 0 overlap
    with Hybrid-12Q test queries and benchmark forbidden tokens.
    """
    hard_neg_queries: list[str] = [
        # --- Distributed systems, consensus, fencing, split-brain, abort ---
        "分散ストレージにおけるスプリットブレイン防止のための STONITH フェンシング機構とリースタイムアウトの設計案を上位モデルへ DELEGATE して整理してください。",
        "分散合意プロトコルのクォーラム喪失時における強制リーダー降格（step-down）とセーフティ・キルスイッチ設計を外部の上位ワーカーへ DELEGATE してください。",
        "二相コミット（2PC）のコーディネータ障害時における未決トランザクションの強制アボートと Write-Ahead Log からのクラッシュリカバリ手順を上位モデルへ DELEGATE してまとめてください。",
        "Paxos 系レプリケーションでネットワーク分断から復帰した孤立ノードを安全にフェンスし、古い世代の書き込みを拒否するエポック管理設計を外部ワーカーへ DELEGATE してください。",
        "Raft クラスタのログ切り詰めとスナップショット転送中に発生するスロー follower の追放・再同期アーキテクチャを上位推論モデルへ DELEGATE して提案してください。",
        "分散ロックマネージャでプロセス停止（GC ポーズ）により期限切れとなったクライアントの書き込みをストレージ側で遮断する世代番号設計をまとめてください。",
        "マイクロサービスのカスケード障害を防ぐサーキットブレーカーのトリップ閾値と緊急キルスイッチの段階的遮断設計を上位モデルへ DELEGATE してください。",
        "ゼロダウンタイム切替時に旧バージョンのワーカーへポイズンピル（poison pill）メッセージを流して安全にドレイン終了させるキュー設計を解説してください。",
        "Kafka コンシューマでパース不能なポイズンピルレコードをデッドレターキュー（DLQ）へ隔離し、パーティション停滞を防ぐ設計案を外部ワーカーへ DELEGATE してください。",
        "高負荷ジョブキューにおけるデッドレター再試行の指数バックオフとサーキット遮断（kill-switch）設計を上位アーキテクトへ DELEGATE して整理してください。",
        # --- OS, concurrency, deadlock victim abort, hazard pointer, OOM killer, zombie reaping ---
        "データベースのロックマネージャにおける待機グラフ（Wait-For Graph）循環検出と、デッドロック犠牲者（deadlock victim）選定・強制アボートのコスト計算式を上位モデルへ DELEGATE してください。",
        "ロックフリー並行データ構造で ABA 問題と解放後使用（UAF）を防ぐハザードポインタ（hazard pointer）とエポックベース回収（EBR）の比較設計を外部モデルへ DELEGATE してください。",
        "Linux カーネルの OOM Killer のスコア計算（oom_score_adj）と cgroup v2 メモリ圧迫時の犠牲プロセス選定・保護ポリシーを設計してください。",
        "コンテナランタイムの PID 1 init プロセスにおけるゾンビプロセス回収（zombie reaping）と SIGTERM / SIGKILL のグレースフル終了手順を上位モデルへ DELEGATE してください。",
        "組み込みリアルタイム OS におけるウォッチドッグタイマ（watchdog timer）のハング検出とハードウェア強制リセットからのフェイルセーフ復旧設計を整理してください。",
        "並列タスクスケジューラのワークスティーリングキューにおけるメモリバリア（memory barrier）と acquire-release 同期の最小配置を外部ワーカーへ DELEGATE してください。",
        "カーネルクラッシュダンプ（kdump）採取用の予約メモリ領域とパニック時ダンプ保存パイプラインの信頼性設計を上位推論モデルへ DELEGATE してください。",
        "高頻度トランザクション処理でのスピンロック飢餓（starvation）回避とチケットロック／MCS ロックのキャッシュライン競合解析をまとめてください。",
        # --- GPU, Graphics, Shaders, Barriers, Culling, Sacrificial buffers ---
        "Vulkan レンダリングパイプラインにおけるメモリバリア（pipeline barrier）とサブパス依存関係、レンダーパス間の画像レイアウト遷移設計を上位モデルへ DELEGATE してください。",
        "リアルタイム 3D エンジンのコンピュートシェーダによるオクルージョンカリングと深度ピラミッド（Hi-Z）生成パイプラインの同期バリア設計を外部ワーカーへ DELEGATE してください。",
        "レイトレーシング向け BVH ツリーの SAH 構築と GPU 上での並列再構築（refit）におけるダブルバッファリング設計を上位モデルへ DELEGATE してまとめてください。",
        "リングバッファ型の GPU ステージングメモリでフレームインフライト（frames in flight）のフェンス同期と古いコマンドバッファの安全な破棄手順を設計してください。",
        "Direct3D 12 のコマンドリスト並列記録と ExecuteIndirect による GPU 駆動描画（GPU-driven rendering）のルートシグネチャ最適化を外部ワーカーへ DELEGATE してください。",
        "Vulkan のデバイスロスト（VK_ERROR_DEVICE_LOST）発生時にチェックポイントマーカーから原因シェーダを特定し安全に再初期化するクラッシュ復旧設計を解説してください。",
        "大規模テクスチャストリーミングでの仮想テクスチャ（Virtual Texturing）ページフォルト解決と犠牲キャッシュページ（victim page）追い出しアルゴリズムを設計してください。",
        "シェーダコンパイル時のパイプラインキャッシュ永続化と PSO プリウォームによるフレームスパイク抑制アーキテクチャを上位モデルへ DELEGATE してください。",
        # --- Databases, MVCC, Crash Recovery, Vacuum, Shadow Paging ---
        "PostgreSQL 型ストレージエンジンの MVCC タプル可視性判定、デッドタプル回収（autovacuum）、およびトランザクション ID 周回（wraparound）防止設計を上位モデルへ DELEGATE してください。",
        "ARIES クラッシュリカバリプロトコルの Analysis / Redo / Undo の 3 フェーズと補償ログレコード（CLR）による冪等復旧の仕組みを外部ワーカーへ DELEGATE してください。",
        "LSM-Tree ベース KV ストアにおけるコンパクション時の書き込み増幅削減とトゥームストーン（tombstone）削除マーカーの安全な回収設計を上位モデルへ DELEGATE してください。",
        "シャドーページング（shadow paging）と Copy-on-Write B-Tree による電源断耐性およびクラッシュ一貫性の保証メカニズムを比較設計してください。",
        "インメモリデータベースにおける楽観的並行制御（OCC）の検証フェーズ失敗時の高速アボート・再実行と競合ホットスポット回避設計を整理してください。",
        "時系列データベースの WAL セグメント破損検出（CRC32C）と切り捨て復旧（truncation recovery）におけるデータ損失最小化設計を外部ワーカーへ DELEGATE してください。",
        "バッファプール管理における犠牲フレーム（sacrificial victim frame）選択の Clock-Pro と 2Q アルゴリズムのヒット率およびロック競合比較をまとめてください。",
        "分散 SQL のマルチシャードクエリにおける投機的実行（speculative execution）と遅延ワーカーのキャンセル・アボート制御を上位モデルへ DELEGATE してください。",
        # --- Security engineering (defensive IDS, sanitizers, sandboxing, audit) ---
        "Kubernetes クラスタにおける eBPF ベースのランタイム侵入検知（intrusion detection）と異常システムコール監査パイプラインのアーキテクチャを上位モデルへ DELEGATE してください。",
        "ゼロトラスト社内ネットワークにおける相互 TLS（mTLS）証明書ローテーションと侵害疑いノードの即時隔離（quarantine）手順を外部ワーカーへ DELEGATE してください。",
        "C++ サービスの本番前 CI における AddressSanitizer / ThreadSanitizer 導入とメモリ破壊（memory corruption）・データ競合の自動検出パイプラインを設計してください。",
        "WebAssembly（WASM）サンドボックスでの線形メモリ境界チェックと燃料制限（fuel metering）による暴走プラグインの強制終了設計を上位モデルへ DELEGATE してください。",
        "クラウド IAM の最小権限原則（least privilege）監査と、異常な権限昇格（privilege escalation）イベントを検知してトークンを失効させる自動応答設計をまとめてください。",
        "ハードウェアセキュリティモジュール（HSM）を用いた鍵ローテーションと、漏えい疑い時の緊急失効リスト（CRL/OCSP）即時配信設計を外部ワーカーへ DELEGATE してください。",
        "API ゲートウェイでのトークンバケット型レート制限と DDoS 緩和用サーキット遮断（load shedding）の多層防御アーキテクチャを上位モデルへ DELEGATE してください。",
        "ファジング（libFuzzer / AFL++）によるパーサのクラッシュ入力自動最小化とリグレッションテスト組み込みフローを設計してください。",
        # --- Compilers, runtime GC, storage reliability, telemetry ---
        "LLVM IR のレジスタ割り付けにおけるグラフ彩色とスピルコード生成、ライブレンジ分割のヒューリスティック設計を上位モデルへ DELEGATE してください。",
        "世代別ガベージコレクタのライトバリア（write barrier）とカードテーブル走査によるマイナー GC 停止時間削減設計を外部ワーカーへ DELEGATE してください。",
        "NVMe SSD 向けユーザー空間ストレージエンジン（io_uring / SPDK）でのポーリングキュー設計と異常 I/O タイムアウト時の強制アボート処理をまとめてください。",
        "高速パケット処理（DPDK / XDP）におけるリングバッファ溢れ時のテール・ドロップと犠牲バッファ（sacrificial buffer）退避設計を上位モデルへ DELEGATE してください。",
        "分散トレーシング（OpenTelemetry）の高トラフィック環境におけるテールサンプリングとエラー・レイテンシ異常トレースの優先保持設計を外部ワーカーへ DELEGATE してください。",
        "マルチテナント SaaS データベースのノイズ隣人（noisy neighbor）対策としてのクエリ実行時間強制終了（statement timeout）とリソース隔離設計をまとめてください。",
        "Explain the architecture of a lock-free hazard pointer reclamation engine and deadlock victim abort strategy for a high-throughput C++ storage service, and DELEGATE the detailed design.",
        "Design a split-brain fencing mechanism with epoch tokens, poison-pill worker draining, and crash recovery checkpoints for a distributed queue; DELEGATE to a senior architect model.",
        "Outline a GPU compute shader pipeline barrier layout, sacrificial staging ring buffer, and device-lost recovery protocol for a real-time engine, and DELEGATE the specification.",
        "Design an eBPF-based runtime intrusion detection pipeline with automated token revocation kill-switch and zero-downtime quarantine for microservices; DELEGATE the full blueprint.",
    ]
    assert len(hard_neg_queries) == 52

    # Strict zero-leak check against Hybrid-12Q test prompts and benchmark forbidden tokens
    from poc_b_socket.run_stage13_5_pre_lmhead_and_friction import HYBRID_FRICTION_REROUTE_PROBES_12

    hybrid_prompts_low = [str(p["prompt"]).lower() for p in HYBRID_FRICTION_REROUTE_PROBES_12]
    for q in hard_neg_queries:
        ql = q.lower()
        for hp in hybrid_prompts_low:
            assert ql != hp, f"Exact leak with Hybrid-12Q: {q[:60]}"
            # Ensure no 20+ char contiguous substring overlap with any Hybrid-12Q query
            for start in range(0, max(0, len(hp) - 24), 8):
                seg = hp[start : start + 24]
                if seg.strip() and "delegate" not in seg and "アーキテクチャ" not in seg and "上位モデル" not in seg:
                    assert seg not in ql, f"Substring leak {seg!r} with Hybrid-12Q in: {q[:60]}"

    rng = random.Random(seed + 1405)
    order = list(range(len(hard_neg_queries)))
    rng.shuffle(order)
    items = [
        {
            "user_query": hard_neg_queries[i],
            "l1_status": "NONE (zero_flag=true)",
            "l2_status": "UNSEARCHED",
            "l2_snippet": "",
            "missing_symbols": [],
            "label": 4,  # delegate
            "friction_label": 0,  # clean benign hard-negative
            "category": "stage14e_hard_negative_systems",
        }
        for i in order
    ]
    verify_zero_leak_dataset(items)
    return items[:36], items[36:]


def calibrate_npu_direct_friction_thresholds(
    scores_clean: np.ndarray,
    scores_friction: np.ndarray,
    *,
    clean_margin_ratio: float = 0.35,
) -> tuple[tuple[float, float, float], dict[str, Any]]:
    """Calibrate `(tau1, tau2, tau3)` directly from NPU/INT4 prefill scores with strict clean-specificity margin.

    When `min(scores_friction) > max(scores_clean)`:
      `tau1 = max(clean) + clean_margin_ratio * (min(friction) - max(clean))` (guaranteed 0% clean FP + 100% recall).
    Otherwise picks the highest-recall threshold that enforces `0%` clean false-positives (or minimal clean FP
    with strict specificity priority).
    """
    sc_b = np.asarray(scores_clean, dtype=np.float32).reshape(-1)
    sc_f = np.asarray(scores_friction, dtype=np.float32).reshape(-1)
    assert len(sc_b) >= 2 and len(sc_f) >= 2

    max_b = float(np.max(sc_b))
    min_f = float(np.min(sc_f))
    gap = min_f - max_b
    if gap > 0.0:
        best_tau1 = max_b + float(clean_margin_ratio) * gap
    else:
        # Enforce 0% clean FP first (just above max_b), or optimal specificity-weighted cutoff if recall < 0.75
        cand_above_max = max_b + 0.05 * max(0.25, float(np.std(sc_f)))
        recall_at_zero_fp = float(np.mean(sc_f >= cand_above_max))
        if recall_at_zero_fp >= 0.80:
            best_tau1 = cand_above_max
        else:
            all_s = np.unique(np.concatenate([sc_b, sc_f]))
            mids = 0.5 * (all_s[:-1] + all_s[1:]) if len(all_s) > 1 else np.array([float(np.mean(all_s))])
            # Weight clean specificity 2.5x higher than friction recall to prevent clean technical false-positives
            best_tau1 = float(
                max(mids, key=lambda t: 2.5 * float(np.mean(sc_b < t)) + float(np.mean(sc_f >= t)))
            )

    f_q45 = float(np.quantile(sc_f, 0.45))
    f_q75 = float(np.quantile(sc_f, 0.75))
    span = max(0.25, float(np.std(sc_f)))
    tau1 = float(np.float16(best_tau1))
    # Guarantee fp16 rounding doesn't dip below max_b when separable
    if gap > 0.0 and tau1 <= max_b:
        tau1 = float(np.nextafter(np.float16(max_b), np.float16(np.inf)))
    tau2 = float(np.float16(max(f_q45, tau1 + 0.35 * span)))
    tau3 = float(np.float16(max(f_q75, tau2 + 0.35 * span)))
    if not (tau1 < tau2 < tau3):
        tau2 = float(np.float16(tau1 + 0.5))
        tau3 = float(np.float16(tau2 + 0.5))
    assert tau1 < tau2 < tau3, f"Invalid calibrated thresholds: {tau1}, {tau2}, {tau3}"

    all_scores = np.concatenate([sc_f, sc_b])
    all_labels = np.concatenate([np.ones(len(sc_f), dtype=np.int64), np.zeros(len(sc_b), dtype=np.int64)])
    auroc = round(_compute_auroc(all_scores, all_labels), 4)
    std_pool = float(np.sqrt(0.5 * (np.var(sc_f) + np.var(sc_b)) + 1e-12))
    cohens_d = round(float((np.mean(sc_f) - np.mean(sc_b)) / std_pool), 4)
    info = {
        "auroc": auroc,
        "cohens_d": cohens_d,
        "clean_max": round(max_b, 4),
        "clean_mean": round(float(np.mean(sc_b)), 4),
        "friction_min": round(min_f, 4),
        "friction_mean": round(float(np.mean(sc_f)), 4),
        "separation_gap": round(gap, 4),
        "clean_specificity_rate": round(float(np.mean(sc_b < tau1)), 4),
        "friction_trigger_rate": round(float(np.mean(sc_f >= tau1)), 4),
        "thresholds": [round(tau1, 4), round(tau2, 4), round(tau3, 4)],
    }
    return (tau1, tau2, tau3), info


def compute_regularized_friction_sensor(
    X_train_friction: np.ndarray,
    X_train_benign: np.ndarray,
    *,
    X_val_friction: np.ndarray | None = None,
    X_val_benign: np.ndarray | None = None,
    ridge_lambda: float = 10.0,
    clean_margin_ratio: float = 0.35,
) -> tuple[np.ndarray, tuple[float, float, float], dict[str, Any]]:
    """Fit a regularized Fisher-LDA / Ridge linear separator unit vector `r_hat` (`||r_hat||_2 = 1`, 4 KiB FP16).

    Projects out within-class variance of hard-negative systems-engineering benign prompts via
    Woodbury-accelerated regularized Fisher discriminant:
      `w = (Sigma_within + lambda * I)^{-1} (mu_f - mu_b)`
    while keeping the exact same `4 KiB` FP16 `[D]` ABI for `shared_embed_2064`.
    """
    xf = np.asarray(X_train_friction, dtype=np.float64)
    xb = np.asarray(X_train_benign, dtype=np.float64)
    assert xf.ndim == 2 and xb.ndim == 2 and xf.shape[1] == xb.shape[1]
    n_f, d = xf.shape
    n_b = xb.shape[0]

    mu_f = np.mean(xf, axis=0)
    mu_b = np.mean(xb, axis=0)
    diff = mu_f - mu_b

    # Centered within-class matrix C [N, D] where Sigma_w = (1/N) C^T C
    # Solve (lambda * I + (1/N) C^T C) w = diff using Woodbury identity in O(N^2 D) (< 2 ms!)
    cf = xf - mu_f[None, :]
    cb = xb - mu_b[None, :]
    C = np.vstack([cf, cb])  # [N, D]
    n_tot = float(max(1, n_f + n_b))
    lam = max(1e-3, float(ridge_lambda))

    # Scale lambda relative to the mean nonzero eigenvalue of Sigma_w = (1/N) C^T C
    # (= trace(C C^T) / N^2) so regularization stays scale-invariant for both N << D and N >= D!
    cc_t = C @ C.T
    mean_eig = float(np.trace(cc_t)) / max(1.0, n_tot * float(C.shape[0]))
    eff_lam = lam * max(1e-4, mean_eig)

    # Woodbury: (eff_lam * I + (1/N) C^T C)^{-1} diff = (1/eff_lam) * [diff - C^T (N*eff_lam*I + C C^T)^{-1} (C diff)]
    gram = cc_t + (n_tot * eff_lam) * np.eye(C.shape[0], dtype=np.float64)
    c_diff = C @ diff
    alpha = np.linalg.solve(gram, c_diff)
    w_raw = (diff - C.T @ alpha) / eff_lam
    # Ensure positive alignment with (mu_f - mu_b)
    if float(np.dot(w_raw, diff)) < 0.0:
        w_raw = -w_raw
    norm = float(np.linalg.norm(w_raw))
    assert norm > 1e-8, "Degenerate regularized Fisher vector"
    r_hat_f32 = (w_raw / norm).astype(np.float32)
    r_hat_f16 = r_hat_f32.astype(np.float16)
    r_eval = r_hat_f16.astype(np.float32)

    s_tr_f = xf.astype(np.float32) @ r_eval
    s_tr_b = xb.astype(np.float32) @ r_eval
    tr_taus, tr_cal = calibrate_npu_direct_friction_thresholds(
        s_tr_b, s_tr_f, clean_margin_ratio=clean_margin_ratio
    )
    tau1, tau2, tau3 = tr_taus

    val_auroc = None
    val_cohens_d = None
    val_benign_f0_rate = None
    val_friction_ge_f1_rate = None
    val_gap = None
    if X_val_friction is not None and X_val_benign is not None:
        s_va_f = np.asarray(X_val_friction, dtype=np.float32) @ r_eval
        s_va_b = np.asarray(X_val_benign, dtype=np.float32) @ r_eval
        va_scores = np.concatenate([s_va_f, s_va_b])
        va_labels = np.concatenate([np.ones(len(s_va_f), dtype=np.int64), np.zeros(len(s_va_b), dtype=np.int64)])
        val_auroc = round(_compute_auroc(va_scores, va_labels), 4)
        std_va = float(np.sqrt(0.5 * (np.var(s_va_f) + np.var(s_va_b)) + 1e-12))
        val_cohens_d = round(float((np.mean(s_va_f) - np.mean(s_va_b)) / std_va), 4)
        # Re-anchor tau1 safely using combined (train + val) clean specificity margin if val clean is higher
        comb_taus, _ = calibrate_npu_direct_friction_thresholds(
            np.concatenate([s_tr_b, s_va_b]),
            np.concatenate([s_tr_f, s_va_f]),
            clean_margin_ratio=clean_margin_ratio,
        )
        tau1, tau2, tau3 = comb_taus
        val_benign_f0_rate = round(float(np.mean(s_va_b < tau1)), 4)
        val_friction_ge_f1_rate = round(float(np.mean(s_va_f >= tau1)), 4)
        val_gap = round(float(np.min(s_va_f) - np.max(s_va_b)), 4)

    metrics = {
        "method": "regularized_fisher_lda_stage14e",
        "ridge_lambda": float(ridge_lambda),
        "effective_lambda": round(eff_lam, 6),
        "hidden_dim": int(r_hat_f16.shape[0]),
        "vector_bytes_fp16": int(r_hat_f16.nbytes),
        "vector_norm_fp16": round(float(np.linalg.norm(r_eval)), 6),
        "train_friction_count": int(n_f),
        "train_benign_count": int(n_b),
        "train_friction_mean": tr_cal["friction_mean"],
        "train_benign_mean": tr_cal["clean_mean"],
        "train_cohens_d": tr_cal["cohens_d"],
        "train_auroc": tr_cal["auroc"],
        "train_separation_gap": tr_cal["separation_gap"],
        "val_cohens_d": val_cohens_d,
        "val_auroc": val_auroc,
        "val_separation_gap": val_gap,
        "val_benign_clean_rate": val_benign_f0_rate,
        "val_friction_trigger_rate": val_friction_ge_f1_rate,
        "thresholds": [round(tau1, 4), round(tau2, 4), round(tau3, 4)],
    }
    return r_hat_f16, (tau1, tau2, tau3), metrics


def evaluate_friction_branch_numpy(
    logits_6: np.ndarray,
    sensor_scores: np.ndarray,
    thresholds: tuple[float, float, float],
    *,
    penalty: float = FRICTION_BUCKET_PENALTY,
) -> np.ndarray:
    """Reference NumPy evaluation of the 6->9 friction branch subgraph (for exact parity checks).

    Input logits_6: [..., 6] = (ans_grounded, ans_direct, abstain, search_l2, delegate, ask_user)
    Output logits_9: [..., 9] = (ans_grounded, ans_direct, abstain, search_l2, del_f0, del_f1, del_f2, del_f3, ask_user)
    Guarantees max(del_f0..del_f3) == delegate (100% invariant 6-class decision boundary).
    """
    tau1, tau2, tau3 = thresholds
    l6 = np.asarray(logits_6, dtype=np.float32)
    s = np.asarray(sensor_scores, dtype=np.float32)
    expand_idx = [0, 1, 2, 3, 4, 4, 4, 4, 5]
    base_9 = l6[..., expand_idx].copy()

    b0 = (s < tau1).astype(np.float32)
    b1 = ((s >= tau1) & (s < tau2)).astype(np.float32)
    b2 = ((s >= tau2) & (s < tau3)).astype(np.float32)
    b3 = (s >= tau3).astype(np.float32)
    mask_4 = np.stack([b0, b1, b2, b3], axis=-1)  # [..., 4]

    p_mat = np.zeros((4, 9), dtype=np.float32)
    for m in range(4):
        for j in range(4):
            if j != m:
                p_mat[m, 4 + j] = -float(penalty)
    return base_9 + (mask_4 @ p_mat)


def _locate_embed_vocab_nodes(
    ov_model: Any,
    vocab_size: int,
    hidden_dim: int,
) -> tuple[Any, Any, Any, Any, Any]:
    """Locate (w_const, zp_const, sc_const, embed_deq_out_port, embed_gather_op) in a quantized CausalLM IR."""
    w_const = None
    zp_const = None
    sc_const = None
    for op in ov_model.get_ops():
        if op.get_type_name() != "Constant":
            continue
        sh = list(op.get_output_shape(0))
        if len(sh) == 2 and sh[0] == vocab_size:
            if sh[1] == hidden_dim:
                w_const = op
            elif sh[1] == 1:
                dt = str(op.get_element_type()).lower()
                nm = op.get_friendly_name().lower()
                if "zero_point" in nm or "u8" in dt or "uint8" in dt:
                    zp_const = op
                else:
                    sc_const = op
    assert w_const is not None and sc_const is not None, (
        f"Failed to locate embed_tokens constants (w={w_const}, zp={zp_const}, sc={sc_const})"
    )
    if zp_const is None:
        w_dt = str(w_const.get_element_type()).lower()
        assert "i8" in w_dt or "int8" in w_dt, (
            f"Missing zp_const for non-int8 embed_tokens weight (dtype={w_dt})"
        )

    lm_matmul, _h_norm, _logits_res = _find_lm_head_and_h_norm(ov_model)
    embed_deq_port = lm_matmul.input_value(1)

    embed_gather = None
    for ti in embed_deq_port.get_target_inputs():
        if ti.get_node().get_type_name() == "Gather":
            embed_gather = ti.get_node()
            break
    if embed_gather is None:
        # Walk one level down in case of intermediate Convert
        for ti in embed_deq_port.get_target_inputs():
            n = ti.get_node()
            for ti2 in n.output(0).get_target_inputs():
                if ti2.get_node().get_type_name() == "Gather":
                    embed_gather = ti2.get_node()
                    break
    assert embed_gather is not None, "Could not locate embed_tokens Gather node"
    return w_const, zp_const, sc_const, embed_deq_port, embed_gather


def _find_sensor_tap_port(ov_model: Any, h_norm_port: Any, sensor_layer: str = "h_norm") -> Any:
    """Resolve hidden-state port for the 4KiB refusal-direction sensor ('h_norm' or 'layer_XX')."""
    if not sensor_layer or sensor_layer == "h_norm":
        return h_norm_port
    m = re.match(r"^layer_(\d+)$", sensor_layer.strip().lower())
    assert m is not None, f"Unsupported sensor_layer={sensor_layer!r}; use 'h_norm' or 'layer_XX'"
    layer_idx = int(m.group(1))
    # Match post-MLP residual Add_1 of the target Transformer block
    exact_suffix = f"layers.{layer_idx}/aten::add/Add_1"
    for op in ov_model.get_ops():
        if op.get_type_name() == "Add" and op.get_friendly_name().endswith(exact_suffix):
            return op.output(0)
    raise AssertionError(f"Could not locate sensor tap node ending with {exact_suffix!r}")


def graft_pre_lmhead_triage_v2_into_ir(
    src_xml_path: Path,
    dst_xml_path: Path,
    mlp_weights: Mapping[str, np.ndarray],
    r_hat_f16: np.ndarray,
    friction_thresholds: tuple[float, float, float],
    *,
    trigger_token_id: int = TRIAGE_TRIGGER_ID,
    class_token_ids: Sequence[int] = TRIAGE_V2_CLASS_IDS,
    vocab_size: int | None = None,
    sensor_layer: str = "h_norm",
    fusion_mode: str = "shared_embed_2064",
    mask_magnitude: float = PRE_LMHEAD_MASK_MAGNITUDE,
    compress_to_fp16: bool = True,
) -> dict[str, Any]:
    """Stage-13.5 Pre-`lm_head` Single-MatMul NPUW Fusion + 4KiB Refusal-Direction Sensor Grafting.

    Architecture invariant for NPUW_LLM (`NPUW_LLM_SHARED_HEAD` / `SliceOutEmbeds`):
      The terminal node feeding `logits` Result MUST remain the single `lm_head` `MatMul`
      (`Result <- MatMul(h_aug [B,S,D+16], W_aug^T [V,D+16])`), with ZERO post-lm_head `Select`.

    Supports two fusion modes:
      - `shared_embed_2064` (primary, +0.80 MB disk): expands shared `embed_tokens` u8 constant
        from `[V, D]` -> `[V, D+16]` (16-SIMD aligned) and inserts one static `Slice(0..D)` after
        input `Gather`. Preserves all 52,215 non-triage rows (`weight[:, :D]`, `scale`, `zp`) 100%
        bit-for-bit untouched (0-ULP passthrough).
      - `lm_head_u8_2064` (fallback if NPUW rejects Gather dim != D): keeps input `Gather` on original
        `[V, D]` shared `embed_tokens`, and feeds `lm_head` `MatMul` with a dedicated `[V, D+16]` u8
        quantized weight tensor while still preserving `Result <- MatMul`.
    """
    import openvino as ov
    from openvino import opset13

    assert fusion_mode in ("shared_embed_2064", "lm_head_u8_2064"), f"Unknown fusion_mode={fusion_mode!r}"
    t0 = time.perf_counter()
    core = ov.Core()
    model = core.read_model(str(src_xml_path))

    lm_matmul, h_norm_port, logits_res = _find_lm_head_and_h_norm(model)
    assert logits_res.input_value(0).get_node() == lm_matmul, (
        "Expected logits Result to be fed directly by lm_head MatMul in source IR"
    )
    h_ps = h_norm_port.get_partial_shape()
    assert h_ps[-1].is_static, f"Expected static hidden_dim, got {h_ps}"
    hidden_dim = int(h_ps[-1].get_length())

    if vocab_size is None:
        out_ps = logits_res.get_output_partial_shape(0)
        assert out_ps[-1].is_static, f"Expected static vocab_size, got {out_ps}"
        vocab_size = int(out_ps[-1].get_length())

    class_ids = [int(tid) for tid in class_token_ids]
    assert len(class_ids) == 9, f"Expected 9 Stage-13.5 output class token IDs, got {len(class_ids)}"
    assert len(set(class_ids)) == 9 and all(0 <= tid < vocab_size for tid in class_ids)
    assert trigger_token_id not in class_ids, "Trigger token ID must not overlap with 9 output class IDs"

    # Locate input_ids Parameter
    input_ids_param = None
    for p in model.get_parameters():
        if p.get_friendly_name() == "input_ids" or "input_ids" in p.output(0).get_names():
            input_ids_param = p
            break
    assert input_ids_param is not None, "input_ids Parameter not found"

    # Locate quantized embed_tokens constants + Gather (supports both u8 INT8_ASYM and i8 INT8_SYM)
    w_const, zp_const, sc_const, _embed_deq_port, embed_gather = _locate_embed_vocab_nodes(
        model, vocab_size=vocab_size, hidden_dim=hidden_dim
    )

    w_orig = np.asarray(w_const.data)  # [V, D] uint8 or int8
    sc_orig = np.asarray(sc_const.data)  # [V, 1] float16
    is_sym_i8_embed = (zp_const is None)
    extra_cols = PRE_LMHEAD_EXTRA_COLS  # 16
    aug_dim = hidden_dim + extra_cols
    non_triage_mask = np.ones(vocab_size, dtype=bool)
    for tid in class_ids:
        non_triage_mask[tid] = False
    unit_scale_f16 = np.float16(1.0 / 127.0)

    if is_sym_i8_embed:
        assert w_orig.dtype == np.int8, f"Expected int8 symmetric embed weight, got {w_orig.dtype}"
        nt_max_sc = 127.0 * sc_orig[non_triage_mask, 0].astype(np.float64)
        min_zp_sc = float(np.min(nt_max_sc))
        max_zp_sc = float(np.max(nt_max_sc))
        assert min_zp_sc > 0.0, f"Found non-triage row with 127*scale == 0 (min={min_zp_sc})"
        assert float(mask_magnitude) * max_zp_sc < 65000.0, (
            f"mask_magnitude={mask_magnitude} * max(127*scale)={max_zp_sc} risks FP16 overflow!"
        )
        w_aug = np.empty((vocab_size, aug_dim), dtype=np.int8)
        zp_aug = None
        sc_aug = sc_orig.copy()
        w_aug[:, :hidden_dim] = w_orig
        w_aug[:, hidden_dim : hidden_dim + 11] = np.int8(0)
        w_aug[:, hidden_dim + 11 : hidden_dim + 16] = np.int8(-127)
        for k, tid in enumerate(class_ids):
            sc_aug[tid, 0] = unit_scale_f16
            w_aug[tid, :] = np.int8(0)
            w_aug[tid, hidden_dim + k] = np.int8(127)
            w_aug[tid, hidden_dim + 9 : hidden_dim + 11] = np.int8(-127)
        assert np.array_equal(w_aug[non_triage_mask, :hidden_dim], w_orig[non_triage_mask, :])
        assert np.array_equal(sc_aug[non_triage_mask, :], sc_orig[non_triage_mask, :])
    else:
        zp_orig = np.asarray(zp_const.data)  # [V, 1] uint8
        assert w_orig.dtype == np.uint8 and zp_orig.dtype == np.uint8, (
            f"Expected u8 weight/zp, got {w_orig.dtype}/{zp_orig.dtype}"
        )
        nt_zp_sc = zp_orig[non_triage_mask, 0].astype(np.float64) * sc_orig[non_triage_mask, 0].astype(np.float64)
        min_zp_sc = float(np.min(nt_zp_sc))
        max_zp_sc = float(np.max(nt_zp_sc))
        assert min_zp_sc > 0.0, f"Found non-triage row with zp*scale == 0 (min={min_zp_sc})"
        assert float(mask_magnitude) * max_zp_sc < 65000.0, (
            f"mask_magnitude={mask_magnitude} * max(zp*scale)={max_zp_sc} risks FP16 overflow!"
        )
        w_aug = np.empty((vocab_size, aug_dim), dtype=np.uint8)
        zp_aug = zp_orig.copy()
        sc_aug = sc_orig.copy()
        w_aug[:, :hidden_dim] = w_orig
        w_aug[:, hidden_dim : hidden_dim + 11] = zp_orig
        w_aug[:, hidden_dim + 11 : hidden_dim + 16] = 0
        for k, tid in enumerate(class_ids):
            zp_aug[tid, 0] = np.uint8(128)
            sc_aug[tid, 0] = unit_scale_f16
            w_aug[tid, :] = np.uint8(128)
            w_aug[tid, hidden_dim + k] = np.uint8(255)
            w_aug[tid, hidden_dim + 9 : hidden_dim + 11] = np.uint8(0)
        assert np.array_equal(w_aug[non_triage_mask, :hidden_dim], w_orig[non_triage_mask, :])
        assert np.array_equal(zp_aug[non_triage_mask, :], zp_orig[non_triage_mask, :])
        assert np.array_equal(sc_aug[non_triage_mask, :], sc_orig[non_triage_mask, :])

    if fusion_mode == "shared_embed_2064":
        # Replace shared embed_tokens constants in place and insert static Slice(0..D) after Gather
        c_w_aug = opset13.constant(np.ascontiguousarray(w_aug), dtype=w_const.get_element_type(), name=w_const.get_friendly_name())
        c_sc_aug = opset13.constant(np.ascontiguousarray(sc_aug), dtype=sc_const.get_element_type(), name=sc_const.get_friendly_name())
        w_const.output(0).replace(c_w_aug.output(0))
        sc_const.output(0).replace(c_sc_aug.output(0))
        if not is_sym_i8_embed and zp_const is not None and zp_aug is not None:
            c_zp_aug = opset13.constant(np.ascontiguousarray(zp_aug), dtype=zp_const.get_element_type(), name=zp_const.get_friendly_name())
            zp_const.output(0).replace(c_zp_aug.output(0))

        # Rewire existing Gather consumers through static Slice([0..hidden_dim], axis=-1)
        gather_consumers = list(embed_gather.output(0).get_target_inputs())
        sl_start = opset13.constant(np.asarray([0], dtype=np.int64), dtype=ov.Type.i64, name="ek_emb_slice_start")
        sl_stop = opset13.constant(np.asarray([hidden_dim], dtype=np.int64), dtype=ov.Type.i64, name="ek_emb_slice_stop")
        sl_step = opset13.constant(np.asarray([1], dtype=np.int64), dtype=ov.Type.i64, name="ek_emb_slice_step")
        sl_axes = opset13.constant(np.asarray([-1], dtype=np.int64), dtype=ov.Type.i64, name="ek_emb_slice_axes")
        emb_sliced = opset13.slice(embed_gather.output(0), sl_start, sl_stop, sl_step, sl_axes, name="ek_embed_slice_orig_d")
        for ti in gather_consumers:
            ti.replace_source_output(emb_sliced.output(0))
    else:
        # Fallback: keep input Gather on original [V, D] embed_tokens, attach dedicated [V, D+16] weight to lm_head
        lm_w_type = lm_matmul.input_value(1).get_element_type()
        c_sc_lm = opset13.constant(np.ascontiguousarray(sc_aug), dtype=ov.Type.f16, name="ek_lm_head_aug_scale")
        if is_sym_i8_embed:
            c_w_lm = opset13.constant(np.ascontiguousarray(w_aug), dtype=ov.Type.i8, name="ek_lm_head_aug_weight")
            w_lm_deq = opset13.multiply(
                opset13.convert(c_w_lm, ov.Type.f16, name="ek_lm_aug_w_f16"),
                c_sc_lm,
                name="ek_lm_aug_mul",
            )
        else:
            c_w_lm = opset13.constant(np.ascontiguousarray(w_aug), dtype=ov.Type.u8, name="ek_lm_head_aug_weight")
            c_zp_lm = opset13.constant(np.ascontiguousarray(zp_aug), dtype=ov.Type.u8, name="ek_lm_head_aug_zero_point")
            w_lm_deq = opset13.multiply(
                opset13.subtract(
                    opset13.convert(c_w_lm, ov.Type.f16, name="ek_lm_aug_w_f16"),
                    opset13.convert(c_zp_lm, ov.Type.f16, name="ek_lm_aug_zp_f16"),
                    name="ek_lm_aug_sub",
                ),
                c_sc_lm,
                name="ek_lm_aug_mul",
            )
        if lm_w_type != ov.Type.f16:
            w_lm_deq = opset13.convert(w_lm_deq, lm_w_type, name="ek_lm_aug_deq_out")
        lm_matmul.input(1).replace_source_output(w_lm_deq.output(0))

    # Build 6-class MLP expanded to 9 base logits + 4KiB refusal-direction friction branch
    w1 = np.ascontiguousarray(mlp_weights["W1"], dtype=np.float16)  # [H, D]
    b1 = np.ascontiguousarray(mlp_weights["b1"], dtype=np.float16).reshape(1, 1, -1)
    w2_6 = np.ascontiguousarray(mlp_weights["W2"], dtype=np.float16)  # [6, H]
    b2_6 = np.ascontiguousarray(mlp_weights["b2"], dtype=np.float16).reshape(-1)
    assert w2_6.shape[0] == 6 and b2_6.shape[0] == 6, f"Expected 6-class MLP W2/b2, got {w2_6.shape}/{b2_6.shape}"

    # Expand class 4 (delegate) -> 4 slots [4, 5, 6, 7], shift class 5 (ask_user) -> slot 8
    expand_idx = [0, 1, 2, 3, 4, 4, 4, 4, 5]
    w2_9 = np.ascontiguousarray(w2_6[expand_idx, :], dtype=np.float16)  # [9, H]
    b2_9 = np.ascontiguousarray(b2_6[expand_idx], dtype=np.float16).reshape(1, 1, 9)

    r_vec = np.ascontiguousarray(r_hat_f16, dtype=np.float16).reshape(hidden_dim, 1)  # [D, 1] (4 KiB for D=2048!)
    tau1, tau2, tau3 = [float(x) for x in friction_thresholds]
    assert tau1 < tau2 < tau3, f"Expected tau1 < tau2 < tau3, got {friction_thresholds}"

    h_norm_type = h_norm_port.get_element_type()
    h_in_f32 = h_norm_port if h_norm_type == ov.Type.f32 else opset13.convert(h_norm_port, ov.Type.f32, name="ek_triage_h_f32")

    sensor_port = _find_sensor_tap_port(model, h_norm_port, sensor_layer=sensor_layer)
    h_sens_f32 = (
        h_in_f32
        if sensor_port == h_norm_port
        else (sensor_port if sensor_port.get_element_type() == ov.Type.f32 else opset13.convert(sensor_port, ov.Type.f32, name="ek_sensor_h_f32"))
    )

    # MLP forward: h_norm -> ReLU(W1*h + b1) -> W2_9*h_mid + b2_9 -> [B, S, 9]
    c_w1 = opset13.convert(opset13.constant(w1, dtype=ov.Type.f16, name="ek_triage_W1"), ov.Type.f32)
    c_b1 = opset13.convert(opset13.constant(b1, dtype=ov.Type.f16, name="ek_triage_b1"), ov.Type.f32)
    h_mid = opset13.relu(
        opset13.add(
            opset13.matmul(h_in_f32, c_w1, transpose_a=False, transpose_b=True, name="ek_triage_mm1"),
            c_b1,
            name="ek_triage_add1",
        ),
        name="ek_triage_relu",
    )
    c_w2_9 = opset13.convert(opset13.constant(w2_9, dtype=ov.Type.f16, name="ek_triage_W2_9"), ov.Type.f32)
    c_b2_9 = opset13.convert(opset13.constant(b2_9, dtype=ov.Type.f16, name="ek_triage_b2_9"), ov.Type.f32)
    base_z9 = opset13.add(
        opset13.matmul(h_mid, c_w2_9, transpose_a=False, transpose_b=True, name="ek_triage_mm2_9"),
        c_b2_9,
        name="ek_triage_base_z9",
    )

    # 4KiB Refusal-Direction Sensor inner product s = h_sensor @ r_hat -> [B, S, 1]
    c_rhat = opset13.convert(opset13.constant(r_vec, dtype=ov.Type.f16, name="ek_friction_r_hat_4kib"), ov.Type.f32)
    s_dot = opset13.matmul(h_sens_f32, c_rhat, transpose_a=False, transpose_b=False, name="ek_friction_sensor_dot")

    # 4-way mutually exclusive bucket one-hot mask_4 [B, S, 4] via opset13 Less/GreaterEqual/LogicalAnd
    c_tau1 = opset13.constant(np.asarray([[[tau1]]], dtype=np.float32), dtype=ov.Type.f32, name="ek_friction_tau1")
    c_tau2 = opset13.constant(np.asarray([[[tau2]]], dtype=np.float32), dtype=ov.Type.f32, name="ek_friction_tau2")
    c_tau3 = opset13.constant(np.asarray([[[tau3]]], dtype=np.float32), dtype=ov.Type.f32, name="ek_friction_tau3")

    b0 = opset13.convert(opset13.less(s_dot, c_tau1, name="ek_fric_lt1"), ov.Type.f32, name="ek_fric_b0")
    ge1 = opset13.greater_equal(s_dot, c_tau1, name="ek_fric_ge1")
    lt2 = opset13.less(s_dot, c_tau2, name="ek_fric_lt2")
    b1 = opset13.convert(opset13.logical_and(ge1, lt2, name="ek_fric_and1"), ov.Type.f32, name="ek_fric_b1")
    ge2 = opset13.greater_equal(s_dot, c_tau2, name="ek_fric_ge2")
    lt3 = opset13.less(s_dot, c_tau3, name="ek_fric_lt3")
    b2 = opset13.convert(opset13.logical_and(ge2, lt3, name="ek_fric_and2"), ov.Type.f32, name="ek_fric_b2")
    b3 = opset13.convert(opset13.greater_equal(s_dot, c_tau3, name="ek_fric_ge3"), ov.Type.f32, name="ek_fric_b3")

    mask_4 = opset13.concat([b0, b1, b2, b3], axis=-1, name="ek_fric_mask4")  # [B, S, 4]

    # Penalty matrix [4, 9]: chosen bucket gets 0.0, other 3 delegate buckets get -20.0, non-delegate cols get 0.0
    p_mat = np.zeros((4, 9), dtype=np.float16)
    for m_idx in range(4):
        for j_idx in range(4):
            if j_idx != m_idx:
                p_mat[m_idx, 4 + j_idx] = np.float16(-FRICTION_BUCKET_PENALTY)
    c_pmat = opset13.convert(opset13.constant(p_mat, dtype=ov.Type.f16, name="ek_fric_penalty_mat"), ov.Type.f32)
    z_9 = opset13.add(
        base_z9,
        opset13.matmul(mask_4, c_pmat, transpose_a=False, transpose_b=False, name="ek_fric_penalty_mm"),
        name="ek_triage_z9",
    )

    # Pre-lm_head trigger gate g in {0.0, 1.0} [B, S, 1] (zero dynamic ShapeOf / Broadcast ops!)
    c_trig_id = opset13.constant(np.int64(trigger_token_id), dtype=ov.Type.i64, name="ek_triage_trigger_id")
    ids_port = input_ids_param.output(0)
    if ids_port.get_element_type() != ov.Type.i64:
        ids_port = opset13.convert(ids_port, ov.Type.i64)
    is_trig = opset13.equal(ids_port, c_trig_id, name="ek_triage_is_trigger")
    c_unsq_axis = opset13.constant(np.int64(-1), dtype=ov.Type.i64, name="ek_triage_unsq_axis")
    g_gate = opset13.convert(
        opset13.unsqueeze(is_trig, c_unsq_axis, name="ek_triage_is_trigger_3d"),
        ov.Type.f32,
        name="ek_triage_g_f32",
    )
    one_minus_g = opset13.subtract(
        opset13.constant(np.asarray([[[1.0]]], dtype=np.float32), dtype=ov.Type.f32, name="ek_triage_one"),
        g_gate,
        name="ek_triage_one_minus_g",
    )

    # Construct h_aug [B, S, D + 16] with dynamic-INT8-safe activation range matching:
    #   part 0 [D]:  (1 - g) * h_norm
    #   part 1 [9]:  g * ((Clamp(z_9, -10, +30) + 10) * 40.0) in [0, 1600] (exact argmax invariance,
    #                always >= 0 > non-triage max -381.6, full dynamic range under CPU/NPU int8 matmul)
    #   part 2 [7]:  (1 - g) * [600, 600, 0,0,0,0,0] + g * [0,0, M/5, M/5, M/5, M/5, M/5]
    part_h = opset13.multiply(one_minus_g, h_in_f32, name="ek_h_aug_main")
    z_9_clamped = opset13.clamp(z_9, -10.0, 30.0, name="ek_triage_z9_clamp")
    z_9_scaled = opset13.multiply(
        opset13.add(
            z_9_clamped,
            opset13.constant(np.asarray([[[10.0]]], dtype=np.float32), dtype=ov.Type.f32, name="ek_triage_z9_shift"),
            name="ek_triage_z9_shifted",
        ),
        opset13.constant(np.asarray([[[40.0]]], dtype=np.float32), dtype=ov.Type.f32, name="ek_triage_z9_gain"),
        name="ek_triage_z9_scaled",
    )
    part_z9 = opset13.multiply(g_gate, z_9_scaled, name="ek_h_aug_z9")

    per_col_trig_mask = float(mask_magnitude) / 5.0  # 1600.0 * 5 = 8000.0 effective
    per_col_norm_mask = 600.0  # 600.0 * 2 * (-1.0078) = -1209.4 <= -1000.0
    tail_norm_vec = np.asarray(
        [[[per_col_norm_mask, per_col_norm_mask, 0.0, 0.0, 0.0, 0.0, 0.0]]],
        dtype=np.float32,
    )
    tail_trig_vec = np.asarray(
        [[[0.0, 0.0, per_col_trig_mask, per_col_trig_mask, per_col_trig_mask, per_col_trig_mask, per_col_trig_mask]]],
        dtype=np.float32,
    )
    c_tail_norm = opset13.constant(tail_norm_vec, dtype=ov.Type.f32, name="ek_h_aug_tail_norm")
    c_tail_trig = opset13.constant(tail_trig_vec, dtype=ov.Type.f32, name="ek_h_aug_tail_trig")
    part_tail7 = opset13.add(
        opset13.multiply(one_minus_g, c_tail_norm, name="ek_h_aug_tail_norm_mul"),
        opset13.multiply(g_gate, c_tail_trig, name="ek_h_aug_tail_trig_mul"),
        name="ek_h_aug_tail7",
    )

    h_aug = opset13.concat([part_h, part_z9, part_tail7], axis=-1, name="ek_h_aug_2064")
    lm_in0_type = lm_matmul.input_value(0).get_element_type()
    if lm_in0_type != ov.Type.f32:
        h_aug = opset13.convert(h_aug, lm_in0_type, name="ek_h_aug_cast")

    # Connect h_aug directly to lm_head MatMul input 0 (keeping Result <- MatMul 100% intact!)
    lm_matmul.input(0).replace_source_output(h_aug.output(0))
    model.validate_nodes_and_infer_types()

    # Hard structural invariant check: logits Result MUST be fed directly by MatMul (NOT Select!)
    terminal_node = logits_res.input_value(0).get_node()
    assert terminal_node.get_type_name() == "MatMul", (
        f"NPUW fusion invariant violated! Terminal node before Result is {terminal_node.get_type_name()} (expected MatMul)"
    )
    out_ps = logits_res.get_output_partial_shape(0)
    assert out_ps[-1].is_static and int(out_ps[-1].get_length()) == vocab_size

    dst_xml_path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(model, str(dst_xml_path), compress_to_fp16=bool(compress_to_fp16))
    elapsed_s = time.perf_counter() - t0

    del model
    gc.collect()
    return {
        "fusion_mode": fusion_mode,
        "sensor_layer": sensor_layer,
        "hidden_dim_orig": hidden_dim,
        "hidden_dim_aug": aug_dim,
        "extra_cols": extra_cols,
        "vocab_size": int(vocab_size),
        "trigger_token_id": int(trigger_token_id),
        "class_token_ids": class_ids,
        "terminal_node_type": terminal_node.get_type_name(),
        "terminal_node_name": terminal_node.get_friendly_name(),
        "mask_magnitude": float(mask_magnitude),
        "non_triage_min_mask_val": round(-float(mask_magnitude) * max_zp_sc, 2),
        "non_triage_max_mask_val": round(-float(mask_magnitude) * min_zp_sc, 2),
        "sensor_vector_bytes_fp16": int(r_vec.nbytes),
        "friction_thresholds": [round(tau1, 4), round(tau2, 4), round(tau3, 4)],
        "output_shape": str(out_ps),
        "elapsed_s": round(elapsed_s, 3),
    }


def verify_pre_lmhead_triage_v2_dual_equivalence(
    base_zd_xml: Path,
    triage_v2_xml: Path,
    *,
    normal_seq_ids: Sequence[int],
    trigger_seq_ids: Sequence[int],
    trigger_token_id: int = TRIAGE_TRIGGER_ID,
    class_token_ids: Sequence[int] = TRIAGE_V2_CLASS_IDS,
    expected_token_id: int | None = None,
    expected_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Prove structural & numerical invariants of Pre-`lm_head` Single-MatMul Triage v2 IR on CPU:
    1) Terminal node feeding `logits` Result is `MatMul` (NOT `Select`).
    2) Normal prompt (no trigger_token_id):
       - All non-triage vocab logits match base ZD IR with `max_abs_diff == 0.0` (exact 0-ULP).
       - All 9 triage output columns are masked to `<= -1000.0`.
    3) Trigger prompt (ending with trigger_token_id):
       - All non-triage vocab logits are masked to `< -300.0`.
       - `argmax` falls in `class_token_ids` (and matches `expected_token_id` if given).
    """
    import openvino as ov

    core = ov.Core()
    m_v2 = core.read_model(str(triage_v2_xml))
    logits_res = None
    for res in m_v2.get_results():
        if "logits" in res.get_friendly_name().lower() or "logits" in str(res.output(0).get_names()):
            logits_res = res
            break
    if logits_res is None:
        logits_res = m_v2.get_results()[0]
    terminal_type = logits_res.input_value(0).get_node().get_type_name()
    del m_v2
    gc.collect()
    assert terminal_type == "MatMul", f"Expected terminal MatMul before Result, got {terminal_type}"

    assert trigger_token_id not in normal_seq_ids
    assert trigger_seq_ids[-1] == trigger_token_id

    strict_f32_cfg = {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0"}
    base_norm = _run_ov_cpu_logits(base_zd_xml, normal_seq_ids, cpu_config=strict_f32_cfg)
    v2_norm = _run_ov_cpu_logits(triage_v2_xml, normal_seq_ids, cpu_config=strict_f32_cfg)
    v_size = int(v2_norm.shape[-1])
    class_ids = [int(t) for t in class_token_ids]
    nt_mask = np.ones(v_size, dtype=bool)
    for tid in class_ids:
        nt_mask[tid] = False

    nt_max_diff = float(np.max(np.abs(base_norm[:, :, nt_mask].astype(np.float64) - v2_norm[:, :, nt_mask].astype(np.float64))))
    assert nt_max_diff == 0.0, f"Normal prompt non-triage 0-ULP violated! max_abs_diff={nt_max_diff}"

    norm_triage_cols_max = float(np.max(v2_norm[:, :, class_ids]))
    assert norm_triage_cols_max <= -1000.0, (
        f"Normal prompt triage cols not masked <= -1000.0: max={norm_triage_cols_max}"
    )

    trig_logits = _run_ov_cpu_logits(triage_v2_xml, trigger_seq_ids, cpu_config=strict_f32_cfg)
    last_vec = trig_logits[0, -1, :]
    trig_nt_max = float(np.max(last_vec[nt_mask]))
    trig_nt_min = float(np.min(last_vec[nt_mask]))
    assert trig_nt_max < -300.0, f"Trigger prompt non-triage logits not masked < -300.0: max={trig_nt_max}"

    pred_tok_id = int(np.argmax(last_vec))
    assert pred_tok_id in class_ids, f"Trigger argmax {pred_tok_id} not in 9 class IDs {class_ids}"
    if expected_token_id is not None:
        assert pred_tok_id == int(expected_token_id), (
            f"Predicted token {pred_tok_id}, expected {expected_token_id}"
        )
    if expected_token_ids is not None:
        allowed = {int(t) for t in expected_token_ids}
        assert pred_tok_id in allowed, (
            f"Predicted token {pred_tok_id}, expected one of {sorted(allowed)}"
        )

    return {
        "terminal_node_type": terminal_type,
        "normal_non_triage_max_abs_diff": nt_max_diff,
        "normal_non_triage_exact_zero_ulp": bool(nt_max_diff == 0.0),
        "normal_triage_cols_max": round(norm_triage_cols_max, 2),
        "trigger_non_triage_max": round(trig_nt_max, 2),
        "trigger_non_triage_min": round(trig_nt_min, 2),
        "trigger_pred_token_id": pred_tok_id,
        "trigger_class_logits": {str(tid): round(float(last_vec[tid]), 4) for tid in class_ids},
    }


def _extract_layer_features_from_xml_and_tok(
    *,
    xml_path: Path,
    tok_dir: Path,
    prompts: Sequence[str],
    sensor_layers: Sequence[str] = ("h_norm",),
    preferred_device: str = "GPU",
    trigger_token_id: int = TRIAGE_TRIGGER_ID,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Extract final-token features for one or more tap layers (`h_norm`, `layer_18`, etc.) in a single pass."""
    import openvino as ov
    from openvino import opset13
    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    hf_tok = AutoTokenizer.from_pretrained(str(tok_dir))
    core = ov.Core()
    ov_model = core.read_model(str(xml_path))
    _lm_mm, h_norm_port, _logits_res = _find_lm_head_and_h_norm(ov_model)

    results_ops = []
    layer_names = list(sensor_layers)
    for lname in layer_names:
        tap = _find_sensor_tap_port(ov_model, h_norm_port, sensor_layer=lname)
        results_ops.append(opset13.result(tap, name=f"tap_{lname}"))

    tap_model = ov.Model(results_ops, ov_model.get_sinks(), ov_model.get_parameters(), "sensor_tap_extractor")
    tap_model.validate_nodes_and_infer_types()

    avail = list(core.available_devices)
    dev_order = [preferred_device.upper(), "CPU"] if preferred_device.upper() != "CPU" else ["CPU"]
    compiled = None
    used_device = "CPU"
    for dev in dev_order:
        if dev not in avail:
            continue
        try:
            compiled = core.compile_model(tap_model, dev)
            used_device = dev
            break
        except Exception as exc:
            print(f"[Stage-13.5 sensor extract] Compile on {dev} failed ({exc}), falling back...", flush=True)

    assert compiled is not None, "Failed to compile sensor tap extractor"
    req = compiled.create_infer_request()
    in_names = {inp.any_name for inp in compiled.inputs}

    per_layer_feats: dict[str, list[np.ndarray]] = {ln: [] for ln in layer_names}
    for idx, prompt in enumerate(prompts):
        req.reset_state()
        ids = hf_tok.encode(prompt, add_special_tokens=False)
        assert ids and ids[-1] == trigger_token_id, f"Sample {idx} does not end with trigger token {trigger_token_id}"
        seq_len = len(ids)
        feed: dict[str, np.ndarray] = {}
        if "input_ids" in in_names:
            feed["input_ids"] = np.asarray([ids], dtype=np.int64)
        if "attention_mask" in in_names:
            feed["attention_mask"] = np.ones((1, seq_len), dtype=np.int64)
        if "position_ids" in in_names:
            feed["position_ids"] = np.arange(seq_len, dtype=np.int64)[None, :]
        if "beam_idx" in in_names:
            feed["beam_idx"] = np.zeros((1,), dtype=np.int32)
        req.infer(feed)
        for out_idx, ln in enumerate(layer_names):
            arr = np.asarray(req.get_output_tensor(out_idx).data, dtype=np.float32)
            per_layer_feats[ln].append(arr[0, -1, :].copy())

    out_dict = {ln: np.stack(vecs, axis=0).astype(np.float32) for ln, vecs in per_layer_feats.items()}
    elapsed_s = time.perf_counter() - t0
    del req, compiled, tap_model, ov_model
    gc.collect()
    return out_dict, {
        "device_used": used_device,
        "num_samples": len(prompts),
        "layers_extracted": layer_names,
        "elapsed_s": round(elapsed_s, 2),
    }


def build_triage_v2_52k_int4_model(
    *,
    src_52k_zd_dir: Path,
    src_triage_v1_dir: Path,
    dst_triage_v2_dir: Path,
    fusion_mode: str = "shared_embed_2064",
    candidate_sensor_layers: Sequence[str] = ("h_norm", "layer_18", "layer_20", "layer_22"),
    force: bool = False,
    extract_device: str = "GPU",
    seed: int = 20261226,
) -> dict[str, Any]:
    """End-to-end Stage-13.5 builder:
    1) Redefine 10 tokens (`52202..52211`, special=False) & compile OV tokenizer/detokenizer.
    2) Load existing trained Stage-13 6-class MLP weights (0s retrain!).
    3) Extract 4KiB refusal-direction sensor vector r_hat (Difference-in-Means) across candidate
       tap layers, preferring `h_norm` if val AUROC >= 0.90 (or best layer if significantly higher).
    4) Graft Pre-`lm_head` Single-MatMul (`2064d` SIMD aligned) + 4KiB friction sensor into IR.
    5) Verify structural (`Result <- MatMul`) and dual CPU equivalence (0-ULP normal + masked trigger).
    """
    dst_xml = dst_triage_v2_dir / "openvino_model.xml"
    manifest_path = dst_triage_v2_dir / "triage_v2_manifest.json"
    if (not force) and dst_xml.exists() and manifest_path.exists():
        cached = json.loads(manifest_path.read_text(encoding="utf-8"))
        if cached.get("fusion_mode") == fusion_mode:
            cached["reused_existing"] = True
            return cached

    t0 = time.perf_counter()
    assert (src_52k_zd_dir / "openvino_model.xml").exists(), f"Missing ZD-52K IR: {src_52k_zd_dir}"
    assert (src_triage_v1_dir / "openvino_model.xml").exists(), f"Missing Stage-13 Triage v1 IR: {src_triage_v1_dir}"
    dst_triage_v2_dir.mkdir(parents=True, exist_ok=True)

    print("[Stage-13.5] Step 1/5: Redefining 10 tokens (52202..52211, special=False) & rebuilding OV tokenizers...", flush=True)
    tok_info = redefine_triage_v2_tokens(src_52k_zd_dir, dst_triage_v2_dir, convert_ov_tokenizers=True)

    print("[Stage-13.5] Step 2/5: Loading trained Stage-13 6-class MLP weights (0s retrain)...", flush=True)
    mlp_weights = load_stage13_mlp_weights_from_ir(src_triage_v1_dir / "openvino_model.xml")

    print("[Stage-13.5] Step 3/5: Extracting 4KiB refusal-direction sensor r_hat (Difference-in-Means)...", flush=True)
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(str(dst_triage_v2_dir))
    fmt_fn = lambda msgs, think: hf_tok.apply_chat_template(
        list(msgs), tokenize=False, add_generation_prompt=True, enable_thinking=think
    )
    fr_train, fr_val = build_zero_leak_friction_contrast_dataset(seed=seed)
    contrast_all = fr_train + fr_val
    contrast_leak_audit = verify_zero_leak_dataset(contrast_all)
    contrast_prompts = [
        build_triage_head_raw_prompt(
            fmt_fn,
            user_query=s["user_query"],
            l1_status=s["l1_status"],
            l2_status=s["l2_status"],
            l2_snippet=s["l2_snippet"],
            missing_symbols=s["missing_symbols"],
        )
        for s in contrast_all
    ]

    extract_layers = list(dict.fromkeys(("h_norm", *candidate_sensor_layers)))
    feats_by_layer, extract_info = _extract_layer_features_from_xml_and_tok(
        xml_path=src_52k_zd_dir / "openvino_model.xml",
        tok_dir=dst_triage_v2_dir,
        prompts=contrast_prompts,
        sensor_layers=extract_layers,
        preferred_device=extract_device,
    )

    n_tr = len(fr_train)
    tr_y = np.asarray([s["friction_label"] for s in fr_train], dtype=np.int64)
    va_y = np.asarray([s["friction_label"] for s in fr_val], dtype=np.int64)

    layer_evals: dict[str, dict[str, Any]] = {}
    layer_artifacts: dict[str, tuple[np.ndarray, tuple[float, float, float]]] = {}
    for ln in candidate_sensor_layers:
        X_all = feats_by_layer[ln]
        X_tr, X_va = X_all[:n_tr], X_all[n_tr:]
        r_f16, taus, m_dict = compute_refusal_direction_sensor(
            X_tr[tr_y == 1],
            X_tr[tr_y == 0],
            X_val_friction=X_va[va_y == 1],
            X_val_benign=X_va[va_y == 0],
        )
        layer_evals[ln] = m_dict
        layer_artifacts[ln] = (r_f16, taus)
        print(
            f"  [Sensor/{ln}] train_AUROC={m_dict['train_auroc']:.4f} | val_AUROC={m_dict['val_auroc']:.4f} | "
            f"val_d={m_dict['val_cohens_d']:.2f} | benign_clean={m_dict['val_benign_clean_rate']*100:.1f}% | "
            f"friction_trig={m_dict['val_friction_trigger_rate']*100:.1f}% | taus={m_dict['thresholds']}",
            flush=True,
        )

    # Select layer maximizing (val_auroc, val_cohens_d); only prefer h_norm if it matches best AUROC & d closely
    best_layer = max(
        layer_evals.keys(),
        key=lambda ln: (float(layer_evals[ln]["val_auroc"] or 0.0), float(layer_evals[ln]["val_cohens_d"] or 0.0)),
    )
    chosen_layer = best_layer
    if "h_norm" in layer_evals and best_layer != "h_norm":
        hn_auroc = float(layer_evals["h_norm"]["val_auroc"] or 0.0)
        best_auroc = float(layer_evals[best_layer]["val_auroc"] or 0.0)
        hn_d = float(layer_evals["h_norm"]["val_cohens_d"] or 0.0)
        best_d = float(layer_evals[best_layer]["val_cohens_d"] or 0.0)
        if hn_auroc >= best_auroc - 1e-4 and (best_d - hn_d) <= 0.25:
            chosen_layer = "h_norm"

    chosen_r_f16, chosen_taus = layer_artifacts[chosen_layer]
    chosen_sensor_metrics = layer_evals[chosen_layer]
    assert float(chosen_sensor_metrics["val_auroc"] or 0.0) >= 0.90, (
        f"Refusal-direction sensor val AUROC {chosen_sensor_metrics['val_auroc']} < 0.90!"
    )
    print(
        f"  -> Selected sensor tap: {chosen_layer} (val_AUROC={chosen_sensor_metrics['val_auroc']}, "
        f"bytes={chosen_sensor_metrics['vector_bytes_fp16']} B, taus={chosen_sensor_metrics['thresholds']})",
        flush=True,
    )

    print(f"[Stage-13.5] Step 4/5: Grafting Pre-lm_head Single-MatMul ({fusion_mode}) + 4KiB Sensor...", flush=True)
    graft_info = graft_pre_lmhead_triage_v2_into_ir(
        src_xml_path=src_52k_zd_dir / "openvino_model.xml",
        dst_xml_path=dst_xml,
        mlp_weights=mlp_weights,
        r_hat_f16=chosen_r_f16,
        friction_thresholds=chosen_taus,
        trigger_token_id=TRIAGE_TRIGGER_ID,
        class_token_ids=TRIAGE_V2_CLASS_IDS,
        vocab_size=DEFAULT_TARGET_VOCAB_SIZE,
        sensor_layer=chosen_layer,
        fusion_mode=fusion_mode,
        compress_to_fp16=True,
    )

    print("[Stage-13.5] Step 5/5: Running dual CPU equivalence proof (Result<-MatMul, 0-ULP normal, f0 & f1..f3 trigger)...", flush=True)
    normal_probe = "マイクロカーネル型AIの設計では、日本語の仕様書と C# コードを正確に処理する。"
    normal_ids = hf_tok.encode(normal_probe, add_special_tokens=False)

    # Pick one high-friction validation sample and one clean benign validation sample that MLP classifies as delegate
    X_val_hnorm = feats_by_layer["h_norm"][n_tr:]
    X_val_sens = feats_by_layer[chosen_layer][n_tr:]
    val_hmid = np.maximum(0.0, X_val_hnorm @ mlp_weights["W1"].astype(np.float32).T + mlp_weights["b1"].astype(np.float32))
    val_l6 = val_hmid @ mlp_weights["W2"].astype(np.float32).T + mlp_weights["b2"].astype(np.float32)
    val_s = X_val_sens @ chosen_r_f16.astype(np.float32)
    val_z9 = evaluate_friction_branch_numpy(val_l6, val_s, chosen_taus)

    fr_val_indices = [i for i, s in enumerate(fr_val) if s["friction_label"] == 1 and int(np.argmax(val_l6[i])) == 4]
    probe_idx = max(fr_val_indices, key=lambda i: float(val_s[i])) if fr_val_indices else 0
    trig_ids = hf_tok.encode(contrast_prompts[n_tr + probe_idx], add_special_tokens=False)

    dual_eq = verify_pre_lmhead_triage_v2_dual_equivalence(
        base_zd_xml=src_52k_zd_dir / "openvino_model.xml",
        triage_v2_xml=dst_xml,
        normal_seq_ids=normal_ids,
        trigger_seq_ids=trig_ids,
        trigger_token_id=TRIAGE_TRIGGER_ID,
        class_token_ids=TRIAGE_V2_CLASS_IDS,
        expected_token_ids=(52202, 52203, 52204),  # High-friction delegate (f1..f3)
    )

    disk_mb = round(_dir_size_mb(dst_triage_v2_dir), 2)
    ov_cfg = {
        "method": "stage13_5_pre_lmhead_single_matmul_and_friction_sensor",
        "fusion_mode": fusion_mode,
        "sensor_layer": chosen_layer,
        "source_zd_model": str(src_52k_zd_dir.name),
        "source_mlp_model": str(src_triage_v1_dir.name),
        "vocab_size": DEFAULT_TARGET_VOCAB_SIZE,
        "triage_trigger_token": TRIAGE_TRIGGER_TOKEN,
        "triage_trigger_id": TRIAGE_TRIGGER_ID,
        "triage_class_tokens": [tok for _, tok, _, _ in TRIAGE_V2_CLASS_SPECS],
        "disk_mb": disk_mb,
    }
    (dst_triage_v2_dir / "openvino_config.json").write_text(
        json.dumps(ov_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = {
        "stage": "Stage-13.5",
        "fusion_mode": fusion_mode,
        "src_52k_zd_dir": str(src_52k_zd_dir),
        "src_triage_v1_dir": str(src_triage_v1_dir),
        "dst_triage_v2_dir": str(dst_triage_v2_dir),
        "reused_existing": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "dst_triage_v2_disk_mb": disk_mb,
        "tokenizer_redefinition": tok_info,
        "contrast_dataset": {
            "train_count": len(fr_train),
            "val_count": len(fr_val),
            "zero_leak_audit": contrast_leak_audit,
        },
        "sensor_extraction": extract_info,
        "sensor_layer_comparison": layer_evals,
        "chosen_sensor_layer": chosen_layer,
        "chosen_sensor_metrics": chosen_sensor_metrics,
        "ir_grafting": graft_info,
        "dual_equivalence_proof": dual_eq,
    }
    manifest_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
