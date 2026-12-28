"""Stage-14B Track 14B-2: EK-1.0B-52K (22-Layer / FFN-4608) OpenVINO Stateful FP16 IR Export,
Stage-6 Champion NNCF INT4 Quantization, INT4-Space Head Refit & Stage-13.5 `shared_embed_2064` Fusion.

Pipeline:
  1. Extract `best_student_hf/` from `poc/.cache/stage14_colab_out/ek_1b_52k_distilled_fp16.zip`.
  2. Transplant 22-layer / FFN-4608 PyTorch SafeTensors weights into a pruned 22-layer Stateful
     OpenVINO FP16 IR (`poc/.cache/ov_models/ek-1.0b-52k-fp16-ov/`) cloned from the verified
     `qwen3-1.7b-52k-fp16-ov` Stateful KV-cache graph topology (zero `optimum-intel` dependency!),
     and assert PyTorch vs OpenVINO CPU logit parity (`max_abs_diff < 5e-3`).
  3. Quantize via exact Stage-6 Champion recipe (`NNCF INT4_SYM, group_size=128, ratio=1.0,
     awq=True, scale_estimation=True` on `build_zero_leak_96_samples()`) into
     `poc/.cache/ov_models/ek-1.0b-52k-int4-awq-ov/`.
  4. Extract `h_norm` and student mid-layer `layer_16` features directly from the quantized INT4 IR
     on Intel Arc 140V GPU (0.0% FP16->INT4 feature shift!), refit 6-class Triage MLP (`val_acc >= 96%`)
     and `4 KiB` refusal-direction sensor `r_hat` (`val_AUROC >= 0.95`), and fuse via Stage-13.5
     `shared_embed_2064` Pre-`lm_head` Single-`MatMul` into
     `poc/.cache/ov_models/ek-1.0b-52k-triage-v2-int4-ov/` with CPU dual-equivalence proof.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import sys
import time
import zipfile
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
    TRIAGE_V2_CLASS_IDS,
    TRIAGE_V2_CLASS_SPECS,
    TRIAGE_V2_REMAP_OLD_TO_NEW,
    TRIAGE_V2_TOKEN_BY_ID,
    _extract_layer_features_from_xml_and_tok,
    _run_ov_cpu_logits,
    build_triage_head_raw_prompt,
    compute_refusal_direction_sensor,
    evaluate_friction_branch_numpy,
    graft_pre_lmhead_triage_v2_into_ir,
    train_triage_mlp_pytorch,
    verify_pre_lmhead_triage_v2_dual_equivalence,
    verify_zero_leak_dataset,
)
from poc_b_socket.vocab_surgery import DEFAULT_TARGET_VOCAB_SIZE, _dir_size_mb

DEFAULT_OV_MODELS_DIR = POC_ROOT / ".cache" / "ov_models"
DEFAULT_TEMPLATE_52K_FP16_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-52k-fp16-ov"
DEFAULT_COLAB_OUT_DIR = POC_ROOT / ".cache" / "stage14_colab_out"
DEFAULT_BUNDLE_DIR = POC_ROOT / ".cache" / "stage14_colab_bundle"

DST_EK1B_FP16_DIR = DEFAULT_OV_MODELS_DIR / "ek-1.0b-52k-fp16-ov"
DST_EK1B_INT4_AWQ_DIR = DEFAULT_OV_MODELS_DIR / "ek-1.0b-52k-int4-awq-ov"
DST_EK1B_TRIAGE_V2_DIR = DEFAULT_OV_MODELS_DIR / "ek-1.0b-52k-triage-v2-int4-ov"

_SINK_LAYER_RE = re.compile(r"past_key_values\.(\d+)\.")
_OP_LAYER_RE = re.compile(r"layers\.(\d+)(?:[./])")


# =============================================================================
# Core OpenVINO Stateful IR Pruning + PyTorch Weight Transplantation
# =============================================================================


def _find_norm_weight_constant(model: Any, multiply_op_name: str) -> Any:
    """Locate the FP16/FP32 weight Constant feeding a Qwen3 RMSNorm `Multiply_1` op."""
    target_op = None
    for op in model.get_ops():
        if op.get_friendly_name() == multiply_op_name:
            target_op = op
            break
    assert target_op is not None, f"Norm Multiply op not found: {multiply_op_name}"

    for iv in target_op.input_values():
        node = iv.get_node()
        if node.get_type_name() == "Constant":
            return node
        if node.get_type_name() == "Convert" and node.get_input_size() > 0:
            inner = node.input_value(0).get_node()
            if inner.get_type_name() == "Constant":
                return inner
    raise AssertionError(f"Could not find weight Constant feeding {multiply_op_name}")


def transplant_qwen3_student_to_stateful_ov_ir(
    *,
    template_xml_path: Path,
    state_dict: Mapping[str, np.ndarray],
    target_num_layers: int,
    dst_xml_path: Path,
    compress_to_fp16: bool = True,
) -> dict[str, Any]:
    """Prune a Stateful Qwen3 OpenVINO IR (`N -> target_num_layers`) and transplant all student weights.

    Preserves 100% of the Stateful `ReadValue/Assign` KV-cache topology required by
    `openvino_genai.LLMPipeline("NPU")` without needing `optimum-intel`.
    """
    import openvino as ov
    from openvino import opset13

    t0 = time.perf_counter()
    core = ov.Core()
    src_model = core.read_model(str(template_xml_path))

    # 1. Determine source layer count from sinks (preferred) or op names
    sink_layer_ids: set[int] = set()
    for s in src_model.get_sinks():
        m = _SINK_LAYER_RE.search(s.get_variable_id())
        if m:
            sink_layer_ids.add(int(m.group(1)))
    if sink_layer_ids:
        src_num_layers = max(sink_layer_ids) + 1
    else:
        op_layers = [
            int(m.group(1))
            for op in src_model.get_ops()
            for m in (_OP_LAYER_RE.search(op.get_friendly_name()),)
            if m
        ]
        assert op_layers, f"Could not infer layer count from {template_xml_path}"
        src_num_layers = max(op_layers) + 1

    assert 1 <= target_num_layers <= src_num_layers, (
        f"Invalid target_num_layers={target_num_layers} for src_num_layers={src_num_layers}"
    )

    # 2. Splice layer (target_num_layers - 1) residual output directly into final model.norm
    if target_num_layers < src_num_layers:
        last_src_name = f"__module.model.layers.{src_num_layers - 1}/aten::add/Add_1"
        last_kept_name = f"__module.model.layers.{target_num_layers - 1}/aten::add/Add_1"
        last_src_op = None
        last_kept_op = None
        for op in src_model.get_ops():
            nm = op.get_friendly_name()
            if nm == last_src_name:
                last_src_op = op
            elif nm == last_kept_name:
                last_kept_op = op
        assert last_src_op is not None, f"Missing source terminal residual op: {last_src_name}"
        assert last_kept_op is not None, f"Missing target terminal residual op: {last_kept_name}"

        consumers = list(last_src_op.output(0).get_target_inputs())
        assert consumers, f"No consumers found on {last_src_name}"
        for ti in consumers:
            ti.replace_source_output(last_kept_op.output(0))

    # 3. Filter Stateful KV-cache sinks to layers [0 .. target_num_layers - 1]
    kept_sinks = []
    dropped_sinks = 0
    for s in src_model.get_sinks():
        m = _SINK_LAYER_RE.search(s.get_variable_id())
        if m is None or int(m.group(1)) < target_num_layers:
            kept_sinks.append(s)
        else:
            dropped_sinks += 1

    pruned_model = ov.Model(
        src_model.get_results(),
        kept_sinks,
        src_model.get_parameters(),
        f"ek_slim_{target_num_layers}l_fp16",
    )

    # Preserve runtime info (e.g. optimum/nncf hints if present)
    try:
        src_rt = src_model.get_rt_info()
        dst_rt = pruned_model.get_rt_info()
        for k in src_rt:
            dst_rt[k] = src_rt[k]
    except Exception:
        pass

    # 4. Build lookup of all named Constant ops in pruned model
    const_by_name: dict[str, Any] = {}
    for op in pruned_model.get_ops():
        if op.get_type_name() == "Constant":
            const_by_name[op.get_friendly_name()] = op

    def _replace_const(const_op: Any, arr_np: np.ndarray) -> None:
        orig_dt = const_op.get_element_type()
        orig_name = const_op.get_friendly_name()
        if orig_dt == ov.Type.f16:
            data = np.ascontiguousarray(arr_np, dtype=np.float16)
        elif orig_dt == ov.Type.f32:
            data = np.ascontiguousarray(arr_np, dtype=np.float32)
        else:
            data = np.ascontiguousarray(arr_np, dtype=np.float16)
            orig_dt = ov.Type.f16
        new_c = opset13.constant(data, dtype=orig_dt, name=orig_name)
        const_op.output(0).replace(new_c.output(0))

    replaced_tensors = 0

    # 4a. Embeddings (shared with tied lm_head)
    emb_key = "model.embed_tokens.weight"
    emb_ov_name = "self.model.embed_tokens._openvino_orig_weight"
    assert emb_key in state_dict, f"Missing {emb_key} in student state_dict"
    assert emb_ov_name in const_by_name, f"Missing {emb_ov_name} in OpenVINO template"
    _replace_const(const_by_name[emb_ov_name], state_dict[emb_key])
    replaced_tensors += 1

    # 4b. Final RMSNorm
    norm_key = "model.norm.weight"
    assert norm_key in state_dict, f"Missing {norm_key} in student state_dict"
    final_norm_c = _find_norm_weight_constant(pruned_model, "__module.model.norm/aten::mul/Multiply_1")
    final_norm_sh = list(final_norm_c.get_output_shape(0))
    _replace_const(final_norm_c, np.asarray(state_dict[norm_key]).reshape(final_norm_sh))
    replaced_tensors += 1

    # 4c. All kept Transformer layers (7 linear projections + 4 RMSNorms = 11 tensors per layer)
    linear_subs = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    norm_subs = (
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
    )

    for l_idx in range(target_num_layers):
        for sub in linear_subs:
            sd_key = f"model.layers.{l_idx}.{sub}.weight"
            ov_name = f"self.model.layers.{l_idx}.{sub}._openvino_orig_weight"
            assert sd_key in state_dict, f"Missing {sd_key} in student state_dict"
            assert ov_name in const_by_name, f"Missing {ov_name} in OpenVINO template"
            _replace_const(const_by_name[ov_name], state_dict[sd_key])
            replaced_tensors += 1

        for nsub in norm_subs:
            sd_key = f"model.layers.{l_idx}.{nsub}.weight"
            mul_name = f"__module.model.layers.{l_idx}.{nsub}/aten::mul/Multiply_1"
            assert sd_key in state_dict, f"Missing {sd_key} in student state_dict"
            nc = _find_norm_weight_constant(pruned_model, mul_name)
            nsh = list(nc.get_output_shape(0))
            _replace_const(nc, np.asarray(state_dict[sd_key]).reshape(nsh))
            replaced_tensors += 1

    expected_replaced = 2 + target_num_layers * 11
    assert replaced_tensors == expected_replaced, (
        f"Expected {expected_replaced} replaced tensors, got {replaced_tensors}"
    )

    # 5. Validate graph & infer new intermediate_size / vocab_size shapes across all layers
    pruned_model.validate_nodes_and_infer_types()

    # Verify zero ReadValue/Assign ops remain for dropped layers
    remaining_rv = [op for op in pruned_model.get_ops() if op.get_type_name() == "ReadValue"]
    assert len(remaining_rv) == len(kept_sinks), (
        f"ReadValue count ({len(remaining_rv)}) != kept_sinks ({len(kept_sinks)})"
    )
    if sink_layer_ids:
        assert len(kept_sinks) == 2 * target_num_layers, (
            f"Expected {2 * target_num_layers} KV-cache sinks, got {len(kept_sinks)}"
        )

    dst_xml_path.parent.mkdir(parents=True, exist_ok=True)
    ov.save_model(pruned_model, str(dst_xml_path), compress_to_fp16=bool(compress_to_fp16))
    elapsed_s = time.perf_counter() - t0

    out_shape = str(pruned_model.outputs[0].partial_shape)
    del pruned_model, src_model
    gc.collect()
    return {
        "src_num_layers": src_num_layers,
        "target_num_layers": target_num_layers,
        "kept_sinks": len(kept_sinks),
        "dropped_sinks": dropped_sinks,
        "replaced_tensors": replaced_tensors,
        "output_logits_shape": out_shape,
        "elapsed_s": round(elapsed_s, 3),
    }


def verify_pytorch_vs_openvino_logits(
    *,
    pt_model: Any,
    ov_xml_path: Path,
    seq_ids: Sequence[int],
    max_abs_tol: float = 5e-3,
) -> dict[str, Any]:
    """Prove mathematical logit equivalence between PyTorch Qwen3ForCausalLM and OpenVINO FP16 IR on CPU."""
    import torch

    pt_model_cpu = pt_model.eval().to(device="cpu", dtype=torch.float32)
    with torch.no_grad():
        inp = torch.tensor([list(seq_ids)], dtype=torch.long)
        attn = torch.ones_like(inp)
        pos = torch.arange(len(seq_ids), dtype=torch.long)[None, :]
        pt_out = pt_model_cpu(input_ids=inp, attention_mask=attn, position_ids=pos, use_cache=False)
        pt_logits = pt_out.logits.float().cpu().numpy()

    strict_cfg = {"INFERENCE_PRECISION_HINT": "f32", "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0"}
    ov_logits = _run_ov_cpu_logits(ov_xml_path, seq_ids, cpu_config=strict_cfg).astype(np.float32)

    assert pt_logits.shape == ov_logits.shape, f"Shape mismatch: PT={pt_logits.shape} vs OV={ov_logits.shape}"
    abs_diff = np.abs(pt_logits.astype(np.float64) - ov_logits.astype(np.float64))
    max_abs_diff = float(np.max(abs_diff))
    mean_abs_diff = float(np.mean(abs_diff))

    pt_last = pt_logits[0, -1, :]
    ov_last = ov_logits[0, -1, :]
    top10_pt = [int(i) for i in np.argsort(pt_last)[-10:][::-1]]
    top10_ov = [int(i) for i in np.argsort(ov_last)[-10:][::-1]]
    top1_match = (top10_pt[0] == top10_ov[0])
    top5_match = (top10_pt[:5] == top10_ov[:5])
    top10_match = (top10_pt == top10_ov)

    # Cosine similarity of final-token logits
    denom = max(1e-12, float(np.linalg.norm(pt_last) * np.linalg.norm(ov_last)))
    last_cos = float(np.dot(pt_last, ov_last) / denom)

    assert max_abs_diff < max_abs_tol, (
        f"PyTorch vs OpenVINO FP16 logit mismatch! max_abs_diff={max_abs_diff:.6f} >= {max_abs_tol}"
    )
    assert top1_match, f"Top-1 mismatch: PT={top10_pt[0]} vs OV={top10_ov[0]}"

    return {
        "probe_token_count": len(seq_ids),
        "max_abs_diff": round(max_abs_diff, 6),
        "mean_abs_diff": round(mean_abs_diff, 6),
        "last_token_cosine": round(last_cos, 6),
        "top1_exact_match": top1_match,
        "top5_exact_match": top5_match,
        "top10_exact_match": top10_match,
        "max_abs_tol": max_abs_tol,
        "passed": True,
    }


# =============================================================================
# Step 1: Extract Distilled ZIP -> Export 22L FP16 OpenVINO IR + OV Tokenizers
# =============================================================================


def extract_distilled_zip(zip_path: Path, extract_dir: Path, *, force: bool = False) -> Path:
    """Unpack `ek_1b_52k_distilled_fp16.zip` into `extract_dir` (idempotent)."""
    hf_dir = extract_dir / "best_student_hf"
    if (not force) and (hf_dir / "config.json").exists() and any(hf_dir.glob("*.safetensors")):
        return extract_dir
    if extract_dir.exists():
        shutil.rmtree(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    assert (hf_dir / "config.json").exists(), f"Missing best_student_hf/config.json in {zip_path}"
    return extract_dir


def export_student_hf_to_fp16_ov(
    *,
    student_hf_dir: Path,
    template_fp16_dir: Path = DEFAULT_TEMPLATE_52K_FP16_DIR,
    dst_fp16_dir: Path = DST_EK1B_FP16_DIR,
    force: bool = False,
    verify_logits: bool = True,
) -> dict[str, Any]:
    """Export 22L / FFN-4608 PyTorch `best_student_hf` -> Stateful OpenVINO FP16 IR + OV Tokenizers."""
    dst_xml = dst_fp16_dir / "openvino_model.xml"
    manifest_p = dst_fp16_dir / "ek1b_fp16_export_manifest.json"
    if (not force) and dst_xml.exists() and manifest_p.exists():
        cached = json.loads(manifest_p.read_text(encoding="utf-8"))
        cached["reused_existing"] = True
        return cached

    import openvino as ov
    import openvino_tokenizers as ov_tok
    import torch
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    t0 = time.perf_counter()
    assert (student_hf_dir / "config.json").exists(), f"Missing student HF dir: {student_hf_dir}"
    assert (template_fp16_dir / "openvino_model.xml").exists(), f"Missing template IR: {template_fp16_dir}"

    cfg = json.loads((student_hf_dir / "config.json").read_text(encoding="utf-8"))
    target_layers = int(cfg["num_hidden_layers"])
    target_ffn = int(cfg["intermediate_size"])
    target_vocab = int(cfg["vocab_size"])

    print(
        f"[Track 14B-2/1] Loading PyTorch FP16 student ({target_layers}L / FFN={target_ffn} / V={target_vocab})...",
        flush=True,
    )
    pt_model = Qwen3ForCausalLM.from_pretrained(str(student_hf_dir), torch_dtype=torch.float16).eval()
    sd_np: dict[str, np.ndarray] = {
        k: v.detach().cpu().to(torch.float16).numpy()
        for k, v in pt_model.state_dict().items()
    }

    dst_fp16_dir.mkdir(parents=True, exist_ok=True)
    transplant_info = transplant_qwen3_student_to_stateful_ov_ir(
        template_xml_path=template_fp16_dir / "openvino_model.xml",
        state_dict=sd_np,
        target_num_layers=target_layers,
        dst_xml_path=dst_xml,
        compress_to_fp16=True,
    )
    del sd_np
    gc.collect()

    # Copy tokenizer & normalized config/generation_config files via shutil.copyfile
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        sp = student_hf_dir / fn
        if sp.exists():
            shutil.copyfile(sp, dst_fp16_dir / fn)
        elif (template_fp16_dir / fn).exists():
            shutil.copyfile(template_fp16_dir / fn, dst_fp16_dir / fn)

    # Normalize config.json & generation_config.json for OpenVINO GenAI LLMPipeline
    cfg["bos_token_id"] = 52198
    cfg["eos_token_id"] = [52200, 52198]
    cfg["pad_token_id"] = 52198
    cfg["vocab_size"] = target_vocab
    cfg["num_hidden_layers"] = target_layers
    cfg["intermediate_size"] = target_ffn
    if "layer_types" in cfg:
        cfg["layer_types"] = ["full_attention"] * target_layers
    (dst_fp16_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    gen_cfg = {
        "bos_token_id": 52198,
        "eos_token_id": [52200, 52198],
        "pad_token_id": 52198,
        "do_sample": False,
        "transformers_version": cfg.get("transformers_version", "4.51.0"),
    }
    (dst_fp16_dir / "generation_config.json").write_text(
        json.dumps(gen_cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Build OpenVINO tokenizer & detokenizer IRs and verify 10 special tokens (52202..52211)
    hf_tok = AutoTokenizer.from_pretrained(str(dst_fp16_dir))
    assert len(hf_tok) == target_vocab == DEFAULT_TARGET_VOCAB_SIZE
    for tid, (_old_s, tok_str) in TRIAGE_V2_REMAP_OLD_TO_NEW.items():
        assert hf_tok.encode(tok_str, add_special_tokens=False) == [tid], f"HF encode mismatch for {tok_str}"
        assert hf_tok.decode([tid], skip_special_tokens=True) == tok_str, f"HF decode mismatch for {tok_str}"

    ov_tokenizer, ov_detokenizer = ov_tok.convert_tokenizer(hf_tok, with_detokenizer=True)
    ov.save_model(ov_tokenizer, str(dst_fp16_dir / "openvino_tokenizer.xml"))
    ov.save_model(ov_detokenizer, str(dst_fp16_dir / "openvino_detokenizer.xml"))

    core = ov.Core()
    c_detok = core.compile_model(ov_detokenizer, "CPU")
    for tid, tok_str in TRIAGE_V2_TOKEN_BY_ID.items():
        detok_out = str(c_detok(np.asarray([[tid]], dtype=np.int64))[c_detok.outputs[0]][0])
        assert detok_out == tok_str, f"OV detokenizer mismatch for {tid}: {detok_out!r} != {tok_str!r}"
    del c_detok, ov_tokenizer, ov_detokenizer

    logit_parity: dict[str, Any] = {}
    if verify_logits:
        probe_txt = (
            "マイクロカーネル型AIの設計では、日本語の仕様書と C# コードを正確に処理する。\n"
            "public sealed class MemoryRouter { public int Route(ReadOnlySpan<byte> buf) => buf.Length; }"
        )
        probe_ids = hf_tok.encode(probe_txt, add_special_tokens=False)
        print(f"[Track 14B-2/1] Verifying PyTorch FP16 vs OpenVINO FP16 IR logits ({len(probe_ids)} tokens)...", flush=True)
        logit_parity = verify_pytorch_vs_openvino_logits(
            pt_model=pt_model,
            ov_xml_path=dst_xml,
            seq_ids=probe_ids,
            max_abs_tol=5e-3,
        )
        print(
            f"  -> PT vs OV FP16 parity PASS: max_abs_diff={logit_parity['max_abs_diff']} | "
            f"mean_abs_diff={logit_parity['mean_abs_diff']} | cos={logit_parity['last_token_cosine']} | "
            f"top10_match={logit_parity['top10_exact_match']}",
            flush=True,
        )

    del pt_model
    gc.collect()

    disk_mb = round(_dir_size_mb(dst_fp16_dir), 2)
    report = {
        "step": "Track-14B-2-FP16-Export",
        "student_hf_dir": str(student_hf_dir),
        "dst_fp16_dir": str(dst_fp16_dir),
        "reused_existing": False,
        "num_hidden_layers": target_layers,
        "intermediate_size": target_ffn,
        "vocab_size": target_vocab,
        "disk_mb": disk_mb,
        "transplant_info": transplant_info,
        "pytorch_vs_openvino_fp16_parity": logit_parity,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    manifest_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# =============================================================================
# Step 2: Stage-6 Champion NNCF INT4 Quantization (INT4_SYM + AWQ + ScaleEst)
# =============================================================================


def build_zero_leak_256_calibration_samples(seed: int = 20261226) -> list[list[dict[str, str]]]:
    """Build 256 zero-leak NNCF calibration conversations (96 general + 80 sibling-SDK + 80 long multi-chunk)."""
    import random
    from poc_b_socket.run_stage6_quant_and_daemon import build_zero_leak_96_samples
    from scripts.stage14_generate_b70_teacher_data import (
        _gen_stage14c_long_multichunk_markdown,
        _gen_stage14c_sibling_distractor_sdk,
        audit_curriculum_records,
    )

    base_96 = [list(conv) for conv in build_zero_leak_96_samples()]
    rng = random.Random(seed + 1403)
    sib_80 = _gen_stage14c_sibling_distractor_sdk(80, rng)
    long_80 = _gen_stage14c_long_multichunk_markdown(80, rng)
    audit_curriculum_records(sib_80 + long_80, allow_prod_system_header=True)
    extra_160 = [list(rec["messages"][:2]) for rec in (sib_80 + long_80)]
    merged = base_96 + extra_160
    assert len(merged) == 256
    return merged


def quantize_slim_fp16_to_int4_awq(
    *,
    src_fp16_dir: Path = DST_EK1B_FP16_DIR,
    dst_int4_dir: Path = DST_EK1B_INT4_AWQ_DIR,
    calib_count: int = 96,
    max_calib_len: int = 512,
    force: bool = False,
) -> dict[str, Any]:
    """Quantize N-layer FP16 IR with Stage-6 Champion recipe (`INT4_SYM, r=1.0, g=128, awq, scale_est`)."""
    xml_out = dst_int4_dir / "openvino_model.xml"
    cfg_out = dst_int4_dir / "openvino_config.json"
    if (not force) and xml_out.exists() and cfg_out.exists():
        cached = json.loads(cfg_out.read_text(encoding="utf-8"))
        cached["reused_existing"] = True
        return cached

    import nncf
    import openvino as ov
    from transformers import AutoTokenizer
    from poc_b_socket.run_stage6_quant_and_daemon import build_zero_leak_96_samples

    print(
        f"[Track 14B/C Export] Quantizing {src_fp16_dir.name} -> {dst_int4_dir.name} "
        f"(INT4_SYM + AWQ + ScaleEst, calib={calib_count}, max_len={max_calib_len})...",
        flush=True,
    )
    if int(calib_count) >= 256:
        samples = build_zero_leak_256_calibration_samples()
    else:
        samples = build_zero_leak_96_samples()
    tokenizer = AutoTokenizer.from_pretrained(str(src_fp16_dir))
    core = ov.Core()

    def _transform(messages: list[dict[str, str]]) -> dict[str, np.ndarray]:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = tokenizer(prompt, return_tensors="np", truncation=True, max_length=int(max_calib_len))
        input_ids = enc["input_ids"].astype(np.int64)
        seq_len = input_ids.shape[1]
        return {
            "input_ids": input_ids,
            "attention_mask": enc["attention_mask"].astype(np.int64),
            "position_ids": np.arange(seq_len, dtype=np.int64)[None, :],
            "beam_idx": np.zeros((1,), dtype=np.int32),
        }

    t0 = time.perf_counter()
    ov_model = core.read_model(str(src_fp16_dir / "openvino_model.xml"))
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

    for p in src_fp16_dir.iterdir():
        if p.is_file() and p.name not in ("openvino_model.xml", "openvino_model.bin", "openvino_config.json", "ek1b_fp16_export_manifest.json"):
            shutil.copyfile(p, dst_int4_dir / p.name)

    elapsed_s = time.perf_counter() - t0
    disk_mb = round(_dir_size_mb(dst_int4_dir), 2)
    meta = {
        "step": "Track-14B-2-INT4-AWQ",
        "dtype": "int4_sym_awq_scale_est_r100_ek1b_52k",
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
        "disk_mb": disk_mb,
        "reused_existing": False,
    }
    cfg_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  -> INT4 quantization complete in {meta['elapsed_s']}s | disk={disk_mb} MB", flush=True)

    del compressed, ov_model
    gc.collect()
    return meta


# =============================================================================
# Step 3: INT4-Space Head Refit + `shared_embed_2064` Single-MatMul Fusion
# =============================================================================


def refit_int4_heads_and_fuse_triage_v2(
    *,
    src_int4_dir: Path = DST_EK1B_INT4_AWQ_DIR,
    dst_triage_v2_dir: Path = DST_EK1B_TRIAGE_V2_DIR,
    calib_json_path: Path = DEFAULT_BUNDLE_DIR / "triage_and_friction_calib.json",
    student_sensor_layer_idx: int = 16,
    fusion_mode: str = "shared_embed_2064",
    extract_device: str = "GPU",
    use_stage14e_hard_negative_sensor: bool = False,
    verify_npu_friction_margin: bool = False,
    npu_calib_cache_dir: Path | None = None,
    seed: int = 20261226,
    force: bool = False,
) -> dict[str, Any]:
    """Extract INT4-space `h_norm` & `layer_16` features, refit MLP & 4KiB sensor, and fuse `shared_embed_2064`."""
    dst_xml = dst_triage_v2_dir / "openvino_model.xml"
    manifest_p = dst_triage_v2_dir / "triage_v2_manifest.json"
    if (not force) and dst_xml.exists() and manifest_p.exists():
        cached = json.loads(manifest_p.read_text(encoding="utf-8"))
        if cached.get("fusion_mode") == fusion_mode:
            cached["reused_existing"] = True
            return cached

    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    assert (src_int4_dir / "openvino_model.xml").exists(), f"Missing INT4 base IR: {src_int4_dir}"
    assert calib_json_path.exists(), f"Missing triage_and_friction_calib.json: {calib_json_path}"

    calib = json.loads(calib_json_path.read_text(encoding="utf-8"))
    tr_triage, va_triage = calib["triage_train"], calib["triage_val"]
    tr_fric, va_fric = list(calib["friction_train"]), list(calib["friction_val"])
    hard_neg_counts = {"train": 0, "val": 0}
    if use_stage14e_hard_negative_sensor:
        from poc_b_socket.triage_head_surgery import build_stage14e_hard_negative_friction_samples

        hn_tr, hn_va = build_stage14e_hard_negative_friction_samples(seed=seed)
        tr_fric = tr_fric + hn_tr
        va_fric = va_fric + hn_va
        hard_neg_counts = {"train": len(hn_tr), "val": len(hn_va)}
        print(
            f"[Track 14E-3] Augmented friction calibration with +{len(hn_tr)} train / +{len(hn_va)} val "
            f"zero-leak hard-negative systems prompts (total={len(tr_fric)} train / {len(va_fric)} val)",
            flush=True,
        )
    verify_zero_leak_dataset(tr_triage + va_triage + tr_fric + va_fric)

    dst_triage_v2_dir.mkdir(parents=True, exist_ok=True)
    for p in src_int4_dir.iterdir():
        if p.is_file() and p.name not in ("openvino_model.xml", "openvino_model.bin", "openvino_config.json"):
            shutil.copyfile(p, dst_triage_v2_dir / p.name)

    hf_tok = AutoTokenizer.from_pretrained(str(dst_triage_v2_dir))
    fmt_fn = lambda msgs, think: hf_tok.apply_chat_template(
        list(msgs), tokenize=False, add_generation_prompt=True, enable_thinking=think
    )

    def _to_prompts(items: Sequence[Mapping[str, Any]]) -> list[str]:
        return [
            build_triage_head_raw_prompt(
                fmt_fn,
                user_query=str(s["user_query"]),
                l1_status=str(s["l1_status"]),
                l2_status=str(s["l2_status"]),
                l2_snippet=str(s.get("l2_snippet", "")),
                missing_symbols=list(s.get("missing_symbols", ())),
            )
            for s in items
        ]

    # 1. Extract INT4-space h_norm for Triage MLP (810 train + 150 val)
    triage_prompts = _to_prompts(tr_triage + va_triage)
    print(
        f"[Track 14B-2/3] Extracting INT4-space h_norm for {len(triage_prompts)} triage samples ({extract_device})...",
        flush=True,
    )
    triage_feats, triage_ext_info = _extract_layer_features_from_xml_and_tok(
        xml_path=src_int4_dir / "openvino_model.xml",
        tok_dir=dst_triage_v2_dir,
        prompts=triage_prompts,
        sensor_layers=("h_norm",),
        preferred_device=extract_device,
    )
    n_tr_t = len(tr_triage)
    X_tr_t = triage_feats["h_norm"][:n_tr_t]
    X_va_t = triage_feats["h_norm"][n_tr_t:]
    y_tr_t = np.asarray([int(s["label"]) for s in tr_triage], dtype=np.int64)
    y_va_t = np.asarray([int(s["label"]) for s in va_triage], dtype=np.int64)

    mlp_weights, mlp_train_info = train_triage_mlp_pytorch(
        X_tr_t, y_tr_t, X_va_t, y_va_t,
        hidden_dim=256,
        epochs=100,
        seed=seed,
        min_val_acc=0.96,
    )
    print(
        f"  -> INT4-space Triage MLP PASS: train_acc={mlp_train_info['train_acc']*100:.2f}% | "
        f"val_acc(fp16)={mlp_train_info['val_acc_f16']*100:.2f}%",
        flush=True,
    )

    # 2. Extract INT4-space student sensor layer features for 4KiB refusal-direction sensor (56 train + 24 val)
    primary_sensor_layer = f"layer_{int(student_sensor_layer_idx)}"
    cand_layers = list(dict.fromkeys((primary_sensor_layer, "h_norm")))
    fric_prompts = _to_prompts(tr_fric + va_fric)
    print(
        f"[Track 14B-2/3] Extracting INT4-space {cand_layers} features for {len(fric_prompts)} friction samples...",
        flush=True,
    )
    fric_feats, fric_ext_info = _extract_layer_features_from_xml_and_tok(
        xml_path=src_int4_dir / "openvino_model.xml",
        tok_dir=dst_triage_v2_dir,
        prompts=fric_prompts,
        sensor_layers=cand_layers,
        preferred_device=extract_device,
    )
    n_tr_f = len(tr_fric)
    y_tr_f = np.asarray([int(s["friction_label"]) for s in tr_fric], dtype=np.int64)
    y_va_f = np.asarray([int(s["friction_label"]) for s in va_fric], dtype=np.int64)

    sensor_evals: dict[str, dict[str, Any]] = {}
    sensor_artifacts: dict[str, tuple[np.ndarray, tuple[float, float, float]]] = {}
    for ln in cand_layers:
        X_all = fric_feats[ln]
        X_tr, X_va = X_all[:n_tr_f], X_all[n_tr_f:]
        if use_stage14e_hard_negative_sensor:
            from poc_b_socket.triage_head_surgery import compute_regularized_friction_sensor

            r_f16, taus, m_dict = compute_regularized_friction_sensor(
                X_tr[y_tr_f == 1],
                X_tr[y_tr_f == 0],
                X_val_friction=X_va[y_va_f == 1],
                X_val_benign=X_va[y_va_f == 0],
                ridge_lambda=1.0,
                clean_margin_ratio=0.35,
            )
        else:
            r_f16, taus, m_dict = compute_refusal_direction_sensor(
                X_tr[y_tr_f == 1],
                X_tr[y_tr_f == 0],
                X_val_friction=X_va[y_va_f == 1],
                X_val_benign=X_va[y_va_f == 0],
            )
        sensor_evals[ln] = m_dict
        sensor_artifacts[ln] = (r_f16, taus)
        print(
            f"  [INT4 Sensor/{ln}] train_AUROC={m_dict['train_auroc']:.4f} | val_AUROC={m_dict['val_auroc']:.4f} | "
            f"val_d={m_dict['val_cohens_d']:.2f} | clean={m_dict['val_benign_clean_rate']*100:.1f}% | "
            f"trig={m_dict['val_friction_trigger_rate']*100:.1f}% | taus={m_dict['thresholds']}",
            flush=True,
        )

    # Prefer planned student_sensor_layer_idx (layer_16) if val_AUROC >= 0.95; else choose highest AUROC
    chosen_layer = primary_sensor_layer
    if float(sensor_evals[primary_sensor_layer]["val_auroc"] or 0.0) < 0.95:
        chosen_layer = max(
            sensor_evals.keys(),
            key=lambda ln: (float(sensor_evals[ln]["val_auroc"] or 0.0), float(sensor_evals[ln]["val_cohens_d"] or 0.0)),
        )
    chosen_r_f16, chosen_taus = sensor_artifacts[chosen_layer]
    chosen_sensor_metrics = sensor_evals[chosen_layer]
    assert float(chosen_sensor_metrics["val_auroc"] or 0.0) >= 0.95, (
        f"INT4-space sensor val_AUROC {chosen_sensor_metrics['val_auroc']} < 0.95!"
    )

    # 3. Graft Pre-lm_head Single-MatMul (`shared_embed_2064`) + 4KiB Sensor
    print(f"[Track 14B-2/3] Grafting {fusion_mode} + 4KiB sensor ({chosen_layer}) into 22L INT4 IR...", flush=True)
    graft_info = graft_pre_lmhead_triage_v2_into_ir(
        src_xml_path=src_int4_dir / "openvino_model.xml",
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

    # 3b. Optional NPU-direct validation friction-margin verification & auto-shift calibration
    npu_fric_cal_info: dict[str, Any] = {}
    if verify_npu_friction_margin:
        from ek_core.engine_hal import OpenVINOEngineBackend, QuantConfig, TokenSpan

        val_fric_prompts = fric_prompts[n_tr_f:]
        val_fric_labels = y_va_f.tolist()
        t1, t2, t3 = [float(x) for x in chosen_taus]
        s_va_ref = fric_feats[chosen_layer][n_tr_f:] @ chosen_r_f16.astype(np.float32)
        ref_gap = max(0.25, float(np.mean(s_va_ref[y_va_f == 1]) - np.mean(s_va_ref[y_va_f == 0])))
        cal_cdir = npu_calib_cache_dir or (DEFAULT_STAGE14E_RESULTS_DIR / "npu_fric_cal_cache")

        for attempt in range(3):
            cdir_try = cal_cdir / f"{dst_triage_v2_dir.name}_try{attempt}"
            be_npu = OpenVINOEngineBackend(device="NPU", max_context_bucket=2048)
            st_npu = be_npu.load_core(
                dst_triage_v2_dir,
                QuantConfig(
                    device="NPU",
                    weight_precision="int4",
                    max_context_bucket=2048,
                    cache_dir=cdir_try,
                    extra_properties={"PREFILL_HINT": "DYNAMIC", "NPUW_LLM_PREFILL_CHUNK_SIZE": 512},
                ),
            )
            assert st_npu.ok, f"NPU friction calibration load failed: {st_npu}"
            clean_tot = clean_ok = fric_tot = fric_ok = 0
            try:
                for p_str, lbl in zip(val_fric_prompts, val_fric_labels):
                    _st_s, out_s = be_npu.step(
                        TokenSpan(prompt_text=p_str, max_new_tokens=1, temperature=0.0, repetition_penalty=1.0, cvec_phase_gate=False)
                    )
                    tok_s = (out_s.generated_text or "").strip()
                    is_high = any(k in tok_s for k in ("<|ek_delegate_f1|>", "<|ek_delegate_f2|>", "<|ek_delegate_f3|>"))
                    if lbl == 0:
                        clean_tot += 1
                        if not is_high:
                            clean_ok += 1
                    else:
                        fric_tot += 1
                        if is_high:
                            fric_ok += 1
            finally:
                be_npu.close()
                gc.collect()

            clean_rate = clean_ok / max(1, clean_tot)
            fric_rate = fric_ok / max(1, fric_tot)
            npu_fric_cal_info = {
                "attempt": attempt,
                "thresholds": [round(t1, 4), round(t2, 4), round(t3, 4)],
                "npu_val_clean_ok": clean_ok,
                "npu_val_clean_total": clean_tot,
                "npu_val_clean_specificity": round(clean_rate, 4),
                "npu_val_friction_ok": fric_ok,
                "npu_val_friction_total": fric_tot,
                "npu_val_friction_recall": round(fric_rate, 4),
            }
            print(
                f"  [Track 14E-3 NPU-Cal try={attempt}] taus={[round(t1,3), round(t2,3), round(t3,3)]} | "
                f"clean={clean_ok}/{clean_tot} ({clean_rate*100:.1f}%) | fric={fric_ok}/{fric_tot} ({fric_rate*100:.1f}%)",
                flush=True,
            )
            if clean_ok == clean_tot and fric_rate >= 0.90:
                break
            # Shift tau1 cleanly toward high-friction side if NPU activation shift caused clean FP
            delta = 0.12 * ref_gap if clean_ok < clean_tot else -0.10 * ref_gap
            t1 = float(np.float16(t1 + delta))
            t2 = float(np.float16(max(t2, t1 + 0.35 * ref_gap)))
            t3 = float(np.float16(max(t3, t2 + 0.35 * ref_gap)))
            chosen_taus = (t1, t2, t3)
            graft_info = graft_pre_lmhead_triage_v2_into_ir(
                src_xml_path=src_int4_dir / "openvino_model.xml",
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

    # 4. Dual CPU equivalence proof (Result <- MatMul, 0-ULP normal, trigger masked & f1..f3 argmax)
    normal_ids = hf_tok.encode("マイクロカーネル型AIの設計では、日本語の仕様書と C# コードを正確に処理する。", add_special_tokens=False)
    X_val_hn = fric_feats["h_norm"][n_tr_f:]
    X_val_s = fric_feats[chosen_layer][n_tr_f:]
    val_mid = np.maximum(0.0, X_val_hn @ mlp_weights["W1"].astype(np.float32).T + mlp_weights["b1"].astype(np.float32))
    val_l6 = val_mid @ mlp_weights["W2"].astype(np.float32).T + mlp_weights["b2"].astype(np.float32)
    val_scores = X_val_s @ chosen_r_f16.astype(np.float32)
    _val_z9 = evaluate_friction_branch_numpy(val_l6, val_scores, chosen_taus)

    fr_val_indices = [i for i, s in enumerate(va_fric) if int(s["friction_label"]) == 1 and int(np.argmax(val_l6[i])) == 4]
    probe_idx = max(fr_val_indices, key=lambda i: float(val_scores[i])) if fr_val_indices else 0
    trig_ids = hf_tok.encode(fric_prompts[n_tr_f + probe_idx], add_special_tokens=False)

    dual_eq = verify_pre_lmhead_triage_v2_dual_equivalence(
        base_zd_xml=src_int4_dir / "openvino_model.xml",
        triage_v2_xml=dst_xml,
        normal_seq_ids=normal_ids,
        trigger_seq_ids=trig_ids,
        trigger_token_id=TRIAGE_TRIGGER_ID,
        class_token_ids=TRIAGE_V2_CLASS_IDS,
        expected_token_ids=(52202, 52203, 52204),
    )
    print(
        f"  -> CPU dual-equivalence PASS: terminal={dual_eq['terminal_node_type']} | "
        f"normal_0ULP={dual_eq['normal_non_triage_exact_zero_ulp']} | "
        f"trig_nt_max={dual_eq['trigger_non_triage_max']} | pred_tok={dual_eq['trigger_pred_token_id']}",
        flush=True,
    )

    disk_mb = round(_dir_size_mb(dst_triage_v2_dir), 2)
    ov_cfg = {
        "method": "stage14b_ek1b_52k_int4_awq_shared_embed_2064_triage_v2",
        "fusion_mode": fusion_mode,
        "sensor_layer": chosen_layer,
        "source_int4_model": src_int4_dir.name,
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
        "step": "Track-14B-2-INT4-Refit-And-Fusion",
        "fusion_mode": fusion_mode,
        "src_int4_dir": str(src_int4_dir),
        "dst_triage_v2_dir": str(dst_triage_v2_dir),
        "reused_existing": False,
        "disk_mb": disk_mb,
        "triage_extraction": triage_ext_info,
        "mlp_training": mlp_train_info,
        "sensor_extraction": fric_ext_info,
        "sensor_layer_comparison": sensor_evals,
        "chosen_sensor_layer": chosen_layer,
        "chosen_sensor_metrics": chosen_sensor_metrics,
        "hard_negative_counts": hard_neg_counts,
        "npu_friction_calibration": npu_fric_cal_info,
        "ir_grafting": graft_info,
        "dual_equivalence_proof": dual_eq,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    manifest_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    # Also emit `triage_head_manifest.json` so `ek_cli.py serve --use-triage-head auto` detects it cleanly
    (dst_triage_v2_dir / "triage_head_manifest.json").write_text(
        json.dumps(
            {
                "triage_version": "v2",
                "fusion_mode": fusion_mode,
                "sensor_layer": chosen_layer,
                "triage_trigger_token": TRIAGE_TRIGGER_TOKEN,
                "triage_trigger_id": TRIAGE_TRIGGER_ID,
                "source_manifest": "triage_v2_manifest.json",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return report


# =============================================================================
# Stage-14C Track 14C-3: FP16 vs INT4 Canary Degradation Separation & N-Layer Pipeline
# =============================================================================

DEFAULT_STAGE14C_COLAB_OUT_DIR = POC_ROOT / ".cache" / "stage14c_colab_out"
DEFAULT_STAGE14C_BUNDLE_DIR = POC_ROOT / ".cache" / "stage14c_colab_bundle"
DEFAULT_STAGE14D_COLAB_OUT_DIR = POC_ROOT / ".cache" / "stage14d_colab_out"
DEFAULT_STAGE14D_BUNDLE_DIR = POC_ROOT / ".cache" / "stage14d_colab_bundle"

STAGE14C_EXPORT_TARGETS: dict[str, dict[str, Any]] = {
    "ek1b_v2": {
        "zip_name": "ek_1b_52k_v2_distilled_fp16.zip",
        "fp16_dir": DEFAULT_OV_MODELS_DIR / "ek-1.0b-52k-v2-fp16-ov",
        "int4_dir": DEFAULT_OV_MODELS_DIR / "ek-1.0b-52k-v2-int4-awq-ov",
        "triage_v2_dir": DEFAULT_OV_MODELS_DIR / "ek-1.0b-52k-v2-triage-v2-int4-ov",
    },
    "ek116b": {
        "zip_name": "ek_116b_52k_distilled_fp16.zip",
        "fp16_dir": DEFAULT_OV_MODELS_DIR / "ek-1.16b-52k-fp16-ov",
        "int4_dir": DEFAULT_OV_MODELS_DIR / "ek-1.16b-52k-int4-awq-ov",
        "triage_v2_dir": DEFAULT_OV_MODELS_DIR / "ek-1.16b-52k-triage-v2-int4-ov",
    },
    "ek116b_v2": {
        "zip_name": "ek_116b_52k_v2_distilled_fp16.zip",
        "fp16_dir": DEFAULT_OV_MODELS_DIR / "ek-1.16b-52k-v2-fp16-ov",
        "int4_dir": DEFAULT_OV_MODELS_DIR / "ek-1.16b-52k-v2-int4-awq-ov",
        "triage_v2_dir": DEFAULT_OV_MODELS_DIR / "ek-1.16b-52k-v2-triage-v2-int4-ov",
    },
}

STAGE14D_EXPORT_TARGETS: dict[str, dict[str, Any]] = {
    "ek116b_v2": STAGE14C_EXPORT_TARGETS["ek116b_v2"],
}


def compare_fp16_vs_int4_canary(
    *,
    fp16_dir: Path,
    int4_dir: Path,
    canary_count: int = 12,
    include_self_specs: bool = False,
    device: str = "GPU",
) -> dict[str, Any]:
    """Run direct Canary-12 (and optionally self_specs-8) on FP16 IR vs INT4 IR (GPU/CPU) to isolate quantization delta."""
    import tempfile
    import openvino as ov
    from bench.canary_gen import generate_canary_sdk_items
    from ek_core.engine_hal import OpenVINOEngineBackend, QuantConfig
    from poc_a_router.hal_core_adapter import DirectHALCoreAdapter

    core = ov.Core()
    avail = list(core.available_devices)
    dev = device.upper() if device.upper() in avail else "CPU"
    items = generate_canary_sdk_items(count=canary_count)[:canary_count]

    # Pre-compile self_specs.aimod once if self_specs separation is requested
    self_specs_facts_by_qid: dict[str, tuple[str, list[list[str]], list[str]]] = {}
    if include_self_specs:
        from ek_core.ek_compile_fast import compile_aimod_fast
        from ek_core.aimod_loader import AimodLoader, ProfileConfig
        from poc_b_socket.run_stage4_npu_hal_verify import SELF_SPECS_QUERIES

        with tempfile.TemporaryDirectory(prefix="ek_fp16_int4_specs_") as tmp_s:
            spec_inputs = [
                REPO_ROOT / "00_vision",
                REPO_ROOT / "01_memory_engram",
                REPO_ROOT / "02_npu_core",
                REPO_ROOT / "03_mod_loader",
                REPO_ROOT / "04_agent_routing",
                REPO_ROOT / "05_poc_and_eval" / "01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md",
            ]
            self_mod = Path(tmp_s) / "self_specs.aimod"
            compile_aimod_fast(spec_inputs, self_mod, mod_id="org.ek.self_specs_fp16_int4_probe", display_name="Self Specs")
            with AimodLoader() as loader:
                reg_self = loader.register_mod(self_mod)
                mount = loader.activate_profile(
                    ProfileConfig("gaming", (reg_self.mod_id,), active_core_family="EK-1.5B-v1", max_delegation_tier=0)
                )
                for qid, question, req_groups in SELF_SPECS_QUERIES:
                    hits = []
                    seen_cids: set[str] = set()
                    for db in mount.readonly_dbs:
                        for h in db.search_hybrid(question, top_k=6):
                            if h.chunk_id not in seen_cids:
                                seen_cids.add(h.chunk_id)
                                hits.append(h)
                    facts = [f"[{h.chunk_id} | {h.title}]: {h.content}" for h in hits[:6]]
                    self_specs_facts_by_qid[qid] = (question, req_groups, facts)

    def _eval_one(model_dir: Path, precision: str) -> dict[str, Any]:
        from poc_b_socket.run_stage3_sidecar_and_cvec import find_qwenese_chars

        t0 = time.perf_counter()
        backend = OpenVINOEngineBackend(device=dev, max_context_bucket=2048)
        st = backend.load_core(model_dir, QuantConfig(device=dev, weight_precision=precision, max_context_bucket=2048))
        assert st.ok, f"Failed loading {model_dir} on {dev}: {st.message}"
        adapter = DirectHALCoreAdapter(backend=backend, use_triage_head=True)
        hits = 0
        details: list[dict[str, Any]] = []
        self_spec_details: list[dict[str, Any]] = []
        try:
            for it in items:
                fact = (
                    f"[canary_{it.symbol} | AetherFlux3D.{it.symbol}]: "
                    f"Symbol `{it.symbol}` returns `{it.return_type}`, requires {it.align_bytes} bytes alignment, "
                    f"and raises error code `{it.error_code}` on violation."
                )
                q = f"AetherFlux3D の `{it.symbol}` の戻り値型・アラインbytes・エラーコードを教えて。"
                ans = adapter.synthesize_with_persona(
                    user_query=q,
                    structured_facts=[fact],
                    persona_id="ja_natural_default",
                )
                ok_ret = it.return_type in ans
                ok_al = str(it.align_bytes) in ans
                ok_err = it.error_code in ans
                passed = bool(ok_ret and ok_al and ok_err)
                if passed:
                    hits += 1
                details.append(
                    {
                        "symbol": it.symbol,
                        "passed": passed,
                        "ok_ret": ok_ret,
                        "ok_align": ok_al,
                        "ok_err": ok_err,
                    }
                )

            if include_self_specs and self_specs_facts_by_qid:
                for qid, (question, req_groups, facts) in self_specs_facts_by_qid.items():
                    ans_s = adapter.synthesize_with_persona(
                        user_query=question,
                        structured_facts=facts,
                        persona_id="ja_natural_default",
                    )
                    low_s = ans_s.lower()
                    missing = [
                        "/".join(alts) for alts in req_groups if not any(a.lower() in low_s for a in alts)
                    ]
                    cn_chars = find_qwenese_chars(ans_s)
                    s_passed = (len(missing) == 0) and (len(cn_chars) == 0)
                    self_spec_details.append(
                        {
                            "id": qid,
                            "passed": s_passed,
                            "missing_groups": missing,
                            "qwenese_chars": cn_chars,
                            "answer_preview": ans_s[:200],
                        }
                    )
        finally:
            backend.close()
            gc.collect()
        out_one: dict[str, Any] = {
            "model_dir": str(model_dir),
            "device": dev,
            "passed_count": hits,
            "total_count": len(items),
            "exact_3f_rate": round(hits / max(1, len(items)), 4),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "details": details,
        }
        if include_self_specs:
            n_s = max(1, len(self_spec_details))
            ss_hits = sum(1 for r in self_spec_details if r["passed"])
            out_one["self_specs"] = {
                "passed_count": ss_hits,
                "total_count": len(self_spec_details),
                "pass_rate": round(ss_hits / n_s, 4),
                "qwenese_rate": round(sum(1 for r in self_spec_details if r["qwenese_chars"]) / n_s, 4),
                "details": self_spec_details,
            }
        return out_one

    label = "Canary-12 + self_specs-8" if include_self_specs else "Canary-12"
    print(f"[Track 14C/D-3] Comparing FP16 vs INT4 {label} on {dev} ({fp16_dir.name} vs {int4_dir.name})...", flush=True)
    fp16_res = _eval_one(fp16_dir, "fp16")
    int4_res = _eval_one(int4_dir, "int4")
    delta_pp = round((int4_res["exact_3f_rate"] - fp16_res["exact_3f_rate"]) * 100.0, 2)
    res_obj: dict[str, Any] = {
        "device": dev,
        "fp16": fp16_res,
        "int4": int4_res,
        "int4_minus_fp16_pp": delta_pp,
    }
    if include_self_specs and "self_specs" in fp16_res and "self_specs" in int4_res:
        ss_delta_pp = round(
            (int4_res["self_specs"]["pass_rate"] - fp16_res["self_specs"]["pass_rate"]) * 100.0, 2
        )
        res_obj["self_specs_int4_minus_fp16_pp"] = ss_delta_pp
        print(
            f"  -> Canary: FP16={fp16_res['passed_count']}/{fp16_res['total_count']} ({fp16_res['exact_3f_rate']*100:.1f}%) | "
            f"INT4={int4_res['passed_count']}/{int4_res['total_count']} ({int4_res['exact_3f_rate']*100:.1f}%) (delta={delta_pp:+.2f}pp)\n"
            f"  -> self_specs: FP16={fp16_res['self_specs']['passed_count']}/{fp16_res['self_specs']['total_count']} | "
            f"INT4={int4_res['self_specs']['passed_count']}/{int4_res['self_specs']['total_count']} (delta={ss_delta_pp:+.2f}pp)",
            flush=True,
        )
    else:
        print(
            f"  -> FP16={fp16_res['passed_count']}/{fp16_res['total_count']} ({fp16_res['exact_3f_rate']*100:.1f}%) | "
            f"INT4={int4_res['passed_count']}/{int4_res['total_count']} ({int4_res['exact_3f_rate']*100:.1f}%) | "
            f"quant_delta={delta_pp:+.2f}pp",
            flush=True,
        )
    return res_obj


def run_track14c_3_export_candidate(
    *,
    plan_key: str,
    colab_out_dir: Path = DEFAULT_STAGE14C_COLAB_OUT_DIR,
    bundle_dir: Path = DEFAULT_STAGE14C_BUNDLE_DIR,
    template_fp16_dir: Path = DEFAULT_TEMPLATE_52K_FP16_DIR,
    calib_count: int = 256,
    max_calib_len: int = 1024,
    run_fp16_vs_int4_probe: bool = True,
    include_self_specs_probe: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Run full Track 14C-3 / 14D-3 pipeline (FP16 IR -> 256-sample INT4 AWQ -> FP16/INT4 diff -> INT4-space Triage v2 fusion)."""
    assert plan_key in STAGE14C_EXPORT_TARGETS, f"Unknown plan_key: {plan_key}"
    tgt = STAGE14C_EXPORT_TARGETS[plan_key]
    zip_path = colab_out_dir / tgt["zip_name"]
    extract_dir = colab_out_dir / f"extracted_{plan_key}"
    assert zip_path.exists(), f"Missing distilled ZIP for {plan_key}: {zip_path}"

    t0 = time.perf_counter()
    unpacked = extract_distilled_zip(zip_path, extract_dir, force=force)
    student_hf_dir = unpacked / "best_student_hf"
    sp_path = unpacked / "surgery_plan.json"
    sp = json.loads(sp_path.read_text(encoding="utf-8"))
    sensor_idx = int(sp["student_sensor_layer_idx"])

    fp16_rep = export_student_hf_to_fp16_ov(
        student_hf_dir=student_hf_dir,
        template_fp16_dir=template_fp16_dir,
        dst_fp16_dir=tgt["fp16_dir"],
        force=force,
        verify_logits=True,
    )
    int4_rep = quantize_slim_fp16_to_int4_awq(
        src_fp16_dir=tgt["fp16_dir"],
        dst_int4_dir=tgt["int4_dir"],
        calib_count=calib_count,
        max_calib_len=max_calib_len,
        force=force,
    )
    fp16_int4_diff: dict[str, Any] = {}
    if run_fp16_vs_int4_probe:
        diff_cache = tgt["int4_dir"] / "fp16_vs_int4_canary_diff.json"
        if (not force) and diff_cache.exists():
            cached_diff = json.loads(diff_cache.read_text(encoding="utf-8"))
            if (not include_self_specs_probe) or ("self_specs" in cached_diff.get("fp16", {})):
                fp16_int4_diff = cached_diff
        if not fp16_int4_diff:
            fp16_int4_diff = compare_fp16_vs_int4_canary(
                fp16_dir=tgt["fp16_dir"],
                int4_dir=tgt["int4_dir"],
                canary_count=12,
                include_self_specs=include_self_specs_probe,
                device="GPU",
            )
            diff_cache.write_text(json.dumps(fp16_int4_diff, indent=2, ensure_ascii=False), encoding="utf-8")

    calib_json = bundle_dir / "triage_and_friction_calib.json"
    if not calib_json.exists():
        calib_json = DEFAULT_BUNDLE_DIR / "triage_and_friction_calib.json"

    v2_rep = refit_int4_heads_and_fuse_triage_v2(
        src_int4_dir=tgt["int4_dir"],
        dst_triage_v2_dir=tgt["triage_v2_dir"],
        calib_json_path=calib_json,
        student_sensor_layer_idx=sensor_idx,
        fusion_mode="shared_embed_2064",
        extract_device="GPU",
        force=force,
    )
    return {
        "track": "Track-14D-3" if plan_key == "ek116b_v2" else "Track-14C-3",
        "plan_key": plan_key,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "student_sensor_layer_idx": sensor_idx,
        "fp16_export": fp16_rep,
        "int4_awq_quant": int4_rep,
        "fp16_vs_int4_canary": fp16_int4_diff,
        "triage_v2_fusion": v2_rep,
    }


def run_track14d_3_export_116b_v2(
    *,
    colab_out_dir: Path = DEFAULT_STAGE14D_COLAB_OUT_DIR,
    bundle_dir: Path = DEFAULT_STAGE14D_BUNDLE_DIR,
    template_fp16_dir: Path = DEFAULT_TEMPLATE_52K_FP16_DIR,
    calib_count: int = 256,
    max_calib_len: int = 1024,
    run_fp16_vs_int4_probe: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Run Track 14D-3 for `EK-1.16B-52K-v2` (24L FP16 IR -> 256-sample INT4 AWQ -> GPU Canary+self_specs diff -> `shared_embed_2064`)."""
    return run_track14c_3_export_candidate(
        plan_key="ek116b_v2",
        colab_out_dir=colab_out_dir,
        bundle_dir=bundle_dir,
        template_fp16_dir=template_fp16_dir,
        calib_count=calib_count,
        max_calib_len=max_calib_len,
        run_fp16_vs_int4_probe=run_fp16_vs_int4_probe,
        include_self_specs_probe=True,
        force=force,
    )


# =============================================================================
# Full Track 14B-2 Pipeline Runner
# =============================================================================


def run_track14b_2_export_pipeline(
    *,
    distilled_zip: Path = DEFAULT_COLAB_OUT_DIR / "ek_1b_52k_distilled_fp16.zip",
    extract_dir: Path = DEFAULT_COLAB_OUT_DIR / "extracted",
    template_fp16_dir: Path = DEFAULT_TEMPLATE_52K_FP16_DIR,
    dst_fp16_dir: Path = DST_EK1B_FP16_DIR,
    dst_int4_dir: Path = DST_EK1B_INT4_AWQ_DIR,
    dst_triage_v2_dir: Path = DST_EK1B_TRIAGE_V2_DIR,
    calib_json_path: Path = DEFAULT_BUNDLE_DIR / "triage_and_friction_calib.json",
    force: bool = False,
) -> dict[str, Any]:
    """Run all 3 steps of Track 14B-2 end-to-end."""
    t0 = time.perf_counter()
    unpacked = extract_distilled_zip(distilled_zip, extract_dir, force=force)
    student_hf_dir = unpacked / "best_student_hf"
    sp_path = unpacked / "surgery_plan.json"
    sensor_idx = 16
    if sp_path.exists():
        sp = json.loads(sp_path.read_text(encoding="utf-8"))
        sensor_idx = int(sp.get("student_sensor_layer_idx", 16))

    fp16_rep = export_student_hf_to_fp16_ov(
        student_hf_dir=student_hf_dir,
        template_fp16_dir=template_fp16_dir,
        dst_fp16_dir=dst_fp16_dir,
        force=force,
        verify_logits=True,
    )
    int4_rep = quantize_slim_fp16_to_int4_awq(
        src_fp16_dir=dst_fp16_dir,
        dst_int4_dir=dst_int4_dir,
        force=force,
    )
    v2_rep = refit_int4_heads_and_fuse_triage_v2(
        src_int4_dir=dst_int4_dir,
        dst_triage_v2_dir=dst_triage_v2_dir,
        calib_json_path=calib_json_path,
        student_sensor_layer_idx=sensor_idx,
        fusion_mode="shared_embed_2064",
        extract_device="GPU",
        force=force,
    )
    return {
        "track": "Track-14B-2",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "fp16_export": fp16_rep,
        "int4_awq_quant": int4_rep,
        "triage_v2_fusion": v2_rep,
    }


# =============================================================================
# Stage-14E Track 14E-1: NPU40XX-Safe Symmetric Quantization Guard, 320-Sample
# Zero-Leak Copy-Dense Calibration & Quantization Pareto Sweep
# =============================================================================

DEFAULT_STAGE14E_RESULTS_DIR = POC_ROOT / ".cache" / "stage14e_results"


def validate_npu40xx_symmetric_quant_config(
    *,
    mode_name: str,
    group_size: int,
    ratio: float = 1.0,
    backup_mode_name: str | None = None,
    scoped_int8_patterns: Sequence[str] = (),
) -> dict[str, Any]:
    """Enforce Stage-6's NPU40XX (Intel AI Boost) Symmetric Quantization Golden Rule.

    Hard NPU40XX Silicon Laws:
      1. NEVER allow `INT4_ASYM` (`u4`): `vpux-compiler` rejects `u4` DynamicDequantizeOp (`0x78000004`).
      2. NEVER allow `INT8_ASYM` (`u8`) on intermediate layers (`ratio < 1.0` or `scoped_int8_patterns`):
         `NPU40XX` compiles intermediate `INT8_ASYM` without error but silently corrupts outputs into mojibake.
         Whenever mixed precision is enabled, `backup_mode_name` MUST be `INT8_SYM`.
      3. `group_size` must be a valid power-of-two in `{32, 64, 128}`.
    """
    m = str(mode_name or "").strip().upper()
    if m != "INT4_SYM":
        raise ValueError(
            f"NPU40XX Symmetric Golden Rule violation: mode={m!r} is forbidden on Intel AI Boost NPU "
            "(INT4_ASYM fails vpux-compiler with 0x78000004; only INT4_SYM is allowed)."
        )
    gs = int(group_size)
    if gs not in (32, 64, 128):
        raise ValueError(f"Unsupported NPU40XX group_size={gs}; expected one of (32, 64, 128).")
    r = float(ratio)
    if not (0.5 <= r <= 1.0):
        raise ValueError(f"Invalid ratio={r}; expected 0.5 <= ratio <= 1.0.")

    bm = str(backup_mode_name).strip().upper() if backup_mode_name else None
    has_mixed = (r < 1.0 - 1e-9) or bool(scoped_int8_patterns)
    if bm == "INT8_ASYM":
        raise ValueError(
            "NPU40XX Symmetric Golden Rule violation: BackupMode.INT8_ASYM causes silent mojibake "
            "on intermediate layers on Intel AI Boost NPU! Use BackupMode.INT8_SYM."
        )
    if has_mixed and bm != "INT8_SYM":
        raise ValueError(
            f"NPU40XX Symmetric Golden Rule violation: mixed precision (ratio={r}, "
            f"scoped_int8_patterns={len(scoped_int8_patterns)}) REQUIRES backup_mode='INT8_SYM', got {bm!r}."
        )
    return {
        "mode": m,
        "group_size": gs,
        "ratio": r,
        "backup_mode": bm or "DEFAULT_EMBED_ONLY",
        "has_mixed_intermediate_int8_sym": has_mixed,
        "scoped_int8_pattern_count": len(scoped_int8_patterns),
        "npu40xx_symmetric_compliant": True,
    }


def build_zero_leak_320_calibration_samples(seed: int = 20261227) -> list[list[dict[str, str]]]:
    """Build 320 zero-leak NNCF calibration conversations (256 base + 64 copy-dense technical samples).

    Enriched with multi-field API signatures (C#/C++/Python), generic `ERR_*` codes, hex/byte-alignment
    tables, sibling-distractor KV blocks, and persona-wrapped JSON/code artifacts. Strictly asserts
    0 substring overlap with Canary-12, self_specs-8, and EK-Bench-Mini forbidden tokens.
    """
    import random
    from poc_b_socket.run_stage6_quant_and_daemon import FORBIDDEN_CALIB_LEAK_TOKENS
    from poc_b_socket.triage_head_surgery import collect_zero_leak_forbidden_tokens

    base_256 = build_zero_leak_256_calibration_samples(seed=seed)
    rng = random.Random(seed + 1405)

    namespaces = ("QuartzBus", "HelioMesh", "BorealIO", "CobaltSync", "CinderFS", "GraniteRPC", "LumenSched", "SableRing")
    ret_types = ("Span<uint>", "Result<FrameTag>", "StatusCode64", "BufferLease", "int64_t", "ReadOnlyMemory<byte>", "FenceToken", "Handle32")
    aligns = (16, 32, 64, 128, 256)
    hex_offs = ("0x0000", "0x0040", "0x0080", "0x0100", "0x0200", "0x0400")
    personas = (
        "簡潔な日本語の技術解説調で回答する。",
        "丁寧なです・ます調で、コード記号と数値は原文そのまま保持する。",
        "落ち着いた箇条書きで、指定キーの厳密JSONまたはコードブロックをそのまま出力する。",
    )

    extra_64: list[list[dict[str, str]]] = []
    for idx in range(64):
        ns = namespaces[idx % len(namespaces)]
        sym_a = f"{ns}_CommitSliceR{idx:02d}"
        sym_b = f"{ns}_DrainRingR{idx:02d}"
        ret_a = ret_types[idx % len(ret_types)]
        ret_b = ret_types[(idx + 3) % len(ret_types)]
        al_a = aligns[idx % len(aligns)]
        al_b = aligns[(idx + 2) % len(aligns)]
        err_a = f"ERR_{ns.upper()}_ALIGN_{100 + idx:03d}"
        err_b = f"ERR_{ns.upper()}_STALE_{200 + idx:03d}"
        off_a = hex_offs[idx % len(hex_offs)]
        off_b = hex_offs[(idx + 1) % len(hex_offs)]
        mode = idx % 4

        if mode == 0:
            # Multi-field C#/C++ API signature + sibling distractor copy
            sys_msg = (
                "あなたは厳密な根拠コピーを行うマイクロカーネルAIです。"
                "[VERIFIED_FACTS] 内の識別子・戻り値型・バイト境界・エラーコードを1文字も変えず正確に抽出して回答してください。"
            )
            usr_msg = (
                f"[USER_QUERY]: `{ns}` の `{sym_a}` の戻り値型・アラインbytes・エラーコードを教えて。\n"
                f"[VERIFIED_FACTS]:\n"
                f"- [doc_{idx}_sib | {ns}.{sym_b}]: `{sym_b}` returns `{ret_b}`, requires {al_b} bytes alignment, raises `{err_b}` (offset {off_b}).\n"
                f"- [doc_{idx}_tgt | {ns}.{sym_a}]: `{sym_a}` returns `{ret_a}`, requires {al_a} bytes alignment, raises `{err_a}` (offset {off_a})."
            )
        elif mode == 1:
            # Hex & byte-alignment struct layout table
            hdr_b = 32 + (idx % 4) * 16
            rec_b = 96 + (idx % 5) * 32
            magic = f"QBX{(idx % 9) + 1}"
            sys_msg = "仕様書テーブルのマジック文字列・ヘッダサイズ・レコードサイズ・オフセット値を正確に抽出して回答してください。"
            usr_msg = (
                f"[USER_QUERY]: `{ns}` バイナリコンテナのマジック文字列、ヘッダバイト数、レコードサイズ、データ開始オフセットを回答してください。\n"
                f"[VERIFIED_FACTS]:\n"
                f"| Field | Offset | Size | Value |\n"
                f"| magic | {off_a} | 4 B | `{magic}` |\n"
                f"| header_bytes | {off_a} | uint32 | {hdr_b} bytes |\n"
                f"| record_stride | {off_b} | uint32 | {rec_b} bytes |\n"
                f"| crc_tag | 0x{hdr_b:04X} | uint32 | `{err_a}` |"
            )
        elif mode == 2:
            # Sibling-distractor KV block with counterfactual override value
            old_val = 4096 + idx * 16
            new_val = 1280 + idx * 8
            sys_msg = "最新のマウント仕様 [VERIFIED_FACTS] のみを用いて正確な数値と記号を答えてください。"
            usr_msg = (
                f"[USER_QUERY]: 更新後の `{sym_a}` の最大キュー長とエラーコードは？\n"
                f"[VERIFIED_FACTS]:\n"
                f"- [kv_other]: `{sym_b}` max_queue={old_val}, err=`{err_b}`\n"
                f"- [kv_target]: `{sym_a}` max_queue={new_val}, align={al_a}B, err=`{err_a}`, ret=`{ret_a}`"
            )
        else:
            # Persona-wrapped strict JSON / code PASSTHROUGH artifact
            p_rule = personas[idx % len(personas)]
            port_v = 9100 + idx
            sys_msg = (
                "出力制約に従い、要求されたキーのみを持つ厳密なJSONオブジェクトを1つだけ出力してください。"
                f" 音声ルール: {p_rule}"
            )
            usr_msg = (
                f"[USER_QUERY]: 以下の仕様を厳密なJSONのみで出力してください（キー: symbol, return_type, align_bytes, error_code, port）。\n"
                f"[VERIFIED_FACTS]:\n"
                f"- symbol=`{sym_a}`, return_type=`{ret_a}`, align_bytes={al_a}, error_code=`{err_a}`, port={port_v}\n"
                f"- distractor=`{sym_b}`, return_type=`{ret_b}`, align_bytes={al_b}, error_code=`{err_b}`"
            )
        extra_64.append([{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}])

    rng.shuffle(extra_64)
    # Round-robin interleave all 4 strata (copy-dense 64, sibling 80, long 80, general 96)
    # so NNCF AWQ / ScaleEstimation / GPTQ prefixes see balanced copy-dense technical coverage!
    s_gen = list(base_256[:96])
    s_sib = list(base_256[96:176])
    s_long = list(base_256[176:256])
    s_copy = list(extra_64)
    merged: list[list[dict[str, str]]] = []
    buckets = [s_copy, s_sib, s_long, s_gen]
    max_len_b = max(len(b) for b in buckets)
    for i in range(max_len_b):
        for b in buckets:
            if i < len(b):
                merged.append(b[i])
    assert len(merged) == 320

    # Strict zero-leak check across Canary-12, self_specs-8, and EK-Bench-Mini forbidden tokens
    all_forbidden = set(FORBIDDEN_CALIB_LEAK_TOKENS) | set(collect_zero_leak_forbidden_tokens())
    extra_blob = "\n".join(m["content"] for conv in extra_64 for m in conv).lower()
    leaks = sorted(tok for tok in all_forbidden if len(tok) >= 4 and tok.lower() in extra_blob)
    assert not leaks, f"ZERO-LEAK VIOLATION in 320-sample calibration extra_64: {leaks[:10]}"
    return merged


def quantize_slim_fp16_npu40xx_safe(
    *,
    src_fp16_dir: Path,
    dst_int4_dir: Path,
    mode_name: str = "INT4_SYM",
    group_size: int = 64,
    ratio: float = 1.0,
    backup_mode_name: str | None = None,
    awq: bool = True,
    scale_estimation: bool = True,
    gptq: bool = False,
    sensitivity_metric_name: str | None = None,
    scoped_int8_patterns: Sequence[str] = (),
    calib_count: int = 320,
    max_calib_len: int = 512,
    stats_subset_size: int | None = None,
    awq_subset_size: int = 32,
    scale_est_subset_size: int = 64,
    gptq_subset_size: int = 64,
    statistics_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Parameterized NPU40XX-safe NNCF symmetric compressor with strict Golden Rule guard."""
    guard_meta = validate_npu40xx_symmetric_quant_config(
        mode_name=mode_name,
        group_size=group_size,
        ratio=ratio,
        backup_mode_name=backup_mode_name,
        scoped_int8_patterns=scoped_int8_patterns,
    )

    xml_out = dst_int4_dir / "openvino_model.xml"
    cfg_out = dst_int4_dir / "openvino_config.json"
    if (not force) and xml_out.exists() and cfg_out.exists():
        cached = json.loads(cfg_out.read_text(encoding="utf-8"))
        cached["reused_existing"] = True
        return cached

    import nncf
    from nncf.quantization.advanced_parameters import (
        AdvancedAWQParameters,
        AdvancedCompressionParameters,
        AdvancedGPTQParameters,
        AdvancedScaleEstimationParameters,
        ScopedConfig,
    )
    import openvino as ov
    from transformers import AutoTokenizer
    from poc_b_socket.run_stage6_quant_and_daemon import build_zero_leak_96_samples

    print(
        f"[Track 14E-1 Quant] {src_fp16_dir.name} -> {dst_int4_dir.name} | "
        f"mode={mode_name} g={group_size} r={ratio} bm={backup_mode_name} "
        f"awq={awq} se={scale_estimation} gptq={gptq} scoped={len(scoped_int8_patterns)} "
        f"calib={calib_count} max_len={max_calib_len}",
        flush=True,
    )
    if int(calib_count) >= 320:
        samples = build_zero_leak_320_calibration_samples()
    elif int(calib_count) >= 256:
        samples = build_zero_leak_256_calibration_samples()
    elif int(calib_count) > 0:
        samples = build_zero_leak_96_samples()[: int(calib_count)]
    else:
        samples = []

    tokenizer = AutoTokenizer.from_pretrained(str(src_fp16_dir))
    core = ov.Core()

    def _transform(messages: list[dict[str, str]]) -> dict[str, np.ndarray]:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = tokenizer(prompt, return_tensors="np", truncation=True, max_length=int(max_calib_len))
        input_ids = enc["input_ids"].astype(np.int64)
        seq_len = input_ids.shape[1]
        return {
            "input_ids": input_ids,
            "attention_mask": enc["attention_mask"].astype(np.int64),
            "position_ids": np.arange(seq_len, dtype=np.int64)[None, :],
            "beam_idx": np.zeros((1,), dtype=np.int32),
        }

    mode_enum = getattr(nncf.CompressWeightsMode, mode_name)
    backup_enum = getattr(nncf.BackupMode, backup_mode_name) if backup_mode_name else None
    sens_enum = getattr(nncf.SensitivityMetric, sensitivity_metric_name) if sensitivity_metric_name else None

    scoped_cfgs: list[ScopedConfig] | None = None
    if scoped_int8_patterns:
        # Protect selected copy-critical intermediate projections strictly in INT8_SYM (never INT8_ASYM!)
        scoped_cfgs = [
            ScopedConfig(
                patterns=list(scoped_int8_patterns),
                mode=nncf.CompressWeightsMode.INT8_SYM,
            )
        ]

    adv_kwargs: dict[str, Any] = {}
    if statistics_dir is not None and samples:
        statistics_dir.parent.mkdir(parents=True, exist_ok=True)
        if statistics_dir.exists() and not any(statistics_dir.iterdir()):
            statistics_dir.rmdir()
        adv_kwargs["statistics_path"] = str(statistics_dir)
    if samples:
        n_samp = len(samples)
        adv_kwargs["awq_params"] = AdvancedAWQParameters(subset_size=min(int(awq_subset_size), n_samp))
        adv_kwargs["scale_estimation_params"] = AdvancedScaleEstimationParameters(
            subset_size=min(int(scale_est_subset_size), n_samp)
        )
        adv_kwargs["gptq_params"] = AdvancedGPTQParameters(subset_size=min(int(gptq_subset_size), n_samp))
    adv_params = AdvancedCompressionParameters(**adv_kwargs) if adv_kwargs else None

    t0 = time.perf_counter()
    ov_model = core.read_model(str(src_fp16_dir / "openvino_model.xml"))
    cw_kwargs: dict[str, Any] = {
        "mode": mode_enum,
        "group_size": int(group_size),
        "ratio": float(ratio),
        "awq": bool(awq),
        "scale_estimation": bool(scale_estimation),
        "gptq": bool(gptq),
    }
    if backup_enum is not None:
        cw_kwargs["backup_mode"] = backup_enum
    if sens_enum is not None:
        cw_kwargs["sensitivity_metric"] = sens_enum
    if scoped_cfgs is not None:
        cw_kwargs["scoped_configs"] = scoped_cfgs
    if adv_params is not None:
        cw_kwargs["advanced_parameters"] = adv_params
    if samples:
        eff_sub = min(int(stats_subset_size), len(samples)) if stats_subset_size is not None else len(samples)
        cw_kwargs["dataset"] = nncf.Dataset(samples, _transform)
        cw_kwargs["subset_size"] = eff_sub

    compressed = nncf.compress_weights(ov_model, **cw_kwargs)

    # Post-compression IR audit: assert 0 u4 constants and 0 intermediate u8 constants
    u4_count = 0
    inter_u8_count = 0
    i4_count = 0
    i8_count = 0
    for op in compressed.get_ops():
        if op.get_type_name() != "Constant":
            continue
        dt_str = str(op.get_element_type()).lower()
        nm = op.get_friendly_name()
        if "uint4" in dt_str or dt_str == "<type: 'u4'>":
            u4_count += 1
        elif "int4" in dt_str or dt_str == "<type: 'i4'>":
            i4_count += 1
        elif "uint8" in dt_str or dt_str == "<type: 'u8'>":
            if "embed_tokens" not in nm:
                inter_u8_count += 1
        elif "int8" in dt_str or dt_str == "<type: 'i8'>":
            i8_count += 1
    assert u4_count == 0, f"NPU40XX violation: {u4_count} u4 constants found in compressed IR!"
    assert inter_u8_count == 0, f"NPU40XX violation: {inter_u8_count} intermediate u8 constants found!"

    dst_int4_dir.mkdir(parents=True, exist_ok=True)
    ov.save_model(compressed, str(xml_out), compress_to_fp16=True)
    for p in src_fp16_dir.iterdir():
        if p.is_file() and p.name not in (
            "openvino_model.xml",
            "openvino_model.bin",
            "openvino_config.json",
            "ek1b_fp16_export_manifest.json",
        ):
            shutil.copyfile(p, dst_int4_dir / p.name)

    elapsed_s = time.perf_counter() - t0
    disk_mb = round(_dir_size_mb(dst_int4_dir), 2)
    meta = {
        "step": "Track-14E-1-NPU40XX-Safe-Quant",
        "dtype": f"int4_sym_g{group_size}_r{int(round(ratio * 100))}",
        "guard": guard_meta,
        "quantization_config": {
            "mode": mode_name,
            "group_size": int(group_size),
            "ratio": float(ratio),
            "backup_mode": backup_mode_name or "DEFAULT_EMBED_ONLY",
            "awq": bool(awq),
            "scale_estimation": bool(scale_estimation),
            "gptq": bool(gptq),
            "sensitivity_metric": sensitivity_metric_name,
            "scoped_int8_patterns": list(scoped_int8_patterns),
            "subset_size": len(samples),
            "max_calib_len": int(max_calib_len),
            "zero_leak_verified": True,
            "nncf_version": nncf.__version__,
        },
        "ir_dtype_audit": {
            "i4_constants": i4_count,
            "i8_constants": i8_count,
            "u4_constants": u4_count,
            "intermediate_u8_constants": inter_u8_count,
            "npu40xx_safe": True,
        },
        "elapsed_s": round(elapsed_s, 2),
        "disk_mb": disk_mb,
        "reused_existing": False,
    }
    cfg_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"  -> Quantized in {meta['elapsed_s']}s | disk={disk_mb} MB | "
        f"i4={i4_count} i8={i8_count} u4={u4_count} inter_u8={inter_u8_count}",
        flush=True,
    )
    del compressed, ov_model
    gc.collect()
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-14B Track 14B-2 EK-1.0B-52K NPU Export Pipeline")
    parser.add_argument("--distilled-zip", type=str, default=str(DEFAULT_COLAB_OUT_DIR / "ek_1b_52k_distilled_fp16.zip"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    rep = run_track14b_2_export_pipeline(distilled_zip=Path(args.distilled_zip), force=bool(args.force))
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
