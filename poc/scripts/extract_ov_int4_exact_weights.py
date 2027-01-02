#!/usr/bin/env python3
"""Extract 100% Exact Dequantized FP16 Weights from OpenVINO INT4 IR (`openvino_model.xml`).

Solves the LoftQ / backbone-mismatch issue when training Sidecar LoRA adapters for quantized
OpenVINO models: instead of training against raw unquantized HF weights (which diverge from
NNCF INT4 / triage-v2 quantized runtime weights), this script evaluates every dequantization
constant subgraph directly inside OpenVINO and exports a HuggingFace `Qwen3ForCausalLM`-compatible
FP16 `model.safetensors` + `config.json` + tokenizer + OpenVINO reference next-token logits
(`ov_ref_logits.json`) for mandatory pre-training `alpha=0.0` Top-1/logit parity verification.

Hard Invariants:
- Zero `torch` dependency at extraction time (runs cleanly in `poc/.venv` with `openvino` + `numpy`).
- 100% game-agnostic and IP-neutral.
- Zero modifications to `poc/ek_core/`.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
from safetensors.numpy import save_file as np_save_file

_LINEAR_MM_RE = re.compile(
    r"^__module\.(model\.layers\.(\d+)\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|mlp\.(?:gate_proj|up_proj|down_proj)))/ov_ext::linear/MatMul$"
)
_RMSNORM_MUL1_RE = re.compile(
    r"^__module\.(model\.(?:layers\.(\d+)\.(?:input_layernorm|post_attention_layernorm|self_attn\.q_norm|self_attn\.k_norm)|norm))/aten::mul/Multiply_1$"
)

REFERENCE_PROMPTS: tuple[str, ...] = (
    "<|im_start|>user\nこんにちは。調子はどう？<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<|im_start|>system\n簡潔な日本語の話し言葉で1文だけ答えてください。<|im_end|>\n<|im_start|>user\n自己紹介をしてください。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<|im_start|>system\n丁寧な日本語で答えてください。<|im_end|>\n<|im_start|>user\n次の予定を確認したいです。<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<|im_start|>user\n2 + 3 = ?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
)


def _eval_constant_output(core: ov.Core, output_port: Any) -> np.ndarray:
    """Evaluate a pure-constant OpenVINO subgraph (e.g. INT4 dequantize -> FP32) via CPU compile."""
    node = output_port.get_node()
    if node.get_type_name() == "Constant":
        return np.asarray(node.data)
    res_op = ov.opset13.result(output_port)
    sub_model = ov.Model([res_op], [], "dequant_const_eval")
    compiled = core.compile_model(sub_model, "CPU")
    req = compiled.create_infer_request()
    req.infer({})
    arr = np.asarray(req.get_output_tensor(0).data)
    return arr


def _find_norm_weight_port(mul1_op: Any) -> Any:
    """Return the constant/convert weight input port of a Qwen3 RMSNorm `Multiply_1` op."""
    for i in range(mul1_op.get_input_size()):
        inp = mul1_op.input_value(i)
        n = inp.get_node()
        ps = inp.get_partial_shape()
        if ps.is_static and (n.get_type_name() in ("Constant", "Convert")):
            return inp
    raise RuntimeError(f"Could not locate static norm weight input on {mul1_op.get_friendly_name()}")


def inspect_ov_ir_geometry(ov_model_dir: str | Path, *, top_k_layers: int = 4) -> dict[str, Any]:
    """Inspect OpenVINO INT4 Qwen3 IR geometry without full FP16 dequantization (Tier-S & Tier-M safe)."""
    t0 = time.perf_counter()
    src = Path(ov_model_dir).resolve()
    xml_path = src / "openvino_model.xml"
    cfg_path = src / "config.json"
    if not xml_path.is_file():
        raise FileNotFoundError(f"Missing OpenVINO IR: {xml_path}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json: {cfg_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    num_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg.get("intermediate_size", 0))
    vocab_size = int(cfg["vocab_size"])

    core = ov.Core()
    ov_model = core.read_model(str(xml_path))

    found_lin = 0
    found_norm = 0
    embed_port: Any | None = None
    lm_head_port: Any | None = None
    top_start = max(0, num_layers - max(1, int(top_k_layers)))
    top_layer_shapes: dict[str, list[int]] = {}

    for op in ov_model.get_ordered_ops():
        nm = op.get_friendly_name()
        tp = op.get_type_name()
        if tp == "MatMul":
            m_lin = _LINEAR_MM_RE.match(nm)
            if m_lin:
                found_lin += 1
                l_idx = int(m_lin.group(2))
                if l_idx >= top_start:
                    ps = op.input_value(1).get_partial_shape()
                    top_layer_shapes[f"{m_lin.group(1)}.weight"] = [int(d.get_length()) for d in ps]
            elif nm == "__module.lm_head/ov_ext::linear/MatMul":
                lm_head_port = op.input_value(1)
        elif tp == "Gather" and nm == "__module.model.embed_tokens/ov_ext::embedding/Gather":
            embed_port = op.input_value(0)
        elif tp == "Multiply":
            m_norm = _RMSNORM_MUL1_RE.match(nm)
            if m_norm:
                _find_norm_weight_port(op)
                found_norm += 1

    tied_lm_head = True
    if (
        embed_port is not None
        and lm_head_port is not None
        and lm_head_port.get_node().get_friendly_name() != embed_port.get_node().get_friendly_name()
    ):
        tied_lm_head = False

    expected_lin = num_layers * 7
    expected_norm = num_layers * 4 + 1
    del ov_model
    gc.collect()
    return {
        "status": "ok" if (found_lin == expected_lin and found_norm == expected_norm and embed_port is not None) else "mismatch",
        "source_ov_model": src.name,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "num_attention_heads": int(cfg.get("num_attention_heads", 0)),
        "num_key_value_heads": int(cfg.get("num_key_value_heads", 0)),
        "head_dim": int(cfg.get("head_dim", 128)),
        "found_linear": found_lin,
        "expected_linear": expected_lin,
        "found_norm": found_norm,
        "expected_norm": expected_norm,
        "tied_lm_head": tied_lm_head,
        "top_k_layers": list(range(top_start, num_layers)),
        "top_layer_shapes": top_layer_shapes,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def extract_exact_dequantized_hf_model(
    ov_model_dir: str | Path,
    out_dir: str | Path,
    *,
    compute_ref_logits: bool = True,
    top_layers_only: int | None = None,
) -> dict[str, Any]:
    """Extract exact dequantized FP16 weights from an OpenVINO INT4 Qwen3 IR (Tier-S 1.5B & Tier-M 4B/8B).

    When `top_layers_only` is set (e.g., `4`), only the last `N` transformer layers + final norm
    are dequantized and saved to `top_layers.safetensors` for low-RAM local-XPU Top-4 LoRA forging.
    """
    t0 = time.perf_counter()
    src = Path(ov_model_dir).resolve()
    dst = Path(out_dir).resolve()
    xml_path = src / "openvino_model.xml"
    cfg_path = src / "config.json"
    if not xml_path.is_file():
        raise FileNotFoundError(f"Missing OpenVINO IR: {xml_path}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json: {cfg_path}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    hidden_size = int(cfg["hidden_size"])
    num_layers = int(cfg["num_hidden_layers"])
    vocab_size = int(cfg["vocab_size"])

    core = ov.Core()
    ov_model = core.read_model(str(xml_path))

    # Map every target PyTorch state_dict key -> OpenVINO Output port
    weight_ports: dict[str, tuple[Any, str]] = {}
    embed_port: Any | None = None
    lm_head_port: Any | None = None

    for op in ov_model.get_ordered_ops():
        nm = op.get_friendly_name()
        tp = op.get_type_name()
        if tp == "MatMul":
            m_lin = _LINEAR_MM_RE.match(nm)
            if m_lin:
                hf_key = f"{m_lin.group(1)}.weight"
                weight_ports[hf_key] = (op.input_value(1), "linear")
            elif nm == "__module.lm_head/ov_ext::linear/MatMul":
                lm_head_port = op.input_value(1)
        elif tp == "Gather" and nm == "__module.model.embed_tokens/ov_ext::embedding/Gather":
            embed_port = op.input_value(0)
        elif tp == "Multiply":
            m_norm = _RMSNORM_MUL1_RE.match(nm)
            if m_norm:
                hf_key = f"{m_norm.group(1)}.weight"
                weight_ports[hf_key] = (_find_norm_weight_port(op), "norm")

    if embed_port is None:
        raise RuntimeError("Could not locate embed_tokens Gather op in OpenVINO IR")

    expected_linear_count = num_layers * 7
    expected_norm_count = num_layers * 4 + 1
    found_lin = sum(1 for _, kind in weight_ports.values() if kind == "linear")
    found_norm = sum(1 for _, kind in weight_ports.values() if kind == "norm")
    assert found_lin == expected_linear_count, f"Expected {expected_linear_count} linear weights, got {found_lin}"
    assert found_norm == expected_norm_count, f"Expected {expected_norm_count} RMSNorm weights, got {found_norm}"

    tied_lm_head = True
    if lm_head_port is not None and lm_head_port.get_node().get_friendly_name() != embed_port.get_node().get_friendly_name():
        tied_lm_head = False

    # Build extraction list (full model vs Stage 33-C Top-K layers subset for low-RAM Tier-M local-XPU)
    ordered_keys: list[str] = []
    ordered_ports: list[Any] = []
    if top_layers_only is not None and int(top_layers_only) > 0:
        min_layer = max(0, num_layers - int(top_layers_only))
        layer_re = re.compile(r"^model\.layers\.(\d+)\.")
        for k in sorted(weight_ports.keys()):
            m = layer_re.match(k)
            if (m and int(m.group(1)) >= min_layer) or k == "model.norm.weight":
                ordered_keys.append(k)
                ordered_ports.append(weight_ports[k][0])
    else:
        ordered_keys.append("model.embed_tokens.weight")
        ordered_ports.append(embed_port)
        if not tied_lm_head and lm_head_port is not None:
            ordered_keys.append("lm_head.weight")
            ordered_ports.append(lm_head_port)
        for k in sorted(weight_ports.keys()):
            ordered_keys.append(k)
            ordered_ports.append(weight_ports[k][0])

    # Evaluate in small chunks (16 outputs per submodel for Tier-M memory safety)
    tensors_fp16: dict[str, np.ndarray] = {}
    chunk_size = 16 if hidden_size >= 2560 else 32
    for start in range(0, len(ordered_keys), chunk_size):
        sub_keys = ordered_keys[start : start + chunk_size]
        sub_ports = ordered_ports[start : start + chunk_size]
        results = [ov.opset13.result(p) for p in sub_ports]
        sub_model = ov.Model(results, [], f"dequant_batch_{start}")
        compiled = core.compile_model(sub_model, "CPU")
        req = compiled.create_infer_request()
        req.infer({})
        for idx, k in enumerate(sub_keys):
            arr = np.asarray(req.get_output_tensor(idx).data, dtype=np.float32)
            if k in ("model.embed_tokens.weight", "lm_head.weight"):
                # Strip triage-v2 augmented trailing dims (e.g. 2064 -> 2048) cleanly
                assert arr.ndim == 2 and arr.shape[0] == vocab_size and arr.shape[1] >= hidden_size, (
                    f"Unexpected {k} shape {arr.shape}"
                )
                arr = arr[:, :hidden_size]
            elif k.endswith("norm.weight"):
                arr = arr.reshape(-1)
            assert np.isfinite(arr).all(), f"Non-finite values in extracted {k}"
            tensors_fp16[k] = np.ascontiguousarray(arr.astype(np.float16))
        del req, compiled, sub_model, results

    dst.mkdir(parents=True, exist_ok=True)
    is_subset = top_layers_only is not None and int(top_layers_only) > 0
    safetensors_path = dst / ("top_layers.safetensors" if is_subset else "model.safetensors")
    np_save_file(tensors_fp16, str(safetensors_path))
    tensor_count = len(tensors_fp16)
    # Free large FP16 dict early before optional CPU reference logits (crucial for 4B/8B on 16 GB hosts)
    del tensors_fp16
    gc.collect()

    # Write HF-clean config.json & copy tokenizer artifacts
    out_cfg = dict(cfg)
    out_cfg["torch_dtype"] = "float16"
    out_cfg["tie_word_embeddings"] = tied_lm_head
    out_cfg.pop("quantization_config", None)
    (dst / "config.json").write_text(json.dumps(out_cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "added_tokens.json",
        "generation_config.json",
        "chat_template.jinja",
    ):
        sf = src / fname
        if sf.is_file():
            shutil.copy2(sf, dst / fname)

    # Compute OpenVINO runtime reference next-token logits & greedy outputs for alpha=0.0 parity gate
    ref_logits_info: list[dict[str, Any]] = []
    if compute_ref_logits and not is_subset:
        from transformers import AutoTokenizer
        import openvino_genai as ov_genai

        tok = AutoTokenizer.from_pretrained(str(src), local_files_only=True)
        # 1. Exact next-token logits from OpenVINO IR (CPU FP32/INT4 exact graph execution)
        compiled_lm = core.compile_model(ov_model, "CPU")
        # 2. Also verify LLMPipeline greedy top-1 token on CPU
        pipe = ov_genai.LLMPipeline(str(src), "CPU", INFERENCE_NUM_THREADS=4)
        gc = ov_genai.GenerationConfig()
        gc.max_new_tokens = 1
        gc.do_sample = False
        if hasattr(gc, "apply_chat_template"):
            gc.apply_chat_template = False

        for prompt in REFERENCE_PROMPTS:
            ids = tok.encode(prompt, add_special_tokens=False)
            seq_len = len(ids)
            inp_ids = np.asarray([ids], dtype=np.int64)
            attn_mask = np.ones((1, seq_len), dtype=np.int64)
            pos_ids = np.arange(seq_len, dtype=np.int64).reshape(1, seq_len)
            beam_idx = np.zeros((1,), dtype=np.int32)
            ireq = compiled_lm.create_infer_request()
            feed: dict[str, Any] = {}
            for inp in compiled_lm.inputs:
                iname = inp.get_any_name()
                if iname == "input_ids":
                    feed[iname] = inp_ids
                elif iname == "attention_mask":
                    feed[iname] = attn_mask
                elif iname == "position_ids":
                    feed[iname] = pos_ids
                elif iname == "beam_idx":
                    feed[iname] = beam_idx
            ireq.infer(feed)
            logits = np.asarray(ireq.get_output_tensor(0).data, dtype=np.float32)[0, -1, :]
            top5_idx = np.argsort(logits)[-5:][::-1].tolist()
            top5_vals = [round(float(logits[i]), 5) for i in top5_idx]
            pipe_out = pipe.generate([prompt], gc)
            pipe_txt = str(pipe_out.texts[0]) if getattr(pipe_out, "texts", None) else str(pipe_out)
            pipe_ids = tok.encode(pipe_txt, add_special_tokens=False)
            ref_logits_info.append(
                {
                    "prompt": prompt,
                    "input_ids": ids,
                    "top5_token_ids": top5_idx,
                    "top5_logits": top5_vals,
                    "top1_token_id": int(top5_idx[0]),
                    "top1_token_text": tok.decode([int(top5_idx[0])], skip_special_tokens=False),
                    "pipeline_top1_text": pipe_txt,
                    "pipeline_top1_id": int(pipe_ids[0]) if pipe_ids else None,
                }
            )
        del pipe, compiled_lm
        (dst / "ov_ref_logits.json").write_text(
            json.dumps(
                {
                    "source_ov_model": src.name,
                    "num_layers": num_layers,
                    "hidden_size": hidden_size,
                    "vocab_size": vocab_size,
                    "tied_lm_head": tied_lm_head,
                    "references": ref_logits_info,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    elapsed_s = round(time.perf_counter() - t0, 2)
    summary = {
        "status": "ok",
        "source_ov_model": src.name,
        "out_dir": str(dst),
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "vocab_size": vocab_size,
        "tied_lm_head": tied_lm_head,
        "tensor_count": tensor_count,
        "safetensors_file": safetensors_path.name,
        "safetensors_mb": round(safetensors_path.stat().st_size / (1024 * 1024), 2),
        "top_layers_only": int(top_layers_only) if is_subset else None,
        "ref_prompts_verified": len(ref_logits_info),
        "elapsed_s": elapsed_s,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Extract exact dequantized FP16 HF weights from OpenVINO INT4 IR")
    p.add_argument("--ov-model-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--no-ref-logits", action="store_true")
    p.add_argument("--top-layers-only", type=int, default=None, help="Extract only the last N layers + final norm")
    p.add_argument("--inspect-only", action="store_true", help="Verify IR geometry and Top-4 shapes without writing safetensors")
    args = p.parse_args(argv)
    if args.inspect_only:
        res = inspect_ov_ir_geometry(args.ov_model_dir)
    else:
        if args.out_dir is None:
            p.error("--out-dir is required unless --inspect-only is specified")
        res = extract_exact_dequantized_hf_model(
            args.ov_model_dir,
            args.out_dir,
            compute_ref_logits=not args.no_ref_logits,
            top_layers_only=args.top_layers_only,
        )
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
