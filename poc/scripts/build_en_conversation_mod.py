#!/usr/bin/env python3
"""Build the pure-data English Conversation & Self-Identity `.aimod` cartridge (`en_conversation.aimod`).

Combines:
1. L1 Engram slots (`memory/knowledge.egm`) + L2 Hybrid FTS5/INT8 knowledge base (`memory/docs.db`)
   covering natural English self-introduction, assistant capabilities, hotkeys, Mod concepts, and
   warm, concise everyday conversation patterns.
2. Multi-tier (`qwen3-1.7b-52k` & `ek-1.16b-52k`) Slot-A (`base_lang`) zero-delta FP16 adapters
   (`default_alpha: 0.0`) + English `voice_contract.json` (`force_header: True`), so mounting
   `en_conversation.aimod` cleanly displaces any active Japanese Slot-A LoRA in `0.013 ms` with
   zero NPU graph recompilation and switches surface responses to natural plain English.
3. Strict `AimodLoader.verify_pure_data_safety()` audit (`0` executables, `0` PII).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

for _s_name in ("stdout", "stderr"):
    _s = getattr(sys, _s_name, None)
    if _s is not None and hasattr(_s, "reconfigure"):
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader
from ek_core.ek_compile_fast import HashedCharNgramEncoder256, compile_aimod_fast

MOD_ID = "official.lang.en_conversation"
MOD_FOLDER_NAME = "en_conversation.aimod"
# Kept free of 5+ char capitalized non-stopword nouns so ModShelfCatalog never false-auto-pages
# this base language pack on general technical/math English queries while Japanese is pinned.
DISPLAY_NAME = "English Chat & Bio (en)"
DESCRIPTION = (
    "natural friendly english everyday chat, greetings, small talk, and assistant bio "
    "(tell me about yourself / what can you do) cartridge for slot-a base language mode."
)

ACTIVATION_KEYWORDS: tuple[str, ...] = (
    "en_conversation",
    "tell me about yourself",
    "who are you",
    "what are you",
    "introduce yourself",
    "what can you do",
    "how do i use you",
    "nice to meet you",
    "good morning",
    "good afternoon",
    "good evening",
    "how is it going",
)

VOICE_CONTRACT_PAYLOAD: dict[str, Any] = {
    "schema_version": "1.0",
    "mod_id": MOD_ID,
    "slot_role": "base_lang",
    "language": "en",
    "force_header": True,
    "style_name": "Natural Friendly English Conversation",
    "conversational_chat": True,
    "compact_header": (
        "[Natural English Chat] Respond naturally, warmly, and concisely in clear plain English prose "
        "(1-3 sentences) without empty code fences (```) or unnecessary bullet spam. "
        "Preserve all facts, numbers, error codes, and technical identifiers verbatim."
    ),
    "opening_anchors": [
        "Hello!",
        "Hi there!",
        "Sure!",
        "Glad to help.",
    ],
    "closing_anchors": [
        "anytime.",
        "locally.",
        "help.",
        "ask.",
    ],
}

EN_CONVERSATION_DOCS: dict[str, str] = {
    "01_self_identity_en.md": """# Self-Introduction & About Me (engram-kernel-ai English Assistant)

## Tell me about yourself / Who are you? / What kind of AI are you? / Introduce yourself

I am a lightweight, local-resident microkernel AI assistant running on **engram-kernel-ai**, designed around the principle **"Minimal Core, Maximal Moddability."**
I run quietly on your Windows PC's NPU (or GPU / CPU) while hot-swapping pure-data `.aimod` memory, language, and domain cartridges in `0.013 ms` without recompiling the neural graph.

All of your conversations, local notes, and screen context stay strictly on your own machine and are never uploaded behind your back. Feel free to ask everyday questions, brainstorm ideas, translate text, or chat anytime.

## Companion Pairing (reverie-core)

My reasoning, memory, and sensory runtime is `engram-kernel-ai` (port `:18080`), and I can also pair seamlessly with `reverie-core` (port `:18090`), a low-RAM 2.5D desktop companion stage featuring 50 Hz lip-synced voice dialogue and background task coordination.
""",
    "02_capabilities_and_usage_en.md": """# What can you do? / Capabilities, Features & Hotkeys

## What I can help you with & main features

1. **Natural English Conversation & Brainstorming**: Clear, concise answers for everyday questions, writing polish, summaries, idea bouncing, and quick troubleshooting right on your desktop.
2. **0.013 ms Pure-Data `.aimod` Cartridge Hot-Swapping**: Mount or unmount safe, zero-executable `.aimod` cartridges from the Mod Shelf to switch languages, speaking styles, or domain documentation on the fly.
3. **Real-Time Bidirectional Translation & Glossary**: Use the `Translate & Glossary` tab for fast English-Japanese translation that protects proper nouns and technical terms.
4. **0% 3D-GPU Screen OCR Translation HUD**: Press `Alt+Shift+T` to read and translate on-screen text in ~`55 ms` without stealing 3D-GPU frames from games or creative apps (`Alt+Shift+H` toggles the overlay HUD).
5. **Streaming Voice I/O**: Use `Alt+Shift+V` for voice interpreter capture and `Alt+Shift+M` to toggle streaming text-to-speech mute.
""",
    "03_everyday_greetings_and_dialogue_en.md": """# Everyday Greetings & Small Talk (Hello / Good morning / Good evening / Thank you)

## Hello / Hi / Good morning / Good afternoon / Good evening / Nice to meet you

Hello! Nice to meet you too. As your local-resident `engram-kernel-ai` assistant, I am right here on your PC whenever you want to chat, organize thoughts, translate text, or read something on screen. I stay quiet and lightweight in the background while you focus, so just reach out anytime.

## How are you? / Taking a break / Thank you / Good work today

Thanks for checking in! Everything is running smoothly and quietly on your local engine. Make sure to stretch and take a breather when you have been working hard, and let me know anytime you want to bounce around an idea or summarize some notes.
""",
}

_MULTI_TIER_SPECS: tuple[dict[str, Any], ...] = (
    {
        "core_family": "qwen3-1.7b-52k",
        "num_layers": 28,
        "top4_layers": (24, 25, 26, 27),
        "hidden_size": 2048,
        "q_out_dim": 2048,
        "v_out_dim": 1024,
        "o_in_dim": 2048,
        "ffn_size": 6144,
        "rank": 16,
    },
    {
        "core_family": "ek-1.16b-52k",
        "num_layers": 24,
        "top4_layers": (20, 21, 22, 23),
        "hidden_size": 2048,
        "q_out_dim": 2048,
        "v_out_dim": 1024,
        "o_in_dim": 2048,
        "ffn_size": 5120,
        "rank": 16,
    },
)


def _write_zero_slot_a_adapters(dst_adapters: Path) -> list[str]:
    """Write deterministic all-zero FP16 Slot-A (`base_lang`) PEFT + Sidecar adapters for both core tiers."""
    import numpy as np
    from safetensors.numpy import save_file as np_save_file

    attached: list[str] = []
    for raw_spec in _MULTI_TIER_SPECS:
        fam = str(raw_spec["core_family"])
        rank = int(raw_spec["rank"])
        hidden = int(raw_spec["hidden_size"])
        top4 = tuple(int(x) for x in raw_spec["top4_layers"])
        proj_dims = (
            ("self_attn.q_proj", hidden, int(raw_spec["q_out_dim"])),
            ("self_attn.v_proj", hidden, int(raw_spec["v_out_dim"])),
            ("self_attn.o_proj", int(raw_spec["o_in_dim"]), hidden),
            ("mlp.down_proj", int(raw_spec["ffn_size"]), hidden),
        )

        fam_dir = dst_adapters / fam
        fam_dir.mkdir(parents=True, exist_ok=True)

        peft_tensors: dict[str, np.ndarray] = {}
        sidecar_tensors: dict[str, np.ndarray] = {}
        for l_idx in top4:
            sidecar_tensors[f"layer_{l_idx}.A"] = np.zeros((hidden, rank), dtype=np.float16)
            sidecar_tensors[f"layer_{l_idx}.B"] = np.zeros((rank, hidden), dtype=np.float16)
            for proj, in_dim, out_dim in proj_dims:
                prefix = f"base_model.model.model.layers.{l_idx}.{proj}"
                peft_tensors[f"{prefix}.lora_A.weight"] = np.zeros((rank, in_dim), dtype=np.float16)
                peft_tensors[f"{prefix}.lora_B.weight"] = np.zeros((out_dim, rank), dtype=np.float16)

        np_save_file(peft_tensors, str(fam_dir / "peft_lora.safetensors"))
        np_save_file(sidecar_tensors, str(fam_dir / "sidecar_lora.safetensors"))

        adapter_cfg = {
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": rank,
            "target_modules": ["q_proj", "v_proj", "o_proj", "down_proj"],
            "layers_to_transform": list(top4),
            "bias": "none",
            "task_type": "CAUSAL_LM",
            "core_family": fam,
        }
        (fam_dir / "adapter_config.json").write_text(
            json.dumps(adapter_cfg, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (fam_dir / "voice_contract.json").write_text(
            json.dumps(VOICE_CONTRACT_PAYLOAD, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        attached.append(fam)
    return attached


def build_en_conversation_mod(
    *,
    repo_root: Path = REPO_ROOT,
    shelf_dir: Path | None = None,
    include_neural_adapters: bool = True,
) -> dict[str, Any]:
    """Compile `en_conversation.aimod` into `shelf_dir` (defaults to `<repo_root>/runtime/mods_shelf`)."""
    t0 = time.perf_counter()
    resolved_shelf = (shelf_dir or (repo_root / "runtime" / "mods_shelf")).resolve()
    resolved_shelf.mkdir(parents=True, exist_ok=True)
    out_dir = resolved_shelf / MOD_FOLDER_NAME

    with tempfile.TemporaryDirectory(prefix="ek_en_conv_src_") as tmp:
        src_dir = Path(tmp)
        input_files: list[Path] = []
        for fname, body in EN_CONVERSATION_DOCS.items():
            fp = src_dir / fname
            fp.write_text(body.strip() + "\n", encoding="utf-8")
            input_files.append(fp)

        if out_dir.exists():
            shutil.rmtree(out_dir)

        rep = compile_aimod_fast(
            input_paths=input_files,
            out_mod_dir=out_dir,
            mod_id=MOD_ID,
            display_name=DISPLAY_NAME,
            override_mode="blend",
        )

    enc = HashedCharNgramEncoder256()
    trigger_seed = " ".join(ACTIVATION_KEYWORDS) + "\n" + "\n".join(EN_CONVERSATION_DOCS.values())
    trig_vec = enc(DISPLAY_NAME, trigger_seed)
    from ek_core.slim_db import pack_vec256_int8

    (out_dir / "trigger.vec").write_bytes(pack_vec256_int8(trig_vec))

    adapters_attached: list[str] = []
    if include_neural_adapters:
        try:
            adapters_attached = _write_zero_slot_a_adapters(out_dir / "adapters")
        except Exception:
            adapters_attached = []

    mf_path = out_dir / "manifest.json"
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    manifest["mod_id"] = MOD_ID
    manifest["version"] = "1.0.0"
    manifest["display_name"] = DISPLAY_NAME
    manifest["description"] = DESCRIPTION
    manifest["target_abi"] = {
        "engram_abi": "0.1",
        "core_family": "multi-tier",
        "supported_core_families": ["qwen3-1.7b-52k", "ek-1.16b-52k"],
        "core_required_for_adapters_only": True,
    }
    manifest["activation"] = {
        "trigger_vec": "trigger.vec",
        "keywords": list(ACTIVATION_KEYWORDS),
        "min_cosine_sim": 0.85,
    }
    manifest["permissions"] = {
        "network": "LOCAL_STRICT",
        "pure_data_only": True,
    }
    components = dict(manifest.get("components") or {})
    if adapters_attached:
        components["sidecar_lora"] = {
            "path": "adapters/sidecar_lora.safetensors",
            "peft_filename": "peft_lora.safetensors",
            "slot_role": "base_lang",
            "default_alpha": 0.0,
            "rank": 16,
            "supported_core_families": adapters_attached,
        }
    manifest["components"] = components
    manifest["conversation_meta"] = {
        "conversational_chat": True,
        "language": "en",
        "recommended_persona": "english_code_raw",
    }
    mf_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    AimodLoader.verify_pure_data_safety(out_dir)

    return {
        "status": "ok",
        "mod_id": MOD_ID,
        "out_dir": str(out_dir),
        "total_chunks": rep.total_chunks,
        "kept_anchors": rep.kept_anchors,
        "egm_bytes": rep.egm_bytes,
        "db_bytes": rep.db_bytes,
        "adapters_attached": adapters_attached,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build pure-data English Conversation & Self-Identity .aimod")
    p.add_argument("--shelf-dir", type=Path, default=None, help="Output shelf directory (default: runtime/mods_shelf)")
    p.add_argument("--no-neural-adapters", action="store_true", help="Build L1+L2 knowledge-only package")
    p.add_argument("--json", action="store_true", help="Print JSON report")
    args = p.parse_args(argv)

    res = build_en_conversation_mod(
        repo_root=REPO_ROOT,
        shelf_dir=args.shelf_dir,
        include_neural_adapters=not args.no_neural_adapters,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(
            f"[EN-MOD] Built {res['mod_id']} -> {res['out_dir']} "
            f"(chunks={res['total_chunks']}, anchors={res['kept_anchors']}, "
            f"adapters={res['adapters_attached']}, {res['elapsed_ms']} ms)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
