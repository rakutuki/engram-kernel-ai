#!/usr/bin/env python3
"""Build the pure-data Japanese Conversation & Self-Identity `.aimod` cartridge (`ja_conversation.aimod`).

Combines:
1. L1 Engram slots (`memory/knowledge.egm`) + L2 Hybrid FTS5/INT8 knowledge base (`memory/docs.db`)
   covering natural Japanese self-introduction, assistant capabilities, hotkeys, Mod concepts, and
   polite/friendly everyday conversation patterns.
2. Optional multi-tier (`qwen3-1.7b-52k` & `ek-1.16b-52k`) Slot-A (`base_lang`) neural Japanese
   conversation LoRA + Control Vector + `voice_contract.json` cloned from verified shelf adapters
   when available on disk (gracefully building pure L1+L2 knowledge mod on minimal environments).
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

MOD_ID = "official.lang.ja_conversation"
MOD_FOLDER_NAME = "ja_conversation.aimod"
DISPLAY_NAME = "Japanese Conversation & Self-Identity (日本語会話)"
DESCRIPTION = (
    "自然な日本語での日常会話・挨拶・雑談・自己紹介（あなたについて教えて／何ができるの？）に"
    "対応する日本語会話特化カートリッジ（Slot-A base_lang + L1/L2 自己紹介知識統合）。"
)

ACTIVATION_KEYWORDS: tuple[str, ...] = (
    "あなたについて",
    "あなたについて教えて",
    "あなたは誰",
    "自己紹介",
    "何者",
    "どんなai",
    "何ができる",
    "できること",
    "得意なこと",
    "使い方",
    "特徴",
    "こんにちは",
    "おはよう",
    "こんばんは",
    "お疲れ",
    "ありがとう",
    "よろしく",
    "雑談",
    "相談",
    "話そう",
    "元気",
    "気分",
)

VOICE_CONTRACT_PAYLOAD: dict[str, Any] = {
    "schema_version": "1.0",
    "mod_id": MOD_ID,
    "slot_role": "base_lang",
    "style_name": "Natural Polite Japanese Conversation",
    "conversational_chat": True,
    "compact_header": (
        "【自然な日本語会話】空のコードブロック(```)や記号の羅列・不自然な箇条書きを出さず、"
        "親しみやすく自然な日本語の文章（1〜3文程度）で簡潔・丁寧に答えてください。"
        "事実・数値・技術識別子は正確に維持します。"
    ),
    "opening_anchors": [
        "こんにちは！",
        "はい、",
        "ご質問ありがとうございます。",
        "お疲れさまです。",
    ],
    "closing_anchors": [
        "です。",
        "ます。",
        "気軽にお声がけください。",
        "お手伝いします。",
    ],
}

JA_CONVERSATION_DOCS: dict[str, str] = {
    "01_self_identity_ja.md": """# 自己紹介・あなたについて（engram-kernel-ai 日本語会話アシスタント）

## あなたについて教えて / あなたは誰ですか / 自己紹介 / どんなAI？

私は **engram-kernel-ai** 上で動いている、省メモリ・ローカル常駐型のマイクロカーネル AI アシスタントです。
「基礎は最小、拡張幅は最大級！」を設計コンセプトにしており、普段お使いの Windows PC の NPU（または GPU / CPU）上で小さく静かに常駐しながら、知識・会話スタイル・翻訳などの純粋データカートリッジ（`.aimod`）を `0.013 ms` で自在に付け替えて動作します。

会話や画面の内容はすべてお使いのローカル環境内で安全に扱われ、外部へ勝手に送信されることはありません。日常のちょっとした質問や雑談、考えごとの整理、日英翻訳、画面 OCR 読み取りなど、いつでも気軽にお声がけください。

## 名前・パートナー連携（reverie-core）について

推論と記憶・感覚器を担当する基盤が `engram-kernel-ai`（ポート `:18080`）であり、2.5D アバター表示や 50 Hz リップシンク音声会話・裏タスク実行で寄り添う常駐パートナー層 `reverie-core`（ポート `:18090`）とも連携できます。
""",
    "02_capabilities_and_usage_ja.md": """# 何ができるの？ / できること・主な機能・使い方

## 私にできること・得意なこと

1. **自然な日本語での会話・相談・文章整理**: 日常の質問応答、アイデア出し、文章の要約や言い換え、作業中のちょっとした相談に自然な日本語で簡潔にお答えします。
2. **純粋データ `.aimod` による知識・スキルの着脱**: 実行ファイルを一切含まない安全な `.aimod` カートリッジを追加・マウントするだけで、専門知識や話し方、翻訳スキルを `0.013 ms` で切り替えられます。
3. **リアルタイム日英・英日翻訳と用語集**: `Translate & Glossary（翻訳・用語集）` タブから、固有名詞や専門用語を守った高精度な双方向翻訳を行えます。
4. **3D-GPU 負荷 0% の画面 OCR 翻訳 HUD**: ショートカット `Alt+Shift+T` を押すと、ゲームや制作アプリの GPU 性能を奪わずに画面上の文字を約 `55 ms` で読み取って翻訳オーバーレイ表示できます（`Alt+Shift+H` で表示切替）。
5. **音声読み上げ・通訳連携**: `Alt+Shift+V` で音声通訳キャプチャ、`Alt+Shift+M` で読み上げミュート切替ができ、文単位の高速ストリーミング読み上げに対応しています。
""",
    "03_everyday_greetings_and_dialogue_ja.md": """# 日常の挨拶・声かけ（こんにちは / おはよう / こんばんは / お疲れさま / ありがとう）

## こんにちは / おはようございます / こんばんは / よろしく / 今日も頑張るよ

こんにちは！今日も一日よろしくお願いします。ローカル常駐アシスタントの `engram-kernel-ai` として、作業中のちょっとした質問や文章の整理、日英翻訳、画面 OCR 読み取りなど、いつでもそばでお手伝いします。集中したいときは静かに待機していますので、必要なときに気軽にお声がけください。

## お疲れさま / 疲れた / ありがとう / 雑談・一息つきたいとき

作業お疲れさまです！無理をせず、合間に少し肩の力を抜いて休んでくださいね。考えごとの壁打ちや気分転換の雑談、メモの整理など、何か手伝えることがあればいつでもどうぞ。
""",
}


def build_ja_conversation_mod(
    *,
    repo_root: Path = REPO_ROOT,
    shelf_dir: Path | None = None,
    include_neural_adapters: bool = True,
) -> dict[str, Any]:
    """Compile `ja_conversation.aimod` into `shelf_dir` (defaults to `<repo_root>/runtime/mods_shelf`)."""
    t0 = time.perf_counter()
    resolved_shelf = (shelf_dir or (repo_root / "runtime" / "mods_shelf")).resolve()
    resolved_shelf.mkdir(parents=True, exist_ok=True)
    out_dir = resolved_shelf / MOD_FOLDER_NAME

    with tempfile.TemporaryDirectory(prefix="ek_ja_conv_src_") as tmp:
        src_dir = Path(tmp)
        input_files: list[Path] = []
        for fname, body in JA_CONVERSATION_DOCS.items():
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

    # Recompute trigger.vec anchored tightly around Japanese conversational & self-intro queries
    enc = HashedCharNgramEncoder256()
    trigger_seed = " ".join(ACTIVATION_KEYWORDS) + "\n" + "\n".join(JA_CONVERSATION_DOCS.values())
    trig_vec = enc(DISPLAY_NAME, trigger_seed)
    import numpy as np

    np.asarray(trig_vec, dtype=np.float16).tofile(out_dir / "trigger.vec")

    # Optionally attach verified multi-tier Slot-A Japanese neural adapters from persona_warm_partner.aimod
    adapters_attached: list[str] = []
    donor_adapters = resolved_shelf / "persona_warm_partner.aimod" / "adapters"
    if include_neural_adapters and donor_adapters.is_dir():
        dst_adapters = out_dir / "adapters"
        for fam in ("qwen3-1.7b-52k", "ek-1.16b-52k"):
            fam_src = donor_adapters / fam
            if (fam_src / "peft_lora.safetensors").is_file() and (fam_src / "sidecar_lora.safetensors").is_file():
                fam_dst = dst_adapters / fam
                fam_dst.mkdir(parents=True, exist_ok=True)
                for fn in (
                    "adapter_config.json",
                    "peft_lora.safetensors",
                    "sidecar_lora.safetensors",
                    "persona_cvec.safetensors",
                ):
                    sf = fam_src / fn
                    if sf.is_file():
                        shutil.copy2(sf, fam_dst / fn)
                (fam_dst / "voice_contract.json").write_text(
                    json.dumps(VOICE_CONTRACT_PAYLOAD, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                adapters_attached.append(fam)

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
        "min_cosine_sim": 0.22,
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
            "default_alpha": 0.50,
            "rank": 16,
            "supported_core_families": adapters_attached,
        }
        components["persona_cvec"] = {
            "path": "adapters/persona_cvec.safetensors",
            "weight": 0.04,
            "supported_core_families": adapters_attached,
        }
    manifest["components"] = components
    manifest["conversation_meta"] = {
        "conversational_chat": True,
        "language": "ja",
        "recommended_persona": "ja_natural_default",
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
    p = argparse.ArgumentParser(description="Build pure-data Japanese Conversation & Self-Identity .aimod")
    p.add_argument("--shelf-dir", type=Path, default=None, help="Output shelf directory (default: runtime/mods_shelf)")
    p.add_argument("--no-neural-adapters", action="store_true", help="Build L1+L2 knowledge-only package")
    p.add_argument("--json", action="store_true", help="Print JSON report")
    args = p.parse_args(argv)

    res = build_ja_conversation_mod(
        repo_root=REPO_ROOT,
        shelf_dir=args.shelf_dir,
        include_neural_adapters=not args.no_neural_adapters,
    )
    if args.json:
        print(json.dumps(res, ensure_ascii=False))
    else:
        print(
            f"[JA-MOD] Built {res['mod_id']} -> {res['out_dir']} "
            f"(chunks={res['total_chunks']}, anchors={res['kept_anchors']}, "
            f"adapters={res['adapters_attached']}, {res['elapsed_ms']} ms)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
