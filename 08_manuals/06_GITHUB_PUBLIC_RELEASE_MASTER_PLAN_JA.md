# `engram-kernel-ai` (v0.7.0) × `reverie-core` (v0.3.1) GitHub 一般公開マスタープラン

本書は、ローカル開発・実機検証を完遂した **`engram-kernel-ai v0.6.0`（`1da0390`）** と **`reverie-core v0.3.0`（`9cf83b9`）** を、**「第三者が `git clone` してから 5 分以内に自分の Windows PC（NPU 搭載機でも一般的な GPU / CPU PC でも）で動かせる OSS」** として安全に GitHub へ同時公開するためのマスター設計書です。

## 1. 全体リリース構成と公開順序

| リポジトリ | 公開準備マイルストーン | 推奨ライセンス | 役割と公開時の訴求軸 |
| :--- | :--- | :--- | :--- |
| `engram-kernel-ai` | **Stage-21 (`v0.7.0` Public Beta)** | **Apache-2.0**（＋ Qwen3 派生重み用 `NOTICE`） | 「One Cartridge, Any Engine Tier」純粋データ `.aimod` マイクロカーネル AI 基盤（48 TOPS NPU 常駐・`NPU -> GPU -> CPU` 自動縮退・`0%`-GPU 画面 OCR・文単位ストリーミング TTS・`41.88 ms` プリエンプション） |
| `reverie-core` | **Phase 3.1 (`v0.3.1` Public Beta)** | **Apache-2.0** | 3D ゲーム裏で GPU 負荷 `0%` で常駐し、50 Hz 口パク＆ストリーミング会話しながら裏でビルドログ調査を並列処理する 2.5D 相棒オーケストレータ（汎用リグ標準同梱・個人資産/記憶は `runtime/` 完全分離） |
| Hugging Face Hub（重み配布先） | `<HF_NAMESPACE>/engram-kernel-52k-ov` | **Apache-2.0**（Qwen3-1.7B 準拠） | 52K 語彙スライス＆0-Decode Triage 融合済み OpenVINO INT4 IR（28L `balanced` 約 `0.95 GB` ／ 24L `ultra-slim` 約 `0.72 GB`）＋ 標準サンプル `.aimod` パック |

推奨する実行順序は以下の 4 ステップです。
1. **`engram-kernel-ai` で Stage-21（`v0.7.0`）を実行**：`SETUP-ENGRAM.bat`、軽量ランタイム依存分離（`requirements-runtime.txt`）、重み自動取得＆HF 出荷バンドル生成（`bootstrap_models.py`）、`NPU -> GPU -> CPU` 自動フォールバック（非 NPU への `NPUW_*` プロパティ誤注入防止）、日英 `README` 刷新、非破壊クリーン公開エクスポート（`export_public_repo.py`）を実装・検証。
2. **`reverie-core` で Phase 3.1（`v0.3.1`）を実行**：`SETUP-REVERIE.bat`、上流未起動でも `/avatar` と `/ui` を即体験できるデモモード導線、日英 `README` 刷新、`GEMINI.md` / `docs/prompts/` のローカル絶対パス抽象化、非破壊クリーン公開エクスポートを実装・検証。
3. **Hugging Face Hub へ重みバンドルをアップロード**：Stage-21 が生成するゼロ PII 検証済み出荷フォルダを `hf upload` で公開し、`runtime/models_manifest.json` の取得 URL で実ダウンロード E2E を 1 回確認。
4. **クリーン公開エクスポート先（`dist_public/`）から GitHub へ初回 Push ＆ 15 秒デモ動画公開**：手元の開発用 `main` 履歴（全タグ `v0.1.0〜v0.6.0`）を一切壊さず、全履歴 `git log -p` 監査を通過したクリーンリポジトリを公開リモートへ Push。

## 2. 5 大技術課題の解決アーキテクチャ

### 2.1 ワンクリック `SETUP.bat` と「軽量ランタイム依存」の分離
初見ユーザーが最も離脱しやすいのが「数 GB の学習用 PyTorch 依存ダウンロード待ち」です。
- **`requirements-runtime.txt`（標準・軽量、約 350 MB）**：`openvino`, `openvino-genai`, `openvino-tokenizers`, `safetensors`, `numpy`, `psutil` のみに限定。`SETUP-ENGRAM.bat` は既定でこちらのみをインストールするため、1 分前後で仮想環境構築が完了します。
- **`requirements-studio-optional.txt`（Mod Studio LoRA 学習用・任意）**：ローカル GPU で新規 LoRA を学習したい開発者のみが `SETUP-ENGRAM.bat --with-studio` で追加導入する二段構成にします。
- **既存開発環境の絶対保護**：`SETUP-ENGRAM.bat` / `SETUP-REVERIE.bat` は既存の仮想環境（`poc\.venv` / `.venv`）が存在する場合は勝手に上書き・再作成せず、`--verify-only` や一時ディレクトリ指定テストができるべき等設計とします。

### 2.2 コア重み配布の 3 モード解決（`bootstrap_models.py`）
Hugging Face アップロード前後のどちらでも破綻しないよう、`runtime/models_manifest.json` に基づく 3 モードを備えます。
1. **`local-verify`（ローカルキャッシュ検証）**：すでに `poc/.cache/ov_models/` に有効な IR があれば `< 0.5 秒` で検証完了。
2. **`hf-download`（標準ユーザー向け HTTPS 取得）**：Python 標準ライブラリ `urllib.request`（`Range` レジューム＋SHA-256 検証付き、追加パッケージ不要）で Hugging Face Hub から INT4 IR と初期 `mods_shelf/*.aimod` を自動配置。
3. **`build-from-stock`（再現性・監査向けローカル生成）**：公式 `Qwen/Qwen3-1.7B` から Stage-12/13 の 52K 語彙スライス＆OpenVINO INT4 変換をローカル再現するフォールバック導線。さらに公開準備用として、手元の検証済み 28L / 24L IR から `MODEL_CARD.md`・`LICENSE`・`NOTICE`・SHA-256 マニフェスト付きのアップロード用フォルダを一発生成する `--prepare-hf-bundle` も同梱します。

### 2.3 NPU 非搭載 PC の `NPU -> GPU -> CPU` 自動フォールバック
GitHub 訪問者の大多数を占める「一般的なゲーミング PC（NVIDIA / AMD / Intel Arc GPU）やノート PC（CPU のみ）」でもそのまま体験できるよう、推論デバイス解決器 `device_resolver.py` を導入します。
- **`--ov-device auto`（公開既定値）**：`openvino.Core().available_devices` をプローブし、`NPU` → `GPU` → `CPU` の優先順で自動選択します（ベンチマーク用に特定デバイスを強制したい場合は `--strict-device` で従来通りエラー停止可能）。
- **OpenVINO プラグイン固有プロパティの厳密フィルタリング（重要）**：`NPU_USE_NPUW` や `NPUW_LLM_*` などの NPU 専用設定キーを `GPU` や `CPU` プラグインに渡すと OpenVINO C++ 例外が発生するため、選択先が `NPU` 以外のときは `NPU*` プロパティを自動除外します。
- **アダプタ＆ストリーミング互換縮退**：`GPU` / `CPU` フォールバック時も `StreamingStatus` による文単位ストリーミング TTS と `P0/P1/P2` プリエンプションをそのまま動作させ、Cockpit ヘッダと `Setup Doctor` に現在の実効デバイス（例：`Device: GPU (Auto-Fallback from NPU)`）を明示します。

### 2.4 開発履歴を壊さない「非破壊クリーン公開エクスポート」と全履歴 PII 監査
手元の開発リポジトリで直接 `git filter-repo` 等を走らせると、これまでの検証マイルストーンタグ（`v0.2.0〜v0.6.0` / `v0.1.0〜v0.3.0`）の署名・ハッシュが壊れます。これを防ぐため以下の安全手順を採ります。
1. **現役ツリー（`main`）のパス抽象化**：`GEMINI.md` やプロンプト文書、設定テンプレート内に残っているローカル絶対パス（`C:\Users\<USER>\...`）や実 LAN IP を `<WORKSPACE_ROOT>`・`<LAN_UPSTREAM_HOST>` へ置換して通常コミットします。
2. **`export_public_repo.py` によるクリーン公開用リポジトリ出力**：指定出力先（例：`..\dist_public\engram-kernel-ai-public`）へ Git 追跡対象ファイル（公開除外リストを除いたクリーンツリー）を書き出して新規 `git init` ＋ 初期公開コミットを作成します。
3. **自動公開ゲート監査（`verify_public_export.py`）**：出力された公開用リポジトリに対して `git log -p --all` 全文スキャンを実行し、① OS ユーザー名（大文字小文字無視）`0` 件、② 実プライベート LAN IP `0` 件（明示許可された RFC 5737 `192.0.2.*` または単体テスト用ダミー IP のみ許容）、③ `10 MB` 超のバイナリ混入 `0` 件、④ `.aimod` キャッシュ・`.db`・`avatar.local.json` 混入 `0` 件、⑤ `LICENSE` 存在を機械判定してからでないと PASS しません。

### 2.5 日英バイリンガル README 刷新と研究年表の分離
- **トップ `README.md`（英語・グローバル標準）＋ `README.ja.md`（日本語）**：冒頭 1 行目に言語切替リンクを置き、「15 秒デモ GIF 枠 ＋ 30 秒で分かるアーキテクチャ図 ＋ Windows 3 コマンド起動手順 ＋ 実機 48 TOPS NPU ベンチマーク表 ＋ 相棒リポジトリ相互リンク」へ凝縮します。
- **研究開発クロニクルの保存**：`engram-kernel-ai` の貴重な Stage 1〜20 実機監査リンク集は 1 文字も削らず `docs/RESEARCH_CHRONOLOGY_JA.md` へ移設し、両 README からリンクします。

## 3. ライセンス整合性チェックメモ

- **本体コード（両リポジトリ）**：**Apache License 2.0** を推奨します。特許条項が含まれており、企業の OpenVINO / Godot 開発者も安心して試用・コントリビュートできます。
- **同梱 `.aimod` カートリッジ**：純粋データ（自社作成シード＆合成データ由来の LoRA / `.egm` / `.db`）のため **Apache-2.0** で統一可能です。
- **52K スリムコア重み（Hugging Face 配布物）**：ベースモデル `Qwen/Qwen3-1.7B` が **Apache-2.0** ライセンスであるため、派生重み（語彙スライス・蒸留・INT4 量子化モデル）も **Apache-2.0** として合法的に再配布可能です。Apache-2.0 第 4 条に従い、重みバンドルとリポジトリ直下の `NOTICE` ファイルに「Derived from Qwen/Qwen3-1.7B (Copyright Alibaba Cloud, Apache License 2.0) — modified via 52K BPE vocabulary slicing, 0-Decode Triage head fusion, and OpenVINO INT4 quantization」と明記します。
