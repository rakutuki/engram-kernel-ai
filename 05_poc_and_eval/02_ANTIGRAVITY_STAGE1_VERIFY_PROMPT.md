# 05_poc_and_eval (Part 2): Antigravity 第1回・実モデル検証スタートプロンプト (Stage-1 Real-Model Audit)

作成日: 2026-12-23  
用途: Google Antigravity で `<WORKSPACE_ROOT>` を開き、実物の小型 LLM / ローカル推論サーバーを用いた最初の定量検証を自律実行させるためのスタートプロンプト。

---

## そのまま貼り付けて使える開始プロンプト

```text
リポジトリルートの GEMINI.md、README.md、および 05_poc_and_eval/01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md を最初に読み、すべての肥大化防止ルール・ABI不変条件・poc\.venv 実行ルールを遵守してください。

今回のミッションは、完成済みの poc/ リファレンス実装（現在モック/ミニモデルで計26テスト全通過）に対し、「実物の小型LLM」を接続して Stage-1 定量検証を実行し、監査レポートを 05_poc_and_eval/results/STAGE1_REAL_MODEL_AUDIT.md にまとめることです。

### Phase 0: プリフライト確認（最初に必ず実行）
1. `git status` で作業ツリーがクリーンであることを確認する。
2. `poc\.venv\Scripts\python.exe` で `poc\tests\` 配下の既存4テストスクリプト（計26項目）をすべて実行し、ベースラインが 100% PASS することを確認する。

### Track A: PoC-A 実ローカルLLMサーバー（OpenAI互換）でのトリアージ＆カナリア検証
1. ローカルまたはLAN内で稼働中（かつベンチ競合のないアイドル状態）の OpenAI 互換推論エンドポイント（例: `:8080` 等）があるか確認する。もし稼働中のサーバーが無ければ、Track B で導入する `transformers` 小型モデルをラップした最小ローカル HTTP テストランナーを一時起動してよい。
2. `poc\ek_cli.py bench`（必要に応じて問題数を 12〜24 問へ拡張）および `self_specs.aimod`（本リポジトリ自身の仕様書10本を `ek_cli.py compile` したもの）を用いた質問テストを実行し、以下を実測記録する：
   - 未装着時の無知自覚率（架空 `AetherFlux3D` API のエラーコード等を捏造しないか）
   - `canary_sdk.aimod` ホットマウント時間（ms）とマウント後の正答率
   - アンマウント直後の記憶リーク率（0% になるか）
   - 4値 JSON `MicroDecisionFrame` の構文成功率（`<think>` 除去やフォールバック発火回数を含む）と、日本語出力の自然さ（簡体字混入 / Qwenese の有無）

### Track B: PoC-B 実オープン小型モデル（1B〜1.7B級）での 256d 記憶ソケット接ぎ木ミニ実験
1. `poc\.venv` に `uv pip install` で `transformers` と `safetensors`（およびこのマシンの `Intel Arc 140V` XPU が使える場合は PyTorch `xpu` wheel、難しければ CPU でも短時間で回る設定）を導入する。※NVIDIA CUDA 版 wheel は絶対に入れないこと。
2. 認証トークン不要で取得できる軽量オープンモデル（例: `HuggingFaceTB/SmolLM2-1.7B-Instruct` または `Qwen/Qwen3-1.7B`、利用可能なら `google/gemma-3-1b-it`）を1つ選び、`poc\poc_b_socket\run_hf_grafting_mini.py` を新規作成する。
3. **ベースモデル重みは 100% 凍結（`requires_grad=False` 厳守）**したまま、`EngramKernelGraft` で `Hook-1` / `Hook-2` の 256d 双線形コサイン Null-Safe ソケットを接ぎ木し、架空 `AetherFlux3D` API ペア（16〜24件）でソケット部のみを短時間（数分以内）学習させる。
4. 学習後の 256d ベクトルを実ファイル `.egm` として書き出し、`EgmCartridge` (`mmap`) + `RollingSpanHasher` 経由でマウントして以下を実測する：
   - `.egm` 未装着時の対象トークン正解率 / 平均 NLL（負の対数尤度）
   - `.egm` マウント時（追加プロンプト 0 token）の対象トークン正解率 / 平均 NLL の改善幅
   - 無関係な一般文 50 文を流した際の Null-Safe ゲート誤発火率（`< 0.5%` 目標）とベース出力 Logits との乖離（完全スルー性）

### 完了条件と成果物
- モデルの巨大重み（`.safetensors`, `.egm`, `.db`）は `.gitignore` 通りコミットしないこと。
- 実行条件・使用モデル・定量スコア表・発見した課題や改善提案（「さらに削れる点／足すべき点」）を `05_poc_and_eval/results/STAGE1_REAL_MODEL_AUDIT.md` に記録する。
- 最後に既存の 26 テスト＋新規スクリプトのセルフチェックがすべて PASS していることを確認して報告すること。
```
