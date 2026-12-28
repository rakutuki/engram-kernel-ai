# 05_poc_and_eval (Part 5): Antigravity Stage-4 `Intel AI Boost` (48 TOPS NPU) 常駐コア化・`IEngineBackend` HAL 実機検証プロンプト

作成日: 2026-12-24  
用途: Stage-3 監査および `PersonaControlVectorPort` 相対ノルム／フェーズゲート・`SlimHybridDB` `top_k=6` / IDF-RRF 改善コミット後に、本プロジェクトの第一目標である **Copilot+ PC 48 TOPS NPU (`Intel(R) AI Boost`) 上での約 1.0 GB 枠 INT4 常駐・GPU 負荷ゼロ推論・`IEngineBackend` 4メソッド HAL・NPU 静的グラフ外部アダプタポート** を Google Antigravity で実機検証させるためのスタートプロンプト。

---

## そのまま貼り付けて使える開始プロンプト

```text
リポジトリルートの GEMINI.md、README.md、00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md、および 05_poc_and_eval/results/STAGE3_SIDECAR_AND_SELFSPECS_AUDIT.md を最初に読み、すべての肥大化防止ルール・ABI不変条件・poc\.venv 実行ルールを遵守してください。

Stage-3 監査で得られた知見は以下の通りリファレンス実装へ統合済みです：
- `PersonaControlVectorPort` / `EngramKernelGraft`: 動的隠れ状態ノルム連動モード（`relative_to_hidden=True`, `max_rel_norm=0.12`）および JSON/API/コード出力時に 0-ULP バイパスする `cvec_phase_gate` を実装済み
- `SlimHybridDB` / `HostRouterFSM`: 漢字・カタカナ分離抽出＋単語別 IDF-RRF＋2文字熟語照合＋仕様表ブースト＋`top_k=6` 化により、`self_specs.aimod` 8問（`spec_01` 264B・`spec_04` `.dll/.so` 含む）の L2 Top-6 根拠到達率 `8/8 (100.0%)` を単体検証済み

今回のミッション（Stage-4）は、この Core Ultra 7 258V マシンの **`Intel(R) AI Boost` (48 TOPS NPU)** と **`Intel(R) Arc(TM) 140V` (iGPU)** 上で OpenVINO を用いた `IEngineBackend` 最小 4 メソッド HAL を実装・実測し、監査レポートを `05_poc_and_eval/results/STAGE4_NPU_HAL_AND_FOOTPRINT_AUDIT.md` にまとめることです。

### Phase 0: プリフライト ＆ OpenVINO NPU デバイス確認
1. `git status` で作業ツリーがクリーンであることを確認し、`GEMINI.md` 記載の既存全 9 スイート（計 38 テスト）が 100% PASS することを確認する。
2. `poc\.venv` に `uv pip install` で OpenVINO 実行・INT4 量子化に必要な最小公式パッケージのみ（例: `openvino`, `openvino-genai`, 必要に応じて `nncf` または `optimum-intel` — NVIDIA CUDA 系や LangChain 等の重いフレームワークは厳禁）を導入し、`openvino.Core().available_devices` で **`NPU` (`Intel(R) AI Boost`)** と **`GPU` (`Intel(R) Arc(TM) 140V`)** が認識されることを確認する。

### Track 4-A: `IEngineBackend` 4メソッド HAL 実装 ＆ `Intel AI Boost` NPU INT4 常駐・`self_specs` 8/8 実機検証
1. `00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md` §4 の仕様通り、最小 4 メソッド（`load_core`, `bind_adapters`, `pin_engram_to_device`, `step` ＋ `EngineCapabilities`）を持つ Python リファレンス HAL `poc\ek_core\engine_hal.py` を実装する：
   - PyTorch 接ぎ木バックエンド（`PyTorchGraftBackend`）と OpenVINO NPU/GPU バックエンド（`OpenVINOEngineBackend`）の双方が同一 `IEngineBackend` 契約を満たし、まったく同じ `.aimod` パッケージ（`One Cartridge, Any Engine Tier`）を変換ゼロでマウントできる構造にする。
2. `Qwen/Qwen3-1.7B` を INT4（W4）OpenVINO 形式へ変換して `.gitignore` 対象のローカルキャッシュ（`poc\.cache\ov_models\`）へ配置し、`CACHE_DIR`（コンパイル済み NPU blob キャッシュ）を有効化したうえで、**`device="NPU"` (`Intel AI Boost`)** と **`device="GPU"` (`Intel Arc 140V` INT4)** の両方で以下を実測比較する（以前の Stage-3 PyTorch XPU `float16` `6.65 tok/s` とも横比較すること）：
   - INT4 モデルディスクサイズ（MB）と推論時のプロセス Working Set / Private RAM 増分（**目標：約 `1.0〜1.3 GB` 枠内**）
   - 初回 NPU グラフコンパイル時間（Cold）と、2回目以降のキャッシュ済み NPU blob ロード時間（Warm）
   - Prefill TTFT（ms）および逐次生成スループット（`tok/s`）の `NPU` vs `Arc 140V GPU (INT4)` vs `PyTorch XPU (FP16)` 比較表
3. `OpenVINOEngineBackend (device="NPU")` を `HostRouterFSM` の `LocalCoreInterface` アダプタ経由で直結（HTTP オーバーヘッドなし）し、**Canary 4〜12問** および **`self_specs.aimod` 8問（`spec_01`〜`spec_08`）** を **48 TOPS NPU 実機** で実行する：
   - 改善済み L2（`top_k=6` + IDF-RRF）により `self_specs.aimod` 8問が Stage-1C の `6/8 (75.0%)` から **`7/8〜8/8 (87.5%〜100%)`** へ到達するか実測する。
   - 未装着捏造率（`0.0%`）・マウント後 1 ステップ先読み決着・アンマウント後リーク率（`0.0%`）・簡体字混入率（`0.0%`）を記録する。

### Track 4-B: NPU 静的シェイプ・ゼロ再コンパイル外部ポート（`256d Socket` + `Sidecar LoRA r=16` + `Phase-Gated Relative CVec`）シリコン実証
`Intel AI Boost` NPU は静的シェイプ（Static Shape）グラフを前提とします。本プロジェクト独自の「再コンパイルなし `< 1 ms` アダプタ差し替え」が **実物の NPU シリコン上で本当に再コンパイル 0 回で動くか** を検証します。

1. 新規検証スクリプト `poc\poc_b_socket\run_stage4_npu_hal_verify.py` を作成する（`--self-check` フラグで 10 秒以内に終わる高速検証モードも実装すること）。
2. `Qwen3-1.7B` と同次元（`d_model=2048, d_engram=256, d_gate=64, r=16`、固定バケット長 `S_bucket`）のデコーダブロック＋外部ポート群（① `EngramNullSafeSocket` 双線形コサイン ReLU ゲート、② `ZeroRecompileSidecarLoRA` 2スロット `A/B/alpha` 外部入力テンソル、③ Stage-3 知見を反映した `||h||_2` 相対スケール＆`cvec_phase_gate` スカラー入力付き `PersonaControlVectorPort`）を OpenVINO 静的シェイプ IR グラフとして構築し、**実機 `device="NPU"` (`Intel AI Boost`)** へ一度だけ `compile_model()` する。
3. コンパイル済み NPU `CompiledModel` を一切再コンパイルせずに、推論リクエストの入力テンソル（`InferRequest` バッファ）だけを差し替えて以下を実測証明する：
   - **再コンパイル 0 回（`0.0 ms`）** のまま `.egm` 256d ベクトル・Sidecar `Slot-A/Slot-B` 行列・`cvec_phase_gate (0.0 <-> 1.0)` を `< 1.0 ms` でホットスワップできること
   - 全 OFF（`zero_mask=True, alpha=0, cvec_phase_gate=0`）時と ON 時の PyTorch FP32 リファレンス出力との数値一致度（コサイン類似度 / 最大絶対誤差）および NPU 1回あたりの実行レイテンシ（ms）

### 完了条件と成果物
- 量子化モデル・OpenVINO IR・NPU キャッシュ（`*.xml`, `*.bin`, `*.blob`, `.safetensors`, `.egm`, `.db`, `.aimod`, `poc/.cache/`）は `.gitignore` 通り一切 Git にステージング・コミットしないこと。
- 実測メモリ容量（1GB枠検証）・Cold/Warm NPU ロード時間・`NPU` vs `Arc 140V INT4` 速度表・`self_specs` 8問スコア・NPU 静的ポートホットスワップ実測・今後の課題（「さらに削れる点／足すべき点」）を `05_poc_and_eval/results/STAGE4_NPU_HAL_AND_FOOTPRINT_AUDIT.md` に記録する。
- 最後に既存の全 9 スイート ＋ `run_stage4_npu_hal_verify.py --self-check` の計 10 スイートすべてが PASS（終了コード 0）することを確認して報告すること。
```
