# 05_poc_and_eval (Part 4): Antigravity Stage-3 実機言語・口調 Sidecar LoRA / Control Vector ＆ `self_specs` 1ステップ決着プロンプト

作成日: 2026-12-24  
用途: Stage-1C 修正コミット（`fe2621f`）後に、追加パッケージ導入ゼロ（現在の `poc\.venv` のまま）で ① **`self_specs.aimod` 8問の `float16`・1ステップ先読み決着検証** と ② **凍結 `Qwen/Qwen3-1.7B` 実機での終盤4層 `Sidecar LoRA (r=16)`・`Control Vector` ホットスワップ＆知識 `.egm` 同時装着非干渉検証** を Google Antigravity に自律実行させるためのスタートプロンプト。

---

## そのまま貼り付けて使える開始プロンプト

```text
リポジトリルートの GEMINI.md、README.md、02_npu_core/01_NPU_CORE_AND_LANGUAGE_MOD_SPEC.md、および 05_poc_and_eval/results/STAGE1B_AND_STAGE2_AUDIT.md を最初に読み、すべての肥大化防止ルール・ABI不変条件・poc\.venv 実行ルールを遵守してください。

コミット fe2621f にて Stage-1C の構造改善はすでに実装・単体検証済みです：
- `HostRouterFSM`: HTTP 接続コア（`has_hidden_l1_socket=False`）に対する L1 ヒット連動 `< 1 ms` L2 Top-4 自動プリフェッチ（マウント時 1 ステップ化）、L1=0 時の未検索過信・早合点 `ASK_USER` ガード、1行前置きスタブ（`"仕組みは以下の通りです。"` 等）の自動展開
- `openai_core_adapter.py` & `ek_cli.py`: `ASK_USER` 具体日本語例文の廃止（抽象プレースホルダ化）＋ `contains_prompt_echo()` による Prompt-Echo 遮断・偽陽性採点防止
- `TinyEncProjector`: `Seed-A` 異方性中心化統計量の永続バッファ（`anchor_mean`, `context_mean`, `has_centering_stats`）標準内蔵

今回のミッションは、追加依存ゼロ（現在の `poc\.venv` のまま）で Phase 0 → Track A (Stage-1C 実機決着) → Track B (Stage-3 言語・口調 Mod 実機検証 & 知識 `.egm` 同時装着非干渉テスト) を実行し、監査レポートを `05_poc_and_eval/results/STAGE3_SIDECAR_AND_SELFSPECS_AUDIT.md` にまとめることです。

### Phase 0: プリフライト確認（最初に必ず実行）
1. `git status` で作業ツリーがクリーンであることを確認する。
2. `poc\.venv\Scripts\python.exe` で `GEMINI.md` 記載の既存全 8 スイート（計 35 テスト）を実行し、100% PASS することを確認する。

### Track A (Stage-1C 実機決着): `float16` 推論での `self_specs.aimod` 8問 1ステップ先読み再検証
1. Stage-1B 監査知見（Arc 140V XPU の逐次生成は `bfloat16` より `float16` が約 1.6 倍高速）を反映し、`Qwen/Qwen3-1.7B` を **Intel Arc 140V XPU (`float16`, Non-Thinking)** で最小ローカル OpenAI 互換 HTTP サーバーとして起動する。
2. Stage-1 / Stage-1B と同一の **`self_specs.aimod` 8問（`spec_01`〜`spec_08`）** と **Canary 4問（高速回帰確認）** を実行し、Stage-1 (`75.0%`) → Stage-1B (`0.0%`) → Stage-1C の 3 世代比較表を記録する：
   - `self_specs.aimod` 8問の正答率（目標 `>= 87.5% (7/8〜8/8)`）と各問の判定内訳
   - L1 ヒット問における `l2_auto_prefetched=True` 発火率と平均 FSM ステップ数（`2.0 steps → 1.0 step` 半減の実証）
   - 早合点 `ASK_USER` 誤爆件数（目標 `0/8`）、1行スタブ途中終了件数（目標 `0/8`）、簡体字（Qwenese）混入率（`0.0%` 維持）、および `float16` デコード速度（`tok/s`）

### Track B (Stage-3 本丸): 凍結 `Qwen/Qwen3-1.7B` 実機でのゼロ再コンパイル `Sidecar LoRA (r=16)`・`Control Vector` ＆ 知識 `.egm` 同時装着検証
NPU（`Intel AI Boost`）向けの静的グラフ設計へ進む前に、実物の `Qwen/Qwen3-1.7B`（本体重み **100% 凍結、`0/311` 変異テンソル**）上で「終盤層の表層言語・人格アダプタ」と「序中盤層の 256d 知識 `.egm` ソケット」が干渉せず直交合成できるかを定量実証します。

1. 新規スクリプト `poc\poc_b_socket\run_stage3_sidecar_and_cvec.py` を作成する（追加パッケージ導入禁止、`--self-check` フラグで 10 秒以内に終わる CPU 合成モデル単体検証を必ず実装すること）。
2. **実験 3-1：実モデル隠れ状態ノルム計測 ＆ 対照学習不要の `PersonaControlVectorPort` 実測**:
   - `Qwen/Qwen3-1.7B` の `persona_cvec_layers` における実際の隠れ状態 L2 ノルム `||h||_2` を計測し、`cvec_max_norm` / スケール係数 `beta` が過小（効果ゼロ）や過大（Logits 崩壊）にならない適正レンジを特定する。
   - 対照ペア文（例：標準的な硬い解説調 16 文 vs クールで簡潔な戦術オペレーター／エンジニア口調 16 文）の隠れ状態平均差分から Control Vector を抽出して `.safetensors` 化し、未知質問に対する口調シフト効果と `clear_persona_control_vectors()` 後の **`0.000000` (0-ULP 完全一致)** を確認する。
3. **実験 3-2：終盤 4 層 `ZeroRecompileSidecarLoRA (r=16)` の 2 スロット独立学習・`< 2 ms` ホットスワップ検証**:
   - `Qwen/Qwen3-1.7B` 本体は **100% 凍結（`blake2b` ハッシュで変異テンソル 0 個を検証）** したまま、終盤 4 層（Layers 24, 25, 26, 27）の `Sidecar LoRA (r=16)` バッファ相当パラメータ（各スロット `262,144` params ≒ FP16 で約 `524 KB`）のみを Arc 140V XPU (`bfloat16`) で短時間学習し、`.aimod` 互換 `.safetensors` として書き出す：
     - **`Slot-A (base_lang)`**: 特徴的な日本語ペルソナ文体（例：戦術オペレーター／クール口調語尾・一人称・簡潔な日本語リズム）
     - **`Slot-B (domain)`**: 厳格な技術出力フォーマット（例：`[Return] / [Error] / [Align]` 構造化タグ出力スタイル）
   - 学習データと重複しない **完全未知テスト文（Held-out Eval）** に対し、① Unmounted、② `Slot-A` 単体、③ `Slot-B` 単体、④ **`Slot-A + Slot-B` 2スロット同時合成** の 4 条件でターゲット文体 NLL・スタイル指標一致率・簡体字混入率（`0.0%`）・インプレース `bind_language_lora()` 切替時間（`< 2.0 ms` 目標）・`clear_language_lora()` 後の **`0.000000` (0-ULP)** を実測する。
4. **実験 3-3：マイクロカーネル完全同時装着テスト（序中盤 256d 知識 `.egm` ソケット × 終盤 `Sidecar LoRA` / `Control Vector` 直交非干渉証明）**:
   - `Hook-1 (Layer 4)` / `Hook-2 (Layer 16)` の 256d 記憶ソケットに架空 API `.egm` カートリッジを `mmap` マウントした状態（追加プロンプト 0 token）で、さらに終盤層 `Layer 24〜27` の `Sidecar LoRA`（および適切な強度の `Control Vector`）を **同時に ON** にする。
   - **「知識 `.egm` 単体装着時」と「知識 `.egm` ＋ 口調 Sidecar 同時装着時」で、架空 API の事実想起精度（`return_type` 先頭トークン正答率 / NLL）が劣化せず維持されるか**、および一般文 50 文での Null-Safe ゲート誤発火率（`< 0.5%`）と全アンマウント 0-ULP 復元を実測記録する。

### 完了条件と成果物
- モデルの巨大重みや一時生成バイナリ（`.safetensors`, `.egm`, `.db`, `.aimod`）は `.gitignore` 通り一切 Git にステージング・コミットしないこと。
- 実験条件・`self_specs` 3世代比較表・Sidecar 2スロット合成＆`.egm` 直交非干渉スコア表・NPU 静的グラフ化に向けた知見（「さらに削れる点／足すべき点」）を `05_poc_and_eval/results/STAGE3_SIDECAR_AND_SELFSPECS_AUDIT.md` に記録する。
- 最後に既存の全 8 スイート ＋ `run_stage3_sidecar_and_cvec.py --self-check` の計 9 スイートすべてが PASS（終了コード 0）することを確認して報告すること。
```
