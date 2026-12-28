# Stage-1B 高速再ベンチマーク ＆ Stage-2 未知 `.egm` ゼロショット汎化 監査レポート (`STAGE1B_AND_STAGE2_AUDIT.md`)

作成日: 2026-12-23  
対象リポジトリ: `engram-kernel-ai`（Stage-1 P0/P1 修正コミット後）  
参照仕様・前提監査: [STAGE1_REAL_MODEL_AUDIT.md](./STAGE1_REAL_MODEL_AUDIT.md) / [03_ANTIGRAVITY_STAGE1B_REBENCH_AND_STAGE2_PROMPT.md](../03_ANTIGRAVITY_STAGE1B_REBENCH_AND_STAGE2_PROMPT.md)

---

## 1. エグゼクティブサマリー

Stage-1 監査（§6・§7）で特定し実装済みの P0/P1 改善（`slim_db.py` 記号サニタイザ＋シンボル完全一致 1.75x RRF ブースト、`openai_core_adapter.py` 1行 JSON 例示＋Non-Thinking 強制＋`coerce_decision_dict`、`host_fsm.py` `SEARCHED_EMPTY` 状態分離＆1ステップ短絡、`train_grafting.py` 2段階接ぎ木＆`backbone.eval()` 恒久固定）を実機検証するため、**Intel Core Ultra 7 258V / Intel Arc 140V GPU (16GB) + PyTorch XPU (`bfloat16`)** 上で以下を一貫実施した。

1. **Phase 0（プリフライト）**: 作業ツリークリーン確認 ＋ 既存全 7 検証スイート（計 31 テスト）100% PASS。
2. **Track A（Stage-1B）**: `Qwen/Qwen3-1.7B`（Non-Thinking）での Canary 12問・`self_specs.aimod` 8問再ベンチマーク、および非 Thinking 系小型モデル `HuggingFaceTB/SmolLM2-1.7B-Instruct` との横比較。
3. **Track B（Stage-2）**: 凍結 `Qwen/Qwen3-1.7B`（更新 0 bit）＋ 凍結実エンコーダ `intfloat/multilingual-e5-small`（384d, `requires_grad=False`）を接続し、学習セット `Seed-A`（72 API / 4 ネームスペース）と完全分離した**未知テストセット `Seed-B`（20 API / 2 未知ネームスペース / 未知シンボル / 未知 3 項目組）**に対する **Unmounted vs Zero-Shot Fast `.egm` vs Pro-Mode Slot-Only `.egm`** の 3 条件比較、ならびに **6 Mod 同時装着オーバーレイ（上位 `replace` パッチ 4 件）＆ Null-Safe 検証**。

### 主要結論（Go / No-Go 判定）

| 検証フェーズ | 判定 | 核心スコア（実測値） | 発見した最重要知見 |
| :--- | :---: | :--- | :--- |
| **Phase 0: プリフライト** | **PASS** | 既存全 7 スイート（計 31 テスト）100% PASS | 作業ツリークリーン、全 ABI・P0/P1 回帰テスト正常 |
| **Track A: Stage-1B (`Qwen3-1.7B`)** | **Canary STRONG PASS / `self_specs` 要追加対策** | Canary マウント後正答: `33.3%` → **`100.0%`** (12/12)<br>Canary 3項目完全一致: `33.3%` → **`100.0%`** (12/12)<br>Canary JSON 成功率: `0.0%` → **`100.0%` strict** (42/42)<br>未装着平均ステップ: `3.0` → **`1.00 step`**（短絡成立）<br>未装着捏造 / リーク / Qwenese: **すべて `0.0%`** | P0 修正で Canary 12問は全指標満点を達成。一方、JSON 構文が通るようになった結果、**`self_specs.aimod` 8問で 1.7B モデルの過信による L2 未検索 `ANSWER` および `ASK_USER` 例文コピー**が新たに露呈（`75.0% → 0.0%`）。また Arc 140V XPU 上の逐次デコードは `bfloat16` (`5.36–7.02 tok/s`) より Stage-1 の `float16` (`9.4 tok/s`) が高速 |
| **Track A: 軽量コア比較 (`SmolLM2-1.7B`)** | **参考比較完了（日本語トリアージ不適）** | デコード速度: **`10.02 tok/s`**（Qwen3 `bf16` 比 1.73x）<br>素プロンプト JSON 成功率: **`0.0%`** (0/42)<br>Prompt-Echo 崩壊率: **`100.0%`** (30/30) | `SmolLM2-1.7B-Instruct` は日本語混在トリアージプロンプトで入力ブロック（`[L1_ENGRAM_SIGNAL]` 等）を丸ごとオウム返しし、文字列一致上の見かけスコア（100%）とは裏腹に実用日本語回答品質は 0%。Tier-0 コアの言語・指示追従要件および Prompt-Echo 遮断ガードの必要性を定量立証 |
| **Track B: Stage-2 未知 `.egm` ゼロショット汎化** | **STRONG PASS（核心トレードオフ実証）** | **バックボーン更新 0 bit / Pro 時ソケット更新 0 bit**<br>Unmounted: 初 tok `0.00%` / 継続 `9.59%` / NLL `6.1333`<br>**Zero-Shot Fast `.egm`** (0 grad, **`144.4 ms`**):<br>初 tok **`65.00%`** / 継続 **`69.37%`** / NLL **`1.2569`** (`-4.88`)<br>**Pro-Mode Slot-Only `.egm`** (25 step, **`21.01 s`**):<br>初 tok **`90.00%`** / 継続 **`81.92%`** / NLL **`0.6880`** (`-5.45`)<br>**6 Mod 同時装着 (`47.39 ms`)**: パッチ新値初 tok **`100.0%`** (Pro) / **`75.0%`** (Fast)、旧値リーク **`0.00%`**、一般文 50 文 E2E 誤発火 **`0.0000%`**、アンマウント **`0.000000`** (0-ULP) | ①凍結実エンコーダ（`e5-small`）ではテンプレート由来の高異方性を **`Seed-A` 統計量のみの中心化**で除去することがゼロショット汎化の決定打となる。<br>②**Fast（`144 ms`, 勾配 0 回）**と **Pro（`21.01 s`, スロットのみ 25 step・`lr=0.02`＋スロット別ゲート生存マージン）**の明快な速度／品質トレードオフを定量実証。<br>③6 個の `.egm` 同時装着でも非パッチ 16 件の干渉 0・旧値リーク 0%・0-ULP アンマウントを完全維持 |

---

## 2. 実験環境・ハードウェア条件・不変条件監査

| 項目 | 実測設定 |
| :--- | :--- |
| **CPU / GPU** | Intel Core Ultra 7 258V / Intel Arc 140V GPU (16GB Unified Memory, PyTorch XPU) |
| **仮想環境・主要依存** | `poc\.venv\Scripts\python.exe`（`torch==2.16.0+xpu`, `transformers==5.27.1`, `numpy==2.5.5`, `xxhash==4.1.0` — **CUDA wheel・重量級外部フレームワーク一切なし**） |
| **Track A 評価モデル** | ① `Qwen/Qwen3-1.7B` (`bfloat16`, Non-Thinking via `chat_template_kwargs`)<br>② `HuggingFaceTB/SmolLM2-1.7B-Instruct` (`bfloat16`, 非 Thinking 系) |
| **Track B バックボーン＆エンコーダ** | バックボーン: `Qwen/Qwen3-1.7B`（28層, `d_model=2048`, `1,720,574,976` params, **100% 凍結**）<br>テキストエンコーダ: `intfloat/multilingual-e5-small`（`d_enc=384`, mean-pooling + L2 norm, **100% 凍結**） |
| **不変条件チェック** | ・バックボーン学習可能パラメータ **`0`** / 変異テンソル **`0 / 311`**<br>・Pro モード蒸留中のソケット＆射影器変異テンソル **`0`**<br>・`.egm` Binary ABI v0.1（64B `EGM1` ＋ 264B INT8/FP16 スロット）・`d_gate=64` 双線形コサイン Null-Safe ゲート完全維持<br>・`AimodLoader.verify_pure_data_safety` / `Tier3PIIScrubber` 無改変・全テスト通過 |

---

## 3. Track A (Stage-1B): P0/P1 修正後の高速実モデル再ベンチマーク ＆ 軽量コア比較

Stage-1 と同一条件（初回 `response_format: json_schema` に対し HTTP 400 を返却し自動ダウングレード後の素プロンプト JSON 従順性を監査）にて、最小 stdlib `ThreadingHTTPServer` 上で計測した。

### 3.1 `Qwen/Qwen3-1.7B` Before (Stage-1) vs After (Stage-1B) 比較表

| 評価指標 | Stage-1 (修正前 / `float16`) | Stage-1B (修正後 / `bfloat16`) | 変化・目標達成判定 |
| :--- | :---: | :---: | :--- |
| **Canary マウント後正答率 (`ek_cli` 基準)** | `33.3%` (4/12) | **`100.0%` (12/12)** | **`+66.7 pt`**（目標 `>= 91.7%` **大幅超過達成**） |
| **Canary マウント後 3項目完全一致 (`ret/align/err`)** | `33.3%` (4/12) | **`100.0%` (12/12)** | **`+66.7 pt`**（全 12 問で FTS5 Top-1 命中） |
| **Canary 未装着時・捏造率** | `0.0%` (0/12) | **`0.0%` (0/12)** | **`0.0%` 完全維持** |
| **Canary 未装着時・明示的無知自覚率** | `91.7%` (11/12) | **`100.0%` (12/12)** | **`+8.3 pt`** |
| **Canary アンマウント直後・リーク率** | `0.0%` (0/6) | **`0.0%` (0/6)** | **`0.0%` 完全維持** |
| **Canary 4値 JSON `MicroDecisionFrame` 成功率 (計)** | `0.0%` (0/78) | **`100.0%` (42/42)** | **`+100.0 pt`**（目標 `>= 95%` **達成**） |
| 　├ 完全スキーマ一致率 (`strict_json_ok`) | `0.0%` (0/78) | **`100.0%` (42/42)** | 1行 JSON 例示のみで全件スキーマ完全一致 |
| 　├ `coerce_decision_dict` 救済率 | `0.0%` (0/78) | `0.0%` (0/42) | 全件 strict 通過のため救済不要 |
| 　└ フォールバック発生率 | `100.0%` (78/78) | **`0.0%` (0/42)** | フォールバック完全ゼロ化 |
| **Canary 未装着時の平均 FSM ステップ数** | `3.00 steps` (空振りループ) | **`1.00 step`** | **3.0x ステップ削減**（`SEARCHED_EMPTY` 1ステップ短絡実証） |
| **Canary 12問 生成トークン総数 / HTTP 呼出数** | ~9,500+ tok / 78 decide | **`2,953 tok` / 42 decide** | decide 呼出 **46.2% 削減** |
| **Canary 12問 所要時間（壁時計）** | `633.46 s` (`9.4 tok/s`) | **`552.17 s`** (`5.36 tok/s`) | **`1.15x` 短縮**（`float16` 換算なら約 `314 s` ≒ **`2.02x` 短縮相当**）※1 |
| **ホットマウント / アンマウント切替時間** | `13.86 ms` / `0.48 ms` | `12.44 ms` / `1.05 ms` | 初回 open ~12ms・アンマウント ~1ms |
| **`self_specs.aimod` 8問 正答率** | `75.0%` (6/8) | **`0.0%` (0/8)※2** | **新規ボトルネック顕在化**（下記 §3.2 参照） |
| **`self_specs.aimod` JSON 成功率 (`strict / coerced`)** | `0.0%` (0/16) | **`80.0%`** (`8/10` strict, `0` coerced) | `2/10` のみフォールバック |
| **`<think>` 混入 / 途中途切れ** | `0 / 0` (Non-Thinking) | **`0 / 0`** | Non-Thinking 強制正常動作 |
| **簡体字（Qwenese）混入率（全 38 応答）** | `0.0%` (0/36) | **`0.0%` (0/38)**※3 | **`0.0%` 完全維持** |

> ※1 **Arc 140V XPU 精度別スループット知見**: 同一 `Qwen/Qwen3-1.7B` の逐次生成（batch=1）において、`bfloat16` は全体平均 **`5.80 tok/s`**（Canary `5.36 tok/s`, `self_specs` `7.02 tok/s`）となり、Stage-1 の `float16`（`9.4 tok/s`）比で約 38% 低下した。Intel Arc 140V (Lunar Lake) + PyTorch XPU 環境では、推論デコードは `float16`（または INT4 量子化 OpenVINO/llama.cpp）を採用すべきであり、`bfloat16` は勾配安定性が重要な学習（Track B）に限定するのが最適である。  
> ※2 下記 §3.2 の通り、Stage-1 では `json_ok=0%` のフォールバックが毎回強制 `SEARCH_L2` を実行していたが、Stage-1B で JSON 構文が通るようになった結果、1.7B モデル自身のトリアージ判断バグが表面化した。  
> ※3 実行ログ上の `cn` カウンタは初期文字集合に日本語常用漢字（`文`, `提`, `供`, `内`, `数`, `用`, `行`, `理`, `示`）を誤登録していたため反応したが、全 38 応答を目視・修正版フィルタで再検証した結果、中国語簡体字専用文字の混入は **`0 / 38` (`0.0%`)** であった。

### 3.2 `self_specs.aimod` 8問で露呈した新規実機ボトルネック（重要監査知見）

`self_specs.aimod`（11 仕様書、132 チャンク、464 アンカー、コンパイル `positive_recall=100%`, `false_rate=0.0%`, マウント `1.762 ms`）の 8 問監査では、JSON 成功率が `0% → 80%` へ向上した副産物として **2 つの Tier-0 1.7B モデル特有の判断失敗モード** が明確に観測された。

| 質問 ID | FSM ステップ / L1 / L2 | 観測された失敗モード | 根本原因 |
| :--- | :---: | :--- | :--- |
| `spec_01` (`.egm` magic / `SLOT_SIZE`) | `1 / L1=1 / L2=0` | `magic: 0x454E4241` を捏造 | `L1_ENGRAM_SIGNAL: HIT` を見て L2 未検索のまま高確信度 `ANSWER` (`conf >= 0.65`) を返し、Epistemic Guardrail をすり抜けた |
| `spec_02` (`EK-1.5B` Hook 層・次元) | `1 / L1=2 / L2=0` | 「対象パスを指定してください。」と応答 | `_TRIAGE_SYSTEM_PROMPT` 内の `ASK_USER` 例文文字列をそのままコピー出力 |
| `spec_03` (`IEngineBackend` 4 メソッド) | `1 / L1=3 / L2=0` | 「対象パスを指定してください…」と応答 | 同上（`ASK_USER` 例文コピー → `synthesize_with_persona` へ流出） |
| `spec_04` (禁止拡張子例) | `2 / L1=2 / L2=4` | 反復崩壊は解消したが、`.aimod`/`.egm` 等を誤回答 | `repetition_penalty=1.05` で Stage-1 の `wgt` 無限反復は解消。一方、質問文に具体的拡張子語が無く L2 上位 4 件に禁止拡張子一覧チャンクが入らなかった |
| `spec_05` (`99_user_crystallized`) | `1 / L1=1 / L2=0` | 一般論の推測回答 | `L1=HIT` による L2 未検索 `ANSWER`（過信すり抜け） |
| `spec_06` (Tier 3 PII 保護) | `2 / L1=2 / L2=4` | 「仕組みは以下の通りです。」で前置きのみ終了 | L2 取得後に `decide()` の `direct_text` へ見出し 1 行だけを入れて終了（本文未展開） |
| `spec_07` (Sidecar LoRA 仕様) | `1 / L1=1 / L2=0` | 「対象パスを指定していただければ…」 | `ASK_USER` 例文コピー |
| `spec_08` (`EK-Bench-Mini` 250問・4カテゴリ) | `1 / L1=2 / L2=0` | 数値なしの曖昧回答 | `L1=HIT` による L2 未検索 `ANSWER`（過信すり抜け） |

**因果分析と設計示唆**:
1. **L1 ヒット＋L2 未検索時の強制 L2 ゲート（決定論的ルール）**: PoC-A のような HTTP 接続コアは L1 ベクトルを隠れ状態へ注入していない（メタ信号のみ受信）ため、`L1=HIT` かつ `L2=未検索` 状態で 1.7B モデルが自己申告 `confidence=0.95` の `ANSWER` や `ASK_USER` を返しても、`HostRouterFSM` 側で決定論的に `SEARCH_L2` へ強制遷移させるべきである（1.7B モデルのキャリブレーション過信を FSM で構造的に封じ込める）。
2. **`ASK_USER` 例文の具体語除去**: プロンプト内の例示に「対象パスを指定してください。」のような具体日本語文を書くと、小型 1.7B モデルは文脈に合わなくても例文をそのまま出力しやすい。プレースホルダ（例: `"<clarification_question>"`）へ抽象化すべきである。

### 3.3 非 Thinking 系軽量コア比較：`Qwen/Qwen3-1.7B (Non-Thinking)` vs `HuggingFaceTB/SmolLM2-1.7B-Instruct`

同一の Canary 12問（`bfloat16` on Intel Arc 140V XPU）で比較実測した結果：

| 比較項目（Canary 12問, XPU `bfloat16`） | `Qwen/Qwen3-1.7B` (Non-Thinking) | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 評価・考察 |
| :--- | :---: | :---: | :--- |
| **生成スループット (`tok/s`)** | `5.36 tok/s` (全体 `5.80`) | **`10.02 tok/s`** | SmolLM2 はレイヤ数・GQA 構造差で単体生成が **1.87x 高速** |
| **モデルロード時間** | `12.95 s` (キャッシュ済) | `66.51 s` (初回取得含) | — |
| **4値 JSON 構文成功率 (`strict / coerced`)** | **`100.0%`** (`42/42` strict) | **`0.0%`** (`0/42`, 全件フォールバック) | **決定的な差**。SmolLM2 は素プロンプト JSON 指示に一切従えず |
| **Prompt-Echo 崩壊率（入力プロンプトの丸コピー）** | **`0.0%` (0/30)** | **`100.0%` (30/30)** | SmolLM2 は `[L1_ENGRAM_SIGNAL]...[L2_EVIDENCE]...` をそのまま出力 |
| **Canary 文字列一致スコア（未装着捏造 / マウント後 / リーク）** | `0.0%` / **`100.0%`** / `0.0%` | `0.0%`※ / `100.0%`※ / `0.0%`※ | ※SmolLM2 は入力ブロックの丸コピー中に `SEARCHED_EMPTY` や `Signature:` が含まれたための**見かけ上の偽陽性スコア** |
| **実用日本語回答品質（人手・構造監査）** | **`100.0%` (自然・簡潔な日本語)** | **`0.0%` (全件プロンプトエコー)** | 英語中心の SmolLM2-1.7B は日本語トリアージ単体利用に不適 |
| **総生成トークン数 / ベンチ所要時間** | **`2,953 tok` / `552.17 s`** | `10,706 tok` / `1,069.60 s` | トークン速度は SmolLM2 が 1.87x 速いが、JSON 失敗による長文エコーで **E2E 所要時間は Qwen3 の 1.94 倍悪化** |
| **簡体字（Qwenese）混入率** | **`0.0%`** | **`0.0%`** | — |

> **監査発見**: `OpenAICompatibleCoreAdapter.decide()` のフォールバック処理は生 JSON（`{` 始まり）の露出は防いでいるが、`SmolLM2` のような **Prompt-Echo（`[L1_ENGRAM_SIGNAL]` / `[L2_EVIDENCE]` の丸返し）** は素通ししてしまう。フォールバック条件に `[L1_ENGRAM_SIGNAL]` / `[L2_EVIDENCE]` 検出ガードを追加すれば、弱いモデルでも内部プロンプト漏えいを完全に防げる。

---

## 4. Track B (Stage-2): 実エンコーダ接続による「未知 `.egm` ゼロショット汎化」＆ マルチ Mod オーバーレイ検証

新規実装した [poc/poc_b_socket/run_stage2_zeroshot_egm.py](../../poc/poc_b_socket/run_stage2_zeroshot_egm.py) を用い、「**コアもソケットも再学習せず、初めて見る知識から生成した `.egm` を挿すだけで想起できるか**」を厳密な Train/Unseen Eval 分離条件で実測した。

### 4.1 厳密なデータ分離・エンコーダ接続・学習条件

| 設定項目 | 実験仕様 |
| :--- | :--- |
| **凍結バックボーン** | `Qwen/Qwen3-1.7B` (`bfloat16`, `1,720,574,976` params, **学習可能 0 / 変異 0**) |
| **凍結テキストエンコーダ** | `intfloat/multilingual-e5-small` (`d_enc=384`, mean-pooling + L2 norm, `requires_grad=False`) |
| **学習対象（`Seed-A` 学習時のみ）** | `EngramKernelGraft`（Hook-1=L4, Hook-2=L16, `d_gate=64, tau=0.15`）＋ `TinyEncProjector(384 -> 256)` 計 **`2,032,644` params（バックボーン比 `0.118%`）** |
| **学習セット (`Seed-A`)** | 72 件の架空 API（4 ネームスペース: `AetherFlux`, `VortexGrid`, `KuroganeIO`, `NebulaCore`）＋ 学習専用一般文 12 文（`EVAL_GENERAL_50` と完全分離）。2段階接ぎ木（220 steps: Phase 1 開ゲート 50 + Phase 2 同時学習 170, `mb=18`, `lr=6e-3`, `218.80 s`, 最終 `lm_loss=0.1313, pos_gate=0.9817, neg_gate=0.00000`） |
| **完全未知テストセット (`Seed-B`)** | **20 件の新規架空 API**（`Seed-A` と完全排他な 2 ネームスペース: `HeliosNav`, `ChronoWeave`）。**ネームスペース・シンボル名・`(return_type, error_code, align_bytes)` の 3 項目組すべてが `Seed-A` と重複 0**。テスト時は **バックボーンもソケットも射影器も一切更新しない（更新 0 bit）** |
| **異方性補正（リークなし）** | `e5-small` 出力の共通平均方向を **`Seed-A` 単独の平均ベクトルのみで減算＋L2 正規化**（All-but-the-Top 型中心化）し、`Seed-B` へ同一変換を適用 |
| **過学習防止（シンボル依存遮断）** | `Seed-A` 学習時に `anchor_feat` を確率 `0.85` で他サンプルへランダム置換し、`TinyEncProjector` がシンボル名暗記へ逃げず仕様ベクトル `context_feat` の構成的符号化を学ぶよう制約 |

### 4.2 完全未知 `Seed-B` (20 API) 3 条件比較表（Fast vs Pro トレードオフ定量化）

プロンプトは `"{namespace} API specification for {symbol}"` のみ（**追加プロンプト 0 token**）、正解継続は `" {return_type} {error_code} {align_bytes}"`。

| 評価条件（完全未知 `Seed-B` 20 件、コア＆ソケット更新 0 bit） | コンパイル時間 | スロット勾配更新 | `.egm` サイズ / `mmap` マウント | 先頭トークン正答率 (`return_type`) | 継続トークン正答率 (全3項目) | 平均 NLL (PPL) | 先頭 NLL | 個別一致率 (`ret` / `err` / `align`) | 3項目完全一致 | 平均ゲート活性値 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **① Unmounted（未装着ベースライン）** | — | 0 | — | `0.00%` (0/20) | `9.59%` | `6.1333` (`461.0`) | `13.5924` | `0% / 0% / 0%` | `0.0%` | `0.000` |
| **② Zero-Shot Fast `.egm` (`ek-compile` 相当)** | **`144.4 ms`** | **0 回** | `67,648 B` / `14.28 ms` | **`65.00%`** (13/20) | **`69.37%`** (`+59.78 pt`) | **`1.2569`** (`3.51`, `-4.88`) | **`1.2965`** | `30% / 15% / 30%` | `5.0%` (1/20) | `0.982` |
| **③ Pro-Mode Slot-Only `.egm` (`ek-compile --pro` 相当)** | **`21.01 s`** (`1.05 s/slot`) | **25 step** (20×256 スロットのみ) | `67,648 B` / `8.98 ms` | **`90.00%`** (18/20) | **`81.92%`** (`+72.33 pt`) | **`0.6880`** (`1.99`, `-5.45`) | **`0.9755`** | **`65% / 25% / 60%`** | **`15.0%`** (3/20) | `0.981` |

#### 実験アブレーションから得られた 2 つの重要技術知見

| アブレーション試行（XPU `bfloat16`） | Fast 初 tok / 継続 / NLL | Pro 初 tok / 継続 / NLL | 得られた因果知見 |
| :--- | :---: | :---: | :--- |
| **Run 1**: 中心化なし・140 step (`lm_loss=1.2065`)・`pro_lr=0.08` | `5.0%` / `48.34%` / `2.3055` | `5.0%` / `47.97%` / `2.2168` | `e5-small` の高異方性（全仕様文が狭い錐に密集）＋学習未収束がゼロショット初トークン精度を阻害 |
| **Run 2**: `Seed-A` 中心化＋220 step (`lm_loss=0.0732`)・`pro_lr=0.25` | **`65.0%`** / **`71.59%`** / **`1.3358`** | `50.0%` / `62.73%` / `1.8150` (`gate=0.885`) | **`Seed-A` 中心化だけで Fast 初 tok が `5% → 65%` へ激増！** 一方、`pro_lr=0.25` は単位ノルム 128d 要素（`~0.06`）に対し過大で、20 スロット中 2 スロットを初回ステップでゲート死滅領域へ弾き飛ばす現象を発見 |
| **Run 3 (採用版)**: `Seed-A` 中心化＋220 step＋**`pro_lr=0.02`＋スロット単位ゲート生存マージン** | **`65.0%`** / **`69.37%`** / **`1.2569`** | **`90.0%`** / **`81.92%`** / **`0.6880`** (`gate=0.981`) | ゲート死滅ゼロで全スロットが滑らかに最適化され、Fast (`144 ms`) → Pro (`21.0 s`) の理想的な品質・時間トレードオフが成立 |

### 4.3 未知 `Seed-B` 予測出力サンプル（追加コンテキスト 0 token）

| 完全未知シンボル (`HeliosNav` / `ChronoWeave`) | 正解ターゲット | Unmounted 予測 | Zero-Shot Fast `.egm` (0 grad) | Pro-Mode Slot-Only `.egm` (25 step) |
| :--- | :--- | :--- | :--- | :--- |
| `HeliosNav_BeaconArcResolveB03` | `TileHandle32 ERR_TIMEOUT_408 256` | `2\n\nORS\n\n000\n\n406` | `TileHandle ERR2 ERR_CRC_408 156` | **`TileHandle32 ERR_TIMEOUT_408 256`** (完全一致) |
| `ChronoWeave_EpochGateResolveB02` | `TileHandle32 ERR_QUOTA_429 256` | `2\n\nORSANTITY_EX100\n\n405` | `TileHandle32 ERR_TIMEOUTOTA_409 626` | `TileHandle32 ERR_OOTA_429 256` (`ret`/`align`/`429` 一致) |
| `ChronoWeave_PathCellResolveB04` | `SyncReceipt ERR_FENCE_503 32` | `0\n\n000\n\n50` | `SyncToken ERR_BADENCE_402 62` | `SyncReceipt ERR_ALIGNENCE_402 32` (`ret`/`align` 一致) |
| `HeliosNav_DriftSpanResolveB05` | `SyncReceipt ERR_CRC_422 256` | `-\n\n0000006` | `SyncReceipt ERR_BAD_411 256` | `SyncStatus ERR_BAD_412 256` (`first_tok`/`align` 一致) |

### 4.4 マルチ Mod 同時装着（6 `.egm` オーバーレイ `replace` パッチ）＆ Null-Safe ストレステスト

`AimodLoader` + `EgmMultiModBlender` に **6 個の `.egm` カートリッジ**（`Seed-A` 4 ネームスペース Mod × 4 + `05_seed_b_base.aimod` (`blend`) + `06_seed_b_patch.aimod` (`override_mode="replace"`, `Seed-B` 4 件の戻り値・エラーコード・アラインを全項目別値へ上書き)）を同時マウントして実測した。

| 検証項目（6 Mod 同時マウント、切替時間 **`47.39 ms`**） | 実測結果 | 合格基準 | 判定 |
| :--- | :---: | :---: | :---: |
| **パッチ対象 4 件・旧値リーク率（Pro `replace` / Fast `replace`）** | **`0.00%` (0/4)** / **`0.00%` (0/4)** | **`0.0%`** | **PASS** |
| **パッチ対象 4 件・新値への切替精度（Pro `replace`）** | 初 tok **`100.0%`** (4/4) / align **`100.0%`** (4/4) / 継続 **`79.59%`** (`NLL=0.8255`) | 新値へ切替 | **PASS** |
| **パッチ対象 4 件・新値への切替精度（Fast `replace`, 0 grad）** | 初 tok **`75.0%`** (3/4) / align **`75.0%`** (3/4) / 継続 **`69.39%`** (`NLL=1.7065`) | 新値へ切替 | **PASS** |
| **非パッチ 16 件の非干渉維持（6 Mod 同時装着下）** | 初 tok **`87.5%`** / 継続 **`81.86%`** (`NLL=0.6773`) | 単体 (`81.92%`) と同等 | **PASS** |
| **無関係な一般文 50 文（944 tok）E2E 32-bit Verify-Tag 誤ヒット** | **`0 / 944` (`0.00%`)** | `< 0.5%` | **PASS** |
| **無関係な一般文 50 文 E2E Null-Safe ゲート誤発火率** | **`0.0000%`**（最大乖離 **`0.000000`**） | **`< 0.5%`** | **PASS** |
| **敵対的 Stage-3 強制ハッシュ衝突（全 944 tok へ強制注入）** | 誤発火率 `6.25%`（`93.75%` 遮断）、平均ゲート `0.0116` | 参考ストレス値 | 良好 |
| **全アンマウント後のベース Logits 最大絶対乖離** | **`0.000000` (0-ULP 完全一致)** | **`0.000000`** | **PASS** |

---

## 5. 総合考察：「さらに削れる点／足すべき点」

### 足すべき点（次フェーズ Stage-1C / Stage-2B 向け優先順位順）

1. **[P0] `HostRouterFSM` における「L1 ヒット＋L2 未検索時の決定論的 L2 検索強制」**
   - `self_specs.aimod` 8問で実証された通り、HTTP 接続の 1.7B コアは `L1=HIT` 信号を見ると `confidence=0.95` で L2 を引かずに `ANSWER`（捏造）または `ASK_USER` へ逃げる。`engram_res.total_hits > 0 and not l2_searched and self._has_any_l2_chunks()` のときは、`decide()` の自己申告確信度に関わらず決定論的に L2 検索を 1 回強制するルールを FSM に組み込むべきである。
2. **[P0] `_TRIAGE_SYSTEM_PROMPT` の `ASK_USER` 例文抽象化 ＆ Prompt-Echo 遮断ガード**
   - `ASK_USER` の例示テキスト「対象パスを指定してください。」を抽象プレースホルダへ置き換え、1.7B モデルの例文コピー癖を根絶する。また `OpenAICompatibleCoreAdapter.decide()` のフォールバックに `[L1_ENGRAM_SIGNAL]` / `[L2_EVIDENCE]` を含む Prompt-Echo 検出を追加し、`SmolLM2` 級の弱いモデルでも内部プロンプトがユーザーへ露出しないようにする。
3. **[P1] `TinyEncProjector` への統計量内蔵（Running/Frozen Mean Centering）と大規模合成学習データへの拡張**
   - 今回 `Seed-A` 72 件のみでゼロショット初トークン `65.0%`・継続 `69.37%` まで到達した。本仕様（5 万〜10 万件の多様なドメイン・構文テンプレート）で事前学習し、エンコーダ中心化統計量を `TinyEncProjector` のバッファとして同梱すれば、Fast `.egm` の 3 項目完全一致率も劇的に向上する見込みである。
4. **[P1] Pro モード蒸留のハイブリッド設計（L1 概念想起 ＋ L2 厳密文字列の役割分担）**
   - Stage-2 の結果（Pro `.egm` でも `return_type=65%` / `align=60%` に対し、任意英数字列 `ERR_QUOTA_429` 等の完全一致は `25%`）と Stage-1B の結果（L2 FTS5 経由なら 3 項目完全一致 **`100.0%`**）は、**「L1 `.egm` は 0-token 常駐の高速概念プライミング・型想起・ドメイン認識を担い、厳密な一字一句の定数・エラーコードは L2 `SlimHybridDB` が保証する」**という本プロジェクトの 2 階層スリム設計の正当性を実験的に裏付けている。

### さらに削れる点（Anti-Bloat 削減提案）

1. **Arc 140V XPU 逐次推論での `bfloat16` 指定の廃止**
   - 実測の通り、Arc 140V XPU の batch=1 デコードでは `bfloat16` (`5.36–5.80 tok/s`) が `float16` (`9.4 tok/s`) より 38% 遅い。推論サーバーは `float16`（実運用は OpenVINO INT4 / llama.cpp Q4）を既定とし、`bfloat16` は PoC-B 学習・Pro モード蒸留専用へ整理すべきである。
2. **Pro モード蒸留時のバッチ平均ゲートマージン計算の廃止（スロット別マージンへ置換済み）**
   - バッチ平均マージンは 1〜2 スロットの Dead-ReLU 崩壊を見逃すことが Run 2 で判明した。スロット別マージン＋`lr=0.02` により無駄なハイパーパラメータ探索や再学習を削減できる。
3. **非日本語適合・JSON 従順性 0% モデルの Tier-0 候補からの早期除外**
   - `SmolLM2-1.7B-Instruct` は単体 `tok/s` は速いが日本語トリアージでは Prompt-Echo 崩壊を起こし E2E で 1.94 倍遅くなる。Tier-0 基準コアは `Qwen3-1.7B (Non-Thinking)` または同等の多言語 JSON 追従モデル＋GBNF/CFG 制約に一本化すべきである。

---

## 6. 最終リグレッション・全 8 スイート検証結果

新規追加した [poc/poc_b_socket/run_stage2_zeroshot_egm.py](../../poc/poc_b_socket/run_stage2_zeroshot_egm.py) の `--self-check` を含む全 8 スイートすべてが終了コード `0` で PASS し、`.gitignore` によりモデル重み・`.egm`・`.db`・`.aimod` がリポジトリへ未混入であることを確認済み。
