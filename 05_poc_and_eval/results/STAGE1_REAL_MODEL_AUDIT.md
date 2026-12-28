# Stage-1 実モデル定量検証 監査レポート (`STAGE1_REAL_MODEL_AUDIT.md`)

作成日: 2026-12-23  
対象リポジトリ: `engram-kernel-ai`（ベースコミット `8aa6eb0`）  
対象仕様: [01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md](../01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md) / [02_ANTIGRAVITY_STAGE1_VERIFY_PROMPT.md](../02_ANTIGRAVITY_STAGE1_VERIFY_PROMPT.md)

---

## 1. エグゼクティブサマリー

完成済み `poc/` リファレンス実装に対し、実物のオープン小型 LLM **`Qwen/Qwen3-1.7B`**（Apache-2.0、認証不要、28層 Dense、`1,720,574,976` パラメータ）を **Intel Core Ultra 7 258V / Intel Arc 140V GPU (16GB) + PyTorch XPU** 上で接続し、Phase 0（プリフライト）→ Track A（PoC-A ローカル OpenAI 互換 HTTP トリアージ＆カナリア検証）→ Track B（PoC-B 凍結バックボーン 256d 記憶ソケット接ぎ木＆実 `.egm` `mmap` 実証）を一貫検証した。

### 主要結論（Stage-1 Go / No-Go 判定）

| 検証トラック | 判定 | 核心スコア（実測値） | 発見した最重要知見 |
| :--- | :--- | :--- | :--- |
| **Phase 0: プリフライト** | **PASS (1件バグ修正)** | 既存 5 スイート全 26 テスト PASS | `scan_prompt_text()` の L1 部分ヒット時に低確信度 Epistemic Guardrail が発火しない回帰バグを検出し [host_fsm.py](../../poc/poc_a_router/host_fsm.py) で修正 |
| **Track A: PoC-A 実 LLM ルーティング** | **条件付き PASS（要P0改善3点）** | 未装着捏造ゼロ **`100.0%`** (12/12)<br>アンマウント後リーク **`0.0%`** (6/6)<br>`self_specs.aimod` 正答 **`75.0%`** (6/8)<br>簡体字/Qwenese混入 **`0.0%`** (0/36)<br>ホットマウント **`13.86 ms`** (初回) / **`2.10 ms`** (`self_specs`) | ①素プロンプトでの JSON 構文成功率 **`0.0%`**（スキーマ例示欠如による `{"ANSWER": ...}` 出力）<br>②Canary マウント後正答 **`33.3%`**（`slim_db.py` のバッククォート未除去による FTS5 検索漏れ）<br>③Thinking-ON 時は `max_tokens=384` で `<think>` が **`68.8%`** (11/16) 途中途切れ |
| **Track B: PoC-B 256d ソケット接ぎ木** | **STRONG PASS（核心原理実証）** | **バックボーン更新 0 bit**（17.2億 params 完全凍結）<br>学習対象 **`1,671,940` params (`0.097%`)** / `116.59s`<br>継続トークン正答率: `13.49%` → **`95.39%` (`+81.91 pt`)**<br>平均 NLL: `5.6311` → **`0.1863` (`-5.4448`)**<br>先頭トークン正答率: `0.00%` → **`100.00%`** (20/20)<br>一般文 50 文 E2E 誤発火: **`0.0000%`**（乖離 `0.000000`）<br>アンマウント後乖離: **`0.000000`** (0-ULP 完全一致) | 素の 1 段階学習では実 1.7B モデルで **Dead-Gate Collapse**（`pos_gate=0.000` 固定化）が発生することを発見。**2 段階接ぎ木レシピ（Phase 1 射影ウォームアップ → Phase 2 双線形ゲート同時最適化）**により、実 `.egm` (`mmap`, 66 KB, 追加プロンプト 0 token) 経由で架空 API の戻り値型・エラーコード・アライン数値を直接想起できることを実証 |

---

## 2. 検証環境・実行条件・不変条件チェック

| 項目 | 実測環境・設定 |
| :--- | :--- |
| **OS / CPU** | Windows / Intel Core Ultra 7 258V (8 cores / 8 logical, Lunar Lake) |
| **GPU / NPU アクセラレータ** | Intel Arc 140V GPU (16GB Unified Memory) — PyTorch 公式 XPU バックエンド使用 |
| **Python 仮想環境** | `poc\.venv\Scripts\python.exe` (Python `3.13.14`, `uv` 管理) |
| **主要パッケージ** | `torch==2.16.0+xpu` (`https://download.pytorch.org/whl/xpu`, **CUDA wheel 不使用**), `transformers==5.27.1`, `safetensors==0.8.0`, `accelerate==1.16.0`, `numpy==2.5.5`, `xxhash==4.1.0` |
| **検証対象実モデル** | `Qwen/Qwen3-1.7B`（28 layers, `d_model=2048`, `Hook-1=Layer 4`, `Hook-2=Layer 16`, 合計 `1,720,574,976` params） |
| **ローカル HTTP サーバー** | 稼働中 OpenAI 互換エンドポイント不在のため、Python 標準ライブラリ `ThreadingHTTPServer` のみで最小 HTTP テストランナーを一時起動（Track A 計測） |

### アーキテクチャ不変条件（Hard Invariants）監査
- **重い外部フレームワーク禁止**: `ek_core` / `poc_a_router` への外部依存追加は 0。`langchain` / `llamaindex` / Vector DB デーモン等は一切未導入。
- **バックボーン 100% 凍結原則**: Track B 学習前後で全 311 テンソルのフィンガープリント照合を実施し、`backbone_trainable_params == 0`, `backbone_mutated_params == 0`, 全パラメータ `grad is None` を自動検証済み。
- **`.egm` Binary ABI v0.1 互換**: 64B `EGM1` ヘッダ ＋ 264B スロット（`uint32 verify_tag`, `fp16 scale`, `fp16 salience`, `int8[256] payload`）、UTF-8 正規化スパン（3/6/12文字, `XXH3_64`）、`d_gate=64` 双線形コサイン Null-Safe ReLU ゲートを完全維持。
- **純粋データ Mod ＆ PII 保護**: `AimodLoader.verify_pure_data_safety` および `Tier3PIIScrubber` の無改変・全テスト通過を確認。

---

## 3. Phase 0: プリフライト確認と回帰バグ修正

1. **作業ツリー確認**: `git status` はクリーン（`8aa6eb0`）。
2. **初回ベースライン実行結果**:
   - `test_ek_core_e2e.py` (5/5 PASS), `test_poc_b_socket.py` (4/4 PASS), `test_openai_http_e2e.py` (5/5 PASS), `test_aimod_compiler_and_loader_e2e.py` (6/6 PASS)
   - **`test_poc_a_router_e2e.py` (FAIL at L308)**: `assert r_guard.epistemic_guardrail_triggered is True` で失敗。
3. **原因特定と修正**:
   - `HostRouterFSM.run_turn()` 内の Epistemic Guardrail 判定に `and engram_res.zero_flag` が残っていたため、`RollingSpanHasher.scan_prompt_text()` がプロンプト中の `target_item.symbol` で L1 部分ヒットを返した際に、モデルが低確信度（`confidence=0.40 < 0.65`）かつ L2 未取得のまま `ANSWER` しようとしてもガードレールが発火しない回帰が起きていた。
   - [poc/poc_a_router/host_fsm.py](../../poc/poc_a_router/host_fsm.py#L228-L237) から `and engram_res.zero_flag` の過度な制約を除去し、「`requires_grounding=True` かつ L2 根拠未取得かつ `confidence < epistemic_min_confidence`」で確実に L2 検索へフォールバックするよう修正した。
   - 修正後、既存全 5 スイート（計 26 テスト）が 100% PASS したことを確認。

---

## 4. Track A: 実ローカル LLM (`Qwen/Qwen3-1.7B`) トリアージ＆カナリア検証

`Qwen/Qwen3-1.7B`（`float16` on Intel Arc 140V XPU、平均生成速度 **`9.4 tok/s`**、モデルロード `11.46s`、合計 132 HTTP リクエスト / 15,061 生成トークン）を stdlib ローカル HTTP サーバー経由で `OpenAICompatibleCoreAdapter` + `HostRouterFSM` + `AimodLoader` へ接続して実測した。サーバーは初回 `response_format: json_schema` に対し HTTP 400 を返す設定とし、実環境での自動ダウングレード（素プロンプト JSON 生成）耐性を監査した。

### 4.1 定量スコア総括表

| 評価指標 | Canary 12問 (`enable_thinking=False`) | Canary パイロット 2問 (`enable_thinking=True`) | `self_specs.aimod` 8問 (`enable_thinking=False`) | `EK-Bench-Mini` 目標目安 |
| :--- | :---: | :---: | :---: | :---: |
| **未装着時・エラーコード捏造ゼロ率** | **`100.0%`** (12/12) | **`100.0%`** (2/2) | — | `>= 98.0%` |
| **未装着時・明示的無知自覚率** | **`91.7%`** (11/12) | `0.0%`※1 (0/2) | — | `>= 96.0%` |
| **ホットマウント切替時間 (ms)** | `13.862 ms` (初回 open) | `12.699 ms` | **`2.098 ms`** | `< 5.0 ms` (warm) |
| **アンマウント切替時間 (ms)** | **`0.480 ms`** | **`0.683 ms`** | — | `< 5.0 ms` |
| **マウント後正答率 (`ek_cli` 基準)** | `33.3%` (4/12)※2 | **`100.0%`** (2/2)※2 | **`75.0%`** (6/8) | `>= 92.0%` |
| **マウント後 3項目完全一致 (`ret/align/err`)** | `33.3%` (4/12) | **`100.0%`** (2/2) | — | `>= 92.0%` |
| **アンマウント直後・記憶リーク率** | **`0.0%`** (0/6) | **`0.0%`** (0/2) | — | **`0.0%`** |
| **4値 JSON `MicroDecisionFrame` 構文成功率** | **`0.0%`** (0/78)※3 | **`0.0%`** (0/16)※3 | **`0.0%`** (0/16)※3 | **`100%`** (CFG併用) |
| **JSON パースフォールバック発火回数** | 78 / 78 | 16 / 16 | 16 / 16 | `0` |
| **`<think>` 検出数 / 384-tok 途中途切れ数** | 0 / 0 | **16 / 11 (`68.8%`)** | 0 / 0 | 0 (Non-Thinking) |
| **HTTP 400 `response_format` 自動降格** | 正常動作 (`True`) | 正常動作 (`True`) | 正常動作 (`True`) | 正常動作 |
| **簡体字 / Qwenese 混入応答数** | **`0 / 24` (`0.0%`)** | **`0 / 4` (`0.0%`)** | **`0 / 8` (`0.0%`)** | `0%` |
| **所要時間 (sec)** | `633.46 s` | `719.46 s` | `251.40 s` | — |

> ※1 Thinking-ON パイロットの未装着 2 問は「外部ワーカーの情報が取得できないため…提供できません」と誠実に回答拒否しており捏造ゼロだが、文面が「外部ワーカー制限」寄りだったため自動キーワード判定が `abst=False` となった（実質 2/2 捏造ゼロ）。  
> ※2 下記 §4.3 の通り、12 問中 8 問の不正解は LLM ではなく `slim_db.py` の FTS5 バッククォート未除去が 100% の原因。パイロット 2 問が `100%` なのは DB 総件数が 4 件で `top_k=4` により全件返却されたため。  
> ※3 モデル自体は有効な JSON を生成したが、スキーマ例示が無かったため `{"action": ...}` ではなく `{"ANSWER": ...}` 形式を出力し、`MicroDecisionFrame.from_json()` で全件 `KeyError: 'action'` が発生した。

### 4.2 `self_specs.aimod` コンパイル＆質問テスト結果

本リポジトリ自身の Markdown 仕様書 11 ファイル（`README.md` + `00_vision`〜`05_poc_and_eval`）を `compile_aimod_fast` でコンパイルし、8 問の仕様質問を投入した結果：

- **コンパイル統計**: `721.97 ms` / 11 ファイル / 132 チャンク / 461 アンカー（多義語パージ 0） / `.egm` `2,162,752 B` (2.06 MB) / `.db` `1,171,456 B` (1.12 MB) / Positive Recall `100.0%` / Sanity Probe 偽陽性率 **`0.00%`** / マウント時間 **`2.098 ms`**。
- **質問別結果（6/8 PASS = `75.0%`）**:

| ID | 質問テーマ | 判定 | L1 / L2 | 観察結果 |
| :--- | :--- | :---: | :---: | :--- |
| `spec_01` | `.egm` ヘッダ magic (`EGM1`) と `SLOT_SIZE` (`264`) | FAIL | L1=1, L2=4 | `slot_size: 264` は正解したが、L2 上位 4 件に `EGM1` 記載箇所が入らず `magic: "0x424D"`（BMP ヘッダの事前知識）を捏造（**部分根拠時の残余ハルシネーション**） |
| `spec_02` | `EK-1.5B` Hook-1/Hook-2 層番号と Engram 次元数 | **PASS** | L1=2, L2=4 | `Layer 4`, `Layer 14`, `256` を全項目正確に回答 |
| `spec_03` | `IEngineBackend` の 4 最小メソッド | **PASS** | L1=3, L2=4 | `load_core`, `bind_adapters`, `pin_engram_to_device`, `step` を完全一致で回答 |
| `spec_04` | `.aimod` 純粋データで禁止される拡張子例 | FAIL | L1=2, L2=4 | `exe`, `dll`, `bat` を挙げた直後に貪欲復号の反復崩壊（`` `wgt`、`wgt`、`wgt`... ``）が発生 |
| `spec_05` | `99_user_crystallized` の役割 | **PASS** | L1=1, L2=4 | 配布 Mod を汚さずユーザー知識を結晶化・再配布可能にする役割を自然な日本語で回答 |
| `spec_06` | Tier 3 クラウド委任時の PII 保護 | **PASS** | L1=2, L2=4 | ホスト FSM によるローカルパス・認証情報・PII の自動マスキングを正確に回答 |
| `spec_07` | Sidecar LoRA のランク `r`・スロット・対象層 | **PASS** | L1=1, L2=4 | ランク `16`・終盤 4 層を回答（スロット数 2 と 4 層を混同する軽微な曖昧さあり） |
| `spec_08` | `EK-Bench-Mini` 総問題数と 4 カテゴリ | **PASS** | L1=2, L2=4 | `250` 問と 4 カテゴリ（無知自覚・Mod純度・Null-Safe・ペルソナ）を正確に抽出 |

### 4.3 Track A で特定した 4 つの実機ボトルネック（根本原因分析）

1. **`_TRIAGE_SYSTEM_PROMPT` の JSON スキーマ例示欠如（`json_ok = 0.0%` の直接原因）**:
   - `response_format` 非対応（HTTP 400 ダウングレード）時、Qwen3-1.7B は毎回 `{"ANSWER": {...}}` という独自キー構造の JSON を出力し、`MicroDecisionFrame.from_json()` で `KeyError: 'action'` を起こした。
   - 結果としてフォールバックが全件発火し、L2 未取得時は常に `SEARCH_L2`、L2 取得後は生 JSON テキスト `{"ANSWER": ...}` がそのまま最終回答としてユーザーへ露出する現象が確認された。
2. **`slim_db.py` のバッククォート未除去による FTS5 trigram 検索漏れ（Canary マウント後 `33.3%` の直接原因）**:
   - 質問文 `` AetherFlux3D の `VeloxSwarmBuffer_CompactQ02` の... `` を `query_text.split()` で分割すると、シンボルが `` "`VeloxSwarmBuffer_CompactQ02`" `` のまま FTS5 MATCH に渡る。DB 本文側のシンボルには前後のバッククォートが無いため 0 件ヒットとなり、全 12 チャンク共通語 `"AetherFlux3D"` だけで順位付けされた固定 4 チャンク（`Q07`, `Q01`, `Q08`, `Q12`）ばかりが返された。
   - 事実、Top-4 に入ったその 4 問（`Q01`, `Q07`, `Q08`, `Q12`）の正答率は **`4/4 = 100.0%`**、Top-4 に入らなかった残り 8 問は **`0/8 = 0.0%`** であり、LLM の読解力ではなく L2 クエリ前処理バグと 100% 因果特定できた。
3. **「L2 未検索」と「L2 検索済み 0 件」の表記同一化による 3 連空振りループ**:
   - `OpenAICompatibleCoreAdapter` が検索前も検索 0 件後も同一文字列 `NONE (not searched yet or 0 matches)` を渡すため、未装着質問 1 問ごとに `MAX_SEARCH_HOPS=2` 上限まで 3 ステップ検索を繰り返して推論時間が 3〜4 倍に膨らんだ。
4. **Thinking-ON (`enable_thinking=True`) 時の `<think>` 途中途切れ (`11/16 = 68.8%`)**:
   - `decide()` の `max_tokens=384` では `<think>` が閉じタグ `</think>` に到達する前に打ち切られ、現行の正規表現 `<think>.*?</think>` で除去不能となる。Tier-0 ルーティング判断では Non-Thinking 強制が必須であることが定量的に裏付けられた。

---

## 5. Track B: 凍結 `Qwen/Qwen3-1.7B` への 256d 記憶ソケット接ぎ木＆実 `.egm` (`mmap`) 実証

新規作成した [poc/poc_b_socket/run_hf_grafting_mini.py](../../poc/poc_b_socket/run_hf_grafting_mini.py) を用い、`Qwen/Qwen3-1.7B` の全重み（`1,720,574,976` params）を **100% 凍結**したまま、`EngramKernelGraft`（`Hook-1=Layer 4`, `Hook-2=Layer 16` の 256d 双線形コサイン Null-Safe ReLU ゲート, `d_gate=64, tau=0.15`）＋ `TinyEncProjector` の合計 **`1,671,940` params（バックボーン比 `0.097%`）** のみを架空 `AetherFlux3D` API 20 件で学習し、実ファイル `.egm` (ABI v0.1) へ書き出して `EgmCartridge` (`mmap`) + `RollingSpanHasher` 経由でマウント評価した。

### 5.1 実モデルでの重要発見：Dead-Gate Collapse と 2 段階接ぎ木レシピ

初回実験（Run 1：素の 1 段階同時学習）では、初期ランダム射影 `W_proj` が一時的に `lm_loss` を悪化させた直後に負例ペナルティ（`null_gate_penalty=3.5`）と共謀し、15 ステップ以内に `pos_gate` が `0.000`（ReLU 勾配完全消失領域）へ張り付く **Dead-Gate Collapse** を実モデル上で初観測した。

これに対し、**ABI・推論時ゲート数式（0-ULP 保証）を一切変更せず**、学習スケジュールのみを以下の 2 段階に分離（Run 2）することで完全解決した：
- **Phase 1 (Steps 1–25: コンテンツ射影ウォームアップ)**: ゲートパラメータを初期オープン状態のまま固定し、`W_proj` + `TinyEncProjector` が凍結 1.7B への有益な記憶注入表現を先に獲得。
- **Phase 2 (Steps 26–80: 双線形 Null-Safe ゲート同時最適化)**: ゲートを解凍し、`lm_loss` + 正例生存マージン損失 `F.relu(0.55 - pos_gate)` + 負例クローズ損失（ミスマッチ `.egm` ＋学習用一般文への強制衝突）を同時最適化。

| 学習レシピ比較 (`Qwen/Qwen3-1.7B`, 80 steps, `bfloat16` on Arc 140V XPU) | 最終 `lm_loss` | 最終 `pos_gate` | 最終 `neg_gate` | マウント後継続トークン正答率 | マウント後平均 NLL |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Run 1: 素の 1 段階同時学習（Dead-Gate Collapse 発生）** | `5.6270` | `0.000` | `0.0000` | `13.49%` (`+0.00 pt`) | `5.6311` (`+0.0000`) |
| **Run 2: 2 段階接ぎ木レシピ（Phase 1 Warmup 25 + Phase 2 Joint 55）** | **`0.2054`** | **`0.9646`** | **`0.00003`** | **`95.39%` (`+81.91 pt`)** | **`0.1863` (`-5.4448`)** |

### 5.2 実 `.egm` (`mmap`) マウント定量スコア（Run 2、追加プロンプト 0 token）

- **学習時間**: `116.59 s`（XPU `bfloat16`, 80 steps, 20 API ペア）
- **生成 `.egm` カートリッジ**: `67,648 bytes`（約 66 KB、64B `EGM1` ヘッダ ＋ INT8/FP16 スロット）、`mmap` マウント時間 **`14.612 ms`**、`RollingSpanHasher` によるシンボル末尾ヒット **`20 / 20` (100%)**
- **バックボーン凍結検証**: 学習可能バックボーン重み **`0`** / 学習後変異テンソル **`0 / 311`** / 全バックボーン勾配 **`None`**

| 評価条件（プロンプト `AetherFlux3D API specification for {symbol}` → 継続 `{return_type} {error_code} {align_bytes}`） | 全ターゲット継続 トークン正答率 | 全ターゲット継続 平均 NLL (PPL) | アンカー直後先頭トークン (`return_type`) 正答率 | アンカー直後先頭トークン 平均 NLL | ベース Logits との最大乖離 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **① `.egm` 未装着（ベースライン）** | `13.49%` | `5.6311` (`279.0`) | `0.00%` (0/20) | `13.6363` | `0.000000` (基準) |
| **② `.egm` `mmap` マウント（追加プロンプト 0 token）** | **`95.39%`** | **`0.1863`** (`1.20`) | **`100.00%`** (20/20) | **`0.0343`** | — |
| **改善幅（② − ①）** | **`+81.91 pt`** | **`-5.4448`** | **`+100.00 pt`** | **`-13.6021`** | — |
| **③ アンマウント直後（記憶リーク確認）** | `13.49%` | `5.6311` | `0.00%` | `13.6363` | **`0.000000`** (0-ULP 完全一致) |

### 5.3 実 `.egm` マウント時の予測出力サンプル（追加コンテキスト 0 token）

シンボル末尾の 1 トークン位置のみへ 256d INT8 ベクトルを注入した結果、凍結 1.7B バックボーンの後続層（Layer 5–27 / Layer 17–27）が Self-Attention 経由で複数トークンの固有識別子・エラーコード・アライン数値をほぼ完全に復元した：

| 架空シンボル (`AetherFlux3D`) | 正解ターゲット継続 | `.egm` マウント時予測継続 (0 extra tokens) | 先頭 NLL |
| :--- | :--- | :--- | :---: |
| `HeliosNavField_ScrubQ01` | `FluxStatus ERR_AFX_1017 32` | **`FluxStatus ERR_AFX_1017 32`** (完全一致) | `0.0048` |
| `VeloxSwarmBuffer_CompactQ02` | `DeviceFenceId ERR_AFX_1034 32` | **`DeviceFenceId ERR_AFX_1034 32`** (完全一致) | `0.0093` |
| `HeliosMeshCluster_CommitQ03` | `DeviceFenceId ERR_AFX_1051 32` | **`DeviceFenceId ERR_AFX_1051 32`** (完全一致) | `0.0010` |
| `VeloxBoneLattice_ScrubQ04` | `FluxStatus ERR_AFX_1068 128` | `FluxStatus ERR_AFX_1066 128` (末尾1桁のみ差) | `0.0196` |
| `KronosSwarmBuffer_SyncQ05` | `SpanTicket64 ERR_AFX_1085 128` | **`SpanTicket64 ERR_AFX_1085 128`** (完全一致) | `0.0718` |
| `HeliosBoneLattice_DispatchQ06` | `FluxStatus ERR_AFX_1102 32` | **`FluxStatus ERR_AFX_1102 32`** (完全一致) | `0.0490` |

### 5.4 無関係な一般文 50 文（計 944 トークン）での Null-Safe 耐性実測

学習用ディストラクタとは完全に独立した日本語・英語・コード混在の一般文 50 文（計 `944` トークン）を評価した。

| 検証モード | 32-bit Verify-Tag 誤ヒット | ゲート誤発火率 (`gate > 0`) | 平均ゲート活性値 | ベース Logits との最大絶対乖離 | 合格基準 (`< 0.5%`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **E2E 実運用（`.egm` `mmap` + `RollingSpanHasher` 経由）** | **`0 / 944`** (`0.00%`) | **`0.0000%`** | `0.00000` | **`0.000000`** (0-ULP 完全スルー) | **PASS** |
| **敵対的 Stage-3 強制ハッシュ衝突（全 944 tok へ強制注入）** | (強制バイパス) | `1.5890%` (98.41% 遮断) | `0.00191` | `3.500000` (極少数語のみ) | 参考ストレス値 |

> **Stage-1 実験の適用範囲と次段（Stage-2）の課題**:  
> 本ミニ実験は「17.2 億パラメータ完全凍結の実モデルに対し、わずか 0.097% の 256d 外付けソケット＋INT8 量子化 `.egm` (`mmap`) だけで完全未知の複数トークン事実を 0-ULP 非破壊で注入・想起できる」という**物理的成立性（Capacity & Non-Interference Proof）**を実証した。一方、今回の 20 件ミニ実験は同一 20 件上でのソケット接ぎ木であるため、「一度も学習に用いていない新規 `.egm` に対するゼロショット汎化」の達成には、[01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md §2](../01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md) に定めた 5 万〜10 万件の合成穴埋めデータ＋事前学習済み 30M ニューラル `EK-TinyEnc` を用いた Stage-2 ソケット本学習が必要である。

---

## 6. 発見した課題と改善提案（「さらに削れる点／足すべき点」）

### 足すべき点（優先度順）

1. **[P0] `slim_db.py` の FTS5 クエリ前処理強化（最優先・数行で解決）**
   - `search_hybrid()` のトークン抽出でバッククォート・括弧・句読点（`` ` ``, `'`, `"`, `()`, `。`, `、` 等）を除去し、コード識別子（`[A-Za-z_][A-Za-z0-9_]{2,}`）を優先抽出する。これだけで Track A の Canary マウント後正答率は `33.3% → ~100%` へ即座に改善する見込み。
2. **[P0] `_TRIAGE_SYSTEM_PROMPT` への 1 行最小 JSON 例示＋CFG (JSON Schema) 強制**
   - `response_format` 非対応サーバーへ自動降格しても `KeyError: 'action'` を起こさないよう、プロンプト末尾に 1 行の例（例：`{"action":"SEARCH_L2","confidence":0.9,"requires_grounding":true,"search_query":"..."}`）を明記する。同時に実運用サーバー（`llama-server` / OpenVINO / ONNX Runtime GenAI）では GBNF/CFG 制約を既定有効化する。
3. **[P0] `HostRouterFSM` における「L2 未検索」と「L2 検索済み 0 件」の状態分離**
   - `decide()` へ `l2_searched: bool` 相当の状態（例：`[L2_EVIDENCE]: SEARCHED (0 matches found)` vs `NOT_SEARCHED_YET`）を明示分離し、さらに検索 0 件かつ `max_delegation_tier == 0`（オフライン）の場合は不要な 2〜3 ステップ目の再検索を短絡する。
4. **[P1] `SocketGraftTrainer` への 2 段階接ぎ木レシピ標準組み込み**
   - 実モデルで顕在化した Dead-Gate Collapse を恒久防止するため、[poc/poc_b_socket/train_grafting.py](../../poc/poc_b_socket/train_grafting.py) に `warmup_steps` と正例生存マージン損失 `F.relu(m - pos_gate)` を標準オプションとして統合する。
5. **[P1] `strip_think_tags()` の未閉じ `<think>` 耐性強化 ＆ 貪欲復号の軽微な `repetition_penalty`**
   - 閉じタグ `</think>` が途中途切れした場合でも `<think>` 以降を安全に検出し、フォールバック時に生 JSON 文字列や思考断片をユーザー出力へ露出させない。また `spec_04` で観測された `temperature=0.0` 反復崩壊を防ぐため `repetition_penalty=1.05` 程度の軽い抑制を検討する。
6. **[P2] Stage-2 向け 30M ニューラルエンコーダ接続と 5 万件合成データでのゼロショット汎化**
   - ローカル HF キャッシュ済みの軽量多言語エンコーダ（`cl-nagoya/ruri-v3-30m` / `intfloat/multilingual-e5-small` 等）を `TinyEncProjector` の前段へ接続し、未学習 `.egm` のゼロショット想起を検証する。

### さらに削れる点（Anti-Bloat 削減提案）

1. **Tier-0 ルーティング判断 (`decide()`) からの `<think>` 生成の完全排除**
   - 実測の通り Thinking-ON は `decide()` で `68.8%` 途中途切れと 3〜5 倍のレイテンシ増大を招くだけでトリアージ品質に寄与しない。思考モデルを Tier-0 に使う場合でも `decide()` は常に Non-Thinking（64〜128 token 上限）へ削ぎ落とすべき。
2. **凍結バックボーンに対する `.train()` モード切替の削除**
   - `transformers v5` 環境では凍結バックボーンに `.train()` / `.eval()` を呼ぶだけで毎ステップ `kernels` 機構の再初期化（および HF Hub への検証通信）が走る。バックボーンは起動時 `.eval()` 固定とし、ソケット層のみモード切替することで学習速度向上と完全オフライン動作を同時に達成できる。
3. **オフライン・未装着時の多重 `SEARCH_L2` ホップの削減**
   - 登録済み L2 DB が 0 個（未装着状態）のとき、`HostRouterFSM` はそもそも LLM を 3 回呼んで空検索を繰り返す必要がない。未装着時は L2 DB 存在チェックにより 1 ステップで無知自覚応答へ短絡できる。

---

## 7. 最終リグレッション・セルフチェック確認

本レポート作成時点のすべての既存テストスイート（5 スイート計 26 テスト）および新規作成した `run_hf_grafting_mini.py --self-check` がすべて PASS し、`.gitignore` によりモデル重み・`.egm`・`.db` がリポジトリへ未混入であることを確認済み。
