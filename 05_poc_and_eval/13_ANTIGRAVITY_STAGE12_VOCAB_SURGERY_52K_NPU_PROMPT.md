# Stage-12 Execution Prompt — Zero-Training BPE Vocabulary Surgery (`151,936 → 52,224`) & 48 TOPS NPU `INT4_SYM + AWQ` Memory / Speed / `.aimod` Zero-Rebuild Proof

`<WORKSPACE_ROOT>`（現在 `main` HEAD `bdf5736` / Tag `v0.2.0`、全 17 回帰スイート / 76 検証項目 PASS）において、v0.3 専用スリムコア構築の第 1 弾（Stage-12）として、**学習時間 `0 秒`（勾配計算ゼロ）の BPE 語彙スライス外科手術（`151,936 → 52,224 = 204 × 256` 語彙化）** パイプラインを実装し、実機 **`Intel(R) AI Boost` 48 TOPS NPU** 上で現行 Champion `152K` コア（`qwen3-1.7b-int4-awq-ov`）と外科手術後 `52K` コア（`qwen3-1.7b-52k-int4-awq-ov`）の **メモリ削減幅（Working Set / Private RAM / `.blob`）・推論速度（TTFT / `tok/s`）・簡体字物理根絶（`0.00%`）・既存 `.aimod` 無変換互換（SHA-256 1 bit 不変での `EK-Bench-Mini` Stratified-40 比較）** を定量実証してください。

## 0. 事前必読ファイルと絶対厳守ルール（Hard Invariants & Live Service Protection）

作業開始前に必ず以下を確認してください。
1. `GEMINI.md`（肥大化防止・バックボーン凍結・`.egm` ABI v0.1・**Hard Invariant #5 `poc/ek_core/` 変更 `0 B`**・全 17 回帰スイート）
2. `07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md`（v0.3 専用コア外科手術マスタープラン）
3. `poc/poc_b_socket/run_stage5_awq_and_crystallize.py`, `poc/poc_b_socket/run_stage6_quant_and_daemon.py`, `poc/poc_b_socket/run_stage8_ek_bench_mini_250.py`

### 環境・稼働中サービス保護ガードレール（違反禁止）
- **Layer-0（`poc/ek_core/`）変更 `0 B` 死守**: `git diff poc/ek_core/` が完全に空であること（`.egm` のトークナイザ非依存 UTF-8 正規化スパン設計により、`ek_core` 無変更のまま `52K` コアがそのまま動くことを証明するため）。
- **既存モデル ＆ 本番ポート保護（別タスク `reverie-core` 並行稼働への配慮）**:
  - 既存の `poc/.cache/ov_models/qwen3-1.7b-fp16-ov` および `poc/.cache/ov_models/qwen3-1.7b-int4-awq-ov`、`runtime/gateway_config.json` は **絶対に上書き・削除しないこと**。
  - 外科手術後のモデルは必ず新規ディレクトリ `poc/.cache/ov_models/qwen3-1.7b-52k-fp16-ov` および `poc/.cache/ov_models/qwen3-1.7b-52k-int4-awq-ov` に出力すること。
  - ポート `:8080` および稼働中の可能性がある `:18080` には一切バインドせず、テスト・ベンチ内の HTTP サーバーはすべて `port=0` エフェメラルポートを使用すること。
- **新規パッケージ追加禁止 ＆ Git クリーンネス**:
  - `poc\.venv\Scripts\python.exe` に導入済みの `openvino`, `openvino_genai`, `openvino_tokenizers`, `nncf`, `transformers`, `tokenizers`, `numpy` のみを使用すること（`optimum-intel` 等の新規 `pip install` 厳禁）。
  - モデル重み・`.blob`・生計測 JSON は `poc/.cache/` 配下に隔離し、完了時は `git commit` を実行せずクリーンな未コミット状態で報告すること。

## 1. Track 12-A: BPE マージ閉包保証付き語彙スライス外科手術器（`poc/poc_b_socket/vocab_surgery.py`）

`poc/.cache/ov_models/qwen3-1.7b-fp16-ov` の実機構造（単一共有 FP16 定数 `self.model.embed_tokens._openvino_orig_weight` `[151936, 2048]`、`model.vocab` `151,643` 個、`model.merges` `[left, right]` 2 要素リスト `151,387` 個、`added_tokens` `26` 個 `151643..151668`）に対し、勾配学習ゼロで **`52,224` 語彙（`= 204 × 256`：`NPU40XX` 256 アライメント完全一致、BPE `52,198` 個 ＋ 特殊 `added_tokens` `26` 個 ＝ 死蔵パディング行 `0`）** へ正確にスライス・再構築するモジュール `poc/poc_b_socket/vocab_surgery.py` を実装してください。

1. **言語・用途別トークン選別 ＆ BPE マージ木祖先閉包（Recursive Ancestor Closure）**:
   - GPT-2 / Qwen ByteLevel バイト逆変換マップを用いて各 BPE トークン（`0..151642`）の UTF-8 バイト列を復元し、以下の優先順で **正確に `52,198` 個の BPE トークン** を決定論的に選出する：
     - **必須保持①（全言語クラッシュ防止土台）**: ID `0..255` の全 `256` 基本 UTF-8 バイトトークン（これにより切り落とした言語や未知絵文字が入力されても `<unk>` エラーにならずバイトフォールバックで 100% 安全に処理できる）。
     - **物理除外（簡体字・他言語スクリプト遮断）**: 完全な UTF-8 文字列にデコードでき、ASCII でも日本語（`cp932` エンコード可能な漢字・ひらがな・カタカナ・全角記号）でも汎用技術記号（`U+2000..U+27FF` 矢印・数学記号・罫線等）でもないトークン（簡体字専用漢字 `这, 们, 个, 设, 计, 实, 验, 动, 语, 认, 识` 等やアラビア・キリル・タイ・ハングル等の約 `36,487` 個）は候補から完全に除外する。
     - **必須保持②（日本語完全カバー）**: ひらがな・カタカナを含む全日本語トークン（約 `2,062` 個）、`cp932` エンコード可能な全単漢字・全角句読点トークン、およびリポジトリ内の日本語設計書・C# / Python コード・ゼロリーク校正コーパス（`build_zero_leak_96_samples()`、※ベンチ問題の固有名詞アンカーは除外）に出現する日本語技術複合語トークン。
     - **優先充填（英語・コード・高頻度漢字熟語）**: 残り枠を元 BPE ID 昇順（＝事前学習コーパスでの出現頻度・マージ優先度順）で `ascii_en_code` および高頻度 `ja_cp932` トークンから充填する。
     - **BPE マージ木祖先閉包の厳密保証**: `model.merges`（2 要素リスト `[left_str, right_str]` または `"left right"` の両形式対応）から各トークンの生成親ペアを構築し、**保持集合に含まれるすべてのトークン `T`（`tid >= 256`）について、その生成に必要な祖先トークン（部分 UTF-8 中間バイト断片を含む）がすべて保持集合に含まれる閉包条件** を満たした上でちょうど `52,198` 個に確定させる（孤児トークン＝親マージが欠落して到達不能になるトークンが **`0` 個** であることを `assert` すること）。
2. **`tokenizer.json` / `config.json` / `generation_config.json` 再構築 ＆ `openvino_tokenizers` コンパイル**:
   - 保持された `52,198` 個の BPE トークンを元 ID 昇順で新 ID `0..52197` に詰め直し、`model.merges` は `left`, `right`, `left+right` の 3 つすべてが保持集合に含まれるマージ規則のみを元のランク順で抽出する。
   - 26 個の特殊 `added_tokens`（`<|endoftext|>`, `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>` 等）を新 ID `52198..52223` に連続再マッピングし、`tokenizer.json`, `tokenizer_config.json`, `config.json`（`vocab_size: 52224`, `bos_token_id`, `eos_token_id`, `pad_token_id`）, `generation_config.json`（リスト形式の `eos_token_id` 含む）, `chat_template.jinja` を新ディレクトリへ出力する。
   - `AutoTokenizer.from_pretrained(new_dir)` で正常ロードできることを確認し、`openvino_tokenizers.convert_tokenizer(hf_tok, with_detokenizer=True)` で `openvino_tokenizer.xml`/`.bin` および `openvino_detokenizer.xml`/`.bin` を生成・保存する。
3. **OpenVINO FP16 IR 共有語彙テンソル外科スライス ＆ `NPU40XX` 統一対称 `INT4_SYM + AWQ + ScaleEst` 量子化**:
   - `qwen3-1.7b-fp16-ov/openvino_model.xml` を読み込み、語彙次元 `151,936` を持つ共有重み `Constant`（`[151936, 2048]`）を、`kept_old_ids`（長さ `52,224`：BPE `52,198` 個 ＋ 特殊トークン `26` 個の元行インデックス配列）でスライスした `[52224, 2048]` FP16 `Constant` に置換し、`validate_nodes_and_infer_types()` を実行して出力 `logits` 形状が `[?,?,52224]` になったことを `assert` して `qwen3-1.7b-52k-fp16-ov` に保存する。
   - **FP16 0-ULP ロジット等価性証明**: 日本語＋英語＋C# コードを含むテスト文（全トークンが保持集合に含まれる文）を `152K` FP16 IR と `52K` FP16 IR の両方に通し、全 `52,224` 保持トークンに対応する出力ロジット差分の最大絶対誤差が **`0.0`（または FP16 演算丸め `< 1e-3`、トップ 10 トークン順位 100% 完全一致）** であることを検証する。
   - 続けて Stage-6 Champion と全く同一のレシピ（`build_zero_leak_96_samples()` ゼロリーク 96 サンプル、**`nncf.CompressWeightsMode.INT4_SYM`, `ratio=1.0`, `group_size=128`, `awq=True`, `scale_estimation=True`**）で `qwen3-1.7b-52k-int4-awq-ov` を生成する。

## 2. Track 12-B: 48 TOPS NPU 実機比較ベンチマーク ＆ 第 18 回帰スイート（計 81 検証項目）

新規ハーネス `poc/poc_b_socket/run_stage12_vocab_surgery_52k.py` を作成してください。

1. **`--self-check`（`< 10 秒`、1.7B 実重み不要、第 18 回帰スイート・5 項目）**:
   - `(1/5)` `poc/ek_core/` 変更 `0 B` ＆ `.egm` Binary ABI v0.1 不変検証
   - `(2/5)` 合成 Byte-Level BPE `tokenizer.json` 外科手術テスト：256 アライメント目標語彙数一致、BPE 祖先閉包（到達不能孤児トークン `0` 個）、簡体字専用トークン（`这`, `们`, `设`, `计`）100% 除外＆日本語（`設`, `計`, `あ`, `ア`）100% 保持、および未知絵文字／簡体字／アラビア文字入力時の UTF-8 バイトフォールバック無例外ラウンドトリップ検証
   - `(3/5)` 合成ミニ OpenVINO モデル（共有 `[V_old, D]` Embedding + LM Head）に対するグラフスライス手術テスト：保持トークン列に対する出力ロジットが **完全一致（`max_abs_diff == 0.0`）** すること
   - `(4/5)` 特殊トークン ID 再マッピング（`config.json` / `generation_config.json` の単一 int および list 形式 `eos_token_id` 追従）検証
   - `(5/5)` 既存 `.aimod` 無変換マウント互換テスト：手術前にビルドした `.aimod`（SHA-256 不変）が語彙スライス後のランタイムへ再ビルド一切なしで装着・L1/L2 想起できること

2. **`--mode all`（実機 `Intel(R) AI Boost` 48 TOPS NPU クリーンサブプロセス直接対決：現行 `152K` vs 外科手術 `52K`）**:
   - ① `qwen3-1.7b-52k-fp16-ov` ＆ `qwen3-1.7b-52k-int4-awq-ov` をビルド（既にあれば再利用可、`--force-rebuild` 対応）し、語彙統計（削減パラメータ数、簡体字専用トークン残存数 `== 0`、FP16 ロジット等価性誤差）を記録する。
   - ② **独立クリーン OS サブプロセス**（OS メモリ計測が混ざらないよう各モデルを別プロセスで NPU コンパイル＆計測）にて、`Intel(R) AI Boost` NPU（`max_context_bucket=2048`）上で **Stock `152K`（`qwen3-1.7b-int4-awq-ov`）** と **Surgical `52K`（`qwen3-1.7b-52k-int4-awq-ov`）** を同一条件で計測・比較する：
     1. **物理フットプリント**: IR ディスク容量（`MB`）、コンパイル済み NPU `.blob` 容量（`MB`）、Warm NPU ロード時間（`ms`）、推論後 **Working Set (`MB`)・Private RAM (`MB`)・USS (`MB`)** の削減量（`MB` および `%`）
     2. **推論スループット**: 平均 **TTFT (`ms`)**、**TPOT (`ms`)**、**生成速度 (`tok/s`)**
     3. **品質＆簡体字根絶検証**:
        - **Canary 12 問**（未装着無知自覚・マウント後 3 項目完全一致・Strict JSON）
        - **`self_specs` 8 問**（日本語長文仕様 QA 正答数 ＆ 簡体字混入率 `0.00%`）
        - **`EK-Bench-Mini` Stratified-40（4 軸 × 10 問 = 40 問）**：Stage-8 で生成した既存の `.aimod` カートリッジ群を **1 ビットも再コンパイルせず（SHA-256 一致を `assert`）** そのまま `52K` NPU コアに装着して 4 軸スコア（無知自覚・Mod 純度/反事実/`replace`・10-Mod Null-Safe・PII 0B/結晶化）を `152K` と横並び比較する。
     4. **多言語バイトフォールバック耐性プローブ（5 問）**: 簡体字中国語や絵文字・キリル文字混じりの入力をわざと `52K` NPU コアに投げても、クラッシュや文字化け暴走を起こさず UTF-8 バイトフォールバックで安全に日本語応答／無知自覚できることを確認する。
   - 全実測生データを `poc/.cache/stage12_results/stage12_vocab_surgery_52k_npu.json` に保存する。

3. **監査レポート ＆ 全 18 回帰スイート完走確認**:
   - `05_poc_and_eval/results/STAGE12_VOCAB_SURGERY_52K_NPU_AUDIT.md` に `152K` vs `52K` の全指標比較表と考察（Stage-13 の 0-Token トリアージヘッド移植に向けたベースモデル適格判定）をまとめる。
   - 既存 17 スイート＋新規 `run_stage12_vocab_surgery_52k.py --self-check` の **全 18 スイート（計 81 検証項目）すべて終了コード `0` PASS**、`git diff poc/ek_core/` が空（`0 B`）、既存 `qwen3-1.7b-int4-awq-ov` 無傷、`git status -s -uall` にバイナリ・キャッシュ混入が `0` 件であることを確認して報告すること（コミットは未実施のまま待機）。
