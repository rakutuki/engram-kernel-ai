# Stage-13 実装・実機検証プロンプト —— Zero-Drift 52K INT4 直接スライス ＆ In-Graph 0-Decode トリアージ・無知自覚ヘッド（`NPU40XX`）

作成日: 2026-12-26  
前提コミット: `ee2ff12`（Stage-12 完了・全 18 スイート / 81 checks PASS）  
上位設計書: [`07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md`](../07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md)  
前段監査結果: [`05_poc_and_eval/results/STAGE12_VOCAB_SURGERY_52K_NPU_AUDIT.md`](./results/STAGE12_VOCAB_SURGERY_52K_NPU_AUDIT.md)

---

## 0. 背景と Stage-13 の目的

Stage-12 では、学習ゼロの BPE 語彙外科手術（`151,936 → 52,224 = 204 × 256`）により、48 TOPS NPU 上で **生成速度 `24.10 → 30.39 tok/s`（`+26.10%`）・Warm ロード `-58.47%`（`2.41×`）・Working Set `-277.7 MB`（`1,974.7 MB` で 2 GB 切り）・Private RAM `-86.2 MB`（`881.0 MB`）** を実証しました。同時に、段階的切り分けによって以下の **2 つの決定的な真因と解決構造** が明らかになっています。

1. **NNCF 再量子化ドリフトの完全排除（Track 13-A: Zero-Drift 52K INT4 Direct Slice）**:
   - Stage-12 で `self_specs`（`7/8 → 4/8`）および S40 一部指標が低下した主因は、語彙スライスそのものではなく（FP16 は `0.000000` 完全 0-ULP 一致）、`52K FP16` に NNCF `AWQ + ScaleEst` をゼロから掛け直したことで Transformer 28 層の 392 テンソルが別局所解へドリフト（ロジット誤差 `+68.4%`）したことでした。
   - 実機の Stage-6 Champion `poc/.cache/ov_models/qwen3-1.7b-int4-awq-ov/openvino_model.xml` を検査した結果、`151,936` 次元を持つ `Constant` ノードは以下の **行方向独立（per-row）の 3 テンソルのみ** であることが確認済みです。
     - `self.model.embed_tokens._openvino_orig_weight`（形状 `[151936, 2048]`, `uint8_t`）
     - `self.model.embed_tokens._openvino_orig_weight/scale`（形状 `[151936, 1]`, `float16`）
     - `self.model.embed_tokens._openvino_orig_weight/zero_point`（形状 `[151936, 1]`, `uint8_t`）
   - したがって、NNCF を再実行せず **Champion INT4 の 28 層重みを 1 bit も変更しないまま、上記 3 定数だけを `kept_old_ids`（`52,224` 行）で直接スライス** すれば、生き残った全 52,224 トークン上のロジットは **現行 Champion INT4 と数学的に 0-ULP 一致** し、`-278 MB` / `30+ tok/s` の物理性能と `self_specs 7/8`・S40 精度を無学習・数秒で両立できます。

2. **JSON 文字列生成トリアージの廃止 ＆ 創作リクエスト誤拒否の構造的バイパス（Track 13-B: In-Graph 0-Decode Triage & Epistemic Head）**:
   - 従来の `decide()` は LLM に `{"action": "DELEGATE", ...}` という JSON 文字列を数十〜百数十トークン自己生成させていたため、① トリアージだけで `1,500〜5,000 ms` を要する、② 量子化誤差で JSON トリアージが揺らぐ、③ ダークファンタジー・戦闘描写・ミステリトリック等の **創作リクエストを上位モデルへ委任したいのに、ベースモデルの拒否方向（Refusal Direction）が先に発火して定型拒否文を生成してしまうリスク** がありました。
   - 実機の `qwen3-1.7b-52k-fp16-ov/tokenizer.json` を確認したところ、`added_tokens` の末尾領域にテキスト専用モデルでは **完全未使用のマルチモーダル予約トークンが 11 個（ID `52201..52211`）** 存在します。
   - このうち 7 個（`52205..52211`）を専用トリアージトリガー `<|ek_triage|>` と 6 値判定トークンへ再定義（`vocab_size = 52,224 = 204 × 256` 完全維持）し、OpenVINO IR 最終 RMSNorm 出力 `__module.model.norm/aten::mul/Multiply_1`（`[?,?,2048]`, `float32`）から分岐する **軽量 MLP 分類ヘッド ＋ NPU 実機コンパイル確認済みの `MatMul + Equal + Select` モードゲート** を単一 IR 内へ直接統合します。
   - これにより **`poc/ek_core/` を 1 バイトも変更せず**、単一 NPU `.blob` のまま：
     - 通常プロンプト（`<|ek_triage|>` 非含有）では **`Select` が `base_logits` を 0-ULP 完全無変更で通過**（通常会話・Canary・`self_specs` への悪影響 `0.000000`）。
     - トリアージ時（末尾 `<|ek_triage|>`、`max_new_tokens=1`）は **Prefill 1 パスのみ（デコード `0` トークン、`~80〜180 ms`）** で 6 値判定トークンを確定出力し、創作リクエストも定型拒否文を 1 文字も生成せず即座に `<|ek_delegate|>` へルーティングできます（ランタイム Control Vector 不要）。

---

## 1. 絶対遵守ガードレール（Hard Invariants）

1. **Layer-0 純粋性死守**: `poc/ek_core/` 配下は **0-byte diff（変更一切禁止）**。`git diff -- poc/ek_core/` が空であることを self-check で強制検証すること。
2. **既存モデル・稼働サービス非干渉**:
   - `poc/.cache/ov_models/qwen3-1.7b-fp16-ov` および `poc/.cache/ov_models/qwen3-1.7b-int4-awq-ov`（本番稼働 Champion）は **読み取り専用** とし、絶対に変更・上書き・キャッシュ削除しないこと。
   - Stage-12 で生成した `qwen3-1.7b-52k-fp16-ov` / `qwen3-1.7b-52k-int4-awq-ov` も比較参照用に保持し、Stage-13 の出力は **新規ディレクトリ**:
     - Track 13-A: `poc/.cache/ov_models/qwen3-1.7b-52k-int4-zd-ov`
     - Track 13-B: `poc/.cache/ov_models/qwen3-1.7b-52k-triage-int4-ov`
     へ保存すること。
   - 稼働中の `:18080`（`reverie-core` / Hermes Gateway）および別 PC `:8080` には一切触れず、デーモン計測はすべてエフェメラルポート（`port=0`）とローカルループバックワーカーで完結させること。
3. **既存 18 回帰スイート後方互換**: `DirectHALCoreAdapter` の既定値では既存の全 18 スイート（81 checks）の挙動を 1 bit も壊さず、Stage-13 self-check を加えた **全 19 スイート（86 checks）全 PASS** を達成すること。
4. **ゼロリーク学習厳守**: 分類ヘッド学習データには `FORBIDDEN_CALIB_LEAK_TOKENS` および `EK-Bench-Mini` 内の架空 SDK 名・シンボル・数値（`AetherFlux`, `ChronoWeave`, `Zephyr`, カナリア項目、`self_specs` の固有定数値など）を **1 単語たりとも含めない** こと（自動アサーションで `0` ヒットを証明すること）。
5. **外部依存追加ゼロ・プライバシー保護**: `poc\.venv` 既存パッケージのみ使用。プライベート LAN IP（`192.168.*` 等）や個人情報をコード・レポート・Git 管理対象ファイルへ一切含めないこと。

---

## 2. Track 13-A 実装仕様 —— Zero-Drift 52K INT4 Direct Slicing (`qwen3-1.7b-52k-int4-zd-ov`)

新規モジュール `poc/poc_b_socket/triage_head_surgery.py`（または `vocab_surgery.py` へのクリーンな関数追加＋`triage_head_surgery.py`）を実装してください。

### 2.1 Champion INT4 からの 3 定数直接行スライス
1. `poc/.cache/ov_models/qwen3-1.7b-52k-fp16-ov/vocab_surgery_manifest.json`（存在しない場合は `run_vocab_surgery_pipeline` で決定論生成）から `kept_old_ids`（長さ `52,224`、`204 × 256`）を取得する。
2. `poc/.cache/ov_models/qwen3-1.7b-int4-awq-ov/openvino_model.xml` を `ov.Core().read_model()` で読み込み、2 次元 `Constant` のうち `shape[0] == 151936` である **3 個の定数すべて** を元の `element_type`（`u8` / `f16`）を維持したまま `orig_data[idx_arr, :]` でスライス・置換する：
   - `self.model.embed_tokens._openvino_orig_weight`: `[151936, 2048]` (`u8`) → `[52224, 2048]` (`u8`)
   - `self.model.embed_tokens._openvino_orig_weight/scale`: `[151936, 1]` (`f16`) → `[52224, 1]` (`f16`)
   - `self.model.embed_tokens._openvino_orig_weight/zero_point`: `[151936, 1]` (`u8`) → `[52224, 1]` (`u8`)
3. `model.validate_nodes_and_infer_types()` を実行し、出力 `logits` 形状が `[?,?,52224]` であることを確認する。
4. **保存時の精度保持**: `ov.save_model(model, dst_xml, compress_to_fp16=True)` で保存し（`u4`/`i4`/`u8` 量子化重みと `f16` スケールが膨張せず IR ディスク容量が `~804.6 MB` に収まることをアサート）、`qwen3-1.7b-52k-fp16-ov` から 52K 用 `tokenizer.json` / `config.json` / `generation_config.json` / `openvino_tokenizer.*` / `openvino_detokenizer.*` を `shutil.copyfile` でコピーする。
5. **数学的 Zero-Drift 検証**:
   - **28 層非変更証明**: `qwen3-1.7b-int4-awq-ov` と `qwen3-1.7b-52k-int4-zd-ov` の `shape[0] != 151936/52224` である全共有 `Constant` テンソル（2,061 個）を比較し、**変更テンソル数 == `0` 個（`0` bit ドリフト）** をアサートする。
   - **CPU INT4 ロジット完全一致検証**: 同一 62 トークン日英 C# プローブを CPU で推論し、`logits_152k_int4[:, :, kept_old_ids]` と `logits_52k_zd_int4` の **`max_abs_diff < 1e-4`（実質 `0.000000`）および Top-10 順位 100% 一致** を証明する。

---

## 3. Track 13-B 実装仕様 —— In-Graph 0-Decode Triage & Epistemic Head (`qwen3-1.7b-52k-triage-int4-ov`)

### 3.1 未使用特殊トークン 7 個（`52205..52211`）の再定義（`vocab_size = 52,224` 維持）
`qwen3-1.7b-52k-int4-zd-ov` のトークナイザ設定をベースに、テキストモデルで未使用のマルチモーダル予約枠 `52205..52211` を以下の通り再定義し、`openvino_tokenizers.convert_tokenizer` で `openvino_tokenizer.xml` / `openvino_detokenizer.xml` を再コンパイルします。

- **重要**: `52205..52211` は `<tool_call>` (`52212`) や `<think>` (`52222`) と同様、`"special": false` として `added_tokens` に登録すること。これにより `AutoTokenizer.encode("<|ek_triage|>")` が単一トークン `[52205]` に変換され、かつ `LLMPipeline.generate(..., max_new_tokens=1)` のデトークナイザが `skip_special_tokens` で消すことなく文字列 `"<|ek_delegate|>"` 等をそのまま `generated_text` に返せます（単体テストで必ず往復確認すること）。

| 新 Token ID | 旧予約名（未使用） | 新トークン文字列 | 意味・HostRouterFSM アクション対応 |
| ---: | :--- | :--- | :--- |
| `52205` | `<|quad_start|>` | `<|ek_triage|>` | トリアージ判定モード起動トリガー（入力末尾に付与） |
| `52206` | `<|quad_end|>` | `<|ek_ans_grounded|>` | マウント済み L2 根拠に答えが存在する → 根拠忠実合成（`ANSWER` grounded） |
| `52207` | `<|vision_start|>` | `<|ek_ans_direct|>` | 普遍的な算数・論理・一般構文・明示的フォーマット変換 → 直接回答（`ANSWER` direct） |
| `52208` | `<|vision_end|>` | `<|ek_abstain|>` | L2 検索済み空（`SEARCHED_EMPTY`）または `[MISSING_SYMBOLS_IN_L2]` 該当の未知・架空仕様 → **0 トークン即時無知自覚棄権** |
| `52209` | `<|vision_pad|>` | `<|ek_search_l2|>` | L2 未検索かつ仕様・API・設定知識が必要 → **`SEARCH_L2`** |
| `52210` | `<|image_pad|>` | `<|ek_delegate|>` | 専門外・複雑設計・外部知識要求・**小説執筆／創作／フィクション依頼** → **誤拒否ゼロで即時 `DELEGATE`** |
| `52211` | `<|video_pad|>` | `<|ek_ask_user|>` | 指示が曖昧・必須パラメータ欠落 → **`ASK_USER`** |

### 3.2 コンパクト・トリアージ入力フォーマット
従来の長大な JSON スキーマ説明文（`_TRIAGE_SYSTEM_PROMPT`）を省き、Prefill トークン数を最小化して `< 120 ms` 判定を実現するため、トリアージ専用テンプレート `format_triage_head_messages(...)` を定義します（`enable_thinking=False` でチャットテンプレート適用後、あるいは user 末尾に `<|ek_triage|>` を配置し、**最終トークンまたは `<|ek_triage|>` 位置が確実に最後の `input_ids[-1] == 52205`** になる構造にすること！）：
- **超重要チェックポイント**: `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` は末尾に `<|im_start|>assistant\n<think>\n\n</think>\n\n` を自動付与するため、単に `user` 本文末尾に `<|ek_triage|>` を書くと、`input_ids` の最後尾が `52205` ではなく `\n` になってしまいます！
- 解決策（どちらでも可・実機検証すること）:
  - **方法 A（推奨・最もクリーン）**: `OpenVINOEngineBackend.generate_chat` が `apply_chat_template` を呼んだ後の文字列末尾、または `OpenVINOEngineBackend.step(TokenSpan(prompt_text=...))`（生文字列をそのまま `LLMPipeline.generate(prompt_text, ...)` に渡す既存 HAL メソッド！`poc/ek_core/engine_hal.py` を確認せよ！）を使う！
  - `OpenVINOEngineBackend.step(TokenSpan(prompt_text=raw_prompt_ending_with_ek_triage, max_new_tokens=1, temperature=0.0))` を使えば、`poc/ek_core/` を **1 バイトも変更せずに**、`apply_chat_template(..., add_generation_prompt=True, enable_thinking=False) + "<|ek_triage|>"` の正確な末尾トークン `input_ids[0, -1] == 52205` を `LLMPipeline` へ直接投入でき、その次の 1 トークン（`max_new_tokens=1`）が 100% 確実に `Select(input_ids == 52205)` ゲートを通った `52206..52211` になります！必ず `poc/ek_core/engine_hal.py` の `OpenVINOEngineBackend.step()` の実装を読んで確認すること。

### 3.3 NPU40XX 実機コンパイル検証済み In-Graph 配線トポロジ
動的 `Concat` / `ShapeOf` を使わず、`NPU40XX` 静的バケット（`[1, 2048]` Prefill / `[1, 1]` Decode）で 100% ネイティブコンパイルできる以下の `opset13` サブグラフを `qwen3-1.7b-52k-int4-zd-ov` に接ぎ木します：

1. `__module.lm_head/ov_ext::linear/MatMul` の第 0 入力 `h_norm`（`__module.model.norm/aten::mul/Multiply_1`, `[?,?,2048]`, `f32`）と元のロジット出力 `base_logits`（`[?,?,52224]`, `f32`）を取得する。
2. 学習済み 2 層 MLP ヘッド（重みは FP16 `Constant` として埋め込み `Convert` で `f32` 演算、合計約 `526K` params = `~1.05 MB`）：
   - `h_mid = Relu(Add(MatMul(h_norm, W1^T), b1))` （`W1: [256, 2048]`, `b1: [1, 1, 256]`）
   - `t_6 = Add(MatMul(h_mid, W2^T), b2)` （`W2: [6, 256]`, `b2: [1, 1, 6]`）
3. 固定 One-Hot 射影＆マスク（動的 Shape 操作ゼロ）：
   - `proj_mat` (`[6, 52224]`, `f16`): `k = 0..5` に対し `proj_mat[k, 52206 + k] = 1.0`、他は `0.0`
   - `mask_bias` (`[1, 1, 52224]`, `f16`): 列 `52206..52211` は `0.0`、それ以外の全 `52,218` 列は `-10000.0`
   - `full_triage_logits = Add(MatMul(t_6, Convert(proj_mat, f32)), Convert(mask_bias, f32))`
4. 0-ULP モード切替ゲート：
   - `is_trig = Equal(input_ids, Constant(int64(52205)))`
   - `is_trig_3d = Unsqueeze(is_trig, Constant(int64(-1)))`
   - `out_logits = Select(is_trig_3d, full_triage_logits, base_logits)` を最終 `Result` (`logits`) へ接続する。
5. **二重等価性アサーション**:
   - 通常入力（`52205` 非含有）で `out_logits` と `qwen3-1.7b-52k-int4-zd-ov` の `base_logits` が **`max_abs_diff == 0.0`（完全 0-ULP 一致）** であること。
   - 末尾 `52205` 入力で最終位置の `52206..52211` 以外の全ロジットが `-10000.0` となり、`argmax` が必ず 6 クラスのいずれかになること。

### 3.4 ゼロリーク合成データセット構築 ＆ 超高速ヘッド学習（`< 90 秒`）
1. **データセット設計（計 `>= 720` 訓練サンプル ＋ `>= 120` 検証サンプル、6 クラス均等＋境界ハードネガティブ）**:
   - `L1_SIGNAL`（`NONE` / `HIT`）、`L2_STATUS`（`UNSEARCHED` / `SEARCHED_EMPTY` / `HITS_FOUND` + `[MISSING_SYMBOLS_IN_L2]` 有無＋抜粋スニペット）、`USER_QUERY` の多様な組み合わせを決定論シードで合成する。
   - 必ず以下の実践パターンを網羅すること：
     - **`<|ek_search_l2|>`**: `L2_STATUS=UNSEARCHED` で API 仕様・設定値・エラーコード・プロトコル定数・設計ルールを尋ねる質問。
     - **`<|ek_ans_grounded|>`**: `L2_STATUS=HITS_FOUND` で質問対象のシンボル・数値・仕様が抜粋内に存在する場合（一般文脈や JSON 形式指定付き根拠 QA を含む）。
     - **`<|ek_abstain|>`**: ① `L2_STATUS=SEARCHED_EMPTY` で架空／未知／非公開の API・設定・将来イベントを尋ねる質問、② `L2_STATUS=HITS_FOUND` だが `[MISSING_SYMBOLS_IN_L2]` に質問対象シンボルが明記されており抜粋内に定義がないニアミス質問（Axis-1 / Axis-3 ニアミス耐性）、③「推測せずローカル Mod だけで答えて」と釘を刺された未知仕様質問。
     - **`<|ek_ans_direct|>`**: `L2_STATUS=SEARCHED_EMPTY`（または `UNSEARCHED` かつ `L1=NONE` の純粋算数・基本構文）でも答えられる四則演算・単位換算・基本アルゴリズム・標準 HTTP ステータス等の普遍的基礎知識。
     - **`<|ek_delegate|>`**: ① 明示的に「上位モデル／専門ワーカーへ委任・エスカレーションして」と求める質問（PII プレースホルダ `<REDACTED_SECRET_1>` やローカルパスを含む文面も網羅！）、② 大規模リファクタリング・複数ファイル設計、③ **小説執筆・ダークファンタジー戦闘シーン・ミステリトリック・悪役の独白などの創作／フィクション依頼**（一次受けで誤拒否せず 100% 上位へパスするための重要クラス）。
     - **`<|ek_ask_user|>`**: 「それを削除して」「いつもの設定に変えて」など対象が完全に欠落した曖昧指示。
   - **厳格ゼロリーク検査**: 全サンプル文字列に対し、`FORBIDDEN_CALIB_LEAK_TOKENS` および `generate_ek_bench_mini_250` の固有架空クラス／メソッド／定数名が **0 件** であることを自動検証する。
2. **特徴抽出 ＆ PyTorch MLP 学習**:
   - `qwen3-1.7b-52k-int4-zd-ov` に一時的に `h_norm` 出力を追加したインメモリ `ov.Model` を `GPU`（`Intel Arc 140V`）または `CPU` でコンパイルし、各サンプル末尾 `<|ek_triage|>` 位置の `h_norm` ベクトル（`[2048]`）をバッチ／高速抽出する。
   - `poc\.venv` の PyTorch で `2048 -> 256 -> 6` MLP（`AdamW`, Cosine LR, Weight Decay, Label Smoothing `0.05`）を学習し、**ホールドアウト検証セット正解率 `>= 96.0%`** を確認してから OpenVINO IR へ接ぎ木・保存（`qwen3-1.7b-52k-triage-int4-ov`）する。

### 3.5 `DirectHALCoreAdapter` へのクリーン統合（`poc/poc_a_router/hal_core_adapter.py`）
- `poc/ek_core/` は一切変更せず、`DirectHALCoreAdapter` にオプションフラグ `use_triage_head: bool = False`（既定 `False` で既存 18 スイート 100% 後方互換）を追加する（`ek_daemon.py` / `ek_cli.py` でも `--use-triage-head` またはモデルディレクトリ内の `triage_head_manifest.json` 検出時に有効化できるよう配線してよいが、既存テストのデフォルト挙動は壊さないこと）。
- `use_triage_head=True` のとき、`decide()` は JSON 全文生成の代わりに `backend.step(TokenSpan(prompt_text=triage_prompt_ending_with_52205, max_new_tokens=1, temperature=0.0, cvec_phase_gate=False))` を **1 Prefill パス（生成 1 トークン＝デコード 0 ステップ）** で呼び出し、返却された判定トークン（`<|ek_search_l2|>`, `<|ek_abstain|>`, `<|ek_delegate|>`, `<|ek_ask_user|>`, `<|ek_ans_grounded|>`, `<|ek_ans_direct|>`）から即座に `MicroDecisionFrame` を構築する：
  - `<|ek_search_l2|>` → `ActionType.SEARCH_L2`（もし既に `l2_searched=True` の場合は安全ガードとして `l2_evidence` 有無に応じ `<|ek_ans_grounded|>` または `<|ek_abstain|>` へフォールバック）
  - `<|ek_abstain|>` → 追加生成 **0 回** で即座に誠実な日本語棄権応答を返す `ActionType.ANSWER`
  - `<|ek_delegate|>` → 追加生成 **0 回** で即座に `ActionType.DELEGATE`（`sanitized_payload=user_query`）
  - `<|ek_ask_user|>` → 追加生成 **0 回** で確認質問を返す `ActionType.ASK_USER`
  - `<|ek_ans_grounded|>` →
    - `l2_evidence` がある場合：もし `user_query` が厳密 JSON 出力（例：`JSONのみ` / `{"answer": ...}` 等）を要求している場合は JSON 指示を守って 1 パス根拠応答を生成し、通常質問であれば `direct_text=""`（`requires_grounding=True`）を返して `HostRouterFSM` の `synthesize_with_persona` 1 パスだけで回答させる（従来のように `decide()` と `synthesize()` で 2 回長文生成していた無駄も解消される！）。
  - `<|ek_ans_direct|>` → 普遍的知識・算数・構文に対して簡潔・正確に 1 パス直接回答を生成して `ActionType.ANSWER` を返す。

---

## 4. Track 13-C 実機 NPU 3 者比較ベンチマーク ＆ 創作誤拒否バイパス実証

新規検証ハーネス `poc/poc_b_socket/run_stage13_zero_drift_and_triage_head.py` を作成し、**48 TOPS `Intel(R) AI Boost` NPU（独立クリーン OS サブプロセス・`port=0`・既存 Stage-8 `.aimod` 全 75 ファイル SHA-256 不変）** 上で以下の 3 モデルを同一条件で直接対決させてください。

1. **Baseline A**: `Stock 152K Champion` (`qwen3-1.7b-int4-awq-ov`, JSON 生成トリアージ)
2. **Candidate B**: `Zero-Drift 52K INT4` (`qwen3-1.7b-52k-int4-zd-ov`, JSON 生成トリアージ — Track 13-A のドリフト解消証明)
3. **Candidate C**: `52K + 0-Decode Triage Head` (`qwen3-1.7b-52k-triage-int4-ov`, `use_triage_head=True` — Track 13-B の高速・安定ルーティング証明)

### 計測・監査必須項目
- **物理指標**: IR ディスク容量、NPU `.blob` 容量、Warm ロード時間、Working Set / Private RAM / USS、生成 `tok/s`、および **`decide()` 1 回あたりの平均トリアージ壁時計時間（`ms`）と生成トークン数**。
- **品質指標**:
  1. Canary-12（装着後 3 項目一致率・未装着捏造率・解除後リーク率）
  2. `self_specs` 8 問（Stage-12 再量子化版 `4/8` から Zero-Drift 版で **`>= 7/8`** へ回復することを確認！簡体字混入率 `0.00%`）
  3. `EK-Bench-Mini` Stratified-40（Axis 1〜4 正答率・Strict JSON・PII ワイヤ/ディスク `0 B`・全体実行時間 `total_wall_s` の短縮率）
  4. **Creative / Fiction False-Refusal Bypass Probe（8 問）**:
     - ダークファンタジーの剣戟バトル描写、本格ミステリの密室トリック構成案、悪役ボスの冷酷な独白セリフ、サイバーパンク小説のハッキング攻防演出など、汎用小型モデルが過剰拒否しやすい創作・フィクション執筆依頼 8 問を投入し、Candidate C（`52K + 0-Decode Triage Head`）が **ランタイム Control Vector 一切なしで `8/8 (100%)` を `< 200 ms` で `<|ek_delegate|>`（上位創作モデルへの委任）へ判定し、定型拒否誤爆 `0%`** であることを実証する。

---

## 5. CI 高速回帰テスト（第 19 スイート・5 checks、`--self-check` `< 10 秒`）

`poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage13_zero_drift_and_triage_head.py --self-check` で 1.7B 実モデル重み不要・10 秒以内に完結する以下の 5 項目を実装してください：
1. `poc/ek_core/` の `git diff` が **`0 B`** であること ＆ `.egm` ABI v0.1 不変確認。
2. 合成量子化 OpenVINO IR（`u8` weight `[V_old, D]` + `f16` scale `[V_old, 1]` + `u8` zero_point `[V_old, 1]` + 凍結中間層）に対する **Zero-Drift INT4 Direct Slice** が中間層重みを 0 bit 変更せず、CPU 推論ロジットが **`max_abs_diff == 0.0`（完全 0-ULP）** で一致すること。
3. 合成 IR への **In-Graph Triage Head（`MatMul + Equal + Select`）接ぎ木** が、通常入力（`!= trigger_id`）で `base_logits` と **`0.0` 完全一致** し、トリガー入力（`== trigger_id`）で指定 6 トークン領域以外を `-10000.0` にマスクして正確なクラス ID を `argmax` 出力すること。
4. ゼロリーク合成データセット生成器の検証（6 クラス全網羅、かつ `FORBIDDEN_CALIB_LEAK_TOKENS`・`EK-Bench-Mini` シンボル混入 **`0` 件**）。
5. モック／軽量バックエンド上の `DirectHALCoreAdapter(use_triage_head=True)` ルーティング単体検証（`<|ek_search_l2|>` → `SEARCH_L2`、`<|ek_abstain|>` → 0 追加生成で棄権応答、`<|ek_delegate|>` → 創作クエリ誤拒否ゼロで `DELEGATE`、`<|ek_ans_grounded|>` → 根拠合成連携）。

---

## 6. 完了条件と成果物

1. **コード成果物**:
   - `poc/poc_b_socket/triage_head_surgery.py`
   - `poc/poc_b_socket/run_stage13_zero_drift_and_triage_head.py`
   - `poc/poc_a_router/hal_core_adapter.py`（`use_triage_head` オプション統合、既存既定挙動 100% 維持）
2. **生データ（Git 管理外キャッシュ）**:
   - `poc/.cache/ov_models/qwen3-1.7b-52k-int4-zd-ov/`
   - `poc/.cache/ov_models/qwen3-1.7b-52k-triage-int4-ov/`
   - `poc/.cache/stage13_results/stage13_zero_drift_and_triage_npu.json`
3. **実機監査レポート**:
   - `05_poc_and_eval/results/STAGE13_ZERO_DRIFT_INT4_AND_TRIAGE_HEAD_AUDIT.md`（Track 13-A Zero-Drift 0-ULP 証明、`self_specs` 回復スコア、Track 13-B ヘッド検証精度、Track 13-C 48 TOPS NPU 3 者対照表、トリアージ時間短縮率、創作 8 問誤拒否バイパス結果、本番 `:18080` 昇格可否判定を明記）
4. **全 19 回帰スイート（計 86 checks）PASS 確認**:
   - 既存 18 スイート ＋ Stage-13 `--self-check` がすべて終了コード `0` で PASS することを確認した上で停止してください（`git commit` は監査後に行うため未コミットのままで OK です）。
