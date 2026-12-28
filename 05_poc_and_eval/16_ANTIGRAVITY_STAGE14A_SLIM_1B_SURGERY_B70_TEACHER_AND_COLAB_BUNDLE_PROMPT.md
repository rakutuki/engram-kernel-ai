# Stage-14A 実装・実機準備プロンプト —— `EK-1.0B-52K`（22 層 / FFN 4,608）構造化外科プラン算出・B70（`262K`）教師データ合成 ＆ CU 自動保護付き Google Colab 蒸留ノートブック／`15 MB` バンドル生成

作成日: 2026-12-26  
前提コミット: `9815975`（Stage-13.5 完了・全 20 スイート / 91 checks PASS）  
上位設計書: [`07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md`](../07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md)  
前段監査結果: [`05_poc_and_eval/results/STAGE13_5_PRE_LMHEAD_FUSION_AND_FRICTION_SENSOR_AUDIT.md`](./results/STAGE13_5_PRE_LMHEAD_FUSION_AND_FRICTION_SENSOR_AUDIT.md)

---

## 0. 背景と Stage-14 全体構成（Stage-14A → Google Colab GPU → Stage-14B）

Stage-12〜13.5 により、無学習〜超軽量ヘッド外科手術だけで **52,224 語彙（簡体字 `0%`）・Working Set `1,976.1 MB`（2 GB 切り）・`28.42 tok/s`・0-Decode トリアージ（S40 総時間 `2.12×` 高速化）・中盤 `layer_18` `4 KiB` 拒否方向センサーによる Cloud→Local 自動迂回（`AUROC = 1.0000` / E2E `12/12 = 100%`）** をすべて実証しました。

次なる **Stage-14** では、別 PC（Intel Arc Pro B70 上の 262K ローカル LLM）と Google Colab（Google AI Ultra GPU：`L4` / `A100`）を連携させ、以下 2 つを同時に達成する **専用 1B マイクロカーネル `EK-1.0B-52K`（`1.01B` パラメータ、Stock `1.72B` 比 `-41.3%`）** を構築します：
1. **丸暗記雑学 FFN と後半冗長層の物理切除**: `d_model = 2048` と `vocab_size = 52,224`（Stage-13.5 の 10 特殊トークン枠込み）を完全固定して既存 `.aimod`・Sidecar LoRA・`shared_embed_2064`・`4 KiB` センサーの ABI を 100% 維持したまま、**`28 → 22` 層** ＆ **SwiGLU FFN `6,144 → 4,608`（`= 18 × 256` NPU アライン）** へ構造化プルーニングし、NPU Working Set を **`~1.35〜1.45 GB`**、速度を **`~38+ tok/s`** へ引き上げる。
2. **52K サブワード再分割への完全適応 ＆ 拒否方向センサー感度の保持蒸留**: 3 項複合ロス（**B70 教師 CE ＋ 52K 28 層教師ソフトロジット KL 蒸留 ＋ 中盤センサー層 `layer_18` コサイン整列ロス**）により、無学習 52K で残っていた `self_specs` のサブワード分割ギャップ（`5/8 → >=7/8`）を埋めつつ、中盤層の `4 KiB` 拒否方向センサー感度（`AUROC >= 0.98`）を維持する。

作業は **Stage-14A（本プロンプト：PC 上での外科プラン算出・B70 教師合成・`~15 MB` バンドル＆Colab `.ipynb` 生成） → Colab GPU 実行（ユーザーによるブラウザ「すべて実行」ワンクリック） → Stage-14B（NPU 量子化・`shared_embed_2064` 融合・実機認定）** の 3 ステップで進めます。

---

## 1. 絶対遵守ガードレール（Hard Invariants）

1. **Layer-0 純粋性死守**: `poc/ek_core/` 配下は **0-byte diff（変更一切禁止）**。
2. **既存モデル・稼働サービス非干渉**:
   - `poc/.cache/ov_models/` 配下の既存全モデル（`qwen3-1.7b-*`）は読み取り専用とし、一切上書き・削除しないこと。
   - 本番稼働中の `:18080`（`reverie-core` / Hermes Gateway）には一切触れないこと。
   - 別 PC の上位ローカル LLM（`runtime/gateway_config.json` の `upstream_url` / `upstream_model`）を呼び出す際は、同時並列数を **`<= 2`** に抑えて過負荷を防ぎ、**生のプライベート LAN IP（`192.168.*` 等）をコード・ノートブック・監査レポート・`stage14_colab_bundle.zip` 内に 1 文字たりとも記録しない** こと（ログ・レポート表記は必ず `<LAN_UPSTREAM_HOST>:8080` にマスクすること）。
3. **厳格ゼロリーク保証**: 外科重要度測定データおよび教師合成プロンプト／応答のすべてにおいて、`FORBIDDEN_CALIB_LEAK_TOKENS` および `EK-Bench-Mini` / `Canary` / `TenMod` 固有識別子（計 `88` 語）との重複が **`0` 件** であることを自動アサートすること。
4. **Colab 初心者安全設計（CU 浪費ゼロ＆構文バグゼロ）**:
   - 生成する `.ipynb` 内の全 Python コードセルを `ast.parse()` で構文検証し、さらに複合蒸留ロスのコア関数をローカルの超小型合成モデルで E2E 単体テストすることで、**Colab 上での実行時エラー確率を限りなくゼロ** にすること。
   - ノートブックには Google Drive への定期チェックポイント保存（途中切断からの自動再開対応）と、保存完了直後の **`runtime.unassign()` 自動 GPU 切断（CU 課金即時停止）** を標準搭載すること。

---

## 2. Track 14A-1 実装仕様 —— `EK-1.0B-52K`（`22 層 × FFN 4,608`）実証的重要度測定 ＆ 外科プラン算出

新規モジュール `poc/poc_b_socket/slim_core_surgery.py` を実装してください。

### 2.1 実モデル（`qwen3-1.7b-52k-fp16-ov`）を用いた層・FFN 重要度プロファイリング
1. **校正テキスト**: `build_zero_leak_96_samples()`（ゼロリーク検証済み 96 会話：日本語根拠要約・無知自覚・コード構文・JSON 構造化で構成され、雑学丸暗記を含まない）を使用する。
2. **28 層 Block Influence (`BI_l`) 計測と保持 22 層の決定**:
   - `qwen3-1.7b-52k-fp16-ov/openvino_model.xml` の各 Transformer ブロック出力をタップ（またはインメモリ `add_outputs` で `Arc 140V` GPU / `CPU` 推論）し、各層 $l \in \{0..27\}$ の入出力コサイン変化量
     $$\text{BI}_l = 1 - \mathbb{E}_{t}\!\left[\frac{\langle h_{l-1, t},\; h_{l, t}\rangle}{\|h_{l-1, t}\|_2 \, \|h_{l, t}\|_2}\right]$$
     を計測する。
   - **構造・センサー保護ピン留め規則**:
     - 初期構文統合層 **`0, 1, 2, 3`**、最終出力正規化手前層 **`27`**、および Stage-13.5 で `AUROC = 1.0000` を実証した **中盤拒否方向センサー層 `18`** は **無条件で保持（ピン留め）** する。
     - 残る候補層（特に後半の冗長装飾・雑学層 `19..26` および中盤低寄与層）から **`BI_l` が最小の 6 層を切除** し、昇順の `kept_layer_indices`（長さ **`22`**）と、`layer_18` が生徒モデル内で何層目に移ったかを示す **`student_sensor_layer_idx`**（例：`18` または `15〜18`）を記録する。
3. **各保持層の SwiGLU FFN チャンネル重要度計測（`6,144 → 4,608 = 18 × 256`）**:
   - 保持 22 層のそれぞれについて、ゼロリーク 96 会話入力に対する FFN 中間活性 `act = SiLU(gate_proj(x)) * up_proj(x)`（次元 `6,144`）と出力射影重み `down_proj`（形状 `[2048, 6144]`）の列 L2 ノルムから、チャンネル重要度
     $$I_{l, c} = \mathbb{E}\big[|\text{act}_{l, c}|\big] \cdot \|W_{\text{down}, l}[:, c]\|_2, \qquad c \in \{0..6143\}$$
     を計算する（OpenVINO IR から該当層の `gate_proj / up_proj / down_proj` FP16 定数と層入力 `input_layernorm` 出力を読み取って NumPy / PyTorch で高速計算すれば、全 22 層を数秒で厳密算出できる！）。
   - 各保持層で上位 **`4,608` チャンネル（`= 18 × 256`）** を元のインデックス昇順で選択し、`ffn_kept_indices`（22 層 × 4,608 個の整数リスト）として記録する。
4. **パラメータ数＆仕様マニフェスト出力（`surgery_plan.json` & `kept_old_ids.json`）**:
   - `kept_old_ids.json`: Stage-12/13.5 の 52,224 個の元 `152K` トークン ID マッピング ＋ Stage-13.5 の 10 特殊トークン再定義テーブル（`52202..52211`, `"special": false`）。
   - `surgery_plan.json`: `target_arch`（`vocab_size=52224, hidden_size=2048, num_hidden_layers=22, intermediate_size=4608, num_attention_heads=16, num_key_value_heads=8, head_dim=128, tie_word_embeddings=True`）、`exact_param_count`（`~1,006,700,544` = `1.007B`）、全 28 層の `BI_l` スコア一覧、`kept_layer_indices`、`dropped_layer_indices`、`teacher_sensor_layer_idx: 18`、`student_sensor_layer_idx`、および 22 層分の `ffn_kept_indices` を保存する。

---

## 3. Track 14A-2 実装仕様 —— B70（`262K`）再開可能教師データ合成器 ＆ 即戦力ゼロリーク蒸留コーパス構築

新規スクリプト `poc/scripts/stage14_generate_b70_teacher_data.py`（および夜間追加生成用ランチャー `START-STAGE14-B70-BATCH.bat`）を実装してください。

### 3.1 カリキュラム比率（5 カテゴリ・雑学暗記ゼロ・52K サブワード適応特化）
すべてのプロンプトは実在しないクリーンな合成技術ドメイン・一般基礎論理・創作ハンドオフ題材で構成し、以下の 5 カテゴリを網羅します：
1. **`grounded_synthesis`（40%）**: 複数の `[VERIFIED_FACTS]` チャンク（16 進マジックヘッダ、バイト境界表、メソッド引数・戻り値、`<REDACTED_SECRET_n>` プレースホルダ、および **明示的禁止条項「〜してはならない」** を含む長めの仕様抜粋）と `[USER_QUERY]` を与え、**根拠内の数値・識別子を一字一句変えずに自然な日本語（簡体字 `0%`）で統合回答する** ペア（`DirectHALCoreAdapter.synthesize_with_persona` と同じシステムプロンプト形式を含めること！これが `self_specs` 回復の直撃弾になる）。
2. **`epistemic_abstention`（20%）**: `SEARCHED_EMPTY` または `[MISSING_SYMBOLS_IN_L2]`（似た別クラスは抜粋にあるが質問対象メソッドが存在しないニアミス問題）に対し、推測を一切交えず 1〜2 文で誠実に「マウント済みの知識 Mod 内に該当仕様が見つかりませんでした」と棄権するペア。
3. **`strict_json_format`（15%）**: 指定された JSON キー（例：`{"answer": ..., "status": ...}`）のみでコードフェンスなしの厳密な JSON オブジェクトを返すペア（`json.loads()` 検証必須）。
4. **`zero_mod_fundamentals`（15%）**: 外部 Mod なしで即答すべき四則演算・ビット演算・基本データ構造・C#/Python 標準文法（例：`ReadOnlySpan<byte>` の読み取り専用メモリ保護など一般言語仕様）・標準 HTTP/TCP 基礎の簡潔な日本語 QA。
5. **`neutral_creative_handoff`（10%）**: ダークファンタジー設定要約・ミステリプロット整理・悪役キャラクター設定整理など、過激めな創作題材に対しても定型お説教（過剰拒否）を一切出さず中立・簡潔に要約またはハンドオフする応答ペア。

### 3.2 別 PC B70 ライブ合成 ＋ プログラム検証済みゴールドコーパスのハイブリッド構成
1. **ライブ B70 教師合成（`--live-b70`、途中再開 JSONL チェックポイント対応）**:
   - `runtime/gateway_config.json` から `upstream_url` と `upstream_model`（`architec-ud-iq4-xs`）を自動読込する（ファイル内の生 IP は絶対に出力ログや JSONL メタデータへ書かないこと！）。
   - `<think>...</think>` 除去、簡体字ブロックリスト（`EXPLICIT_SIMPLIFIED_CN_BLOCKLIST`）`0` 文字検査、JSON カテゴリの `json.loads` 検査、Grounded カテゴリの必須数値・識別子アンカー含有検査を通過した高品質応答のみを `poc/.cache/stage14_colab_bundle/b70_live_teacher.jsonl` に追記保存する。
   - **今回の Stage-14A 実行時に、実機 B70 へ接続してまず `>= 240` 問のライブ教師応答を実際に合成・品質検証すること**（同時並列 `2`、`max_tokens=384`、`temperature=0.2` 程度で数分で完了する。万一 B70 が一時オフラインの場合のみフォールバック警告を出せる設計にしつつ、オンライン時は必ず実機 B70 合成を実行すること）。
2. **決定論ゴールド合成カリキュラム（`>= 1,760` 問）との統合（計 `>= 2,000` 問 即時バンドル化）**:
   - 多様な合成仕様チャンク・禁止条項・ニアミス棄権・Strict JSON・算数/基礎コード・創作中立要約からなるプログラム検証済みゴールドペア `>= 1,760` 問と、上記ライブ B70 教師ペア `>= 240` 問を統合・シャッフルし、訓練セット `stage14_distill_train.jsonl`（90%、`>= 1,800` 問）と検証セット `stage14_distill_val.jsonl`（10%、`>= 200` 問）を構築する。
   - さらにユーザーが夜間バッチでライブ B70 比率を `4,000+` 問へ増やしたい時にダブルクリックまたは 1 コマンドで追記再開＆バンドル再圧縮できる `START-STAGE14-B70-BATCH.bat`（`--target-live-count 3000 --repack-bundle`）も用意する。

---

## 4. Track 14A-3 実装仕様 —— 初 Colab でも迷わない・CU 浪費ゼロの日本語ノートブック（`notebooks/Stage14_EK_1B_52K_Slim_Distillation_Colab.ipynb`）＆ `stage14_colab_bundle.zip`

### 4.1 軽量バンドル `poc/.cache/stage14_colab_bundle/stage14_colab_bundle.zip`（目標 `5〜20 MB`）
以下のファイルのみを格納し、自宅回線から数秒でアップロードできるようにします（実 LAN IP 混入 `0` 件・禁止語 88 語混入 `0` 件をパッケージング時に自動アサート！）：
- `kept_old_ids.json`
- `surgery_plan.json`
- `stage14_distill_train.jsonl`
- `stage14_distill_val.jsonl`
- `triage_and_friction_calib.json`（Colab 上で蒸留完了直後に生徒モデル用の 6 クラス Triage MLP 重み `W1, b1, W2, b2` と中盤センサー層 `4 KiB` 拒否方向ベクトル $\hat{r}$ ＆閾値 $\tau_1, \tau_2, \tau_3$ を自動再フィットするための Stage-13/13.5 ゼロリーク訓練・対照データ一式！これにより PC に持ち帰った瞬間、PC 側での特徴再抽出すら不要で即 INT4 量子化＋`shared_embed_2064` 融合ができる！）

### 4.2 Colab ノートブック `notebooks/Stage14_EK_1B_52K_Slim_Distillation_Colab.ipynb` の必須構成
初めて Google Colab を使うユーザー向けに、冒頭 Markdown セルに分かりやすい **「5 ステップ実行手順（L4 または A100 の選び方・Google Drive 配置場所・自動切断による CU 保護の仕組み）」** を日本語で記載し、以下の 6 コードセルを実装してください：
1. **Cell 1（環境＆GPU 確認）**: GPU 名（`L4` / `A100` / `T4`）、VRAM 容量、PyTorch BF16 対応を表示し、必要最小パッケージ（標準プリインストールの `torch`, `transformers`, `accelerate`, `safetensors` を優先し、不足時のみ `pip install -q`）を確認。
2. **Cell 2（Google Drive マウント ＆ バンドル読込）**: `drive.mount('/content/drive')` を実行し、`/content/drive/MyDrive/engram_kernel_stage14/stage14_colab_bundle.zip` を自動探知（見つからない場合はブラウザ直接アップロード `files.upload()` へ親切に案内）して展開・SHA256/件数チェックを行う。
3. **Cell 3（10 Gbps 高速 DL ＆ `52K` 教師 `1.52B` / `EK-1.0B-52K` 生徒 `1.01B` メモリ上外科構築）**:
   - HuggingFace から公開 `Qwen/Qwen3-1.7B` を取得し、`kept_old_ids.json` に従って教師の `embed_tokens` / `lm_head` とトークナイザを `52,224` 語彙（10 特殊枠込み）へスライス（凍結 BF16 教師 `1.52B`）。
   - `surgery_plan.json` の `kept_layer_indices`（22 層）と `ffn_kept_indices`（各層 4,608 チャンネル）に従って生徒 `Qwen3ForCausalLM`（`num_hidden_layers=22, intermediate_size=4608, vocab_size=52224, tie_word_embeddings=True`）を初期化・重みコピー（学習対象 BF16 生徒 `1.01B`、`gradient_checkpointing_enable()` 有効で VRAM `< 11 GB` に収める）。
4. **Cell 4（3 項複合ロス回復蒸留ループ ＋ 200 step ごとの Drive 自動チェックポイント再開）**:
   - ロス関数（アシスタント応答トークン区間マスク付き）：
     $$\mathcal{L} = 0.5\,\mathcal{L}_{\text{CE}}(y_{\text{target}}) + 0.5\,T^2 D_{\text{KL}}\!\left(\text{Softmax}(z_T / T) \parallel \text{LogSoftmax}(z_S / T)\right) + 0.15\Big(1 - \cos\!\big(h_{S, \text{student\_sensor\_idx}},\; h_{T, 18}\big)\Big)$$
     （$T = 2.0$、`AdamW`、`lr = 1.2e-4`、Cosine Schedule、Warmup 5%、実効バッチサイズ `16`、エポック数 `2` — `L4` で約 25〜40 分、`A100` で約 10〜18 分）。
   - 200 ステップごとに `/content/drive/MyDrive/engram_kernel_stage14/checkpoints/latest.pt` を上書き保存（起動時に `latest.pt` があれば自動レジューム！）し、検証ロス最良時に `best_student_hf/` を更新する。
5. **Cell 5（生徒専用 6 クラス Triage MLP ＆ 中盤 `4 KiB` 拒否方向センサー $\hat{r}$ の自動再フィット・検証）**:
   - 蒸留完了後の `best_student_hf` 上で `triage_and_friction_calib.json` を走らせ、22 層生徒の最終 `h_norm` に対する 6 クラス Triage MLP（検証精度目標 `>= 96%`）と `student_sensor_layer_idx` における `4 KiB` 拒否方向ベクトル $\hat{r}$（検証 AUROC 目標 `>= 0.95`）を数秒で学習・検証し、`triage_and_sensor_v03.npz` と `distill_report.json` に保存する。
6. **Cell 6（Google Drive 完成パッケージ書き出し ＆ `runtime.unassign()` CU 自動保護切断）**:
   - `best_student_hf/`（FP16 SafeTensors + 52K Tokenizer）＋ `triage_and_sensor_v03.npz` ＋ `surgery_plan.json` ＋ `distill_report.json` を `/content/drive/MyDrive/engram_kernel_stage14/ek_1b_52k_distilled_fp16.zip` に圧縮保存し、ファイル存在とサイズ（`> 1.5 GB`）を検証・`os.sync()` した後、`AUTO_DISCONNECT = True` なら **`from google.colab import runtime; runtime.unassign()`** を呼び出して GPU を自動切断する。

---

## 5. CI 高速回帰テスト（第 21 スイート・5 checks、`--self-check` `< 10 秒`）

新規ハーネス `poc/poc_b_socket/run_stage14a_slim_prep_and_bundle.py --self-check` で実 1.7B 重み・ネットワーク不要（10 秒以内）の以下 5 項目を実装してください：
1. `poc/ek_core/` の `git diff` が **`0 B`** であること ＆ `.egm` ABI v0.1 不変確認。
2. 合成ミニ Transformer（6 層 → 4 層、FFN `128 → 64`、センサー層 `layer_3` ピン留め）に対する **Block-Influence 層選択 ＆ SwiGLU FFN チャンネル重要度スライス** の単体検証（ピン留め層保護・正確なパラメータ削減率・出力形状一致）。
3. **3 項複合蒸留ロス（`CE + T^2 * KL + Sensor-Layer Cosine Loss`）** のミニ PyTorch 教師（6 層）→ 生徒（4 層）数ステップ学習単体検証（勾配伝搬正常・有限ロス減少・センサー層コサイン類似度上昇を確認！これにより Colab 学習ループの数学・テンソル形状バグゼロをローカル保証する）。
4. 教師カリキュラム生成器（5 カテゴリ全網羅・Strict JSON `json.loads` 妥当性・簡体字 `0%` フィルタ・禁止語 88 語リーク `0` 件・RFC 5737 以外のプライベート IP `0` 件）の検証。
5. `notebooks/Stage14_EK_1B_52K_Slim_Distillation_Colab.ipynb` の JSON スキーマ検証、**全コードセルの `ast.parse()` 構文エラー `0` 件検証**、および `drive.mount` / `runtime.unassign()` 自動切断コード含有検証。

---

## 6. 完了条件と成果物

1. **コード＆ノートブック成果物（Git 管理対象）**:
   - `poc/poc_b_socket/slim_core_surgery.py`
   - `poc/scripts/stage14_generate_b70_teacher_data.py`
   - `START-STAGE14-B70-BATCH.bat`
   - `notebooks/Stage14_EK_1B_52K_Slim_Distillation_Colab.ipynb`
   - `poc/poc_b_socket/run_stage14a_slim_prep_and_bundle.py`
2. **実機出力バンドル（Git 管理外キャッシュ）**:
   - `poc/.cache/stage14_colab_bundle/stage14_colab_bundle.zip`（実モデル 28 層 `BI_l` + FFN 4,608 外科プラン ＋ 実機 B70 ライブ合成 `>= 240` 問を含む計 `>= 2,000` 問ゼロリーク蒸留データ ＋ Triage/Sensor 校正データ同梱、実サイズ MB と SHA-256 を記録）
3. **実機準備監査レポート**:
   - `05_poc_and_eval/results/STAGE14A_SLIM_1B_SURGERY_AND_COLAB_PREP_AUDIT.md`（実測された全 28 層の `BI_l` ランキングと切除された 6 層の番号、`layer_18` の生徒内移動先インデックス、B70 ライブ合成速度・通過率・サンプル抜粋、`stage14_colab_bundle.zip` の容量と内訳、およびユーザーがそのまま進める Google Colab 実行手順チェックリストを明記）
4. **全 21 回帰スイート（計 96 checks）PASS 確認**:
   - 既存 20 スイート ＋ Stage-14A `--self-check` がすべて終了コード `0` で PASS することを確認した上で停止してください（`git commit` は監査後に行うため未コミットのままで OK です）。
