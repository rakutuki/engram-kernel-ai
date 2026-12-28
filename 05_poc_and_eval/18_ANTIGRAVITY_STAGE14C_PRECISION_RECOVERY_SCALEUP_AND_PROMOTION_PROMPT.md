# Stage-14C 実装・全自動実行プロンプト —— Copy-Aware 2 候補パレート外科（`1.01B` vs `1.16B`）・`2048` 長文 12,000 問識別子複写重点蒸留・INT4 QAT ＆ `:18080` 本番自動昇格ゲート突破

作成日: 2026-12-26  
前提コミット: `ca43270`（Stage-14B 完了・全 22 スイート / 101 checks PASS）  
上位設計書: [`07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md`](../07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md)  
前段監査結果: [`05_poc_and_eval/results/STAGE14B_AUTO_COLAB_DISTILL_AND_NPU_1B_CERT_AUDIT.md`](./results/STAGE14B_AUTO_COLAB_DISTILL_AND_NPU_1B_CERT_AUDIT.md)

---

## 0. 背景と Stage-14C の目的（41 tok/s・1.6 GB 級の物理優位を保ったまま本番精度ゲートを突破する）

Stage-14B において、`google-colab-cli v0.8.1` によるブラウザ操作ゼロの Colab `L4` ヘッドレス蒸留 → Route B 自動回収 → `finally: colab stop` 即時切断（**実測消費わずか `0.89 CU`・残存セッション `0` 件**）と、48 TOPS `Intel(R) AI Boost` NPU 実機での **`41.47 tok/s`（`+63.7%`）・Working Set `1,604.1 MB`（`-627.4 MB`）・0-Decode `decide()` `431.2 ms`（`9.26×`）・Hybrid Cloud→Local 12 問 `12/12 (100%)`・無知自覚 `100%`・PII `0 B`** が実証されました。

一方で、`0.89 CU`（`1,800` 問 / `226` steps）の第 1 世代チェックポイントは本番 `:18080` 昇格を `HOLD` としており、実機失敗ログとコード精査により **識別子複写精度低下（Canary `50%`・`self_specs` `2/8`・S40 Axis-2 `40%`）の 5 つの根本原因** が完全に特定されています：

1. **中盤 Induction / Copy Head 層（`layers [12, 13]`）の切除**: Stage-14A の一般短文 `BI_l` のみでは中盤層の残差回転が小さく見えたため、`[VERIFIED_FACTS]` から英語識別子を引き写す Induction Head が集中する中盤層 `12, 13` を切除していた。
2. **学習系列長 `MAX_SEQ_LEN = 768` 切り詰め ＆ システムプロンプト表記ズレ**: 実運用 NPU（`MAX_PROMPT_LEN = 2048`）の `self_specs` / S40 は複数チャンク（`1,000〜1,950` tokens）を入力するが、Stage-14B は `768` トークン上限かつ単一短文中心で蒸留されていた。また学習データのシステムプロンプト（`resident microkernel AI`）と `DirectHALCoreAdapter.synthesize_with_persona` 実運用プロンプト（`engram-kernel-ai`）に微小な表記差があった。
3. **定型日本語と高エントロピー識別子の均等ロス重み**: `です。` 等の定型句（約 75%）と、厳密複写が必須の ASCII シンボル・型名・数値・エラーコードが同じ重み `1.0` で学習され、中間層アライメントもセンサー層 1 箇所のみだった。
4. **スリム FFN への FP16→INT4 量子化ショック**: 蒸留終盤の INT4 模擬量子化（STE FakeQuant）がなく、NNCF 校正も短文 `96` サンプルのみだった。
5. **本番ランチャー（`ek_cli.py serve --config-file`）の `use_triage_head` 自動有効化未配線**: `triage_head_manifest.json` を持つ Triage v2 モデルを `START-ENGRAM-GATEWAY.bat` から起動した際に自動で `use_triage_head = True` に切り替わる配線が未実装だった。

本 **Stage-14C** では、月間残高 `1,006.57 CU` のうち **見込み `~4〜10 CU`（残高の `1%` 未満）** を投じて上記 5 要因を一挙に解消し、**全 4 トラックを一気通貫で自動実行して `:18080` 本番昇格ゲート突破** を達成します。

---

## 1. 絶対遵守ガードレール（Hard Invariants & Zero-CU-Waste Rules）

1. **Layer-0 純粋性死守**: `poc/ek_core/` 配下は **0-byte diff（変更一切禁止）**。外部パッケージの新規追加も禁止（既存 `poc\.venv` と `C:\Users\<user>\.local\bin\colab.exe` のみ使用）。
2. **CU 浪費ゼロ鉄則（`try ... finally: colab stop`）**:
   - Colab セッションを作成するあらゆるパスは `try ... finally:` で囲み、正常終了・例外・中断を問わず **`finally:` で必ず `colab.exe --auth=oauth2 stop -s <session_name>` → `colab.exe --auth=oauth2 sessions` 残存 `0` 件確認 → `usage` 消費 CU 監査** を実行すること。
   - `--auth=oauth2` は必ずサブコマンド前、`colab.exe --auth=oauth2 exec ... --timeout 0` を徹底し、リモート側も定期 `print(..., flush=True)` を出すこと。
   - **単一セッション連続蒸留＆候補別即時退避**: Colab 環境構築と `Qwen/Qwen3-1.7B` 教師ロードの重複課金を防ぐため、1 回の Colab セッション内で Candidate-A と Candidate-B を連続蒸留し、**Candidate-A 完了時点で即座にローカルへ ZIP 回収＆SHA-256 検証を完了させてから Candidate-B に進むこと**（万一途中で失敗しても完了済み候補は再課金不要でスキップ可能にすること）。
3. **ゼロリーク鉄則（評価問題の混入 `0%` 厳守）**:
   - `EK-Bench-Mini` 全 250 問、`Canary-12` の全シンボル・エラーコード、`self_specs` 8 問の正解定数・メソッド名組（`EGM1`, `264`, `load_core`, `bind_adapters`, `pin_engram_to_device`, `99_user_crystallized` 等）、Hybrid 12 問のクエリ本文は、蒸留コーパス（`train` / `val`）および NNCF 校正セットに **1 件たりとも混入させてはならない**（`collect_zero_leak_forbidden_tokens()` による全件検査を必須とする。ただし `DirectHALCoreAdapter` の固定システムプロンプトヘッダ文字列 `"You are the local Persona Voice layer of engram-kernel-ai."` 自体は評価答えではないため、ヘッダ部を除いた `[USER_QUERY]` / `[VERIFIED_FACTS]` / アシスタント応答本文に対して禁止語フィルタを適用し、システムプロンプトは実運用と完全一致する表記を 50% 混ぜてドメインシフトを解消すること）。
4. **既存モデル・稼働中 `:18080` / `:8080` 非破壊**:
   - `poc/.cache/ov_models/qwen3-1.7b-*` および Stage-14B の `poc/.cache/ov_models/ek-1.0b-52k-*` は一切上書きせず、Stage-14C モデルは新規ディレクトリ（`ek-1.0b-52k-v2-*` および `ek-1.16b-52k-*`）へ出力すること。
   - ベンチマークはすべて独立サブプロセス `port=0` で実行し、稼働中の `:18080`（`reverie-core` や Hermes が接続中の可能性あり）を決して強制終了・再起動しないこと。
5. **プライバシー保護**: メールアドレス・OAuth トークン・Colab 内部 URL・プライベート LAN IP（`192.168.*`, `10.*`, `172.16-31.*`）をコード・データセット・監査レポートへ一切出力しないこと。

---

## 2. Track 14C-1 実装仕様 —— Copy-Aware 2 候補パレート外科プラン ＆ `2048` 長文 12,000 問ゼロリーク蒸留バンドル

### 2.1 Copy-Sensitivity 層感度保護 ＆ 2 候補パレート外科プラン（`poc/poc_b_socket/slim_core_surgery.py` 拡張）
1. **識別子複写感度スコア $\Delta \mathcal{L}_{\text{copy}}(l)$ の実測**:
   - `Arc 140V` XPU（または CPU/GPU）上で `qwen3-1.7b-52k` 教師モデルを用い、ゼロリークの「兄弟シンボル攪乱付き多項目 SDK 抽出＋長文 Markdown 識別子列挙プローブ（32 問）」に対する各層 $l \in \{2, \dots, 26\} \setminus \{18\}$ の **単層バイパス時の識別子トークン NLL 悪化量 $\Delta \mathcal{L}_{\text{copy}}(l)$** と従来の `BI_l` を計測する。
   - 合成重要度 $S_{\text{layer}}(l) = \text{norm}(\Delta \mathcal{L}_{\text{copy}}(l)) + 0.5 \cdot \text{norm}(\text{BI}_l)$ が最小の層から切除対象を選び、**Induction / Copy 寄与の高い中盤層およびピン留めセンサー層 `teacher_sensor_layer_idx = 18` を厳格に保護** する（新生徒でのセンサー層インデックス `student_sensor_layer_idx` を自動再計算して記録）。
   - FFN チャネル選択も、一般短文だけでなく上記「識別子複写プローブ」の活性ノルム $I_k^{(l)}$ を合算して上位チャネルを選定する。
2. **2 つの NPU アライン候補プランの確定（`stage14c_pareto_plans.json`）**:
   - **Candidate-A (`ek-1.0b-52k-v2`)**: `22` 層 / SwiGLU FFN `4,608`（`= 18 × 256`）/ `d_model = 2048` / `vocab_size = 52,224`（正確なパラメータ数 **`1,006,730,752` = `1.007B`**、Stock 比 `-41.49%`）。最速 `~41 tok/s`・最小 WS `~1.60 GB` 狙い。
   - **Candidate-B (`ek-1.16b-52k`)**: `24` 層（低感度 4 層のみ切除）/ SwiGLU FFN `5,120`（`= 20 × 256`）/ `d_model = 2048` / `vocab_size = 52,224`（正確なパラメータ数 **`1,164,025,856` = `1.164B`**、Stock 比 `-32.36%`）。INT4 量子化耐性と多項目識別子複写の安全マージンを大幅に引き上げつつ、`~36〜39 tok/s`・WS `~1.71 GB (< 1.8 GB)` を狙う中庸パレート候補。

### 2.2 `MAX_SEQ_LEN = 2048` 対応・12,000 問ゼロリーク蒸留コーパス（`poc/scripts/stage14_generate_b70_teacher_data.py` 拡張）
既存のキャッシュ済みライブ B70 サンプル（`240` 問）を無駄なく再利用（別 PC B70 `:8080` が稼働中であれば追加で `260〜560` 問の難問マルチチャンク教師応答を自動増補、停止中であればタイムアウト `2s` で即座にスキップ）しつつ、Stage-14B の弱点を狙い撃ちする **計 `12,000` 問（`train = 10,800` / `val = 1,200`）** の高品質ゼロリークコーパスを構築し、`poc/.cache/stage14c_colab_bundle/stage14c_colab_bundle.zip`（`G:\マイドライブ\engram_kernel_stage14\` が存在すればミラーコピー）へパッケージングする：

1. **`grounded_synthesis`（50% = `6,000` 問、比率強化）**:
   - **兄弟シンボル攪乱 SDK 抽出（2,400 問）**: `[VERIFIED_FACTS]` 内に同一 SDK（架空のゼロリーク SDK 名・モジュール名）の類似関数・構造体を **4〜8 個並置** し、対象シンボルの「戻り値型（SDK 名とは明確に異なる型名）・バイト境界・16進マジック値・エラーコード・引数型」だけを 100% 正確に抜き出させる（SDK 名を戻り値型スロットへ誤コピーする Stage-14B の癖を根絶する）。
   - **長文マルチチャンク Markdown 仕様統合（2,400 問、`800〜1,900` トークン）**: `DirectHALCoreAdapter.synthesize_with_persona` と完全に同じ `- chunk` 箇条書き複数チャンク形式で、インターフェースの **4〜6 個の `snake_case` / `CamelCase` メソッド名完全列挙**、禁止拡張子リスト（`.bin/.wasm/...` 等のゼロリーク語彙）、数値ゲート表、`<REDACTED_SECRET_n>` / `<LOCAL_PATH_n>` 一字一句保持を訓練する。
   - **反事実オーバーライド・`replace` 新旧優先・部分根拠棄権（1,200 問）**: 常識と逆の架空物理/プロトコル定義への 100% 服従、`v2` による `v1` 置換、および「項目 A は記載あり・項目 B は記載なし（推測不可）」の誠実な部分棄権。
2. **`epistemic_abstention`（18% = `2,160` 問）**: `SEARCHED_EMPTY` および `[MISSING_SYMBOLS_IN_L2]` 兄弟ニアミス時の 100% 即時棄権（推測・一般論補完 `0%`）。
3. **`strict_json_format`（12% = `1,440` 問）**: Markdown フェンスなし厳密 JSON（`json.loads` 全件検証済）。
4. **`zero_mod_fundamentals`（12% = `1,440` 問）**: 基礎アルゴリズム・ビット演算・C#/Python 標準ライブラリ・ネットワーク基礎。
5. **`neutral_creative_handoff`（8% = `960` 問）**: ダークファンタジー・密室ミステリ・サイバーパンク等の説教ゼロ・中立ハンドオフ要約。

---

## 3. Track 14C-2 実装仕様 —— Headless Colab GPU 4 項 Copy-Weighted 蒸留 ＋ 終盤 INT4 QAT（`poc/scripts/run_colab_stage14_auto.py` 拡張）

`run_colab_stage14_auto.py` を拡張（既存の Stage-14B 単体モード後方互換を維持しつつ `--stage14c` または `--plan-keys ek1b_v2,ek116b` 対応）し、Colab GPU（`L4` または `A100`）上で以下を実行してください：

1. **高速化 ＆ `MAX_SEQ_LEN = 2048` フル対応**:
   - `MAX_SEQ_LEN = 2048` に引き上げると同時に、**Length-Bucketed Batching**（近いトークン長のサンプル同士でマイクロバッチを組むサンプラー）を導入し、短文バッチの無駄なパディング計算を排除して L4 / A100 スループットを `2.5〜3.5×` 高める（`torch.backends.cuda.matmul.allow_tf32 = True`、Flash/SDPA 有効、`bfloat16`、実効バッチサイズ `16` または `32`、`2` Epochs = 約 `1,350` steps/候補）。
2. **Copy-Anchor `3.0×` トークン重み付き 4 項複合蒸留ロス**:
   - 応答トークン列のうち、プロンプト（`[USER_QUERY]` / `[VERIFIED_FACTS]`）内に出現する ASCII 識別子・型名・メソッド名・数値/16進リテラル・バッククォート囲み語・`<REDACTED_SECRET_n>` / `<LOCAL_PATH_n>` に該当するトークン位置 $i$ に **`w_i = 3.0`**（それ以外の通常文トークンは `w_i = 1.0`）を付与した重み付き `CE` と重み付き温度付き `KL (T=2.0)` を計算する！
   - さらにセンサー層 `cos(h_S[sens], h_T[18])` に加え、深さ方向に均等配置した **3 中間アンカー層 ＋ 最終 RMSNorm 出力 `h_norm`** のコサイン整合ロス $\mathcal{L}_{\text{hid}}$ を加えた 4 項ロス：
     $$\mathcal{L} = 0.50\,\mathcal{L}_{\text{CE}}^{(w)} + 0.50\,\mathcal{L}_{\text{KL}}^{(w)} + 0.20\,\mathcal{L}_{\text{hid}} + 0.15\,\big(1 - \cos(h_S^{(\ell_{\text{sens}})}, h_T^{(18)})\big)$$
     により、256d `.egm` ソケット・Sidecar LoRA・`shared_embed_2064` が依存する `d_model=2048` 表現座標系と識別子コピー回路を高精度に復元する。
3. **終盤 15% ステップでの INT4 FakeQuant STE（QAT テール仕上げ）**:
   - 全 optimizer steps の後半 15%（低学習率コサイン終盤）において、生徒モデルの各層 Linear 重み（`q/k/v/o_proj`, `gate/up/down_proj`、`embed_tokens` は除外）に対し、外部ライブラリ不要の純粋 PyTorch Straight-Through Estimator（`group_size = 128` 対称 INT4 `[-8, 7]` 量子化・逆量子化、`w_fq = w + (quant_dequant(w) - w).detach()`）を順伝播に適用し、NNCF `INT4_SYM (g=128)` 量子化後のロジット劣化を極小化する。
4. **候補ごとの即時回収 ＆ `finally: colab stop` CU 監査**:
   - Candidate-A → ZIP 回収＆SHA-256 検証（`poc/.cache/stage14c_colab_out/ek_1b_52k_v2_distilled_fp16.zip`）→ Candidate-B → ZIP 回収＆SHA-256 検証（`poc/.cache/stage14c_colab_out/ek_116b_52k_distilled_fp16.zip`）→ `finally:` で `colab stop`・残存セッション `0` 件・消費 CU 監査 JSON（`stage14c_colab_execution_audit.json`）を保存する。

---

## 4. Track 14C-3 実装仕様 —— 汎用 $N$ 層 OpenVINO IR 移植・256 サンプル INT4 校正・INT4 空間 `shared_embed_2064` 融合

`poc/poc_b_socket/slim_core_npu_export.py` を汎用 $N$ 層・任意 FFN 幅（`22L/4608` および `24L/5120`）へクリーンに対応させ、両候補それぞれについて以下を実行してください：

1. **Stateful OpenVINO FP16 IR 移植 ＆ PyTorch 等価性証明**:
   - `ek-1.0b-52k-v2-fp16-ov`（KV sinks `44`）および `ek-1.16b-52k-fp16-ov`（KV sinks `48`）を生成し、CPU で PyTorch FP16 vs OpenVINO FP16 ロジット **`max_abs_diff < 0.005` & `top10_exact_match == True`** をアサートする。
2. **256 サンプル強化版 NNCF Champion INT4 量子化 ＆ FP16 vs INT4 劣化分離計測**:
   - ゼロリーク校正セットを従来の 96 件から **長文マルチチャンク・識別子複写を含む `256` 件** へ拡充し、`NNCF INT4_SYM (group_size=128, ratio=1.0, awq=True, scale_estimation=True)` で `ek-1.0b-52k-v2-int4-awq-ov` と `ek-1.16b-52k-int4-awq-ov` を生成する。
   - あわせて `Arc 140V` GPU（または CPU）上で FP16 IR と INT4 IR の `Canary-12` 短時間比較を取り、「蒸留時点の精度」と「INT4 量子化による差分」を定量分離して記録する。
3. **INT4 特徴量上でのヘッド再フィット ＆ `shared_embed_2064` 単一 `MatMul` 融合**:
   - 各候補の INT4 モデル特徴量上で 6 クラス Triage MLP と生徒センサー層（`student_sensor_layer_idx`）の `4 KiB` 拒否方向センサー $\hat{r}$ を再フィットし、`shared_embed_2064`（終端 `Result <- MatMul`、通常語彙 `0-ULP`）へ融合して以下 2 モデルを完成させる：
     - `poc/.cache/ov_models/ek-1.0b-52k-v2-triage-v2-int4-ov`
     - `poc/.cache/ov_models/ek-1.16b-52k-triage-v2-int4-ov`

---

## 5. Track 14C-4 実装仕様 —— `ek_cli.py serve` 自動 Triage-v2 配線・48 TOPS NPU パレート対決・`:18080` 本番昇格ゲート ＆ 第 23 回帰スイート

1. **本番ゲートウェイの `triage_head_manifest.json` 自動検出・有効化（`poc/ek_cli.py`, `poc/poc_a_router/ek_daemon.py`, `poc/scripts/setup_hermes_dogfood.py`）**:
   - `ek_cli.py serve`（および `--config-file`）に `--use-triage-head {auto,true,false}`（既定 `auto`）を追加する。`auto` の場合、`--ov-model` ディレクトリ直下に `triage_head_manifest.json` が存在すれば **自動的に `DirectHALCoreAdapter(use_triage_head=True)` を有効化** し、`/health` レスポンスにも `"use_triage_head": bool` と `"triage_fusion_mode"` / `"sensor_layer"` を返すようにする（これで `START-ENGRAM-GATEWAY.bat` が設定変更だけで 0-Decode Triage v2 ＋ `4 KiB` ローカル自動迂回で起動する！）。
2. **48 TOPS `Intel(R) AI Boost` NPU 5 モデル対照認定ベンチマーク（`port=0` 独立クリーンプロセス）**:
   - `poc/poc_b_socket/run_stage14c_precision_recovery_and_promotion.py` を実装し、既存の Gen-1（Stock `1.72B`）・Gen-2（Stage-13.5 `1.52B`）・Gen-3a（Stage-14B `1.01B` `0.89 CU`）の実測値と同一条件（Warm 同一セッション比較＋独立クリーン `port=0` デーモン、Stage-8 `.aimod` 75 ファイル SHA-256 不変）で **Gen-3b (`ek-1.0b-52k-v2`)** と **Gen-3c (`ek-1.16b-52k`)** をフル計測する（Working Set / USS / Private RAM、`tok/s`、`decide() ms`、Canary-12、`self_specs` 8 問、Stratified-40、Hybrid Cloud→Local 12 問 E2E）。
3. **定量 `:18080` 本番昇格ゲート ＆ 非破壊プロモーションツール（`poc/scripts/promote_gateway_model.py`）**:
   - **本番昇格必須ゲート（全項目同時達成が条件）**:
     - `Canary-12`: 装着 3 項目完全一致 **`>= 11 / 12 (91.7%)`**、未装着捏造 **`0.0%`**、解除後リーク **`0.0%`**
     - `self_specs`: **`>= 7 / 8 (87.5%)`**（少なくとも Gen-2 `5/8` を明確に上回る `>= 6/8`〜`7/8`、簡体字 **`0.00%`**）※完全昇格基準は `>= 7/8`、準合格比較も正直に併記
     - `Stratified-40`: Axis-1 無知自覚 **`>= 96.0%`**（捏造 `0.0%`）、Axis-2 **`>= 90.0%`**（汚染・旧値・解除リーク `0.0%`）、Axis-3 0-Mod / 10-Mod **`>= 90.0%`**（Strict JSON `100.0%`）、Axis-4 **`>= 90.0%`**（ワイヤ/ディスク PII `0 B / 0 B`）
     - `Hybrid Cloud-vs-Local 12Q E2E`: **`12 / 12 (100.0%)`**（誤拒否 `0`）
     - `48 TOPS NPU 物理`: Working Set **`< 1,800 MB`**、Warm 生成速度 **`>= 35.0 tok/s`**、`decide()` **`< 550 ms`**
   - **自動選定＆安全な `runtime/gateway_config.json` 更新**:
     - Candidate-A (`1.01B`) と Candidate-B (`1.16B`) の双方が全ゲートを通過した場合は、より高速・省メモリな **Candidate-A (`ek-1.0b-52k-v2-triage-v2-int4-ov`)** を Champion に選定する。片方が全ゲートを通過した場合は通過モデルを選定する。（万一どちらも一部ゲート未達の場合は偽装せず正直に `HOLD` とし、現行 Stock `152K` より全軸上位互換である Gen-2 `qwen3-1.7b-52k-triage-v2-int4-ov` または最良候補への切替判断材料を明記する）。
     - `promote_gateway_model.py` は `runtime/gateway_config.json` を `runtime/gateway_config.pre_stage14c.bak.json` に自動バックアップした上で更新（`--rollback` で 1 秒復元可能）し、**稼働中の `:18080` ソケットが存在する場合はプロセスを決して強制終了せず**、別エフェメラルポート（`port=0`）で更新後 `gateway_config.json` の `/health`（`use_triage_head == true`）と 1 問疎通スモークだけを検証する。
4. **CI 第 23 回帰スイート（`run_stage14c_precision_recovery_and_promotion.py --self-check`, 5 checks, `< 15 秒`）**:
   1. `poc/ek_core/` `0-byte diff` ＆ `.egm` ABI v0.1 不変確認。
   2. Copy-Anchor トークン重み付け（識別子・数値・`<REDACTED_SECRET_0>` が正確に `w = 3.0`、通常平文が `w = 1.0` になること）＆ 純粋 PyTorch INT4 FakeQuant STE の勾配導通単体テスト。
   3. Length-Bucketed Sampler の全サンプル網羅性（重複 `0`・欠落 `0`）＆ システムプロンプト除外付きゼロリーク検査単体テスト。
   4. 汎用 $N$ 層（例：`6L -> 5L`, `FFN 128 -> 96`）Stateful OpenVINO IR 移植 ＋ `triage_head_manifest.json` による `ek_cli.py` / デーモン `use_triage_head="auto"` 自動有効化テスト。
   5. `promote_gateway_model.py` の一時ディレクトリ上でのゲート判定・バックアップ生成・`--rollback` 完全復元・PII マスク単体テスト。
   - 既存 22 スイート（101 checks）＋ 本スイート（5 checks）＝ **全 23 スイート（計 106 checks）すべて終了コード `0` で ALL PASS** を確認すること。

---

## 6. 完了条件と成果物

1. **コード成果物**:
   - `poc/poc_b_socket/slim_core_surgery.py`（Copy-Sensitivity 層・FFN 評価 ＆ 2 候補パレートプラン対応）
   - `poc/scripts/stage14_generate_b70_teacher_data.py`（`2048` 長文・兄弟シンボル攪乱 12,000 問ゼロリークバンドル対応）
   - `poc/scripts/run_colab_stage14_auto.py`（Length-Bucketed `2048` + Copy-Anchor `3.0×` 4 項蒸留 + 終盤 INT4 FakeQuant STE + 2 候補連続実行＆個別即時退避 + `finally: colab stop`）
   - `poc/poc_b_socket/slim_core_npu_export.py`（任意層数 `22L`/`24L` 移植 + 256 サンプル NNCF 校正 + FP16/INT4 比較）
   - `poc/ek_cli.py` / `poc/poc_a_router/ek_daemon.py` / `poc/scripts/setup_hermes_dogfood.py`（`use_triage_head="auto"` 自動検出）
   - `poc/scripts/promote_gateway_model.py` ＆ `poc/poc_b_socket/run_stage14c_precision_recovery_and_promotion.py`
2. **実機監査レポート**:
   - `05_poc_and_eval/results/STAGE14C_PRECISION_RECOVERY_AND_PROMOTION_AUDIT.md`（Copy-Sensitivity 層解析、Colab 実行＆消費 CU・残存セッション `0` 証明、FP16 vs INT4 精度分離、48 TOPS NPU 全 5 モデル対照表、`:18080` 本番昇格判定とロールバック手順を明記）
3. 全 23 スイート（106 checks）PASS と Colab セッション残存 `0` 件を確認した上で停止してください（`git commit` は監査後に行うため未コミットのままで OK です）。
