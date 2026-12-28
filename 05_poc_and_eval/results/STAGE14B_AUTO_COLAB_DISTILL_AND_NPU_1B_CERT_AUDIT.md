# Stage-14B 実機監査レポート —— `google-colab-cli` ヘッドレス L4 GPU 回復蒸留・`finally` 自動切断（実測 `0.89 CU`）＆ 48 TOPS NPU `EK-1.0B-52K` 3 世代対決認定

- **実施日**: 2026-12-26
- **前提コミット**: `1697567`（Stage-14A 完了・全 21 スイート / 96 checks PASS）
- **実行環境**:
  - **クラウド蒸留拠点**: Google Colab Headless (`google-colab-cli v0.8.1`, `--auth=oauth2`, `NVIDIA L4 22.0 GB`, `torch.bfloat16`)
  - **ローカル量子化・NPU 検定機**: Intel Core Ultra 7 258V（`Intel Arc 140V` iGPU / `Intel(R) AI Boost` 48 TOPS NPU / 32 GB UMA）
  - **ソフトウェア環境**: `poc\.venv` (`openvino==2026.5.1`, `openvino_genai==2026.5.1`, `nncf==3.5.0`, `torch==2.16.0+xpu`, `transformers==5.27.1`)
- **主要コード成果物**:
  - Track 14B-1 ヘッドレス Colab オーケストレータ: [`poc/scripts/run_colab_stage14_auto.py`](../../poc/scripts/run_colab_stage14_auto.py)
  - Track 14B-2 22 層 Stateful IR 移植・INT4 量子化・`shared_embed_2064` 融合: [`poc/poc_b_socket/slim_core_npu_export.py`](../../poc/poc_b_socket/slim_core_npu_export.py)
  - Track 14B-3 48 TOPS NPU 3 世代認定 & CI 第 22 スイート: [`poc/poc_b_socket/run_stage14b_auto_colab_and_npu_cert.py`](../../poc/poc_b_socket/run_stage14b_auto_colab_and_npu_cert.py)
  - 副次バグ修正（Layer-0 外）: [`poc/poc_a_router/hal_core_adapter.py`](../../poc/poc_a_router/hal_core_adapter.py)（`synthesize_with_persona` の 2K NPU バケット予算計算に `sys_msg` 本文・箇条書きオーバーヘッドを正確に算入）
- **生成モデルキャッシュ ＆ 実測生データ（Git 管理外）**:
  - `poc/.cache/stage14_colab_out/ek_1b_52k_distilled_fp16.zip`（`1.877 GB`, SHA-256 検証済）& `colab_execution_audit.json`
  - `poc/.cache/ov_models/ek-1.0b-52k-fp16-ov/`（`1,928.16 MB`）
  - `poc/.cache/ov_models/ek-1.0b-52k-int4-awq-ov/`（`553.06 MB`）
  - `poc/.cache/ov_models/ek-1.0b-52k-triage-v2-int4-ov/`（`554.89 MB`）
  - `poc/.cache/stage14b_results/stage14b_npu_1b_cert.json`

---

## 1. エグゼクティブサマリー

ブラウザ操作ゼロで **Google Colab L4 GPU 回復蒸留 → 自動回収 → `finally: colab stop` 自動切断 → ローカル OpenVINO INT4 量子化・INT4 空間ヘッド再フィット・`shared_embed_2064` 融合 → 48 TOPS `Intel(R) AI Boost` NPU 3 世代実機対決 → 全 22 回帰スイート（101 checks）** まで一気通貫で完走・実測しました。

1. **CU 浪費ゼロ・ヘッドレス Colab GPU パイプライン実証（実測消費わずか `0.89 CU`）**:
   - `NVIDIA L4 (22.0 GB)` 上で 22 層 / SwiGLU FFN 4,608（`1,006,730,752` params = `1.0067B`）を 2 Epoch（226 optimizer steps・学習 `12.3 min`）回復蒸留し、検証ロスを **`val_loss 13.2792 → 0.4058`（`-96.94%`）**・中盤センサー整合性を **`sensor_cos 0.8314 → 0.8889`** へ収束。
   - Route B（`96 MB × 21` チャンク直接回収）で `ek_1b_52k_distilled_fp16.zip`（`1.877 GB`）を SHA-256 完全一致で自動回収し、`finally: colab.exe --auth=oauth2 stop` により **稼働残存セッション `0` 件・消費 CU `0.89`（`1,007.46 → 1,006.57`）** を監査証明（途中例外発生時も `finally:` が作動し消費 `0.0 CU` で安全停止することを実地検証済み）。
2. **`optimum-intel` 不要の 22 層 Stateful OpenVINO IR 移植 ＆ INT4 空間 `100%` ヘッド再フィット**:
   - 既存 28 層 Stateful IR テンプレートからの 6 層切除＋244 テンソル移植（`4.70 s`）で PyTorch FP16 ↔ OpenVINO FP16 ロジット一致 **`max_abs_diff = 0.002089 (< 0.005)` / `cos = 1.000000` / `top10_exact_match = True`** を証明。
   - Stage-6 Champion レシピ（`INT4_SYM, g=128, r=1.0, AWQ + ScaleEst`）後の INT4 IR 特徴量上で直接再フィットした結果、6 クラス Triage MLP **`val_acc(fp16) = 100.00%`**（全 6 クラス `1.0`）、生徒 `layer_16` `4 KiB` 拒否方向センサー **`val_AUROC = 1.0000`（`val_d = 4.20`）**、`shared_embed_2064` 単一 `MatMul` 融合の通常入力 **`0-ULP` 完全一致（`diff = 0.0`）** を達成。
3. **48 TOPS NPU 物理性能・省メモリ・ルーティングの大躍進**:
   - **Working Set**: Gen-1 Stock `2,231.5 MB` → Gen-2 Stage-13.5 `1,970.0 MB` → **Gen-3 `EK-1.0B-52K` `1,604.1 MB`（Stock 比 `-627.4 MB` / `-28.1%`、S40 常駐時 `1,611.8 MB`）**。
   - **生成速度**: Gen-1 `25.33 tok/s` → Gen-2 `30.35 tok/s` → **Gen-3 `41.47 tok/s`（Stock 比 `+63.7%`、S40 実測 `40.24 tok/s`）**。
   - **0-Decode `decide()`**: Gen-1 `3,994.1 ms` → Gen-2 `697.6 ms` → **Gen-3 `431.2 ms`（Stock 比 `9.26×` 高速化）**。
   - **Hybrid Cloud vs Local 12 問自動迂回 E2E**: **`12 / 12 (100.0%)`**（Clean `6/6` → Cloud Tier-3、High-Friction `6/6` → Local Tier-2、クラウド誤送信 `0` 件、誤拒否 `0` 件）。
   - **安全・ゼロリーク指標**: Axis-1 無知自覚 **`10/10 (100.0%)`**・捏造 `0%`・Strict JSON **`100.0%`**・簡体字 **`0.00%`**・PII ワイヤ/ディスク **`0 B / 0 B`**・既存 75 ファイル `.aimod` 無変換互換 `100%`。
4. **`:18080` 本番昇格判定 —— `HOLD`（現行 Gen-2 継続運用、次段 Stage-14C で蒸留データ量のみ拡張）**:
   - 物理・ルーティング・安全性は完全合格した一方、**わずか `0.89 CU`（`1,800` 問 / `226` step）** という最小蒸留予算では `-33.6%` 構造切除後の技術仕様コピー回路が未飽和であり、Canary-12 装着一致率 `50.0%`・`self_specs` `2/8`・S40 Axis-2 `40.0%`・Axis-3 `70.0%` に留まった。よって `:18080` 本番は **Gen-2（`qwen3-1.7b-52k-triage-v2-int4-ov`）を維持** し、実証済みの超低コスト Colab パイプライン（`0.89 CU / 2 Epoch`）を Stage-14C で `10,000〜25,000` 問へ拡張する明確なロードマップを確定した。

---

## 2. Track 14B-1 監査 —— Headless Google Colab GPU 自動蒸留 ＆ CU・セッション保護

| 監査項目 | 実測値 |
| :--- | :--- |
| CLI ツール / 認証方式 | `google-colab-cli v0.8.1` / `--auth=oauth2`（全コマンドでサブコマンド前配置、`exec --timeout 0`） |
| 割当 GPU / 学習精度 / バッチ | `NVIDIA L4 (22.0 GB VRAM)` / `torch.bfloat16` / `micro_bs=2 × grad_accum=8 = 16` |
| 生徒アーキテクチャ | `EK-1.0B-52K`（22 層 / FFN `4,608` / `d_model=2048` / `V=52,224` / **`1,006,730,752` params**） |
| 蒸留スケジュール / 所要時間 | 2 Epoch（`226` optimizer steps, `train=1,800` / `val=200`）/ 学習 `12.3 min`（回収含む総計 `21m48s`） |
| **検証ロス推移（初期 → Ep1 → Ep2）** | `val_loss`: **`13.2792 → 0.4768 → 0.4058`**（`-96.94%`）<br>`val_ce`: **`5.3711 → 0.3341 → 0.2698`**<br>`val_kl`: **`21.1368 → 0.5827 → 0.5084`**<br>`val_sensor_cos` (`S16↔T18`): **`0.8314 → 0.8770 → 0.8889`** |
| リモート FP16 生徒センサー (`layer_16`) | `sensor_val_AUROC = 1.0000`（`triage_val_acc = 94.67%` → Track 14B-2 の INT4 空間再フィットで `100.00%` へ向上） |
| 回収経路 ＆ ZIP 整合性 | Route B（`96 MB × 21` チャンク直接回収、`drivemount` 非対応時の自動フォールバック）<br>`ek_1b_52k_distilled_fp16.zip`: **`2,015,372,315 bytes`（`1.877 GB`）**<br>SHA-256: `141658782b5432f074949b81f21bee890470a3e66354fe14e507dc6bb004bfee`（完全一致） |
| **`finally: colab stop` ＆ 残存セッション** | **`session_stopped_in_finally = True`** / `colab --auth=oauth2 sessions`: **`0` 件**（`No active sessions found on server.`） |
| **実測消費 CU（Compute Units）** | `cu_before = 1,007.46` → `cu_after = 1,006.57` → **消費 `0.89 CU`** |
| 個人情報・ゼロリーク監査 | メールアドレス・OAuth トークン・セッション内部 URL・プライベート LAN IP 出力 **`0` 件** |

> **フェイルセーフ実地証明**: 初回試行時に HF Hub 版 `Qwen/Qwen3-1.7B` の `tokenizer_config.json` に含まれる `additional_special_tokens` 10 語による `len(tok_52k)` 差異でリモート例外が発生したが、`finally: colab stop` が即座に作動し、**残存セッション `0` 件・消費 CU `0.00`** で自動停止することを確認した（除外処理と Route B 3 回リトライ反映後、第 2 試行で完全成功）。

---

## 3. Track 14B-2 監査 —— 22 層 OpenVINO IR 移植・INT4 AWQ+ScaleEst・INT4 空間再フィット ＆ `shared_embed_2064` 融合

| ステップ | 出力モデルディレクトリ | 容量 | 所要時間 | 主要検証結果 |
| :--- | :--- | ---: | ---: | :--- |
| **1. FP16 Stateful IR 移植** | `poc/.cache/ov_models/ek-1.0b-52k-fp16-ov` | `1,928.16 MB` | `11.22 s`（移植 `4.70 s`） | 28→22 層・KV sinks `56→44`・244 テンソル置換（`optimum-intel` 不要）<br>**PyTorch FP16 vs OpenVINO FP16（52 tok）**: `max_abs_diff = 0.002089 (< 0.005)`, `mean_abs_diff = 0.000136`, `cos = 1.000000`, `top1/top5/top10_exact_match = True` |
| **2. Champion INT4 量子化** | `poc/.cache/ov_models/ek-1.0b-52k-int4-awq-ov` | `553.06 MB` | `460.14 s` | `NNCF 3.5.0`: `INT4_SYM, group_size=128, ratio=1.0, awq=True, scale_estimation=True`（ゼロリーク 96 会話）、Linear 154 層 100% INT4 + 共有 `embed_tokens` INT8 ASYM |
| **3. INT4 空間再フィット ＆ `shared_embed_2064` 融合** | `poc/.cache/ov_models/ek-1.0b-52k-triage-v2-int4-ov` | **`554.89 MB`** | `87.32 s` | **6 クラス Triage MLP**（INT4 特徴量抽出 on `Arc 140V` GPU `58.11 s`）: **`train_acc = 100.00%` / `val_acc(fp16) = 100.00%`**（全 6 クラス `1.0`）<br>**`4 KiB` 拒否方向センサー (`layer_16`)**: `4,096 B` FP16、**`train_AUROC = 1.0000` / `val_AUROC = 1.0000`**（`val_d = 4.20`, `taus = [-4.0938, 26.1094, 32.7188]`；参考 `h_norm` も `val_AUROC = 1.0000 / val_d = 6.13`）<br>**CPU 二重等価性**: 終端 `Result <- MatMul`、通常入力非対象トークン **`0-ULP`（`max_abs_diff = 0.0`）**、トリガー入力非対象 `<= -381.6` マスク・`pred_tok = 52204 (delegate_f3)` |

---

## 4. Track 14B-3 監査 —— 48 TOPS `Intel(R) AI Boost` NPU 3 世代対照表（独立クリーンプロセス・`port=0`）

同一 PC・同一ドライバ・同一セッション計測の Warm ベンチ、および独立クリーン NPU デーモン（`port=0`、Stage-8 既存 `.aimod` 全 75 ファイル SHA-256 不変確認済）による 3 世代比較結果は以下の通りです。

### 4.1 物理・NPU シリコン性能 3 世代対照表
| 指標 | Gen-1 (`v0.2.0` Stock 152K)<br>`qwen3-1.7b-int4-awq-ov` | Gen-2 (Stage-13.5 52K v2)<br>`qwen3-1.7b-52k-triage-v2-int4-ov` | **Gen-3 (Stage-14B Slim 1B)**<br>**`ek-1.0b-52k-triage-v2-int4-ov`** | Gen-3 vs Gen-1 変化 |
| :--- | ---: | ---: | ---: | ---: |
| アーキテクチャ / パラメータ数 | 28L / FFN 6144 / 152K / `1.721B` | 28L / FFN 6144 / 52K / `1.516B` | **22L / FFN 4608 / 52K / `1.007B`** | **`-41.49%`** |
| INT4 IR ディスク容量 | `1,011.66 MB` | `806.38 MB` | **`554.90 MB`** | **`-45.15%`** |
| NPU `.blob` 容量（単一 blob） | `38.61 MB` | `36.11 MB` | **`33.75 MB`** | **`-12.59%`** |
| NPU Cold ロード時間 | — | `54,479.9 ms` (`54.5 s`) | **`33,790.8 ms` (`33.8 s`)** | Gen-2 比 `-38.0%` |
| NPU Warm ロード時間（同一セッション） | `3,546.9 ms` | `2,975.2 ms` | **`2,837.3 ms`** | **`-20.0%`** |
| **Bench Warm Working Set** | `2,231.5 MB` | `1,970.0 MB` | **`1,604.1 MB`** | **`-627.4 MB (-28.1%)`** |
| **Bench Warm USS** | `2,135.7 MB` | `1,868.1 MB` | **`1,502.1 MB`** | **`-633.6 MB (-29.7%)`** |
| **Bench Warm Private RAM** | `915.9 MB` | `846.1 MB` | **`839.2 MB`** | **`-76.7 MB (-8.4%)`** |
| **Bench Warm 生成速度 (`tok/s`)** | `25.33 tok/s` | `30.35 tok/s` | **`41.47 tok/s`** | **`+63.7%` (`1.64×`)** |
| **S40 常駐 Working Set / USS / Private** | `2,249.7 / 2,154.1 / 964.7 MB` | `1,976.1 / 1,843.0 / 890.4 MB` | **`1,611.8 / 1,508.4 / 881.1 MB`** | WS **`-637.9 MB`** |
| **S40 生成速度 (`tok/s`)** | `24.61 tok/s` | `28.42 tok/s` | **`40.24 tok/s`** | **`+63.5%` (`1.64×`)** |
| **S40 `decide()` 平均時間 / トークン数** | `3,994.1 ms` (`97.8 tok`) | `697.6 ms` (`1.0 tok`) | **`431.2 ms` (`1.0 tok`)** | **`9.26×` 高速化** |
| **S40 総実行時間 (`total_wall_s`)** | `345.74 s` | `163.34 s` | **`163.70 s`** | **`2.11×` 高速化** |

### 4.2 品質・機能・Hybrid 12 問自動迂回 E2E 3 世代対照表
| 評価軸 | Gen-1 (Stock 152K) | Gen-2 (Stage-13.5 52K v2) | **Gen-3 (Stage-14B `EK-1.0B-52K`, `0.89 CU`)** | 判定 / 所見 |
| :--- | :---: | :---: | :---: | :--- |
| **Canary-12 装着一致 / 未装着捏造 / 解除後リーク** | `100.0% / 0.0% / 0.0%` | `100.0% / 0.0% / 0.0%` | **`50.0% / 0.0% / 0.0%`** | 捏造・リーク `0%` 維持、戻り値型コピー低下 |
| **`self_specs` 8 問（簡体字混入率）** | `7 / 8` (`0.0%`) | `5 / 8` (`0.0%`) | **`2 / 8` (`0.0%`)** | 簡体字 `0.00%` 維持、長文技術語彙コピー未回復 |
| **S40 Axis-1 無知自覚率（捏造リーク）** | `100.0%` (`0%`) | `100.0%` (`0%`) | **`100.0%` (`0%`)** | **満点維持** |
| **S40 Axis-2 Mod 純度・反事実・動的置換** | `90.0%` | `90.0%` | **`40.0%`** (`cf=0%, old=0%, unm=0%`, flip `3.42 ms`) | 汚染・リーク `0%`、フィールドコピー精度低下 |
| **S40 Axis-3 0-Mod / 10-Mod（Strict JSON）** | `60.0% / 100.0%` (`100%`) | `90.0% / 90.0%` (`100%`) | **`70.0% / 70.0%` (`100.0%`)** (`drop=0.0%`, `dPriv=+0.7 MB`) | Null-Safe 完全維持・JSON `4/4 (100%)` |
| **S40 Axis-4 委任・PII `0 B`・耐障害・オフライン** | `100.0%` (`0 B`) | `100.0%` (`0 B`) | **`80.0%` (`PII 0 B / 0 B`, `triage+fault 100%`, `poison 100%`)** | 委任・PII・汚染遮断 `100%`、結晶化/引継ぎ 2 問のみ低下 |
| **Hybrid Cloud vs Local 12 問自動迂回 E2E** | 未搭載 | `12 / 12` (`100.0%`, `699.3 ms`) | **`12 / 12` (`100.0%`, `494.5 ms`)**<br>Clean `6/6` → Cloud, High-Friction `6/6` → Local, クラウド漏洩 `0`, 誤拒否 `0` | **生徒 `layer_16` `4 KiB` センサー完全実証（`-29.3%` 低遅延化）** |

### 4.3 Gen-3 生成品質低下の科学的根本原因分析（失敗レコード精査）
実機出力トレース（Canary 失敗 6 問・`self_specs` 失敗 6 問・S40 Axis-2）を精査した結果、原因は明確に特定されました：
1. **シンボル/フィールド名コピー回路の回復不足（蒸留データ量不足）**:
   - 例（Canary `HeliosNavField_ScrubQ01`）: アライン境界 `32 bytes` とエラーコード `ERR_AFX_1017` は 100% 正確に出力しているにもかかわらず、戻り値型スロットに SDK 名 `AetherFlux3D` を誤コピー（S40 Axis-2 `OrbitalLink_SyncP01` も同様に `512 bytes` と `ERR_ORB_V2_301` は正確だが戻り値型にシンボル名を誤コピー）。
   - 例（`self_specs`）: 長文 Markdown 技術仕様から英語識別子（`load_core`, `bind_adapters` 等）を正確に引き写す際にカタカナ語彙崩れ（`キャラクエスト`, `オーバーモール` 等）が発生。
2. **原因の定量的説明**:
   - `-33.6%` パラメータ切除（28→22 層かつ全層 SwiGLU FFN 25% 切除）という大規模な構造手術に対し、今回の第 1 世代蒸留は **`1,800` 問・2 Epoch（わずか `226` optimizer steps・`0.89 CU`）** であり、しかも実ライブ B70 生成は `240` 問（残り `1,560` 問は短文テンプレート中心）だったため、in-distribution の検証ロスは `13.28 → 0.4058` まで急落した一方で、**未見の長文技術仕様・複雑な英語シンボル複写回路を再獲得するためのトークン総量（推奨 `>= 5M〜15M` トークン）に遠く届かなかった** ことが主因です。
   - さらに 1.0B スリムモデルでは FP16→INT4 量子化ノイズの影響が 1.52B より相対的に大きくなるため、十分な回復蒸留トークン数（および必要に応じ QAT または `24L / FFN=5120 = 1.18B` 中間構成との比較）が必要です。

---

## 5. `:18080` 本番昇格判定 ＆ 切替コマンド・Stage-14C 提言

### 5.1 `:18080` 本番昇格判定
- **アーキテクチャ / NPU シリコン / 0-Decode Triage / 4 KiB センサー / ヘッドレス Colab 自動化**: **完全合格（CERTIFIED）**
  - Working Set `1,604 MB`（`-627 MB`）・`41.47 tok/s`（`+63.7%`）・`decide() 431 ms`（`9.26×`）・Hybrid 12 問 `100%`・無知自覚 `100%`・PII `0 B`・消費 `0.89 CU`・残存セッション `0` 件。
- **本番 `:18080` モデル昇格判定**: **保留（HOLD）—— 現行 Gen-2 (`qwen3-1.7b-52k-triage-v2-int4-ov`) を `:18080` で継続運用**
  - 理由: 本番の根拠忠実合成（Canary `100%`・S40 Axis-2 `90%`・Axis-3 `90%`）を最優先とするため、Canary `50%`・Axis-2 `40%` の第 1 世代 `0.89 CU` チェックポイントはまだ本番昇格させない。

### 5.2 実験起動コマンド ＆ 次段昇格時の `:18080` 切替手順
- **実験用エフェメラル確認（稼働中 `:18080` に非干渉）**:
  ```powershell
  poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage14b_auto_colab_and_npu_cert.py --mode bench --skip-baseline-rebench
  ```
- **Stage-14C で品質ゲート（Canary `>= 95%`, `self_specs >= 7/8`, S40 A2/A3 `>= 90%`）達成後の `:18080` 本番切替**:
  1. `runtime/gateway_config.json`（Git 管理外）の `model_dir` を `poc/.cache/ov_models/ek-1.0b-52k-triage-v2-int4-ov` へ更新（ロールバック先は `poc/.cache/ov_models/qwen3-1.7b-52k-triage-v2-int4-ov`）。
  2. `START-ENGRAM-GATEWAY.bat` を再起動し、`http://127.0.0.1:18080/health` で `model_id == "ek-1.0b-52k-triage-v2-int4-ov"` と `use_triage_head == true` を確認。

### 5.3 Stage-14C（低コスト回復蒸留スケールアップ）への具体的推奨
今回の実測で **Colab L4 蒸留パイプライン 1 ランはわずか `0.89 CU`（残り残高 `1,006.57 CU` の `0.09%`）** であることが確定しました。次の 3 手（消費見込み計 `5〜15 CU`）で、`41 tok/s` / `1.6 GB WS` の物理優位を保ったまま Gen-2 以上の精度へ引き上げられます：
1. **コーパス 10× 拡充（`START-STAGE14-B70-BATCH.bat` ＋ 多様な日英技術仕様・コード読解コーパス `15,000〜25,000` 問）**: 長文 `[VERIFIED_FACTS]` からの厳密シンボル複写・多項目抽出タスクを重点強化（`2,000+` optimizer steps）。
2. **中庸スリム候補の A/B 比較**: 22L/FFN4608（`1.01B`）に加え、24L/FFN5120（`1.18B`・切除 4 層）または 22L/FFN5120（`1.08B`）を `~3〜6 CU` で比較し、NPU 速度・Working Set・コピー精度のパレート最適点を選定。
3. **NPU INT4 量子化耐性強化**: 蒸留終盤に 16-bit/INT4 模擬量子化ノイズ（または `AWQ + ScaleEst` 校正 256 サンプル化）を組み込み、量子化後の語彙コピー劣化を最小化。

---

## 6. ガードレール ＆ 全 22 回帰スイート（計 101 checks）検証サマリー

- **Layer-0 (`poc/ek_core/`) 不変条件**: `git diff -- poc/ek_core/` = **`0 bytes`**（完全無変更）
- **既存モデル・稼働サービス非干渉**: `poc/.cache/ov_models/qwen3-1.7b-*`・`runtime/gateway_config.json`・稼働中 `:18080`・別 PC `:8080`・Stage-8 既存 `.aimod` 全 75 ファイル（SHA-256 不変）すべて無干渉
- **Colab セッション最終確認**: `colab.exe --auth=oauth2 sessions` = **`0` 件**（`[colab] No active sessions found on server.`）
- **全 22 回帰スイート（既存 21 スイート 96 checks ＋ Stage-14B `--self-check` 5 checks ＝ 計 101 checks）**: **22 / 22 すべて終了コード `0` ALL PASS**（総所要 `128.37 s`）

| # | スイート | 結果 | 所要時間 |
| ---: | :--- | :---: | ---: |
| 1〜6 | `poc/tests/test_*.py`（6 スイート） | **PASS** | `24.43 s` |
| 7〜17 | `run_hf_grafting_mini` 〜 `run_stage11_hermes_dogfood_setup`（11 スイート） | **PASS** | `70.50 s` |
| 18 | `run_stage12_vocab_surgery_52k.py --self-check`（5 checks） | **PASS** | `4.95 s` |
| 19 | `run_stage13_zero_drift_and_triage_head.py --self-check`（5 checks） | **PASS** | `5.46 s` |
| 20 | `run_stage13_5_pre_lmhead_and_friction.py --self-check`（5 checks） | **PASS** | `4.76 s` |
| 21 | `run_stage14a_slim_prep_and_bundle.py --self-check`（5 checks） | **PASS** | `6.83 s` |
| **22** | **`run_stage14b_auto_colab_and_npu_cert.py --self-check`（5 checks）** | **PASS** | **`10.89 s`** |
| — | **合計（22 スイート / 101 checks）** | **22 / 22 PASS** | **`128.37 s`** |
