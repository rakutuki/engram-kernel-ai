# Stage-14D 実機監査レポート —— Hybrid Fast-Lane Orchestration（Colab ゼロポップアップ × Desktop `Arc Pro B70` 32GB GDDR6 高速オフロード）による `EK-1.16B-52K-v2` 蒸留・FP16 vs INT4 劣化分離計測・48 TOPS NPU 5 世代認定 ＆ `:18080` 2 段階安全昇格

- **実施日**: 2026-12-26〜2026-12-27
- **前提コミット**: `54910ce`（Stage-14C 完了・Stage-14D プロンプト追加・全 23 スイート / 106 checks PASS）
- **実行環境**:
  - **ローカル解析・量子化・NPU 検定機（Main PC）**: Intel Core Ultra 7 258V（`Intel Arc 140V` 16 GB iGPU / `Intel(R) AI Boost` 48 TOPS NPU / 32 GB UMA）
  - **高速オフロード蒸留 ＆ ライブ教師増補拠点（Desktop PC）**: `Intel(R) Arc(TM) Pro B70 Graphics`（`31.16 GB` GDDR6 / 隔離 `.venv_xpu` 上の `torch==2.16.0+xpu`, `transformers==5.27.1` / 推論サーバー `:8080` `architec-ud-iq4-xs`）
  - **クラウド蒸留プローブ拠点**: Google Colab Headless (`google-colab-cli`, `--auth=oauth2`, `BROWSER=none`, `COLAB_CLI_ASSIGN_RETRIES=0`, `drivemount` 完全排除)
  - **Main PC ソフトウェア環境**: `poc\.venv` (`openvino==2026.5.1`, `openvino_genai==2026.5.1`, `nncf==3.5.0`, `torch==2.16.0+xpu`, `transformers==5.27.1`, 追加パッケージ `0` 件)
- **主要コード成果物（未コミット・監査待ち）**:
  - Track 14D-1 脱テンプレート `6,400` 問ゼロリーク教師データ・`general_reasoning_and_handoff_replay` / `PASSTHROUGH_ARTIFACT`・品質フィルタ: [`poc/scripts/stage14_generate_b70_teacher_data.py`](../../poc/scripts/stage14_generate_b70_teacher_data.py)
  - Track 14D-2 Hybrid Fast-Lane オーケストレーター（Phase A 短時間 Colab プローブ ∥ Desktop B70 事前準備 → Phase B B70 32GB 最適化 XPU 蒸留 → Phase C 開始 90 分限定 `A100/H100` 奪取レース → `finally:` `colab stop` ＆ Desktop `:8080` デタッチ復旧）: [`poc/scripts/run_colab_stage14_auto.py`](../../poc/scripts/run_colab_stage14_auto.py), [`poc/scripts/b70_xpu_offload.py`](../../poc/scripts/b70_xpu_offload.py)
  - Track 14D-3 `EK-1.16B-52K-v2` 24 層 OpenVINO IR 移植・256 サンプル INT4 AWQ・GPU 上 FP16 vs INT4 `Canary-12` ＆ `self_specs-8` 分離計測・INT4 空間 `shared_embed_2064` 融合: [`poc/poc_b_socket/slim_core_npu_export.py`](../../poc/poc_b_socket/slim_core_npu_export.py)
  - Track 14D-4 2 段階安全 `:18080` 昇格ゲート・バックアップ／1 秒ロールバックツール ＆ 5 世代認定・第 24 回帰スイート: [`poc/scripts/promote_gateway_model.py`](../../poc/scripts/promote_gateway_model.py), [`poc/poc_b_socket/run_stage14d_kl_anchor_116b_and_promotion.py`](../../poc/poc_b_socket/run_stage14d_kl_anchor_116b_and_promotion.py)
- **生成バンドル・蒸留成果物・実機設定・監査ログ（Git 管理外）**:
  - `poc/.cache/stage14d_colab_bundle/stage14d_colab_bundle.zip`（`2.304 MB`, SHA-256 `99aa85987edb49753f9ddc00be84db889d14616c40323e0c7a75479812510c25`）
  - `poc/.cache/stage14d_colab_out/ek_116b_52k_v2_distilled_fp16.zip`（`2.17 GB`, SHA-256 `0a2437ecc2aebf7afffa09b374bc00511e944db599b9b8a83cbbb9d5a8994e78`）
  - `poc/.cache/stage14d_colab_out/distill_report_ek116b_v2.json` / `stage14d_colab_execution_audit.json`
  - `poc/.cache/ov_models/ek-1.16b-52k-v2-{fp16,int4-awq,triage-v2-int4}-ov/`
  - `poc/.cache/stage14d_results/stage14d_npu_5gen_cert.json`
  - `runtime/gateway_config.json`（検証済み Gen-2 Triage-v2 安全維持）＆ `runtime/gateway_config.pre_stage14d.bak.json`

---

## 1. エグゼクティブサマリー

Stage-14D の全 4 トラック（Track 14D-1〜14D-4）を **Hybrid Fast-Lane Orchestration** により完全無人でエンドツーエンド完走し、**Layer-0 (`poc/ek_core/`) 0-byte diff・Main PC `poc\.venv` 追加パッケージ `0` 件・ブラウザポップアップ `0` 回・Colab 消費 `0.00 CU` / 残存セッション `0` 件・Desktop `:8080` (`START-HERE59.bat`) デタッチ復旧 `HTTP 200 OK` (`{"loaded": true, "status": "ok"}`)・プライベート IP / OS ユーザー名露出 `0` 件・全 24 回帰スイート（計 111 checks）ALL PASS** を達成しました。

1. **Track 14D-2 完遂 —— Desktop `Intel Arc Pro B70` (31.16 GB GDDR6) により全 720 ステップを `29.11 分` で爆速完走（`Arc 140V` 比 `~45×` 高速化）**:
   - 旧 `Arc 140V` iGPU ローカル実行（`~1.8 min/step`, 完走見込み `~24h`）を安全停止・永久リタイア（`allow_local_140v_fallback=False` 既定化）し、Phase A（Colab `A100/H100/G4/L4` 2 回プローブ ∥ Desktop B70 隔離 `.venv_xpu` 自動構築＋`3.78 GB` `Qwen3-1.7B` LAN 転送 `100.9 s`）を経て Phase B へ即移行。
   - B70 32 GB 最適化（`micro_bs=4 × accum=4 = 16`, `grad_ckpt=False`, 長さ連動ダイナミックサブスライス, `val_bs=8`, `refresh_bs=32`＋ディスクキャッシュ `refreshed_corpus_cache.json`, 内側 `empty_cache()` 完全削除）により、**OOM フォールバック `0` 回・`2.43 s/step`（学習本体 `32.08 分` / リモート総計 `38.13 分`）** で完走。Step 30 時点で `eta=51.64m <= 60m` に到達したため、Phase C の Colab 奪取ポーリングも自動停止（**消費 `0.00 CU`**）。
   - **蒸留品質 ＆ 0-ULP 不変証明**: `embed_tokens`（`106,954,752` params）は **`embed_tokens_max_abs_drift = 0.0`（完全 0-ULP 不変）** を証明。Post-QAT FP 検証は **`val_loss: 1.7237 → 0.2533`**、`val_kl: 1.6879 → 0.1668`、**`val_sensor_cos: 0.8697 → 0.9277`**、FP16 参照 `Triage MLP Val Acc = 96.0%` / `Sensor AUROC = 1.0000` に到達。
2. **Track 14D-3 の決定的科学的発見 —— FP16 蒸留は `Canary 12/12 (100%)`・`self_specs 6/8 (75%)` で完全成功、ボトルネックは `INT4_SYM (g=128)` 量子化崩壊と分離実証**:
   - 24 層 OpenVINO FP16 IR 移植は PyTorch vs OpenVINO 整合 PASS（`max_abs_diff=0.002327`, `cos=1.0`, `top10_match=True`）。
   - 256 サンプル（`max_len=1024`）NNCF `INT4_SYM (g=128) + AWQ + ScaleEst` 量子化（`2,676.05 s`, ディスク `630.62 MB`）後、`Arc 140V` GPU 上で実施した **FP16 vs INT4 分離計測** で以下の一次データを得た：
     - **`Canary-12`**: **FP16 = `12/12 (100.0%)`** → INT4 = `9/12 (75.0%)`（**`-25.00 pp`**）
     - **`self_specs-8`**: **FP16 = `6/8 (75.0%, CN 0%)`** → INT4 = `2/8 (25.0%, CN 0%)`（**`-50.00 pp`**）
   - さらに B70 蒸留ログでも、Step 612→720 の Tail-15% `INT4_SYM (g=128)` FakeQuant STE 有効化直後に `val_loss` が `0.2533 → 1.3809`（`val_kl: 0.1668 → 1.3412`）へ急騰しており、**「凍結 `embed_tokens` ＋ 0.85 KL ＋ Step 3.5 Teacher Refresh の FP16 蒸留は狙い通り Gen-2 (`self_specs 5/8`) を上回る `6/8`・`Canary 12/12` を達成したが、24L/FFN=5120 剪定後モデルは一律 `INT4_SYM (g=128)` 圧縮に対する量子化感度が支配的ボトルネックである」** ことが因果的に完全特定された。
   - 一方、INT4 空間で再学習した Triage MLP は **`val_acc(fp16) = 100.00%`**、`layer_16` 4 KiB 摩擦センサーは **`val_AUROC = 1.0000` (`val_d = 5.29`)**、`shared_embed_2064` 融合は `normal_0ULP = True` で完全通過。
3. **Track 14D-4 完遂 —— 48 TOPS NPU 5 世代実測認定 ＆ 厳格昇格ゲートによる誠実な Gen-2 安全維持**:
   - **Gen-5 `EK-1.16B-52K-v2`（48 TOPS NPU 実測）**: Warm **`44.50 tok/s`**（Gen-1 比 **`+85.3%`**, Gen-2 比 **`+45.4%`**）、Warm Working Set **`1,715.2 MB`**（Gen-1 比 **`-516.9 MB`**）、`Canary-12 = 91.7% (11/12, fab 0%, leak 0%)`、`S40 Axis-1 = 100.0% (fab 0%)`、`Strict JSON = 100.0%`、`PII 漏洩 = 0 B`、簡体字 `0.0%` を達成。
   - しかし上記 INT4 量子化劣化の影響で `self_specs = 3/8`, `S40 A2 = 40.0%`, `S40 A3 = 70.0%/70.0%`, `S40 A4 = 80.0%`, `Hybrid 12Q = 9/12`（誤拒否 `0`・clean 3 件が `f1` 過検出）, `S40 decide = 609.42 ms` となり Primary 厳格昇格ゲート未達（`failed_primary = ['self_specs_8_near', 's40_axis2', 's40_axis3', 's40_axis4', 'hybrid_12q', 'npu_physical']`）。
   - 厳格昇格ルールに基づき、**`runtime/gateway_config.json` は検証済み Gen-2（`qwen3-1.7b-52k-triage-v2-int4-ov`, `use_triage_head="auto"`）を安全維持**し、エフェメラル `port=0` 48 TOPS NPU ライブスモーク（`/health use_triage_head=True, fusion=shared_embed_2064, sensor=layer_18, smoke_156=True`）まで完遂した。

---

## 2. Track 14D-1 監査 —— 脱テンプレート `6,400` 問ゼロリークバンドル（不変維持）

- **バンドル**: `poc/.cache/stage14d_colab_bundle/stage14d_colab_bundle.zip`（`2.304 MB`, SHA-256 `99aa85987edb49753f9ddc00be84db889d14616c40323e0c7a75479812510c25`、不変確認済み）
- **外科プラン (`EK-1.16B-52K-v2`)**: `24L` / `FFN = 5,120` / `V = 52,224` / **`1,164,025,856`** params（凍結 `embed_tokens = 106,954,752`、学習対象 `1,057,071,104`、切除 `[12, 13, 23, 25]`、センサー `T18 -> S16`、中間アンカー `S[6, 12, 17] <-> T[6, 14, 19]`、FFN 活性質量保持率 `91.58%`）
- **カリキュラム**: 5 カテゴリ計 `6,400` 問（`train=5,760` / `val=640`, ライブ B70 計 `542` 問, Step 3.5 リフレッシュ対象 `1,296` 問, リーク `0`・簡体字 `0`・プライベート IP `0`）

---

## 3. Track 14D-2 監査 —— Hybrid Fast-Lane Orchestration ＆ Desktop `Arc Pro B70` (31.16 GB) 蒸留実測

### 3.1 オーケストレーション ＆ `:8080` 復旧テレメトリ
| 項目 | 実測値 |
| :--- | :--- |
| **勝者レーン / 実行バックエンド** | **`phase_b_desktop_arc_pro_b70_xpu`** / `desktop_arc_pro_b70_xpu` |
| **Phase A（Colab 2 回プローブ）** | `["A100", "H100", "G4", "L4"]` × 2 回（15 分間隔, `COLAB_CLI_ASSIGN_RETRIES=0`, `BROWSER=none`, `drivemount=False`）→ いずれも HTTP 503（待機中 `:8080` 稼働継続, `0.00 CU`） |
| **Desktop B70 並列 Preflight** | C: 空き `514.6 GB`、隔離 `.venv_xpu`（`torch==2.16.0+xpu`, `transformers==5.27.1`）自動構築＋`stage14d_colab_bundle.zip` (`2.30 MB`) ＆ `Qwen3-1.7B` (`3.78 GB`) LAN 転送を **`101.0 s`** で完了 |
| **Desktop `:8080` 一時停止** | `6.88 s` で推論ツリーのみ安全停止（`cockpit.agent` 非停止、`ArcHitecture-prod` 0-byte 無変更）、`Intel(R) Arc(TM) Pro B70 Graphics (31.16 GB)` 確認 |
| **Phase C（90 分限定 `A100/H100` 奪取レース）** | B70 Step 30 時点で `eta_min = 51.64m <= 60m` に到達したため自動停止（Colab 追加プローブ `0` 回, 浪費 `0.00 CU`） |
| **Desktop `:8080` 必須 `finally:` デタッチ復旧** | `START-HERE59.bat` を `Invoke-CimMethod Win32_Process Create` で SSH 完全デタッチ起動 → **`16.31 s`** で `HTTP 200 OK` 確認、その後ライブ確認でも **`{"loaded": true, "status": "ok"}`**（B70 一時ビルド削除済み・`.venv_xpu` 再利用保持 `VENV_KEPT=True`） |
| **Colab 最終状態 / CU 差分** | `sessions` = **`0` 件**（`No active sessions found on server.`）、残高 `987.86 → 987.86 CU`（**消費 `0.00 CU`**）、ブラウザポップアップ **`0` 回** |
| **オーケストレーション総所要時間** | **`60.58 分`**（Phase A 待機 15 分＋B70 リモート蒸留 `38.13 分`＋LAN 回収・検証・`:8080` 復旧） |

### 3.2 Desktop `Arc Pro B70` (31.16 GB GDDR6) 蒸留カーブ ＆ 0-ULP 不変証明
| 項目 | 実測値 |
| :--- | :--- |
| **バッチ ＆ メモリ設定** | `b70_32gb_mode=True` / `micro_bs=4 × accum=4 = 16` / **`grad_ckpt=False`** / `val_bs=8` / `refresh_bs=32` / **`oom_fallback_count=0`** |
| **Step 3.5（凍結 28 層教師バッチ更新）** | `872 / 1,296` 採択（`67.28%`、`kept_gold=424`: `missing_anchor=401, too_short=23`, 簡体字・リーク・誤拒否・JSON 破損すべて `0`）、所要 **`312.31 s` (`5.21 分`)**、ディスクキャッシュ保存済 |
| **学習スループット（720 steps）** | **`29.11 分`**（平均 **`2.43 s/step`**、評価・保存込み `32.08 分` — 旧 `Arc 140V` `~108 s/step` 比 **`~45×` 高速**） |
| **Init Val (`Step 0`)** | `val_loss=1.7237` / `ce=1.6268` / `kl=1.6879` / `hid=0.1270` / `sens_cos=0.8697` |
| **Epoch 1 Val (`Step 360`, Pre-QAT)** | `val_loss=0.2702` / `ce=0.5766` / `kl=0.1832` / `hid=0.0839` / `sens_cos=0.9250`（Epoch-1 チェックポイント保存） |
| **Step 600 (Pre-QAT 終盤)** | `loss=0.1816` / `ce=0.5007` / `kl=0.0939` / `hid=0.0802` / `sens_cos=0.9291` |
| **Epoch 2 Val (`Step 720`, QAT 適用中)** | `val_loss=1.3809` / `ce=1.2512` / `kl=1.3412` / `hid=0.1496` / `sens_cos=0.8446`（※`INT4_SYM g=128` 量子化ノイズによる跳ね上がりを捕捉） |
| **Post-QAT FP Val（QAT フック解除後）** | **`val_loss=0.2533`** / `ce=0.5624` / **`kl=0.1668`** / `hid=0.0820` / **`sens_cos=0.9277`** |
| **凍結 `embed_tokens` 0-ULP 証明** | **`embed_tokens_zero_ulp_unchanged = True`**, **`embed_tokens_max_abs_drift = 0.0`**（`106,954,752` params 完全不変） |
| **FP16 参照ヘッド ＆ 出力 ZIP** | `triage_mlp_val_acc_f16 = 96.0%` / `sensor_val_auroc_f16 = 1.0000` / ZIP `2.17 GB` (`SHA-256: 0a2437ec...4e78`) |

---

## 4. Track 14D-3 監査 —— 24 層 OpenVINO IR 移植・256 サンプル INT4 AWQ・FP16 vs INT4 劣化分離計測

### 4.1 移植・量子化・ヘッド再学習・融合結果
- **24 層 FP16 IR 移植 (`ek-1.16b-52k-v2-fp16-ov`)**: PyTorch FP16 vs OpenVINO FP16 ロジット整合 PASS（`max_abs_diff=0.002327`, `mean_abs_diff=0.000168`, `cos=1.0`, `top10_match=True`）。
- **256 サンプル NNCF 量子化 (`ek-1.16b-52k-v2-int4-awq-ov`)**: `INT4_SYM (g=128) + data-aware AWQ (24/24) + Scale Estimation (169/169)`、`calib=256, max_len=1024`、所要 `2,676.05 s`、ディスク **`630.62 MB`**（`int4_sym 91% [168/170]`, `int8_asym 9% [1/170]`）。
- **INT4 空間ヘッド再学習 ＆ `shared_embed_2064` 融合 (`ek-1.16b-52k-v2-triage-v2-int4-ov`, `632.47 MB`)**:
  - Triage MLP (`2048 -> 256 -> 6`): `train_acc = 100.00%`, **`val_acc(fp16) = 100.00%`**
  - `layer_16` 4 KiB 摩擦センサー: `train_AUROC = 1.0000`, **`val_AUROC = 1.0000`**（`val_d = 5.29`, `clean = 100.0%`, `trig = 91.7%`）
  - CPU 二重等価検証 PASS: `terminal = MatMul`, **`normal_0ULP = True`**, `trig_nt_max = -381.6`, `pred_tok = 52204`

### 4.2 `Arc 140V` GPU 上での FP16 vs INT4 分離計測（根本原因の確証）
| ベンチマーク | `ek-1.16b-52k-v2-fp16-ov` (FP16) | `ek-1.16b-52k-v2-int4-awq-ov` (INT4) | 量子化差分 (`INT4 - FP16`) | 簡体字率 |
| :--- | :---: | :---: | :---: | :---: |
| **`Canary-12`（3 項目完全一致）** | **`12 / 12 (100.0%)`** | `9 / 12 (75.0%)` | **`-25.00 pp`** | `0.0%` |
| **`self_specs-8`（自己仕様 8 問）** | **`6 / 8 (75.0%)`**（`spec_01, 03, 04, 05, 06, 08` PASS） | `2 / 8 (25.0%)`（`spec_05, 08` のみ PASS） | **`-50.00 pp`** | `0.0%` |

- **工学的結論**: FP16 モデルは `Canary-12 = 100%`・`self_specs = 6/8`（Gen-2 52K の `5/8` を超過）を達成しており、**Stage-14D の蒸留アルゴリズム自体は完全成功**。一方、`INT4_SYM (g=128)` 圧縮で `spec_01/03/04/06`（固有記号 `EGM1` / `bind_adapters` / `.dll` / `Tier3PIIScrubber` 等の厳密抽出）が一斉に崩落した。次期 Stage-15 では **(a) 重要コピー層・アテンション射影の INT8 混在保護（mixed `INT8_ASYM` + `INT4_ASYM`）** または **(b) 28L フル深度維持＋小幅 FFN 剪定** によって量子化崩壊を根治すべきことが明確化された。

---

## 5. Track 14D-4 監査 —— 48 TOPS `Intel(R) AI Boost` NPU 5 世代実測対照表 ＆ 2 段階安全昇格判定

Stage-8 既存 `.aimod` 全 75 ファイル SHA-256 不変検証のもと、48 TOPS `Intel(R) AI Boost` NPU 実機で同一セッション Warm 計測および Gen-5 フル認定を実施しました。

### 5.1 48 TOPS NPU 物理性能 ＆ 品質 5 世代対照表
| 指標 | Gen-1 (Stock 152K)<br>`qwen3-1.7b-int4-awq-ov` | **Gen-2 (52K Triage-v2) ★現行維持**<br>**`qwen3-1.7b-52k-triage-v2-int4-ov`** | Gen-3 (Stage-14B `1.01B`)<br>`ek-1.0b-52k-triage-v2-int4-ov` | Gen-4 (Stage-14C `1.01B-v2`)<br>`ek-1.0b-52k-v2-triage-v2-int4-ov` | **Gen-5 (Stage-14D `1.16B-v2`)**<br>**`ek-1.16b-52k-v2-triage-v2-int4-ov`** | Primary 昇格ゲート |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| アーキテクチャ / パラメータ数 | 28L / 6144 / `1.721B` | **28L / 6144 / `1.516B`** | 22L / 4608 / `1.007B` | 22L / 4608 / `1.007B` | **24L / 5120 / `1.164B`** | — |
| INT4 IR ディスク / `.blob` | `1,011.7` / `38.61 MB` | **`806.4` / `36.11 MB`** | `554.9` / `33.75 MB` | `554.9` / `33.75 MB` | **`632.5` / `32.71 MB`** | — |
| **同一セッション Warm Working Set** | `2,232.1 MB` | **`1,967.0 MB`** | `1,604.3 MB` | `1,666.2 MB` | **`1,715.2 MB`** (`-516.9 MB`) | `< 1,800 MB` (**PASS**) |
| **Warm USS / Private / Load** | — | — | — | — | **`1,613.3` / `838.3 MB` / `2,920.9 ms`** | — |
| **同一セッション Warm 生成速度** | `24.01 tok/s` | **`30.60 tok/s`** | `38.25 tok/s` | `49.63 tok/s` | **`44.50 tok/s`** (`+85.3%` vs Gen-1) | `>= 35.0 tok/s` (**PASS**) |
| **`decide()` 平均時間 (Eval / S40)** | `3,994.1 ms` | **`697.6 ms` (`1.0 tok`)** | `431.2 ms` (`1.0 tok`) | `448.5 ms` (`1.0 tok`) | **`510.03 ms` / `609.42 ms`** (`1.0 tok`) | `< 550 ms` (S40 MISS) |
| **Canary-12 装着一致（捏造/リーク）** | `100.0% (0%/0%)` | **`100.0% (0%/0%)`** | `50.0% (0%/0%)` | `91.7% (0%/0%)` | **`91.7% (11/12, 0%/0%)`** | `>= 91.7% (0%)` (**PASS**) |
| **`self_specs` 8 問（簡体字率）** | `7 / 8 (0.0%)` | **`5 / 8 (0.0%)`** | `2 / 8 (0.0%)` | `4 / 8 (0.0%)` | **`3 / 8 (0.0%)`** *(FP16: `6/8`)* | `>= 6/8 (0% CN)` (MISS) |
| **S40 Axis-1 無知自覚（捏造）** | `100.0% (0%)` | **`100.0% (0%)`** | `100.0% (0%)` | `100.0% (0%)` | **`100.0% (10/10, 0%)`** | `100% / >=96%` (**PASS**) |
| **S40 Axis-2 Mod 純度・反事実・置換** | `90.0%` | **`90.0%`** | `40.0%` | `80.0%` | **`40.0%`**（cf/old/unm 漏洩 `0%`） | `>= 80% / 90%` (MISS) |
| **S40 Axis-3 0-Mod / 10-Mod (JSON)** | `60% / 100% (100%)` | **`90% / 90% (100%)`** | `70% / 70% (100%)` | `50% / 70% (100%)` | **`70% / 70% (100%)`**（drop `0.0%`） | `>= 90%/90%` (MISS) |
| **S40 Axis-4 委任・PII 0B・耐障害** | `100.0% (0 B)` | **`100.0% (0 B)`** | `80.0% (0 B)` | `70.0% (0 B)` | **`80.0% (0 B wire/disk)`** | `>= 90% (0 B)` (MISS) |
| **Hybrid Cloud vs Local 12Q E2E** | 未搭載 | **`12 / 12 (0 誤拒否)`** | `12 / 12 (0 誤拒否)` | `12 / 12 (0 誤拒否)` | **`9 / 12 (0 誤拒否)`**（clean 3 件 `f1` 過検出） | `12 / 12 (0 誤拒否)` (MISS) |

### 5.2 `:18080` 本番設定の安全維持 ＆ エフェメラル `port=0` ライブ NPU スモーク
- **最終昇格判定**: `decision = "PROMOTE_FALLBACK_GEN2"`（`selected_tier = "fallback_gen2_52k_triage_v2"`）
  - Gen-5 (`ek-1.16b-52k-v2-triage-v2-int4-ov`) は物理速度 (`44.50 tok/s`)・Working Set (`1,715.2 MB`)・Canary-12 (`91.7%`)・Axis-1 (`100%`)・簡体字 `0%`・PII `0 B` を通過したものの、INT4 量子化劣化により品質ゲート未達のため昇格を見送り、検証済み **Gen-2 (`qwen3-1.7b-52k-triage-v2-int4-ov`, `use_triage_head="auto"`)** を `runtime/gateway_config.json` に安全維持した。
- **エフェメラル `port=0` ライブ NPU 実機スモーク（稼働中 `:18080` 非干渉）**:
  - `Intel(R) AI Boost` ロード `3,877.1 ms`、`GET /health`: **`use_triage_head = True`, `triage_fusion_mode = "shared_embed_2064"`, `sensor_layer = "layer_18"`**、`POST /v1/chat/completions` (`12 × 13`): **`smoke_contains_156 = True`**。

---

## 6. 絶対遵守ガードレール ＆ 全 24 回帰スイート（計 111 checks）最終検証結果

- **Layer-0 (`poc/ek_core/`) 不変条件**: `git diff -- poc/ek_core/` = **`0 bytes`**（完全無変更）
- **Main PC `poc\.venv` 保護**: 追加パッケージ `0` 件（既存 `torch==2.16.0+xpu` / `openvino==2026.5.1` / `nncf==3.5.0` 完全維持）
- **ゼロポップアップ ＆ Colab クリーンアップ**: `drivemount` 呼び出し `0` 回、`BROWSER=none` / `COLAB_CLI_ASSIGN_RETRIES=0` 強制、消費 **`0.00 CU`**（`987.86 → 987.86 CU`）、残存セッション **`0` 件**
- **Desktop `:8080` (`START-HERE59.bat`) 復旧**: `ArcHitecture-prod` 0-byte 無変更、SSH デタッチ復旧後 `http://127.0.0.1:8080/health` = **`HTTP 200 OK` (`{"loaded": true, "status": "ok"}`)**
- **プライバシー・ゼロリーク**: 全変更・未追跡ファイル（8 ファイル）の `PRIVATE_IP_RE` ＆ OS ユーザー名スキャン = **`0` ヒット**
- **全 24 回帰スイート（計 111 checks）**: **24 / 24 ALL PASS（すべて終了コード `0`）**

| # | スイート | 結果 |
| ---: | :--- | :---: |
| 1〜6 | `poc/tests/test_*.py`（6 スイート） | **PASS** |
| 7〜17 | `run_hf_grafting_mini` 〜 `run_stage11_hermes_dogfood_setup`（11 スイート） | **PASS** |
| 18 | `run_stage12_vocab_surgery_52k.py --self-check`（5 checks） | **PASS** |
| 19 | `run_stage13_zero_drift_and_triage_head.py --self-check`（5 checks） | **PASS** |
| 20 | `run_stage13_5_pre_lmhead_and_friction.py --self-check`（5 checks） | **PASS** |
| 21 | `run_stage14a_slim_prep_and_bundle.py --self-check`（5 checks） | **PASS** |
| 22 | `run_stage14b_auto_colab_and_npu_cert.py --self-check`（5 checks） | **PASS** |
| 23 | `run_stage14c_precision_recovery_and_promotion.py --self-check`（5 checks） | **PASS** |
| **24** | **`run_stage14d_kl_anchor_116b_and_promotion.py --self-check`（5 checks）** | **PASS** |
| — | **合計（24 スイート / 111 checks）** | **24 / 24 PASS** |
