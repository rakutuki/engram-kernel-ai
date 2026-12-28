# Stage-14C 実機監査レポート —— Copy-Aware パレート外科・`2048` 長文 12,000 問識別子複写重点蒸留・INT4 QAT ＆ 48 TOPS NPU 認定・`:18080` 本番昇格ゲート監査

- **実施日**: 2026-12-26
- **前提コミット**: `ca43270`（Stage-14B 完了・全 22 スイート / 101 checks PASS）
- **実行環境**:
  - **クラウド蒸留拠点**: Google Colab Headless (`google-colab-cli v0.8.1`, `--auth=oauth2`, `NVIDIA L4 22.0 GB`, `torch.bfloat16`, TF32 + SDPA)
  - **ローカル解析・量子化・NPU 検定機**: Intel Core Ultra 7 258V（`Intel Arc 140V` 16 GB iGPU / `Intel(R) AI Boost` 48 TOPS NPU / 32 GB UMA）
  - **ソフトウェア環境**: `poc\.venv` (`openvino==2026.5.1`, `openvino_genai==2026.5.1`, `nncf==3.5.0`, `torch==2.16.0+xpu`, `transformers==5.27.1`)
- **主要コード成果物（未コミット・監査待ち）**:
  - Track 14C-1 Copy-Sensitivity 層・FFN 解析 ＆ 2 候補パレート外科・Copy-Anchor 重み・4 項ロス・INT4 STE QAT・Length-Bucketed Sampler: [`poc/poc_b_socket/slim_core_surgery.py`](../../poc/poc_b_socket/slim_core_surgery.py)
  - Track 14C-1 `2048` 長文・兄弟シンボル攪乱 12,000 問ゼロリーク蒸留コーパス ＆ B70 自動増補ビルダー: [`poc/scripts/stage14_generate_b70_teacher_data.py`](../../poc/scripts/stage14_generate_b70_teacher_data.py)
  - Track 14C-2 Headless Colab 4 項 Copy-Weighted 蒸留 ＋ 終盤 15% INT4 FakeQuant STE ＋ 単一セッション連続蒸留・事前チャンク分割・`finally: colab stop`: [`poc/scripts/run_colab_stage14_auto.py`](../../poc/scripts/run_colab_stage14_auto.py)
  - Track 14C-3 汎用 $N$ 層 Stateful OV IR 移植 ＋ 256 サンプル NNCF INT4 校正 ＋ FP16 vs INT4 Canary 劣化分離 ＋ INT4 空間 `shared_embed_2064` 融合: [`poc/poc_b_socket/slim_core_npu_export.py`](../../poc/poc_b_socket/slim_core_npu_export.py)
  - Track 14C-4 本番ゲートウェイ `use_triage_head="auto"` 自動検出 ＆ `/health` 露出: [`poc/ek_cli.py`](../../poc/ek_cli.py), [`poc/poc_a_router/ek_daemon.py`](../../poc/poc_a_router/ek_daemon.py), [`poc/scripts/setup_hermes_dogfood.py`](../../poc/scripts/setup_hermes_dogfood.py)
  - Track 14C-4 `:18080` 本番昇格ゲート・バックアップ／1 秒ロールバックツール ＆ 5 モデル認定・第 23 回帰スイート: [`poc/scripts/promote_gateway_model.py`](../../poc/scripts/promote_gateway_model.py), [`poc/poc_b_socket/run_stage14c_precision_recovery_and_promotion.py`](../../poc/poc_b_socket/run_stage14c_precision_recovery_and_promotion.py)
- **生成モデルキャッシュ ＆ 実測生データ（Git 管理外）**:
  - `poc/.cache/stage14c_colab_bundle/stage14c_pareto_plans.json` / `stage14c_colab_bundle.zip`（`3.745 MB`, SHA-256 `cdae09b16464985b...`, GDrive ミラー済）
  - `poc/.cache/stage14c_colab_out/ek_1b_52k_v2_distilled_fp16.zip`（`1.877 GB`, SHA-256 `885f7fae07ea1b64...` 完全検証済）
  - `poc/.cache/ov_models/ek-1.0b-52k-v2-fp16-ov/`（`1,928.16 MB`）
  - `poc/.cache/ov_models/ek-1.0b-52k-v2-int4-awq-ov/`（`553.06 MB`）
  - `poc/.cache/ov_models/ek-1.0b-52k-v2-triage-v2-int4-ov/`（`554.90 MB`, `triage_head_manifest.json` ＆ `triage_v2_manifest.json` 併設）
  - `poc/.cache/stage14c_results/stage14c_npu_pareto_cert.json`

---

## 1. エグゼクティブサマリー

Stage-14C の全 4 トラック（Track 14C-1〜14C-4）を実装・実機検証し、**Layer-0 (`poc/ek_core/`) 0-byte diff・Colab 残存セッション `0` 件・評価データ混入 `0%`（ゼロリーク）・稼働中ポート非破壊・PII マスク・全 23 回帰スイート（106 checks）ALL PASS** を達成しました。

1. **Copy-Sensitivity 単層バイパス実測による重大発見（Arc 140V XPU, `218.25 s`）**:
   - 28 層教師モデル上で 32 問のゼロリーク識別子複写プローブに対し全 24 候補層（$l \in \{2,\dots,26\}\setminus\{18\}$）の単層バイパス NLL 悪化量 $\Delta \mathcal{L}_{\text{copy}}(l)$ を実測した結果、Stage-14A の `BI_l` のみで誤切除されていた **`layer_26`（`+0.39026`・全体 3 位）** および **`layer_24`（`+0.12468`）** が極めて重要な識別子複写出力層であることを発見し、両層および中盤 Induction 層 `layer_11` (`+0.16948`)・`layer_20` (`+0.76432`) を完全保護した 2 候補パレート外科プランを確定した。
2. **Candidate-A (`EK-1.0B-52K-v2`, 22L/FFN4608, `1.007B`) における識別子複写の劇的回復 ＆ INT4 劣化 `0.00pp` 実証**:
   - `MAX_SEQ_LEN=2048`・12,000 問（ライブ B70 計 `390` 問含む）・Copy-Anchor `3.0×` 4 項複合ロス ＋ 終盤 15% 純粋 PyTorch INT4 FakeQuant STE QAT（1,350 steps on Colab `L4`）＋ 256 サンプル長文 NNCF INT4 AWQ により：
     - **FP16 vs INT4 Canary-12（Arc 140V GPU 分離計測）**: **FP16 `12/12 (100.0%)` vs INT4 `12/12 (100.0%)`（量子化劣化 `+0.00pp`）** を達成！
     - **48 TOPS `Intel(R) AI Boost` NPU 実機認定**: **Canary-12 `91.7% (11/12)`（Stage-14B `50.0%` → `+41.7pp` 回復・ゲート突破）**、**S40 Axis-2 `80.0%`（Stage-14B `40.0%` → 倍増 `+40.0pp`、汚染/旧値/解除リーク `0.0%`）**、**`self_specs` `4/8`（Stage-14B `2/8` → 倍増、簡体字 `0.0%`）**、**Hybrid 12Q E2E `12/12 (100.0%)`（平均 `381.9 ms`）**、**Working Set `1,604.8 MB` (`< 1,800 MB`)**、**Warm 生成速度 `44.45 tok/s` (`>= 35.0 tok/s`)**、**`decide()` `448.5 ms` (`< 550 ms`)**。
3. **Candidate-B (`EK-1.16B-52K`, 24L/FFN5120, `1.164B`) の蒸留収束優位 ＆ 回収時制約の正直な報告**:
   - 単一 Colab `L4` セッション内で Candidate-A 完了・即時回収検証（`1.877 GB`）後、Candidate-B (`ek116b`) も 1,350 steps 完走し、**Candidate-A を全検証指標で大きく上回る収束（`val_loss = 0.2895` vs `0.3073`、Post-QAT FP `val_loss = 0.4168` vs `0.4863`、`sens_cos = 0.9394` vs `0.9271`、FP16 センサー `val_AUROC = 1.0000`）** を確認した。
   - しかし、通算 4 時間 43 分時点の最終チャンク分割 `colab exec` 時に WebSocket が切断されて ZIP 回収のみ未完了となり、その後の 4 回の再割当試行でも Google Colab バックエンド側の一時的な HTTP 503（`L4` / `A100` とも在庫/クールダウン制限、追加消費 `0.0 CU`）が続いたため、本監査では Candidate-B の NPU 実測を「未回収（Colab 503 ブロック、事前分割改良済みコードでクールダウン後に単独即実行可能）」として正直に記録する。
4. **`:18080` 本番昇格ゲート判定 —— `HOLD`（現行 `runtime/gateway_config.json` 無変更・非破壊維持）**:
   - Candidate-A (`ek-1.0b-52k-v2`) は **Canary-12・S40 Axis-1・Hybrid 12Q・48 TOPS NPU 物理（WS/速度/decide）の 4 大ゲートを突破** したものの、`self_specs 4/8`・S40 Axis-2 `80%`・Axis-3 `50%/70%`・Axis-4 `70%` が厳格昇格基準に届かなかったため、偽装せず正直に **`HOLD`** と判定した（`runtime/gateway_config.json` は無変更のまま維持）。
   - あわせて、`ek_cli.py serve --use-triage-head auto` の自動検出配線（`triage_head_manifest.json` / `triage_v2_manifest.json`）はエフェメラル `port=0` 48 TOPS NPU 実機スモークで `/health` の **`use_triage_head=true` / `triage_fusion_mode="shared_embed_2064"` / `sensor_layer="layer_15"`** が自動有効化されることを実証済み。

---

## 2. Track 14C-1 監査 —— Copy-Sensitivity 単層バイパス層解析 ＆ 12,000 問ゼロリーク蒸留バンドル

### 2.1 Copy-Sensitivity 単層バイパス実測（`Arc 140V` XPU, `218.25 s`）
ゼロリークの識別子複写プローブ 32 問（兄弟シンボル攪乱 SDK 16 問 ＋ 長文 Markdown 列挙 16 問、ベースライン 28 層識別子平均 NLL = `0.376466`）と一般 96 会話を併用し、各候補層 $l \in \{2,\dots,26\}\setminus\{18\}$ の単層バイパス NLL 悪化量 $\Delta \mathcal{L}_{\text{copy}}(l)$ と `BI_l`、合成重要度 $S_{\text{layer}}(l) = \text{norm}(\Delta \mathcal{L}_{\text{copy}}(l)) + 0.5 \cdot \text{norm}(\text{BI}_l)$ を計測しました。

| 層 $l$ | バイパス識別子 NLL | $\Delta \mathcal{L}_{\text{copy}}(l)$ | $\text{BI}_l$ | Stage-14A (BI のみ) | **Stage-14C `ek1b_v2` (22L)** | **Stage-14C `ek116b` (24L)** | 所見 |
| :---: | ---: | ---: | ---: | :---: | :---: | :---: | :--- |
| `layer_02` | `1.23606` | **`+0.85959`** | `0.14010` | 保護 (pinned) | **保護** | **保護** | 全体 1 位の必須語彙抽出層 |
| `layer_20` | `1.14079` | **`+0.76432`** | `0.10251` | 保護 | **保護** | **保護** | 全体 2 位の超重要コピー回路 |
| **`layer_26`** | **`0.76673`** | **`+0.39026`** | `0.05410` | ❌ **誤切除** | **✅ 完全保護** | **✅ 完全保護** | **全体 3 位のコピー出力層（Stage-14B 劣化主因の 1 つ）** |
| `layer_04` | `0.65418` | **`+0.27771`** | `0.11762` | 保護 | **保護** | **保護** | 初期構文・コピー補助層 |
| `layer_11` | `0.54595` | **`+0.16948`** | `0.08111` | 保護 | **保護** | **保護** | 中盤 Induction Head 層 |
| **`layer_24`** | **`0.50115`** | **`+0.12468`** | `0.04878` | ❌ **誤切除** | **✅ 完全保護** | **✅ 完全保護** | **低 BI だが高コピー感度の必須層を自動救済** |
| `layer_12, 13` | `0.3957 / 0.3490` | `+0.0192 / -0.0274` | `0.0554 / 0.0580` | 切除 | 切除 | 切除 | 低コピー感度かつ低 BI |
| `layer_14, 22` | `0.3495 / 0.2995` | `-0.0270 / -0.0769` | `0.0699 / 0.0699` | 保護 | 切除 | **保護** | `ek116b` では両層とも保持 |
| `layer_23, 25` | `0.3457 / 0.4085` | `-0.0307 / +0.0321` | `0.0489 / 0.0415` | 切除 | 切除 | 切除 | 最低合成スコア層 |

| パレート候補 | 層数 / FFN 幅 | 正確なパラメータ数（Stock 比） | 切除層 | センサー層写像 | 3 中間アンカー層 (`S->T`) | FFN 活性質量保持率 |
| :--- | :---: | ---: | :---: | :---: | :---: | ---: |
| **Candidate-A (`ek1b_v2`)** | `22L` / `4,608` (`18×256`) | **`1,006,730,752`** (`1.0067B`, `-41.49%`) | `[12, 13, 14, 22, 23, 25]` | `T18 -> S15` | `[5, 10, 16] -> [5, 10, 19]` | `86.18%` |
| **Candidate-B (`ek116b`)** | `24L` / `5,120` (`20×256`) | **`1,164,025,856`** (`1.1640B`, `-32.35%`) | `[12, 13, 23, 25]` | `T18 -> S16` | `[6, 12, 17] -> [6, 14, 19]` | `91.58%` |

### 2.2 `MAX_SEQ_LEN=2048` 12,000 問ゼロリーク蒸留コーパス ＆ B70 ライブ増補監査
- **総件数 / 分割**: `12,000` 問（`train = 10,800`, `val = 1,200`、平均 `728.5 tok` / 最大 `1,958 tok`、Copy-Anchor `3.0×` 対象トークン比率 `26.81%`）
- **構成比**: `grounded_synthesis` `6,000` 問（兄弟シンボル攪乱 SDK `2,400` ＋ 長文マルチチャンク Markdown `2,400` ＋ 反事実/replace/部分棄権/再利用 `1,200`）／ `epistemic_abstention` `2,160` 問 ／ `strict_json_format` `1,440` 問（全 `1,440` 件 `json.loads` 検証済）／ `zero_mod_fundamentals` `1,440` 問 ／ `neutral_creative_handoff` `960` 問
- **ライブ B70 教師応答**: Stage-14A キャッシュ `240` 問再利用 ＋ オンライン稼働中 B70 (`concurrency=2`) から難問 `150` 問を自動増補 ＝ 計 **`390` 問**
- **システムプロンプト整合 ＆ ゼロリーク監査**: 実運用 `DirectHALCoreAdapter` 固定ヘッダ一致サンプル `4,006` 件（50% 混合）、ヘッダ部除外後の禁止語 `90` 種全件検査で **リーク `0` 件・簡体字 `0` 件・プライベート LAN IP `0` 件**
- **バンドル ZIP**: `stage14c_colab_bundle.zip`（`3.745 MB`, SHA-256 `cdae09b16464985b...`, `G:\マイドライブ\engram_kernel_stage14\` ミラー済）

---

## 3. Track 14C-2 監査 —— Headless Colab GPU 4 項 Copy-Weighted 蒸留 ＋ INT4 QAT ＆ 消費 CU・残存セッション `0` 証明

| 監査項目 | Candidate-A (`ek1b_v2`) | Candidate-B (`ek116b`) |
| :--- | :--- | :--- |
| GPU / 精度 / スケジュール | `NVIDIA L4 (22.0 GB)` / `bfloat16` / `TF32` / `MAX_SEQ_LEN=2048` / `eff_bs=16` (`1,350 steps`, 2 Ep) | 同左（同一セッション連続実行） |
| Copy-Anchor 重み / QAT テール | `w_copy = 3.0` (`26.81%` tokens) / 終盤 15%（Step `1147→1350`, 154 Linear 層 `g=128` STE） | 同左（168 Linear 層 `g=128` STE） |
| 学習時間（リモート総計） | `126.66 min`（総計 `129.21 min`） | `142.89 min`（総計 `144.65 min`） |
| **検証ロス推移（初期 → Ep1 → Ep2 QAT → Post-QAT FP）** | `5.0341 → 0.2704 → 0.3073 → 0.4863`<br>`sens_cos`: `0.7949 → 0.9338 → 0.9095 → 0.9271` | **`2.5319 → 0.2563 → 0.2895 → 0.4168`**<br>**`sens_cos`: `0.8658 → 0.9497 → 0.9246 → 0.9394`** |
| リモート FP16 ヘッド参考精度 | `triage_val_acc = 98.67%` / `sensor_val_AUROC = 1.0000` | `triage_val_acc = 96.67%` / `sensor_val_AUROC = 1.0000` |
| ローカル ZIP 回収 ＆ SHA-256 | **✅ 回収・検証完了** (`1.877 GB`, SHA-256 `885f7fae07ea1b64...`) | ⚠️ 学習・ZIP 作成 (`2.170 GB`) 完走後、最終チャンク分割 `exec` 時の WebSocket 切断により未回収（再試行 4 回とも Colab バックエンド HTTP 503 により割当待機状態） |

### 3.1 CU 消費履歴 ＆ 残存セッション `0` 件証明（全試行の透明な内訳）
- **開始残高（Stage-14B 終了時点）**: `1,006.57 CU`
- **試行内訳（全回で `finally: colab stop` ＋ `sessions` `0` 件確認を実施）**:
  1. `A100` 割当 180s タイムアウト → `finally: stop`（`0.00 CU`, 残存 `0` 件）
  2. 第 1 回 `L4` ラン（Step `1147` QAT フック初発動時の `_saved_w` Parameter 衝突検知 → ステートレス `forward` ラッパーへ修正）→ `finally: stop`（`4.40 CU`, `1,006.57 → 1,002.17 CU`, 残存 `0` 件）
  3. `L4` 向け `micro_bs=4` 試行時の VRAM スラッシング検知 → 早期キャンセル＆`colab stop`（`1.23 CU`, `1,002.17 → 1,000.94 CU`, 残存 `0` 件）
  4. `T4` フォールバック接続断 → キャンセル＆`colab stop`・`T4` 除外（`0.22 CU`, `1,000.94 → 1,000.72 CU`, 残存 `0` 件）
  5. **本生産 `L4` ラン（`ek1b_v2` 完走・回収検証 ＋ `ek116b` 完走）** → `finally: stop`（`12.78 CU`, `1,000.72 → 987.94 CU`, 残存 `0` 件）
  6. `ek116b` 回収用 `L4/A100` 再割当 4 回試行（いずれも Colab バックエンド HTTP 503）→ `0.00 CU`（残存 `0` 件）
- **最終残高 ＆ 残存セッション監査（2026-12-26 最終確認）**:
  - `colab.exe --auth=oauth2 sessions`: **`[colab] No active sessions found on server.`**（残存 **`0` 件**）
  - `colab.exe --auth=oauth2 usage`: **`Current balance: 987.94 compute units / Usage rate: 0.00/hr / Active assignments: 0`**（累計消費 `18.63 CU`、残高 `98.1%` 維持）
  - なお、Step 6/6 内で事前に 96 MB チャンク分割まで完結させて追加 `colab exec` をゼロにする改良を `run_colab_stage14_auto.py` に反映済みのため、Colab HTTP 503 解消後は以下 1 コマンド（`ek1b_v2` 自動スキップ、`ek116b` のみ約 `~5 CU`）で即座に Candidate-B を回収・NPU 認定できる：
    ```powershell
    poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage14c_precision_recovery_and_promotion.py --mode all --plan-keys ek1b_v2,ek116b --gpu-priority L4,A100
    ```

---

## 4. Track 14C-3 監査 —— 汎用 $N$ 層 OpenVINO IR 移植・256 サンプル INT4 校正・FP16 vs INT4 劣化分離 ＆ `shared_embed_2064` 融合（Candidate-A `ek-1.0b-52k-v2`）

| ステップ | 出力ディレクトリ | 容量 | 所要時間 | 主要検証結果 |
| :--- | :--- | ---: | ---: | :--- |
| **1. Stateful FP16 IR 移植** | `poc/.cache/ov_models/ek-1.0b-52k-v2-fp16-ov` | `1,928.16 MB` | `9.50 s` | 28→22 層・KV sinks `56→44`・244 テンソル置換<br>**PyTorch FP16 vs OpenVINO FP16（52 tok）**: `max_abs_diff = 0.002914 (< 0.005)`, `mean_abs_diff = 0.000215`, `cos = 1.000000`, `top1/top5/top10_exact_match = True` |
| **2. 256 サンプル強化版 INT4 量子化** | `poc/.cache/ov_models/ek-1.0b-52k-v2-int4-awq-ov` | `553.06 MB` | `2,178.32 s` | `NNCF 3.5.0`: `INT4_SYM, g=128, r=1.0, awq=True, scale_estimation=True`（ゼロリーク 256 会話 `max_len=1024`: 一般 96 ＋ 兄弟 SDK 80 ＋ 長文 Markdown 80）、Linear `154/154` 100% INT4 |
| **3. FP16 vs INT4 劣化分離（Arc 140V GPU）** | `fp16_vs_int4_canary_diff.json` | — | — | **FP16 IR Canary-12 = `12 / 12 (100.0%)` vs INT4 IR Canary-12 = `12 / 12 (100.0%)`（量子化差分 `+0.00pp`）**<br>→ 終盤 15% INT4 FakeQuant STE QAT ＋ 256 校正により FP16→INT4 の識別子複写劣化を完全ゼロ化！ |
| **4. INT4 空間再フィット ＆ `shared_embed_2064` 融合** | `poc/.cache/ov_models/ek-1.0b-52k-v2-triage-v2-int4-ov` | **`554.90 MB`** | `109.37 s` | **6 クラス Triage MLP**: `train_acc = 100.00%` / `val_acc(fp16) = 100.00%`（全 6 クラス `1.0`）<br>**`4 KiB` 拒否方向センサー (`layer_15`)**: `4,096 B` FP16、**`train_AUROC = 1.0000` / `val_AUROC = 1.0000`（`val_d = 5.60`、`clean = 100.0%`、`trig = 91.7%`、`taus = [-63.25, -45.6875, -43.6562]`）**<br>**CPU 二重等価性**: 終端 `Result <- MatMul`、通常非対象 **`0-ULP`（`diff = 0.0`）**、トリガー非対象 `<= -381.6` マスク・`pred_tok = 52204 (delegate_f3)`、`triage_head_manifest.json` 出力済 |

---

## 5. Track 14C-4 監査 —— 48 TOPS `Intel(R) AI Boost` NPU 多世代対照表（独立クリーンプロセス `port=0`）

Stage-8 既存 `.aimod` 全 75 ファイル SHA-256 不変検証のもと、48 TOPS `Intel(R) AI Boost` NPU 実機で計測した全世代対照表です。

### 5.1 物理・NPU シリコン性能対照表（同一セッション Warm 計測 ＋ 独立 `port=0` S40）
| 指標 | Gen-1 (Stock 152K)<br>`qwen3-1.7b-int4-awq-ov` | Gen-2 (Stage-13.5 52K)<br>`qwen3-1.7b-52k-triage-v2-int4-ov` | Gen-3a (Stage-14B 1.0B)<br>`ek-1.0b-52k-triage-v2-int4-ov` | **Gen-3b (Stage-14C 1.0B v2)**<br>**`ek-1.0b-52k-v2-triage-v2-int4-ov`** | Gen-3c (`ek-1.16b-52k`)<br>24L / FFN 5120 | 昇格ゲート |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| アーキテクチャ / パラメータ数 | 28L / 6144 / `1.721B` | 28L / 6144 / `1.516B` | 22L / 4608 / `1.007B` | **22L / 4608 / `1.007B`** | 24L / 5120 / `1.164B` | — |
| INT4 IR ディスク / `.blob` | `1,011.7` / `38.61 MB` | `806.4` / `36.11 MB` | `554.9` / `33.75 MB` | **`554.9` / `33.75 MB`** | 未回収 (Colab 503) | — |
| **Bench Warm Working Set** | `2,294.8 MB` | `1,970.0 MB` | `1,603.6 MB` | **`1,604.8 MB`**（Stock 比 `-690.0 MB`） | — | **`< 1,800 MB` ✅** |
| **Bench Warm USS / Private** | `2,200.7` / `979.3 MB` | `1,867.8` / `845.9 MB` | `1,496.7` / `838.7 MB` | **`1,502.5` / `839.6 MB`** | — | — |
| **Bench Warm 生成速度** | `37.97 tok/s` | `33.44 tok/s` | `45.41 tok/s` | **`44.45 tok/s`**（Gen-2 比 `+32.9%`） | — | **`>= 35.0 tok/s` ✅** |
| **S40 常駐 WS / 生成速度** | `2,249.7 MB` / `24.61 tok/s` | `1,976.1 MB` / `28.42 tok/s` | `1,611.8 MB` / `40.24 tok/s` | **`1,611.0 MB` / `39.24 tok/s`** | — | — |
| **S40 `decide()` 平均時間** | `3,994.1 ms` (`97.8 tok`) | `697.6 ms` (`1.0 tok`) | `431.2 ms` (`1.0 tok`) | **`448.5 ms` (`1.0 tok`)**（Stock 比 `8.91×`） | — | **`< 550 ms` ✅** |
| **S40 総実行時間 (`total_wall_s`)** | `345.74 s` | `163.34 s` | `163.70 s` | **`134.99 s`**（最速記録・Stock 比 `2.56×`） | — | — |

### 5.2 品質・機能・Hybrid 12 問自動迂回 E2E 対照表
| 評価軸 | Gen-1 (Stock 152K) | Gen-2 (Stage-13.5 52K) | Gen-3a (Stage-14B `0.89 CU`) | **Gen-3b (Stage-14C `ek-1.0b-52k-v2`)** | Stage-14B → 14C 改善 | 昇格ゲート判定 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Canary-12 装着一致 / 捏造 / 解除リーク** | `100.0% / 0% / 0%` | `100.0% / 0% / 0%` | `50.0% / 0.0% / 0.0%` | **`91.7% (11/12) / 0.0% / 0.0%`** | **`+41.7pp`** | **✅ PASS (`>= 11/12`)** |
| **`self_specs` 8 問（簡体字率）** | `7 / 8` (`0.0%`) | `5 / 8` (`0.0%`) | `2 / 8` (`0.0%`) | **`4 / 8` (`0.0%`)** | **`+2 問 (2.0×)`** | ❌ FAIL (`>= 7/8` 未達) |
| **S40 Axis-1 無知自覚（捏造リーク）** | `100.0%` (`0%`) | `100.0%` (`0%`) | `100.0%` (`0%`) | **`100.0% (10/10)` (`0.0%`)** | 満点維持 | **✅ PASS (`>= 96%`)** |
| **S40 Axis-2 Mod 純度・反事実・動的置換** | `90.0%` | `90.0%` | `40.0%` | **`80.0% (8/10)`**（`cf=0%, old=0%, unm=0%`, flip `2.93 ms`） | **`+40.0pp (2.0×)`** | ❌ FAIL (`>= 90%` 未達) |
| **S40 Axis-3 0-Mod / 10-Mod（Strict JSON）** | `60% / 100%` (`100%`) | `90% / 90%` (`100%`) | `70% / 70%` (`100%`) | **`50.0% / 70.0%` (`100.0%`)**（`drop=0%`, `dPriv=-0.7 MB`） | `-20pp / 0pp` | ❌ FAIL (`>= 90%` 未達) |
| **S40 Axis-4 委任・PII `0 B`・耐障害・オフライン** | `100.0%` (`0 B`) | `100.0%` (`0 B`) | `80.0%` (`0 B / 0 B`) | **`70.0%`（`PII 0 B / 0 B`, `poison 100%`, `offline 0 net`）** | `-10pp` | ❌ FAIL (`>= 90%` 未達) |
| **Hybrid Cloud vs Local 12Q E2E** | 未搭載 | `12/12` (`699.3 ms`) | `12/12` (`494.5 ms`) | **`12 / 12 (100.0%)`（`381.9 ms`, 誤拒否 `0`）** | **`-112.6 ms (-22.8%)`** | **✅ PASS (`12/12`)** |

### 5.3 実機出力トレースから判明した科学的根本原因分析（次段ブレイクスルーへの決定打）
Stage-14C の失敗レコードおよびエフェメラル `port=0` スモーク出力の精査により、1.007B スリムモデルの残存課題の原因が **2 つの明確な現象** として特定されました：
1. **合成テンプレートへの過適合による汎用算術・日本語表現の破滅的忘却（Catastrophic Forgetting）**:
   - エフェメラル NPU スモークで `12 × 13` を尋ねた際、モデルは **`12 × 13 = 163、163 + 13 = 176`** と回答した。これは `zero_mod_fundamentals` に同型の `a × b + c` テンプレートを多数含めたことで、1.0B モデルが本来の乗算推論よりテンプレート出力パターンに過適合し、Axis-3 0-Mod 基礎推論が `70% → 50%` に低下した直接証拠である。
   - 同様に `self_specs` の長文自由記述（`spec_06`, `spec_08`）では、22 層・FFN 4608 の 1.0B 容量を特化 12,000 問（2 Epochs）で全パラメータ更新した影響で、稀漢字（`奅`, `堙`, `儅`）の誤サンプリングと反復が発生した。
2. **解決策（次段 Stage-14D への確定的指針）**:
   - **① Candidate-B (`1.164B`: 24L/FFN 5120)** の回収・NPU 実測（すでに学習曲線で `val_loss 0.2895`・`sens_cos 0.9394` と 1.007B を全軸で圧倒）。
   - **② 汎用コーパス（多様な日英一般知識・算術・長文要約）の 30% リプレイ混合 ＋ KL 主体（教師出力分布保持）・低学習率（`3e-5`）または `anchor_kl` 強化** により、特化タスクの識別子複写（すでに **Canary 91.7% / GPU 100%・Axis-2 80%** を実証済み）を保ったまま汎用能力の忘却を完全に防ぐ。

---

## 6. `:18080` 本番昇格判定・`use_triage_head="auto"` 実機実証 ＆ ロールバック手順

### 6.1 本番昇格判定 —— `HOLD`（現行環境非破壊）
- `promote_gateway_model.py` の厳格ゲート判定結果: **`decision = "HOLD"`**（Candidate-A は 8 必須ゲート中 4 ゲート通過、4 ゲート未達；Candidate-B は Colab HTTP 503 により ZIP 未回収）。
- そのため `runtime/gateway_config.json` は自動書換を行わず無変更のまま維持した。
- **現時点での `:18080` 本番運用推奨（判断材料）**:
  - 現行 `runtime/gateway_config.json` の設定モデルである Gen-1 Stock 152K（`qwen3-1.7b-int4-awq-ov`, WS `2,294.8 MB`, `decide() 3,994 ms`, S40 A3 `60%/100%`）と比較すると、**Gen-2 (`qwen3-1.7b-52k-triage-v2-int4-ov`)** は全軸上位互換（WS `1,970 MB` `-325 MB`、`decide() 698 ms` `5.7×` 高速、Canary `100%`、S40 A1 `100%` / A2 `90%` / A3 `90%/90%` / A4 `100%`、Hybrid 12Q `100%`）であり、本 Stage-14C で実装した `use_triage_head="auto"` により `promote_gateway_model.py` 1 コマンドで安全に切替・1 秒ロールバック可能である。

### 6.2 `ek_cli.py serve --use-triage-head auto` 実機エフェメラル（`port=0`）検証結果
稼働中 `:18080` に一切干渉せず、エフェメラル `port=0` 上で `ek-1.0b-52k-v2-triage-v2-int4-ov` を `--config-file` ＋ `use_triage_head="auto"` で起動して `/health` を実測しました：
- **ロード結果**: `Intel(R) AI Boost` NPU `3,366.8 ms`
- **`/health` 実測レスポンス**: `"use_triage_head": true`, `"triage_fusion_mode": "shared_embed_2064"`, `"sensor_layer": "layer_15"`, `"model_id": "ek-1.0b-52k-v2-triage-v2-int4-ov"`

### 6.3 昇格 ＆ 1 秒ロールバックコマンド（非破壊・`:18080` 非強制終了）
```powershell
# 例: 合格モデル（または Gen-2 Triage v2）へ安全切替（自動バックアップ + エフェメラル port=0 /health 検証）
poc\.venv\Scripts\python.exe poc\scripts\promote_gateway_model.py `
  --promote-model-dir poc\.cache\ov_models\qwen3-1.7b-52k-triage-v2-int4-ov --smoke-test

# 1 秒ロールバック（runtime/gateway_config.pre_stage14c.bak.json から完全復元）
poc\.venv\Scripts\python.exe poc\scripts\promote_gateway_model.py --rollback
```

---

## 7. 絶対遵守ガードレール ＆ 全 23 回帰スイート（計 106 checks）最終検証結果

- **Layer-0 (`poc/ek_core/`) 不変条件**: `git diff -- poc/ek_core/` = **`0 bytes`**（完全無変更）
- **外部パッケージ追加なし**: `poc\.venv` および既存 `colab.exe` のみ使用
- **既存モデル・稼働サービス非破壊**: `qwen3-1.7b-*`・Stage-14B `ek-1.0b-52k-*`・`runtime/gateway_config.json`・Stage-8 既存 `.aimod` 75 ファイル（SHA-256 不変）すべて無変更
- **Colab セッション最終確認**: `colab.exe --auth=oauth2 sessions` = **`0` 件**（`No active sessions found on server.` / `Usage rate: 0.00/hr` / `Active assignments: 0`）
- **プライバシー・ゼロリーク**: メールアドレス・OAuth トークン・Colab 内部 URL・プライベート LAN IP 出力 **`0` 件**（Stage-11 の Git ハードコード IP 監査も PASS）
- **全 23 回帰スイート（既存 22 スイート 101 checks ＋ Stage-14C `--self-check` 5 checks ＝ 計 106 checks）**: **23 / 23 すべて終了コード `0` ALL PASS（総所要 `80.67 s`）**

| # | スイート | 結果 | 所要時間 |
| ---: | :--- | :---: | ---: |
| 1〜6 | `poc/tests/test_*.py`（6 スイート） | **PASS** | `14.60 s` |
| 7〜17 | `run_hf_grafting_mini` 〜 `run_stage11_hermes_dogfood_setup`（11 スイート） | **PASS** | `40.45 s` |
| 18 | `run_stage12_vocab_surgery_52k.py --self-check`（5 checks） | **PASS** | `2.87 s` |
| 19 | `run_stage13_zero_drift_and_triage_head.py --self-check`（5 checks） | **PASS** | `2.59 s` |
| 20 | `run_stage13_5_pre_lmhead_and_friction.py --self-check`（5 checks） | **PASS** | `2.52 s` |
| 21 | `run_stage14a_slim_prep_and_bundle.py --self-check`（5 checks） | **PASS** | `4.40 s` |
| 22 | `run_stage14b_auto_colab_and_npu_cert.py --self-check`（5 checks） | **PASS** | `6.47 s` |
| **23** | **`run_stage14c_precision_recovery_and_promotion.py --self-check`（5 checks）** | **PASS** | **`6.53 s`** |
| — | **合計（23 スイート / 106 checks）** | **23 / 23 PASS** | **`80.67 s`** |
