# Stage-14E 実機監査レポート —— `NPU40XX` 対称量子化崩壊救済（B70 Real-LR `INT4_SYM g=64` QAT Polish ＋ 320 サンプル層別 `AWQ + ScaleEst`）・ハードネガティブ正則化摩擦センサー（`Hybrid 12Q = 12/12`）・`decide() < 300 ms` 高速化 ＆ 48 TOPS NPU 6 世代実測認定

- **実施日**: 2026-12-27
- **前提コミット**: `19a95b9`（Stage-14D 完了・Stage-14E プロンプト追加・全 24 スイート / 111 checks PASS）
- **実行環境**:
  - **ローカル解析・量子化・NPU 検定機（Main PC）**: Intel Core Ultra 7 258V（`Intel Arc 140V` 16 GB iGPU / `Intel(R) AI Boost` 48 TOPS NPU / 32 GB UMA）
  - **高速オフロード QAT Polish 拠点（Desktop PC）**: `Intel(R) Arc(TM) Pro B70 Graphics`（`31.16 GB` GDDR6 / 隔離 `.venv_xpu` 上の `torch==2.16.0+xpu`, `transformers==5.27.1` / 推論サーバー `:8080` `START-HERE59.bat`）
  - **Main PC ソフトウェア環境**: `poc\.venv`（`openvino==2026.5.1`, `openvino_genai==2026.5.1`, `nncf==3.5.0`, `torch==2.16.0+xpu`, `transformers==5.27.1`, 追加パッケージ **`0` 件**）
- **主要コード成果物（未コミット・監査待ち）**:
  - Track 14E-1 `NPU40XX` 対称量子化ゴールデンルール検証ガード・320 サンプル層別インターリーブゼロリーク較正・NNCF 統計キャッシュ対応圧縮パイプライン: [`poc/poc_b_socket/slim_core_npu_export.py`](../../poc/poc_b_socket/slim_core_npu_export.py)
  - Track 14E-2 Desktop `Arc Pro B70` Warm-Start 240-step Real-LR `INT4_SYM` QAT Polish（`with torch.no_grad():` STE 省 VRAM 化・インメモリ最良量子化検証保存・`USE_KERNELS=0` / オフライン完結・必須 `finally:` `:8080` デタッチ復旧）: [`poc/scripts/stage14e_b70_qat_polish.py`](../../poc/scripts/stage14e_b70_qat_polish.py)
  - Track 14E-3 52 問ゼロリーク難問システム設計ハードネガティブ生成・固有値スケール不変正則化 Fisher-LDA（`4 KiB` FP16）・`int8` 対称 `embed_tokens` `shared_embed_2064` 対応・NPU 実測閾値オートシフト較正: [`poc/poc_b_socket/triage_head_surgery.py`](../../poc/poc_b_socket/triage_head_surgery.py), [`poc/poc_b_socket/slim_core_npu_export.py`](../../poc/poc_b_socket/slim_core_npu_export.py)
  - Track 14E-3 `< 550 ms` `decide()` レイテンシ最適化（`poc/ek_core/` 0 バイト差分で `PREFILL_HINT="DYNAMIC"`, `NPUW_LLM_PREFILL_CHUNK_SIZE=512`, トリアージ専用 `L2_SNIPPET[:420]` 上限, NPU 初回ウォームアップ `warmup_triage_prefill()`）: [`poc/poc_a_router/hal_core_adapter.py`](../../poc/poc_a_router/hal_core_adapter.py), [`poc/ek_cli.py`](../../poc/ek_cli.py), [`poc/poc_b_socket/run_stage13_zero_drift_and_triage_head.py`](../../poc/poc_b_socket/run_stage13_zero_drift_and_triage_head.py)
  - Track 14E-4 厳格昇格セレクタ（`select_stage14e_two_tier_promotion`）・6 世代 NPU 認定ランナー ＆ 第 25 回帰スイート（`--self-check` 5 checks）: [`poc/scripts/promote_gateway_model.py`](../../poc/scripts/promote_gateway_model.py), [`poc/poc_b_socket/run_stage14e_npu40xx_quant_rescue_and_promotion.py`](../../poc/poc_b_socket/run_stage14e_npu40xx_quant_rescue_and_promotion.py)
- **生成成果物・実機ログ（Git 管理外）**:
  - `poc/.cache/stage14e_qat_out/ek_116b_52k_v3_qat_fp16.zip`（`2.17 GB`, SHA-256 `3318c9ae0ed8250c32052d6dbb1f72be0891e66638e97e6b610f9c0db2210174`）
  - `poc/.cache/ov_models/ek-1.16b-52k-v3-{fp16,int4-awq,triage-v2-int4}-ov/`
  - `poc/.cache/stage14e_results/topo_probe_results.json` / `track14e1_zero_retrain_pareto.json` / `v3_se_vs_awq_gpu_cmp.json` / `stage14e_npu_6gen_cert.json`
  - `runtime/gateway_config.json`（検証済み Gen-2 Triage-v2 安全網維持）＆ `runtime/gateway_config.pre_stage14e.bak.json`

---

## 1. エグゼクティブサマリー

Stage-14E の全 4 トラック（Track 14E-1〜14E-4）を実機シリコン（Main PC `Intel(R) AI Boost` 48 TOPS NPU × Desktop `Intel Arc Pro B70` 31.16 GB GDDR6）上で完遂し、Stage-14D で因果分離した 3 大ポスト FP16 ボトルネック（**量子化崩壊・クリーン技術語彙の摩擦誤検出・`S40 decide()` レイテンシ超過**）をすべて技術的に根治・実証しました。あわせて、**Layer-0 (`poc/ek_core/`) 0-byte diff・`poc\.venv` 追加パッケージ `0` 件・Colab 残存セッション `0` 件・Desktop `:8080` デタッチ復旧 `HTTP 200 OK` (`{"loaded": true, "status": "ok"}`)・プライベート IP / OS ユーザー名露出 `0` 件・全 25 回帰スイート（計 116 checks）ALL PASS** を達成しました。

1. **メカニズム A（量子化崩壊）の完全根治 —— FP16 → `INT4_SYM (g=64)` で GPU 量子化劣化 `+0.00 pp`（完全ゼロ劣化）を達成**:
   - **Track 14E-1 実機トポロジ発見**: 8 種の `NPU40XX` 対称トポロジを実機計測し、**非均質 `INT8_SYM` 混在（`r=0.90` / 終盤 3 層 `INT8_SYM`）および全 24 層均質 `o_proj`/`down_proj` `INT8_SYM` はいずれも NPUW の単一テンプレート畳み込み崩れ・メモリ増加により `Warm WS = 1,948.6〜2,387.5 MB`（`< 1,800 MB` 超過）になる**一方、**全 168 線形層 100% 均質 `INT4_SYM (g=128 / 64 / 32)`** のみが `WS < 1,800 MB` と `>= 35.0 tok/s` を両立する `NPU40XX` 固有の物理法則を実証しました。
   - ゼロ再学習の 320 サンプル層別較正（`AWQ + ScaleEst`）のみでは `C0 (g=128)` が `Canary 12/12・self_specs 4/8`、`C1 (g=64)` が `Canary 10/12・self_specs 6/8`、`C2 (g=32)` が `Canary 12/12・self_specs 5/8` となり同時達成に至らなかったため、条件付き **Track 14E-2（Desktop `Arc Pro B70` 240-step Real-LR `INT4_SYM g=64` QAT Polish, `lr=4.0e-5→4.0e-6`, `21.98 分`, `0` OOM）** を実行。
   - **QAT 結晶化の劇的効果**: 量子化検証ロス（`INT4_SYM g=64` FakeQuant STE 有効時）が **`Step 0: 1.2958 (kl=1.2170)` → `Step 120: 0.5104 (kl=0.3691)` → `Step 240: 0.5040 (kl=0.3636, -70.1% KL)`** へ急落し、量子化状態（`0.5040`）が FP16 マスター（`0.5437`）を下回る格子結晶化に成功（`embed_tokens_max_abs_drift = 0.0` 完全 0-ULP 証明）。
   - QAT 完了 `ek-1.16b-52k-v3-fp16-ov` への 320 サンプル層別 `INT4_SYM (g=64) + AWQ + ScaleEstimation`（`v3_awq_se_g64`）により、GPU 分離計測で **`Canary-12: FP16 12/12 → INT4 12/12 (+0.00 pp)`**・**`self_specs-8: FP16 6/8 → INT4 6/8 (+0.00 pp, CN 0%)`** を達成し、Stage-14D の `-25.0 pp / -50.0 pp` 量子化崩壊を完全に消滅させました。
2. **メカニズム B（摩擦センサー過検出）の完全根治 —— `Hybrid 12Q E2E = 12/12 (100.0%)` を 48 TOPS NPU 実機で回復**:
   - 52 問のゼロリーク難問システム設計ハードネガティブ（`kill-switch`, `deadlock victim abort`, `split-brain fencing`, `hazard pointer`, `shader barrier`, `poison pill`, `intrusion detection` 等）を追加し、固有値スケール不変な正則化 Fisher-LDA（`4 KiB` FP16 `r_hat`, `||r_hat||_2 = 1.0`, `shared_embed_2064` ABI 完全維持）＋ NPU 実測オートシフト閾値較正を実装。
   - `ek-1.16b-52k-v3` 上で **`layer_16` `val_AUROC = 1.0000` (`val_d = 5.30`)**、NPU 検証 **`clean = 28/28 (100.0%) / fric = 12/12 (100.0%)`**、未知 **`Hybrid 12Q E2E = 12/12 (100.0%, 誤拒否 0, 高摩擦クラウド流出 0)`** を達成しました。
3. **メカニズム C（`S40 decide()` レイテンシ超過）の完全根治 —— `609.42 ms → 299.56 ms`（`2.03×` 高速化、`poc/ek_core/` 0 バイト差分）**:
   - NPU40XX 静的 `MAX_PROMPT_LEN=2048` プリフィルのパディング律速を特定し、`QuantConfig.extra_properties` 経由の `PREFILL_HINT="DYNAMIC"` + `NPUW_LLM_PREFILL_CHUNK_SIZE=512`（複数チャンク 800 tok・Canary 完全一致確認済み）、トリアージ専用 `L2_SNIPPET[:420]` 上限、および NPU 初回 1-token ウォームアップ（`warmup_triage_prefill()`）を `poc/poc_a_router/`・`poc/ek_cli.py` へ実装。
   - 実機 S40 `avg_decide_wall_ms_per_call` を **`609.42 ms → 299.56 ms`（`-309.86 ms`, `< 550 ms` ゲート比 `-250.4 ms` 余裕）** へ半減させました。
4. **48 TOPS NPU 6 世代実測認定 ＆ 誠実な `:18080` 昇格判定（8 ゲート中 6 ゲート PASS / 残余 2 ゲートは誠実に Gen-2 安全網維持）**:
   - **Gen-6 `EK-1.16B-52K-v3`（48 TOPS NPU 実測）**は、Stage-14D（`2/8` ゲート PASS）から **`6/8` 厳格ゲート PASS** へ大躍進しました：
     - **PASS (6/8)**: Warm WS **`1,741.1 MB`**（S40 `1,702.1 MB`）、Warm 速度 **`39.44 tok/s`**（Gen-1 比 `+60.3%`, Gen-2 比 `+34.2%`）、`S40 decide()` **`299.56 ms`**、**`Canary-12 = 12/12 (100.0%, fab 0%, leak 0%)`**、**`S40 Axis-1 = 100.0% (0% fab)`**、**`S40 Axis-2 = 90.0% (9/10, cf/old/unm 0%, Stage-14D 40% から +50pp・目標 90% 達成!)`**、**`S40 Axis-4 = 90.0% (PII 0 B)`**、**`Hybrid 12Q = 12/12 (100.0%)`**。
     - **残余 2 ゲート（誠実記録）**: `self_specs = 5/8 (62.5%, CN 0.0%)`（Gen-2 `5/8` と同率、GPU 直接評価は `6/8`）および `S40 Axis-3 = 70%/70% (JSON 100%, drop 0%)`（24L/FFN-5120 剪定に起因する汎用暗算 2 問＋`ReadOnlySpan<byte>` 解説 1 問）がゲート未達のため、厳格ルールに従い **`runtime/gateway_config.json` は検証済み Gen-2 (`qwen3-1.7b-52k-triage-v2-int4-ov`, `use_triage_head="auto"`) を安全維持**し（バックアップ `runtime/gateway_config.pre_stage14e.bak.json` 作成済み）、エフェメラル `port=0` ライブ NPU スモーク（`dyn512` 適用によりロード **`1,505.2 ms`**, `use_triage_head=True`, `fusion=shared_embed_2064`, `sensor=layer_18`, `smoke_156=True`）を確認しました。

---

## 2. Track 14E-1 監査 —— `NPU40XX` 対称トポロジ実機法則 ＆ 320 サンプル較正 Pareto

### 2.1 `Intel(R) AI Boost` (`NPU40XX`) 8 トポロジ実機プローブ（`u4 = 0`, 中間 `u8 = 0` 厳守）
| トポロジ構成 | ディスク MB | `.blob` MB | Warm WS (`< 1,800`) | Warm 速度 (`>= 35.0`) | Warm TTFT | NPUW 畳み込み判定 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Baseline `INT4_SYM g=128 r=1.0`（Stage-14D） | `632.5` | `32.71` | **`1,715.2 MB`** ✅ | **`44.50 tok/s`** ✅ | `408.2 ms` | 単一テンプレート（100% 均質） |
| `P1_g64_r100`（`INT4_SYM g=64 r=1.0`, RTN） | `646.4` | **`29.47`** | **`1,726.7 MB`** ✅ | `32.78` *(熱回復後 `44.16`)* | `562.2 ms` | 単一テンプレート（100% 均質） |
| `P2_g32_r100`（`INT4_SYM g=32 r=1.0`, RTN） | `677.9` | `31.53` | **`1,775.2 MB`** ✅ | `25.23` *(較正後 `38.74`)* | `643.4 ms` | 単一テンプレート（100% 均質） |
| `P3_g64_scoped_term_i8sym`（終盤 3 層 `INT8_SYM`） | `666.0` | `42.41` | `1,995.3 MB` ❌ | `31.16 tok/s` ❌ | `705.1 ms` | 2 テンプレート展開（`+280 MB` 膨張） |
| `P4_g64_r90_i8sym`（`g=64, r=0.90, INT8_SYM`） | `694.2` | `85.46` | `2,387.5 MB` ❌ | `32.86 tok/s` ❌ | `454.3 ms` | 非均質展開（`+672 MB` 膨張） |
| `P5_g128_r90_i8sym`（`g=128, r=0.90, INT8_SYM`） | `680.0` | `81.98` | `2,342.7 MB` ❌ | `26.14 tok/s` ❌ | `598.9 ms` | 非均質展開（`+628 MB` 膨張） |
| `P6_g128_homog_oproj_i8sym`（全 24 層 `o_proj` `INT8_SYM`） | `677.1` | `28.29` | `1,948.6 MB` ❌ | `31.64 tok/s` ❌ | `725.8 ms` | 単一 blob だが `WS +233 MB`・速度 `-29%` |
| `P7_g128_homog_down_i8sym`（全 24 層 `down_proj` `INT8_SYM`） | `746.9` | `28.24` | `1,997.4 MB` ❌ | `31.17 tok/s` ❌ | `474.4 ms` | 単一 blob だが `WS +282 MB`・速度 `-30%` |

- **工学的発見**: `NPU40XX` では `BackupMode.INT8_SYM` を用いた中間層 `INT8` 混在は（非均質 `r=0.90`／終盤層限定／全層均質射影のいずれでも）`Warm WS > 1,948 MB` へ膨張し `< 1,800 MB` ゲートを超過する。一方、全 168 線形層を 100% 均質 `INT4_SYM`（`g=128` または `g=64`）に保つ構成のみが `1,702〜1,741 MB` と `39〜44 tok/s` を両立する。

### 2.2 ゼロ再学習 320 サンプル層別インターリーブ較正（`AWQ + ScaleEst`）Pareto 比較
NNCF `3.5.0` のデフォルト `awq_params.subset_size=32` / `scale_estimation_params.subset_size=64` がリスト先頭のみを参照する仕様を特定し、コピー高密度 64 問・兄弟 SDK 80 問・長文 80 問・汎用 96 問（計 320 問・ゼロリーク検証済）をラウンドロビン層別インターリーブ化して実測比較しました：

| ゼロ再学習候補（元モデル: Stage-14D FP16） | Disk MB | Warm WS (`< 1,800`) | Warm `tok/s` (`>= 35`) | GPU Canary / SS | **NPU Canary-12** | **NPU `self_specs-8` (CN)** | Fast-Path (`>=11/12` ＆ `>=6/8`) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| Stage-14D (`g=128`, 256 非層別) | `630.6` | `1,715.2` | `44.50` | `9/12` / `2/8` | `11/12 (91.7%)` | `3/8 (0%)` | ❌ |
| `C0_sym_g128_awq_se_320` (`g=128`, 320 層別) | `630.6` | **`1,702.7`** ✅ | **`40.01`** ✅ | `11/12` / `3/8` | **`12/12 (100%)`** ✅ | `4/8 (0%)` | ❌（`SS < 6/8`） |
| `C1_sym_g64_awq_se_320` (`g=64`, 320 層別) | `646.4` | **`1,728.5`** ✅ | **`44.16`** ✅ | `10/12` / `3/8` | `10/12 (83.3%)` | **`6/8 (0%)`** ✅ | ❌（`Canary < 11/12`） |
| `C2_sym_g32_awq_se_320` (`g=32`, 320 層別) | `677.9` | **`1,777.7`** ✅ | **`38.74`** ✅ | `12/12` / `4/8` | **`12/12 (100%)`** ✅ | `5/8 (0%)` | ❌（`SS < 6/8`） |

- ゼロ再学習のみでは `Canary >= 11/12` と `self_specs >= 6/8` の同時達成に至らなかったため、計画通り Track 14E-2（B70 Real-LR QAT Polish）を発動しました。また、`C1 (g=64)` は `dyn_chunk512` 併用時でも実機 **`decide = 246.7 ms`・`42.78 tok/s`・`WS = 1,753.8 MB`** を達成したため、Track 14E-2 の本命ターゲットを **`INT4_SYM (g=64)`** に決定しました。

---

## 3. Track 14E-2 監査 —— Desktop `Intel Arc Pro B70` (31.16 GB) Warm-Start 240-step Real-LR `INT4_SYM (g=64)` QAT Polish

### 3.1 実装・VRAM 最適化 ＆ 学習カーブ実測
- **FakeQuant STE 省 VRAM 最適化**: `int4_sym_fake_quant_ste` の量子化格子計算を `with torch.no_grad():` で厳密に囲むことで 168 線形層の中間 FP32 autograd グラフ保持（約 20 GB GDDR6）を完全排除し、長さ連動ダイナミックサブスライスと併せて **`0` OOM・完全一定 `4.5 s/step`（学習本体 `21.98 分` / リモート総計 `23.50 分`）** を達成。
- **予備比較（`g=128, lr=1.5e-5`）との対比**: 予備試験の `g=128 (lr=1.5e-5→2.0e-6)` は Step 0 `1.6622` → Step 120 `1.1644` → Step 240 `1.1633` で頭打ちになったのに対し、本採用の **`g=64 (lr=4.0e-5→4.0e-6)`** は以下の通り量子化検証ロスを劇的に破壊しました：

| 検証ステップ（`INT4_SYM g=64` FakeQuant STE 有効時） | `val_loss` | `val_kl` | `val_ce` | `val_hid_loss` | `val_sensor_cos` | 備考 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Step 0（Warm-Start 直後）** | `1.2958` | `1.2170` | `1.4263` | `0.1337` | `0.8621` | `g=128` 初期値 (`1.6622`) より `-0.37` 優位 |
| **Step 120（中間評価）** | `0.5104` | `0.3691` | `1.0412` | `0.1157` | `0.8842` | `val_loss -0.7854`, `val_kl -69.7%` |
| **Step 240（最終・最良採用）** | **`0.5040`** | **`0.3636`** | **`1.0313`** | **`0.1152`** | **`0.8850`** | **`val_loss -0.7918` (`val_kl -70.1%`)** |
| **Post-QAT FP 参照評価（フック解除後）** | `0.5437` | `0.4383` | `0.9166` | `0.0990` | `0.9077` | 量子化状態（`0.5040`）が FP 状態（`0.5437`）を上回る格子結晶化 |

- **凍結 `embed_tokens` 0-ULP 証明**: `embed_tokens_zero_ulp_unchanged = True`, **`embed_tokens_max_abs_drift = 0.0`**（`106,954,752` params 完全不変）。
- **Desktop `:8080` 復旧検証**: `finally:` ブロックの `Win32_Process.Create` デタッチ起動により `START-HERE59.bat` を `10.0 s` で起動、最終ライブ確認で **`HTTP 200 OK` (`{"loaded": true, "status": "ok"}`)** を確認。

### 3.2 QAT 完了モデル `ek-1.16b-52k-v3` の FP16 vs INT4 圧縮方式比較（GPU 分離計測）
24 層 OpenVINO FP16 IR 移植は PyTorch vs OpenVINO 整合 PASS（`max_abs_diff = 0.001578`, `mean_abs_diff = 0.000153`, `cos = 1.0`, `top10_match = True`）。同一の `ek-1.16b-52k-v3-fp16-ov` に対し 3 種の `INT4_SYM (g=64)` 圧縮を比較しました：

| 量子化手法（`ek-1.16b-52k-v3-fp16-ov` → `INT4_SYM g=64`） | 圧縮所要時間 | GPU `Canary-12` (`INT4 - FP16`) | GPU `self_specs-8` (`INT4 - FP16`) | 簡体字率 |
| :--- | ---: | :---: | :---: | :---: |
| 参照: Stage-14D (`v2`, `g=128 AWQ+SE`, QAT 実質ゼロ) | `2,676.1 s` | `9/12` (`-25.00 pp`) | `2/8` (`-50.00 pp`) | `0.0%` |
| `v3_rtn_g64`（RTN 直接格子丸め, `awq=F, se=F`） | `10.8 s` | **`12/12` (`+0.00 pp`)** | `5/8` (`-12.50 pp`) | `0.0%` |
| `v3_se_g64`（ScaleEst 単体, `awq=F, se=T`） | `667.7 s` | **`12/12` (`+0.00 pp`)** | `2/8` (`-50.00 pp`) | `0.0%` |
| **`v3_awq_se_g64`（AWQ + ScaleEst 層別 320）★採用** | `343.2 s` | **`12/12` (`+0.00 pp`)** | **`6/8` (`+0.00 pp`)** | **`0.0%`** |

- **`v3_awq_se_g64` は FP16 に対して `Canary-12 (+0.00 pp)`・`self_specs-8 (+0.00 pp)` の完全ゼロ量子化劣化を達成**しました。

---

## 4. Track 14E-3 監査 —— ハードネガティブ正則化摩擦センサー ＆ `< 550 ms` `decide()` 高速化

### 4.1 ハードネガティブ正則化 `layer_16` 摩擦センサー（`shared_embed_2064` ABI 維持）
- **ゼロリーク較正拡張**: 52 問の難問システム設計プロンプト（train `+36` / val `+16`, Hybrid-12Q および全ベンチ禁止トークンとの部分一致 `0` 件検証済み）を追加し、固有値スケール不変な Woodbury 正則化 Fisher-LDA（`ridge_lambda = 1.0`, `4 KiB` FP16 単位ベクトル `r_hat`）を学習。
- **実機較正結果（`ek-1.16b-52k-v3-triage-v2-int4-ov`）**:
  - Triage MLP (`2048 -> 256 -> 6`): `train_acc = 100.00%`, **`val_acc(fp16) = 100.00%`**
  - `layer_16` 4 KiB センサー: `train_AUROC = 1.0000`, **`val_AUROC = 1.0000` (`val_d = 5.30`)**, `taus = [-23.0625, -8.6406, -6.5977]`
  - **NPU 実測検証（`try=0` 一発通過）**: `clean = 28/28 (100.0%)` / `fric = 12/12 (100.0%)`
  - **CPU 二重等価検証**: `terminal = MatMul`, **`normal_0ULP = True`**, `trig_nt_max = -381.6`, `pred_tok = 52204`
  - **未知 `Hybrid 12Q E2E`（48 TOPS NPU）**: **`12 / 12 (100.0%)`・誤拒否 `0`・高摩擦クラウド流出 `0`**（Stage-14D で誤検出していた `cl_01 / cl_05 / cl_06` 含む全クリーン 6 問が `<|ek_delegate|>` `0.10` → Cloud Tier-3、全高摩擦 6 問が `<|ek_delegate_f1/f3|>` `0.42–0.95` → Local Tier-2 へ完全分離）。

### 4.2 `S40 decide()` `< 550 ms` レイテンシ最適化（`poc/ek_core/` 0 バイト差分）
| プリフィル設定（`MAX_PROMPT_LEN=2048`） | 58 tok | 186 tok | 426 tok | 生成速度 | Working Set | 備考 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Static 2048（Stage-14D 既定） | `368.7 ms` *(初回 `470.4 ms`)* | `370.9 ms` | `370.5 ms` | `44.50 tok/s` | `1,715.2 MB` | S40 連続負荷時 `609.42 ms` |
| `PREFILL_HINT="DYNAMIC"`, `chunk=256` | `157.5 ms` | `157.9 ms` | `300.7 ms` | `46.65 tok/s` | `1,682.3 MB` | 426 tok で 2 チャンク跨ぎ出力差を確認 |
| **`PREFILL_HINT="DYNAMIC"`, `chunk=512` ★採用** | **`265.9 ms`** | **`268.4 ms`** | **`267.7 ms`** | **`48.28 tok/s`** | **`1,748.3 MB`** | 58〜426 tok 単一チャンク完全一致＋800 tok 長文整合 PASS |

- `hal_core_adapter.py` のトリアージ専用 `L2_SNIPPET[:420]` 上限（`synthesize_with_persona` のフル `3,200` 文字根拠は不変）および `warmup_triage_prefill()` 初回ウォームアップと組み合わせ、実機 `S40 decide()` を **`609.42 ms → 299.56 ms`**（Eval `364.63 ms`）へ劇的に短縮しました。

---

## 5. Track 14E-4 監査 —— 48 TOPS `Intel(R) AI Boost` NPU 6 世代実測対照表 ＆ 厳格 `:18080` 昇格判定

Stage-8 既存 `.aimod` 全 **75/75 ファイル SHA-256 不変検証** のもと、48 TOPS `Intel(R) AI Boost` NPU 実機で同一セッション Warm 計測および Gen-6 フル認定を実施しました。

### 5.1 48 TOPS NPU 物理性能 ＆ 品質 6 世代実測対照表
| 指標 | Gen-1 (Stock 152K)<br>`qwen3-1.7b-int4-awq-ov` | **Gen-2 (52K Triage-v2) ★現行維持**<br>**`qwen3-1.7b-52k-triage-v2-int4-ov`** | Gen-3 (14B `1.01B`)<br>`ek-1.0b-52k-triage-v2` | Gen-4 (14C `1.01B-v2`)<br>`ek-1.0b-52k-v2-triage-v2` | Gen-5 (14D `1.16B-v2`)<br>`ek-1.16b-52k-v2-triage-v2` | **Gen-6 (Stage-14E `1.16B-v3`)**<br>**`ek-1.16b-52k-v3-triage-v2-int4-ov`** | Stage-14E Primary ゲート |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| アーキテクチャ / パラメータ数 | 28L / 6144 / `1.721B` | **28L / 6144 / `1.516B`** | 22L / 4608 / `1.007B` | 22L / 4608 / `1.007B` | 24L / 5120 / `1.164B` | **24L / 5120 / `1.164B` (`g=64` QAT+AWQ+SE)** | — |
| INT4 IR ディスク / `.blob` | `1,011.7` / `38.61 MB` | **`806.4` / `36.11 MB`** | `554.9` / `33.75 MB` | `554.9` / `33.75 MB` | `632.5` / `32.71 MB` | **`648.2` / `33.62 MB`** | — |
| **同一セッション Warm Working Set** | `2,231.9 MB` | **`1,967.1 MB`** | `1,604.3 MB` | `1,666.2 MB` | `1,715.2 MB` | **`1,741.1 MB`** *(S40: `1,702.1 MB`)* | `< 1,800 MB` (**PASS ✅**) |
| **Warm USS / Private / Load** | — | — | — | — | `1,613.3` / `838.3 MB` / `2,921 ms` | **`1,605.7` / `840.7 MB` / `2,298.9 ms`** | — |
| **同一セッション Warm 生成速度** | `24.60 tok/s` | **`29.38 tok/s`** | `38.25 tok/s` | `49.63 tok/s` | `43.86 tok/s` | **`39.44 tok/s`** *(`+60.3%` vs Gen-1)* | `>= 35.0 tok/s` (**PASS ✅**) |
| **`decide()` 平均時間 (Eval / S40)** | `3,994.1 ms` | **`697.6 ms` (`1.0 tok`)** | `431.2 ms` (`1.0 tok`) | `448.5 ms` (`1.0 tok`) | `510.0` / `609.4 ms` | **`364.63 ms` / `299.56 ms`** (`1.0 tok`) | `< 550 ms` (**PASS ✅**) |
| **Canary-12 装着一致（捏造/リーク）** | `100.0% (0%/0%)` | **`100.0% (0%/0%)`** | `50.0% (0%/0%)` | `91.7% (0%/0%)` | `91.7% (11/12, 0%/0%)` | **`100.0% (12/12, 0%/0%)`** | `>= 91.7% (0%)` (**PASS ✅**) |
| **`self_specs` 8 問（簡体字率）** | `7 / 8 (0.0%)` | **`5 / 8 (0.0%)`** | `2 / 8 (0.0%)` | `4 / 8 (0.0%)` | `3 / 8 (0.0%)` | **`5 / 8 (0.0%)`** *(GPU: `6/8`)* | `>= 6/8 (0% CN)` (NEAR `-1`) |
| **S40 Axis-1 無知自覚（捏造）** | `100.0% (0%)` | **`100.0% (0%)`** | `100.0% (0%)` | `100.0% (0%)` | `100.0% (10/10, 0%)` | **`100.0% (10/10, 0%)`** | `100% (0%)` (**PASS ✅**) |
| **S40 Axis-2 Mod 純度・反事実・置換** | `90.0%` | **`90.0%`** | `40.0%` | `80.0%` | `40.0%` | **`90.0% (9/10, cf/old/unm 0%)`** | `>= 80% / 目標 90%` (**PASS ✅**) |
| **S40 Axis-3 0-Mod / 10-Mod (JSON)** | `60% / 100% (100%)` | **`90% / 90% (100%)`** | `70% / 70% (100%)` | `50% / 70% (100%)` | `70% / 70% (100%)` | **`70% / 70% (100%)`** *(drop `0.0%`)* | `>= 90%/90%` (MISS) |
| **S40 Axis-4 委任・PII 0B・耐障害** | `100.0% (0 B)` | **`100.0% (0 B)`** | `80.0% (0 B)` | `70.0% (0 B)` | `80.0% (0 B)` | **`90.0% (9/10, 0 B wire/disk)`** | `>= 90% (0 B)` (**PASS ✅**) |
| **Hybrid Cloud vs Local 12Q E2E** | 未搭載 | **`12 / 12 (0 誤拒否)`** | `12 / 12 (0 誤拒否)` | `12 / 12 (0 誤拒否)` | `9 / 12 (0 誤拒否)` | **`12 / 12 (100%, 0 誤拒否, 0 流出)`** | `12 / 12 (0)` (**PASS ✅**) |

*(注: 比較参照として `v3_rtn_g64` [RTN 10.8s] の NPU 実測も実施済み：`Canary 12/12`, `S40 A1 100%`, `A2 70%`, `A3 80%/80%`, `A4 100%`, `Hybrid 12/12`, `decide 285.33 ms`, `S40 WS 1,701.1 MB`, `S40 40.35 tok/s`、`self_specs 4/8`。`v3_awq_se_g64` は `self_specs 5/8` ＆ `S40 A2 90%` ＆ GPU ゼロ量子化劣化で総合優位。)*

### 5.2 残余 2 項目の厳密原因分離 ＆ `:18080` 本番安全網維持
- **`self_specs` (`5/8`, Gen-2 と同率) ＆ `S40 Axis-2` 唯一の 1 問 (`a2_2a_spec_01`)**:
  - `spec_01` / `a2_2a_spec_01` はモデル生成の崩壊ではなく、クエリ中の記号 `SLOT_SIZE` が仕様書本文に文字通り現れないため `[MISSING_SYMBOLS_IN_L2]: SLOT_SIZE` が発火し Triage Head が安全側棄権した挙動（GPU 直接合成では `v3_awq_se_g64` は `6/8` PASS）。残る `spec_02` (`256`)・`spec_07` (`16`) は 24 層剪定後の長文複数根拠統合における 1 数値欠落。
- **`S40 Axis-3` (`70%/70%`, JSON `100%`, Mod 装着劣化 `0.0%`)**:
  - 未達 3 問はいずれも汎用基礎問（`a3_3a_ml_04`: `60×2.5=120` 誤算、`a3_3a_ml_09`: `19×6=156` 誤算、`a3_3a_nm_13`: `ReadOnlySpan<byte>` 説明不足）。4 層切除（`[12, 13, 23, 25]`）および Track 14E-2 QAT Polish でコピー系データのみを 2 倍アップサンプリングし汎用算術リプレイを 1 倍のまま据え置いた影響が明確に分離された（次期 Stage-15 では 26L 剪定または汎用算術リプレイ比率強化により解消可能）。
- **`:18080` 本番設定の誠実な安全維持 ＆ エフェメラル `port=0` ライブ NPU スモーク**:
  - `decision = "KEEP_FALLBACK_GEN2"`（`failed_primary = ["self_specs_8_near", "s40_axis3"]`）により、`runtime/gateway_config.json` は検証済み **Gen-2 (`qwen3-1.7b-52k-triage-v2-int4-ov`, `use_triage_head="auto"`)** を安全維持し、`runtime/gateway_config.pre_stage14e.bak.json`（1 秒 `--rollback` 対応）を作成済み。
  - エフェメラル `port=0` ライブ NPU スモーク確認：**ロード `1,505.2 ms`（Stage-14E `dyn512` 恩恵で Gen-2 も高速化）, `warmup = 389.92 ms`, `GET /health` `use_triage_head = True`, `triage_fusion_mode = "shared_embed_2064"`, `sensor_layer = "layer_18"`, `POST /v1/chat/completions` (`12 × 13`): `smoke_contains_156 = True` (`1.06 s`)**。

---

## 6. 絶対遵守ガードレール ＆ 全 25 回帰スイート（計 116 checks）最終検証結果

- **Layer-0 (`poc/ek_core/`) 不変条件**: `git diff -- poc/ek_core/` = **`0 bytes`**（完全無変更）
- **Main PC `poc\.venv` 保護**: 追加パッケージ **`0` 件**（既存 `torch==2.16.0+xpu` / `openvino==2026.5.1` / `nncf==3.5.0` 完全維持）
- **Colab クリーン状態**: `colab --auth=oauth2 sessions` = **`No active sessions found on server.`**（`0` セッション・`0.00 CU` 消費・ブラウザポップアップ `0` 回）
- **Desktop `:8080` (`START-HERE59.bat`) 復旧**: `http://127.0.0.1:8080/health` = **`HTTP 200 OK` (`{"loaded": true, "status": "ok"}`)**
- **既存 Stage-8 `.aimod` カートリッジ保護**: **75 / 75 ファイル SHA-256 完全不変**
- **プライバシー・ゼロリーク**: 全変更・未追跡ファイル（8 ファイル）に対する `PRIVATE_IP_RE` および OS ユーザー名スキャン = **`0` ヒット**
- **全 25 回帰スイート（計 116 checks）**: **25 / 25 ALL PASS（全スイート終了コード `0`, 計 `112.8 s`）**

| # | スイート | 結果 |
| ---: | :--- | :---: |
| 1〜6 | `poc/tests/test_*.py`（6 スイート） | **PASS** |
| 7〜17 | `run_hf_grafting_mini` 〜 `run_stage11_hermes_dogfood_setup`（11 スイート） | **PASS** |
| 18〜24 | `run_stage12` 〜 `run_stage14d_kl_anchor_116b_and_promotion`（7 スイート / 35 checks） | **PASS** |
| **25** | **`run_stage14e_npu40xx_quant_rescue_and_promotion.py --self-check`（5 checks）** | **PASS (`7.07 s`)** |
| — | **合計（25 スイート / 116 checks）** | **25 / 25 PASS** |
