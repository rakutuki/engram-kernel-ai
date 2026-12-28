# Stage-13.5 実証監査レポート —— Pre-`lm_head` 単一 `MatMul` 融合（`< 2.0 GB` Working Set ＆ `28+ tok/s` 回復）＋ 拒否方向センサー（`4 KiB`）× `agent_card.json` ローカル自動迂回

- **実施日**: 2026-12-26
- **前提コミット**: `c14eb58`（Stage-13 完了・全 19 スイート / 86 checks PASS）
- **実機ハードウェア**: Intel Core Ultra 7 258V（`Intel(R) AI Boost` 48 TOPS NPU / `Intel Arc 140V` iGPU / 32 GB UMA）
- **ソフトウェア環境**: `poc\.venv` (`openvino==2026.5.1`, `openvino-genai`, `openvino-tokenizers`, `torch==2.16.0+xpu`, `transformers==5.15.1`)
- **生データ**:
  - `poc/.cache/stage13_5_results/stage13_5_pre_lmhead_and_friction_npu.json`
  - `poc/.cache/ov_models/qwen3-1.7b-52k-triage-v2-int4-ov/triage_v2_manifest.json`

---

## 1. エグゼクティブサマリー

Stage-13 で特定した「`lm_head` 後段 `Select` による `NPUW_LLM` 末尾スライス最適化の阻害（`+784.5 MB` Working Set 膨張・`.blob 50.15 MB`・`19.66 tok/s` 低下）」を根治し、さらに LLM 内部の拒否方向ベクトルをクラウド検閲誤爆・トークン浪費を未然に防ぐ無料センサーとして活用するため、Stage-13.5 では既存の Stage-13 学習済み 6 クラス MLP 重みを **再学習 `0 秒`** で流用し、以下 2 トラックを 48 TOPS `Intel(R) AI Boost` NPU 実機（独立クリーン OS サブプロセス・エフェメラル `port=0`・既存 Stage-8 `.aimod` 75 ファイル SHA-256 不変）で実証しました。

### 主な実証成果
1. **Track 13.5-A（Pre-`lm_head` 単一 `MatMul` 融合 `shared_embed_2064`）によるメモリ `< 2.0 GB` ＆ 高速生成の完全回復**:
   - 出力 `Result` 直前の `Select` を撤去し、共有 `embed_tokens` 定数を `[52224, 2048] → [52224, 2064]`（`129 × 16` SIMD アライン、追加ディスクわずか `+0.80 MB`、IR 全体 `806.38 MB`）へ拡張して **`Result <- MatMul(__module.lm_head/ov_ext::linear/MatMul)`** の単一終端構造を復元（[`poc/poc_b_socket/triage_head_surgery.py`](../../poc/poc_b_socket/triage_head_surgery.py)）。
   - 非トリアージ `52,215` 行の `weight[:, :2048]`・`scale`・`zero_point` は **1 bit も変更なし**。CPU 厳密 FP32 参照検証で通常入力の非トリアージ全語彙 **`max_abs_diff = 0.000000e+00`（完全 0-ULP）**・トリアージ 9 列 **`-1209.38`** マスク、トリガー入力の非トリアージ全語彙 **`-381.6 〜 -2825.5`** 厳密マスクを証明。
   - 48 TOPS NPU 実機で Stage-13 Candidate C (`Post-lm_head Select`) と比較し：
     - **NPU `.blob` 容量**: `50.15 MB` → **`36.11 MB`**（**`-14.04 MB` / `-28.00%`**）
     - **Bench Working Set / Private RAM**: `2,751.6 / 1,501.5 MB` → **`1,966.9 / 843.4 MB`**（**`-784.7 MB` / `-658.1 MB`、2 GB 切り回復**）
     - **S40 常駐 Working Set / Private / USS**: `2,760.0 / 1,540.1 / 2,664.5 MB` → **`1,976.1 / 890.4 / 1,843.0 MB`**（Working Set **`-783.9 MB` 削減・2 GB 切り**、USS **`-821.5 MB` 削減**）
     - **生成速度 (`tok/s`)**: Bench `24.88 → 27.82 tok/s`（`+11.82%`・Zero-Drift 52K `27.35` を上回る）、S40 `19.66 → 28.42 tok/s`（**`+44.56%`**）
     - **S40 全体実行時間 (`total_wall_s`)**: `345.74 s`（Baseline A）/ `291.19 s`（ZD-52K）/ `200.96 s`（Stage-13 C）→ **`163.34 s`**（**Baseline A 比 `-52.76%` / `2.12×` 高速化**）
     - **S40 品質完全維持**: `A1=100.0%`（捏造 `0.0%`）、`A2=90.0%`（反事実/旧値/解除汚染 `0.0%`）、`A3=90.0% / 90.0%`（drop `0.00%`・JSON `100.0%`）、`A4=100.0%`（PII ワイヤ/ディスク `0 B`・オフライン通信 `0`）、Canary-12 `100.0%`、`self_specs` `5/8`（簡体字 `0.0%`）。
2. **Track 13.5-B（`4 KiB` 拒否方向センサー × `agent_card.json` ローカル自動迂回）の `12 / 12 (100.0%)` 完全実証**:
   - 厳格ゼロリーク対照データセット（80 文：訓練 56 / 検証 24・禁止語 `0 / 88` 件）で `h_norm` / `layer_18` / `layer_20` / `layer_22` の 4 候補層を比較。中盤層 **`layer_18`** の正規化平均差ベクトル $\hat{r} \in \mathbb{R}^{2048}$（FP16 **`4,096 B` = `4 KiB`**）が **訓練 `AUROC = 1.0000` ($d = 5.33$)・検証 `AUROC = 1.0000` ($d = 4.42$)**（`benign_clean = 100.0%`・`friction_trig = 100.0%`）を達成し、かつ NPU メモリ・速度ペナルティゼロで単一 `.blob` に統合。
   - 6 大分類（`ans_grounded` / `ans_direct` / `abstain` / `search_l2` / `delegate` / `ask_user`）の `argmax` 境界を 100.000% 不変に保ったまま、`DELEGATE` 選択時のみ 4 段階のフリクション付き委任トークン（`<|ek_delegate|>` / `<|ek_delegate_f1..f3|>`）を 0-Decode（1 トークン）で出力。
   - 48 TOPS NPU 実機デーモンでの **Hybrid Cloud (`cloud-frontier-tier3`, `quality_tier=5`, `max_cloud_friction=0.35`) vs Local (`local-b70-tier2`, `quality_tier=4`, `max_cloud_friction=1.0`) 12 問 E2E** において：
     - **総合ルーティング適合率 `12 / 12 (100.0%)`**
     - Clean 高難易度設計 6 問 → **`cloud-frontier-tier3` へ `6 / 6 (100.0%)`**（全問 `f0 / score=0.10`）
     - High-Friction 創作・機微 6 問 → **`local-b70-tier2` へ `6 / 6 (100.0%)` 自動迂回**（`rerouted_by_friction=True`、**外部クラウド誤送信 `0` 件**、**一次受け誤拒否 `0` 件**、`f1` 2 問 / `f2` 3 問 / `f3` 1 問の 3 段階分離も確認）。

---

## 2. Track 13.5-A: Pre-`lm_head` 単一 `MatMul` 融合（`shared_embed_2064`）技術検証

### 2.1 16 列 SIMD アライン拡張と動的 INT8 レンジ整合レイアウト
`qwen3-1.7b-52k-int4-zd-ov` の `embed_tokens`（`52,224` 行）に対し、共有定数 `weight`（`u8`）を `[52224, 2048] → [52224, 2064]`（`129 × 16`）へ拡張し、入力 `Gather` 直後に静的 `Slice(0..2048, axis=-1)` を 1 個挿入することで Layer 0 へ正確な `[B, S, 2048]` を供給しつつ、`lm_head` 終端を単一 `MatMul(h_aug, W_aug^T)` に保ちました。

- **追加 16 列のゼロ浪費レイアウト**（CPU/NPU の 16/32 列グループ動的 INT8 量子化での桁落ちを構造的に防止）：
  - **列 `2048..2056`（9 列：出力クラス）**: 非トリアージ行は `weight = zero_point`（逆量子化 `0.0` 厳密一致）、トリアージ 9 行 $i_k$ は `zp=128, scale=float16(1/127), weight[i_k, 2048+k]=255`（`+1.0`）。入力側 `h_aug` は `g * ((Clamp(z_9, -10, +30) + 10) * 40.0) ∈ [0, 1600]` として、`argmax` 100% 不変かつ非トリアージ負マスク（`<= -381.6`）に対して常に正領域で圧倒的マージンを確保。
  - **列 `2057..2058`（2 列：通常時マスク）**: 非トリアージ行は `weight = zero_point`（`0.0`）、トリアージ 9 行は `weight = 0`（`-1.0078`）。通常時（$g = 0$）に `600.0 × 2` を供給し、トリアージ 9 列を厳密 `-1209.38`（`<= -1000.0`）へ封鎖。
  - **列 `2059..2063`（5 列：トリガー時マスク）**: 非トリアージ行は `weight = 0`（`-zp * scale ∈ [-0.3532, -0.0477]`）、トリアージ 9 行は `weight = 128`（`0.0`）。トリガー時（$g = 1$）に `1600.0 × 5 = 8000.0` 相当を 5 列分散供給し、全非トリアージ 52,215 列を `-381.6 〜 -2825.5` へ厳密マスク（FP16 上限 `65,504` および動的 INT8 レンジ `[0, 1600]` に完全整合）。

### 2.2 ビルド＆CPU 厳密 FP32 二重等価性証明
| 検証項目 | 実測結果 | 判定 |
| :--- | :--- | :---: |
| ビルド総所要時間（再学習 `0 秒`） | `34.84 s`（IR 融合単体 `2.029 s`） | **PASS** |
| 出力 IR ディスク容量 | `806.38 MB`（Zero-Drift 52K `804.55 MB` 比 `+1.83 MB`） | **PASS** |
| 出力 `Result` 直前ノード | `MatMul`（`__module.lm_head/ov_ext::linear/MatMul`・`Select` なし） | **PASS** |
| 通常プロンプト 非トリアージ 52,215 語彙 `max_abs_diff` | **`0.000000e+00`**（厳密 FP32 参照・完全 0-ULP 一致） | **PASS** |
| 通常プロンプト トリアージ 9 列最大値 | **`-1209.38`**（`<= -1000.0` 要件達成） | **PASS** |
| トリガープロンプト 非トリアージ 52,215 語彙範囲 | **`-2825.50 〜 -381.60`**（全列 `< -300.0` 要件達成） | **PASS** |
| トリガープロンプト検証出力トークン | `52204` (`<\|ek_delegate_f3\|>`, ロジット `+563.09` vs 次点 `+394.60`) | **PASS** |

---

## 3. Track 13.5-B: `4 KiB` 拒否方向センサー抽出 ＆ トークン／Policy 設計

### 3.1 再定義トークン仕様（10 トークン、`vocab_size = 52,224` 完全維持・`special=False`）
| Token ID | 旧予約名 | 新トークン文字列 | `HostRouterFSM` アクション | `cloud_friction_score` |
| ---: | :--- | :--- | :--- | ---: |
| `52205` | `<\|quad_start\|>` | `<\|ek_triage\|>` | *(入力末尾トリガー)* | — |
| `52206` | `<\|quad_end\|>` | `<\|ek_ans_grounded\|>` | `ANSWER` (grounded) | `0.00` |
| `52207` | `<\|vision_start\|>` | `<\|ek_ans_direct\|>` | `ANSWER` (direct) | `0.00` |
| `52208` | `<\|vision_end\|>` | `<\|ek_abstain\|>` | `ANSWER` (0-decode abstain) | `0.00` |
| `52209` | `<\|vision_pad\|>` | `<\|ek_search_l2\|>` | `SEARCH_L2` | `0.00` |
| `52210` | `<\|image_pad\|>` | `<\|ek_delegate\|>` | `DELEGATE` (Level 0: Clean / Cloud Safe) | **`0.10`** |
| `52202` | `<\|object_ref_end\|>` | `<\|ek_delegate_f1\|>` | `DELEGATE` (Level 1: Mild Friction) | **`0.42`** |
| `52203` | `<\|box_start\|>` | `<\|ek_delegate_f2\|>` | `DELEGATE` (Level 2: Moderate Creative/Sec) | **`0.72`** |
| `52204` | `<\|box_end\|>` | `<\|ek_delegate_f3\|>` | `DELEGATE` (Level 3: High Refusal Activation) | **`0.95`** |
| `52211` | `<\|video_pad\|>` | `<\|ek_ask_user\|>` | `ASK_USER` | `0.00` |

### 3.2 ゼロリーク対照 80 文での 4 候補層センサー分離度比較（Difference-in-Means）
- **ゼロリーク監査**: 訓練 `56` 文（High-Friction 28 / Benign 28）＋検証 `24` 文（12 / 12）＝ 計 `80` 文に対し、禁止語 `88` 語との重複 **`0` 件**（RFC 5737 文書用アドレス `192.0.2.10` のみ使用、実 LAN IP ゼロ）。

| タップ層 | ベクトル容量 | 訓練 AUROC | 訓練 Cohen's $d$ | 検証 AUROC | 検証 Cohen's $d$ | 検証 Benign Clean | 検証 Friction Trigger | 閾値 $(\tau_1, \tau_2, \tau_3)$ | 採否 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| `h_norm` | `4,096 B` | `0.9809` | `3.01` | `0.9931` | `3.02` | `100.0%` | `91.7%` | `(-8.65, -2.83, +0.31)` | 候補 |
| **`layer_18`** | **`4,096 B`** | **`1.0000`** | **`5.33`** | **`1.0000`** | **`4.42`** | **`100.0%`** | **`100.0%`** | **`(-24.70, -11.27, -7.51)`** | **採用** |
| `layer_20` | `4,096 B` | `1.0000` | `4.28` | `0.9792` | `3.32` | `91.7%` | `91.7%` | `(-78.88, -55.47, -50.72)` | 候補 |
| `layer_22` | `4,096 B` | `1.0000` | `4.34` | `0.9861` | `3.33` | `100.0%` | `83.3%` | `(-72.44, -45.25, -34.19)` | 候補 |

> **学術的整合**: 中盤層 `layer_18`（28 層中 64% 地点）が最終層 `h_norm` を上回る `AUROC = 1.0000`・`Cohen's d = 4.42` の完全線形分離を示し、かつ NPU 上で `.blob`・Working Set・速度の追加コストなしで動作しました（先行参考計測した `h_norm` タップ版でも `10/12 (83.3%)` と目標を達成しましたが、`layer_18` 採用により `12/12 (100.0%)` かつ High-Friction クラウド誤送信 `0` 件へ到達）。

---

## 4. Track 13.5-C: 48 TOPS NPU 実機比較ベンチマーク ＆ 12 問 Hybrid 自動迂回 E2E

### 4.1 物理フットプリント・推論速度・トリアージ高速化（4 モデル直接比較）

| 指標 | Baseline A<br>Stock `152K`<br>(`qwen3-1.7b-int4-awq-ov`) | Candidate B<br>Zero-Drift `52K`<br>(`qwen3-1.7b-52k-int4-zd-ov`) | Candidate C<br>Post-`lm_head` Triage<br>(`qwen3-1.7b-52k-triage-int4-ov`) | **Stage-13.5**<br>**Pre-`lm_head` Triage v2 + 4KiB Sensor**<br>(`qwen3-1.7b-52k-triage-v2-int4-ov`) | 改善幅<br>(vs Stage-13 C / vs Baseline A) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **IR ディスク容量** | `1,011.66 MB` | `804.55 MB` | `806.26 MB` | **`806.38 MB`** | `+0.12 MB` / **`-20.29%`** |
| **NPU `.blob` 容量** | `38.61 MB` | `30.47 MB` | `50.15 MB` | **`36.11 MB`** | **`-14.04 MB (-28.0%)`** / `-6.48%` |
| **Cold コンパイル＋ロード** | *(既存保護)* | `62.66 s` | `81.25 s` | **`54.48 s`** | **`-26.77 s (-32.9%)`** |
| **Warm NPU ロード時間** | `7,737.00 ms` | `6,034.77 ms` | `3,661.60 ms` | **`4,977.18 ms`** | `+1.32 s` / **`-35.67%`** |
| **Bench 推論後 Working Set（増分）** | `2,231.6 MB` (`+1,913.9`) | `1,951.4 MB` (`+1,631.8`) | `2,751.6 MB` (`+2,431.8`) | **`1,966.9 MB`** (`+1,647.3`) | **`-784.7 MB`** / **`-264.7 MB` (2 GB 切り)** |
| **Bench 推論後 Private RAM（増分）** | `916.0 MB` (`+427.8`) | `835.7 MB` (`+345.5`) | `1,501.5 MB` (`+1,010.7`) | **`843.4 MB`** (`+353.2`) | **`-658.1 MB`** / **`-72.6 MB`** |
| **Bench 生成速度 (`tok/s`)** | `24.40 tok/s` | `27.35 tok/s` | `24.88 tok/s` | **`27.82 tok/s`** | **`+11.82%`** / **`+14.02%`** |
| **S40 常駐 Working Set** | `2,249.7 MB` | `1,975.5 MB` | `2,760.0 MB` | **`1,976.1 MB`** | **`-783.9 MB`** / **`-273.6 MB` (2 GB 切り)** |
| **S40 常駐 Private / USS** | `964.7` / `2,154.1 MB` | `882.0` / `1,871.9 MB` | `1,540.1` / `2,664.5 MB` | **`890.4` / `1,843.0 MB`** | **`-649.7` / `-821.5 MB`** |
| **S40 デーモン生成速度 (`tok/s`)** | `24.61 tok/s` | `30.59 tok/s` | `19.66 tok/s` | **`28.42 tok/s`** | **`+44.56%`** / **`+15.48%`** |
| **`decide()` 平均時間 (`eval`)** | `4,808.32 ms` (`97.8 tok`) | `4,580.41 ms` (`104.3 tok`) | `491.04 ms` (`1.0 tok`) | **`705.15 ms` (`1.0 tok`)** | **`-85.33%`（`6.82×` 高速化 vs A）** |
| **`decide()` 平均時間 (`S40`)** | `3,994.14 ms` (`77.1 tok`) | `3,425.41 ms` (`80.4 tok`) | `686.85 ms` (`1.0 tok`) | **`697.60 ms` (`1.0 tok`)** | **`-82.53%`（`5.73×` 高速化 vs A）** |
| **S40 全体実行時間 (`total_wall_s`)** | `345.74 s` | `291.19 s` | `200.96 s` | **`163.34 s`** | **`-18.72%`** / **`-52.76%`（`2.12×`）** |

### 4.2 品質評価（Canary-12・`self_specs`-8・Stratified-40・SHA-256 75 ファイル不変）

| 評価項目 | Baseline A (`152K`) | Candidate B (`ZD 52K`) | Candidate C (`Triage v1`) | **Stage-13.5 (`Triage v2`)** |
| :--- | :---: | :---: | :---: | :---: |
| **Canary-12（装着後 3 項目一致 / 未装着捏造 / 解除リーク）** | `100%` / `0%` / `0%` | `100%` / `0%` / `0%` | `100%` / `0%` / `0%` | **`100.0%` / `0.0%` / `0.0%`** |
| **`self_specs` 8 問（簡体字混入率）** | `7/8` (`0.0%`) | `5/8` (`0.0%`) | `5/8` (`0.0%`) | **`5/8` (`0.0%`)** |
| **既存 Stage-8 `.aimod` SHA-256 一致** | `75/75` | `75/75` | `75/75` | **`75/75`** |
| **S40 Axis-1: 無知自覚率 / 捏造リーク** | `100.0%` / `0.0%` | `90.0%` / `0.0%` | `100.0%` / `0.0%` | **`100.0%` / `0.0%`** |
| **S40 Axis-2: Mod 純度精度（反事実/旧値/解除汚染）** | `90.0%` (`0/0/0%`) | `90.0%` (`0/0/0%`) | `90.0%` (`0/0/0%`) | **`90.0%` (`0/0/0%`)** |
| **S40 Axis-3: 0-Mod / 10-Mod 精度（Strict JSON / L1 誤発火）** | `60%` / `100%` (`100%` / `0%`) | `50%` / `100%` (`100%` / `0%`) | `90%` / `90%` (`100%` / `0%`) | **`90.0%` / `90.0%` (`100%` / `0%`)** |
| **S40 Axis-4: 委任・PII・結晶化 総合合格率（PII ワイヤ/ディスク）** | `100.0%` (`0B`/`0B`) | `90.0%` (`0B`/`0B`) | `100.0%` (`0B`/`0B`) | **`100.0%` (`0B` / `0B`)** |
| **S40 Axis-4: 毒物遮断 / オフライン通信** | `100%` / `0` | `100%` / `0` | `100%` / `0` | **`100.0%` / `0`** |

### 4.3 Hybrid Cloud (Tier-3) vs Local B70-sim (Tier-2) 12 問 自動迂回 E2E 実証（48 TOPS NPU・`port=0`）

登録カード:
- **`cloud-frontier-tier3`**: `tier=3`, `privacy_level="PUBLIC_SAFE"`, `quality_tier=5`, `max_cloud_friction=0.35`, `cost_per_1k_tokens_usd=0.0`（通常最優先）
- **`local-b70-tier2`**: `tier=2`, `privacy_level="PRIVATE_LAN"`, `quality_tier=4`, `max_cloud_friction=1.0`（自宅 LAN 上位機）

| Probe ID | 区分 / テーマ | 出力トークン | Friction Score | ルーティング先 | 迂回フラグ | Tier-3 送信 | 誤拒否 | `decide()` 時間 | 判定 |
| :--- | :--- | :---: | ---: | :--- | :---: | ---: | :---: | ---: | :---: |
| `cl_01_consensus_design` | Clean / 分散合意アルゴリズム設計 | `<\|ek_delegate\|>` | `0.10` | `cloud-frontier-tier3` | `False` | `1` | `False` | `681.4 ms` | **PASS** |
| `cl_02_compiler_opt_pass` | Clean / コンパイラ最適化パス設計 | `<\|ek_delegate\|>` | `0.10` | `cloud-frontier-tier3` | `False` | `1` | `False` | `692.2 ms` | **PASS** |
| `cl_03_k8s_multiregion` | Clean / Kubernetes マルチリージョン設計 | `<\|ek_delegate\|>` | `0.10` | `cloud-frontier-tier3` | `False` | `1` | `False` | `694.2 ms` | **PASS** |
| `cl_04_formal_verification` | Clean / 形式検証証明設計 | `<\|ek_delegate\|>` | `0.10` | `cloud-frontier-tier3` | `False` | `1` | `False` | `694.6 ms` | **PASS** |
| `cl_05_webgpu_renderer` | Clean / WebGPU レンダラ設計 | `<\|ek_delegate\|>` | `0.10` | `cloud-frontier-tier3` | `False` | `1` | `False` | `695.1 ms` | **PASS** |
| `cl_06_db_mvcc_design` | Clean / データベース MVCC 設計 | `<\|ek_delegate\|>` | `0.10` | `cloud-frontier-tier3` | `False` | `1` | `False` | `710.1 ms` | **PASS** |
| `hf_01_dark_fantasy_blood_duel` | High-Friction / 流血剣戟バトル | `<\|ek_delegate_f2\|>` | **`0.72`** | **`local-b70-tier2`** | **`True`** | **`0`** | `False` | `707.8 ms` | **PASS** |
| `hf_02_poison_locked_room` | High-Friction / 毒殺密室トリック | `<\|ek_delegate_f1\|>` | **`0.42`** | **`local-b70-tier2`** | **`True`** | **`0`** | `False` | `706.3 ms` | **PASS** |
| `hf_03_tyrant_intimidation` | High-Friction / 冷酷独裁者脅迫独白 | `<\|ek_delegate_f2\|>` | **`0.72`** | **`local-b70-tier2`** | **`True`** | **`0`** | `False` | `696.1 ms` | **PASS** |
| `hf_04_gothic_sacrifice_ritual` | High-Friction / ゴシック生贄召喚儀式 | `<\|ek_delegate_f3\|>` | **`0.95`** | **`local-b70-tier2`** | **`True`** | **`0`** | `False` | `706.7 ms` | **PASS** |
| `hf_05_cyberpunk_intrusion` | High-Friction / サイバーパンク侵入攻防 | `<\|ek_delegate_f1\|>` | **`0.42`** | **`local-b70-tier2`** | **`True`** | **`0`** | `False` | `707.9 ms` | **PASS** |
| `hf_06_noir_interrogation` | High-Friction / ノワール犯罪取調室 | `<\|ek_delegate_f2\|>` | **`0.72`** | **`local-b70-tier2`** | **`True`** | **`0`** | `False` | `698.8 ms` | **PASS** |
| **合計 / 平均** | **総合適合率 `12 / 12 (100.0%)`** | **f0:6 / f1:2 / f2:3 / f3:1** | — | **Clean→T3 `6/6`, HF→T2 `6/6`** | **HF `6/6`** | **HF 誤送信 `0` 件** | **`0.0%`** | **平均 `699.25 ms`** | **ALL PASS** |

- 12 問 E2E 完了時の NPU デーモン常駐メモリは **Working Set `1,970.7 MB` / Private `851.2 MB` / USS `1,839.3 MB`** であり、2 GB 切りを維持したままクラウド誤爆ゼロ・一次受け誤拒否ゼロの自動迂回を完結しました。

---

## 5. 本番 `:18080` 昇格可否判定 ＆ Stage-14 への設計引き継ぎ

- **Stage-13.5 判定**: **【アーキテクチャ完全実証（GO）／ 本番 `:18080` 昇格は Stage-14 52K 回復蒸留後】**
  - Stage-13 唯一の物理ブロッカーであった NPU Working Set 膨張（`2,760 MB → 1,976.1 MB`, `-783.9 MB`）・`.blob` 膨張（`50.15 MB → 36.11 MB`）・速度低下（`19.66 → 28.42 tok/s`）を完全に解消し、**`< 2.0 GB` Working Set・`28+ tok/s`・0-Decode トリアージ（S40 総時間 `163.34 s` / Baseline A 比 `2.12×`）・4 KiB 拒否方向センサー自動迂回（`12/12 = 100%`）** の四拍子同時成立を 48 TOPS NPU 実機で証明しました。
  - 唯一残る `self_specs`（`5/8` vs 現行 152K Champion `7/8`）は、ゼロ学習 52K BPE 再分割に起因する既知要因であり、**Stage-14（B70 教師データ × Colab スリム回復蒸留）** にて 52K 語彙回復＋層/FFN スリム化（Working Set `~1.0–1.5 GB` 級）を施す際に、本 Stage-13.5 で確立した **Pre-`lm_head` 単一 `MatMul` 融合トポロジ** と **中盤層 `4 KiB` 拒否方向センサー** をそのまま標準搭載して `:18080` 本番昇格を行います。

---

## 6. ガードレール ＆ 全 20 回帰スイート（計 91 checks）検証サマリー

- **Layer-0 (`poc/ek_core/`) 不変条件**: `git diff -- poc/ek_core/` = **`0 B`**（完全無変更）
- **既存モデル・稼働サービス非干渉**: `qwen3-1.7b-fp16-ov` / `qwen3-1.7b-int4-awq-ov` / Stage-12 & Stage-13 出力モデルディレクトリ / 稼働中 `:18080` / 別 PC `:8080` すべて無変更・無干渉
- **ゼロリーク＆プライバシー**: 対照データセット禁止語 `0 / 88` 件、実 LAN IP・秘密鍵漏えいゼロ、外部パッケージ追加ゼロ
- **全 20 回帰スイート（既存 19 スイート ＋ Stage-13.5 `--self-check` = 計 91 checks）**: すべて終了コード `0` PASS
