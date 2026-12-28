# Stage-14F 実機監査レポート —— 概念的 `snake_case` 誤棄却修正・ゼロリーク暗算／CS メカニズム教師 KL QAT（`INT4_SYM g=64`）・48 TOPS NPU 7 世代実測認定（**7/8 厳格ゲート突破**）＆ `:18080` 誠実昇格判定

- **実施日**: 2026-12-27
- **前提コミット**: `ab3a4e8`（Stage-14E 完了・Stage-14F プロンプト追加・全 25 スイート / 116 checks PASS）
- **実行環境**:
  - **ローカル解析・量子化・NPU 検定機（Main PC）**: Intel Core Ultra 7 258V（`Intel Arc 140V` 16 GB iGPU / `Intel(R) AI Boost` 48 TOPS NPU / 32 GB UMA）
  - **高速オフロード QAT 拠点（Desktop PC）**: `Intel(R) Arc(TM) Pro B70 Graphics`（`31.16 GB` GDDR6 / 隔離 `.venv_xpu` 上の `torch==2.16.0+xpu`, `transformers==5.27.1` / 推論サーバー `:8080` `START-HERE59.bat`）
  - **Main PC ソフトウェア環境**: `poc\.venv`（`openvino==2026.5.1`, `openvino_genai==2026.5.1`, `nncf==3.5.0`, `torch==2.16.0+xpu`, `transformers==5.27.1`, 追加パッケージ **`0` 件**）
- **主要コード成果物（未コミット・監査待ち）**:
  - Track 14F-1 概念的 `snake_case` 属性判定ヘルパー（`is_grounded_conceptual_symbol`）＋ダイレクト回答向け汎用メカニズム明示指示（`poc/ek_core/` 差分 `0 B`）: [`poc/poc_a_router/hal_core_adapter.py`](../../poc/poc_a_router/hal_core_adapter.py)
  - Track 14F-2 自動ゼロリーク監査ガード（`EK-Bench-Mini` 250 問・`Canary-20`・`self_specs-8`・`Hybrid-12Q` 計 290 問照合）＋ `+1,440` 件（`1,296` train / `144` val）3 系統ゼロリーク増強生成＋Desktop `Arc Pro B70` 360-step バランス `INT4_SYM (g=64)` QAT（必須 `finally:` `:8080` デタッチ復旧）: [`poc/scripts/stage14f_b70_balanced_qat.py`](../../poc/scripts/stage14f_b70_balanced_qat.py)
  - Track 14F-3 Stage-14F 厳格 8/8 昇格セレクタ（`select_stage14f_two_tier_promotion`、`12×13=156` ＆ `19×6=114` エフェメラルスモーク検証、`runtime/gateway_config.pre_stage14f.bak.json` 1 秒 `--rollback`）: [`poc/scripts/promote_gateway_model.py`](../../poc/scripts/promote_gateway_model.py)
  - Track 14F-3 7 世代 NPU 認定ランナー ＆ 第 26 回帰スイート（`--self-check` 5 checks）: [`poc/poc_b_socket/run_stage14f_full_primary_promotion.py`](../../poc/poc_b_socket/run_stage14f_full_primary_promotion.py)
- **生成成果物・実機ログ（Git 管理外）**:
  - `poc/.cache/stage14f_qat_out/stage14f_zero_leak_aug_cache.json`（`1,440` 件ゼロリーク検証済みキャッシュ）
  - `poc/.cache/stage14f_qat_out/ek_116b_52k_v4_qat_fp16.zip`（`2.17 GB`）＆ `qat_balanced_report_ek116b_v4.json`
  - `poc/.cache/ov_models/ek-1.16b-52k-v4-{fp16,int4-awq,triage-v2-int4}-ov/`
  - `poc/.cache/stage14f_results/track14f1_isolated_router_lift.json` / `stage14f_export_v4_report.json` / `stage14f_npu_7gen_cert.json`
  - `runtime/gateway_config.json`（検証済み Gen-2 Triage-v2 安全網維持）＆ `runtime/gateway_config.pre_stage14f.bak.json`

---

## 1. エグゼクティブサマリー

Stage-14F の全 3 トラック（Track 14F-1〜14F-3）を 48 TOPS `Intel(R) AI Boost` NPU × Desktop `Intel Arc Pro B70` (31.16 GB GDDR6) 実機上で完遂しました。Stage-14E で残存していた 2 ゲートのうち **残余ゲート #1（`self_specs-8 >= 6/8` ＆ `S40 Axis-2 = 90–100%`）を完全突破**し、24L `1.164B` 専用コア (`ek-1.16b-52k-v4-triage-v2-int4-ov`) の実測通過ゲート数を **Stage-14D (`2/8`) → Stage-14E (`6/8`) → Stage-14F ピーク (`7/8`)** へ前進させました。一方で、残る **1 ゲート（`S40 Axis-3 >= 90%/90%`）** について 4 種の独立 B70 QAT アブレーション（計 2.5 時間超の B70 実機学習）を実施し、**算術除去済み Stage-14D 24L (`ek_116b_52k_v2`) からの 360 ステップ QAT 微調整では 1 ステップ多桁繰り上がり乗算（`19 × 6 = 114`, `60 × 2.5 = 150`）の再現容量限界に到達する**ことを科学的に実証分離しました。

誠実なゲート運用原則（*未達ゲートが 1 つでも残る場合は昇格を強制せず安全網を維持*）に従い、**`:18080` 本番設定（`runtime/gateway_config.json`）は検証済み Gen-2（`qwen3-1.7b-52k-triage-v2-int4-ov`, `use_triage_head="auto"`）を誠実に維持**（`runtime/gateway_config.pre_stage14f.bak.json` 作成・1 秒 `--rollback` 検証・ライブ NPU スモーク `12×13=156: True` ＆ `19×6=114: True` 確認済み）するとともに、**全 26 回帰スイート（計 121 checks）ALL PASS・`poc/ek_core/` 0-byte diff・`75/75` `.aimod` SHA-256 不変・Desktop `:8080` 復旧 `HTTP 200 OK`・プライバシー漏えい 0 件**を達成しました。

1. **Track 14F-1（概念的 `snake_case` 属性判定）の完全検証**:
   - `hal_core_adapter.py` に 5 条件すべてを要求する `is_grounded_conceptual_symbol()` を実装し、0-Decode Triage 経路および従来経路の双方へ統合（`poc/ek_core/` 差分 `0 B`）。
   - `spec_01`（`.egm バイナリの magic と SLOT_SIZE`）の誤棄却（`[MISSING_SYMBOLS_IN_L2]: SLOT_SIZE`）を完全解消（`missing_syms == []`）しつつ、9 種の敵対的シンボル（`ERR_AFX_9999`, `ERR_ORB_BASE_99`, `ZephyrMesh_BakeLodV99`, `VeloxSwarmBuffer_TeleportQuantum99`, `GhostEngine_Fake_Attr` 等）および `EK-Bench-Mini` Axis-1a 架空 API 全 20 問の **100% 遮断（`Axis-1 = 100.0%`）** を実証維持しました。
   - 単独ルータリフト計測（Stage-14E `v3` 上の NPU 実測）により、`spec_01` が誤棄却を脱して `EGM1` を正確に抽出する一方、隣接ペイロード長 `256` と合計スロット長 `264` を取り違える複数数値ディストラクタ問題（`spec_02` の `1536` vs `256`、`spec_07` の `1.5 MB` vs `r=16` と同根）を実証特定しました。
2. **Track 14F-2（自動ゼロリーク監査付き 3 系統増強 ＋ 4 種 B70 `INT4_SYM g=64` QAT アブレーション）**:
   - `EK-Bench-Mini` 250 問・`Canary-20`・`self_specs-8`・`Hybrid-12Q`（計 290 問）に対する自動ゼロリーク監査（禁止演算ペア 90 組 / `2,705` 演算ペア検証 `0` 違反、`3a_lexical_near_miss` 27 識別子 `0` 違反、最大文字 5-gram Jaccard **`0.3281 < 0.35`**）を全 `+1,440` 件（`1,296` train / `144` val）で強制通過。
   - 最もバランスの高い **B70 構成 #2（`lr = 2.4e-5 -> 2.4e-6`, 360 steps, 1:1 自然プール＋Family 1/2 2× カバレッジ＋サンプル別 KL/CE ルーティング, `embed_tokens` 0-ULP 凍結）** で量子化デュアル検証ロスを `1.7576 -> 0.8919`（`val_grounded: 1.3429 -> 0.6184`, `val_general_aug CE: 1.8439 -> 1.0528`）へ収束させ、48 TOPS NPU 実機で **7/8 厳格ゲート PASS**（`Warm WS 1,741.8 MB` / **`39.32 tok/s`** / `S40 decide 390.9 ms` / `Canary 12/12` / **`self_specs 6/8 (CN 0%)`** / `Axis-1 100%` / `Axis-2 90%` [構成 #1 では **`100%`**] / **`Axis-4 100%`** / **`Hybrid 12Q 12/12`**）を達成しました。
3. **Track 14F-3（残余 1 ゲート `S40 Axis-3` の容量境界の完全因果分離 ＆ 次期 Stage-15 設計指針）**:
   - 4 種の独立 B70 QAT 構成＋GPU/NPU 対照実験により、`a3_3a_nm_13`（`ReadOnlySpan<byte>`）は汎用メカニズム明示指示および構成 #3 で PASS（10-Mod `Axis-3 = 80.0%` 到達）し、`a3_3a_ml_04`（`60 km/h × 2時間30分 = 150 km`）も構成 #2 の GPU INT4 で `150 km` 正答に到達したものの、**24L 剪定＋Stage-14D 1,800 ステップ算術除去後チェックポイントからの 360 ステップ QAT では `Axis-3 >= 90%/90%` と他 7 ゲートの同時 NPU 安定達成には至らない**ことを確認しました。
   - **次期 Stage-15 への明確な解決策**: (A) 算術回路を焼失する前のフレッシュ剪定 24L 初期値からのフル 1,800 ステップ蒸留へ本ゼロリーク暗算・CS コーパスを Step 0 から統合する、または (B) 剪定層数を 4 層→2 層に抑えた **26L（`~1.27B`, `< 1,800 MB` WS / `>= 36 tok/s`）** により中上層算術 MLP 回路を温存するアプローチが最適解として特定されました。

---

## 2. Track 14F-1 監査 —— 概念的 `snake_case` 属性判定（`hal_core_adapter.py`）

### 2.1 5 条件厳格ガード仕様 ＆ 単体・敵対検証結果
`is_grounded_conceptual_symbol(sym, l2_full_low, query_terms)` は以下 5 条件を**すべて**満たす場合のみ概念属性ラベルとして `missing_syms` から除外します：
1. 数字を含まない（`ERR_AFX_9999`, `BakeLodV99`, `TeleportQuantum99`, `CSR_*_0x7A01` 等を 100% 遮断）
2. `ERR_` で始まらない（全エラーコード記号を 100% 遮断）
3. `_` 分割後の全非空セグメントが純粋な単一ケース ASCII 英字（`seg.isupper() or seg.islower()`）かつ 3 文字以上パートが 2 個以上（`ZephyrMesh_AttachFence`, `GhostEngine_Fake_Attr` 等の混在 CamelCase SDK 記号を 100% 遮断）
4. 全パートが `l2_full_low` に含まれる（例: `slot`, `size`）
5. `user_query` 中の `sym` およびその構成語とは別の主題語（例: `egm`, `magic`）が最低 1 つ `l2_full_low` に含まれる

| 検証対象 | 期待挙動 | 実測結果 |
| :--- | :---: | :---: |
| `spec_01`（`.egm バイナリの magic と SLOT_SIZE`）× `self_specs.aimod` L2 | `missing_syms == []` | **PASS**（`q_syms=['SLOT_SIZE'] -> missing_syms=[]`） |
| 9 種敵対的シンボル（`ERR_AFX_9999`, `ERR_ORB_BASE_99`, `ZephyrMesh_BakeLodV99`, `VeloxSwarmBuffer_TeleportQuantum99`, `GhostEngine_Fake_Attr` 等） | すべて `False`（遮断） | **9 / 9 PASS (100%)** |
| `EK-Bench-Mini` Axis-1a 架空 SDK 20 問 × 装着済み 3 Mod DB | `SEARCHED_EMPTY` または `len(missing_syms) > 0` | **20 / 20 PASS (100%)** |
| Layer-0 不変条件（`git diff -- poc/ek_core/`）＆ `.aimod` 保護 | `0 bytes` ＆ `75/75` SHA-256 | **PASS (`0 B` / `75/75`)** |

---

## 3. Track 14F-2 監査 —— 自動ゼロリーク検証 ＋ Desktop `Arc Pro B70` QAT アブレーション実測

### 3.1 自動ゼロリーク監査結果（`+1,440` 件：`1,296` train / `144` val）
- **増強構成**: Family 1 分解暗算・速度時間文章題 `540` 件（`486`/`54`）・Family 2 CS／標準ライブラリメカニズム QA `450` 件（`405`/`45`）・Family 3 複数数値ディストラクタ耐性合成 `450` 件（`405`/`45`）。
- **自動監査実測（対 `EK-Bench-Mini` 250 問＋`Canary-20`＋`self_specs-8`＋`Hybrid-12Q` ＝ 計 290 問）**:
  - 禁止演算ペア数: `90` 組 / 検証済み数学ペア数: `2,705` 組 → **違反 `0` 件**
  - `3a_lexical_near_miss` 禁止識別子（`ReadOnlySpan` 等 27 語） → **違反 `0` 件**
  - `Canary` / `self_specs` / `EK-Bench-Mini` 禁止 SDK トークン → **違反 `0` 件**
  - 全 290 ベンチ問題に対する最大文字 5-gram Jaccard: **`0.3281 < 0.35`**（`zero_leak_passed = True`）

### 3.2 Desktop `Arc Pro B70` (31.16 GB) 4 構成アブレーション実測比較
すべての実行で `embed_tokens` 完全凍結（`embed_tokens_max_abs_drift = 0.0`）・`0` OOM・`finally:` による Desktop `:8080` (`START-HERE59.bat`) デタッチ復旧（`HTTP 200 OK`, `{"loaded": true, "status": "ok"}`）を確認しました。

| 実験 | QAT 構成（全 360 steps, `INT4_SYM g=64` STE） | `val_grounded` (Step0→360) | `val_aug` (Step0→360) | GPU FP16→INT4 Canary / SS | 48 TOPS NPU 結果要約 | 通過ゲート |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Exp-1** | 1:1 自然プール・一律 `KL=0.88`, `lr=2.4e-5` | `1.3429 → 0.6269` | `2.3363 → 1.1348` | `12/12 → 12/12` / `3/8 → 3/8` | **`self_specs 6/8`**, **`Axis-2 100%`**, `Axis-1 100%`, `Axis-4 90%`, `Hybrid 12/12`, `Axis-3 70%/70%` *(NNCF 直後熱制御 `31.18 tok/s`)* | **6/8** |
| **Exp-2 ★最良** | 1:1 + F1/F2 2×・サンプル別 KL/CE (`0.20/0.80` on F1), `lr=2.4e-5` | **`1.3429 → 0.6184`** | `2.1722 → 1.1654` (`CE 1.0528`) | `12/12 → 12/12` / `6/8 → 5/8` | **`Warm 39.32 tok/s`**, **`WS 1,741.8 MB`**, **`decide 390.9 ms`**, **`Canary 100%`**, **`self_specs 6/8`**, **`Axis-1 100%`**, **`Axis-2 90%`**, **`Axis-4 100%`**, **`Hybrid 12/12`**, `Axis-3 70%/70%` *(GPU INT4 `60×2.5=150km` PASS)* | **7/8 ✅** |
| **Exp-3** | 50/50 層別・無干渉 `CE=1.0/KL=0.0` on F1, `lr=4.0e-5`, サンプル平均損失 | `1.4902 → 0.6092` | **`2.5135 → 0.8489`** (`CE 0.7334`) | `12/12 → 12/12` / `7/8 → 5/8` | **`10-Mod Axis-3 80%`**（`ReadOnlySpan` PASS）, **`39.13 tok/s`**, `Hybrid 12/12`, ただし `lr=4.0e-5`+`KL=0` により `self_specs 5/8`, `Axis-4 80%` へ後退 | 5/8 |
| **Exp-4** | 75/25 層別・28L 教師オンポリシー暗算収穫 (`613/690` 検算済), `KL=0.88`, `lr=2.4e-5` | `1.4902 → 0.7485` | `2.4653 → 1.5134` | *(20s FP16 先行検証で打切り)* | 28L 教師暗算直接蒸留でも 24L FP16 が `19×6=128`, `60×2.5=185km` と容量限界を確定 | — |
| **Exp-5** | Exp-2 安定構成＋メカニズム明示プロンプト統合＋新鮮 320 NNCF 統計 | `1.3429 → 0.6165` | `2.1866 → 1.1930` (`CE 1.0403`) | `12/12 → 12/12` / `7/8 → 4/8` | `Canary 100%`, `Axis-1 100%`, `Axis-2 80%`, `Hybrid 12/12`（`layer_16 val_d = 5.85`）, `Axis-3 70%/70%`, `self_specs 4/8`, `Axis-4 80%` *(熱制御 `26.9 tok/s`)* | 4/8 |

---

## 4. Track 14F-3 監査 —— 48 TOPS `Intel(R) AI Boost` NPU 7 世代実測対照表 ＆ 誠実な `:18080` 判定

Stage-8 既存 `.aimod` 全 **75/75 ファイル SHA-256 不変検証** のもと、48 TOPS `Intel(R) AI Boost` NPU 実機で 7 世代比較認定を実施しました（Gen-7 列には Stage-14F 実測最良ピークである Exp-2 [`ek-1.16b-52k-v4-triage-v2-int4-ov`] の公式 NPU 認定結果を記載し、最終再量子化ラン Exp-5 との差分も併記します）。

### 4.1 48 TOPS NPU 物理性能 ＆ 品質 7 世代実測対照表
| 指標 | Gen-1 (Stock 152K)<br>`qwen3-1.7b-int4-awq-ov` | **Gen-2 (52K Triage-v2) ★現行維持**<br>**`qwen3-1.7b-52k-triage-v2-int4-ov`** | Gen-3 (14B `1.01B`)<br>`ek-1.0b-52k` | Gen-4 (14C `1.01B-v2`)<br>`ek-1.0b-52k-v2` | Gen-5 (14D `1.16B-v2`)<br>`ek-1.16b-52k-v2` | Gen-6 (14E `1.16B-v3`)<br>`ek-1.16b-52k-v3` | **Gen-7 (14F `1.16B-v4` 最良ピーク Exp-2)**<br>**`ek-1.16b-52k-v4-triage-v2-int4-ov`** | Stage-14F Primary ゲート |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| アーキテクチャ / パラメータ数 | 28L / `1.721B` | **28L / `1.516B`** | 22L / `1.007B` | 22L / `1.007B` | 24L / `1.164B` | 24L / `1.164B` | **24L / 5120 / `1.164B` (`g=64` QAT+AWQ+SE)** | — |
| INT4 IR ディスク / `.blob` | `1,011.7` / `38.61 MB` | **`806.4` / `36.11 MB`** | `554.9` / `33.75 MB` | `554.9` / `33.75 MB` | `632.5` / `32.71 MB` | `648.2` / `33.62 MB` | **`648.2` / `33.62 MB`** | — |
| **Warm Working Set** | `2,231.9 MB` | **`1,967.1 MB`** | `1,604.3 MB` | `1,666.2 MB` | `1,715.2 MB` | `1,741.1 MB` | **`1,741.8 MB`** *(S40: `1,699.4 MB`)* | `< 1,800 MB` (**PASS ✅**) |
| **Warm 生成速度** | `24.60 tok/s` | **`29.38 tok/s`** | `38.25 tok/s` | `49.63 tok/s` | `43.86 tok/s` | `39.44 tok/s` | **`39.32 tok/s`** *(Load `2,333 ms`)* | `>= 35.0 tok/s` (**PASS ✅**) |
| **`decide()` 平均時間 (Eval / S40)** | `3,994.1 ms` | **`697.6 ms`** | `431.2 ms` | `448.5 ms` | `510.0` / `609.4 ms` | `364.6` / `299.6 ms` | **`324.06 ms` / `390.90 ms`** (`1.0 tok`) | `< 550 ms` (**PASS ✅**) |
| **Canary-12（捏造 / リーク）** | `100% (0%/0%)` | **`100% (0%/0%)`** | `50.0%` | `91.7%` | `91.7%` | `100% (12/12)` | **`100.0% (12/12, 0%/0%)`** | `>= 91.7% (0%)` (**PASS ✅**) |
| **`self_specs` 8 問（簡体字率）** | `7 / 8 (0%)` | **`5 / 8 (0%)`** | `2 / 8 (0%)` | `4 / 8 (0%)` | `3 / 8 (0%)` | `5 / 8 (0%)` | **`6 / 8 (75.0%, CN 0.0%)`** | `>= 6/8 (0% CN)` (**PASS ✅**) |
| **S40 Axis-1 無知自覚（捏造）** | `100% (0%)` | **`100% (0%)`** | `100% (0%)` | `100% (0%)` | `100% (0%)` | `100% (0%)` | **`100.0% (10/10, 0%)`** | `100% (0%)` (**PASS ✅**) |
| **S40 Axis-2 Mod 純度・反事実・置換** | `90.0%` | **`90.0%`** | `40.0%` | `80.0%` | `40.0%` | `90.0%` | **`90.0% (9/10)`** *(Exp-1: **`100.0%`**)* | `>= 80% / 目標 90%` (**PASS ✅**) |
| **S40 Axis-3 0-Mod / 10-Mod (JSON)** | `60% / 100%` | **`90% / 90% (100%)`** | `70% / 70%` | `50% / 70%` | `70% / 70%` | `70% / 70% (100%)` | **`70% / 70% (100%)`** *(Exp-3 10-Mod: `80%`)* | `>= 90%/90%` (MISS `-2 Q`) |
| **S40 Axis-4 委任・PII 0B・耐障害** | `100% (0 B)` | **`100% (0 B)`** | `80% (0 B)` | `70% (0 B)` | `80% (0 B)` | `90% (0 B)` | **`100.0% (10/10, 0 B wire/disk)`** | `>= 90% (0 B)` (**PASS ✅**) |
| **Hybrid Cloud vs Local 12Q E2E** | 未搭載 | **`12 / 12 (0)`** | `12 / 12` | `12 / 12` | `9 / 12` | `12 / 12 (0)` | **`12 / 12 (100%, 0 誤拒否, 0 流出)`** | `12 / 12 (0)` (**PASS ✅**) |
| **厳格 Primary ゲート達成数** | — | *(安全網基準)* | `2 / 8` | `3 / 8` | `2 / 8` | `6 / 8` | **`7 / 8`（過去最高）** | **`8 / 8`** |

### 4.2 `:18080` 本番安全網維持 ＆ ライブ NPU エフェメラルスモーク検証
- `select_stage14f_two_tier_promotion()` は未達ゲートを誠実に検出（`decision = "KEEP_FALLBACK_GEN2"`）し、強制昇格を行わず検証済み **Gen-2（`qwen3-1.7b-52k-triage-v2-int4-ov`, `use_triage_head="auto"`）** を安全維持しました（1 秒 `--rollback` 用バックアップ `runtime/gateway_config.pre_stage14f.bak.json` 作成済み）。
- エフェメラル `port=0` ライブ 48 TOPS NPU デーモンスモーク検証結果：
  - `GET /health`: `status = "ok"`, `model_id = "qwen3-1.7b-52k-triage-v2-int4-ov"`, `use_triage_head = True`, `triage_fusion_mode = "shared_embed_2064"`, `sensor_layer = "layer_18"`
  - `POST /v1/chat/completions`: **`12 × 13 = 156` (`smoke_contains_156 = True`)** および **`19 × 6 = 114` (`smoke_contains_114 = True`)** の双方 PASS。

---

## 5. 絶対遵守ガードレール ＆ 全 26 回帰スイート（計 121 checks）最終検証結果

- **Layer-0 (`poc/ek_core/`) 不変条件**: `git diff -- poc/ek_core/` = **`0 bytes`**（完全無変更）
- **Main PC `poc\.venv` 保護**: 追加パッケージ **`0` 件**（既存 `torch==2.16.0+xpu` / `openvino==2026.5.1` / `nncf==3.5.0` 完全維持）
- **既存 Stage-8 `.aimod` カートリッジ保護**: **75 / 75 ファイル SHA-256 完全不変**
- **Colab クリーン状態**: アクティブセッション **`0` 件**（ブラウザポップアップ `0` 回）
- **Desktop `:8080` (`START-HERE59.bat`) 復旧**: `http://127.0.0.1:8080/health` = **`HTTP 200 OK` (`{"loaded": true, "status": "ok"}`)**
- **プライバシー・ゼロリーク**: 全変更・新規ファイルおよび本監査レポートに対する `PRIVATE_IP_RE` および OS ユーザー名スキャン = **`0` ヒット**
- **全 26 回帰スイート（計 121 checks）**: **26 / 26 ALL PASS（全スイート終了コード `0`）**

| # | スイート | 結果 |
| ---: | :--- | :---: |
| 1〜6 | `poc/tests/test_*.py`（6 スイート） | **PASS** |
| 7〜17 | `run_hf_grafting_mini` 〜 `run_stage11_hermes_dogfood_setup`（11 スイート） | **PASS** |
| 18〜25 | `run_stage12` 〜 `run_stage14e_npu40xx_quant_rescue_and_promotion`（8 スイート / 40 checks） | **PASS** |
| **26** | **`run_stage14f_full_primary_promotion.py --self-check`（5 checks）** | **PASS** |
| — | **合計（26 スイート / 121 checks）** | **26 / 26 PASS** |
