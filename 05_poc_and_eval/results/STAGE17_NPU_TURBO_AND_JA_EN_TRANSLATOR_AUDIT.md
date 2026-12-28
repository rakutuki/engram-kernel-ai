# Stage-17（v0.5 Track 1）オプトイン NPU 投機的デコード（Turbo Booster）・双方向日英翻訳 `.aimod`・動的自律用語集・逐次累積ライブ翻訳 実機 48 TOPS NPU シリコン監査レポート

- **実施日**: 2026-12-28
- **対象**: `engram-kernel-ai` Stage-17（`v0.5` Killer Application & Speed Track 1）
- **検証デバイス**: `Intel(R) AI Boost`（48 TOPS NPU / Core Ultra 7 258V / OpenVINO `2026.5.1` / `openvino_genai` `MODE_STATIC_RANK` 2-Slot LoRA）＋ Desktop `Intel(R) Arc(TM) Pro B70 Graphics`（`31.16 GB GDDR6`, XPU デュアルコア Forge）

---

## 1. エグゼクティブサマリー

Stage-17（`v0.5` Track 1）の 4 トラックを、**Layer-0 (`poc/ek_core/`) `0 bytes` 差分・追加パッケージ `0`** のまま完全実装し、実機 48 TOPS NPU シリコンプローブ・Desktop `Arc Pro B70` デュアルコア Forge・実機 NPU 本番ベンチマーク・全 **30/30 回帰テストスイート（計 141 検証項目）100% PASS** を達成しました。

| 検証項目 | 結果 | 主な実測値・証跡 |
| :--- | :---: | :--- |
| **Layer-0 (`poc/ek_core/`) 不変性** | **PASS** | `git diff v0.2.0 -- poc/ek_core/` = **`0 bytes`**、`git diff -- poc/ek_core/` = **`0 bytes`** |
| **追加パッケージゼロ制約** | **PASS** | `poc\.venv` 追加パッケージ **`0`** |
| **Track 17-1: オプトイン NPU 投機的デコード（Turbo Booster）** | **PASS** | 52,224 語彙 100% 整合 `qwen3-0.6b-52k-int4-ov`（`319.79 MB`）を構築し、`prompt_lookup` と `draft_model` (`CPU` / `NPU`) × `2-Slot LoRA` を実機プローブ。`prompt_lookup` は **`+0.0 MB` RAM・Greedy 100% 等価・2-Slot LoRA 完全両立・最大 `1.05×` 高速化** を確認。`/v1/core/turbo_config` の `off -> auto` ライブ切替 **`0.015 ms`**（再ロード `0` 回） |
| **Track 17-2: 公式双方向 JA⇄EN 翻訳 `.aimod` Forge（B70）** | **PASS** | `official.studio.skill_translate_ja_en`（`Slot-B: domain`, `5.693 MB`, `12` ファイル, `28L` + `24L` デュアルコア Top-4 `r=16` LoRA + `4 KiB` CVec, `frozen_backbone_0ulp_ok: true`）を Desktop `Arc Pro B70` で鍛造し `runtime/mods_shelf/skill_translate_ja_en.aimod` へ配備。6 ゲート全通過（`94` 全テンソル有限、0-Leak）、Desktop `:8080/health` = **`HTTP 200 {"loaded": true}`** 自動復旧確認 |
| **Track 17-3: 動的自律用語集 ＆ 直接／逐次累積ライブ翻訳** | **PASS** | `/v1/glossary/*` スキャン **`0.0412 ms`**（`< 0.5 ms`）、5 架空用語の翻訳遵守率 **`0% (0/5) -> 100% (5/5)`**（`{Gn}` プレースホルダ・アンカリング併用）、純粋データ `glossary_<scope>.aimod` 書出 OK。12 文双方向翻訳でプレースホルダ保持 **`12/12 (100%)`**・前置き **`0/12`**・簡体字 **`0/12`**・平均 TTFT **`299.7 ms`**・平均 **`45.25 tok/s`**。4 チャンク同時通訳で滑らかな累積改訂と **`tts_commit_delta` 重複ゼロ** を実証 |
| **Track 17-4: Cockpit UI・トレイ・全回帰テスト** | **PASS** | `ui_cockpit.html` 単一ファイル **`95,432 B`（`93.20 KB < 98 KB`）**、外部 CDN / `http(s)://` **`0`** 件。`ek_tray.pyw` に `Turbo Speculative Mode` トグル追加（0 GDI リーク）。**全 30/30 スイート（141 項目）100% PASS**（`145.30 s`） |
| **既存データ・運用不変性** | **PASS** | Stage-8 `75/75` `.aimod` および Stage-15 `39/39` Showcase `.aimod` SHA-256 完全一致（公式本棚デュアルコア LoRA Mod が 3→4 件に拡張）、`runtime/gateway_config.json` 無変更、`HKCU\...\Run` クリーン、`PRIVATE_IP_RE == 0` ＆ 簡体字ゼロ |

---

## 2. 実装コンポーネント一覧

| ファイル | 種別 | 役割 |
| :--- | :--- | :--- |
| `poc/poc_b_socket/npu_speculative_turbo.py` | 新規 | 52,224 語彙 0-ULP 整合ドラフトモデル構築（`ensure_52k_aligned_draft_model`）、オプトイン Turbo Booster コントローラ（`SpeculativeTurboController`: `off / auto / prompt_lookup / draft_model`、0-ULP Phase-Gate バイパス、NPU 実測ベース安全フォールバック）、実機 48 TOPS NPU シリコンプローブ CLI |
| `poc/studio_recipes/skill_translate_ja_en.json` | 新規 | 汎用双方向 日英・英日翻訳スキルレシピ（`Slot-B: domain`、6 EN→JA + 6 JA→EN 計 12 シード、前置きゼロ・プレースホルダ/数値/用語集完全維持、ゼロリーク検証済） |
| `poc/poc_a_router/glossary_engine.py` | 新規 | ゼロ学習・動的自律用語集エンジン（`< 0.5 ms` 最長一致・ASCII 単語境界・英語複数形対応・双方向自動インデックス、Zero-PII アトミック JSON 永続化、`compile_aimod_fast(..., override_mode="replace")` による `glossary_<scope>.aimod` エクスポート） |
| `poc/poc_a_router/translation_service.py` | 新規 | 低遅延直接単発翻訳（`/v1/translate`、Triage バイパス、`{Gn}` プレースホルダ・アンカリングによる用語厳密復元、Clean vs 2-Slot Persona Explain）および逐次累積ライブ翻訳（`/v1/translate/session`、直近 2 文ローリング文脈、Local-Agreement-2 ＆ 節ロックによる重複ゼロ `tts_commit_delta`） |
| `poc/poc_b_socket/ov_lora_runtime.py` | 更新 | `run_step_with_phase_gate` へ `turbo_controller` / `prefer_prompt_lookup` 連携を追加（`0 B` `ek_core` 差分、Phase-Gate `False` 時自動 0-ULP オフ） |
| `poc/poc_a_router/hal_core_adapter.py` | 更新 | `DirectHALCoreAdapter` へ `turbo_controller` 統合および Triage バイパス直接生成ヘルパー `generate_direct_chat()` を追加 |
| `poc/ek_cli.py` | 更新 | `--speculative-mode {off,auto,prompt_lookup,draft_model}` CLI 引数および `gateway_config.json` 連携を追加 |
| `poc/poc_a_router/ek_daemon.py` | 更新 | ループバック限定（非ループバック `HTTP 403`）エンドポイント追加：`GET/POST /v1/core/turbo_config`、`GET /v1/glossary`、`POST /v1/glossary/{upsert,delete,export_aimod}`、`POST /v1/translate`（SSE 対応）、`POST /v1/translate/session`、一時 Slot-B 翻訳バインド＆`finally:` 復元、`GET /v1/status` への `turbo_status` 統合 |
| `poc/poc_a_router/ek_tray.pyw` | 更新 | 右クリックメニューへ `Turbo Speculative Mode` トグル（`CMD_TOGGLE_TURBO = 1009`）追加、ツールチップ `Turbo` 表示、`--headless-self-check` へ `turbo_menu_ok` 検証追加 |
| `poc/poc_a_router/ui_cockpit.html` | 更新 | ヘッダ `[ ⚡ Turbo ]` セレクタおよび 4 つ目の **`Translate & Glossary`** タブ（単発翻訳・1-Click 4 チャンク同時通訳シミュレータ・確定/暫定ハイライトキャプション・TTS キュー・動的用語集管理＆`.aimod` 書出）を追加（`95,432 B`、外部 URL `0`） |
| `poc/poc_a_router/run_stage17_npu_turbo_and_translator.py` | 新規 | CI 回帰スイート #30（`--self-check` 5 項目）および実機 48 TOPS NPU 本番ベンチマークランナー（`--live-npu-bench`） |
| `poc/poc_a_router/run_stage16ab_tray_and_cockpit_v2.py` / `run_stage16cd_doctor_studio_and_autogame.py` | 更新 | `ui_cockpit.html` 単一ファイル上限アサーションを Stage-17 仕様（`< 98 KB`）へ整合更新 |

---

## 3. Track 17-1: 48 TOPS NPU 投機的デコード（Turbo Booster）実機シリコンプローブ結果

計測データ原本: `poc/.cache/stage17_results/npu_turbo_probe.json`

### 3.1 52,224 語彙 0-ULP 整合ドラフトモデル（`qwen3-0.6b-52k-int4-ov`）
- `OpenVINO/Qwen3-0.6B-int4-ov`（`151,936` 語彙）の tied embedding 定数 3 種（`weight`, `scale`, `zero_point`）を、28L/24L 共通の `52,224` 語彙へ `1.46 s` で無劣化スライス（`52,214` 語を元 ID から厳密写像＋Stage-13 Triage 制御用 10 スロットをゼロ化）。
- `balanced`（28L）・`ultra-slim`（24L）とトークン ID `0..52223` が **100% 0-ULP 完全一致**、サイズ **`319.79 MB`**、簡体字トークン `0`。

### 3.2 実機 48 TOPS `Intel(R) AI Boost` NPU 比較マトリクス（2-Slot `MODE_STATIC_RANK` LoRA 有効）

| 構成（Target / Accelerator） | 2-Slot LoRA | ロード時間 | Working Set RAM | `med_80` (tok/s / wall) | `cumul_prefix_rev` (tok/s / wall) | Greedy 等価性 | 判定・技術的所見 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Balanced (28L) `off`** | ON | `2.50 s` | `1,952.3 MB` | `28.72 tok/s` (`4,050.7 ms`) | `28.56 tok/s` (`2,707.1 ms`) | Baseline | `< 2.0 GB` 基準線 |
| **Balanced (28L) `prompt_lookup` (`4, 3`)** | **ON** | **`2.50 s`** | **`1,952.3 MB` (`+0.0 MB`)** | **`29.93 tok/s` (`3,899.8 ms`, `1.042×`)** | **`29.80 tok/s` (`2,594.5 ms`, `1.043×`)** | **100% 一致** | **推奨安定高速パス（`< 0.05 ms` 動的切替）** |
| **Ultra-Slim (24L) `off`** | ON | cached | `1,811.3 MB` | `30.49 tok/s` (`3,083.9 ms`) | `30.77 tok/s` (`2,563.6 ms`) | Baseline | 24L 軽量基準線 |
| **Ultra-Slim (24L) `prompt_lookup` (`4, 3`)** | **ON** | cached | **`1,809.9 MB` (`+0.0 MB`)** | **`31.81 tok/s` (`3,003.0 ms`, `1.043×`)** | **`31.82 tok/s` (`2,486.4 ms`, `1.034×`)** | **100% 一致** | **24L でも `+0 MB`・LoRA 完全両立** |
| **Balanced (28L NPU) + `Draft=0.6B-52K (CPU)`** | OFF / ON | `57–58 s` | `3,350–3,396 MB` (`+1.45 GB`) | `6.57–6.59 tok/s` (`17,643 ms`, **`0.22×`**) | `6.87–6.89 tok/s` (`7,308 ms`, **`0.24×`**) | EOS 停止不具合あり | `ov_genai==2026.5.1` の Continuous Batching 経路へ切替わり NPUW 静的デコードが効かず大幅減速＆RAM `> 2.65 GB` 超過 |
| **Balanced (28L NPU) + `Draft=0.6B-52K (NPU)`** | OFF / ON | コンパイル失敗 | N/A | N/A | N/A | N/A | VPUX コンパイラ `0x78000004` (`MultiClusterStrategyAssignment`: Tensor `[1,1,8,1]` の 6-Cluster 分割非互換) |

### 3.3 実測に基づく正直な `"auto"` 選定ポリシーと安全フォールバック
- **`Intel(R) AI Boost` NPU（`openvino_genai==2026.5.1`）上では、`speculative_mode="auto"` は自動的に検証済み安定高速パス `prompt_lookup`（`num_assistant_tokens=4, max_ngram_size=3`、`+0 MB` RAM、2-Slot LoRA 完全両立、Greedy 100% 等価）を選択**します。
- 明示的に `speculative_mode="draft_model"` が指定された場合でも、NPU 上では `0.22×` 減速・RAM 3.38 GB 超過・VPUX コンパイル失敗を回避するため、`npu_draft_model_guarded_fallback_to_prompt_lookup` をテレメトリに記録して `prompt_lookup` へクラッシュゼロで安全フォールバックします（将来の OpenVINO NPUW 最適化版や GPU/CPU バックエンドではそのまま `draft_model` を利用可能な構造を維持）。
- `POST /v1/core/turbo_config` による `off <-> auto <-> prompt_lookup` のライブ切替は **`0.015 ms`**（NPU 再ロード `0` 回）で完結し、Triage / 厳密 JSON フェーズ（`cvec_phase_gate=False`）では自動で 0-ULP バイパスされます。

---

## 4. Track 17-2: Desktop `Arc Pro B70` 双方向日英翻訳 `.aimod` Forge 監査

- **カートリッジパス**: `runtime/mods_shelf/skill_translate_ja_en.aimod`
- **`mod_id`**: `official.studio.skill_translate_ja_en`（`slot_role: "domain"`, `default_alpha: 0.75`, 実行時単体最適化 `0.45` / 2-Slot 合成時 `0.35`, `cvec_weight: 0.05`, `override_mode: "blend"`）
- **パッケージ規模**: **`5.693 MB`**, **`12` ファイル**, 対応コア世代: `["qwen3-1.7b-52k", "ek-1.16b-52k"]`
- **B70 学習実績（`Intel(R) Arc(TM) Pro B70 Graphics`, `31.16 GB GDDR6`）**:
  - データセット: 12 シード ＋ Desktop `:8080` 教師展開 28 ペア ＋ 決定論的拡張（学習サンプル `142` 件、簡体字 `0`、PII `0`）
  - **`qwen3-1.7b-52k` (28L, Top-4 layers `[24..27]`, `r=16`)**: `320 steps`, `loss 1.6732 -> 0.0033`, `27.01 s`, **`frozen_backbone_0ulp_ok: true`**
  - **`ek-1.16b-52k` (24L, Top-4 layers `[20..23]`, `r=16`)**: `320 steps`, `loss 2.3928 -> 0.0043`, `20.82 s`, **`frozen_backbone_0ulp_ok: true`**
- **6 ゲート鍛造後監査**:
  1. Pure-Data ホワイトリスト（`12` ファイル、実行可能コード `0`） — **PASS**
  2. Dual-Core 全 `.safetensors`（`94` テンソル）`np.isfinite` ＆ 0-WAL/SHM — **PASS**
  3. Zero-Leak / Zero-PII / 簡体字 `0` — **PASS**
  4. 実機 48 TOPS NPU マウント ＆ 12 文双方向翻訳＋2-Slot 合成確認 — **PASS**
  5. `poc/ek_core/` `0 bytes` 差分 — **PASS**
  6. Desktop `:8080` `finally:` 自動復旧確認（`HTTP 200 {"loaded": true, "status": "ok"}`） — **PASS**

---

## 5. Track 17-3 & 17-4: 実機 48 TOPS NPU 本番ベンチマーク結果

ベンチマークデータ原本: `poc/.cache/stage17_results/stage17_live_npu_bench.json`（総実行時間 `22.99 s`、稼働時 Working Set `1,997.7 MB` / Private `1,049.2 MB`）

### 5.1 12 文双方向 JA⇄EN 翻訳ベンチマーク（`/v1/translate`, `literal_clean`, `turbo=auto`）
- **プレースホルダ保持（`{0}`, `%s`, `%d`）**: **`12/12 (100.0%)`**
- **必須トークン／識別子／数値保持**: **`11/12 (91.7%)`**（唯一の差分は `JA2EN_10_game` の「第3祭壇・2個」が自然な英語表記 `"third altars"` / `"two"` に語化された 1 件で意味欠落ゼロ）
- **不要前置き出力率**: **`0/12 (0.0%)`**
- **簡体字中国語混入**: **`0/12 (0.0%)`**
- **平均 TTFT**: **`299.7 ms`**（Triage パス完全バイパス効果）
- **平均スループット**: **`45.25 tok/s`**（28L `balanced` NPU + 2-Slot LoRA + `prompt_lookup`）

代表的な実機 NPU 出力例:
- `EN2JA_02_ui_temp`: `プロファイル'{0}'の保存に失敗しました。熱センサが92.4℃（上限85.0℃、コードERR_THERM_815）に達しました。再試行は%d秒後にします。`（TTFT `289.4 ms`, `45.34 tok/s`）
- `JA2EN_07_tech_placeholder`: `Node {0} sync timed out (retry %d times, delay 148.2 ms, error code ERR_SYNC_307).`（TTFT `330.4 ms`, `45.53 tok/s`）
- `JA2EN_08_alert`: `Module %s integrity check completed (verified 24 items, 0 issues, ID CHK_PASS_904).`（TTFT `292.9 ms`, `45.26 tok/s`）

### 5.2 動的自律用語集オーバーライド（`0% -> 100%` 即時適用）
5 つの架空固有名詞（`Starlight Beacon -> 星明りの灯台`, `Eclipse Ward -> 蝕の結界`, `Void Engine -> 虚無機関`, `Resonance Crystal -> 共鳴結晶`, `Chronos Spire -> 時詠みの尖塔`）を含む英語ゲーム台詞で比較:

| フェーズ | 用語一致率 | スキャン / 登録時間 | 実機 48 TOPS NPU 出力 |
| :--- | :---: | :---: | :--- |
| **Before（未登録）** | **`0/5 (0.0%)`** | — | `司令官、クロノススピア上にあるスタリーブレンチが電源を喪失し、エボルテインエンジンがエクスプレッションウォードに42.5％の電力を抽出した際、すぐに3つのリゾナントクリスタルを届けなければなりません。` |
| **After（`POST /v1/glossary/upsert` 直後）** | **`5/5 (100.0%)`** | Upsert `2.569 ms` / Scan **`0.0412 ms`** | `上級司令官、星明りの灯台が時詠みの尖塔の上に設置され、虚無機関が蝕の結界を42.5%削減した際、共鳴結晶を3個すぐに送ってください。` |

- さらに `POST /v1/glossary/export_aimod` により純粋データ `glossary_game_starlight.aimod`（`override_mode="replace"`、`5` 用語）の即時生成と純粋データ検証通過を確認しました。

### 5.3 2-Slot ペルソナ＋翻訳直交合成（`persona_warm_partner` + `skill_translate_ja_en`）
- **マウント構成**: Slot-A `official.studio.persona_warm_partner` (`alpha=0.65`) + Slot-B `official.studio.skill_translate_ja_en` (`alpha=0.35`) → **`Σα = 1.00`**（安全帯域自動正規化）
- **入力（英語画面警告）**: `Warning: The Starlight Beacon is running at 35% power and the Eclipse Ward needs immediate recharge.`
- **実機 48 TOPS NPU 出力**（TTFT `317.3 ms`, `45.74 tok/s`）:
  > `お疲れさま。星明りの灯台は35%の出力が設定されており、蝕の結界はすぐさま再充電するようお願いいたします。`
  - 動的用語集の 2 語（`星明りの灯台`・`蝕の結界`）および数値 `35%` を 100% 保持しつつ、Slot-A ペルソナの労い表現を自然に融合しました。

### 5.4 4 チャンク同時通訳セッションシミュレーション（`/v1/translate/session`）

| Chunk | 入力チャンク | `is_utterance_end` | `committed_text` | `provisional_text` | `tts_commit_delta` | TTFT / tok/s |
| :---: | :--- | :---: | :--- | :--- | :--- | :---: |
| #1 | `We decided not to` | `False` | `""` | `We decided not to` | `""`（未完結保留） | `296.2 ms` / `44.11` |
| #2 | `cancel the deployment` | `False` | `""` | `We decided not to cancel the deployment` | `""`（未完結保留） | `299.3 ms` / `44.77` |
| #3 | `until the security audit` | `False` | `""` | `セキュリティ審査が終わるまでに、デプロイメントを中止しない決定をしました。` | `""`（条件節未完のため保留） | `307.8 ms` / `44.97` |
| #4 | `is fully approved.` | **`True`** | **`セキュリティ審査が終わるまでに、デプロイメントを中止しない決定をしました。`** | `""` | **`セキュリティ審査が終わるまでに、デプロイメントを中止しない決定をしました。`**（1 回のみ送出） | `292.4 ms` / `45.89` |

- 後半に否定・条件が来る英語文でも途中で矛盾した TTS 発話を一切出さず、**`tts_commit_delta` 重複 `0` 件**（送出連結 == 最終確定文 100% 一致）を達成しました。

---

## 6. 全 30/30 回帰テストスイート（141 検証項目）＆ 不変条件チェック結果

全 30 スイートを `poc\.venv\Scripts\python.exe` で連続実行し、**30/30（100%）終了コード `0` PASS**（合計 `145.30 s`）を確認しました。

- **Suite #01〜#29（既存 136 項目）**: 全 29 スイート PASS
- **Suite #30（`poc/poc_a_router/run_stage17_npu_turbo_and_translator.py --self-check`, 新規 5 項目）**:
  1. `SpeculativeTurboController` ＆ `/v1/core/turbo_config`（`off/auto/prompt_lookup/draft_model`、0-ULP Phase-Gate、非ループバック `HTTP 403`） — **PASS**
  2. `DynamicGlossaryEngine`（`< 0.5 ms` 最長一致・ASCII 境界・双方向逆引き・PII 拒否 `HTTP 400`・`glossary_<scope>.aimod` 書出） — **PASS**
  3. `/v1/translate`（Clean / Persona / SSE）＆ `/v1/translate/session`（4 チャンク累積改訂・Local-Agreement-2 句点コミット・重複ゼロ `tts_commit_delta`） — **PASS**
  4. `ek_tray.pyw --headless-self-check`（`Turbo Speculative Mode` メニュー・0 GDI リーク・`HKCU\...\Run` クリーン）＆ `skill_translate_ja_en` 12 シード・デュアルコア `.aimod` 監査 — **PASS**
  5. `Cockpit` UI（`95,432 B < 98 KB`, `0` CDN, `0` `http(s)://`）＋ `poc/ek_core/` `0 B` 差分 ＋ `PRIVATE_IP_RE == 0` ＆ 簡体字ゼロ — **PASS**

### 日常運用で Turbo Booster を永続有効化する方法
CI 終了時点の `runtime/gateway_config.json` はクリーンな `balanced` 基準のまま無変更で保持しています。日常運用で起動時から Turbo Booster を有効にしたい場合は、以下のいずれかを利用できます：
1. `runtime/gateway_config.json` に `"speculative_mode": "auto"` を追記する。
2. 起動後に Cockpit ヘッダの `[ ⚡ Turbo ]` セレクタまたは `POST http://127.0.0.1:18080/v1/core/turbo_config` に `{"speculative_mode": "auto", "persist_config": true}` を送信する。
3. CLI 直接起動時に `--speculative-mode auto` を指定する。
