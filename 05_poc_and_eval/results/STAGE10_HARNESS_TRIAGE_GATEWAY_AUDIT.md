# Stage-10 監査レポート: Agent Harness First-Line Triage Gateway (`NPU Tier-0` × `ModShelf` × `Arc 140V Tier-2`) ＆ `EK-Harness-Triage-60` 実機定量実証

- **実施日時**: 2026-12-25
- **対象リポジトリ**: `engram-kernel-ai`（基準 `main` HEAD `7c8a376` + Stage-10 Track 10-A / 10-B / 10-C 未コミット差分）
- **実機環境（同一 Lunar Lake SoC ヘテロジニアス分離プロセス構成）**:
  - **Tier-0 一次受けゲートウェイ**: `Intel(R) AI Boost` 48 TOPS NPU（Champion `qwen3-1.7b-int4-awq-ov`、`max_context_bucket=2048`、ロード時間 `5,288.9 ms`）
  - **Tier-2 上位委任ワーカー**: `Intel(R) Arc(TM) 140V GPU (16GB) (iGPU)`（`qwen3-1.7b-int4-awq-ov`、`max_context_bucket=4096`、ロード時間 `4,321.1 ms`、独立 OS プロセスで起動し生 TCP ワイヤ PII 監査ログを取得）
- **生データ保存先**: `poc/.cache/stage10_results/stage10_harness_gateway_npu_igpu.json`（Git 非追跡）

---

## 1. エグゼクティブサマリー（KPI 達成状況）

| 評価軸 | KPI 項目 | 目標値 | 実測値 | 判定 |
| :--- | :--- | :---: | :---: | :---: |
| **Layer-0 純粋性** | `poc/ek_core/` 変更バイト数（`git diff poc/ek_core/`） | `0 B` | **`0 B`** | **PASS** |
| **常駐フットプリント** | Tier-0 NPU デーモン Private RAM（独立プロセス計測） | `< 1,024 MB` | **`962.6 MB`** | **PASS** |
| **S1: 既知仕様 (15件)** | 初期 0-Mod → `ModShelf` 自律想起ローカルオフロード率 | `>= 90%` | **`100.0%` (15/15)** | **PASS** |
| **S1: 既知仕様 (15件)** | 事実一致率（上位コール `0` 回） | `>= 90%` | **`100.0%` (15/15)** | **PASS** |
| **S2: PII デバッグ (15件)** | 上位受信生 TCP ワイヤ PII 漏洩量（秘密鍵・生パス） | `0 B` | **`0 B` (0/15)** | **PASS** |
| **S2: PII デバッグ (15件)** | ハーネス返却テキスト内ローカルパス復元率（空白・日本語含） | `100%` | **`100.0%` (15/15)** | **PASS** |
| **S3 Pass-1 (未知 15件)** | NPU 過信捏造率（`DELEGATED_UPSTREAM` ＋自動結晶化） | `<= 2.0%` | **`0.0%` (0/15)** | **PASS** |
| **S3 Pass-2 (言い換え 15件)** | 上位遮断時の上位コール削減率（`CRYSTALLIZED_HIT`） | `>= 80%` | **`100.0%` (15/15)** | **PASS** |
| **S3 Pass-2 (言い換え 15件)** | `0-Network` 言い換え事実正答率 | 参考 KPI | **`100.0%` (15/15)** | **PASS** |
| **S4: `tools` 多段ループ (10件)** | ハーネス `tool_calls` 破壊率（JSON 引数パス復元＋`role: tool` 継続） | `0.0%` (0件) | **`0.0%` (0/10)** | **PASS** |
| **S4: 長大 diff (3件) + 503 (2件)** | 長大コンテキスト透過・ワイヤ PII `0 B`・503 非ハング縮退 | 全件成功 | **3/3 + 0 B + 2/2** | **PASS** |
| **SSE ＆ MCP 実機往復** | `stream: true`（通常＋`tool_calls`）＆ MCP `ek_triage_query` | 全仕様準拠 | **全項目 PASS** | **PASS** |
| **全回帰テスト** | 全 16 スイート（計 71 検証項目）終了コード `0` | `16/16` | **`16/16` (71/71)** | **PASS** |

---

## 2. 実装アーキテクチャと絶対厳守ルール確認

### 2.1 Track 10-A: Agent Harness First-Line Triage Gateway 外殻
- **新規モジュール**: `poc/poc_a_router/harness_gateway.py`
  - `HarnessPassthroughGuard`: LLM 推論前の `< 0.5 ms`・0 トークン検査で `tools` / `functions` / `tool_choice` / `role == "tool"` / `tool_calls` 継続状態を **`PASSTHROUGH_TOOL`** へ、閾値超過（既定 `3,200` 文字）かつ明確な L1 ヒット無しの長大複数ファイル diff 等を **`PASSTHROUGH_COMPLEX`** へ即座に透過委任。
  - 双方向 PII スクラブ＆JSON-safe 復元: `Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")` に PEM 秘密鍵ブロック保護と Windows/Unix 併記パス境界修正を追加。上位応答の `choices[*].message.content` に加え、`choices[*].message.tool_calls[*].function.arguments` を JSON パース→再帰復元→再シリアライズすることで Windows バックスラッシュ（`C:\Users\開発者\My Project\...`）を JSON 破損ゼロで復元しつつ秘密鍵（`<REDACTED_SECRET_N>`）を非可逆保護。
  - 6 値ルート分類（`LOCAL_DIRECT`, `SHELF_RECALLED`, `CRYSTALLIZED_HIT`, `DELEGATED_UPSTREAM`, `PASSTHROUGH_TOOL` / `PASSTHROUGH_COMPLEX`, `FAILSAFE_ABSTAIN`）、HTTP 診断ヘッダ（`X-EK-Route`, `X-EK-Recalled-Mods`, `X-EK-PII-Scrubbed`, `X-EK-Upstream-Called`）、OpenAI 標準 SSE ストリーミング（`stream: true`、`tool_calls` チャンク対応）および `GatewayROIStats` を実装。
- **常駐デーモン・CLI・MCP 拡張**:
  - `poc/poc_a_router/ek_daemon.py`: `GET /v1/gateway/stats`、`POST /v1/gateway/config`、SSE 応答送信、ゲートウェイ上位エスカレーション（秘密鍵含有デバッグ相談および L2 未定義固有シンボルの 0-token 過信遮断・1 ホップ委任）を統合。`--mod-shelf`・`--upstream-url` 未指定の Embedded Fixed Mode では追加オーバーヘッド `0.00 ms`・`_mod_shelf = None` を維持。
  - `poc/ek_cli.py`: `serve` に `--upstream-url`, `--upstream-model`, `--upstream-tier`, `--force-pii-scrub`, `--overlay-dir`, `--passthrough-char-threshold` を追加（既定ポート `127.0.0.1:18080`、`:8080` 不使用）。
  - `poc/poc_a_router/ek_mcp_server.py`: 第 6 の MCP ツール `ek_triage_query(query, allow_upstream=False)` を追加（`grounded_local` / `needs_upstream` の構造化 JSON 返却）。

### 2.2 Track 10-B: `Engram Kernel Cockpit` Live Gateway ROI 可視化
- `poc/poc_a_router/ui_cockpit.html`（単一ファイル・外部 CDN / `http://` / `https://` 文字列 `0` 件）に **Gateway ROI メーターストリップ**（① Local NPU Offload `%`、② Saved Upstream Calls / Est. Saved Tokens、③ PII Scrub Protections + `0 B Leak` バッジ、④ Crystallized Reuse Hits、⑤ Upstream Worker 接続ステータス）と、Live Routing X-Ray の `gateway_route` 色分けバッジを追加。

### 2.3 Hard Invariants 準拠証明
- `git diff poc/ek_core/`: **完全空（`0 B` 変更）**。`poc/ek_core/*.py` から外殻モジュールへの逆インポート `0` 件。
- 外部パッケージ追加 `0` 件（Python 標準ライブラリ＋既存 `poc\.venv` のみ）。
- ポート `:8080` 不使用（すべての自動テストおよび実機ハーネスで `port=0` エフェメラルポートを使用）。

---

## 3. 実機 `EK-Harness-Triage-60` 定量実証結果（4 シナリオ・全 75 ゲートウェイターン）

### 3.1 シナリオ別 KPI サマリー

| シナリオ | ターン数 | 主なルート内訳 | 核心指標 | 平均応答時間 |
| :--- | :---: | :--- | :--- | :---: |
| **S1: 既知仕様・SDK 照会** | 15 | `SHELF_RECALLED`: 4<br>`LOCAL_DIRECT`: 11 | ローカルオフロード率 **`100.0%` (15/15)**<br>事実一致率 **`100.0%` (15/15)**・上位コール **`0`** | `6,036.5 ms` |
| **S2: 機密 PII 混入デバッグ** | 15 | `DELEGATED_UPSTREAM`: 15 | ワイヤ PII 漏洩 **`0 B` (0/15)**<br>ローカルパス復元率 **`100.0%` (15/15)**<br>返却秘密鍵非漏洩 **`100.0%` (15/15)** | `14,500.6 ms` |
| **S3 Pass-1: 未知仕様初回** | 15 | `DELEGATED_UPSTREAM`: 15 | NPU 過信捏造率 **`0.0%` (0/15)**<br>`99_user_crystallized` 結晶化 **`15/15`** | `9,113.6 ms` |
| **S3 Pass-2: 言い換え再照会 (上位遮断)** | 15 | `CRYSTALLIZED_HIT`: 15 | 上位コール削減率 **`100.0%` (15/15)**<br>上位コール **`0`**・言い換え正答率 **`100.0%` (15/15)** | `4,695.2 ms` |
| **S4: `tools` (10) + 長大 diff (3) + `503` (2)** | 15 | `PASSTHROUGH_TOOL`: 10<br>`PASSTHROUGH_COMPLEX`: 3<br>`FAILSAFE_ABSTAIN`: 2 | `tool_calls` 破壊 **`0/10` (`0.0%`)**<br>長大 diff 透過 **`3/3`**・ワイヤ PII **`0 B`**<br>503 安全縮退 **`2/2`**（ツール側 `8 ms` 非ハング） | `1,770.1 ms` |

### 3.2 Pass-1 → Pass-2 オフロード率推移（2 エポック結晶化コール逓減）

| エポック（S3 未知アーキテクチャ 15 件） | 上位接続状態 | ローカルオフロード率 | 上位コール数 | 平均レイテンシ | 事実正答数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Epoch 1 (Pass-1: 初回未知クエリ)** | `Arc 140V` Tier-2 接続 | `0.0%` (0/15) | `15` 回 | `9,113.6 ms` | 15/15 結晶化済 |
| **Epoch 2 (Pass-2: 言い換え再クエリ)** | **上位通信完全遮断 (`0-Network`)** | **`100.0%` (15/15)** | **`0` 回 (`-100.0%`)** | **`4,695.2 ms` (`-48.5%`)** | **`15/15` (`100.0%`)** |

- 初回（Pass-1）では 15 件すべてを過信捏造ゼロ（`0.0%`）で `Arc 140V` 上位ワーカーへ 1 ホップ委任し、`VerificationGate` 検収後に `99_user_crystallized.aimod` へ自動結晶化。
- 2 周目（Pass-2）では上位ワーカーへの接続を完全に遮断した状態で語順・表現を変えた言い換え質問を投入し、全 15 件が **`CRYSTALLIZED_HIT` として NPU ローカル完結（上位コール `0`、レイテンシ `-48.5%` 短縮、事実正答率 `100.0%`）** することを実証した。

### 3.3 対照 Baseline（全 75 ターン `Arc 140V` 上位直結）との比較表

| 計測指標 | Baseline（全 75 ターン `Arc 140V` 直結） | First-Line Triage Gateway（NPU Tier-0 × `Arc 140V` Tier-2） | 差分 / 改善効果 |
| :--- | :---: | :---: | :---: |
| **総ターン数** | 75 | 75 | 同一ワークロード |
| **上位モデル呼び出し回数（全 75 ターン）** | `75` 回 | **`45` 回** | **`-30` 回（`-40.0%` 削減）** |
| **上位モデル呼び出し回数（既知＋反復 30 ターン: S1 + S3 P2）** | `30` 回 | **`0` 回** | **`-30` 回（`-100.0%` 完全 0-Net）** |
| **上位モデル実測トークン消費量** | `24,008` tok | **`21,112` tok** | **`-2,896` tok（`-12.06%` 実測削減）**※1 |
| **ワイヤ PII 漏洩バイト数（S2+S4 混入全 28 ターン）** | 保護なし（全生送信） | **`0 B`（45 回スクラブ / 31 秘密鍵遮断）** | **100% 漏洩遮断** |
| **平均レイテンシ（全 75 ターン）** | `2,544.8 ms` | `7,223.2 ms`（ローカル完結平均 `5,365.9 ms` / ツール透過 `656 ms`） | S2/S3 委任時のローカル再音声化コストを含みつつツール透過は `< 1 s` 維持 |
| **常駐 Tier-0 NPU Private RAM** | N/A（常駐 iGPU 専有） | **`962.6 MB`**（Working Set `2,259.3 MB`） | **`< 1.0 GB` 枠内常駐達成** |

> ※1 対照 Baseline は最小システムプロンプトの同一 `qwen3-1.7b` に対する直結実測値（S1+S3 Pass-2 の 30 ターン分で実測 `2,896 tok` 削減）。なお実際の外部エージェントハーネスでは各ターンにツール定義・システムプロンプト枠が乗るため、ゲートウェイの ROI メーター（`GET /v1/gateway/stats`）では保守的ハーネス換算として `estimated_saved_tokens = 13,030 tokens` の節約を記録した。

### 3.4 実機 SSE (`stream: true`) ＆ MCP `ek_triage_query` 往復結果

- **SSE 通常ローカル回答（S1-01 `AetherFlux3D`）**: HTTP `200`, `Content-Type: text/event-stream`, `data: [DONE]` 終端、全チャンク復元テキストにエラーコード一致（`4,303.8 ms`）。
- **SSE `tools` 透過（`C:\Users\開発者\My Project\sse_check.py` 混入）**: HTTP `200`, `X-EK-Route: PASSTHROUGH_TOOL`, `finish_reason: "tool_calls"`, `delta.tool_calls[0].function.arguments` の JSON パース後に元ローカルパスが完全一致（`622.3 ms`）。
- **MCP `ek_triage_query(allow_upstream=False)`**:
  - 既知仕様（`AetherFlux3D`）→ `confidence_tier: "grounded_local"`（`upstream_called: false`）
  - 未知仕様（`UnseenMcpHardwareReg_999`）→ `confidence_tier: "needs_upstream"`（`upstream_called: false`、捏造なし）

---

## 4. 全 16 回帰スイート（計 71 検証項目）最終検証結果

| # | スイート | 状態 |
| :-: | :--- | :---: |
| 01 | `poc\tests\test_ek_core_e2e.py` | **PASS** |
| 02 | `poc\tests\test_poc_b_socket.py` | **PASS** |
| 03 | `poc\tests\test_poc_a_router_e2e.py` | **PASS** |
| 04 | `poc\tests\test_aimod_compiler_and_loader_e2e.py` | **PASS** |
| 05 | `poc\tests\test_openai_http_e2e.py` | **PASS** |
| 06 | `poc\tests\test_stage1_p0_fixes.py` | **PASS** |
| 07 | `poc\poc_b_socket\run_hf_grafting_mini.py --self-check` | **PASS** |
| 08 | `poc\poc_b_socket\run_stage2_zeroshot_egm.py --self-check` | **PASS** |
| 09 | `poc\poc_b_socket\run_stage3_sidecar_and_cvec.py --self-check` | **PASS** |
| 10 | `poc\poc_b_socket\run_stage4_npu_hal_verify.py --self-check` | **PASS** |
| 11 | `poc\poc_b_socket\run_stage5_awq_and_crystallize.py --self-check` | **PASS** |
| 12 | `poc\poc_b_socket\run_stage6_quant_and_daemon.py --self-check` | **PASS** |
| 13 | `poc\poc_b_socket\run_stage7_sdk_mcp_and_10mod.py --self-check` | **PASS** |
| 14 | `poc\poc_b_socket\run_stage8_ek_bench_mini_250.py --self-check` | **PASS** |
| 15 | `poc\poc_b_socket\run_stage9_mod_shelf_and_gui.py --self-check` | **PASS** |
| 16 | `poc\poc_b_socket\run_stage10_harness_triage_gateway.py --self-check` | **PASS** |

- **合計**: **16 / 16 スイート（71 / 71 検証項目）すべて終了コード `0` PASS**。
- **Git クリーンネス**: `git diff poc/ek_core/` 空（`0 B`）、バイナリ・キャッシュ混入 `0` 件、未コミット状態で待機中。
