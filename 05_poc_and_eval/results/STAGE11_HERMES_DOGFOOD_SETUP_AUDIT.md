# Stage-11 監査レポート: Hermes Agent 日常ドッグフーディング環境構築・高速委任 `Direct-Delegate` モード・常時 `tools` 向け `qa_intercept` ＆ 48 TOPS NPU 実機実証

- **実施日時**: 2026-12-25
- **対象リポジトリ**: `engram-kernel-ai`（基準 `main` HEAD `31b9f2e` + Stage-11 Track 11-A / 11-B / 11-C 未コミット差分）
- **実機環境**:
  - **Tier-0 一次受けゲートウェイ**: `Intel(R) AI Boost` 48 TOPS NPU（Champion `qwen3-1.7b-int4-awq-ov`、`max_context_bucket=2048`、ウォームロード時間 **`2,912.4 ms`**、Private RAM **`973.5 MB`**）
  - **自動継承した上位 LAN プロバイダ**: `architecture-8080`（`http://<LAN_UPSTREAM_HOST>:8080/v1/chat/completions`、モデル `architec-ud-iq4-xs`、`context_length: 262144`、非ブロッキング疎通プローブ `GET /v1/models` → **HTTP 200 / `33.52 ms`**）
- **生データ保存先**: `poc/.cache/stage11_results/stage11_hermes_dogfood_npu.json`（Git 非追跡・LAN IP マスク済み）

---

## 1. エグゼクティブサマリー（KPI ＆ 絶対厳守ガードレール達成状況）

| 評価軸 | 検証項目 | 目標値 / 要件 | 実測値 | 判定 |
| :--- | :--- | :---: | :---: | :---: |
| **Layer-0 純粋性** | `poc/ek_core/` 変更バイト数（`git diff poc/ek_core/`） | `0 B` | **`0 B`**（逆インポート `0` 件） | **PASS** |
| **Hermes 非破壊保護** | `%LOCALAPPDATA%\hermes\config.yaml` (`default`) SHA-256 | 1 bit 不変 | **`c20fc9a7...2b0f07c` 完全一致** | **PASS** |
| **Hermes 非破壊保護** | `profiles\cloud-dev\config.yaml` SHA-256 | 1 bit 不変 | **`f9995f0e...5382e231` 完全一致** | **PASS** |
| **プライバシー隔離** | `.gitignore` `runtime/` 隔離 ＆ Git 追跡ファイル LAN IP | `0` 件 | **`0` 件**（`runtime/` 非追跡隔離） | **PASS** |
| **常駐フットプリント** | Tier-0 NPU デーモン Private RAM | `< 1,024 MB` | **`973.5 MB`** | **PASS** |
| **Track 11-A: Direct-Delegate** | `persona_revoice` vs `direct_delegate=True` レイテンシ短縮 | 3〜4 秒短縮 | **`4,615.8 ms` → `22.5 ms` (`-4,593.2 ms` / `-99.51%`)** | **PASS** |
| **Track 11-A: Direct-Delegate** | 第 3 パス NPU 再発話回数・コードブロック一致・パス復元 | `0` 回 / `100%` | **`0` 回 / `100%` (3/3) / `100%` (3/3)** | **PASS** |
| **Track 11-A: 結晶化 2 周目** | `Direct-Delegate` 結晶化後の 2 周目 `0-Network` 即答 | 上位コール `0` | **`CRYSTALLIZED_HIT` (`0` コール / `2,427.8 ms`)** | **PASS** |
| **Track 11-A: `qa_intercept`** | 常時 `tools` 付与時の本番 `runtime/mods_shelf/` 仕様 QA (4 問) | ローカル即答 | **`4/4` (100%) ローカル即答・事実一致 `4/4`・上位 `0`** | **PASS** |
| **Track 11-A: `qa_intercept`** | 操作／コマンド／Git／`role="tool"` 継続保護 (4 問) | `100%` 透過 | **`4/4` (100%) `PASSTHROUGH_TOOL` (`4.4〜40.8 ms`)** | **PASS** |
| **Track 11-A: `qa_intercept`** | 未知質問 Pass-1 結晶化 → Pass-2 ローカル吸収 (2 問×2) | 結晶化＆吸収 | **Pass-1 `2/2` 結晶化 → Pass-2 `2/2` `CRYSTALLIZED_HIT` (`0` コール)** | **PASS** |
| **Track 11-A: `qa_intercept`** | 曖昧／一般質問の誤横取り抑止 (2 問) | 誤横取り `0` | **`0/2` (`0.0%`・100% `PASSTHROUGH_TOOL`)** | **PASS** |
| **全回帰スイート** | 既存 16 スイート ＋ 新規第 17 スイート（計 76 検証項目） | `17/17` PASS | **`17/17` (76/76) 終了コード `0` PASS** | **PASS** |

---

## 2. 実装サマリー（Track 11-A / 11-B / 11-C）

### 2.1 Track 11-A: 高速委任 `Direct-Delegate`・`qa_intercept`・設定ファイル・Cockpit UI
- **`poc/poc_a_router/host_fsm.py`**:
  - `HostRouterFSM` に `direct_delegate: bool = False`（既定 `False` 後方互換）、`TurnExecutionReport` に `direct_delegate_used: bool = False` を追加。
  - `direct_delegate=True` の委任ターンでは、`Tier3PIIScrubber`・`VerificationGate` 毒応答遮断・`<LOCAL_PATH_N>` 双方向パス復元・`99_user_crystallized.aimod` 自動結晶化を 100% 維持したまま、**第 3 パスの `core.synthesize_with_persona` を完全スキップ**し、上位モデルのコードブロック・表・精密技術回答を無劣化で即返却。
- **`poc/poc_a_router/harness_gateway.py` ＆ `poc/poc_a_router/ek_daemon.py`**:
  - `GatewayConfig` に `direct_delegate: bool` および `tools_triage_mode: "strict_passthrough" | "qa_intercept"` を追加（`/v1/gateway/config` ＆ `/v1/gateway/stats` でライブ切替可能）。
  - `HarnessPassthroughGuard.inspect` に `qa_intercept` モードを追加。① `messages` 末尾付近の `role in ("tool", "function")` / `tool_calls` 継続、② `tool_choice` 強制（`"required"` / `"any"` / 関数 dict）、③ `passthrough_char_threshold` 超過、④ 実行／変更アクション要求（ファイル編集・コマンド実行・Git・Web 検索）を 0 トークン `< 0.5 ms` で即 `PASSTHROUGH_TOOL` 保護。
  - 純粋な知識・仕様質問かつローカル Mod / `ModShelf` / `99_user_crystallized` に明確な根拠がある場合のみ NPU ローカル即答し、根拠不在や無知自覚時は平文の「分かりません」で止めず `PASSTHROUGH_TOOL`（`tools` 付き）へシームレスフォールバック。上位が純粋な仕様回答を返却した場合は PII スクラブ＋`VerificationGate` 検証後に `99_user_crystallized` へ自動結晶化し、Pass-2 からローカル即答へ昇格。
- **`poc/ek_cli.py` ＆ `poc/poc_a_router/ui_cockpit.html`**:
  - `ek_cli.py serve --config-file <json>`、`--direct-delegate` / `--no-direct-delegate`、`--tools-triage-mode` を追加（明示 CLI 引数が設定ファイルより優先）。
  - `ui_cockpit.html`（外部 CDN `0` 件）に **`Direct-Delegate`** 切替スイッチと **`Tools: Strict ⇄ QA-Intercept`** 切替スイッチ、X-Ray の `⚡ Direct-Delegate` バッジを追加。

### 2.2 Track 11-B: Hermes 設定自動引き継ぎ・本番 Mod 本棚・ワンクリック起動ランチャー
- **`.gitignore`**: `runtime/` を追加し、LAN IP を含む実行設定・本番 `.aimod` 本棚・結晶化 Vault・生成 YAML を Git から完全隔離。
- **`poc/scripts/setup_hermes_dogfood.py`**:
  - `%LOCALAPPDATA%\hermes\config.yaml` を読み取り専用（シークレット行事前除去）で解析し、`delegation.provider`（`architecture-8080`）から `api`（`http://<LAN_UPSTREAM_HOST>:8080/v1/chat/completions`）、`default_model`（`architec-ud-iq4-xs`）、`context_length`（`262144`）を自動抽出。`.env` や `auth.json` や API キー行は一切読み取らずコピーもしない。
  - 本番 `runtime/gateway_config.json`、`runtime/99_user_crystallized.aimod`（既存データ保持）、および `runtime/mods_shelf/` に以下 3 パックを高速コンパイル＆純粋データ検証済みで配置（大規模パックの主要シンボルを `manifest.json` の `activation.keywords` へエンリッチし、`poc/ek_core/` 変更 `0 B` のまま 0-token 自動想起精度を確保）：
    1. `engram_kernel_specs.aimod`（34 files / 499 chunks / 2,009 anchors / `1,940.9 ms`）
    2. `godot_csharp_sdk.aimod`（2 files / 32 chunks / 184 anchors / `170.6 ms`）
    3. `architecture_core_docs.aimod`（15 files / 288 chunks / 912 anchors / `960.2 ms`）
  - 隔離プロファイル `%LOCALAPPDATA%\hermes\profiles\engram-local\config.yaml`（`context_length: 262144` 継承・`mcp_servers.engram_kernel` 登録済み）および他プロファイル用 MCP スニペット `runtime/hermes_mcp_snippet.yaml` を生成し、実行前後で `default` / `cloud-dev` の SHA-256 不変を `assert` 証明。
- **`START-ENGRAM-GATEWAY.bat`（リポジトリルート）**:
  - `runtime\gateway_config.json` 未生成時の自動初期構築（`setup_hermes_dogfood.py --install-hermes-profile`）＋ `ek_cli.py serve --config-file runtime\gateway_config.json --open-ui` 起動（`--no-ui` 対応）。

---

## 3. 実機 48 TOPS NPU 定量検証結果

### 3.1 `persona_revoice` (`direct_delegate=False`) vs `direct_delegate=True`（48 TOPS NPU 実測）

| 比較項目 | `persona_revoice` (既定) | `direct_delegate=True` (高速委任) | 改善幅 / 結果 |
| :--- | :---: | :---: | :---: |
| **委任ターン平均レイテンシ (3 問)** | `4,615.78 ms` (`3,968〜5,385 ms`) | **`22.54 ms`** (`16.5〜31.7 ms`) | **`-4,593.24 ms` (`-99.51%`)** |
| **NPU 第 3 パス (`synthesize`) 呼び出し** | `3` 回（1 回/問） | **`0` 回** | **NPU 再発話待ちゼロ** |
| **上位コードブロック・表 完全一致率** | `100.0%` (3/3) | **`100.0%` (3/3)** | **要約劣化ゼロ** |
| **`<LOCAL_PATH_N>` 双方向パス復元率** | `100.0%` (3/3) | **`100.0%` (3/3)** | **100% 復元・秘密鍵 0 B 漏洩** |
| **`99_user_crystallized` 自動結晶化** | 3/3 | **`3/3` (100%)** | **Pass-2 `CRYSTALLIZED_HIT` (`2,427.8 ms` / 上位 `0`)** |

> ※上記ベンチでは上位モックサーバー応答が数 ms のローカル loopback であるため、短縮幅 **`4,593.24 ms`** は純粋に **48 TOPS NPU の第 3 パス口調再発話オーバーヘッド削減分** を直接計測した値です。実 LAN 上位 LLM 接続時にもそのまま 1 委任あたり約 **4.6 秒** の待ち時間が短縮されます。

### 3.2 Hermes 常時 `tools=[terminal, file, web]` 14 ターン（12 質問）実機 NPU シミュレーション

| カテゴリ | ターン | ルート結果 | 上位コール | 平均応答時間 | 判定 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **本番 `runtime/mods_shelf/` 仕様 QA (4 問)** | `QA-1〜QA-4` | `SHELF_RECALLED`: 1, `LOCAL_DIRECT`: 3 | **`0`** | `5,980.7 ms` | **4/4 ローカル即答・4/4 事実一致** |
| **操作・コマンド・Git・`role="tool"` (4 問)** | `ACT-1〜ACT-4` | `PASSTHROUGH_TOOL`: 4 | `4` | **`16.6 ms`** | **4/4 (`100%`) 0-token 透過保護** |
| **未知仕様 Pass-1 (2 問)** | `UNK-1/2-P1` | `PASSTHROUGH_TOOL`: 2（結晶化 `2/2`） | `2` | `55.6 ms` | **2/2 自動結晶化完了** |
| **未知仕様 Pass-2 言い換え (2 問)** | `UNK-1/2-P2` | `CRYSTALLIZED_HIT`: 2 | **`0`** | `2,890.6 ms` | **2/2 ローカル吸収・2/2 事実一致** |
| **曖昧・一般質問 (2 問)** | `AMB-1〜AMB-2` | `PASSTHROUGH_TOOL`: 2 | `2` | `50.2 ms` | **誤横取り `0/2` (`0.0%`)** |
| **合計（全 14 ターン）** | **14 ターン** | ローカルオフロード **`6/14` (`42.86%`)** | `8` (`6` 回削減) | — | **全項目 KPI 100% 達成** |

---

## 4. Hermes Agent からの日常ドッグフーディング起動手順

### 4.1 一次受け NPU ゲートウェイの起動（ワンクリック）
リポジトリルートの `START-ENGRAM-GATEWAY.bat` をダブルクリック、または PowerShell から実行します。

```powershell
# Cockpit UI（Edge --app）付きで常駐ゲートウェイを起動（127.0.0.1:18080）
.\START-ENGRAM-GATEWAY.bat

# ヘッドレス（UI を開かずに常駐起動）
.\START-ENGRAM-GATEWAY.bat --no-ui
```

### 4.2 隔離プロファイル `engram-local` で Hermes Agent を起動
既存の `default` / `cloud-dev` プロファイルには一切影響せず、NPU ゲートウェイ（`Direct-Delegate: ON` + `Tools: QA-Intercept` + MCP `engram_kernel` 登録済み）経由で日常開発を開始できます。

```powershell
hermes -p engram-local
```

### 4.3 任意プロジェクトの追加本棚化・MCP 単独利用
```powershell
# 追加プロジェクトのドキュメントフォルダを本棚（runtime/mods_shelf/）へ追加コンパイル
poc\.venv\Scripts\python.exe poc\scripts\setup_hermes_dogfood.py --add-mod my.proj.docs=C:\path\to\docs

# 既存プロファイルから MCP 一次相談（ek_triage_query）だけ使う場合
# runtime\hermes_mcp_snippet.yaml の内容を任意プロファイルの config.yaml に追記
```

---

## 5. 保護対象プロファイル SHA-256 証明（不変保証）

| 保護対象ファイル | 実行前 SHA-256 | 実行後 SHA-256 | 一致 |
| :--- | :--- | :--- | :---: |
| `%LOCALAPPDATA%\hermes\config.yaml` (`default`) | `c20fc9a78b35f9e3f74a5ecf4c30bc80df0dc7beeb861c8a57b1d829c2b0f07c` | `c20fc9a78b35f9e3f74a5ecf4c30bc80df0dc7beeb861c8a57b1d829c2b0f07c` | **YES** |
| `%LOCALAPPDATA%\hermes\profiles\cloud-dev\config.yaml` | `f9995f0e8453e96d0fcb3c0c51203bc1d481c6b0f9a48f17103c9ac45382e231` | `f9995f0e8453e96d0fcb3c0c51203bc1d481c6b0f9a48f17103c9ac45382e231` | **YES** |
