# Stage-16C+16D（v0.4 UX Finale）Setup Doctor・GUI Mod Studio・Auto-Game Mode 実機 48 TOPS NPU シリコン監査レポート

- **実施日**: 2026-12-27
- **対象**: `engram-kernel-ai` Stage-16C + Stage-16D（`v0.4` GUI ＆ オンボーディング完結フェーズ）
- **参照設計仕様**: `08_manuals/03_GUI_LAUNCHER_TRAY_AND_COCKPIT_V2_DESIGN_SPEC.md` §2・§5
- **検証デバイス**: `Intel(R) AI Boost`（48 TOPS NPU / OpenVINO `2026.5.1` / `openvino_genai` `MODE_STATIC_RANK` 2-Slot LoRA）

---

## 1. エグゼクティブサマリー

`v0.4` UX ロードマップの完結となる **Stage-16C（Setup Doctor ＆ 1-Click 外部エージェント／SDK オンボーディング）** および **Stage-16D（GUI Mod Studio 非同期鍛造タブ ＆ ヒステリシス付き 3D ゲーム自動共存モード）** を、外部依存追加ゼロ・`poc/ek_core/` `0 bytes` 差分で実装しました。実機 48 TOPS NPU シリコン E2E 監査および全 **29/29 回帰スイート（計 136 検証項目）** の 100% PASS を確認しています。

| 検証項目 | 結果 | 主な実測値・証跡 |
| :--- | :---: | :--- |
| **Layer-0 (`poc/ek_core/`) 不変性** | **PASS** | `git diff -- poc/ek_core/` = **`0 bytes`** |
| **追加パッケージゼロ制約** | **PASS** | `poc\.venv` への追加パッケージ **`0`**（Python 標準 `ctypes` / `winreg` / `zipfile` / `sqlite3` / `threading` / `fnmatch` ＋単一ファイルオフライン HTML のみ） |
| **Track 16-5: Setup Doctor (`/v1/system/doctor`)** | **PASS** | 実機 NPU で `overall_status == "healthy"`、初回 **`165.37 ms`**／キャッシュ応答 **`59.51 ms`**。`Intel(R) AI Boost`・公式デュアルコア 2/2（NTFS ACL 可読）・`.blob` キャッシュ `37` 件・Dual-Core LoRA Mod `3` 件・Hermes `engram-local` 済・上位 `:8080` 疎通 OK（`<LAN_HOST>` 自動マスク）を非破壊診断。全 JSON＆5 種スニペットで **PII / LAN IP / ユーザーパス 0 件** |
| **Track 16-6: GUI Mod Studio (`/v1/studio/*`)** | **PASS** | `_FACT_TOKEN_RE` 欠落トークン検知（`fact_token_dropped:482.5` → 修正後 **`0.18 ms`** PASS）、直列非同期 `cpu-fast` 鍛造 **`1.13 s`**（同時起動時 `HTTP 409 job_already_running` 排他）、4 ゲート自動監査（Pure-Data / `0` WAL・SHM / `6` `.safetensors`・`94` 全テンソル有限 / `0` リーク）合格 → 実機 NPU 即時マウントで **`482.5 V` / `ERR_HELIO_719` 100% 事実想起**、Colab Forge Bundle ZIP（`7,546 B`・4 ファイル・0-PII）生成を確認 |
| **Track 16-7: Auto-Game Mode (`AutoGameWatcher`)** | **PASS** | Win32 `CreateToolhelp32Snapshot` 100 回連続ポーリングで **ハンドルリーク `0`**（`633 -> 633`, 平均 `5.918 ms/poll`）。実機 NPU 上で `Godot_v4.3_win64.exe` 2 回検知 → `balanced (28L)` → `ultra-slim (24L)` 自動切替 **`2,366.4 ms`**（OV ロード `1,379.8 ms`、`persist_config=False` でディスク `gateway_config.json` 無変更）、F5 再起動 1 ポール瞬断で **0 回スラッシング**、終了 3 ポール後 `ultra-slim` → `balanced` 自動復帰 **`2,508.0 ms`**（OV ロード `1,564.3 ms`）。`ek_tray.pyw` に `Auto Game-Mode` トグル追加済み |
| **Track 16-8: `Cockpit v2.1` (`ui_cockpit.html`)** | **PASS** | 単一ファイル **`81,903 bytes`（79.98 KB < 85 KB）**、外部 CDN タグ **`0`**、`http://` / `https://` リテラル **`0`**。3 タブ（`Operations & Mixer` / `Mod Studio` / `Setup Doctor`）＋ヘッダ `Auto-Game` トグル統合 |
| **全回帰テストスイート** | **PASS** | **29/29 スイート（136 検証項目）100% PASS**（`119.31 s`） |
| **既存データ・運用不変性** | **PASS** | Stage-8 `75/75` `.aimod` SHA-256 完全一致、Official Showcase `39/39` SHA-256 完全一致、`runtime/gateway_config.json` = `balanced` 無変更、`AutoGameWatcher` 既定 `enabled=False`、`HKCU\...\Run` クリーン、`PRIVATE_IP_RE == 0` ＆ 簡体字ゼロ |

---

## 2. 実装コンポーネント一覧

| ファイル | 種別 | 役割 |
| :--- | :--- | :--- |
| `poc/poc_a_router/setup_doctor.py` | 新規 | Setup Doctor 診断エンジン（OpenVINO 5 分 TTL キャッシュ付き非破壊検査・NTFS ACL 読込チェック・Dual-Core LoRA 集計・350 ms 上位疎通プローブ・厳格 Zero-PII スクラバー `scrub_pii_text` / `scrub_pii_obj`・5 種オンボーディングスニペット生成・`rescan_shelf` / 保護プロファイル SHA-256 監視付き `ensure_hermes_profile` アクション） |
| `poc/poc_a_router/studio_service.py` | 新規 | GUI Mod Studio サービス層（スターターレシピ一覧、`validate_draft_recipe` リアルタイム `_FACT_TOKEN_RE` 欠落トークン検証＆`domain` `default_alpha > 0.60` 警告、最大 1 ジョブ直列実行 `StudioJobManager`（重複時 `HTTP 409`）・インライン `knowledge_markdown` 同梱・4 ゲート鍛造後自動監査・ログ自動リダクション、`export_colab_forge_bundle` ゼロ PII Colab ZIP 生成） |
| `poc/poc_a_router/auto_game_watcher.py` | 新規 | ゼロサブプロセス Win32 `CreateToolhelp32Snapshot` プロセス列挙（64-bit 安全 `PROCESSENTRY32W`・確実な `CloseHandle` によるハンドルリークゼロ・`get_current_process_handle_count` 計測器付き）、入退室ヒステリシス制御（`enter_polls=2`, `exit_cooldown_polls=3`, `persist_config=False`）および手動切替オーバーライド抑止 |
| `poc/poc_a_router/ek_daemon.py` | 更新 | ループバック限定（`127.0.0.1` / `::1` → 非ループバック `HTTP 403`・Windows TCP RST 防止ボディドレイン付き）の新規 REST ルート（`/v1/system/doctor*`, `/v1/studio/*`, `/v1/core/auto_game_config`）および `GET /v1/status` への `auto_game` 状態統合・手動プロファイル切替フック連携 |
| `poc/poc_a_router/ek_tray.pyw` | 更新 | Win32 右クリックメニューへ **`Auto Game-Mode (3D -> Ultra-Slim)`** チェックマークトグル（`CMD_TOGGLE_AUTO_GAME = 1008`）を追加、`Auto-Game` 発動中ツールチップ表示、および `--headless-self-check` への `auto_game_menu_ok` 検証追加 |
| `poc/poc_a_router/ui_cockpit.html` | 更新 | `Cockpit v2.1` タブ構成化（`Operations & Mixer` / `Mod Studio` / `Setup Doctor`）、ヘッダ `Auto-Game` ピルトグル、Mod Studio レシピエディタ＆赤/緑ファクトトークンハイライト＆非同期鍛造進捗＆Colab ZIP 1 クリック DL、Setup Doctor 6 診断カード＆5 種 1 クリックコピー（`81,903 B`, 外部 URL `0`） |
| `poc/poc_a_router/run_stage16cd_doctor_studio_and_autogame.py` | 新規 | CI 回帰スイート #29（`--self-check` 5 項目）および実機 48 TOPS NPU シリコン E2E 監査ランナー（`--live-npu-audit`） |
| `poc/poc_a_router/run_stage16ab_tray_and_cockpit_v2.py` | 更新 | `ui_cockpit.html` 単一ファイル上限アサーションを Stage-16CD 仕様（`< 85 KB`）へ整合更新 |

---

## 3. 実機 48 TOPS NPU シリコン E2E 監査詳細

監査データ原本: `poc/.cache/stage16cd_results/stage16cd_live_npu_audit.json`（総実行時間 `14.91 s`）

### 3.1 Live Audit 1: Setup Doctor（`GET /v1/system/doctor`）実機診断

エフェメラルループバックポート上で稼働する `Intel(R) AI Boost` 48 TOPS NPU デーモンに対し、実運用 `runtime/mods_shelf/` および実上位ワーカー設定を用いて非破壊診断を実行しました。

| 診断セクション | 実測結果 | 備考 |
| :--- | :--- | :--- |
| **`overall_status`** | **`healthy`** | 初回 `165.37 ms` / キャッシュ後 **`59.51 ms`**（`< 200 ms` 達成・NPU 再ロード `0` 回） |
| **`npu_silicon`** | `ok` (`Intel(R) AI Boost`) | OpenVINO `2026.5.1`、`MODE_STATIC_RANK` 2-Slot LoRA Ready |
| **`dual_core_models`** | `ok` (`balanced` + `ultra-slim` 2/2) | XML/BIN 存在・NTFS ACL 実読込 OK・`triage_v2_manifest.json` 存在・`.blob` キャッシュ **`37` 件** |
| **`mods_and_vault`** | `ok` (Dual-Core LoRA **`3` 件**) | 純粋データ Mod 正常・`99_user_crystallized.aimod` 書込可 |
| **`upstream_and_privacy`** | `ok` (`reachable=True`) | `display_url` = `http://<LAN_HOST>:8080/v1/chat/completions`（生 LAN IP ゼロ） |
| **`agent_integrations`** | `ok` | Hermes `engram-local` 済・Godot C# SDK OK・`aimod-studio` Skill OK・Colab Notebook OK |
| **Zero-PII 全文検査** | **PASS (`0` hits)** | 全 JSON 応答および 5 種スニペット（`openai_python`, `curl_chat`, `mcp_servers_json`, `hermes_cli`, `godot_csharp`）に LAN IP / OS ユーザーパス混入ゼロ |

### 3.2 Live Audit 2: GUI Mod Studio 非同期鍛造 → 実機 NPU 想起 → Colab ZIP

1. **リアルタイム `_FACT_TOKEN_RE` ガード (`POST /v1/studio/validate`)**:
   - `verified_facts` に含まれる数値 `482.5` を意図的に落としたドラフトで `valid=False`, `reason="fact_token_dropped:482.5"` を即座に検出（同時に `slot_role="domain"` かつ `default_alpha=0.80` に対する 2-Slot 推奨警告も出力）。
   - 欠落トークンを修正したドラフトは **`0.18 ms`** で `valid=True` を返却。
2. **直列非同期鍛造 (`POST /v1/studio/jobs`, `backend="cpu-fast"`, インライン `knowledge_markdown`)**:
   - 一時本棚ターゲットへ **`1.13 s`** で鍛造完了。
   - **4 ゲート自動監査**: Gate-1 Pure-Data `True`（`15 files`）、Gate-2 Zero `-wal`/`-shm` `True`、Gate-3 全 `.safetensors`（`6` ファイル / `94` テンソル）`np.isfinite` `True`、Gate-4 Zero-Leak JSON `True`。
3. **実機 48 TOPS NPU マウント ＆ 接地事実想起**:
   - 鍛造直後の `helios_coil_ci.aimod` を実機 NPU へ動的マウントし質問を実行。
   - 実機 NPU 応答: `HeliosCoil-M9 の定格電圧は 482.5 V、異常コードは ERR_HELIO_719 です。`（`482.5`・`ERR_HELIO_719` ともに **100% 完全一致**。検証後に即時アンマウント＆一時領域削除済み）。
4. **Colab Forge Bundle 書き出し (`POST /v1/studio/export_colab_bundle`)**:
   - `helios_coil_ci_colab_bundle.zip`（**`7,546 bytes`**、4 ファイル：`recipe.json`, `assets/knowledge.md`, `Stage15_Aimod_Mod_Studio_Colab.ipynb`, `README_COLAB_FORGE.txt`）を生成し、ZIP 内テキストの Zero-PII を検証後に一時ファイルをクリーンアップ。

### 3.3 Live Audit 3: ヒステリシス付き 3D ゲーム自動共存モード（実機 NPU）

| ステップ | 疑似プロセス状態 | 動作・実測値 | `core_profile` | ディスク `gateway_config.json` |
| :--- | :--- | :--- | :---: | :---: |
| 初期状態 | `explorer.exe`, `python.exe` | 監視有効化（`enter_polls=2`, `exit_cooldown_polls=3`） | `balanced (28L)` | `balanced` |
| Enter Poll 1 | `Godot_v4.3_win64.exe` 出現 | ヒステリシス待機（1/2） | `balanced (28L)` | `balanced` |
| Enter Poll 2 | `Godot_v4.3_win64.exe` 継続 | **自動 NPU 切替 `2,366.4 ms`**（OV ロード `1,379.8 ms`、`persist_config=False`） | **`ultra-slim (24L)`** | **`balanced`（無変更）** |
| F5 瞬断テスト | 1 ポールのみ不在 → 次ポール再出現 | **スラッシング 0 回**（`switch_count` 増分 `0`） | **`ultra-slim (24L)`** | `balanced` |
| Exit Cooldown 1〜2 | 不在 1〜2 ポール目 | クールダウン待機（2/3） | `ultra-slim (24L)` | `balanced` |
| Exit Cooldown 3 | 不在 3 ポール連続達成 | **自動 NPU 復帰 `2,508.0 ms`**（OV ロード `1,564.3 ms`、`persist_config=False`） | **`balanced (28L)`** | **`balanced`（無変更）** |

### 3.4 Live Audit 4: Win32 ハンドルリーク監査 ＆ トレイ統合

- `list_running_process_names_win32()`（`CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)`）を **100 回連続実行**し、プロセスハンドル数 `before=633` → `after=633`（**リーク `0`**、平均 `5.918 ms/poll`）を確認。
- `ek_tray.pyw --headless-self-check` にて 4 状態 GDI `HICON` リーク **`0`**、`CMD_TOGGLE_AUTO_GAME` メニュー連携 `auto_game_menu_ok=True`、`HKCU\...\Run\EngramKernelTray` 未残存を確認。

---

## 4. 全 29/29 回帰テストスイート ＆ 不変条件チェック結果

全 29 スイート（計 136 検証項目）を `poc\.venv\Scripts\python.exe` で連続実行し、**29/29（100%）終了コード `0` PASS**（合計 `119.31 s`）を確認しました。

- **Suite #01〜#28（既存 131 項目）**: 全 28 スイート PASS
- **Suite #29 (`poc/poc_a_router/run_stage16cd_doctor_studio_and_autogame.py --self-check`, 新規 5 項目)**:
  1. Setup Doctor（6 診断・5 スニペット・`<LAN_HOST>` ゼロ PII マスク・非ループバック `403`・保護プロファイル無変更の隔離 Hermes 同期） — **PASS**
  2. GUI Mod Studio（`_FACT_TOKEN_RE` 欠落検知・`domain` alpha 警告・直列非同期 `cpu-fast` 鍛造＋4 ゲート＋`HTTP 409` 排他・ゼロ PII Colab ZIP） — **PASS**
  3. `AutoGameWatcher` ヒステリシス（`enter_polls=2`, `exit_cooldown_polls=3`, `persist_config=False`, 手動オーバーライド抑止＆復帰、Win32 100 回 0 ハンドルリーク） — **PASS**
  4. `ek_tray.pyw --headless-self-check`（`Auto Game-Mode` メニュー統合・0 GDI リーク・`HKCU\...\Run` クリーン） — **PASS**
  5. `Cockpit v2.1`（`81,903 B < 85 KB`, 0 CDN, 0 `http://`/`https://`）＋ `poc/ek_core/` `0 B` 差分 ＋ `75/75` Stage-8 ＆ `39/39` Official Showcase 整合性 ＋ `PRIVATE_IP_RE == 0` ＆ 簡体字ゼロ — **PASS**

### 最終不変条件チェック

| 不変条件 | 結果 |
| :--- | :---: |
| `git diff -- poc/ek_core/` == `0 bytes` | **OK (`0 bytes`)** |
| Stage-8 `75/75` `.aimod` SHA-256 事前事後完全一致 | **OK (`75/75`)** |
| Official Showcase `39/39` `.aimod` SHA-256 事前事後完全一致 | **OK (`39/39`)** |
| `runtime/gateway_config.json` が `balanced` (`qwen3-1.7b-52k-triage-v2-int4-ov`) 無変更 | **OK** |
| `AutoGameWatcher` 既定 `enabled=False` | **OK** |
| `HKCU\...\Run\EngramKernelTray` 未残存 | **OK** |
| Desktop `:8080/health` 疎通確認 | **HTTP 200 確認**（※本作業は Desktop 側を一切操作せず。作業開始時は `HTTP 200 {"loaded": true, "status": "ok"}`、アイドル経過後は `HTTP 200 {"loaded": false, "status": "loading"}` を返却） |
| 追加・更新ファイル内 `PRIVATE_IP_RE` / OS ユーザーパス / 簡体字混入 | **OK (`0 hits`)** |
