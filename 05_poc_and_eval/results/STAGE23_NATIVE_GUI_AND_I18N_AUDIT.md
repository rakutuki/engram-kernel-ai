# Stage-23 (`v0.7.1`) Native Desktop GUI・`< 0.2 s` ライブ NPU 起動進捗・`日本語 ⇄ English` 切替 監査レポート

- **対象リリース**: `engram-kernel-ai v0.7.1`（Stage-23 / Suite #35）
- **ベースラインコミット**: `7fc5ff1`（`v0.7.0` Public Beta）
- **監査結果**: **全 35/35 リグレッションスイート（計 166 検証項目）PASS**・`poc/ek_core/` 変更 **`0 bytes`**・追加 pip パッケージ **`0`**・外部 URL **`0`**・簡体字混入 **`0`**・PII / プライベート LAN IP 漏洩 **`0`**

---

## 1. 実装サマリー（Track 23-1 〜 23-5）

### Track 23-1: `< 0.2 s` 早期 HTTP バインド（`startup_phase`）＆ クライアント切断ログ静音化
- **対象ファイル**: [`poc/poc_a_router/ek_daemon.py`](../../poc/poc_a_router/ek_daemon.py), [`poc/ek_cli.py`](../../poc/ek_cli.py)
- **内容**:
  - `ResidentMicroDaemonServer` に遅延ブートローダー（`runtime=None` + `runtime_loader`）とライフサイクル管理（`startup_phase`: `loading_core` → `warming_up` → `ready` | `error`）を追加しつつ、既存のロード済み `ResidentKernelRuntime` 渡し呼び出しとは 100% 後方互換を維持。
  - `ek_cli.py serve` で OpenVINO NPU パイプラインのロード・ウォームアップ（約 27 秒）より先に `127.0.0.1:18080` をバインドし、起動開始から **`28.65 ms`（`< 0.2 s`）** で `/health`・`/v1/status`・`/ui`・`/v1/ui/prefs` が `HTTP 200` 応答を返すように改善。
  - ロード中に推論／変更系エンドポイント（`/v1/chat/completions` 等）へアクセスされた場合は `HTTP 503`（`{"error": "core_loading", "ready": false, "retry_after_sec": 2}` ＋ `Retry-After: 2`）を安全返却。
  - `_QuietThreadingHTTPServer` による `handle_error` オーバーライドと `_send_html` / `_send_json` / `_send_sse` のガードにより、`WinError 10053` / `10054` / `BrokenPipeError` による無害なローカル切断トレースバックを **`0` 行**へ静音化。

### Track 23-2: 共有バイリンガル辞書＆設定永続化（`ja ⇄ en`）
- **対象ファイル**: [`poc/poc_a_router/ui_i18n.py`](../../poc/poc_a_router/ui_i18n.py)
- **内容**:
  - Python 標準ライブラリのみで 110 キー完全一致（`set(STRINGS["ja"]) == set(STRINGS["en"])`）の共有日英辞書を構築（簡体字検出 **`0` 件**）。
  - Windows `GetUserDefaultUILanguage()`（`0x0411 -> ja`, `0x0409 -> en`）＋ `locale.getlocale()` フォールバックによる OS ロケール自動判定を実装。
  - `runtime/ui_prefs.json`（`.gitignore` および `export_public_repo.py` 除外対象）への原子的な UTF-8 保存・読込およびデーモン `/v1/ui/prefs` 同期を提供。

### Track 23-3: 依存ゼロ・ダークスレート Native Desktop Cockpit（`~20 MB` 表示 / `0 MB` 終了解放）
- **対象ファイル**: [`poc/poc_a_router/ek_gui.pyw`](../../poc/poc_a_router/ek_gui.pyw)
- **内容**:
  - Python 3.13 同梱の `tkinter` / `tkinter.ttk`（Tcl/Tk `8.6`）のみで 4 タブ（概要・コア制御／Mod管理・ミキサー／翻訳・用語集／診断・詳細ツール）を実装。
  - **重要最適化**: 同一ディレクトリの `ui_i18n.py` を `importlib` で軽量直接ロードし、`poc_a_router/__init__.py` 経由の重量級パッケージ連鎖インポートを回避（ヘッドレス自己診断プロセス全体の Private RAM を `502.3 MB` → **`29.3 MB`** へ約 17 分の 1 に圧縮）。
  - `ProxyHandler({})` によるプロキシ非干渉ループバック通信、Per-Monitor v2 High-DPI 対応、Win32 Named Mutex（`Local\EngramKernelNativeGui_v07`）＋ `FindWindowW` / `EnumWindows` による単一インスタンス前面フォーカス、非ブロッキングワーカースレッド＋キューポンプ、およびウィンドウ閉鎖（`[×]`）時の完全プロセス終了（**UI メモリ `0 MB` 解放**・トレイ常駐継続）を実装。
  - 1 クリック `[日本語 | EN]` トグルによる全タブ・ヘッダー・ラベルのライブ切替速度は **`14.41 ms`（JA→EN） / `3.41 ms`（EN→JA）**（目標 `< 50 ms`）。

### Track 23-4: トレイ常駐・ランチャー・Web `/ui` 互換・ドキュメント同期
- **対象ファイル**: [`poc/poc_a_router/ek_tray.pyw`](../../poc/poc_a_router/ek_tray.pyw), [`OPEN-ENGRAM-GUI.bat`](../../OPEN-ENGRAM-GUI.bat), [`poc/poc_a_router/ui_cockpit.html`](../../poc/poc_a_router/ui_cockpit.html), [`poc/scripts/export_public_repo.py`](../../poc/scripts/export_public_repo.py), [`README.md`](../../README.md), [`README.ja.md`](../../README.ja.md), [`docs/RESEARCH_CHRONOLOGY_JA.md`](../../docs/RESEARCH_CHRONOLOGY_JA.md), [`GEMINI.md`](../../GEMINI.md)
- **内容**:
  - `ek_tray.pyw` の既定 `CMD_OPEN_UI`（ダブルクリックおよび先頭メニュー）をネイティブ GUI（`ek_gui.pyw`）起動へ切替え、二次項目に `ブラウザで Web Mod Studio (/ui) を開く`（`CMD_OPEN_WEB_UI`）と `表示言語: 日本語 ⇄ English`（`CMD_TOGGLE_LANG`）を追加。全 15 メニュー項目およびツールチップを日英動的ローカライズ。
  - 対話起動（`START-ENGRAM-TRAY.bat`）時は `< 0.2 s` でネイティブ GUI を自動表示して NPU 起動進捗バーを提示し、Windows ログイン自動起動（`build_login_autostart_command`）には `--minimized` を自動付与してログイン時のポップアップを防止。
  - 純粋 ASCII + CRLF の `OPEN-ENGRAM-GUI.bat` を追加（トレイ／デーモン未起動時は `--ensure-tray` でバックグラウンド起動）。
  - Web Cockpit (`ui_cockpit.html`) に `[JP | EN]` トグルと非ブロッキング起動進捗バナー（`#boot-progress-banner`）を追加しつつ **`112,879 B`**（上限 `122,880 B` 以下・外部 URL `0`）を維持。
  - `export_public_repo.py` で `runtime/ui_prefs.json` を除外対象に追加。`README.md` / `README.ja.md` は現行キャッチコピー・英語 SVG・15 秒デモ非掲載・一般化 C# SDK 表記を維持したまま更新。

---

## 2. 検証結果（Suite #35 ＆ 全 35/35 回帰スイート）

### Suite #35 (`poc/poc_a_router/run_stage23_native_gui_and_i18n.py --self-check`)

| Check | 検証項目 | 結果 | 主な実測値 |
| --- | --- | --- | --- |
| Check 1 | `< 0.2 s` 早期 HTTP バインド・`503` ガード・切断トレースバック静音化 | **PASS** | 初回 `/v1/status` **`28.65 ms`**, `Retry-After: 2`, 切断トレースバック **`0` 行** |
| Check 2 | `ui_i18n.py` キー一致・ロケール判定・設定往復・簡体字 `0`・HTML/BAT 検査 | **PASS** | `110` キー完全一致, `ui_cockpit.html = 112,879 B`, 簡体字 **`0`**, BAT 純 ASCII+CRLF |
| Check 3 | ネイティブ GUI ヘッドレス起動・`JA ⇄ EN` 切替・RAM 予算・終了解放 | **PASS** | `exit_code = 0`, Private RAM **`29.3 MB`** (`< 45 MB`), `JA→EN 14.41 ms` / `EN→JA 3.41 ms`, 残留 UI プロセス **`0`** |
| Check 4 | トレイ日英メニュー・`CMD_OPEN_UI -> ek_gui.pyw`・`--minimized` 自動起動ガード | **PASS** | GDI リーク **`0`**, バイリンガル `15` 項目, `--minimized` 付与確認, HKCU 未改変 |
| Check 5 | Stage-21 公開ゲート 5/5・クリーン公開エクスポート・`poc/ek_core/` 0 B 差分 | **PASS** | `217` クリーンファイル監査 PASS, `ek_core` 差分 **`0 B`**, `ui_prefs.json` 除外確認 |

### 全 35/35 リグレッションスイート一括検証

- **実行結果**: **`35 / 35 PASS`**（総所要時間 `223.3 s`、全スイート終了コード `0`）
  - `poc/tests/` 6 スイート（`#01`〜`#06`）: **6/6 PASS**
  - `poc/poc_b_socket/` 21 スイート（`#07`〜`#27`）: **21/21 PASS**
  - `poc/poc_a_router/` 8 スイート（`#28`〜`#35`: Stage-16AB 〜 Stage-23）: **8/8 PASS**

---

## 3. 不変条件（Hard Invariants）最終チェック

- `git diff v0.2.0 -- poc/ek_core/` および `git diff -- poc/ek_core/`: **`0 bytes`**
- 追加 pip パッケージ（`poc\.venv` / `requirements-runtime.txt`）: **`0`**
- `runtime/gateway_config.json`・Stage-8 `.aimod`（75/75）・`runtime/mods_shelf/` 公式カートリッジ: **完全不変**
- Git コミット / GitHub・HF へのプッシュ: **未実行（独立監査のためローカル作業ツリーを未コミットのまま保持）**
