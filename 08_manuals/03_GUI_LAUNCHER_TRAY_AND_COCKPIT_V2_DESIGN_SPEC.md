# GUIランチャー・タスクトレイ常駐スーパーバイザ ＆ Cockpit v2.1 設計仕様書（Stage-16A〜16D / v0.4.0 全実装完了）

本書は、`engram-kernel-ai`（v0.3.0 基盤 → **v0.4.0 にて全 4 サブステージ実装・29/29 スイート実機検証完了**）の「外部依存ゼロ・省メモリ・`poc/ek_core/` 不変」というマイクロカーネル原則を維持したまま、黒いコンソール窓や CLI コマンド操作を不要化する **Windows 11 タスクトレイ常駐ランチャー（`Engram Tray Supervisor`）** および **3 タブ統合管理 GUI（`Engram Kernel Cockpit v2.1`）** の設計仕様を定義します。

---

## 1. 背景と設計原則

Stage-15（`v0.3.0`）までの開発により、48 TOPS NPU 上での 2 コア体制（`balanced` 28L 万能標準コア ＆ `ultra-slim` 24L `~39.4 tok/s` ゲーム共存コア）、`0.013 ms` ゼロ再コンパイル 2-Slot LoRA、および `.aimod` Mod Studio が完成しました。一方で日常運用と一般開発者への導入においては、以下の 4 つの UX 課題が残っていました。

1. **コンソール窓の常時占有**: `START-ENGRAM-GATEWAY.bat` 起動中、タスクバーにコマンドプロンプト窓が残り続け、誤って閉じると `:18080` ゲートウェイが停止する。
2. **コアプロファイル切替の手間**: `balanced`（日常開発）と `ultra-slim`（3D ゲーム同時起動）の切替に CLI（`promote_gateway_model.py --set-profile`）実行とデーモン手動再起動が必要。
3. **2-Slot LoRA 重ね掛け調整と `.aimod` 導入の CLI 依存**: `default_alpha` や `cvec_weight` の微調整に `manifest.json` の手編集が必要であり、配布用 `.aimod.zip` のドラッグ＆ドロップ安全導入 UI がない。
4. **初回セットアップ診断とレシピ作成の敷居**: NPU ドライバ認識・外部エージェント接続設定・Mod Studio レシピ作成を GUI だけで完結できない。

これらを解決するため、以下の **4 大不変制約** のもとで 3 層 GUI 基盤を構築します。

- **Layer-0 完全不変**: `poc/ek_core/` は `0 bytes` 差分を維持する。
- **`poc\.venv` 追加パッケージゼロ**: Electron / Tauri / PyQt / `pystray` 等の外部 GUI ライブラリは一切追加せず、Python 標準 `ctypes`（Win32 API）＋ `pythonw.exe` ＋ 単一ファイルオフライン HTML（Edge `--app` フレームレス窓）のみで実装する。
- **ループバック厳格隔離**: プロファイル切替・Mod インポート・パラメータ保存等の管理系 REST API はすべて `127.0.0.1` ループバック限定とし、外部ネットワークからの操作を遮断する。
- **プロセス安全制御**: 全体 `taskkill /IM python.exe` を絶対に使用せず、スーパーバイザが保持する子 PID（および専用ジョブ／ミューテックス）単位でクリーンにライフサイクルを制御する。

---

## 2. システム全体アーキテクチャ（4 段階ロードマップ）

実装は以下の 4 サブステージに分割し、まず日常運用で最も効果の大きい **Stage-16A + Stage-16B** を先行実装します。

| サブステージ | コンポーネント | 主な提供機能 |
| :--- | :--- | :--- |
| **Stage-16A** | `ek_tray.pyw` + `START-ENGRAM-TRAY.bat` + `/v1/core/switch_profile` | コンソール窓ゼロのタスクトレイ常駐、状態別動的トレイアイコン、トレイ＆UI からの **約 1.5 秒 NPU コアホット切替（`balanced` ⇄ `ultra-slim`）**、UAC 不要のログオン自動起動トグル |
| **Stage-16B** | `Cockpit v2` (`ui_cockpit.html` + `ek_daemon.py`) | **2-Slot LoRA & CVec ライブミキサー**（合計 `alpha` バジェット警告・自動正規化・`< 1 ms` プレビュー・カートリッジ保存）、**`.aimod.zip` ドラッグ＆ドロップ純粋データ検査インストーラ** |
| **Stage-16C** | `Setup Doctor` (`/v1/system/doctor` + 初回診断タブ) | NPU デバイス／キャッシュ／上位疎通の 5 項目ワンクリック診断、Hermes / MCP / OpenAI 互換 / Godot 4 C# 接続スニペットの 1 クリック生成・コピー |
| **Stage-16D** | `GUI Mod Studio` (`/v1/studio/jobs`) + `Auto-Game Mode` | ブラウザ上のレシピフォーム＆事実トークンリアルタイム検証、非同期 B70 / Colab バンドル鍛造ジョブ管理、3D ゲーム起動検知時の自動 `ultra-slim` 退避 |

---

## 3. Stage-16A 詳細設計：タスクトレイ常駐スーパーバイザ ＆ 1.5秒コアホット切替

### 3.1 `TraySupervisor`（`poc/poc_a_router/ek_tray.pyw`）と `START-ENGRAM-TRAY.bat`

`START-ENGRAM-TRAY.bat` は `poc\.venv\Scripts\pythonw.exe poc\poc_a_router\ek_tray.pyw` を非ブロッキング（`start ""`）で起動して即座に終了するため、黒いコンソール窓は一切残りません（従来のコンソール直視デバッグ用 `START-ENGRAM-GATEWAY.bat` も互換維持します）。

1. **単一インスタンス排他と前面復帰**:
   - Win32 Named Mutex（`Local\EngramKernelTraySupervisor_v04`）を取得。既に起動中の場合は新規プロセスを作らず、`http://127.0.0.1:18080/ui` を Edge `--app` モードで開いて正常終了する。
2. **純粋 Win32 `ctypes` トレイアイコン（外部画像ファイル不要の GDI メモリ描画）**:
   - `user32` / `shell32` / `gdi32` のみを用いて 16x16 / 32x32 DPI 対応アイコンをメモリ生成し、`Shell_NotifyIconW` で通知領域へ登録する。
   - デーモン `/v1/status` ポーリング（平時 3 秒間隔、切替中 300 ms 間隔）に応じてアイコン配色とツールチップ文字列（例：`Engram Kernel [:18080] Balanced (28L) | NPU | 2 Mods`）を動的更新する。
     - **アンバー（起動・コア切替中）**: NPU モデルロード／ウォームアップ中
     - **ブルー（`balanced` 稼働中）**: 28L 万能標準プロファイル正常待機
     - **エメラルド（`ultra-slim` 稼働中）**: 24L ゲーム共存高速プロファイル正常待機
     - **レッド（停止・エラー）**: 子プロセス異常終了またはポート競合
3. **子プロセス管理とログローテーション**:
   - 初回起動時に `runtime/gateway_config.json` が未生成であれば `setup_hermes_dogfood.py --install-hermes-profile` を自動実行する。
   - `ek_cli.py serve --config-file runtime/gateway_config.json` を `creationflags=subprocess.CREATE_NO_WINDOW` で起動し、標準出力・標準エラーを `runtime/logs/ek_daemon.log`（最大 `2 MB × 2` 世代ローテーション）へ記録する。
4. **トレイ右クリックメニュー構成（ネイティブ Win32 PopupMenu）**:
   - **Open Engram Cockpit (`/ui`)**（トレイアイコン左ダブルクリックでも起動）
   - セパレータ
   - **Core: ● Balanced (28L Standard - 1.52B)**
   - **Core: ○ Ultra-Slim (24L Gaming - ~40 tok/s)**
   - セパレータ
   - **Open Daemon Log (`ek_daemon.log`)**
   - **Run at Windows Login**（`HKCU\Software\Microsoft\Windows\CurrentVersion\Run` の `EngramKernelTray` エントリ登録／解除チェックマーク、管理者権限不要）
   - **Restart NPU Daemon**
   - **Quit Engram Kernel**（デーモンへグレースフル停止を送り、子 PID のみを確実に終了させてトレイアイコンを除去）
5. **ヘッドレス検証モード（CI / 自動テスト用）**:
   - `--headless-self-check` フラグを備え、GUI セッションをブロックせずにメニュー状態機械・GDI HICON 生成／破棄・自動起動レジストリコマンド生成・子プロセス起動／停止ロジックを単体検証できるようにする。

### 3.2 無切断コアプロファイル・ホット切替（`POST /v1/core/switch_profile`）

トレイ右クリックと Cockpit v2 ヘッダ双方から同一の仕組みで `balanced` ⇄ `ultra-slim` を約 1.5〜2.0 秒で切り替えます。

- **エンドポイント**: `POST /v1/core/switch_profile`
- **リクエスト JSON**:
  ```json
  {
    "core_profile": "ultra-slim",
    "persist_config": true
  }
  ```
- **アトミック切替シーケンス（`ResidentKernelRuntime.switch_core_profile`）**:
  1. `self._lock`（`RLock`）を獲得し、現在進行中の推論・トリアージリクエストがあれば完了するまで待機（進行中リクエストの途中切断ゼロ）。
  2. 既に同一 `core_profile` が稼働中であれば再ロードせず `noop: true` で即座に `200 OK` を返す。
  3. **二重 Working Set ピーク防止**: 新しい OpenVINO パイプラインをロードする**前**に、現在の `self._hal_backend.close()` と旧 `lora_bridge` 解放を実行し、`gc.collect()` で NPU デバイスメモリとホスト Working Set を一旦返却する（これにより 28L + 24L が同時にメモリへ乗る瞬間を作らない）。
  4. 指定された `core_profile`（`"balanced"` → `qwen3-1.7b-52k-triage-v2-int4-ov` / `"ultra-slim"` → `ek-1.16b-52k-v3-triage-v2-int4-ov`）で新しい `DirectHALCoreAdapter` + `OpenVINOEngineBackend` + `OpenVINOLoRARuntimeBridge`（2-Slot `MODE_STATIC_RANK`）を構築し、`warmup_triage_prefill()` を実行する（Warm キャッシュヒット時 `~1.5 s`）。
  5. **マウント中 Mod の自動マルチティア再解決**: 現在マウントされている `load_order`・`Pinned`・`Auto-Paged` 状態をそのまま維持したまま、`ProfileConfig(active_core_family=new_family)` で `AimodLoader.activate_profile()` と `lora_bridge.sync_from_mount()` を呼び出す。これにより装着中のデュアルコア `.aimod` が自動的に `adapters/qwen3-1.7b-52k/` ⇄ `adapters/ek-1.16b-52k/` へ切り替わる。
  6. `persist_config=True` の場合は `runtime/gateway_config.json`（バックアップ保存付き）の `ov_model` / `core_profile` を更新する。
  7. 切替所要時間 `elapsed_ms`、新 `core_profile`、`active_core_family`、`active_lora_slots` を JSON で返却する。万一インプロセス再確保で OpenVINO ドライバ例外が発生した場合は旧プロファイルへの自動フォールバックを試み、トレイ管理下では終了コード `42` によるクリーンプロセス再起動フォールバックもサポートする。

---

## 4. Stage-16B 詳細設計：Cockpit v2（2-Slot LoRA ライブミキサー ＆ D&D 安全導入）

### 4.1 2-Slot LoRA & Control Vector ライブミキサー（`POST /v1/mods/tune`）

再学習ゼロで装着中カートリッジの文体強度（`alpha`）と Control Vector 強度（`cvec_weight`）を調整し、2-Slot 重ね掛け時の残差過増幅を防止します。

- **エンドポイント**: `POST /v1/mods/tune`
- **リクエスト JSON**:
  ```json
  {
    "mod_id": "official.studio.persona_tactical_navigator",
    "alpha": 0.55,
    "cvec_weight": 0.05,
    "persist": false,
    "reset_default": false,
    "normalize_two_slot_budget": false
  }
  ```
- **動作仕様（`poc/ek_core/` 変更 `0 bytes`）**:
  1. **バリデーション**: `alpha` は `0.00 〜 1.25`、`cvec_weight` は `0.00 〜 0.15` の範囲にクランプ／検証する。
  2. **ライブプレビュー（`persist: false`, `< 1 ms`）**: `ResidentKernelRuntime` 内のランタイムオーバーライド辞書（`_runtime_alpha_overrides`, `_runtime_cvec_overrides`）を更新し、`OpenVINOLoRARuntimeBridge.bind_slots()` および HAL Control Vector ポートへ即座に反映する。ディスク上の `.aimod` ファイルは書き換えないため、読み取り専用テスト Mod でも即座に試聴可能。
  3. **カートリッジ永続保存（`persist: true`, `< 5 ms`）**: 対象 Mod の `manifest.json` を開き、初回変更時に `studio_meta.original_default_alpha` と `studio_meta.original_cvec_weight` を自動退避したうえで、`components.sidecar_lora.default_alpha` と `components.persona_cvec.weight` を原子的に書き戻す（プライベート IP ゼロ検査付き）。
  4. **初期値リセット（`reset_default: true`）**: ランタイムオーバーライドをクリアし、`studio_meta.original_*` が保存されていれば元の鍛造時初期値へ戻す。
  5. **2-Slot バジェット自動正規化（`normalize_two_slot_budget: true`）**: Slot-A（`base_lang`）と Slot-B（`domain`）が両方有効で `alpha_A + alpha_B > 1.00` のとき、両者の相対比率を保ったまま合計がちょうど **`1.00`**（または指定 `target_budget`, 既定 `1.00`）になるよう両スロットの `alpha` を一括スケーリングする。
  6. **レスポンス**: 更新後の `active_lora_slots`、`active_cvec_mods`、合計 `combined_lora_alpha`、およびバジェット判定ステータス（`"safe"` `<= 1.05` / `"caution"` `1.05..1.15` / `"over_amplified"` `> 1.15`）を返す。

### 4.2 `.aimod.zip` ドラッグ＆ドロップ純粋データ安全導入（`POST /v1/mods/import`）

外部から入手した `.aimod.zip` アーカイブ（またはローカルパス指定）を、厳格な純粋データ検疫を通したうえで `runtime/mods_shelf/` へ導入します。

- **エンドポイント**: `POST /v1/mods/import`
- **リクエスト JSON**:
  ```json
  {
    "filename": "my_custom_pack.aimod.zip",
    "zip_base64": "<Base64 payload>",
    "overwrite": true,
    "mount": false,
    "pin": false
  }
  ```
  （※同一 PC 上の既存フォルダを取り込む `source_dir` 指定モードも併せてサポート）
- **多層セキュリティ検疫パイプライン**:
  1. **サイズ＆Zip Slip 事前遮断**: アーカイブ上限 `64 MB`（展開後合計上限 `128 MB`）。ZIP エントリ名に `..`・絶対パス・ドライブレター・シンボリックリンクが含まれる場合は展開前に即 `HTTP 400` で拒否。
  2. **拡張子プレフィルタ（展開前検査）**: ZIP 内の全ファイルエントリの拡張子を走査し、`ALLOWED_PURE_DATA_EXTS = {".safetensors", ".egm", ".db", ".json", ".vec"}` 以外のファイル（`.py`, `.dll`, `.exe`, `.bat`, `.ps1`, `.pkl` 等；OS 自動生成の `.DS_Store` / `Thumbs.db` のみ自動スキップ可、実行可能拡張子は即拒否）が 1 つでもあれば **1 バイトもディスクに書き出さず `HTTP 403 mod_security_violation` で遮断** する。
  3. **ワークスペース内ステージング展開（NTFS `%TEMP%` ACL 罠回避）**: OS の `%TEMP%` ではなく `poc/.cache/mod_imports/<uuid>/` 配下に展開し、`manifest.json` の存在・スキーマ・プライベート IP ゼロリーク検証を実行する。
  4. **SQLite 読み取り専用安全化 & Layer-0 純粋データ監査**: `memory/*.db` が存在する場合は `PRAGMA wal_checkpoint(TRUNCATE)` ＋ `PRAGMA journal_mode=DELETE` を適用して `-wal` / `-shm` を完全除去し、`verify_studio_pure_data_strict()` を実行する。
  5. **本棚登録**: 合格したカートリッジのみを `runtime/mods_shelf/<slug>.aimod` へ `shutil.copytree` で配置し、ステージング領域を削除して `ModShelf.rescan()`（および任意で `mount` / `pin`）を実行する。

### 4.3 `Cockpit v2` UI レイアウト拡張（`poc/poc_a_router/ui_cockpit.html`）

既存の外部依存ゼロ・単一 HTML アーキテクチャと軽快なダーク UI を継承しつつ、以下 3 箇所をアップグレードします。

1. **トップバー Core Profile セグメントスイッチ**:
   - 現在のコア表示ピルの横に `[ Balanced 28L ] [ Ultra-Slim 24L ]` のワンクリック切替トグルを配置。切替中はスピナーを表示し、完了時に `Switched to ultra-slim (ek-1.16b-52k) in 1,480 ms` のようなトースト通知を出す。
2. **2-Slot LoRA & Control Vector Mixer カード**:
   - Slot-A (`base_lang`) と Slot-B (`domain`) それぞれの装着中 Mod 名、`alpha` スライダー（`0.00〜1.20`, 刻み `0.05`）、`cvec_weight` スライダー（`0.00〜0.12`, 刻み `0.005`）を表示。
   - **Combined Alpha Budget バー**: `Σα = alpha_A + alpha_B` をリアルタイム計算し、`1.05` 以下は緑（`Optimal Fact Fidelity`）、`1.05` 超は黄／赤警告とともに **`[ Auto-Normalize Σα=1.00 ]`** ボタンを点灯させる。
   - **`Apply Live (<1ms)`** / **`Save to Cartridge`** / **`Reset`** の 3 アクションを備える。
3. **Drag & Drop `.aimod.zip` Safe Installer ゾーン**:
   - ModShelf パネル上部に破線ドロップゾーンを設け、`.aimod.zip` のドラッグ＆ドロップ（またはファイル選択）で検疫インポートを実行。成功時はファイル数・対応コアファミリバッジを表示し、`.py`/`.dll` 混入 ZIP ドロップ時は `Blocked by Pure-Data Quarantine (HTTP 403)` を赤バナーで明示する。

---

## 5. 後続拡張インターフェース予約（Stage-16C / 16D）

Stage-16A/16B で構築したトレイ＆デーモン基盤の上に、次段階で以下をシームレスに追加できるよう API 名前空間を予約します。

- `GET /v1/system/doctor`（Stage-16C）: OpenVINO NPU デバイス列挙、キャッシュ整合性、上位 `:8080` 疎通、Hermes / MCP / Godot C# クライアント設定スニペット JSON を返却。
- `POST /v1/studio/jobs` & `GET /v1/studio/jobs/<job_id>`（Stage-16D）: Cockpit 上のレシピエディタから `mod_studio.py` をバックグラウンド実行し、進捗フェーズと 6 ゲート監査結果（または Colab 用バンドル ZIP）を取得。
