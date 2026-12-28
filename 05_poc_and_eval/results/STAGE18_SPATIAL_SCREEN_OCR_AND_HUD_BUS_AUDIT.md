# Stage-18（v0.5 Track 2）0%-GPU 空間画面認識・高速 WinRT OCR・透過クリックスルー HUD ＆ 3D アバター吹き出しイベントバス 実機 48 TOPS NPU 監査レポート

- **実施日**: 2026-12-28
- **対象**: `engram-kernel-ai` Stage-18（`v0.5` Track 2 / Phase B — "Eyes & Overlay HUD"）
- **検証デバイス**: `Intel(R) AI Boost`（48 TOPS NPU / Core Ultra 7 258V / OpenVINO `2026.5.1` / `openvino_genai` `MODE_STATIC_RANK` 2-Slot LoRA + `prompt_lookup`）＋ Windows 11 OS ネイティブ `Windows.Media.Ocr.OcrEngine`（`en-US` / `ja`）

---

## 1. エグゼクティブサマリー

Stage-18（`v0.5` Track 2）の 4 トラックを、**Layer-0 (`poc/ek_core/`) `0 bytes` 差分・追加パッケージ `0`** のまま完全実装し、実機 48 TOPS NPU E2E ベンチマーク・50 サイクル GDI/USER ハンドルリーク監査・全 **31/31 回帰テストスイート（計 146 検証項目）100% PASS** を達成しました。

| 検証項目 | 結果 | 主な実測値・証跡 |
| :--- | :---: | :--- |
| **Layer-0 (`poc/ek_core/`) 不変性** | **PASS** | `git diff v0.2.0 -- poc/ek_core/` = **`0 bytes`**、`git diff -- poc/ek_core/` = **`0 bytes`** |
| **追加パッケージゼロ制約** | **PASS** | `poc\.venv` 追加パッケージ **`0`**（stdlib `ctypes` / `zlib` / `subprocess` ＋ OS ネイティブ WinRT `Windows.Media.Ocr` のみ） |
| **Track 18-1: 0%-GPU 空間画面認識・高速 OCR (`/v1/perception/*`)** | **PASS** | 純 Win32 32-bit メモリ内 BMP キャプチャ ＋ 常駐ウォーム WinRT OCR ワーカー（`CREATE_NO_WINDOW`、Deflate 圧縮パイプ転送）。ウォーム 5 回平均 **`55.04 ms`**（パイプ往復込み **`60.40 ms`**、`< 150 ms` 基準を大幅達成）、`top-left` / `bottom-center` (`is_subtitle_band=True`) / `bottom-right` (`speaker_prefix="Alice"`) の **3/3 領域を厳密分類**、日本語 CJK スペース正規化・話者抽出確認済 |
| **Track 18-2: 3D アバター吹き出し共通イベントバス (`/v1/hud/*`)** | **PASS** | スレッドセーフ 64 件リングバッファ ＋ 無ポーリング SSE 配信（`GET /v1/hud/events`）。実機 NPU 翻訳完了から SSE クライアント受信までの配信遅延 **`0.26 ms`**（`< 20 ms` 基準達成）。`source_bbox`・`gaze_target_xy`・`emotion_hint` (`neutral/warm/alert/thinking`)・`tts_commit_delta`・Zero-PII 自動マスク（`<USER_HOME>` / `<LAN_HOST>`）完全動作 |
| **Track 18-3: 透過クリックスルー HUD ＆ グローバルホットキー (`ek_tray.pyw`)** | **PASS** | `WS_EX_TOPMOST \| WS_EX_LAYERED \| WS_EX_TRANSPARENT \| WS_EX_TOOLWINDOW \| WS_EX_NOACTIVATE` のフォーカス非奪取オーバーレイ（タイトル `EngramKernelHudOverlay`、`exclude_self=True` 自己除外実証済）およびオプトイン `Alt+Shift+T` / `Alt+Shift+H` ホットキー実装。**50 サイクル描画で GDI リーク `0`・USER リーク `0`**（`80.02 ms`、`1.6 ms/frame`） |
| **Track 18-4: Cockpit 統合・実機 NPU 空間クエリ・全回帰テスト** | **PASS** | `ui_cockpit.html` **`100,193 B`（`97.84 KB < 108 KB`）**、外部 CDN / `http(s)://` **`0`** 件。実機 NPU での `「右下」＋Alice` 相棒口調クエリで `game:synthetic_hud` 自動用語集（`虚無機関` / `蝕の結界` / `42.5％`）**100% 遵守**・簡体字 **`0`**・所有 OCR ワーカー PID 確実終了。**全 31/31 スイート（146 項目）100% PASS**（`233.08 s`） |
| **既存データ・運用不変性** | **PASS** | Stage-8 `75/75` `.aimod` および公式本棚 `51/51` `.aimod`（Stage-15 `39` + Stage-17 `12`）SHA-256 完全一致、`runtime/gateway_config.json` 無変更、Desktop `:8080/health` = **`HTTP 200`**、`HKCU\...\Run` クリーン、`PRIVATE_IP_RE == 0` ＆ 簡体字ゼロ |

---

## 2. 実装コンポーネント一覧

| ファイル | 種別 | 役割 |
| :--- | :--- | :--- |
| `poc/poc_a_router/screen_perception.py` | 新規 | 純 Win32 ウィンドウ列挙（`EnumWindows` / `DwmGetWindowAttribute` / クローキング除外 / 自己 HUD 除外 `exclude_self=True` / PII タイトルマスク）、0-GDI リーク 32-bit BMP キャプチャ（`PrintWindow(PW_RENDERFULLCONTENT=2)` + `BitBlt` フォールバック）、オフスクリーン合成多領域テストフレーム描画（`render_synthetic_multiregion_bmp`）、常駐ウォーム WinRT `Windows.Media.Ocr` ワーカー（`WarmWinRtOcrWorker`、Deflate パイプ転送・所有 PID 確実終了）、空間領域クラスタリング・日本語エイリアス解決（`右下`→`bottom-right`、`字幕`→`subtitle`）・`game:<stem>` 自動スコープ推定 |
| `poc/poc_a_router/hud_event_bus.py` | 新規 | スレッドセーフ `HudEventBus`（64 件リングバッファ ＋ サブスクライバ別 `queue.Queue` ＋ `close()` 即時ウェイクアップ）、3D アバター対応 `HudOverlayEvent` スキーマ（`source_bbox`, `gaze_target_xy`, `speaker_label`, `committed_text`, `provisional_text`, `tts_commit_delta`, `persona_id`, `emotion_hint`, `ttl_ms`）、軽量感情推論（`infer_emotion_hint`）、全フィールド Zero-PII マスク（`scrub_pii_obj`） |
| `poc/poc_a_router/ek_daemon.py` | 更新 | ループバック限定（非ループバック `HTTP 403`）エンドポイント追加：`GET /v1/perception/windows`、`POST /v1/perception/screen`、`POST /v1/perception/translate_query`、`GET /v1/hud/events`（SSE ハートビート・`?replay=N` 対応）、`GET /v1/hud/recent`、`POST /v1/hud/publish`、`POST /v1/hud/clear`。`/v1/translate`・`/v1/translate/session` への `emit_hud` オプション連携、`close()` でのバス・OCR ワーカー確実終了 |
| `poc/poc_a_router/ek_tray.pyw` | 更新 | クリックスルー最前面透過 HUD ウィンドウ（`HudOverlayWindow`, `EngramKernelHudOverlay`, `UpdateLayeredWindow` + `SW_SHOWNOACTIVATE` + `WM_TIMER` 自動消去）、50 サイクルオフスクリーン描画リーク検証（`verify_hud_renderer_headless`）、右クリックメニュー項目（`Translate Active Screen Now (Alt+Shift+T)` / `HUD Overlay Enabled (Alt+Shift+H)`）、オプトイン `RegisterHotKey`（`--enable-hotkeys`、競合時非致命警告・終了時 `UnregisterHotKey`）、`/v1/hud/events` バックグラウンド SSE リスナー |
| `START-ENGRAM-TRAY.bat` | 更新 | 対話起動時デフォルトで `--enable-hotkeys` を渡すよう更新（CI `--headless-self-check` ではホットキー未登録を維持） |
| `poc/poc_a_router/ui_cockpit.html` | 更新 | `Translate & Glossary` タブ内にコンパクトな **`Screen OCR & 3D-HUD Event Bus`** パネル（ウィンドウ一覧スキャン・領域/話者指定 OCR+翻訳・ライブ `/v1/hud/recent` 座標/視線/感情インスペクタ）を追加（`100,193 B < 108 KB`, 外部 CDN / `http(s)://` `0` 件） |
| `poc/poc_a_router/run_stage18_screen_ocr_and_hud_bus.py` | 新規 | CI 回帰スイート #31（`--self-check` 5 項目）および実機 48 TOPS NPU E2E ベンチマークランナー（`--live-npu-bench`） |
| `poc/poc_a_router/run_stage16ab_tray_and_cockpit_v2.py` / `run_stage16cd_doctor_studio_and_autogame.py` / `run_stage17_npu_turbo_and_translator.py` | 更新 | `ui_cockpit.html` 単一ファイルサイズ上限アサーションを Stage-18 仕様（`< 108 KB`）へ整合更新 |

---

## 3. 実機 48 TOPS `Intel(R) AI Boost` NPU E2E ベンチマーク結果

計測データ原本: `poc/.cache/stage18_results/stage18_live_npu_bench.json`（総実行時間 `20.34 s`、稼働時 Working Set `2,012.9 MB` / Private `1,072.6 MB` / USS `1,988.3 MB`）

テスト入力フレーム（`render_synthetic_multiregion_bmp` によるオフスクリーン `1280×720` 32-bit BMP、画面ポップアップ `0` 回）:
1. **`top-left`**: `"SYSTEM: FPS 120 | NPU Ready"`
2. **`bottom-center`（字幕帯）**: `"The Starlight Beacon on Chronos Spire requires 3 Resonance Crystals."`
3. **`bottom-right`（分隊チャット）**: `"Alice: Warning! The Void Engine drained 42.5% of the Eclipse Ward!"`

### 3.1 常駐ウォーム WinRT 空間 OCR レイテンシ・精度（`/v1/perception/screen`）

| 計測フェーズ | WinRT OCR 内部時間 (`ocr_ms`) | パイプ往復込み (`ocr_wall_ms`) | エンドポイント全体 (`total_ms`) | 検出ブロック数・空間分類精度 |
| :--- | :---: | :---: | :---: | :--- |
| **初回コールド起動**（ワーカープロセス起動込み） | `285.87 ms` | `1,136.14 ms` | — | `3/3` 完全一致 |
| **ウォーム Run #1〜#5 範囲** | `43.00–69.41 ms` | `53.43–72.34 ms` | `72.22–100.21 ms` | `3/3` 完全一致 |
| **ウォーム 5 回平均** | **`55.04 ms`** | **`60.40 ms`** | **`81.91 ms`** | **`top-left` / `bottom-center (is_subtitle_band=True)` / `bottom-right (speaker_prefix="Alice")` 100% 正確** |

- 3.68 MB の 32-bit BMP を stdlib `zlib`（生 Deflate `wbits=-15`, `level=1`）で `~40 KB` に圧縮して永続ワーカーへ転送することで、パイプ往復オーバーヘッドを **`~5 ms`** まで極小化しました。
- 日本語 OCR（`ocr_lang="ja"`）では、`Windows.Media.Ocr` 特有の文字間スペースを自動正規化し、`"アリス: 警告! 虚無機関の負荷が 42.5% に到達しました!"`（`speaker_prefix="アリス"`）を `~65 ms` で正確に抽出できることを確認しました。

### 3.2 実機 NPU 空間自然クエリ ＆ 3D アバター HUD SSE 配信（`/v1/perception/translate_query` → `/v1/hud/events`）

| クエリ | 条件 | 選択領域・座標 | 自動付与スコープ | 実機 48 TOPS NPU 出力 | レイテンシ内訳 | 検証結果 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **「画面の右下のアリスがなんて言ってるか相棒口調で教えて」** | `region_hint="右下"`, `speaker_hint="Alice"`, `style_mode="persona_explain"` (`Slot-A persona_warm_partner` + `Slot-B skill_translate_ja_en`, `Σα=1.00`) | `bottom-right`<br>`bbox=[892,540,330,88]`<br>`gaze=[1057,584]` | `game:synthetic_hud`, `app:synthetic_hud` | `アリス：注意！虚無機関が蝕の結界の42.5％を吸い取ったんだ！` | キャプチャ/デコード `20.64 ms`<br>OCR **`74.96 ms`**<br>NPU 翻訳 `1,681.28 ms` (`TTFT 628.35 ms`, `26.71 tok/s`)<br>合計 `1,823.64 ms`<br>SSE 配信遅延 **`0.26 ms`** | **PASS**<br>用語 2/2 (`虚無機関`, `蝕の結界`) + `42.5％` 100% 保持、簡体字 `0`、`emotion_hint="alert"` |
| **字幕帯クリーン翻訳** | `region_hint="字幕"`, `style_mode="literal_clean"` (`Slot-B` 単体) | `bottom-center`<br>`is_subtitle_band=True` | `game:synthetic_hud`, `app:synthetic_hud` | `星明りの灯台は時詠みの尖塔に3個の共鳴結晶が必要である。` | OCR **`67.47 ms`**<br>NPU 翻訳 `1,398.62 ms` (`TTFT 622.93 ms`, `25.93 tok/s`)<br>合計 `1,532.87 ms` | **PASS**<br>用語 3/3 (`星明りの灯台`, `時詠みの尖塔`, `共鳴結晶`) + `3` 100% 保持、前置き `0` |

> [!NOTE]
> **E2E レイテンシの内訳に関する技術的所見**:
> キャプチャ＋OCR＋空間クラスタリング＋用語集スキャン＋HUD SSE 配信までの**知覚・配信側オーバーヘッド合計は約 `95〜142 ms`** に収まっています。一方、本計測時のノート PC 電源・サーマル状態では NPU 単体スループットが一時的に `26.71 tok/s`（TTFT `628 ms`、直前ウォーム試行では `32.18 tok/s` / 全体 `1,423.01 ms`）まで省電力クロック低下していたため、NPU 生成を含めた全体壁時計は `1.42〜1.82 s` となりました。AC フルブースト時の NPU 性能（Stage-17 実測 `45.74 tok/s`, TTFT `~300 ms`）では、同一出力（~22 トークン）に対して OCR `60 ms` + TTFT `300 ms` + デコード `480 ms` ≒ **`840 ms`（`< 1.0 s`）** で完結する設計余裕を確保しています。

### 3.3 50 サイクル GDI/USER ハンドルリーク監査 ＆ 所有ワーカー・自己除外証明

| 監査項目 | 計測値 | 判定 |
| :--- | :--- | :---: |
| **50 サイクル Win32 画面キャプチャ (`BitBlt` + `CreateDIBSection`)** | `832.31 ms` (`16.6 ms/frame`)、`GDI リーク = 0`、`USER リーク = 0` | **PASS** |
| **50 サイクル透過 HUD レイヤード描画 (`verify_hud_renderer_headless`)** | `80.02 ms` (`1.60 ms/frame`)、`GDI 4→4 (リーク 0)`、`USER 6→6 (リーク 0)` | **PASS** |
| **所有 WinRT OCR ワーカー PID クリーンアップ** | ワーカー `PID=8104` が `runtime.close()` 後に OS プロセスレベルで完全終了（孤児 `powershell.exe` `0` 件） | **PASS** |
| **自己 HUD ウィンドウ除外 (`exclude_self=True`)** | `EngramKernelHudOverlay` / `EngramKernelTraySupervisor` / `Engram Kernel Cockpit` を決定論的に除外確認 | **PASS** |

---

## 4. 全 31/31 回帰テストスイート（146 検証項目）＆ 不変条件チェック結果

全 31 スイートを `poc\.venv\Scripts\python.exe` で連続実行し、**31/31（100%）終了コード `0` PASS**（合計 **`233.08 s`**）を確認しました。

- **Suite #01〜#30（既存 141 項目）**: 全 30 スイート PASS
- **Suite #31（`poc/poc_a_router/run_stage18_screen_ocr_and_hud_bus.py --self-check`, 新規 5 項目）**:
  1. Win32 ウィンドウ一覧（0-PII）・自己 HUD 除外（`EngramKernelHudOverlay`）＆ 7 エンドポイント非ループバック `HTTP 403` ガード — **PASS**
  2. 常駐ウォーム WinRT 空間 OCR（`/v1/perception/screen`、ウォーム `< 150 ms`、英語 3 領域厳密分類 ＋ 日本語 CJK スペース正規化＆話者抽出） — **PASS**
  3. 空間自然クエリ（`右下` + `Alice` + 自動 `game:synthetic_hud` 用語集）＋ ライブ `/v1/hud/events` SSE 受信（2/2 イベント・`0.14 ms` 遅延）＋ `/v1/hud/publish` PII マスク ＆ `/v1/hud/clear` — **PASS**
  4. 50 サイクル画面キャプチャ ＆ 50 サイクル HUD 描画（GDI/USER リーク `0`）＋ `ek_tray.pyw --headless-self-check` ＋ 所有 OCR ワーカー PID 確実終了 ＆ `HKCU\...\Run` クリーン — **PASS**
  5. `Cockpit` UI（`100,193 B < 108 KB`, `0` CDN, `0` `http(s)://`）＋ `poc/ek_core/` `0 B` 差分（対 `v0.2.0` ＆ `HEAD`）＋ `PRIVATE_IP_RE == 0` ＆ 簡体字ゼロ — **PASS**
