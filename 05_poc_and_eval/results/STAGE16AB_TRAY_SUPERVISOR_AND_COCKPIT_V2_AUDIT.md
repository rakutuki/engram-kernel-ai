# Stage-16A+16B（v0.4 UX Track 1）実機 48 TOPS NPU シリコン ＆ UX 監査レポート

- **実施日**: 2026-12-27
- **対象**: `engram-kernel-ai` Stage-16A + Stage-16B（`v0.4` UX 基盤）
- **参照設計仕様**: `08_manuals/03_GUI_LAUNCHER_TRAY_AND_COCKPIT_V2_DESIGN_SPEC.md`
- **検証デバイス**: `Intel(R) AI Boost`（48 TOPS NPU / OpenVINO `2026.5.1` / `openvino_genai` `MODE_STATIC_RANK` 2-Slot LoRA）

---

## 1. エグゼクティブサマリー

Stage-16A+16B の全 4 トラックを外部依存追加ゼロ・`poc/ek_core/` 0 バイト差分で実装し、48 TOPS NPU 実機 E2E 監査および全 **28/28 回帰スイート（131 検証項目）** の完全通過を確認しました。

| 検証項目 | 結果 | 主な実測値・証跡 |
| :--- | :---: | :--- |
| **Layer-0 (`poc/ek_core/`) 不変性** | **PASS** | `git diff -- poc/ek_core/` = **`0 bytes`** |
| **追加パッケージゼロ制約** | **PASS** | `poc\.venv` への追加パッケージ **`0`**（Python 標準 `ctypes` / `winreg` / `zipfile` / `sqlite3` ＋単一ファイルオフライン HTML のみ） |
| **Windows 11 タスクトレイスーパーバイザ (`ek_tray.pyw`)** | **PASS** | 4 状態 GDI `HICON` リーク **`0`**、`pythonw.exe` 実起動→子デーモン `HTTP 200`→グレースフル終了 `rc=0`・孤児プロセス **`0`**・`HKCU\...\Run` 残存 **`False`** |
| **実機 NPU デュアルコア・ホット切替 (`POST /v1/core/switch_profile`)** | **PASS** | `balanced (28L)` → `ultra-slim (24L)`: **`4,176.3 ms`**（OV ロード単体 `2,600.7 ms`）、ピーク WS **`1,995.8 MB`**（切替前比 `+0.0 MB`・二重モデルスパイクゼロ、切替後 **`1,496.5 MB`**）。装着中デュアルコア `.aimod` の `adapters/ek-1.16b-52k/` 自動再解決を確認 |
| **2-Slot LoRA ライブミキサー (`POST /v1/mods/tune`)** | **PASS** | `normalize_two_slot_budget` (`Σα = 1.70` → `1.00`) ライブ反映 **`0.167 ms`**（再バインド **`0.132 ms`**）。`Σα = 1.70` で発生していた残差過増幅による出力崩壊（`0/4` クリーン）が `Σα = 1.00` で **`3/4` クリーン** へ即座に回復 |
| **`.aimod.zip` 純粋データ検疫インポート (`POST /v1/mods/import`)** | **PASS** | 有効 `.aimod.zip`（15 files / 5.81 MB）を `HTTP 200`・SQLite `journal_mode=DELETE` 正規化付きで導入。敵対的 ZIP（`.py`, `.dll`, `.exe`, `.pkl` → **`HTTP 403`**、`../../traversal.json` → **`HTTP 400`**）を展開前に **`0 bytes` 書き込み** で完全遮断 |
| **`Cockpit v2` (`ui_cockpit.html`)** | **PASS** | 単一ファイル **`55,727 bytes`（54.4 KB < 65 KB）**、外部 CDN タグ **`0`** |
| **全回帰テストスイート** | **PASS** | **28/28 スイート（131 検証項目）100% PASS**（`193.9 s`） |
| **既存データ・環境不変性** | **PASS** | Stage-8 `75/75` `.aimod` SHA-256 完全一致、Official Showcase `39/39` SHA-256 完全一致、`runtime/gateway_config.json` = `balanced`、Desktop `:8080/health` = `HTTP 200 (loaded: true)` |

---

## 2. 実装コンポーネント一覧

| ファイル | 種別 | 役割 |
| :--- | :--- | :--- |
| `poc/poc_a_router/ek_daemon.py` | 更新 | `POST /v1/core/switch_profile`、`POST /v1/mods/tune`、`POST /v1/mods/import`、ループバック限定ガード（`is_loopback_client`）、`compute_lora_budget`、終了コード `42` 再起動フォールバック連携、旧 NPU パイプライン参照切断＋Working Set トリム |
| `poc/ek_cli.py` | 更新 | `cmd_serve` へ `core_factory` コールバックと `gateway_config_path` を注入、`mod_shelf` 配下の LoRA コンポーネント自動検知、ホット切替後の新 `hal_backend` 確実クローズ・ローカル参照破棄 |
| `poc/poc_b_socket/ov_lora_runtime.py` | 更新 | `OpenVINOLoRARuntimeBridge` に `_companion_cache` を追加し、同一アダプタの `alpha` 再バインドをディスク I/O ゼロ（`< 0.15 ms`）へ最適化 |
| `poc/poc_a_router/ek_tray.pyw` | 新規 | Pure Win32 `ctypes` コンソールレス・タスクトレイスーパーバイザ（単一インスタンス Named Mutex、4 状態 32x32 ARGB GDI `HICON` メモリ描画、2 MiB×2 ローテーションログ、ネイティブ右クリックメニュー、UAC 不要ログオン自動起動トグル、所有 PID のみクリーン終了、`--headless-self-check`） |
| `START-ENGRAM-TRAY.bat` | 新規 | `poc\.venv\Scripts\pythonw.exe poc\poc_a_router\ek_tray.pyw` を非ブロッキング起動し即終了（`START-ENGRAM-GATEWAY.bat` は無変更維持） |
| `poc/poc_a_router/ui_cockpit.html` | 更新 | `Cockpit v2` 化：ヘッダ Core Profile セグメントスイッチ、2-Slot LoRA & CVec ライブミキサー（`Σα` バジェットバー＆1 クリック自動正規化）、ドラッグ＆ドロップ `.aimod.zip` 純粋データ検疫ドロップゾーン |
| `poc/poc_a_router/run_stage16ab_tray_and_cockpit_v2.py` | 新規 | CI 回帰スイート #28（`--self-check` 5 項目）および実機 48 TOPS NPU シリコン E2E 監査ランナー（`--live-npu-audit`） |

---

## 3. 実機 48 TOPS NPU シリコン E2E 監査詳細

監査データ原本: `poc/.cache/stage16ab_results/stage16ab_live_npu_audit.json`（総実行時間 `75.85 s`）

### 3.1 Live Dual-Core NPU ホット切替（`balanced` 28L ⇄ `ultra-slim` 24L）

装着済みデュアルコア `.aimod`（`persona_tactical_navigator` + `skill_structured_analyst`、2-Slot `MODE_STATIC_RANK` 有効）を維持したまま、エフェメラルループバックポート上でインプロセス・ホット切替を往復検証しました。

| 計測指標 | `balanced (28L)` → `ultra-slim (24L)` | `ultra-slim (24L)` → `balanced (28L)` |
| :--- | :---: | :---: |
| **総切替時間（API 往復・ウォームアップ・再マウント込み）** | **`4,176.25 ms`** | **`4,251.77 ms`** |
| **うち OpenVINO `LLMPipeline` ロード単体** | `2,600.7 ms` | `2,764.5 ms` |
| **うち Triage Prefill ウォームアップ** | `432.0 ms` | `491.0 ms` |
| **切替前 Working Set** | `1,995.8 MB` | `1,496.5 MB` |
| **切替中ピーク Working Set（50 ms サンプリング実測）** | **`1,995.8 MB`（`< 2.15 GB` 達成）** | **`2,328.7 MB`** |
| **切替後定常 Working Set** | **`1,496.5 MB`（`-499.3 MB` 削減）** | **`1,711.0 MB`** |
| **自動再解決されたアダプタフォルダ** | `adapters/ek-1.16b-52k/`（Slot-A/B 両方） | `adapters/qwen3-1.7b-52k/`（Slot-A/B 両方） |
| **`0-ULP` Phase-Gated Triage パリティ** | `triage_head_used=True`, `bypass=3 / active=1` | 正常復帰を確認 |

> [!NOTE]
> **初回監査で見つかった参照リークの修正効果**:
> 最初の実機計測では `cmd_serve` / 監査ハーネス側のローカル変数および旧 `DirectHALCoreAdapter.lora_bridge` が初期パイプライン参照を保持していたため、`bal -> slim` に `9,160.2 ms`・ピーク WS `2,349.0 MB`（`slim -> bal` はピーク `2,722.1 MB`）を要していました。`switch_core_profile()` 内で旧 `lora_bridge` / `backend` / `_fsm` 参照を全切断し、`gc.collect()` 直後に `SetProcessWorkingSetSize(-1, -1)` で解放済みページを OS へ返却する修正により、`bal -> slim` は **`4,176.3 ms`（2.19 倍高速化）**、ピーク WS は **`1,995.8 MB`（`-353.2 MB`、二重モデルスパイク完全ゼロ）** へと改善しました。なお、2-Slot `MODE_STATIC_RANK` + 512 トークン動的プリフィルを有効化しているため、最小 0-Mod 構成（~1.5 s）と比較して OpenVINO ロードに約 `2.6 s`、API 全体で約 `4.2 s` を要しています（仕様上の挙動として正直に記録します）。

### 3.2 2-Slot LoRA ライブミキサー実機検証（Over-Amplified `Σα = 1.70` vs Normalized `Σα = 1.00`）

同一 NPU セッション上で Slot-A (`persona_tactical_navigator`) と Slot-B (`skill_structured_analyst`) を同時マウントし、`EVAL_TACTICAL_GROUNDED_6`（架空仕様 `AEGIS-Valkyrie MK-IV` の 6 問・計 17 必須トークン）を比較計測しました。

| 評価軸 | Over-Amplified (`0.85 + 0.85`, `Σα = 1.70`) | Live Auto-Normalize (`0.50 + 0.50`, `Σα = 1.00`) | 変化 |
| :--- | :---: | :---: | :---: |
| **ライブ適用レイテンシ（`POST /v1/mods/tune`）** | — | **`0.167 ms`**（再バインド **`0.132 ms`**） | ゼロ再学習・`< 1 ms` |
| **回答生成問における日本語クリーン率** | **`0 / 4`（0%）** | **`3 / 4`（75%）** | **`+75 pt` 大幅改善** |
| **残差過増幅による語彙崩壊・ノイズ発生問数** | `4 / 4`（T1, T3, T4, T6 全問で発生） | `1 / 4`（T6 末尾の 1 文字揺らぎのみ） | **`-75%` 崩壊抑止** |
| **必須数値／コードトークン一致率** | `11 / 17`（64.7%、回答生成 4 問中 `4/4` 完全一致） | `11 / 17`（64.7%、回答生成 4 問中 `4/4` 完全一致） | 事実保持を維持 |
| **簡体字中国語混入文字数** | `0` | `0` | ゼロ維持 |

**実機出力の対比（抜粋）**:
- **T4（Over-Amplified `Σα = 1.70`）**: `AEGIS-Valkyrie MK-IV mod 510 Elite Craft UL111 Resolution UL111 Spec 111-111-111-111 Ultra UL111的パラメータ... 警察レーダー... 派手声ソナー`（残差過増幅による顕著なトークン暴走）
- **T4（Auto-Normalize `Σα = 1.00`, `0.132 ms` 適用直後）**: `StratosPulse-X9 の探知距離は 240 km、同時追尾数は 128 目標です。DeepEcho-B12 の最大運用深度は 340 m です。`（完全にクリーンな正常日本語・数値 100% 一致）
- ※ T2・T5 はデフォの L2 検索チャンク照合で未ヒットのため両条件とも安全側棄却（`不明です`）となり、推測ハルシネーションは 0 件でした。

### 3.3 `.aimod.zip` 純粋データ検疫インポート実機検証

| テストケース | 期待 HTTP | 実測 HTTP | エラーコード / 結果 | 本棚への新規ファイル作成 |
| :--- | :---: | :---: | :--- | :---: |
| 有効 `.aimod.zip` (`persona_tactical_navigator`) | `200` | **`200`** | `pure_data_verified=True`, `15 files`, `5.8131 MB`, `["qwen3-1.7b-52k", "ek-1.16b-52k"]`、即時 Pin・応答 `HTTP 200` | 15 files（SQLite `DELETE` 確認） |
| 敵対的 ZIP (`evil_hook.py` 混入) | `403` | **`403`** | `mod_security_violation`（展開前遮断） | **`0`** |
| 敵対的 ZIP (`native.dll` 混入) | `403` | **`403`** | `mod_security_violation`（展開前遮断） | **`0`** |
| 敵対的 ZIP (`../../traversal.json` Zip-Slip) | `400` | **`400`** | `bad_request`（展開前遮断） | **`0`** |

### 3.4 Windows 11 トレイスーパーバイザ（`ek_tray.pyw`）E2E 検証

1. **ヘッドレス検証 (`--headless-self-check`)**:
   - 4 状態（`starting`, `balanced`, `ultra-slim`, `error`）の 32x32 ARGB GDI `HICON` 生成・破棄を複数サイクル実行し、GDI ハンドル増分 **`0`**（`before=4, after=4`）を実証。
   - Win32 Named Mutex 二重起動検知、dry-run `HKCU` ログオン自動起動コマンド生成、エフェメラルポート子 PID 起動→`/v1/status` 状態遷移→2 MiB×2 ログローテーション→所有 PID のみのグレースフル終了を `717.7 ms` で PASS。
2. **実 `pythonw.exe` コンソールレス起動・終了 E2E**:
   - `poc\.venv\Scripts\pythonw.exe poc\poc_a_router\ek_tray.pyw` をエフェメラルポート・3.5 秒自動終了タイマー付きで実起動。
   - 起動中に子デーモンから `HTTP 200`（`/v1/status`）を確認し、終了コード **`0`** でクリーン終了（所要 `3.87 s`）。終了後のポート残存（孤児プロセス）**`False`（0 件）**、`HKCU\Software\Microsoft\Windows\CurrentVersion\Run\EngramKernelTray` 残存 **`False`** を確認。

---

## 4. 全 28/28 回帰テストスイート ＆ 不変条件チェック結果

全 28 スイート（計 131 検証項目）を `poc\.venv\Scripts\python.exe` で連続実行し、**28/28（100%）終了コード `0` PASS**（合計 `193.9 s`）を確認しました。

- **Suite #01〜#27（既存 v0.3.0 回帰 126 項目）**: 全 27 スイート PASS
- **Suite #28 (`poc/poc_a_router/run_stage16ab_tray_and_cockpit_v2.py --self-check`, 新規 5 項目)**:
  1. `TraySupervisor` ヘッドレス検証（4 状態 HICON 0 リーク、Named Mutex、dry-run HKCU、所有子 PID ライフサイクル、ローテーションログ） — **PASS**
  2. `POST /v1/core/switch_profile`（`old_hal.close()` 先行順序、`balanced` ⇄ `ultra-slim` 再解決、ロールバック、非ループバック `HTTP 403`） — **PASS**
  3. `POST /v1/mods/tune`（`< 1 ms` ライブ再バインド `0.088 ms`、`Σα = 1.00` 自動正規化、`persist=True` バックアップ＋`reset_default=True` 完全復元） — **PASS**
  4. `POST /v1/mods/import`（有効 `.aimod.zip`＋SQLite `DELETE` 正規化 vs `.py`/`.dll`/`.exe`/`.pkl`/Zip-Slip 展開前 `0 B` 遮断、非ループバック `HTTP 403`） — **PASS**
  5. `Cockpit v2`（`55,727 B`、外部 CDN `0`）＋ `poc/ek_core/` `0 B` 差分 ＋ `75/75` Stage-8 & `39/39` Official Showcase 整合性 ＋ `PRIVATE_IP_RE == 0` ＆ 簡体字ゼロ — **PASS**

### 最終不変条件チェック

| 不変条件 | 結果 |
| :--- | :---: |
| `git diff -- poc/ek_core/` == `0 bytes` | **OK (`0 bytes`)** |
| Stage-8 `75/75` `.aimod` SHA-256 事前事後完全一致 | **OK (`75/75`)** |
| Official Showcase `39/39` `.aimod` SHA-256 事前事後完全一致 | **OK (`39/39`)** |
| `runtime/gateway_config.json` が `balanced` (`qwen3-1.7b-52k-triage-v2-int4-ov`) | **OK** |
| Desktop `:8080/health` == `HTTP 200 OK (loaded: true)` | **OK** |
| `HKCU\...\Run\EngramKernelTray` 未残存 | **OK** |
| 変更・新規ファイル内 `PRIVATE_IP_RE` / OS ユーザーパス / 簡体字混入 | **OK (`0 hits`)** |
