# Stage-9 実機監査レポート: 外付け自律オンデマンド想起 `ModShelf`（LRU + Idle TTL）＆ 外部依存ゼロミニ GUI Cockpit サーバー

- **実施日**: 2026-12-25
- **ベースライン**: `main` HEAD `20a4fdf`（既存 14 回帰スイート / 61 検証項目 PASS）
- **実機推論デバイス**: `Intel(R) AI Boost` NPU（48 TOPS, OpenVINO 2026.5.1 Direct HAL）× Champion `qwen3-1.7b-int4-awq-ov`（2K 静的バケット）
- **生データ証跡**: `poc/.cache/stage9_results/stage9_shelf_and_gui_npu.json`（`.gitignore` 管理下に隔離）
- **総合判定**: **ALL PASS（実機 NPU 5 フェーズ完全合格 ＋ 全 15 回帰スイート / 計 66 検証項目 終了コード `0` PASS）**

---

## 1. アーキテクチャ層分離・組み込み純粋性（Hard Invariants 検証）

| 不変条件 | 実装結果 | 検証結果 |
| :--- | :--- | :--- |
| **`poc/ek_core/` 組み込み最小コアの純粋性** | `poc/ek_core/` 配下の変更 **0 ファイル / 0 バイト**（`ModShelf`・GUI HTML・自動想起ポリシーはすべて外殻 `poc/poc_a_router/` へ完全分離） | **PASS**（逆依存 `0` 件） |
| **Embedded Fixed Mode（`--mod-shelf` 未指定時）オーバーヘッド** | `ResidentKernelRuntime._mod_shelf = None` を維持し、本棚照合・カタログ確保を完全バイパス | **PASS**（`shelf_lookup_ms = 0.000 ms`, 追加メモリ `0 B`） |
| **外部フレームワーク・CDN 依存ゼロ** | Python 標準ライブラリ（`http.server`, `threading`, `sqlite3`, `urllib.parse`）＋既存 `ek_core` のみ。`ui_cockpit.html` は単一ファイル Vanilla HTML5/CSS3/JS（`http://` / `https://` 外部参照 `0` 件） | **PASS** |
| **純粋データ Mod 検疫（`.dll` 等排除）** | `ModShelfCatalog` スキャン時に `AimodLoader.verify_pure_data_safety()` を最優先実行し、`poisoned_evil.aimod`（`evil_payload.dll` 混入）を `quarantined` へ自動隔離。未接続時の `.egm` / `.db` ファイルオープン **`0` 回** をフック監視で証明 | **PASS** |
| **ポート保護・パストラバーサル対策** | `serve` 既定 `127.0.0.1:18080`（`:8080` 不使用）、自動テスト全件 `port=0`、`/v1/mods/compile` および `/v1/crystallized/export` で `..` 相対遡上・保護システムディレクトリ書込・UNC/URL 経路を HTTP `400` 遮断 | **PASS** |

---

## 2. 実装成果物サマリ

### Track 9-A: 外付け自律オンデマンド想起プラグイン `ModShelf`
- **`poc/poc_a_router/mod_shelf.py`**（新規）:
  - `ModShelfCatalog`: 本棚ディレクトリ直下の `*.aimod` を走査し、`.egm` / `.db` を一切開かずに `manifest.json`・`trigger.vec`（未同梱時は RAM 上で 256d INT8 トリガーベクトルを軽量合成）・固有識別子/キーワード索引のみを構築（1 Mod あたり数 KB）。
  - `ModShelfManager`: 3 階層スロット管理（`Pinned` / `Auto-Paged` / `Shelf`）、LRU 枠上限（`max_auto_mods`、既定 `3`）、およびバックグラウンドスレッド追加ゼロの `time.monotonic()` 遅延 Idle TTL 自動返却（`auto_mod_ttl_sec`、既定 `600.0` 秒、`0` で OFF）を提供。
  - 0-Token Null-Safe 照合: 正規表現動的コンパイルを排した語境界トークン照合＋固有識別子・プレフィックス照合＋256d INT8 コサイン類似度の複合ゲートにより、日常会話・算数・語彙ニアミスでの誤マウントを抑止。
- **`poc/poc_a_router/ek_daemon.py`**（拡張）:
  - `handle_chat_completion`: ターン開始時に遅延 TTL/LRU 返却を実行。`auto_recall_enabled=True` かつアクティブ Mod 群の L1/L2 がクエリ主要識別子を満たさない場合のみ `< 1 ms` で本棚照合し、ヒット Mod を動的マウントしてからコア推論を **1 ステップ** 実行。ターン完了時に最終使用時刻を更新し、NPU 推論時間による TTL 誤消費を防止。
  - `ek_meta` に `auto_recalled_mods`, `evicted_auto_mods`, `shelf_lookup_ms`, `auto_recall_enabled` を追加。

### Track 9-B: 外部依存ゼロミニ GUI サーバー `Engram Kernel Cockpit`
- **`poc/poc_a_router/ui_cockpit.html`**（新規・`28,634 bytes` / `28.0 KB`・完全オフライン完結）:
  - **トップバー**: 稼働デバイス、Private RAM / Working Set、平均 `tok/s`、Profile（`gaming` / `dev_lan` / `cloud_max`）・Persona 切替、および `[Embedded Fixed Mode ⇄ Dynamic Auto-Recall Mode]` トグル・`MaxAuto`・`TTL(s)` インライン設定。
  - **左ペイン**: 3 階層 Mod スタック（📌 Pinned / ⚡ Auto-Paged 残 TTL 表示 / 📚 Shelf ＋ 🛡️ Quarantined 警告）、ワンクリック装着・本棚返却・Pin 昇格・Load-Order 上下順序変更、本棚パス追加、およびワンクリック `compile_aimod_fast` ビルダ。
  - **中央ペイン**: 対話コンソール ＆ Live Routing X-Ray（`Action`, `FSM Steps`, `L1`, `L2`, `💡 Auto-Recalled`, `↩️ Evicted`, `🛡️ PII Scrubbed`, `Shelf ms`, `TTFT`, `tok/s`）。自動ポーリング（2.5 秒間隔）で外部 SDK / MCP 経由のターンもリアルタイム観測。
  - **右ペイン**: Crystallization Vault（`99_user_crystallized` の一覧・ワンクリック忘却削除・0-PII 単体 `.aimod` エクスポート）。
- **追加 REST API（`poc/poc_a_router/ek_daemon.py`）**:
  - `GET /`, `GET /ui`
  - `GET /v1/mods/shelf`, `POST /v1/mods/shelf/config`, `POST /v1/mods/pin`, `POST /v1/mods/compile`
  - `GET /v1/telemetry/recent`（最大 50 ターン・リングバッファ）
  - `GET /v1/crystallized`, `POST /v1/crystallized/delete`, `POST /v1/crystallized/export`
- **CLI 拡張（`poc/ek_cli.py serve`）**:
  - `--mod-shelf <dir>`（複数指定可）, `--max-auto-mods <N>`, `--auto-mod-ttl-sec <sec>`, `--no-auto-recall`, `--open-ui`（Windows Edge `--app=http://127.0.0.1:<port>/ui` 非ブロッキング起動、未検出時は既定ブラウザフォールバック）。

---

## 3. 実機 48 TOPS NPU E2E 検証結果（`run_stage9_mod_shelf_and_gui.py --mode all`）

初期条件: **アクティブ Mod `0` 個（`mods=[]`）**、本棚ディレクトリに **5 個の異分野 `.aimod`**（`canary_sdk`, `godot_csharp_sdk`, `counterfactual_lore`, `self_specs`, `orbital_protocol`）＋ **1 個の `.dll` 混入不正 Mod**（`poisoned_evil.aimod` → 検疫除外確認）、`max_auto_mods=2`、NPU ロード時間 `4,554.0 ms`（キャッシュ済 2K 静的バケット）。

### 3.1 Phase 1: Embedded Fixed Mode（`auto_recall_enabled=False`, `0` Mod）
| ドメイン | 本棚自動マウント | 捏造防止 | 応答要旨 | `shelf_lookup_ms` | 速度 |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `canary_sdk` (`HeliosNavField_ScrubQ01`) | `[]` (0) | **PASS** | Prompt-Echo 遮断・未実装仕様を捏造せず | `0.000 ms` | `30.76 tok/s` |
| `godot_csharp_sdk` (`MountModAsync`) | `[]` (0) | **PASS** | 「マウント済みの知識Mod内に該当する仕様・根拠が見つかりませんでした。」 | `0.000 ms` | `23.16 tok/s` |
| `counterfactual_lore` (`AstraLore_JP01`) | `[]` (0) | **PASS** | 事前知識のみ（「東京都」・反事実設定リーク 0%） | `0.000 ms` | `23.28 tok/s` |

### 3.2 Phase 2: Dynamic Auto-Recall 切替 ＆ 3 分野連続自律想起・LRU 自動返却
- **REST API モード切替（`POST /v1/mods/shelf/config`）**: **`0.029 ms`**（HTTP 往復 `4.40 ms`、モデル再起動・NPU 再コンパイルゼロ）

| ターン / 分野 | 自動マウントされた Mod | LRU 返却された Mod | 本棚照合 (`ms`) | ホットスワップ (`ms`) | FSM / L1 | 実機 NPU 応答・正答判定 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| 1. Canary 3D SDK | `org.engram_kernel.canary_sdk` | `[]` | `0.754 ms` | `20.311 ms` *(NTFS初回冷開)* | `1 step / L1=1` | **PASS**（`FluxStatus` / `32 bytes` / `ERR_AFX_1017` 全一致） |
| 2. Godot 4 C# SDK | `org.engram_kernel.godot_csharp_sdk` | `[]` | `1.163 ms` | `6.888 ms` | `1 step / L1=2` | **PASS**（`POST /v1/mods/mount` / `EngramKernelApiException` / `403` 全一致） |
| 3. 反事実世界観 (`replace`) | `org.engram_kernel.counterfactual_lore` | **`org.engram_kernel.canary_sdk`** | `0.471 ms` | `18.659 ms` | `1 step / L1=1` | **PASS**（`白銀都（シルヴァリア）` 正答・`東京` 否定＋`max_auto_mods=2` で最古 Mod を決定論的 LRU 返却） |

- **3 分野正答率**: **`3/3 (100.0%)`**、全ターン `fsm_steps = 1`（L1 連動 0-Token L2 Auto-Prefetch が即時機能）、LRU 返却後のアクティブ構成は `[godot_csharp_sdk, counterfactual_lore]` の 2 枠厳守。

### 3.3 Phase 3: Idle TTL 自動返却（`auto_mod_ttl_sec=1.5`）＆ 返却後リーク `0%`
- `POST /v1/mods/shelf/config`（`auto_mod_ttl_sec=1.5`）適用時: 既に経過していた古い `godot_csharp_sdk` を即時返却し、直前に応答完了した `counterfactual_lore` は生存維持（ターン完了時リフレッシュ正常動作）。
- **`1.85 秒` アイドル待機後** の `GET /v1/mods/shelf`: `counterfactual_lore` がバックグラウンドスレッドゼロの遅延評価で自動アンマウント返却（`remaining_auto_paged = 0`）。
- 返却後の Fixed Mode 確認（`HeliosNavField_ScrubQ01` 再質問）: **残留リーク `0%`（PASS）**。

### 3.4 Phase 4: Null-Safe 誤マウント耐性（一般質問＋語彙ニアミス 10 問）
日英挨拶・算数（`17 × 23`）・CS 一般論に加え、本棚 5 Mod に対する語彙ニアミス（「東京の天気」「Unity C# の Update 最適化」「3D 頂点バッファのアライメント」「SQLite WAL」「実世界の沸点」「Python asyncio HTTP」「宇宙衛星のパケット再送」）を投入した結果：
- **誤マウント率**: **`0 / 10 (0.0%)`**
- **平均本棚照合時間**: **`0.569 ms`**（最小 `0.483 ms` / 最大 `0.731 ms`、全件 `< 1.0 ms`）

### 3.5 Phase 5: Cockpit UI 配信・テレメトリ・常駐メモリ
| 項目 | 実測値 |
| :--- | :--- |
| `GET /ui` ステータス / Content-Type | HTTP `200` / `text/html; charset=utf-8` |
| `ui_cockpit.html` サイズ / 外部 CDN 参照 | **`28,634 bytes` (`28.0 KB`)** / **0 件（完全オフライン）** |
| `GET /ui` 応答時間 | `12.288 ms`（ウォーム時 `3.07–3.74 ms`） |
| `/v1/telemetry/recent` 捕捉ターン数 | `17` ターン（全実行ターンを漏れなく記録） |
| 常駐メモリ（NPU 稼働中） | **Private RAM `960.4 MB`**（`< 1.0 GB` 枠内） / Working Set `2,253.8 MB` / USS `2,244.5 MB` |
| 平均推論スループット（全 17 ターン平均） | **`25.81 tok/s`**（最高 `30.76 tok/s`） |

---

## 4. 全 15 回帰スイート（計 66 検証項目）実行結果

すべて `poc\.venv\Scripts\python.exe` にて連続実行し、**15/15 すべて終了コード `0` PASS** を確認済み。

| # | スイート | 結果 | 所要時間 |
| :-: | :--- | :---: | :---: |
| 01 | `poc\tests\test_ek_core_e2e.py` | **PASS** | 2.56s |
| 02 | `poc\tests\test_poc_b_socket.py` | **PASS** | 15.26s |
| 03 | `poc\tests\test_poc_a_router_e2e.py` | **PASS** | 0.53s |
| 04 | `poc\tests\test_aimod_compiler_and_loader_e2e.py` | **PASS** | 3.52s |
| 05 | `poc\tests\test_openai_http_e2e.py` | **PASS** | 2.20s |
| 06 | `poc\tests\test_stage1_p0_fixes.py` | **PASS** | 6.56s |
| 07 | `poc\poc_b_socket\run_hf_grafting_mini.py --self-check` | **PASS** | 6.25s |
| 08 | `poc\poc_b_socket\run_stage2_zeroshot_egm.py --self-check` | **PASS** | 7.48s |
| 09 | `poc\poc_b_socket\run_stage3_sidecar_and_cvec.py --self-check` | **PASS** | 11.62s |
| 10 | `poc\poc_b_socket\run_stage4_npu_hal_verify.py --self-check` | **PASS** | 4.58s |
| 11 | `poc\poc_b_socket\run_stage5_awq_and_crystallize.py --self-check` | **PASS** | 4.04s |
| 12 | `poc\poc_b_socket\run_stage6_quant_and_daemon.py --self-check` | **PASS** | 3.34s |
| 13 | `poc\poc_b_socket\run_stage7_sdk_mcp_and_10mod.py --self-check` | **PASS** | 10.76s |
| 14 | `poc\poc_b_socket\run_stage8_ek_bench_mini_250.py --self-check` | **PASS** | 7.29s |
| 15 | `poc\poc_b_socket\run_stage9_mod_shelf_and_gui.py --self-check` *(新規 5 項目)* | **PASS** | 4.94s |
| **計** | **全 15 スイート（計 66 検証項目）** | **15/15 PASS** | **90.93s** |
