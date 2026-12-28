# Stage-9 Execution Prompt — Detached `ModShelf` On-Demand Auto-Recall (LRU + Idle TTL) & Zero-Bloat Mini GUI Cockpit Server

`<WORKSPACE_ROOT>`（現在 `main` HEAD `20a4fdf`、全 14 回帰スイート / 61 検証項目 PASS）において、組み込み・特化環境向けの最小コア（`ek_core`）のスリムさを 1 バイトも損なわずに、オプション外殻層として **Track 9-A（自律オンデマンド Mod 想起プラグイン `ModShelf`：Pinned / Auto-Paged / Shelf 3 階層＋LRU 枠上限＆アイドル TTL 自動返却）** と **Track 9-B（外部依存ゼロのミニ GUI アプリケーションサーバー `Engram Kernel Cockpit`）** を実装し、48 TOPS NPU 実機で E2E 検証してください。

## 0. 事前必読ファイルと絶対厳守ルール（Hard Invariants & Embedded Purity）

作業開始前に必ず以下を確認してください。
1. `GEMINI.md`（肥大化防止・バックボーン 100% 凍結・`.egm` ABI v0.1 `64B+264B`・純粋データセキュリティ・全 14 回帰スイート）
2. `poc/ek_core/aimod_loader.py`, `poc/poc_a_router/host_fsm.py`, `poc/poc_a_router/ek_daemon.py`, `poc/ek_cli.py`

### アーキテクチャ層分離・環境ガードレール（違反禁止）
- **組み込み最小コア（`poc/ek_core/`）の純粋性死守**:
  - `poc/ek_core/` 配下のモジュールには、本棚ディレクトリスキャン・自動想起ポリシー・GUI HTML 配信コードを **一切混入させないこと**（組み込み・特化環境で固定 Mod のみを最小コードで動かす Layer-0 契約を守るため）。
  - `--mod-shelf` 未指定時（既定の **Embedded Fixed Mode**）では、本棚照合のオーバーヘッド **`0.00 ms`・追加メモリ `0 B`** で従来と完全同一に動作すること。
- **外部フレームワーク・パッケージ追加禁止**:
  - Python 実行は必ず `poc\.venv\Scripts\python.exe` を用い、新規 pip / npm / CDN 外部依存は一切追加しないこと（GUI も 100% ローカルオフライン完結の Vanilla HTML5 / CSS3 / JS で構築すること）。
- **ポート保護 ＆ Git クリーンネス**:
  - ポート `:8080` は絶対に使用しないこと（`serve` 既定は `127.0.0.1:18080`、自動テストはすべて `port=0`）。
  - 一時 `.aimod`・`.db`・`.egm`・生 JSON 結果は `poc/.cache/stage9_results/` または `TemporaryDirectory` に隔離し、**作業完了時は `git commit` を実行せずクリーンな未コミット状態で報告すること**。

## 1. Track 9-A: 外付け自律オンデマンド想起プラグイン `ModShelf`（`poc/poc_a_router/mod_shelf.py`）

モデル再起動ゼロ・NPU 再コンパイルゼロの動的マウント機構を活かし、「常時は軽く、不足時のみ手元の本棚から思い出して使い終わったら戻す」オプション外殻モジュール `ModShelf` を実装し、`ResidentKernelRuntime`（`ek_daemon.py`）および `ek_cli.py serve --mod-shelf <dir> [--max-auto-mods 3] [--auto-mod-ttl-sec 600] [--no-auto-recall]` へ統合してください。

1. **軽量本棚カタログ（`ModShelfCatalog` — 未接続時は `.egm` / `.db` 非マウント）**:
   - 指定された本棚ディレクトリ（複数指定可）直下の `*.aimod` パッケージを走査し、`AimodLoader.verify_pure_data_safety`（`.dll`/`.exe` 等の不正バイナリ検疫：違反 Mod は `quarantined` として記録し自動マウント対象から除外）を通過した Mod について、**`.egm` や `.db` を開かずに軽量インデックスのみ** を構築する。
   - インデックス項目：`mod_id`, `display_name`, `override_mode`, `path`, `manifest.json` 記載メタデータ、および初回スキャン時に高速抽出した軽量キーワード／識別子サマリ＋256d INT8 代表トリガーベクトル（`trigger.vec` があれば利用、なければタイトル・タグ・主要見出し／シンボル名から軽量生成しメモリ上のみ保持。1 Mod あたり数 KB 以下）。
2. **3 階層スロット管理（`Pinned` / `Auto-Paged` / `Shelf`）＋ LRU 枠上限 ＆ アイドル TTL 自動返却**:
   - **`pinned_mods`**: `--mod` または GUI / API から「固定（Pin）」指定された常時装着 Mod（自動アンマウントされない）。
   - **`auto_paged_mods`**: 自律想起によって本棚から一時マウントされた Mod。以下の **2 つの自動返却条件（どちらも GUI / API からライブ変更可能）** をバックグラウンドスレッド追加ゼロ（ターン開始時および `/v1/mods/shelf` 参照時の `time.monotonic()` 遅延評価）でサポートする：
     1. **LRU 枠数上限（`max_auto_mods`、既定 `3`）**: 上限を超えた場合、最終使用時刻が最も古い `auto_paged` Mod を自動的にアンマウントして `Shelf` へ戻す。
     2. **アイドル時間経過（`auto_mod_ttl_sec`、既定 `600.0` 秒、`0` 指定で時間返却 OFF）**: 最終ヒット／参照から `auto_mod_ttl_sec` 秒以上経過した `auto_paged` Mod を自動的にアンマウントして `Shelf` へ戻す。
   - **`auto_recall_enabled` 動的切替**: ランタイム中に `< 1 ms` で `Embedded Fixed Mode`（`auto_recall_enabled=False`：固定 Mod のみで動作）と `Dynamic Auto-Recall Mode`（`auto_recall_enabled=True`：不足時に本棚を自動検索・装着）を切り替えられるようにする。
3. **0-Token ホストオンデマンド想起フロー**:
   - `auto_recall_enabled=True` のターンにおいて、現在アクティブな（`pinned + auto_paged`）Mod 群で **L1 ヒットが `0` かつ L2 根拠が空（またはクエリ内の主要識別子・主題語が未ヒット）** だった場合、外部ワーカーへ `DELEGATE` する前（および `SEARCHED_EMPTY` で諦める前）に、`ModShelfCatalog` を **`< 1.0 ms`・0 LLM トークン** で照合する。
   - 関連スコアが明確な閾値を超えた本棚 Mod（上位最大 1〜2 個）が見つかれば、その場で動的マウントして `auto_paged_mods` に追加（上限超過時は LRU 返却）し、L1/L2 根拠を再取得してからコア推論を 1 ステップ実行する（既に `auto_paged_mods` 内にある Mod がヒットしたターンでは、その Mod の最終使用時刻を更新して LRU / TTL を延長する）。
   - 一般的な挨拶・算数・無関係な雑談では誤って本棚 Mod をマウントしない（Null-Safe 閾値設計）こと。
   - `/v1/chat/completions` の `ek_meta` に `auto_recalled_mods: list[str]`, `evicted_auto_mods: list[str]`, `shelf_lookup_ms: float`, `auto_recall_enabled: bool` を追加する。

## 2. Track 9-B: 外部依存ゼロのミニ GUI アプリケーションサーバー `Engram Kernel Cockpit`

`poc/poc_a_router/ui_cockpit.html`（単一ファイル完結・モダンなダークテーマ Cockpit UI・外部 CDN / 外部フォント通信ゼロ）を作成し、`ek_daemon.py` に以下の UI ＆管理 REST エンドポイントを追加してください。また `ek_cli.py serve` に `--open-ui` オプション（起動完了後に Windows なら Edge `--app=http://127.0.0.1:<port>/ui`、なければ既定ブラウザを非ブロッキング起動）を追加してください。

### 追加・拡張する REST API（`ek_daemon.py`）
- `GET /` および `GET /ui`: `ui_cockpit.html`（`text/html; charset=utf-8`）を配信
- `GET /v1/mods/shelf`: `{ "auto_recall_enabled": bool, "max_auto_mods": int, "auto_mod_ttl_sec": float, "pinned_mods": [...], "auto_paged_mods": [...], "shelf_mods": [...], "quarantined_mods": [...] }`（`auto_paged_mods` には残り TTL 秒数や最終使用経過秒数も含める）を返却
- `POST /v1/mods/shelf/config`: `auto_recall_enabled`, `max_auto_mods`, `auto_mod_ttl_sec`, 本棚再スキャン（`rescan: true`）や追加本棚パス登録を `< 5 ms` で動的更新
- `POST /v1/mods/pin`: 指定 `mod_id` の `Pinned ⇄ Shelf` / `Auto-Paged → Pinned` 昇格・降格、および Load-Order 順序変更を即時適用
- `POST /v1/mods/compile`: ローカルの Markdown / コードフォルダパスを指定してその場で `compile_aimod_fast` を実行し、本棚登録または即時マウントする API
- `GET /v1/telemetry/recent`: 直近 N ターン（例：最大 50 件のリングバッファ）のルーティング X-Ray 履歴を返却（外部の C# SDK や MCP・エージェントハーネスからのリクエストも GUI 上でリアルタイム観測できるようにするため）
- `GET /v1/crystallized` ＆ `POST /v1/crystallized/delete` ＆ `POST /v1/crystallized/export`: `99_user_crystallized.aimod` 内の蓄積チャンク一覧取得、個別チャンク削除（忘却）、および単体 `.aimod` パッケージへの 0-PII エクスポート API（セキュリティ上、全 API は `127.0.0.1` ローカルバインド前提としパストラバーサル等を適切に検証すること）

### `Engram Kernel Cockpit`（`ui_cockpit.html`）1画面 4 パネル要件
1. **トップステータスバー ＆ モード／返却条件コントロール**:
   - 稼働デバイス（`Intel(R) AI Boost` NPU 等）、常駐 Private RAM / Working Set、平均 `tok/s`、Profile（`gaming` / `dev_lan` / `cloud_max`）＆ Persona ドロップダウン切替、および **`[Embedded Fixed Mode ⇄ Dynamic Auto-Recall Mode]` トグルスイッチ** ＋ `max_auto_mods`（枠数）＆ `TTL 秒` のインライン設定コントロール。
2. **左ペイン：3 階層 Mod スタック（📌 Pinned / ⚡ Auto-Paged / 📚 Shelf）＆ ワンクリック `.aimod` ビルダ**:
   - 各 Mod のバッジ（`blend` / `replace`、`Auto-Paged` は残り TTL 表示）、ワンクリック装着・本棚返却・ピン固定・上下ボタンによる Load-Order 順序変更（切替時間 `ms` トースト表示）、およびソースフォルダパス入力による即時 `.aimod` コンパイルフォーム。
3. **中央ペイン：対話コンソール ＆ Live Routing X-Ray（思考・記憶レントゲン）**:
   - チャット送信 UI と、各ターンの裏側を一目で可視化する X-Ray カード（`Action`、`FSM Steps`、`L1 Hits`、`参照 L2 Chunks`、**`💡 Auto-Recalled Mod` / `↩️ LRU・TTL Evicted Mod` ハイライト**、`PII Scrubbed`、`TTFT`、`tok/s`）。自動ポーリングまたは手動更新で外部クライアント経由のターンもリアルタイム表示する。
4. **右ペイン：Crystallization Vault（`99_user_crystallized` 検収・忘却・書き出し箱）**:
   - 自動結晶化された知識チャンクの一覧確認、不要チャンクのワンクリック削除、配布用単体 `.aimod` エクスポート機能。

## 3. 実機 48 TOPS NPU 検証ハーネス ＆ 第 15 回帰スイート（計 66 検証項目）

新規ハーネス `poc/poc_b_socket/run_stage9_mod_shelf_and_gui.py` を作成してください。
1. **`--self-check`（`< 10 秒`、外部重み不要、第 15 回帰スイート・5 項目）**:
   - (1/5) `ek_core/` 組み込み純粋性検査（`ek_core` 内に `mod_shelf` / `ui_cockpit` への逆依存が `0` 件であること）＆ Fixed Mode オーバーヘッドゼロ検証
   - (2/5) `ModShelf` 本棚スキャン（`.dll` 汚染 Mod 自動検疫除外・未接続時 `.egm`/`.db` 非オープン検証）
   - (3/5) `Dynamic Auto-Recall` 0-Mod 開始 → 本棚からの自動マウント → `max_auto_mods=2` での決定論的 LRU 返却 ＆ `auto_mod_ttl_sec` 経過でのアイドル自動返却 → 一般雑談での誤マウント `0` 件検証
   - (4/5) Cockpit REST API 全エンドポイント（`/ui`, `/v1/mods/shelf`, `/v1/mods/shelf/config`, `/v1/mods/pin`, `/v1/mods/compile`, `/v1/crystallized/*`, `/v1/telemetry/recent`）実 TCP 往復検証
   - (5/5) `ek_cli.py serve --mod-shelf ... --max-auto-mods ... --auto-mod-ttl-sec ... --open-ui` 引数パーサ検証
2. **`--mode all`（実機 `Intel(R) AI Boost` 48 TOPS NPU × Champion `qwen3-1.7b-int4-awq-ov` E2E 計測）**:
   - **初期アクティブ Mod `0` 個（`mods=[]`）**、本棚（`--mod-shelf`, `max_auto_mods=2`）に 5 個の異分野 `.aimod` ＋ 1 個の `.dll` 混入不正 Mod を置いた状態で常駐 NPU デーモンを起動する。
   - ① `Fixed Mode`（`auto_recall_enabled=False`）で質問し、本棚を勝手にマウントせず正直に無知自覚（捏造 `0%`）することを確認。
   - ② REST API で `Dynamic Auto-Recall Mode`（`auto_recall_enabled=True`）へ `< 5 ms` で切り替え、本棚にある 3 つの異なる分野（例：Canary 3D SDK → Godot C# SDK → 反事実世界観）を順番に質問し、**モデル再起動ゼロで本棚から該当 `.aimod` だけを自動マウント（`< 15 ms`）して NPU が `100%` 正答すること**、および **3 分野目で `max_auto_mods=2` 上限により最古の Mod が自動的に本棚へ LRU 返却されること** を実測証明する。
   - ③ 短い TTL（例：`auto_mod_ttl_sec=1.5`）を API で設定してスリープ後にアクセスし、アイドル時間経過でも `Auto-Paged` Mod が本棚へ自動アンマウント返却（残留リーク `0%`）されることを実機 NPU 上で確認する。
   - ④ 無関係な一般質問 10 問（日英＋語彙ニアミス）で本棚の誤マウントが `0/10 (0.0%)` であること、`/ui` 配信 HTML サイズ・応答時間・常駐 Private RAM を計測し、`poc/.cache/stage9_results/stage9_shelf_and_gui_npu.json` に保存する。
3. **監査レポート ＆ 全 15 回帰スイート確認**:
   - `05_poc_and_eval/results/STAGE9_MOD_SHELF_AND_MINI_GUI_AUDIT.md` に全実測値をまとめ、既存 14 スイート＋新規 `run_stage9_mod_shelf_and_gui.py --self-check` の **全 15 スイート（計 66 検証項目）すべて終了コード `0` PASS** と `git status -s -uall` のバイナリ混入 `0` 件を確認して報告すること（コミットは未実施のまま待機）。
