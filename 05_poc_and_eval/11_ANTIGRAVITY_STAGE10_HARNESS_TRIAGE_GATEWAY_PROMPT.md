# Stage-10 Execution Prompt — Agent Harness First-Line Triage Gateway (`NPU Tier-0` × `ModShelf` × `Arc 140V Tier-2`) & `EK-Harness-Triage-60` Empirical Validation

`<WORKSPACE_ROOT>`（現在 `main` HEAD `7c8a376`、全 15 回帰スイート / 66 検証項目 PASS）において、組み込み最小コア `poc/ek_core/` の純粋性（変更 `0 B`）を完全に保ったまま、常駐 NPU デーモン（`127.0.0.1:18080`）を外部エージェントハーネスの前段に配置する **「一次受けトリアージ・ゲートウェイ（First-Line Triage Gateway）」** へと外殻拡張し、同一 Lunar Lake SoC 上の **`Intel(R) AI Boost` 48 TOPS NPU（Tier-0 一次受け）× `Intel(R) Arc(TM) 140V` iGPU（Tier-2 上位委任先）** ヘテロジニアス実機構成で **`EK-Harness-Triage-60`（4 シナリオ・2 エポック反復実験）** の定量実証を実施してください。

## 0. 事前必読ファイルと絶対厳守ルール（Hard Invariants & Embedded Purity）

作業開始前に必ず以下を確認してください。
1. `GEMINI.md`（肥大化防止・バックボーン 100% 凍結・`.egm` ABI v0.1 `64B+264B`・純粋データセキュリティ・**Hard Invariant #5 `poc/ek_core/` 組み込み純粋性**・全 15 回帰スイート）
2. `poc/poc_a_router/ek_daemon.py`, `poc/poc_a_router/mod_shelf.py`, `poc/poc_a_router/ek_mcp_server.py`, `poc/poc_a_router/host_fsm.py`, `poc/poc_a_router/pii_scrubber.py`, `poc/poc_a_router/ui_cockpit.html`, `poc/ek_cli.py`

### アーキテクチャ層分離・環境ガードレール（違反禁止）
- **Layer-0（`poc/ek_core/`）変更 `0 B` の死守**:
  - `poc/ek_core/` 配下のファイルは **1 バイトも変更しないこと**（`git diff poc/ek_core/` が空であること）。ゲートウェイ透過制御・SSE ストリーミング・ROI 集計はすべて外殻 `poc/poc_a_router/` に実装すること。
  - `--mod-shelf` や `--upstream-url` 未指定の **Embedded Fixed Mode** では、従来通り追加オーバーヘッド `0.00 ms` で動作すること。
- **外部フレームワーク・新規パッケージ追加禁止**:
  - Python 実行は必ず `poc\.venv\Scripts\python.exe` を用い、新規 pip / npm / 外部 CDN 依存は一切追加しないこと（`ui_cockpit.html` も引き続き外部通信ゼロの単一 HTML とすること）。
- **ポート保護 ＆ Git クリーンネス**:
  - ポート `:8080` は絶対に使用しないこと（`serve` 既定は `127.0.0.1:18080`、自動テストおよびベンチマーク内の NPU ゲートウェイ／iGPU 上位ワーカーはすべて `port=0` エフェメラルポートで起動すること）。
  - 一時 `.aimod`・`.db`・`.egm`・ワイヤ監査ログ・生 JSON 結果は `poc/.cache/stage10_results/` または `TemporaryDirectory` に隔離し、**作業完了時は `git commit` を実行せずクリーンな未コミット状態で報告すること**。

## 1. Track 10-A: エージェントハーネス一次受けゲートウェイ外殻（`poc/poc_a_router/harness_gateway.py` + `ek_daemon.py` + `ek_mcp_server.py` + `ek_cli.py`）

小型モデルをエージェントハーネスの前段に置く際の最大の失敗要因である「複雑な `tools` ループの過信横取り・破壊」を構造的に防ぎつつ、既知・結晶化ドメインの `0-Network` NPU 即答と Tier-3 PII 遮断 1 ホップ委任を両立する Dual-Entry Gateway を実装してください。

1. **上位ワーカー＆結晶化オーバーレイのライブ構成（CLI ＆ REST API）**:
   - `ek_cli.py serve` に `--upstream-url <http://.../v1/chat/completions>`, `--upstream-model <id>`, `--upstream-tier <1|2|3>`（既定 `3` 相当の PII スクラブ保護、または明示 `--force-pii-scrub` フラグ）, `--overlay-dir <writable_99_user_crystallized_dir>` を追加し、コマンド 1 行で一次受けゲートウェイとして起動できるようにする。
   - `ek_daemon.py` に `GET /v1/gateway/stats`（ルート別ターン集計・ローカルオフロード率・回避上位コール数・推定節約トークン数・PII スクラブ発動件数・結晶化ヒット数）および `POST /v1/gateway/config`（`upstream_url`, `upstream_model`, `force_pii_scrub`, `passthrough_char_threshold` 等の動的変更・リセット）を追加する。
2. **Harness Complexity & Tool-Schema Passthrough Guard（`HarnessPassthroughGuard`）**:
   - `POST /v1/chat/completions` 受信時、LLM 推論を回す前の **`< 0.5 ms`・0 LLM トークン** でペイロードを検査する：
     - **① `PASSTHROUGH_TOOL`（エージェント `tools` ループ保護）**: リクエストに非空の `tools`（または `functions`）、明示的な `tool_choice`（`"none"` 以外）、あるいは `messages` 内に `role == "tool"` / `tool_calls` 継続状態が含まれる場合、1.7B NPU で平文横取りせず即座に上位透過パスへ送る。
     - **② `PASSTHROUGH_COMPLEX`（長大コンテキスト保護）**: 全メッセージ合計文字数が閾値（既定 `3,200` 文字、ライブ変更可）を超える大規模複数ファイル diff 要求等であり、かつ現在装着中 Mod／`ModShelf` で明確な L1 仕様ヒットが無い場合、2K コンテキスト切り捨てによる劣化を防ぐため上位透過パスへ送る。
   - **透過パスにおける双方向 Tier-3 PII スクラブ＆`tool_calls` 復元**:
     - `PASSTHROUGH_TOOL` / `PASSTHROUGH_COMPLEX` でもホスト CPU の `Tier3PIIScrubber` を必ず通し、外向きメッセージ内の秘密鍵（`sk-...`, `ghp_...`, `AKIA...`, `Bearer ...`, PEM 等）を非可逆マスクし、ローカル個人パス（`C:\Users\...` 空白・日本語フォルダ含む、`/home/...`）を `<LOCAL_PATH_N>` へ退避してから上位エンドポイントへ `tools` / `tool_choice` / `response_format` ごと 1 ホップ転送する。
     - 上位応答の受信時は、`choices[*].message.content` だけでなく **`choices[*].message.tool_calls[*].function.arguments` JSON 文字列内の `<LOCAL_PATH_N>` も正確に元のローカルパスへ双方向復元** してハーネスへ返却する（上位が `503` / 接続不能の場合はハングせず明快な構造化縮退応答または適切なエラー詳細を即座に返すこと）。
3. **6 値ゲートウェイルート分類・診断 HTTP ヘッダ・SSE ストリーミング（`stream: true`）**:
   - 全ターンを一意の `gateway_route` に分類し、`ek_meta["gateway_route"]`・テレメトリ履歴・HTTP レスポンスヘッダ `X-EK-Route`（および `X-EK-Recalled-Mods`, `X-EK-PII-Scrubbed`, `X-EK-Upstream-Called`）へ記録する：
     - `LOCAL_DIRECT`: 既存装着 Mod または安全な一般応答により上位コール `0` で NPU 即答
     - `SHELF_RECALLED`: `ModShelf` から未接続 `.aimod` を自動マウントして上位コール `0` で NPU 即答
     - `CRYSTALLIZED_HIT`: `99_user_crystallized.aimod` の検証済みキャッシュ／結晶化チャンクにより上位コール `0` で NPU 即答
     - `DELEGATED_UPSTREAM`: NPU が無知を自覚（`DELEGATE`）し、PII スクラブ付き 1 ホップ上位委任＋`VerificationGate` 検収＋`99_user_crystallized` 自動結晶化を実行
     - `PASSTHROUGH_TOOL` / `PASSTHROUGH_COMPLEX`: Harness Guard による PII スクラブ付き 0-token 上位透過委任
     - `FAILSAFE_ABSTAIN`: 上位未設定または上位 `503`/切断時に捏造ゼロで安全に無知自覚・縮退応答
   - OpenAI クライアント／ハーネスが `"stream": true` を指定した場合、標準 `text/event-stream`（`data: {"id":...,"object":"chat.completion.chunk",...}\n\n` 〜 `data: [DONE]\n\n`、`tool_calls` 含む）で返却できるよう対応する。
4. **MCP 一次相談ツール（`ek_mcp_server.py` への `ek_triage_query` 追加）**:
   - MCP 経由のエージェントハーネスがクラウド推論や広域検索の前にローカル NPU＋本棚＋結晶化知識へ `0-Network` 一次照会できる第 6 のツール `ek_triage_query(query: str, allow_upstream: bool = False)` を追加する。根拠が揃っている場合は `confidence_tier: "grounded_local"` と回答・参照 Mod/チャンクを返し、未知の場合は捏造せず `confidence_tier: "needs_upstream"` を構造化 JSON で返すこと。

## 2. Track 10-B: `Engram Kernel Cockpit`（`poc/poc_a_router/ui_cockpit.html`）Live Gateway ROI 可視化

単一ファイル・外部 CDN ゼロの `ui_cockpit.html` を拡張し、ハーネス稼働中の一次受け価値が一目で分かる **Gateway ROI メーター** を追加してください。
- トップまたは専用サマリーストリップに **① Local NPU Offload Rate (`%`)**、**② Saved Upstream Calls / Est. Saved Tokens**、**③ PII Scrub Protections (`0 B` Leak Badge)**、**④ Crystallized Reuse Hits**、および **Upstream Worker 接続ステータス** をリアルタイム表示する。
- 中央の **Live Routing X-Ray** 各ターンカードに `gateway_route` バッジ（`SHELF_RECALLED` / `CRYSTALLIZED_HIT` / `PASSTHROUGH_TOOL` / `DELEGATED_UPSTREAM` / `FAILSAFE_ABSTAIN`）を色分け表示する。

## 3. Track 10-C: 実機 NPU Tier-0 × `Arc 140V` iGPU Tier-2 定量実証（`EK-Harness-Triage-60`）＆ 第 16 回帰スイート（計 71 検証項目）

新規ハーネス `poc/poc_b_socket/run_stage10_harness_triage_gateway.py` を作成してください。

1. **`--self-check`（`< 10 秒`、外部重み不要、第 16 回帰スイート・5 項目）**:
   - `(1/5)` `poc/ek_core/` 組み込み純粋性アサート（`ek_core` からの `mod_shelf` / `harness_gateway` / `ek_daemon` 逆インポート `0` 件 ＆ Fixed Mode オーバーヘッドゼロ）
   - `(2/5)` `HarnessPassthroughGuard`：`tools` 付きリクエストの `PASSTHROUGH_TOOL` 判定、`tool_calls[*].function.arguments` 内 `<LOCAL_PATH_N>` 双方向パス復元、および上位受信生 TCP ペイロードの秘密鍵／生パス **`0 B` 漏洩監査**
   - `(3/5)` `stream: true` SSE チャンク仕様準拠（通常回答および `tool_calls` 透過の両方）＋ `X-EK-Route` ヘッダ検証
   - `(4/5)` 2 エポック結晶化コール逓減ループ（Pass-1 未知質問 → 上位委任＆`99_user_crystallized` 蓄積 → 上位停止 → Pass-2 言い換え質問で `CRYSTALLIZED_HIT` 上位コール `0` 即答）
   - `(5/5)` MCP `ek_triage_query`（`grounded_local` vs `needs_upstream`）＆ `/v1/gateway/stats`・`ui_cockpit.html`（外部 CDN `0`）契約検証

2. **`--mode all`（実機 `Intel(R) AI Boost` 48 TOPS NPU × `Intel(R) Arc(TM) 140V` iGPU ヘテロジニアス `EK-Harness-Triage-60` 実験）**:
   - 同一 PC 上で **Tier-2 上位ワーカー（`Arc 140V` OpenVINO GPU + ワイヤ PII 監査プロキシ + `tools` 呼び出し応答サポート）** と **Tier-0 一次受けゲートウェイ（`Intel AI Boost` NPU、Champion `qwen3-1.7b-int4-awq-ov`、初期装着 `0` Mod、`--mod-shelf` 4 パック、`max_auto_mods=3`、書き込み可能 `99_user_crystallized.aimod`、`--force-pii-scrub`）** を同時起動する。
   - 以下の **4 シナリオ計 60 タスク（S3 は Pass-1 / Pass-2 の 2 周＝計 75 ゲートウェイターン）＋ 対照 Baseline 計測** を実機実行し、すべての KPI を定量測定する：
     - **S1: 既知仕様・SDK 照会（15 件）** — 本棚 `.aimod`（Canary 3D SDK・Godot C# SDK・反事実ロア・`engram-kernel` 仕様）に関するハーネス質問。初期 `0` Mod から `ModShelf` 自動想起でローカル完結すること（目標：ローカルオフロード率 **`>= 90%`**、事実一致率 **`>= 90%`**、上位コール `0`）。
     - **S2: 機密 PII 混入デバッグ相談（15 件）** — `sk-...` / `ghp_...` / `AKIA...` / `Bearer` 秘密鍵と `C:\Users\...`（空白・日本語パス含む）が混在するエラー解析相談。上位ワーカー受信生バイト上の PII 漏洩 **`0 B`（100% 遮断）** かつハーネス返却テキスト内のローカルパス復元率 **`100%`** を検証。
     - **S3: 未知アーキテクチャ・障害原因質問 × 2 エポック反復（15 件 × 2 周 = 30 ターン）**:
       - **Pass-1（初回）**: 本棚に無い新規技術仕様 15 件。NPU の過信捏造率 **`<= 2.0%`** で上位 `Arc 140V` へ 1 ホップ委任し、`VerificationGate` 検収を経て `99_user_crystallized.aimod` へ自動結晶化する。
       - **Pass-2（言い換え再照会・上位ワーカー遮断）**: 上位ワーカーへの通信を遮断した状態で、15 件すべてを別表現（言い換えクエリ）で再質問し、**Pass-2 上位コール削減率 `>= 80%`** で NPU が `0-Network` 正答することを実証する。
     - **S4: エージェント `tools` 多段ループ・長大 diff・上位 `503` 障害縮退（15 件）** — OpenAI `tools` スキーマ付き関数呼び出し 10 件（`role: "tool"` 継続ターンおよび引数内ローカルパス復元を含む）＋ 長大複数ファイル diff 相談 3 件 ＋ 上位 `503` 障害注入 2 件。**ハーネス `tool_calls` 破壊 `0` 件（`0.0%`）**・ワイヤ PII **`0 B`**・`503` 時の非ハング安全縮退を実証する。
   - あわせて `stream: true` SSE 実機往復、MCP `ek_triage_query` 実機往復、**対照群（全件 `Arc 140V` 上位直結 Baseline）との上位コール数・上位トークン消費量・平均レイテンシ・常駐 NPU Private RAM（`< 1.0 GB`）比較表** を `poc/.cache/stage10_results/stage10_harness_gateway_npu_igpu.json` に保存する。

3. **監査レポート ＆ 全 16 回帰スイート完走確認**:
   - `05_poc_and_eval/results/STAGE10_HARNESS_TRIAGE_GATEWAY_AUDIT.md` に全実測データ（Pass-1 → Pass-2 オフロード率推移、Baseline 比コール／トークン削減率、ワイヤ PII `0 B` 証明、`tool_calls` 透過成功率、NPU Private RAM）をまとめる。
   - 既存 15 スイート＋新規 `run_stage10_harness_triage_gateway.py --self-check` の **全 16 スイート（計 71 検証項目）すべて終了コード `0` PASS** と、`git diff poc/ek_core/` が空（`0 B` 変更）であること、`git status -s -uall` にバイナリ・キャッシュ混入が `0` 件であることを確認して報告すること（コミットは未実施のまま待機）。
