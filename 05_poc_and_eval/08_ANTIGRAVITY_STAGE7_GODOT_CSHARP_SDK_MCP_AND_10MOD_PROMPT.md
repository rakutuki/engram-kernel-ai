# Google Antigravity 実行プロンプト — Stage-7: Godot 4 (.NET 8 / C#) 非同期クライアント SDK・外部依存ゼロ MCP サーバーブリッジ (`ek_cli.py mcp`) ＆ 10個 `.aimod` 同時装着 NPU 実機実証

以下をそのまま Google Antigravity へ貼り付けて実行してください。

---

```markdown
ワークスペース `<WORKSPACE_ROOT>` にて、プロジェクト憲法 `GEMINI.md`、総括レポート `06_reports/01_STAGE1_TO_5_COMPREHENSIVE_TECHNICAL_REPORT.md`、前回の監査レポート `05_poc_and_eval/results/STAGE6_2K_QUANT_AND_RESIDENT_DAEMON_AUDIT.md`、および以下の仕様書・実装を精読した上で、**Stage-7 実機実装・検証（Track 7-A: Godot 4 / .NET 8 単一ファイル非同期 C# クライアント SDK ＆ `dotnet` 実ビルド対 NPU 常駐デーモン E2E ＋ Track 7-B: 外部依存ゼロの MCP JSON-RPC 2.0 ブリッジ `ek_cli.py mcp` ＋ Track 7-C: 10個 `.aimod` 同時装着時の Null-Safe 耐性・`replace` 上書き・NPU レイテンシ実証）**を実行してください。

参照必須ドキュメント・コード:
- `GEMINI.md`（肥大化防止ルール・環境保護不変条件・全 12 回帰スイート死守）
- `03_mod_loader/01_MOD_PACKAGE_AND_LOADER_SPEC.md`（複数 `.aimod` ロードオーダー・`blend` / `replace` 競合解決・`trigger.vec` 仕様）
- `05_poc_and_eval/01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md`（`EK-Bench-Mini` 4 軸ゲート基準：特に 10 個 `.aimod` 同時装着時の Null-Safe 誤発火 `< 0.5%` 要件）
- `05_poc_and_eval/results/STAGE6_2K_QUANT_AND_RESIDENT_DAEMON_AUDIT.md`（Champion 2K NPU `qwen3-1.7b-int4-awq-ov` と `ek_daemon.py` 仕様）
- `poc/poc_a_router/ek_daemon.py`, `poc/ek_cli.py`, `poc/ek_core/aimod_loader.py`, `poc/ek_core/egm_mmap.py`, `poc/ek_core/ek_compile_fast.py`

---

## 0. 絶対厳守の環境・アーキテクチャガードレール（Phase 0 事前確認）

1. **既存環境・NPU ドライバ固定・外部パッケージ追加ゼロ**:
   - Python は必ず `poc\.venv\Scripts\python.exe` を使用し、既存の `torch==2.16.0+xpu` / `openvino==2026.5.1` / `nncf==3.5.0` を無傷で維持すること。**`mcp` 等の新規 pip パッケージや、C# 側の外部 NuGet パッケージ導入は一切禁止**（Python 標準ライブラリおよび `.NET 8` 標準ライブラリ `System.Net.Http` / `System.Text.Json` のみで実装し、完全オフライン・ゼロ依存を貫くこと）。
   - NPU ドライバ（現行 `32.0.100.5540`）はそのまま維持し、Champion 2K NPU モデル `poc\.cache\ov_models\qwen3-1.7b-int4-awq-ov` を使用すること。
2. **ポート衝突防止 ＆ `.NET` ビルド成果物の隔離**:
   - ローカル PC の `:8080` ポートには一切触れないこと（`ek_daemon` 既定は `127.0.0.1:18080`、自動テスト・ベンチマークでは必ずエフェメラルポート `port=0` を使用）。
   - ローカルの `.NET 8 SDK`（`dotnet --version` = `8.0.x`）で C# SDK をビルド・実行する際は、一時プロジェクトおよび `bin/` / `obj/` 出力先を必ず **`poc/.cache/dotnet_e2e/` または `tempfile.TemporaryDirectory()`** に隔離し、`sdk/godot_csharp/` 配下には純粋なソース（`.cs` と `README.md`）以外を一切残さないこと（`--no-restore` または NuGet 参照ゼロの最小 `.csproj` で高速オフラインビルドすること）。
3. **Git 汚染防止**:
   - `.dll`, `.exe`, `.pdb`, `bin/`, `obj/`, `.xml`, `.bin`, `.blob`, `.egm`, `.db`, `.aimod` 等が Git 未追跡状態でワークスペースに残らないようにすること。

まず Phase 0 として以下を確認してください:
- `git status -s` がクリーンであること
- `dotnet --version` が利用可能であること
- `GEMINI.md` 記載の既存 **全 12 スイート（計 51 項目）** がすべて終了コード `0` で PASS すること

---

## Track 7-A: Godot 4 (.NET 8 / C# 12) 単一ファイル非同期クライアント SDK ＆ 実プロセス対 NPU 常駐デーモン E2E

### 背景と狙い
Stage-6 で 3D ゲーム高負荷の裏で 30 FPS 割れを `5.33 倍` 抑え込む常駐 NPU デーモン（`ek_cli.py serve`, OpenAI 互換＋Mod 切替 API）が完成しました。これを Godot 4 (.NET / C#) の実 3D ゲームからコピー 1 つで即利用できる、**メイン描画スレッド非ブロッキング・ゼロ外部依存の単一ファイル C# クライアント SDK** として仕上げ、実 `.NET 8` プロセスから NPU 常駐デーモンを叩くライブ E2E 実証を行います。

### 実装・検証ステップ
1. **`sdk/godot_csharp/EngramKernelClient.cs` の新規作成（単一ファイル完結・NuGet 依存ゼロ）**:
   - `namespace EngramKernel.Client;`、`#nullable enable`、C# 12 / .NET 8 標準の `HttpClient` ＋ `System.Text.Json` のみで実装する（`GodotSharp.dll` が無い通常の `dotnet build` でもそのままコンパイルでき、かつ Godot 4 C# プロジェクトにそのまま配置して `_Ready()` や非同期タスクから呼べる設計とすること。内部 `await` には `ConfigureAwait(false)` を付与し、描画スレッドのデッドロックやフレーム落ちを防止する）。
   - **実装必須 API と型付きレスポンス DTO**:
     - `GetStatusAsync(CancellationToken ct = default)` → `GET /v1/status`（`Device`, `EngineMode`, `Profile`, `Persona`, `Mods`, `LastHotSwapMs`, `WorkingSetMb`, `PrivateMb`, `TotalTurns` 等を型安全に取得）
     - `ChatAsync(string userPrompt, string? persona = null, string? profile = null, string? systemPrompt = null, CancellationToken ct = default)` → `POST /v1/chat/completions`（アシスタント応答文字列 `Content` に加え、`ek_meta` の `Action`, `FsmSteps`, `L1EngramHits`, `L2ChunksUsed`, `UsedVerifiedL2Cache`, `DelegatedWorkerId`, `DirectArtifact`, `TurnWallMs`, `TtftMs`, `ThroughputTokS` を構造化プロパティとして取得）
     - `SwitchProfileAsync(string? profile = null, string? persona = null, IReadOnlyList<string>? loadOrder = null, CancellationToken ct = default)` → `POST /v1/mods/profile`（`< 5 ms` プロファイル／NPC 口調／Mod ロード順ホットスイッチ）
     - `MountModAsync(string modPath, bool activate = true, CancellationToken ct = default)` → `POST /v1/mods/mount`
     - `UnmountModAsync(string modId = "*", CancellationToken ct = default)` → `POST /v1/mods/unmount`
     - エラー時は HTTP ステータスコードとデーモンの `error` コード（例: HTTP `403` `"mod_security_violation"`）を保持する `EngramKernelApiException` を送出すること。
2. **`sdk/godot_csharp/README.md` の作成**:
   - Godot 4 (.NET 8) プロジェクトへの導入手順（1 ファイル配置のみ）、`ek_cli.py serve --ov-model ... --ov-device NPU` の起動コマンド、およびゲームシーン／NPC 切替に応じた非同期呼び出し＆`< 2 ms` `.aimod` ホットスワップの最小 C# サンプルコードを簡潔に記載する。
3. **実 `.NET 8` プロセス ⇄ `Intel(R) AI Boost` NPU 常駐デーモン ライブ E2E 検証**:
   - `poc/.cache/dotnet_e2e/` 内に `EngramKernelClient.cs` を参照する一時コンソールアプリを生成して `dotnet build` でコンパイルし（警告・エラー 0 を確認）、エフェメラルポートで起動した実機 NPU 常駐デーモン（Champion `qwen3-1.7b-int4-awq-ov`）に対して C# バイナリから実 TCP 通信を実行する:
     1. `GetStatusAsync`: `Device == "Intel(R) AI Boost"` 確認
     2. 未装着 `ChatAsync`: 架空ゲーム／戦術 SDK クエリに対し捏造 `0%`（`1 step`）確認
     3. `MountModAsync`: カナリア／戦術 `.aimod` 動的マウント → `ChatAsync` で 3 項目完全一致正答（`1 step`, `L1EngramHits > 0`）確認
     4. 不正 `.dll` 混入 Mod の `MountModAsync`: `EngramKernelApiException`（HTTP `403`, `mod_security_violation`）捕捉＆既存マウント無汚染確認
     5. `SwitchProfileAsync`（`< 5 ms` 口調切替）＆ `UnmountModAsync("*")` 後のゼロリーク確認。

---

## Track 7-B: 外部依存ゼロのローカル MCP サーバーブリッジ (`ek_mcp_server.py` + `ek_cli.py mcp`)

### 背景と狙い
コーディングエージェントや各種 MCP クライアントから、GPU 負荷 0% の常駐 NPU デーモンをそのままローカル知識・仕様書エンジンとして呼び出せるよう、Python 標準ライブラリのみで **MCP (Model Context Protocol) JSON-RPC 2.0 `stdio` サーバー** を実装します。

### 実装・検証ステップ
1. **`poc/poc_a_router/ek_mcp_server.py` の新規作成と `poc/ek_cli.py mcp` サブコマンド統合**:
   - 外部 `mcp` パッケージ等は一切使わず、標準入出力の JSON-RPC 2.0（標準 MCP `stdio` の 1 行 1 JSON メッセージ形式を基本とし、`Content-Length:` ヘッダ付きフレーミング入力が来た場合も自動判別して同形式で応答する両対応パーサ）を実装する。`stdout` は純粋な JSON-RPC 出力専用とし、診断ログはすべて `stderr` にのみ出力すること。
   - 接続モード: `--daemon-url`（既定 `http://127.0.0.1:18080`、稼働中の常駐デーモンへ HTTP 中継）を基本とし、オプションで `--ov-model` 指定時はインプロセス `ResidentKernelRuntime` を直接起動して単体完結も可能にする。
   - **実装必須 MCP メソッド＆ツール（5 種）**:
     - プロトコルメソッド: `initialize`（`protocolVersion`, `capabilities: {"tools": {}}`, `serverInfo` 返却）、`notifications/initialized`（通知のためレスポンス不要）、`ping`、`tools/list`、`tools/call`。
     - 公開ツール 5 種（JSON Schema `inputSchema` 付き）:
       1. `ek_status`: デーモンのデバイス・稼働状態・装着中 `.aimod`・プロファイル・口調・RAM 使用量を取得。
       2. `ek_ask`: `query`（必須）と任意の `persona` / `profile` を受け取り、NPU コアで根拠付き応答とルーティング統計（`action`, `steps`, `l1_hits`, `l2_chunks`, `tok_s`）を返す。
       3. `ek_mount_mod`: `path`（必須）の `.aimod` を動的マウントする（`.dll` 混入等のセキュリティ違反時はプロセスを落とさず MCP 標準の `isError: true` で安全にエラーメッセージを返す）。
       4. `ek_switch_profile`: `profile` / `persona` / `load_order`（空配列 `[]` で全アンマウント対応）を `< 5 ms` でホットスイッチする。
       5. `ek_compile_mod`: `input_paths`（配列）と `out_dir`, `mod_id`, `display_name`, `override_mode`, `auto_mount`（任意 bool）を受け取り、その場で Markdown やコード（C# / Python 等）を `.aimod` に高速コンパイル（必要なら即マウント）する。
2. **実サブプロセス MCP `stdio` ⇄ 実機 NPU デーモン セルフホスティング E2E 検証**:
   - `poc\ek_cli.py mcp --daemon-url http://127.0.0.1:<port>` を別プロセスとして `stdin/stdout` パイプ接続で起動し、`initialize` → `tools/list` → **`ek_compile_mod` で Track 7-A で作成したばかりの `sdk/godot_csharp/` 自身を `godot_csharp_sdk.aimod` にコンパイル＆自動マウント** → `ek_ask` で NPU に `EngramKernelClient` の主要非同期メソッド名を質問して 1 ステップ根拠正答を確認 → `.dll` 不正 Mod の `ek_mount_mod` で `isError: true` 遮断確認 → `ek_switch_profile` アンマウントまでを一貫実証する。

---

## Track 7-C: 10 個 `.aimod` 同時装着時の Null-Safe 耐性・`replace` パッチ優先度・NPU レイテンシ実証

### 背景と狙い
`05_poc_and_eval/01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md` の合格ゲート軸③（**10 個の `.aimod` 同時装着状態で無関係文での誤発火 `< 0.5%`・上位 `replace` パッチ追従・アンマウント残留 `0%`**）を、最終 250 問ベンチの前に実機 NPU 常駐デーモン上で完全実証します。

### 実装・検証ステップ
1. **10 個の独立 `.aimod` パッケージ自動生成と同時マウント**:
   - 9 個の互いに素なドメイン／ゲーム設定／SDK カートリッジ（`01`〜`09`、`override_mode="blend"`）＋ 上位ホットフィックスパッチ 1 個（`10_hotfix_override.aimod`、`override_mode="replace"` でベースパック内の特定 API のエラーコード・アライン値を新仕様へ上書き）の **計 10 個の `.aimod`** をビルドし、稼働中の NPU 常駐デーモンへ **10 個すべて同時にマウント** する。
2. **計測・合格基準**:
   - **10-Mod 同時プロファイル有効化レイテンシ**（目標 `< 15 ms`）、10 カートリッジ横断 L1 `.egm` 照合時間（`< 0.5 ms`）、および 10 個装着前後のデーモン Private RAM 増分（`mmap` による省メモリ性の実測）。
   - **10-Mod 混在下の検索純度＆`replace` 上書き検証**: 非パッチ項目が他 9 個の Mod に邪魔されず `100%` 正答できること、および `10_hotfix_override.aimod` でパッチした項目が **新仕様 `100%` 一致・旧仕様リーク `0.0%`** で NPU から即答されること。
   - **無関係一般文 50 文での Null-Safe 耐性監査**: 10 個すべての `.egm` が同時装着された状態で、専門語を含まない日英の一般質問・雑談文 50 文に対して L1 Verify-Tag 誤ヒット率が **`< 0.5%`** であること（および NPU 応答への架空エラーコード混入 `0%`）。
   - **10-Mod 一括アンマウント後のゼロリーク**: `load_order=[]` 切替後、記憶リークが **`0.0%`** であること。

---

## 成果物と完了条件（Definition of Done）

1. **新規・更新実装ファイル**:
   - `sdk/godot_csharp/EngramKernelClient.cs` ＆ `sdk/godot_csharp/README.md`（単一ファイル .NET 8 / Godot 4 C# クライアント SDK）
   - `poc/poc_a_router/ek_mcp_server.py` ＆ `poc/ek_cli.py`（`mcp` サブコマンド追加）および `poc/poc_a_router/__init__.py` エクスポート更新
2. **検証ハーネス**: `poc/poc_b_socket/run_stage7_sdk_mcp_and_10mod.py` を新規作成すること。
   - `--self-check` モード（外部 LLM 重み不要、10 秒以内に完走する高速 CI 回帰チェック：① MCP `stdio` JSON-RPC 2.0 ハンドシェイク＋全 5 ツール＋`.dll` `isError: true` 検証、② 10 個 `.aimod` 同時マウントでの `replace` 上書き＆一般文 50 文 Null-Safe `< 0.5%` 検証、③ `dotnet` が存在する環境での `EngramKernelClient.cs` ビルド＆モックデーモン通信チェックまたは構文契約検証）を必ず実装すること。
   - `--mode all`（および `--mode track7a` / `track7b` / `track7c`）で実機 NPU 常駐デーモンを用いた全トラック計測を実行し、生 JSON を `poc/.cache/stage7_results/` に出力すること（一時 `.NET` ビルド成果物も `poc/.cache/` 外へ一切漏らさないこと）。
3. **監査レポート**: `05_poc_and_eval/results/STAGE7_GODOT_CSHARP_SDK_MCP_AND_10MOD_AUDIT.md` を作成し、Track 7-A（C# `.NET 8` ビルド＆NPU 実通信レイテンシ・例外遮断結果）、Track 7-B（MCP 全 5 ツール＆C# SDK セルフコンパイル質疑結果）、Track 7-C（10-Mod 同時装着時の切替時間・RAM 増分・`replace` 純度・50 文 Null-Safe 誤発火率）の全定量結果を記載すること。
4. **全 13 スイート完全 PASS**:
   - `GEMINI.md` 記載の既存 12 スイート ＋ 新規 `run_stage7_sdk_mcp_and_10mod.py --self-check` の **全 13 スイート** がすべて終了コード `0` で PASS し、`git status -s` に `.dll` / `.exe` / `bin/` / `obj/` / `.blob` / `.aimod` 等のバイナリ混入が 0 件であることを確認して報告してください（Git コミットは監査後に実施するため不要です）。
```
