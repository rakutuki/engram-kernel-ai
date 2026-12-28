# Stage-7 Godot 4 (.NET 8) 単一ファイル C# SDK・外部依存ゼロ MCP `stdio` ブリッジ ＆ 10 個 `.aimod` 同時装着 Null-Safe / `replace` 実機 NPU 監査レポート (`STAGE7_GODOT_CSHARP_SDK_MCP_AND_10MOD_AUDIT.md`)

作成日: 2026-12-24  
対象リポジトリ: `engram-kernel-ai`（Stage-6 統合後）  
参照仕様・前提監査: [GEMINI.md](../../GEMINI.md) / [01_MOD_PACKAGE_AND_LOADER_SPEC.md](../../03_mod_loader/01_MOD_PACKAGE_AND_LOADER_SPEC.md) / [01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md](../01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md) / [STAGE6_2K_QUANT_AND_RESIDENT_DAEMON_AUDIT.md](./STAGE6_2K_QUANT_AND_RESIDENT_DAEMON_AUDIT.md)

---

## 1. エグゼクティブサマリー

Stage-7 では、Lunar Lake 実機（Intel Core Ultra 7 258V — `Intel(R) AI Boost` 48 TOPS NPU / ドライバ `32.0.100.5540`、Champion 2K モデル `qwen3-1.7b-int4-awq-ov`、`.NET 8.0.424`）において、**外部 pip / NuGet パッケージ追加ゼロ**の原則を貫きつつ以下 3 トラックの実機実装・シリコン実証を完遂した。

| 検証トラック | 判定 | 核心実測スコア（すべて実機 `Intel(R) AI Boost` NPU 常駐デーモン） | 実証した最重要アーキテクチャ・実装知見 |
| :--- | :---: | :--- | :--- |
| **Phase 0: 環境固定 ＆ 初期回帰確認** | **PASS** | 既存全 12 スイート（51 項目）100% PASS / `git status -s` クリーン<br>`dotnet 8.0.424`, `torch==2.16.0+xpu`, `openvino==2026.5.1`, `nncf==3.5.0` 無傷 | 既存環境・NPU ドライバ・`:8080` ポート非干渉を厳守し、全テストでエフェメラルポート `port=0` を使用 |
| **Track 7-A: Godot 4 / .NET 8 単一ファイル非同期 C# SDK ＆ 実プロセス対 NPU E2E** | **STRONG PASS** | ・`sdk/godot_csharp/EngramKernelClient.cs` 単一ファイル完結（NuGet `0`）<br>・`.NET 8` Release 実ビルド: **`2,412.9 ms`（警告 0・エラー 0）**、`sdk/godot_csharp/` 汚染 0 件<br>・未装着捏造 **`0.0%` (0/3)** → 動的マウント (`15.613 ms`) → 3 項目完全一致 **`100.0%` (3/3)** (`1 step`, `L1=1`, `25.2〜25.6 tok/s`)<br>・`.dll` 不正 Mod: **`EngramKernelApiException` (HTTP `403`, `mod_security_violation`)** 捕捉・無汚染<br>・プロファイル切替 **`1.721 ms`** (`< 5 ms`) / 全アンマウント **`0.571 ms`**・リーク **`0.0%` (0/2)** | `GodotSharp.dll` 非依存・全内部 `await` へ `ConfigureAwait(false)` 適用により、Godot 4 のメイン描画スレッドを 1 ミリ秒も塞がず NPU 常駐デーモンと型安全に通信できる単一ファイル SDK を実バイナリで実証 |
| **Track 7-B: 外部依存ゼロ MCP JSON-RPC 2.0 `stdio` ブリッジ (`ek_cli.py mcp`)** | **STRONG PASS** | ・標準ライブラリのみで NDJSON ＆ `Content-Length:` 自動判別両対応・公開ツール 5 種完備<br>・実サブプロセス `ek_cli.py mcp` ⇄ NPU セルフホスティング E2E:<br>　- `ek_compile_mod` で **`sdk/godot_csharp/` 自身を `256.48 ms`** でコンパイル＆自動マウント (`1.477 ms`)<br>　- `ek_ask` で NPU が `EngramKernelClient` 主要非同期メソッド **`5/5` 全一致 ＋ `EngramKernelApiException`** を **`1 step` (`L1=2`, `22.96 tok/s`)** で即答<br>　- `.dll` 不正 Mod を **`isError: true` (`mod_security_violation`)** で安全遮断・プロセス生存<br>　- `ek_switch_profile` (`load_order=[]`) **`0.795 ms`** アンマウント・終了コード `0` | `stdout` 純粋 JSON-RPC 固定（ログは `stderr` 専用）のゼロ依存ローカル MCP ブリッジにより、外部エージェントから GPU 負荷 0% の NPU 知識エンジンと即時 `.aimod` コンパイラを透過利用できることを実証 |
| **Track 7-C: 10 個 `.aimod` 同時装着 Null-Safe 耐性・`replace` 上書き・NPU レイテンシ** | **STRONG PASS** | ・**10-Mod 一括有効化**: 平均 **`4.422 ms`**（最大 `6.277 ms`, `< 15 ms` 圧勝）<br>・**10 カートリッジ横断 L1 `.egm` 照合**: 平均 **`0.3879 ms`** (`< 0.5 ms` 合格)<br>・**10 個同時装着 Private RAM 増分**: **`+6.8 MB`**（`0.68 MB/Mod`、`mmap` 省メモリ実証）<br>・非パッチ 5 問（Mod 01/03/05/07/09）: **`100.0%` (5/5)** (`1 step`, `24.6〜36.8 tok/s`)<br>・`10_hotfix_override` (`replace`): 新仕様 **`100.0%` (2/2)**・**旧仕様リーク `0.0%` (0/2)**<br>・**日英一般文 50 文 Null-Safe 監査**: L1 誤発火 **`0/50 (0.00%)`** (`< 0.5%` 合格)・架空エラー混入 **`0/50 (0.00%)`** (`24.09 tok/s`)<br>・10-Mod 一括アンマウント (`4.387 ms`): 記憶リーク **`0.0%` (0/4)** | 10-Mod 実証中に発見した 2 つの構造課題（①L2 `all_dbs[:4]` 切り捨て、②長識別子の 3 文字末尾スパンによる他 Mod／一般英文衝突）を ABI v0.1 互換のまま根本解決し、`EK-Bench-Mini` 軸③ゲート（`< 0.5%`）を **0.00%** で突破 |

---

## 2. Track 7-A: Godot 4 (.NET 8 / C# 12) 単一ファイル非同期クライアント SDK ＆ 実プロセス対 NPU E2E

### 2.1 SDK 設計・成果物
- **[sdk/godot_csharp/EngramKernelClient.cs](../../sdk/godot_csharp/EngramKernelClient.cs)**: `namespace EngramKernel.Client;`、`#nullable enable`、`System.Net.Http` ＋ `System.Text.Json` のみで構成（外部 NuGet 依存 0、全内部 `await` へ `.ConfigureAwait(false)` 付与）。`GetStatusAsync`, `ChatAsync`, `SwitchProfileAsync`, `MountModAsync`, `UnmountModAsync` の 5 メソッド、型付き DTO レコード、および HTTP ステータス・デーモン `error` コードを保持する `EngramKernelApiException` を実装。
- **[sdk/godot_csharp/README.md](../../sdk/godot_csharp/README.md)**: Godot 4 (.NET 8) への 1 ファイル導入手順、`ek_cli.py serve` NPU 起動コマンド、および描画スレッド非ブロッキングのシーン／NPC 切替サンプルを記載。
- **ビルド隔離**: `.NET 8` E2E 一時プロジェクトおよび `bin/` / `obj/` 成果物はすべて `poc/.cache/dotnet_e2e/` へ隔離し、`sdk/godot_csharp/` 配下は `["EngramKernelClient.cs", "README.md"]` の 2 ファイルのみであることを自動アサート確認済み。

### 2.2 実 `.NET 8` バイナリ ⇄ `Intel(R) AI Boost` NPU 常駐デーモン ライブ実測表

生 JSON: `poc/.cache/stage7_results/track7a_dotnet_npu_e2e.json`（Champion `qwen3-1.7b-int4-awq-ov`, 2K NPU）

| 検証フェーズ（`.NET 8` Release 実行バイナリから実 TCP 通信） | 呼び出し API | 実測レイテンシ / 速度 | 実測結果・判定 |
| :--- | :--- | :---: | :--- |
| **0. `.NET 8` C# SDK ビルド** (`TreatWarningsAsErrors=true`) | `dotnet build -c Release` | **`2,412.86 ms`** | 警告 **`0`** / エラー **`0`** / 外部 NuGet `0` — **PASS** |
| **1. NPU デーモン状態取得** | `GetStatusAsync()` | RTT `150.49 ms` | `Device == "Intel(R) AI Boost"`, `EngineMode == "openvino_direct_hal"`, `WS 1,997.1 MB` / `Private 975.8 MB` — **PASS** |
| **2. 未装着 Canary 3 問** | `ChatAsync()` × 3 | Wall `3,385〜3,749 ms`<br>TTFT `688〜742 ms` (`23.5〜25.1 tok/s`) | 捏造 **`0.0%` (0/3)** / 全 3 問 **`1 step`** / `L1EngramHits = 0` (`ASK_USER`) — **PASS** |
| **3. 動的 Mod マウント** (`canary_sdk.aimod`) | `MountModAsync()` | 内部 **`15.613 ms`** (RTT `34.02 ms`) | `org.engram_kernel.canary_sdk` を再コンパイル 0 で動的装着 — **PASS** |
| **4. 装着後 Canary 3 問** | `ChatAsync()` × 3 | Wall `4,141〜4,163 ms`<br>TTFT `667〜683 ms` (`25.2〜25.6 tok/s`) | 3 項目完全一致 **`100.0%` (3/3)** / 全 3 問 **`1 step`** / `L1EngramHits = 1` / `L2Chunks = 4` — **PASS** |
| **5. `.dll` 混入不正 Mod 投入** (`malicious_hook.dll`) | `MountModAsync()` | RTT **`8.57 ms`** | **`EngramKernelApiException`** 捕捉 (`StatusCode == 403`, `ErrorCode == "mod_security_violation"`), 既存マウント無汚染 — **PASS** |
| **6. プロファイル＆口調ホット切替** (`dev_lan` / `concise_tech_ja`) | `SwitchProfileAsync()` → `ChatAsync()` | 内部 **`1.721 ms`** (RTT `12.84 ms`)<br>切替後ターン `3,453.54 ms` | `< 5 ms` 目標クリア / 切替直後もロード `0 ms` で正答 — **PASS** |
| **7. 全アンマウント ＆ ゼロリーク監査** | `UnmountModAsync("*")` → `ChatAsync()` × 2 | 内部 **`0.571 ms`** (RTT `8.62 ms`) | `Mods == []`, リーク **`0.0%` (0/2)**, 最終 `TotalTurns = 9`, `Private 955.2 MB` — **PASS** |

---

## 3. Track 7-B: 外部依存ゼロのローカル MCP サーバーブリッジ (`ek_mcp_server.py` + `ek_cli.py mcp`)

### 3.1 実装概要
- **[poc/poc_a_router/ek_mcp_server.py](../../poc/poc_a_router/ek_mcp_server.py)** および **[poc/ek_cli.py](../../poc/ek_cli.py)**（`mcp` サブコマンド追加）: Python 標準ライブラリのみで JSON-RPC 2.0 `stdio` サーバーを構築（外部 `mcp` パッケージ不使用）。標準 MCP の NDJSON（1 行 1 JSON）に加え、`Content-Length:` ヘッダ付きフレーミングも自動判別し同形式で応答する両対応バイナリ I/O を備え、`stdout` は純粋 JSON-RPC 専用・診断ログは `stderr` のみへ出力する。
- **接続モード**: `--daemon-url`（既定 `http://127.0.0.1:18080`、常駐デーモン中継）に加え、`--ov-model` 指定時のインプロセス `ResidentKernelRuntime` 単体起動にも対応。
- **公開ツール 5 種（JSON Schema `inputSchema` 付き）**: `ek_status`, `ek_ask`, `ek_mount_mod`, `ek_switch_profile`, `ek_compile_mod`。

### 3.2 実サブプロセス MCP `stdio` ⇄ NPU デーモン セルフホスティング E2E 実測表

生 JSON: `poc/.cache/stage7_results/track7b_mcp_npu_e2e.json`（`ek_cli.py mcp --daemon-url http://127.0.0.1:<ephemeral>` を `stdin/stdout` パイプ接続）

| ステップ | MCP メソッド / ツール | 実測 RTT / 内部時間 | 実測結果・判定 |
| :--- | :--- | :---: | :--- |
| **1. ハンドシェイク＆ディスカバリ** | `initialize` → `notifications/initialized` → `ping` → `tools/list` | `initialize`: `387.14 ms`（初回起動込）<br>`ping`: `0.09 ms` / `tools/list`: `0.11 ms` | `protocolVersion: "2024-11-05"`, `serverInfo.name: "engram-kernel-ai"`, 全 5 ツール JSON Schema 返却 — **PASS** |
| **2. NPU デーモン確認** | `ek_status` | `66.38 ms` | `device == "Intel(R) AI Boost"`, `Private 978.4 MB` — **PASS** |
| **3. C# SDK セルフコンパイル＆自動マウント** | `ek_compile_mod` (`sdk/godot_csharp/`, `auto_mount=true`) | 合計 **`256.48 ms`**<br>（内マウント **`1.477 ms`**） | 2 ファイル・32 チャンク・190 アンカーを `.egm` (`1.03 MiB`) ＋ `.db` (`308 KiB`) へ即時生成（自己検査: 陽性再現 `100%`・誤発火 `0.0%`）し即装着 — **PASS** |
| **4. NPU への SDK 仕様質疑** | `ek_ask`（`EngramKernelClient` の主要 5 非同期メソッド＆例外クラス名） | `5,738.65 ms`<br>（TTFT `1,339.4 ms`, **`22.96 tok/s`**） | **`5/5` メソッド全一致**（`GetStatusAsync`, `ChatAsync`, `SwitchProfileAsync`, `MountModAsync`, `UnmountModAsync`）＋ **`EngramKernelApiException`** を **`1 step` (`L1=2`, `L2=6`)** で完全正答 — **PASS** |
| **5. `.dll` 混入 Mod の安全遮断** | `ek_mount_mod` (`exploit.dll` 混入) | **`4.25 ms`** | MCP 標準 **`isError: true`** (`error: "mod_security_violation"`, HTTP `403`) 返却、サブプロセス無停止維持 — **PASS** |
| **6. ホットアンマウント＆正常終了** | `ek_switch_profile` (`load_order=[]`) → `ek_status` | RTT `4.83 ms`（内部 **`0.795 ms`**） | `mods == []`, `profile == "dev_lan"`, `persona == "concise_tech_ja"`, `mcp_exit_code == 0` — **PASS** |

> **Track 7-B における NPU 実出力全文（`ek_ask` セルフホスティング検証）**:
> ```text
> EngramKernelClient が提供する5つの主要な非同期メソッド名は以下の通りです：
> 1. GetStatusAsync
> 2. ChatAsync
> 3. SwitchProfileAsync
> 4. MountModAsync
> 5. UnmountModAsync
>
> APIエラー時に送出される例外クラス名は以下です：
> 1. EngramKernelApiException
> ```

---

## 4. Track 7-C: 10 個 `.aimod` 同時装着時の Null-Safe 耐性・`replace` パッチ優先度・NPU レイテンシ実証

### 4.1 10-Mod 実証中に発見・解決した 2 つのスケール不変改善（ABI v0.1 完全互換）

10 個の `.aimod`（`01`〜`09` 互いに素なドメイン／ゲーム設定／SDK `blend` パック ＋ `10_hotfix_override.aimod` `replace` パッチ）を同時装着した検証過程で、単一〜数個 Mod 段階では表面化していなかった 2 つの実スケール課題を発見し、ハードコードゼロの汎用改善をコアへ反映した。

1. **10-Mod Turn-Active L2 選別 ＆ `replace` マスキング連動**（[host_fsm.py](../../poc/poc_a_router/host_fsm.py), [aimod_loader.py](../../poc/ek_core/aimod_loader.py), [slim_db.py](../../poc/ek_core/slim_db.py)）:
   - 従来の `_query_all_l2_dbs` は装着 DB リスト先頭 4 件（`all_dbs[:4]`）を無条件スライスしていたため、10 個同時装着時にロード順 5〜10 番目および最上位オーバーレイ DB が検索対象から脱落していた。
   - 仕様 `03_mod_loader §4.2` に則り、L1 Engram ヒット Mod（`EgmMultiModBlender` で `replace` 解決済み）およびロードオーダー上位 DB を優先して **Turn-Active 最大 4 DB** を動的選別し、`override_mode="replace"` の上位パッチ DB が特定シンボルに一致した際は下位ベース DB の旧仕様チャンクを遮断するよう改修した。
2. **最長適合スパン配置による 10-Mod クロス衝突＆一般文誤発火の根絶**（[span_hasher.py](../../poc/ek_core/span_hasher.py), [egm_mmap.py](../../poc/ek_core/egm_mmap.py)）:
   - 従来の `probes_for_anchor()` は長識別子に対しても 3 文字末尾スパンを `.egm` へ同時登録していたため、10 個同時装着時に **`VoyageToken` の 3 文字末尾 `ken` が一般英文 `"spoken"` に誤発火**し、さらに **`ERR_HFX_9901` の 3 文字末尾 `901` が別 Mod の `PulseTrace_CommitQ0901` に衝突**する現象を実測発見した。
   - `.egm` Binary ABI v0.1（64B ヘッダ・264B スロット・クエリ時 `(3, 6, 12)` ウィンドウ走査）を 1 ビットも変えず、コンパイル時配置を各アンカーの**最長適合ウィンドウ 1 本**（12 文字以上→`Span-12`、6〜11 文字→`Span-6`、3〜5 文字→`Span-3`）へ純化するとともに、`EgmMultiModBlender` で長スパン（6/12 文字）一致時の 3 文字短スパン汚染をスキップした結果、10-Mod 同時装着下での誤発火率が **`0/50 (0.00%)`** へ完全収束した。

### 4.2 10-Mod 同時装着 NPU 定量実測表

生 JSON: `poc/.cache/stage7_results/track7c_10mod_nullsafe_npu.json`（Champion `qwen3-1.7b-int4-awq-ov`, 2K NPU）

| 計測指標（10 個 `.aimod` 同時装着状態） | 合格基準 | 実機 NPU 実測値 | 判定 |
| :--- | :---: | :--- | :---: |
| **10-Mod 一括プロファイル有効化レイテンシ** (`[] → 10 mods`, 5 回) | `< 15 ms` | 平均 **`4.422 ms`**（最小 `3.196 ms` / 最大 **`6.277 ms`**） | **PASS（`3.4×` 余裕）** |
| **10 カートリッジ横断 L1 `.egm` 照合時間** | `< 0.5 ms` | 平均 **`0.3879 ms`**（P99 `0.9169 ms`） | **PASS** |
| **10 個同時装着前後のデーモン RAM 増分** | 省メモリ `mmap` | Private: `986.0 → 992.8 MB` (**`+6.8 MB`**, `0.68 MB/Mod`)<br>WS: `2,297.8 → 2,304.8 MB` (**`+7.0 MB`**) | **PASS** |
| **非パッチ項目検索純度**（Mod `01 / 03 / 05 / 07 / 09` 横断 5 問） | `100%` | **`100.0%` (5/5)** 3 項目完全一致 / 全問 **`1 step`** (`L1=1`)<br>TTFT `473.7〜700.5 ms` / **`24.62〜36.77 tok/s`** | **PASS** |
| **`10_hotfix_override` (`replace`) パッチ追従純度**（2 問） | 新 `100%` / 旧 `0.0%` | 新仕様 **`100.0%` (2/2)** / **旧仕様リーク `0.0%` (0/2)**<br>全問 **`1 step`** (`L1=1`, `25.12〜25.27 tok/s`) | **PASS** |
| **無関係一般文 50 文（日 25＋英 25）Null-Safe 監査** | L1 誤発火 `< 0.5%`<br>架空エラー混入 `0%` | L1 Verify-Tag 誤ヒット **`0/50 (0.00%)`**<br>NPU 応答への架空エラーコード混入 **`0/50 (0.00%)`**<br>平均 TTFT `703.34 ms` / 平均 **`24.09 tok/s`** | **PASS（完全 0.00%）** |
| **10-Mod 一括アンマウント (`load_order=[]`) ＆ ゼロリーク** | 記憶リーク `0.0%` | 切替 **`4.387 ms`** (RTT `8.89 ms`) / リーク **`0.0%` (0/4)** | **PASS** |

---

## 5. 最終リグレッション検証（全 13 スイート）＆ Git クリーンネス監査

`GEMINI.md` 記載の既存 12 スイート（計 51 検証項目）に加え、新規作成した [run_stage7_sdk_mcp_and_10mod.py](../../poc/poc_b_socket/run_stage7_sdk_mcp_and_10mod.py) の `--self-check`（5 検証項目・約 `5.6 s`、実 `.NET 8` ビルド＆モックデーモン通信・実サブプロセス MCP `stdio`・10-Mod `replace`＆50 文 Null-Safe を網羅）を含む **全 13 スイート（計 56 検証項目）** すべてが終了コード `0` で PASS することを確認した。また、`git status -s` に `.dll`, `.exe`, `.pdb`, `bin/`, `obj/`, `.xml`, `.bin`, `.blob`, `.egm`, `.db`, `.aimod` 等のバイナリ・ビルド成果物が 0 件であることを確認済み。
