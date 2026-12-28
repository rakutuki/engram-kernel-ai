# Stage-11 Execution Prompt (Plan A) — Hermes Agent Daily First-Line Dogfooding Setup, Headless `Direct-Delegate` Fast Mode, `qa_intercept` Tool-Aware Triage & One-Click Launcher

`<WORKSPACE_ROOT>`（現在 `main` HEAD `31b9f2e`、全 16 回帰スイート / 71 検証項目 PASS）において、Layer-0 `poc/ek_core/` の組み込み純粋性（変更 `0 B`）を完全に維持したまま、PC にインストール済みの **Hermes Agent**（`%LOCALAPPDATA%\hermes`）から日常開発の一次受けゲートウェイとして即座に実戦運用できるよう、**Track 11-A（口調再合成を省く高速委任 `Direct-Delegate` モード ＆ 常時 `tools` 付与エージェント向け `qa_intercept` モード）**、**Track 11-B（Hermes 既存ローカル上位プロバイダ自動引き継ぎ・隔離プロファイル `engram-local` 生成・本番 `runtime/` 実用 Mod 本棚・ワンクリック起動 `START-ENGRAM-GATEWAY.bat`）**、および **Track 11-C（48 TOPS NPU 実機検証 ＆ 第 17 回帰スイート）** を実装・検証してください。

## 0. 事前必読ファイルと絶対厳守ルール（Hard Invariants & Privacy Hygiene）

作業開始前に必ず以下を確認してください。
1. `GEMINI.md`（肥大化防止・バックボーン 100% 凍結・`.egm` ABI v0.1・純粋データセキュリティ・**Hard Invariant #5 `poc/ek_core/` 変更 `0 B`**・全 16 回帰スイート）
2. `poc/poc_a_router/harness_gateway.py`, `poc/poc_a_router/host_fsm.py`, `poc/poc_a_router/ek_daemon.py`, `poc/poc_a_router/ui_cockpit.html`, `poc/ek_cli.py`, `.gitignore`

### アーキテクチャ層分離・Hermes 保護・プライバシーガードレール（違反禁止）
- **Layer-0（`poc/ek_core/`）変更 `0 B` 死守**: `git diff poc/ek_core/` が完全に空であること。
- **Hermes 既存プロファイルの非破壊保護（SHA-256 不変保証）**:
  - Windows 上の Hermes 設定ルートは `%LOCALAPPDATA%\hermes`（`<USER_HOME>\AppData\Local\hermes`）にある。
  - **既存の `%LOCALAPPDATA%\hermes\config.yaml`（`default`）および `%LOCALAPPDATA%\hermes\profiles\cloud-dev\config.yaml` は 1 バイトも書き換えてはならない**（読み取り専用で `delegation` / `providers` のローカル LLM 接続先 URL・モデル名・`context_length` のみを抽出すること。`.env` や `auth.json` や API キー行は一切読み取らない・コピーしないこと）。
  - Hermes 側への設定追加は、完全に独立した新規プロファイル **`%LOCALAPPDATA%\hermes\profiles\engram-local\config.yaml`** の作成のみで行うこと（`hermes -p engram-local` で起動でき、既存の `default` / `cloud-dev` に一切影響しない構造）。
- **Git 追跡ファイルへの LAN IP・個人環境情報のハードコード禁止**:
  - `.gitignore` に `runtime/` を追加し、抽出した別 PC のローカル IP を含む設定（`runtime/gateway_config.json`）、本番用 Mod 本棚（`runtime/mods_shelf/`）、永続結晶化 Vault（`runtime/99_user_crystallized.aimod/`）、生成 YAML プレビューはすべて `runtime/` 配下に隔離すること。
  - Git に残るコード・テスト・監査レポート（`STAGE11_HERMES_DOGFOOD_SETUP_AUDIT.md`）内では、実 LAN IP を `<LAN_UPSTREAM_HOST>:8080` のようにマスクして記載すること。
- **外部依存追加禁止・ポート `:8080` 不使用・未コミット報告**:
  - 新規 pip / npm / 外部 CDN 追加禁止（YAML 読み書きも `poc\.venv` 既存標準または軽量インデントパーサで完結させること）。ローカルポート `:8080` は不使用（ゲートウェイ既定は `127.0.0.1:18080`、自動テストはすべて `port=0`）。完了時は `git commit` を行わず報告すること。

## 1. Track 11-A: 高速委任 `Direct-Delegate` ＆ 常時 `tools` 対応 `qa_intercept`（`poc/poc_a_router/`）

1. **ヘッドレス高速委任モード（`direct_delegate: bool`、CLI `--direct-delegate` / Cockpit トグル）**:
   - 既定値 `False`（従来の `persona_revoice`：ゲーム NPC や相棒 AI 向けに NPU で口調再合成を行う後方互換モード）。開発ハーネス運用時（`START-ENGRAM-GATEWAY.bat`）は `True` を有効化する。
   - `direct_delegate=True` の状態で `DELEGATED_UPSTREAM`（`HostRouterFSM` 委任またはゲートウェイ上位エスカレーション）が発生した際：
     1. 外向き送信時の `Tier3PIIScrubber`、受信時の `VerificationGate` 毒応答遮断、`<LOCAL_PATH_N>` / `<USER_PATH_N>` 双方向パス復元、および **`99_user_crystallized.aimod` への自動結晶化保存** は従来通り 100% 実行する。
     2. **第 3 パスの NPU 口調再発話（`core.synthesize_response`）をスキップ** し、パス復元済みの上位モデルの生回答（コードブロック・表・精密な技術説明）を要約劣化ゼロ・追加 NPU 待ち時間ゼロ（約 3〜4 秒短縮）でそのまま返却する（`ek_meta["direct_delegate_used"] = True` を記録）。
2. **常時 `tools` 付与エージェント向け `tools_triage_mode`（`"strict_passthrough" | "qa_intercept"`、CLI `--tools-triage-mode`）**:
   - 既定値 `"strict_passthrough"`（Stage-10 後方互換：`tools` 付きは全件 `PASSTHROUGH_TOOL`）。
   - Hermes Agent のように通常の質問ターンでも毎回ビルトイン `tools` スキーマ配列（`terminal`, `file`, `web` 等）を付与して送信するハーネス向けに `"qa_intercept"` モードを追加する：
     - **絶対保護条件（即 `PASSTHROUGH_TOOL`）**: ① `messages` 末尾付近がツール実行継続中（`role in ("tool", "function")` または直前 assistant に `tool_calls` あり）、② `tool_choice` がツール強制（`"required"` または関数指定 dict）、③ 文字数が `passthrough_char_threshold` 超過、④ 最新ユーザークエリがファイル編集・作成・削除・コマンド実行・テスト実行・Web 検索・Git 操作などの**実行／変更アクション要求**を含む場合 —— これらは 0 トークンで即座に `PASSTHROUGH_TOOL` へ送り、エージェントのツールループを一切阻害しない。
     - **高確信ローカル QA 吸収**: 上記いずれにも該当しない純粋な仕様・知識質問ターン（`tool_choice` 未指定または `"auto"`）であり、かつ `99_user_crystallized.aimod`・装着中 Mod・または `ModShelf` 自動想起で明確な根拠ヒットが得られ無知自覚（Abstention）にならなかった場合のみ、NPU がローカル即答（`SHELF_RECALLED` / `CRYSTALLIZED_HIT` / `LOCAL_DIRECT`, `finish_reason: "stop"`, 上位コール `0`）を返す。もし根拠不十分または NPU が無知自覚した場合は、平文の「分かりません」で止めずシームレスに `PASSTHROUGH_TOOL` で上位 LLM（`tools` 付き）へフォールバックさせること。
3. **`--config-file <json_path>` 対応 ＆ `Engram Kernel Cockpit` UI トグル追加**:
   - `ek_cli.py serve --config-file runtime\gateway_config.json` で JSON 設定ファイルから起動パラメータ（`ov_model`, `ov_device`, `host`, `port`, `mod_shelf_dirs`, `overlay_dir`, `upstream_url`, `upstream_model`, `upstream_tier`, `force_pii_scrub`, `direct_delegate`, `tools_triage_mode`, `max_auto_mods`, `auto_mod_ttl_sec`）を一括読み込みできるようにする（明示 CLI 引数が指定された場合は CLI 引数が優先）。
   - `/v1/gateway/config` ＆ `/v1/gateway/stats` および `ui_cockpit.html`（外部 CDN `0`）に **`Direct-Delegate`** と **`Tools: Strict ⇄ QA-Intercept`** のライブ切替コントロールを追加する。

## 2. Track 11-B: Hermes 設定自動引き継ぎ・実用 Mod 本棚・ワンクリック起動ランチャー

1. **セットアップスクリプト `poc/scripts/setup_hermes_dogfood.py` の作成**:
   - `--hermes-dir`（既定 `%LOCALAPPDATA%\hermes`）の `config.yaml` を読み取り専用で解析し、`delegation.provider`（例：`architecture-8080`）および `providers:` セクションから現在設定されている別 PC のローカル OpenAI 互換エンドポイント（`api` → `.../v1/chat/completions` に正規化）、`default_model`（例：`architec-ud-iq4-xs`）、および `context_length`（例：`262144`）を自動検出する（フォールバック用に `--upstream-url` / `--upstream-model` 手動上書き引数も用意）。
   - **本番 `runtime/` 環境の構築**:
     - `runtime/gateway_config.json` を出力（`direct_delegate: true`, `tools_triage_mode: "qa_intercept"`, `upstream_tier: 2`, `max_auto_mods: 4`, `auto_mod_ttl_sec: 900`）。
     - `runtime/99_user_crystallized.aimod` を書き込み可能な永続結晶化オーバーレイとして初期化（既存データがある場合は保持）。
     - `runtime/mods_shelf/` に実用 `.aimod` カートリッジを高速コンパイルして配置する：
       1. `engram_kernel_specs.aimod`（本リポジトリの `GEMINI.md`, `README.md`, `00_vision`〜`06_reports` の仕様群）
       2. `godot_csharp_sdk.aimod`（`sdk/godot_csharp/`）
       3. `--add-mod <mod_id>=<path>` で任意の追加プロジェクト仕様フォルダも本棚へ追加コンパイル可能にし、さらに同ワークスペース内に `ArcHitecture-core\README.md` や `Muvluv-Beyond_the_Dust\README.md` 等の軽量設計ドキュメントが存在すればオプション（既定 ON、`--minimal-shelf` で最小 2 個のみ）として純粋データ検証付きで本棚カートリッジ化する（重いバイナリや巨大ログは除外し各数秒以内で完了させること）。
   - **隔離 Hermes プロファイル `engram-local` の生成（`--install-hermes-profile`）**:
     - `runtime/hermes_profile_engram_local.yaml` に設定内容を出力し、`--install-hermes-profile` 指定時は `%LOCALAPPDATA%\hermes\profiles\engram-local\config.yaml` へ書き出す（実行前後で `%LOCALAPPDATA%\hermes\config.yaml` と `profiles\cloud-dev\config.yaml` の SHA-256 ハッシュが 1 ビットも変化していないことを `assert` すること）。
     - `engram-local` プロファイル仕様：
       - `providers.engram-npu-18080`: `api: http://127.0.0.1:18080/v1`, `name: Engram-NPU-Gateway`, `default_model: qwen3-1.7b-int4-awq-ov`, `transport: chat_completions`、および **`context_length` に上位ローカル LLM から引き継いだ値（例：`262144`）を設定**（Hermes の `compression.threshold: 0.5` が 2K 基準で早期誤圧縮を起こすのを防ぐため）。
       - `model`: `default: qwen3-1.7b-int4-awq-ov`, `provider: engram-npu-18080`, `base_url: http://127.0.0.1:18080/v1`, `api_mode: chat_completions`。
       - `mcp_servers.engram_kernel`: `command` に `poc\.venv\Scripts\python.exe` の絶対パス、`args` に `[poc\ek_cli.py の絶対パス, "mcp", "--daemon-url", "http://127.0.0.1:18080"]`, `enabled: true` を登録（他のプロファイルからもコピペ 1 つで MCP 一次相談が使えるスニペット `runtime/hermes_mcp_snippet.yaml` も併せて出力）。
2. **ワンクリック起動バッチ `START-ENGRAM-GATEWAY.bat`（リポジトリルート）**:
   - `runtime\gateway_config.json` が未生成なら自動で `setup_hermes_dogfood.py --install-hermes-profile` を実行して初期構築し、続けて `poc\.venv\Scripts\python.exe poc\ek_cli.py serve --config-file runtime\gateway_config.json --open-ui` を起動する実用ランチャーを作成する（`--no-ui` 引数渡しにも対応）。

## 3. Track 11-C: 48 TOPS NPU 実機ドッグフーディング検証 ＆ 第 17 回帰スイート（計 76 検証項目）

新規ハーネス `poc/poc_b_socket/run_stage11_hermes_dogfood_setup.py` を作成してください。

1. **`--self-check`（`< 10 秒`、外部重み・実ネットワーク不要、第 17 回帰スイート・5 項目）**:
   - `(1/5)` `poc/ek_core/` 変更 `0 B` ＆ 逆インポート `0` 件、`.gitignore` の `runtime/` 保護、および Git 追跡対象ファイル内のプライベート LAN IP（`192.168.`）ハードコード `0` 件アサート
   - `(2/5)` `direct_delegate=True` 動作検証：NPU 第 3 パス（`synthesize_response`）呼び出しが `0` 回になり、上位コードブロック無劣化返却・`<LOCAL_PATH_N>` 復元・毒応答遮断・`99_user_crystallized` 自動結晶化がすべて成立すること
   - `(3/5)` `tools_triage_mode="qa_intercept"` 動作検証：常時 `tools` 配列付きリクエストにおいて、① 純粋な既知仕様質問は NPU ローカル即答（上位コール `0`）、② アクション要求（ファイル編集／コマンド実行）・`role="tool"` 継続・`tool_choice="required"`・未知質問は 100% `PASSTHROUGH_TOOL` で上位 `tool_calls` を無破壊返却すること
   - `(4/5)` 一時モック `%LOCALAPPDATA%\hermes` ツリーに対する `setup_hermes_dogfood.py --install-hermes-profile` 検証：`providers` 自動抽出（`context_length: 262144` 継承）、`profiles/engram-local/config.yaml` 生成、既存 `config.yaml` ＆ `cloud-dev/config.yaml` の SHA-256 完全不変証明
   - `(5/5)` `ek_cli.py serve --config-file` 読み込み、`START-ENGRAM-GATEWAY.bat` 構文・パス検証、`ui_cockpit.html` 新規トグル（外部 CDN `0`）検証

2. **`--mode all`（実機 Windows 11 PC セットアップ適用 ＋ `Intel(R) AI Boost` 48 TOPS NPU E2E 実測）**:
   - ① 実機の `%LOCALAPPDATA%\hermes` に対して `setup_hermes_dogfood.py --install-hermes-profile` を実行し、既存 `default` / `cloud-dev` の SHA-256 不変を確認した上で、`runtime/gateway_config.json`・本番 `runtime/mods_shelf/`・`runtime/99_user_crystallized.aimod`・`profiles\engram-local\config.yaml` を実体化する（あわせて引き継いだ別 PC 上位エンドポイントへの非ブロッキング疎通プローブ結果を記録し、別 PC が起動中／スリープ中のどちらでもベンチ自体はエフェメラルローカル上位サーバーで完走させること）。
   - ② **実機 48 TOPS NPU 上での `persona_revoice` vs `direct_delegate=True` 比較計測**：同一委任質問に対するレイテンシ短縮幅（`ms` / `%`）と上位コードブロック完全一致率、および結晶化後の 2 周目 `0-Network` 即答を実測する。
   - ③ **Hermes 常時 `tools` シミュレーション（12 ターン実機 NPU 検証）**：全ターンに Hermes 相当の `tools=[terminal, file, web]` を付与した状態で、本番 `runtime/mods_shelf/` に対する仕様質問 4 問（ローカル即答・上位コール `0`）、ファイル操作／コマンド実行／`role="tool"` 継続 4 問（`100%` `PASSTHROUGH_TOOL`）、未知質問の Pass-1 委任結晶化 → Pass-2 ローカル吸収（2 問×2）、曖昧／一般質問 2 問（誤横取り `0`）を実測し、結果を `poc/.cache/stage11_results/stage11_hermes_dogfood_npu.json` に保存する。

3. **監査レポート ＆ 全 17 回帰スイート完走確認**:
   - `05_poc_and_eval/results/STAGE11_HERMES_DOGFOOD_SETUP_AUDIT.md`（LAN IP は `<LAN_UPSTREAM_HOST>:8080` にマスク）に全実測結果と Hermes からの起動手順（`START-ENGRAM-GATEWAY.bat` ＋ `hermes -p engram-local`）をまとめる。
   - 既存 16 スイート＋新規 `run_stage11_hermes_dogfood_setup.py --self-check` の **全 17 スイート（計 76 検証項目）すべて終了コード `0` PASS**、`git diff poc/ek_core/` が空（`0 B`）、`git status -s -uall` に `runtime/` やバイナリ・キャッシュ混入が `0` 件であることを確認して報告すること（コミットは未実施のまま待機）。
