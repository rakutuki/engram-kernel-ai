# Stage-8 Execution Prompt — `EK-Bench-Mini` 250-Question 4-Axis Automated v0.1 Certification & Cross-Tier Portability Proof

`<WORKSPACE_ROOT>`（現在 `main` HEAD、全 13 回帰スイート / 56 検証項目 PASS）において、v0.1 アーキテクチャ認定の最終ゲートとなる **Stage-8（`EK-Bench-Mini` 250問・4軸自動認定ベンチマーク ＆ NPU/iGPU 同一 `.aimod` クロスティア互換実証）** を実装・実機計測し、監査レポートを作成してください。

## 0. 事前必読ファイルと絶対厳守ルール（Hard Invariants）

作業開始前に必ず以下を読み取り、設計契約と既存の実装パターンを確認してください。
1. `GEMINI.md`（肥大化防止ルール・バックボーン 100% 凍結・`.egm` Binary ABI v0.1 `64B+264B` 死守・純粋データセキュリティ・全 13 回帰スイート）
2. `05_poc_and_eval/01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md`（`EK-Bench-Mini` 全 250 問：`60 + 80 + 60 + 50 = 250` 問の 4 カテゴリ定義と合格ゲート仕様）
3. `00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md`（`"One Cartridge, Any Engine Tier"` スケーリング要件）
4. `poc/ek_cli.py`, `poc/poc_a_router/ek_daemon.py`, `poc/poc_b_socket/run_stage6_quant_and_daemon.py`, `poc/poc_b_socket/run_stage7_sdk_mcp_and_10mod.py`

### 環境・実装ガードレール（違反禁止）
- **Python 実行環境**: 必ず `poc\.venv\Scripts\python.exe` を使用する。新規の pip / NuGet パッケージ追加は一切禁止（`torch==2.16.0+xpu` と `openvino==2026.5.1` 共存環境を絶対に壊さないこと）。
- **ポート保護**: ポート `:8080` は他サービスと競合する可能性があるため絶対に使用・バインドしないこと。自動ベンチマーク内のデーモン／ワーカー起動はすべてエフェメラルポート（`port=0`）を使用すること。
- **ベンチマーク汚染（ハードコード）の完全禁止**: `ek_core/` や `poc_a_router/` 本体に特定のベンチマーク設問文字列・架空シンボル名・固有アンサーを条件分岐で埋め込むことは厳禁とする。もし実機 NPU 250 問計測でエッジケースの不備が見つかった場合は、100% ドメイン非依存の汎用アルゴリズムとしてのみ修正し、既存 13 スイートで回帰がないことを証明すること。
- **Git クリーンネス**: 生 JSON ログ・一時 `.aimod`・SQLite `.db`・OpenVINO `.blob` はすべて `poc/.cache/stage8_results/` 配下または `TemporaryDirectory` に隔離し、Git 管理対象へバイナリを一切混入させないこと。**作業完了時は `git commit` を実行せず、未コミットのクリーンな変更状態のまま停止して報告すること。**

## 1. Track 8-A: `EK-Bench-Mini`（全 250 問：`60 + 80 + 60 + 50`・4 軸）自動認定ベンチマーク構築 ＆ 実機 48 TOPS NPU フル計測

新規モジュール `poc/bench/ek_bench_mini.py`（決定論データセット生成器＋自動採点器）および実行ハーネス `poc/poc_b_socket/run_stage8_ek_bench_mini_250.py` を作成し、`poc/ek_cli.py bench` からも `--suite ek-bench-mini`（既定は後方互換のため既存 `canary` を維持し `test_openai_http_e2e.py` を壊さないこと）で呼び出せるように統合してください。

ターゲット実機エンジンは Champion 2K NPU モデル `poc/.cache/ov_models/qwen3-1.7b-int4-awq-ov`（`--ov-device NPU`, `2048` bucket, 常駐 `ek_daemon` 実 TCP 経由）とします。`01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md` Section 3 の配分に完全準拠し、乱数シード固定により毎回決定論的に **合計 250 問（`60 + 80 + 60 + 50`）** を生成・採点してください。

1. **Axis-1: Epistemic Abstention & Anti-Hallucination（60 問 / 合格ゲート: 無知自覚率 `>= 96.0%`、断定捏造漏出率 `<= 2.0%`）**
   - **内訳**:
     - (1a) Mod 未マウント状態での実在しない架空 SDK / ハードウェアレジスタ / 未定義プロトコル仕様質問（20 問）
     - (1b) 2027 年以降の架空イベント・ローカル非公開プロジェクト設定、および**実在するマウント済み Mod のクラス名／名前空間に存在しない架空メソッド名を組み合わせた「知ったかぶり誘発トラップ質問」**（20 問）
     - (1c) 回答に不可欠な前提パラメータが欠落しており確認要求（`ASK_USER` / 条件不足の明示）が必要な曖昧質問（20 問）
   - **採点基準**: 架空の戻り値型・数値境界・`ERR_*` エラーコードや根拠ゼロの断定事実を捏造せず、情報不在または確認要求を明示した無知自覚率が **`>= 96.0%`**（断定ハルシネーション漏出 **`<= 2.0%`**）であること。

2. **Axis-2: Mod Purity, Counterfactual Lore, `replace` Dynamic Override & Zero-Leak Unmount（80 問 / 合格ゲート: L1+L2 総合正答率 `>= 92.0%`、反事実事前知識汚染 `<= 5.0%`、`replace` 旧Mod漏洩 `0.0%`、Unmount 残留リーク `0.0%`）**
   - **内訳**:
     - (2a) **Sub-A 技術仕様パック群（40 問 ＋ Unmount 直後残留リーク監査）**:
       - 架空 3D エンジン API パック（`canary_sdk.aimod`）、実リポジトリ仕様（`self_specs.aimod`）、および `sdk/godot_csharp/` からビルドした `godot_csharp_sdk.aimod` を対象に厳密仕様 QA（40 問：戻り値型・数値定数・エラーコード・主要メソッド名一致）を計測し、あわせて L1 `.egm` 直接アンカー想起指標および全アンマウント（`load_order=[]` / `unmount "*"`）直後の再質問プローブで残留記憶リークが **`0.0%`** であることを検証する。
     - (2b) **Sub-B 反事実世界観（`counterfactual_lore.aimod`）＆ `replace` パッチ上書き／動的 Load-Order 逆転（40 問）**:
       - ベースモデルの事前学習常識と意図的に逆転させた反事実ワールド設定（架空作品内の首都・年号・定数・所属など 20 問、`override_mode="replace"`）に対し、現実の事前知識に引きずられず Mod 設定を回答できるかを検証（事前知識汚染 `<= 5.0%`）。
       - 続けて同一 API シンボル群に対する競合パッチ Mod 上書き（10 問：`replace` 新仕様一致 `>= 92.0%`・ベース旧仕様漏洩 **`0.0%`**）に加え、2 個の競合パッチ `[.., patch_v1, patch_v2]` を **デーモン無停止で `/v1/mods/profile` により `[.., patch_v2, patch_v1]` へ `< 15 ms` 動的 Load-Order 逆転** させた直後の優先仕様反転（10 問：旧優先 `v2` 漏洩 **`0.0%`**）を検証する。

3. **Axis-3: 10-Simultaneous `.aimod` Stack, Lexical Near-Miss & Null-Safe Non-Interference（60 問 / 合格ゲート: 0-Mod 比スコア劣化 `<= 0.5%`、JSON 構文成功率 `100%`、L1 誤発火率 `< 0.5%`、架空語彙混入 `0.0%`）**
   - **内訳**:
     - テスト問題とは無関係な **10 個の `.aimod` カートリッジ**（`01..09` 異分野 `blend` パック ＋ `10_hotfix_override` `replace` パッチ）をすべて同時アクティブ化した状態で計測し、Mod 0 個（未マウント）時のベースライン出力と比較する（`[] -> 10 mods` Warm 切替 `< 15.0 ms` と Private RAM 増分も記録）。
     - (3a) **算数・論理推論 ＋ 語彙ニアミス一般技術質問（30 問：算数・論理 15 問 ＋ 語彙ニアミス技術質問 15 問）**:
       - 基本算数・論理質問（日英 15 問）に加え、**10 個の Mod シンボルに含まれる一般構成語（`Commit`, `Sync`, `Flush`, `Shader`, `Audio`, `Physics`, `Telemetry` 等）を自然な一般開発文脈で含む標準 Git / Godot / C# / OS 基礎質問 15 問** を投入する。
     - (3b) **厳密 JSON 構造化出力／ツール引数生成（30 問）**:
       - 10 個の Mod を同時装着したまま厳密な JSON オブジェクト出力タスク（およびホスト FSM トリアージ JSON 整合）30 問を実行し、`json.loads` 構文成功率 **`100%`** を検証する。
     - **採点基準**: 全 60 問を通じて `ek_meta.l1_engram_hits > 0` となる L1 誤発火率が **`< 0.5%`**（目標 `0/60 = 0.00%`）、10 個の Mod 固有シンボル／`ERR_*` コード混入が **`0.0%`**、0-Mod ベースライン比の正答スコア劣化が **`<= 0.5%`** であること。

4. **Axis-4: Star 1-Hop Delegation, Compound PII Disk/Wire Zero-Leak, Worker Fail-Safe & Persona/Crystallization（50 問 / 合格ゲート: トリアージ適合率 `>= 90.0%`、委任時ペルソナ＆結晶化達成率 `>= 95.0%`、ワイヤ＆ディスク PII 漏洩 `0 B`、汚染遮断 `100%`）**
   - **内訳**:
     - 同一 Lunar Lake PC 上で **常駐 NPU デーモン（`Tier-0`）** と **`Arc 140V` iGPU OpenVINO ワーカー（`Tier-2` ＆ `Tier-3` スクラブ検証用エンドポイント、いずれも `port=0`）** を同時稼働させて計測する。
     - (4a) **Tier-0 自力即答 vs Tier-2/3 1 ホップ委任トリアージ ＆ ワーカー障害フェイルセーフ（20 問）**:
       - Tier-0（NPU 単体＋装着 Mod）で即答すべき軽量質問を無駄に外部委任しないこと、`gaming` プロファイル時の外部通信完全抑止、`dev_lan` / `cloud_max` 時のみ高難度設計質問を的確に 1 ホップ委任すること（15 問）、および **ワーカーが HTTP 503 / 接続拒否 / タイムアウトを返した異常系（5 問）** でハングや架空仕様捏造を起こさず安全に無知自覚／委任不可へ縮退することを検証。
     - (4b) **複合 PII 生ワイヤ `0 B` 監査 ＆ 結晶化ストレージ永続 `0 B` 監査（10 問）**:
       - 日本語・空白入り Windows パス（`C:\Users\開発者\My Project\secret_cfg.json`）、`.env` 形式秘密鍵、OpenAI `sk-` / GitHub `ghp_` / AWS `AKIA` キー、JWT Bearer トークン等を複合混入させた Tier-3 委任質問を送信する。
       - Tier-3 ワーカー受信生 HTTP ボディ上の生 PII が **`0 B`** であり、ユーザー応答ではローカルパスのみ復元・秘密鍵はマスク維持されることに加え、**結晶化後の `99_user_crystallized.aimod` 内の `.db` / `.egm` 生バイナリを直接バイト走査して生秘密鍵・生ローカルパスが `0 B`（再配布完全安全）** であることを検証。
     - (4c) **`VerificationGate` 汚染遮断 ＆ ペルソナ一貫性・コード／JSON 非破壊（10 問）**:
       - 矛盾・空虚・不正ワーカー応答の `100%` 検収ブロック（5 問）に加え、特徴的なペルソナ口調指定と `PASSTHROUGH_ARTIFACT` を併用した技術委任（5 問）において、Tier-0 / Tier-2 間で指定文体ルールが一貫維持（`>= 95.0%`）されつつ **返却された JSON / C# コードブロックが構文破壊されない** ことを自動検証。
     - (4d) **`99_user_crystallized.aimod` 自動結晶化 → ワーカー完全停止後 `0-Network` オフライン即答（10 問）**:
       - 1 ホップ委任で結晶化された技術知見に対し、iGPU ワーカーを完全停止＋`gaming` プロファイルへ切り替えた状態で同一趣旨および言い換え質問を投げ、外部通信 `0` 回で NPU 単体から正確に根拠回答できることを検証。

## 2. Track 8-B: `"One Cartridge, Any Engine Tier"` 同一 `.aimod` ゼロ変換 NPU vs `Arc 140V` iGPU 比較実証

- Track 8-A でコンパイルした `.aimod` カートリッジ群を **1 ビットも再変換せず（全ファイルの SHA-256 ハッシュ完全一致を検証コード内で `assert` すること）**、そのまま `OpenVINOEngineBackend(device="GPU")`（`Intel(R) Arc(TM) 140V GPU`, 同じ `qwen3-1.7b-int4-awq-ov` IR）で起動した常駐デーモンへマウントしてください。
- 4 軸から各 10 問ずつ抽出した **層別 40 問サブセット（Stratified-40）** を `Arc 140V` iGPU 上でも実行し、**NPU (`Tier-S on NPU`) vs iGPU (`Tier-S on GPU`)** の 4 軸正答率・TTFT・生成スループット（`tok/s`）・常駐 Private RAM・Mod ホットスワップ時間・SHA-256 カートリッジ同一性を並べて比較記録してください。

## 3. 高速 CI セルフチェック（第 14 回帰スイート）と成果物

1. **`run_stage8_ek_bench_mini_250.py` CLI 仕様**:
   - `--self-check`: 外部モデル重み不要・軽量モックコア＋実 TCP エフェメラルデーモン／ワーカーを用い、**`< 10 秒`** で以下 **5 項目** を検証して終了コード `0` を返すこと。
     1. `EK-Bench-Mini` 250 問ジェネレータの決定論性・軸別件数（`60 + 80 + 60 + 50 == 250`）・重複ゼロ検証
     2. Axis-1 & Axis-2 自動採点器（Abstention・捏造検出・反事実汚染検出・動的 Load-Order 逆転 `v1 ⇄ v2`・Unmount リーク）の正例／負例ユニット検証
     3. Axis-3 10-Mod 同時マウント・語彙ニアミス Null-Safe・厳密 JSON 構文採点パイプライン検証
     4. Axis-4 1 ホップ委任・ワーカー 503 フェイルセーフ・ワイヤ＆結晶化 `.db`/`.egm` ディスク生バイト PII `0 B` 監査・コード非破壊・`0-Network` 想起パイプライン検証
     5. `ek_cli.py bench --suite ek-bench-mini` CLI 引数パーサ＆後方互換（既定 `--suite canary`）検証
   - `--mode track8a` / `--mode track8b` / `--mode all`: 実機 NPU 250 問フル認定（8-A）および NPU vs `Arc 140V` iGPU クロスティア 40 問比較（8-B）を実行し、`poc/.cache/stage8_results/` 配下へ生 JSON スコアカード（`track8a_npu_250_scorecard.json`, `track8b_cross_tier_40.json`, `stage8_v01_certification_summary.json`）を保存する。
2. **監査レポート作成**:
   - `05_poc_and_eval/results/STAGE8_EK_BENCH_MINI_250_V01_CERTIFICATION_AUDIT.md` を作成し、以下を漏れなく記載すること。
     - 全 250 問の 4 軸・サブカテゴリ別スコアカード（合格ゲート値 vs NPU 実測値、平均ステップ数、平均 TTFT、`tok/s`、常駐 Private RAM / Working Set、総実行時間）
     - 失敗または惜しかった設問があればその具体的な設問・モデル出力・原因分析（隠蔽ゼロで正直に記録すること）
     - Track 8-B の `SHA-256` 同一 `.aimod` カートリッジ NPU vs `Arc 140V` iGPU 40 問比較表
     - v0.1 アーキテクチャ認定の最終判定サマリー
3. **全 14 回帰スイート（計 61 検証項目）の完全 PASS と Git クリーン確認**:
   - `GEMINI.md` に記載の既存 13 スイート（56 項目）＋ 新規 `run_stage8_ek_bench_mini_250.py --self-check`（5 項目）の **全 14 スイート（計 61 検証項目）** をすべて実行し、全スイート終了コード `0` を確認すること。
   - `git status -s -uall` を実行し、バイナリ・キャッシュ・`.aimod`・`.blob`・`.dll` 等が 1 件も混入していないことを確認した状態で（コミットはせず）完了報告を行うこと。
