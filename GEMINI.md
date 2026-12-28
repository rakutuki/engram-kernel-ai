# engram-kernel-ai — Project Charter & Anti-Bloat Engineering Rules

日本語で簡潔・技術的に正確な応答とドキュメント作成を行ってください（コード識別子・ログ・コミットメッセージは英語／日本語どちらでも明快さを優先）。

## 1. コア思想（Microkernel "Modding AI"）
- **第一目標**: Copilot+ PC 基準（40〜50+ TOPS NPU / 16〜32 GB RAM）で重い3Dゲームや作業の裏に約 1.0 GB 枠で常駐する極小推論コア（`Tier-S: EK-1.5B`）。
- **スケーリング原則 ("One Cartridge, Any Engine Tier")**: まったく同一の `.aimod` パッケージ（知識 `.egm`・検索 `.db`・MCPスキル・委任カード）が、NPU 軽量コアでもデスクトップ GPU（`Tier-S on GPU` / `Tier-M: EK-8B` / `Tier-L`）でも変換ゼロでそのまま動作すること。

## 2. 厳守すべき肥大化防止・アーキテクチャ不変条件（Hard Invariants）
1. **重い外部フレームワーク追加禁止**:
   - `langchain`, `llamaindex`, `chromadb`, `weaviate`, 常駐 Vector/Graph DB デーモン等は一切導入しない。`ek_core` は Python 標準ライブラリ（`sqlite3` FTS5, `mmap`, `struct`, `urllib.request`）＋ `numpy` ＋ `xxhash`（`XXH3_64`）のみで軽量に保つ。
2. **バックボーン重みの 100% 凍結原則**:
   - PoC-B（記憶ソケット接ぎ木）および Pro モード `.egm` 蒸留において、ベース LLM 本体の重みは **1ビットも更新してはならない（`requires_grad = False` 厳守）**。学習対象は外付け 256d ソケット（`Hook-1` / `Hook-2` の `W_proj` と双線形コサインゲート）、`TinyEncProjector`、終盤層 `Sidecar LoRA (r=16)`、または `.egm` スロットベクトルのみに限定する。
3. **`.egm` Binary ABI v0.1 の互換死守**:
   - 64B ヘッダ（`EGM1`）＋ 264B スロット（`uint32 verify_tag`, `fp16 scale`, `fp16 salience`, `int8[256] payload`：前半 128d 語彙定義・後半 128d 関係予測）、トークナイザ非依存 UTF-8 正規化スパン（3/6/12文字）、および 0-ULP 完全スルー保証の `d_gate=64` 双線形コサイン Null-Safe ReLU ゲートを維持する。
4. **純粋データ Mod セキュリティ ＆ 1ホップ委任・PII 保護**:
   - `.aimod` 内に実行可能バイナリやスクリプト（`.dll`, `.exe`, `.so`, `.pyd`, `.ps1`, `.bat`）を混入させることを禁じる（`AimodLoader.verify_pure_data_safety` を削らない）。
   - 外部委任は `HostRouterFSM` 中心のスター型 1ホップのみとし、エージェント間自由会話ループや再帰委任を作らない。Tier 3 送信時の `Tier3PIIScrubber`（秘密鍵の非可逆マスク＋ローカルパス復元）を絶対にバイパスしない。
5. **組み込み最小コア（Layer-0 `poc/ek_core/`）の純粋性死守**:
   - 限定・組み込み環境向けの固定 Mod ランタイム（`poc/ek_core/`）には、本棚ディレクトリスキャン（`ModShelf`）・自動想起ポリシー・エージェントハーネス一次受け透過ゲートウェイ（`harness_gateway.py`）・GUI 配信（`ui_cockpit.html`）等の外殻拡張コードを一切混入させないこと（`--mod-shelf`・`--upstream-url` 未指定の Fixed Mode では追加メモリ `0 B`・照合オーバーヘッド `0.00 ms` を維持する）。

## 3. ローカル開発・検証環境ルール
- **仮想環境**: パッケージ操作とテスト実行には必ず `poc\.venv\Scripts\python.exe`（`uv` 管理）を使用する。グローバル Python 環境を汚さない。
- **GPU / NPU パッケージ・環境保護注意**:
  - Intel Arc / Core Ultra 環境（`Arc 140V` XPU + `Intel(R) AI Boost` NPU）では、不要な数 GB の NVIDIA CUDA 版 PyTorch を入れないこと。
  - `poc\.venv` 内で共存確認済みの **`torch==2.16.0+xpu`** と **`openvino==2026.5.1` / `openvino-genai` / `nncf`** を破壊しないこと（`optimum-intel` を `poc\.venv` に直接インストールすると CPU 版 PyTorch で上書きされるため禁止。量子化・変換は `nncf.compress_weights` 直接呼び出しまたは隔離 `uvx` を使用し、成果物は `%TEMP%` からの `Move-Item` ではなくワークスペース内への直接保存／`shutil.copyfile` で標準 NTFS ACL を継承させること）。
  - Git にモデル重み・OpenVINO IR / NPU キャッシュ・.NET ビルド成果物・ローカル実行環境設定やプライベート LAN IP を含む `runtime/` 実稼働データ（`.xml`, `.bin`, `.blob`, `.safetensors`, `.egm`, `.db`, `.aimod`, `.dll`, `.exe`, `.pdb`, `bin/`, `obj/`, `runtime/gateway_config.json`, `runtime/mods_shelf/` 等；公開用ゼロ PII テンプレート `runtime/gateway_config.example.json` ＆ `runtime/models_manifest.json` を除く）をステージングしないこと。
- **リグレッション防止**: コード変更後は必ず以下の全 35 スイート（計 166 検証項目、Stage 1〜23）がすべて終了コード `0` で PASS することを確認してからレポート・コミットを行うこと。
  - `poc\.venv\Scripts\python.exe poc\tests\test_ek_core_e2e.py`
  - `poc\.venv\Scripts\python.exe poc\tests\test_poc_b_socket.py`
  - `poc\.venv\Scripts\python.exe poc\tests\test_poc_a_router_e2e.py`
  - `poc\.venv\Scripts\python.exe poc\tests\test_aimod_compiler_and_loader_e2e.py`
  - `poc\.venv\Scripts\python.exe poc\tests\test_openai_http_e2e.py`
  - `poc\.venv\Scripts\python.exe poc\tests\test_stage1_p0_fixes.py`
  - `poc\.venv\Scripts\python.exe poc\poc_b_socket\run_hf_grafting_mini.py --self-check`
  - `poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage2_zeroshot_egm.py --self-check`
  - `poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage3_sidecar_and_cvec.py --self-check`
  - `poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage4_npu_hal_verify.py --self-check`
  - `poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage5_awq_and_crystallize.py --self-check`
  - `poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage6_quant_and_daemon.py --self-check`
  - `poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage7_sdk_mcp_and_10mod.py --self-check`
  - `poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage8_ek_bench_mini_250.py --self-check`
  - `poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage9_mod_shelf_and_gui.py --self-check`
  - `poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage10_harness_triage_gateway.py --self-check`
  - `poc\.venv\Scripts\python.exe poc\poc_b_socket\run_stage11_hermes_dogfood_setup.py --self-check`
  - および `poc\poc_b_socket\run_stage12..15_*.py --self-check`、`poc\poc_a_router\run_stage16ab..23_*.py --self-check`（計 35 スイート）

## 4. クォータ節約・タスク難易度別サブエージェント委譲ポリシー（Quota-Saving Subagent Routing）

メインエージェント（`Gemini Neon` / 上位オーケストレータ）のクォータ消費とメイン会話コンテキストの肥大化を抑えるため、タスクの難易度・並列性・コンテキスト寿命に応じて以下の 4 段階で実行先を使い分けること。

1. **Tier-1：単発・密結合な小規模編集（メインエージェント直実行 — サブエージェント起動なし）**
   - 既知の 1〜2 ファイルに対する短時間の修正、設定調整、前の行の編集結果に次ステップが密結合する逐次作業は、起動オーバーヘッドを避けてメインエージェントで直接完結させる。
2. **Tier-2：読み取り調査・ログ要約・API スキーマ照合（軽量サブエージェント / Flash 系へ委譲）**
   - 既存モジュール群の読み取り調査、長いテスト失敗ログやベンチマーク JSON の要約など「要点だけ得られれば生ログを捨てられる作業」は軽量サブエージェントへ委譲し、メイン会話に生ファイル全文や大量ログを持ち込まない。
3. **Tier-3：独立モジュールの並列実装・単体テスト作成・差分確認（`claude-fleet` / `claude-dispatcher` → `claude-sonnet-5-5-high`）**
   - 編集対象ファイルが重複しない 2〜6 個の独立サブタスク（各周辺モジュール実装・回帰テスト作成・差分チェック）は、`claude-fleet` スキルに従い **`claude-dispatcher`（Flash 中継サブエージェント）経由で `claude-sonnet-5-5-high` 並列ワーカー** へ委譲する。
   - **自動フォールバック**: 3P クォータ残量低下・上限到達時はプラグインの Dual Quota Guard により自動で **`gemini-helium-high` → `gemini-4-hydrogen-high`** へフォールバックして停止せず完走する。
   - `accept-edits` で書き込みを委譲する場合は**各ワーカーの担当ファイル集合が厳密に非重複（Disjoint）**であることを事前に確定させ、共有ファイルに触れる可能性がある場合は `plan`（読み取り専用・パッチ提案返却）モードを使う。
4. **Tier-4：高難度アーキテクチャ統合・セキュリティ／並行性監査（`claude-dispatcher` → `claude-opus-5-5-high` ＋ フォールバック時メイン引き取り監査）**
   - 全体設計・最終結合・実機 48 TOPS NPU ベンチマーク統括はメインエージェントが担い、Layer-0 (`poc/ek_core/`) 非汚染境界・`.aimod` 純粋データ検疫・Win32/NPU リソースリーク等の深いクロスモデル監査に絞って `claude-dispatcher` 経由の `claude-opus-5-5-high`（`plan` モード）を投入する。
   - **Tier-4 フォールバック規約**: 3P クォータ枯渇時にワーカー実行自体は自動で `gemini-helium-high` → `gemini-4-hydrogen-high` へフォールバックして一次監査結果を返すが、**Tier-4 の高難度セキュリティ／並行性判定については、フォールバック発生が報告された場合に軽量モデル任せで確定させず、返却された一次レポートを基にメインエージェント（`Gemini Neon`）自身が該当箇所を直接最終精査して品質を担保すること**。

### 委譲時のトークン効率ルール
- **意味のある粒度へのバッチ化（2〜6 ワーカー目安）**: 1 関数ごとの極小マイクロタスク乱発を避け、モジュール単位・テストスイート単位の自己完結した作業パッケージにまとめて委譲する。
- **簡潔・自己完結な内部指示**: サブエージェントおよび `claude-dispatcher` への内部指示はトークン効率の高い**簡潔な英語**で記述し、対象ファイルのフルパス・インターフェース契約・禁止事項（`poc/ek_core/` 変更 `0 bytes` 等）を明示する（ユーザーへの最終報告は日本語で行う）。
