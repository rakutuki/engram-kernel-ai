# Google Antigravity 実行プロンプト — Stage-5: NNCF AWQ+Scale-Estimation 統一W4 (2K) NPU高精度化 ＆ NPU×iGPU 1ホップ委任・自動結晶化 (`99_user_crystallized.aimod`) E2E実証

以下をそのまま Google Antigravity へ貼り付けて実行してください。

---

```markdown
ワークスペース `<WORKSPACE_ROOT>` にて、プロジェクト憲法 `GEMINI.md`、前回の監査レポート `05_poc_and_eval/results/STAGE4_NPU_HAL_AND_FOOTPRINT_AUDIT.md`、および以下の仕様書・実装を精読した上で、**Stage-5 実機検証（Track 5-A: NNCF AWQ + Scale-Estimation 統一 W4 による NPU 軽量・長文精度の両立 ＋ Track 5-B: NPU Tier-0 × ローカル Tier-2 ワーカー 1ホップ委任＆ `99_user_crystallized.aimod` 自動スキル結晶化・単体 `.aimod` エクスポート E2E 実証）**を実行してください。

参照必須ドキュメント・コード:
- `GEMINI.md`（肥大化防止ルール・環境保護不変条件・全 10 回帰スイート死守）
- `05_poc_and_eval/results/STAGE4_NPU_HAL_AND_FOOTPRINT_AUDIT.md`（Stage-4 実測値と残課題 2 件の記録）
- `03_mod_loader/01_MOD_PACKAGE_AND_LOADER_SPEC.md`（§5 OverlayFS 型 `99_user_crystallized.aimod` 自動結晶化＆トピック別 `.aimod` エクスポート仕様）
- `04_agent_routing/01_AGENT_ROUTING_AND_DELEGATION_SPEC.md`（Tier 0〜3 スター型 1 ホップ委任・`Tier3PIIScrubber`・`VerificationGate`・2段階ローカル還元仕様）
- `poc/ek_core/engine_hal.py`, `poc/poc_a_router/hal_core_adapter.py`, `poc/poc_a_router/host_fsm.py`, `poc/ek_core/slim_db.py`, `poc/ek_core/aimod_loader.py`, `poc/ek_cli.py`
- `poc/poc_b_socket/run_stage4_npu_hal_verify.py`

---

## 0. 絶対厳守の環境・アーキテクチャガードレール（Phase 0 事前確認）

1. **既存環境と NPU ドライバの固定**:
   - 必ず `poc\.venv\Scripts\python.exe` を使用すること。現在共存済みの **`torch==2.16.0+xpu`** と **`openvino==2026.5.1` / `openvino-genai==2026.5.1.0` / `nncf==3.5.0`** を絶対に壊さないこと（`optimum-intel` を `poc\.venv` に直接インストールすると CPU 版 PyTorch に上書きされるため厳禁）。
   - NPU ドライバ（現行 `32.0.100.5540`）の更新や OS 再起動は行わず、Stage-4 と厳密に同一のシリコン・ドライバ条件で A/B/C 比較を行うこと。
2. **Windows NTFS ACL 保護ルール（Stage-4 運用知見）**:
   - `%TEMP%` 等の一時フォルダで生成したファイルを `Move-Item` / `shutil.move` で `poc\.cache\ov_models\` へ移動すると、`%TEMP%` 側の制限付き NTFS ACL がそのまま持ち込まれ、別プロセスから `PermissionError`（OpenVINO C++ 側では `Unable to read the model`）が発生する。
   - モデル IR の出力・保存は必ずワークスペース配下 `poc\.cache\ov_models\<name>\` に **`ov.save_model()` で直接書き出す**（付随する JSON / tokenizer ファイルも `shutil.copyfile()` またはバイナリ read/write で新規作成し、親フォルダの標準ユーザー ACL を継承させる）こと。既存の `poc\.cache\ov_models\qwen3-1.7b-int4-ov` 等に ACL 制限が残っている場合は、Phase 0 で標準 ACL を継承する再コピーで正規化しておくこと。
3. **Git 汚染防止**:
   - `.xml`, `.bin`, `.blob`, `.safetensors`, `.egm`, `.db`, `.aimod` 等のモデル・キャッシュ・バイナリはすべて `poc/.cache/` または一時ディレクトリに置き、Git 管理対象に一切含めないこと。

まず Phase 0 として以下を実行し、クリーンな初期状態を確認してください:
- `git status -s`
- `GEMINI.md` 記載の既存 **全 10 スイート** が終了コード `0` で PASS すること
- `poc\ek_cli.py --help` および `poc\ek_cli.py chat --help` に `--ov-model` / `--ov-device` オプションが備わっていること

---

## Track 5-A: NNCF Data-Aware AWQ + Scale-Estimation 統一 W4 (`ratio=1.0`, 2K) ＆ `self_specs` 8/8 完全決着

### 背景と狙い
Stage-4 において、データ非依存の単純 RTN `W4-100%`（`int4_sym`, `g128`, `ratio=1.0`, 2K bucket）は **Private RAM `+427.3 MB`・Warm ロード `3.42 s`・`27.09 tok/s`・単一 NPU blob `38.61 MB`・Canary `12/12 (100%)` 1ステップ** という理想的な軽量常駐特性を達成した一方、`self_specs.aimod` 長文仕様 QA では `4/8 (50.0%)` に低下しました。対して `W4/W8-Mixed80`（4K bucket）は自動判定 `7/8 (87.5%)`（目視厳密 `6/8` ＋ `spec_07` 3/4 部分正解）まで回復しましたが、Private RAM `+2,315.6 MB`・blob `130.97 MB`・`21.74 tok/s` と重くなりました。

Track 5-A では **データ考慮型の NNCF AWQ + Scale-Estimation 統一 W4 (`ratio=1.0`, 2K bucket)** と **検索・コンテキスト選択の汎用改善 2 点** を組み合わせ、**`W4-100%` の圧倒的な軽さ・速さのまま `self_specs.aimod` `8/8 (100%)` 厳密正答** を `Intel(R) AI Boost` NPU 実機上で達成します。

### 実装・検証ステップ
1. **データリークゼロの Calibration Dataset 構築と NNCF `AWQ + Scale-Estimation` 統一 W4 生成**:
   - `Qwen/Qwen3-1.7B` の FP16（非圧縮）OpenVINO IR をベースに、`nncf.compress_weights` を用いて **`mode=CompressWeightsMode.INT4_SYM, group_size=128, ratio=1.0, awq=True, scale_estimation=True`**（必要に応じて `dataset=nncf.Dataset(...)` に 64〜128 サンプルのキャリブレーション系列を供給）を実行し、`poc\.cache\ov_models\qwen3-1.7b-int4-awq-ov` に直接保存すること。
   - **厳守（ベンチマーク汚染禁止）**: キャリブレーション用テキストには一般的な日本語技術解説・JSON トリアージ形式・表やコードを含む汎用プロンプト（または `Seed-A` 等の学習用合成データ）のみを用い、**`SELF_SPECS_QUERIES` の質問文・正解スニペットや `Canary` 評価対象の秘密シンボルは 1 文字も含めないこと**。
2. **Stage-4 で特定された残課題 2 点（`spec_04` 否定条件ランキング / `spec_07` 多属性カバレッジ）の汎用改善**:
   - 特定クエリ文字列のハードコードは厳禁とし、任意の `.aimod` に効く汎用メカニズムとして実装すること:
     - **否定・禁止制約チャンクの優先度改善（`spec_04` 対策）**: クエリに禁止・否定・制限を表す語（例: `禁止`, `不可`, `ブロック`, `拒否`, `許されない`, `prohibited`, `forbidden`, `blocked` 等）が含まれる場合、`SlimHybridDB` または `DirectHALCoreAdapter` のエビデンス整列時に、禁止規則・拒否リスト（`禁止`, `拒否`, `ブロック`, `FORBIDDEN` 等）を明示するチャンクが許可一覧チャンクの後ろに埋もれて `#2` 以下にならないよう汎用ブースト／リランキングを入れる。
     - **2K NPU バジェット内の非冗長チャンク選択（`spec_07` 対策）**: `DirectHALCoreAdapter` が上位チャンクを `max_total_chars` に収める際、`#1〜#2` と同じ見出し・重複トークンばかりのチャンクで枠を使い切るのではなく、**クエリ内の未カバー重要語（または別セクションの相補的情報）を含む上位チャンク（`#3〜#6`）を優先採用する多様性（Novelty / Query-Term Coverage）選択**を導入する。
3. **NPU 実機 3 方式 A/B/C 定量比較ベンチマーク**:
   - 同一 NPU（`Intel(R) AI Boost`, ドライバ `32.0.100.5540`）上で、クリーンサブプロセス計測により以下 3 条件を横並び比較すること:
     1. Stage-4 `RTN W4-100%` (2K bucket)
     2. Stage-4 `W4/W8-Mixed80` (4K bucket)
     3. Stage-5 **`AWQ + Scale-Estimation W4-100%` (2K bucket)**
   - 計測項目: ディスク容量 (MB)、NPU コンパイル済み `.blob` サイズ (MB)、Cold / Warm ロード時間 (s)、Working Set / Private RAM 増分 (MB)、TTFT (ms)、TPOT (ms)、Decode `tok/s`、Canary 12問（未マウント捏造率・マウント後 3項目完全一致率・リーク率・平均 step・Strict JSON 率）、`self_specs.aimod` 全 8 問（`spec_01`〜`spec_08` の自動スコア＋**全8問の回答全文の目視監査**・平均 step・L2 先読み率・Qwenese 混入率）。

---

## Track 5-B: NPU Tier-0 × ローカル実モデル Tier-2 1ホップ委任 ＆ `99_user_crystallized.aimod` 自動スキル結晶化 E2E 実証

### 背景と狙い
Pillar 1〜4（256d 記憶ソケット・ゼロショット `.egm`・終盤4層 Sidecar LoRA / 相対ノルム CVec・48 TOPS NPU 常駐 HAL）は実機シリコンで実証済みですが、Pillar 5（**NPU 常駐コアから上位モデルへの 1 ホップ委任 → `VerificationGate` 検証 → `99_user_crystallized.aimod` への自動知識結晶化 → 次回以降の 0-Network NPU 即答 → PII ゼロの単体 `.aimod` エクスポート**）はこれまでモック HTTP ワーカーでのテストにとどまっていました。

Track 5-B では、**同一 Lunar Lake PC 上で NPU（`Tier-0` 常駐コア）と Arc 140V iGPU（`Tier-2` 上位推論ワーカー、または稼働中ローカルサーバー）を同時に動かす真のヘテロジニアス構成**で、この学習・結晶化ライフサイクル全体を実機 E2E 実証します。

### 実装・検証ステップ
1. **Lunar Lake ヘテロジニアス実モデル構成（NPU Tier-0 ＋ iGPU Tier-2 Worker）**:
   - **Tier-0 (Host Kernel)**: `Intel(R) AI Boost` NPU 上の `OpenVINOEngineBackend("NPU")`（Track 5-A の `AWQ W4-100%` モデル）＋ `DirectHALCoreAdapter` ＋ `HostRouterFSM`。
   - **Tier-2 (External Heavy Worker)**: 検証スクリプト内でエフェメラル localhost ポート（`127.0.0.1:<free_port>`）に標準ライブラリ `http.server.ThreadingHTTPServer` ベースの軽量 OpenAI 互換ワーカー（`/health` と `/v1/chat/completions` を実装し、バックエンドとして **`Intel(R) Arc(TM) 140V GPU` 上の `OpenVINOEngineBackend("GPU")`** で実推論を行うワーカー）を起動して接続すること（外部デーモン依存ゼロ・再現性 100%）。
   - ※ NPU と iGPU が同一プロセスまたは親子プロセスで同時に推論を実行し、GPU 側の重みと NPU 側の常駐コアが競合せず安定動作すること自体もテレメトリとして記録すること。
2. **5段階の自動スキル結晶化 E2E シナリオ検証**:
   - **Phase 1（未知の高度設計タスク → 1ホップ Tier-2 委任 ＆ 検証ゲート）**:
     - マウント済み Mod に存在しない 3 問の専門アーキテクチャ／アルゴリズム設計クエリを `dev_lan` プロファイル（`max_delegation_tier=2`）で投入し、NPU Tier-0 が捏造せず `DELEGATE` を選択して Arc 140V GPU ワーカーへ **厳密に 1 ホップのみ** 委任し、`VerificationGate` を通過して `99_user_crystallized.aimod`（`verified.db`）へ自動結晶化されることを確認する。
     - あわせて、**意図的に矛盾・汚染を含む不正ワーカー応答 1 件** を注入するテストも実施し、`VerificationGate` が確実にブロックして `verified.db` を汚染しないことを確認する。
   - **Phase 2（Tier-3 PII スクラブ実通信検証）**:
     - `PUBLIC_SAFE`（`tier=3`）設定のワーカーカードに対し、架空のローカル絶対パス（例: `C:\Users\Developer\secret_proj\engine.cs`）と架空の秘密鍵（例: `sk-proj-1234567890abcdefSECRET`）を含む委任クエリを実行し、**ワーカーが受信した生の HTTP ペイロード上に秘密鍵・生ユーザーパスが 1 バイトも漏洩していないこと**、かつ最終応答でローカルパスのみ正確に復元され秘密鍵はマスク維持されることを検証する。
   - **Phase 3（ワーカー完全停止＋オフライン `gaming` プロファイル＋別 Persona Mod での 0-Network NPU 即答）**:
     - Tier-2 HTTP ワーカーサーバーを **完全にシャットダウン** し、プロファイルを `gaming`（`max_delegation_tier=0`・外部通信完全遮断）、さらに `persona_id` を別口調へホットスイッチした状態で、Phase 1 の 3 問（同一クエリおよび言い換えクエリ）を再質問する。
     - ネットワーク通信 **`0` 回** のまま、`99_user_crystallized.aimod` から結晶化済み知識を引き当てて NPU 単体で高速・正確に即答できること（レイテンシ短縮倍率も計測）を確認する。
   - **Phase 4（`export_crystallized_topic_mod` による単体 `.aimod` パッケージ書き出し＆純粋データ監査）**:
     - `99_user_crystallized.aimod` に蓄積された結晶化知識から単体配布可能な `.aimod` パッケージをエクスポートし、(a) `AimodLoader.verify_pure_data_safety` 通過、(b) エクスポートされた `.egm` / `.db` / `manifest.json` 内に Phase 2 の秘密鍵やローカル個人パスが **0 件（完全ゼロ漏洩）** であることをバイナリ／テキスト走査で証明する。
   - **Phase 5（統合 CLI `ek_cli.py --ov-model ... --ov-device NPU` サブプロセス実機スモーク検証）**:
     - 新規実装済みの `poc\ek_cli.py` 直結 NPU モードを実際に別プロセスで呼び出し:
       1. `poc\.venv\Scripts\python.exe poc\ek_cli.py chat --ov-model poc\.cache\ov_models\qwen3-1.7b-int4-awq-ov --ov-device NPU --profile gaming --mod <exported_mod_or_self_specs> --prompt "..."`
       2. `poc\.venv\Scripts\python.exe poc\ek_cli.py bench --ov-model poc\.cache\ov_models\qwen3-1.7b-int4-awq-ov --ov-device NPU --count 4`
       の両方が HTTP サーバー一切不要で正常完走（終了コード `0`）し、Canary 4問で `unmounted_abstention_rate = 1.0`, `mounted_mod_purity_recall = 1.0`, `post_unmount_leak_rate = 0.0` を記録することを確認する。

---

## 成果物と完了条件（Definition of Done）

1. **検証ハーネス**: `poc/poc_b_socket/run_stage5_awq_and_crystallize.py` を新規作成すること。
   - `--self-check` モード（外部モデル重み不要、10秒以内に完走する高速 CI 回帰チェック：否定/多属性 L2 ランキング改善、PII スクラブ＋結晶化キャッシュ＋エクスポート安全性、`ek_cli` HAL 連携を検証）を必ず実装すること。
   - `--mode track5a` / `--mode track5b` / `--mode all` で実機 NPU & iGPU ベンチマークを再現可能にし、生 JSON を `poc/.cache/stage5_results/` に出力すること。
2. **監査レポート**: `05_poc_and_eval/results/STAGE5_AWQ_W4_AND_CRYSTALLIZATION_AUDIT.md` を作成し、以下を漏れなく記載すること:
   - Track 5-A の 3 方式（`RTN W4-100%` vs `W4/W8-Mixed80` vs `AWQ+ScaleEst W4-100%`）のメモリ・ロード時間・速度・Canary・`self_specs` 完全比較表
   - **`self_specs` 全 8 問（`spec_01`〜`spec_08`）の `AWQ+ScaleEst W4-100%` NPU 実機出力全文** と目視厳密採点結果
   - Track 5-B の NPU (`Tier-0`) × Arc 140V iGPU (`Tier-2`) 同時実行時のメモリ・レイテンシ、Phase 1〜5 の委任・毒ブロック・PII ゼロ漏洩・ワーカー停止後の 0-Network 即答短縮率・`ek_cli.py --ov-model` 実測結果
3. **全 11 スイート完全 PASS**:
   - `GEMINI.md` 記載の既存 10 スイート ＋ 新規 `run_stage5_awq_and_crystallize.py --self-check` の **全 11 スイート** がすべて終了コード `0` で PASS することを確認し、`git status -s` でバイナリ混入がないことを確認して報告してください（Git コミットは監査後に実施するため不要です）。
```
