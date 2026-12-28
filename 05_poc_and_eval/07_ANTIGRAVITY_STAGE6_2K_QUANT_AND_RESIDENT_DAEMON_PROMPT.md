# Google Antigravity 実行プロンプト — Stage-6: 決定版 2K NPU 量子化比較 (`INT4_ASYM` / `ratio=0.9`) ＆ 常駐 NPU マイクロデーモン (`ek_cli.py serve`)・3Dゲーム相当 GPU 高負荷共存実証

以下をそのまま Google Antigravity へ貼り付けて実行してください。

---

```markdown
ワークスペース `<WORKSPACE_ROOT>` にて、プロジェクト憲法 `GEMINI.md`、総括レポート `06_reports/01_STAGE1_TO_5_COMPREHENSIVE_TECHNICAL_REPORT.md`、前回の監査レポート `05_poc_and_eval/results/STAGE5_AWQ_W4_AND_CRYSTALLIZATION_AUDIT.md`、および以下の仕様書・実装を精読した上で、**Stage-6 実機検証（Track 6-A: 2K 静的バケット固定での `INT4_ASYM + AWQ` / `ratio=0.9 + AWQ` 比較と決定版 2K NPU コア確定 ＋ Track 6-B: 外部依存ゼロの常駐 NPU マイクロデーモン `ek_cli.py serve` 実装 ＆ 3Dゲーム相当 `Arc 140V` iGPU 連続高負荷との UMA 共存ベンチマーク）**を実行してください。

参照必須ドキュメント・コード:
- `GEMINI.md`（肥大化防止ルール・環境保護不変条件・全 11 回帰スイート死守）
- `00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md`（§5.1 シナリオ A：16 GB Copilot+ PC で重い 3D ゲームと NPU AI が同時稼働する仕様）
- `05_poc_and_eval/results/STAGE5_AWQ_W4_AND_CRYSTALLIZATION_AUDIT.md`（Stage-5 の `AWQ+ScaleEst W4` 実測値と `INT4_SYM` 15 水準テーブル限界の記録）
- `poc/ek_cli.py`, `poc/ek_core/engine_hal.py`, `poc/ek_core/aimod_loader.py`, `poc/ek_core/slim_db.py`, `poc/poc_a_router/hal_core_adapter.py`, `poc/poc_a_router/host_fsm.py`, `poc/poc_a_router/openai_core_adapter.py`
- `poc/poc_b_socket/run_stage5_awq_and_crystallize.py`

---

## 0. 絶対厳守の環境・アーキテクチャガードレール（Phase 0 事前確認）

1. **既存環境・NPU ドライバ固定・ACL 保護**:
   - 必ず `poc\.venv\Scripts\python.exe` を使用すること。現在共存済みの **`torch==2.16.0+xpu`** と **`openvino==2026.5.1` / `openvino-genai==2026.5.1.0` / `nncf==3.5.0`** を絶対に壊さないこと（`optimum-intel` や外部 Web フレームワーク `fastapi` / `uvicorn` / `flask` 等の追加インストールは一切禁止。HTTP デーモンは Python 標準ライブラリ `http.server.ThreadingHTTPServer` のみで実装すること）。
   - NPU ドライバ（現行 `32.0.100.5540`）の更新や OS 再起動は行わず、Stage-4/5 と厳密に同一条件で比較すること。
   - OpenVINO モデル IR の保存は必ずワークスペース内 `poc\.cache\ov_models\<name>\` へ `ov.save_model()` 直接書き出し＋`shutil.copyfile()` で行い、標準 NTFS ACL を継承させること（`%TEMP%` からの `Move-Item` 禁止）。
2. **ポート衝突防止ルール**:
   - ローカル PC の `:8080` ポートは別推論サーバーが使用する場合があるため、**テストやベンチマークで `:8080` をバインド・変更してはならない**。
   - `ek_cli.py serve` のデフォルト待受アドレスは **`127.0.0.1:18080`**（`--host 127.0.0.1 --port 18080`）とし、自動検証スクリプト内ではエフェメラルポート（`port=0`）を使用すること。
3. **Git 汚染防止**:
   - `.xml`, `.bin`, `.blob`, `.safetensors`, `.egm`, `.db`, `.aimod` 等のモデル・キャッシュ・バイナリはすべて `poc/.cache/` または一時ディレクトリに置き、Git 管理対象に一切含めないこと。

まず Phase 0 として以下を実行し、クリーンな初期状態を確認してください:
- `git status -s`
- `GEMINI.md` 記載の既存 **全 11 スイート（計 46 項目）** がすべて終了コード `0` で PASS すること
- `poc\.cache\ov_models\qwen3-1.7b-fp16-ov` および `qwen3-1.7b-int4-awq-ov` が標準権限で読み取り可能であること

---

## Track 6-A: 2K 静的バケット固定での決定版 NPU 量子化比較 (`INT4_ASYM` vs `ratio=0.9`) ＆ `self_specs` 完全決着

### 背景と狙い
Stage-5 において、`AWQ + Scale-Estimation` 統一対称 4-bit（`INT4_SYM, ratio=1.0`, **2K bucket**）は **Private RAM `+422.8 MB`・単一 NPU blob `38.61 MB`・`27.9〜28.9 tok/s`・Canary `12/12 (100%)`・`self_specs` `6/8` 厳密正答＋`spec_07` 3/4 部分正答（簡体字 `0.0%`）** を達成しました。残る `spec_01`（`SLOT_SIZE: 264B` を直下の `int8[256] (256B)` と混同）はゼロ点なし 15 離散値 `INT4_SYM (ratio=1.0)` の細粒度数値識別限界であることが GPU クロスチェックで判明しています。また Stage-4 の `Mixed80` が重くなった主因は 4K 静的バケット展開と 20% INT8 の同時適用でした。

Track 6-A では **2K 静的バケット（`MAX_PROMPT_LEN=2048`）を厳守したまま**、以下の 2 候補を Stage-5 と同一の **データリークゼロ 96 サンプル Calibration Dataset** で生成し、軽さ・速さ・長文数値精度のベストバランス（「決定版 2K NPU コア」）を確定します。

### 実装・検証ステップ
1. **2K 向け新量子化候補 2 種の生成（ベンチマーク汚染ゼロ厳守）**:
   - `poc\.cache\ov_models\qwen3-1.7b-fp16-ov` を入力とし、Stage-5 と同一の 96 サンプル汎用キャリブレーションデータ（`SELF_SPECS_QUERIES` および `Canary` 秘密語彙の 0 文字混入を自動アサート検証すること）を用いて `nncf.compress_weights` で以下 2 モデルを生成する:
     1. **`qwen3-1.7b-int4-asym-awq-ov`**: `mode=CompressWeightsMode.INT4_ASYM, group_size=128, ratio=1.0, awq=True, scale_estimation=True`（100% 4-bit のまま非対称ゼロ点＋16 水準化）
     2. **`qwen3-1.7b-int4-sym-r90-awq-ov`**: `mode=CompressWeightsMode.INT4_SYM, group_size=128, ratio=0.9, awq=True, scale_estimation=True`（超高感度な上位 10% 線形層のみ INT8 保護、**ただし NPU コンパイルは 4K ではなく 2K バケット固定！**）
   - ※ OpenVINO NPUW プラグイン（`Intel(R) AI Boost` アーキテクチャ 4000）における各方式の `.blob` 分割数・サイズ・Private RAM・速度への実影響を正確に計測すること。
2. **`spec_07`（最大同時スロット数 = 2）の汎用 L2 検索・表現点検（ハードコード厳禁）**:
   - `spec_07` で `最大2スロット` を含むチャンクが渡された際のチャンク順位（`01_MOD_PACKAGE_AND_LOADER_SPEC :: 4. ロードオーダーと競合解決ルール` にある `最大2スロット排他制御` チャンクの RRF 順位や括弧内表記の見え方）を点検し、特定クエリ文字列に依存しない汎用改善余地があればクリーンに反映すること。
3. **2K NPU 実機 3 方式（`SYM-r1.0` vs `ASYM-r1.0` vs `SYM-r0.9`、すべて 2K バケット）横並び比較と Champion 選出**:
   - クリーンサブプロセス計測により、ディスク容量、NPU `.blob` サイズ、Cold/Warm ロード時間、Working Set / Private RAM 増分、TTFT / TPOT / `tok/s`、Canary 12 問、`self_specs` 8 問（自動スコア＋目視厳密スコア＋簡体字率）を比較する。
   - **Champion 2K NPU モデル選出基準**: Canary `12/12 (100%)`・簡体字 `0.0%`・Private RAM `< 850 MB`・`>= 22 tok/s` を満たす中で `self_specs` 厳密正答数が最も高いモデル（同点なら Private RAM が小さい方）を Track 6-B の標準常駐モデルとして選出する。

---

## Track 6-B: 外部依存ゼロの常駐 NPU マイクロデーモン (`ek_cli.py serve`) ＆ 3Dゲーム相当 GPU 高負荷共存実証

### 背景と狙い
コマンドごとの単発起動では毎回 `4〜5 秒` のモデルロードが発生します。本プロジェクトの本来の運用形態である **「重い 3D ゲーム（GPU フル稼働）や開発ツールの裏に NPU で常駐し、ロード待ち `0 秒` で OpenAI 互換 API と `< 5 ms` Mod ホットスワップ API を提供するマイクロデーモン」** を実装し、実際に **Arc 140V iGPU に連続 3D フレーム演算負荷をかけた状態での GPU FPS 非干渉・NPU 速度維持** をシリコン実証します。

### 実装・検証ステップ
1. **常駐マイクロデーモン `poc/poc_a_router/ek_daemon.py` の新規作成と `poc/ek_cli.py serve` サブコマンド統合**:
   - Python 標準ライブラリ（`http.server.ThreadingHTTPServer`, `threading.RLock`, `json`, `time`）のみで実装し、推論と Mod 切替を単一 `RLock` でスレッドセーフに直列化する。
   - `ek_cli.py serve` オプション: `--host` (既定 `"127.0.0.1"`), `--port` (既定 `18080`), `--ov-model`, `--ov-device` (既定 `"NPU"`), `--ov-cache-dir`, `--ov-max-prompt-len` (既定 `2048`), `--core-url` (`--ov-model` 未指定時のフォールバック), `--mod` (複数指定可), `--overlay`, `--profile` (既定 `"gaming"` または `"dev_lan"`), `--persona` (既定 `"ja_natural_default"`), `--worker-url`, `--worker-card`。
   - **実装必須 HTTP エンドポイント**:
     1. `GET /health` および `GET /v1/status`: `status: "ok"`, 稼働エンジン名・デバイス（`Intel(R) AI Boost` 等）、稼働秒数、現在の `profile`・`persona`・マウント中 `mods` 一覧、直近ホットスワップ所要 `ms`、累積ターン数・L1/L2/結晶化キャッシュ命中数、現在のプロセス Working Set / Private RAM (MB) を JSON 返却。
     2. `GET /v1/models` および `POST /v1/chat/completions`: **OpenAI Chat Completions 互換エンドポイント**（Godot 4 C# `HttpClient` や各種エージェントからそのまま接続可能）。リクエスト JSON の `messages` から最新の `user` 発話を取り出して `HostRouterFSM.run_turn()` を実行し（リクエストごとの一時的な `persona` / `profile` オーバーライド任意フィールドも可）、標準の `choices[0].message.content` に加え、拡張メタデータフィールド `"ek_meta"` に `{action, fsm_steps, l1_engram_hits, l2_chunks_used, used_verified_l2_cache, delegated_worker_id, direct_artifact, turn_wall_ms}` を格納して返却する。
     3. `POST /v1/mods/profile`: `{ "profile": "gaming|dev_lan|cloud_max", "persona": "...", "load_order": [...] }` を受け取り、プロセス再起動ゼロ・NPU 再コンパイルゼロ（`< 5 ms`）でプロファイル・口調・有効 Mod 順序をホットスイッチし、`switch_elapsed_ms` を返す。
     4. `POST /v1/mods/mount` および `POST /v1/mods/unmount`: 実行中に新規 `.aimod` パスを動的登録・マウント（または指定 `mod_id` をアンマウント）する。**`AimodLoader.verify_pure_data_safety` 違反（`.dll` / `.exe` / `.ps1` 等混入）の不正 Mod は確実に HTTP `400` または `403` エラーで拒否し、既存セッションを一切汚染しないこと**。
2. **常駐デーモン実機 NPU ライフサイクル E2E 検証**:
   - Track 6-A で選出した Champion 2K NPU モデルでデーモンをバックグラウンド起動し、実 TCP HTTP クライアントから連続して以下を検証・計測する:
     - 起動完了後の **2 回目以降リクエストでモデルロード時間が `0 ms`（純粋な推論 TTFT＋生成時間のみ）** であること
     - 未装着状態の Canary クエリ（捏造 `0%`）→ `POST /v1/mods/mount` での `canary_sdk.aimod` 動的装着（切替 `< 15 ms`）→ 正答 `100%` (`1 step`) → `.dll` 混入不正 Mod の `POST /v1/mods/mount` 拒否確認（HTTP `400/403`）→ `POST /v1/mods/profile` プロファイル＆口調切替（`< 5 ms`）→ `POST /v1/mods/unmount` 後のリーク `0%`。
3. **シナリオ A シリコン実証：3D ゲーム相当 `Arc 140V` iGPU 連続フレーム高負荷 × NPU 常駐デーモン UMA 共存ベンチマーク**:
   - 同一 Lunar Lake マシン上で、`Intel(R) Arc(TM) 140V GPU` 上に **3D ゲームの毎フレーム シェーダ／行列演算＋VRAM 帯域負荷を模擬する連続 GPU フレームループ**（`torch` XPU `float16` 大規模 GEMM + 要素演算ループ＋各フレーム `torch.xpu.synchronize()` により 1 フレームあたりの実時間 `frame_ms` と実効 `FPS`・P50 / P95 / P99 フレームタイムを精密計測するワーカー、約 15〜20 秒連続稼働）を用意し、以下の **4 条件マトリクス** を実測比較すること:
     1. **Baseline-GPU（3D ゲーム負荷単独・AI アイドル）**: `Arc 140V` フレームループ単独稼働時の平均 `FPS`、フレームタイム P50 / P95 / P99 (`ms`)。
     2. **Baseline-NPU（NPU 常駐デーモン単独・GPU アイドル）**: NPU 常駐デーモンへ連続チャット＆Mod 切替リクエストを投げた際の平均 TTFT (`ms`)、TPOT (`ms`)、Decode `tok/s`。
     3. **Coexist-NPU（【本命構成】`Arc 140V` 3D 連続高負荷 × `Intel AI Boost` NPU 常駐デーモン同時フル稼働）**: GPU フレームループの真横で NPU 常駐デーモンに連続推論させた際の **① GPU 平均 FPS 維持率（％）および P99 フレームタイム変化、② NPU `tok/s`・TTFT 維持率（％）**。
     4. **Control-GPU-on-GPU（【対照実験】`Arc 140V` 3D 連続高負荷 × AI デーモンも `--ov-device GPU` で iGPU に同居させた場合）**: AI 推論を NPU に逃がさず同じ iGPU 上で動かした場合に、3D フレーム側の平均 FPS や P99 フレームタイム（スパイク／スタッター）がどれだけ悪化するかを計測し、**NPU 常駐マイクロカーネル方式の優位性を定量証明**する。

---

## 成果物と完了条件（Definition of Done）

1. **本体実装**:
   - `poc/poc_a_router/ek_daemon.py`（標準ライブラリのみの常駐 OpenAI 互換 ＋ Mod ホットスワップ HTTP デーモン）
   - `poc/ek_cli.py` への `serve` サブコマンド統合
2. **検証ハーネス**: `poc/poc_b_socket/run_stage6_quant_and_daemon.py` を新規作成すること。
   - `--self-check` モード（外部モデル重み不要、10 秒以内に完走する高速 CI 回帰チェック：エフェメラルポート上で `ek_daemon` を実起動し、`/health`, `/v1/status`, `/v1/models`, `/v1/chat/completions` の `ek_meta`, `/v1/mods/mount` 動的装着, `.dll` 混入 Mod の HTTP 拒否, `< 5 ms` `/v1/mods/profile` 切替, `/v1/mods/unmount` ゼロリーク, `ek_cli.py serve` 引数パーサを一貫検証）を必ず実装すること。
   - `--mode track6a` / `--mode track6b` / `--mode all` で実機 NPU & iGPU ベンチマークを再現可能にし、生 JSON を `poc/.cache/stage6_results/` に出力すること。
3. **監査レポート**: `05_poc_and_eval/results/STAGE6_2K_QUANT_AND_RESIDENT_DAEMON_AUDIT.md` を作成し、以下を漏れなく記載すること:
   - Track 6-A の 2K 量子化 3 方式（`INT4_SYM r=1.0` vs `INT4_ASYM r=1.0` vs `INT4_SYM r=0.9`）のメモリ・`.blob`・速度・Canary・`self_specs` 完全比較表と選出 Champion モデルの `self_specs` 全 8 問出力全文
   - Track 6-B の常駐デーモン HTTP レイテンシ＆動的 Mod 着脱・不正 `.dll` 拒否実測表
   - **3D ゲーム相当 `Arc 140V` 連続高負荷共存 4 条件マトリクス（`Baseline-GPU` / `Baseline-NPU` / `Coexist-NPU` / `Control-GPU-on-GPU`）の FPS・P50/P95/P99 フレームタイム・`tok/s` 比較表**（NPU 分離によってどれだけゲームのフレームタイム悪化・スタッターを防げたかの定量結論）
4. **全 12 スイート完全 PASS**:
   - `GEMINI.md` 記載の既存 11 スイート ＋ 新規 `run_stage6_quant_and_daemon.py --self-check` の **全 12 スイート** がすべて終了コード `0` で PASS することを確認し、`git status -s` でバイナリ混入がないことを確認して報告してください（Git コミットは監査後に実施するため不要です）。
```
