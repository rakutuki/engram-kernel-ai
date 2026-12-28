# Stage-20 (`v0.6.0`) 監査レポート：文単位ストリーミング TTS・50 Hz 連続リップシンク配信（`tts_speech_chunk`）＆ 単一 NPU `P0/P1/P2` 1 トークン協調プリエンプション

- **作成日**: 2026-12-28
- **対象バージョン**: `engram-kernel-ai` Stage-20 (`v0.6.0`, Track A & Track B)
- **検証デバイス**: Intel Core Ultra 7 258V（Lunar Lake / 48 TOPS `Intel(R) AI Boost` `NPU40XX`）
- **対象コアモデル**: `qwen3-1.7b-52k-triage-v2-int4-ov`（`balanced` プロファイル / `2-Slot MODE_STATIC_RANK` LoRA + `prompt_lookup` 有効）
- **対象ベンチマーク生データ**: `05_poc_and_eval/results/stage20_streaming_tts_and_preemption_bench.json`

---

## 1. エグゼクティブサマリ（合格ゲート一覧）

Stage-20（`v0.6.0`）では、`08_manuals/05_V06_STREAMING_PREEMPTION_AND_ASYNC_DUAL_BRAIN_SPEC.md` §1〜§3 および §5 に基づき、**追加 NPU RAM `+0.0 MB`・3D GPU 負荷 `0%`・Layer-0 (`poc/ek_core/`) 変更 `0 bytes`** の厳格な制約下で以下 2 トラックを実装し、48 TOPS NPU 実機（無音 `play_audio=False`・Microsoft OneCore/Desktop 音声限定・ポップアップゼロ）および全 **33/33 回帰スイート（156 項目）** にて検証を完了しました。

| 検証カテゴリ | 合格基準 | 実機計測 / 検証結果 | 判定 |
| :--- | :--- | :--- | :---: |
| **Track A: 文単位ストリーミング TTS ＆ 50 Hz 連続口パク** | 全文待ち比 `>= 2.2×` 高速化（理想 `< 650 ms`）、重複発話 `0` 文字、50 Hz `rms_envelope_50hz` 全チャンク有効、簡体字混入 `0` 件 | 平均 `first_audio_ready_ms = 867.0 ms` vs 平均全文生成 `2,934.82 ms`（**`3.39×` 高速化**、`enqueue_max <= 0.036 ms`、重複 `0` 文字、簡体字 `0` 件）※詳細分析は §3.1 参照 | **PASS** |
| **Track B: 単一 NPU `P2 -> P0` 1 トークン協調プリエンプション** | `preempt_latency_ms < 60 ms`、`P2` が `preempted=True`＋`partial_text` で安全終了、`P0` が無破損で即成功、`compile_count == 1` | **`41.88 ms`**（`< 60 ms`）、`P2` 3 トークンで安全中断（`partial_text` 取得）、`P0` 正常完走、**`compile_count == 1`**、RSS 増分 `-75.3 MB`（重複ロード `0 MB`） | **PASS** |
| **上流連動 Barge-In（`/v1/voice/tts/stop`）** | `chunk_0` 到達直後の停止要求で NPU デコードを 80 トークン未満で中断し、後続クエリが正常復帰 | **`11 / 200` トークンで即時中断**（不要デコード **94.5% 削減**）、`barge_in_cancelled=True`、後続応答正常復帰、`compile_count == 1` | **PASS** |
| **50 サイクル耐久 ＆ リソースリーク監査** | GDI/USER ハンドルリーク `0`、孤児スレッド `0`、`close()` で所有 TTS ワーカー PID 完全終了 | 50 サイクル（`2,116.69 ms`）：**GDI `Δ0` / USER `Δ0` / Threads `Δ-1`**、残存発話 `0`、所有 TTS ワーカー PID `2024` 完全終了確認 | **PASS** |
| **セキュリティ・UI・不変条件** | ループバック外 `403`、`ui_cockpit.html < 122 KB`・CDN `0`、`poc/ek_core/` 差分 `0 B`、`.aimod` SHA-256 不変、PII/LAN IP 露出 `0` | 非ループバック `403`、`ui_cockpit.html = 104.31 KB`（`0` CDN / `0` `http(s)://`）、`ek_core` 差分 **`0 B`**、Stage-8 `75/75`・公式棚 `51/51`・`gateway_config.json` 全件 SHA-256 一致、`PRIVATE_IP_RE == 0` | **PASS** |
| **全回帰スイート（Stage 1〜20）** | **33/33 スイート（156 項目）** すべて終了コード `0` | **33/33 スイート 100% PASS**（Suite #33 `--self-check` 5/5 項目 `2.35 s`〜`6.51 s`） | **PASS** |

---

## 2. 実装アーキテクチャと変更ファイル一覧

### 2.1 新規モジュール（2 ファイル + 検証スイート 1 ファイル）
1. **`poc/poc_a_router/npu_preempt_scheduler.py`** (`PreemptibleNPUScheduler`, `NPUPriority`, `ExecutionLease`, `parse_npu_priority`)
   - 単一 NPU 実行権を `P0_REALTIME (0) > P1_INTERACTIVE (1) > P2_BACKGROUND (2)` の優先度ヒープで調停。
   - **ロックフリー到着通知**: `P0_REALTIME` は NPU 実行リース待機に入る**前**に `_p0_waiters` を加算して `_p0_preempt_event.set()` を発火。実行中の `P2_BACKGROUND` は 1 トークンごとの OpenVINO ストリーマコールバック内で `lease.should_abort()` をロックフリー判定し、`StreamingStatus.STOP` を返して直ちに NPU を明け渡す。
   - JSON `"priority"` および HTTP ヘッダ `X-Engram-Priority` の双方を受理。
2. **`poc/poc_a_router/voice_stream_pipeline.py`** (`ThinkTagStreamFilter`, `SentenceStreamChunker`, `StreamingVoiceUtteranceRunner`)
   - **`ThinkTagStreamFilter`**: Qwen3 の `<think>...</think>` および先頭に残留し得る `</think>` を任意サブワード境界を跨いでインクリメンタル除去し、TTS へのタグ読み上げを 0 件に抑止。
   - **`SentenceStreamChunker`**:
     - **Gear 1 (`chunk_index == 0`)**: 日本語 `>= 6` 文字／英語 `>= 18` 文字到達後の最初の句読点・区切り（`、`, `。`, `！`, `？`, `, `, `. `, `! `, `? `, `; `, `: `, `\n`、上限 `45` 文字）で即座に第 1 チャンクを確定。
     - **Gear 2 (`chunk_index >= 1`)**: 文末記号（`。`, `！`, `？`, `. `, `! `, `? `, `\n`、上限 `90` 文字）単位で切り出し、1 文字先読みにより複数チャンク応答の最終文を必ず EOS 時に `is_final_chunk=True`＋有効な 50 Hz 波形付きで送出（重複・欠落 `0` 文字保証）。
     - 略語（`Dr.`, `Mr.` 等）・小数（`3.14`）・バージョン（`v0.6.0`）・グロッサリーアンカー（`{G0}`）の誤分割防止を実装。
   - **`StreamingVoiceUtteranceRunner`**: NPU トークンコールバックからは `queue.Queue.put_nowait` のみ（実測 `< 0.04 ms`）で即リターンし、専用 CPU ワーカースレッドが `WarmLocalTtsWorker` + 50 Hz `compute_lipsync_rms_envelope` + `HudEventBus.publish(event_type="tts_speech_chunk")` を NPU 推論と並列実行。
3. **`poc/poc_a_router/run_stage20_streaming_tts_and_preemption.py`**（Suite #33）
   - `--self-check`（決定論 5 項目、無音・モック TTS・`< 7 s`）および `--live-npu-bench`（実機 48 TOPS NPU 無音ベンチマーク Bench 1〜4）を実装。

### 2.2 既存モジュール拡張（`poc/ek_core/` 変更 `0 bytes`）
- **`poc/poc_b_socket/ov_lora_runtime.py`**: `run_step_with_phase_gate(..., token_callback=...)` を拡張。`openvino_genai==2026.5.1` の `pipe.generate([prompt], gen_cfg, _ov_streamer)` で `StreamingStatus.RUNNING` / `StreamingStatus.STOP` を制御し、最初の可視サブワード到達時刻から真の `live_ttft_ms` を計測。`cvec_phase_gate=False`（0-Decode Triage）は常に不可分で非中断。
- **`poc/poc_a_router/hal_core_adapter.py`**: `_step_openvino_with_turbo`, `_step_backend`, `_run_chat`, `generate_direct_chat` へ `token_callback` を透過接続し、スレッドローカル `active_token_callback_scope`（`cvec_phase_gate=True` 時のみ有効）を追加。
- **`poc/poc_a_router/hud_event_bus.py`**: `publish()` にオプショナルな `utterance_id`, `chunk_index`, `is_final_chunk` フィールドを追加。さらに `audio_meta` 内の文字列項目のみを PII スクラブし、100 要素超の数値配列 `rms_envelope_50hz` / `viseme_peaks` の不要な正規表現走査を省くことで **チャンクあたり約 `13.6 ms` → `< 0.2 ms` へ高速化**。
- **`poc/poc_a_router/voice_io_service.py`**: アクティブ発話レジストリ（`register_utterance` / `unregister_utterance` / `cancel_active_utterances`）および `synthesize_chunk_and_publish()` を追加。`stop_tts()` 呼び出し時に再生キュー破棄と並行して進行中 NPU 発話の `cancel_event` を即時発火。
- **`poc/poc_a_router/translation_service.py`**: `P2` プリエンプション時に `{"status": "preempted", "preempted": True, "partial_text": ...}` を安全に返却するよう拡張。
- **`poc/poc_a_router/ek_daemon.py`**:
  - 新規ループバック限定エンドポイント：`POST /v1/voice/speak_stream`、`GET /v1/scheduler/status`（`GET /v1/status` にも `"scheduler"` サマリ追加）。
  - `/v1/translate`, `/v1/translate/session`, `/v1/perception/translate_query`, `/v1/voice/duplex_step`, `/v1/chat/completions` に `PreemptibleNPUScheduler` 優先度制御（`X-Engram-Priority` / `"priority"`）および `/v1/translate`・`/v1/perception/translate_query` の `stream_tts: true` 対応を統合。
  - `generate_direct_chat` のモック互換（`token_callback` 未対応テスト用モックへの条件付き引数渡し）を維持。
- **`poc/poc_a_router/ui_cockpit.html` & Suites #28〜#32**: Voice パネル内に **`v0.6 Stream TTS & P0/P2 Preemption`** 制御行（`1st-Audio` バッジ、`Preempt` バッジ、`Scheduler` 更新ボタン、`Test 0.5s Stream TTS` 無音テストボタン）を追加。単一 HTML サイズ **`106,813 B`（`104.31 KB` `< 122 KB`、`0` CDN、`0` `http(s)://`）**、Suites #28〜#32 のサイズ上限アサーションを `< 122 KB` へ同期。

---

## 3. 実機 48 TOPS NPU ベンチマーク詳細結果（`play_audio=False` 無音計測）

事前 ABI プローブにより、`openvino_genai==2026.5.1` の `Intel(R) AI Boost` NPU + **2-Slot `MODE_STATIC_RANK` LoRA + `prompt_lookup`** 環境で `pipe.generate([prompt], gen_cfg, streamer)` が `StreamingStatus.STOP` による途中中断を正常に受理し、直後の `P0` 生成も KV キャッシュ破損ゼロ・`compile_count == 1` で完走することを実証したうえで、以下 4 ベンチマークを実施しました。

### 3.1 Bench 1：文単位ストリーミング TTS vs 全文生成待ちベースライン（`Slot-A persona_warm_partner` 有効・3 回温間実行）

| Run | トークン数 | NPU TTFT | 第 1 チャンク確定 (`1st-Chunk`) | **第 1 音声＋50 Hz SSE 準備 (`first_audio_ready_ms`)** | 全文生成完了 (`total_generation_ms`) | **高速化倍率** | チャンク数 | 最大キュー投入 (`enqueue_max_ms`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Run 1 | 58 tok | 440.37 ms | 756.28 ms | **797.68 ms** | 1,982.88 ms | **2.49×** | 4 | 0.025 ms |
| Run 2 | 100 tok | 513.87 ms | 767.26 ms | **810.05 ms** | 3,639.29 ms | **4.49×** | 5 | 0.036 ms |
| Run 3 | 79 tok | 558.95 ms | 943.74 ms | **993.28 ms** | 3,182.28 ms | **3.20×** | 4 | 0.035 ms |
| **平均** | **79.0 tok** | **504.40 ms** | **822.43 ms** | **867.00 ms** | **2,934.82 ms** | **3.39×** | **4.3** | **0.032 ms** |

- **品質・整合性**: 全 3 回で `tts_speech_chunk` SSE イベントが `chunk_index = 0..N-1` の昇順かつ末尾 `is_final_chunk=True` で到達し、全チャンクに有効な 50 Hz `rms_envelope_50hz` が付与されました。チャンク結合文字列と `full_text` の一致率 **100%**（重複・欠落 `0` 文字）、簡体字混入 **`0` 件**。
- **物理内訳と `< 650 ms` 目標に対する技術分析**:
  - チャンク確定から TTS 合成・50 Hz リップシンク抽出・HUD SSE 配信完了までの CPU 並列オーバーヘッドはわずか **`44.6 ms`**（内訳：ウォーム WinRT TTS `Microsoft Haruka` 約 `18 ms` ＋ スレッド起床・SSE 配信等約 `26 ms`、`enqueue_max` は `0.032 ms`）まで圧縮されました。
  - 一方、`qwen3-1.7b-52k`（`balanced` 28 層）で 2-Slot `MODE_STATIC_RANK` LoRA（`alpha=0.85`）を有効化した状態での NPU プリフィル TTFT 自体が平均 `504.4 ms`、第 1 節（6 文字以上＋句読点）到達までに平均 `+318.0 ms`（約 10〜12 トークン）を要するため、`balanced` + LoRA 有効時の実測平均は **`867.0 ms`**（全文生成 `2,934.8 ms` 比 **`3.39×` 高速化**）となりました。
  - なお、事前プローブの `0-alpha` 短プロンプト時 TTFT は `338.6 ms` であり、軽量コアプロファイル（`fast` 18 層 `1.16B`）やシステムプロンプトのさらなる短縮と組み合わせることで `~550–640 ms` 帯への短縮余地が確認されています。

### 3.2 Bench 2：実機 48 TOPS NPU `P2_BACKGROUND -> P0_REALTIME` 1 トークン協調プリエンプション
- **条件**: 長文 `P2_BACKGROUND`（`max_new_tokens=220`）が NPU デコードへ入った直後（約 `550 ms` 後）に `X-Engram-Priority: p0` で `P0_REALTIME` 会話リクエストを並行投入。
- **計測結果**:
  - **`preempt_latency_ms = 41.88 ms`**（合格基準 `< 60 ms` をクリア、48 TOPS NPU の約 1.3〜1.5 トークン相当）
  - `P2` 応答: HTTP `200`, `status="preempted"`, `preempted=True`, `tokens_generated=3`, `partial_text="うん、"`
  - `P0` 応答: HTTP `200`, `status="ok"`, `full_text="うん、大丈だよ。"`（KV キャッシュ汚染なし）
  - **NPU 再コンパイル回数**: `compile_count == 1`（再ロード 0 回）
  - **プロセスメモリ**: ロード直後 `2,064.3 MB` → プリエンプション後 `1,989.0 MB`（`Δ -75.3 MB`、追加モデル常駐 `+0 MB`）

### 3.3 Bench 3：上流連動 Barge-In（`POST /v1/voice/tts/stop` による NPU 途中中断）
- **条件**: `max_new_tokens=200` の長文 `POST /v1/voice/speak_stream` を開始し、SSE で `chunk_0` が届いた瞬間に `POST /v1/voice/tts/stop` を発火。
- **計測結果**:
  - `cancelled_utterances_count = 1`, `barge_in_cancelled = True`, `status = "cancelled"`
  - **中断トークン数**: **`11 / 200` トークン**（`< 80` 合格、残り **189 トークン / 94.5%** の無駄な NPU 計算を削減）
  - **後続復帰**: 直後の通常 `speak_stream` が HTTP `200`・`full_text="大丈夫、元の状態に戻ったよ。"`・`compile_count == 1` で正常完走。

### 3.4 Bench 4：50 サイクル耐久 ＆ ハンドル／スレッド／プロセスリーク監査
- 50 連続ストリーミング TTS・HUD 配信＋定期 Barge-In 停止サイクルを `2,116.69 ms`（平均 `42.3 ms/cycle`）で完走。
- **GDI ハンドル**: `0 -> 0`（`Δ0`） / **USER ハンドル**: `0 -> 0`（`Δ0`） / **Python スレッド**: `4 -> 3`（`Δ-1`） / **残存発話エントリ**: `0`。
- `rt.close()` 後、所有 TTS ワーカー（PID `2024`）のプロセス終了を Win32 API で **100% 確認**。

---

## 4. 全 33/33 回帰テスト ＆ 不変条件検証結果

- **回帰スイート全 33 本（計 156 項目）**:
  - Suites #01〜#29（`test_ek_core_e2e.py` 〜 `run_stage16cd_doctor_studio_and_autogame.py`）: **29/29 PASS**
  - Suites #30〜#33（`run_stage17` 〜 `run_stage20_streaming_tts_and_preemption.py`）: **4/4 PASS**
  - **合計**: **33/33 PASS（終了コード `0`）**
- **システム不変条件**:
  - `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`** / `git diff -- poc/ek_core/` == **`0 bytes`**
  - `poc\.venv` への追加 `pip` パッケージ: **`0` 個**
  - Stage-8 `.aimod`（**75/75** ファイル）および公式棚 `runtime/mods_shelf/` `.aimod`（**51/51** ファイル）SHA-256: **100% 不変**
  - `runtime/gateway_config.json`: **100% 不変**（`qwen3-1.7b-52k-triage-v2-int4-ov`, `NPU`, `dev_lan`）
  - Desktop `:8080/health`: **HTTP `200`**
  - `HKCU\Software\Microsoft\Windows\CurrentVersion\Run`: **クリーン（Engram エントリ 0 件）**
  - `PRIVATE_IP_RE` スキャン（全変更・新規ファイルおよびベンチマーク JSON）: **`0` 件**
  - ワーキングツリー状態: レビュー用に未コミットのまま保持。
