# v0.6 × `reverie-core` Phase 2 非同期ストリーミング TTS・NPU プリエンプション ＆ 二層脳パイプライン設計仕様書

本書は、`engram-kernel-ai`（`v0.5.0` → **`v0.6.0` Track A/B 実装・実機検証完了**）と常駐パートナー AI `reverie-core`（Phase 1 基盤）の次期連携フェーズ（**`engram-kernel-ai v0.6` × `reverie-core` Phase 2**）に向けた設計メモ・実装仕様書です。

> **実装ステータス（Stage-20 / `v0.6.0`）**:
> - **Track A (`v0.6-A`: 文単位ストリーミング TTS ＆ 50 Hz 連続口パク `tts_speech_chunk`)**: **実装・48 TOPS NPU 実機検証完了**（`poc/poc_a_router/voice_stream_pipeline.py`, `POST /v1/voice/speak_stream`, `/v1/translate`・`/v1/perception/translate_query` の `stream_tts: true`, 上流連動 Barge-In）。実機 48 TOPS NPU（`Slot-A persona_warm_partner` 有効、58〜100 tok）で全文生成待ち比 **`3.39×` 高速化**（チャンク境界重複 `0` 文字、Barge-In 中断 `11/200` tok）。
> - **Track B (`v0.6-B`: 単一 NPU `P0/P1/P2` 優先度スケジューラ ＆ 1 トークン協調プリエンプション)**: **実装・48 TOPS NPU 実機検証完了**（`poc/poc_a_router/npu_preempt_scheduler.py`, `GET /v1/scheduler/status`, `X-Engram-Priority` / `"priority"` 制御）。実機 48 TOPS NPU で `P2 -> P0` プリエンプション **`41.88 ms`**（`< 60 ms` 合格）、再コンパイル `compile_count == 1` を実証。
> - **Track C (`v0.6-C` × `reverie-core` Phase 2)**: 次フェーズ対象（`engram-kernel-ai v0.6.0` 側のストリーミング・プリエンプション API 基盤は提供済み）。

同一 NPU 上への複数 LLM 多重起動によるメモリ膨張や帯域競合を避け、**追加 RAM `+0 MB`・3D ゲーム中 GPU 負荷 `0%`・Layer-0 (`poc/ek_core/`) 変更 `0 bytes`** を維持したまま、**「体感 0.5 秒の第一声レスポンス」** と **「人間のように相槌や雑談を続けながら、裏で重い調査・作業を同時進行するリアルタイム相棒体験」** を実現するための 3 本柱を定義します。

---

## 1. ハードウェア物理境界と採用アーキテクチャ選定

Core Ultra 7 258V（Lunar Lake: CPU + 48 TOPS `Intel(R) AI Boost` `NPU40XX` + `Arc 140V` iGPU、共有 `136 GB/s` LPDDR5X UMA）および別室 Desktop `Intel Arc Pro B70`（32 GB GDDR6, `<LAN_UPSTREAM_HOST>:8080`）における実機検証（Stage-6 / Stage-8 / Stage-17〜19）から導かれる設計原則は以下の通りです。

| アプローチ | 採否 | 物理的・実証的根拠 |
| :--- | :---: | :--- |
| **同一 NPU 上への複数 LLM 常駐** | **不採用** | `NPU40XX`（6 Neural Compute Tiles）と `136 GB/s` UMA 帯域を奪い合い、RAM が `+1.7〜2.0 GB` 膨張するうえ両方とも減速する。1 インスタンスのまま `0.013 ms` で 2-Slot LoRA、`~1 ms` で `.aimod` を切替できるためプロセス分割は不要。 |
| **1 モデルの層間 CPU/NPU/GPU 分割** | **不採用** | `1.16B〜1.52B` では 1 トークン生成が `22〜28 ms` で完結するため、デバイス境界の同期・転送コストの方が高くつく。 |
| **内蔵 `Arc 140V` iGPU サブワーカー** | **条件付き採用** | 非ゲーム時は TTFT `180.9 ms`・`37〜49 tok/s` の高速サブエンジンとして優秀だが、3D ゲーム中は 30 FPS 割れが `5.33×` 悪化するため、`AutoGameWatcher` 非アクティブ時限定のオンデマンド利用に絞る。 |
| **① 文単位ストリーミング TTS パイプライン** | **本命採用 (`v0.6-A`)** | CPU（ウォーム WinRT TTS `~16 ms` / 50 Hz 口パク抽出 `< 1 ms`）と NPU（推論 `30〜45 tok/s`）を時間差オーバーラップさせ、追加 RAM `+0 MB` で体感第一声を **`0.45〜0.65 秒`** へ短縮。 |
| **② NPU `P0/P2` 1 トークン境界プリエンプション** | **本命採用 (`v0.6-B`)** | 単一 NPU 内に優先度キューとストリーマ中断フラグを設け、裏の自律画面学習中に話しかけられたら **`~25 ms`（1 トークン境界）** で NPU を会話へ即座に明け渡す。 |
| **③ NPU 即時相槌 × 裏ワーカー（B70 / 非ゲーム時 iGPU）非同期 2 レーン** | **本命採用 (`v0.6-C` / Phase 2)** | NPU は `0.5 秒` の引き受け相槌と雑談維持（System 1）に専念して即座に解放し、重い調査・作業は裏スレッド（System 2）で並列実行して会話の切れ目に完了報告コールバックを入れる。 |

---

## 2. Track A (`v0.6-A`)：文単位ストリーミング TTS ＆ 50 Hz 連続口パク配信（体感 0.5 秒発話）

現在の「NPU 全文生成完了 → TTS 合成 → 再生」という直列フローを、**句読点チャンク単位のパイプライン並列** へ進化させます。

### 2.1 二段階チャンク分割器（`SentenceStreamChunker`）
`openvino_genai` のトークンストリーマから生成トークンを逐次受け取り、以下のルールで音声チャンクを切り出します。
1. **初回ファストフラッシュ（First-Clause Fast Flush, `chunk_index == 0`）**:
   - 累積文字数が最小閾値（日本語 `6` 文字／英語 `18` 文字）を超えたあと、最初に現れた句読点または区切り（`、`, `。`, `！`, `？`, `, `, `. `, `! `, `? `, `\n`）で **第 1 チャンクを即座に確定** する。
   - これにより、NPU TTFT（`~300 ms`）＋ 最初の 8〜12 トークン生成（`~200〜260 ms`）＋ ウォーム WinRT TTS（`~16 ms`）＝ **約 `0.50〜0.60 秒` で最初の声と口パクが立ち上がる**。
2. **第 2 チャンク以降（Full-Sentence Cadence, `chunk_index >= 1`）**:
   - 第 1 チャンクが再生されている `1.5〜2.5 秒` の貯金があるため、2 文目以降は自然なイントネーションを優先して文末記号（`。`, `！`, `？`, `. `, `! `, `? `, `\n`、または上限 `90` 文字）単位で切り出し、TTS ワーカーへ先行合成キューイングする。

### 2.2 50 Hz リップシンク SSE ＆ Barge-In 連動契約
- 各チャンクが TTS 合成されるたび、`/v1/hud/events`（および `reverie-core` `:18090/v1/events/stream`）へ以下のストリーミングイベントを送出する：
  - `event_type`: `"tts_speech_chunk"`（後方互換のため単発時は従来の `"tts_speech"` も維持）
  - `utterance_id`: 同一発話ストリームを束ねる一意 ID
  - `chunk_index`: `0, 1, 2, ...`
  - `is_final_chunk`: `bool`
  - `audio_meta`: チャンク単位の `duration_ms`, `rms_envelope_50hz`, `viseme_peaks`（3D アバター側はチャンク順にキュー連結再生するだけで途切れのない 50 fps 口パクを維持可能）
- **上流連動 Barge-In**: `POST /v1/voice/tts/stop`（または `Alt+Shift+M` ／ ユーザー発話 VAD 割り込み）が呼ばれた瞬間、再生キューを破棄するだけでなく、対応する `utterance_id` の NPU ストリーマへキャンセルフラグを立てて **残りの不要な NPU トークン生成も 1 トークン以内に停止** させる。

---

## 3. Track B (`v0.6-B`)：単一 NPU 内の `P0 / P1 / P2` 優先度スケジューラ ＆ 1 トークン境界プリエンプション

ノート PC 単体運用（外出先や B70 スリープ時）でも、裏の自律学習とリアルタイム会話を 1 基の NPU（追加 RAM `+0 MB`）で両立させるスケジューラです。

### 3.1 優先度クラス定義
- **`P0_REALTIME`（最高優先・プリエンプト権あり）**:
  - ユーザー音声会話・同時通訳（`/v1/voice/duplex_step`）、ホットキー画面翻訳（`Alt+Shift+T`）、`reverie-core` からの直接チャットおよびオンデマンド画面質問（`/v1/sensory/screen_ask`）。
- **`P1_INTERACTIVE`（通常対話優先）**:
  - エージェントハーネス一次受けゲートウェイ応答、Cockpit UI からの手動テストリクエスト。
- **`P2_BACKGROUND`（背景学習枠・いつでも中断可）**:
  - `reverie-core` の `ambient_screen_learn`（バックグラウンド自律画面・未知用語学習）、`IDLE_REVERIE` 睡眠要約、非緊急のログ要約。

### 3.2 1 トークン境界協調プリエンプション（`PreemptibleNPUScheduler`）
- `P2_BACKGROUND` リクエストの生成時は、カスタムストリーマコールバックが 1 トークン（約 `22〜33 ms`）ごとに `scheduler.has_p0_waiter()` をロックフリー（`threading.Event.is_set()`）で確認する。
- `P0_REALTIME` が到着した瞬間、実行中の `P2` ストリーマは `StreamingStatus.CANCEL` を返して直ちに `LLMPipeline.generate()` を抜ける（**NPU パイプラインの再ロードや `.blob` 再コンパイルは `0` 回**）。
- 中断された `P2` タスクは `{"status": "preempted", "partial_text": "..."}` を受け取り、`reverie-core` 側で `P0` 会話が落ち着いたあとに低優先で自動リトライする。

---

## 4. Track C (`v0.6-C` × `reverie-core` Phase 2)：NPU 即時相槌 × 裏ワーカー（B70 / 非ゲーム時 iGPU）非同期デュアルブレイン

「相棒と普通に雑談しながら、裏でエラー調査や調べ物・ファイル整理を同時に進めてもらう」ための 2 レーン協調プロトコルです。

```text
[User Voice / Chat]
       │
       ▼
[1. Fast Reflex Lane: 48 TOPS NPU (:18080, P0_REALTIME)]
   ├─ 0-Decode Triage (~300 ms) で「裏調査・重作業が必要」と即決
   ├─ 約 0.5 秒で短い引き受け相槌を先行発話 ("了解、裏でビルドログ洗っておくね！")
   ├─ 非同期 job_id を発行して NPU を即座に解放 ──► そのままゲーム中雑談・画面翻訳を無停止で継続！
   │
   └─► [2. Background Worker Lane (System 2: 別スレッド非同期実行)]
          ├─ 第一選択: Desktop Arc Pro B70 (<LAN_UPSTREAM_HOST>:8080, 32GB 262K) / Hermes Agent
          ├─ 第二選択: 3Dゲーム非稼働時 (AutoGameWatcher==False) の内蔵 Arc 140V iGPU オンデマンド
          └─ 第三選択: 外出先・ゲーム中は NPU の P2_BACKGROUND 空き時間スライス (P0会話が来たら即退避)
                 │
                 ▼ (完了時: 結果サマリを reverie-core 完了キューへ格納)
[3. Turn-Taking Completion Callback (:18090 AdaptivePresenceEngine)]
   └─ ユーザーが発話中 (VAD active) や strict_silence 中なら待機し、
      会話の切れ目 (MICRO_PAUSE / 無音 1.5s) で NPU 相棒口調の 1〜2 文報告＋HUD 詳細カードを提示
```

### 4.1 作業中の進捗認識（「今どこまで終わった？」への即答）
- `reverie-core` の `BackgroundJobRegistry` は実行中の各 `job_id` について軽量ステータス（`queued` / `running_step` / `completed` / `failed`、1 行の現在ステップ説明）をインメモリ保持する。
- 裏作業の途中でユーザーから *「さっき頼んだ調査どうなった？」* と雑談で聞かれた場合、`:18090` が現在の `BackgroundJobRegistry` 1 行サマリをシステムコンテキストに添えて `:18080`（48 TOPS NPU `P0`）へ渡すことで、裏ワーカーを止めないまま *「今ちょうどエラー箇所のスタックトレースを照合してるところだよ、あと少しで出そう！」* と人間さながらに状況を答えられる。

### 4.2 会話の空気を読む完了割り込み制御（Turn-Taking Gate）
- 裏ジョブが完了した瞬間、以下の条件をすべて満たすタイミングまで発声をホールド（HUD バッジのみ静かに点灯）する：
  1. 音声キャプチャの VAD が発話中でないこと（ユーザーの言葉を遮らない）
  2. 現在 TTS が別発話を再生中でないこと
  3. `presence_mode` が `strict_silence` でないこと（`strict_silence` 時は HUD カード通知のみとし音声は出さない）

---

## 5. 次期実装時の定量合格ゲート（`v0.6` / Phase 2 Definition of Done）

1. **体感第一声レイテンシ（Track A）**: 2 文以上の相棒応答において、リクエスト投入から第 1 チャンクの TTS 合成＆50 Hz リップシンク SSE 送出完了までが **平均 `< 650 ms`**（全文生成待ち比 **`2.5×` 以上高速**）であり、チャンク境界での重複発話が **`0` 件** であること。
2. **`P2 -> P0` プリエンプション応答（Track B）**: `P2_BACKGROUND` で 200 トークン生成の途中に `P0_REALTIME` を投入した際、**`< 60 ms` 以内に `P2` が安全中断** して `P0` の推論が開始され、NPU 再コンパイル **`0` 回**・メモリリーク **`0`** であること。
3. **喋りながら裏作業 E2E（Track C）**: 裏ワーカーで数秒かかる調査ジョブを走らせている最中に、① `0.6 秒` 以内の引き受け相槌発話、② ジョブ実行中の別話題の雑談＆進捗質問への無遅延応答、③ ジョブ完了後の会話切れ目コールバック発話がすべて衝突ゼロで完走すること。
4. **不変条件維持**: `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`**、追加 `pip` 依存 **`0` 個**、3D ゲーム中 GPU 負荷 **`0%`** を完全維持すること。
