# v0.5.0 高速翻訳・自律用語集・NPU 投機的 Turbo・空間画面 OCR ＆ ローカル音声同時通訳／3D リップシンク統合仕様書（Stage-17〜19 全実装完了）

本書は、`engram-kernel-ai`（`v0.4.0` 基盤）の上に構築・実証完了した **`v0.5.0` 実用キラー機能＆感覚器（目・耳・口）統合トラック（Stage-17〜19）** の全体仕様書です。一般ユーザー向けの看板機能（GPU負荷 0% の超高速オフライン画面・会議・配信同時通訳）と、常駐パートナー AI（`reverie-core` および 3D アバターオーバーレイ）の感覚器・知識拡張・口パク／視線イベントバス基盤を単一のマイクロカーネル設計（`ek_core/` 変更 `0 bytes`・追加 `pip` 依存 `0`）で両立させています。

---

## 1. 全体ロードマップ（Stage-17 → 18 → 19）

| ステージ | テーマ | 中核コンポーネント | 実装状態 |
| :--- | :--- | :--- | :--- |
| **Stage-17（第1弾）** | **NPU 投機的 Turbo ブースター ＋ 日⇄英翻訳 `.aimod` ＆ 自律グロッサリー／累積修正翻訳エンジン** | `npu_speculative_turbo.py`, `skill_translate_ja_en.aimod` (`Slot-B`), `glossary_engine.py` (`/v1/glossary/*`), `translation_service.py` (`/v1/translate`, `/v1/translate/session`) | **完了（v0.5 Track 1）** |
| **Stage-18（第2弾）** | **空間画面認識（ウィンドウ・領域座標付き高速 OCR）＆ 透過 HUD ／ 3D アバター吹き出しイベントバス** | `screen_perception.py` (`/v1/perception/*`), `hud_event_bus.py` (`/v1/hud/*`), `HudOverlayWindow` & ホットキー（`Alt+Shift+T/H`） | **完了（v0.5 Track 2）** |
| **Stage-19（第3弾）** | **低遅延ローカル音声入出力（マイク＋PC内部通話ループバック STT ＆ 文単位ストリーミング TTS ＋ 3D リップシンク）** | `voice_audio_vad.py`, `voice_stt_bridge.py`, `voice_tts_bridge.py`, `voice_io_service.py` (`/v1/voice/*` -> `/v1/hud/events` `tts_speech`), ホットキー（`Alt+Shift+V/M`） | **完了（v0.5 Track 3）** |

---

## 2. Opt-In NPU 投機的デコーディング（「Turbo ブースターモジュール」設計）

### 2.1 ベースメモリ枠とブースターメモリ枠の分離原則
- **`speculative_mode = "off"`（ベースマイクロカーネル枠）**: `balanced`（28L）`< 2.0 GB`、`ultra-slim`（24L）`< 1.75 GB` の厳格な省メモリ基準を維持する。
- **`speculative_mode = "auto" | "prompt_lookup" | "draft_model"`（Opt-In Turbo 枠）**: 実質的な「高速化追加 Mod」として扱い、有効化時は **最大 `+650 MB`（合計 Working Set `<= 2.65 GB`）のブースター専用メモリ枠** を許容する。高速化が確認された環境では `gateway_config.json`・トレイメニュー・Cockpit ヘッダから常時 ON 運用を選択可能とする。

### 2.2 検証・統合する 2 つの投機的加速メカニズム
1. **Prompt-Lookup 先読み（追加 RAM `+0 MB`）**:
   - `openvino_genai` ネイティブの n-gram 先読み（`prompt_lookup=True`）を利用。
   - 用語集に含まれる固有名詞・技術識別子の複写、および後述する **「会議・生放送の累積再翻訳（前回の仮訳がプロンプト内に存在する状態）」** において、変更されない前半トークン列を 1 ステップ複数トークンずつ一括検証する。
2. **52K 語彙アライン超小型ドラフトモデル（`Qwen3-0.6B-52K-INT4`, 約 `+240〜400 MB`）**:
   - OpenVINO GenAI の `draft_model` はターゲットモデルと完全に同一のトークン ID 空間を要求するため、`Qwen3-0.6B` に対して Stage-12 と同一の `52,224` 語彙スライス手術（`vocab_surgery.py`）を適用し、`0..52223` の全トークン ID 一致かつ簡体字専用トークン `0` を保証する。
   - `Draft=CPU`（Lion Cove Pコア高速ドラフト ＋ NPU ターゲット一括検証、GPU 負荷 0%）および `Draft=NPU` を実機比較し、2-Slot LoRA（`AdapterConfig` `MODE_STATIC_RANK`）との共存安定性が最も高い構成を `"auto"` モードに採用する。

---

## 3. 一般向けと `reverie-core` 相棒向けを 1 本で兼ねる翻訳 `.aimod` ＆ 自律用語集

### 3.1 `skill_translate_ja_en.aimod` を `Slot-B (domain)` に配置する理由
- **単体利用時（一般向けクリーン翻訳、`style_mode="literal_clean"`）**: `Slot-A`（人格）をミュートし、`Slot-B` のみを `alpha = 0.75` で適用する。余計な挨拶や解説を一切出力せず、UI プレースホルダ（`{0}`, `%s`）・数値・コード識別子を 100% 保持した自然な日⇄英翻訳のみを高速出力する。
- **相棒合成利用時（`reverie-core` 画面解説・読み上げ、`style_mode="persona_explain"`）**: `Slot-A` に相棒人格 LoRA（例：`alpha = 0.55`）、`Slot-B` に `skill_translate_ja_en`（`alpha = 0.45`, 合計 `Σα = 1.00`）を同時装着する。これにより「画面右下のログで〇〇がこう言っているよ」という**翻訳とキャラクター発話を 1 回の生成パスで同時に出力**できる。

### 3.2 ゼロ学習・リアルタイム自律用語集エンジン（`/v1/glossary/*`）
ユーザーの手動登録・アクティブウィンドウ連動・および `reverie-core` の自律判断によって、再学習ゼロ（`< 1 ms`）で専門用語やゲーム内の仮想固有名詞を追加・上書きできる。

- **データ構造**: `source_term`, `target_term`, `direction` (`"both" | "en2ja" | "ja2en"`), `scope` (`"global"` または `"game:<title>"`, `"app:<name>"`), `notes`
- **高速照合**: 入力文中の最長一致スパンを `< 0.5 ms` で抽出し、ヒットした用語のみをコンパクトな `[GLOSSARY_STRICT]` 制約として翻訳プロンプトへ自動注入する（ヒットしなかった数千語の辞書エントリでコンテキスト窓を浪費しない）。
- **`.aimod` パッケージ書き出し（`POST /v1/glossary/export_aimod`）**: 蓄積した特定の `scope` 用語集をワンクリックで純粋データ `glossary_<scope>.aimod`（`override_mode="replace"`）へコンパイルし、本棚（`ModShelf`）や他ユーザーへの配布用カートリッジとして切り出せる。

---

## 4. 会議・生放送向け「細切れ累積修正（Committed + Provisional + TTS Lock）」プロトコル

英語（SVO）⇄ 日本語（SOV）のように語順が反転する言語対をリアルタイム会議や生放送で同時通訳する際、「全文が終わるまで待つと遅い」「細切れ直訳だと誤訳や音声の言い直しが発生する」というジレンマを以下の **2 層出力ストリーム（`POST /v1/translate/session`）** で解決する。

### 4.1 状態管理と累積再翻訳フロー
1. セッション（`session_id`）ごとに「直近 2 文の確定済み対訳ペア（文脈アンカー）」「現在発話中の未完原文バッファ」「前回の仮訳（`previous_provisional`）」を保持する。
2. 新しい細切れチャンク（`chunk_text`、1〜3 秒分）が到着するたび、未完原文バッファへ追記し、文脈アンカー＋前回の仮訳とともに NPU へ投入して現在のバッファ全体の自然な訳文へ更新する（前半の変わらない訳語部分は Prompt-Lookup / Turbo により高速スキップ検証される）。

### 4.2 字幕表示用と音声合成（TTS）用の分離出力契約
レスポンス JSON は毎回以下の 3 フィールドを返す。

- **`committed_text`（確定済み字幕プレフィックス）**: 連続 2 チャンク間で一致して安定した前半節（Local-Agreement-2）、または発話区切り（`is_utterance_end=true`）に達した確定訳文。字幕 UI では白文字（確定色）で表示する。
- **`provisional_text`（累積修正中の仮訳テール）**: 次のチャンク到着時に語順や否定表現に合わせて書き換わり得る末尾の仮訳。字幕 UI では水色／イタリック等でリアルタイム上書き表示し、視聴者に「待たせない即時理解」と「最終的な自然な日本語」を両方提供する。
- **`tts_commit_delta`（音声合成キュー用・重複ゼロ確定差分）**: 新たに `committed_text` にロックされた節の**新規増分のみ**を 1 度だけ格納する（未確定時は空文字列 `""`）。一度発声すると巻き戻せない TTS エンジンはこの `tts_commit_delta` だけを読み上げることで、言い直しや重複読み上げを物理的にゼロにする。

---

## 5. Stage-18 空間画面認識 OCR ＆ クリックスルー透過 HUD ／ 3D アバター視線イベントバス（実装完了）

- **`0%`-GPU 空間画面認識（`/v1/perception/windows`, `/v1/perception/screen`, `/v1/perception/translate_query`）**:
  - Win32 GDI メモリ内 32-bit BMP キャプチャと、生 Deflate パイプ直結の常駐ウォーム WinRT `Windows.Media.Ocr` ワーカー（`en-US` / `ja` 事前ロード・ウォーム平均 **`55〜56 ms`**・日本語 CJK 文字間スペース自動正規化）により、3D ゲーム用 GPU リソースを `0%` 消費で文字認識する。
  - 各テキストブロックに 9 分割空間タグ（`top-left`〜`bottom-right`）・矩形 `bbox: [x, y, w, h]`・話者プレフィックス `speaker_prefix` を付与し、プロセス名／ウィンドウタイトルから自動推論した用語集スコープ（`game:<slug>`, `app:<slug>`）を合流させて `reverie-core` の「今の画面の右下で Alice が何と言っているか教えて」といった空間参照翻訳クエリを 1 API コールで解決する。
- **透過オーバーレイ HUD ＆ 3D アバター共通 SSE バス（`/v1/hud/events`）**:
  - `WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_NOACTIVATE` によるフォーカス非奪取クリックスルー透過 HUD（`Alt+Shift+T` 即時翻訳 / `Alt+Shift+H` 表示切替）と、将来の 3D アバターオーバーレイが同一のローカル SSE ストリーム `/v1/hud/events` を購読する。
  - 各イベントは `{event_id, event_type, source_bbox, gaze_target_xy, region_tag, speaker_label, committed_text, provisional_text, tts_commit_delta, persona_id, emotion_hint}` を標準搭載し、3D キャラの視線誘導（`gaze_target_xy`）と表情遷移（`emotion_hint`）をそのまま駆動できる。

---

## 6. Stage-19 ローカル音声 I/O（STT/TTS）・同時音声通訳 ＆ 50 Hz 3D リップシンクブリッジ（実装完了）

- **マルチティア・オフライン STT（`/v1/voice/stt/transcribe`）＆ 常駐 VAD キャプチャ（`/v1/voice/capture/*`）**:
  - `winmm.dll` マイク入力および WASAPI Loopback（PC 内部通話・配信音声）に対し、`< 0.03 ms/frame` の `FrameVADSegmenter` で発話区間を切り出す（グローバルホットキー `Alt+Shift+V` で開始／停止）。
  - **Tier-1**: `poc/.cache/ov_whisper/` 配置時に OpenVINO GenAI `WhisperPipeline`（NPU/CPU）を自動採用。**Tier-2（OS 標準ゼロ依存フォールバック）**: 常駐ウォーム Windows 11 `System.Speech.Recognition` ワーカー（`en-US` / `ja-JP` 事前ロード・一時 WAV ファイル `0`）でオフライン認識を実行する。
- **超低遅延ウォーム WinRT TTS ＆ 外部音声エンジン連携（`/v1/voice/tts/speak`, `/v1/voice/tts/stop`）**:
  - 音声別 `$script:WinRtSynMap` キャッシュ付き常駐 WinRT `Windows.Media.SpeechSynthesis.SpeechSynthesizer` により、**ウォーム平均 `13〜17 ms`（EN/JA とも `< 200 ms` 目標の 11 倍以上高速・ディスク一時ファイル `0`）** で PCM WAV ストリームを合成する。さらに `VOICEVOX` Engine（`:50021`）や OpenAI 互換 `/v1/audio/speech` へのローカルループバックアダプタと自動 WinRT フォールバックを備える。
  - Barge-In（割り込み停止 `POST /v1/voice/tts/stop` または `Alt+Shift+M` ミュート）により再生中バッファと未再生キューを瞬時にフラッシュする。
- **重複ゼロ同時音声通訳（`POST /v1/voice/duplex_step`）＆ 50 Hz 3D リップシンク波形配信**:
  - 細切れ音声チャンク入力時は `mode="session"` により `provisional_text` 字幕のみを累積更新して発声を待機し、`tts_commit_delta` が確定した瞬間のみ 1 回だけ音声合成を実行する（重複読み上げ `0` 回）。`style_mode="persona_explain"` 指定時は `Slot-A` 相棒口調 ＋ `Slot-B` 翻訳 LoRA ＋ 動的用語集を同時適用してキャラクター音声で解説する。
  - すべての TTS 合成時に `< 1.2 ms` で **`audio_meta`**（`duration_ms`, `voice_lang`, `sample_rate`, `peak_dbfs`, `active_ratio`, 20 ms 窓正規化 **`rms_envelope_50hz`**, 粗視素ピーク **`viseme_peaks`** `A/O/E/M`）を算出し、`/v1/hud/events` の `event_type="tts_speech"` として SSE 配信することで、外部 3D VRM キャラクター等のリアルタイム口パク同期を追加音声解析なしで駆動する。
