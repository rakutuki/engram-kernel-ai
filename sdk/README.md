# `engram-kernel-ai` 外部依存ゼロ・マルチ言語クライアント SDK v1

`engram-kernel-ai`（`v0.15.0+`）のローカル常駐マイクロデーモン（`:18080` / ゲームランチャー専用 `:18088`）へ接続するための、**単一ファイル・外部パッケージ依存ゼロ**の公式クライアント SDK 群です。

## SDK 一覧

| 言語 | ファイル（単一ファイル・コピペ導入可） | 動作要件 | 外部依存 |
| :--- | :--- | :--- | :---: |
| **C# (`.NET 8`)** | [`godot_csharp/EngramKernelClient.cs`](./godot_csharp/EngramKernelClient.cs) | .NET 8 / C# 12 / Godot 4 (.NET) | **0**（`System.Net.Http` + `System.Text.Json`） |
| **Python** | [`python/engram_kernel_client.py`](./python/engram_kernel_client.py) | Python 3.10+ | **0**（標準ライブラリのみ） |
| **TypeScript / JS** | [`typescript/engram_kernel_client.ts`](./typescript/engram_kernel_client.ts) | Node.js 18+/22+, Deno, Bun | **0**（標準 `fetch` + `ReadableStream`） |

## 3 言語共通の対応機能（SDK v1 契約）

1. **起動オーナー確認ハンドシェイク（`--startup-nonce`）**:
   - `:18080`（標準デーモン）および `:18088`（ゲームランチャー隔離ポート）の `/health` から `service_id == "engram-kernel-ai"` と `startup_nonce` を厳密検証。
2. **優先度・NPC 識別ヘッダ（`X-Engram-Priority` / `X-Engram-NPC-ID`）**:
   - `P0`（リアルタイム会話・音声割り込み）/ `P1`（対話）/ `P2`（バックグラウンド）優先度と NPC 識別子を型安全に送信。
3. **`roleplay_world` メタデータ自動抽出**:
   - `[mood]` タグ（`mood_tag` / `beat_mood_tags`）、`dialogue_source`（`bank_direct` / `bank_fallback` / `llm_freeform` / `bypass_route`）、`dialogue_bank_mode`（`auto` / `hybrid_bank_first` / `anchor_only` / `off`）を構造化返却。
4. **50 Hz 口パク＆HUD SSE ストリーム購読（`GET /v1/hud/events`）**:
   - `tts_speech_chunk` の `rms_envelope_50hz`・`viseme_peaks`・`utterance_id` および Track C ジョブカード（`job_accepted` / `job_ready_badge` / `job_completed_card`）をストリーミング購読。
5. **Track C 非同期デュアルブレイン・ジョブチケット（`/v1/jobs/*`）**:
   - ジョブ投入（`< 650 ms` 引き受け相槌）・一覧／進捗照会・キャンセル・Turn-Taking Gate 状態更新・完了通知取得を統一 API で提供。
6. **純粋データ `.aimod` 管理・内省（`/v1/mods/*`）**:
   - `< 5 ms` プロファイル切替・マウント／アンマウント・`/v1/mods/introspect` によるコンポーネント内省に対応。
