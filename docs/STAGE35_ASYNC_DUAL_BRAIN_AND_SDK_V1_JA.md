# Stage 35（`v0.15.0`）：非同期デュアルブレイン Track C（`/v1/jobs/*`）＆ 外部依存ゼロ マルチ言語 SDK v1

作成日: 2027-01-02  
対象バージョン: **`v0.15.0`（Stage 35）**  
関連ロードマップ: [`V1_0_ROADMAP_JA.md`](./V1_0_ROADMAP_JA.md) / [`05_V06_STREAMING_PREEMPTION_AND_ASYNC_DUAL_BRAIN_SPEC.md`](../08_manuals/05_V06_STREAMING_PREEMPTION_AND_ASYNC_DUAL_BRAIN_SPEC.md)  
Layer-0 保護状態: `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`**

---

## 1. 概要と設計目標

Stage 35（`v0.15.0`）では、`v1.0.0` GA へ向けた 3 本目の主要マイルストーンとして、**Track C 非同期デュアルブレイン・ジョブチケット基盤（`/v1/jobs/*` ＋ `/v1/hud/events` ＋ Turn-Taking Gate）**、**外部依存ゼロの単一ファイル 3 言語クライアント SDK v1（C# `.NET 8` / Python / TypeScript）**、および **MCP サーバーのジョブ管理・Mod 内省拡張** を実装・実証した。

### ハード不変条件の遵守
- **Layer-0 絶対凍結**: `poc/ek_core/` への変更 `0 bytes`。
- **外部依存ゼロ・`torch` 非導入**: 新規モジュール `poc/poc_a_router/async_dual_brain_jobs.py` および 3 言語 SDK はすべて標準ライブラリ／標準 API のみで完結し、`poc/poc_a_router/` 内での `torch` インポート `0` 件。
- **1ホップ委任 ＆ `Tier3PIIScrubber` 厳守**: `delegation_depth >= 1` や `parent_job_id` 指定による再帰委任を即時拒否（HTTP `400`）し、全ジョブ入力・出力・HUD 通知を `Tier3PIIScrubber` および `scrub_pii_obj` で二重保護。
- **Loopback 専用 ＆ Cross-Origin `Origin` 403 防御**: 全 `/v1/jobs*` および `/v1/mods/introspect` エンドポイントで `_enforce_loopback()` を強制し、外部オリジンからのブラウザ CSRF を HTTP `403`（`forbidden_cross_origin`）で遮断。

---

## 2. Track C 非同期デュアルブレイン基盤（`poc/poc_a_router/async_dual_brain_jobs.py`）

### 2.1 3 レーン非同期プロトコル
1. **Lane 1 — Fast Reflex Lane（NPU `P0_REALTIME`）**:
   - `classify_async_dual_brain_intent()` による 0-Decode 分類（`< 1 ms`）と `generate_fast_ack()` により、**`< 650 ms`（実測 `< 15 ms`）** で短い引き受け相槌を返却し `job_id` を発行して NPU を即時解放する。
   - `/v1/chat/completions` の Fast-Path 1b（`async_job: true` / `auto_async_triage: true`）および Fast-Path 1c（裏ジョブ実行中の進捗質問「さっきの調査どうなった？」等）により、実行中ジョブを一切停止・待機せず **`0 ms` ブロッキング** で即答する。
2. **Lane 2 — Background Worker Lane（1ホップ非同期ワーカー）**:
   - `BackgroundJobRegistry.select_worker_lane()` が以下の優先順でレーンを自動選択する：
     1. `lan_worker`（`model_roster.aimod` / LAN 上位ワーカー、`max_delegation_tier >= 2`）
     2. `local_igpu`（`AutoGameWatcher` 非ゲーム時のみ。3D ゲーム起動中は `ssd_deep_vault` / `npu_p2_slice` へ自動縮退し専用 GPU 負荷 `0%` を保護）
     3. `ssd_deep_vault`（ゲーム中／オフライン時のローカル Vault 照合）
     4. `npu_p2_slice`（`PreemptibleNPUScheduler` の `P2_BACKGROUND` 空きスライス。`P0_REALTIME` 到着時は `has_p0_waiter()` で協調譲歩し、ブロッキング I/O 中に NPU ミューテックスを保持しない）
3. **Lane 3 — Turn-Taking Gate ＆ HUD 通知（`TurnTakingGate` ＋ `HudEventBus`）**:
   - ジョブ完了時、以下の 3 条件＋無音間隔（`min_silence_gap_sec`）を原子的に検査する：
     - `vad_speaking == False`（ユーザー発話中は `held` 保留＋無音ライトバッジ `job_ready_badge` のみ）
     - `tts_playing == False`（別発話の再生中は `held` 保留）
     - `presence_mode != "strict_silence"`（`strict_silence` 時は音声出力 `0`・HUD 詳細カード `job_completed_card` のみ送出）
   - 条件クリア時に会話の切れ目で相棒口調の完了要約と HUD カードを送出し、`collision_count == 0` を機械保証する。

### 2.2 Daemon Loopback HTTP API（`poc/poc_a_router/ek_daemon.py`）

| メソッド | エンドポイント | 保護 | 役割 |
| :---: | :--- | :---: | :--- |
| `POST` | `/v1/jobs` | Loopback + `Origin` 403 | Track C 非同期ジョブ投入（`202 Accepted`、`job_id`・`ack_text`・`ack_latency_ms`） |
| `GET` | `/v1/jobs` | Loopback + `Origin` 403 | ジョブ一覧・アクティブ数・Turn-Taking Gate 状態取得 |
| `GET` | `/v1/jobs/<job_id>` | Loopback + `Origin` 403 | 個別ジョブの 1 行進捗サマリ（`current_step`）および結果詳細取得 |
| `POST` | `/v1/jobs/<job_id>/cancel` | Loopback + `Origin` 403 | 実行中／待機中ジョブの安全キャンセル |
| `GET` | `/v1/jobs/ready_notifications` | Loopback + `Origin` 403 | Turn-Taking Gate 評価済みの完了通知・保留ジョブ取得 |
| `GET` / `POST` | `/v1/jobs/turn_taking` | Loopback + `Origin` 403 | VAD / TTS / `presence_mode` / `min_silence_gap_sec` 参照・更新＆自動フラッシュ |
| `GET` | `/v1/hud/events` | Loopback + `Origin` 403 | 50 Hz 口パク SSE（`tts_speech_chunk`）および `job_accepted` / `job_ready_badge` / `job_completed_card` 統合 SSE |
| `GET` | `/v1/mods/introspect` | Loopback + `Origin` 403 | 装着・登録・本棚 `.aimod` の PII 安全なコンポーネント構造内省 |

---

## 3. 外部依存ゼロ・マルチ言語クライアント SDK v1（`sdk/`）

3 言語すべてを単一ファイル・外部パッケージ依存ゼロで整備し、同一の `v1` 契約を型安全に提供する。概要は [`sdk/README.md`](../sdk/README.md) を参照。

| 言語 | ファイル | 互換性・特徴 |
| :--- | :--- | :--- |
| **C# (`.NET 8`)** | [`sdk/godot_csharp/EngramKernelClient.cs`](../sdk/godot_csharp/EngramKernelClient.cs) | 既存 Godot 4 向け API（`GetStatusAsync`, 5 引数 `ChatAsync`, `SwitchProfileAsync`, `MountModAsync`, `UnmountModAsync`）を 100% 後方互換維持しつつ、`VerifyStartupNonceAsync`, `ChatAsync(KernelChatOptions)`, `StreamHudEventsAsync`, `/v1/jobs/*`, `IntrospectModsAsync` を追加 |
| **Python** | [`sdk/python/engram_kernel_client.py`](../sdk/python/engram_kernel_client.py) | 標準ライブラリのみ（`urllib`, `http.client`, `dataclasses`）。`EngramPriority`, `verify_startup_nonce`, `roleplay` メタデータ抽出、`stream_hud_events`, `/v1/jobs/*`, `introspect_mods` を提供 |
| **TypeScript / JS** | [`sdk/typescript/engram_kernel_client.ts`](../sdk/typescript/engram_kernel_client.ts) | 標準 `fetch` + `ReadableStream` のみ（Node.js 18+/22+, Deno, Bun 対応）。`AsyncGenerator<HudEvent>` による 50 Hz 口パク SSE および Track C ジョブ管理を提供 |

### 共通対応項目
- `:18080`（標準デーモン）＆ `:18088`（ゲームランチャー隔離ポート）定数と `--startup-nonce` オーナー検証（`service_id == "engram-kernel-ai"`）
- `X-Engram-Priority`（`p0` / `p1` / `p2`）＆ `X-Engram-NPC-ID` ヘッダ送出
- `roleplay_world` 応答メタデータ（`[mood]` タグ抽出・`beat_mood_tags`・`dialogue_source`・`dialogue_bank_mode`・`rp_subroute`）
- `GET /v1/hud/events` からの 50 Hz 口パク（`rms_envelope_50hz`, `viseme_peaks`）＆ Track C ジョブカード SSE 購読
- `/v1/jobs/*` 非同期ジョブ投入・進捗照会・キャンセル・Turn-Taking Gate 制御・完了待機

---

## 4. MCP サーバー拡張（`poc/poc_a_router/ek_mcp_server.py`）

既存 6 ツールを維持しつつ、以下の **5 ツール** を追加（計 **11 ツール**、全ツール `additionalProperties: False`、`InProcessMcpBackend` および `DaemonHttpMcpBackend` 両対応）：

1. `ek_submit_job` — Track C 非同期ジョブ投入（1ホップ・PII マスク保護付き）
2. `ek_job_status` — 個別 `job_id` 照会またはジョブ一覧＋Turn-Taking Gate 状態取得
3. `ek_cancel_job` — ジョブの安全キャンセル（存在しない ID は `isError: true` で安全返却）
4. `ek_ready_notifications` — Turn-Taking Gate 評価済みの完了通知取得（`presence_mode` 切替可）
5. `ek_introspect_mods` — 登録・装着・本棚 `.aimod` の PII 安全なコンポーネント構造内省

---

## 5. 検証スイート ＆ 回帰結果

`poc/scripts/run_all_regressions.py` へ以下 2 スイートを追加登録（全 57 スイート構成）：

- **`[54]` [`poc/tests/test_stage35_async_dual_brain_and_sdk_v1.py`](../poc/tests/test_stage35_async_dual_brain_and_sdk_v1.py)**（10 テスト全 PASS）：
  - Track C `< 650 ms` 引き受け相槌・裏ジョブ並列中の進捗質問＆通常チャット `0 ms` ブロッキング検証
  - ワーカーレーン優先順位・ゲーム中 iGPU 自動縮退・`P2_BACKGROUND` プリエンプション譲歩（`600 ms` 持続 P0 ガード下で強行突入 `0`）検証
  - Turn-Taking Gate（VAD 発話中保留・TTS 再生中保留・複数完了ジョブの 1 サイクル最大 1 発話制御・保留キャンセル時幽霊発話 `0`・`strict_silence` 音声 `0`・自然切れ目解放・衝突 `0` 件）
  - 1ホップ再帰委任拒否（`delegation_depth != 0` / `parent_job_id`）・`Tier3PIIScrubber`＋`scrub_pii_obj` 多層マスク（`query` / `title` / `metadata` / `update_job_progress` / 例外 / HUD / `introspect_mods`）・Loopback ＋ Cross-Origin `Origin` 403 防御（`/v1/jobs*`, `/v1/mods/introspect`, `/v1/chat/completions` Track C Fast-Path）・`min_silence_gap_sec` の `NaN`/`Infinity` 拒否
  - MCP 11 ツール（NDJSON + Content-Length `lsp` 両フレーミング、`InProcessMcpBackend` + 実 HTTP `DaemonHttpMcpBackend`、`JobCapacityError` 429 統一契約）
  - **実 HTTP 3 言語 SDK E2E**: Python 3.13 + TypeScript（Node.js 22 `--experimental-strip-types`）+ C#（`.NET 8` `dotnet run`）のすべてで実デーモン疎通・`--startup-nonce`・`roleplay_world` メタデータ・50 Hz 口パク SSE・`/v1/jobs/*`・不正 `job_id` 検証を実施
  - ハード不変条件（Layer-0 `0 bytes`、`torch` 非導入、`ui_cockpit.html` `< 122,880 B`、公開衛生ゼロ違反）
- **`[55]` [`poc/poc_a_router/run_stage35_async_dual_brain_audit.py`](../poc/poc_a_router/run_stage35_async_dual_brain_audit.py) `--self-check`**：
  - 高速決定論監査（`ack_ms < 20 ms`、`turn_taking_collisions == 0`、`mcp_tools == 11`、3 言語 SDK 検証 PASS）。
- **クロスモデル監査**: `Gemini Carbon (High)` による 2 段階セキュリティ・並行性・SDK 契約監査を実施し、Round-1 全指摘（P1×5・P2×4・P3×3）解消後に Round-2 **`VERDICT: PASS`**（残存欠陥 0 件）を確認済み。
