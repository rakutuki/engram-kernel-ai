# Stage 36：`engram-kernel-ai` v1.0 正式 ABI / Schema / API フリーズ仕様書

作成日: 2027-01-02  
対象リリース: **`v1.0.0` General Availability（Production-Ready Microkernel Modding AI）**  
契約検証モジュール: [`poc/poc_a_router/abi_v1_contract.py`](../poc/poc_a_router/abi_v1_contract.py)  
前提不変条件: **Layer-0（`poc/ek_core/`）は `v0.2.0` 以降 `0 bytes` 変更のまま完全凍結**

---

## 1. Semantic Versioning（SemVer）長期互換保証ポリシー

`engram-kernel-ai v1.0.0` 以降、`v1.x` 系列（`1.0.0`〜`1.y.z`）では以下の 3 大パブリックインターフェースに対し **後方互換性 100%** および **マイナーバージョン前方寛容性（Forward-Tolerance）** を機械的に保証する。

| インターフェース | 凍結バージョン識別子 | 互換範囲 | 破壊的変更の扱い |
| :--- | :---: | :--- | :--- |
| **1. `.egm` Binary ABI** | `egm_abi_version: "1.0"`（バイナリ値 `abi_version = 1`） | `v0.1`〜`v0.15` 生成済み全 `.egm` と **ビット完全互換** | `v1.x` では一切禁止（ヘッダ・スロットサイズ・ハッシュ規約を不変とする） |
| **2. `.aimod` Container & Manifest Schema** | `aimod_schema_version: "1.0"`（`manifest_version: "1.0"`） | `"0.1"` / `"0.2"` / `"0.3"` / `"1.0"` すべて受理 ＋ `"1.<minor>"` の未知オプションキーを安全無視 | `manifest_version >= "2.0"` のみ明示拒否。実行ファイル・パストラバーサルは全バージョンで 100% 遮断 |
| **3. HTTP / SSE / MCP / 3 言語 SDK API** | `api_version: "1.0"`（`version: "1.0.0"`） | 全 61 エンドポイント・MCP 11 ツール・C#/Python/TS SDK v1 の既存必須入出力キーを不変保証 | 追加フィールドのみ許容。既存必須キー削除・型変更・エンドポイント廃止は `v2.0.0` まで禁止 |

---

## 2. インターフェース 1：`.egm` Binary ABI v1.0 凍結仕様

Layer-0（`poc/ek_core/egm_mmap.py`）が実装する `v0.1` バイナリレイアウトを、**1 ビットの変更もなく正式規格 `.egm` Binary ABI v1.0 として凍結** する。これにより、`v0.1`〜`v0.15` で作成されたすべての `.egm` カートリッジは再コンパイル不要・変換ゼロで `Tier-S`（NPU / CPU）および `Tier-M`（GPU / VRAM-Pinned）上で永久動作する。

### 2.1 バイナリ固定レイアウト（Little-Endian）
- **ヘッダ（固定 `64 bytes`）**: `struct <4sHHBBHQ16sB23x`
  - `magic`: `b"EGM1"`（4B）
  - `abi_version`: `uint16 = 1`（2B — ABI v0.1 / v1.0 ビット共通識別子）
  - `d_engram`: `uint16 = 256`（2B）
  - `num_heads`: `uint8 >= 1`（1B）
  - `quant_type`: `uint8 = 1`（1B — 対称 INT8 量子化）
  - `hook_mask`: `uint16`（2B）
  - `num_slots`: `uint64 >= 1`（8B）
  - `domain_sig`: `bytes[16]`（16B）
  - `hash_algo`: `uint8 in {1, 2}`（1B — `1: XXH3_64`, `2: BLAKE2b_64` フォールバック）
  - 予約領域: `23 bytes`（ゼロパディング）
- **スロット配列（1 スロット固定 `264 bytes`）**: `struct <Iee256b`
  - `verify_tag`: `uint32`（4B — `0` は空スロット）
  - `scale`: `float16`（2B — 有限正数 `> 0.0`）
  - `salience`: `float16`（2B — 有限非負 `>= 0.0`）
  - `payload`: `int8[256]`（256B — 前半 128d 語彙定義・後半 128d 関係予測）
- **厳密ファイルサイズ不変条件**: `file_bytes == 64 + num_slots * 264`
- **トークナイザ非依存 UTF-8 スパン**: 正規化済み UTF-8 テキストの **3 / 6 / 12 文字** ローリングスパンに対する `XXH3_64` ハッシュ。
- **0-ULP Null-Safe ゲート不変条件**: `d_gate = 64` 双線形コサイン Null-Safe ReLU ゲートにおいて、未ヒット（`hit_flag == 0.0`）またはアンマウント／`alpha == 0.0` 時に出力隠れ状態が入力と **IEEE 754 ビット列レベルで 0-ULP 完全一致** すること。

---

## 3. インターフェース 2：`.aimod` Container & Manifest Schema v1.0 凍結仕様

### 3.1 マニフェスト後方互換 ＆ Forward-Tolerant 規約
- **`manifest_version`**:
  - 新規生成（Auto-Forge Studio v3 等）では既定で `"manifest_version": "1.0"` を出力する。
  - 既存資産の `"0.1"` / `"0.2"` / `"0.3"` および省略時は `100%` 無警告で正規受理する。
  - 将来の `v1.x` マイナー改定（例: `"1.1"`, `"1.2"`）は **Forward-Tolerant** として受理し、ランタイム／リンターが未知のオプションキー（例: `future_v1_2_hint` やコンポーネント内の将来拡張フィールド）に遭遇してもクラッシュせず安全に無視してマウントを完了する。
  - メジャーバージョン `"2.0"` 以上または非 SemVer 文字列は安全のため明示エラーとして拒否する。
- **`target_abi.engram_abi`**:
  - `"0.1"` および `"1.0"` の双方を正規受理する（両者は同一の `EGM1` バイナリ ABI を指す）。
- **絶対遮断ルール（Forward-Tolerance より優先するセキュリティ不変条件）**:
  - 拡張子ホワイトリスト外ファイルおよび実行可能バイナリ／スクリプト（`.dll`, `.exe`, `.so`, `.pyd`, `.ps1`, `.bat`, `.py`, `.js`, `.pkl` 等）は **展開前に 100% 遮断（ディスク書込 `0 bytes`）**。
  - パストラバーサル（`..`・絶対パス・NTFS 代替データストリーム `:`・Win32 予約デバイス名）および不正な `.egm` ファイル長は **100% 遮断**。

### 3.2 サポート `mod_kind`（全 4 種・100% 純粋データ）
1. `knowledge`: `l1_engram`（`.egm`）＋ `l2_search`（`.db`）＋ `trigger.vec`
2. `roleplay_world`: `persona_rules.json` ＋ `utterance_bridge.json` ＋ `dialogue_bank.json` ＋ L1/L2 ＋ 任意マルチティア `adapters/<core_family>/`
3. `persona_skill`: Slot-A/B `Sidecar LoRA`（`.safetensors`）＋ `4 KiB` Control Vector
4. `model_roster`: 外部 1 ホップ委任ワーカーカード群（`roster_cards.json`）

---

## 4. インターフェース 3：HTTP / SSE / MCP / 3 言語 SDK API v1.0 凍結仕様

### 4.1 ステータス＆ヘルスバージョン契約（`/health` ＆ `/v1/status`）
すべてのライフサイクル状態（`starting` / `ready` / `error`）において、後方互換を保ったまま以下の 4 識別フィールドを必ず返却する。

```json
{
  "service_id": "engram-kernel-ai",
  "version": "1.0.0",
  "api_version": "1.0",
  "egm_abi_version": "1.0",
  "aimod_schema_version": "1.0",
  "status": "ok",
  "ready": true
}
```

### 4.2 凍結 HTTP / SSE エンドポイント群（全 61 ルート）
- **OpenAI 互換**: `GET /v1/models`, `POST /v1/chat/completions`（`ek_meta` 拡張付き・SSE ストリーミング対応）
- **ヘルス・ステータス**: `GET /health`, `GET /v1/status`
- **Mod 管理**: `POST /v1/mods/mount`, `/unmount`, `/profile`, `/pin`, `/compile`, `/tune`, `/import`, `/lint`, `/shelf/config`, `GET /v1/mods/shelf`, `/introspect`
- **コア・スケジューラ**: `POST /v1/core/switch_profile`, `GET/POST /v1/core/auto_game_config`, `/turbo_config`, `GET /v1/scheduler/status`
- **翻訳・用語集**: `POST /v1/translate`, `GET/POST /v1/translate/session`, `GET /v1/glossary`, `POST /v1/glossary/upsert`, `/delete`, `/export_aimod`
- **空間認識・音声・HUD SSE**: `POST /v1/perception/screen`, `/translate_query`, `GET /v1/perception/windows`, `GET /v1/voice/status`, `POST /v1/voice/capture/start`, `/stop`, `/stt/transcribe`, `/tts/speak`, `/tts/stop`, `/duplex_step`, `/speak_stream`, `GET /v1/hud/events`（SSE）, `/recent`, `POST /v1/hud/publish`, `/clear`
- **Track C 非同期デュアルブレイン**: `GET/POST /v1/jobs`, `GET /v1/jobs/<id>`, `POST /v1/jobs/<id>/cancel`, `GET /v1/jobs/ready_notifications`, `GET/POST /v1/jobs/turn_taking`
- **システム・Studio・Vault・結晶化**: `GET /v1/system/doctor`, `POST /v1/system/doctor/action`, `GET /v1/studio/recipes`, `POST /v1/studio/validate`, `/forge_v3`, `/export_colab_bundle`, `GET/POST /v1/studio/jobs`, `GET /v1/vault/status`, `/topics`, `POST /v1/vault/config`, `/evict`, `/forget`, `/export_aimod`, `GET /v1/crystallized`, `/topics`, `POST /v1/crystallized/delete`, `/export`, `/promote`

### 4.3 凍結 MCP JSON-RPC 2.0 ツール契約（全 11 ツール・`MCP_SERVER_VERSION = "1.0.0"`）
`ek_status`, `ek_ask`, `ek_mount_mod`, `ek_switch_profile`, `ek_compile_mod`, `ek_triage_query`, `ek_submit_job`, `ek_job_status`, `ek_cancel_job`, `ek_ready_notifications`, `ek_introspect_mods`

### 4.4 凍結 3 言語外部依存ゼロ SDK v1 契約
- **C# (`.NET 8`)**: [`sdk/godot_csharp/EngramKernelClient.cs`](../sdk/godot_csharp/EngramKernelClient.cs)（17 非同期パブリックメソッド）
- **Python (stdlib)**: [`sdk/python/engram_kernel_client.py`](../sdk/python/engram_kernel_client.py)（17 パブリックメソッド）
- **TypeScript (`fetch`)**: [`sdk/typescript/engram_kernel_client.ts`](../sdk/typescript/engram_kernel_client.ts)（17 パブリックメソッド）

---

## 5. 機械的破壊変更検知（CI 強制）

`poc/poc_a_router/abi_v1_contract.py` の `run_full_abi_v1_contract_check()` は、`test_stage36_v100_abi_freeze_ekbench400_and_soak.py` および `run_stage36_v100_ga_certification_audit.py` から毎回の統合回帰テストで自動実行され、以下の逸脱を即座に失敗として検出する。

1. `ek_core.egm_mmap` の `HEADER_SIZE` / `SLOT_SIZE` / `D_ENGRAM` 構造体レイアウト変化
2. `ek_daemon.py` からの凍結 HTTP/SSE ルート欠落または `/v1/status` 必須キー欠落
3. `ek_mcp_server.py` の 11 ツール名または必須入力プロパティの破壊的変更
4. C# / Python / TypeScript SDK v1 の必須メソッド欠落
5. `aimod_linter.py` の Forward-Tolerant 動作破壊またはセキュリティ遮断緩和
