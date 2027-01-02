# `engram-kernel-ai` v1.0 GA ハンドブック ＆ ABI/API 長期互換リファレンス（日本語 / English）

[日本語セクション](#日本語ガイド--v10-ga-ハンドブック) | [English Section](#english-guide--v10-ga-handbook)

対象バージョン: **`v1.0.0` General Availability**  
正式仕様書: [`docs/STAGE36_V1_0_ABI_AND_API_FREEZE_SPEC_JA.md`](../docs/STAGE36_V1_0_ABI_AND_API_FREEZE_SPEC_JA.md) / [`poc/poc_a_router/abi_v1_contract.py`](../poc/poc_a_router/abi_v1_contract.py)

---

## 日本語ガイド — v1.0 GA ハンドブック

### 1. v1.0.0 が約束する 3 大長期互換保証（Semantic Versioning）

`engram-kernel-ai v1.0.0` は、`v1.x` 系列（`1.0.0`〜`1.y.z`）を通じて以下の 3 インターフェースの破壊的変更を機械的に禁止します。

1. **`.egm` Binary ABI v1.0（`v0.1`〜`v0.15` とビット完全互換）**
   - `64B` `EGM1` ヘッダ ＋ `264B` スロット（`uint32 verify_tag`, `fp16 scale`, `fp16 salience`, `int8[256]`）、UTF-8 `3/6/12` 文字 `XXH3_64`、および `d_gate=64` 双線形コサイン Null-Safe `0-ULP` ゲートをそのまま凍結しました。
   - **既存の `.egm` / `.aimod` は再コンパイル不要・SHA-256 無変更のまま**、`Tier-S`（NPU / CPU）でも `Tier-M`（GPU / VRAM-Pinned）でもそのまま動作します。
2. **`.aimod` Container & Manifest Schema v1.0（Forward-Tolerant ローダー保証）**
   - `manifest_version` は `"0.1"` / `"0.2"` / `"0.3"` / `"1.0"` をすべて正規受理します。
   - 将来の `v1.x` マイナー改定（例: `"1.2"`）で未知のオプションキー（例: `future_v1_2_hint`）が追加されても、クラッシュせず安全に無視してマウントします。
   - セキュリティ不変条件は常に最優先され、実行可能ファイル／スクリプト（`.dll`, `.exe`, `.so`, `.pyd`, `.ps1`, `.bat`, `.py`, `.js`, `.pkl` 等）やパストラバーサルは展開前に 100% 遮断されます。
3. **HTTP / SSE / MCP / 3 言語 SDK API v1.0**
   - `/health` と `/v1/status` はすべての状態で `version: "1.0.0"`, `api_version: "1.0"`, `egm_abi_version: "1.0"`, `aimod_schema_version: "1.0"` を返却します。
   - OpenAI 互換（`/v1/chat/completions`, `/v1/models`）、Mod 管理（`/v1/mods/*`）、コア制御（`/v1/core/*`）、翻訳・用語集（`/v1/translate*`, `/v1/glossary*`）、空間認識・音声・HUD SSE（`/v1/perception/*`, `/v1/voice/*`, `/v1/hud/events`）、Track C 非同期ジョブ（`/v1/jobs/*`）、Studio/Vault/結晶化 API、MCP 全 11 ツール、および外部依存ゼロ C# / Python / TypeScript SDK v1 の既存必須キーを凍結しています。

### 2. Mod 制作者向けクイックワークフロー（Studio v3 ＆ 8 ゲート `lint-mod`）

```powershell
# 1. 知識パックのターンキー生成（v1.0 スキーマ自動付与＋8ゲート検証）
poc\.venv\Scripts\python.exe poc\ek_cli.py studio-forge knowledge --mod-id my.domain.pack --inputs docs/ --out my_domain.aimod --export-zip

# 2. ロールプレイ世界観パックのターンキー生成
poc\.venv\Scripts\python.exe poc\ek_cli.py studio-forge roleplay --mod-id my.world.rp --lore world.md --characters chars.csv --out my_world.aimod

# 3. 配布前の 8 ゲート静的検疫・SHA-256 署名マニフェスト発行
poc\.venv\Scripts\python.exe poc\ek_cli.py lint-mod my_domain.aimod.zip --json
```

### 3. アプリ／ゲーム開発者向け 3 言語 SDK v1 クイックリファレンス

| 言語 | ファイルパス | 外部依存 | 主な機能 |
| :--- | :--- | :---: | :--- |
| **C# (`.NET 8`)** | [`sdk/godot_csharp/EngramKernelClient.cs`](../sdk/godot_csharp/EngramKernelClient.cs) | `0`（標準 BCL のみ） | 非同期チャット・`--startup-nonce` 検証・`< 5 ms` Mod 切替・Track C `/v1/jobs`・50 Hz HUD SSE |
| **Python (3.11+)** | [`sdk/python/engram_kernel_client.py`](../sdk/python/engram_kernel_client.py) | `0`（stdlib のみ） | 同等 17 メソッド＋`[mood]` 抽出＋Turn-Taking Gate 制御 |
| **TypeScript** | [`sdk/typescript/engram_kernel_client.ts`](../sdk/typescript/engram_kernel_client.ts) | `0`（標準 `fetch` のみ） | 同等 17 メソッド＋SSE ストリーム購読＋型安全レスポンス |

### 4. 認定ベンチマーク ＆ 長時間耐久監査コマンド

```powershell
# EK-Bench-v1.0（全 400 シナリオ・7 軸）高速 CI 検証
poc\.venv\Scripts\python.exe poc\bench\ek_bench_v100.py --self-check

# EK-Bench-v1.0 実機シリコン認定（NPU Tier-S + GPU Tier-M）
poc\.venv\Scripts\python.exe poc\bench\ek_bench_v100.py --mode live

# 10,000 ターン連続耐久ソーク ＆ Win32 リークゼロ監査
poc\.venv\Scripts\python.exe poc\poc_a_router\soak_auditor.py --turns 10000

# 全 60 回帰スイート＋Layer-0 凍結一括検証
poc\.venv\Scripts\python.exe poc\scripts\run_all_regressions.py
```

---

## English Guide — v1.0 GA Handbook

### 1. Three Frozen `v1.0` Public Interfaces (SemVer Guarantee)

Across the entire `v1.x` release line (`1.0.0` through `1.y.z`), `engram-kernel-ai` mechanically enforces backward compatibility and minor forward-tolerance via [`poc/poc_a_router/abi_v1_contract.py`](../poc/poc_a_router/abi_v1_contract.py) while keeping Layer-0 (`poc/ek_core/`) strictly frozen (`0 bytes` diff since `v0.2.0`):

1. **`.egm` Binary ABI v1.0 (Bit-Exact with `v0.1`–`v0.15`)**:
   - Fixed `64 B` `EGM1` header (`abi_version = 1`, `d_engram = 256`, `quant_type = 1`, `hash_algo in {1, 2}`) + `264 B` slots (`uint32 verify_tag`, `fp16 scale`, `fp16 salience`, `int8[256]`), tokenizer-agnostic UTF-8 `3/6/12`-char `XXH3_64` spans, and `d_gate = 64` Null-Safe `0-ULP` bilinear cosine pass-through.
   - All existing `.egm` / `.aimod` cartridges run unmodified across `Tier-S` (NPU / CPU) and `Tier-M` (GPU / VRAM-Pinned) with zero recompilation.
2. **`.aimod` Container & Manifest Schema v1.0 (Forward-Tolerant Loader)**:
   - Accepts `manifest_version` `"0.1"` / `"0.2"` / `"0.3"` / `"1.0"` and `target_abi.engram_abi` `"0.1"` / `"1.0"`.
   - Future `1.<minor>` manifests carrying unknown optional keys (such as `future_v1_2_hint`) mount cleanly without crashing, whereas major versions `>= 2.0`, path traversal, malformed binary sizes, and any executable/script extensions (`.dll`, `.exe`, `.so`, `.pyd`, `.ps1`, `.bat`, `.py`, `.js`, `.pkl`) are rejected 100% prior to extraction.
3. **HTTP / SSE / MCP / 3-Language SDK API v1.0**:
   - `/health` and `/v1/status` always publish `version: "1.0.0"`, `api_version: "1.0"`, `egm_abi_version: "1.0"`, and `aimod_schema_version: "1.0"`.
   - All 61 HTTP/SSE endpoints (OpenAI-compatible `/v1/chat/completions`, `/v1/models`, `/v1/mods/*`, `/v1/core/*`, `/v1/translate*`, `/v1/perception/*`, `/v1/voice/*`, `/v1/hud/events`, `/v1/scheduler/status`, `/v1/jobs/*`, `/v1/system/doctor`, `/v1/studio/*`, `/v1/glossary*`, `/v1/vault/*`, `/v1/crystallized*`), all 11 MCP JSON-RPC 2.0 tools (`MCP_SERVER_VERSION = "1.0.0"`), and all 17 symmetric methods across the zero-dependency C# (`.NET 8`), Python, and TypeScript v1 SDKs are mechanically verified against breaking changes on every CI run.

### 2. Recommended Authoring & Integration Commands

- **Forge & Lint**: Use `poc\ek_cli.py studio-forge ...` followed by `poc\ek_cli.py lint-mod <cartridge> --json` to validate all 8 release gates (pure-data quarantine, EGM ABI, JSON schema, placeholder hygiene, CJK purity, zero PII, L2 self-recall `>= 90%`, and `0-ULP` phase gate) and obtain a SHA-256 manifest.
- **Zero-Dependency SDKs**: Drop in a single file from [`sdk/godot_csharp/EngramKernelClient.cs`](../sdk/godot_csharp/EngramKernelClient.cs), [`sdk/python/engram_kernel_client.py`](../sdk/python/engram_kernel_client.py), or [`sdk/typescript/engram_kernel_client.ts`](../sdk/typescript/engram_kernel_client.ts) for non-blocking chat, `--startup-nonce` ownership checks, `< 5 ms` profile/mod swaps, 50 Hz lip-sync SSE streaming, and Track C async dual-brain jobs (`/v1/jobs/*`).
- **Verification**: Run `poc\bench\ek_bench_v100.py --self-check` (400 scenarios across 7 axes), `poc\poc_a_router\soak_auditor.py --turns 10000` (continuous leak audit), and `poc\scripts\run_all_regressions.py` (all 60 regression suites + Layer-0 freeze check).
