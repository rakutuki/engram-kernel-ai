# Stage 34（`v0.14.0`）：Turnkey `.aimod` Auto-Forge Studio v3 ＆ 8 ゲート検疫リンター仕様書

作成日: 2027-01-01  
対象バージョン: `v0.14.0`（Stage 34）  
関連ロードマップ: [`docs/V1_0_ROADMAP_JA.md`](./V1_0_ROADMAP_JA.md) §2 / §3.2  
Layer-0 保護状態: `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`**（完全不変）

---

## 1. 概要と目的

Stage 34 では、クリエイター・アプリ開発者・エンドユーザーが JSON スキーマやバイナリ仕様を手作業で編集することなく、**100% 純粋データ・ゼロ PII・ゼロ簡体字・0-ULP 非干渉保証の `.aimod` カートリッジ** を再現性よく製造・検疫・再配布できるターンキー制作基盤 **Auto-Forge Studio v3** と **8 ゲート決定論リンター（`ek_cli.py lint-mod`）** を構築した。

---

## 2. 8 ゲート決定論的 `.aimod` 検疫リンター（`poc/poc_a_router/aimod_linter.py`）

ディレクトリ（`*.aimod/`）および配布用アーカイブ（`*.aimod.zip`）の双方をワンコマンド（`ek_cli.py lint-mod <target> [--json] [--strict]`）および HTTP API（`POST /v1/mods/lint`）で機械判定し、署名用 **SHA-256 マニフェスト**（ファイル別ハッシュ＋決定論 `cartridge_sha256`＋ZIP 時 `archive_sha256`）を出力する。ランタイム `torch` 依存ゼロ。

| Gate | 識別子 | 検査内容・合格条件 |
| :---: | :--- | :--- |
| **1** | `pure_data_quarantine` | 拡張子ホワイトリスト（`.safetensors`, `.egm`, `.db`, `.sqlite`, `.json`, `.vec`）厳守、実行可能バイナリ／スクリプト／pickle `0` 件、SQLite `-wal`/`-shm`/`-journal` `0` 件、シンボリックリンク `0` 件、`.aimod.zip` 展開前の Zip-Slip・ZIP bomb（圧縮 `<= 64 MiB` / 展開 `<= 128 MiB`）0-byte 遮断、`AimodLoader.verify_pure_data_safety()` 通過 |
| **2** | `egm_binary_abi` | 64B `EGM1` ヘッダ（`abi_version==1`, `d_engram==256`, `quant_type==1`, `hash_algo in (1,2)`）、ファイル長 `== 64 + num_slots * 264` 完全一致、全有効スロットの有限 `scale > 0` / `salience >= 0`、および `trigger.vec`（258B）整合 |
| **3** | `json_schema_integrity` | `manifest.json`（`mod_id` 検証・`components` 非脱出パス実在）、`persona_rules.json`（PersonaBridge 2.0 正規表現コンパイル・`character_overrides`・`story_locks`・`route_markers`・ルート直下 mtime キャッシュ配置推奨）、`utterance_bridge.json`、`dialogue_bank.json`、`roster_cards.json`、`adapter_config.json`、`voice_contract.json` の厳密スキーマ検証 |
| **4** | `placeholder_hygiene` | 未展開プレースホルダ（未知 `{slot}`, 不対 `{`/`}`, `{{...}}`, `%s`/`%d`, `${...}`, `<<...>>`, `TODO`/`TBD`/`FIXME`, 未許可 `[TAG]`, `fallback_contextual` 内の `{...}`）`0` 件。ランタイム動的スロット（`first_person`, `second_person`, 戦歴統計スロット、宣言済み `stat_patterns` キー、および `utterance_bridge` の名前付きキャプチャグループ）のみ許可 |
| **5** | `cjk_purity` | `poc_a_router.cjk_purity_gate.audit_cjk_purity()` による全 JSON テキスト値および L2 SQLite チャンクの簡体字中国語混入 `0` 件 |
| **6** | `pii_and_leak_quarantine` | RFC1918 プライベート LAN IP・Tailscale CGNAT IP・OS ユーザー絶対パス（`C:\Users\...`, `/home/...`, `/Users/...`）・秘密鍵／API トークン・実メールアドレス混入 `0` 件（`model_roster` のローカル `127.0.0.1` / `localhost` は許可） |
| **7** | `l2_self_recall` | L2 SQLite の `PRAGMA integrity_check == "ok"`、非 WAL（`journal_mode=delete`）、および均等サンプル自己プローブによる `SlimHybridDB.search_hybrid(..., top_k=5)` Recall **`>= 90%`**（`--min-l2-recall` で調整可） |
| **8** | `zero_ulp_phase_gate_and_adapters` | `.egm` の `EgmMultiModBlender` Null-Safe `zero_flag=True` ＆ `alpha=0.0` `0-ULP` 非干渉、全 `adapters/<family>/*.safetensors` の NaN/Inf `0` 件、`CoreProfileSpec`（`balanced`, `ultra-slim`, `tier-m-4b`, `tier-m-8b`）GQA 幾何形状整合、および `alpha=0.0` `0-ULP` 非干渉検証 |

---

## 3. 4 種カートリッジ統合 Auto-Forge Studio v3（`poc/scripts/studio_v3_forge.py`）

すべてのパック生成完了時に 8 ゲート `lint_aimod` を自動実行し、不合格品の出力を機械的に遮断する。

1. **`knowledge` パック（`forge_knowledge_pack` / `ek_cli.py studio forge-knowledge`）**:
   - Python 標準ライブラリ `ast` によるクラス／関数単位の意味分割＋Markdown 見出し分割＋TS/JS/C#/Go/Rust 構造分割チャンカーを内蔵。
   - 完全オフライン決定論モード（`< 1 s`）および任意の OpenAI 互換 `/v1/chat/completions` 教師サーバー＋原子的 JSONL チェックポイント再開（`--checkpoint-jsonl`）に対応。
2. **`roleplay_world` パック（`forge_roleplay_world_pack` / `ek_cli.py studio forge-roleplay`）**:
   - 世界観 Markdown/テキスト＋キャラクター定義シート（CSV / JSON）＋任意の `world_spec.json`（`domain_focus_keywords`, `mechanics_meta_keywords`, `stat_patterns`, `story_locks`）から以下を一気通貫で自動鍛造：
     - ルート直下 `persona_rules.json`（PersonaBridge 2.0 準拠・mtime キャッシュ最適化）
     - `utterance_bridge.json`（`exact` 対訳のスロット事前展開保証＋名前付きキャプチャ検証済み `templates`）
     - `dialogue_bank.json`（Stage 1/2/3 対応・`priority >= 15` 動的戦歴スロットトピック・Tier-M `anchor_only` 用スロット無しスタイルアンカー行・`{...}` ゼロ `fallback_contextual`）
     - `memory/knowledge.egm` ＋ `memory/docs.db`（`journal_mode=DELETE` 確定済み）
     - オプション `--with-lora`（`--include-tier-m` 対応）による Exact-INT4 マルチティア `Sidecar LoRA` 同梱
3. **`persona_skill` パック（`forge_persona_skill_pack` / `ek_cli.py studio build` 後方互換維持）**:
   - 既存 `scripts/mod_studio.py`（Dual-Core + opt-in Tier-M）へ委譲し、8 ゲート `lint_aimod` 検証および任意 `.aimod.zip` パッケージングを統合。
4. **`model_roster` パック（`forge_model_roster_pack` / `ek_cli.py studio forge-roster`）**:
   - ワーカー定義 JSON / CSV から `roster_aimod.build_model_roster_aimod` 経由で純粋データ委任カードカートリッジを生成し、8 ゲート `lint_aimod` を通して出荷。

---

## 4. 統合オーバーレイ結晶化昇格（`poc/poc_a_router/crystallized_promoter.py`）

`99_user_crystallized.aimod` に蓄積された 3 系統の知識（Deep Vault `vault_chunk_meta` チャンク・`verified_delegations`・汎用 `chunks`）を統合トピック一覧化（`list_promotable_topics`）し、トピック選択 → `Tier3PIIScrubber` 再検疫 → `CJKPurityGate` → `compile_aimod_fast` + SQLite `DELETE` 化 → **8 ゲート `lint_aimod` 強制通過** → 独立 `.aimod` / `.aimod.zip` 出力＆本棚登録まで 1 ステップで昇格する（`promote_crystallized_to_aimod`）。

---

## 5. CLI・Daemon HTTP API・Cockpit UI 導線

- **CLI（`poc/ek_cli.py`）**:
  - `ek_cli.py lint-mod <target> [--json] [--strict] [--min-l2-recall 0.90]`
  - `ek_cli.py studio forge-knowledge ...`（`EK_TEACHER_API_KEY` 環境変数対応）
  - `ek_cli.py studio forge-roleplay ...`
  - `ek_cli.py studio forge-persona ...`
  - `ek_cli.py studio forge-roster ...`
  - `ek_cli.py studio promote ...`
  - ※既存の `ek_cli.py studio build` は 100% 後方互換を維持。全鍛造・昇格コマンドは同一親ディレクトリ配下での原子的ステージング＋8 ゲート `lint-mod` 通過後のみ出力先へ公開する。
- **Daemon Loopback-Only API（`poc/poc_a_router/ek_daemon.py`）**:
  - `POST /v1/mods/lint`
  - `GET  /v1/crystallized/topics`
  - `POST /v1/crystallized/promote`
  - `POST /v1/studio/forge_v3`（直列化ロック＋Cross-Origin `Origin` ヘッダ 403 防御付き）
- **Cockpit UI（`poc/poc_a_router/ui_cockpit.html`）**:
  - オーバーレイ昇格ボタン（`🚀 8-Gate 昇格 (.zip)` → `/v1/crystallized/promote`）および `🛡️ 8-Gate Lint` ボタン（`/v1/mods/lint`）を追加。ファイルサイズは `115,572 B`（`< 122,880 B` 予算内・外部 CDN 0・PII 0）。

---

## 6. 検証スイート

- [`poc/tests/test_stage34_studio_v3_and_lint_mod.py`](../poc/tests/test_stage34_studio_v3_and_lint_mod.py)（Suite #52）: 全 8 ゲート異常系・4 種カートリッジ自動鍛造・100% IP 中立第三者原稿からの `roleplay_world` 自動鍛造＋実 `RoleplayWorldEngine`（Tier-S 動的スロット展開・Story-Lock ガード・Tier-M `anchor_only` 自動昇格）E2E・統合オーバーレイ昇格・CLI・ハード不変条件検証。
- [`poc/poc_a_router/run_stage34_studio_v3_e2e_audit.py`](../poc/poc_a_router/run_stage34_studio_v3_e2e_audit.py)（Suite #53 `--self-check`）: Studio v3＋8 ゲート Linter＋`ResidentKernelRuntime` 新規 4 API 統合セルフチェック。
