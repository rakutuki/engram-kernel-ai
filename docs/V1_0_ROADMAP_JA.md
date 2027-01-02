# `engram-kernel-ai` v1.0 リリースロードマップ ＆ ABI フリーズ設計書

作成日: 2027-01-01  
対象ベースライン: `v0.12.2` Public Beta（Stage-32.1 完了・全 46 メイン回帰スイート PASS）  
目標マイルストーン: **`v1.0.0` General Availability（Production-Ready Microkernel Modding AI）**  
関連基本仕様: [`00_VISION_AND_ARCHITECTURE.md`](../00_vision/00_VISION_AND_ARCHITECTURE.md) / [`01_DESIGN_ROADMAP.md`](../00_vision/01_DESIGN_ROADMAP.md) / [`02_SCALING_TIERS_AND_HARDWARE_HAL.md`](../00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md) / [`RESEARCH_CHRONOLOGY_JA.md`](./RESEARCH_CHRONOLOGY_JA.md)

---

## 1. エグゼクティブサマリー：`v0.12.2` の現在地と `v1.0.0` の定義

### 1.1 `v0.12.2`（Stage 1〜32.1）で実証完了した基盤
`engram-kernel-ai` は初期設計（`v0.1` Design Freeze）から `v0.12.2` までの 32 ステージを通じて、**Layer-0 組み込み最小コア（`poc/ek_core/`）を `v0.2.0` 以降 1 バイトも変更せず（差分 `0 bytes`）**、以下のマイクロカーネル AI 基盤を実機シリコン（48 TOPS NPU / iGPU / マルチコア CPU / オンデマンド SSD Deep Vault）上で実証した。

- **`Tier-S` 常駐推論とハードウェア自動縮退**: 52K 語彙スライス＆0-Decode Triage 融合デュアルコア（`balanced` 28L `1.52B` `< 2.0 GB` WS ／ `ultra-slim` 24L `1.16B` `~1.70 GB` WS・`~39.4–44.5 tok/s`）、`0.013 ms` ゼロ再コンパイル 2-Slot `Sidecar LoRA`、`NPU → GPU → CPU` 自動解決、および 3D アプリと専用 VRAM `0 MB` で共存する `--game-safe` モード。
- **純粋データ `.aimod` による知識・エージェント・世界観の着脱**:
  - **知識結晶化**: `2.86 MB` 事前結晶化 `.aimod` による純 NPU 単体専門応答 **`87.5% (21/24)`**（未収録架空規格の幻覚防止 `100%`、本棚自動召還 `0.58 ms`）および待機 RAM **`0.0 MB`** のオンデマンド SSD Deep Vault 自動結晶化。
  - **1次受けエージェント**: `local_first` 2段階ツール安全ガードと `model_roster.aimod` 動的振り分けによる実機 NPU 6軸監査 **`100.0% (36/36)`**（上位モデル呼出 **`-77.8%`**、引数捏造・未確認破壊操作・オフライン推測誤答すべて `0`）。
  - **汎用ロールプレイ世界観エンジン（`mod_kind: "roleplay_world"`）**: 100% IP 中立・データ駆動の `PersonaBridge`（35K文字 `< 1.5 ms`）、`UtteranceBridge`（`< 0.2 ms`）、5 サブルート自動分岐、およびコア規模に応じて `<= 2B` 即答（平均 **`11〜14 ms`**）と `>= 3B` 自由生成アンカーを自動切替する階層適応型 `DialogueBank` ＋ 専門質問 L2 確定知識 5 口調適応合成。
- **感覚器 I/O ＆ ネイティブ UX**: `0%`-GPU 空間画面 OCR（`55.0 ms`）＋透過 HUD、文単位ストリーミング TTS（初回発話 **`3.39×` 高速**）＋ 50 Hz 口パク SSE バス、単一 NPU `P2 → P0` 1 トークン境界プリエンプション（**`41.88 ms`**）、ゼロ依存 Win32 トレイ＆ネイティブ `tkinter` 管理画面／ゲームランチャー。

### 1.2 `v1.0.0`（Production-Ready Microkernel Modding AI）が意味するもの
`v0.12.2` が「`Tier-S`（1.16B〜1.52B）を中心とする機能実証と実戦 Public Beta の完成」であるのに対し、**`v1.0.0` は「サードパーティの Mod 制作者・アプリ／ゲーム開発者・エンドユーザーが、将来の破壊的変更を恐れず `.aimod` 資産と連携アプリを本番構築・配布できる長期安定基盤（ABI/API Freeze & Cross-Tier GA）」** と定義する。

`v0.12.2` から `v1.0.0` へ到達するために埋めるべき残余ギャップは以下の **4 領域** に集約される。

1. **上位エンジン階層（`Tier-M: 4B–8B GPU`）の実機パリティと VRAM 直結 Engram**: [`02_SCALING_TIERS_AND_HARDWARE_HAL.md`](../00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md) で設計した `Tier-M` 公式コアプロファイルと `pin_engram_to_device()` 高速パスを実装し、同一 `.aimod` が `Tier-S`（NPU `hybrid_bank_first`）から `Tier-M`（dGPU `anchor_only` ＋ 16K 窓 ＋ 並列バッチ）へ無変換でスケールすることを完全実証する。
2. **クリエイター向けターンキー `.aimod` Auto-Forge Studio v3 ＆ 品質リンター**: 手動 JSON 編集を不要にし、Markdown / CSV / 対話仕様と任意の OpenAI 互換 `/v1` 教師エンドポイントから `knowledge` および `roleplay_world` カートリッジを一気通貫で生成・静的検疫・品質監査（`lint-mod`）できる制作ツールチェーンを完成させる。
3. **`reverie-core` 非同期デュアルブレイン（Track C）完結 ＆ マルチ言語 SDK v1**: [`05_V06_STREAMING_PREEMPTION_AND_ASYNC_DUAL_BRAIN_SPEC.md`](../08_manuals/05_V06_STREAMING_PREEMPTION_AND_ASYNC_DUAL_BRAIN_SPEC.md) の未実装残課題である Track C（NPU 即時相槌 × 裏ワーカー非同期ジョブ＆会話切れ目完了コールバック）を完結させ、C#（`.NET 8`）・Python・TypeScript クライアント SDK を `v1.0` API 契約へ揃える。
4. **`.egm` / `.aimod` / HTTP API `v1.0` 正式フリーズ・400問統合認定 `EK-Bench-v1.0` ＆ 長時間耐久監査**: バイナリ ABI と JSON Schema の後方互換保証を確定し、連続耐久ソークテストと署名付き配布パッケージを整備する。

---

## 2. `v0.12.2` → `v1.0.0` 段階的マイルストーン全体像

```mermaid
flowchart LR
    V012["v0.12.2 Baseline (Stage 32.1: 46 Suites)"] --> V013["v0.13.0 (Stage 33): Tier-M 4B-8B GPU Parity"]
    V013 --> V014["v0.14.0 (Stage 34): Turnkey .aimod Studio v3 & Linter"]
    V014 --> V015["v0.15.0 (Stage 35): Async Dual-Brain & SDK v1"]
    V015 --> V100["v1.0.0 GA (Stage 36): ABI/API Freeze & EK-Bench-v1.0"]
```

| バージョン | Stage | テーマ | 主な成果物（すべて `poc/ek_core/` 変更 `0 bytes`） | 主要検証ゲート |
| :--- | :---: | :--- | :--- | :--- |
| **`v0.12.x`** | Stage 32.x | フィールド安定化保守 | 既存 `Tier-S` ランタイム・`dialogue_bank` / `persona_rules` の後方互換バグ修正と統合回帰基盤の維持 | 既存 `46/46` メインスイート 100% 維持 |
| **`v0.13.0`** | **Stage 33**（✅ 完了） | **`Tier-M` (`4B–8B` GPU) パリティ ＆ VRAM 直結 Engram** | 公式 `Tier-M` OpenVINO/GPU プロファイル（16K窓・0-Decode Triage 整合）、GPU デバイス常駐 `.egm` Gather＋動的バッチ並列 NPC 推論、マルチティア `adapters/<core_family>/` 同時鍛造（[`STAGE33_TIER_M_ARCHITECTURE_JA.md`](./STAGE33_TIER_M_ARCHITECTURE_JA.md)） | SHA-256 完全同一 `.aimod` で `Tier-S` NPU ⇄ `Tier-M` GPU 無変換動作（Arc 140V 実機実証・全 Stage 33 回帰 PASS） |
| **`v0.14.0`** | **Stage 34**（✅ 完了） | **Turnkey `.aimod` Auto-Forge Studio v3 ＆ Linter** | `knowledge` / `roleplay_world` / `persona_skill` / `model_roster` 統合鍛造 CLI & API Studio v3、8ゲート静的検疫・自己プローブ監査 `ek_cli.py lint-mod`、`99_user_crystallized` 統合切り出し昇格 API/UI（[`STAGE34_STUDIO_V3_AND_LINTER_JA.md`](./STAGE34_STUDIO_V3_AND_LINTER_JA.md)） | 第三者 IP 中立原稿からの `roleplay_world` 自動鍛造 E2E（未展開スロット `0`・簡体字 `0`・L2 事実再現 `>= 90%`・8/8 `lint-mod` PASS・全 Stage 34 回帰 PASS） |
| **`v0.15.0`** | **Stage 35**（✅ 完了） | **非同期デュアルブレイン（Track C）＆ SDK v1** | `/v1/jobs/*` 非同期ジョブチケット＋進捗照会コンテキスト＋会話切れ目 Turn-Taking Gate（`reverie-core` Track C 完結）、ゼロ依存 C# / Python / TypeScript SDK v1、MCP ジョブ＆Mod 内省 5 ツール拡張（[`STAGE35_ASYNC_DUAL_BRAIN_AND_SDK_V1_JA.md`](./STAGE35_ASYNC_DUAL_BRAIN_AND_SDK_V1_JA.md)） | `< 650 ms` 引き受け相槌 → 裏ジョブ並列実行中の雑談・進捗即答（ブロッキング `0 ms`）→ 無音切れ目完了報告の衝突 `0` 件・3 言語 SDK 実 HTTP E2E PASS |
| **`v1.0.0`** | **Stage 36**（✅ 完了） | **ABI/API `v1.0` Freeze ＆ GA 出荷認定** | `.egm` ABI v1.0 / `.aimod` Schema v1.0 / HTTP・SSE・MCP API v1.0 凍結契約（[`abi_v1_contract.py`](../poc/poc_a_router/abi_v1_contract.py) / [`STAGE36_V1_0_ABI_AND_API_FREEZE_SPEC_JA.md`](./STAGE36_V1_0_ABI_AND_API_FREEZE_SPEC_JA.md)）、400問統合認定 `EK-Bench-v1.0`、10,000ターン連続耐久ソーク監査、日英 `v1.0.0` GA ハンドブック＆リリースノート | 全 `60/60` 回帰スイート＋`EK-Bench-v1.0` 400問 7軸実機 PASS＋10,000ターン耐久リーク `0`＋公開エクスポート全ゲート PASS |

---

## 3. 各マイルストーンの詳細アーキテクチャ・実装仕様

### 3.1 `v0.13.0`（Stage 33）：`Tier-M`（`4B–8B` GPU）ネイティブパリティ ＆ VRAM-Pinned Engram
デスクトップ dGPU（VRAM 8〜16 GB+）や高帯域 UMA 環境を持つユーザー・開発者が、NPU 向けと 1 バイトも同じ `.aimod` カートリッジを挿すだけで上位推論力と長文コンテキストを享受できるようにする。

1. **公式 `Tier-M` コアプロファイル追加（`core_profiles.py` / `models_manifest.json`）**:
   - 標準 `Tier-S`（`balanced` 28L `1.52B` / `ultra-slim` 24L `1.16B`）の初回軽量ダウンロード（約 1 GB）は維持したまま、オンデマンド取得可能な公式 `Tier-M` プロファイル（`4B〜8B` クラス Dense GQA、52K 語彙またはトークナイザ非依存 UTF-8 ソケット整合、最大 `16,384` トークン窓、INT4 量子化で約 `3.0〜5.5 GB` VRAM）を追加する。
   - **モノリス逆戻りの禁止**: `Tier-M` コアも Abstention（無知自覚）と 0-Decode Triage / 拒否方向センサー契約を共通維持し、増加したパラメータは多段論理推論・複雑な JSON/ツール構成力・自由会話の文脈保持のみに充てる。
2. **VRAM 常駐 Engram 高速パスとハイブリッド PCIe フォールバック**:
   - `IEngineBackend.pin_engram_to_device()` の GPU 実装を有効化し、ホット `.egm` カートリッジをデバイスメモリ上の連続バッファへピン留めして `< 1 µs` で参照可能にする（100 MB 超の大規模 `.egm` 群は既存のシステム DRAM `mmap` ＋ 256B 先読み転送へ自動フォールバック）。
   - dGPU 上での複数 NPC 同時発話・並列エージェント評価向けに動的バッチまたは連続リクエスト多重化（`supports_dynamic_batching=True`）を有効化する。
3. **クロスティア `DialogueBank` ＆ マルチティア `Sidecar LoRA` 実証**:
   - `extract_ov_int4_exact_weights.py` と `mod_studio.py` を `Tier-M` IR へ拡張し、単一 `.aimod` 内の `adapters/<tier_s_family>/` と `adapters/<tier_m_family>/` 同梱ビルドをサポートする（`Tier-M` 用アダプタ未同梱の既存 `v0.3〜v0.12` `.aimod` でも、知識 `.egm`/`.db`・`PersonaBridge`・`DialogueBank` `anchor_only` は 100% そのまま動作することを回帰保証する）。

### 3.2 `v0.14.0`（Stage 34）：Turnkey `.aimod` Mod Builder / Auto-Forge Studio v3
コマンドラインやスキーマ内部構造に詳しくないクリエイターでも、高品質・安全な純粋データ `.aimod` を再現性よく製造・配布できる標準ワークフローを構築する。

1. **4 種カートリッジ統合 Auto-Forge パイプライン（`ek_cli.py studio` ＆ Web/Native Studio UI）**:
   - **`knowledge` パック**: Markdown / テキスト / コード群（AST 構造認識チャンカー対応）またはトピック定義 JSON から、任意の OpenAI 互換 `/v1` 教師サーバーを用いて `.egm`（L1 アンカー）＋ `.db`（L2 FTS5 & 256d ベクトル）＋ カナリア検収プローブを自動生成（原子的レジューム＆`CJKPurityGate` 標準適用）。
   - **`roleplay_world` パック（新規ターンキー化）**: 世界観設定ドキュメントとキャラクター定義シート（CSV / YAML / JSON）を入力とし、`persona_rules.json`（`character_overrides`・エイリアス・`domain_focus_keywords`）、`utterance_bridge.json`（対訳テンプレート）、`dialogue_bank.json`（Stage-1/2/3 セリフバンク＋`priority` トピックトリガー＋動的スロット検証）、およびオプションの Exact-INT4 マルチレイヤ `Sidecar LoRA` を一括鍛造する。
   - **`persona_skill` / `model_roster` パック**: Slot-A/B 文体・構造化スキルアダプタおよびマルチワーカー委任カードの GUI フォーム生成。
2. **決定論的カートリッジ監査・検疫リンター（`ek_cli.py lint-mod`）**:
   - 配布前の `.aimod`（または `.aimod.zip`）に対し、① 実行可能バイナリ／スクリプト混入 `0`、② 64B アライン＆`EGM1` ヘッダ整合、③ 全 JSON コンポーネントの厳密スキーマ検証、④ 未展開プレースホルダ（`{slot}` / `%s`）残存 `0`、⑤ 簡体字混入 `0`、⑥ PII／ローカル絶対パス／プライベート LAN IP 混入 `0`、⑦ L2 事実チャンク自己検索 Recall `>= 90%`、⑧ `alpha=0.0` フェーズゲート `0-ULP` 非干渉の **8 ゲート** をワンコマンドで機械判定し、署名用 SHA-256 サマリを出力する。
3. **オーバーレイ結晶化資産の 1 クリック独立 Mod 昇格**:
   - 日常運用や SSD Deep Vault で `99_user_crystallized.aimod` に蓄積された検証済み知識チャンクを、トピック選択・PII 再検疫付きで独立した再配布用 `.aimod.zip` へ切り出す GUI 導線を追加する。

### 3.3 `v0.15.0`（Stage 35）：実アプリ SDK v1 ＆ `reverie-core` 非同期デュアルブレイン統合
常駐相棒オーケストレータ `reverie-core` や外部ゲーム・業務アプリとのリアルタイム連携を製品水準のプロトコルへ統合する。

1. **Track C 非同期デュアルブレイン・ジョブチケット基盤（`/v1/jobs/*` ＋ `/v1/hud/events`）**:
   - 48 TOPS NPU（`P0_REALTIME`）は 0-Decode Triage で重作業・深掘り調査を判定した瞬間、`~0.5 秒` で短い引き受け相槌を先行発話して `job_id` を発行し、即座に NPU を解放して雑談・画面翻訳・ロールプレイを無停止で継続する。
   - 裏ワーカーレーン（`model_roster.aimod` 上の LAN 母艦 GPU → 非ゲーム時ローカル iGPU → 外出先・ゲーム中は `P2_BACKGROUND` NPU 空きスライスまたは SSD Deep Vault）が非同期でタスクを実行し、実行中の 1 行進捗サマリを保持することで「さっきの調査どうなった？」へのリアルタイム即答を可能にする。
   - ジョブ完了時は VAD 発話中・TTS 再生中・`strict_silence` を尊重する **Turn-Taking Gate** を介し、会話の自然な切れ目で相棒口調の完了報告と HUD カード通知を送出する。
2. **外部依存ゼロ・マルチ言語クライアント SDK v1（C# / Python / TypeScript）**:
   - 既存の `.NET 8` 単一ファイル非同期 C# クライアント（[`sdk/godot_csharp/`](../sdk/godot_csharp/) の後方互換パスを維持しつつ汎用アプリ向け契約を拡充）に加え、単一ファイル・外部依存ゼロの **Python クライアント** と **TypeScript/JavaScript クライアント** を整備する。
   - 全 SDK で `:18088` / `:18080` `--startup-nonce` ハンドシェイク、`X-Engram-Priority`（`P0/P1/P2`）、`roleplay_world` メタデータ（`[mood]` タグ・`dialogue_source`・`dialogue_bank_mode`）、50 Hz 口パク SSE ストリーム、および非同期 `job_id` 購読を型安全にサポートする。

### 3.4 `v1.0.0` GA（Stage 36）：ABI / API `v1.0` フリーズ・400問認定 ＆ 公開エコシステム出荷
1. **3大インターフェースの `v1.0` 凍結宣言（Semantic Versioning 保証）**:
   - **`.egm` Binary ABI v1.0**: `v0.1` の 64B `EGM1` ヘッダ ＋ 264B スロット構造（UTF-8 3/6/12文字 `XXH3_64`・32-bit `verify_tag`・`d_gate=64` Null-Safe ゲート）をビット完全互換のまま `v1.0` 正式規格へ昇格（既存の全 `.egm` は再コンパイル不要で永久動作）。
   - **`.aimod` Container & Manifest Schema v1.0**: `manifest_version: "1.0"` スキーマを凍結し、`v1.x` 系列を通じて後方互換性を 100% 保証する（未知の将来オプションキーは無視して安全マウントする Forward-Tolerant ローダー規約を明文化）。
   - **HTTP / SSE / MCP API v1.0**: OpenAI 互換エンドポイント（`/v1/chat/completions`, `/v1/models`）と Engram 拡張 API（`/v1/mods/*`, `/v1/core/*`, `/v1/translate*`, `/v1/perception/*`, `/v1/voice/*`, `/v1/hud/events`, `/v1/scheduler/status`, `/v1/jobs/*`, `/health`）および MCP ツールスキーマを凍結する。
   - **Layer-0 絶対保護**: `poc/ek_core/` のファイル配置・バイト列は `0 bytes` 変更のまま完全保持し、トップレベル CLI ラッパーと明確なモジュール境界ドキュメントを提供する。
2. **統合自動認定ベンチマーク `EK-Bench-v1.0`（全 400 シナリオ）**:
   - 従来の `EK-Bench-Mini`（250問：無知自覚・反事実/Load-Order 逆転・10-Mod Null-Safe・PII 0B & 縮退）に、**Axis-5: 1次受けエージェント＆ツール安全ガード（36問）**、**Axis-6: `roleplay_world` 5 サブルート・5 口調 L2 接地・非吸着整合（64問）**、**Axis-7: リアルタイムプリエンプション・ストリーミング音声・ゲーム共存（50問）** を統合した 400 問自動採点ハーネスを確立する。
3. **72 時間／10,000 ターン連続耐久ソーク監査 ＆ ターンキー配布**:
   - トレイ常駐・`AutoGameWatcher` プロファイル往復・`P2 → P0` 割り込み・`.aimod` 着脱を連続反復し、メモリ／Win32 ハンドルリーク `0` を実証したうえで、SHA-256 ピン留め済み重みマニフェスト・ポータブル配布アーカイブ・日英クリエイター／運用マニュアル v1.0 を公開する。

---

## 4. `v1.0.0` リリース判定基準（Quantitative Go/No-Go Exit Criteria）

以下の全ゲートを **1 つでも欠いた場合は `v1.0.0` タグを打たず RC（Release Candidate）で差し戻す**。

### 4.1 5大アーキテクチャ不変条件ゲート（Hard Invariants — 違反許容値 `0`）

| # | ハード不変条件 | `v1.0.0` 定量合格基準（機械検証条件） |
| :---: | :--- | :--- |
| **1** | **重い外部フレームワーク・不要依存ゼロ** | `langchain` / `llamaindex` / `chromadb` / 常駐 DB デーモン依存 **`0` 件**。`ek_core` は Python 標準ライブラリ＋`numpy`＋`xxhash` のみ。クリーンランタイム（`requirements-runtime.txt`）で `torch` / `nncf` ブロック時の全ランタイム起動・推論テスト **`100% PASS`**。 |
| **2** | **バックボーン重みの 100% 凍結原則** | ソケット接ぎ木・Pro `.egm` 蒸留・Exact-INT4 `Sidecar LoRA` 学習の全工程でベース LLM 本体重みの更新 **`0 bit`**（`requires_grad == False`、凍結共有語彙・幹定数の `0-ULP` 一致検証）。 |
| **3** | **`.egm` Binary ABI 互換 ＆ クロスティア無変換動作** | `EGM1` 64B ヘッダ＋264B スロット＋`d_gate=64` Null-Safe ゲートでのアンマウント時 **`0-ULP` 完全復元**。`v0.1〜v0.12` で作成した既存 `.aimod` が SHA-256 無変更のまま `Tier-S`（NPU/CPU）と `Tier-M`（GPU）の双方で **`100%` 正常マウント・動作**。 |
| **4** | **純粋データ Mod セキュリティ・1ホップ委任・PII 保護** | 実行可能ファイル／スクリプト（`.dll`, `.exe`, `.so`, `.pyd`, `.ps1`, `.bat`）・パストラバーサル混入 `.aimod` の展開前遮断率 **`100%`（ディスク書込 `0 bytes`）**。外部委任は `HostRouterFSM` スター型 **1ホップ厳守**（再帰委任 `0`）、`Tier3PIIScrubber` によるワイヤ／ディスク上の生秘密情報・OS ユーザー名・生ローカルパス漏洩 **`0 bytes`**。 |
| **5** | **Layer-0 組み込み最小コア（`poc/ek_core/`）の純粋性死守** | `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`**。Fixed Mode（`--mod-shelf`・`--upstream-url` 未指定）における本棚スキャン追加メモリ **`0 B`**・照合オーバーヘッド **`0.00 ms`**。 |

### 4.2 性能・精度・安定性 Go/No-Go 定量ゲート

| 評価領域 | 指標 | `v1.0.0` 必須合格ライン（Go/No-Go Threshold） |
| :--- | :--- | :--- |
| **常駐フットプリント & 共存** | 48 TOPS NPU Working Set / 専用 3D VRAM | `ultra-slim` `<= 1.75 GB`・`balanced` `< 2.00 GB` / NPU・CPU 動作時の専用 VRAM 消費 **`0 MB`**・SSD Deep Vault 待機/解放後 RAM **`0.0 MB`** |
| **リアルタイム応答・切替** | アダプタ切替 / プリエンプション / 音声・OCR | 2-Slot LoRA 切替 **`< 0.15 ms`**（再コンパイル `0` 回）・`.aimod` プロファイル切替 **`< 5.0 ms`**・`P2 → P0` 割り込み **`< 60 ms`**・空間 OCR ウォーム平均 **`< 70 ms`**・ストリーミング初回音声準備 全文待ち比 **`>= 2.5×` 高速**（重複/欠落 `0` 文字） |
| **無知自覚 & 知識接地精度** | `EK-Bench-v1.0` Axis 1–4 + 純 NPU 知識パック | 無知自覚率 **`>= 96.0%`**・Canary/反事実 `replace` 上書き追従 **`>= 95.0%`**（アンマウント残留 **`0.0%`**）・10-Mod 同時装着 Null-Safe 誤発火 **`< 0.5%`**・事前結晶化技術パック純 NPU 正答 **`>= 87.5%`**（未収録架空規格の幻覚遮断 **`100%`**） |
| **1次受けエージェント安全性** | `EK-Bench-v1.0` Axis 5（ツール＆マルチワーカー） | ローカルツール引数捏造 **`0` 件**・未確認の破壊的操作発火 **`0` 件**・`LOCAL_STRICT` 機密境界違反 **`0` 件**・全ワーカーオフライン時の推測ハルシネーション **`0` 件** |
| **ロールプレイ & クロスティア** | `EK-Bench-v1.0` Axis 6（`roleplay_world`） | `Tier-S`（`<= 2B`）Stage-1/2 `DialogueBank` 平均応答 **`< 20 ms`**（未展開スロット漏出 **`0%`**）・`domain_focus` 専門質問での数値捏造/意味逆転/ロマンス暴走 **`0` 件**・手続き生成 NPC への固定キャラ誤吸着 **`0%`**・`Tier-M`（`>= 3B`）`anchor_only` 自動昇格 **`100%`** |
| **非同期デュアルブレイン** | Track C E2E（相槌 × 裏ジョブ × 切れ目報告） | 引き受け相槌発話開始 **`< 650 ms`**・裏ジョブ実行中の雑談＆進捗質問ブロッキング **`0 ms`**・ユーザー発話中／`strict_silence` 中の誤割り込み発声 **`0` 件** |
| **耐久ソーク & 公開衛生** | 10,000 ターン連続耐久 & `export_public_repo.py` | Win32 GDI/USER/プロセスハンドルリーク **`0`**・非飽和後の WS ドリフト **`< +25 MB`**・全自動テストスイート **`100% PASS`**・公開リポジトリ全文 `git log -p` スキャンで PII / プライベート LAN IP / 禁止バイナリ / 特定ゲーム IP 文字列 / 簡体字混入 **`0` 件** |

### 4.3 `v1.0.0` GA 実機認定達成サマリ（2027-01-02 Stage 36 完了実測値）

| ゲート区分 | 実測達成値（実機 Intel AI Boost 48 TOPS NPU ＆ Arc 140V GPU） | 判定 |
| :--- | :--- | :---: |
| **5 大ハード不変条件** | `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`** / `poc_a_router` 内 `torch` import **`0`** / `.egm` `0-ULP` 確認 / 実行ファイル遮断 **`100%`** / PII 漏洩 **`0 B`** | **PASS** |
| **3 大インターフェース `v1.0` 凍結** | `.egm` ABI v1.0（64B+264B ビット完全互換）・`.aimod` Schema v1.0（Forward-Tolerant `1.x` 受理・`2.0` 拒否）・61 HTTP/SSE・MCP 11 ツール・3 言語 SDK v1（各 17 メソッド） | **PASS** |
| **`EK-Bench-v1.0`（全 400 問・7 軸）** | Axis 1 無知自覚 **`100.0%`**（架空遮断 `100%`）・Axis 2 反事実/上書き **`100.0%`**（残留 `0.0%`）・Axis 3 誤発火 **`0.0%`**・Axis 4 PII **`0 B`**・Axis 5 ツール安全 **`36/36`**（捏造/破壊/厳格違反/推測すべて `0`）・Axis 6 `roleplay_world`（`Tier-S` バンク平均 **`0.066 ms`**・スロット漏出 `0%`・L2 欠陥 `0`・誤吸着 `0%`・`Tier-M` `anchor_only` 昇格 **`100%`**）・Axis 7（LoRA **`0.0009 ms`**・Mod **`0.276 ms`**・`P2->P0` **`0.035 ms`**・TTS 初回 **`5.06×`**・Track C 相槌 **`11.71 ms`**・衝突 `0`） | **PASS** |
| **実機シリコン認定（`--mode live`）** | Intel AI Boost NPU（`balanced` 28L）：架空遮断 `3/3`・反事実 `2/2`・RP L2 接地 `True`・アンマウント **`0.388 ms`** ／ Intel Arc 140V GPU（`tier-m-4b`）：`anchor_only` 自動昇格・接地 `420 kPa` OK・同一 SHA-256 `.aimod` | **PASS** |
| **10,000 ターン連続耐久ソーク** | 10,000 ターン完走（**`31.95 s`**・`313.0 turns/s`）・WS ドリフト **`-61.22 MB`**（`< +25 MB`）・GDI/USER/持続ハンドル/孤児スレッド/例外/デッドロック/残留すべて **`0`** ＋ 実機 NPU 10 ターン平均 **`623.76 ms`**（WS `1.85 GB`） | **PASS** |
| **統合回帰 ＆ 公開検疫** | 全 **`60/60`** スイート（メイン 58 ＋ 補助 2）PASS・`export_public_repo.py --tag v1.0.0` 全 6 ゲート PASS（PII / LAN IP / 禁止成果物 / 特定ゲーム固有名詞 / 簡体字すべて `0`） | **PASS** |

---

## 5. `v1.0` における明示的 Non-Goals（Anti-Bloat ガードレール）

マイクロカーネルとしての軽快さと保守性を死守するため、以下の項目は **`v1.0`（および原則として `v1.x` 系列）において明確にスコープ外（採用禁止）** とする。

1. **フルスクラッチの巨大モノリス事前学習・ベース重みへの雑学再焼き込み**:
   - ベース LLM 本体の重みを解凍して特定ドメイン知識や作品設定を FFN へ直接ファインチューニングすることは行わない（知識更新・アンマウント不能化・メモリ肥大化を招くため、すべて外付け `.aimod` で解決する）。
2. **常駐 Vector DB / GraphRAG デーモン・重量級オーケストレーションフレームワーク・Electron 同梱**:
   - PostgreSQL / Milvus / Chroma / Neo4j 等の別プロセス DB デーモン、`langchain` / `llamaindex`、および数百 MB の Chromium を同梱する Electron 製インストーラは一切導入しない。
3. **事前計算 KV キャッシュ配布 Mod ＆ NPU 再コンパイルを伴う全層 LoRA**:
   - モデル世代や `Tier-S` / `Tier-M` 間の互換性を破壊し容量が爆発する KV キャッシュ配布や、数秒〜数十秒のグラフ再コンパイルを引き起こす全層任意ランク LoRA のランタイム適用は採用しない。
4. **エージェント間自由会話ループ・再帰委任・`.aimod` 内インプロセス任意コード実行**:
   - トークン消費と暴走リスクが発散する自律マルチエージェント自由討論ループや、`.aimod` カートリッジ内へのスクリプト／ネイティブバイナリ同梱（プラグイン DLL 等）はセキュリティ境界維持のため全面禁止を継続する（実行系拡張は必ずプロセス分離された MCP サーバー越しに行う）。
5. **同一 NPU 上への複数 LLM プロセス同時常駐**:
   - 共有 UMA 帯域と Neural Compute Tile の競合および `+1.7〜2.0 GB` の RAM 膨張を招くため採用せず、単一常駐インスタンス内の `< 0.015 ms` アダプタ切替＋`41.88 ms` 1 トークン境界プリエンプション＋別デバイス裏ワーカー非同期連携で解決する。
6. **特定ゲーム・特定アプリ固有ロジックのエンジン本体ハードコード**:
   - 特定作品の固有名詞・キャラクター名簿・専用プロンプト分岐をランタイムコード（`ek_core` / `poc_a_router`）へ埋め込むことは一切行わず、100% カートリッジ内の宣言的純粋データ（`persona_rules.json` / `dialogue_bank.json` / `utterance_bridge.json` / `model_roster.aimod`）で表現する原則を貫徹する。
