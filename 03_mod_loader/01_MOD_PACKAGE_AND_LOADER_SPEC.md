# 03_mod_loader: `.aimod` パッケージ規格・動的マウント・ロードオーダー仕様書 (v0.1)

作成日: 2026-12-23  
ステータス: 初期詳細設計（Draft Specification v0.1）  
対象コンポーネント: `03_mod_loader`（全5種アセット統合・エコシステム基盤）

---

## 1. 設計原則とスコープの取捨選択（Anti-Bloat Decisions）

`01_memory_engram`・`02_npu_core`・`04_agent_routing` で定義した5種類の外付けアセットを、ゲームの Mod ローダーのように「誰でも安全に配布・着脱・重ね掛けでき、何十個入れても NPU 推論が一切重くならない」形で統合するため、以下の**削減（Cut）**と**追加（Add）**を決定した。

### 削った要素（展開遅延・マルウェアリスク・コンテキスト爆発の排除）
1. **起動時の圧縮アーカイブ（ZIP 等）毎回解凍を廃止し、64B アライン非圧縮フラット配置に統一**
   - 数百 MB の `.egm` や `.db` を ZIP 圧縮したままマウントしようとすると、毎回一時フォルダへの解凍 I/O とメモリコピーが発生し、`mmap` 即時マウントの利点が消滅する。開発時は生ディレクトリ（`<name>.aimod/`）、単一ファイル運用時は **64 バイト境界アラインされた非圧縮フラットコンテナ（`.aimod` パック）**とし、ファイル内オフセット指定で解凍ゼロ・コピーゼロのまま直接 `mmap` する（ネット配布時のみ `.aimod.zst` で転送し、インストール時に1回だけ展開する）。
2. **Mod 内でのインプロセス任意コード実行（野良 `.dll` / `.so` / 生 Python 読み込み）を完全禁止**
   - コミュニティ Mod 配布における最大の脅威であるマルウェア混入と依存環境崩壊（Dependency Hell）を防ぐため、知識・言語・口調・委任 Mod は **100% 純粋データ（宣言的 JSON ＋ テンソル／SQLite バイナリ）** に限定する。実行処理を伴うツールスキルは必ずプロセス分離された MCP（stdio / HTTP）または権限宣言つき Wasm サンドボックス越しにのみ実行する。
3. **有効 Mod の全ツールスキーマ常時プロンプト展開を廃止（2段階遅延バインド化）**
   - 有効なスキル Mod が 50 個ある状態で全 JSON Schema をプロンプトへ並べると 4,096 トークン窓が破綻する。普段はプロンプトへ入れず、ホスト CPU が入力クエリと各 Mod の `trigger_embedding`（256d）の類似度を `< 0.2 ms` で照合し、**そのターンに必要な上位 1〜3 個のツール定義（`<= 300 tokens`）だけ**を動的注入する。

### 付け足した要素（決定論的競合解決・プロファイル瞬時切替・OverlayFS 型スキル結晶化）
1. **アセット種別ごとの決定論的競合解決ルール（Per-Asset Conflict Algebra）**
   - 複数 Mod の重ね掛け時に「知識の上書きパッチ」「LoRA ランク干渉の防止（最大2スロット制限）」「口調ベクトルのノルム制限つきブレンド」「ツール名前空間の自動分離」をローダー側で決定論的に処理する。
2. **ミリ秒プロファイル切替（`< 5 ms` Profile Hot-Switch）**
   - 「ゲーム裏常駐モード」「開発コーディングモード」「執筆モード」などの Mod 組み合わせとロードオーダーを `profile.json` として定義し、`mmap` ポインタと 1.5 MB LoRA バッファ参照の切り替えだけで `< 5 ms` で人格・知識・通信境界を丸ごと変身させる。
3. **Immutable 配布 Mod ＋ 最上位書き込み専用オーバーレイ（`99_user_crystallized.aimod`）**
   - ゲーム Mod 管理ツール（Mod Organizer 2 等の Overwrite 機構）や OverlayFS にならい、導入した Mod 群は完全読み取り専用（Immutable）として保護する。AI が日々の実行や外部委任から学んだ知識・マクロスキルはすべて最上位の専用オーバーレイ Mod `99_user_crystallized.aimod/` にのみ蓄積し、そこから任意のトピックを切り出して新規配布 Mod としてエクスポートできる構造とする。

---

## 2. `.aimod` パッケージ構造と `manifest.json` 仕様

すべての Mod は、必要なアセットだけを疎結合に同梱できる共通レイアウトを持つ。口調だけの数 KB の Mod から、知識＋スキル＋委任先を揃えた総合ドメイン Mod まで同一規格で扱う。

### 2.1 ディレクトリ／フラットコンテナ内レイアウト
```text
godot_csharp_pack.aimod/
├── manifest.json                 # [必須] メタデータ・ABI互換・権限・トリガー定義
├── trigger.vec                   # [任意] 動的ルーティング用 256d INT8 代表埋め込み (256B〜数KB)
├── memory/
│   ├── knowledge.egm             # [任意] L1 Pluggable Engram (64B aligned, mmap直結)
│   └── docs.db                   # [任意] L2 Slim Hybrid Search (単一 SQLite FTS5 + 256d Vec)
├── adapters/
│   ├── lang_style.lora.safetensors # [任意] L20-23 固定 r=16 サイドカー LoRA (~1.5 MB)
│   └── persona.cvec.safetensors    # [任意] L18-22 Control Vector (~15 KB)
└── routing/
    ├── tools.json                # [任意] MCP 互換ツールスキーマ＆サンドボックス実行定義
    └── agent_cards/              # [任意] Tier 1〜3 外部モデル・エージェント委任定義
        └── home_coder.json
```

### 2.2 `manifest.json` スキーマ
```json
{
  "mod_id": "com.example.godot_csharp_pack",
  "version": "1.0.0",
  "display_name": "Godot 4 C# High-Perf Dev Pack",
  "target_abi": {
    "engram_abi": "0.1",
    "core_family": "EK-1.5B-v1",
    "core_required_for_adapters_only": true
  },
  "components": {
    "l1_engram": { "path": "memory/knowledge.egm", "override_mode": "replace", "base_weight": 1.0 },
    "l2_search": { "path": "memory/docs.db", "priority_boost": 1.15 },
    "sidecar_lora": { "path": "adapters/lang_style.lora.safetensors", "slot_role": "domain", "default_alpha": 0.8 },
    "persona_cvec": null,
    "tools": "routing/tools.json",
    "agent_cards_dir": "routing/agent_cards"
  },
  "activation": {
    "mode": "on_trigger",
    "keywords": ["godot", "c#", "multimesh", "gdscript", "renderingserver"],
    "trigger_vec": "trigger.vec",
    "min_cosine_sim": 0.42
  },
  "permissions": {
    "network": "PRIVATE_LAN",
    "filesystem_read": ["${WORKSPACE_DIR}"],
    "filesystem_write": []
  }
}
```
- **コア世代・Engine Tier 間の互換保証（`core_required_for_adapters_only: true`）**:
  将来コアモデルが更新された場合や、ユーザーが 50 TOPS NPU 用の `EK-1.5B`（Tier-S）からデスクトップ GPU 用の上位コア `EK-8B`（Tier-M）へエンジンを切り替えた場合（[`../00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md`](../00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md) 参照）、トークナイザ・次元非依存である `memory/`（`.egm` / `.db`）および `routing/` は変換ゼロのまま 100% 共通で動作する。`d_model` に依存する `adapters/` のみ `adapters/ek-1.5b/`・`adapters/ek-8b/` のようにサブフォルダ共存が可能であり、該当ティア用アダプタが未同梱の場合はアダプタのみを安全にスキップする。

---

## 3. ミリ秒動的マウントとランタイム実行ライフサイクル

何十個の Mod をインストールしてもメモリとコンテキストがパンクしないよう、ローダーは Mod の状態を **3段階（Registered → Warm-Mapped → Turn-Active）** で管理する。

| 状態 | メモリ上の実体 | 遷移コスト | 説明 |
| :--- | :--- | :--- | :--- |
| **1. Registered** | `manifest.json` と `trigger.vec`（256B）のみ RAM 保持 | 起動時数 ms | インストール済み全 Mod。本体ファイルはディスク上で待機 |
| **2. Warm-Mapped** | `.egm` を仮想アドレスへ `mmap` 予約、`.db` を Read-Only ハンドル準備 | `< 1 ms` | 現在の `profile.json` で有効化された Mod 群。物理 RAM は OS のデマンドページングにより参照スロットのみ消費 |
| **3. Turn-Active** | 該当ターンの上位 `.egm` 参照、該当 LoRA（1.5MB）バインド、上位 1〜3 個の `tools.json` 注入 | `< 0.5 ms` | ユーザー発話の `256d` クエリベクトルとキーワードから、その1ターンの推論に実際に参加する最小セット |

### プロファイル瞬時切替（`profile.json`）
アクティブウィンドウや用途に応じて、有効 Mod リスト・優先順位・最大エスカレーション階層（例：ゲーム中は `max_delegation_tier: 0` で完全 NPU 完結＋オフライン強制、開発中は `max_delegation_tier: 2` で自宅母艦 GPU 解放）を `< 5 ms` でアトミックに切り替える。

---

## 4. ロードオーダーと競合解決ルール（Conflict Resolution Algebra）

ユーザーが設定したロードオーダー（`00_base` → ... → `98_patch` → `99_user_crystallized`、番号が大きいほど優先＝後勝ち）に基づき、アセット種別ごとに以下の決定論的ルールで競合を解決する。

1. **L1 Pluggable Engram (`.egm`) — パッチ上書き＆加重ブレンド**:
   - 複数 Mod で同一の 32-bit `verify_tag` がヒットした場合、上位 Mod の `override_mode` を確認する。
   - `"replace"`（修正パッチ・世界観上書き用）であれば、それより下位の Mod の同一タグヒットをすべて遮断して上位ベクトルのみを採用する。`"blend"` であればロードオーダー順の重み $w_m$ で 256d 空間上の加重平均をとる。
2. **L2 Slim Search (`.db`) — 読み取り専用マルチクエリ＋優先度ブースト**:
   - Turn-Active な `.db`（最大 4 ファイルまで並列）に対し検索を実行し、RRF スコアに上位 Mod ほど高い `priority_boost` を掛けて上位 3〜5 チャンクを選出する。
3. **Sidecar LoRA (`1.5 MB`) — 最大2スロット排他制御（ランク崩壊防止）**:
   - 低ランクアダプタを多数同時加算すると出力が破綻するため、NPU グラフ側の受け口を **`Slot-A: Base Language`（ベース言語流暢化用 ×1）** と **`Slot-B: Domain Syntax`（専門記法・タスク特化用 ×1）** の最大2スロットに制限し、各ロールでロードオーダー最上位の Mod 1つだけを有効化する。
4. **Persona Control Vector (`数 KB`) — ノルム上限つき線形重ね掛け**:
   - 複数の口調・性格 Mod を $\sum \beta_k v_k$ で自由に加算合成する。ただし合成後のベクトルノルムが上限 $\gamma_{\max}$ を超えた場合は自動スケーリング（L2 Norm Clamp）を施し、論理崩壊を防ぐ。
5. **MCP Tools & Agent Cards — 名前空間分離とポリシー上限クランプ**:
   - ツール名は内部的に `<short_mod_id>__<tool_name>` で名前空間分離して衝突をゼロ化する。また Mod が要求する `permissions` が現在のプロファイルの上限（例：`LOCAL_STRICT`）を超える場合、そのツールや Agent Card はローダーが自動的にマスクする。

---

## 5. OverlayFS 型スキル結晶化フロー（`99_user_crystallized.aimod`）

配布 Mod を一切汚さずにユーザー固有の学習を蓄積し、さらに新しい Mod として再配布可能にするライフサイクル。

1. **単一の書き込み先（Copy-on-Write Overlay）**:
   - ランタイムが書き込みを許可されるのは、常にロードオーダー最上位（`99`）にマウントされる `99_user_crystallized.aimod/` のみとする。
2. **自動蓄積とオフライン昇格**:
   - 日常のツール成功トレースや、`04_agent_routing` の検収ゲートを通過した外部モデル回答は、まず `99_user_crystallized.aimod/memory/verified.db` へ即時追記される。
   - アイドル時のバッチ処理（Cartridge Compiler Fast モード）により、頻出知識が `99_user_crystallized.aimod/memory/learned.egm` へコンパイルされ、反復ツール手順が `routing/tools.json` の定型マクロとして結晶化される。
3. **ワンコマンドでの Mod エクスポート（コミュニティ還流）**:
   - `99_user_crystallized.aimod` 内のレコードはすべてタグ・対象ワークスペース属性を持つため、ユーザーは特定タグ（例：`tag:shader_tips`）だけを抽出・PII スクラブチェックに通すことで、即座に配布可能な独立パッケージ `my_shader_tips.aimod` を切り出すことができる。

---

## 6. v0.1 アーキテクチャ全体統合チェック（全仕様間の整合確認）

| 境界インターフェース | 送り手仕様 | 受け手仕様 | 状態 |
| :--- | :--- | :--- | :--- |
| **DRAM 知識 → NPU 隠れ状態** | `01_memory_engram`: 256B (`d_engram=256` INT8) + `zero_flag` | `02_npu_core`: Layer 4 & Layer 14 `FP16` Null-Safe Gate | 整合完了 |
| **NPU 判断 → L2 検索 / 外部委任** | `02_npu_core`: 4値行動 (`ANSWER / SEARCH_L2 / DELEGATE / ASK_USER`) | `01_memory_engram` (`.db`) & `04_agent_routing` (Tier 1–3) | 整合完了 |
| **言語・口調 Mod → NPU 出力層** | `03_mod_loader`: 2スロット排他 LoRA (1.5MB) + Norm-Clamped CV | `02_npu_core`: Layer 20–23 外部バッファ & Layer 18–22 加算ポート | 整合完了 |
| **外部委任成果 → ローカル記憶成長** | `04_agent_routing`: 検収ゲート通過ログ | `03_mod_loader`: `99_user_crystallized.aimod` (OverlayFS) | 整合完了 |
