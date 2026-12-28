# engram-kernel-ai: 深掘り設計ロードマップ＆検討アジェンダ

作成日: 2026-12-23  
目的: 各サブディレクトリで段階的に仕様を詰めていくための設計バックログ（v0.1 基本設計一式 完了）  
関連基本仕様: [`00_VISION_AND_ARCHITECTURE.md`](./00_VISION_AND_ARCHITECTURE.md) / [`02_SCALING_TIERS_AND_HARDWARE_HAL.md`](./02_SCALING_TIERS_AND_HARDWARE_HAL.md)

---

## Phase 1: 2階層スリム知識 Mod ＆ Pluggable Engram 設計 (`01_memory_engram/`) — 初期仕様完了
最も独自性が高く、コアとの接続インターフェース（ABI v0.1）を決めるフェーズ。  
→ 仕様書: [`../01_memory_engram/01_MEMORY_AND_ENGRAM_SPEC.md`](../01_memory_engram/01_MEMORY_AND_ENGRAM_SPEC.md)

- [x] **スコープのスリム化（Anti-Bloat 決定）**
  - コア更新時に互換性が壊れコンテキスト長も圧迫する「事前計算 KV キャッシュ配布 Mod」および「重い専用 GraphRAG DB」を廃止し、L1（Pluggable Engram）＋ L2（単一 SQLite ハイブリッド検索）の2階層に集約
- [x] **Pluggable Engram の着脱アーキテクチャ設計（ABI v0.1）**
  - トークナイザ非依存の正規化 UTF-8 ローリングスパン（3/6/12文字）マルチヘッドハッシュ設計
  - 32-bit `verify_tag` ＋ Context-Aware Null-Safe ゼロゲートによるハッシュ衝突・無関係 Mod ノイズの完全遮断
  - 共通潜在次元 `d_engram = 256`（INT8）による 1/16 省メモリ化と世代間コア互換の確保、最大2箇所の固定フック層への CPU Prefetch パイプライン定義
- [x] **L1 / L2 メモリの役割分担とオフライン Cartridge Compiler 詳細設計完了**
  - 詳細仕様書: [`../01_memory_engram/02_CARTRIDGE_COMPILER_AND_ALIGNMENT_SPEC.md`](../01_memory_engram/02_CARTRIDGE_COMPILER_AND_ALIGNMENT_SPEC.md)
  - 単一 15 MB エンコーダ `EK-TinyEnc` の3用途統合、256d 直交サブスペース分割（`0..127` 語彙定義 / `128..255` 関係予測）、高情報量アンカー選抜（一般語排除で 1/20〜1/50 圧縮）、多義語分散減衰フィルタ、およびセルフ検収プローブつき Fast / Pro ビルドフローを定義

---

## Phase 2: 50 TOPS NPU 特化コア＆言語後付け仕様 (`02_npu_core/`) — 初期仕様完了
Copilot+ PC 基準の NPU で爆速常駐させるためのモデル構造・学習仕様。  
→ 仕様書: [`../02_npu_core/01_NPU_CORE_AND_LANGUAGE_MOD_SPEC.md`](../02_npu_core/01_NPU_CORE_AND_LANGUAGE_MOD_SPEC.md)

- [x] **スコープのスリム化（Anti-Bloat 決定）**
  - 動的ルーティングで NPU 静的タイル効率を落とす小型 MoE、二重推論となる二段表層レンダラ（0.5B 別モデル）、グラフ再コンパイルを伴う全層 LoRA、および 32K+ 長大ネイティブコンテキストを廃止
- [x] **NPU フレンドリーなリファレンス形状 `EK-1.5B` と混在量子化マップ定義**
  - 24層 Pure Dense GQA（`12Q / 2KV`, `d_model = 1536`）、固定バケット（最大 4,096 tokens）、コンパクト概念語彙（52K ＋ Hook-1 Engram 語彙補完）
  - 幹は `INT4`、Engram ゲートとルーティング急所は `FP16 / INT8` で保護し、総メモリ **約 1.0 GB** 常駐を達成
- [x] **ゼロ再コンパイル言語・口調 Mod ポートと Abstention 学習レシピ策定**
  - Layer 20〜23 の固定ランク `r = 16` 外部入力サイドカー LoRA（約 1.5 MB、`< 1 ms` 切替）＋ Control Vector 口調加算ポート
  - `ANSWER / SEARCH_L2 / DELEGATE / ASK_USER` の4値行動強制と非対称 GRPO 報酬＋エントロピー安全弁を定義

---

## Phase 3: Mod コンテナ規格＆ローダー仕様 (`03_mod_loader/`) — 初期仕様完了
誰でも Mod を作って配布・重ね掛けできるエコシステム基盤。  
→ 仕様書: [`../03_mod_loader/01_MOD_PACKAGE_AND_LOADER_SPEC.md`](../03_mod_loader/01_MOD_PACKAGE_AND_LOADER_SPEC.md)

- [x] **スコープのスリム化（Anti-Bloat 決定）**
  - 起動時の圧縮アーカイブ毎回解凍（`mmap` 阻害）、Mod 内でのインプロセス任意バイナリ／生スクリプト実行（マルウェア・依存地獄リスク）、および全ツールスキーマの常時プロンプト展開をすべて廃止
- [x] **64B アライン `.aimod` 疎結合コンテナ規格と `< 5 ms` 動的マウント定義**
  - 全5種アセット（`.egm`, `.db`, `1.5MB` サイドカー LoRA, Control Vector, MCP `tools.json` & `agent_cards/`）の共通 `manifest.json`、コア世代間の部分互換フラグ、および `trigger.vec`（256d）による上位 1〜3 ツール遅延注入を策定
- [x] **アセット別ロードオーダー競合解決と OverlayFS 型スキル結晶化（`99_user_crystallized.aimod`）**
  - `.egm` の `"replace" / "blend"`、LoRA の最大2スロット排他、Control Vector のノルム制限加算を定義。配布 Mod を完全読み取り専用に保護し、個人の学習・結晶化成果を最上位オーバーレイへ分離して再配布 Mod として切り出し可能にするライフサイクルを確立

---

## Phase 4: マルチモデル＆外部エージェント委任 (`04_agent_routing/`) — 初期仕様完了
「手元の 50 TOPS NPU が司令塔となり、適材適所で他の AI を使いこなす」ためのルーティング仕様。  
→ 仕様書: [`../04_agent_routing/01_AGENT_ROUTING_AND_DELEGATION_SPEC.md`](../04_agent_routing/01_AGENT_ROUTING_AND_DELEGATION_SPEC.md)

- [x] **スコープのスリム化（Anti-Bloat 決定）**
  - エージェント間の自由会話ループ・再帰委任を禁止し、`EK-1.5B` 中心のスター型 1ホップ委任（Hub-and-Spoke）に固定。プロンプトへの全 Agent Card 展開・会話ログ全文転送・未検証出力の自動記憶学習をすべて廃止
- [x] **4段階エスカレーション（Tier 0〜3）とゼロトークン `agent_card.json` マッチング定義**
  - Tier 0（NPU Self）/ Tier 1（同一 PC GPU・Vision）/ Tier 2（プライベート LAN 母艦）/ Tier 3（クラウド API ＋ 自動 PII スクラビング）の境界と、ホスト CPU による `< 0.5 ms` スコア選出を定義
- [x] **口調 Mod 維持型の2モード統合（`SYNTHESIZE` / `PASSTHROUGH_ARTIFACT`）＆ 2段階ローカル還元**
  - 非同期ジョブチケット（NPU ノンブロッキング待機）および、検収通過分のみ L2 `verified_delegations` → オフライン L1 `.egm` / マクロスキル Mod へ昇格させる安全ループを策定

---

## Phase 5: 最小実証プロトタイプ（PoC）＆ 専用評価ベンチマーク設計 (`05_poc_and_eval/`) — 計画仕様完了
いきなりフルスクラッチの事前学習は行わず、既存 1.5B〜3B オープンモデルを凍結流用して段階的に実証する。  
→ 仕様書: [`../05_poc_and_eval/01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md`](../05_poc_and_eval/01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md)

- [x] **段階的 3 ステージ PoC 計画（PoC-A / PoC-B / PoC-C）の策定**
  - **PoC-A（ホスト FSM ＆ 口調維持ルーティング実証）**: 既存 1.5B〜3B モデル ＋ Grammar 制約 ＋ L2 SQLite ＋ 母艦モデル委任の最小統合
  - **PoC-B（記憶ソケット接ぎ木 ＆ `ek-compile` 実証）**: 1.5B 本体を完全凍結したまま 2〜5M パラメータのソケット部のみを合成データで数時間学習（Socket Grafting）し、再学習なし `.egm` 着脱を実証
  - **PoC-C（50 TOPS NPU 静的バケット常駐実証）**: 合格した固定サブグラフを ONNX Runtime (Windows ML / OpenVINO / QNN EP) へ持ち込み、`< 5 ms` プロファイル切替と省電力動作を計測
- [x] **Modding AI 専用ミニ評価ベンチマーク `EK-Bench-Mini`（全 250 問）の策定**
  - 従来の暗記ベンチマーク（MMLU 等）を排し、反事実・架空 API カナリア Mod を用いた4指標（①無知自覚率 `>= 96%`、②Mod 純度＆上書き追従率 `>= 92%`・アンマウント残留 `0%`、③10個同時装着時の Null-Safe 耐性・誤発火 `< 0.5%`、④委任時のペルソナ一貫性 `>= 95%`）を定義
