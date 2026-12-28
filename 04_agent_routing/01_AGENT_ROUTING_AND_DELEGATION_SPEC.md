# 04_agent_routing: マルチモデル＆外部エージェント委任ルーティング仕様書 (v0.1)

作成日: 2026-12-23  
ステータス: 初期詳細設計（Draft Specification v0.1）  
対象コンポーネント: `04_agent_routing`（`02_npu_core` 4値行動 `DELEGATE` 連動）

---

## 1. 設計原則とスコープの取捨選択（Anti-Bloat Decisions）

`engram-kernel-ai` における外部委任の目的は、「50 TOPS NPU 上の `EK-1.5B` コアを万能の巨大モデルにすること」ではなく、**「日常応答の8割を数ワットの NPU 単体で即答し、残り2割の重厚な推論・マルチモーダル・大規模生成だけを最適な外部頭脳へ滑らかに振り分ける優秀な司令塔（Executive Dispatcher）にすること」**にある。

一般的なマルチエージェントフレームワークが陥りやすい肥大化と遅延を防ぐため、以下の**削減（Cut）**と**追加（Add）**を決定した。

### 削った要素（マルチエージェント肥大化・コンテキスト浪費・記憶汚染の排除）
1. **エージェント間の自由会話ループ（Peer-to-Peer おしゃべり会議）と再帰委任を完全禁止**
   - 複数のエージェント同士が自然言語で何往復も議論する構成や、委任先がさらに別エージェントを勝手に呼ぶ再帰委任は、レイテンシ爆発・トークン浪費・無限ループの温床となる。トポロジは **`EK-1.5B`＋ホスト FSM を中心とする「スター型 1ホップ委任（Hub-and-Spoke）」** に厳格固定する。
2. **全 Agent Card のプロンプト常時展開と「会話ログ全文の丸投げ」を廃止**
   - 登録された数十個の外部モデル仕様を毎回プロンプトに並べると、NPU コアの固定 4,096 トークン窓を圧迫する。コアは抽象的な「要求能力タグ」のみを出力し、具体的な委任先の選定と死活監視は**ホスト CPU 側の決定論的マッチャ（プロンプト消費 0 token）**が担う。また委任先へは会話履歴全文ではなく、構造化ハンドオフパケットのみを送る。
3. **未検証出力の自動 Engram / LoRA 学習（無差別な自己蒸留）を廃止**
   - 外部モデルの返答を無条件でローカル記憶へ焼き込むと、外部モデルのハルシネーションまで永続化する（Memory Poisoning）。ローカル還元は必ず**検収ゲートを通過した成果物のみ**を対象とし、段階的昇格フローを通す。

### 付け足した要素（人格の一貫性・プライバシー階層・ノンブロッキング常駐）
1. **口調 Mod の人格を壊さない「2モード結果統合（`SYNTHESIZE` vs `PASSTHROUGH_ARTIFACT`）」**
   - 外部モデルの回答文をそのまま表示すると、`02_npu_core` に装着中の言語・キャラクター口調 Mod のトーンが突然別人に変わってしまう。そこで通常応答は外部から「構造化事実のみ」を受け取って手元の NPU コアが自分の口調 Mod で語り直す `SYNTHESIZE` モードとし、長大コード等の大サイズ成果物のみ本体を直渡しして NPU コアが案内文を添える `PASSTHROUGH_ARTIFACT` モードを使い分ける。
2. **物理配置と機密境界に基づく「4段階エスカレーション・ラダー（Tier 0〜Tier 3）」＋ ホスト PII スクラバ**
   - 同一 PC 内 GPU（Tier 1）、自宅母艦 PC 等のプライベート LAN（Tier 2）、外部クラウド API（Tier 3）を明確に区別し、Tier 3 送信時はホスト FSM がローカルパス・認証情報・個人識別情報を自動マスキングするハードガードレールを設ける。
3. **非同期ジョブチケット（Async Delegation Ticket）による NPU ノンブロッキング待機**
   - 重い外部推論（10〜60秒級）を待つ間も NPU コアをロックせず、バックグラウンドジョブ化してユーザーとの対話や別作業を継続できる非同期ハンドオフを標準サポートする。

---

## 2. 4段階エスカレーション・ラダーとトリアージ基準

`EK-1.5B` コアが `ANSWER` / `SEARCH_L2` で自力完結するか、`DELEGATE` を発火するかの境界、およびホストルーターが選ぶ4つの階層を以下のように定義する。

| 階層 | 実行場所 | 想定ワーカー例 | プライバシー許容度 | トリアージ発火条件（どういう時にここへ振るか） |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0** | **50 TOPS NPU (Self)** | `EK-1.5B` + L1 `.egm` + L2 `.db` | `LOCAL_STRICT`（最高機密可） | 日常対話、定型ツール操作、マウント済み知識内の QA、タスク整理、要約・口調変換 |
| **Tier 1** | **同一 PC 内 Co-Processor** | ローカル iGPU / dGPU 上の 7B〜30B モデル、ローカル Vision / OCR / 音声モデル | `LOCAL_STRICT`（外部通信ゼロ） | 画像・画面認識、中規模コード生成、4K 窓を超えるローカル文書読解（オンデマンド起動含む） |
| **Tier 2** | **Trusted LAN / Private Mesh** | 自宅デスクトップ母艦 GPU サーバー（70B〜400B 級モデル等、Tailscale 経由含む） | `PRIVATE_LAN`（家庭・自組織内完結） | 機密コードの大規模設計・リファクタリング、深い多段論理推論、バッチ蒸留（コスト無料・高精度） |
| **Tier 3** | **External Cloud API** | クラウド上のフロンティアモデル、外部専門 Web リサーチエージェント | `PUBLIC_SAFE` / `ANONYMIZED`（要スクラブ） | 最新 Web 広域調査、超難度の未知課題、ローカル資源がオフライン／ビジー時のフォールバック |

### コア内蔵の `DELEGATE` 発火トリガー（`02_npu_core` 学習対象）
`EK-1.5B` は特定の外部モデル名を知る必要はなく、以下の4条件のいずれかを検知した瞬間に `DELEGATE` アクションを選択する。
1. **モダリティ不足**: 画像・音声・動画などテキスト以外の入力解析または生成が求められた場合。
2. **コンテキスト容量超過**: L2 検索後でも参照すべき対象が固定バケット（4,096 tokens）に収まらない長文読解・複数ファイル横断編集。
3. **推論深度・専門生成の境界超過**: 複数モジュールにまたがる新規アルゴリズム実装、厳密な数学・形式証明、高度な創造的長文執筆。
4. **L2 検索後の確信度不足**: `SEARCH_L2` を1〜2回実行しても根拠が揃わず、より広い知識または高度な推論が必要な場合。

---

## 3. 外付け `Agent Capability Card` スキーマ（Routing Mod 仕様）

利用可能な外部モデル・エージェントは、コアの再学習なしで追加・削除できる JSON マニフェスト（`agent_card.json`）として登録する。

```json
{
  "agent_id": "lan.desktop_gpu.deep_reasoner",
  "display_name": "Home Desktop Heavy Coder & Reasoner",
  "tier": 2,
  "protocol": "openai_chat_v1",
  "endpoint": "http://100.64.0.10:8080/v1/chat/completions",
  "privacy_level": "PRIVATE_LAN",
  "capabilities": {
    "domains": ["coding", "architecture", "math", "deep_reasoning", "translation"],
    "modalities_in": ["text"],
    "modalities_out": ["text", "json_schema"],
    "max_context_tokens": 32768
  },
  "performance_profile": {
    "quality_tier": 4,
    "avg_ttft_ms": 450,
    "avg_tok_per_sec": 65,
    "cost_per_1k_tokens_usd": 0.0,
    "wake_on_demand": false
  },
  "health_check": {
    "url": "http://100.64.0.10:8080/health",
    "timeout_ms": 300
  }
}
```

### ホスト CPU によるゼロトークン・マッチング式
コアが `DELEGATE(domain="coding", min_quality=3, expected_context=8000, sensitivity="private")` のような短い要求タグを出力すると、ホストランタイム（Rust/C++）が稼働中の `agent_card.json` 一覧から以下の条件で `< 0.5 ms` で最適ワーカーを選出する。

1. **ハードフィルタ**: `privacy_level >= sensitivity` かつ `modalities` 一致 かつ `max_context_tokens >= expected_context` かつ `health_check == OK`。
2. **スコア選出**: 条件を満たす候補の中から、`quality_tier`・推定完了時間・`cost_per_1k_tokens` のユーザー設定重み（例：「バッテリー駆動時は LAN/Cloud 優先」「オフライン時は Tier 1 オンデマンド起動」）で最高スコアのワーカーを1つ選ぶ。該当ワーカーが不在の場合はコアへ `NO_AGENT_AVAILABLE` を返し、コアが正直に制約を伝えて可能な範囲でローカル対応する。

---

## 4. 構造化ハンドオフ・プロトコル（Delegation Packet Spec）

会話履歴の丸投げを防ぎ、最小トークンで的確な仕事を行わせるための往復パケット仕様。

### 4.1 Request Packet（Host FSM → 外部ワーカー）
`EK-1.5B` が Grammar 制約下で生成した骨子に、ホスト FSM が L2 検索結果や添付ファイル参照を添えて送信する。

```json
{
  "request_id": "req_20261223_0042",
  "mode": "SYNTHESIZE",
  "goal": "C# Godot 4 で大規模群衆を MultiMeshInstance3D で毎フレーム更新する際の GC アロケーション回避パターンを設計する",
  "distilled_context": [
    "ターゲット環境: .NET 8 / Godot 4.x, 30+ FPS 維持が必須",
    "既存の課題: フレームごとの Transform3D 配列生成で GC スパイクが発生"
  ],
  "constraints": [
    "Span<float> または RenderingServer 直接バッファ更新の可否を比較すること",
    "回答は装飾挨拶を省き、結論要点と最小コード断片のみを JSON で返すこと"
  ],
  "privacy_scrubbed": true,
  "response_format": "structured_points_and_artifacts"
}
```

- **Tier 3 送信時の自動 PII スクラビング**: `tier == 3` のワーカーへ送信する場合、ホスト FSM は正規表現＋ローカルルールによりローカルユーザーパス、IP アドレス、API キー／トークン文字列をプレースホルダ（`<USER_DIR>`, `<REDACTED_KEY>`）へ自動置換し、復帰時にローカルで逆置換する。

### 4.2 Response Integration（2モード検収・応答生成）
外部ワーカーからの返却結果は、ホスト FSM が JSON スキーマおよびサイズを検査したうえで以下の2経路に分岐する。

1. **`SYNTHESIZE` モード（返却要旨が `<= 1,200 tokens` の場合）**:
   - 返却された構造化事実（`key_points`, `warnings`）を `EK-1.5B` のコンテキストへ注入し、`EK-1.5B` が装着中の**言語アダプタ＋キャラクター口調 Mod** を使ってユーザーへ自然に説明する。
2. **`PASSTHROUGH_ARTIFACT` モード（長大コード・長文ドキュメント・画像バイナリ等の場合）**:
   - 巨大な成果物本体（`artifact_payload`）は 4,096 トークン窓の `EK-1.5B` には流し込まず、ホスト側で直接ファイル保存または UI コードブロックへストリーム転送する。
   - `EK-1.5B` にはワーカーが添えた短い `summary`（200 tokens 以内）と保存先パスだけを渡し、口調 Mod を保ったまま完了報告と次アクション提案を生成させる。

### 4.3 非同期チケット実行（Async Ticket Flow）
推定処理時間が閾値（例: `> 3,000 ms`）を超えるワーカーやバッチ調査に委任する場合、ホスト FSM は `job_id` を発行してバックグラウンドスレッドへ切り離す。`EK-1.5B` は即座に受付応答を返して NPU を解放し、完了通知イベント到着時に結果を要約してユーザーへ届ける。

---

## 5. 検証ゲート付きローカル還元（2-Stage Knowledge Return）

「外部の賢いモデルに一度解いてもらった課題を、次からは手元の 50 TOPS NPU だけで速く解けるようにする」成長ループを、記憶汚染ゼロで実現するための2段階昇格フロー。

### Stage 1: 検収通過キャッシュ（L2 SQLite `verified_delegations` への即時保存）
外部ワーカーの回答は、以下のいずれかの**検収条件（Verification Gate）**を満たした場合のみ L2 `.db` 内の `verified_delegations` テーブルへ記録する（未検証の回答は破棄または一時ログのみ）。
- コード／コマンド実行やスキーマバリデーションがエラーなく通過した。
- ユーザーがその回答・成果物を採用して次の工程へ進んだ（否定・再試行されなかった）。

これにより、次回同じまたは類似の質問が来た際は Tier 2/3 へ再委任せず、`SEARCH_L2`（数ミリ秒）だけで過去の検証済み解を再利用できる。

### Stage 2: スキル＆Engram へのオフライン結晶化（Crystallization to L1 / Skill Mod）
バックグラウンド（PC アイドル時）に `verified_delegations` を集計し、再利用頻度や重要度が高い知見だけを恒久 Mod へ昇格させる。
1. **定型事実・API イディオムの昇格**: 繰り返し参照される API シグネチャや用語定義を抽出し、`01_memory_engram` の Offline Cartridge Compiler（Fast モード）でユーザー個人の `learned_user.egm` カートリッジへ追記ビルドする。
2. **複合手順のマクロスキル化**: 「検索 → 整形 → 定型コマンド生成」のような定型ワークフローを、パラメータ化された単一 MCP ツール／スクリプトテンプレート（`03_mod_loader` で管理する User Skill Mod）として結晶化する。

---

## 6. 次フェーズ（`03_mod_loader`）へ引き継ぐパッケージ統合要件

ここまでの `01_memory_engram`・`02_npu_core`・`04_agent_routing` により、外付け Mod が持ちうる全5種類のアセット形式が出揃った。

1. **L1 知識カートリッジ**: `.egm`（256d INT8 `mmap` フラットテーブル）
2. **L2 軽量検索 DB**: `.db`（単一 SQLite FTS5 + 256d 量子化ベクトル）
3. **言語サイドカー**: `.lora.safetensors`（Layer 20–23 固定 `r=16` 外部入力バッファ、約 1.5 MB）
4. **人格・口調ベクトル**: `.cvec.safetensors`（Layer 18–22 Control Vector、数 KB）
5. **スキル＆委任カード**: `tools.json`（MCP ツール仕様）および `agent_cards/*.json`（外部モデル委任定義）

最終設計フェーズとなる `03_mod_loader` では、これら5種のアセットを**必要なものだけ疎結合に同梱できる単一ディレクトリ／パッケージ規格（`.aimod`）**、ミリ秒単位の動的マウントルーター、および複数 Mod 間のロードオーダー（競合解決）仕様として統合する。
