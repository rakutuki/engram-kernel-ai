# 00_vision (Part 3): スケーリング階層（Engine Tiers）・Backend HAL・定量バジェット仕様書 (v0.1)

作成日: 2026-12-23  
ステータス: ハードウェア抽象化・スケーリング基本設計（Scaling & Hardware Budget Spec v0.1）  
位置づけ: **「第一目標＝50 TOPS NPU 小規模環境」の軸をぶらさずに、ローカル GPU や大規模環境へ同一 `.aimod` 資産のままスケールさせる統合仕様**

---

## 1. 基本方針：NPU ファースト基準 × 「One Cartridge, Any Engine」

`engram-kernel-ai` の設計基準点（リファレンス・ターゲット）は、あくまで **Copilot+ PC クラスの小規模環境（40〜50+ TOPS NPU / 16 GB RAM）でゲームや作業の裏に軽快に常駐できること** に置く。この厳しい制約を基準にするからこそ、無駄のないマイクロカーネル構造が保たれる。

同時に、すでにデスクトップ GPU（GeForce RTX / Radeon / Intel Arc 等）や大容量 UMA 環境を持つ開発者・ゲーマー・パワーユーザーが、**自分の GPU パワーを活かしてさらに高速・高機能に動かせるカスタム性**を備えることで、初期 Mod 制作者コミュニティとユースケースを大きく広げる。

これを肥大化なしで両立する合言葉が **"One Cartridge, Any Engine Tier"** である。

---

## 2. スコープの取捨選択（Anti-Bloat Decisions）

### 削った要素（エコシステム分裂・モノリス逆戻りの排除）
1. **ハードウェア別・モデルサイズ別の `.aimod` パッケージ分裂を完全禁止**
   - 「NPU 用 Mod」「CUDA 用 Mod」「8B 用知識 Mod」のように配布ファイルが分かれると Mod 文化は崩壊する。`01_memory_engram` で採用した**トークナイザ非依存 UTF-8 キー ＋ 共通潜在次元 `d_engram = 256` ABI** により、知識（`.egm` / `.db`）・スキル（`tools.json`）・委任カード（`agent_cards/`）は **全ハードウェア・全コアサイズで 1 バイトも変わらない完全共通バイナリ** とする。
2. **上位 GPU 用コアにおける「知識丸暗記モノリスへの逆戻り」を禁止**
   - GPU 向けにパラメータ数の大きい上位コア（8B〜14B 級）を用意する場合も、重みの中に雑学知識を詰め込む従来の学習は行わない。全ティア共通で `52,224` 語彙・`EK-TinyEnc` ソケット・Abstention（無知自覚）原則を維持し、増えたパラメータは**純粋に「多段論理推論の深さ・複雑な構造生成力・コンテキスト窓の広さ」だけ**に使う。
3. **バックエンドごとの複雑な独自ランタイム分岐を廃止（最小4ポート HAL に集約）**
   - ハードウェアごとの差異は推論バックエンド抽象化層（Backend HAL）の内部に閉じ込め、上位のホスト FSM・Mod ローダー・`.egm` コンパイラからは NPU も GPU も全く同じ単一エンジンとして扱う。

### 付け足した要素（Engine Tier S/M/L・VRAM 直結 Engram・マルチティアアダプタ共存）
1. **用途とマシン規模に応じた 3 段階のコア階層（Engine Tier-S / Tier-M / Tier-L）**
   - 50 TOPS NPU 基準の `Tier-S (1.5B)` を標準としつつ、同一 ABI を持つ `Tier-M (4B〜8B GPU)` や `Tier-L (14B〜32B Workstation GPU)` にエンジン本体だけを差し替え可能にする。さらに **`Tier-S (1.5B)` をあえて dGPU 上で回す「超高速・並列 NPC モード」** も公式ユースケースとして位置づける。
2. **大容量 VRAM 環境向けの「VRAM 直結 Engram（VRAM-Pinned Engram Gather）」**
   - NPU / 小メモリ環境では `.egm` をシステム DRAM に `mmap` して CPU が先読みするが、VRAM に余裕がある GPU 環境では `.egm` テーブル自体を GPU VRAM 上へ常駐ピン留めし、GPU カーネル内でハッシュ参照からゲート加算までゼロ転送で完結させる高速パスを提供する。
3. **`.aimod` 内でのマルチティア言語・口調アダプタ任意同梱規約**
   - コアの隠れ次元 `d_model` に依存する `adapters/`（1.5 MB サイドカー LoRA と数 KB の Control Vector）のみ、`adapters/ek-1.5b/` や `adapters/ek-8b/` のようにサブフォルダで複数ティア分を任意同梱できるようにする（該当ティア用アダプタが無い場合でも、知識 `.egm`/`.db` とスキルは 100% そのまま動作する）。

---

## 3. Engine Tiers（S / M / L）と推奨ユースケースマトリクス

すべての Engine Tier は、同一の `256d` Engram 入力ソケット（前半 1/6 深さの `Hook-1`、中盤 3/5 深さの `Hook-2`）および 4 値行動出力（`ANSWER | SEARCH_L2 | DELEGATE | ASK_USER`）を実装する。

| Engine Tier | リファレンスモデル | 想定ハードウェア | コア常駐メモリ | 最大アクティブ窓 | `.egm` 配置モード | 代表的なユースケース |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier-S (Baseline)** | **`EK-1.5B`** (24L, `d=1536`) | **50 TOPS NPU** (Copilot+ PC, 16GB+ RAM) | **約 1.0 GB** (W4 Mixed) | `4,096` tokens (固定バケット) | システム DRAM `mmap` + CPU Prefetch | **【第一目標】** バッテリー駆動ノートや 3D ゲーム裏での省電力常駐アシスタント・司令塔 |
| **Tier-S on GPU** | **`EK-1.5B`** (同一モデル) | エントリ〜ミドル GPU / iGPU (VRAM 1.5GB 枠のみ使用) | **約 1.0〜1.3 GB** VRAM | `4,096〜8,192` tokens | DRAM Prefetch または VRAM Pin | ゲームと同一 GPU に同居しながら **300〜800+ tok/s** の瞬間応答、またはゲーム内数十体の NPC 並列思考 |
| **Tier-M (Pro GPU)** | **`EK-8B`** (32L, `d=4096`) | デスクトップ dGPU / 高帯域 UMA (VRAM 8〜16GB+) | **約 4.8〜5.5 GB** VRAM | `16,384` tokens | **VRAM-Pinned** (ホット Mod 直結) | 外部委任を減らしローカル単体で高度なコード生成・複雑なツール連鎖を高速完結させたい開発者環境 |
| **Tier-L (Server)** | **`EK-14B / 32B`** | ハイエンド GPU 母艦 (VRAM 24〜48GB+) | **約 9〜19 GB** VRAM | `32,768` tokens | **VRAM-Pinned** (大規模複数 Mod 常駐) | スタンドアロンの超高性能 Modding AI 兼、ノート PC（Tier-S）からの委任を受ける Tier 2 LAN 母艦 |

---

## 4. Backend HAL（Hardware Abstraction Layer）最小インターフェース

新しい NPU 世代や各種 GPU API（Vulkan / SYCL / DirectML / Windows ML / OpenVINO / CUDA）へ最小工数で移植できるよう、推論バックエンドが実装すべき契約を以下の **4 メソッド＋機能フラグ** のみに極小化する。

```cpp
// ホスト FSM (Rust/C++) から見た推論バックエンドの最小抽象インターフェース
struct EngineCapabilities {
    bool supports_device_resident_engram; // GPU VRAM への .egm 直接ピン留め可否
    bool supports_dynamic_batching;       // 複数 NPC / 並列リクエストのバッチ実行可否
    uint32_t max_context_bucket;          // 4096 (NPU標準) / 16384 / 32768
};

class IEngineBackend {
public:
    // 1. 事前コンパイル済みコアグラフ（固定バケット）のロード
    virtual Status load_core(const Path& model_path, const QuantConfig& cfg) = 0;

    // 2. ゼロ再コンパイル外部アダプタ（言語 LoRA 最大2スロット + 口調 CV 合成済みベクトル）のバインド (< 1 ms)
    virtual Status bind_adapters(const TensorView& lora_slot_a,
                                 const TensorView& lora_slot_b,
                                 const TensorView& merged_persona_cvec) = 0;

    // 3. (CAP_DEVICE_RESIDENT_ENGRAM 対応 GPU のみ任意) ホット .egm を VRAM へ直接ピン留め
    virtual Status pin_engram_to_device(ModId id, const void* egm_mmap_ptr, size_t bytes) = 0;

    // 4. 1ステップ（またはチャンク Prefill）実行：CPU 合成済み 256d Engram ベクトルを受け取り次トークンと 4値 Router 確率を返す
    virtual Status step(const TokenSpan& tokens,
                        const EngramInput256& hook1_and_hook2_vec, // zero_flag 時は内部スキップ
                        StepOutput& out_logits_and_router) = 0;
};
```

- **NPU バックエンド実装時**: `supports_device_resident_engram = false` とし、CPU が DRAM `.egm` から合成した固定 256 バイト（FP16 展開後 512 バイト）だけを `step()` 引数として DMA 転送する。
- **dGPU バックエンド実装時**: 小規模 Mod なら `pin_engram_to_device()` で `.egm` ごと VRAM に載せて GPU シェーダ／カーネル内で直接ルックアップし、100MB 超の大型 `.egm` 群は NPU と同じくシステム DRAM から PCIe 非同期コピー（Pinned Host Memory、1トークンわずか 256B のため帯域負荷は事実上ゼロ）で受け取るハイブリッド動作が可能になる。

---

## 5. 定量ハードウェア＆レイテンシ予算シート（物理妥当性検証）

### 5.1 シナリオ A：【第一目標】16 GB RAM Copilot+ PC（50 TOPS NPU）で重い 3D ゲームと同時稼働
想定マシン: Core Ultra 200V / Ryzen AI 300 / Snapdragon X クラス（共有システムメモリ 16 GB、メモリ帯域 約 100〜136 GB/s、NPU 45〜50 TOPS）

| メモリ領域 | 割り当て容量 | 内訳とスパイク防止策 |
| :--- | :--- | :--- |
| **OS ＋ フォアグラウンド 3D ゲーム** | **12.5 GB** | ゲーム本体と iGPU VRAM 共有枠を最優先で確保（AI 側はここを絶対に侵食しない） |
| **`EK-1.5B` コア重み ＋ 4K KV キャッシュ** | **1.05 GB** | W4A8/FP16 混在重み `905 MB` + 4K GQA KV `64 MB` + NPU 作業領域 `80 MB`（物理ページ固定） |
| **ホストランタイム ＋ `EK-TinyEnc` ＋ 言語 LoRA** | **0.08 GB** | Rust/C++ FSM `20 MB` + 共通 15MB エンコーダ + アクティブ LoRA 2スロット `3 MB` |
| **L1 `.egm` ホットワーキングセット** | **0.25 GB** | 複数 `.egm` を `mmap`。よく当たる上位スロット群のみ物理 RAM に残り、上限超過時は OS ページキャッシュが自動解放（ホット 64MB 分のみプリタッチ可能） |
| **L2 SQLite `.db` ページキャッシュ ＋ 予備余白** | **2.12 GB** | SQLite Read-Only キャッシュ上限を `64 MB` に制限し、残り `~2.0 GB` をシステムの安全マージンとして維持 |
| **合計** | **16.00 GB** | **スワップ発生ゼロでゲーム 30〜60+ FPS と AI 常駐が完全両立** |

#### 1トークン生成あたり（TPOT）のレイテンシ＆帯域試算（50 TOPS NPU）
- **コア重み読み出し**: `~905 MB` を帯域 `110 GB/s`（ゲーム併用時の実効配分 `~55 GB/s` と保守的に見積もり）で読む場合、メモリ律速下限は約 `16.4 ms/tok`（**約 60 tok/s**）、アイドル時（実効 `90 GB/s`）は約 `10.0 ms/tok`（**約 100 tok/s**）。
- **NPU 演算時間**: `1.5B` INT4 演算（約 3 GOPS/tok）÷ 実効 30 TOPS（ピーク 50 TOPS の稼働率 60% 想定）＝ **`0.10 ms/tok`**（完全にメモリ帯域の裏に隠れる）。
- **CPU `.egm` 先読み ＆ DMA 転送**: UTF-8 リング正規化＋`wyhash`×6回＋DRAM キャッシュライン参照 ＝ **`~0.005 ms (5 µs)`**。NPU への転送データは **256〜512 bytes/tok** のため PCIe/NOC 転送時間は **`< 0.002 ms`** となり、Layer 0〜3 の実行時間（約 `2.5 ms`）の裏に **100% 隠蔽（オーバーヘッド実質 0 ms）** される。
- **初回応答（TTFT, 512 tokens 入力時）**: NPU 密行列 Prefill（約 1.5 TOPS 分）÷ 実効 35 TOPS ＝ **約 `45〜65 ms`**（L2 SQLite 検索が発火したターンでも `+10 ms` の **約 `75 ms` 以内**で話し始められる）。

### 5.2 シナリオ B：デスクトップ dGPU 環境でのスケールアップ動作目安
想定マシン: デスクトップ GPU（VRAM 12〜24 GB+、VRAM 帯域 400〜800+ GB/s）

| 構成パターン | 使用 VRAM | `.egm` 参照コスト | 推定生成速度 (Decode) | 特徴 |
| :--- | :--- | :--- | :--- | :--- |
| **`Tier-S (EK-1.5B)` on dGPU** | **約 1.2 GB** (+VRAM Engram 0.2GB) | VRAM 内部 Gather (`< 1 µs`) | **350 〜 700+ tok/s** | ゲーム用 VRAM を 10GB 以上残したまま人間には知覚不能な瞬間応答・複数エージェント並列稼働を実現 |
| **`Tier-M (EK-8B)` on dGPU** | **約 5.5 GB** (+VRAM Engram 0.5GB) | VRAM 内部 Gather (`< 1 µs`) | **90 〜 160 tok/s** | 同一 `.aimod` パックを挿すだけで、16K 長文コンテキストと深いコード設計力をローカル単体で発揮 |

---

## 6. 結論：構想フェーズ（v0.1）の到達点

本仕様により、`engram-kernel-ai` は以下の明確なアイデンティティを確立した。

1. **誰でも手元のモバイル PC（50 TOPS NPU / 1 GB 枠）で常時オンにできる圧倒的な軽さ**を絶対に犠牲にしない。
2. それでいて **GPU ユーザーやハイエンド環境では、同じ `.aimod` 資産のまま数百 tok/s の超高速動作や上位推論コア（Tier-M / Tier-L）・VRAM 直結記憶へとシームレスにスケールする**。

これをもって `engram-kernel-ai` の初期アーキテクチャ設計（v0.1 Design Freeze）を完了とし、以降は [`../05_poc_and_eval/01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md`](../05_poc_and_eval/01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md) に基づく実証プロトタイプ（PoC-A / PoC-B）へ移行する。
