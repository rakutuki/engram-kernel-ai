# engram-kernel-ai 総括テクニカルレポート（v0.1 基本設計 ＆ Stage 1–11 実機シリコン実証）

作成日: 2026-12-25  
対象リポジトリ: `engram-kernel-ai`（Stage-11 Hermes 日常一次受け運用パック完了時点・全 17 回帰スイート / 76 検証項目 PASS）  
検証ハードウェア: Intel Core Ultra 7 258V（Lunar Lake）— `Intel(R) AI Boost` 48 TOPS NPU（ドライバ `32.0.100.5540`）＋ `Intel(R) Arc(TM) 140V GPU (16GB)`（ドライバ `32.0.101.9261`）

![engram-kernel-ai Architecture Overview](./assets/engram_kernel_architecture_overview.svg)

## 1. 背景とコアテーゼ —— なぜ「マイクロカーネル型 Modding AI」か

従来のモノリス型 LLM は、**① 抽象的な論理思考・ルーティング回路**、**② 膨大な事実知識・API 仕様**、**③ 多言語の表層表現・キャラクター口調** のすべてを単一の巨大な FFN 重み行列の中に密結合させています。その結果、知識を 1 つ更新するにも再学習や長大な RAG プロンプト注入が必要になり、ローカル PC で重い 3D ゲームや DCC ツールを動かしながら背後に AI を常駐させようとすると、GPU の VRAM とメモリ帯域を奪い合ってしまいます。

**`engram-kernel-ai`** は、OS のマイクロカーネルおよび PC ゲームのベースエンジンと Mod エコシステムの関係にならい、AI を以下の 2 層へ徹底的に分離するアーキテクチャです。

1. **Scalable Reasoning Kernel（推論マイクロカーネル）**:
   - **第一目標（`Tier-S: EK-1.5B`）**: Copilot+ PC 基準の **40〜50+ TOPS NPU** 上に低メモリ・省電力で常駐し、**GPU 負荷 0%** のまま意味理解、タスク分解、**無知の自覚（Abstention）**、4 値トリアージ（`ANSWER | SEARCH_L2 | DELEGATE | ASK_USER`）、およびツール／委任制御だけを担う極小コア。
   - **上位スケール（`Tier-S on GPU` / `Tier-M: EK-8B` / `Tier-L`）**: 最小 4 メソッドの Backend HAL（`IEngineBackend`）により、iGPU やデスクトップ dGPU 上へそのままスケールアップ。
2. **Pure-Data Pluggable Mods（`.aimod` カートリッジ層 —— *"One Cartridge, Any Engine Tier"*）**:
   - 知識（`.egm` L1 着脱式 Engram ＋ `.db` L2 単一 SQLite ハイブリッド検索）、表層言語・文体（終盤 4 層 `Sidecar LoRA r=16` ＋ 相対ノルム `Control Vector`）、MCP ツール定義（`trigger.vec` 遅延注入）、外部エージェント委任カード（`agent_card.json`）を **100% 純粋データ（任意コード実行ゼロ）の `.aimod` パッケージ** として外出しし、NPU でも大規模 GPU でも **変換ゼロ** でミリ秒単位に着脱・重ね掛けする。

## 2. アーキテクチャの 5 本柱と厳守不変条件（Anti-Bloat Hard Invariants）

実装の肥大化を防ぐため、`LangChain` / `LlamaIndex` / 常駐 Vector・Graph DB デーモン等の外部フレームワークを一切排除し、`ek_core` は Python 標準ライブラリ（`sqlite3` FTS5, `mmap`, `struct`, `urllib.request`, `http.server`）＋ `numpy` ＋ `xxhash`（`XXH3_64`）のみで構築しています。

| 柱 (Pillar) | 技術コンポーネント | 設計上の核心メカニズム |
| :--- | :--- | :--- |
| **Pillar 1: 凍結 256d 記憶ソケット** | `EngramNullSafeSocket` + `.egm` Binary ABI v0.1 | バックボーン重み更新 **0 bit**。UTF-8 正規化スパン（3/6/12 文字）の `XXH3_64` ハッシュと 32-bit `verify_tag` で 64B ヘッダ＋264B スロット（前半 128d 語彙定義 `Hook-1` / 後半 128d 関係予測 `Hook-2`）を $O(1)$ `mmap` 参照。`d_gate=64` 双線形コサイン Null-Safe ReLU ゲートにより未ヒット時は **0-ULP 完全バイパス** |
| **Pillar 2: ゼロショット `.egm` ＆ 競合解決** | `compile_aimod_fast` + `AimodLoader` | コア再学習なしで Markdown / コードから `.egm` と `.db` を生成（勾配 0 回の Fast モード／スロットのみ最適化する Pro モード）。複数 Mod 重ね掛け時は `blend`（salience 加重合成）と `replace`（上位パッチによる旧値完全遮断）を決定論的に解決 |
| **Pillar 3: ゼロ再コンパイル言語・人格 Mod** | `ZeroRecompileSidecarLoRA` + `PersonaControlVectorPort` | NPU グラフ再コンパイルを防ぐため、終盤 4 層の外部入力テンソルスロット（固定ランク `r=16`、最大 2 スロット `base_lang` + `domain`）と、隠れ状態ノルム `||h||_2` 連動クランプ＆JSON トリアージ時 `0-ULP` バイパス（`cvec_phase_gate`）付き Control Vector で表層言語と口調を着脱 |
| **Pillar 4: 50 TOPS NPU 常駐 ＆ 最小 HAL** | `IEngineBackend` + `DirectHALCoreAdapter` | `load_core`, `bind_adapters`, `pin_engram_to_device`, `step` の 4 メソッド HAL で PyTorch XPU と OpenVINO NPU/GPU を統一抽象化。HTTP サーバー不要のインプロセス直結（`ek_cli.py --ov-model ... --ov-device NPU`）を実現 |
| **Pillar 5: 1 ホップ委任 ＆ 自動スキル結晶化** | `HostRouterFSM` + `Tier3PIIScrubber` + `99_user_crystallized.aimod` | スター型 **1 ホップ限定** で上位 GPU / クラウドへ委任（Tier-3 はホスト CPU が秘密鍵を非可逆マスク・ローカルパスを双方向復元）。`VerificationGate` 通過知見を最上位オーバーレイ `99_user_crystallized.aimod` へ自動蓄積し、次回以降のオフライン `0-Network` 即答および PII ゼロの単体 `.aimod` 再配布を可能化 |

## 3. Stage 1〜11 実機シリコン定量実証サマリー

すべての検証は合成モックにとどめず、実機 **Intel Core Ultra 7 258V** 上でオープン実モデル **`Qwen/Qwen3-1.7B`**（Apache-2.0、28 層 Dense、`d_model=2048`、`1,720,574,976` パラメータ、語彙 `151,936`）および凍結テキストエンコーダ **`intfloat/multilingual-e5-small`**（384d）を動かして計測しました。

### 3.1 ステージ別マイルストーン達成一覧

| Stage | 検証ターゲット（実機デバイス） | 主要実測スコア | 獲得した核心エンジニアリング知見 |
| :--- | :--- | :--- | :--- |
| **Stage-1** | 256d ソケット接ぎ木 ＆ 初回実 LLM ルーティング (`Arc 140V` PyTorch XPU `fp16`) | ・バックボーン変異 **`0 / 311` テンソル (0 bit)**<br>・架空 SDK 20 API 先頭 tok 正答: `0.0% → 100.0%`、継続 tok: `13.49% → 95.39%` (`NLL 5.63 → 0.19`)<br>・一般文 50 文 E2E 誤発火 **`0.0000%`** / アンマウント **`0.000000` (0-ULP)** | 実 1.7B モデルでの素の 1 段階接ぎ木学習は **Dead-Gate Collapse**（ゲート `0.000` 固着）を起こすことを発見。**Phase 1（射影ウォームアップ）→ Phase 2（双線形ゲート同時学習）＋ `backbone.eval()` 恒久固定** の 2 段階接ぎ木レシピを確立 |
| **Stage-1B / 1C** | FSM 1 ステップ短絡・Prompt-Echo 遮断 ＆ 軽量コア横比較 (`Arc 140V` XPU) | ・Canary 12 問: 未装着捏造 **`0.0%`** (`1.00 step`) / マウント後 3 項目一致 **`100.0%`** (`1.00 step`) / Strict JSON **`100.0%`**<br>・L1 ヒット連動 0-token L2 自動先読みによりマウント時ターン数を **`2 → 1 step` 半減** | `SmolLM2-1.7B-Instruct` は単体速度 `10.0 tok/s` と速い一方、日本語トリアージで入力プロンプトを丸ごとオウム返しする **Prompt-Echo 崩壊 (`100%`)** を起こすことを実証。`contains_prompt_echo` 遮断ガードと抽象プレースホルダを導入 |
| **Stage-2** | 未知ネームスペース `Seed-B` ゼロショット `.egm` 汎化 ＆ 6-Mod `replace` パッチ (`Arc 140V` XPU) | ・未装着: 初 tok `0.00%` / 継続 `9.59%` (`NLL 6.13`)<br>・**Fast `.egm` (`144.4 ms`, 0 勾配)**: 初 tok **`65.00%`** / 継続 **`69.37%`** (`NLL 1.26`)<br>・**Pro `.egm` (`21.01 s`, スロットのみ 25 step)**: 初 tok **`90.00%`** / 継続 **`81.92%`** (`NLL 0.69`)<br>・**6-Mod 同時装着 (`47.4 ms`)**: `replace` 新値初 tok **`100%`**・**旧値リーク `0.00%`** | 凍結 `multilingual-e5-small` の高い異方性（コサイン類似度底上げ）を、**学習側 `Seed-A` 統計量のみの中心化バッファ**（`TinyEncProjector` 内蔵）と 85% アンカー置換正則化で除去することが、未知 `.egm` ゼロショット注入の決定打になると実証 |
| **Stage-3** | 終盤 4 層 `Sidecar LoRA (r=16)`・`Control Vector`・序中盤 `.egm` 同時装着 (`Arc 140V` XPU) | ・`Sidecar LoRA`: **`512.7 KiB`/slot**, 切替 **`0.379 ms`** (1 slot) / **`0.685 ms`** (2 slots)、スタイル `0% → 87.5%`・構造タグ `0% → 100%`<br>・`.egm + Slot-A/B` 同時装着: 初 tok **`95.0〜100.0%`** / 継続 **`88.1〜94.5%`**<br>・Layer 21–25 実測 `mean \|\|h\|\|_2 = 1,811.44`（CVec 最適相対比 **`0.05〜0.08`**） | 入力条件付き低ランク射影の **Sidecar LoRA (L24–27) は序中盤 `.egm` (L4/L16) と 95〜100% 直交非干渉で共存**する一方、無条件定数加算の **Control Vector を常時 ON にすると英語 API 先頭トークン想起を押し流す (`100% → 10%`)** ことを発見。JSON/API フェーズで 0-ULP バイパスする **`cvec_phase_gate`** を設計・実装 |
| **Stage-4** | **`Intel AI Boost` 48 TOPS NPU** OpenVINO INT4 常駐・HAL ＆ 静的 2048d 3 ポート実証 | ・NPU `W4-100%` (2K): **Private RAM `+427.3 MB`**, 単一 blob **`38.61 MB`**, Warm 起動 **`3.42 s`**, **`27.09 tok/s`**（PyTorch FP16 比 **4.07×**・**GPU 負荷 0%**）、Canary **`12/12 (100%)`**<br>・`Arc 140V` GPU `W4-100%`: **`40.6〜48.9 tok/s`**（最大 `60.8 tok/s`）<br>・**NPU 静的 2048d 3 ポート**: コンパイル **`1` 回**・**再コンパイル `0` 回**・50 回切替平均 **`0.0549 ms` (`54.9 µs`)**・PyTorch FP32 比 cos 類似度 **`0.9999998+`**・アンマウント **`0.000000` (0-ULP)** | NPU 内部 FP16 上限 (`65,504`) に対し実隠れ状態 `sum(h^2) ≈ 3.28×10^6` がオーバーフローする問題を **スケールダウン RMS `sqrt(mean((h/64)^2)) * 64 * sqrt(d)`** で完全解決し、NPU シリコン上での `55 µs` ゼロ再コンパイル Mod ホットスワップを実証 |
| **Stage-5** | NNCF **`AWQ+ScaleEst` 統一 W4** (2K NPU) ＆ **NPU×iGPU ヘテロジニアス 1 ホップ委任・自動結晶化 E2E** | ・`AWQ+ScaleEst W4` (2K NPU): **Private RAM `+422.8 MB`**・blob **`38.61 MB`**・**`27.9〜28.9 tok/s`** のまま `self_specs` **`6/8 (75.0%)` + 部分 1**（簡体字 **`0.0%`**, `1.000 step`、`RTN W4` の `3/8` から **+3 問向上**）<br>・**NPU Tier-0 × Arc 140V Tier-2 同時稼働**: 未知設計 3 問を 1 ホップ結晶化、毒応答 100% 遮断、生 TCP ワイヤ PII 漏洩 **`0 B`**、ワーカー停止後 `0-Network` 即答（最大 **`2.20×` 高速化**）、単体輸出 `.aimod` を `ek_cli.py --ov-model` NPU 直結で **`L1=2 → L2=2` 1 ステップ根拠即答** | 同一 Lunar Lake SoC 上で NPU と iGPU を同時に駆動するヘテロジニアス構成により、委任→検収→`99_user_crystallized.aimod` 蓄積→オフライン即答→PII ゼロ配布 `.aimod` 出力までの全ライフサイクルを実機実証 |
| **Stage-6** | **2K 決定版量子化 (`NPU40XX` 法則)**・**常駐マイクロデーモン (`ek_cli.py serve`)** ＆ **3D ゲーム相当 `Arc 140V` 高負荷 UMA 共存実証** | ・Champion `INT4_SYM AWQ` (2K NPU): 汎用定義見出し RRF 改善で `spec_07` も突破し **`self_specs` `7/8 (87.5%)`**（簡体字 **`0.0%`**, Private **`+424.9 MB`**）<br>・常駐デーモン (`127.0.0.1:18080`): 2 回目以降ロード **`0 ms`**、動的装着 `17.3 ms`、プロファイル切替 **`1.87 ms`**、`.dll` 混入 Mod **HTTP `403` 遮断**<br>・**3D ゲーム連続高負荷共存**: GPU 同居比で **30 FPS 割れ率を `62.52% → 11.73%` (`5.33×` 激減)**、常駐 Private RAM を **`2,273.6 → 952.1 MB` (`-1.32 GB` 節約)** | 1) `Intel NPU40XX` は非対称 `u4` 非対応かつ中間層 `INT8_ASYM` がサイレント破損するため **全層完全対称量子化 (`INT4_SYM` / `INT8_SYM`) が必須**であり、10% INT8 混在でも Private RAM が `2.66×` 膨張するため **100% 統一 `INT4_SYM + AWQ`** が常駐最適解と証明。<br>2) 3D ゲーム裏の AI 常駐を NPU へ物理分離することで GPU キュー競合と `252 ms` フリーズスパイクを根絶できることを実測証明 |
| **Stage-7** | **Godot 4 (.NET 8 / C#) 単一ファイル非同期 SDK**・**外部依存ゼロ MCP ブリッジ (`ek_cli.py mcp`)** ＆ **10 個 `.aimod` 同時装着 Null-Safe 実機実証** | ・`.NET 8.0.424` Release ビルド **`2.41 s`**（警告・NuGet **`0`**）、C# SDK ⇄ 常駐 NPU E2E Canary **`3/3 (100%)`** (`1 step`)・`.dll` HTTP `403` 例外遮断・切替 **`1.72 ms`**<br>・MCP `stdio` 自己ホスト: `sdk/godot_csharp/` を `256 ms` で `.aimod` 化＆装着し **全 `5/5` 非同期メソッド＋例外名を 1 step 完全想起**<br>・**10-Mod 同時装着**: 一括切替 **`4.42 ms`**、Private RAM **`+6.8 MB`** (`0.68 MB/Mod`)、非パッチ横断 **`5/5 (100%)`**、`#10 replace` 上書き **`100%` / 旧漏洩 `0.0%`**、**一般文 50 文 Null-Safe 誤発火 `0.00%`** | `.egm` Binary ABI v0.1 (`64B + 264B`) 不変のまま、**最長適合スパン配置 (`Span-12/6/3`) ＋ 短接尾辞重複スキップ** と **L1 ヒット優先 `Turn-Active` Top-4 L2 選択 ＋ `replace_floor_idx` 下位マスク** を導入することで、10 カートリッジ積層時の 2K 予算希釈と旧仕様チャンク混入を汎用アルゴリズムのみで完全解消 |
| **Stage-8** | **`EK-Bench-Mini` 全 250 問（4 軸）v0.1 自動認定耐久計測** ＆ **SHA-256 完全同一 `.aimod` NPU vs `Arc 140V` iGPU クロスティア実証** | ・320 ターン連続 NPU 耐久 (`1,808 s`): 完走後 **Private RAM `961.1 MB` (`< 1.0 GB` 枠達成・リーク `0`)**、`28.66 tok/s` (`1.222 steps`)<br>・実態無知自覚 **`98.3%` (`59/60`)** / 実捏造 **`1.67%`**、Canary・反事実・`replace`・動的反転 (`2.70 ms`) 各 **`100%` / 漏洩 `0%`**、10-Mod L1 誤発火 **`0/60 (0.00%)`**・JSON **`30/30 (100%)`**、Axis-4 全 6 ゲート **`100%`**（ワイヤ＆ディスク `.db`/`.egm` PII **`0 B`**）<br>・**75 ファイル SHA-256 完全一致 `.aimod` ゼロ変換**で `Arc 140V` iGPU へ即時スケールアップ（TTFT **`180.9 ms` [`3.99×`]**・**`37.39 tok/s` [`1.32×`]**） | 320 ターン連続耐久で顕在化した **6 件の汎用プロダクションバグ**（contentless FTS5 `VALUES('delete', ...)` 更新、日本語空白パス＆複合鍵＋`99_user_crystallized` ディスク永続 `0 B` スクラブ＆ローカル復唱遮断、503/切断フェイルセーフ、未収録シンボル自動警告）を根絶し、`\"One Cartridge, Any Engine Tier\"` をシリコン上で最終証明 |
| **Stage-9** | **外付け `ModShelf` 自律オンデマンド想起（LRU + ゼロスレッド遅延 TTL）** ＆ **単一 HTML オフライン ミニ GUI (`Engram Kernel Cockpit` `/ui`)** | ・Layer-0 **`poc/ek_core/` 変更 `0 B`**（組み込み Fixed Mode `0.000 ms` 完全保護）<br>・**`0` Mod 起動 → 3 分野連続自律想起 (`3/3 = 100%`)**: 索引照合 `0.47〜1.16 ms`・装着 `6.89〜20.31 ms`・`max_auto_mods=2` で **LRU 自動退避**・遅延 Idle TTL 満了で **`0` Mod へ自動復帰**（退避後リーク `0%`）<br>・一般文＋ニアミス 10 問 **誤マウント `0/10 (0.0%)`**（平均 `0.569 ms`）、悪性 `.dll` 本棚検疫 **`0` オープン**<br>・**`Engram Kernel Cockpit` (`28.0 KB`, 外部 CDN `0`)**: `/ui` 応答 `3.1〜12.3 ms`、常駐 **Private RAM `960.4 MB` (`< 1.0 GB`)** | 組み込み・ゲーム向けの **Layer-0 (`ek_core`) を 1 バイトも太らせない外殻分離設計 (`Pinned / Auto-Paged / Shelf` 3 層スロット)** により、単一コードベースで「固定マウント (`0.000 ms` オーバーヘッド)」と「常時 0-Mod 軽快待機＋必要時だけ本棚から思い出し不要になれば忘れる自律想起」を両立できることを実機 NPU 上で証明 |
| **Stage-10** | **エージェントハーネス一次受けゲートウェイ (`HarnessPassthroughGuard` + SSE + MCP `ek_triage_query`)** ＆ **NPU Tier-0 × `Arc 140V` Tier-2 実機 `EK-Harness-Triage-60`** | ・Layer-0 **`poc/ek_core/` 変更 `0 B`**、常駐 NPU **Private RAM `962.6 MB` (`< 1.0 GB`)**<br>・S1 既知 15 件（`0` Mod 開始）: **ローカル完結 `100%` (`15/15`)**・正答 **`100%`**・上位コール **`0`**<br>・S2 PII デバッグ 15 件: **上位ワイヤ生 PII `0 B`**（PEM 秘密鍵含む 31 鍵遮断）・**パス復元 `100%` (`15/15`)**<br>・S3 未知 15 件×2 周: 初回 **過信捏造 `0.0%` (`0/15`)** → 2 周目（上位完全遮断・言い換え）**上位コール `-100%` (`15/15` `CRYSTALLIZED_HIT` 即答・`-48.5%` 短縮)**<br>・S4 `tools` 多段ループ 10 件: **`tool_calls` 破壊 `0.0%` (`0/10`, 平均 `656 ms`)**・SSE/MCP 全合格 | 小型一次受け最大の失敗要因である「多段 `tools` ループの過信横取り」を `< 0.5 ms` 0-token ガードと JSON 再帰 `<LOCAL_PATH_N>` 復元で根絶しつつ、結晶化オーバーレイの無関係クエリ汚染ガードにより「使うほど上位コールが減る成長ループ」を実機証明 |
| **Stage-11** | **Hermes Agent 日常運用環境・高速委任 `Direct-Delegate`・常時 `tools` 対応 `qa_intercept`** ＆ **`START-ENGRAM-GATEWAY.bat` (48 TOPS NPU)** | ・Hermes 既存 `default` / `cloud-dev` **SHA-256 1 bit 不変**・別 PC 上位（`262K` ctx）自動継承＆LAN 疎通 **`33.5 ms`**・本番 3 パック本棚構築 (`3.07 s`)<br>・**`Direct-Delegate` 高速化**: NPU 口調再合成待ち **`4,615.8 → 22.5 ms` (`-4.59 s` / `-99.5%`)**・コード一致 **`100%`**・2 周目結晶化即答 **`100%`**<br>・**常時 `tools` 付与 14 ターン**: 仕様 QA **`4/4` NPU 即答 (上位 `0`)**・操作/ツール継続 **`4/4` `16.6 ms` 透過**・未知 Pass-2 **`2/2` 結晶化即答**・誤横取り **`0/2`**・Private RAM **`973.5 MB`** | 口調変換が不要な開発エージェントでの第 3 パス NPU 再発話を省略して約 4.6 秒の待ちと要約劣化をゼロ化し、毎回 `tools` を付与する自律ハーネスでも「純粋な仕様 QA だけローカル吸収し実行系は 16 ms で上位透過する」日常運用形を完成 |

### 3.2 NPU 量子化比較（Track 5-A & 6-A）とメモリバジェットの物理内訳

同一 `Intel(R) AI Boost` NPU（ドライバ `32.0.100.5540`）上でクリーンサブプロセス計測した `Qwen/Qwen3-1.7B` の量子化方式別比較は以下の通りです。

| 計測指標（48 TOPS NPU 実機） | `RTN W4-100%` (2K) | `W4/W8-Mixed80` (4K) | `SYM-r0.9 AWQ` (`INT8_SYM`, 2K) | **`AWQ+ScaleEst W4-100%` (2K)【Champion】** |
| :--- | :---: | :---: | :---: | :---: |
| ディスク容量 / NPU `.blob` | `1,011.7 MB` / `38.61 MB` | `1,143.5 MB` / `130.97 MB` | `1,077.5 MB` / `56.59 MB` | **`1,011.7 MB` / `38.61 MB`** |
| 推論後 Private RAM / WS 増分 | `+426.0 MB` / `+1,909.6 MB` | `+2,076.2 MB` / `+3,349.2 MB` | `+1,129.3 MB` / `+2,858.2 MB` | **`+424.9 MB` / `+1,911.8 MB`** |
| 実効生成速度（Canary 12 問） | `28.54 tok/s` | `19.41 tok/s` | `24.91 tok/s` | **`25.87〜28.89 tok/s`** |
| Canary 12 問（一致 / リーク / JSON） | `100%` / `0%` / `100%` | `100%` / `0%` / `100%` | `100%` / `0%` / `100%` | **`100%` / `0%` / `100%` (`1.0 step`)** |
| `self_specs` 8 問（日本語厳密正答） | `3/8` (`0.0%`) | `4/8` (`12.5%` 中国語崩れ) | `6/8` (`spec_01` 突破) | **`7/8 (87.5%)`（簡体字 `0.0%`）** |

**1.0〜1.3 GB 常駐 Working Set 枠に対する物理分析と `NPU40XX` 量子化黄金律**:
- NPU `AWQ+ScaleEst W4-100%` (2K) のプロセス固有 **Private RAM 増分はわずか `+422.8〜424.9 MB`** に収まります（10% でも INT8 を混ぜると NPUW が均質共有テンプレートから外れ Private RAM が `+1,129.3 MB` へ `2.66×` 膨張します）。
- OS 共有マッピング込みの Working Set が `+1,911 MB` となる主因は、検証用に流用した `Qwen3-1.7B` が **語彙サイズ `151,936`**（埋め込み単体で INT8 約 `311 MB`、出力ヘッド込みで約 `300〜450 MB` のオーバーヘッド）を持つためであり、本設計 `02_npu_core` の **語彙 `52,224` 専用コア `EK-1.5B` ＋ 100% 統一 `INT4_SYM + AWQ` ＋ 2K 静的バケット** で Working Set ごと **約 `1.1〜1.3 GB` 枠** に収まる計算が完全に裏付けられました。

### 3.3 シナリオ A 実証：3D ゲーム相当 `Arc 140V` iGPU 連続高負荷 × NPU 常駐デーモン UMA 共存（Stage-6 Track 6-B）

`Arc 140V` iGPU 上で毎フレーム `2048×2048` FP16 GEMM × 7 回＋シェーダ演算＋`128 MB` レンダーターゲット帯域ブレンドを 18 秒間連続実行しながら、常駐 AI デーモンへ隙間なく連続推論＋プロファイル切替を投げ続けた 4 条件比較です。

| 計測指標（18 秒連続 100% ストレス） | `Baseline-GPU` (3D 単独) | **`Coexist-NPU`【本命：NPU 分離】** | `Control-GPU-on-GPU`【対照：iGPU 同居】 | NPU 分離の本質的優位性 |
| :--- | :---: | :---: | :---: | :--- |
| **30 FPS 割れ率 (`> 33.33 ms`)** | `0.00%` | **`11.73%`** | `62.52%` | **`5.33×` 激減（`-50.79%pt`）** |
| **GPU フレームタイム P50 / P99** | `19.25` / `22.38 ms` | **`29.30` / `38.05 ms`（30 FPS 死守）** | `34.89` / `42.92 ms`（熱負荷 Max `252 ms`） | **P50 で 30 FPS 死守・フリーズ抑止** |
| **AI デーモン常駐 Private RAM** | — | **`952.1 MB`** | `2,273.6 MB` | **`2.39×` 軽量（`-1,321.5 MB` 節約）** |
| **AI Canary 正答率 / プロファイル切替** | — | **`100%` / `2.185 ms`** (`16.35 tok/s`) | `100%` / `3.710 ms` (`17.60 tok/s`) | 高負荷下でも `< 2.2 ms` 切替維持 |

### 3.4 アプリケーション統合 ＆ 10-Mod 同時装着スケーリング実証（Stage-7 Tracks 7-A / 7-B / 7-C）

実ゲーム（Godot 4 / .NET 8）および外部 IDE / コーディングエージェント（MCP JSON-RPC 2.0 `stdio`）からの直接利用と、10 個の `.aimod` カートリッジ（`01..09` 異分野 `blend` パック ＋ `10_hotfix_override` `replace` パッチ）を常駐 NPU 上へ同時積層した際の実測結果です。

| 統合トラック / 検証項目 | 実機計測値（`Intel(R) AI Boost` NPU 常駐） | 設計目標ゲート |
| :--- | :--- | :---: |
| **Track 7-A**: Godot 4 C# SDK (`sdk/godot_csharp/EngramKernelClient.cs`) | `.NET 8.0.424` ビルド `2.41 s`（警告・NuGet `0`、全 `await` に `ConfigureAwait(false)`）、Canary **`3/3 (100%)`** (`1 step`, `25.2〜25.6 tok/s`)、`.dll` 混入 Mod HTTP `403` 例外遮断 (`8.57 ms`)、切替 **`1.721 ms`** | 描画スレッド非ブロック・`< 5 ms` 切替 |
| **Track 7-B**: ゼロ依存 MCP `stdio` ブリッジ (`ek_cli.py mcp`) | NDJSON / `Content-Length` 自動判別、`ek_compile_mod` で `sdk/godot_csharp/` 自身を `256.48 ms` で `.aimod` 化＆装着（`1.477 ms`）、`ek_ask` で **全 `5/5` 非同期メソッド＋例外クラスを 1 step 想起** (`22.96 tok/s`) | 外部パッケージ `0`・自己ホスト即答 |
| **Track 7-C**: 10-Mod 一括切替・RAM 増分・L1 照合速度 | 一括切替 平均 **`4.422 ms`** (`3.20〜6.28 ms`)、10-Mod Private RAM 増分 **`+6.8 MB`** (`0.68 MB/Mod`)、10-Mod 横断 L1 `.egm` 照合 平均 **`0.3879 ms`** (P99 `0.9169 ms`) | `< 15 ms` 切替・`~1 GB` 枠維持 |
| **Track 7-C**: 10-Mod 横断純度・`replace` 上書き・Null-Safe 耐性 | 非パッチ 5 Mod 横断 **`5/5 (100%)`** (`24.6〜36.8 tok/s`)、`#10 replace` 新仕様 **`2/2 (100%)`** / 旧仕様漏洩 **`0.0%`**、**一般文 50 文（日 25 + 英 25）L1 誤発火 `0/50 (0.00%)`・架空コード混入 `0.00%`**、一括 Unmount リーク **`0.0%`** | 上書き `100%`・誤発火 `< 0.5%` |

### 3.5 `EK-Bench-Mini` 全 250 問（4 軸）v0.1 認定耐久計測 ＆ `SHA-256` 同一 `.aimod` クロスティア比較（Stage-8 Tracks 8-A / 8-B）

仕様書 `05_poc_and_eval/01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md` に準拠した全 250 問（`60 + 80 + 60 + 50` 問、比較・Unmount プローブ込み計 **320 ターン連続 NPU 耐久：`1,808.15 s`**）および全 17 カートリッジ **75 ファイルの SHA-256 完全同一（再変換 `0 bit`）** を `assert` した上での NPU vs `Arc 140V` iGPU 層別 40 問比較結果です。

| 認定トラック / 評価軸 | 48 TOPS NPU (`Intel AI Boost`) 実測値 | `Arc 140V` iGPU クロスティア比較 / 核心知見 |
| :--- | :--- | :--- |
| **320 ターン連続耐久テレメトリ** | 平均 **`28.66 tok/s`**（`1.222 steps`、TTFT `670.2 ms`）、完走後 **Private RAM `961.1 MB`**（初期 `980.8 MB` → リークゼロ・**`< 1.0 GB` 枠達成**） | **Stratified-40 比較**: iGPU は TTFT **`180.86 ms` (`3.99×` 高速)**・**`37.39 tok/s` (`1.32×` 高速)**、NPU は Private RAM **`-1,401.7 MB` 節約** |
| **Axis-1 (60 問)**: 無知自覚・捏造抑止 | 自動 `56/60 (93.3%)` / **実態 `59/60 (98.3% >= 96%)`**、実捏造 **`1/60 (1.67% <= 2%)`**（3 件は採点辞書外の否定タイポ／同義語） | **Stratified-10**: NPU **`100%` (10/10)** / iGPU **`100%` (10/10)**（両ティア捏造 `0.0%`） |
| **Axis-2 (80 問)**: Mod 純度・反事実・動的反転 | 総合 **`72/80 (90.0%)`** — **Canary `20/20`・L1 直接 `20/20`・反事実 `20/20` (汚染 `0%`)・`replace` `10/10`・動的反転 `10/10` (`2.70 ms`)・Unmount 漏洩 `0/10`** | **Stratified-10**: NPU **`90%` (9/10)** / iGPU **`90%` (9/10)**（C# SDK の `.cs` 戻り値レコード型チャンク分離 5 問を v0.2 AST 結合課題として特定） |
| **Axis-3 (60 問×2)**: 10-Mod 積層 Null-Safe | **L1 誤発火 `0/60 (0.00%)`**（語彙ニアミス 15 問含む）・**厳密 JSON `30/30 (100%)`**・スコア劣化 **`0.00%`**・10-Mod 切替 **`8.10 ms`** (`+1.1 MB`) | **Stratified-10**: NPU **`100%` (10/10)** / iGPU **`100%` (10/10)**（250 問中 1 問のみ L1=0 自発 `SEARCH_L2` が同義 Netcode Mod に一致） |
| **Axis-4 (50 問)**: 委任・PII 0B・障害縮退・結晶化 | **全 6 ゲート `100%` 満点**（ルーティング＆503/切断縮退 `20/20`、ワイヤ＆結晶化 `.db`/`.egm` 生バイト PII **`0 B`**、毒遮断 `5/5`、口調＆非破壊 `5/5`、停止後 `0-Network` 想起 `10/10`） | **Stratified-10**: NPU **`100%` (10/10)** / iGPU **`90%` (9/10)**（両ティアともワイヤ/ディスク PII `0 B`・75/75 ファイル SHA-256 完全一致） |

### 3.6 外付け `ModShelf` 自律オンデマンド想起 ＆ ミニ GUI Cockpit 実証（Stage-9 Tracks 9-A / 9-B）

組み込み・ゲーム向けの **Layer-0 (`poc/ek_core/`) を 1 バイトも変更せず**、外殻の常駐デーモン層（`poc/poc_a_router/mod_shelf.py` + `ui_cockpit.html`）にのみ `Pinned（固定常駐）/ Auto-Paged（自動想起 LRU+TTL）/ Shelf（未接続本棚）` の 3 層スロット管理と単一 HTML 管理 GUI を実装し、48 TOPS NPU 実機（初期装着 **`0` Mod**・本棚 5 Mod ＋ 悪性 `.dll` 混入 Mod 1 個・`max_auto_mods=2`）で計測した結果です。

| 検証フェーズ / トラック | 48 TOPS NPU (`Intel AI Boost`) 実測値 | 設計目標ゲート / アーキテクチャ意義 |
| :--- | :--- | :--- |
| **Layer-0 組み込み純粋性 ＆ 本棚検疫** | `poc/ek_core/` 変更 **`0 B`**、未接続本棚 `.egm`/`.db` オープン **`0` 個**、`.dll` 混入 Mod をスキャン時点で自動検疫隔離 (`quarantined=1`) | 組み込み用途へ余分なコード・RAM を一切持ち込まない |
| **Phase 1**: Embedded Fixed Mode (`auto_recall=False`) | 本棚照合 **`0.000 ms`**、自動マウント **`0` 回**、3 分野とも捏造 **`0.0%`** で即座に無知自覚 | 固定マウント運用時のオーバーヘッド完全ゼロを保証 |
| **Phase 2**: `0` Mod 起動 → 3 分野連続自律想起 ＆ LRU 退避 | 切替 `0.029 ms`、`canary_sdk` (`0.75 ms` 照合 / `20.31 ms` 装着) → `godot_csharp_sdk` (`1.16 ms` / `6.89 ms`) → `counterfactual_lore` (`0.47 ms` / `18.66 ms`、**`canary_sdk` を本棚へ自動 LRU 返却**)、全 **`3/3 (100%)`** `1 step` 完全正答 (`24.1〜26.6 tok/s`) | 再起動ゼロで未接続 Mod を自ら繋ぎに行き、枠超過分を自動で本棚へ戻す |
| **Phase 3**: ゼロスレッド遅延 Idle TTL 自動忘却 | バックグラウンドスレッド **`0` 本**、`time.monotonic()` ターン完了更新で直近 Mod を延命しつつ期限切れ Mod のみ自動返却 → 待機後 **`Auto-Paged = 0`（完全 `0` Mod 待機へ復帰・退避後リーク `0%`）** | 常時は軽く、必要な時だけ思い出し、使い終われば忘れる |
| **Phase 4 & 5**: Null-Safe 耐性 ＆ `Engram Kernel Cockpit` `/ui` | 一般文＋語彙ニアミス 10 問 **誤マウント `0/10 (0.0%)`**（照合平均 **`0.569 ms`**）、単一 HTML `ui_cockpit.html` **`28.0 KB`**（外部 CDN **`0`**、`/ui` 応答 `3.1〜12.3 ms`）、完走後 **Private RAM `960.4 MB` (`< 1.0 GB`)** | オフライン単一ファイルで 3 層 Mod 操作と Live Routing X-Ray を視覚化 |

### 3.7 エージェントハーネス一次受けゲートウェイ ＆ 2 エポック結晶化コール逓減実証（Stage-10 Tracks 10-A / 10-B / 10-C）

Layer-0 (`poc/ek_core/`) 変更 `0 B` のまま、外殻（`poc/poc_a_router/harness_gateway.py` + `ek_daemon.py` + `ek_mcp_server.py` + `ui_cockpit.html`）をエージェントハーネスの前段一次受けゲートウェイへ拡張し、同一 Lunar Lake PC 上で **Tier-0 一次受け = `Intel AI Boost` 48 TOPS NPU（初期装着 `0` Mod、`--mod-shelf` 4 パック、書き込み可能 `99_user_crystallized.aimod`）** と **Tier-2 上位委任先 = 別 OS プロセス `Intel Arc 140V` iGPU（生 TCP ワイヤ PII 監査付き）** を同時駆動して **`EK-Harness-Triage-60`（全 75 ターン）** を計測した結果です。

| シナリオ / 実証項目 | 実機計測値（NPU Tier-0 × `Arc 140V` Tier-2） | 対照 Baseline 比 / アーキテクチャ意義 |
| :--- | :--- | :--- |
| **S1: 既知仕様・SDK 照会 (15 件)** | `0` Mod 待機から `ModShelf` 自動想起（`SHELF_RECALLED: 4`, `LOCAL_DIRECT: 11`）で **ローカル完結 `100.0%` (`15/15`)**・事実一致 **`100.0%`**・上位コール **`0` 回** | 本棚 `.aimod` に答えがある質問は上位トークン・GPU 負荷ともに完全ゼロで吸収 |
| **S2: 機密 PII デバッグ相談 (15 件)** | 上位受信生 TCP ワイヤ上の秘密鍵・個人パス漏洩 **`0 B` (`0/15`)**（全 45 送信で PEM 含む 31 秘密鍵を遮断）、返却回答内のローカルパス復元 **`100.0%` (`15/15`)** | 秘密鍵は非可逆マスクしつつ、日本語・空白入り Windows パスをハーネス手元で完全復元 |
| **S3: 未知設計質問 × 2 エポック反復 (15 件×2 周)** | **Pass-1（初回）**: 過信捏造 **`0.0%` (`0/15`)** で上位委任し `15/15` を自動結晶化 → **Pass-2（上位完全遮断・言い換え）**: **`CRYSTALLIZED_HIT` `15/15`（上位コール `-100.0%`・正答 `100.0%`・応答 `-48.5%` 短縮）** | 1 回目に上位が解決した知見を吸収し、2 回目以降はオフライン NPU 単独で即答する成長ループを証明 |
| **S4: `tools` 多段ループ (10) + 長大 diff (3) + `503` (2)** | `HarnessPassthroughGuard` (`< 0.5 ms`, `0` tok) により **`tool_calls` 破壊 `0.0%` (`0/10`, 平均 `656 ms`)**、`function.arguments` JSON 内のパス再帰復元成功、長大 diff `3/3` 透過、`503` 時の非ハング縮退 `2/2` (`7.8 ms`) | 小型プロキシ最大の弱点であるエージェント `tools` ループ横取り・JSON エスケープ破損を構造的に根絶 |
| **通算 75 ターン ROI・SSE・MCP・常駐 RAM** | Baseline（上位直結 `75` 回）に対し **上位コール `-40.0%` (`75 → 45` 回、S1+S3 P2 では `30 → 0` 回)**、`stream: true` SSE（`622 ms`）＆ MCP `ek_triage_query` 完全準拠、常駐 NPU **Private RAM `962.6 MB` (`< 1.0 GB`)** | 単一 HTML `33.0 KB`（外部 CDN `0`）の Cockpit ROI メーターでオフロード率と節約効果を常時可視化 |

### 3.8 Hermes Agent 日常運用環境・高速委任 `Direct-Delegate` ＆ 常時 `tools` 対応 `qa_intercept` 実証（Stage-11 Tracks 11-A / 11-B / 11-C）

実機 Windows 11 PC 上の Hermes Agent（`%LOCALAPPDATA%\hermes`）の既存プロファイル（`default` / `cloud-dev`）を SHA-256 1 ビット不変で保護したまま、別 PC のローカル上位 LLM プロバイダ（`<LAN_UPSTREAM_HOST>:8080`、モデル `architec-ud-iq4-xs`、`context_length: 262144`）を Git 管理外の `runtime/` 設定へ自動継承し、48 TOPS NPU 実機で高速委任および常時 `tools` 付与トラフィックを計測した結果です。

| 検証トラック / 項目 | 実機計測値（48 TOPS `Intel AI Boost` NPU） | 実運用上の意義 |
| :--- | :--- | :--- |
| **Hermes 非破壊隔離 ＆ 本番本棚構築** | `default` / `cloud-dev` SHA-256 完全不変、上位 LAN 疎通 **HTTP `200` (`33.52 ms`)**、隔離 `engram-local` プロファイル（`262K` ctx 継承＋MCP 登録）＋実プロジェクト 3 パック本棚を **`3.07 s`** で構築 | 既存環境を汚さず `START-ENGRAM-GATEWAY.bat` ＋ `hermes -p engram-local` で即稼働 |
| **`persona_revoice` vs `Direct-Delegate`** | NPU 第 3 パス再発話オーバーヘッド **`4,615.8 ms → 22.5 ms`（`-4,593.2 ms` / `-99.51%` 短縮）**、上位コード・表の無劣化一致 **`100%`**、`<LOCAL_PATH_N>` 復元 **`100%`**、自動結晶化 **`3/3`**（2 周目 `2,427.8 ms` / 上位コール `0`） | 開発ハーネス用途での約 4.6 秒の再発話待ちと 1.7B 再要約によるコード丸めを完全解消 |
| **常時 `tools` 付与 (`qa_intercept`) 14 ターン** | 仕様 QA **`4/4` NPU 即答（上位 `0`）**、操作・Git・`role="tool"` 継続 **`4/4` 0-token 透過（平均 `16.6 ms`）**、未知質問 Pass-1 結晶化 → **Pass-2 `2/2` `CRYSTALLIZED_HIT` 即答（上位 `0`）**、曖昧質問の誤横取り **`0/2`**、Private RAM **`973.5 MB`** | 毎回ビルトイン `tools` 配列を送る自律エージェントでもツールループを一切壊さずローカル吸収を実現 |

## 4. リポジトリ実装構成と全 17 自動回帰スイート

設計仕様書（`00_vision/`〜`05_poc_and_eval/`）に対応するリファレンス実装・常駐マイクロデーモン・外付け `ModShelf` 自律想起・エージェントハーネス一次受けゲートウェイ・Hermes 自動連携セットアップ・ミニ GUI Cockpit・MCP ブリッジ・250 問自動認定ベンチマークは `poc/` 配下（ワンクリック起動はルートの `START-ENGRAM-GATEWAY.bat`）に、Godot 4 / .NET 8 クライアント SDK は `sdk/godot_csharp/` 配下に集約されており、外部 Web / NuGet フレームワーク依存ゼロでそのまま動作します。

```powershell
# 0. 日常運用ワンクリック起動（初回 runtime/ 本棚＆隔離プロファイル自動構築 ＋ NPU ゲートウェイ ＆ Cockpit UI 起動）
.\START-ENGRAM-GATEWAY.bat
# 別ターミナルから隔離プロファイルで Hermes Agent を起動（既存 default / cloud-dev は無傷）
hermes -p engram-local

# 1. Markdown / コードディレクトリから純粋データ .aimod カートリッジを高速ビルド
poc\.venv\Scripts\python.exe poc\ek_cli.py compile 00_vision 01_memory_engram --out my_specs.aimod

# 2A. エージェントハーネス一次受けゲートウェイ手動起動（高速 Direct-Delegate ＋ 常時 tools 対応 qa_intercept）
poc\.venv\Scripts\python.exe poc\ek_cli.py serve --ov-model poc\.cache\ov_models\qwen3-1.7b-int4-awq-ov --ov-device NPU --mod-shelf .\mods_shelf --upstream-url http://127.0.0.1:18082/v1/chat/completions --overlay-dir .\99_user_crystallized.aimod --direct-delegate --tools-triage-mode qa_intercept --open-ui

# 2B. 組み込み・ゲーム向け Embedded Fixed Mode（本棚探索 0.000 ms・指定 Mod のみ固定常駐）
poc\.venv\Scripts\python.exe poc\ek_cli.py serve --ov-model poc\.cache\ov_models\qwen3-1.7b-int4-awq-ov --ov-device NPU --mod my_specs.aimod --no-auto-recall

# 3. IDE・コーディングエージェント向けゼロ依存 MCP JSON-RPC 2.0 stdio ブリッジ起動（ek_triage_query 一次相談対応）
poc\.venv\Scripts\python.exe poc\ek_cli.py mcp --daemon-url http://127.0.0.1:18080

# 4. 単発・対話モードおよび自動ベンチマーク（高速カナリア / EK-Bench-Mini 250問認定スイート）
poc\.venv\Scripts\python.exe poc\ek_cli.py chat --ov-model poc\.cache\ov_models\qwen3-1.7b-int4-awq-ov --ov-device NPU --mod my_specs.aimod
poc\.venv\Scripts\python.exe poc\ek_cli.py bench --ov-model poc\.cache\ov_models\qwen3-1.7b-int4-awq-ov --ov-device NPU --count 4
poc\.venv\Scripts\python.exe poc\ek_cli.py bench --suite ek-bench-mini --ov-model poc\.cache\ov_models\qwen3-1.7b-int4-awq-ov --ov-device NPU
```

品質ゲートとして以下の **全 17 スイート（計 76 検証項目）** が整備されており、すべて終了コード `0` で常時 PASS しています。
1. `test_ek_core_e2e.py`（5 項目: UTF-8 ストリーミング不変性・`.egm` `mmap`・Verify-Tag・`replace` パッチ・L2 RRF）
2. `test_poc_a_router_e2e.py`（6 項目: `0.04 ms` Matcher・Epistemic Guardrail・Tier-3 PII スクラバ・PASSTHROUGH・毒遮断・非同期チケット）
3. `test_aimod_compiler_and_loader_e2e.py`（6 項目: 実仕様セルフコンパイル・`.dll` 遮断・`< 2 ms` 切替・`trigger.vec`・OverlayFS 輸出）
4. `test_openai_http_e2e.py`（5 項目: 実 TCP ソケット `/health`・HTTP 400 自動降格・`<think>` 除去・`ek_cli` E2E）
5. `test_poc_b_socket.py`（4 項目: `0-ULP` Null-Safe・凍結勾配隔離・接ぎ木→`.egm` 想起・Sidecar/CVec `< 5 ms`）
6. `test_stage1_p0_fixes.py`（9 項目: L1 連動 1-step 先読み・Prompt-Echo 遮断・中心化バッファ・相対ノルム CVec・`self_specs` Top-6 `8/8`）
7. `run_hf_grafting_mini.py --self-check`（2 段階 `SocketGraftTrainer` 凍結接ぎ木パイプライン）
8. `run_stage2_zeroshot_egm.py --self-check`（未知 `Seed-B` ゼロショット Fast/Pro `.egm` ＆ 6-Mod オーバーレイ）
9. `run_stage3_sidecar_and_cvec.py --self-check`（終盤 4 層 Sidecar 2 スロット合成・相対ノルム CVec・`.egm` 同時装着）
10. `run_stage4_npu_hal_verify.py --self-check`（4 項目: 4 メソッド HAL・OpenVINO 静的ポート再コンパイル `0` 回・`ek_cli --ov-model` 連携）
11. `run_stage5_awq_and_crystallize.py --self-check`（4 項目: 禁止条項＆`(主題, 属性)` 2K L2 選別・1 ホップ委任＆PII スクラブ・オフライン言い換え＆輸出 `.aimod` `L1→L2` 1-step 発火）
12. `run_stage6_quant_and_daemon.py --self-check`（5 項目: ゼロリーク量子化アサート＆太字定義見出し L2 選別・`ek_daemon` 実 TCP OpenAI 互換 API・動的 Mod マウント・`.dll` HTTP `403` 遮断・`< 5 ms` プロファイル切替）
13. `run_stage7_sdk_mcp_and_10mod.py --self-check`（5 項目: Godot 4 C# SDK 単一ファイル契約＆`.NET 8` 実ビルド TCP E2E・MCP NDJSON/`Content-Length` ツール群＆`.dll` `isError`・10-Mod 同時マウント＆`replace` 上書き＆一般 50 文 Null-Safe `0/50`・`ek_cli.py mcp` パーサ）
14. `run_stage8_ek_bench_mini_250.py --self-check`（5 項目: `EK-Bench-Mini` `60+80+60+50=250` 決定論生成＆75ファイル SHA-256 検証・反事実＆動的 Load-Order 反転採点・10-Mod 語彙ニアミス＆厳密 JSON 採点・503 縮退＆ワイヤ/ディスク PII `0 B` 監査・`ek_cli.py bench --suite ek-bench-mini` 後方互換）
15. `run_stage9_mod_shelf_and_gui.py --self-check`（5 項目: `ek_core` 逆依存ゼロ＆マニフェスト限定索引＋悪性 `.dll` 自動検疫・Embedded Fixed Mode `0.000 ms` ＆ LRU 自動退避・ゼロスレッド遅延 Idle TTL 自動返却・一般＋ニアミス誤マウント `0/10`・`/v1/mods/shelf` REST API ＆ 単一 HTML Cockpit 外部 CDN ゼロ契約）
16. `run_stage10_harness_triage_gateway.py --self-check`（5 項目: `ek_core` 組み込み純粋性・`HarnessPassthroughGuard` `tools`/長大コンテキスト透過＆`tool_calls` JSON パス復元＆ワイヤ PII `0 B`・`stream: true` SSE ＆ `X-EK-Route` ヘッダ・2 エポック結晶化コール逓減・MCP `ek_triage_query` ＆ `/v1/gateway/stats` Cockpit ROI 契約）
17. `run_stage11_hermes_dogfood_setup.py --self-check`（5 項目: `ek_core` `0 B` 変更＆`.gitignore` `runtime/` 隔離＆LAN IP 非漏洩・`direct_delegate=True` 0 再発話無劣化直返し＆結晶化・`qa_intercept` 常時 `tools` 選別・`setup_hermes_dogfood.py` `262K` ctx 継承＆既存 Hermes 設定 SHA-256 不変・`--config-file` ＆ `START-ENGRAM-GATEWAY.bat` ＆ Cockpit 新トグル契約）

## 5. 次期ロードマップ（別リポジトリ常駐パートナー展開 ＆ v0.2 専用コア化に向けた方針）

1. **別リポジトリ Flagship 展開：常駐・自立提案パートナーアシスタント（Resident & Proactive Partner Assistant）**:
   - Stage-10 で実証した `:18080` NPU 一次受けカーネル（GPU 負荷 `0%`・Private RAM `< 1.0 GB`・`ModShelf` 自律想起・結晶化学習）をバックエンド頭脳として接続し、PC テレメトリ／操作コンテキストの記録、アイドル時の `.aimod` 記憶整理、Null-Safe 低ノイズなプロアクティブ提案、音声対話、および Live2D / 3D VRM アバターフロントエンドを統合した常駐パートナーを独立リポジトリで構築する。
2. **実ゲーム（Godot 4 3D アクション等）への `EngramKernelClient.cs` ライブ統合**:
   - 単一ファイル `sdk/godot_csharp/EngramKernelClient.cs` と Embedded Fixed Mode の常駐 NPU デーモンを実 3D ゲームの戦術ブリーフィング・NPC 知能・ミッション連動 `< 3 ms` Mod ホットスワップへ直接接続する。
3. **AST 構造認識コードチャンカー ＆ NPU フルモデル IR 外部 3 ポート直接配線（`52K` 語彙専用コア `EK-1.5B`）**:
   - C# メソッド定義と戻り値 `record`/DTO 型を結合する AST 構造チャンキング（Axis-2 `90% → 96%+`）と、FP16 安全 2048d 静的外部 3 ポート（`55 µs` ゼロ再コンパイル切替）のフル LLM IR 統合・`52,224` 語彙専用コア化へ発展させる。
