[English](./README.md) | [日本語](./README.ja.md)

# engram-kernel-ai（`v1.0.0` GA — Production-Ready Microkernel Modding AI）

**基礎は最小、拡張幅は最大級！** — 肥大化する単一 LLM を脱却し、軽量 NPU 常駐コアに純粋データ `.aimod`（知識・言語・画面 OCR/通訳・ツール委任）を `0.013 ms` で後付け。薄型ノート PC から上位 GPU まで同一資産で動くマイクロカーネル AI ランタイム（`NPU → GPU → CPU` 自動対応）。

> *「One Cartridge, Any Engine Tier」— コアは推論・無知自覚・ルーティング・ツール制御のみに徹し、知識・言語・人格・専門スキルはすべて純粋データ Mod として外付けする。*

![engram-kernel-ai Architecture Overview](./06_reports/assets/engram_kernel_architecture_overview.svg)

---

## なぜ Modding AI なのか？（30秒でわかる特徴）

従来のモノリス型 LLM は、事実知識・言語表現・人格をひとつの巨大な重み行列に詰め込むため、IDE・Web 会議・制作アプリからメモリや CPU/GPU・バッテリーを奪い、用途を切り替えるたびにモデル全体の再ロードが必要でした。

`engram-kernel-ai` は AI を **凍結マイクロカーネル推論コア** と **着脱可能な純粋データ `.aimod` カートリッジ** へ分離します。

- **One Cartridge, Any Engine Tier**: 同一の `.aimod` パッケージ（UTF-8 `.egm` Engram スロット・SQLite FTS5 `.db`・`Sidecar LoRA r=16`・`4 KiB` Control Vector）を、NPU（`Tier-S`）・iGPU/dGPU・上位エンジン層で変換ゼロのまま共用できます。
- **純粋データセキュリティ境界（実行ファイル `0`）**: `AimodLoader.verify_pure_data_safety` が実行可能ファイル・スクリプト（`.dll`, `.exe`, `.so`, `.pyd`, `.ps1`, `.bat`）の混入を厳格に遮断します。
- **3D-GPU 負荷 `0%` の NPU 常駐**: Intel AI Boost（48 TOPS）上で推論を実行し、`Arc 140V` / dGPU をゲームや Web 会議・制作アプリのために完全に空けておきます。
- **`NPU → GPU → CPU` 自動フォールバック**: NPU 非搭載の標準 Windows PC でも、`SETUP-ENGRAM.bat` が環境を自動検出し、`NPU → GPU → CPU` の順に安全にフォールバックします。
- **肥大化ゼロの Layer-0 コア**: `poc/ek_core/` は Python 標準ライブラリ + `numpy` + `xxhash` のみで構成され、`v0.2.0 → v0.8.0 / v0.9.0 / v0.10.0–v0.15.0 → v1.0.0` GA を通じて変更 **`0 bytes`** を維持しています。

---

## Windows 3ステップ・クイックスタート

1. **リポジトリをクローン**
   ```powershell
   git clone https://github.com/rakutuki/engram-kernel-ai.git && cd engram-kernel-ai
   ```
2. **軽量ランタイムをセットアップ** *（専用仮想環境の作成・コア重みの準備・サイレント `NPU → GPU → CPU` デバイス判定）*
   ```powershell
   SETUP-ENGRAM.bat
   ```
3. **コンソール窓ゼロでトレイ＆ネイティブデスクトップ GUI を起動** *（`< 0.2 秒` でブラウザ不要のネイティブ管理画面が開き、NPU ロード進捗とワンクリック `日本語 ⇄ English` 切替を提供。表示中は約 `20 MB`、窓を閉じると UI メモリを `0 MB` へ完全解放してトレイ常駐を継続します。高度な Mod 鍛造用の Web Mod Studio は `http://127.0.0.1:18080/ui` で利用可能、管理画面の再表示は `OPEN-ENGRAM-GUI.bat` でも実行可能）*
   ```powershell
   START-ENGRAM-TRAY.bat
   ```

| 既定ホットキー | 機能 |
| --- | --- |
| `Alt+Shift+T` | 空間画面 OCR ＆ クリックスルー透過翻訳 HUD（3D-GPU 負荷 `0%`） |
| `Alt+Shift+H` | 透過 HUD オーバーレイの表示／非表示切替 |
| `Alt+Shift+V` | 音声通訳キャプチャ（マイク / WASAPI Loopback）の開始／停止 |
| `Alt+Shift+M` | TTS 読み上げミュート切替（即時 Barge-In フラッシュ付き） |

---

## 実機検証ベンチマーク（Lunar Lake / Intel AI Boost 48 TOPS NPU ＆ Arc 140V GPU）

すべて実機シリコン上での Stage 1〜36 GA 認定監査の実測値です（詳細な測定条件・全監査レポートは [`docs/RESEARCH_CHRONOLOGY_JA.md`](./docs/RESEARCH_CHRONOLOGY_JA.md) を参照してください）。

| 項目 | 実測値 | 備考 |
| --- | --- | --- |
| **`v1.0.0` ABI/API 凍結・`EK-Bench-v1.0`（400問）＆ 10,000ターン耐久（`v1.0.0` GA）** | **`400/400` 7軸 PASS · `10,000` ターン リーク `0` · `60/60` スイート** | `.egm` ABI v1.0（`v0.1` ビット完全互換）・Forward-Tolerant `.aimod` Schema v1.0・61 HTTP/SSE・MCP 11 ツール・3 言語 SDK v1 を機械凍結。実機 NPU（架空規格遮断 `3/3`・反事実 `2/2`・アンマウント `0.388 ms`）＋ Arc 140V `tier-m-4b`（`anchor_only` 自動昇格・同一 SHA-256 `.aimod`）、10K ソーク（WS ドリフト `-61.22 MB`・GDI/USER/持続ハンドル/孤児スレッド/例外/デッドロックすべて `0`） |
| **Track C 非同期デュアルブレイン ＆ 外部依存ゼロ 3 言語 SDK v1（`v0.15.0`）** | **相槌 `11.7 ms`（`< 650 ms`）· 進捗即答 `0 ms` ブロック · C#/Py/TS** | `/v1/jobs/*` 非同期ジョブ＋`TurnTakingGate`（VAD/TTS/`strict_silence` 衝突 `0`）、MCP 全 11 ツール、および対称 17 メソッドの単一ファイル C#（`.NET 8`）・Python・TypeScript SDK v1 |
| **Auto-Forge Studio v3 ＆ 8 ゲート `lint-mod`（`v0.14.0`）** | **4 種カートリッジ一括鍛造 · 8/8 静的検疫 · SHA-256 署名** | `knowledge` / `roleplay_world` / `persona_skill` / `model_roster` のターンキー生成（`manifest_version: "1.0"`）、8 ゲート品質・セキュリティ監査（`ek_cli.py lint-mod`）、結晶化知識の 1 クリック独立 Mod 昇格 |
| **`Tier-M`（`4B–8B` GPU）パリティ ＆ VRAM 直結 Engram（`v0.13.0`）** | **同一 SHA-256 `.aimod` · `16K` 窓 · STFQ NPC 多重化** | 公式 `tier-m-4b` / `tier-m-8b` GPU プロファイル、`pin_engram_to_device()`、`>=3B` 自動 `anchor_only` 昇格、異ティア LoRA 安全隔離、マルチティア同時鍛造 |
| **階層適応型 `DialogueBank`・`UtteranceBridge`・5 サブルート RP（`v0.12.2`）** | **平均 `11〜14 ms` 即答 · `mode="auto"`（`<=2B` / `>=3B`）** | 階層適応型 `DialogueBank`（`<=2B` で `hybrid_bank_first` 即答、`>=3B` で `anchor_only` 自動切替、`priority` 優先度ルーティング）、決定論的 `UtteranceBridge`（`< 0.2 ms`）、専門質問時 L2 確定知識注入＆ロマンス暴走抑制を備えた 5 サブルート `RoleplayWorldEngine`、多言語 `PersonaBridge` セクション見出し＆エイリアス直結、マルチレイヤ OpenVINO `Sidecar LoRA`、`:18088` ポート分離＆`--startup-nonce` |
| **初心者向けゲームランチャー GUI ＆ 1.7B 口調推定・フィルタ堅牢化（`v0.10.6`）** | **`ek_cli.py game-gui` · ループ防止 RP · 口調ロック** | 高 DPI ダーク調 `tkinter` ランチャー（最前面起動・小型 NPU 自動回避）、ランダム生成 NPC の開幕セリフからの性別・気質・タメ口自動推定、括弧なし地の文／英単語混入／敬語・語尾ブレ防止フィルタ、話題連動ローレ注入、毎ターン乱数 `rng_seed` ＋自己反復ガード、`jinja2`＋純粋 Python ChatML、PEP 562 遅延インポート |
| **汎用ゲーム・ロールプレイ世界観エンジン＆ゲーム共存モード（`v0.10.0`）** | **`mod_kind: "roleplay_world"` · VRAM `0 MB`** | 3層データ駆動 `PersonaBridge`（`persona_rules.json`）、柔軟なカスタム OpenAI 互換パス／キー受理＆`READY` 接続テスト高速応答、`--game-safe` / `START-ENGRAM-GAME.bat`（`NPU 28L → Intel GPU 28L → CPU 28L 4-6T BelowNormal`） |
| **1次受けエージェント振り分け＆ツール安全ガード（`v0.9.0`）** | **`100.0%`（`36/36`）· 上位呼出 `-77.8%`** | 6軸108ターン実 NPU 監査：`local_first` ツール呼出（引数捏造 `0`・破壊操作 `3 ms` 保留）・`model_roster.aimod` 4ワーカー動的委任・オフライン推測誤答 `0`（中央値 `450.2 ms`） |
| **事前結晶化 `.aimod` 装着・純 NPU 単体専門応答** | **`87.5%`（`21/24`）** | `2.86 MB` 36トピック、**外部 LLM 起動 `0`**・未収録架空規格の幻覚防止 **`100%`（`6/6`）**・Shelf 自動召還 **`0.58 ms`**（`83.3%`, `32.0 tok/s`）・RAM 増分 **`+4.4 MB`** |
| **オンデマンド SSD Deep Vault（`30.5 GB` `Qwen4` `mmap`）** | **待機/解放後 RAM `0.0 MB`** | 未見質問の初回のみ Private RAM 約 `3.46 GB`（`--cpu-moe` Vulkan Hybrid）で自動結晶化 → 2回目以降は純 NPU 単体 TTFT **`~0.51 s`** 即答・3D ゲーム起動時は `3,584 MB` ハード制限＆iGPU 負荷 `0%` |
| **2-Slot LoRA ホットスワップ** | **`0.013 ms`** | グラフ再コンパイル `0` 回（`compile_count = 1`, `MODE_STATIC_RANK`） |
| **0%-GPU 空間画面 OCR** | **`55.0 ms`**（ウォーム平均） | Win32 GDI + 常駐 WinRT `Windows.Media.Ocr`・3D-GPU 負荷 `0%` |
| **文単位ストリーミング TTS + 50 Hz 口パク** | **`867 ms`**（初回音声準備） | 全文生成待ち（`2,934.8 ms`）比 **`3.39×` 高速**・欠落/重複文字 `0` |
| **単一 NPU `P2 → P0` 1 トークン境界プリエンプション** | **`41.88 ms`** | 再コンパイル `0` 回・KV 破損 `0`・協調割り込み |
| **3D ゲーム UMA 共存（`Arc 140V` 高負荷時）** | **`<30 FPS` 割れ `5.33×` 削減** | 連続 GPU 負荷下で Private RAM **`-1.32 GB`** 節約 |
| **デュアルコア 52K プロファイル — `balanced`** | **`28L` `1.52B` · `~30.6 tok/s`** | Working Set `< 2.0 GB`（既定の万能コア） |
| **デュアルコア 52K プロファイル — `ultra-slim`** | **`24L` `1.16B` · `~39.4–44.5 tok/s`** | Working Set `~1.70 GB`（3D ゲーム共存軽量プロファイル） |

---

## 主な機能

- **階層適応型 `DialogueBank`・`UtteranceBridge`・5 サブルート RP ＆ `:18088` 分離（`v0.12.2`）**: `.aimod` 内の純粋データ `dialogue_bank.json` を `mode="auto"` および `priority` 優先度ルーティングで階層適応させ、`<= 2B` コアでは平均 **`11〜14 ms`** 即答（`hybrid_bank_first`）、`>= 3B` コアでは同一カートリッジのまま `anchor_only` 自由生成へ自動切替。データ駆動の専門質問時 L2 確定知識強制＆ロマンス暴走抑制、決定論的 `UtteranceBridge`、5 サブルート自動分岐（接続プローブ・JSON プランナー・2人称経歴書・`[mood]` マルチビート声かけ・通常対話）、多言語 `PersonaBridge` セクション見出し＆エイリアス直結、マルチレイヤ OpenVINO `Sidecar LoRA`、`:18088` ポート分離＆`--startup-nonce` を搭載。
- **初心者向けネイティブゲームランチャー GUI ＆ 1.7B 口調推定・フィルタ堅牢化（`v0.10.6`）**: `poc\ek_cli.py game-gui`（前面表示・小型 NPU 自動回避・エラー詳細表示）に加え、生成 NPC の開幕セリフから性別・気質・タメ口／敬語レジスタを自動推定し、括弧なしト書き除去・英単語混入防止・タメ口キャラへの敬語／女性語尾ブレ検知・話題連動ローレ注入・毎ターン乱数 `rng_seed`（`top_p=0.80`/`top_k=24`）＋自己反復リトライガードで 1.7B モデルの日本語ロールプレイ一貫性を大幅に向上させました。
- **汎用ロールプレイ世界観エンジン・3層 `PersonaBridge` ＆ ゲーム共存モード（`v0.10.0`）**: 純粋データ `mod_kind: "roleplay_world"` カートリッジと宣言的 `persona_rules.json` により、性別・役職・口調・親密度の3層自動蒸留やサニタイザー／オウム返し・一人称ブレ再試行ガードを提供。柔軟なカスタム OpenAI 互換パス／空キー受理と `READY` 接続テスト即答パスに加え、`--game-safe` / `START-ENGRAM-GAME.bat`（`NPU 28L → Intel GPU 28L → CPU 28L 4-6T BelowNormal`）で NPU 機から一般ゲーミング PC まで 3D ゲームの FPS を妨げず安全に共存します。
- **1次受けエージェント・ローカルツール安全ガード＆ `model_roster.aimod`（`100.0%` `36/36`・上位モデル呼出 `77.8%` 削減）**: `tools_triage_mode="local_first"` により 1.7B NPU 上でローカルツール呼出を完結させつつ、2段スキーマ検証で未指定パスの捏造（`0件`）や無確認の破壊的操作（`3 ms` 即時保留・`ASK_USER` 確認）を遮断。さらに着脱式純粋データ `model_roster.aimod` に基づき数理・コード・画像・外部監査を最適ワーカーへ `Tier3PIIScrubber` 付きで動的振り分けし、オフライン時は当てずっぽうの誤答を行わず誠実に能力外申告（`ABSTAIN_CAPABILITY`）を返します。
- **事前結晶化 `.aimod` 装着・純 NPU 単体専門応答（総合 `87.5%` `21/24`・外部 LLM 起動 `0`）**: わずか `2.86 MB`（RAM 増分 `+4.4 MB`）の 36 トピック純粋データ知識パックを装着し、外部推論サーバーを一切起動せず 48 TOPS NPU 単体で専門技術質問へ応答。未収録架空規格の幻覚防止 **`100%`（`6/6`）**、Shelf 自動召還 **`0.58 ms`**（`83.3%` / `32.0 tok/s`）を実証。
- **オンデマンド SSD Deep Vault（`30.5 GB` `Qwen4` `mmap` + `--cpu-moe` Vulkan Hybrid）**: 待機/解放後 RAM **`0.0 MB`** を維持し、未見質問の初回のみ Private RAM 約 `3.46 GB` で知識抽出・`CJKPurityGate` 簡体字ゼロ浄化・`.aimod` 自動結晶化を実施。2 回目以降は言い換え質問も純 NPU 単体 TTFT **`~0.51 s`** で即答し、3D ゲーム起動時は `3,584 MB` ハード制限＆iGPU 負荷 `0%` で安全共存。
- **バッチ `.aimod` 知識パック鍛造 CLI（`forge_aimod_via_architecture.py` ＆ `mod_studio.py`）**: サンプル 36 トピック仕様（[`05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json`](./05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json)）などを入力とし、**任意の OpenAI 互換 `/v1` 教師サーバー**（`llama-server`, `vLLM`, `LM Studio` 等・既定 `--teacher-profile current`）から再開可能・検証済み純粋データ `.aimod` を一括蒸留（`CJKPurityGate` 簡体字 `0`、オプションで `ArcHitecture` Cockpit プロファイル切替・日本語補正・`ControlVector` 連携にも対応）。
- **ブラウザ不要ネイティブデスクトップ GUI ＆ Win32 トレイ常駐（表示中 `~20 MB` / 閉じると `0 MB`）**: `< 0.2 秒` で即座に起動するダークスレート Tkinter/ttk 管理画面から、NPU 起動進捗・ライブ `日本語 ⇄ English` 切替・コア切替（`balanced` ⇄ `ultra-slim`）・2-Slot LoRA ミキサー（`Σα ≤ 1.05`）・`.aimod.zip` 純粋データ導入・SSD Deep Vault 制御・日⇄英翻訳＆用語集・Setup Doctor 6 項目診断を操作可能。ウィンドウを閉じると UI プロセスを終了してメモリを `0 MB` へ解放し、高度な Mod 鍛造時は Web Mod Studio（`http://127.0.0.1:18080/ui`）を随時呼び出せます。
- **日本語・英語の日常会話＆自己紹介 `.aimod` 標準搭載（`Slot-A`）**: 初期構築時に純粋データ `ja_conversation.aimod`（初期マウント）と `en_conversation.aimod` を `runtime/mods_shelf/` へ自動生成。Mod Shelf からワンクリックで `Slot-A`（`base_lang`）を日本語／英語会話モードへ再コンパイル `0` 回で着脱できます。
- **3D ゲーム起動自動連動（`AutoGameWatcher`）**: ヒステリシス制御付き Win32 プロセス監視で、ゲームやエディタ起動時に `balanced → ultra-slim` へ自動退避し、終了時に自動復帰。
- **高速日⇄英翻訳＆動的自律用語集**: `Slot-B` 翻訳 `.aimod` に `< 0.1 ms` の動的用語アンカリングと重複ゼロ逐次 TTS ロックを組み合わせたリアルタイム翻訳基盤。
- **感覚器 I/O ＆ 3D アバター共通 SSE バス（`/v1/hud/events`）**: 空間 OCR ブロック・視線座標 `gaze_target_xy`・感情ヒント `emotion_hint`・50 Hz `rms_envelope_50hz` + `viseme_peaks` 口パクフレームを外部依存ゼロで配信。
- **1 ホップ委任＆ PII 保護**: スター型 `HostRouterFSM` と `Tier3PIIScrubber`（秘密鍵の非可逆マスク＋双方向 `<LOCAL_PATH_N>` 復元）により、安全に外部モデル連携と自己スキル結晶化（`99_user_crystallized.aimod`）を実現。

---

## エコシステム＆ドキュメント

- **連携パートナー — `reverie-core`**（2.5D 常駐コンパニオン）: `/v1/hud/events` SSE および `/v1/voice/*` を通じて、50 Hz 口パク付き相棒表示や裏タスク並列委任を連携。
- **ゲーム・アプリ連携 3 言語 SDK v1（外部依存ゼロ）**: [C#（`.NET 8`）](./sdk/godot_csharp/) · [Python](./sdk/python/engram_kernel_client.py) · [TypeScript](./sdk/typescript/engram_kernel_client.ts) — 単一ファイル・外部依存ゼロの非同期クライアント（非ブロッキング対話・`< 5 ms` Mod 切替・50 Hz HUD SSE・Track C `/v1/jobs/*`）。
- **v1.0 GA ハンドブック ＆ ABI/API 長期互換リファレンス（日英）**: [`./08_manuals/07_V1_0_GA_HANDBOOK_AND_ABI_COMPATIBILITY_JA_EN.md`](./08_manuals/07_V1_0_GA_HANDBOOK_AND_ABI_COMPATIBILITY_JA_EN.md) — SemVer `v1.x` 互換規約・Forward-Tolerant ローダー・Studio v3 / `lint-mod`・認定ガイド。
- **v1.0 ABI/Schema/API 正式凍結仕様書（日本語）**: [`./docs/STAGE36_V1_0_ABI_AND_API_FREEZE_SPEC_JA.md`](./docs/STAGE36_V1_0_ABI_AND_API_FREEZE_SPEC_JA.md) — SemVer `v1.x` バイナリ・スキーマ・HTTP/SSE・MCP・SDK の長期互換契約と CI 破壊変更検知仕様。
- **外部依存ゼロ MCP サーバー（`v1.0.0`・全 11 ツール）**: `poc\ek_cli.py mcp --daemon-url http://127.0.0.1:18080` で IDE・コーディングエージェントへ `stdio` JSON-RPC 2.0 ツール（`ek_triage_query` / `ek_submit_job` / `ek_introspect_mods` 等全 11 種）を提供。
- **開発者・クリエイター向け総合マニュアル**: [`./08_manuals/01_DEVELOPER_AIMOD_AUTHORING_TUNING_AND_OPS_MANUAL.md`](./08_manuals/01_DEVELOPER_AIMOD_AUTHORING_TUNING_AND_OPS_MANUAL.md) — `.aimod` 作成・チューニング・2 コア切替・翻訳・画面 OCR・ストリーミング音声・プリエンプション運用ガイド。
- **完全研究クロニクル ＆ Stage 1–36 監査一覧（日本語）**: [`./docs/RESEARCH_CHRONOLOGY_JA.md`](./docs/RESEARCH_CHRONOLOGY_JA.md) — Stage 1 から Stage 36（`v1.0.0` GA）までの全開発記録・設計仕様・実機監査レポートの完全アーカイブ。
- **v1.0 リリースロードマップ ＆ ABI フリーズ計画（日本語）**: [`./docs/V1_0_ROADMAP_JA.md`](./docs/V1_0_ROADMAP_JA.md) — `Tier-M` GPU パリティ・ターンキー `.aimod` Studio v3・非同期デュアルブレイン SDK v1・`v1.0.0` 定量出荷ゲート。
- **非破壊クリーン公開エクスポーター**: [`./poc/scripts/export_public_repo.py`](./poc/scripts/export_public_repo.py) — 元リポジトリを破壊せず公開用 Git を生成し、5 ゲート（ユーザー名・プライベート LAN IP・容量・禁止成果物・必須ファイル）を自動監査。

---

## ライセンス

**Apache License, Version 2.0** の下で公開されています。詳細は [`./LICENSE`](./LICENSE) および [`./NOTICE`](./NOTICE) をご覧ください。

> *補足: 本リポジトリにはコード・設計仕様・ツール群のみが含まれます。商用/外部モデル重み、個人の実行環境設定、実行ファイルを含む `.aimod` 成果物は同梱されません。*
