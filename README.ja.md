[English](./README.md) | [日本語](./README.ja.md)

# engram-kernel-ai（`v0.10.4` Public Beta）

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
- **肥大化ゼロの Layer-0 コア**: `poc/ek_core/` は Python 標準ライブラリ + `numpy` + `xxhash` のみで構成され、`v0.2.0 → v0.8.0 / v0.9.0 / v0.10.0 / v0.10.1 / v0.10.2 / v0.10.3 / v0.10.4` を通じて変更 **`0 bytes`** を維持しています。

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

## 実機検証ベンチマーク（Lunar Lake / Intel AI Boost 48 TOPS NPU）

すべて実機シリコン上での Stage 1〜26 監査実測値です（詳細な測定条件・全監査レポートは [`docs/RESEARCH_CHRONOLOGY_JA.md`](./docs/RESEARCH_CHRONOLOGY_JA.md) を参照してください）。

| 項目 | 実測値 | 備考 |
| --- | --- | --- |
| **初心者向けゲームランチャー GUI ＆ PyTorch 不要ランタイム堅牢化（`v0.10.4`）** | **`ek_cli.py game-gui` · 純粋 ASCII CRLF `.bat` · Torch 非依存** | 高 DPI ダーク調 `tkinter` ランチャー（最前面起動・Tcl/Tk 自動補完・クラッシュ＆HTTP 500 詳細表示）、手動 `Auto / NPU / GPU / CPU` 切替＆設定記憶、小型デスクトップ NPU vs マルチコア CPU の 1 クリック速度テスト、接続設定 1 クリックコピーボタン、`jinja2` 標準同梱＋純粋 Python ChatML フォールバック、純粋 ASCII CRLF `.bat` 化、`py -0p` ベンダー Python `3.11–3.13` 自動検出、および PEP 562 遅延インポート化による `requirements-runtime.txt` 単体（PyTorch なし）での確実起動・推論 |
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

- **初心者向けネイティブゲームランチャー GUI ＆ PyTorch 不要ランタイム堅牢化（`v0.10.4`）**: `poc\ek_cli.py game-gui` により、追加依存ゼロ・高 DPI 対応のダーク調 `tkinter` ランチャー（前面表示・`TCL_LIBRARY`/`TK_LIBRARY` 自動補完・PII マスク済クラッシュ＆HTTP エラー詳細表示対応）を提供。手動の `Auto / NPU / GPU / CPU` 切替（設定自動記憶）、小型デスクトップ NPU とマルチコア CPU を実測比較できる 1 クリック速度テスト、ゲーム連携用 API 設定の 1 クリックコピーボタンを搭載しました。さらに `requirements-runtime.txt` への `jinja2` 明示同梱＋純粋 Python ChatML フォールバック、全 Windows `.bat` の純粋 ASCII・CRLF 統一（bare LF `0`）、`py -0p` によるベンダー導入 Python `3.11–3.13` 自動検出、`poc_b_socket` / `poc_a_router` の PEP 562 遅延インポート化により、軽量 `requirements-runtime.txt` のみの環境でも PyTorch なしで確実に起動・推論します。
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
- **ゲーム・アプリ連携 C# SDK（`.NET 8`）**: [C# SDK ディレクトリ](./sdk/godot_csharp/) — 外部 NuGet 依存ゼロ・単一ファイルの非同期 C# クライアント（非ブロッキング NPC 対話・`< 5 ms` シーン連動 Mod 切替）。
- **外部依存ゼロ MCP サーバー**: `poc\ek_cli.py mcp --daemon-url http://127.0.0.1:18080` で IDE・コーディングエージェントへ `stdio` JSON-RPC 2.0 ツール（`ek_triage_query` 含む）を提供。
- **開発者・クリエイター向け総合マニュアル**: [`./08_manuals/01_DEVELOPER_AIMOD_AUTHORING_TUNING_AND_OPS_MANUAL.md`](./08_manuals/01_DEVELOPER_AIMOD_AUTHORING_TUNING_AND_OPS_MANUAL.md) — `.aimod` 作成・チューニング・2 コア切替・翻訳・画面 OCR・ストリーミング音声・プリエンプション運用ガイド。
- **完全研究クロニクル ＆ Stage 1–26 監査一覧（日本語）**: [`./docs/RESEARCH_CHRONOLOGY_JA.md`](./docs/RESEARCH_CHRONOLOGY_JA.md) — Stage 1 から Stage 26 までの全開発記録・設計仕様・実機監査レポートの完全アーカイブ。
- **非破壊クリーン公開エクスポーター**: [`./poc/scripts/export_public_repo.py`](./poc/scripts/export_public_repo.py) — 元リポジトリを破壊せず公開用 Git を生成し、5 ゲート（ユーザー名・プライベート LAN IP・容量・禁止成果物・必須ファイル）を自動監査。

---

## ライセンス

**Apache License, Version 2.0** の下で公開されています。詳細は [`./LICENSE`](./LICENSE) および [`./NOTICE`](./NOTICE) をご覧ください。

> *補足: 本リポジトリにはコード・設計仕様・ツール群のみが含まれます。商用/外部モデル重み、個人の実行環境設定、実行ファイルを含む `.aimod` 成果物は同梱されません。*
