# Stage-25 (`v0.8-beta1`) 検証計画書：事前結晶化 `Qwen4` 知識パック（`.aimod`）の量産と `llama-server` 不要・NPU単体知能ベンチマーク

- **対象ブランチ**: `feat/v08-ssd-deep-vault`（ベースライン `035bd65`、`main` @ `e12f8ea` およびリモート非変更）
- **作成日**: 2026-12-29
- **検証テーマ**: デスクトップ `ArcHitecture`（`F` プロファイル `Qwen4-35B-A3B` ＋ 日本語補正 `lang_guard=auto`）で事前結晶化した `.aimod` カートリッジを装着するだけで、**`llama-server` 一切なし・LAN通信一切なしのノートPC NPU 単体（1.7B-52K・RAM約1.3GB・40+ tok/s）がどこまで専門知識・応用質問に即答できるか** を定量実証する。

---

## 1. なぜこの検証が `engram-kernel-ai` の本丸なのか

Stage-24 / 24.1 では「未知の質問が来た時にノートPC内蔵SSDの `Qwen4`（`llama-server`）を一時起動して結晶化する緊急ルート」を実証しました。
しかし `engram-kernel-ai`（「基礎は最小、拡張幅は最大級！」）の最大の強みは、**事前に結晶化した軽量な純粋データ `.aimod` カートリッジ（数百KB〜数MB）を挿すだけで、重い30GB級モデルをノートPC上で一切動かさずに NPU 単体で35B級の知識を引き出せること** にあります。

本 Stage-25 では、以下の3点を実機で白黒はっきりさせます。
1. **量産性**: デスクトップ `ArcHitecture`（`F` プロファイル `Qwen4-35B-A3B` 4並列 ＋ 日本語補正）を使えば、まとまった専門領域（36トピック・約90〜110チャンク規模）の `.aimod` パックを **わずか1〜2分台** で純粋データカートリッジとして鍛造でき、終了後は元の稼働プロファイルへ無傷で自動復帰できること。
2. **NPU単体の知能ジャンプ（Before / After）**: `llama-server` 完全停止（`0.0 MB`）・LAN完全遮断の純粋 NPU 実行において、`.aimod` 装着前には 1.7B 単体では答えられない／数値を誤る専門仕様・比較応用問題が、装着後に **TTFT 約 0.4〜0.7秒・約 35〜43 tok/s の高速応答のまま何％まで正答率が跳ね上がるか**。
3. **検索ノイズ耐性と誠実な棄権（Hallucination Guard）**: 約100チャンクを詰め込んだ状態でも無関係なチャンクを誤引用せず、カートリッジ範囲外の質問には嘘の数値を捏造しないこと。

---

## 2. 鍛造する事前結晶化カートリッジ仕様（`qwen4_tech_core_ja.aimod`）

1.7B 単体では正確な定数・構造体名・計算式・比較境界を保持しきれない **6分野 × 各6トピック ＝ 計36トピック（目標 80〜110 チャンク）** を `Qwen4-35B-A3B`（`F` プロファイル）から抽出・結晶化します。

| カテゴリ（各6トピック） | 抽出する知識の具体例（1.7B単体で誤答しやすい精密項目） |
| :--- | :--- |
| **1. グラフィックス & Vulkan 同期** | `vkCmdPipelineBarrier2` / `VkDependencyInfo`、Timeline Semaphore、Descriptor Indexing、Mesh Shader 制限、RenderPass 動的レンダリング、UMA Zero-Copy Buffer |
| **2. モダンPCアーキテクチャ & NPU/UMA** | Lunar Lake 258V（4P+4LPE・LPDDR5X-8533・Memory Side Cache 8MB）、PCIe Gen4/Gen5 実効帯域計算、Xe2 XMX DPAS 行列幅、OpenVINO INT4 対称/非対称量子化、NVMe Queue Depth と IOPS |
| **3. Windows システム & メモリ管理** | Win32 Job Object (`KILL_ON_JOB_CLOSE`)、`SetProcessWorkingSetSizeEx` (`HARDWS_MAX`)、OS Standby List と `mmap`、`PrefetchVirtualMemory`、DirectStorage 解凍パイプライン、WinRT 非同期 I/O |
| **4. アルゴリズム & 高速データ構造** | HNSW グラフ近傍探索パラメータ (`M`, `efConstruction`, `efSearch`)、BM25 + RRF ハイブリッド順位融合式、RoPE / YaRN 周波数スケーリング、FlashAttention-2 タイル分割、Ring Buffer ロックフリー条件 |
| **5. ネットワーク & プロトコル仕様** | HTTP/2 vs HTTP/3 (QUIC 0-RTT / Head-of-Line Blocking)、SSE (`text/event-stream`) 再接続仕様、TLS 1.3 1-RTT ハンドシェイク、WebSocket フレームマスクビット、mDNS / DNS-SD ポートとマルチキャスト |
| **6. ゲームAI・物理・信号処理数理** | 50Hz RMS 音声エンベロープと母音フォルマント (`F1`/`F2`) 口パク推定、固定タイムステップ物理 (`accumulator` 補間)、Boids / Flow Field 群衆制御の計算量境界、クォータニオン SLERP とジンバルロック回避 |

- **カートリッジ属性**:
  - `mod_id`: `"user.pack.qwen4_tech_core_ja"`
  - `slot_role`: `"domain"`（`Slot-A` の `official.lang.ja_conversation` と同時装着・自動ページング共存可能）
  - **抽出時オプション**: `--teacher-profile qwen4_f --auto-switch-profile --ja-correction auto --cvec-mode off --concurrency 4`（厳密な技術定数・API名抽出のため `ControlVector` は `off`、日本語補正 `lang_guard=auto` ＋ `CJKPurityGate` で簡体字 `0件` を保証し、`finally:` でデスクトップを元の稼働プロファイルへ自動復元）

---

## 3. NPU単体 Before / After 評価ベンチマーク設計（全24問・`llama-server` 0回・LAN 0回）

評価実行中は **`SSDDeepVault`（`llama-server`）を `disabled`（起動プロセス `0`）、上流 LAN 委譲も `disabled`（通信 `0`）** に固定し、100% ノートPCの `Intel(R) AI Boost` NPU 単体のみで3条件・全24問を比較計測します。

1. **テスト問題セット（計24問：トピック見出しの丸写し禁止・自然な日本語質問文）**:
   - **Q01〜Q12（言い換え精密仕様12問）**: 定数名・構造体フィールド・帯域や計算式など明確な正解トークン（`must_contain`）を持つ質問。
   - **Q13〜Q18（2トピック横断・比較応用6問）**: 例「32GB UMA 機で巨大ファイルを `mmap` 読込しつつゲームと共存させるには、どの Win32 API とフラグを組み合わせるべきか？」のように複数チャンクの知識を NPU 1.7B コアが統合して説明する応用質問。
   - **Q19〜Q24（カートリッジ未収録の対照6問）**: 意図的に36トピックに含めていない架空仕様・別分野ニッチ規格の質問。約100チャンク装着時でも誤ヒットして知ったかぶり（幻覚）せず、根拠不足を誠実に扱えるかを検証。
2. **比較する3条件**:
   - **Condition A（装着前・純粋 NPU 1.7B ベースライン）**: `ja_conversation.aimod` のみ装着。
   - **Condition B（装着後・明示マウント NPU 単体）**: `ja_conversation.aimod` ＋ `qwen4_tech_core_ja.aimod` 装着。
   - **Condition C（装着後・Shelf Auto-Recall NPU 単体）**: `qwen4_tech_core_ja.aimod` をピン留めせず `mods_shelf` に置いた状態で、質問内容から自動ページング召還（`SHELF_RECALLED`）して回答できるかを検証。
3. **記録指標**:
   - 正答率（Q01〜Q12 精密仕様、Q13〜Q18 横断応用、Q19〜Q24 範囲外幻覚防止）
   - NPU 応答速度（平均 TTFT `ms`、スループット `tok/s`、1問あたり全体時間 `ms`）
   - リソース消費（カートリッジ `.aimod` ディスク容量 `KB`、デーモン RAM 増分 `MB`、`llama-server` 起動回数 `== 0`、LAN リクエスト数 `== 0`、簡体字混入 `== 0`）
