# Stage-24 (`v0.8-alpha1`) SSD Deep Vault 実機ハードウェア監査レポート

- **対象ブランチ**: `feat/v08-ssd-deep-vault`（`v0.7.1` / `main` および `..\dist_public\` は完全凍結・非変更）
- **検証日**: 2026-12-29
- **検証ハードウェア**: Intel Core Ultra 7 258V (Lunar Lake, 32 GB LPDDR5X UMA, 48 TOPS `Intel(R) AI Boost` NPU, Intel Arc 140V iGPU, PCIe Gen4 NVMe SSD, Windows 11)
- **不変条件監査**:
  - `git diff v0.2.0 -- poc/ek_core/`: **`0 bytes`**（Layer-0 マイクロカーネル完全凍結）
  - 追加 `pip install`: **`0` パッケージ**（Python 3 標準ライブラリ + 既存 `poc/.venv` のみ）
  - 既存 `runtime/gateway_config.json`: **SHA-256 100% 不変**
  - リグレッションスイート: **36/36 PASS**（既存 Stage 1〜23 全 35 スイート + 新規 Stage-24 Suite #36 `5/5 PASS`）
  - ゼロ PII / ゼロ OS ユーザー名 / ゼロ LAN IP / ゼロ生簡体字リテラル: **0 件（完全準拠）**

---

## 1. 実装サマリ（Track 24-A 〜 24-D）

| トラック | 実装モジュール | 主な成果と検証ポイント |
| :--- | :--- | :--- |
| **Track 24-A** | `poc/poc_a_router/ssd_deep_vault.py` | 4 種の Sparse MoE プリセット（`qwen4_35b_a3b`, `qwen3_8_flash_next`, `gemma4_26b_a4b`, `nemotron3_nano_30b_a3b`）、デュアルバックエンド（`local_ssd_mmap` / `lan_architecture_oracle`）、`127.0.0.1:18089` ループバック強制（`:8080`/`:18080`/`:18090` 衝突拒否）、`--mmap` / `--load-mode mmap` 自動判別、Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` + `TerminateJobObject`)、`SetProcessWorkingSetSizeEx` (`QUOTA_LIMITS_HARDWS_MAX_ENABLE`)、および `AutoGameWatcher` 連動 `game_safe_coexist`（`-ngl 0`, `BELOW_NORMAL_PRIORITY_CLASS`, `3584 MB` 上限, `idle_ttl_sec=0.0` 即時解放） |
| **Track 24-B** | `poc/poc_a_router/cjk_purity_gate.py`, `poc/poc_a_router/host_fsm.py`, `poc/poc_a_router/agent_matcher.py` | **Gate 1**: `local.ssd.deep_vault`（または `requires_npu_revoice` / `deep_vault` タグ付きワーカー）では `direct_delegate=True` でも NPU 52K ペルソナリボイスを強制（`PASSTHROUGH_ARTIFACT` 除く）。**Gate 2**: JIS X 0208 / CP932 常用漢字ホワイトリスト検証済み CJK 純度監査（`< 0.5 ms`、全パターン `\uXXXX` エスケープ記述）、NPU 52K 正規化時の数値・16進数・3文字以上 ASCII 技術識別子・プレースホルダ 100% 保持検証、および回復不能時の **Zero-Contagion Hard Block（ディスク書込 0 件）** |
| **Track 24-C** | `poc/poc_a_router/vault_crystallizer.py`, `poc/poc_a_router/ek_daemon.py`, `poc/poc_a_router/ek_gui.pyw`, `poc/poc_a_router/ui_i18n.py` | 構造化マルチチャンク結晶化（`Tier3PIIScrubber` + `CJKPurityGate` 通過後に `99_user_crystallized.aimod` へ保存＋L1 `.egm` 更新）、言い換え質問（Paraphrase）の L2 自動リコール、`hud_event_bus` への `vault_lookup_started` / `vault_crystallized` 通知、ループバック限定（非ループバック `HTTP 403`）`/v1/vault/*` 管理 API（`status`, `config`, `evict`, `topics`, `forget`, `export_aimod`）、および日英 100% 対称のネイティブ GUI（`ek_gui.pyw`）Deep Vault タブ（常駐時 29.4 MB < 45 MB、閉窓時 0 MB） |
| **Track 24-D** | `poc/poc_a_router/run_stage24_ssd_deep_vault.py` | Suite #36（5/5 決定的チェック：実 Win32 Job Object & Hard Working Set Clamp ライフサイクル、Anti-Qwenese 二重ゲート、マルチチャンク結晶化・言い換え NPU リコール・`.aimod` 書き出し・1クリック忘却、Loopback 403 & GUI ヘッドレス検証、`ek_core` 0B 凍結＆回帰ゲート） |

---

## 2. 発見済み `Qwen4` 実機資産（Track 24-A 探索結果）

本機ローカル環境および LAN 上で以下の実機資産を確認した（パスはゼロ PII 規約に従い環境変数表記で記載）：

1. **ローカル NVMe SSD GGUF（完全オフライン `LOCAL_STRICT` 対応）**:
   - `%USERPROFILE%\hermes_workspace\models_wave6_poc\gguf\ud_iq4_xs\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`（2分割合計 約 **30.5 GB**：19.57 GB + 10.99 GB）
   - `C:\llm_models\Qwen3.6-35B-A3B\Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`（単一ファイル 約 **17.37 GB**）
2. **ローカル GGUF ランタイム**:
   - `%USERPROFILE%\hermes_workspace\ArcVortex\runtime\llama_cpp\b13023\vulkan\llama-server.exe`（`llama.cpp` build 13023、`-lm / --load-mode mmap`, `--no-warmup`, `-ngl 0`, `--reasoning-budget` 対応確認済み）
3. **Desktop `ArcHitecture` オラクルエンドポイント**:
   - `runtime/gateway_config.json`（gitignored）に設定された `<PRIVATE_LAN_HOST>:8080` にて `architec-qwen4-35b-a3b-loop` を検出（ベンチマーク実行時はオフライン優先・完全自己完結の **`local_ssd_mmap` モード** を実機計測対象に採用）

---

## 3. 実機ハードウェア E2E ベンチマーク結果（Intel AI Boost NPU + ローカル NVMe SSD `Qwen4-35B-A3B`）

本番の `runtime/gateway_config.json` および `runtime/99_user_crystallized.aimod` を一切変更せず、隔離一時オーバーレイ環境にて **実機 Intel AI Boost NPU（`balanced 28L` / `qwen3-1.7b-52k-triage-v2-int4-ov` + `ja_conversation.aimod` 装着、`In-Graph Triage Head` 有効、`direct_delegate=True`）** と **ローカル NVMe SSD 上の `Qwen4-35B-A3B-UD-IQ4_XS`（30.5 GB）** を結合して計測した。

### 3.1 構成と起動フラグ

- **モード**: `local_ssd_mmap`（完全オフライン `LOCAL_STRICT`）
- **モデル / 量子化**: `Qwen4-35B-A3B-UD-IQ4_XS`（35B 総パラメータ / 3.0B 活性、2分割 約 30.5 GB）
- **起動フラグ**: `--host 127.0.0.1 --port 18089 -m <Qwen4_GGUF> --load-mode mmap --no-warmup -c 4096 -np 1 -ngl 0 --reasoning-budget 0`
- **メモリクランプ設定**: Win32 `SetProcessWorkingSetSizeEx` (`QUOTA_LIMITS_HARDWS_MAX_ENABLE`), 上限 **`12288 MB`**、`idle_ttl_sec=0.0`（結晶化直後に即時プロセス終了）

### 3.2 定量実測テーブル

| フェーズ / 指標 | 実測値 | 判定・備考 |
| :--- | :--- | :--- |
| **NPU コアロード時間** | `4.45 s`（全体初期化 `5.51 s`） | `Intel(R) AI Boost`, `ov_npu_static_rank` 2-Slot LoRA, `warmup=472.91 ms` |
| **Idle 時 Deep Vault RAM** | **`0.0 MB`**（`state: asleep_0mb`, `worker_pid: None`） | 常駐 NPU コアのみ（`ja_conversation.aimod` 装着） |
| **Turn 1（未見専門質問）全体時間** | `230,815.8 ms`（うち `Qwen4` SSD `mmap` 抽出 `219,101.45 ms`） | 30.5 GB 疎 MoE を `-ngl 0`（0% iGPU 負荷）で NVMe SSD からストリーミング推論 |
| **Turn 1 ピーク Worker Working Set** | **`12,287.99 MB`**（上限 `12,288 MB`） | **`hard_clamp: true`** により OS カーネルが 12 GB 枠へ精密にハードクランプ（超過 `0.00 MB`） |
| **Turn 1 Gate 1 強制リボイス** | `direct_delegate_used: false`（`direct_delegate=True` 設定を強制上書き） | NPU 52K コアが `32.56 tok/s`（TTFT `653.09 ms`, 359 tok）で純日本語リボイス |
| **Turn 1 結晶化＆即時解放後 RAM** | **`0.0 MB`**（`state: asleep_0mb`, `worker_pid: None`） | 結晶化トピック `vulkan_vkcmdpipelinebarrier2_vkdependencyinfo` 保存直後に自動解放 |
| **Turn 1 CJK 純度検査** | **簡体字 `0` 件**（`purity_clean: true`, Stage-3 検査 `0` 件） | ゼロ簡体字・自然な日本語出力 |
| **Turn 2（言い換え質問）Triage 検知** | **`454.71 ms`**（1 トークン `<\|ek_ans_grounded\|>`） | L2 自動プリフェッチヒット（`l2_auto_prefetched: true`, `gateway_route: CRYSTALLIZED_HIT`） |
| **Turn 2 全体応答時間 / TTFT / 速度** | 全体 **`13,403.2 ms`** / TTFT **`453.99 ms`** / **`34.40 tok/s`**（414 tok） | `used_verified_l2_cache: true`, `l2_chunks_used: ["vault_vulkan_vkcmdpipelinebarrier2_vkdependencyinfo_01"]` |
| **高速化倍率（Turn 1 → Turn 2）** | 全体 **`17.22x`** / 初回応答 TTFT 比 **`482.6x`** | Turn 2 では **Deep Vault 追加起動 `0` 回**（`queries_served: 1` のまま不変） |
| **Turn 2 完了後 Deep Vault RAM** | **`0.0 MB`** | 待機時ゼロフットプリントを完全維持 |
| **Turn 2 CJK 純度検査** | **簡体字 `0` 件**（`purity_clean: true`, Stage-3 検査 `0` 件） | `VkDependencyInfo`, `srcStageMask`, `dstStageMask`, `srcAccessMask`, `dstAccessMask`, `srcQueueFamilyIndex` を NPU 単体で的確に回答 |
| **スタンドアロン `.aimod` 書き出し** | `user.vault.vulkan_vkcmdpipelinebarrier2_vkdependencyinfo` (`pure_data_verified: true`) | `AimodLoader.verify_pure_data_safety()` 通過 |

> [!NOTE]
> **実機観察された技術的知見**:
> 1. 最新 `llama.cpp`（build 13023）では従来の `--mmap` オプションが `--load-mode mmap` へ移行していたため、`SSDDeepVaultManager` にバイナリ `--help` による自動判別キャッシュを実装し、新旧どちらの `llama-server.exe` でも無設定で動作するよう対応した。
> 2. 30.5 GB 規模の `Qwen4-35B-A3B-UD-IQ4_XS` を `-ngl 0`（完全 CPU + NVMe SSD `mmap`）および Win32 Hard Working Set Clamp (`12288 MB`) 下で駆動した結果、ピーク Working Set が **`12287.99 MB`** に厳密制限され、iGPU/3D 描画帯域を一切消費せずに推論→結晶化→`0.0 MB` 解放まで完走することを確認した。
> 3. Turn 1 の 30.5 GB モデルの純 CPU-mmap 抽出は初回のみ約 3.6 分を要したが（`Qwen3.6-35B-A3B` 17.4 GB や `Gemma 4 26B-A4B` 10〜14 GB、または `lan_architecture_oracle` 経由ではさらに短縮可能）、一度結晶化すれば Turn 2 以降の言い換え質問は NPU 単体（TTFT `454 ms` / `34.4 tok/s` / Vault 起動 `0` 回 / `0.0 MB`）で即座に応答できることが実証された。

---

## 4. 自動検証・回帰スイート結果（36/36 PASS）

| スイート区分 | 結果 | 備考 |
| :--- | :--- | :--- |
| **Stage-24 Suite #36** (`run_stage24_ssd_deep_vault.py --self-check`) | **5/5 PASS** | Check 1: Win32 Job Object & Hard WS Clamp (`hard_clamp: true`, `game_safe_coexist` `3584 MB` & 即時 `0.0 MB` 解放) / Check 2: Anti-Qwenese 二重ゲート（14 hits 検出、100% 定数保持、回復不能時 `0` チャンク書込遮断） / Check 3: マルチチャンク結晶化・言い換え NPU リコール・`.aimod` 書き出し・1クリック忘却 / Check 4: `/v1/vault/*` 7経路 `HTTP 403`、132キー i18n 対称、`ek_gui.pyw` `29.4 MB` / Check 5: `ek_core` 0B 凍結＆回帰 |
| **既存全 35 スイート**（Stage 1〜23） | **35/35 PASS** | `test_ek_core_e2e` 〜 `run_stage23_native_gui_and_i18n` まで全件終了コード `0` |
| **合計** | **36/36 PASS** | リグレッション 0 件 |

---

## 5. セキュリティ・ハイジーン最終チェック

- `git branch --show-current`: `feat/v08-ssd-deep-vault`（`main` / `v0.7.1` / `..\dist_public\` 未変更・未 push）
- `git diff v0.2.0 -- poc/ek_core/`: **`0 bytes`**
- `Stage-21` ゼロ PII（OS ユーザー名・非公開 LAN IP）・ライセンス・クリーンエクスポート監査: **PASS**
- 新規および変更 Python ファイル・UI 文字列・本監査レポートにおける生簡体字リテラル: **`0` 件**
