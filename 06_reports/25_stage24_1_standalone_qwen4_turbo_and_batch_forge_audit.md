# Stage-24.1 (`v0.8-alpha2`) Standalone `Qwen4-35B-A3B` SSD `mmap` 高速化 ＆ Desktop `ArcHitecture` バッチ蒸留監査レポート

- **対象ブランチ**: `feat/v08-ssd-deep-vault`（ベースライン `518a3f6` からの増分実装。`main` [`e12f8ea`, `tag: v0.7.1`] および `..\dist_public\` は 100% 非変更・リモート未 push）
- **検証日**: 2026-12-29
- **検証ハードウェア**: Intel Core Ultra 7 258V（Lunar Lake, 32 GB LPDDR5X-8533 UMA, 48 TOPS `Intel(R) AI Boost` NPU, `Intel Arc 140V` Vulkan iGPU, PCIe Gen4 NVMe SSD, Windows 11）
- **不変条件監査**:
  - `git diff v0.2.0 -- poc/ek_core/`: **`0 bytes`**（Layer-0 マイクロカーネル完全凍結）
  - 追加 `pip install`: **`0` パッケージ**（Python 3 標準ライブラリ + 既存 `poc/.venv` のみ）
  - 既存 `runtime/gateway_config.json` ＆ `runtime/99_user_crystallized.aimod`: **SHA-256 100% 不変**
  - ラップトップ `C:` 容量保全: 新規マルチ GB モデルダウンロード・コピー **`0 bytes`**（既存 `Qwen4-35B-A3B-UD-IQ4_XS` `30.5 GB` のみ活用）
  - ゼロ PII / ゼロ OS ユーザー名 / ゼロ非公開 LAN IP / ゼロ生簡体字リテラル: **0 件（完全準拠）**

---

## 1. 実装サマリ（Track 24.1-A 〜 24.1-C）

| トラック | 対象ファイル | 主な実装内容と設計根拠 |
| :--- | :--- | :--- |
| **Track 24.1-A** | `poc/poc_a_router/ssd_deep_vault.py`, `vault_crystallizer.py`, `ek_daemon.py`, `ek_gui.pyw`, `ui_i18n.py` | 1. **`vault_mode="auto"` の完全スタンドアロン隔離**: `auto` はローカル GGUF + `llama-server` 存在時のみ `local_ssd_mmap` に解決（それ以外は `disabled`）。LAN `:8080` への暗黙オフロード・プローブ・`gateway_config.json` 自動取込を完全禁止（`lan_architecture_oracle` は明示指定時のみ許可、`LOCAL_STRICT` では非 RFC1918/非ループバック URL 拒否）。<br>2. **`llama.cpp` b13023 機能プローブ拡張**: `--help` キャッシュ解析により `--load-mode mmap`、`--no-repack` (`-nr`)、`--cpu-moe` (`-cmoe`)、`--flash-attn on` (`-fa on`)、`-rea off`、`--reasoning-budget`、`-t` / `-tb` / `-ub`、`--control-vector` / `--control-vector-scaled FNAME:SCALE` を自動検出。<br>3. **`desktop_boost` 高速化＆安全フォールバック**: デフォルト `desktop_accel_mode="hybrid_cmoe"`（`-ngl 99 --cpu-moe -fa on --no-repack -rea off --reasoning-budget 0 -t 6 -tb 8 -ub 512`）を採用。共有密層のみ `Arc 140V` Vulkan で実行し、疎 MoE エキスパート約 27 GB をゼロコピー CPU `mmap` に維持。GPU 起動失敗時は自動で `cpu_only` (`-ngl 0 --no-repack`) へ 1 回リトライ＆キャッシュ。Win32 `GlobalMemoryStatusEx()` に基づき `clamp(avail_phys_mb - 3584, 12288, 20480)` の動的 Working Set 上限を適用（`game_safe_coexist` は `-ngl 0 --no-repack -rea off -t 4`, `BELOW_NORMAL`, `3584 MB` ハードクランプ, `idle_ttl_sec=0.0` を厳守）。<br>4. **高密度抽出スキーマ & GUI 刷新**: 既定 `reasoning_effort="off"`（多段階推論クエリのみ自動昇格）・`extraction_max_tokens=360`＋トランケート耐性サルベージ実装。`/v1/vault/status` に `desktop_accel_mode` / `effective_working_set_cap_mb` / `no_repack_active` / `standalone_local_only` を公開し、`ek_gui.pyw` / `ui_i18n.py`（日英 135 キー完全対称）へ反映。 |
| **Track 24.1-B** | `poc/scripts/forge_aimod_via_architecture.py`, `poc/scripts/mod_studio.py` | 1. **Desktop `ArcHitecture` バッチ蒸留ファクトリ新設**: `:8080` API + 兄弟 `:8091` Cockpit へ接続し、全ログ・レシピ・`manifest.json` 内の RFC1918 LAN IP を `<PRIVATE_LAN_HOST>`、ユーザーパスを `%USERPROFILE%` へ厳格伏字化。<br>2. **安全な `X` (`3.8-FN`) ⇄ `F` (`Qwen4`) プロファイルガード＆`finally:` 絶対復元**: `--teacher-profile {current, qwen3_8_fn, qwen4_f}`（既定 `current`）を実装。`X` 稼働中に `--teacher-profile qwen4_f` を `--auto-switch-profile` なしで指定した場合はリクエスト 0 件で日英案内中断。`--auto-switch-profile` 指定時は `X -> F` 切替・ヘルス待機後、成功・例外を問わず `try ... finally:` で元のプロファイルおよび `/v1/internal/cvec` 状態を無条件復元。<br>3. **日本語補正 (`lang_guard`) ＆ `ControlVector` 制御**: `--ja-correction {auto, on, off}`＋`CJKPurityGate` 簡体字検出時自動リトライ浄化、`--cvec-mode {auto, off, creative, custom}`（`auto` は `domain` で `False`、`base_lang`/創作で `True` を動的切替）。<br>4. **並列抽出 (`--concurrency 1..4`) ＆ Mod Studio 統合**: 純粋データ `.aimod`（`AimodLoader`＋`verify_studio_pure_data_strict` 検証済）とゼロ PII Mod Studio レシピ JSON を 1 コマンド出力。`mod_studio.py --teacher-backend architecture-lan` 連携および `< 2 s` 決定的ループバック `--self-check` を完備。 |
| **Track 24.1-C** | `poc/poc_a_router/run_stage24_ssd_deep_vault.py`, 本監査レポート | Suite #36 を拡張（`auto` スタンドアロン隔離 0 LAN 通信検証、`hybrid_cmoe` フラグ＆自動 `cpu_only` フォールバック検証、`game_safe_coexist` 厳格検証、`forge_aimod_via_architecture.py --self-check` 統合）。実機 Lunar Lake 上で `hybrid_cmoe` vs `cpu_only --no-repack` A/B ベンチマークおよび Turn 2 言い換え NPU リコール、さらに Desktop `:8080` 非侵襲バッチスモークを計測。 |

---

## 2. 実機ハードウェア Standalone `Qwen4-35B-A3B` A/B ベンチマーク（Lunar Lake 258V, `0` LAN）

隔離一時オーバーレイ環境にて、実機 `Intel(R) AI Boost` NPU（`balanced 28L` / `qwen3-1.7b-52k-triage-v2-int4-ov` + `ja_conversation.aimod` 装着、`In-Graph Triage Head` 有効、`direct_delegate=True`）とローカル NVMe SSD 上の `Qwen4-35B-A3B-UD-IQ4_XS`（30.5 GB, 2分割 GGUF）＋ `llama-server.exe` build 13023 を結合し、`vault_mode="auto"`（`local_ssd_mmap`, LAN 利用 `0`）で A/B 計測した。

### 2.1 Turn 1（未見専門質問: Vulkan `vkCmdPipelineBarrier2` / `VkDependencyInfo`）A/B 比較

| 計測構成 | 起動フラグ要約 | Worker Cold 起動 | `Qwen4` 抽出時間（うち推論実時間） | Stage-24 抽出比 (`219.1 s`) | Turn-1 合計（NPU リボイス込） | Stage-24 合計比 (`230.8 s`) | ピーク Worker WS / Private | 解放後 RAM | 簡体字 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage-24 ベースライン** (`518a3f6`) | `--load-mode mmap -ngl 0 --reasoning-budget 0`（`--repack` 既定有効, `max_tokens=1024`） | — | `219,101.45 ms` | `1.00x` | `230,815.80 ms` | `1.00x` | `12,287.99 MB` / — | `0.0 MB` | `0` |
| **Stage-24.1 `cpu_only`**（`--no-repack`） | `--load-mode mmap --no-repack -ngl 0 -t 6 -tb 8 -ub 512 -rea off --reasoning-budget 0` | `7,139.65 ms` | `86,211.50 ms` (`79,071.85 ms`) | **`2.54x`** | `96,705.53 ms` | **`2.39x`** | `12,287.91 MB` / `1,350.03 MB` | **`0.0 MB`** | **`0`** |
| **Stage-24.1 `hybrid_cmoe`（初回コールド）** | `--load-mode mmap --no-repack -ngl 99 --cpu-moe -fa on -t 6 -tb 8 -ub 512 -rea off --reasoning-budget 0` | `8,677.10 ms` | `71,317.63 ms` (`62,640.53 ms`) | **`3.07x`** | `81,940.53 ms` | **`2.82x`** | `12,543.92 MB` / `3,464.94 MB` | **`0.0 MB`** | **`0`** |
| **Stage-24.1 `hybrid_cmoe`（Triage Head 実機構成・確定既定）** | 同上（`direct_delegate_used=False` 強制、NPU 52K Gate-1 `41.20 tok/s`, TTFT `665.07 ms`） | `8,263.02 ms` | **`54,285.27 ms`** (`46,022.25 ms`) | **`4.04x`** | **`59,880.74 ms`** | **`3.85x`** | `12,452.00 MB` (`hard_clamp: true`) / `3,464.83 MB` | **`0.0 MB`** | **`0`** |

> [!IMPORTANT]
> **A/B 勝者判定と既定モード確定**:
> - `--no-repack` の導入だけで 30.5 GB 重みの起動時ヒープ再配置スラッシングが消滅し、純 CPU 実行（`cpu_only`）でも **`2.54x`** 高速化（`219.1 s -> 86.2 s`、Private メモリわずか `1.35 GB`）を達成した。
> - さらに `hybrid_cmoe`（`-ngl 99 --cpu-moe -fa on --no-repack`）により、共有密層（Attention / GDN / Router）約 2.5〜3.5 GB のみを `Intel Arc 140V` Vulkan iGPU で高速化しつつ約 27 GB の MoE エキスパートをゼロコピー CPU `mmap` に留めた結果、`cpu_only` より一貫して **`17.3%〜37.0%` 高速**（Stage-24 対比 **`3.07x〜4.04x`** 高速化、Turn-1 全体 `59.88 s` で 1 分切り）かつ `hard_clamp: true` 下で安定動作し、結晶化直後に **`0.0 MB` (`asleep_0mb`)** へ即時解放された。
> - 以上より、`VaultConfig.desktop_accel_mode` のデフォルトを **`"hybrid_cmoe"`** に確定した（GPU 異常時は自動で `"cpu_only"` へフォールバック＆キャッシュ）。3D ゲーム実行時は `AutoGameWatcher` により自動的に `game_safe_coexist`（`-ngl 0 --no-repack`, `3,584 MB` ハードクランプ, `0.0 s` TTL）へ移行する。

### 2.2 Standalone Turn 2（言い換え質問: Deep Vault `0.0 MB` 待機中の NPU 単体リコール）

| 指標 | 実測値 | 判定・備考 |
| :--- | :--- | :--- |
| **In-Graph Triage Head 判定** | **`507.30 ms`**（1 トークン **`<\|ek_ans_grounded\|>`**, `cloud_friction_score: 0.0`） | `l2_auto_prefetched: true`, `gateway_route: CRYSTALLIZED_HIT` |
| **NPU 52K 応答生成 TTFT / 速度** | TTFT **`509.90 ms`** / **`42.94 tok/s`**（129 tok, `3,491.26 ms`） | `ja_conversation.aimod` 装着、`used_verified_l2_cache: true` |
| **Turn 2 全体応答時間** | **`4,005.87 ms`**（`4.01 s`） | Turn 1 (`59.88 s`) 比 **`14.95x`** 高速化 / Stage-24 Turn 1 (`230.82 s`) 比 **`57.62x`** 高速化 |
| **Deep Vault 追加起動回数 / RAM** | **`0` 回**（`vault_calls_total: 1` 不変） / **`0.0 MB`** (`asleep_0mb`) | 結晶化済みチャンク `vault_vulkan_pipeline_barrier2_dependency_info_01` のみで完結 |
| **CJK 純度検査** | **簡体字 `0` 件**（`purity_clean: true`） | `srcStageMask`, `dstStageMask`, `srcQueueFamilyIndex` を自然な日本語で正確に回答 |

---

## 3. Desktop `ArcHitecture` バッチ蒸留ファクトリ検証結果

1. **決定的ループバック自動検証 (`poc/scripts/forge_aimod_via_architecture.py --self-check`, `1.22 s`)**:
   - **Profile Guard**: Desktop が `X` (`3.8-FN`) 稼働中に `--teacher-profile qwen4_f` を `--auto-switch-profile` なしで指定した場合、推論リクエスト `0` 件のまま日英ガイドメッセージで安全中断（`profile_guard_ok: true`）。
   - **Cockpit 自動切替＆`finally:` 絶対復元**: `--auto-switch-profile` で `X -> F (Qwen4) -> X` へ自動切替・復元（復元後 `/health == 200` 確認）し、バッチ途中での模擬例外発生時も **`finally:` でプロファイル `X` および `/v1/internal/cvec` の元状態が 100% 復元**されることを実証（`switch_restore_success_ok: true`, `switch_restore_exception_ok: true`, `cvec_toggle_and_restore_ok: true`）。
   - **日本語補正＋`CJKPurityGate`＋`ControlVector`**: 簡体字混入レスポンスを自動リトライ浄化して簡体字 `0` 件化（`cjk_retry_purification_ok: true`）、`cvec_mode="auto"` で `domain -> False` / `base_lang -> True` の動的切替、生成 `.aimod` の純粋データ二重検疫と L2 検索ヒット（`forged_aimod_l2_hit_ok: true`）を確認。
2. **ライブ LAN 非侵襲 Read-Only スモーク (`--teacher-profile current`, プロファイル切替 `0` 回)**:
   - 稼働中の Desktop `ArcHitecture`（`<PRIVATE_LAN_HOST>:8080`, `profile: x`, `model: architec-ud-iq4-xs`）に対し、稼働プロファイルを一切変更せず 1 トピック蒸留を実行。
   - 結果: `status: ok`, `chunks_extracted: 3`, `seeds_extracted: 1`, `elapsed: 28.77 s`, `pure_data_verified: true`, `l2_recall_hit_ok: true`（`egm_bytes: 33,856 B`, `db_bytes: 73,728 B`、簡体字 `0` 件、ゼロ PII 準拠）。

---

## 4. 全 36/36 回帰スイート ＆ セキュリティ・ハイジーン最終監査

| 監査項目 | 結果 | 詳細 |
| :--- | :---: | :--- |
| **Stage-24 Suite #36** (`run_stage24_ssd_deep_vault.py --self-check`) | **5/5 PASS** | Check 1 (`auto` 0 LAN 検証 / `hybrid_cmoe -> cpu_only` 自動フォールバック / Win32 Job & Hard WS Clamp / `game_safe_coexist`), Check 2 (Anti-Qwenese 二重ゲート), Check 3 (結晶化・言い換え・書き出し・忘却), Check 4 (Loopback 403 / 135キー i18n / `forge_aimod_via_architecture` self-check / GUI `29.7 MB`), Check 5 (`ek_core` 0B 凍結 & Stage 8/13/21/23 回帰) |
| **既存全 35 スイート**（Stage 1〜23） | **35/35 PASS** | 全件終了コード `0`（リグレッション `0` 件） |
| **合計回帰スイート** | **36/36 PASS** | Stage 1〜24 全 36 スイート完走 |
| **Layer-0 コア凍結** (`git diff v0.2.0 -- poc/ek_core/`) | **`0 bytes`** | 変更 0 バイト維持 |
| **ブランチ隔離・リモート保全** | **PASS** | `feat/v08-ssd-deep-vault` のみ変更、`main` (`e12f8ea`)・`..\dist_public\`・リモート未変更 |
| **ゼロ PII / ユーザー名 / 非公開 LAN IP / 生簡体字スキャン** | **0 件** | 全追跡対象・新規作成ファイルおよび本レポートで検出 0 件 |
