# Stage-26 (`v0.8.0` Public Beta) リリース統合 ＆ 増分公開エクスポート監査レポート

- **実施日**: 2026-12-29
- **統合元ブランチ**: `feat/v08-ssd-deep-vault`（ベースライン `cc61acd` + Stage-26 リリース統合コミット）
- **統合先ローカル `main`**: `e12f8ea`（`v0.7.1`）からのクリーン Fast-Forward マージ ＋ 注釈付きタグ `v0.8.0`
- **公開リポジトリステージング先**: `..\dist_public\engram-kernel-ai-public`（公開中親コミット `32e56b6` / タグ `v0.7.1` を完全保持し、`--incremental --tracked-only --tag v0.8.0` で Fast-Forward 子コミットを生成。**リモートへの `git push` は未実行**）

---

## 1. 不変条件・リリースゲート監査

| ゲート項目 | 結果 | 詳細 |
| :--- | :--- | :--- |
| **Layer-0 コア完全凍結** | **PASS (`0 bytes`)** | `git diff v0.2.0 -- poc/ek_core/` == `0 bytes`（`v0.2.0 -> v0.8.0` 全工程で変更ゼロ） |
| **追加 `pip` 依存パッケージ** | **PASS (`0`)** | Python 3 標準ライブラリ ＋ 既存 `poc/.venv` のみ |
| **フロントドア衛生（`README.md` / `README.ja.md`）** | **PASS** | `v0.8.0` 対称更新・キャッチコピー維持・可視 `Godot` プローズ表記 `0` 件・`15秒`/`15-second` プレースホルダ `0` 件・簡体字 `0` 件 |
| **非破壊増分エクスポーター（`--incremental --tag`）** | **PASS** | 既存 `.git` 保持・不要ファイル削除同期・`--incremental` + `--overwrite` 併用拒否・`.git` 欠如時拒否・全履歴 5 ゲート監査通過・再実行時 0 コミットべき等性確認 |
| **全 38 リグレッションスイート（Stage 1〜26）** | **PASS (`38/38`)** | 全 38 スイート終了コード `0`（合計 `396.03 s`、新規 Suite #38 は `7.55 s`） |
| **実稼働環境・資産保全** | **PASS** | `runtime/gateway_config.json`（SHA-256 `1fe6ceae08b3...` 100% 不変）・`runtime/mods_shelf/qwen4_tech_core_ja.aimod` 保持・Hugging Face 重みバンドル（`v0.7.1` 100% 互換・再アップロード不要） |
| **ゼロ PII / ゼロ LAN IP / ゼロ生簡体字** | **PASS (`0` 件)** | Stage 24〜26 全ファイルおよび公開リポジトリ全履歴 `git log -p --all` で違反 `0` 件 |

---

## 2. Stage-26 主な実施内容

1. **Track 26-A: `poc/scripts/export_public_repo.py` 増分エクスポート対応（`--incremental` / `--tag`）**
   - 既存 `.git` と公開済み親コミット（`32e56b6` / `v0.7.1`）を破壊せず非 `.git` 作業ツリーのみを厳密同期（追加・更新・不要ファイル/空ディレクトリ削除）し、差分がある場合のみ Fast-Forward 子コミットを作成して注釈付きタグ（`--tag v0.8.0`）を付与するモードを実装。
   - `--incremental` と `--overwrite` の同時指定拒否（`ValueError`）および `.git` 欠如時拒否（`FileNotFoundError`）ガードを追加。
   - 既定 `--commit-message` を `v0.8.0` リリース文言へ更新し、既存の `--overwrite` 新規初期化互換性も 100% 維持。
2. **Track 26-B: 日英ドキュメント・CLI ヘルプ・GUI/SVG バージョン同期**
   - `README.md` / `README.ja.md` を `v0.8.0 Public Beta` へ対称更新し、2 大実証ベンチマーク（①事前結晶化 `.aimod` 純 NPU 単体専門応答 **`87.5%` `21/24`**, 幻覚防止 **`100%` `6/6`**, Shelf 自動召還 **`0.58 ms`**, RAM 増分 **`+4.4 MB`**, 外部 LLM 起動 `0`、②オンデマンド SSD Deep Vault `30.5 GB` `Qwen4` `mmap` + `--cpu-moe`, 待機/解放後 RAM **`0.0 MB`**, 2 回目以降 TTFT **`~0.51 s`**, 3D ゲーム時 `3,584 MB` ハード制限＆iGPU `0%`）およびバッチ `.aimod` 鍛造 CLI をトップ表・機能一覧へ反映。
   - `poc/scripts/forge_aimod_via_architecture.py` の CLI 説明・ヘルプと `08_manuals/01_DEVELOPER_AIMOD_AUTHORING_TUNING_AND_OPS_MANUAL.md` に、任意の OpenAI 互換 `/v1` サーバー（`llama-server`, `vLLM`, `LM Studio` 等・既定 `--teacher-profile current`）からのバッチ `.aimod` 鍛造例、`ArcHitecture` 連携例、およびネイティブ GUI（`OPEN-ENGRAM-GUI.bat`）/ `POST /v1/vault/config` による SSD Deep Vault 設定・運用手順を追記。
   - `docs/RESEARCH_CHRONOLOGY_JA.md` に Stage 22〜26 のマイルストーンと `06_reports/24`〜`28` リンクを追記し、`ek_gui.pyw` / `ui_i18n.py` / `06_reports/assets/engram_kernel_architecture_overview.svg` のバージョン表記を `v0.8.0` へ同期。
3. **Track 26-C: リリース監査スイート Suite #38（`run_stage26_v080_release_audit.py`）＆ 全 38/38 スイート検証**
   - Layer-0 凍結・日英 README 衛生（可視 `Godot` 0 件 / `15秒` 0 件 / 簡体字 0 件）・`--incremental --tag v0.8.0` 合成リポジトリ E2E・Stage 24〜26 全ファイル Zero-PII/LAN-IP/CN スキャンの 4 チェックを `7.55 s` で検証。

---

## 3. 全 38/38 リグレッション実行結果（`poc\.venv\Scripts\python.exe`）

| 区分 | 対象スイート | 結果 | 所要時間 |
| :--- | :--- | :--- | ---: |
| **Core & PoC-A/B E2E (`#01–#06`)** | `test_ek_core_e2e`, `test_poc_b_socket`, `test_poc_a_router_e2e`, `test_aimod_compiler_and_loader_e2e`, `test_openai_http_e2e`, `test_stage1_p0_fixes` | **6/6 PASS** | `45.27 s` |
| **Stage 1–11 (`#07–#17`)** | `run_hf_grafting_mini`, `run_stage2`〜`run_stage11` (`--self-check`) | **11/11 PASS** | `97.04 s` |
| **Stage 12–15 (`#18–#27`)** | `run_stage12`〜`run_stage15` (`--self-check`) | **10/10 PASS** | `112.38 s` |
| **Stage 16A–23 (`#28–#35`)** | `run_stage16ab`〜`run_stage23` (`--self-check`) | **8/8 PASS** | `88.29 s` |
| **Stage 24–25 (`#36–#37`)** | `run_stage24_ssd_deep_vault`, `run_stage25_precrystallized_npu_bench` (`--self-check`) | **2/2 PASS** | `43.81 s` |
| **Stage 26 (`#38` 新規)** | `run_stage26_v080_release_audit --self-check` | **1/1 PASS** | **`7.55 s`** |
| **合計** | **全 38 スイート（Stage 1〜26）** | **38/38 PASS** | **`396.03 s`** |

---

## 4. ローカル `main` 統合 ＆ `dist_public` 増分ステージング方針

- ローカル `main` へ `git merge --ff-only feat/v08-ssd-deep-vault` で統合し、注釈付きタグ `v0.8.0` を作成。
- `..\dist_public\engram-kernel-ai-public` に対し `poc/scripts/export_public_repo.py --out-dir ..\dist_public\engram-kernel-ai-public --incremental --tracked-only --tag v0.8.0 --json` を実行し、`v0.7.1`（`32e56b6`）を `HEAD~1` として保持したまま 5 ゲート全履歴監査＋全追跡ファイル簡体字 0 件監査を通過させる。
- **リモート `git push` は未実行**。最終差分確認後、以下の通常プッシュ（Force なし）で公開反映可能：
  ```powershell
  git -C ..\dist_public\engram-kernel-ai-public push origin main --follow-tags
  ```
