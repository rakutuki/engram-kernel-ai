# Stage-21 (`v0.7.0` Public Beta) OSS 公開準備・実機回帰監査レポート

- **対象マイルストーン**: Stage-21 (`v0.7.0` Public Beta — One-Click `SETUP-ENGRAM.bat`・コア重みブートストラッパー・`NPU -> GPU -> CPU` 自動フォールバック・日英バイリンガル README・非破壊ゼロ PII クリーン公開エクスポータ)
- **検証日**: 2026-12-28
- **検証環境**: Windows 11 / Intel Core Ultra 7 258V (`Intel(R) AI Boost` 48 TOPS NPU + `Intel Arc 140V` iGPU + CPU) / `poc\.venv` (`Python 3.13.14`, `openvino==2026.5.1`, `openvino-genai==2026.5.1.0`)
- **判定**: **PASS（全 34/34 回帰スイート・計 161 検証項目 PASS / `poc/ek_core/` 変更 `0 bytes` / `.aimod` & `gateway_config.json` SHA-256 100% 一致）**

---

## 1. エグゼクティブサマリー

Stage-21（`v0.7.0` Public Beta）では、第三者が Windows 10/11 環境（48 TOPS Copilot+ PC NPU 搭載機および NPU 非搭載の標準 GPU/CPU PC の双方）で `git clone` から数分で導入・重み取得・タスクトレイ起動・ヘルスチェックまで完結できる OSS 公開基盤を整備しました。同時に、手元の開発用 `main` ブランチおよび既存タグ（`v0.2.0`〜`v0.6.0`）を一切破壊せずに、全履歴 `git log -p --all` で **OS ユーザー名 `0` 件・実プライベート LAN IP `0` 件・`> 10 MiB` バイナリ `0` 件** を機械検証する非破壊クリーン公開エクスポータを実装しました。

### 主要不変条件（Hard Invariants）検証結果

| 不変条件 | 検証結果 | 実測値 / 根拠 |
| :--- | :--- | :--- |
| **Layer-0 (`poc/ek_core/`) 0-Byte Diff** | **PASS** | `git diff v0.2.0 -- poc/ek_core/` = **`0 bytes`** / `git diff -- poc/ek_core/` = **`0 bytes`** |
| **既存 `poc\.venv` 保護** | **PASS** | 追加パッケージ `0` 件、`SETUP-ENGRAM.bat --verify-only` 前後で `pyvenv.cfg` SHA-256 完全一致 |
| **既存 `.aimod` & 設定保護** | **PASS** | `runtime/gateway_config.json`・`runtime/mods_shelf/*.aimod`・Stage-8 `.aimod` 計 **`186/186`** ファイル SHA-256 `0` 件差異 |
| **非破壊 Git 履歴維持** | **PASS** | `main` 上で `filter-branch` / `filter-repo` / `reset` 一切未使用、全既存コミット・タグ無傷 |
| **ゼロポップアップ ＆ `cp932` 安全** | **PASS** | 全スイート `play_audio=False`・ブラウザ未起動・`CeVIO-*` 非プローブ・`HKCU\...\Run` 非変更・UTF-8 `reconfigure` 適用 |
| **Cockpit HTML 上限・オフライン純粋性** | **PASS** | `poc/poc_a_router/ui_cockpit.html` = **`107,568 B`** (`< 122,880 B`)、外部 URL **`0`** 件 |

---

## 2. トラック別実装内容と検証結果

### Track 21-1: `NPU -> GPU -> CPU` 自動 OpenVINO デバイスフォールバック

- **新規モジュール**: [`poc/poc_a_router/device_resolver.py`](../../poc/poc_a_router/device_resolver.py)
  - `probe_openvino_devices()`（スレッドセーフ TTL キャッシュ付き `openvino.Core().available_devices` ＆ `FULL_DEVICE_NAME` 取得）、`resolve_openvino_device()`（`auto`, `NPU`, `GPU`, `CPU`, `GPU.0`/`GPU.1` 対応、`strict_device=True` 時は明確な `RuntimeError` 送出、非 strict 時は `NPU -> GPU -> CPU` へ縮退し `fallback_active`/`fallback_reason` を記録）。
  - `filter_ov_config_for_device()` により、解決先が `NPU` 以外の場合は `NPU_USE_NPUW`・`NPUW_*`・`NPU_*`・`PREFILL_HINT`・`MAX_PROMPT_LEN`・`MIN_RESPONSE_LEN` を完全除外し、OpenVINO `GPU`/`CPU` プラグインでの `Unsupported property` 例外を構造的に防止。
- **ランタイム・CLI・ドクター・Cockpit 統合**:
  - [`poc/poc_b_socket/ov_lora_runtime.py`](../../poc/poc_b_socket/ov_lora_runtime.py): `NPU*` では `MODE_STATIC_RANK`、GPU/CPU では `MODE_AUTO` を自動選択し、`get_telemetry()` に `adapter_hw_mode` を追加。
  - [`poc/poc_a_router/hal_core_adapter.py`](../../poc/poc_a_router/hal_core_adapter.py) & [`poc/ek_cli.py`](../../poc/ek_cli.py): `--strict-device` フラグ追加、パイプライン初期化時の `adapters` / `prompt_lookup` 非対応フォールバック再試行を実装。
  - [`poc/poc_a_router/ek_daemon.py`](../../poc/poc_a_router/ek_daemon.py): `GET /v1/status` に `device_info`（`requested_device`, `resolved_device`, `available_devices`, `device_full_name`, `fallback_active`, `fallback_reason`）および `adapter_hw_mode` を公開。
  - [`poc/poc_a_router/setup_doctor.py`](../../poc/poc_a_router/setup_doctor.py): 非 NPU PC で GPU/CPU フォールバック動作中はハードエラーではなく `warn`（`"Running on GPU/CPU fallback — 48 TOPS Intel NPU recommended for 0%-GPU game coexistence"`）として前向きに診断。NPU 搭載実機では従来通り `healthy` を維持。
  - [`poc/poc_a_router/ui_cockpit.html`](../../poc/poc_a_router/ui_cockpit.html): トップバー `Device` バッジに実効デバイス（`NPU` 緑 / `GPU (Fallback)`・`CPU (Fallback)` アンバー）と詳細ツールチップを表示（`107,568 B`・外部 URL `0`）。

### Track 21-2: コア重みブートストラッパー ＆ Hugging Face 出荷パッケージャ

- **ゼロ PII 追跡テンプレート**:
  - [`.gitignore`](../../.gitignore): `runtime/` を `runtime/*` + `!runtime/gateway_config.example.json` + `!runtime/models_manifest.json` へ更新（`runtime/gateway_config.json`・`runtime/mods_shelf/`・`runtime/99_user_crystallized.aimod/` の厳格除外を `git check-ignore` で確認済み）。
  - [`runtime/gateway_config.example.json`](../../runtime/gateway_config.example.json): `ov_device: "auto"`, `core_profile: "balanced"`, `upstream_url: ""`, 相対パス構成（LAN IP・OS ユーザー名・絶対パス `0`）。
  - [`runtime/models_manifest.json`](../../runtime/models_manifest.json): `balanced`（28L `qwen3-1.7b-52k-triage-v2-int4-ov`, 約 `806 MiB`, 13 ファイル）および `ultra-slim`（24L `ek-1.16b-52k-v3-triage-v2-int4-ov`, 約 `649 MiB`, 13 ファイル）の完全マニフェスト（`Apache-2.0`, `Qwen/Qwen3-1.7B`, `ENGRAM_HF_REPO_ID` 上書き対応）。
- **純粋標準ライブラリ・ブートストラッパー**: [`poc/scripts/bootstrap_models.py`](../../poc/scripts/bootstrap_models.py)
  - `--check`: `< 0.5 s`（実測 `~1.4 ms`）高速オフライン検証。`gateway_config.json` 未存在時のみ `gateway_config.example.json` から自動コピー（既存設定は決して上書きしない）。
  - `--download`: `urllib.request` 純粋標準ライブラリによる HTTP `206` `Range` レジューム・`.part` 原子的 `os.replace()`・厳格 SHA-256 検証（改ざん時は `.part` 削除＋例外送出）。Tier-4 セキュリティ監査により `http`/`https` スキーム限定およびマニフェスト相対パスのディレクトリ閉じ込め検証を追加硬化済み。
  - `--prepare-hf-bundle`: `README.md` バイリンガル Model Card（`license: apache-2.0`, `base_model: Qwen/Qwen3-1.7B`）・`LICENSE`・`NOTICE`・`models_manifest.sha256.json` 生成＋出力フォルダ全件ゼロ PII スキャン。
  - `--build-from-stock`: 公式 `Qwen/Qwen3-1.7B` からの Stage-12/13/13.5 再現外科手順を出力。

### Track 21-3: ワンクリック `SETUP-ENGRAM.bat`・軽量ランタイム依存分離・OSS ライセンス

- [`requirements-runtime.txt`](../../requirements-runtime.txt): ランタイム最小 8 パッケージのみ（`openvino`, `openvino-genai`, `openvino-tokenizers`, `transformers`, `safetensors`, `numpy`, `psutil`, `xxhash` — 数 GB の `torch` / `nncf` を除外）。
- [`requirements-studio-optional.txt`](../../requirements-studio-optional.txt): ローカル LoRA 学習・量子化向け任意依存（Intel Arc XPU `torch==2.16.0+xpu` 保護注意書き付き）。
- [`SETUP-ENGRAM.bat`](../../SETUP-ENGRAM.bat): べき等・非破壊ワンクリックインストーラ（`--verify-only`, `--skip-download`, `--skip-warmup`, `--with-studio`, `--upgrade-deps`, `--recreate-venv`, `--non-interactive` 対応）。既存 `poc\.venv` および `runtime\gateway_config.json` を無変更保護しつつ、サイレントデバイスプローブ後に `START-ENGRAM-TRAY.bat` を案内。
- [`LICENSE`](../../LICENSE)（公式 Apache License 2.0 全文）および [`NOTICE`](../../NOTICE)（Apache-2.0 第 4 条準拠の `engram-kernel-ai` 帰属および `Qwen/Qwen3-1.7B` 派生重み表記）。

### Track 21-4: 追跡ファイル PII 清掃・日英バイリンガル README・非破壊公開エクスポータ

- **追跡ファイル清掃**: プロンプト文書 10 件のローカル絶対パスを `<WORKSPACE_ROOT>` / `<USER_HOME>` へ抽象化し、単体テスト／検証ハーネス 5 件の合成フィクスチャ内ユーザー名を中立な `Developer` / `dev@example.jp` へ統一（OS ユーザー名ヒット `0` 件達成）。
- **ドキュメント刷新**:
  - [`docs/RESEARCH_CHRONOLOGY_JA.md`](../../docs/RESEARCH_CHRONOLOGY_JA.md): 従来の `README.md`（Stage 1〜20 技術年表・全監査リンク・CLI 手順）を 1 文字も欠落なく保存し、相対リンクを `../` へ正規化したうえで Stage-21 エントリを追記。
  - [`README.md`](../../README.md)（英語）＆ [`README.ja.md`](../../README.ja.md)（日本語）: 1 行目相互リンク、アーキテクチャ SVG、15 秒デモ GIF 枠（[`docs/assets/RECORDING_GUIDE.md`](../../docs/assets/RECORDING_GUIDE.md)）、Windows 3 ステップ導入、Lunar Lake 48 TOPS NPU 実測ベンチマーク表、エコシステムリンク（`reverie-core`・Godot 4 C# SDK・MCP・マニュアル・年表・Apache-2.0）を整備。
- **非破壊クリーン公開エクスポータ**: [`poc/scripts/export_public_repo.py`](../../poc/scripts/export_public_repo.py)
  - ソースリポジトリを一切変更せず `--out-dir` へクリーン新規 Git リポジトリ（`main` 単一初期コミット）を生成し、内蔵 `audit_public_git_repo()` で `git log -p --all` 全文の 5 ゲート監査（①ゼロ OS ユーザー名、②ゼロ非フィクスチャ Private LAN IP、③`<= 10 MiB` ファイル上限、④禁止バイナリ/キャッシュ非混入、⑤必須公開ファイル存在）を自動実行。

---

## 3. Suite #34 ＆ 全 34 スイート（161 検証項目）回帰検証結果

### Suite #34 (`poc/poc_a_router/run_stage21_oss_release_readiness.py --self-check`)

| Check | 内容 | 結果 | 主な実測値 |
| :--- | :--- | :--- | :--- |
| **Check 1** | `NPU -> GPU -> CPU` 自動フォールバック・`NPUW_*` 除外・`strict_device`・Doctor `warn` | **PASS** | 実機プローブ `["CPU", "GPU", "NPU"]` -> `NPU` (`Intel(R) AI Boost`)、GPU/CPU 除外後キー `["CACHE_DIR", "PERFORMANCE_HINT"]` |
| **Check 2** | `bootstrap_models.py` ループバック HTTP 206 レジューム・SHA-256 改ざん拒否・HF バンドル | **PASS** | `http_206_resumes=1`, `tamper_rejected=true`, `hf_bundle_pii_hits=0` |
| **Check 3** | `SETUP-ENGRAM.bat --verify-only --non-interactive` 非破壊実行 | **PASS** | 終了コード `0`、`gateway_config.json` & `poc/.venv/pyvenv.cfg` SHA-256 完全一致 |
| **Check 4** | 全公開対象ファイル Zero-PII・`LICENSE`/`NOTICE`・日英 README・リンク整合性・Cockpit 上限 | **PASS** | 公開対象 `208` 件、リンク切れ `0`、ユーザー名 `0`、非フィクスチャ IP `0`、Cockpit `107,568 B` |
| **Check 5** | `export_public_repo.py` 一時ディレクトリ E2E ＆ `git log -p --all` 監査（＋陰性カナリア検知） | **PASS** | 全 5 ゲート PASS（`runtime/gateway_config.example.json` 同梱・実 `gateway_config.json` 除外確認）、意図的 PII 注入カナリアの FAIL 検知確認・一時ディレクトリ自動清掃 |

### 全 34 スイート（Stage 1〜21・計 161 検証項目）一括回帰結果

- **結果**: **`34 / 34 PASS`（100% 通過、総実行時間 `339.21 s`）**
  - `poc/tests/` 6 スイート（`test_ek_core_e2e` 〜 `test_stage1_p0_fixes`）: **6/6 PASS**
  - `poc/poc_b_socket/` 21 スイート（`run_hf_grafting_mini` 〜 `run_stage15_mod_studio_and_dual_profile`）: **21/21 PASS**
  - `poc/poc_a_router/` 7 スイート（`run_stage16ab` 〜 `run_stage21_oss_release_readiness`）: **7/7 PASS**
  - 備考: Stage-11 スイートの `.gitignore` 検証を `runtime/` または `runtime/*` 許容＋`git check-ignore -q runtime/gateway_config.json` 厳格検証へ強化済み。

---

## 4. Tier-4 セキュリティ・アーキテクチャ監査サマリー

メインエージェント（Gemini Neon）による `device_resolver.py`・`bootstrap_models.py`・`export_public_repo.py`・`SETUP-ENGRAM.bat`・`runtime/gateway_config.example.json` の直接コード監査において、以下を検出・即時硬化しました：

1. **Medium（解消済み）— `bootstrap_models.py` マニフェスト相対パス閉じ込め＆URL スキーム検証**: 外部カスタムマニフェスト由来の `../` パストラバーサルおよび `file://` スキーム指定を遮断するため、`download_file_resumable()` へ `http`/`https` スキーム限定チェック、`download_profile()` へ `relative_to()` パス閉じ込め検証を追加。
2. **Low（解消済み）— `bootstrap_models.py` CIDR ネットワーク定数表記**: `_PRIVATE_LAN_NETWORKS` の CIDR リテラルが自身の PII スキャナに反応するエッジケースを回避するため、`ipaddress.IPv4Network((0x..., prefixlen))` 整数表現へ統一。
3. **Pass — `export_public_repo.py` / `device_resolver.py` / `SETUP-ENGRAM.bat`**: シンボリックリンク逸脱防御、`out_dir` 親ディレクトリ保護、`+++ b/<path>` スコープ限定フィクスチャ許可リスト、スレッドセーフキャッシュ、既存 `.venv`・`gateway_config.json` 非破壊ガードはいずれも適切に実装済み。

---

## 5. 次の推奨アクション（公開手順）

1. 本ワークスペースの未コミット差分を独立レビューのうえ `v0.7.0` としてコミット・タグ付与。
2. `poc\.venv\Scripts\python.exe poc\scripts\bootstrap_models.py --prepare-hf-bundle --out-dir ..\dist_public\hf_engram_52k_ov` で Hugging Face 出荷フォルダを生成し、`hf upload` で公開。
3. `poc\.venv\Scripts\python.exe poc\scripts\export_public_repo.py --out-dir ..\dist_public\engram-kernel-ai-public` でゼロ PII 監査済みクリーン公開リポジトリを出力し、公開 GitHub リモートへ Push。
