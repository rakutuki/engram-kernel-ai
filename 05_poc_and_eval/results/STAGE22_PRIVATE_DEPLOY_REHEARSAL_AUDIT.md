# Stage-22 プライベートデプロイ＆クリーンルーム検証 監査レポート

- **実施日時**: 2026-12-28 (JST)
- **対象アカウント（GitHub / Hugging Face）**: `rakutuki`
- **公開設定方針**: **完全 Private 限定（`isPrivate=true` / `visibility="PRIVATE"` / `private=True`）**
- **総合判定**: **PASS（全ゲート・全リハーサル・全リグレッション検証通過）**

---

## 1. 事前認証・マニフェスト・ステージング整合性確認

| 確認項目 | 結果 | 詳細 |
| :--- | :--- | :--- |
| CLI 認証状態 (`AUTH-GITHUB-AND-HF.bat --status-only`) | **PASS** | 終了コード `0`（GitHub CLI: `1` / Hugging Face Write: `1`、アカウント: `rakutuki`） |
| コア重み SHA-256 マニフェスト整合 | **PASS** | `runtime/models_manifest.json` の全 26 ファイル（非 null 64 桁 hex）が `dist_public/hf_engram_kernel_52k_ov/models_manifest.sha256.json` および `dist_public/engram-kernel-ai-public/runtime/models_manifest.json` と完全一致 |
| デフォルト HF リポジトリ ID / README URL 整合 | **PASS** | `hf_repo_id_default = rakutuki/engram-kernel-52k-ov`、`README.md` / `README.ja.md` の clone URL も `https://github.com/rakutuki/engram-kernel-ai.git` に統一済み |
| `engram-kernel-ai-public` 公開前 Zero-PII 監査 | **PASS** | 210 追跡ファイル、単一コミット `506bc49`（`main`）、違反 0 件（OS ユーザー名 0 / LAN IP 0 / 禁止成果物 0） |
| `reverie-core-public` 公開前 Zero-PII 監査 | **PASS** | 67 追跡ファイル、単一コミット `b2503c1`（`main`）、違反 0 件 |
| `hf_engram_kernel_52k_ov` バンドル確認 | **PASS** | 30 ファイル、合計 `1,454.53 MiB`（28L `balanced` + 24L `ultra-slim` OpenVINO INT4 IR + Model Card + `LICENSE` + `NOTICE` + `models_manifest.sha256.json`） |

---

## 2. デプロイ済み Private リポジトリ一覧とプライバシーゲート検証

すべてのターゲットにおいて、アップロード／プッシュの **実行前（Pre-Gate）** と **実行後（Post-Gate）** の両方で API 経由の非公開状態を検証し、さらに **未認証（匿名）HTTP リクエストによる遮断** を実測確認しました。

| 種別 | リポジトリ URL | ブランチ / タグ / コミット | Pre-Gate | Post-Gate | 未認証匿名アクセス検証 | 構成確認 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Hugging Face (Model)** | `https://huggingface.co/rakutuki/engram-kernel-52k-ov` | `main` (`3544add69cd6d563163311498822bea1c82720f8`) | `private=True` | `private=True` | **`HTTP 401`** (`/resolve/main/models_manifest.sha256.json`) | 期待 30/30 ファイル全存在（`.gitattributes` 含め計 31 siblings） |
| **GitHub** | `https://github.com/rakutuki/engram-kernel-ai` | `main` (`506bc49`) / タグ `v0.7.0` | `isPrivate=true`, `PRIVATE` | `isPrivate=true`, `PRIVATE` | **`HTTP 404`** (GitHub REST API) | サニタイズ済み 1 コミットのみプッシュ |
| **GitHub** | `https://github.com/rakutuki/reverie-core` | `main` (`b2503c1`) / タグ `v0.3.1` | `isPrivate=true`, `PRIVATE` | `isPrivate=true`, `PRIVATE` | **`HTTP 404`** (GitHub REST API) | サニタイズ済み 1 コミットのみプッシュ |

---

## 3. クリーンルームクローン＆Private HF 認証ダウンロード検証

`%TEMP%` 配下の独立一時ディレクトリ（`finally` ブロックで検証直後に完全削除確認済み: `temp_dir_removed=True`）において、エンドツーエンドの実動リハーサルを実施しました。

1. **Private GitHub クリーンルームクローン (`gh repo clone`)**
   - `rakutuki/engram-kernel-ai`: クローン成功、`git log --oneline` = **1 コミット**（`506bc49`）、注釈付きタグ **`v0.7.0`** 到達確認（`HEAD` と完全一致）
   - `rakutuki/reverie-core`: クローン成功、`git log --oneline` = **1 コミット**（`b2503c1`）、注釈付きタグ **`v0.3.1`** 到達確認（`HEAD` と完全一致）
2. **Private Hugging Face 認証済みダウンロード＆厳密 SHA-256 検証**
   - クリーンルーム側 `poc/scripts/bootstrap_models.py` の `download_file_resumable()`（`resolve_hf_token()` によるローカルキャッシュ自動解決 ＋ `_SafeAuthRedirectHandler` によるクロスホスト S3/CDN リダイレクト時 `Authorization` ヘッダ除去）を実行。
   - **メタデータ検証 (`config.json`)**: `status=downloaded` / `1,474 bytes` / **SHA-256 完全一致**（先頭 12 桁: `4189f09bbac6`）
   - **LFS / CDN リダイレクト検証 (`openvino_tokenizer.bin`)**: `status=downloaded` / `1,855,096 bytes` / **SHA-256 完全一致**（先頭 12 桁: `d82fe8e9c8d9`）

---

## 4. リグレッション・不変条件検証

| 検証項目 | 結果 | 詳細 |
| :--- | :--- | :--- |
| Suite #34 (`poc/poc_a_router/run_stage21_oss_release_readiness.py --self-check`) | **PASS** | `5/5 checks passed`（`12.45s`、終了コード `0`） |
| `reverie-core` 検証 (`SETUP-REVERIE.bat --verify-only --non-interactive`) | **PASS** | `psutil 7.2.2`, `reverie 0.3.1` 確認、終了コード `0` |
| Layer-0 非汚染 (`git diff v0.2.0 -- poc/ek_core/`) | **PASS** | `0 bytes`（変更なし） |
| ローカル開発リポジトリ履歴・リモート不変性 | **PASS** | ローカル R&D 版 `engram-kernel-ai`・`reverie-core` ともに `git remote -v` 空（公開リモート追加なし、生履歴のプッシュなし） |
| 機密・PII 非露出 | **PASS** | トークン文字列・認証ヘッダ・ローカル OS ユーザー名の出力ゼロ |

---

## 5. オーナー向け：Web 確認から Public 公開へ切り替える 3 ステップ

現在 3 リポジトリすべてが **Private** のため、オーナー本人（`rakutuki`）のみ閲覧・取得可能です。準備が整ったら以下の順で公開へ切り替えられます。

1. **Web UI で最終目視確認（README・Model Card・ファイル構成・タグ）**
   - Hugging Face: `https://huggingface.co/rakutuki/engram-kernel-52k-ov`（Model Card・28L/24L ディレクトリ・`LICENSE`/`NOTICE` を確認）
   - GitHub (`engram-kernel-ai`): `https://github.com/rakutuki/engram-kernel-ai`（日英 README・タグ `v0.7.0`・1 コミット履歴を確認）
   - GitHub (`reverie-core`): `https://github.com/rakutuki/reverie-core`（日英 README・タグ `v0.3.1`・1 コミット履歴を確認）
2. **先に Hugging Face モデルを Public 化（ダウンローダが匿名取得できるようにする）**
   - `https://huggingface.co/rakutuki/engram-kernel-52k-ov/settings` を開き、**Change repository visibility** から **Make public** を選択する。
3. **GitHub 2 リポジトリを Public 化し、必要に応じて GitHub Release を公開**
   - `https://github.com/rakutuki/engram-kernel-ai/settings` と `https://github.com/rakutuki/reverie-core/settings` の最下部 **Danger Zone → Change repository visibility → Change to public** で公開へ切り替える（または `gh repo edit rakutuki/engram-kernel-ai --visibility public --accept-visibility-change-consequences` 等を実行）。
   - 公開後、タグ `v0.7.0` / `v0.3.1` から GitHub Releases を作成するとエンドユーザーがリリースページからすぐに辿れるようになります。
