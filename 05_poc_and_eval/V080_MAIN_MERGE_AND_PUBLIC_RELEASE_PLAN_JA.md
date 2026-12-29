# `engram-kernel-ai v0.8.0` `main` 統合 ＆ 公開リポジトリ（`dist_public`）エクスポート整理計画書

- **現在地点**:
  - 公開中 `main` / GitHub Release 相当: **`v0.7.1`**（ローカル `main` = `e12f8ea`、公開 `dist_public\engram-kernel-ai-public` = `32e56b6`、Hugging Face `engram-kernel-52k-ov` = 変更不要・完全互換）
  - 統合対象ブランチ: **`feat/v08-ssd-deep-vault` @ `cc61acd`**（Stage-24 / 24.1 / 25 / 25.1 の計 4 コミット・`24 files changed, +9,280 / -98`、`poc/ek_core/` 差分 `0 bytes`）

---

## 1. 事前棚卸しで判明した重要チェックポイント（6項目）

実機のファイルツリー・`export_public_repo.py`・`dist_public\engram-kernel-ai-public` を突合した結果、`v0.8.0` 統合時に押さえるべきポイントは以下の6点です。

1. **【最重要】公開済み GitHub（`32e56b6` / `v0.7.1`）の履歴を壊さない「増分（Fast-Forward）公開エクスポート」への対応**
   - 現在の `poc/scripts/export_public_repo.py --overwrite` は出力先を一度削除して `git init` し直す仕様（初回公開用）になっています。
   - すでに GitHub パブリック公開済みの `32e56b6`（`v0.7.1`）に対して履歴初期化＋Force Push を行うと既存の Star / Clone / タグ参照が切れるため、`export_public_repo.py` に **`--incremental`（既存 `.git` と親コミット `32e56b6` を保持したままクリーン対象ファイルを同期し、2つ目のコミット `v0.8.0` とタグを積んで全履歴 5 ゲート監査を通すモード）** を追加します。これにより通常の `git push origin main --follow-tags`（Force なし）で安全に公開更新できます。
2. **バッチ `.aimod` 鍛造ツールの汎用 OpenAI 互換ドキュメント整備**
   - `poc/scripts/forge_aimod_via_architecture.py` は `--teacher-profile current`（既定）で **`ArcHitecture` 以外の一般的な OpenAI 互換 `/v1` サーバー（`llama-server`, `vLLM`, `LM Studio` 等）からも純粋データ `.aimod` を一括鍛造可能** です。外部ユーザーが自分の環境でもすぐ使えるよう、CLI 説明とマニュアルに「任意の OpenAI 互換エンドポイント対応 ＋ `ArcHitecture` 高速プロファイル連携」の両面を明記します。
3. **フロントドア README（日・英）の `v0.8.0` 刷新と表現ルール厳守**
   - `README.md` / `README.ja.md` のバージョン表記を `v0.8.0`、Layer-0 コア凍結実績を `v0.2.0 → v0.8.0`（変更 `0 bytes`）へ更新し、以下の 2 大実証ベンチマークをトップ表へ追加します（キャッチコピー **「基礎は最小、拡張幅は最大級！」** 維持、フロントドアでの `Godot` 表記ゼロ・`15秒デモ` 文言ゼロを厳守）：
     - **事前結晶化 `.aimod` 装着・純 NPU 単体専門応答（`2.86 MB` 36トピック、外部 LLM 起動 `0`）**: 総合 **`87.5%`（`21/24`）**・未収録架空規格の幻覚防止 **`100%`（`6/6`）**・Shelf 自動召還 **`0.58 ms`**・RAM 増分 **`+4.4 MB`**。
     - **オンデマンド SSD Deep Vault（`30.5 GB` `Qwen4` `mmap` + `--cpu-moe`）**: 待機/解放後 RAM **`0.0 MB`**（未見質問の初回のみ Private RAM 約 `3.46 GB` で自動結晶化し、2回目以降は純 NPU 単体 TTFT **`~0.51 s`** で即答、3D ゲーム起動時は `3,584 MB` ハード制限・iGPU 負荷 `0%`）。
4. **研究年表（`docs/RESEARCH_CHRONOLOGY_JA.md`）と開発者マニュアル（`08_manuals/01_...md`）の同期**
   - `docs/RESEARCH_CHRONOLOGY_JA.md`（現在 Stage 21 まで収録）に Stage 22〜25.1 のマイルストーンと監査レポート（`06_reports/24`〜`27`）へのリンクを追記し、開発者マニュアルにバッチ `.aimod` 鍛造コマンド例とネイティブ GUI の Deep Vault 設定手順を追記します。
5. **サンプル 36 トピック仕様の同梱とバイナリ非同梱ルールの整合**
   - `05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json`（純テキスト JSON、ゼロ PII）は公開リポジトリへ同梱し、`runtime/mods_shelf/qwen4_tech_core_ja.aimod` 内の `.egm` / `.db` バイナリは従来どおり `export_public_repo.py` のバイナリ除外ルールに従って Git 追跡外（ローカル実機にはそのまま保持）とします。
6. **Hugging Face 重みバンドル（`rakutuki/engram-kernel-52k-ov`）は変更不要**
   - Layer-0 および OpenVINO INT4 コア重み（`balanced` 28L / `ultra-slim` 24L）に変更はないため、Hugging Face 側の再アップロードは一切不要（`v0.7.1` と 100% 互換）です。

---

## 2. 安全な 2 段階リリース手順（勝手な外部 `git push` 防止）

1. **フェーズ 1（ローカル完了まで自動化 — Stage-26 プロンプトで実行）**:
   - `feat/v08-ssd-deep-vault` 上で `export_public_repo.py --incremental` 対応・`v0.8.0` ドキュメント＆GUI バージョン表記更新・新規リリース監査スイート Suite #38（`run_stage26_v080_release_audit.py`）を作成し、全 **`38 / 38` スイート PASS** を確認。
   - ローカル `main` へ Fast-Forward マージし、注釈付きタグ `v0.8.0` を付与。
   - `..\dist_public\engram-kernel-ai-public` に対して `--incremental` エクスポートを実行し、親コミット `32e56b6`（`v0.7.1`）の上にクリーンな `v0.8.0` コミット＋タグを生成し、5 ゲート監査＋簡体字 0 件監査まで PASS させる（**この時点では GitHub リモートへの `git push` は実行せず待機**）。
2. **フェーズ 2（最終確認後の `git push`）**:
   - `dist_public\engram-kernel-ai-public` 上の `git show --stat v0.7.1..v0.8.0` を確認後、`git push origin main --follow-tags` で公開 GitHub へ反映。
