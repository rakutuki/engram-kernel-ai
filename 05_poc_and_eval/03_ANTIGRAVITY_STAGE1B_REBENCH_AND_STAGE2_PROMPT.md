# 05_poc_and_eval (Part 3): Antigravity Stage-1B 高速再ベンチマーク ＆ Stage-2 未知 `.egm` ゼロショット汎化検証プロンプト

作成日: 2026-12-23  
用途: Stage-1 監査で特定された P0/P1 改善（`slim_db.py` 記号クエリ正規化・`openai_core_adapter.py` Non-Thinking/部分根拠捏造防止/1行JSON例示・`host_fsm.py` 空L2短絡・`train_grafting.py` 2段階接ぎ木標準化）のコミット後に、Google Antigravity で **Track A 再ベンチマーク（Stage-1B）** と **Track B 未知 Mod ゼロショット汎化検証（Stage-2）** を自律実行させるためのスタートプロンプト。

---

## そのまま貼り付けて使える開始プロンプト

```text
リポジトリルートの GEMINI.md、README.md、および 05_poc_and_eval/results/STAGE1_REAL_MODEL_AUDIT.md を最初に読み、すべての肥大化防止ルール・ABI不変条件・poc\.venv 実行ルールを遵守してください。

Stage-1 監査レポート（§6・§7）で特定された P0/P1 改善はすでに実装・単体検証済みです：
- `poc/ek_core/slim_db.py`: バッククォート・句読点・助詞除去サニタイザ（`extract_fts_query_terms`）＋ シンボル完全一致 1.75x RRF ブースト ＋ `has_chunks()`
- `poc/poc_a_router/openai_core_adapter.py`: `_TRIAGE_SYSTEM_PROMPT` への1行 JSON 例示・部分根拠時の未記載項目捏造禁止ルール・未閉じ `<think>` 切り詰め除去・短縮 JSON 正規化（`coerce_decision_dict`）・`decide()` 既定 Non-Thinking 強制（HTTP 400/422 自動フォールバック付き）
- `poc/poc_a_router/host_fsm.py`: `NONE (not searched yet)` と `SEARCHED_EMPTY` の状態分離 ＋ チャンク 0 件（未マウント）時の 1 ステップ短絡終了
- `poc/poc_b_socket/train_grafting.py`: 2段階ソケット接ぎ木（Phase 1 開ゲート射影ウォームアップ ＋ Phase 2 正例生存マージン付き双線形コサインゲート学習）と `backbone.eval()` 恒久固定の標準化

今回のミッションは、以下の Phase 0 → Track A (Stage-1B) → Track B (Stage-2) を順に実行し、定量監査レポートを `05_poc_and_eval/results/STAGE1B_AND_STAGE2_AUDIT.md` にまとめることです。

### Phase 0: プリフライト確認（最初に必ず実行）
1. `git status` で作業ツリーがクリーンであることを確認する。
2. `poc\.venv\Scripts\python.exe` で以下の全7検証スイートを実行し、100% PASS することを確認する：
   - `poc\tests\test_ek_core_e2e.py`
   - `poc\tests\test_poc_b_socket.py`
   - `poc\tests\test_poc_a_router_e2e.py`
   - `poc\tests\test_aimod_compiler_and_loader_e2e.py`
   - `poc\tests\test_openai_http_e2e.py`
   - `poc\tests\test_stage1_p0_fixes.py`
   - `poc\poc_b_socket\run_hf_grafting_mini.py --self-check`

### Track A (Stage-1B): P0/P1 修正後の高速実モデル再ベンチマーク ＆ 軽量コア比較
1. `Qwen/Qwen3-1.7B` を **Intel Arc 140V XPU (`bfloat16`)** 上の最小ローカル OpenAI 互換 HTTP サーバーとして一時起動する（Stage-1 の `float16` 9.4 tok/s から `bfloat16` 化によるスループット改善も併せて計測すること）。
2. Stage-1 と同一条件の **Canary 12問（`ek_cli.py bench --num-apis 12`）** および **`self_specs.aimod` 8問（仕様書セルフホスティング QA）** を再実行し、Stage-1（修正前）と Stage-1B（修正後）の Before / After 比較表を作成する：
   - `canary_sdk.aimod` マウント後の正答率（Stage-1: `33.3%` → 目標 `>= 91.7%`）
   - 未装着時の捏造率（`0.0%` 維持）とアンマウント直後のリーク率（`0.0%` 維持）
   - 4値 JSON `MicroDecisionFrame` 構文成功率（Stage-1: `0.0%` → 目標 `>= 95%`。完全スキーマ一致率と `coerce_decision_dict` 救済率を分けて記録すること）
   - 未マウント時の平均 FSM ステップ数（Stage-1: 空振り検索ループ → 修正後: `1.0 step` 短絡）とベンチ全体の所要時間短縮倍率
   - `self_specs.aimod` 8問の正答率（Stage-1: `75.0%` → 部分根拠捏造防止ルール後のスコア）および簡体字混入（Qwenese）率（`0.0%` 維持）
3. （任意・推奨）認証不要で取得可能な非 Thinking 系オープン小型モデル `HuggingFaceTB/SmolLM2-1.7B-Instruct` でも同じ Canary 12問ベンチを 1 回回し、`Qwen3-1.7B (Non-Thinking)` との JSON 従順性・無知自覚率・速度・日本語品質の比較表を追加する。

### Track B (Stage-2): 実エンコーダ接続による「未知 `.egm` ゼロショット汎化」＆ マルチ Mod オーバーレイ検証
Stage-1 の Track B では学習対象 20 件に対するソケット接ぎ木と 0-ULP スルー性を実証しました。Stage-2 では Modding AI 最大の核心である **「コアもソケットも再学習せず、初めて見る知識から高速生成した `.egm` を挿すだけで想起できるか（Fast モード vs Pro モード）」** を検証します。

1. 新規スクリプト `poc\poc_b_socket\run_stage2_zeroshot_egm.py` を作成する（重い外部フレームワークは追加せず、既存の `transformers` + `torch` + `ek_core` のみで実装すること。`--self-check` フラグで 10 秒以内に終わる軽量単体チェックも実装すること）。
2. **凍結テキストエンコーダ ＋ `TinyEncProjector` の接続**:
   - 既存の `transformers` (`AutoTokenizer` + `AutoModel`, mean-pooling + L2 norm, `requires_grad=False`) で動く軽量オープン埋め込みモデル（例: `intfloat/multilingual-e5-small` 等、~120MB級）を用いて、各 API 定義テキストから決定論的な意味ベクトルを生成し、`TinyEncProjector(d_enc -> 256)` で 256d Lex/Rel ソケット空間へ射影する。
3. **厳密な Train (`Seed-A`) / Unseen Eval (`Seed-B`) 分離実験**:
   - **学習セット (`Seed-A`)**: 架空 SDK ネームスペース群（例: `AetherFlux`, `VortexGrid`, `KuroganeIO` 等 60〜80 件の架空 API 仕様）とハードネガティブ一般文を用い、`Qwen/Qwen3-1.7B` 本体は **100% 凍結（更新テンソル 0 個）** のまま、2段階ソケット接ぎ木で `EngramKernelGraft` ソケットと `TinyEncProjector` のみを学習する（Arc 140V XPU `bfloat16` で数分以内）。
   - **完全未知テストセット (`Seed-B`)**: `Seed-A` と一切重複しない別ネームスペース（例: `HeliosNav`, `ChronoWeave` 等 20 件の新規架空 API）を用意し、**ソケットもコアも一切更新せずに** 以下の 3 条件を比較実測する：
     1. **Unmounted**: `.egm` 未装着時の対象トークン正解率（初トークン `return_type` / フル継続 3 項目）と平均 NLL
     2. **Zero-Shot Fast `.egm` (`ek-compile` 相当・勾配更新 0 回)**: 凍結エンコーダ＋学習済み `TinyEncProjector` の 1 回フォワードのみで `seed_b_fast.egm` を書き出し、`mmap` マウント（追加プロンプト 0 token）した際の正解率と平均 NLL
     3. **Pro-Mode Slot-Only `.egm` (`ek-compile --pro` 相当・ソケット＆コア凍結のまま `.egm` の 20 スロットベクトルのみを 15〜25 step 直接最適化)**: `seed_b_pro.egm` を書き出して `mmap` マウントした際の正解率と平均 NLL（Fast モードと Pro モードの品質・コンパイル時間のトレードオフ定量化！）
4. **マルチ Mod 同時装着（OverlayFS `replace` パッチ）＆ Null-Safe ストレステスト**:
   - `ModLoadOrderStack` に複数（5 個以上）の `.egm` カートリッジを同時マウントし、`Seed-B` のうち 4 件の戻り値・エラーコードを上書きする上位パッチ `.egm` (`conflict_policy="replace"`) を重ねた状態で、①パッチ対象 4 件が旧値リーク 0% で新値に切り替わること、②無関係な一般文 50 文での E2E Null-Safe 誤発火率が `< 0.5%` に収まること、③全アンマウント後に `0.000000` (0-ULP 完全一致) に戻ることを実測する。

### 完了条件と成果物
- モデルの巨大重みや一時生成バイナリ（`.safetensors`, `.egm`, `.db`, `.aimod`）は `.gitignore` 通り一切 Git にステージング・コミットしないこと。
- 実験条件・Before/After 比較表・Fast vs Pro `.egm` トレードオフ表・考察（「さらに削れる点／足すべき点」）を `05_poc_and_eval/results/STAGE1B_AND_STAGE2_AUDIT.md` に記録する。
- 最後に既存の全7スイート ＋ `run_stage2_zeroshot_egm.py --self-check` の計8スイートすべてが PASS（終了コード 0）することを確認して報告すること。
```
