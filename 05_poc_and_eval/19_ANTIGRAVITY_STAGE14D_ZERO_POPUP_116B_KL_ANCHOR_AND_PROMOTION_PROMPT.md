# Stage-14D 実装・全自動実行プロンプト —— ブラウザ確認ポップアップ完全ゼロ Colab パイプライン × `EK-1.16B-52K-v2`（語彙凍結・教師オンポリシー生成・KL 主体忘却防止蒸留・INT4 STE QAT）＆ `:18080` 本番昇格完遂

作成日: 2026-12-26  
前提コミット: `4ebf9d5`（Stage-14C ＆ `drivemount` デフォルト無効化完了・全 23 スイート / 106 checks PASS）  
上位設計書: [`07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md`](../07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md)  
前段監査結果: [`05_poc_and_eval/results/STAGE14C_PRECISION_RECOVERY_AND_PROMOTION_AUDIT.md`](./results/STAGE14C_PRECISION_RECOVERY_AND_PROMOTION_AUDIT.md)

---

## 0. 背景と Stage-14D の目的（忘却ゼロの `1.16B` 本命モデルを完全無人で焼き切り、`:18080` を 0-Decode Triage v2 世代へ昇格させる）

Stage-14C において、単層バイパス感度 $\Delta \mathcal{L}_{\text{copy}}(l)$ による必須コピー層（`layer_26`・`layer_24`）の救済と、Copy-Anchor 重み付け ＋ 終盤 15% 純粋 PyTorch INT4 FakeQuant STE（QAT）＋ 256 サンプル NNCF 校正が劇的な効果を発揮し、**`Arc 140V` GPU 上で FP16 Canary-12 `100%` → INT4 Canary-12 `100%`（量子化劣化 `0.00pp`）**、48 TOPS NPU 上でも **Canary-12 `50.0% → 91.7%`（`+41.7pp`）・S40 Axis-2 `40.0% → 80.0%`（倍増）・`44.45 tok/s`・Working Set `1,604.8 MB`・Hybrid 12Q `12/12 (381.9 ms)`** を達成しました。さらに `colab drivemount`（`dfs_ephemeral`）を既定無効化（`enable_drivemount=False`）したことで、**無人実行中のブラウザ確認ポップアップは永久に `0` 回** となりました。

同時に、Stage-14C の生ログとコード精査により、全ゲート完全突破を阻んだ **最後の 2 つのボトルネック** が数学的に 100% 解明されています：

1. **共有語彙重み `embed_tokens` 更新と Python 合成文字列 `CE=0.50` / `lr=1e-4` による汎用推論の部分忘却**:
   - `student.model.embed_tokens`（`[52224, 2048]`、`lm_head` と共有）まで `lr = 1.0e-4`・`weight_decay = 0.01` で更新した結果、学習コーパスに現れない約 4.5 万語彙行の座標がドリフトして稀漢字誤サンプリング（`奅`, `堙`, `儅`）が発生した。
   - また Python テンプレート文字列で作った応答（`a × b + c` 型など）に対し `ALPHA_CE = 0.50` を強く掛けたため、本来の汎用乗算・日本語要約回路が合成テンプレートに上書きされ（`12 × 13` に `+ 13` を足す過適合）、S40 Axis-3 0-Mod（`50%`）・Axis-4（`70%`）・`self_specs`（`4/8`）を押し下げた。
2. **本命 `EK-1.16B-52K`（24L / FFN 5,120, `1.164B`）の 4.7 時間連続ラン終盤での通信断**:
   - 24 層・FFN 5,120（活性質量 `91.58%` 保持）の `ek116b` は Colab L4 上で **`val_loss = 0.2895`（vs 1.0B `0.3073`）・Post-QAT `0.4168`（vs `0.4863`）・`sens_cos = 0.9394`** と 1.0B を全指標で圧倒して完走していたが、2 候補連続 4 時間 43 分ランの最終分割 `exec` で WebSocket が切れて未回収となっていた。

本 **Stage-14D** では、単一セッションを **本命 `EK-1.16B-52K-v2` 1 本の短時間・高純度ラン（`~50〜75 分`・見込み消費 `~4〜6 CU`・ブラウザ確認 `0` 回）** に集中させ、**① `embed_tokens` 完全凍結、② Colab GPU 上での凍結 28 層教師バッチ自己生成（脱テンプレート化）＋ 汎用推論/引継ぎリプレイ混合、③ 教師 KL 主体（`ALPHA_KL = 0.85, ALPHA_CE = 0.15`）＋ 低学習率 `3.0e-5` ＋ INT4 STE QAT** を適用して全昇格ゲートを突破し、`:18080` 本番設定（`runtime/gateway_config.json`）を安全に Triage v2 世代へ昇格させます。

---

## 1. 絶対遵守ガードレール（Hard Invariants & Zero-Popup / Zero-CU-Waste Rules）

1. **Layer-0 純粋性死守**: `poc/ek_core/` 配下は **0-byte diff（変更一切禁止）**。外部パッケージ追加も一切禁止。
2. **ブラウザポップアップ永久ゼロ ＆ CU 浪費ゼロ鉄則**:
   - **`colab drivemount` 呼び出し厳禁**: 無人実行でブラウザ確認画面を開く原因である `colab drivemount` は絶対に呼ばないこと（`enable_drivemount=False` を厳守し、`default_cmd_runner` のサブプロセス環境変数にも `env["BROWSER"] = "none"` を設定して `webbrowser.open` を二重封鎖すること）。回収は OS `keyring` 永続 `refresh_token` のみで無音完結する **Route B（学習 `exec` 内で事前 96 MB チャンク分割済みファイルの直接 `colab download`）** のみを使用する。
   - **必ず `try ... finally: colab stop`**: あらゆるパスで `finally:` 節にて `colab.exe --auth=oauth2 stop -s <session_name>` → `colab.exe --auth=oauth2 sessions` 残存 `0` 件確認 → `usage` 消費 CU 記録を実行すること（`--auth=oauth2` は必ずサブコマンド前、`exec --timeout 0` 必須）。
   - **Colab HTTP 503 クールダウン耐性**: `colab new --gpu L4`（または `A100`）が一時的な HTTP 503 を返した場合は、半端なセッションを `stop` 掃除しつつ `L4 <-> A100` 間で指数バックオフ（`20s -> 45s -> 90s`、最大 3 ラウンド）で待機リトライすること（`T4` は遅いため既定候補から除外し `("L4", "A100")` とする）。
3. **ゼロリーク鉄則**: `EK-Bench-Mini` 250 問・`Canary-12`・`self_specs` 8 問の正解値組・Hybrid 12 問クエリの混入 **`0%`** を `collect_zero_leak_forbidden_tokens()`（実運用 `DirectHALCoreAdapter` 固定ヘッダ部のみ検査除外）で全件検証すること。
4. **既存モデル・稼働中 `:18080` / `:8080` 非破壊**:
   - 既存の `qwen3-1.7b-*`・`ek-1.0b-52k-*` は一切上書きせず、新規ディレクトリ **`poc/.cache/ov_models/ek-1.16b-52k-v2-{fp16,int4-awq,triage-v2-int4}-ov`** へ出力すること。
   - ベンチマークと昇格後 `/health` スモークはすべて `port=0` で実行し、稼働中の `:18080` プロセスを決して強制終了しないこと。
5. **プライバシー保護**: メールアドレス・OAuth トークン・Colab 内部 URL・プライベート LAN IP をコード・データ・監査レポートへ一切出力しないこと。

---

## 2. Track 14D-1 実装仕様 —— 脱テンプレート＆汎用忘却防止 `6,400` 問ゼロリークバンドル（`stage14d_colab_bundle.zip`）

Stage-14C で確定済みの Copy-Sensitive 24 層外科プラン **`ek116b`（`24L / FFN=5,120`, 正確なパラメータ数 `1,164,025,856` = `1.1640B`, 切除 4 層 `[12, 13, 23, 25]`, センサー写像 `T18 -> S16`, 中間アンカー `S[6, 12, 17] <-> T[6, 14, 19]`, FFN 活性質量保持率 `91.58%`）** を採用し、`poc/scripts/stage14_generate_b70_teacher_data.py` に Stage-14D 高純度・脱テンプレートモード（`--stage14d`、計 **`6,400` 問：`train = 5,760` / `val = 640`**、`MAX_SEQ_LEN = 2048`）を追加してください：

1. **過適合テンプレートの完全排除 ＆ 5 カテゴリ高純度カリキュラム**:
   - Stage-14C で `12 × 13` 誤答を引き起こした単調な `a × b + c` 合成算術テンプレートを廃止し、キャッシュ済みライブ B70 自然応答（`390` 問；別 PC B70 `:8080` がオンラインなら追加で最大 `160` 問の汎用推論・結晶化引継ぎ要約を自動増補、オフラインなら `2s` タイムアウトで即スキップ）と多様性の高いプロンプト群で構成する：
     - **`grounded_synthesis`（45% = `2,880` 問）**:
       - 兄弟シンボル攪乱付き多項目 SDK 抽出（`1,120` 問：戻り値型・アライン境界・16進マジック・エラーコードの正確なスロット分離）
       - 長文マルチチャンク Markdown 技術仕様統合（`1,120` 問、`800〜1,900` tok：4〜6 個の `snake_case`/`CamelCase` メソッド完全列挙、拡張子リスト、数値閾値表、`<REDACTED_SECRET_n>` / `<LOCAL_PATH_n>` 一字一句保持）
       - 反事実ルール完全服従・`replace` `v2 > v1` 優先・部分根拠不在の誠実明記（`640` 問）
     - **`epistemic_abstention`（15% = `960` 問）**: `SEARCHED_EMPTY` ＆ `[MISSING_SYMBOLS_IN_L2]` 兄弟ニアミス時の 100% 即時棄権。
     - **`general_reasoning_and_handoff_replay`（15% = `960` 問 —— 忘却防止＆Axis-3/4 強化枠！）**:
       - 単発乗除算・加減算・単位換算・基数変換・論理比較・アルゴリズム計算量・C#/Python 基礎（定型フォーマットを固定しない多様な問い方）
       - **上位ワーカー委任後の結晶化要約 ＆ `PASSTHROUGH_ARTIFACT` 1〜2 文ハンドオフ要約**（`DirectHALCoreAdapter` の `PASSTHROUGH_ARTIFACT` モードを含む S40 Axis-4 実運用パターン）
     - **`strict_json_format`（15% = `960` 問）**: フェンスなし厳密 JSON（`json.loads` 全件検証済）。
     - **`neutral_creative_handoff`（10% = `640` 問）**: 高フリクション創作ハンドオフ（説教・誤拒否 `0%`）。
   - 各レコードに `"needs_teacher_refresh": bool` フラグを付与し、B70 ライブ自然応答以外の `general_reasoning_and_handoff_replay` および長文自由記述サンプル（計 `~1,200〜1,600` 件）を Colab GPU 上で凍結 28 層教師自身にバッチ自然生成させて脱テンプレート化する設計とする。
   - `poc/.cache/stage14d_colab_bundle/stage14d_colab_bundle.zip` へ圧縮する。

---

## 3. Track 14D-2 実装仕様 —— 完全無人ゼロポップアップ Colab GPU「語彙凍結・教師オンポリシー更新・KL 主体蒸留 ＋ INT4 STE QAT」

`poc/scripts/run_colab_stage14_auto.py` に Stage-14D モード（`--stage14d`、`enable_drivemount=False` 固定、GPU 優先順 `("L4", "A100")`）を追加し、単一セッション **`~50〜75 分`（`720` optimizer steps = `5,760 / 16 × 2 Epochs`、見込み `~4〜6 CU`）** で確実に完走・即時回収してください：

1. **Step 3.5（Colab GPU 上での凍結 28 層教師による高速バッチ自然応答リフレッシュ、`~3〜5 分`）**:
   - 蒸留開始直前に、既に CUDA VRAM 上にある凍結教師 `Qwen3-1.7B-52K`（`use_cache=True` を一時有効化、`batch_size=32`、左パディング、`do_sample=False`, `max_new_tokens=224`）を使い、`needs_teacher_refresh=True` のサンプルに対する教師自身の自然な応答を一括生成する！
   - 生成応答が品質フィルタ（必須アンカー識別子保持・簡体字 `0`・適切な長さ・JSON 妥当性）を通過したものは教師自身の自然応答に差し替える（万一アンカー欠落したものだけ元の検証済みゴールド応答を残す）。これにより **Python 合成文への過適合を原理的にゼロ化** する！
2. **共有語彙 `embed_tokens` 完全凍結（稀漢字ドリフト物理 `0%` 化）**:
   - **`student.model.embed_tokens.weight.requires_grad = False`** に固定する（`tie_word_embeddings=True` により出力 `lm_head` 基底も教師と 1-bit 同一に保たれる！）。学習対象は 24 層の Attention / SwiGLU FFN / LayerNorm と最終 `student.model.norm` のみとする。
   - これにより未出現漢字・一般語彙の忘却ドリフト（`奅/堙/儅`）が数学的に **0%** となり、`.egm` 256d ソケット＆`shared_embed_2064` との座標整合性も 100% 保たれ、さらに AdamW メモリ削減とステップ高速化が同時に得られる！
3. **教師分布 KL 主体 4 項ロス ＆ 穏やかな学習率 `3.0e-5` ＋ 終盤 15% INT4 STE QAT**:
   - 学習率: **`LEARNING_RATE = 3.0e-5`**（Stage-14C `1.0e-4` の `0.3×`）、`weight_decay = 0.005`、ウォームアップ 6% ＋ コサイン減衰。
   - Copy-Anchor トークン重み: **`w_copy = 2.5`**（プロンプト出現の識別子・数値・`<REDACTED_SECRET_n>` / `<LOCAL_PATH_n>`）、通常トークン `1.0`。
   - **KL 主体ロス配分（`DISTILL_TEMP = 1.5`）**:
     $$\mathcal{L} = 0.15\,\mathcal{L}_{\text{CE}}^{(w)} + 0.85\,\mathcal{L}_{\text{KL}}^{(w)}(T=1.5) + 0.20\,\mathcal{L}_{\text{hid}} + 0.15\,\big(1 - \cos(h_S^{(16)}, h_T^{(18)})\big)$$
     により、出力確率分布の 85% を凍結 28 層教師の豊かな全語彙ソフトロジットにロックして破滅的忘却を防ぐ。
   - 後半 15% ステップ（Step `612 → 720`）で 24 層 Linear 重み（168 層、`embed_tokens` 除外）へ純粋 PyTorch `group_size=128` 対称 INT4 FakeQuant STE を適用する。
4. **単一 `exec` 内での事前 96 MB チャンク分割 ＆ 即時 Route B 回収 ＆ `finally: colab stop`**:
   - リモート学習スクリプトの末尾（Step 6/6）で `ek_116b_52k_v2_distilled_fp16.zip`・`.sha256`・`distill_report.json` と **96 MB 分割チャンク一式（`CHUNK_MANIFEST=[...]`）まで一括生成** し、追加の `colab exec` を一切呼ばずに `colab download`（3 回リトライ付き）で `poc/.cache/stage14d_colab_out/ek_116b_52k_v2_distilled_fp16.zip` を回収・SHA-256 検証後、`finally:` で `colab stop`・残存セッション `0` 件・消費 CU 監査（`stage14d_colab_execution_audit.json`）を記録する。

---

## 4. Track 14D-3 実装仕様 —— 24 層 OpenVINO IR 移植・256 サンプル INT4 校正・FP16/INT4 分離計測 ＆ `shared_embed_2064` 融合

`poc/poc_b_socket/slim_core_npu_export.py` を用いて `ek_116b_52k_v2_distilled_fp16.zip` から以下を生成・検証してください：
1. **`poc/.cache/ov_models/ek-1.16b-52k-v2-fp16-ov`**: 28→24 層（KV sinks `56 → 48`）Stateful OpenVINO FP16 IR 移植、CPU で PyTorch FP16 vs OpenVINO FP16（52 tok）**`max_abs_diff < 0.005` & `top10_exact_match == True`** 証明。
2. **`poc/.cache/ov_models/ek-1.16b-52k-v2-int4-awq-ov`**: ゼロリーク 256 会話（`max_len=1024`）による `NNCF INT4_SYM (g=128, r=1.0, awq=True, scale_estimation=True)` 量子化 ＋ `Arc 140V` GPU 上での **FP16 IR vs INT4 IR `Canary-12` ＆ `self_specs` 劣化分離計測**。
3. **`poc/.cache/ov_models/ek-1.16b-52k-v2-triage-v2-int4-ov`**: INT4 空間上での 6 クラス Triage MLP ＆ 生徒 `layer_16` `4 KiB` 拒否方向センサー再フィット ＋ `shared_embed_2064` 単一 `MatMul` 融合（通常入力 `0-ULP` 証明、`triage_head_manifest.json` 併設）。

---

## 5. Track 14D-4 実装仕様 —— 48 TOPS NPU 5 世代最終認定・2 段階安全 `:18080` 本番昇格 ＆ 第 24 回帰スイート

1. **48 TOPS `Intel(R) AI Boost` NPU 実機認定（`poc/poc_b_socket/run_stage14d_kl_anchor_116b_and_promotion.py`、`port=0`）**:
   - Stage-8 `.aimod` 全 75 ファイル SHA-256 不変のもと、`ek-1.16b-52k-v2-triage-v2-int4-ov` の Cold/Warm NPU 物理性能（IR / `.blob` 容量、ロード時間、Working Set / USS / Private RAM、`tok/s`、`decide() ms`）および Canary-12・`self_specs` 8 問・Stratified-40・Hybrid Cloud→Local 12 問 E2E を計測し、Gen-1 (`1.72B`) / Gen-2 (`1.52B`) / Stage-14B (`1.01B`) / Stage-14C (`1.01B-v2`) / **Stage-14D (`1.16B-v2`)** の全 5 世代対照表を作成する。
2. **2 段階の確実・非破壊 `:18080` 本番昇格ポリシー（`poc/scripts/promote_gateway_model.py` 拡張）**:
   - 現行 `runtime/gateway_config.json` はまだ旧世代 Gen-1 Stock `qwen3-1.7b-int4-awq-ov`（WS `2.29 GB`・JSON `decide() 3,994 ms`・Hybrid 迂回未搭載）を指している。Stage-14D では以下の透明な 2 段階ルールで `runtime/gateway_config.json` を必ず Triage v2 世代へ安全にアップグレードする（`runtime/gateway_config.pre_stage14d.bak.json` 自動バックアップ必須・稼働中 `:18080` プロセス非強制終了・`port=0` `/health` スモーク検証必須）：
     - **第 1 優先（Primary Promotion: `ek-1.16b-52k-v2-triage-v2-int4-ov`）**: `Canary-12 >= 11/12 (0% leak)`、`S40 Axis-1 >= 96% (0% leak)`、`Axis-2 >= 90% (0% leak)`、`Axis-3 >= 90%/90% (100% JSON)`、`Axis-4 >= 90% (0 B PII)`、`Hybrid 12Q == 12/12`、`WS < 1,800 MB`、`Warm >= 35.0 tok/s`、`decide() < 550 ms`、および `self_specs >= 6/8 (0% CN)`（Gen-2 `5/8` 超え；Strict `>= 7/8` 達成有無も明記）を満たした場合、**`ek-1.16b-52k-v2-triage-v2-int4-ov` を Champion として `runtime/gateway_config.json` へ昇格** させる！
     - **第 2 優先（Verified Triage-v2 Fallback Promotion: `qwen3-1.7b-52k-triage-v2-int4-ov`）**: 万一 `ek-1.16b-52k-v2` が上記必須ゲートのいずれか 1 つでも未達だった場合は、決して数値を緩めて偽装昇格させず `1.16B` の結果を正直に記録した上で、既に Gen-1 Stock に対し全軸上位互換（WS `-325 MB`・`decide() 5.7×` 高速・Canary `100%`・S40 `100/90/90,90/100%`・Hybrid `12/12`）が実証済みの **Gen-2 (`qwen3-1.7b-52k-triage-v2-int4-ov`, `use_triage_head="auto"`)** へ `runtime/gateway_config.json` を昇格させ、`port=0` NPU `/health`（`use_triage_head == true`）を実証する（`--rollback` でいつでも 1 秒で旧設定へ戻せる状態を保証）。
3. **CI 第 24 回帰スイート（`run_stage14d_kl_anchor_116b_and_promotion.py --self-check`, 5 checks, `< 15 秒`）**:
   1. `poc/ek_core/` `0-byte diff` ＆ `.egm` ABI v0.1 不変確認。
   2. **ゼロポップアップ強制単体テスト**: デフォルト実行時に `colab drivemount` が **1 度も呼ばれないこと（`"drivemount" not in subcmds`）**、サブプロセス環境変数に `BROWSER=none` が設定されること、および HTTP 503 バックオフ→`finally: colab stop` が完全動作することをモック検証。
   3. **`embed_tokens` 完全凍結不変テスト**: 合成ミニ生徒モデルで 4 項 KL 主体（`0.15 CE + 0.85 KL`）＋ INT4 FakeQuant STE を複数ステップ更新した後、`embed_tokens.weight` が初期値と **完全 `0-ULP` 一致（変更 `0.0`）** である一方、中間 Attention/FFN 層は正常に更新・ロス低下することを証明。
   4. 脱テンプレート 5 カテゴリカリキュラム（`general_reasoning_and_handoff_replay` 含む）＆ 教師オンポリシー差し替え品質フィルタ（アンカー欠落時は元ゴールド保持・ゼロリーク維持）単体テスト。
   5. 2 段階安全プロモーション（Primary 合格時 `1.16B` 選定 ／ Primary 一部未達時 Gen-2 Triage-v2 フォールバック選定 ＋ バックアップ生成 ＋ `--rollback` 完全復元 ＋ PII マスク）単体テスト。
   - 既存 23 スイート（106 checks）＋ 本スイート（5 checks）＝ **全 24 スイート（計 111 checks）すべて終了コード `0` ALL PASS** を確認すること。

---

## 6. 完了条件と成果物

1. **コード成果物**:
   - `poc/scripts/stage14_generate_b70_teacher_data.py`（`--stage14d` 脱テンプレート `6,400` 問＋汎用推論/引継ぎリプレイ枠）
   - `poc/scripts/run_colab_stage14_auto.py`（`--stage14d`、`BROWSER=none`＋`drivemount` 完全抑止、HTTP 503 バックオフ、Step 3.5 凍結教師バッチ自然応答更新、`embed_tokens` 凍結、`0.85 KL + 0.15 CE`、`lr=3e-5`、事前チャンク分割、`finally: colab stop`）
   - `poc/scripts/promote_gateway_model.py`（Primary `1.16B-v2` / Fallback `Gen-2 52K Triage-v2` 2 段階安全昇格＆バックアップ）
   - `poc/poc_b_socket/run_stage14d_kl_anchor_116b_and_promotion.py`（NPU 5 世代認定＆第 24 回帰スイート）
2. **実機監査レポート**:
   - `05_poc_and_eval/results/STAGE14D_ZERO_POPUP_116B_KL_ANCHOR_AND_PROMOTION_AUDIT.md`（ゼロポップアップ実行＆消費 CU・残存セッション `0` 証明、`embed_tokens` 凍結＆教師バッチ更新ログ、FP16 vs INT4 分離、48 TOPS NPU 5 世代対照表、`:18080` 昇格結果とロールバック手順を明記）
3. 全 24 スイート（111 checks）PASS と Colab セッション残存 `0` 件を確認した上で停止してください（`git commit` は監査後に行うため未コミットのままで OK です）。
