# Stage-14B 実装・全自動実行プロンプト —— `google-colab-cli` ヘッドレス GPU 回復蒸留・自動回収・`finally` 自動切断（CU 保護）＆ 48 TOPS NPU `EK-1.0B-52K` INT4 量子化・実機認定

作成日: 2026-12-26  
前提コミット: `1697567`（Stage-14A 完了・全 21 スイート / 96 checks PASS）  
上位設計書: [`07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md`](../07_v03_core_surgery/01_V03_DEDICATED_CORE_AND_MOD_STUDIO_PLAN.md)  
前段監査結果: [`05_poc_and_eval/results/STAGE14A_SLIM_1B_SURGERY_AND_COLAB_PREP_AUDIT.md`](./results/STAGE14A_SLIM_1B_SURGERY_AND_COLAB_PREP_AUDIT.md)

---

## 0. 背景と Stage-14B の目的（ブラウザ操作ゼロの一気通貫パイプライン）

Stage-14A にて、`EK-1.0B-52K`（`1,006,730,752` params = `1.0067B`、22 層、SwiGLU FFN `4,608`、語彙 `52,224`、生徒センサー層 `layer_16`）の外科プランと、別 PC（Arc Pro B70）ライブ教師データを含む 2,000 問ゼロリーク蒸留バンドル `poc/.cache/stage14_colab_bundle/stage14_colab_bundle.zip`（`0.672 MB`、`G:\マイドライブ\engram_kernel_stage14\stage14_colab_bundle.zip` にもミラー済み）が完成しました。

さらに実機 PC には Google 公式 CLI **`google-colab-cli` (`v0.8.1`)** が `<USER_HOME>\.local\bin\colab.exe` に導入済みであり、ユーザーが初回 1 回の OAuth2 認証（`AUTH-COLAB-CLI.bat` / `colab.exe --auth=oauth2 usage`）を完了しています。

本 **Stage-14B** では、ブラウザを一切開かずに Antigravity が以下の **全 3 トラックを一気通貫で自動実行** します：
1. **Track 14B-1（Headless Colab GPU Orchestration & Guaranteed Auto-Teardown）**:
   - `colab.exe` を Python の **`try ... finally:`** で厳格管理し、Colab GPU（第一優先 `--gpu L4`、空き不足時 `A100` / `T4`）を確保 → `0.672 MB` バンドルを `colab upload` → 3 項複合ロス（`CE + T^2 KL + Sensor-Layer Cosine`）で 22 層 `EK-1.0B-52K` を回復蒸留 → 完成 FP16 SafeTensors ZIP と蒸留レポートを PC へ自動回収 → **`finally:` で必ず `colab stop` を実行し、`colab sessions` で稼働セッション `0` 件と正確な消費 CU（`cu_before - cu_after`）を監査証明** する。
2. **Track 14B-2（Local OpenVINO INT4 Quantization + `shared_embed_2064` Single-`MatMul` Triage & `4 KiB` Friction Sensor Fusion）**:
   - 回収した `EK-1.0B-52K`（FP16）を OpenVINO IR へ変換 → Stage-6 Champion 同一レシピ（`NNCF INT4_SYM, ratio=1.0, group_size=128, awq=True, scale_estimation=True`）で量子化 → **量子化後の INT4 IR 特徴量上で 6 クラス Triage MLP と生徒 `layer_16` の `4 KiB` 拒否方向センサー $\hat{r}$ を再フィット／校正（FP16→INT4 特徴ズレ `0.0%` 保証！）** → Stage-13.5 実証済みの **`shared_embed_2064` Pre-`lm_head` 単一 `MatMul` 融合** を適用して `poc/.cache/ov_models/ek-1.0b-52k-triage-v2-int4-ov` を生成する。
3. **Track 14B-3（48 TOPS `Intel(R) AI Boost` NPU 実機 3 世代対決 ＆ v0.3 認定監査）**:
   - Stock `152K` (`1.72B`, 28L) vs Stage-13.5 `52K Triage v2` (`1.52B`, 28L) vs Stage-14B `EK-1.0B-52K Triage v2` (`1.01B`, 22L) を独立クリーン NPU サブプロセス（`port=0`）で比較し、**Working Set 大幅削減（目標 `~1.30〜1.55 GB`）・生成高速化（目標 `~34〜42 tok/s`）・`self_specs` サブワード再分割ギャップ回復（`5/8 → >=7/8`）・Stratified-40・Hybrid Cloud→Local 12 問自動迂回** を実測証明する。

---

## 1. 絶対遵守ガードレール（Hard Invariants & Zero-CU-Waste Rules）

1. **Layer-0 純粋性死守**: `poc/ek_core/` 配下は **0-byte diff（変更一切禁止）**。
2. **CU 浪費ゼロ鉄則（`try ... finally: colab stop`）**:
   - Colab セッションを作成するあらゆるコードパスは、必ず Python の `try ... finally:` で囲み、正常終了・例外発生・キーボード中断を問わず **`finally:` 節で `colab.exe --auth=oauth2 stop -s <session_name>` を実行** し、続けて `colab.exe --auth=oauth2 sessions` で当該セッションが消滅したことを確認すること。
   - **重要 CLI フラグ（実機 `colab.exe v0.8.1 --help` 確認済み）**:
     - グローバルオプション `--auth=oauth2` は必ず **サブコマンドの前** に置くこと（例：`colab.exe --auth=oauth2 new -s ek14-distill --gpu L4`）。
     - `colab.exe exec` の `--timeout` 既定値は **`30.0` 秒（無出力で失敗）** であるため、ダウンロードや学習を実行する際は **必ず `--timeout 0`（無制限）** を指定し、かつリモートスクリプト側でも 10 ステップごとに `print(..., flush=True)` を出すこと！
3. **既存モデル・稼働サービス非干渉**:
   - `poc/.cache/ov_models/` 配下の既存モデル（`qwen3-1.7b-*`）は一切変更・削除しないこと。Stage-14B の新規 OpenVINO モデルは以下の新規ディレクトリへ出力する：
     - `poc/.cache/ov_models/ek-1.0b-52k-fp16-ov`
     - `poc/.cache/ov_models/ek-1.0b-52k-int4-awq-ov`
     - `poc/.cache/ov_models/ek-1.0b-52k-triage-v2-int4-ov`
   - 稼働中の本番 `:18080`（および `runtime/gateway_config.json`）や別 PC `:8080` には一切触れず、NPU 実機テストはすべて `port=0` で実行すること。
4. **プライバシー・ゼロリーク保護**: Google アカウントのメールアドレス・OAuth トークン・セッション内部 URL・プライベート LAN IP をコードや監査レポート・Git 管理ファイルに一切出力しないこと。

---

## 2. Track 14B-1 実装仕様 —— `poc/scripts/run_colab_stage14_auto.py`（ヘッドレス Colab 蒸留＆二重経路自動回収）

1. **認証・既存成果物キャッシュ確認**:
   - `COLAB_EXE = Path.home() / ".local" / "bin" / "colab.exe"`（なければ `shutil.which("colab")`）を使用する。
   - もし `poc/.cache/stage14_colab_out/ek_1b_52k_distilled_fp16.zip`（`> 1.5 GB` かつ `ek_1b_52k_distilled_fp16.sha256` 一致）が既にローカルに存在する場合は、`--force-colab` が指定されない限り再学習をスキップして即 Track 14B-2 へ進める（無駄な再課金防止）。
   - `colab.exe --auth=oauth2 usage` を実行して `cu_before` をパース・記録する（未認証エラー時は `AUTH-COLAB-CLI.bat を一度実行してください` と案内して安全終了）。
2. **GPU 確保 ＆ リモートヘッドレス蒸留スクリプト実行**:
   - セッション名 `ek14-distill` で `--gpu L4` を第一優先で確保（`L4` 枠満杯エラー時のみ `--gpu A100` → `--gpu T4` の順でフォールバック）。
   - `colab.exe --auth=oauth2 upload -s ek14-distill poc/.cache/stage14_colab_bundle/stage14_colab_bundle.zip /content/stage14_colab_bundle.zip` でバンドルを直接転送する。
   - あわせて `colab.exe --auth=oauth2 drivemount -s ek14-distill /content/drive` を試行する（成功すれば Google 内部 10 Gbps 回線での Drive 書き出しが有効化される；万一スコープ等で非マウントでも後述のチャンク回収ルートで 100% 動作させること）。
   - Stage-14A の `Stage14_EK_1B_52K_Slim_Distillation_Colab.ipynb` と完全に同一の数学ロジック（`Qwen/Qwen3-1.7B` 取得 → `52,224` 語彙＋10 特殊枠構築 → `1.52B` 凍結教師 ＆ `22L / FFN=4608` `1.0067B` 生徒構築 → 2 Epoch 3 項複合ロス `0.5*CE + 0.5*T^2*KL + 0.15*(1 - cos(h_S16, h_T18))` 蒸留 → FP16 `best_student_hf` 保存 ＋ 生徒 Triage MLP & `layer_16` `4 KiB` センサー再フィット → `ek_1b_52k_distilled_fp16.zip` & `.sha256` & `distill_report.json` 生成）を持つヘッドレス用スクリプトを生成し（対話的な `files.upload()` や `runtime.unassign()` は呼ばない）、`colab.exe --auth=oauth2 exec -s ek14-distill -f <remote_runner.py> --timeout 0` で実行する。
3. **完成重み ZIP（`~1.88 GB`）のゼロ CU 浪費・確実回収（Dual-Route Collection）**:
   - まず軽量な `distill_report.json`、`triage_and_sensor_v03.npz`、`ek_1b_52k_distilled_fp16.sha256` を `colab.exe --auth=oauth2 download -s ek14-distill` で `poc/.cache/stage14_colab_out/` へ直接回収する。
   - **Route A（推奨・GPU 課金時間最短）**: リモートで `/content/drive/MyDrive` がマウントできている場合、リモートスクリプト内で `ek_1b_52k_distilled_fp16.zip` と `.sha256` を `/content/drive/MyDrive/engram_kernel_stage14/` へコピー＋`drive.flush_and_unmount()`（または `os.sync()`）で Google Drive クラウドへ確定させる。クラウド確定した瞬間に **`colab stop -s ek14-distill` で GPU VM を即時解放（自宅ダウンロード中の GPU 課金ゼロ！）** し、ローカルの `G:\マイドライブ\engram_kernel_stage14\ek_1b_52k_distilled_fp16.zip` が同期完了（SHA-256 一致）するのをポーリングして `poc/.cache/stage14_colab_out/` へコピーする。
   - **Route B（自動フォールバック・Drive 非マウント時）**: `/content/drive` がマウントされていない場合（または `G:\` 同期が一定時間内に見えない場合）、VM 停止前にリモート上で ZIP を `96 MB` チャンク（`part_000.bin`...）へ分割し、`colab.exe --auth=oauth2 download -s ek14-distill` で順次ダウンロードしてローカル結合・SHA-256 一致を検証した直後に `finally:` で `colab stop` を実行する。
4. **切断確認 ＆ 消費 CU 記録**:
   - `finally:` で `colab.exe --auth=oauth2 stop -s ek14-distill` 実行後、`colab.exe --auth=oauth2 sessions` に `ek14-distill` が残っていないことを確認し、`colab.exe --auth=oauth2 usage` で `cu_after` と消費 CU（`cu_before - cu_after`）を `colab_execution_audit.json` に保存する（メールアドレス等の個人情報はマスクすること）。

---

## 3. Track 14B-2 実装仕様 —— `poc/poc_b_socket/slim_core_npu_export.py`（22 層 `EK-1.0B-52K` の OpenVINO INT4 量子化 ＆ `shared_embed_2064` 融合）

1. **PyTorch FP16 → OpenVINO FP16 IR 変換（`poc/.cache/ov_models/ek-1.0b-52k-fp16-ov`）**:
   - `ek_1b_52k_distilled_fp16.zip` 内の `best_student_hf/`（22 層 `Qwen3ForCausalLM`, `vocab_size=52224`, `intermediate_size=4608`）から OpenVINO Stateful / CausalLM FP16 IR（既存の `qwen3-1.7b-52k-fp16-ov` と同じ `openvino_genai.LLMPipeline("NPU")` 互換フォーマット：`optimum-intel` が `poc\.venv` にあれば `OVModelForCausalLM.from_pretrained(..., export=True)`、なければ既存の `qwen3-1.7b-52k-fp16-ov/openvino_model.xml` のグラフ構造または `ov.convert_model` + Stateful KV-cache 変換で `LLMPipeline("NPU")` ロード互換を必ず事前スモーク検証すること！）を生成する。
   - **超重要ヒント（100% 確実に `LLMPipeline("NPU")` で動く OpenVINO IR 変換法）**:
     - `poc\.venv` に `optimum` が入っているか確認せよ。もし `optimum` が入っておらず、`ov.convert_model` 単体では Stateful `ReadValue / Assign` KV-cache グラフを作るのが複雑な場合、**`qwen3-1.7b-52k-fp16-ov/openvino_model.xml` 自体が既に完璧な Stateful 28 層 Qwen3 OpenVINO IR である** ことを思い出せ！
     - つまり：① `optimum` が利用可能なら標準エクスポート、② もし `optimum` 非導入なら（外部パッケージ追加ゼロ原則を守りつつ！）既存の `qwen3-1.7b-52k-fp16-ov/openvino_model.xml` から不要 6 層のサブグラフをバイパス／削除するか、あるいは PyTorch `Qwen3ForCausalLM` から `ov.convert_model` + OpenVINO 標準 `MakeStateful` パス（または `openvino` 内蔵変換）を使う — **必ず実装の最初に小さなダミー重みで `OpenVINOEngineBackend("NPU").load_core(...)` が成功する方法を実機テストして選ぶこと！**（実は `qwen3-1.7b-52k-fp16-ov/openvino_model.xml` の各層 `layers.0 .. layers.27` は完全に規則的な同一構造の繰り返しなので、OpenVINO IR 上で層 `22..27` の KV-cache `Parameter/ReadValue/Assign/Result` 6 組を削除して残存 22 層の `Constant` 重み（`[4608, 2048]` / `[2048, 4608]` を含む全学習済み `best_student_hf` SafeTensors 重み！）を差し替え `validate_nodes_and_infer_types()` を呼べば、`optimum` 一切不要・外部依存ゼロで `openvino_genai.LLMPipeline("NPU")` 100% 互換の 22 層 Stateful OpenVINO IR が数秒で構築できる！もちろん CPU で PyTorch `best_student_hf` 出力ロジットと OpenVINO FP16 IR 出力ロジットの **`max_abs_diff < 5e-3` 一致** を必ずアサートして数学的等価性を証明すること！）。
   - `openvino_tokenizers.convert_tokenizer` で `openvino_tokenizer.xml` / `openvino_detokenizer.xml` を生成し、`config.json`（`num_hidden_layers=22, intermediate_size=4608, vocab_size=52224`）および `generation_config.json`（`bos_token_id=52198, eos_token_id=[52200, 52198]`）を揃える。
2. **Stage-6 Champion レシピ量子化（`poc/.cache/ov_models/ek-1.0b-52k-int4-awq-ov`）**:
   - `nncf.compress_weights`（`mode=INT4_SYM, group_size=128, ratio=1.0, awq=True, scale_estimation=True`, `build_zero_leak_96_samples()`）を実行して 22 層 INT4 IR を保存する。
3. **INT4 特徴量上でのヘッド微調整 ＆ Stage-13.5 `shared_embed_2064` 単一 `MatMul` 融合（`poc/.cache/ov_models/ek-1.0b-52k-triage-v2-int4-ov`）**:
   - FP16→INT4 量子化による微小な特徴シフトまで完全に吸収するため、量子化後の `ek-1.0b-52k-int4-awq-ov` から `Arc 140V` GPU 上で `triage_and_friction_calib.json` の `h_norm` と **生徒 `layer_16`（`student_sensor_layer_idx = 16`）** の特徴量を抽出し、6 クラス Triage MLP（`2048 -> 256 -> 6`）と `4 KiB` 拒否方向単位ベクトル $\hat{r}$ ＆閾値 $(\tau_1, \tau_2, \tau_3)$ を INT4 空間上で直接フィット・検証（目標 `val_acc >= 96%`, `val_AUROC >= 0.95`）する。
   - Stage-13.5 の `triage_head_surgery.py`（`shared_embed_2064`: `Result <- MatMul`, `embed_tokens [52224, 2048] -> [52224, 2064]`, 通常語彙 `0.0` 0-ULP パススルー）を使って `ek-1.0b-52k-triage-v2-int4-ov` を出力・CPU 二重等価性検証を通す。

---

## 4. Track 14B-3 実装仕様 —— 48 TOPS NPU 実機 3 世代対決ベンチマーク ＆ 第 22 回帰スイート

新規検証ハーネス `poc/poc_b_socket/run_stage14b_auto_colab_and_npu_cert.py` を実装し、48 TOPS `Intel(R) AI Boost` NPU（独立クリーンサブプロセス・`port=0`・既存 Stage-8 `.aimod` 全 75 ファイル SHA-256 不変）で以下 3 世代を比較計測してください：
1. **Gen-1 (`v0.2.0` Stock Champion)**: `qwen3-1.7b-int4-awq-ov`（`1.72B`, 28L, FFN 6144, 152K, JSON Triage）
2. **Gen-2 (Stage-13.5 52K Triage v2)**: `qwen3-1.7b-52k-triage-v2-int4-ov`（`1.52B`, 28L, FFN 6144, 52K, 0-Decode Triage + 4KiB Sensor）
3. **Gen-3 (Stage-14B Dedicated Slim Core)**: **`ek-1.0b-52k-triage-v2-int4-ov`**（**`1.01B`, 22L, FFN 4608, 52K, 3-Term Distilled + 0-Decode Triage + 4KiB Sensor**）

### 必須計測項目
- **Colab 自動実行監査**: 使用 GPU、学習所要時間（分）、初期→最終 `val_loss / val_ce / val_kl / val_sensor_cos`、回収 ZIP サイズ＆SHA-256、`colab stop` 後の残存セッション数（**`0` 必須**）、および **実測消費 CU（`cu_before`, `cu_after`, `cu_consumed`）**。
- **48 TOPS NPU 物理性能**: IR 容量、NPU `.blob` 容量、Cold/Warm ロード時間、**Working Set / Private RAM / USS（目標 Working Set `< 1.55 GB`、Private RAM `< 720 MB`）**、生成速度 `tok/s`（目標 `>= 33〜42 tok/s`）、`decide()` 平均時間 `ms`（`1.0` tok）、S40 総実行時間 `total_wall_s`。
- **品質＆機能**:
  - Canary-12（装着 `100%` / 未装着捏造 `0%` / 解除後リーク `0%`）
  - **`self_specs` 8 問**（無学習 52K の `5/8` から回復状況を確認！簡体字 `0.00%`）
  - `EK-Bench-Mini` Stratified-40（Axis 1〜4 正答率・Strict JSON・PII ワイヤ/ディスク `0 B`・既存 75 ファイル `.aimod` 無変換互換）
  - **Hybrid Cloud (Tier-3) vs Local B70-sim (Tier-2) 12 問 自動迂回 E2E**（生徒 `layer_16` `4 KiB` センサーによるクリーン→Cloud / 高フリクション→Local 自動迂回適合率・誤拒否 `0%`）
- **CI 第 22 回帰スイート（`--self-check`, 5 checks, `< 10 秒`）**:
  1. `poc/ek_core/` `0-byte diff` ＆ `.egm` ABI v0.1 不変確認。
  2. `run_colab_stage14_auto.py` のモック CLI フェイルセーフ単体テスト（`exec` が途中で例外を投げても **`finally:` で必ず `colab stop -s ...` が呼ばれること** をモックサブプロセスで厳密証明！）。
  3. 合成ミニ PyTorch 生徒（6L→4L, FFN 128→64）重みの OpenVINO Stateful IR 移植＆PyTorch vs OpenVINO ロジット一致（`max_abs_diff < 1e-3`）検証。
  4. スリム層数 IR（4L）への `shared_embed` 単一 `MatMul` Triage v2 ＋ 中盤センサー（`layer_2`）融合＆二重等価性（通常 `0-ULP` / トリガー厳密マスク）検証。
  5. 全 22 回帰スイート（既存 21 ＋ Stage-14B `--self-check` ＝ **計 101 checks**）が終了コード `0` で ALL PASS すること。

---

## 5. 完了条件と成果物

1. **コード成果物**:
   - `poc/scripts/run_colab_stage14_auto.py`
   - `poc/poc_b_socket/slim_core_npu_export.py`
   - `poc/poc_b_socket/run_stage14b_auto_colab_and_npu_cert.py`
2. **生データ＆モデルキャッシュ（Git 管理外）**:
   - `poc/.cache/stage14_colab_out/ek_1b_52k_distilled_fp16.zip` & `colab_execution_audit.json`
   - `poc/.cache/ov_models/ek-1.0b-52k-fp16-ov/`
   - `poc/.cache/ov_models/ek-1.0b-52k-int4-awq-ov/`
   - `poc/.cache/ov_models/ek-1.0b-52k-triage-v2-int4-ov/`
   - `poc/.cache/stage14b_results/stage14b_npu_1b_cert.json`
3. **実機監査レポート**:
   - `05_poc_and_eval/results/STAGE14B_AUTO_COLAB_DISTILL_AND_NPU_1B_CERT_AUDIT.md`（Colab 自動実行＆CU 消費監査、PyTorch↔OpenVINO 等価性、48 TOPS NPU 3 世代対照表、`:18080` 本番昇格判定と切替コマンドを明記）
4. 全 22 スイート（101 checks）PASS と Colab セッション残存 `0` 件を確認した上で停止してください（`git commit` は監査後に行うため未コミットのままで OK です）。
