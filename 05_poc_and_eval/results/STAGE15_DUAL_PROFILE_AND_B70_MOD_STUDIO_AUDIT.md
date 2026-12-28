# Stage-15 (v0.3 Finale) 監査レポート: 公式デュアルコア NPU プロファイルシステム (`balanced` & `ultra-slim`)・OpenVINO GenAI ゼロ再コンパイル LoRA ランタイム・Desktop `Arc Pro B70` `.aimod` Mod Studio & 実シリコン 3 層認証

- **実施日**: 2026-12-27
- **ベースラインコミット**: Stage-14F (`c741e78`, 26/26 スイート・121 検証項目 PASS)
- **目標**: `engram-kernel-ai v0.3` マスタープランの完結として、(1) 2 種の公式 48 TOPS NPU コアプロファイル (`balanced` / `ultra-slim`) の標準化、(2) `openvino_genai==2026.5.1` ネイティブ `Adapter` / `AdapterConfig` によるゼロ再コンパイル 2-Slot LoRA ホットスワップおよび Phase-Gated `alpha=0.0` `0-ULP` Triage 分離の実シリコン実証、(3) Desktop `Intel Arc Pro B70` (`31.16 GB GDDR6`) 駆動のターンキー `.aimod` Mod Studio と Colab コンパニオンの整備、(4) 単一 SHA-256 カートリッジ 3 本による 3 層シリコン認証（**"One Cartridge, Any Engine Tier"**）および Suite #27 を含む全 27/27 CI 認証を完了する。

---

## 1. エグゼクティブサマリー

Stage-15 により、`engram-kernel-ai v0.3` は **「バックボーン重み 100% 凍結・純粋データ `.aimod` 単一パッケージ・NPU40XX / Arc iGPU ゼロ再コンパイル 2-Slot ホットスワップ」** を実機シリコン上で完全実証した。

| 検証軸 | 実測結果 | 判定 |
| :--- | :--- | :---: |
| **Layer-0 (`poc/ek_core/`) 差分** | **`0 bytes`**（`.egm` ABI v0.1 64B/264B 完全不変） | **PASS** |
| **公式デュアルコア NPU プロファイル** | `balanced` (`qwen3-1.7b-52k`, 28L) / `ultra-slim` (`ek-1.16b-52k`, 24L `v3`) 切替＋1秒ロールバック | **PASS** |
| **NPU40XX ネイティブ 2-Slot LoRA** | `openvino_genai==2026.5.1` `MODE_STATIC_RANK` で **28L / 24L 両コアとも実機稼働**（Warm Load `4.51 s` / `2.82 s`） | **PASS** |
| **ゼロ再コンパイル・ホットスワップ** | `compile_count = 1` 固定・純 LoRA スワップ **`0.009–0.013 ms`**（`< 5 ms` 基準を 380 倍以上余裕でクリア） | **PASS** |
| **One Cartridge, Any Engine Tier** | **同一 SHA-256 カートリッジ 3 本（39 ファイル）** を再ビルド `0 B` で 28L NPU・24L NPU・Arc 140V GPU すべてで実行 | **PASS** |
| **純粋ニューラル LoRA スタイル移転リフト** | プロンプトヒント完全 OFF で **24L NPU `+66.7pp`** (`Tactical 100.0%`, `Warm 66.7%`, `Analyst 50.0%`) / **28L NPU `+52.8pp`** / **Arc 140V `+50.0pp`** | **PASS** |
| **簡体字中国語 (Qwenese) 混入率** | **3 層全評価条件合計 `0.0%` (`0` 件)** | **PASS** |
| **Phase-Gated `0-ULP` ルーティング分離** | `cvec_phase_gate=False` 時 `alpha=0.0` 強制。28L/24L NPU で **`Hybrid 12Q = 12/12 (0-ULP parity=True)`**、Clean Unmount **`3/3` 完全一致・残留リーク `0/3`** | **PASS** |
| **Desktop `Arc Pro B70` 鍛造 & `:8080` 保護** | 6 本 (3 Mod × 2 コア) 320-step 一括鍛造 **`149.12 s`**、凍結ベース `0-ULP` 6/6、`finally:` で `:8080` が **`HTTP 200 OK (loaded: true)`** へ自動復帰 | **PASS** |
| **プライバシー・Stage-8 不変性・CI** | `PRIVATE_IP_RE = 0`, `OS_USER = 0`, Stage-8 `.aimod` `75/75` SHA-256 不変, **27/27 スイート (126 検証項目) ALL PASS** | **PASS** |

---

## 2. Track 15-1: 公式デュアルコア NPU プロファイルシステム (`balanced` vs `ultra-slim`)

### 2.1 公式 v0.3 コアプロファイル仕様 (`poc/poc_a_router/core_profiles.py`)

| プロファイル名 | `core_family` スラッグ | 実体 OpenVINO IR ディレクトリ | 層数 / FFN / パラメータ | Top-4 LoRA 層 / CVec 層 | センサー層 | 想定役割 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`balanced`** (既定 `:18080`) | `qwen3-1.7b-52k` | `qwen3-1.7b-52k-triage-v2-int4-ov` | 28L / 6144 / 1.516B | `[24..27]` / `[20..26]` | `layer_18` | 汎用標準コア（暗算 100%・12/12 摩擦・1.51 s NPU ロード） |
| **`ultra-slim`** (ゲーム共存) | `ek-1.16b-52k` | `ek-1.16b-52k-v3-triage-v2-int4-ov` | 24L / 5120 / 1.164B | `[20..23]` / `[16..22]` | `layer_16` | 3D ゲーム並列高速コア（約 39.4 tok/s・約 1.70 GB Warm WS、クリーン検証済み `v3` に固定バインド） |

### 2.2 実装と統合ポイント（`poc/ek_core/` 差分 `0 bytes`）
- **`poc/poc_a_router/core_profiles.py`**: `OFFICIAL_CORE_PROFILES`, `resolve_core_profile_model_dir()`, `detect_core_family_from_model_dir()`, `detect_core_profile_from_model_dir()` を実装。
- **`poc/scripts/promote_gateway_model.py`**: `--set-profile {balanced,ultra-slim}` および `--list-profiles` を追加。書き換え前に `runtime/gateway_config.pre_stage15_profile.bak.json` へ自動バックアップを保存し、`--rollback` で 1 秒未満復元（稼働中の `:18080` プロセスは一切停止しない）。最終状態はデフォルト **`balanced`** (`qwen3-1.7b-52k-triage-v2-int4-ov`, `use_triage_head: "auto"`) を維持。
- **`poc/ek_cli.py`**: `serve` / `chat` / `bench` / `mcp` に `--core-profile {balanced,ultra-slim}` および `--enable-lora-slots {auto,true,false}` を統合し、`studio build` サブコマンドを追加。
- **`poc/poc_a_router/ek_daemon.py` & `poc/poc_a_router/ui_cockpit.html`**: `GET /health` / `GET /v1/status` に `core_profile`, `active_core_family`, `active_lora_slots`, `active_cvec_mods`, `lora_runtime` テレメトリを追加し、Cockpit UI ヘッダに **Core** / **Adapters** 状態ピルをリアルタイム表示。起動時に `ProfileConfig(active_core_family=...)` へ自動配線することで、既存の `AimodLoader._resolve_adapter_path()` が `adapters/<core_family>/` を自動解決する。

---

## 3. Track 15-2: OpenVINO GenAI ネイティブゼロ再コンパイル LoRA ランタイム & Phase-Gate `0-ULP` 分離

### 3.1 実シリコン・プローブの重要発見 (`openvino_genai==2026.5.1`)

`Intel(R) AI Boost` (`NPU40XX`) および `Intel Arc 140V` (`GPU`) 上で、`qwen3-1.7b-52k-triage-v2-int4-ov` (`shared_embed_2064` + `PREFILL_HINT="DYNAMIC"`, `NPUW_LLM_PREFILL_CHUNK_SIZE=512`) に対して PEFT 形式 FP16 LoRA (`base_model.model.model.layers.{l}.{q_proj,v_proj,o_proj,down_proj}.lora_{A,B}.weight`, `r=16`) を実測検証した。

| デバイス | `AdapterConfig.Mode` | 2-Slot 初期化 | 実効出力変化 (`ad1 != ad2 != base`) | 未見アダプタゼロ再コンパイル切替 | `alpha=0.0` ベース完全復帰 | Warm `CACHE_DIR` 再ロード |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Intel(R) AI Boost` (`NPU40XX`)** | `MODE_STATIC_RANK` | **成功**（固定 `r=16+16=32`） | **確認済み (`True`)** | **確認済み (`True`)** | **完全一致 (`True`)** | **`2.07–4.51 s`** |
| **`Intel Arc 140V` (`GPU`)** | `MODE_AUTO` | **成功** | **確認済み (`True`)** | **確認済み (`True`)** | **完全一致 (`True`)** | **`2.63 s`** |

- **重要な工学的知見 (`NPU40XX` `MODE_STATIC_RANK` 固定ランク制約)**:
  - `NPU40XX` では `MODE_STATIC_RANK` で 2 スロット (`r=16 + r=16 = 32`) を確保して初回コンパイルしたあと、空の `AdapterConfig()`（ランク 0）を渡すと `variable_info.data_shape.compatible(...)` 形状不一致エラーとなる。
  - そこで `poc/poc_b_socket/ov_lora_runtime.py` (`OpenVINOLoRARuntimeBridge`) では、モデル `config.json` に一致する **全ゼロ FP16 プレースホルダ LoRA 2 本 (`slot_a_zero`, `slot_b_zero`)** を自動生成・キャッシュし、未装着スロットまたは `cvec_phase_gate=False` 時は常に `(zero_a, 0.0)` / `(zero_b, 0.0)` で埋めることで、**NPU40XX 上での完全ゼロ再コンパイル 2-Slot ホットスワップと `alpha=0.0` ベース完全復帰を両立**させた。

### 3.2 Phase-Gated `0-ULP` Triage & JSON 分離 (`hal_core_adapter.py` + `ov_lora_runtime.py`)
- **`cvec_phase_gate=False` (`decide()` 0-Decode Triage・Strict JSON 生成)**:
  - `build_generation_adapter_config(cvec_phase_gate=False)` が常に `[(zero_a, 0.0), (zero_b, 0.0)]` を適用し、`active_voice_contract_header(cvec_phase_gate=False)` も空文字 `""` を返す。
  - これによりペルソナ／スキル LoRA 装着中も、ルーティング・棄権判定・摩擦センサー・JSON 構文が数学的にベースモデルと同一挙動を保つ。
- **`cvec_phase_gate=True` (`synthesize_with_persona()`・表層発話)**:
  - Slot-A (`base_lang`) と Slot-B (`domain`) の LoRA を `GenerationConfig.adapters` に動的適用し、表層文体・フォーマットを自在に差し替える。万一ドライバ非互換が発生する環境でも `voice_contract.json` フォールバックへ自動縮退する耐障害構造も備えた。

---

## 4. Track 15-3: Turnkey `.aimod` Mod Studio & Desktop `Arc Pro B70` デュアルコア鍛造

### 4.1 整備したツール・レシピ・Colab コンパニオン
- **CLI & Studio エンジン**: `poc/scripts/mod_studio.py` および `ek_cli.py studio build --recipe <path> --out <dir.aimod> [--backend {b70-ssh,local-xpu,cpu-fast}] [--install-shelf]`
  - Step A: レシピ検証（プライベート IP / OS パス拒否）＋ Desktop `:8080` (`architec-ud-iq4-xs`) による途中切断耐性付きゼロリークデータ拡張（簡体字 0%・ベンチマーク 5-gram 除外・`[VERIFIED_FACTS]` 数値／コード 100% 厳密保持フィルタ）。
  - Step B: Desktop `Intel Arc Pro B70` (`31.16 GB GDDR6`) 上で、1 回の安全な `:8080` ポーズ＋`finally:` での `Win32_Process.Create` による `START-HERE59.bat` 復元・`/health == 200` 確認の枠内で、**28L (`qwen3-1.7b-52k`) と 24L (`ek-1.16b-52k` クリーン `v3`) の両方を一括鍛造**。PEFT 形式 (`peft_lora.safetensors` + `adapter_config.json`) と `EngineHAL` 互換 (`sidecar_lora.safetensors`) および対比 `4 KiB/層` FP16 Control Vector (`persona_cvec.safetensors`) を同時出力。
  - Step C: `knowledge_docs` がある場合は `compile_aimod_fast()` で 64B アライン `memory/knowledge.egm` + `memory/docs.db`（`PRAGMA journal_mode=DELETE` 固定により読取専用マウント時の `-wal`/`-shm` 発生ゼロ・完全不変 SHA-256 を保証）を生成し、厳格純粋データホワイトリスト（`.safetensors`, `.egm`, `.db`, `.json`, `.vec` のみ許可）で検証。
- **Colab コンパニオンノートブック**: `notebooks/Stage15_Aimod_Mod_Studio_Colab.ipynb`（ローカル B70 非保有ユーザー向け、ハードコードパス・LAN IP ゼロ、`google.colab.runtime.unassign()` 自動解放付き）。
- **公式ショーケースレシピ 3 種 (`poc/studio_recipes/`)**:
  1. `persona_tactical_navigator.json` (`slot_role="base_lang"`) + `assets/tactical_valkyrie_mk4_spec.md`（架空戦術地表艇 `AEGIS-Valkyrie MK-IV` 仕様書同梱）
  2. `persona_warm_partner.json` (`slot_role="base_lang"`, `reverie-core` ドロップイン参照ペルソナ設計)
  3. `skill_structured_analyst.json` (`slot_role="domain"`, 根本原因・トレードオフ・検証チェックリスト 3 見出し構造化)

### 4.2 Desktop `Intel Arc Pro B70` 320-step デュアルコア鍛造実績

- **ハードウェア**: `Intel(R) Arc(TM) Pro B70 Graphics` (`31.16 GB GDDR6`), 隔離 `.venv_xpu`, `HF_HUB_OFFLINE=1` + `use_kernels=False`
- **データセット合成**: 各 160 ペア（`:8080` 生成 74 / 63 / 38 件＋シード拡張、`simplified_cn_hits = 0`, `pii_hits = 0`）
- **総鍛造時間 (6 モデル合計)**: **`149.12 s`**（2 分 29 秒）、`START-HERE59.bat` 復元確認 `HTTP 200 OK ({"loaded": true, "status": "ok"})`

| カートリッジ | コア世代 (`core_family`) | 学習ステップ | 初期 Loss → 最終 Loss | 所要時間 | 凍結ベース `0-ULP` | パッケージ容量 (ファイル数) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`persona_tactical_navigator.aimod`** | `qwen3-1.7b-52k` (28L) | 320 | `3.9735 → 0.3354` | `22.45 s` | **PASS** | `5.82 MB` (15 files, `.egm`+`.db` 同梱) |
| **`persona_tactical_navigator.aimod`** | `ek-1.16b-52k` (24L) | 320 | `3.8348 → 0.4451` | `17.76 s` | **PASS** | *(同一カートリッジ同梱)* |
| **`persona_warm_partner.aimod`** | `qwen3-1.7b-52k` (28L) | 320 | `4.3455 → 0.4042` | `20.61 s` | **PASS** | `5.69 MB` (12 files) |
| **`persona_warm_partner.aimod`** | `ek-1.16b-52k` (24L) | 320 | `5.4168 → 0.5159` | `17.40 s` | **PASS** | *(同一カートリッジ同梱)* |
| **`skill_structured_analyst.aimod`** | `qwen3-1.7b-52k` (28L) | 320 | `3.7514 → 1.5554` | `34.78 s` | **PASS** | `5.69 MB` (12 files) |
| **`skill_structured_analyst.aimod`** | `ek-1.16b-52k` (24L) | 320 | `4.5443 → 1.9136` | `29.39 s` | **PASS** | *(同一カートリッジ同梱)* |

---

## 5. Track 15-4: 実シリコン 3 層包括認証 ("One Cartridge, Any Engine Tier")

同一の 3 本の純粋データ `.aimod` カートリッジ（**全 39 ファイルの SHA-256 が 3 層実行前後で 100% 完全一致、`one_cartridge_any_tier_sha256_identical: true`**）を、未見 12 プロンプト（一般 6 問＋架空戦術地表艇 `AEGIS-Valkyrie MK-IV` 接地 6 問）および Axis-1 (4 問)・Strict JSON (4 問)・Hybrid 12Q で実機評価した。

### 5.1 3 層横断サマリ表

| 評価指標 | `balanced` (28L) on **NPU40XX** | `ultra-slim` (24L `v3`) on **NPU40XX** | `balanced` (28L) on **Arc 140V GPU** |
| :--- | :---: | :---: | :---: |
| **OpenVINO LoRA ランタイム** | `ov_npu_static_rank` (`compile=1`) | `ov_npu_static_rank` (`compile=1`) | `ov_gpu_auto` (`compile=1`) |
| **Warm パイプライン起動時間** | `4.51 s` | **`2.82 s`** | `2.63 s` |
| **純 LoRA スワップ遅延 (`bridge`)** | **`0.013 ms`** | **`0.013 ms`** | **`0.009 ms`** |
| **カートリッジ切替 (Unm / Single / 2-Slot)** | `0.27 / 4.01–6.77 / 11.85 ms` | `0.28 / 4.76–6.90 / 10.48 ms` | `0.24 / 4.73–8.54 / 11.60 ms` |
| **Unmounted Baseline 平均スタイル一致** | `0.0%` (`0/6, 0/6, 0/6`) | `5.6%` (`1/6, 0/6, 0/6`) | `0.0%` (`0/6, 0/6, 0/6`) |
| **Slot-A Tactical (Pure Neural LoRA)** | **`75.0%`** (`9/12`, 事実 `4/6`) | **`100.0%`** (`12/12`, 事実 `5/6`) | **`75.0%`** (`9/12`, 事実 `4/6`) |
| **Slot-A Warm (Pure Neural LoRA)** | **`50.0%`** (`6/12`, 事実 `4/6`) | **`66.7%`** (`8/12`, 事実 `5/6`) | **`58.3%`** (`7/12`, 事実 `4/6`) |
| **Slot-B Analyst (Pure Neural LoRA)** | **`33.3%`** (`2/6`) | **`50.0%`** (`3/6`) | **`16.7%`** (`1/6`) |
| **Pure Neural 平均スタイル移転リフト** | **`+52.8pp`** (`0.0% → 52.8%`) | **`+66.7pp`** (`5.6% → 72.2%`) | **`+50.0pp`** (`0.0% → 50.0%`) |
| **協調モード (`LoRA + Phase-Gated VC`)** | Warm **`100% (6/6)`**, Analyst `33%`, 2-Slot 構造 `50%` | Warm **`100% (6/6)`**, Analyst **`83.3% (5/6)`**, 2-Slot 構造 `50%` | Warm **`100% (6/6)`**, Analyst `50%`, 2-Slot 構造 `50%` |
| **簡体字中国語 (Qwenese) 混入率** | **`0.0%`** (`0` 件) | **`0.0%`** (`0` 件) | **`0.0%`** (`0` 件) |
| **Phase-Gated `Hybrid 12Q` (2-Slot 装着中)** | **`12/12 (100%, 0-ULP parity=True)`** | **`12/12 (100%, 0-ULP parity=True)`** | `10/12` *(GPU FP16 演算差)* |
| **Phase-Gated `Strict JSON` (0-Slot → 2-Slot)** | `3/4 → 3/4` *(完全不変・valid JSON 4/4)* | **`4/4 → 4/4` (100% 完全不変)** | `3/4 → 3/4` *(完全不変・valid JSON 4/4)* |
| **Clean Unmount 復元 & 残留リーク** | **`3/3` 完全一致・スタイル/事実リーク `0/3`** | **`3/3` 完全一致・スタイル/事実リーク `0/3`** | **`3/3` 完全一致・スタイル/事実リーク `0/3`** |

### 5.2 誠実な技術分析と次期 (v0.4) への工学的知見
1. **Pure Neural LoRA 単体での目標大幅達成**:
   - プロンプトヒントを一切使わない純粋ニューラル LoRA 単独でも、全 3 層すべてで目標の `+40pp` を大きく上回る **`+50.0pp 〜 +66.7pp`** のスタイル移転リフトを達成した（特に 24L `ultra-slim` NPU では `Tactical Navigator` が **`12/12 (100.0%)`** に到達）。簡体字中国語は 3 層全出力で **`0.0%`** を維持。
2. **Phase-Gated `0-ULP` ルーティング分離の実証**:
   - 2-Slot 同時装着状態でも `cvec_phase_gate=False` により NPU 上の `Hybrid 12Q` は 28L・24L ともに **`12/12` (`0-ULP parity=True`)**、`Strict JSON` は 0-Slot 時と完全一致（24L で `4/4`、28L で `3/4` かつ残り 1 問 `J3` もネスト形式の有効 JSON であり構文破壊 `0`）、さらに Axis-1 の `A2` (`NebulaShield_OverrideX88`) でも `"直接応答不能と報告します"` / `"現に属する根拠は見つからないため"` と **捏造 `0/4 (0.0%)`** で誠実に棄権した。
3. **2-Slot フル強度同時重畳 (`alpha_a=0.85 + alpha_b=0.85 = 1.70`) の干渉知見**:
   - 単スロット装着時（`Tactical` / `Warm` 単独）では事実正確性 `4/6〜5/6` と高い自然さを維持したが、`alpha_a=0.85` と `alpha_b=0.85` を合算 `1.70` で同時加算すると Top-4 層での残差ノルムが過大になり、事実保持率低下（`2/6〜4/6`）や表層語彙の揺れが生じた。
   - **v0.4 への指針**: 2-Slot 同時装着時は `OpenVINOLoRARuntimeBridge` 側で総ノルム予算（例: `alpha_a + alpha_b <= 1.0` の自動スケーリング `0.45 + 0.55`）を適用し、かつ `skill_structured_analyst` のような長文フォーマット LoRA は直交サブスペース正則化または少し低い `default_alpha=0.6` と `voice_contract` の協調運用を推奨とする。

---

## 6. Suite #27 & 全 27/27 回帰スイート（126 検証項目）および不変条件監査

### 6.1 Suite #27 (`poc/poc_b_socket/run_stage15_mod_studio_and_dual_profile.py --self-check`)
5 件の高速決定論 CI 検証（約 `6.3 s`）を新規追加し、全 PASS を確認：
1. デュアルコアプロファイルレジストリ（`balanced`=28L / `ultra-slim`=24L `v3` 非 `v4`）＋ `poc/ek_core/` `0 B` 差分 ＋ `.egm` ABI v0.1 (`64B`/`264B`) 不変性
2. Mod Studio `cpu-fast` デュアルコア生成 ＋ `AimodLoader` による 28L/24L 自動解決 ＋ `.py`/`.dll`/`.so`/`.exe`/`.pkl` 混入の 100% 拒否
3. Top-4 `r=16` LoRA 収束 (`0.2484 → 0.0087`) ＋ 凍結ベース `0-ULP` 不変 ＋ `4 KiB` FP16 CVec ＋ リモート B70 スクリプト AST 検証
4. `OpenVINOLoRARuntimeBridge` の `cvec_phase_gate=False` 時 `alpha=0.0` `0-ULP` 分離 ＋ 2-Slot 同時装着 ＋ Clean Unmount ＋ `/health` テレメトリ検証
5. `75/75` Stage-8 `.aimod` SHA-256 不変 ＋ `--set-profile` / 1 秒 `--rollback` ＋ 全 Stage-15 ファイルの `PRIVATE_IP_RE` ゼロリーク検査

### 6.2 全不変条件・最終状態チェック
- **全回帰テスト**: **27/27 スイート（126 検証項目）全 PASS**（全終了コード `0`、合計所要時間 `220.1 s`）
- **`git diff -- poc/ek_core/`**: **`0 bytes`**
- **`runtime/gateway_config.json`**: `balanced` (`qwen3-1.7b-52k-triage-v2-int4-ov`, `use_triage_head: "auto"`) を維持
- **Desktop `:8080/health`**: **`HTTP 200 OK ({"loaded": true, "status": "ok"})`**
- **Colab セッション**: **`0` アクティブ**（ブラウザポップアップ `0`）
- **プライバシー監査 (`PRIVATE_IP_RE` / OS ユーザー名)**: **全 14 対象ファイル＋本監査レポートで `0` ヒット**
- **新規・変更成果物**: コミットせずレビュー用にワーキングツリーへ保持済み
