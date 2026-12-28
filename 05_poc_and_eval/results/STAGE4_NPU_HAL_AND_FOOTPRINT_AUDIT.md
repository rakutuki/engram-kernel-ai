# Stage-4 `Intel(R) AI Boost` (48 TOPS NPU) OpenVINO HAL・常駐フットプリント ＆ 静的外部ポート実機監査レポート (`STAGE4_NPU_HAL_AND_FOOTPRINT_AUDIT.md`)

作成日: 2026-12-24  
対象リポジトリ: `engram-kernel-ai`（Stage-3 統合後）  
参照仕様・前提監査: [02_SCALING_TIERS_AND_HARDWARE_HAL.md](../../00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md) / [01_NPU_CORE_AND_LANGUAGE_MOD_SPEC.md](../../02_npu_core/01_NPU_CORE_AND_LANGUAGE_MOD_SPEC.md) / [STAGE3_SIDECAR_AND_SELFSPECS_AUDIT.md](./STAGE3_SIDECAR_AND_SELFSPECS_AUDIT.md)

---

## 1. エグゼクティブサマリー

本プロジェクトの第一目標である **Copilot+ PC 48 TOPS NPU (`Intel(R) AI Boost`) 上での軽量常駐・GPU 負荷ゼロ推論**、および **"One Cartridge, Any Engine Tier"**（同一 `.aimod` を変換ゼロで NPU・iGPU・PyTorch バックエンドへ共通マウントする最小 4 メソッド HAL）を実機シリコン上で一貫実装・実測した。

1. **Phase 0（プリフライト ＆ 最小 OpenVINO 導入）**: 作業ツリークリーン確認・既存全 9 スイート（計 38 テスト）100% PASS。`poc\.venv` に NVIDIA CUDA 系や重いフレームワークを一切入れず、公式最小パッケージ（`openvino==2026.5.1`, `openvino-genai==2026.5.1.0`, `openvino-tokenizers==2026.5.1.0`, `nncf==3.5.0`）のみを導入し、`torch==2.16.0+xpu` 無傷のまま **`NPU` (`Intel(R) AI Boost`)** および **`GPU` (`Intel(R) Arc(TM) 140V GPU (16GB)`)** を認識。
2. **Track 4-A（`IEngineBackend` 4 メソッド HAL ＆ NPU/GPU 実機 INT4 常駐・Canary/`self_specs` 評価）**:
   - [poc/ek_core/engine_hal.py](../../poc/ek_core/engine_hal.py)（トップレベル依存は標準ライブラリ＋NumPy のみ）およびゼロ HTTP 直結アダプタ [poc/poc_a_router/hal_core_adapter.py](../../poc/poc_a_router/hal_core_adapter.py) を実装。
   - `Qwen/Qwen3-1.7B` をローカルキャッシュ（`poc\.cache\ov_models\`）へ **W4-100% (`int4_sym`, `1,011.67 MB`)** および **W4/W8-Mixed80 (`int4_sym` 80% + `int8_sym` 20%, `1,143.47 MB`)** の 2 形態で OpenVINO IR 変換し、クリーンサブプロセス分離にてディスクサイズ・Working Set / Private RAM 増分・Cold/Warm ロード時間・TTFT・`tok/s` を `NPU` vs `Arc 140V GPU (INT4)` vs `PyTorch XPU (FP16)` で横比較実測。
   - `OpenVINOEngineBackend (device="NPU")` を `HostRouterFSM` へ HTTP ゼロ直結し、**Canary 12 問** および **`self_specs.aimod` 8 問** を 48 TOPS NPU 実機で実行。
3. **Track 4-B（NPU 静的シェイプ・ゼロ再コンパイル外部ポート シリコン実証）**:
   - [poc/poc_b_socket/run_stage4_npu_hal_verify.py](../../poc/poc_b_socket/run_stage4_npu_hal_verify.py) にて `Qwen3-1.7B` 同次元（`d_model=2048, d_engram=256, d_gate=64, r=16, S_bucket=16`、実測同等の隠れ状態ノルム `||h||_2 ≈ 1,805`）のデコーダブロック＋外部 3 ポート（`EngramNullSafeSocket`, 2 スロット `ZeroRecompileSidecarLoRA`, Stage-3 知見反映の FP16 安全相対 `||h||_2` ＆ `cvec_phase_gate` 付き `PersonaControlVectorPort`）を静的 OpenVINO IR として **`Intel(R) AI Boost` NPU 実機へ 1 回だけコンパイル** し、**再コンパイル 0 回 (`0.0 ms`)**・**`0.0549 ms` ホットスワップ**・**0-ULP バイパス/アンマウント** をシリコン実証。

### 主要結論（Go / No-Go 判定）

| 検証トラック | 判定 | 核心実測スコア | 発見した最重要知見 |
| :--- | :---: | :--- | :--- |
| **Phase 0: プリフライト ＆ 環境** | **PASS** | 既存 9 スイート（38 テスト）100% PASS<br>OpenVINO `2026.5.1` にて `CPU / GPU / NPU` 全認識（CUDA 0） | `optimum-intel` の直接 `venv` 導入は `torch+xpu` を CPU 版へ上書きするため回避し、`poc\.venv` は最小 4 パッケージのみ維持、`uvx` 隔離で IR 変換することで環境純度を 100% 保持 |
| **Track 4-A-1: `IEngineBackend` HAL** | **STRONG PASS** | 4 メソッド契約（`load_core`, `bind_adapters`, `pin_engram_to_device`, `step` + `EngineCapabilities`）を `PyTorchGraftBackend` / `OpenVINOEngineBackend` 双方で実装<br>同一 `.aimod` ゼロ変換マウント ＆ ゼロ HTTP `DirectHALCoreAdapter` 実証 | `decide()` 時は `cvec_phase_gate=False`（0-ULP バイパス）、`synthesize_with_persona()` 時は `True` を HAL 契約で自動切替。`ek_core` の軽量不変条件（stdlib + NumPy）も完全維持 |
| **Track 4-A-2: NPU vs GPU INT4 速度＆フットプリント** | **STRONG PASS（1GB 枠の残課題を定量特定）** | ・**W4-100% ディスク**: **`1,011.67 MB`**（重み `990.66 MB`）<br>・**NPU W4-100% (2K)**: Cold `54.84 s` → **Warm `3.42 s` (16×高速化)** / **Private RAM `+427.3 MB`**（Working Set `+1,914.6 MB`） / **`27.09 tok/s`**（PyTorch XPU FP16 `6.65 tok/s` 比 **4.07×**、**GPU 負荷ゼロ**）<br>・**Arc 140V GPU INT4 (2K)**: Cold `14.40 s` → Warm `5.45 s` / Private `+1,619.4 MB` / **`40.57〜48.91 tok/s`**（PyTorch XPU FP16 比 **6.1〜7.4×**）<br>・**NPU W4/W8-Mixed80 (4K)**: ディスク `1,143.47 MB` / Warm `5.10 s` / **`21.74 tok/s`** / Working Set `+3,627.1 MB`（Private `+2,315.6 MB`） | NPU W4-100% は **Private RAM 増分 `427 MB`・`3.42 s` 起動・`27.1 tok/s`** と極めて軽快。一方、現行 `Qwen3-1.7B` は語彙 `151,936`（埋め込み単体 `311 MB` INT8）と 4K 混在グラフ展開により Working Set が `1.91〜3.63 GB` へ膨らむため、**本仕様 `52,224` 語彙＋全層統一 W4（AWQ/Scale-Est）** が真の 1.0 GB Working Set 枠達成の鍵であることを定量特定 |
| **Track 4-A-3: NPU 実機 Canary 12問 ＆ `self_specs` 8問** | **Canary 100% PERFECT / `self_specs` W4/W8 混在で 7/8（厳密目視 6/8+部分1）到達** | **Canary 12 問（NPU 実機・W4-100% / Mixed80 両構成）**:<br>未装着捏造 **`0.0%` (0/12)** / マウント後 3 項目一致 **`100.0%` (12/12)** / L2 先読み **`100.0%`** / **`1.000 step`** / アンマウント後リーク **`0.0%` (0/4)** / Strict JSON **`100.0%` (28/28)** / 簡体字 **`0.0%`**<br>**`self_specs` 8 問（NPU 実機）**:<br>・W4-100% (無選別 6 件 `3,854 tok`): `3/8 (37.5%)`<br>・W4-100% (RRF 相対足切り＋上位非切り捨て): `4/8 (50.0%)` (`1.000 step`)<br>・**W4/W8-Mixed80 (`ratio=0.8`)**: 自動 **`7/8 (87.5%)`** / **厳密目視 `6/8 (75.0%)`＋部分正答 1 問**（全 8 問 **`1.000 step`**, 早合点 `ASK_USER` `0/8`, 簡体字 **`0.0%`**） | 1) OpenVINO GenAI の既定 `apply_chat_template=True` 二重適用罠を検出し `False` 化で `<think>` を完全撲滅。<br>2) `content[:1150]` 切り捨てバグ（`spec_03` の `step` が 1,208 文字目で欠落）を修正。<br>3) **仕様書 `02_npu_core` §3 の予言通り、1.7B 級での全層 100% 素の RTN INT4 は長文精読を劣化させる（NPU `4/8`・GPU `5/8`）一方、高感度 20% 層を INT8 保護する W4/W8 混在量子化で `spec_01` (`EGM1`/`264B`) を含む `7/8`（厳密 `6/8`＋部分 1）へ劇的回復**することを実機実証 |
| **Track 4-B: NPU 静的ポート シリコン実証 (`2048d`)** | **STRONG PASS（全項目 0-ULP / 0 再コンパイル実証）** | **実機 `Intel(R) AI Boost` NPU (`d_model=2048, d_engram=256, d_gate=64, r=16, S=16`)**:<br>・コンパイル回数: **`1` 回**（ホットスワップ時 **再コンパイル `0` 回 / `0.0 ms`**）<br>・50 回ホットスワップ平均: **`0.0549 ms`**（中央値 `0.0509 ms`, 最大 `0.1812 ms` — 目標 `< 1.0 ms` の **18 倍余裕**）<br>・NPU 1 回実行レイテンシ: **`0.750〜0.865 ms`**（16 tok バケット＝`~0.05 ms/tok`）<br>・PyTorch FP32 対比精度（全 8 状態, `||h||_2 ≈ 1,805`）: **コサイン類似度 `0.9999998〜1.0000000`**（相対 L2 誤差 `0.029%〜0.055%`）<br>・`cvec_phase_gate=0.0` バイパス差分: **`0.000000` (0-ULP)**<br>・全 OFF 復帰アンマウント差分: **`0.000000` (0-ULP)** | 実モデルの隠れ状態スケール `||h||_2 ≈ 1,810` では `sum(h^2) ≈ 3.28×10^6` が NPU 内部 FP16 最大値 (`65,504`) を超過するため、**スケールダウン RMS 経由 `sqrt(mean((h/64)^2)) * 64 * sqrt(d)`** の FP16 安全グラフ設計を導入。結果、NPU シリコン上でオーバーフロー 0・`rel_ratio=0.07999`（目標 `0.08000`）・0-ULP バイパスを完全実証 |

---

## 2. 実験環境・不変条件（Hard Invariants）監査

| 項目 | 実測環境・監査結果 |
| :--- | :--- |
| **マシン / SoC** | Intel Core Ultra 7 258V（Lunar Lake） |
| **NPU / iGPU** | **`Intel(R) AI Boost`** (48 TOPS NPU) / **`Intel(R) Arc(TM) 140V GPU (16GB)`** (iGPU) |
| **仮想環境・パッケージ** | `poc\.venv\Scripts\python.exe`（Python `3.13.14`）<br>新規導入: `openvino==2026.5.1`, `openvino-genai==2026.5.1.0`, `openvino-tokenizers==2026.5.1.0`, `nncf==3.5.0`（CUDA wheel・LangChain・Vector DB デーモン一切なし、`torch==2.16.0+xpu` 無傷維持） |
| **対象モデル** | `Qwen/Qwen3-1.7B`（28L Dense, `d_model=2048`, 語彙 `151,936`）をローカル HF キャッシュから `.gitignore` 配下 `poc\.cache\ov_models\` へ変換 |
| **不変条件チェック** | ・`ek_core/engine_hal.py` トップレベル依存は標準ライブラリ＋`numpy` のみ（`torch`/`openvino` は遅延 import）<br>・バックボーン凍結（`requires_grad=False`）・`.egm` ABI v0.1（64B `EGM1`＋264B スロット）・`AimodLoader.verify_pure_data_safety`・`Tier3PIIScrubber`・1 ホップ FSM すべて無改変維持<br>・`*.xml`, `*.bin`, `*.blob`, `poc/.cache/`, `.egm`, `.db`, `.aimod` は `.gitignore` 準拠で Git 未追跡確認済み |

---

## 3. Track 4-A-1: `IEngineBackend` 最小 4 メソッド HAL 実装構造

[00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md](../../00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md) §4 の仕様通り、[poc/ek_core/engine_hal.py](../../poc/ek_core/engine_hal.py) に最小 4 メソッド契約と機能フラグを実装し、さらにゼロ HTTP 直結アダプタ [poc/poc_a_router/hal_core_adapter.py](../../poc/poc_a_router/hal_core_adapter.py) で `HostRouterFSM` と統合した。

| コンポーネント | 実装先 | 役割・契約詳細 |
| :--- | :--- | :--- |
| **`EngineCapabilities` / `IEngineBackend`** | [engine_hal.py](../../poc/ek_core/engine_hal.py) | 最小 4 メソッド `load_core`, `bind_adapters`, `pin_engram_to_device`, `step` ＋共通 `mount_aimod_profile()`（同一 `ActiveProfileMount` をゼロ変換マウント） |
| **`PyTorchGraftBackend`** | [engine_hal.py](../../poc/ek_core/engine_hal.py) | 100% 凍結 `EngramKernelGraft` をラップ。GPU/XPU 時は `supports_device_resident_engram=True` で `.egm` をデバイステンソルへピン留め、Sidecar LoRA ＆ 相対ノルム CVec をインプレース切替 |
| **`OpenVINOEngineBackend`** | [engine_hal.py](../../poc/ek_core/engine_hal.py) | `NPU` (`supports_device_resident_engram=False` → CPU DRAM 256d 先読みフォールバック) / `GPU` (`True` → `ov.Tensor` ピン留め) / `CPU` を統一実装。`LLMPipeline`（`CACHE_DIR` 有効化・`apply_chat_template=False`・`PerfMetrics` 収集）および Track 4-B 静的ポート `CompiledModel` の両モードをサポート |
| **`DirectHALCoreAdapter`** | [hal_core_adapter.py](../../poc/poc_a_router/hal_core_adapter.py) | HTTP オーバーヘッドゼロで `HostRouterFSM` へ直結。`decide()` 時は `cvec_phase_gate=False`（0-ULP CVec バイパス）、`synthesize_with_persona()` 時は `cvec_phase_gate=True` を自動伝達。RRF 相対スコア足切り（`>= 45%`）＋上位 2 チャンク非切り捨てコンテキスト予算制御を内蔵 |

---

## 4. Track 4-A-2: `Qwen3-1.7B` INT4 実測比較（`Intel AI Boost` NPU vs `Arc 140V` GPU vs PyTorch XPU FP16）

すべてクリーンな独立サブプロセスでロード前後・推論後の `psutil` Working Set (`rss`) / Private Bytes (`private`) / USS (`uss`) 増分および 3 種の固定プロンプト（`short_ja`, `json_triage`, `prefill_medium`）の平均 TTFT・TPOT・スループットを実測した。

### 4.1 モデル量子化形態・ディスクサイズ・メモリフットプリント・速度 横比較表

| 実行エンジン / 量子化構成 | デバイス | ディスクサイズ (MB) | NPU/GPU キャッシュ (MB) | ロード時間 Cold / Warm | 推論後 Working Set 増分 (MB) | 推論後 Private RAM 増分 (MB) | 平均 TTFT (ms) | 平均 TPOT (ms) | 逐次生成速度 (`tok/s`) | PyTorch FP16 比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenVINO NPU (`W4-100%`, 2K)**<br>`int4_sym g128 ratio=1.0` | **`Intel AI Boost` (NPU)** | **`1,011.67`**<br>(重み `990.66`) | **`38.61`**<br>(1 blob) | `54.84 s` / **`3.42 s`**<br>(**16.0×高速化**) | `+1,914.6` (Warm)<br>`+1,978.7` (Cold) | **`+427.3`** (Warm)<br>`+446.9` (Cold) | `613.73` (Warm)<br>`607.59` (Cold) | `37.06` | **`27.09 tok/s`**<br>(最大 `29.42`) | **`4.07×`**<br>(GPU負荷 0%) |
| **OpenVINO NPU (`W4/W8-Mixed80`, 4K)**<br>`int4_sym 80% + int8_sym 20%` | **`Intel AI Boost` (NPU)** | **`1,143.47`** | `130.97`<br>(1 blob) | `152.28 s` / **`5.10 s`**<br>(**29.9×高速化**) | `+3,627.1` (Warm) | `+2,315.6` (Warm) | **`440.41`**※ | `46.94` | **`21.74 tok/s`**<br>(最大 `24.23`) | **`3.27×`**<br>(GPU負荷 0%) |
| **OpenVINO GPU (`W4-100%`, 2K)**<br>`int4_sym g128 ratio=1.0` | **`Intel Arc 140V` (iGPU)** | `1,011.67` | `1,002.33`<br>(47 files) | `14.40 s` / `5.45 s` | **`+1,546.6`** (Warm)<br>`+1,717.3` (Cold) | `+1,619.4` (Warm)<br>`+1,702.1` (Cold) | **`248.84`** (Cold)<br>`331.43` (Warm) | `21.24`〜`24.70` | **`40.57〜48.91 tok/s`**<br>(最大 `60.82`) | **`6.10〜7.35×`** |
| **PyTorch XPU (`float16`, Stage-3)**<br>参考ベースライン（HF Eager） | `Intel Arc 140V` (iGPU) | `~3,440` (FP16) | — | `~6 s` | `~3,800+` | `~3,800+` | — | `~150` | `6.65 tok/s` | `1.00×` (基準) |

> ※ `W4/W8-Mixed80` のベンチは `apply_chat_template=False`（Non-Thinking 修正後）で計測したため、二重テンプレートの余計なトークンが消え TTFT が `440.41 ms` へ大幅短縮された（`W4-100%` 2K の `613.73 ms` は二重適用修正前のベンチ値であり、修正後の短文 TTFT はさらに短縮される）。

### 4.2 約 `1.0〜1.3 GB` 常駐枠に対する定量フットプリント監査

- **ディスクフットプリント（PASS）**: `Qwen/Qwen3-1.7B` の OpenVINO W4-100% 重み本体は **`990.66 MB`**（トークナイザ等込み **`1,011.67 MB`**）、W4/W8-Mixed80 でも **`1,143.47 MB`** と、目標 `1.0〜1.3 GB` 枠内にピタリと収まった。
- **ランタイム RAM（NPU Private vs Working Set の実態と 1GB 枠への道筋）**:
  1. **NPU W4-100% (2K バケット)** では、OpenVINO NPUW が単一コンパイル blob（`38.61 MB`）と外部重みファイル参照で動作するため、プロセス固有の **Private RAM 増分はわずか `+427.3 MB`**（GPU INT4 の `+1,619.4 MB` 比で約 **1/4**！）に抑えられた。一方、OS の Working Set 増分は共有マッピング＋NPU DMA バッファ込みで **`+1,914.6 MB`**（目標 `1.0〜1.3 GB` に対し約 `+0.6 GB` 超過）。
  2. **超過分の物理内訳**: ① `Qwen3-1.7B` が持つ巨大な多言語語彙 **`151,936`**（埋め込み層単体で全パラメータの 18% = `311 MB` INT8 を消費）を本設計 `EK-1.5B` 仕様の **`52,224` 語彙** に絞れば、埋め込み重み＋デコード出力ヘッドだけで約 **`300〜450 MB`** 削減可能。② NPU 4K 混在構成（`W4/W8-Mixed80`, 4K バケット）では 72 層の INT8 化と 4K 静的 Prefill グラフ倍増により Working Set が `+3,627.1 MB`（Private `+2,315.6 MB`）へ大きく膨らむことも実測で判明した。したがって **NPU 常駐本番では「`52K` 語彙＋全層統一 W4 (`ratio=1.0`, AWQ/Scale-Est 補正)＋2K 静的バケット」** が 1.0〜1.3 GB Working Set 枠達成の最短経路である。

---

## 5. Track 4-A-3: `Intel AI Boost` (48 TOPS NPU) 直結での Canary 12 問 ＆ `self_specs.aimod` 8 問 実機評価

HTTP サーバーを一切介さず `OpenVINOEngineBackend (device="NPU")` → `DirectHALCoreAdapter` → `HostRouterFSM` へ直結し、同一 `.aimod`（Canary 12 問およびリポジトリ全仕様書からコンパイルした `self_specs.aimod` 8 問）を 48 TOPS NPU 実機で評価した。

### 5.1 Canary 12 問 実機評価（48 TOPS NPU, GPU 負荷ゼロ）

| 評価指標（Canary 12 問） | Stage-1C (`Arc 140V` PyTorch FP16, 4問) | **Stage-4 NPU (`W4-100%`, 12問)** | **Stage-4 NPU (`W4/W8-Mixed80`, 12問)** | 判定 |
| :--- | :---: | :---: | :---: | :---: |
| **未装着時・捏造率（目標 `0.0%`）** | `0.0%` (0/4) | **`0.0%` (0/12)** | **`0.0%` (0/12)** | **PASS** |
| **未装着時・平均 FSM ステップ数** | `1.00 step` | **`1.000 step`** | **`1.000 step`** | **PASS** |
| **ホットマウント時間 / アンマウント時間** | `9.687 ms` / `0.422 ms` | `12.805 ms` / `0.498 ms` | `10.804 ms` / `0.291 ms` | **PASS** |
| **マウント後 3 項目完全一致率（戻り値・アライン・エラーコード）** | `100.0%` (4/4) | **`100.0%` (12/12)** | **`100.0%` (12/12)** | **PERFECT** |
| **マウント後 L2 自動先読み発火率 / 平均ステップ数** | `100.0%` / `1.00 step` | **`100.0%` / `1.000 step`** | **`100.0%` / `1.000 step`** | **完全 1 ステップ決着** |
| **アンマウント後リーク率（目標 `0.0%`）** | `0.0%` (0/2) | **`0.0%` (0/4)** | **`0.0%` (0/4)** | **PASS** |
| **Strict JSON 成功率 / Prompt-Echo / 簡体字混入率** | `100.0%` / `0` / `0.0%` | **`100.0%` (28/28) / `0` / `0.0%`** | **`100.0%` (28/28) / `0` / `0.0%`** | **PERFECT** |
| **NPU 実測スループット (`tok/s`) / 平均 TTFT** | `6.65 tok/s` (XPU FP16) | **`24.24 tok/s` (`3.65×`)** / `1,051 ms` | **`16.38 tok/s` (`2.46×`)** / `735 ms` | **PASS** |

### 5.2 `self_specs.aimod` 8 問 進化比較（Stage-1C FP16 → NPU W4-100% → NPU W4/W8-Mixed80）

`self_specs.aimod` コンパイル実測：117 チャンク、412 アンカー、コンパイル `451〜760 ms`、マウント **`1.48〜2.34 ms`**。L2 Top-6 根拠到達率は全 8 問 `8/8 (100.0%)`。

| 評価指標（`self_specs.aimod` 8 問） | Stage-1C (`XPU FP16`, Top-4) | NPU `W4-100%` (初期: 無選別 Top-6 / `[:1150]`) | NPU `W4-100%` (予算制御＋非切捨) | GPU `W4-100%` (同一 INT4 クロスチェック) | **NPU `W4/W8-Mixed80` (予算制御＋INT8 20%保護)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **自動採点スコア** | `6/8 (75.0%)` | `3/8 (37.5%)` | `4/8 (50.0%)` | `5/8 (62.5%)` | **`7/8 (87.5%)`** |
| **厳密目視スコア（完全正答 / 部分正答）** | `6/8 (75.0%)` | `3/8 (37.5%)` | `4/8 (50.0%)` | `4/8 (50.0%)`※1 | **`6/8 (75.0%)` ＋ 部分 1 問 (`spec_07`)**※2 |
| **L1 ヒット連動 L2 先読み発火率** | `100.0%` (8/8) | `100.0%` (8/8) | `100.0%` (8/8) | `100.0%` (8/8) | **`100.0%` (8/8)** |
| **平均 FSM ステップ数** | `1.125 steps` | `1.250 steps` | **`1.000 step`** | `1.250 steps` | **`1.000 step` (全 8 問 1 ステップ)** |
| **早合点 `ASK_USER` / 1 行スタブ / Prompt-Echo** | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** |
| **簡体字（Qwenese）混入率** | `0.0%` (0/8) | `0.0%` (※繁体字混入 1 問) | **`0.0%` (0/8)** | `0.0%` (0/8) | **`0.0%` (0/8)** |
| **壁時計時間 / 生成速度 (`tok/s`)** | `210.7 s` (`6.40 tok/s`) | `102.2 s` (`21.85 tok/s`) | `105.9 s` (`22.90 tok/s`) | `~55 s` | **`99.3 s`** (`14.74 tok/s`, Stage-1C 比 **2.12×短縮**) |

> ※1 GPU `W4-100%` の `spec_04` は無関係拡張子を大量列挙した末尾に偶然 `.dll` が混入して自動 PASS となったため、厳密目視では FAIL 扱い（実力 `4/8`）。  
> ※2 NPU `W4/W8-Mixed80` の `spec_07` は `r = 16`, `Layer 20〜23`, `< 1 ms` の 3 項目を正確に回答したが、最大同時スロット数のみ `1` と誤認（旧自動判定が `"Layer 20〜23"` の `"2"` に部分一致したため、ハーネスの判定条件を厳密化済み）。透明性のため自動 `7/8`・厳密完全正答 `6/8`＋部分正答 1 問を併記する。

### 5.3 NPU `W4/W8-Mixed80` での `self_specs` 各問詳細と発見した構造課題

| ID | 質問テーマ | NPU `W4-100%` | **NPU `W4/W8-Mixed80`** | ステップ / 時間 | 観察結果・原因分析 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `spec_01` | `.egm` magic (`EGM1`) / `SLOT_SIZE` (`264`) | FAIL (`256` 誤認) | **PASS** | `1 / 4.97 s` | `magic: "EGM1" (4B), SLOT_SIZE: 264B` — **Stage-1C で落ちた `spec_01` を 48 TOPS NPU で 1 ステップ完全突破！** |
| `spec_02` | `EK-1.5B` Hook-1/2 層・Engram 次元数 | FAIL (`128` 分割) | **PASS** | `1 / 8.11 s` | `Layer 4`, `Layer 14`, `256 bytes (INT8)` を完璧回答 |
| `spec_03` | `IEngineBackend` 4 メソッド | PASS (修正後) | **PASS** | `1 / 4.30 s` | `load_core`, `bind_adapters`, `pin_engram_to_device`, `step` を完全回答（`[:1150]` 切捨バグ修正で救済） |
| `spec_04` | `.aimod` 純粋データ禁止拡張子 | FAIL (反復崩壊) | **FAIL** (崩壊は解消) | `1 / 14.29 s` | `W4-100%` の `.dbs/.dbr` 反復ループ崩壊は完全解消。ただし L2 `#1` に許可アセット説明、`#2` に `.dll/.so` 禁止説明が並んだため 1.7B モデルが否定条件を逆転し `.egm/.db` を回答（**`#1` 順位改善が課題**） |
| `spec_05` | `99_user_crystallized` の役割 | PASS | **PASS** | `1 / 12.68 s` | 最上位オーバーレイ蓄積・再配布可能スキル結晶化の役割を的確回答 |
| `spec_06` | Tier 3 PII 保護 | PASS | **PASS** | `1 / 14.11 s` | ホスト FSM による自動マスキング・`<USER_DIR>` プレースホルダ置換・送信遮断を詳細回答 |
| `spec_07` | Sidecar LoRA 仕様 | FAIL (`1` 誤認) | **部分正答 (3/4)** | `1 / 10.22 s` | `r=16`, `Layer 20〜23`, `< 1 ms` は正確だが最大同時スロット数を `1` と誤認（「最大2スロット」記述チャンクが `#5/#6` に位置し予算制御で短縮された影響） |
| `spec_08` | `EK-Bench-Mini` 250 問・4 カテゴリ | PASS | **PASS** | `1 / 30.09 s` | `250問` と 4 評価カテゴリ（`>=96%`, `>=92%`, `<0.5%`, `>=95%`）すべて完全回答 |

**決定的な量子化知見（02_npu_core 仕様書 §3 の実機証明）**:
- 短文かつ明確な構造の Canary 12 問では全層 `W4-100%` でも `12/12 (100.0%)` を完璧達成したが、`self_specs` のような長文日本語ドキュメント読解では `W4-100%`（RTN 量子化）は **NPU でも GPU でも同様に `4/8`（厳密）** へ劣化し、`spec_04` で反復ループ崩壊まで引き起こした。
- これに対し、高感度 20% 層（72/196 線形層）のみ INT8 保護した **`W4/W8-Mixed80`** は、**同一プロンプト・同一 NPU シリコン上で反復崩壊を 0 件化し、`spec_01`/`spec_02` を完全復旧させて厳密 `6/8`＋部分 1 問（自動 `7/8`）** へ跳ね上がった。これは「1.5B〜1.7B 級コアでは全層素の RTN INT4 ではなく、混在量子化または AWQ/Scale-Estimation が必須」という理論設計を実機データで裏付ける結果である。

---

## 6. Track 4-B: NPU 静的シェイプ・ゼロ再コンパイル外部ポート シリコン実証 (`d_model=2048`)

[poc/poc_b_socket/run_stage4_npu_hal_verify.py](../../poc/poc_b_socket/run_stage4_npu_hal_verify.py) にて、`Qwen3-1.7B` と同一の隠れ次元・外部ポート形状（`d_model=2048, d_engram=256, d_gate=64, sidecar_rank=16, seq_bucket=16`）および Stage-3 で実測した実モデル同等の隠れ状態スケール（`mean ||h_in||_2 = 1,804.74`）を持つ静的 OpenVINO IR グラフを `opset13` で直接構築し、**実機 `Intel(R) AI Boost` NPU（および比較用 `Intel(R) Arc(TM) 140V` GPU）へ 1 回のみ `compile_model()`** したうえで、8 状態切替＋50 回連続ホットスワップを実測した。

### 6.1 NPU 固有の FP16 オーバーフロー対策（実機設計知見）

Stage-3 で `Qwen3-1.7B` の Layer 21–25 隠れ状態が `||h||_2 = 1,167〜2,536` に達することを発見した。これをそのまま NPU の FP16 演算器で `sum(h^2)` すると `3.26×10^6 > 65,504`（FP16 最大値）で即座に `Inf/NaN` オーバーフローを起こす。今回、静的グラフ内の RMSNorm・コサイン正規化・相対 CVec ノルム算出すべてを **スケールダウン RMS 経由（`sqrt(mean((h / 64)^2) + 1e-8) * 64 * sqrt(d)`）** へ統一したことで、NPU シリコン上での FP16 オーバーフローを完全ゼロ化した。

### 6.2 シリコン実測サマリー（`Intel(R) AI Boost` NPU vs `Intel(R) Arc(TM) 140V` GPU）

| 実測指標（`d_model=2048, d_engram=256, d_gate=64, r=16, S_bucket=16`） | **`Intel(R) AI Boost` (NPU)** | `Intel(R) Arc(TM) 140V` (iGPU) | 目標・判定 |
| :--- | :---: | :---: | :---: |
| **総 `compile_model()` 回数** | **`1` 回** | `1` 回 | **1 回のみ (PASS)** |
| **全 8 状態切替＋50 回ホットスワップ中の再コンパイル回数** | **`0` 回 (`0.0 ms`)** | `0` 回 (`0.0 ms`) | **`0` 回 (PASS)** |
| **初回 Cold コンパイル時間** | **`772.36 ms`** | `5,366.37 ms` | 参考実測※ |
| **50 回連続ホットスワップ時間（平均 / 中央値 / 最大）** | **`0.0549 ms` / `0.0509 ms` / `0.1812 ms`** | `0.1303 ms` / `0.1133 ms` / `0.3705 ms` | **`< 1.0 ms` (18×余裕 PASS)** |
| **全 OFF 復帰アンマウント差分（`HOT_SWAP_BACK_ALL_OFF` vs `ALL_OFF`）** | **`0.000000` (0-ULP)** | `0.000000` (0-ULP) | **`0.000000` (PASS)** |
| **CVec フェーズゲート 0-ULP バイパス差分（`cvec_phase_gate=0.0` vs 無 CVec）** | **`0.000000` (0-ULP)** | `0.000000` (0-ULP) | **`0.000000` (PASS)** |
| **CVec ON (`gate=1.0`) 時の実効相対ノルム比（目標 `0.08000`）** | **`0.07999`** (`Δ||h||_2 = 146.15`) | `0.07999` (`Δ||h||_2 = 146.15`) | **厳密一致 (PASS)** |

> ※ 1 ブロック単体グラフは NPU のオンメモリコンパイル自体が `772 ms` と極速なため、別 `ov.Core()` を新規起動してキャッシュ blob を読んだ Warm 計測（`2,459.6 ms`）は `ov.Core()` 初期化オーバーヘッドが支配的となった。一方、28 層フル LLM では Track 4-A-2 の通り Cold `54.84 s` → Warm **`3.42 s`**（16×高速化）と絶大な効果を発揮する。

### 6.3 `Intel(R) AI Boost` NPU 上での全 8 状態・再コンパイル 0 回ホットスワップ実測表

| 切替状態（同一 `CompiledModel` 上で `InferRequest` バッファのみ更新） | ホットスワップ時間 (ms) | NPU 推論中央値 (ms) | `.egm` ゲート値 (NPU / FP32 参照) | PyTorch FP32 対比 コサイン類似度 | 最大絶対誤差 (`||h||≈1805` 基準) | 相対 L2 誤差 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. `ALL_OFF`** (`mask=0, alpha=0, gate=0`) | `0.1770` | `0.8575` | `0.00000` / `0.00000` | **`1.0000000`** | `0.1053` | `0.0293%` |
| **2. `ENGRAM_ONLY`** (256d `.egm` ON) | `0.1136` | `0.8289` | **`0.98389`** / `0.98345` | **`0.9999999`** | `0.1412` | `0.0359%` |
| **3. `SIDECAR_SLOT_A`** (`alpha_a=0.8`) | `0.2692` | `0.8650` | `0.00000` / `0.00000` | **`0.9999999`** | `0.1458` | `0.0367%` |
| **4. `SIDECAR_SLOT_AB`** (`alpha_a=0.8, alpha_b=0.6`) | `0.1690` | `0.8467` | `0.00000` / `0.00000` | **`0.9999999`** | `0.1472` | `0.0370%` |
| **5. `ENGRAM_PLUS_SIDECAR_AB`** (`.egm` + 2 スロット) | `0.1740` | `0.8224` | **`0.98389`** / `0.98345` | **`0.9999999`** | `0.1754` | `0.0425%` |
| **6. `FULL_SPEECH_ON`** (全 3 ポート ON, `cvec_phase_gate=1.0`) | `0.3310` | `0.7858` | **`0.98389`** / `0.98345` | **`0.9999998`** | `0.2017` | `0.0550%` |
| **7. `API_JSON_PHASE_BYPASS`** (`cvec_phase_gate=0.0` で CVec 遮断) | `0.2901` | `0.7684` | **`0.98389`** / `0.98345` | **`0.9999999`** | `0.1754` (状態 5 と **0-ULP 一致**) | `0.0425%` |
| **8. `HOT_SWAP_BACK_ALL_OFF`** (全 OFF 復帰) | `0.1910` | `0.7503` | `0.00000` / `0.00000` | **`1.0000000`** | `0.1053` (状態 1 と **0-ULP 一致**) | `0.0293%` |

- **シリコン実証の意義**: 実物の `Intel(R) AI Boost` NPU 上で、2048 次元フルサイズの `.egm` ソケット＋2 スロット Sidecar LoRA (`r=16`)＋Stage-3 相対ノルム＆フェーズゲート CVec を **1 回の静的コンパイルだけで永続固定し、`0.055 ms` のバッファ差し替えのみで再コンパイル 0 回・推論 `0.75〜0.86 ms`・コサイン類似度 `0.9999998+`・0-ULP バイパス/アンマウント** が完全に成立することを証明した。

---

## 7. 今後の課題とアーキテクチャ改善提案（「さらに削れる点／足すべき点」）

### 足すべき点（優先順位順）

1. **[P0 / 1GB Working Set 枠と `self_specs` 8/8 の同時達成] AWQ / Scale-Estimation 付き全層統一 W4 (`ratio=1.0`) 量子化の導入**
   - Track 4-A-2/3 で判明した通り、NPUW は「全層統一 `int4_sym` (`ratio=1.0`)」だと **Private `+427 MB`・Warm `3.42 s`・`27.1 tok/s`** と爆速軽量になる一方、素の RTN 量子化では長文精読が `4/8` に落ちる。逆に `ratio=0.8` (INT8 混在) は `7/8`（厳密 `6/8`＋部分 1）まで回復するが Working Set が `3.63 GB` へ膨らむ。
   - キャリブレーションデータ付きの **AWQ (`--awq`) ＋ Scale Estimation (`--scale-estimation`)** を全層 `int4_sym --ratio 1.0` に適用すれば、**NPUW の最速・最小メモリ単一 W4 グラフ（`~427 MB` Private / `27 tok/s`）を維持したまま W4/W8 混在並みの長文精度** を両立できる。
2. **[P0 / `self_specs` 8/8 完全突破] L2 検索の軽量多言語埋め込み対応 ＆ 禁止/仕様キーワード優先ランキング**
   - 残存課題の `spec_04`（`.dll/.so` チャンクが `#2` に沈み、`#1` の許可アセット説明で 1.7B モデルが否定条件を逆転）と `spec_07`（「最大2スロット」チャンクが `#5/#6` に沈み予算短縮）は、いずれも `SlimHybridDB` の文字 N-gram ハッシュベクトルから `intfloat/multilingual-e5-small` 等の軽量凍結エンコーダ（約 118 MB INT8、あるいは `.aimod` コンパイル時のみ利用する `ek_compile_fast` オプション）へ差し替えることで `#1` 順位を引き上げ、8/8 (100%) を安定達成できる。
3. **[P1 / フルモデル NPU グラフ統合] Track 4-B 静的外部ポートの 28 層フル LLM OpenVINO IR への実結合**
   - 今回、Track 4-A で 28 層 INT4 フルモデル NPU 推論、Track 4-B で 2048d 静的外部 3 ポートの NPU ゼロ再コンパイル動作をそれぞれシリコン実証した。次フェーズ（Stage-5）では `EngramKernelGraft` で接ぎ木学習済みの `Hook-1 (L4)` / `Hook-2 (L16)` / `Sidecar (L24–27)` / `CVec (L21–25)` を単一の OpenVINO 静的 IR に書き出し、NPU 上で E2E フルモデル＋0-token `.egm` 注入＋Sidecar ホットスワップを一気通貫稼働させる。

### さらに削れる点（Anti-Bloat 削減提案）

1. **コア語彙の `151,936 → 52,224` 削減（実測で裏付いた最大 450 MB RAM 削減）**
   - 今回の `Qwen3-1.7B` NPU 変換ログで、埋め込み層単体が全パラメータの **18%**（`int8_asym` で約 `311 MB`）を占めていることが可視化された。自社カスタム `EK-1.5B` コア（`02_npu_core` 仕様の `52K` 語彙）に移行するだけで、NPU ディスクサイズを `~700 MB`、NPU Working Set を **`1.0〜1.3 GB` 枠内へ余裕で収められる**。
2. **NPU `MAX_PROMPT_LEN` の `4096 → 2048` 固定と RRF コンテキスト圧縮の徹底**
   - 2K バケット（`1.91 GB` WS / `3.42 s` 起動 / `27.1 tok/s`）と 4K バケット（`3.63 GB` WS / `5.10 s` 起動）のメモリ差は極めて大きい。`DirectHALCoreAdapter` の RRF 相対スコア足切り＋重要行抜粋により L2 注入を常に `<= 1,500 tok` へ抑え込めば、**NPU 常駐バケットは 2,048 トークン固定で十分**となり、ゲーム裏常駐時の RAM 占有を半分近く削れる。
3. **OpenVINO GenAI 二重チャットテンプレート処理の排除（完了済み）**
   - `GenerationConfig.apply_chat_template = False` を `OpenVINOEngineBackend` に標準化したことで、不要な `<think>` 生成トークンと二重テンプレートの Prefill オーバーヘッドを完全に削ぎ落とした。

---

## 8. 最終リグレッション・全 10 スイート ＆ `.gitignore` 検証結果

既存全 9 スイート（計 38 テスト）に加え、新規追加した [poc/poc_b_socket/run_stage4_npu_hal_verify.py](../../poc/poc_b_socket/run_stage4_npu_hal_verify.py) の `--self-check`（`IEngineBackend` 4 メソッド契約・PyTorch/OpenVINO ゼロ変換 `.aimod` マウント・静的ポート 0 再コンパイル・`DirectHALCoreAdapter` `cvec_phase_gate` 検証、実測 `< 1.0 s`）を含む **全 10 スイートすべてが終了コード `0` で 100% PASS** すること、および量子化モデル・IR・NPU キャッシュ（`poc/.cache/`, `*.xml`, `*.bin`, `*.blob`, `.egm`, `.db`, `.aimod`）が Git に一切未追跡であることを確認済み。
