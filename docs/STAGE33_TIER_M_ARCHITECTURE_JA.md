# Stage 33 アーキテクチャ仕様書：`Tier-M`（4B–8B GPU）パリティ ＆ VRAM-Pinned Engram

作成日: 2027-01-01  
対象バージョン: `v0.13.0`（Stage 33-A・33-B・33-C 全フェーズ実装＆実機 Arc 140V GPU 実証済み）  
関連文書: [`V1_0_ROADMAP_JA.md`](./V1_0_ROADMAP_JA.md) / [`02_SCALING_TIERS_AND_HARDWARE_HAL.md`](../00_vision/02_SCALING_TIERS_AND_HARDWARE_HAL.md)

---

## 1. 設計目標とハード不変条件

`Tier-M`（4B–8B GPU）は、`engram-kernel-ai` の基本原則 **"One Cartridge, Any Engine Tier"** を実現するため、48 TOPS NPU 向け `Tier-S`（`balanced` 28L / `ultra-slim` 24L）と **1 バイトも変わらない同一の `.aimod` カートリッジ** を、高帯域 iGPU（16 GB UMA 等）やデスクトップ dGPU（8–32 GB VRAM）上の 4B–8B 推論コアへ無変換でスケールさせる基盤である。

### 厳守する不変条件
1. **Layer-0 完全凍結**: `poc/ek_core/` は `v0.2.0` から **`0 bytes` 差分** を維持する（既存の `IEngineBackend.pin_engram_to_device()`・`mount_aimod_profile()`・`AimodLoader._resolve_adapter_path()` 契約を Layer-3 から利用する）。
2. **初回導入フットプリント保護**: `Tier-M` プロファイルはすべて `opt_in=True` とし、既定の初期ダウンロード（約 1 GB）・`setup_doctor` 必須検査・既定 Dual-Core 28L+24L `mod_studio` 鍛造ループへ一切干渉しない。
3. **モノリス逆戻り禁止**: `Tier-M` でもベース重みは 100% 凍結し、知識・世界観・口調・委任はすべて純粋データ `.aimod` から供給する。

---

## 2. 公式 `Tier-M` コアプロファイル定義（`poc/poc_a_router/core_profiles.py`）

| `profile_name` | `tier` | `opt_in` | `core_family` | `model_dir_name` | 層 / `d` / `ffn` / 語彙 | `params_b` | `preferred_device` | `allowed_devices` | `min_vram_gb` | `max_context_tokens` | `default_dialogue_bank_mode` |
| :--- | :---: | :---: | :--- | :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| **`balanced`** | `"S"` | `False` | `qwen3-1.7b-52k` | `qwen3-1.7b-52k-triage-v2-int4-ov` | 28L / 2048 / 6144 / 52,224 | `1.516` | `NPU` | `NPU, GPU, CPU` | `0.0` | `4,096` | `hybrid_bank_first` |
| **`ultra-slim`** | `"S"` | `False` | `ek-1.16b-52k` | `ek-1.16b-52k-v3-triage-v2-int4-ov` | 24L / 2048 / 5120 / 52,224 | `1.164` | `NPU` | `NPU, GPU, CPU` | `0.0` | `4,096` | `hybrid_bank_first` |
| **`tier-m-4b`** | `"M"` | `True` | `qwen3-4b` | `qwen3-4b-int4-ov` | 36L / 2560 / 9728 / 151,936 | `4.02` | `GPU` | `GPU, CPU` | `4.5` | `16,384` | `anchor_only` |
| **`tier-m-8b`** | `"M"` | `True` | `qwen3-8b` | `qwen3-8b-int4-ov` | 36L / 4096 / 12288 / 151,936 | `8.19` | `GPU` | `GPU, CPU` | `8.0` | `16,384` | `anchor_only` |

- `detect_core_family_from_model_dir()` は `config.json` の層数・隠れ次元・語彙サイズから標準語彙版（`qwen3-4b` / `qwen3-8b`）および将来の 52K 語彙スライス版（`qwen3-4b-52k` / `qwen3-8b-52k`）・`gemma-3-4b-it` を自動識別する。
- `poc/poc_b_socket/backbone_profiles.py` に `"qwen3-4b"` と `"qwen3-8b"` の Hook-1/2・Top-4 LoRA・Control Vector 層配置を登録済み。

---

## 3. ハードウェア解決・クロスティア安全契約（Stage 33-A 実装済み）

1. **GPU VRAM プローブ ＆ Tier 別デバイス解決（`poc/poc_a_router/device_resolver.py`）**:
   - `probe_gpu_memory_info()` が OpenVINO `GPU_DEVICE_TOTAL_MEM_SIZE`・`DEVICE_TYPE`（`DISCRETE` / `INTEGRATED`）・`GPU_USM_MEMORY` を TTL キャッシュ付きで取得。
   - `resolve_device_for_profile()` は `Tier-S` で従来の `NPU -> GPU -> CPU` を完全維持し、`Tier-M` では **`DISCRETE GPU` 優先 → 最大 VRAM GPU → `CPU` 安全縮退** とする。NPU 固定 4K バケットへの誤投入を防止し、VRAM が `min_vram_gb` 未満なら `CPU`（4096 窓）へ縮退、タイト環境（`min_vram_gb + 2.0 GB` 未満）では 8,192 窓へ自動調整する。
2. **`DialogueBank` `>= 3B` 自動昇格（`poc/poc_a_router/dialogue_bank.py`）**:
   - `is_small_core_family(active_core_family, active_model_id)` を分離評価へ刷新し、フォールバック文字列 `"EK-1.5B-v1"` が具体的な Tier-M モデル名を上書きして小規模誤認する問題を根治。`mode="auto"` で `Tier-S` は `hybrid_bank_first`、`Tier-M` は `anchor_only` へ自動昇格する。
3. **異次元 LoRA 誤バインド遮断（`poc/poc_a_router/ek_daemon.py`）**:
   - `_resolve_roleplay_mod_lora_spec_locked()` で `adapters/<family_slug>/` を最優先し、直置きパスへのフォールバック時も `target_abi.core_family` 一致（または `"any"`）を必須検証する。Tier-M 用アダプタ未同梱の既存 `.aimod` でも 0-LoRA 隔離状態で L1/L2/`PersonaBridge`/`DialogueBank` が 100% 動作する。
4. **L3 VRAM-Pinned Engram 100 MB ハイブリッド管理（`poc/poc_a_router/hal_core_adapter.py`）**:
   - `DirectHALCoreAdapter.sync_engram_residency()` により、GPU バックエンド上の `<= 100 MB` `.egm` を凍結 HAL `pin_engram_to_device()` 経由でピン留め記録し、`> 100 MB` または非 GPU は `dram_prefetch` として `/v1/status` の `engram_residency` に公開する。
5. **運用安全ガード（`setup_doctor.py` / `bootstrap_models.py` / `auto_game_watcher.py` / `ek_daemon.py`）**:
   - `setup_doctor` は未導入オプトイン Tier-M を `"not_installed"` 扱いとし `healthy` を維持。
   - `bootstrap_models.download_profile("all")` は非オプトイン Tier-S のみを対象とし、初期約 1 GB 導入を保護。
   - `AutoGameWatcher` は Tier-M 稼働中の `ultra-slim` 自動降格をスキップ（`skipped_on_tier_m`）。
   - `switch_core_profile()` は未導入 Tier-M 切替時に旧コアを閉じる前に `FileNotFoundError` を送出して稼働中コアを保護。

---

## 4. Stage 33-B 実装：OpenVINO INT4 IR ビルダー ＆ 実機 Arc 140V GPU パリティ実証

### 4.1 `poc/.venv` 非破壊 Tier-M OpenVINO INT4 IR ビルダー（`poc/scripts/build_tier_m_ov_ir.py`）
- `poc/.venv` の共存環境（`torch==2.16.0+xpu` + `openvino==2026.5.1` + `nncf==3.5.0`）を一切破壊せず（`optimum-intel` を `.venv` へ直導入しない）、以下の 2 モードで `tier-m-4b` / `tier-m-8b` を構築する：
  1. **`--mode prebuilt`（既定・推奨）**: OpenVINO 公式 HF リポジトリ（`OpenVINO/Qwen3-4B-int4-ov` / `OpenVINO/Qwen3-8B-int4-ov`）から取得し、`shutil.copyfile`（NTFS ACL 継承保証・`%TEMP%` からの `Move-Item` 不使用）で `poc/.cache/ov_models/<dir_name>` へ配置。必須 12 ファイル存在・`config.json` 層数/次元整合・SHA-256 マニフェストスニペット生成・GPU `LLMPipeline` スモーク検証まで一気通貫で実施。
  2. **`--mode local-nncf`**: 既存 FP16 OpenVINO IR に対する `poc/.venv` 内の `nncf.compress_weights(INT4_SYM / INT4_ASYM, group_size=128)` 直接圧縮、または隔離 `uvx`（`optimum-intel[openvino]`）によるワークスペース内 FP16 エクスポート→NNCF INT4 圧縮→`shutil.copyfile` 昇格に対応。
- **実行例**:
  ```powershell
  poc\.venv\Scripts\python.exe poc\scripts\build_tier_m_ov_ir.py --profile tier-m-4b --mode prebuilt --verify-gpu
  poc\.venv\Scripts\python.exe poc\scripts\build_tier_m_ov_ir.py --profile tier-m-8b --mode prebuilt --verify-gpu
  ```

### 4.2 Stage 33-B ランタイム仕上げ修正
- **`DirectHALCoreAdapter.sync_engram_residency()`（`poc/poc_a_router/hal_core_adapter.py`）**: 本番 `EgmMultiModBlender.cartridges` 属性を直接走査できるよう修正し、実機 GPU 上での `OpenVINOEngineBackend.pin_engram_to_device()` による `vram_pinned` を実証。
- **16K コンテキスト窓の合成上限解放（`poc/poc_a_router/hal_core_adapter.py`）**: `synthesize_with_persona()` のクエリ文字数上限を `backend.capabilities.max_context_bucket` に応じて動的スケール（`<= 2K`: 1,000 文字維持、`>= 8K`: 3,600 文字、`>= 16K`: 6,000 文字）。
- **動的層数表示（`poc/ek_cli.py`, `poc/poc_a_router/game_launcher_gui.py`）**: 起動進捗・ランチャーステータス表示の `28L/24L` 二択を `OFFICIAL_CORE_PROFILES` 参照へ動的化し、Tier-M 稼働時に `36L` を正確に表示（既存 `test_stage29` / `test_stage29_1` 100% 維持）。

### 4.3 実機クロスティア無変換 `.aimod` パリティ計測結果（2027-01-01 実測）
- **検証スクリプト**: `poc/poc_a_router/run_stage33b_tier_m_gpu_parity_bench.py`（出力: `poc/.cache/stage33b_results/stage33b_gpu_parity_bench.json`）
- **測定環境**: `Intel(R) Core(TM) Ultra 7 258V` / `Intel(R) AI Boost`（48 TOPS NPU） / `Intel(R) Arc(TM) 140V GPU (16GB) (iGPU)`（OpenVINO 検出 VRAM 22.08 GB, USM 対応）
- **使用カートリッジ（両ティア間で 1 バイトも無変換・SHA-256 完全一致）**:
  - Knowledge `.aimod` SHA-256: `1a5d6a1ebd4b1dc6722453e68363b9e7835940a861289c69ba5cde152b53f924`
  - Roleplay World `.aimod` SHA-256: `d375de44898aa60eba98f71201e9b248b4b7a5bf17bfca16a6d0097630c97227`（Tier-S 専用 LoRA 同梱）

| 項目 | Tier-S (`balanced` / NPU) | Tier-M (`tier-m-4b` / Arc 140V iGPU) | 判定 |
| :--- | :--- | :--- | :---: |
| モデル / 規模 | `qwen3-1.7b-52k` (28L, d=2048, 52K 語彙) | `qwen3-4b` (36L, d=2560, 151,936 語彙, 2,180 MB) | PASS |
| 解決デバイス / コンテキスト窓 | `NPU` / `2,048` | `GPU` / `16,384` (8x 拡張) | PASS |
| ウォームロード時間 | `4.61 s` | **`3.34 s`**（初回コンパイル時 `15.44 s`） | PASS |
| TTFT（初回トークン） | `324.78 ms` | **`155.47 ms`**（2.1x 高速） | PASS |
| Decode スループット / TPOT | `34.82 tok/s` (`28.72 ms/tok`) | **`24.99 tok/s`** (`40.01 ms/tok`) | PASS |
| 同一 SHA-256 知識 `.aimod` 反事実正答率 | **`100%` (2/2)** | **`100%` (2/2)** | PASS |
| L3 Engram レジデンシ | `dram_prefetch` (`0 B` pinned) | **`vram_pinned`** (`33,920 B` pinned, `used_device_resident_engram=True`) | PASS |
| 同一 SHA-256 RP `DialogueBank` モード | `hybrid_bank_first` | **`anchor_only`**（自動昇格） | PASS |
| Tier-S 専用 LoRA 同梱時の安全隔離 | `matched` (`qwen3-1.7b-52k`) | **`isolated`** (`None`, クラッシュ 0) | PASS |
| `setup_doctor` 診断 | `healthy` | **`healthy`** | PASS |

---

## 5. Stage 33-C 実装：VRAM-Pinned Engram 高速参照・並列 NPC 多重化・マルチティア同時鍛造

### 5.1 Layer-3 VRAM-Pinned Engram アクセラレータ（`poc/poc_a_router/vram_engram_accelerator.py`）
- 凍結 Layer-0（`poc/ek_core/` 変更 `0 bytes`）の `EgmCartridge` / `backend._pinned_engrams` をそのまま読み取り、連続構造化配列（`verify_tag` `uint32` / `scale` / `salience` / `payload` `int8[256]`）へ展開して常駐保持する `VRAMPinnedEngramBlender` を Layer-3 に実装（`torch` 非依存）。
- **ドロップイン統合**: `DirectHALCoreAdapter.sync_engram_residency()` は GPU `vram_pinned` 時のみアクセラレータを自動生成し、`ek_daemon._activate_locked()` が `HostRouterFSM.engram_blender` へ透過的に接続（Tier-S NPU `dram_prefetch` では `None` のまま 0 オーバーヘッド維持）。
- **OpenVINO GPU `Gather` カーネル**: `warm_gpu_kernels()` により `Gather + Convert + Multiply` を `INFERENCE_PRECISION_HINT="f32"` で GPU 常駐コンパイルし、大規模バッチプローブ（`query_probes_batch(..., use_gpu_gather=True)`）で数値誤差 `max_abs_diff = 0.0` の完全パリティを実現。

### 5.2 並列 NPC リクエスト多重化スケジューラ（`poc/poc_a_router/npc_request_multiplexer.py`）
- 既存 `PreemptibleNPUScheduler`（`P0 > P1 > P2` 協調プリエンプション）を 100% 後方互換でラップし、`EngineCapabilities` 連動で並列度を切り替える `NPCRequestMultiplexer` を実装（`ek_daemon.py` / `X-Engram-NPC-ID` ヘッダ / `/v1/scheduler/status` の `multiplexer` セクション統合）。
  - **Tier-S（NPU）**: `max_prep_concurrency=1`, `max_fast_lane_concurrency=1`, `max_infer_concurrency=1`（従来の直列 1.0 GB 動作を完全維持）。
  - **Tier-M（GPU）**: `max_prep_concurrency=4`、`max_fast_lane_concurrency=4`（`acquire_fast_lane()` 契約による非 LLM 並列バイパス）、推論レーン（HTTP `/v1/chat/completions` の標準・RP 経路）は `P0 > P1 > P2` 追い越し＋同一優先度内 **Start-Time Fair Queuing (STFQ) NPC 公平スケジューリング**＋`max_queue_depth` バックプレッシャー（HTTP 429 / 503）。
- `DirectHALCoreAdapter._pending_focused_facts` を `threading.local()` 化（スレッド間事実リーク防止）。

### 5.3 マルチティア `adapters/<tier_m_family>/` 同時鍛造（`core_profiles.py` / `extract_ov_int4_exact_weights.py` / `mod_studio.py` / `ek_cli.py`）
- `CoreProfileSpec.lora_projection_dims()` を追加し、`Qwen3-4B` の非対称 GQA 次元（`d=2560, heads=32, kv=8, head_dim=128` → `q_proj=(2560, 4096)`, `v_proj=(2560, 1024)`, `o_proj=(4096, 2560)`, `down_proj=(9728, 2560)`）および `Qwen3-8B` を正確に表現。
- `extract_ov_int4_exact_weights.py` に `--inspect-only`（IR 幾何検証）と `--top-layers-only N`（低 RAM 向け終盤 N 層 exact dequant 抽出）および早期 GC 解放を追加。
- `mod_studio.py`（および `ek_cli.py studio build`）は既定の Dual-Core（`balanced` 28L + `ultra-slim` 24L）鍛造を 100% 維持しつつ、オプトインの `--include-tier-m` / `--target-profiles` と **`backend="local-xpu"`**（Arc 140V XPU 上での 100% ベース重み凍結・前後指紋照合・`exact_ov_int4_top4` 連携鍛造）に対応。

### 5.4 Stage 33-C 実機 Arc 140V GPU 検証ベンチマーク結果（2027-01-01 実測）
- **検証スクリプト**: `poc/poc_a_router/run_stage33c_vram_engram_and_multiplex_bench.py`（出力: `poc/.cache/stage33c_results/stage33c_bench.json`）

| 検証項目 | 実測値（Intel Arc 140V GPU / XPU, `tier-m-4b`） | 判定 |
| :--- | :--- | :---: |
| VRAM-Pinned Engram（128 クエリ, 2,112 スロット, 2 層） | mmap `87.65 us/q` → コールド **`42.13 us/q` (2.08x)** / ホットキャッシュ **`12.42 us/q` (7.06x)** / バッチ NP **`59.07 us/q` (1.48x)** / GPU Gather **`87.44 us/q`**, 誤差 **`max_abs_diff = 0.0`** | PASS |
| 並列 NPC 多重化（5 並列 LLM + 4 並列 fast-lane） | 総時間 `8.78 s`, エラー `0`, **`fast_lane_bypasses = 4` (`2.16–2.51 ms`)**, **`p0_overtakes = 1`** (`npc_hero` キュー待ち `0.03 ms`, 応答 `1,210.6 ms`), `peak_concurrent = 4` | PASS |
| `qwen3-4b-int4-ov` Exact IR 幾何検証 | `0.307 s`, 36L / `252/252` linear / `145/145` norm / `tied_lm_head=True` | PASS |
| マルチティア `.aimod` 同時鍛造（`local-xpu`） | `qwen3-1.7b-52k` (28L) + `ek-1.16b-52k` (24L) + `qwen3-4b` (36L, `exact_ov_int4_top4`) を単一 `.aimod` へ同時鍛造（全ファミリー `frozen_fingerprint_match=True`, 損失低下, SHA-256 不変） | PASS |
| 実機 GPU 動的 LoRA バインド生成（`tier-m-4b`） | `ov_gpu_auto`, Slot-A=`bench.stage33c.multitier_guild` (`alpha=0.65`), `vram_pinned`, 生成 **`912.46 ms`**, 事実根拠 (`777 MHz`) 100% 維持・クラッシュ `0` | PASS |

- **将来の実測補完（デスクトップ dGPU 環境向け）**: `tier-m-8b`（`Qwen3-8B-int4-ov`, 8.19B）はプロファイル・ビルダー・GQA 鍛造・回帰テストまで完備済みであり、12–32 GB dGPU（Arc Pro B70 等）上での実測は `build_tier_m_ov_ir.py --profile tier-m-8b --verify-gpu` により同一コマンドで実行可能。
