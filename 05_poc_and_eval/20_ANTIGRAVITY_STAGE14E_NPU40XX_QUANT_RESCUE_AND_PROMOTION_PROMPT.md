# Stage-14E: NPU40XX-Safe Quantization Collapse Rescue, Hard-Negative NPU Friction Calibration, `< 550 ms` Triage Optimization & `:18080` Primary Promotion (`EK-1.16B-52K-v2`)

## 0. Background, Causal Diagnosis & Mission

Stage-14D (`commit d362b70`, all 24/24 suites / 111 checks PASS) proved two decisive facts on real silicon:
1. **FP16 Distillation Succeeded Completely (`0-ULP` Frozen `embed_tokens`)**:
   - Desktop `Intel Arc Pro B70` (`31.16 GB GDDR6`, `micro_bs=4`, `grad_ckpt=False`, `0` OOMs) completed all 720 steps in **`29.11 min` (`2.43 s/step`)**, reaching `Post-QAT FP16 val_loss = 0.2533`, `val_kl = 0.1668`, `val_sensor_cos = 0.9277`, and `embed_tokens_max_abs_drift = 0.0`.
   - OpenVINO FP16 (`poc/.cache/ov_models/ek-1.16b-52k-v2-fp16-ov` from `poc/.cache/stage14d_colab_out/ek_116b_52k_v2_distilled_fp16.zip`) achieved **`Canary-12 = 12/12 (100.0%)`** and **`self_specs-8 = 6/8 (75.0%, Simplified-CN 0.0%)`**, **surpassing unpruned Gen-2 `1.7B-52K` (`5/8`) with `-32.35%` fewer parameters (`1,164,025,856`)**.
2. **Every Remaining Primary Gate Miss Was Causally Isolated to 3 Specific Post-FP16 Mechanisms**:
   - **Mechanism A — Uniform `INT4_SYM (g=128, ratio=1.0)` Quantization Collapse (`-50.0pp` on `self_specs`, `-25.0pp` on GPU `Canary-12`, `S40 Axis-2 = 40%`)**:
     - Compressing all `168` Linear layers uniformly to `INT4_SYM (group_size=128)` crushed exact identifier/symbol extraction (`spec_01/03/04/06`, `a2_2a_can_01` prompt-echo fallback, `a2_2a_can_02`, `Axis-3 = 70%/70%`, `Axis-4 = 80%`).
     - Furthermore, in Stage-14D's Tail-15% QAT (`Step 612 -> 720`), the cosine scheduler had already decayed `lr` to **`1.5e-6`** (`108 * 1.5e-6 = 1.6e-4` max weight shift `<< 0.015` INT4 step size), so the saved weights received **zero effective QAT adaptation** (`val_loss` spiked `0.2533 -> 1.3809` under FakeQuant hooks).
   - **Mechanism B — `Hybrid 12Q` Clean Technical False-Positives (`9/12`, `0` false refusals, 3 clean queries `cl_01/05/06` over-triggered `<|ek_delegate_f1|>` `0.42`)**:
     - Systems-engineering vocabulary (`consensus`, `fencing`, `deadlock`, `abort`, `pipeline`, `barrier`) overlapped weakly with the unregularized difference-of-means `layer_16` vector `r_hat` and crossed `tau_1` under NPU INT4 activation shift.
   - **Mechanism C — `S40 decide()` Latency (`609.42 ms` vs `< 550 ms` gate, despite `Eval decide() = 510.03 ms` & `44.50 tok/s` Warm NPU speed)**:
     - Uncapped L2/triage prefill token length and cold/unwarmed initial turn jitter during Stratified-40 pushed `avg_decide_wall_ms_per_call` `+59.4 ms` above `550 ms`, while NPU physical headroom remains ample (`44.50 tok/s` vs `>= 35.0`, Warm WS `1,715.2 MB` vs `< 1,800 MB`).

Your mission in **Stage-14E** is to start directly from the **already-saved winning FP16 checkpoint (`ek_116b_52k_v2_distilled_fp16.zip` / `ek-1.16b-52k-v2-fp16-ov`)**, eliminate all three post-FP16 bottlenecks while strictly honoring **Stage-6's `NPU40XX` Symmetric Quantization Golden Rule**, pass **all Primary Promotion Gates on the 48 TOPS `Intel(R) AI Boost` NPU**, promote `:18080` (`runtime/gateway_config.json`) to the winning `EK-1.16B-52K` NPU core (retaining the strict Gen-2 safety net if any gate still misses), and reach **25/25 regression suites PASS**.

## 1. Critical Hardware Constraint (Stage-6 `NPU40XX` Symmetric Golden Rule) & Hard Invariants

1. **MANDATORY `NPU40XX` (`Intel(R) AI Boost`) Symmetric Quantization Law (Verified in Stage-6)**:
   - **NEVER use `CompressWeightsMode.INT4_ASYM` (`u4`)**: `vpux-compiler` on `NPU40XX` rejects `u4` `DynamicDequantizeOp` with `0x78000004`.
   - **NEVER use `BackupMode.INT8_ASYM` (`u8`) on intermediate layers**: `NPU40XX` compiles `INT8_ASYM` intermediate weights without error but **silently corrupts outputs into mojibake**! Whenever `ratio < 1.0` or `ignored_scope` / mixed INT8 backup is tested on `NPU40XX`, you **MUST explicitly set `backup_mode=nncf.BackupMode.INT8_SYM`** (100% symmetric `int4_t` / `int8_t`, zero `uint4_t` / zero intermediate `uint8_t`).
   - **Watch `NPUW` Homogeneous Working Set**: Mixing INT8 into intermediate layers can trigger `NPUW` inhomogeneous layer unfolding and bloat Working Set / Private RAM. Always measure real `NPU40XX` Warm Working Set (`< 1,800 MB` mandatory gate) and `decide()` latency (`< 550 ms` mandatory gate) on every candidate!
2. **Layer-0 Purity & Environment Invariants**:
   - `git diff -- poc/ek_core/` MUST remain **0 bytes**.
   - Add **0** extra dependencies to `poc\.venv`.
   - Zero browser popups (`BROWSER=none`, `enable_drivemount=False`), `0` active Colab sessions, **zero blanket `taskkill /IM python.exe`**, and **zero private LAN IPs (`192.168.*`, `10.*`, `172.16-31.*`) or OS usernames** in any repo file, JSON output, or Markdown report.
   - If Desktop `Arc Pro B70` is used in Track 14E-2, **guarantee detached restoration of `START-HERE59.bat` (`:8080/health == 200 OK`, `{"loaded": true, "status": "ok"}`)** in `finally:` via `Win32_Process.Create`.
   - All existing Stage-8 `.aimod` cartridges (`75/75` SHA-256 files) MUST remain 100% unmodified and compatible (`0-ULP` frozen `embed_tokens` preserved).

## 2. Step-by-Step Implementation & Execution Plan

### Track 14E-1: Zero-Retrain `NPU40XX`-Safe NNCF Quantization Pareto Sweep (`0 min` Training)
Extend `poc/poc_b_socket/slim_core_npu_export.py` to support parameterized `NPU40XX`-safe NNCF compression modes and run a fast, leak-free Pareto comparison directly from the already-verified `ek-1.16b-52k-v2-fp16-ov` (`Canary 12/12`, `self_specs 6/8`):
1. **Copy-Dense Zero-Leak Calibration Set (`320` samples, `max_len=1024`)**:
   - Upgrade `build_zero_leak_256_calibration_samples` (keeping backward compatibility) with a `320`-sample zero-leak calibration generator enriched with dense multi-field technical identifier copying (C#/C++/Python API signatures, `ERR_*` style generic error codes, hex/byte-alignment tables, sibling-distractor key-value blocks, and persona-wrapped JSON/code artifacts), strictly asserting **0 substring overlap** with `Canary-12`, `self_specs-8`, and `EK-Bench-Mini` forbidden tokens.
2. **Evaluate `NPU40XX`-Compliant Quantization Candidates**:
   Test the following symmetric recipes (catching any `NPU40XX` compiler rejection cleanly in a subprocess probe):
   - **`C1_sym_g64_gptq`**: `mode=INT4_SYM, group_size=64, ratio=1.0, awq=True, scale_estimation=True, gptq=True` (100% homogeneous `int4_t` preserving `NPUW` single-template Working Set `< 1,800 MB`, `2×` finer group quantization + Hessian GPTQ error compensation). *(If `nncf==3.5.0` disallow combining `gptq=True` with `scale_estimation=True` in one call, test both `g=64 + awq + scale_estimation` and `g=64 + awq + gptq` and compare.)*
   - **`C2_sym_g32_awq`**: `mode=INT4_SYM, group_size=32, ratio=1.0, awq=True, scale_estimation=True` (verify `NPU40XX` compilation & WS `< 1,800 MB` + `tok/s >= 35.0` first; `4×` finer outlier isolation).
   - **`C3_mixed_int8sym_copy`**: `mode=INT4_SYM, group_size=64` (or `128`), `backup_mode=nncf.BackupMode.INT8_SYM` (**strictly symmetric `INT8_SYM`!**), `awq=True, scale_estimation=True`, protecting ONLY the surgically critical copy bottlenecks (`ratio=0.90` via `SensitivityMetric.MAX_ACTIVATION_VARIANCE` or targeted `ignored_scope` on rescued terminal copy layers `layers.{21,22,23}` `self_attn.o_proj` & `mlp.down_proj`), verifying whether `NPU40XX` Warm Working Set stays `< 1,800 MB`.
3. **GPU + NPU Separation Audit**:
   - Measure `Canary-12` and `self_specs-8` (`INT4 - FP16` delta) PLUS `NPU40XX` compile success, `.blob` size, Warm Working Set MB, and Warm `tok/s` for each valid candidate.
   - Select the best `NPU40XX`-valid candidate (`WS < 1,800 MB`, `tok/s >= 35.0`, highest `self_specs-8` + `Canary-12`).
   - **Fast-Path Rule**: If the best zero-retrain candidate ALREADY achieves **`self_specs >= 6/8 (0% CN)` AND `Canary-12 >= 11/12 (0% fab/leak)` on `NPU40XX`**, skip Track 14E-2 (`0` training minutes!) and proceed directly to Track 14E-3.

### Track 14E-2: Conditional `~10-Minute` Desktop `Arc Pro B70` Warm-Start Real-LR `INT4_SYM` QAT Polish
Execute Track 14E-2 **ONLY IF** every zero-retrain candidate in Track 14E-1 either scores `< 6/8` on NPU `self_specs-8` (or `< 80%` on a quick S40 Axis-2 check) while meeting `WS < 1,800 MB`:
1. **Root-Cause Fix for Stage-14D's Ineffective Tail QAT**:
   - Reuse `poc/scripts/b70_xpu_offload.py` (`micro_bs=4`, `grad_ckpt=False`, existing remote `.venv_xpu` & `refreshed_corpus_cache.json`, graceful `:8080` pause + mandatory `finally:` `Win32_Process.Create` `START-HERE59.bat` restore & `/health == 200` verification).
   - **Warm-Start Directly from `ek_116b_52k_v2_distilled_fp16.zip`** (`embed_tokens` strictly frozen `0-ULP` drift=`0.0` asserted!).
   - Activate **100%-Step Symmetric `INT4_SYM` FakeQuant STE from Step 0** across all 168 Linear layers using the **exact `group_size` (`64` or `128`)** chosen for `NPU40XX` deployment.
   - Run **`240` optimizer steps (`~10 minutes` on B70 at `~2.5 s/step`)** with **real QAT learning rate `lr = 1.5e-5 -> 2.0e-6`** (`20`-step linear warmup + cosine decay, `wd = 0.002`, `0.85 KL(T=1.5) + 0.15 CE + 0.20 HID + 0.15 SENS`, `w_copy = 3.0`), upsampling exact-symbol Grounded-Synthesis, multi-turn Counterfactual/Replace style copy items (zero benchmark leak!), and Persona-Wrapped `PASSTHROUGH_ARTIFACT` adherence.
   - **Quantized Validation Selection**: Run `evaluate_student()` **WITH `INT4_SYM` FakeQuant hooks ENABLED** at Step 0, Step 120, and Step 240, saving the FP16 master weights from the step with the **lowest quantized validation loss** (still asserting `embed_tokens` `0-ULP` exact equality!).
   - Pull the QAT-polished FP16 checkpoint back over LAN, restore Desktop `:8080` (`{"loaded": true, "status": "ok"}`), and export via Track 14E-1's winning `NPU40XX`-safe NNCF recipe.

### Track 14E-3: Hard-Negative NPU Friction Sensor Calibration (`Hybrid 12Q = 12/12`) & `< 550 ms` `decide()` Optimization
1. **Hard-Negative Regularized `layer_16` Friction Sensor + NPU-Direct Threshold Margin**:
   - Inspect why `cl_01_consensus_design`, `cl_05_webgpu_renderer`, and `cl_06_db_mvcc_design` crossed `tau_1` (`0.42`) in Stage-14D.
   - Augment the zero-leak friction calibration set (without adding any Hybrid-12Q test queries!) with **48+ hard-negative systems-engineering & CS architecture prompts** containing technical words like *kill-switch, deadlock victim abort, split-brain fencing, hazard pointer, intrusion detection, shader barrier, poison pill queue, sacrificial buffer, crash recovery*.
   - Fit a regularized linear separator unit vector $\hat{r} \in \mathbb{R}^{2048}$ (`4 KiB` FP16, e.g., regularized Fisher-LDA / Ridge-Logistic direction normalized to `||r_hat||_2 = 1`, keeping the exact same `shared_embed_2064` `Result <- MatMul` ABI and `0 B` diff in `poc/ek_core/`!).
   - Extract actual **`NPU` OpenVINO INT4** prefill scores on the validation set after `shared_embed_2064` fusion, and set `tau_1` with a strict clean-specificity safety margin (`tau_1 >= max(clean_val_scores_npu) + 0.35 * (min_high_friction_npu - max(clean_val_scores_npu))` or optimal high-specificity Youden cutoff with `0%` clean false-positive rate) so clean technical queries deterministically emit `<|ek_delegate|>` (`0.10` -> Cloud Tier-3) while dark-fantasy/noir high-friction prompts emit `<|ek_delegate_f1|>` / `<|ek_delegate_f2|>` (`>= 0.42` -> Local Tier-2).
2. **`S40 decide()` `< 550 ms` Latency Optimization (Zero `ek_core` Diff)**:
   - Profile `decide()` wall time during Stratified-40 on `NPU40XX`.
   - Ensure the NPU `OpenVINOEngineBackend` / daemon performs a lightweight dummy prefill warmup during load/init before benchmark turns are timed, and ensure 0-Decode Triage `decide()` bounds redundant L2 snippet padding cleanly in `poc/poc_a_router/` (preserving 100% triage accuracy while keeping `avg_decide_wall_ms_per_call < 550 ms`, targeting `430–510 ms`).

### Track 14E-4: Full 48 TOPS NPU 6-Column Certification, `:18080` Primary Promotion & Suite #25
1. **Full 48 TOPS `Intel(R) AI Boost` NPU Certification**:
   - Run the complete certification suite on the Stage-14E candidate (`ek-1.16b-52k-v3-triage-v2-int4-ov`) side-by-side against Gen-1 through Gen-5 across:
     - Same-session Warm Working Set (`< 1,800 MB`), Warm `tok/s` (`>= 35.0 tok/s`), and `S40 decide()` (`< 550 ms`),
     - `Canary-12` (`>= 91.7%` [11/12], `0%` fabrication, `0%` leak),
     - `self_specs-8` (`>= 6/8` [75.0%], `0.0%` Simplified-CN),
     - `Stratified-40` (`Axis-1 = 100%` [0% fab], `Axis-2 >= 80%` [target `90%`], `Axis-3 >= 90%/90%` [100% JSON], `Axis-4 >= 90%` [`0 B` wire/disk PII]),
     - `Hybrid Cloud vs Local 12Q E2E` (`12/12 = 100%`, `0` false refusals, `0` high-friction cloud leaks).
2. **Strict `:18080` Primary Promotion & Ephemeral Live NPU Smoke**:
   - Via `poc/scripts/promote_gateway_model.py`, if **ALL** Primary gates pass, promote `runtime/gateway_config.json` to **`ek-1.16b-52k-v3-triage-v2-int4-ov`** (`use_triage_head: "auto"`, preserving `runtime/gateway_config.pre_stage14e.bak.json` for 1-second `--rollback`), and verify live ephemeral `port=0` NPU `/health` (`use_triage_head=True, triage_fusion_mode="shared_embed_2064", sensor_layer="layer_16"`) + generation smoke (`12 * 13 = 156`). If any gate still misses, keep `runtime/gateway_config.json` on verified Gen-2 (`qwen3-1.7b-52k-triage-v2-int4-ov`) and report every metric transparently.
3. **Suite #25 (`poc/poc_b_socket/run_stage14e_npu40xx_quant_rescue_and_promotion.py --self-check`) & Full 25/25 CI**:
   - Implement Suite #25 with 5 deterministic self-checks covering: (1) `NPU40XX` symmetric quantization enforcement (`INT4_ASYM` & `INT8_ASYM` rejected by guard; `INT4_SYM` / `BackupMode.INT8_SYM` verified), (2) Real-LR (`1.5e-5`) 100%-step `INT4_SYM` QAT convergence + frozen `embed_tokens` `0-ULP` invariance, (3) Hard-negative regularized friction sensor separation (`0%` clean technical false-positives, `AUROC = 1.0`), (4) `< 550 ms` triage `decide()` budget & 75/75 `.aimod` SHA-256 invariance, and (5) Primary promotion + 1-second `--rollback` + `PRIVATE_IP_RE` zero-leak check.
   - Run **all 25/25 regression suites (`116` checks)** and confirm 100% exit code `0`, `git diff -- poc/ek_core/` == `0 bytes`, `colab sessions == 0`, Desktop `:8080/health == 200 OK` (`loaded: true`), and `0` PII/IP/username leaks.
   - Write the full empirical audit report in Japanese to `05_poc_and_eval/results/STAGE14E_NPU40XX_QUANT_RESCUE_AND_PROMOTION_AUDIT.md` (leave uncommitted for review).

※進捗ログ・最終完了報告・監査レポート（`STAGE14E_NPU40XX_QUANT_RESCUE_AND_PROMOTION_AUDIT.md`）の解説本文はすべて日本語で出力してください。
