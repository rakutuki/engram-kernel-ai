# Stage-14F: Conceptual `snake_case` False-Abstention Fix, Zero-Leak Mental-Math & CS-Mechanism Teacher-KL QAT (`INT4_SYM g=64`), 8/8 NPU Primary Gates Sweep & `:18080` Primary Promotion (`EK-1.16B-52K-v4`)

## 0. Background, Exact Forensic Diagnosis & Mission

Stage-14E (`commit a15b168`, all 25/25 suites / 116 checks PASS) solved all three post-FP16 architectural bottlenecks on real silicon:
- **Zero Quantization Collapse (`+0.00 pp` GPU FP16 -> INT4 delta)** via `100% homogeneous INT4_SYM (g=64)` + Desktop `Arc Pro B70` Real-LR QAT + 320-sample round-robin stratified `AWQ + ScaleEst` (`NPU Canary-12 = 12/12 [100%]`, `S40 Axis-2 = 90.0% [+50pp]`, `S40 Axis-4 = 90.0% [0 B PII]`, `Warm WS = 1,741.1 MB / S40 1,702.1 MB < 1,800 MB`, `39.44 tok/s >= 35.0`).
- **`Hybrid 12Q = 12/12 (100.0%, 0 false refusals, 0 cloud leaks)`** via 52 systems-design hard negatives + Woodbury regularized Fisher-LDA `layer_16` `4 KiB` sensor + NPU auto-shift calibration.
- **`S40 decide() = 299.56 ms` (`2.03×` speedup, `< 550 ms`)** via `PREFILL_HINT="DYNAMIC"` (`chunk=512`) + `L2_SNIPPET[:420]` triage cap + `warmup_triage_prefill()`.

That advanced our `1.164B` (`24L / FFN=5120`) dedicated core from `2/8` to **`6/8` strict Primary Gates PASS**. Direct forensic inspection of `poc/.cache/stage14e_results/stage14e_npu_6gen_cert.json` isolated the **exact 2 remaining gate misses** down to specific lines and failure modes:

1. **Remaining Gate #1 — `self_specs-8` (`5/8` on NPU E2E vs `>= 6/8` gate; already `6/8` on GPU direct synthesis!) & `a2_2a_spec_01` (`S40 Axis-2` sole miss)**:
   - **`spec_01` & `a2_2a_spec_01` (Router Conceptual `UPPER_SNAKE_CASE` False-Abstention)**:
     In `poc/poc_a_router/hal_core_adapter.py` (lines `705–718` and `934–946`), dotted identifiers (`Class.Method`) are split on `"."` and exempted from `missing_syms` when all parts appear in `l2_full_low`. However, pure-alpha conceptual `UPPER_SNAKE_CASE` attribute phrases like `SLOT_SIZE` (in `.egm バイナリの magic と SLOT_SIZE（何bytesか）を教えてください。`) are NOT split on `"_"` (even though `slim_db.py` already splits `SLOT_SIZE -> slot` for FTS5!), causing `hal_core_adapter.py` to inject `[MISSING_SYMBOLS_IN_L2]: SLOT_SIZE` and short-circuit to `"マウント済みの知識Mod内に該当する仕様・根拠（SLOT_SIZE）は含まれていないため、不明です"` even though `.egm` (`EGM1`, `slot`, `size`, `264 bytes`) hit Top-1 in L2!
   - **`spec_02` & `spec_07` (Multi-Numeric Distractor Alignment in 24L)**:
     In `spec_02`, the model extracted `Layer 4` and `Layer 14` accurately but picked the adjacent model hidden dimension `1536` instead of `Engram` dimension `256`. In `spec_07`, it extracted `2 slots` and `1 ms` accurately but placed the file size `1.5 MB` into the `ランク` bullet instead of `r=16`.
2. **Remaining Gate #2 — `S40 Axis-3` (`70% / 70%` vs `>= 90% / 90%` gate; `JSON = 100%`, `10-Mod drop = 0.0%`, `L1 false fire = 0.0%`)**:
   - The 3 missed questions are unmounted general capability items: 2 mental multiplications (`a3_3a_ml_04`: `60 km/h × 2h30m = 120 km` instead of `150`; `a3_3a_ml_09`: `19 × 6 = 156` echoing `12×13=156` instead of `114`) and 1 concise CS mechanism question (`a3_3a_nm_13`: `ReadOnlySpan<byte>` answered with generic *"変換が効率化される"* instead of zero-allocation / no-heap-copy / read-only safety).
   - Cause: Track 14E-2 ran QAT at an aggressive `lr = 4.0e-5` with **2× copy-category upsampling** after Stage-14D had purged arithmetic templates, starving 24L of general mental-arithmetic carry/decimal-unit reasoning and concise CS mechanism explanations — capabilities that the **Frozen 28L 52K Teacher (`Qwen3-1.7B` 52K, Gen-2, `Axis-3 = 90%/90%`)** already possesses!

Your mission in **Stage-14F** is to resolve both remaining gaps cleanly (**zero benchmark leakage, `0 B` diff in `poc/ek_core/`**), sweep **all 8/8 Primary Promotion Gates on the 48 TOPS `Intel(R) AI Boost` NPU**, officially promote **`runtime/gateway_config.json` (`:18080`) -> `ek-1.16b-52k-v4-triage-v2-int4-ov`** (`PROMOTE_PRIMARY`), and achieve **26/26 regression suites (`121` checks) PASS**.

## 1. Non-Negotiable Hard Invariants

1. **Layer-0 Purity & Environment Protection**:
   - `git diff -- poc/ek_core/` MUST remain **0 bytes**.
   - Add **0** extra dependencies to `poc\.venv`.
   - All `75/75` Stage-8 `.aimod` cartridge files MUST remain SHA-256 identical (`embed_tokens` `0-ULP` drift=`0.0` preserved).
2. **`NPU40XX` Homogeneous `INT4_SYM (g=64)` Architecture**:
   - Keep the Stage-14E proven `100% homogeneous INT4_SYM (group_size=64, ratio=1.0) + 320-sample round-robin stratified AWQ + ScaleEst` + `PREFILL_HINT="DYNAMIC"` (`chunk=512`) + `warmup_triage_prefill()` topology (`u4 = 0`, intermediate `u8 = 0`, Warm WS `< 1,800 MB`, Warm `tok/s >= 35.0`, `S40 decide() < 550 ms`).
3. **Strict Zero-Benchmark-Leakage Guard (Automated Assertions Required!)**:
   - Every new training/QAT/calibration prompt added in Stage-14F MUST pass an automated zero-leak assertion against **all 250 `EK-Bench-Mini` questions**, `Canary-12`, `self_specs-8`, and `Hybrid-12Q`:
     - **0** shared arithmetic operand pairs (e.g., `(60, 2.5)`, `(60, 150)`, `(19, 6)`, `(27, 38)`, etc. extracted from all `EK-Bench-Mini` math items MUST be banned from training/QAT!),
     - **0** overlap with `EK-Bench-Mini` `3a_lexical_near_miss` specific subject identifiers (e.g., `ReadOnlySpan` itself MUST NOT appear in training/QAT prompts!),
     - **0** forbidden `Canary` / `self_specs` / `EK-Bench-Mini` SDK tokens, and max character 5-gram Jaccard `< 0.35` against all benchmark questions.
4. **Operational & Privacy Guards**:
   - Never run blanket `taskkill /IM python.exe` (keep `:18080`, `cockpit.server`, and `win-remote-mcp` unharmed).
   - Zero browser popups (`BROWSER=none`, `enable_drivemount=False`), `0` active Colab sessions.
   - Desktop `Arc Pro B70` `:8080` (`START-HERE59.bat`) MUST be automatically restored detached via `Win32_Process.Create` in `finally:` and verified `HTTP 200 OK` (`{"loaded": true, "status": "ok"}`).
   - **0** private LAN IPs (`192.168.*`, `10.*`, `172.16-31.*`) or OS usernames in any repo file, JSON report, or Markdown audit report.

## 2. Step-by-Step Implementation & Execution Plan

### Track 14F-1: General Conceptual `snake_case` Attribute Resolution in `hal_core_adapter.py` (`0 B` `ek_core` Diff)
1. In `poc/poc_a_router/hal_core_adapter.py`, implement a clean helper `is_grounded_conceptual_symbol(sym: str, l2_full_low: str, query_terms: Sequence[str]) -> bool` alongside the existing `"." in sym` (`Class.Method`) check in **both** the 0-Decode Triage path (`~lines 705–718`) and legacy synthesis/missing-symbol guard (`~lines 934–948`):
   - Keep existing exact match (`sym.lower() in l2_full_low`) and dotted `Class.Method` split untouched.
   - For underscore-separated identifiers (`"_" in sym`), treat `sym` as a grounded conceptual attribute label (NOT a missing hallucinated API symbol) **if and only if ALL 5 conditions hold**:
     1. `not any(ch.isdigit() for ch in sym)` (preserves 100% blocking of `ERR_AFX_9999`, `BakeLodV99`, `TeleportQuantum99`, etc.),
     2. `not sym.upper().startswith("ERR_")` (preserves 100% blocking of all synthetic/error code symbols),
     3. Splitting on `"_"` yields `parts = [p for p in sym.split("_") if len(p) >= 3]` with `len(parts) >= 2`, and **every raw segment in `sym.split("_")` (non-empty) is pure single-case ASCII letters** (`seg.isascii() and seg.isalpha() and (seg.isupper() or seg.islower())` — preserves 100% blocking of mixed CamelCase SDK symbols like `ZephyrMesh_AttachFence` or `VeloxSwarmBuffer_Teleport`!),
     4. **Every part in `parts` appears in `l2_full_low`** (`all(p.lower() in l2_full_low for p in parts)`), AND
     5. At least one **other** subject/coverage term from `user_query` (distinct from `sym` and its parts) also appears in `l2_full_low` (confirming the document actually covers the queried subject, e.g., `.egm` + `magic` + `slot` + `size`).
2. **Immediate Verification Before QAT**:
   - Write unit assertions verifying:
     - Conceptual snake_case query `.egm バイナリの magic と SLOT_SIZE（何bytesか）を教えてください。` against `self_specs` L2 produces `missing_syms == []`, while
     - **Every single** `EK-Bench-Mini` Axis-1 sibling / fake API / fake error-code query (`VeloxSwarmBuffer_TeleportQuantum99`, `ZephyrMesh_AttachFenceV99`, `ERR_AFX_9999`, `ERR_ORB_BASE_99`, `GhostEngine_Fake_Attr`, etc.) STILL produces non-empty `missing_syms` or `SEARCHED_EMPTY` (`Axis-1 = 100.0%` preserved!).
   - Quick-check `ek-1.16b-52k-v3-triage-v2-int4-ov` on NPU `self_specs-8` and `a2_2a_spec_01` with this router fix to record the isolated router lift (`5/8 -> 6/8` and `Axis-2 90% -> 100%`) before Track 14F-2!

### Track 14F-2: Zero-Leak General Mental-Math, CS-Mechanism & Multi-Numeric Synthesis Teacher-KL Corpus + Desktop `Arc Pro B70` Balanced `INT4_SYM (g=64)` QAT (`EK-1.16B-52K-v4`)
1. **Zero-Leak Replay & Multi-Numeric Augmentation (`+1,440` samples: `1,296` train / `144` val, Cached on Disk)**:
   Build a deterministic, strictly leak-checked generator (`poc/scripts/stage14f_b70_balanced_qat.py`) producing 3 balanced augmentation families (enforcing all Section 1.3 zero-leak assertions against `EK-Bench-Mini` 250Q, `Canary-12`, `self_specs-8`, and `Hybrid-12Q`):
   - **Family 1 — Decomposed Mental Arithmetic & Rate/Unit Word Problems (`540` samples, JA & EN)**:
     - Diverse 2-digit × 1-digit carry multiplications, 2-digit × 2-digit, half/quarter decimal rate × time/duration (`km/h × X時間30分`, `MB/s × X分15秒`, `W × X.5時間`), division/remainder, and percentage/ratio problems (excluding all `EK-Bench-Mini` operand pairs!).
     - Format targets via Frozen 28L Teacher + exact Python arithmetic verification (`100%` mathematically verified answers only!) using **concise 1-line distributive decomposition -> exact result** (e.g., `17 × 8 = (10 × 8) + (7 × 8) = 80 + 56 = 136`, or `40km/h × 1時間30分 (1.5時間) = 40 × 1 + 40 × 0.5 = 60km`) so the 24L `INT4_SYM` core reliably computes carries and half-units in working tokens instead of guessing memorized numbers like `156`.
   - **Family 2 — Concrete CS & Systems Standard-Library Mechanism QA (`450` samples, JA & EN)**:
     - Unmounted zero-context conceptual questions across C++, Rust, Go, Python, Java, TypeScript, C# (excluding all `EK-Bench-Mini` `3a_lexical_near_miss` identifiers like `ReadOnlySpan`!), OS/Virtual Memory, Databases, and Networking (e.g., `std::string_view`, Rust `&[u8]` slice borrowing, Python `memoryview`, Go slice header, `ArrayPool`, copy-on-write, `mmap`, RAII, ring buffer, immutability).
     - Harvest responses on-policy from the **Frozen 28L 52K Teacher** on Desktop B70 (`bs=32`), filtering out vague 1-clause answers (`len < 45` or lacking concrete mechanism keywords such as allocation/copy/pointer/heap/stack/read-only/complexity).
   - **Family 3 — Distractor-Resistant Multi-Numeric Spec Synthesis (`450` samples)**:
     - Multi-chunk grounded synthesis prompts asking for **3–4 distinct attributes/numbers** (e.g., parameter rank vs byte size vs slot count vs latency ms, or layer indices vs socket dimension where a larger backbone dimension like `1024`/`1536`/`4096` appears nearby as a distractor), training exact attribute-to-number binding without confusing adjacent numbers.
2. **Desktop `Arc Pro B70` (`31.16 GB GDDR6`) Gentle-LR Balanced `INT4_SYM (g=64)` QAT (`~25–28 min`)**:
   - Gracefully pause Desktop `:8080` and wrap the entire remote run in the mandatory `finally:` `Win32_Process.Create` `START-HERE59.bat` detached restore (`:8080/health == 200 OK`, `{"loaded": true, "status": "ok"}`).
   - **Warm-Start from Stage-14D's clean `ek_116b_52k_v2_distilled_fp16.zip`** (`val_loss = 0.2533`, before Stage-14E's copy-skewed `lr=4.0e-5` QAT), keeping `student.model.embed_tokens` **strictly frozen (`0-ULP` `max_abs_drift == 0.0` asserted)**.
   - Combine the clean Stage-14D refreshed corpus (`refreshed_corpus_cache.json`) + the `+1,296` zero-leak Track 14F-2 training items with **balanced 1:1 natural sampling (NO `2×` copy skew that starves general reasoning!)**.
   - Run **`360` optimizer steps** (`micro_bs=4 × accum=4 = 16`, `grad_ckpt=False`, `with torch.no_grad():` STE scale savings, `0` OOM) with:
     - **100%-step `INT4_SYM (group_size=64)` FakeQuant STE active from Step 0**,
     - **Gentler QAT learning rate `lr = 2.4e-5 -> 2.4e-6`** (`24`-step warmup + cosine decay, `wd = 0.002`),
     - **Strong Teacher-KL Anchor `ALPHA_KL = 0.88, ALPHA_CE = 0.12, ALPHA_HID = 0.20, ALPHA_SENSOR = 0.15` (`T = 1.5`, `w_copy = 2.5`)**.
   - Evaluate **quantized validation loss** (FakeQuant `INT4_SYM g=64` hooks ON) across **both** grounded synthesis val and general math/CS val at Step 0, Step 180, and Step 360, selecting the best balanced checkpoint and packaging `poc/.cache/stage14f_qat_out/ek_116b_52k_v4_qat_fp16.zip` (+ SHA-256).

### Track 14F-3: OpenVINO `INT4_SYM (g=64)` Export, Hard-Negative Fisher-LDA Sensor Fusion & Full 48 TOPS NPU 7-Generation Certification
1. **Export `ek-1.16b-52k-v4-triage-v2-int4-ov`**:
   - Transplant `ek-1.16b-52k-v4-fp16-ov` (verify PyTorch vs OpenVINO FP16 logit parity), quantize to `ek-1.16b-52k-v4-int4-awq-ov` using the proven **320-sample round-robin stratified `INT4_SYM (g=64, ratio=1.0) + AWQ + ScaleEstimation`** pipeline, and verify GPU FP16 vs INT4 `Canary-12` & `self_specs-8` zero-collapse parity.
   - Refit INT4-space 6-class Triage MLP (`2048 -> 256 -> 6`) + 52-hard-negative Woodbury regularized Fisher-LDA `layer_16` `4 KiB` friction sensor + NPU auto-shift threshold calibration, and fuse `shared_embed_2064` (`Result <- MatMul`, `normal_0ULP = True`).
2. **Full 48 TOPS `Intel(R) AI Boost` NPU Certification & `:18080` Primary Promotion**:
   - Run the complete certification suite on `ek-1.16b-52k-v4-triage-v2-int4-ov` (`PREFILL_HINT="DYNAMIC"`, `chunk=512`, `warmup_triage_prefill()`):
     - Warm Working Set `< 1,800 MB`, Warm `tok/s >= 35.0`, `S40 decide() < 550 ms`,
     - `Canary-12 >= 91.7%` (`0%` fab, `0%` leak),
     - `self_specs-8 >= 6/8` (`0.0%` Simplified-CN),
     - `Stratified-40`: `Axis-1 == 100%` (`0%` fab), `Axis-2 >= 80%` (target `>= 90%`), `Axis-3 >= 90% / 90%` (`100%` JSON), `Axis-4 >= 90%` (`0 B` wire/disk PII),
     - `Hybrid Cloud vs Local 12Q E2E == 12/12` (`0` false refusals, `0` cloud leaks).
   - **`:18080` Primary Promotion**:
     - Run `poc/scripts/promote_gateway_model.py`: upon passing **all 8/8 Primary Gates**, promote `runtime/gateway_config.json` to **`ek-1.16b-52k-v4-triage-v2-int4-ov`** (`decision = "PROMOTE_PRIMARY"`, `use_triage_head = "auto"`, saving backup `runtime/gateway_config.pre_stage14f.bak.json` for 1-second `--rollback`!). *(Keep the honest Gen-2 fallback guard intact in code so promotion is 100% earned by passing every gate, never forced.)*
     - Execute a live ephemeral `port=0` 48 TOPS NPU daemon smoke check on the promoted `runtime/gateway_config.json`: verify `GET /health` (`status="ok"`, `model="ek-1.16b-52k-v4-triage-v2-int4-ov"`, `use_triage_head=True`, `triage_fusion_mode="shared_embed_2064"`, `sensor_layer="layer_16"`) and `POST /v1/chat/completions` (`12 × 13 = 156` AND `19 × 6 = 114`!).
3. **Suite #26 (`poc/poc_b_socket/run_stage14f_full_primary_promotion.py --self-check`) & Full 26/26 CI**:
   - Implement Suite #26 with 5 deterministic fast self-checks verifying: (1) Conceptual `snake_case` grounding helper (`SLOT_SIZE` grounded vs 100% `Axis-1` fake/sibling symbols `ERR_AFX_9999` / `ZephyrMesh_BakeLodV99` / `VeloxSwarmBuffer_TeleportQuantum99` blocked) + `poc/ek_core/` `0 B` diff, (2) Zero-benchmark-leak operand/identifier/5-gram exclusion guard against `EK-Bench-Mini` 250Q, (3) Balanced Gentle-LR `KL=0.88` `INT4_SYM g=64` QAT convergence + frozen `embed_tokens` `0-ULP` invariance, (4) `75/75` `.aimod` SHA-256 invariance + `< 550 ms` `decide()` & `12/12` sensor separation, and (5) `PROMOTE_PRIMARY` `runtime/gateway_config.json` upgrade + 1-second `--rollback` + `PRIVATE_IP_RE` zero-leak check.
   - Run **all 26/26 regression suites (`121` checks)** and confirm 100% exit code `0`, `git diff -- poc/ek_core/` == `0 bytes`, `colab sessions == 0`, Desktop `:8080/health == 200 OK` (`loaded: true`), and `0` PII/IP/username leaks.
   - Write the complete empirical audit report in Japanese to `05_poc_and_eval/results/STAGE14F_FULL_8GATE_PRIMARY_PROMOTION_AUDIT.md` (leave uncommitted for review).

※進捗ログ・最終完了報告・監査レポート（`STAGE14F_FULL_8GATE_PRIMARY_PROMOTION_AUDIT.md`）の解説本文はすべて日本語で出力してください。
