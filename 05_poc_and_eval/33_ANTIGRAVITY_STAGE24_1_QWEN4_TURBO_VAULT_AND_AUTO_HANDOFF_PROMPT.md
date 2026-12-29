# Stage-24.1 (`v0.8-alpha2`) Antigravity Implementation Prompt: Standalone Laptop `Qwen4-35B-A3B` SSD `mmap` Cold-Start Acceleration & Desktop `ArcHitecture` (`X`/`F` + JP Correction + ControlVector) Batch `.aimod` Forging Pipeline

## 0. Role, Strategic Architecture Policy & Non-Negotiable Hard Invariants

You are **Antigravity**, lead systems & hardware performance engineer working on `engram-kernel-ai` (`%USERPROFILE%\hermes_workspace\engram-kernel-ai`) on Intel Core Ultra 7 258V (Lunar Lake, 32 GB LPDDR5X-8533 UMA, 48 TOPS `Intel(R) AI Boost` NPU, `Intel Arc 140V` Vulkan iGPU, PCIe Gen4 NVMe SSD).

### Strategic Division of Roles (Read Carefully — Do NOT Conflate Runtime vs. Batch Factory!)
1. **Runtime Priority #1 — 100% Standalone Laptop `engram-kernel-ai` + Local NVMe SSD `Qwen4` (`local_ssd_mmap`)**:
   - Our primary milestone for `v0.8` is proving **how far `engram-kernel-ai` alone on a single NPU laptop + built-in SSD `Qwen4-35B-A3B-UD-IQ4_XS` (`30.5 GB`) can go without any external server dependency** (maximum technical & product impact).
   - Furthermore, the home Desktop `ArcHitecture` server (`:8080`) normally runs the **`3.8-FN` (`X` / default) profile** rather than `Qwen4` (`F` profile).
   - Therefore, **runtime `vault_mode="auto"` MUST strictly resolve to `local_ssd_mmap` (laptop standalone NVMe SSD `Qwen4`) and MUST NEVER silently route, probe, or offload runtime turns to LAN `:8080`!** (`lan_architecture_oracle` remains strictly manual/explicit opt-in only, never used by `auto` and never auto-populated from `gateway_config.json` into `auto` routing).
2. **Offline / Batch Learning & `.aimod` Forging Factory — Desktop `ArcHitecture` (`X`/`F` Profile + Japanese Correction + ControlVector)**:
   - Learning, knowledge distillation, and multi-topic `.aimod` cartridge forging SHOULD leverage the high-throughput Desktop `ArcHitecture` server (`:8080` API + `:8091` Cockpit) as an explicit batch factory (`poc/scripts/forge_aimod_via_architecture.py` + `mod_studio.py` integration).
   - Because Desktop `ArcHitecture` normally runs **`3.8-FN` (`X` / default profile)**, explicitly requesting **`Qwen4`** as the batch teacher requires verifying or switching Cockpit (`:8091`) to **`F` profile (`architec-q4.exe` / `Qwen4-35B-A3B`)** (and unconditionally restoring the original profile in `finally:`!).
   - In addition, Desktop `ArcHitecture`'s **Japanese correction (`lang_guard` / 日本語補正機能)** and **`ControlVector` (`/v1/internal/cvec` / `cvec_enabled` & `cvec_scale`)** must be exposed as first-class controls so batch extraction and training-data synthesis run cleanly, freely, and without Simplified-CN bleed or preachy refusals.

### Branch Baseline & Release Isolation
1. Confirm you are on branch **`feat/v08-ssd-deep-vault`** starting from baseline commit **`518a3f6`** (`git branch --show-current == "feat/v08-ssd-deep-vault"`).
2. **`main` (`e12f8ea`, `tag: v0.7.1`) and `..\dist_public\` are PUBLICLY RELEASED snapshots and MUST remain 100% untouched.** Do NOT modify `main` and do NOT push anything to remote GitHub or Hugging Face.
3. **Laptop SSD Capacity Policy (`Qwen4`-Only Active Focus)**:
   The laptop `C:` NVMe SSD currently has ~`322 GiB` (~17%) free space, and `Qwen4-35B-A3B-UD-IQ4_XS` (`30.5 GB` 2-part GGUF) is already on disk (`%USERPROFILE%\hermes_workspace\models_wave6_poc\gguf\ud_iq4_xs\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`). **Do NOT download, copy, or generate any new multi-GB model files on `C:`.**

### Hard Architectural Invariants (Zero Exceptions)
1. `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`** (Layer-0 microkernel freeze).
2. **`0` extra `pip` packages** in `poc\.venv`.
3. **Zero PII / Zero OS Usernames / Zero Real Private LAN IPv4 Literals / Zero Raw Simplified-CN Characters** in any tracked code, test, recipe, `.aimod`, or report (use `%USERPROFILE%`, `<PRIVATE_LAN_HOST>`, RFC 5737 `198.51.100.10` for mocks, and `\uXXXX` escapes where needed).
4. Existing `runtime/gateway_config.json` SHA-256 must remain unchanged by automated tests, and all **36/36** regression suites (`Stage 1`–`Stage 24`) must remain `100% PASS`.

---

## 1. Root-Cause Diagnosis of Stage-24's `219.1 s` Standalone Turn-1 Latency

In Stage-24 (`518a3f6`), Turn 2 paraphrased crystallized recall achieved **`453.99 ms` TTFT (`34.40 tok/s`, `0.0 MB` Vault RAM)**, proving the crystallization architecture. However, Turn 1 (`local_ssd_mmap` cold extraction on the laptop's `30.5 GB` `Qwen4-35B-A3B-UD-IQ4_XS` GGUF) took **`219.1 s`** (`219,101.45 ms`) due to three root causes verified in `%USERPROFILE%\hermes_workspace\ArcVortex\runtime\llama_cpp\b13023\vulkan\llama-server.exe --help` and `poc/poc_a_router/ssd_deep_vault.py`:

1. **Root Cause 1 — Default Weight Repacking (`--repack` enabled by default in `llama.cpp` b13023)**:
   Without **`--no-repack` (`-nr`)**, `llama-server.exe` eagerly reads and repacks CPU tensor blocks across the entire `30.5 GB` GGUF into private heap memory at startup, defeating lazy OS `mmap` paging and thrashing heavily against the `12,288 MB` Working Set clamp before generating token 1.
2. **Root Cause 2 — `-ngl 0` Pure-CPU Execution & Fixed `12 GB` Cap During Non-Game `desktop_boost`**:
   `b13023` natively supports **`-cmoe` (`--cpu-moe`)**, **`-fa on` (`--flash-attn on`)**, and **`-rea off` (`--reasoning off`)**.
   With **`-ngl 99 --cpu-moe -fa on --no-repack`**, only the small shared dense backbone (Attention / Gated DeltaNet / Router / Norms, ~`2.5–3.5 GB`) executes on `Intel Arc 140V` Vulkan iGPU, while all ~`27 GB` of Sparse MoE expert tensors stay in zero-copy read-only CPU `mmap` (paging only the `3.0B` active parameters per token). Combined with dynamic physical-RAM-headroom Working Set sizing in non-game `desktop_boost` (up to `20,480 MB` while preserving `>= 3,584 MB` free physical RAM), startup + prefill + extraction thrashing drops dramatically — while `game_safe_coexist` keeps strict `-ngl 0 --no-repack`, `3,584 MB` hard clamp, and `0.0 s` TTL.
3. **Root Cause 3 — Verbose Extraction Schema & Uncapped Reasoning Overhead**:
   Passing `-rea off` + `--reasoning-budget 0` on factual lookup turns and tightening the Deep Vault JSON extraction schema (`max_tokens = 360`) cuts generation decode tokens roughly in half without losing symbol, hex, or numeric precision.

---

## 2. Step-by-Step Implementation Tracks

### Track 24.1-A: Standalone Laptop `engram-kernel-ai` + Local SSD `Qwen4` (`local_ssd_mmap`) Turbo Acceleration (`poc/poc_a_router/ssd_deep_vault.py`, `vault_crystallizer.py`, `ek_daemon.py`, `ek_gui.pyw`, `ui_i18n.py`)

1. **Strict Standalone `auto` Mode Isolation (Never Silently Offload to LAN!)**:
   - In `SSDDeepVaultManager`, `vault_mode="auto"` (the default) **MUST resolve exclusively to `local_ssd_mmap`** when a local GGUF + `llama-server` binary exist (otherwise `"disabled"`).
   - **NEVER** route `vault_mode="auto"` to `lan_architecture_oracle`, and **NEVER** auto-import `gateway_config.json` `upstream_url` into `auto` mode!
   - `lan_architecture_oracle` is permitted **ONLY** when the user explicitly configures `vault_mode="lan_architecture_oracle"` AND explicitly sets `oracle_url` (and even then, `LOCAL_STRICT` queries MUST reject any non-RFC1918/non-loopback URL, and if `lan_architecture_oracle` fails while local SSD `Qwen4` is configured, it may optionally fall back to `local_ssd_mmap` rather than crashing).
2. **Extend `b13023` Binary Capability Probe (`_detect_llama_server_capabilities_locked`)**:
   - Parse `llama-server.exe --help` once per binary path (cached in memory) to detect:
     - `--load-mode` (`--load-mode mmap` vs `--mmap`)
     - `--no-repack` (`-nr`)
     - `--cpu-moe` (`-cmoe`) and `--n-cpu-moe` (`-ncmoe`)
     - `--flash-attn` (`-fa on` vs boolean `--flash-attn`)
     - `--reasoning` (`-rea off` / `on`) and `--reasoning-budget`
     - `--threads` (`-t`), `--threads-batch` (`-tb`), `--ubatch-size` (`-ub`)
     - `--control-vector` and `--control-vector-scaled`
3. **Upgrade `build_local_launch_spec()` for Standalone `Qwen4-35B-A3B`**:
   - **Always emit `--no-repack` (when supported) alongside `--load-mode mmap` / `--mmap` and `--no-warmup`**:
     Guarantees true zero-copy lazy OS `mmap` paging (`0 B` SSD write wear, minimal Private Bytes, no `30.5 GB` startup heap repack).
   - **Fast Factual Extraction Reasoning Policy**:
     - Default `VaultConfig.reasoning_effort` for factual extraction to `"off"` (auto-escalating to `"low"` or `"high"` only when `_needs_high_reasoning(query)` triggers on multi-hop algorithmic/proof queries or when explicitly overridden).
     - When `eff_reason == "off"`, pass **`-rea off`** (when supported) + **`--reasoning-budget 0`** so `Qwen4` emits structured JSON immediately with zero `<think>` token latency.
   - **Lunar Lake (`Core Ultra 7 258V`) Thread & Batch Defaults**:
     - Default `-t` (decode threads) to `min(6, max(2, (os.cpu_count() or 8) - 2))` and `-tb` (prefill batch threads) to `min(8, os.cpu_count() or 8)` with `-ub 512`.
   - **Optional Local ControlVector Hook (`VaultConfig.control_vector_path` / `control_vector_scale`)**:
     - If `control_vector_path` is explicitly configured and exists on disk, append `--control-vector-scaled <path> <scale>` (or `--control-vector <path>` when `scale == 1.0`), validated for safe path hygiene. Default `None` (`0` overhead).
   - **Operating Profile Accelerator & Working Set Policy**:
     - **`desktop_boost` (no 3D game running)**:
       - Add `desktop_accel_mode: str = "hybrid_cmoe"` (`"hybrid_cmoe"` | `"cpu_only"` | `"full_gpu"`).
       - In `"hybrid_cmoe"` (default when `--cpu-moe` is supported): pass **`-ngl 99 --cpu-moe -fa on`** so `Intel Arc 140V` Vulkan accelerates the ~3 GB shared dense Attention/GDN/Router layers while all MoE experts remain in zero-copy CPU `mmap`.
       - **Automatic Safe Fallback**: If `llama-server.exe` fails startup or health check in `"hybrid_cmoe"` (e.g., driver/device mismatch), automatically retry once with `"cpu_only"` (`-ngl 0 --no-repack`) and cache the working accelerator mode for subsequent wakeups.
       - **Dynamic Physical-RAM Headroom Working Set Ceiling**:
         Query Win32 `GlobalMemoryStatusEx()` (`ullAvailPhys`, `ullTotalPhys`). When `max_working_set_mb` is not manually pinned, compute `clamp(avail_phys_mb - 3584, 12288, 20480)` on `>= 28 GB` hosts so `mmap` pages aren't prematurely evicted during Turn-1 prefill while always preserving `>= 3.5 GiB` free physical RAM for Windows & the NPU daemon. Keep `idle_ttl_sec = 45.0` (returning to **`0.0 MB`** on idle or explicit `evict()`).
     - **`game_safe_coexist` (auto-engaged via `AutoGameWatcher` when a 3D game runs, or manually selected)**:
       - Strictly enforce **`-ngl 0 --no-repack -rea off -t 4`** (`0%` iGPU / Arc 140V contention), `BELOW_NORMAL_PRIORITY_CLASS`, hard Working Set clamp **`3,584 MB` (`QUOTA_LIMITS_HARDWS_MAX_ENABLE`)**, and **`idle_ttl_sec = 0.0`** (immediate process termination back to **`0.0 MB`** the instant `.aimod` crystallization finishes).
4. **Compact High-Density Extraction Schema (`vault_crystallizer.py` & `ssd_deep_vault.py`)**:
   - Tighten the Deep Vault extraction system prompt and cap default extraction `max_tokens` to `360` (`320–420` range) so `Qwen4` produces concise, high-density JSON (`topic_slug`, `topic_title`, `answer_points`, and `2` dense `knowledge_chunks` preserving all exact hex literals, identifiers, version numbers, and units) with zero conversational fluff.
5. **Daemon Status & Native GUI Polish (`ek_daemon.py`, `ek_gui.pyw`, `ui_i18n.py`)**:
   - Expose `desktop_accel_mode`, `effective_working_set_cap_mb`, `no_repack_active`, and `standalone_local_only` (`True` in `auto` / `local_ssd_mmap`) in `GET /v1/vault/status`, and reflect the accelerator mode (`hybrid_cmoe` / `cpu_only`) cleanly in `ek_gui.pyw` with symmetric `ja`/`en` `ui_i18n.py` keys (`0` Simplified-CN characters).

---

### Track 24.1-B: Desktop `ArcHitecture` (`X`/`F` Profile + Japanese Correction + ControlVector) High-Speed Batch Knowledge Extractor & `.aimod` Forging Pipeline (`poc/scripts/forge_aimod_via_architecture.py` & `poc/scripts/mod_studio.py`)

Build a dedicated, production-grade batch extraction & `.aimod` forging tool `poc/scripts/forge_aimod_via_architecture.py` AND wire it as an optional teacher/extractor backend (`--teacher-backend architecture-lan`) in `poc/scripts/mod_studio.py`:

1. **Endpoint Discovery & Zero-PII Redaction**:
   - Resolve Desktop `ArcHitecture` API URL (`:8080`) from `--architecture-url`, environment variable `EK_ARCHITECTURE_URL`, or `runtime/gateway_config.json` (`upstream_url`), deriving the sibling Cockpit `pc-monitor` URL (`:8091` on the same host, or `--cockpit-url`) when needed.
   - **Strict Zero-PII Rule**: Redact all RFC1918 private LAN IPv4 addresses to `<PRIVATE_LAN_HOST>` across every log line, recipe metadata field, manifest provenance string, and report! Never write a real LAN IP or OS username into any `.aimod`, `.json`, `.jsonl`, or `.md` artifact.
2. **Profile Detection & Safe `X` (`3.8-FN`) ⇄ `F` (`Qwen4`) Switching with Mandatory `finally:` Restore**:
   - Probe `GET <api>/health` and `GET <api>/v1/models` (and Cockpit `GET <cockpit>/api/status` or profile endpoints if `:8091` is reachable — inspect `%USERPROFILE%\hermes_workspace\ArcHitecture` / `mod_studio.py` / `b70_xpu_offload.py` conventions first so exact live routes are honored).
   - Support `--teacher-profile {current, qwen3_8_fn, qwen4_f}` (default `current`, which uses Desktop's active profile such as its usual `3.8-FN` profile without disrupting ongoing Desktop work):
     - **`--teacher-profile qwen4_f` (Explicit `Qwen4` Teacher Mode -> Requires `F` Profile)**:
       - Check whether `:8080` is already running the **`F` profile (`architec-q4` / `Qwen4-35B-A3B`)**.
       - If `:8080` is currently on `X` / `H` / `N` (`3.8-FN` or `DS4`) instead of `F`:
         - When `--auto-switch-profile` is passed and Cockpit (`:8091`) supports profile switching: record `original_profile`, switch Desktop `ArcHitecture` to **`F` profile**, wait until `GET :8080/health` returns `status == "ok"` with `Qwen4` active, execute the parallel batch job, and **unconditionally switch back to `original_profile` inside a `try ... finally:` block** (verifying `/health == 200` after restore)!
         - When `--auto-switch-profile` is NOT passed (safe non-intrusive default): abort cleanly before sending `Qwen4`-tagged requests with a clear bilingual guidance message instructing the user either to switch Desktop `ArcHitecture` to **`F` profile** or pass `--auto-switch-profile`.
3. **First-Class Japanese Correction (`lang_guard` / 日本語補正機能) & `ControlVector` Orchestration**:
   - **Japanese Correction (`--ja-correction {auto, on, off}`, default `auto`)**:
     - Pass `ArcHitecture`-compatible Japanese language guard / correction controls (`lang_guard: "auto"` / `"on"` in request extra parameters or server toggle when supported, safely ignored if an endpoint uses standard OpenAI schema) AND enforce system-level natural Japanese constraints + post-generation `CJKPurityGate` (`cjk_purity_gate.py`, `0` Simplified-CN characters, automatic retry/purification on any bleed).
   - **`ControlVector` Support (`--cvec-mode {auto, off, creative, custom}` & `--cvec-scale FLOAT`)**:
     - Inspect/configure `ArcHitecture`'s `/v1/internal/cvec` endpoint (recording prior server CVec state before batch start and **restoring prior CVec state in `finally:`** whenever modified!) as well as per-request `cvec_enabled` / `cvec_scale` payload fields:
       - `off`: forces `cvec_enabled=False` (`scale=0.0`) for strict 0-ULP technical specs, hex tables, and API reference cartridges.
       - `creative` / `custom`: enables `ControlVector` (`cvec_enabled=True`, default `scale=1.0` or user `--cvec-scale`) so persona voice mods, fictional lore cartridges, and expressive dialogue SFT pairs are generated freely without stiff template tone or over-refusal.
       - `auto` (default): dynamically uses `cvec_enabled=False` for `slot_role="domain"` factual/API chunks and `cvec_enabled=True` for `slot_role="base_lang"` / persona / dialogue / creative seed synthesis!
4. **High-Throughput Parallel Batch Forging -> Verified Pure-Data `.aimod` & Mod Studio Recipe Output**:
   - Accept input via `--topics-file` (JSON/YAML/Markdown/text list of topics or source docs) or `--seed-query` + `--expand-count N`, with `--concurrency 1..4` (leveraging `ArcHitecture-F`'s `209 tok/s` 4-slot parallel throughput or `3.8-FN`'s `84–101 tok/s` 252K context).
   - Support two clean output targets in one command:
     1. **Ready-to-Mount Pure-Data `.aimod` Cartridge (`--out-aimod runtime/mods_shelf/<slug>.aimod`)**:
        Compiles extracted & CJK-purified chunks via `compile_aimod_fast` (`memory/knowledge.egm` 64B header + 264B slots + `memory/search.db` INT8 256-dim vectors + `manifest.json`) and passes both `AimodLoader.verify_pure_data_safety()` and `mod_studio.verify_studio_pure_data_strict()`.
     2. **Mod Studio Recipe & SFT Distillation Corpus (`--out-recipe` / `mod_studio.py --teacher-backend architecture-lan`)**:
        Emits a zero-PII `mod_studio.py`-compatible JSON recipe (`seed_examples` + `knowledge_chunks` + `contrastive_pairs`) so `mod_studio.py` can immediately forge dual-core (`qwen3-1.7b-52k` 28L + `ek-1.16b-52k` 24L) Sidecar LoRA + `persona_cvec.safetensors` cartridges!
   - Include `--self-check` on `poc/scripts/forge_aimod_via_architecture.py` using a local ephemeral loopback `ThreadingHTTPServer` mock of `ArcHitecture` (`:8080/health`, `/v1/models`, `/v1/internal/cvec`, `/v1/chat/completions`, plus mock Cockpit `:8091` `X -> F -> X` switch & `finally:` restore even on simulated mid-batch exception!) so CI verifies every branch deterministically in `< 5 s` with zero LAN dependency.

---

### Track 24.1-C: Regression Suite #36 Update, Live Standalone `Qwen4` Hardware A/B Benchmark & Audit Report

1. **Update `poc/poc_a_router/run_stage24_ssd_deep_vault.py --self-check` (Keep runtime `< 25 s`)**:
   - Assert `vault_mode="auto"` resolves strictly to **`local_ssd_mmap`** and makes **`0` HTTP calls** to any LAN `oracle_url` even if one is configured!
   - Assert `build_local_launch_spec()` emits `--no-repack`, `-ngl 99 --cpu-moe -fa on`, `-rea off --reasoning-budget 0` in `desktop_boost` (`hybrid_cmoe`), automatically falls back to `cpu_only` (`-ngl 0 --no-repack`) if GPU startup fails, and strictly enforces `-ngl 0 --no-repack` + `3,584 MB` hard Working Set clamp + `idle_ttl_sec = 0.0` in `game_safe_coexist`.
   - Invoke `forge_aimod_via_architecture.py --self-check` (or import its test runner) to verify:
     - `X (3.8-FN)` profile guard when `--teacher-profile qwen4_f` is requested without `--auto-switch-profile`,
     - Automatic `X -> F (Qwen4) -> X` Cockpit switch and guaranteed `finally:` restore on both success and exception,
     - `ja_correction` + `CJKPurityGate` (`0` Simplified-CN) + `ControlVector` toggle/restore,
     - Mounted `.aimod` cartridge pure-data security pass & live L2 retrieval hit.
2. **Real Hardware Standalone `Qwen4-35B-A3B` A/B Benchmark (`06_reports/25_stage24_1_standalone_qwen4_turbo_and_batch_forge_audit.md`)**:
   - On the live Intel Core Ultra 7 258V laptop (`Intel(R) AI Boost` NPU with `ja_conversation.aimod` active + local NVMe SSD `Qwen4-35B-A3B-UD-IQ4_XS` `30.5 GB` + Vulkan `llama-server.exe` build 13023, using an isolated temp overlay so production `gateway_config.json` and `99_user_crystallized.aimod` remain untouched):
     - **Standalone Turn 1 (Unseen Technical Query, `vault_mode="auto"` -> `local_ssd_mmap`, `0` LAN usage)**:
       Measure cold worker startup `ms`, `Qwen4` extraction `ms`, NPU 52K Gate-1 re-voice `ms` & `tok/s`, total Turn-1 wall `ms`, and **exact speedup ratio vs Stage-24's `219,101.45 ms` (`230,815.8 ms` total)**! Record peak Working Set `MB` & Private `MB`, verify `0` Simplified-CN characters, and confirm immediate `evict()` back to **`0.0 MB` (`asleep_0mb`)**. (If `hybrid_cmoe` and `cpu_only --no-repack` differ in speed/memory on Lunar Lake UMA, benchmark both and lock the faster stable mode as the default!).
     - **Standalone Turn 2 (Paraphrased Query, Deep Vault `0.0 MB` Asleep)**:
       Verify In-Graph Triage Head `<|ek_ans_grounded|>` `CRYSTALLIZED_HIT` (`~450 ms` TTFT, `> 30 tok/s`, `0` Deep Vault wakeups, `0.0 MB` Vault RAM, `0` Simplified-CN).
     - **Batch Forging Pipeline Verification**:
       Record `forge_aimod_via_architecture.py --self-check` results (and if Desktop `:8080` is currently reachable on LAN without disrupting active work, optionally run a 1-topic read-only `--teacher-profile current` smoke extraction into a temp `.aimod` and verify laptop NPU recall; if Desktop is asleep/busy, document the loopback mock verification cleanly).
   - Run full 36/36 regression verification, zero-PII / zero-username / zero-LAN-IP / zero-Simplified-CN scan across all tracked & new files, confirm `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`**, and leave `feat/v08-ssd-deep-vault` ready for review (do NOT touch `main` and do NOT push to remote).
