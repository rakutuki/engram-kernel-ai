# Stage-24 (`v0.8-alpha1`) Antigravity Implementation Prompt: SSD Deep Vault (On-Demand Read-Only `mmap` Sparse MoE Oracle + Win32 Hard RAM Clamp + Anti-Qwenese 52K Sanitizer + Multi-Chunk `.aimod` Auto-Crystallizer)

## 0. Role, Branch Discipline & Non-Negotiable Hard Invariants

You are **Antigravity**, lead systems & hardware engineer working on `engram-kernel-ai` (`%USERPROFILE%\hermes_workspace\engram-kernel-ai`) on an Intel Core Ultra 7 258V (Lunar Lake, 32 GB LPDDR5X UMA, 48 TOPS Intel AI Boost NPU, Intel Arc 140V iGPU, PCIe Gen4 NVMe SSD).

### MANDATORY STEP 0 — Git Branch Isolation (Protect `v0.7.1` Release on `main`)

1. Before editing or creating any file, inspect `git status` and `git branch --show-current`.
2. **`main` (`tag: v0.7.1`) and `..\dist_public\` are STRICTLY FROZEN release snapshots.** Do NOT commit to `main`, do NOT move tag `v0.7.1`, and do NOT push anything to GitHub or Hugging Face.
3. Confirm you are on the dedicated feature branch created from `v0.7.1` (if not, switch to it):
   ```powershell
   git checkout feat/v08-ssd-deep-vault
   ```

### Hard Architectural Invariants (Zero Exceptions)

1. **Layer-0 Microkernel Freeze (`0 bytes` diff)**:
   `git diff v0.2.0 -- poc/ek_core/` MUST remain **`0 bytes`**. Implement all Stage-24 logic strictly in outer-shell modules under `poc/poc_a_router/` and `poc/scripts/`.
2. **Zero Extra `pip` Dependencies**:
   Do NOT `pip install` any new package into `poc\.venv`. Use Python 3 stdlib (`ctypes`, `urllib.request`, `subprocess`, `threading`, `sqlite3`, `json`, `re`, `tempfile`) plus already-installed `poc\.venv` packages and external GGUF runtime (`llama-server.exe` / OpenAI-compatible HTTP endpoint).
3. **Zero PII, Zero Hardcoded Usernames/LAN IPs & Zero Simplified-CN Literals in Repo**:
   Never hardcode OS usernames, real private LAN IPv4 addresses, or tokens in any tracked source file, test, or report (use environment variables, `%USERPROFILE%`, or gitignored `runtime/gateway_config.json`). In Python source and tests, represent Simplified-CN-exclusive test codepoints strictly via `\uXXXX` hex escapes so all tracked files pass `Stage-21` zero-PII & CJK purity gates (`0` hits).
4. **Non-Destructive Config & Full Backward Compatibility**:
   Keep `SSD Deep Vault` opt-in / safely degraded when no GGUF or Vault endpoint is configured, never clobber existing `runtime/gateway_config.json`, and keep all existing suites (`Stage-1` through `Stage-23`, 35/35) `100% PASS`.

## 1. Architectural Goal of Stage-24 ("SSD Deep Vault")

Keep `engram-kernel-ai`'s everyday resident footprint (`< 2.0 GB` NPU Working Set, `30–44 tok/s`, `~0.5 s` response, `0%` 3D-GPU load) completely intact while unlocking **35B–120B class open-weight Sparse MoE models stored on NVMe SSD (or Desktop `ArcHitecture` host) as a `0 MB`-idle on-demand knowledge vault**:

1. **90% Everyday Queries -> Pure NPU (`0 MB` extra RAM)**: Answered in `~0.5 s` by the 1.52B/1.16B NPU core + mounted/recalled `.aimod` cartridges while the Deep Vault worker is completely asleep (`0` processes, `0.0 MB` RAM).
2. **Unknown / Hard Queries -> 1-Token Triage Wakeup**: When `In-Graph Triage Head` detects `SEARCHED_EMPTY`, missing domain specifications, or complex reasoning beyond mounted `.aimod` cartridges, `HostRouterFSM` delegates 1-hop (`LOCAL_STRICT` safe!) to `SSDDeepVaultManager`.
3. **Read-Only `mmap` + Win32 Hard RAM Clamp**: Wakes a Sparse MoE GGUF model (primary Step-1 target: **`Qwen4-35B-A3B`**, `UD-IQ4_XS` / `Q4_K_M` / `UD-Q4_K_XL` / `UD-IQ3_S`, 35B total / 3.0B active per token; also preset-compatible with **`Qwen3.8-Flash-Next` (`Qwen3.8-FN`, 125B MoE + 51B N-gram lookup / 6B active)** as the high-capacity SSD Vault tier, plus **`Gemma 4 26B-A4B`** and **`Nemotron-3-Nano-30B-A3B`**) with `--mmap` (100% Read-Only on model weights = **`0 bytes` SSD TBW wear on reads**) and OS-enforced Working Set limits.
4. **Anti-Qwenese Two-Gate Shield**: Blocks raw `Qwen4` prose passthrough and purifies any Simplified-CN / Chinese-calque phrasing through a zero-tolerance CJK Purity Gate + NPU 52K Japanese normalizer BEFORE speaking or crystallizing.
5. **Multi-Chunk `.aimod` Auto-Crystallization + `0.0 MB` Eviction**: Compiles extracted concepts, definitions, and concrete facts into multi-chunk L1/L2 `.aimod` memory (`< 80 ms`) and evicts the MoE worker back to **`0.0 MB` RAM** after idle TTL (`0 s` immediate eviction during 3D gaming!). When a **paraphrased** question on the same topic arrives next, the NPU answers directly in `~0.5 s` with **`0` Deep Vault wakeups**.

## 2. Step-by-Step Implementation Tracks

### Track 24-A: `Qwen4` Asset Discovery & `SSDDeepVaultManager` (`poc/poc_a_router/ssd_deep_vault.py`)

1. **Inspect Existing `Qwen4` Setup First**:
   - The owner already acquired a `Qwen4` model for `ArcHitecture` on the Desktop / workspace environment. Before hardcoding assumptions, inspect local drives, `ArcHitecture*` workspace/config references, `llama-server.exe` binaries, and gitignored `runtime/gateway_config.json` (`upstream_url`) to locate available `Qwen4` (`Qwen4-35B-A3B` or `Qwen3.6-35B-A3B`) GGUF files and/or active `ArcHitecture` server endpoints.
2. **Dual-Backend Pluggable `SSDDeepVaultManager` (`local_ssd_mmap` + `lan_architecture_oracle`)**:
   - **Preset Catalog (`VAULT_MODEL_PRESETS`)**:
     - `qwen4_35b_a3b` (Primary Step-1 default: `Qwen4-35B-A3B` / `Qwen3.6-35B-A3B`, 35B total / 3B active, Apache-2.0, supports `reasoning_effort` `off|low|high`)
     - `qwen3_8_flash_next` (Extreme SSD Vault preset: `Qwen3.8-Flash-Next` / `Qwen3.8-FN`, 125B ultra-sparse MoE [512 experts, 10+1 active = 6B active] + 51B N-gram `mmap`-friendly lookup table, Gated DeltaNet + Qwen Sparse Attention)
     - `gemma4_26b_a4b` (Compact 16 GB PC preset: `Gemma-4-26B-A4B`, 25.2B total / 3.8B active, Apache-2.0, ~10–14 GB GGUF)
     - `nemotron3_nano_30b_a3b` (Long-context Mamba-MoE preset: `Nemotron-3-Nano-30B-A3B`, 30B total / 3B active)
   - **Mode 1 — `local_ssd_mmap` (On-Demand Local `llama-server.exe` Subprocess)**:
     - Bind strictly to loopback `127.0.0.1:18089` (configurable; NEVER bind `0.0.0.0`, and NEVER collide with `:8080`, `:18080`, or `:18090`).
     - Launch flags: `--mmap` (Read-Only OS paging), `--no-warmup`, `-c 4096`, `-np 1`, `--reasoning-budget` / `reasoning_effort` (`low` or `0` for fast factual lookup; `high` only when query requests deep multi-step design/debugging).
     - **Win32 Job Object + Hard Working Set Clamp (`ctypes.windll.kernel32` / `psapi`)**:
       - Attach the spawned process to a Win32 Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` (`0x2000`) so orphan processes are physically impossible even if the parent crashes.
       - Apply `SetProcessWorkingSetSizeEx(hProcess, min_ws, max_ws, flags)` (`QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x00000004`; fall back cleanly to soft Working Set trim `EmptyWorkingSet` + warning flag if Windows denies hard quota without admin privileges, and track real `WorkingSetSize` / `PeakWorkingSetSize` / `PrivateUsage` via `K32GetProcessMemoryInfo`).
     - **Two Automatic Operating Profiles (Integrated with `AutoGameWatcher`)**:
       - `desktop_boost` (no 3D game detected): `max_working_set_mb = 12288` (default on >=28 GB RAM; `4608` on <=16 GB RAM), `idle_ttl_sec = 45.0` (keeps OS Standby Page Cache warm for multi-turn follow-ups, then terminates child PID -> **`0.0 MB` Private RAM**).
       - `game_safe_coexist` (auto-selected whenever `AutoGameWatcher.auto_switched_active` or game process detected, or manually selected): forces **`-ngl 0` (CPU-only, `0%` Arc 140V iGPU / VRAM impact)**, `BELOW_NORMAL_PRIORITY_CLASS` (`0x00004000`), `max_working_set_mb = 3584` (`3.5 GB` hard clamp), and **`idle_ttl_sec = 0.0`** (terminates worker immediately after crystallizing the turn -> **`0.0 MB` Private RAM**!).
   - **Mode 2 — `lan_architecture_oracle` (Desktop `ArcHitecture` `Qwen4` Endpoint Bridge)**:
     - When `vault_mode == "lan_architecture_oracle"` (or `"auto"` when no local GGUF path is configured on laptop SSD but Desktop `ArcHitecture` `Qwen4` endpoint is reachable), queries the `Qwen4` endpoint with the exact same structured knowledge-extraction prompt, passes the output through the exact same **Track 24-B CJK Purity Gate + NPU 52K Re-voicing** and **Track 24-C Multi-Chunk `.aimod` Crystallizer**, so once answered, the laptop's NPU (`:18080`) retains the `.aimod` locally and answers offline in `~0.5 s` forever after!

### Track 24-B: Anti-Qwenese Two-Gate Shield (`poc/poc_a_router/cjk_purity_gate.py` & `host_fsm.py`)

Close BOTH Qwenese leak paths completely:

1. **Gate 1 — Force NPU 52K Persona Re-Voicing on Deep Vault Turns (`host_fsm.py`)**:
   - In `HostRouterFSM._execute_single_hop_delegation()`, even if `self.direct_delegate` (`gateway_config.json` `"direct_delegate": true`) is enabled for general coding/passthrough workers, **NEVER bypass `self.core.synthesize_with_persona()` when the matched worker is `local.ssd.deep_vault` (or carries tag `"requires_npu_revoice"` / `"deep_vault"`)** unless the user explicitly requested a raw JSON/code artifact (`PASSTHROUGH_ARTIFACT`).
   - This guarantees the user and `reverie-core`'s 50 Hz WinRT TTS always hear `engram-kernel-ai`'s 52K-vocabulary NPU voice (`ja_conversation.aimod` Japanese LoRA in Japanese mode, or `en_conversation.aimod` in English mode).

2. **Gate 2 — Pre-Crystallization Simplified-CN & Qwenese Purifier (`cjk_purity_gate.py`)**:
   - Build a fast `< 0.5 ms` `audit_cjk_purity(text: str, target_lang: str = "ja") -> CJKPurityReport` reusing and expanding the Simplified-CN-exclusive codepoint detector from `poc/poc_a_router/ui_i18n.py` (all codepoints defined strictly via `\uXXXX` escapes — zero raw Simplified-CN characters in `.py` files!) plus common Chinese-only function-word sequences (`\u8fd9\u4e2a`, `\u4e3a\u4e86`, `\u5185\u5b58`, `\u7ebf\u7a0b`, `\u901a\u8fc7`, `\u5e76\u4e14`, `\u6211\u4eec`, etc.) while whitelisting valid JIS X 0208 / Joyo Japanese Kanji and code blocks.
   - **Automatic NPU 52K Normalization Pass**:
     - If `audit_cjk_purity()` detects `simplified_cn_hits > 0` (or raw Chinese prose leak) in any Deep Vault response or candidate crystallization chunk:
       1. Pass the tainted text through a bounded NPU 52K rewrite call (`normalize_to_clean_japanese_facts`) instructing the 52K NPU core (which physically lacks pruned Chinese tokens!) to rewrite into clean, concise Japanese factual prose while **preserving 100% of ASCII symbols, numbers, version strings, units, and `<LOCAL_PATH_n>` / `<REDACTED_SECRET_n>` placeholders verbatim**.
       2. Verify invariant preservation (all original numbers & ASCII technical tokens >= 3 chars still present) AND re-run `audit_cjk_purity()`.
       3. **Zero-Contagion Hard Block**: If `simplified_cn_hits > 0` still remains after normalization (or if NPU backend is unavailable during a pure unit mock without normalizer), **`VerificationGate` MUST reject disk crystallization (`0 bytes` written to `99_user_crystallized.aimod`)** so polluted CJK tokens can NEVER enter L2 `docs.db` or `.egm`!

### Track 24-C: Structured Multi-Chunk `.aimod` Crystallizer v2 & Vault Management API (`poc/poc_a_router/vault_crystallizer.py`, `ek_daemon.py`, `ek_gui.pyw`, `ui_i18n.py`)

1. **Multi-Chunk Generalizable Crystallization (`vault_crystallizer.py`)**:
   - Instead of storing only a brittle 1-line Q->A string that fails when the user paraphrases the question, prompt `SSDDeepVaultManager` to extract a structured payload:
     - `answer_points`: 2–4 crisp factual bullets answering the immediate question.
     - `topic_slug` & `topic_title`: normalized topic identifier (e.g., `graphics_pbr_ggx`, `rust_pin_unpin`).
     - `knowledge_chunks`: 2–3 reusable mini-sections (`heading`, `keywords`, `body_facts`) capturing definitions, mechanisms, and numeric rules/thresholds.
   - After passing `Tier3PIIScrubber` (`0` PII on disk!) and `CJKPurityGate` (`0` Simplified-CN on disk!), store the chunks into `99_user_crystallized.aimod` (`SlimHybridDB` with metadata `origin="ssd_deep_vault"`, `topic_slug`, `teacher_model`, `created_at`, and `priority_boost=1.10` so user-pinned official `.aimod` specs always take precedence if both cover a topic) and refresh L1 `.egm` trigger anchors in `< 80 ms`.
   - Ensure `HostRouterFSM` Step 0c (`99_user_crystallized` recall) matches **paraphrased** follow-up questions on the crystallized topic via FTS5 + 256d INT8 hybrid search so **Turn 2 answers directly on NPU in `~0.5 s` with `0` Deep Vault calls**!

2. **Loopback-Only Vault Endpoints in `ek_daemon.py` (Enforce `403` on non-loopback)**:
   - `GET /v1/vault/status`: returns `enabled`, `vault_mode` (`local_ssd_mmap` / `lan_architecture_oracle` / `disabled`), `state` (`asleep_0mb` / `starting` / `ready_warm` / `querying`), `active_preset`, `model_path_configured` (boolean + basename only, scrub full user home path in public-facing status if needed or mask `<USER_HOME>`), `profile` (`desktop_boost` / `game_safe_coexist`), `worker_pid`, `worker_working_set_mb` (`0.0` when asleep!), `max_working_set_mb`, `idle_ttl_sec`, `queries_served`, `chunks_crystallized`, `cjk_sanitizations_applied`, `cjk_blocks`, and `last_extract_ms`.
   - `POST /v1/vault/config`: live update of `enabled`, `vault_mode`, `preset`, `model_path`, `oracle_url`, `profile`, `max_working_set_mb`, `idle_ttl_sec`, `reasoning_effort`.
   - `POST /v1/vault/evict`: immediately terminates any warm `local_ssd_mmap` worker and returns verified `worker_working_set_mb: 0.0`.
   - `POST /v1/vault/topics` (`GET` list of crystallized `topic_slug` entries with chunk counts & previews), `POST /v1/vault/forget` (delete chunks by `topic_slug` or `chunk_id` to cure any hallucination in 1 click!), and `POST /v1/vault/export_aimod` (compile selected `topic_slug` chunks from `99_user_crystallized` into a standalone pure-data `runtime/mods_shelf/vault_<topic_slug>.aimod` verified by `AimodLoader.verify_pure_data_safety()`!).
   - Also expose a concise `deep_vault` summary block inside `GET /v1/status` (and emit `hud_event_bus` event `vault_lookup_started` / `vault_crystallized` so `reverie-core` can voice *"書庫から調べて記憶カートリッジにまとめておいたよ！"* in future `v0.4` pairing!).

3. **Lightweight Native Desktop GUI Integration (`ek_gui.pyw` & `ui_i18n.py`)**:
   - Add bilingual (`ja` / `en` 100% key parity, `0` Simplified-CN hits!) Deep Vault status & quick controls to `ek_gui.pyw` (e.g., compact Deep Vault panel/tab showing `待機中 (0 MB)` / `Sleeping (0 MB)`, profile badge `Desktop Boost` / `Game-Safe 3.5GB`, `[今すぐメモリ解放 (0 MB)]` / `[Evict to 0 MB]`, and crystallized topic list with `[.aimod 書き出し]` / `[忘れる (削除)]`), keeping `ek_gui.pyw` Private RAM strictly `< 45 MB` while open and `0 MB` when closed!

### Track 24-D: Deterministic Suite #36 (`poc/poc_a_router/run_stage24_ssd_deep_vault.py`) & Hardware Audit

Create `poc/poc_a_router/run_stage24_ssd_deep_vault.py` supporting `--self-check` (`< 25 s`, exit code `0` on `5/5 PASS`):

1. **Check 1 — On-Demand Lifecycle, Win32 Job Object & Hard Working Set Clamp (`0.0 MB` Idle -> Wake -> `0.0 MB` Evict)**:
   - Verify `SSDDeepVaultManager` starts at `0.0 MB` (`worker_pid is None`), spawns a controlled local mock/worker subprocess under Win32 Job Object + `SetProcessWorkingSetSizeEx`, enforces `game_safe_coexist` (`-ngl 0`, `BELOW_NORMAL_PRIORITY_CLASS`, `3584 MB` cap, `idle_ttl_sec=0.0`) when `AutoGameWatcher` reports an active 3D game, and returns to `0.0 MB` & `0` lingering PIDs after eviction/TTL.
2. **Check 2 — Anti-Qwenese Two-Gate Shield (`direct_delegate` Override + CJK Purity Gate)**:
   - Feed a synthetic Deep Vault response containing Simplified-CN exclusive codepoints (constructed via `\u8fd9\u4e2a\u5185\u5b58\u7ebf\u7a0b` escapes) + exact technical constants (`0x7F4A`, `16384`, `vkCmdPipelineBarrier2`).
   - Verify Gate 1 forces `synthesize_with_persona` even when `direct_delegate=True`.
   - Verify Gate 2 detects `simplified_cn_hits > 0`, normalizes to pure Japanese (`simplified_cn_hits == 0`) while preserving `100%` of technical constants, and hard-blocks disk persistence (`0` chunks written) if an unrecoverable Simplified-CN token remains.
3. **Check 3 — Multi-Chunk Auto-Crystallization, Paraphrase NPU Recall, Forget & `.aimod` Export**:
   - Turn 1: Query an unmounted specialized topic -> verify Triage routes to Deep Vault (`vault_calls == 1`) and crystallizes `>= 2` structured chunks into isolated temp overlay DB (`0` PII, `0` Simplified-CN).
   - Turn 2: Ask a **paraphrased** question on the exact same topic -> verify L2 recall hits directly on NPU/local core with **`vault_calls == 1` (zero additional Vault calls!)**, then test `/v1/vault/export_aimod` (`AimodLoader.verify_pure_data_safety()` PASS) and `/v1/vault/forget` (clean removal).
4. **Check 4 — Loopback `403` Security, Native GUI Headless Check & Bilingual `ui_i18n.py` Parity**:
   - Verify non-loopback requests (`198.51.100.25` / `X-Forwarded-For`) to `/v1/vault/*` are rejected with `HTTP 403`.
   - Verify `ui_i18n.py` `ja` / `en` key sets match 100% (`0` Simplified-CN hits) and `ek_gui.pyw --headless-self-test` passes (`< 45 MB` RAM open, `0` lingering processes after close).
5. **Check 5 — Freeze & Regression Gate**:
   - Assert `git branch --show-current == "feat/v08-ssd-deep-vault"` (or non-`main`), `git diff v0.2.0 -- poc/ek_core/` == `0 bytes`, and run `Stage-8`, `Stage-13`, `Stage-21` (code/hygiene checks), and `Stage-23` self-checks.

### Real Hardware Benchmark & Audit Report (`06_reports/24_stage24_ssd_deep_vault_audit.md`)

Run a live benchmark connecting `engram-kernel-ai` (Intel AI Boost NPU, `ja_conversation.aimod` active) with the real **`Qwen4` (`Qwen4-35B-A3B`)** backend discovered in Track 24-A:
1. Measure **Idle state**: confirm `0.0 MB` Deep Vault RAM overhead.
2. Measure **Turn 1 (Unseen Specialized Technical Question)**: record Triage detection latency (`ms`), `Qwen4` extraction latency (`ms`), quantization & mode used, peak worker Working Set (`MB`), CJK Purity result (`0` Simplified-CN chars), and final NPU 52K Japanese response quality.
3. Measure **Turn 2 (Paraphrased Follow-Up on the Crystallized Topic)**: record NPU-only L2 crystallized response latency (`ms`), speedup factor (`Turn 1 ms / Turn 2 ms`), and confirm `0` Deep Vault wakeups after eviction (`worker_working_set_mb == 0.0`).
4. Verify zero PII / zero OS usernames / zero real LAN IPs across `06_reports/24_stage24_ssd_deep_vault_audit.md` and all modified files, leaving `feat/v08-ssd-deep-vault` clean and ready for review (do NOT merge into `main` and do NOT push to remote).
