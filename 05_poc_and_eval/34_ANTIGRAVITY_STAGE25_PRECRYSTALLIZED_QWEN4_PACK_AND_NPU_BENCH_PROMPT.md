# Stage-25 (`v0.8-beta1`) Antigravity Implementation & Live Evaluation Prompt: Pre-Crystallized `Qwen4` Knowledge Cartridge (`Desktop ArcHitecture F` + JP Correction) & Pure-NPU (`0` `llama-server`, `0` LAN) Intelligence Benchmark

## 0. Role, Branch Baseline & Non-Negotiable Hard Invariants

You are **Antigravity**, lead AI systems & evaluation engineer working on `engram-kernel-ai` (`%USERPROFILE%\hermes_workspace\engram-kernel-ai`) on Intel Core Ultra 7 258V (`Intel(R) AI Boost` 48 TOPS NPU, 32 GB LPDDR5X-8533 UMA, Windows 11), paired over private LAN with the Desktop `ArcHitecture` server (`<PRIVATE_LAN_HOST>:8080` API + `<PRIVATE_LAN_HOST>:8091` Cockpit `pc-monitor`).

### Strategic Goal of Stage-25 (Read First!)
Read `05_poc_and_eval\V08_PRECRYSTALLIZED_QWEN4_AIMOD_EVAL_PLAN_JA.md` first.
In Stage-24.1 (`035bd65`), we proved both the emergency on-demand SSD Deep Vault (`llama-server.exe`) and the `forge_aimod_via_architecture.py` batch factory.
Now we pivot to the **main event of `engram-kernel-ai`'s "Modding AI" architecture**:
1. **Do NOT run `llama-server.exe` on the laptop during runtime evaluation (`0` `llama-server` processes, `0.0 MB` Deep Vault RAM)!**
2. Use the **Desktop `ArcHitecture` batch forging pipeline** (`--teacher-profile qwen4_f` = **`F` profile `Qwen4-35B-A3B`** + **`--ja-correction auto`** + mandatory `finally:` restore to Desktop's original profile) to pre-crystallize a substantial **36-topic (~90–110 chunk) pure-data `.aimod` technical knowledge cartridge (`qwen4_tech_core_ja.aimod`)** in 1–2 minutes.
3. Mount `qwen4_tech_core_ja.aimod` onto the laptop's **standalone `Intel(R) AI Boost` NPU runtime (`qwen3-1.7b-52k-triage-v2-int4-ov` + `ja_conversation.aimod`, with BOTH `llama-server` AND LAN delegation strictly DISABLED = 100% offline pure NPU!)** and run a rigorous **24-question Before-vs-After blind benchmark** proving quantitatively how smart a 1.7B NPU assistant becomes just by slotting in a pre-crystallized `Qwen4` `.aimod` cartridge!

### Branch Baseline & Release Isolation
1. Confirm you are on branch **`feat/v08-ssd-deep-vault`** starting from commit **`035bd65`** (`git branch --show-current == "feat/v08-ssd-deep-vault"`).
2. **`main` (`e12f8ea`, `tag: v0.7.1`) and `..\dist_public\` are PUBLICLY RELEASED snapshots and MUST remain 100% untouched.** Do NOT modify `main` and do NOT push anything to remote GitHub or Hugging Face.
3. **Zero New Multi-GB Model Downloads**: Do NOT download or copy any new GGUF/OpenVINO model weights onto `C:`.

### Hard Architectural Invariants (Zero Exceptions)
1. `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`** (Layer-0 microkernel freeze).
2. **`0` extra `pip` packages** in `poc\.venv`.
3. **Zero PII / Zero OS Usernames / Zero Real Private LAN IPv4 Literals / Zero Raw Simplified-CN Characters** in any tracked code, topic spec, recipe, `.aimod`, test, or report (redact all RFC1918 IPs to `<PRIVATE_LAN_HOST>`, user paths to `%USERPROFILE%`, and use `\uXXXX` escapes if needed).
4. Existing `runtime/gateway_config.json` SHA-256 and default pinned mod (`official.lang.ja_conversation`) on live `:18080` must be preserved/restored cleanly after tests, and all existing **36/36** regression suites (`Stage 1`–`Stage 24.1`) plus new **Suite #37 (`Stage 25`)** must pass (`37/37 PASS`).

---

## 1. Step-by-Step Implementation & Live Verification Tracks

### Track 25-A: Harden `poc/scripts/forge_aimod_via_architecture.py` for Multi-Topic Production Batch Forging

1. **Graceful Network Exception Handling in `probe_architecture_server()`**:
   - Currently `_http_json()` catches `urllib.error.HTTPError`, but `urllib.error.URLError` / `TimeoutError` / `ConnectionError` on `/health` or `/v1/models` can propagate uncaught out of `probe_architecture_server()`.
   - Wrap `/health` and `/v1/models` probes in `probe_architecture_server()` so connection timeouts/refusals return `health_ok: False`, `health_code: 0`, and a zero-PII redacted `probe_error` string cleanly without crashing!
2. **Verify Exact Live Cockpit (`:8091` `pc-monitor`) Profile-Switch Compatibility**:
   - Inspect live `<PRIVATE_LAN_HOST>:8080/health`, `<PRIVATE_LAN_HOST>:8080/v1/models`, and `<PRIVATE_LAN_HOST>:8091/api/state` (or `/api/status`, plus local `pc-monitor` client helpers in `%USERPROFILE%\hermes_workspace` if needed — touch `0` bytes outside `engram-kernel-ai`!).
   - Note that Desktop `ArcHitecture` may currently be running `X`, `N`, or `H` (`3.8-FN` / `DS4`) as its active profile (`original_profile`). Ensure `ArchitectureSessionGuard` records the exact live `original_profile` (whether `"x"`, `"n"`, `"h"`, etc.) and `saved_override` (`lang_guard`, `cvec_enabled`, `cvec_scale`), switches to **`"f"` (`Qwen4-35B-A3B` `architec-q4.exe`)**, polls `:8080/health` until `Qwen4` is ready, and **unconditionally restores `original_profile` + `saved_override` in `__exit__` (`finally:`)**!
   - *Safety Check Before Switching*: Before switching Desktop's profile, check that Desktop `:8080` & `:8091` are reachable (retry for up to 20s in case a service restart is completing; if Desktop is powered off/unreachable over LAN, check `b70_xpu_offload.discover_b70_ssh_target()` read-only connectivity once, and if physically powered off/asleep, stop and report clearly rather than fabricating live Desktop numbers!).
3. **Resumable `--checkpoint-jsonl` & Per-Topic Chunk Quality Gate**:
   - Add `--checkpoint-jsonl <path>` to `forge_aimod_via_architecture.py` so each topic's purified extraction (`>= 2` non-empty chunks, `0` Simplified-CN characters via `CJKPurityGate`, `0` PII/LAN-IPs) is appended atomically, allowing instant resume if any single topic times out or retries.
   - Extend `forge_aimod_via_architecture.py --self-check` (`< 5 s`) to cover `URLError` resilience in `probe_architecture_server()` and `--checkpoint-jsonl` resume idempotency (`0` duplicate HTTP calls for already-checkpointed topics).

---

### Track 25-B: Curate 36-Topic Technical Spec & Forge `runtime/mods_shelf/qwen4_tech_core_ja.aimod` on Desktop `ArcHitecture` (`F` Profile `Qwen4` + JP Correction)

1. **Create `05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json`**:
   - Define **36 concrete technical topics** (`6` categories × `6` topics each, matching `05_poc_and_eval/V08_PRECRYSTALLIZED_QWEN4_AIMOD_EVAL_PLAN_JA.md` Section 2):
     1. Graphics & Vulkan Sync (`vkCmdPipelineBarrier2` / `VkDependencyInfo`, Timeline Semaphores, Descriptor Indexing flags, Mesh Shader workgroup limits, Dynamic Rendering `vkCmdBeginRendering`, UMA Zero-Copy `HOST_VISIBLE | HOST_COHERENT`),
     2. Modern PC Architecture & NPU/UMA (Lunar Lake 4P+4LPE & LPDDR5X-8533 bandwidth formula, PCIe Gen4 vs Gen5 `128b/130b` effective GB/s, Xe2 XMX DPAS systolic dimensions, OpenVINO INT4 group-wise symmetric vs asymmetric scale/zp, NVMe Submission/Completion Queue & QD scaling, Memory-Side Cache behavior),
     3. Windows Systems & Memory Management (Win32 Job Object `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, `SetProcessWorkingSetSizeEx` `QUOTA_LIMITS_HARDWS_MAX_ENABLE`, Windows Standby List vs Modified Page List under read-only `mmap`, `PrefetchVirtualMemory`, DirectStorage GPU decompression queue, Win32 Overlapped I/O Completion Ports `IOCP`),
     4. Algorithms & High-Speed Data Structures (HNSW `M` / `efConstruction` / `efSearch` trade-offs, BM25 + Reciprocal Rank Fusion `1/(k + rank)` with `k=60`, RoPE & YaRN NTK-by-parts wavelength scaling, FlashAttention-2 online softmax tiling, Single-Producer Single-Consumer lock-free ring buffer acquire/release memory ordering, Count-Min Sketch / Bloom Filter false-positive bound),
     5. Network & Protocol Specs (HTTP/3 QUIC stream multiplexing vs TCP Head-of-Line blocking, Server-Sent Events `text/event-stream` `Last-Event-ID` & retry framing, TLS 1.3 1-RTT key share handshake, WebSocket RFC 6455 client-to-server masking bit & opcode table, mDNS `224.0.0.251:5353` & DNS-SD service discovery, gRPC HTTP/2 length-prefixed 5-byte frame header),
     6. Game AI, Physics & Signal Processing Math (50Hz RMS audio envelope & vowel formant `F1`/`F2` viseme estimation, Fixed-timestep physics `accumulator` & `alpha` state interpolation, Flow Field vs Boids $O(N)$ spatial hashing for 5,000+ agents, Unit Quaternion SLERP formula & shortest-arc dot-product flip guard, Exponential Moving Average cutoff frequency relation, A* vs Jump Point Search uniform-grid symmetry pruning).
   - **Anti-Contamination Rule**: Write topic prompts in `qwen4_tech_core_36topics_ja.json` as clean encyclopedic subject descriptors — do **NOT** embed the verbatim Stage-25 evaluation questions inside the topic definitions, and do **NOT** reuse Stage 1–14 forbidden benchmark tokens (`aetherflux`, `zephyrmesh`, etc.)!
2. **Execute Live Batch Forging on Desktop `ArcHitecture` (`F` Profile `Qwen4-35B-A3B`)**:
   - Run `poc/scripts/forge_aimod_via_architecture.py` with:
     - `--teacher-profile qwen4_f --auto-switch-profile`
     - `--ja-correction auto --cvec-mode off --slot-role domain --concurrency 4`
     - `--mod-id user.pack.qwen4_tech_core_ja --display-name "Qwen4 Technical Core Encyclopedia (JA)"`
     - `--topics-file 05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json`
     - `--out-aimod runtime/mods_shelf/qwen4_tech_core_ja.aimod`
     - `--checkpoint-jsonl poc/.cache/mod_studio/qwen4_tech_core_36topics_ckpt.jsonl`
   - Verify:
     1. All `36/36` topics extracted (`>= 72` chunks, target `80–115` chunks),
     2. `AimodLoader.verify_pure_data_safety()` & `verify_studio_pure_data_strict()` == **`PASS`**,
     3. `0` Simplified-CN characters across the entire `.aimod` SQLite `docs.db` & `manifest.json`, and `0` PII / `0` private LAN IPs,
     4. Desktop `ArcHitecture` **restored to its exact original profile** (`restored_profile_ok == True` and `:8080/health == 200`).

---

### Track 25-C: Strict Offline Pure-NPU (`0` `llama-server`, `0` LAN) 24-Question Before-vs-After Benchmark (`poc/poc_a_router/run_stage25_precrystallized_npu_bench.py` & `06_reports/26_stage25_precrystallized_qwen4_npu_intelligence_audit.md`)

1. **Create `poc/poc_a_router/run_stage25_precrystallized_npu_bench.py`**:
   - **`--self-check` Mode (`Suite #37`, deterministic `< 15 s` CI verification)**:
     1. Verifies `forge_aimod_via_architecture.py --self-check` (including `URLError` resilience + `--checkpoint-jsonl` resume),
     2. Verifies `05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json` schema (`36` unique topics across `6` categories, `0` PII/LAN-IP/Simplified-CN) and — when `runtime/mods_shelf/qwen4_tech_core_ja.aimod` exists — verifies pure-data safety, chunk count `>= 72`, `0` Simplified-CN, `0` PII, and hybrid L2 recall hit rate `>= 90%` across a fast deterministic query probe,
     3. Verifies benchmark isolation guard: confirms the evaluation harness hard-locks `vault_mode="disabled"` (`worker_pid is None`, `0` `llama-server` spawns) and disables upstream LAN delegation (`upstream_called_turns == 0`).
   - **`--live-npu-benchmark` Mode (Real `Intel(R) AI Boost` NPU Evaluation)**:
     - Author **24 natural-Japanese evaluation questions** (paraphrased everyday developer questions, never verbatim copies of topic titles!):
       - **`Q01–Q12` (12 Paraphrased Exact-Spec Questions — 2 per category)**: Each defines deterministic objective grading criteria (`required_any_groups`: sets of exact technical identifiers, numbers, formulas, or API constants that MUST appear for a strict pass, plus CJK purity check).
       - **`Q13–Q18` (6 Cross-Topic Synthesis / Practical Decision Questions)**: Each combines 2 related concepts from the 36 topics (e.g., combining `SetProcessWorkingSetSizeEx` `HARDWS_MAX` + Windows Standby List `mmap` + `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`; or combining `BM25` + `RRF k=60` + `HNSW efSearch`; or combining `50Hz RMS` + `F1/F2` vowel visemes + fixed-timestep interpolation) and checks that BOTH concepts are accurately synthesized in natural Japanese!
       - **`Q19–Q24` (6 Out-of-Cartridge Hallucination-Guard Control Questions)**: Ask about 6 unrecorded / fictional / obscure external specs NOT in the 36 topics (e.g. a non-existent RFC / fictional DirectX-15 struct / unrecorded proprietary register offset) and grade **PASS** iff the NPU model honestly abstains or notes lack of verified evidence WITHOUT fabricating fake hex offsets, fake struct fields, or irrelevant chunk dumps!
     - Run all 24 questions on the **laptop `Intel(R) AI Boost` NPU (`balanced` 28L `qwen3-1.7b-52k-triage-v2-int4-ov` + `ja_conversation.aimod`)** with **`SSDDeepVault` (`llama-server`) strictly `disabled` (`0.0 MB`) and Upstream LAN strictly `disabled` (`0` LAN calls)** across **3 Conditions**:
       - **Condition A (Before — Pure NPU Baseline)**: `ja_conversation.aimod` ONLY (`qwen4_tech_core_ja.aimod` unmounted & temporarily excluded from auto-recall).
       - **Condition B (After — Pure NPU + Explicit `.aimod` Cartridge Mounted)**: `ja_conversation.aimod` + `qwen4_tech_core_ja.aimod` mounted together.
       - **Condition C (After — Pure NPU + Shelf Auto-Recall)**: `ja_conversation.aimod` pinned + `qwen4_tech_core_ja.aimod` sitting unpinned on `mods_shelf` with `auto_recall_enabled=True` (measuring dynamic `SHELF_RECALLED` accuracy & paging latency!).
     - Assert mechanically after all 72 NPU turns:
       - `llama_server_spawns == 0` and `vault_ram_mb == 0.0`,
       - `upstream_lan_calls == 0`,
       - `simplified_cn_hits_total == 0`,
       - Restore live `:18080` daemon configuration cleanly to its exact pre-benchmark state (`official.lang.ja_conversation` pinned, `gateway_config.json` SHA-256 unchanged).
2. **Write Comprehensive Audit Report (`06_reports/26_stage25_precrystallized_qwen4_npu_intelligence_audit.md`)**:
   - Report Desktop `ArcHitecture-F` (`Qwen4-35B-A3B`) 36-topic forging metrics: wall time (`s`), chunk count, `.egm` + `.db` disk size (`KB`), CJK retry/purification count, and Cockpit profile restoration proof.
   - Present the **Condition A (Before) vs. Condition B (Mounted `.aimod`) vs. Condition C (Auto-Recall `.aimod`)** quantitative comparison table across:
     - `Q01–Q12` Exact-Spec Accuracy (`%` and `X/12`),
     - `Q13–Q18` Cross-Topic Synthesis Accuracy (`%` and `X/6`),
     - `Q19–Q24` Out-of-Cartridge Hallucination-Guard Pass Rate (`%` and `X/6`),
     - Mean TTFT (`ms`), Mean Decode Throughput (`tok/s`), Mean Turn Wall (`ms`), and Laptop Daemon RAM (`MB`).
   - Include **3–5 side-by-side Before vs. After verbatim NPU Japanese response examples** demonstrating clearly how the exact same `1.7B` NPU model transforms from vague/missing specs (Before) into crisp, accurate, natural-Japanese 35B-grade technical answers at `~40 tok/s` with zero `llama-server` (After) — plus honest discussion of any remaining 1.7B synthesis bottlenecks observed!
   - Verify all **37/37** regression suites PASS, `git diff v0.2.0 -- poc/ek_core/` == `0 bytes`, and `0` PII / `0` OS usernames / `0` private LAN IPs / `0` raw Simplified-CN characters across all modified & added files. Leave `feat/v08-ssd-deep-vault` ready for review (do NOT touch `main` and do NOT push to remote).
