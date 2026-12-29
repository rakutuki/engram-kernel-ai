# Stage-25.1 (`v0.8-beta2`) Antigravity Implementation & Controlled A/B Prompt: Closing the 3 Pure-NPU 1.7B Synthesis Bottlenecks (High-RRF Triage Grounding, Multi-Topic Chunk Diversity & Echo Recovery, and Grounded Symbol Fidelity)

## 0. Role, Branch Baseline & Strict Controlled-Experiment Invariants

You are **Antigravity**, lead NPU runtime & retrieval-synthesis engineer working on `engram-kernel-ai` (`%USERPROFILE%\hermes_workspace\engram-kernel-ai`) on Intel Core Ultra 7 258V (`Intel(R) AI Boost` 48 TOPS NPU, 32 GB LPDDR5X-8533 UMA, Windows 11).

### Context & Objective
In Stage-25 (`19d271f`), slotting the `2.86 MB` pre-crystallized `runtime/mods_shelf/qwen4_tech_core_ja.aimod` (`36` topics, `88` chunks) onto the standalone 1.7B NPU runtime (`0` `llama-server` processes, `0` LAN calls) lifted in-domain strict accuracy **10.0x** (`1/18 = 5.56%` -> `10/18 = 55.56%`, overall `16/24 = 66.67%`, out-of-cartridge hallucination guard `6/6 = 100.0%`).
Critically, L2 hybrid search ALREADY achieved **`18 / 18` (`100.0%`)** chunk recall — all 8 remaining in-domain misses (`Q01, Q03, Q04, Q05, Q07, Q09, Q13, Q18`) came solely from **3 general bottlenecks in `host_fsm.py` and `hal_core_adapter.py`**.

Your goal in **Stage-25.1 (`v0.8-beta2`)** is to fix those 3 general NPU routing & synthesis bottlenecks cleanly — **using the EXACT SAME `qwen4_tech_core_ja.aimod` cartridge and the EXACT SAME unmodified 24-question strict grading rubric** — pushing pure-NPU in-domain strict accuracy from **`55.56%` (`10/18`) toward `80%–90%+` (`15–17/18`)** while keeping out-of-cartridge hallucination guard at **`6 / 6` (`100.0%`)**!

### Branch Baseline & Anti-Overfitting Hard Invariants (Zero Exceptions)
1. Confirm you are on branch **`feat/v08-ssd-deep-vault`** starting from commit **`19d271f`**.
2. **`main` (`e12f8ea`, `tag: v0.7.1`) and `..\dist_public\` MUST remain 100% untouched.** Do NOT touch `main` and do NOT push anything to remote.
3. **Layer-0 Freeze**: `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`**, and **`0` extra `pip` packages**.
4. **Strict Anti-Cheating / Controlled A/B Rules**:
   - **DO NOT weaken, edit, or relax `STAGE25_QUESTIONS`, `required_any_groups`, or `min_groups_for_pass` in `poc/poc_a_router/run_stage25_precrystallized_npu_bench.py`!** (You may only append new Stage-25.1 unit assertions to `--self-check`).
   - **DO NOT hardcode any Stage-25 benchmark topic names, API identifiers, or question strings in `host_fsm.py` or `hal_core_adapter.py`!** Every rule must be 100% general, domain-agnostic, and safe for arbitrary `.aimod` cartridges.
   - Keep `runtime/mods_shelf/qwen4_tech_core_ja.aimod` unchanged (`0` LAN calls needed; 100% offline laptop NPU execution with `0` `llama-server` spawns).
5. **Zero PII / Zero OS Usernames / Zero Private LAN IPv4 Literals / Zero Raw Simplified-CN Characters** across all tracked & new files, `runtime/gateway_config.json` SHA-256 unchanged, and all **37/37** regression suites `100% PASS`.

---

## 1. Line-Level Diagnosis & Step-by-Step Implementation Tracks

### Track 25.1-A: Bottleneck ① — Eliminate High-RRF Triage Conservative Abstention & Offline Delegation Evidence Drop (`poc/poc_a_router/hal_core_adapter.py` & `poc/poc_a_router/host_fsm.py`)

**Root Cause Verified in Code**:
- In `hal_core_adapter.py` (`_decide_via_triage_head`, lines 1413–1592): when a paraphrased natural-Japanese question has `engram_lookup.zero_flag == True` (`L1_SIGNAL: NONE`), the 1-token In-Graph Triage Head occasionally predicts `<|ek_abstain|>` or `<|ek_delegate_*|>` even when `l2_evidence` has high-RRF verified chunks and `missing_syms == []` (`Q07`, `Q09`).
- Worse, when `<|ek_delegate_*|>` reaches `host_fsm.py` (`_execute_single_hop_delegation`, lines 796–803) in offline / pure-NPU mode (`matched is None`), **line 799 discards `l2_evidence` completely** and passes `structured_facts=["現在利用可能な外部ワーカー…が存在しないためローカル範囲で応答します。"]`!

**General Architectural Fix**:
1. **High-Confidence Grounded L2 Promotion in `_decide_via_triage_head` (`hal_core_adapter.py`)**:
   - Compute general evidence alignment when `l2_evidence` is non-empty and `not missing_syms`:
     - Check `top_rrf = float(l2_evidence[0].rrf_score)`, coverage overlap between `_extract_coverage_terms(user_query)` / `SlimHybridDB.extract_fts_query_terms(user_query)` and `selected_pairs` text, and confirm the query is NOT an explicit external/cloud delegation command (`"外部監査"`, `"クラウドへ委任"`, `"delegate to"`, `"passthrough_artifact"`, etc.) and NOT an ambiguous destructive mutation (`_is_ambiguous_action_or_target_query`).
     - When `l2_evidence` has strong multi-term grounded overlap (e.g., `not missing_syms` AND `(top_rrf >= 0.048 or (top_rrf >= 0.032 and exact_code_symbol_in_l2))` AND `matched_salient_terms >= 2`), if `pred_tok == "<|ek_abstain|>"` or (`pred_tok in _TRIAGE_DELEGATE_FRICTION_MAP` without explicit external delegation intent), promote `pred_tok = "<|ek_ans_grounded|>"`!
   - **Critical Safety Check**: Verify that fictional / out-of-cartridge questions (`Q19–Q24` and Stage 13/14 epistemic abstention suites, where `missing_syms` is non-empty or salient overlap/RRF is weak) NEVER get promoted and remain `100%` honest abstentions!
2. **Preserve `l2_evidence` on Offline Delegation Fallback (`host_fsm.py`, line ~796)**:
   - In `_execute_single_hop_delegation`, when `matched is None`: if `l2_evidence` is non-empty, synthesize using `[h.content for h in l2_evidence]` (grounded local evidence) instead of overwriting `structured_facts` with the empty-worker boilerplate!

---

### Track 25.1-B: Bottleneck ② — Multi-Topic L2 Diversity & Prompt-Echo Recovery Instead of Hard Abort (`poc/poc_a_router/host_fsm.py` & `poc/poc_a_router/hal_core_adapter.py`)

**Root Cause Verified in Code**:
1. **Single-Topic Crowding in `top_k=3` (`Q03`, `Q13`, `Q18`)**:
   - In `host_fsm.py` Step 0d (`line 524`) and `SEARCH_L2` (`line 624`), `_query_all_l2_dbs(..., top_k=3)` retrieves only 3 chunks total. Because each topic has 2–3 chunks, a 2-aspect or 3-topic question (e.g. `Q03` asking BOTH Lunar Lake core architecture AND LPDDR5X-8533 bandwidth, or `Q13`/`Q18` spanning 2–3 topics) can have all 3 slots filled by chunks from topic #1, dropping topic #2/#3 at rank 4–6!
2. **Zero-Retry Hard Abort on `contains_prompt_echo` (`hal_core_adapter.py`, lines 1967–1976)**:
   - When 3 bracket-prefixed chunks (`- [chunk_id | title]: ...`) are injected under `[USER_QUERY]:` / `[VERIFIED_FACTS]:`, the 1.7B INT4 model occasionally leaks a bracket header tag on long multi-topic synthesis (`Q13`, `Q18`). While `_is_degenerate_fence_or_dot_output` (line 1967) retries cleanly via `_retry_plain_japanese_prose`, **`if contains_prompt_echo(cleaned):` (line 1973) immediately aborts without retrying**!

**General Architectural Fix**:
1. **Multi-Topic Diverse Candidate Pool & Per-Chunk Budget Balance**:
   - Increase candidate retrieval in Step 0d / `SEARCH_L2` (`_query_all_l2_dbs`) from `top_k=3` to `top_k=6`, and in `select_diverse_l2_evidence()` cap per-chunk snippet length (e.g., ~`420–480` chars when `>= 3` distinct chunks match different query terms) while preferring chunks covering **distinct uncovered query terms / distinct topic prefixes** so multi-aspect questions always receive balanced coverage across all queried concepts within `max_chunks=4..5`!
2. **Clean Fact Formatting & Automatic Non-Bracket Retry on `contains_prompt_echo`**:
   - Format `focused_list` entries cleanly (e.g. `(Topic Title) snippet...` without nested `[chunk_id | ...]` square-bracket tags that look like `[USER_QUERY]` / `[VERIFIED_FACTS]` control headers to a 1.7B model — while preserving `<REDACTED_SECRET_n>` and exact code/data brackets inside `snippet`!).
   - In `synthesize_with_persona()` (lines 1973–1975): if `contains_prompt_echo(cleaned)` triggers on the initial decode, **first retry once via an upgraded `_retry_plain_japanese_prose(user_query=..., facts=effective_facts, ...)`** that accepts up to `4` compact facts (`<= 380` chars each, zero `[...]` prompt control headers, `max_new_tokens=min(self.synth_max_tokens, 240)`), and only increment `prompt_echo_blocks` / return the block fallback if the retry STILL contains a prompt echo!

---

### Track 25.1-C: Bottleneck ③ — Exact Technical Identifier, Ratio Notation & Sub-Question Completeness (`poc/poc_a_router/hal_core_adapter.py`)

**Root Cause Verified in Code**:
- On `Q01`, the 1.7B INT4 decoder dropped 1 character (`vCmdPipelineBarrier2` instead of `vkCmdPipelineBarrier2` which was verbatim in `[VERIFIED_FACTS]`).
- On `Q04`, it computed `0.9846` (`= 128/130`) and `7.877 GB/s` / `15.754 GB/s` accurately, omitting the explicit `"128b/130b"` notation string present in both query & facts.
- On `Q05`, it answered with just `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE` in 12 tokens and stopped before naming the Win32 API functions (`CreateJobObjectW` / `AssignProcessToJobObject`) also asked in the question.

**General Architectural Fix**:
1. **Tighten `synthesize_with_persona` System Instruction for Technical Completeness & Verbatim Identifiers**:
   - Add a concise, general rule to `synthesize_with_persona`'s `sys_msg`:
     - Address **every** sub-question asked by the user (do not stop after answering only the first part), and copy technical API/function names, struct/flag constants, and standard ratio/encoding notations character-for-character verbatim from `[VERIFIED_FACTS]`.
2. **Deterministic Post-Decode Grounded Identifier 1-Edit Typo Guard (`repair_grounded_identifier_typos`)**:
   - Implement a pure-stdlib, fast (`< 0.3 ms`) post-synthesis verifier `repair_grounded_identifier_typos(generated_text: str, verified_facts: Sequence[str]) -> str`:
     1. Extract canonical ASCII technical identifiers (`[A-Za-z_][A-Za-z0-9_]{7,}`, length `>= 8`, containing CamelCase transitions, underscores, or digits — e.g. C/Win32/Vulkan/POSIX/RFC identifiers) that appear verbatim in `verified_facts`.
     2. Scan ASCII identifier tokens (`length >= 7`) in `generated_text`: if a token is **NOT** already in `verified_facts` (nor in `user_query`), and has **exact Levenshtein / Damerau-Levenshtein edit distance `== 1`** (single missing, extra, or substituted char) to **uniquely 1** canonical identifier in `verified_facts` (sharing the same case pattern / suffix), replace that 1-char typo with the exact canonical identifier from `verified_facts`!
     3. **Zero Hallucination Guarantee**: Because candidates come **exclusively** from `verified_facts` already retrieved for this turn and require unique distance-1 match on `len >= 8` technical identifiers, it can **never** invent ungrounded symbols and has `0%` false positives on normal English prose!

---

## 2. Controlled Re-Evaluation & Regression Audit (`Track 25.1-D`)

1. **Extend `run_stage25_precrystallized_npu_bench.py --self-check` (`Suite #37`, `< 15 s`)**:
   - Add unit checks verifying:
     - `repair_grounded_identifier_typos` fixes unique 1-char typos against `verified_facts` while leaving normal words, multi-match ambiguities, and out-of-fact identifiers untouched,
     - `synthesize_with_persona` recovers cleanly via non-bracket retry when a mock backend emits a prompt-echo on pass 1,
     - High-RRF grounded L2 promotion rescues conservative `<|ek_abstain|>` when `missing_syms == []` & salient coverage is high, while STILL abstaining `100%` when `missing_syms` is non-empty or RRF/overlap is weak.
2. **Run Controlled Live Pure-NPU 24Q × 3-Condition Benchmark (`--live-npu-benchmark`)**:
   - Against the **exact same `runtime/mods_shelf/qwen4_tech_core_ja.aimod`** (`88` chunks, `2.86 MB`) and **100% unmodified 24-question rubric**, with `llama-server` strictly `disabled` (`0` spawns, `0.0 MB`) and LAN strictly `disabled` (`0` HTTP calls)!
   - Record the exact **Stage-25 (`19d271f`) vs. Stage-25.1** side-by-side delta table in `06_reports/27_stage25_1_npu_synthesis_precision_audit.md`:
     - `Q01–Q12` Exact-Spec (`Stage-25: 6/12` -> `Stage-25.1: X/12`),
     - `Q13–Q18` Cross-Topic Synthesis (`Stage-25: 4/6` -> `Stage-25.1: X/6`),
     - `Q01–Q18` In-Domain Total (`Stage-25: 10/18 [55.56%]` -> `Stage-25.1: X/18 [XX.XX%]`),
     - `Q19–Q24` Out-of-Cartridge Hallucination Guard (**MUST remain `6/6` [`100.0%`]**!),
     - Overall 24-Question Score (`Stage-25: 16/24 [66.67%]` -> `Stage-25.1: X/24 [XX.XX%]`),
     - Mean TTFT `ms`, active decode `tok/s`, daemon Private RAM `MB`, `prompt_echo_blocks`, and verbatim Before (Stage-25) vs. After (Stage-25.1) diffs on the rescued questions!
3. **Full Regression & Hygiene Verification**:
   - Run all **37/37** regression suites (`Stage 1`–`Stage 25.1`) and confirm `37/37 PASS` (`0` regressions on Stage 8, 13, 14, 21, 23, 24, 25!).
   - Verify `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`**, `runtime/gateway_config.json` SHA-256 unchanged, live `:18080` default state preserved, and **`0` PII / `0` OS usernames / `0` private LAN IPs / `0` raw Simplified-CN characters** across all modified & new files. Leave `feat/v08-ssd-deep-vault` ready for review (do NOT touch `main` and do NOT push to remote).
