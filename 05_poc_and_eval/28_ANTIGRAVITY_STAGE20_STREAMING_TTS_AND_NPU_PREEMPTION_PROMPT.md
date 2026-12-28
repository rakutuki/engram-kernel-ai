# Stage-20 (v0.6.0): Sub-0.65s Sentence-Streaming TTS & 50 Hz Continuous Lip-Sync Pipeline (`tts_speech_chunk`) + Single-NPU `P0/P1/P2` 1-Token Cooperative Preemption Scheduler

## 0. Background & Mission

With **`v0.5.0`** (`tag: v0.5.0` at `87f6a38`, latest `HEAD` `07e8a62`, all **32/32 regression suites / 151 checks PASS**, `0 bytes` diff in `poc/ek_core/` across `v0.2.0 -> v0.5.0`) and **`reverie-core v0.1.0`** (`tag: v0.1.0` at `4c19e14`, `5/5` suites PASS) both verified on live silicon, we now enter **Stage-20 (`v0.6.0`)** per **`08_manuals/05_V06_STREAMING_PREEMPTION_AND_ASYNC_DUAL_BRAIN_SPEC.md` §1–§3 & §5**.

Remember to follow **`GEMINI.md` §4 (4-Tier Quota-Saving Subagent Routing Policy)** throughout execution to conserve main orchestrator quota and keep main context clean.

### What Stage-20 (`v0.6.0`) Solves
In `v0.5.0`, NPU text generation and CPU WinRT TTS (`~16 ms`) execute sequentially (waiting for the entire NPU response to finish before synthesizing speech), and background tasks share a simple FIFO lock with interactive queries. Stage-20 upgrades `engram-kernel-ai` with **+0.0 MB extra NPU RAM**, **0% 3D-GPU impact**, and **0-byte `poc/ek_core/` diff** across two tracks that unlock `reverie-core` Phase 2's human-like real-time presence:

1. **Track A (`v0.6-A`): Sentence-Chunked Streaming TTS & 50 Hz Continuous Lip-Sync Pipeline (`SentenceStreamChunker` + Async CPU/NPU Overlap)**:
   - Stream tokens directly out of `openvino_genai.LLMPipeline.generate(..., streamer=...)` (and deterministic mock/fallback backends) into a two-gear `SentenceStreamChunker`:
     - **Gear 1 — First-Clause Fast Flush (`chunk_index == 0`)**: As soon as accumulated text reaches `>= 6` chars (JA) / `>= 18` chars (EN) and hits the first clause/punctuation delimiter (`、`, `。`, `！`, `？`, `, `, `. `, `! `, `? `, `\n`), flush `chunk_0` immediately to an asynchronous TTS worker queue!
     - **Gear 2 — Full-Sentence Cadence (`chunk_index >= 1`)**: While `chunk_0` is already synthesized (`~16 ms`) and playing/animating for `1.5–2.5 s`, flush subsequent chunks on full sentence boundaries (`。`, `！`, `？`, `. `, `! `, `? `, `\n`, or soft max `90` chars) so prosody stays completely natural.
   - **True CPU × NPU Hardware Overlap**: The NPU token streamer callback MUST NOT block waiting for TTS synthesis — it enqueues `(chunk_index, chunk_text)` in `< 0.05 ms` onto a dedicated background synthesis worker thread that runs `WarmLocalTtsWorker` + `< 1 ms` 50 Hz `compute_lipsync_rms_envelope` + `HudEventBus.publish(event_type="tts_speech_chunk", ...)` **concurrently on CPU while the NPU continues decoding the next tokens**.
   - **Upstream-Coupled Barge-In**: Invoking `POST /v1/voice/tts/stop` (or `Alt+Shift+M`) not only flushes the audio/TTS playback queue, it also trips the active `utterance_cancel_event` so the NPU token streamer aborts generation within **1 token (`~25 ms`)**, wasting zero NPU cycles!

2. **Track B (`v0.6-B`): Single-NPU `P0 / P1 / P2` Priority Scheduler & 1-Token Cooperative Preemption (`PreemptibleNPUScheduler`)**:
   - Introduce 3 priority tiers (`P0_REALTIME` > `P1_INTERACTIVE` > `P2_BACKGROUND`) accepted via HTTP header `X-Engram-Priority` or JSON `"priority"` field (`"p0"` / `"p1"` / `"p2"`, defaulting to `"p0"` on `/v1/voice/*` & `/v1/perception/translate_query`, `"p1"` on `/v1/chat/completions` & `/v1/translate`, and `"p2"` when background callers such as `reverie-core`'s `ambient_screen_learn` or sleep summaries pass `"priority": "p2"`).
   - **Critical Lock-Free Waiter Announcement**: `P0_REALTIME` MUST increment `p0_waiting_count` / set `p0_preempt_event` **BEFORE** waiting on the NPU execution mutex! When an in-flight `P2_BACKGROUND` generation sees `p0_preempt_event.is_set()` in its per-token streamer callback, it returns `StreamingStatus.STOP` immediately (within **1 token / `< 60 ms`**), releases the NPU execution mutex cleanly with **`0` pipeline reloads (`compile_count == 1`)**, and returns `{"status": "preempted", "preempted": True, "partial_text": "..."}` (HTTP `200` JSON with `preempted: true` so callers can inspect partial progress or retry cleanly after `P0` finishes).

---

## 1. Non-Negotiable Hard Invariants

1. **Layer-0 (`poc/ek_core/`) 0-Byte Diff & Zero-Dependency Freeze**:
   - `git diff v0.2.0 -- poc/ek_core/` and `git diff -- poc/ek_core/` MUST remain **0 bytes**.
   - Add **0** extra packages to `poc\.venv`.
   - All `75/75` Stage-8 `.aimod` files AND all `51/51` official `runtime/mods_shelf/` `.aimod` files MUST remain SHA-256 identical, and `runtime/gateway_config.json` MUST remain on `balanced` (`qwen3-1.7b-52k-triage-v2-int4-ov`) untouched at exit.
2. **OpenVINO GenAI NPU Streamer & CeVIO Popup Safety**:
   - **NPU Streamer ABI Probe First**: In `openvino_genai==2026.5.1`, verify whether `pipe.generate(prompt, gen_cfg, streamer)` (single `str` input vs `[prompt]` list input) is required when passing a `streamer` callable on `Intel(R) AI Boost` NPU with **2-Slot `MODE_STATIC_RANK` LoRA + `prompt_lookup` (`SpeculativeTurboController`)** active, and verify that returning `ov_genai.StreamingStatus.STOP` mid-generation leaves the NPU stateful KV-cache 100% clean for the immediately following `P0` generation (`0` garbled tokens, `compile_count == 1`). Note: When `prompt_lookup` verifies multiple tokens in one step, the streamer callback may receive multi-character subword chunks — `SentenceStreamChunker` must handle arbitrary multi-char chunks cleanly!
   - **Silent Zero-Popup Tests/Benchmarks**: Every `--self-check` and `--live-npu-bench` run MUST execute with `play_audio=False`, Microsoft OneCore/Desktop voices ONLY (never `CeVIO-*`), and `sys.stdout.reconfigure(encoding="utf-8", errors="replace")` at the top of `main()` so piped runs without `PYTHONUTF8=1` never fail on `cp932`.
3. **Loopback Security, Zero-Leak & Zero-PII**:
   - Enforce loopback-only (`127.0.0.1` / `::1` -> `HTTP 403` otherwise) on all new `/v1/voice/*` and `/v1/scheduler/*` routes.
   - Verify `0` GDI/USER handle leaks across 50 streaming cycles, `100%` owned worker/thread shutdown in `close()`, `0` private LAN IPs / OS usernames / Simplified-CN leaks (`PRIVATE_IP_RE == 0`), and keep single-file `ui_cockpit.html` `< 122 KB` with `0` external CDN / `0` `http(s)://` literals.

---

## 2. Step-by-Step Implementation Plan

### Track 20-1: `PreemptibleNPUScheduler` & Streamer-Capable NPU Execution (`poc/poc_a_router/npu_preempt_scheduler.py`, `poc/poc_b_socket/ov_lora_runtime.py`, `poc/poc_a_router/hal_core_adapter.py`)
1. **`PreemptibleNPUScheduler` (`poc/poc_a_router/npu_preempt_scheduler.py`)**:
   - Define priority enum/levels: `P0_REALTIME = 0`, `P1_INTERACTIVE = 1`, `P2_BACKGROUND = 2` (parsing `"p0" | "p0_realtime" | "realtime"`, `"p1" | "p1_interactive" | "interactive"`, `"p2" | "p2_background" | "background"` case-insensitively from JSON `"priority"` or HTTP header `X-Engram-Priority`).
   - Implement priority-ordered condition/heap admission around `_npu_exec_lock` so waiting `P0_REALTIME` requests always jump ahead of queued `P1`/`P2` requests, and **announce `P0` arrival via an atomic counter + `threading.Event` BEFORE acquiring `_npu_exec_lock`**.
   - Provide `ExecutionLease` context manager exposing `should_abort() -> tuple[bool, str]` (checking both `(priority == P2_BACKGROUND and scheduler.has_p0_waiter())` -> `"preempted_by_p0"` AND caller-supplied `cancel_event.is_set()` -> `"cancelled_by_barge_in"`), plus rich telemetry (`p0_count`, `p1_count`, `p2_count`, `preempt_count`, `barge_in_abort_count`, `last_preempt_latency_ms`, `active_priority`, `queue_depths`).
2. **Token Streamer Plumbing (`ov_lora_runtime.py` & `hal_core_adapter.py`)**:
   - Extend `OpenVINOLoRARuntimeBridge.run_step_with_phase_gate(...)`, `DirectHALCoreAdapter._step_openvino_with_turbo(...)`, `_step_backend(...)`, `_run_chat(...)`, and `generate_direct_chat(...)` with optional `token_callback: Callable[[str], bool] | None = None` (backward-compatible default `None`, `0 bytes` diff in `poc/ek_core/`!).
   - When `token_callback is not None`:
     - Measure exact **true live `ttft_ms`** at the arrival of the first non-empty token chunk inside the streamer callback!
     - Invoke `keep_going = token_callback(subword_text)`. If `keep_going is False`, return `ov_genai.StreamingStatus.STOP` (and record `aborted=True` in `BackendStatus.details` / return dict while still returning the clean partial text accumulated up to that token!).
     - Ensure `0-Decode Triage` (`decide()`, 1-token prefill) is never preempted mid-prefill (`cvec_phase_gate=False` runs atomically in `~300 ms`).

### Track 20-2: `SentenceStreamChunker` & Asynchronous CPU×NPU Streaming TTS Pipeline (`poc/poc_a_router/voice_stream_pipeline.py`, `voice_io_service.py`, `hud_event_bus.py`)
1. **`SentenceStreamChunker` (`poc/poc_a_router/voice_stream_pipeline.py`)**:
   - Pure-stdlib deterministic incremental text chunker supporting Japanese & English punctuation, abbreviations (`Dr.`, `Mr.`, `v0.6`, `3.14`, `{0}` — do NOT split inside decimal numbers, version tags, or `{Gn}` placeholders!), and two-gear thresholds:
     - `chunk_index == 0` (First-Clause Fast Flush): `min_first_chars_ja=6`, `min_first_chars_en=18`, splitting on `、。！？!?\n` or `, ` / `. ` / `; ` / `: ` (plus fallback soft cap `45` chars if no punctuation appears).
     - `chunk_index >= 1` (Full-Sentence Cadence): `min_next_chars=10`, splitting on sentence-final `。！？\n` or `. ` / `! ` / `? ` (plus soft cap `90` chars).
     - `flush_remainder()` at generation completion emits any non-whitespace trailing tail (unless generation was cancelled by Barge-In!).
2. **Async Overlap Synthesis & 50 Hz `tts_speech_chunk` Broadcast (`voice_stream_pipeline.py`, `voice_io_service.py`, `hud_event_bus.py`)**:
   - Coordinate an `utterance_id` (`utt_<hex>`) session with its own `cancel_event = threading.Event()` registered as the active utterance in `VoiceIOService` (so `stop_tts()` / Barge-In immediately sets `cancel_event` and drains pending chunks!).
   - While NPU generation streams tokens into `SentenceStreamChunker`, each emitted `(chunk_index, chunk_text)` is pushed immediately onto a background worker queue that:
     1. Synthesizes `chunk_text` via `WarmLocalTtsWorker` (`play_audio` respected; `False` in all tests/benchmarks),
     2. Extracts 50 Hz `audio_meta` (`duration_ms`, `voice_lang`, `sample_rate`, `peak_dbfs`, `active_ratio`, `rms_envelope_50hz`, `viseme_peaks`),
     3. Publishes `event_type="tts_speech_chunk"` on `HudEventBus` (`/v1/hud/events`) carrying `utterance_id`, `chunk_index`, `is_final_chunk`, `committed_text=chunk_text`, `tts_commit_delta=chunk_text`, `persona_id`, `emotion_hint`, `gaze_target_xy`, and `audio_meta`!
   - Record precise overlap metrics:
     - `ttft_ms`: NPU first token latency
     - `first_chunk_text_ms`: wall time until `chunk_0` text boundary flushed
     - **`first_audio_ready_ms`**: wall time from request start until `chunk_0` WAV + 50 Hz lip-sync SSE is ready/emitted (**target `< 650 ms`** on warm 48 TOPS NPU!)
     - `total_generation_ms` & `total_pipeline_ms` (proving `first_audio_ready_ms` beats full-response wait by **`>= 2.2×`** on multi-sentence replies, with **`0` duplicate spoken characters** — `"".join(chunks) == normalized full spoken text`!).

### Track 20-3: Daemon Endpoints, Priority Wiring & Cockpit Panel (`poc/poc_a_router/ek_daemon.py`, `ui_cockpit.html`)
1. **New & Extended Loopback-Only Endpoints in `ek_daemon.py`**:
   - **`POST /v1/voice/speak_stream`**:
     - Accepts `{prompt, messages=None, system_prompt="", persona_id="", max_new_tokens=160, temperature=0.0, priority="p0", lang="auto", voice_hint="", rate=0, play_audio=False, emit_hud=True, speaker_label="", emotion_hint=None, gaze_target_xy=None}`.
     - Generates a partner/assistant response directly on NPU under `PreemptibleNPUScheduler(priority)` while overlapping `SentenceStreamChunker` -> Warm TTS -> `tts_speech_chunk` 50 Hz lip-sync SSE, returning full timing & chunk telemetry (`utterance_id`, `status`, `preempted`, `barge_in_cancelled`, `full_text`, `chunks`, `first_audio_ready_ms`, `total_wall_ms`, `speedup_vs_full_wait`).
   - **Extend `/v1/translate`, `/v1/perception/translate_query`, `/v1/voice/duplex_step`, and `/v1/chat/completions`**:
     - Support `"priority"` (`"p0" | "p1" | "p2"` or `X-Engram-Priority` header; returning clean `{"status": "preempted", "preempted": True, "partial_text": ...}` when a `"p2"` background request is preempted by `"p0"`).
     - Support optional `"stream_tts": True` (`play_audio=False` by default) on `/v1/translate` and `/v1/perception/translate_query` so `reverie-core` screen explanations can also start speaking at `~0.55 s`!
   - **`GET /v1/scheduler/status`** (and lightweight `"scheduler"` summary in `GET /v1/status`): returns live `PreemptibleNPUScheduler` counters & last preemption latency.
2. **Cockpit UI (`poc/poc_a_router/ui_cockpit.html` `< 122 KB`, `0` CDN)**:
   - Add a compact **`v0.6 Stream TTS & P0/P2 Preemption`** control row inside the Voice / Translate panel showing live `first_audio_ready_ms` badge, scheduler `preempt_count` / `last_preempt_latency_ms`, and a 1-click silent **`Test 0.5s Stream TTS`** button (sync Cockpit `< 122 KB` cap cleanly across Suites #28–#32).

### Track 20-4: Real 48 TOPS NPU Silicon Benchmark, Suite #33 (`33/33` Suites / `156` Checks PASS) & Docs Sync
1. **Real 48 TOPS NPU Silent E2E Benchmark (`poc/poc_a_router/run_stage20_streaming_tts_and_preemption.py --live-npu-bench`, `play_audio=False`)**:
   - **Bench 1 (Sub-0.65s Sentence-Streaming TTS vs Full-Wait Baseline on 48 TOPS NPU)**:
     - Run a 3-sentence Japanese partner response (`Slot-A persona_warm_partner` active, `~70–100` tokens) through `POST /v1/voice/speak_stream` (`play_audio=False`) with a live `GET /v1/hud/events` SSE subscriber.
     - Verify `first_audio_ready_ms < 650 ms` (or record exact warm NPU mean across 3 runs and verify **`>= 2.2×` speedup** vs `total_generation_ms`), `>= 2` streamed `tts_speech_chunk` SSE events received in order (`chunk_index = 0..N-1`, final `is_final_chunk=True`), valid 50 Hz `rms_envelope_50hz` on every chunk, `0` duplicate text across chunks, and `0` Simplified-CN chars.
   - **Bench 2 (Live 48 TOPS NPU `P2_BACKGROUND -> P0_REALTIME` 1-Token Preemption)**:
     - Launch a long `P2_BACKGROUND` generation (`max_new_tokens=220`) on a background thread; once `P2` emits its first few tokens (`~400 ms`), fire a `P0_REALTIME` `POST /v1/voice/speak_stream` (or `/v1/translate`) request concurrently!
     - Measure exact `preempt_latency_ms` from `P0` arrival to `P2` abort (**target `< 60 ms`**), verify `P2` exits cleanly with `preempted=True` and non-empty `partial_text`, verify `P0` immediately succeeds with 100% clean non-corrupted output, and verify **`lora_bridge.compile_count == 1`** (zero NPU recompilation!) and working set stability (`+0 MB` model duplication).
   - **Bench 3 (Upstream-Coupled Barge-In Mid-Stream NPU Abort)**:
     - Start a long `speak_stream` (`max_new_tokens=200`, `play_audio=False`) and trigger `POST /v1/voice/tts/stop` right after `chunk_0` arrives on SSE -> verify the NPU stops generating well before `200` tokens (`tokens_generated < 80`, `barge_in_cancelled=True`) and a subsequent normal query succeeds cleanly.
   - **Bench 4 (50-Cycle Handle/Thread/Worker Leak Audit)**:
     - Verify `0` GDI/USER leaks, `0` orphan threads, and `100%` owned worker PID termination on `close()`.
2. **Deterministic Fast CI Suite #33 (`--self-check`, 5 checks in `< 6 s`), Docs Update & Full 33/33 Regression Pass**:
   - Update `08_manuals/05_V06_STREAMING_PREEMPTION_AND_ASYNC_DUAL_BRAIN_SPEC.md` status notes for Track A & Track B (`v0.6.0` implemented) and add `run_stage20_streaming_tts_and_preemption.py --self-check` to `GEMINI.md` regression notes if appropriate.
   - Run **all 33/33 regression suites (`156` checks)** confirming `100%` exit code `0`, `git diff v0.2.0 -- poc/ek_core/` == `0 bytes`, `75/75` Stage-8 + `51/51` official shelf `.aimod` SHA-256 invariance, `runtime/gateway_config.json` unchanged (`balanced`), Desktop `:8080/health == 200`, `HKCU\...\Run` clean, and `PRIVATE_IP_RE == 0`.
   - Write the complete Japanese audit report to `05_poc_and_eval/results/STAGE20_STREAMING_TTS_AND_PREEMPTION_AUDIT.md` (leave working tree uncommitted for independent review).

※進捗ログ・最終完了報告・監査レポート（`STAGE20_STREAMING_TTS_AND_PREEMPTION_AUDIT.md`）の解説本文はすべて日本語で出力してください。
