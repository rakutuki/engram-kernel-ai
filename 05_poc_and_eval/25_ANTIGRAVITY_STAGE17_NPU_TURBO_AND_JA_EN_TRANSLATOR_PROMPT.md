# Stage-17 (v0.5 Track 1): Opt-In NPU Speculative Decoding ("Turbo Booster") Silicon Probe & Integration, Desktop `Arc Pro B70` Bidirectional JA⇄EN Translation `.aimod` Forge, Dynamic Autonomous Glossary Engine (`/v1/glossary/*`), and Incremental Cumulative Live-Stream Translator (`/v1/translate*`)

## 0. Background & Mission

With `engram-kernel-ai v0.4.0` (`tag: v0.4.0`, commit `4dfef6a`, all **29/29 regression suites / 136 checks PASS**, `0 bytes` diff in `poc/ek_core/` across `v0.2.0 -> v0.4.0`), the resident 48 TOPS NPU microkernel, Win32 system tray supervisor (`ek_tray.pyw`), 3-tab `Cockpit v2.1`, and Desktop `Arc Pro B70` Mod Studio are complete.

Now we launch **Stage-17 (`v0.5` Killer Application & Speed Track 1)** with four tightly integrated deliverables designed for both standalone general users and `reverie-core` (and future live-meeting / livestream captioning & 3D avatar speech-bubble overlays):
1. **Track 17-1 — Opt-In NPU Speculative Decoding ("Turbo Booster Module") Silicon Probe & Integration**:
   - Treat Speculative Decoding as an **opt-in performance booster module** (`speculative_mode: "off" | "auto" | "prompt_lookup" | "draft_model"`) that is **exempt from the `< 2.0 GB` base microkernel RAM ceiling when enabled** (allowing up to `+650 MB` booster budget, i.e., `<= 2.65 GB` Working Set when Turbo is ON, while keeping `speculative_mode="off"` strictly under the existing `< 2.0 GB` / `< 1.75 GB` ceilings!).
   - Probe **both** zero-memory `prompt_lookup` (`ov_genai` Prompt-Lookup Decoding) AND a `52,224`-vocab surgically aligned draft model (`Qwen3-0.6B-52K-INT4`, sliced with `vocab_surgery.py` so token IDs `0..52223` match 100% `0-ULP` with `balanced` 28L & `ultra-slim` 24L!) across `Draft=NPU` and `Draft=CPU` **with 2-Slot LoRA (`AdapterConfig`) active** on real 48 TOPS `Intel(R) AI Boost` NPU.
   - Integrate the verified fastest mode(s) into `DirectHALCoreAdapter`, `POST /v1/core/turbo_config`, `ek_tray.pyw` right-click menu (`Turbo Speculative Mode`), and `Cockpit` header `[ Turbo ]` toggle!
2. **Track 17-2 — Forge Official General-Purpose Bidirectional JA⇄EN Translation Cartridge (`skill_translate_ja_en.aimod`, `Slot-B: domain`) on Desktop `Arc Pro B70`**:
   - Author `poc/studio_recipes/skill_translate_ja_en.json` as a **`Slot-B (domain)`** dual-core (`28L` + `24L`) cartridge so it works **both** standalone as a pure, zero-preamble general JA⇄EN translator AND stacked alongside a `Slot-A` Persona LoRA (`reverie-core` character voice explaining translated screen/speech content at `Σα <= 1.00`)!
   - Forge real dual-core Top-4 `r=16` LoRAs + `4 KiB` Control Vectors on Desktop `Arc Pro B70` (`31.16 GB GDDR6`, mandatory `finally:` `:8080` restore & `/health == 200` check) and install `runtime/mods_shelf/skill_translate_ja_en.aimod`.
3. **Track 17-3 — Zero-Training Dynamic Autonomous Glossary Engine (`/v1/glossary/*`) & Incremental Cumulative Translator (`/v1/translate` & `/v1/translate/session`)**:
   - Build a `< 0.5 ms` dynamic glossary manager allowing users, Cockpit UI, or `reverie-core` autonomously to upsert/remove specialized technical or fictional game terms (`source_term`, `target_term`, `scope`, `priority`) at runtime and export any scope as a pure-data `glossary_<scope>.aimod`.
   - Build a low-overhead direct translation endpoint (`POST /v1/translate`, bypassing triage pass for minimum TTFT) AND a **stateful live-meeting / livestream incremental cumulative revision endpoint (`POST /v1/translate/session`)** returning `committed_text`, `provisional_text` (cumulatively refined as new audio/text chunks arrive, accelerated by Prompt-Lookup / Turbo prefix reuse!), and duplicate-free `tts_commit_delta` (emitting newly stabilized clauses once for downstream TTS!).
4. **Track 17-4 — Cockpit `Translate & Glossary` Live Playground, 48 TOPS NPU Benchmark & Suite #30 (`30/30` Suites / `141` Checks PASS)**.

## 1. Non-Negotiable Hard Invariants

1. **Layer-0 (`poc/ek_core/`) 0-Byte Diff & Zero-Dependency Freeze**:
   - `git diff v0.2.0 -- poc/ek_core/` and `git diff -- poc/ek_core/` MUST remain **0 bytes**.
   - Add **0** extra packages to `poc\.venv`.
   - All `75/75` Stage-8 `.aimod` files AND all `39/39` existing Stage-15 showcase `.aimod` files MUST remain SHA-256 identical (adding the new verified pure-data `runtime/mods_shelf/skill_translate_ja_en.aimod` brings official shelf dual-core LoRA Mods from 3 to 4!).
2. **Operational, Desktop `:8080`, Security & Privacy Invariants**:
   - Loopback-only guard (`127.0.0.1` / `::1` -> `HTTP 403` otherwise) on `/v1/core/turbo_config`, `/v1/glossary/*` mutations, and `/v1/translate*`.
   - Whenever Desktop `Arc Pro B70` pauses `:8080` for XPU LoRA training (or if `:8080` is used for zero-leak dataset expansion), wrap B70 SSH work in a mandatory `finally:` block that detached-restarts `START-HERE59.bat` and verifies `http://127.0.0.1:8080/health` returns `HTTP 200 OK` (`loaded: true`).
   - Never run blanket `taskkill /IM python.exe` or `pythonw.exe`; trigger **0** browser popups; leave `HKCU\...\Run` clean; restore `runtime/gateway_config.json` to clean `balanced` baseline at end of CI (recording how to persist `"speculative_mode": "auto"` in `gateway_config.json` / Cockpit for daily use).
   - **0** private LAN IPs (`192.168.*`, `10.*`, `172.16-31.*`), OS usernames, or Simplified-CN characters in any added/modified repo file, recipe, or `.aimod` manifest/DB (`PRIVATE_IP_RE == 0` hits).

## 2. Step-by-Step Implementation & Execution Plan

### Track 17-1: Opt-In NPU Speculative Decoding ("Turbo Booster") Silicon Probe & Runtime Integration
1. **Silicon Probe (`poc/poc_b_socket/npu_speculative_turbo.py`)**:
   - Test `openvino_genai==2026.5.1` speculative acceleration options on `Core Ultra 7 258V` (`Intel(R) AI Boost` 48 TOPS NPU) **both with `enable_lora_slots=False` and `enable_lora_slots=True` (`MODE_STATIC_RANK` 2-Slot LoRA active!)**:
     - **Mode 1 (`prompt_lookup`, `+0 MB` RAM)**: Probe `GenerationConfig` with `prompt_lookup=True` (`num_assistant_tokens=4`, `max_ngram_size=3`) on `NPU` (`balanced` 28L & `ultra-slim` 24L), measuring `tok/s` on (a) fresh EN⇄JA translation (`30`, `80`, `160` tokens), (b) glossary-heavy translation, and (c) **incremental cumulative re-translation** (where the previous partial translation draft is included in the prompt!).
     - **Mode 2 (`draft_model`, Booster RAM budget `<= +650 MB`)**:
       - Build or slice a `52,224`-vocab token-ID-aligned draft IR (`poc/.cache/ov_models/qwen3-0.6b-52k-int4-ov`, using Stage-12's exact `52,224` vocab mapping from `qwen3-1.7b-52k-triage-v2-int4-ov` so every token ID `0..52223` matches 100% and Simplified-CN tokens remain `0`!).
       - Probe `ov_genai.draft_model(draft_dir, draft_device)` across `draft_device="CPU"` (Lion Cove P-cores + NPU Target) and `draft_device="NPU"` (NPU Draft + NPU Target), testing compatibility with `PREFILL_HINT="DYNAMIC"` and `AdapterConfig` (`MODE_STATIC_RANK`).
   - **Honest Empirical Selection & Safe Fallback**:
     - Record exact `tok/s`, TTFT, Working Set MB, and greedy output equivalence across every probed combination!
     - Define `"auto"` mode to automatically pick the fastest verified stable accelerator for the current call (e.g., `draft_model` when compatible/faster on fresh generation + `prompt_lookup` on cumulative prefix revision or when `AdapterConfig` is active, cleanly falling back without crash if a driver combination is unsupported).
2. **Runtime, Tray & Cockpit Wiring (`DirectHALCoreAdapter`, `ek_daemon.py`, `ek_tray.pyw`, `ui_cockpit.html`)**:
   - Add `--speculative-mode {off,auto,prompt_lookup,draft_model}` to `ek_cli.py serve` / `chat` (and `speculative_mode` support in `gateway_config.json`).
   - Expose `GET / POST /v1/core/turbo_config` (loopback-only: dynamically toggling `speculative_mode` without restarting the HTTP server — reloading the HAL pipeline cleanly under `_lock` only when switching `draft_model` ON/OFF, or toggling `GenerationConfig.prompt_lookup` in `0.05 ms`!), surface `turbo_status` in `GET /v1/status`, add `Turbo Speculative Mode` toggle in `ek_tray.pyw` menu, and add a `[ Turbo ]` pill toggle in `Cockpit` header.

### Track 17-2: Forge Official General JA⇄EN Translation `.aimod` (`skill_translate_ja_en.aimod`) on Desktop `Arc Pro B70`
1. **Author Zero-Leak Recipe (`poc/studio_recipes/skill_translate_ja_en.json`)**:
   - Set `mod_id: "official.studio.skill_translate_ja_en"`, `slot_role: "domain"` (Slot-B), `default_alpha: 0.75` (with 2-slot stacking guidance `0.45` alongside any `Slot-A` Persona), `cvec_weight: 0.05`, `override_mode: "blend"`.
   - Include `12` high-craft bidirectional (`6` EN→JA + `6` JA→EN) `seed_examples` spanning: (1) technical documentation / error messages with code tokens & `{0}` / `%s` placeholders, (2) game dialogue & quest lore with fictional proper nouns in `verified_facts`, (3) spoken meeting / livestream utterances, and (4) natural everyday chat — enforcing **zero conversational preamble** (output ONLY the translation unless a Slot-A persona prompt asks for commentary), **100% verbatim preservation of `[VERIFIED_FACTS]` / `[GLOSSARY_STRICT]` terms & numeric values**, and **0% Simplified-CN**.
2. **Dual-Core Forge on Desktop `Arc Pro B70` (`b70-ssh`)**:
   - Expand to `180–220` quality-filtered bidirectional pairs via Desktop `:8080`, forge **both** `qwen3-1.7b-52k` (`28L`) and `ek-1.16b-52k` (`24L`) Top-4 `r=16` LoRAs + `4 KiB` CVecs on `Arc Pro B70`, verify `:8080` auto-restores to `HTTP 200 (loaded: true)`, run 6-gate pure-data/finite-tensor/zero-leak audit, and install to `runtime/mods_shelf/skill_translate_ja_en.aimod`.

### Track 17-3: Dynamic Autonomous Glossary Engine (`/v1/glossary/*`) & Incremental Cumulative Stream Translator (`/v1/translate*`)
1. **Dynamic Glossary Engine (`poc/poc_a_router/glossary_engine.py`, `0 B` `ek_core` diff)**:
   - Manage zero-training runtime glossary entries (`source_term`, `target_term`, `direction`: `"both" | "en2ja" | "ja2en"`, `scope`: `"global"` or tag such as `"game:starlight"`, `notes`, `updated_at`) persisted in `runtime/dynamic_glossary.json` (zero PII) + in-memory longest-match span scanner (`< 0.5 ms` lookup per query, case-insensitive ASCII boundary-aware + CJK substring matching).
   - Endpoints (loopback-only):
     - `GET /v1/glossary` (filterable by `scope`)
     - `POST /v1/glossary/upsert` (single or batch term registration — callable by user UI or autonomously by `reverie-core`!)
     - `POST /v1/glossary/delete`
     - `POST /v1/glossary/export_aimod` (compiles a scope's glossary terms into a standalone pure-data `glossary_<scope>.aimod` via `compile_aimod_fast` with `override_mode="replace"` and optionally registers it on `ModShelf`!).
2. **Direct & Incremental Cumulative Translation Service (`poc/poc_a_router/translation_service.py` + `POST /v1/translate` & `POST /v1/translate/session`)**:
   - **`POST /v1/translate` (Fast Direct Oneshot & SSE)**:
     - Accepts `{text, source_lang="auto", target_lang="ja"|"en", scopes=["global", ...], style_mode="literal_clean"|"persona_explain", stream=False}`.
     - Automatically detects EN vs JA when `source_lang="auto"`, scans matched glossary terms from `glossary_engine` + active mounted `.aimod` L1/L2 memory, temporarily binds `skill_translate_ja_en` in Slot-B (preserving Slot-A Persona at normalized `Σα <= 1.00` when `style_mode="persona_explain"`, or muting Slot-A when `style_mode="literal_clean"`!), and runs direct single-pass NPU generation (zero triage pass overhead!).
   - **`POST /v1/translate/session` (Live Meeting / Livestream Incremental Cumulative Revision)**:
     - Accepts `{session_id, chunk_text, target_lang="ja"|"en", scopes=["global", ...], is_utterance_end=False, reset=False}`.
     - Appends `chunk_text` to the session's active source clause buffer while keeping the last `2` finalized sentence pairs as rolling context.
     - Feeds `(rolling_context + accumulated_source_buffer + previous_provisional_translation)` to NPU (leveraging Prompt-Lookup / Turbo prefix acceleration so unchanged prefix tokens verify in bulk!) to produce an updated full-buffer translation that naturally revises earlier SOV/SVO word-order guesses as new words arrive!
     - **Local-Agreement-2 & Clause-Lock Splitter**: Compares the previous iteration's translation with the new translation at punctuation / word / character-clause boundaries: any prefix clause stable across `2` consecutive chunks (or all text when `is_utterance_end=True`) advances into `committed_text` and emits its exact new substring **once** in `tts_commit_delta`, while the remaining mutable tail is returned in `provisional_text`!

### Track 17-4: Cockpit `Translate & Live-Stream` Tab/Card, 48 TOPS NPU Benchmark & Suite #30 (`30/30` Suites / `141` Checks PASS)
1. **Cockpit UI Update (`poc/poc_a_router/ui_cockpit.html`, Single-File Offline `< 98 KB`, `0` External URLs)**:
   - Add header `[ Turbo ]` speculative mode selector/pill, and add a **`Translate & Glossary`** view tab featuring: (a) instant JA⇄EN translator (`Clean` vs `Persona Explain`), (b) 1-click **Live Incremental Stream Simulator / Caption Box** rendering `committed_text` (solid) + `provisional_text` (highlighted live revision) + `TTS Queue` log, and (c) Dynamic Glossary quick-add table + `[ Export as .aimod ]` button.
2. **Real 48 TOPS NPU Benchmark & Suite #30 (`poc/poc_a_router/run_stage17_npu_turbo_and_translator.py`)**:
   - Benchmark on live `Intel(R) AI Boost` 48 TOPS NPU:
     1. **Speculative Turbo Probe Matrix**: Compare `off` vs `prompt_lookup` vs `draft_model` (`NPU`/`CPU`) across short/medium/long translations and incremental cumulative re-translation (reporting exact `tok/s`, speedup `×`, TTFT, and Working Set MB).
     2. **Translation Quality & Dynamic Glossary Override**: Test 12 bidirectional JA⇄EN sentences (technical, game dialogue, UI placeholders `{0}`, spoken meeting) showing `100%` placeholder/number preservation, `0%` unwanted preamble, and **`0% -> 100%` instant adherence** when 5 fictional/domain terms are injected via `POST /v1/glossary/upsert` (`< 1 ms`)!
     3. **2-Slot Persona + Translation Composition**: Mount `persona_warm_partner` (Slot-A) + `skill_translate_ja_en` (Slot-B, normalized `Σα = 1.00`) and verify natural partner-voiced Japanese explanation of an English screen quote!
     4. **4-Chunk Simultaneous Meeting Utterance Simulation**: Feed an English sentence with late negation/condition in 4 sequential chunks (`"We decided not to..."` -> `"...cancel the deployment..."` -> `"...until the security audit..."` -> `"...is fully approved."` with `is_utterance_end=True`), verifying smooth cumulative revision in `provisional_text` and **zero duplicate/contradictory emission in `tts_commit_delta`**!
   - Implement **Suite #30 (`--self-check`, 5 fast deterministic checks)** and run **all 30/30 regression suites (`141` checks)** to `100%` PASS (`poc/ek_core/` `0-byte` diff, `75/75` Stage-8 + `39/39` Stage-15 `.aimod` SHA-256 unchanged, Desktop `:8080/health == 200 OK`, `PRIVATE_IP_RE == 0`).
   - Write the complete Japanese audit report to `05_poc_and_eval/results/STAGE17_NPU_TURBO_AND_JA_EN_TRANSLATOR_AUDIT.md` (leave uncommitted for review).

※進捗ログ・最終完了報告・監査レポート（`STAGE17_NPU_TURBO_AND_JA_EN_TRANSLATOR_AUDIT.md`）の解説本文はすべて日本語で出力してください。
