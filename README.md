[English](./README.md) | [日本語](./README.ja.md)

# engram-kernel-ai (`v1.0.0` GA — Production-Ready Microkernel Modding AI)

**Minimal Core, Maximal Moddability.** — *Decouple reasoning from monolithic weights: run a sub-1GB microkernel on your laptop NPU (with automatic GPU/CPU fallback) and hot-swap pure-data `.aimod` cartridges for domain knowledge, live OCR/translation, and agent triage in `0.013 ms`.*

> *"One Cartridge, Any Engine Tier" — Keep the core focused on reasoning, abstention, routing, and tool orchestration; attach knowledge, language, persona, and domain skills externally as pure-data mods that scale unchanged from thin-and-light laptops to desktop GPUs.*

![engram-kernel-ai Architecture Overview](./06_reports/assets/engram_kernel_architecture_overview.svg)

---

## Why Modding AI? (30-Second Overview)

Monolithic LLMs bake fragile facts, languages, and personas into a single heavy weight matrix—hogging RAM, CPU/GPU compute, and battery from your IDE, meetings, and creative workflows while requiring full reloads whenever you switch tasks or voices.

`engram-kernel-ai` separates AI into a **frozen microkernel reasoning engine** and **pluggable pure-data `.aimod` cartridges**:

- **One Cartridge, Any Engine Tier**: The exact same `.aimod` package (UTF-8 `.egm` Engram slots, SQLite FTS5 hybrid `.db`, `Sidecar LoRA r=16`, and `4 KiB` Control Vector) runs unmodified across NPU (`Tier-S`), iGPU/dGPU, and larger engine tiers.
- **Pure-Data Security Boundary (`0` Executables)**: `AimodLoader.verify_pure_data_safety` strictly rejects executables/scripts (`.dll`, `.exe`, `.so`, `.pyd`, `.ps1`, `.bat`), preventing code execution inside community mods.
- **`0%` 3D-GPU NPU Residency**: Runs on the Intel AI Boost (48 TOPS) NPU while leaving your `Arc 140V` / dGPU completely free for games, video calls, or creative rendering.
- **Automatic `NPU → GPU → CPU` Fallback**: No Copilot+ NPU? `SETUP-ENGRAM.bat` silently probes your hardware and automatically falls back from `NPU` to `GPU` to `CPU` on standard Windows PCs.
- **Zero-Bloat Layer-0 Core**: `poc/ek_core/` stays pure Python stdlib + `numpy` + `xxhash` (`0 bytes` modified from `v0.2.0` through `v0.8.0`, `v0.9.0`, `v0.10.0`–`v0.15.0`, and `v1.0.0` GA).

---

## 3-Step Windows Quickstart

1. **Clone the repository**
   ```powershell
   git clone https://github.com/rakutuki/engram-kernel-ai.git && cd engram-kernel-ai
   ```
2. **Bootstrap runtime environment** *(creates lightweight venv, downloads/prepares core weights, and runs silent `NPU → GPU → CPU` device probe)*
   ```powershell
   SETUP-ENGRAM.bat
   ```
3. **Launch zero-console tray & Native Desktop GUI** *(opens the zero-browser Native Desktop Cockpit in `< 0.2 s` with live NPU boot progress and 1-click `日本語 ⇄ English` switching — uses `~20 MB` while open and frees `100%` (`0 MB`) when closed to tray; optional Web Mod Studio remains available at `http://127.0.0.1:18080/ui` or reopen anytime via `OPEN-ENGRAM-GUI.bat`)*
   ```powershell
   START-ENGRAM-TRAY.bat
   ```

| Default Hotkey | Action |
| --- | --- |
| `Alt+Shift+T` | Spatial screen OCR & click-through translation HUD (`0%` 3D-GPU) |
| `Alt+Shift+H` | Toggle click-through HUD overlay visibility |
| `Alt+Shift+V` | Toggle opt-in voice interpreter capture (Mic / WASAPI Loopback) |
| `Alt+Shift+M` | Mute / unmute TTS read-aloud with immediate Barge-In flush |

---

## Verified Benchmarks (Lunar Lake / Intel AI Boost 48 TOPS NPU & Arc 140V GPU)

All numbers below are directly measured on real hardware across Stage 1–36 GA certification audits (see [`docs/RESEARCH_CHRONOLOGY_JA.md`](./docs/RESEARCH_CHRONOLOGY_JA.md) for full methodology and raw audit links).

| Capability | Verified Result | Notes |
| --- | --- | --- |
| **`v1.0.0` ABI/API Freeze, `EK-Bench-v1.0` (400Q) & 10K-Turn Soak (`v1.0.0` GA)** | **`400/400` 7-Axis PASS · `10,000` turns `0` leaks · `60/60` suites** | Frozen `.egm` ABI v1.0 (bit-exact with `v0.1`), Forward-Tolerant `.aimod` Schema v1.0, 61 HTTP/SSE routes, 11 MCP tools, 3-language SDK v1; live NPU (`3/3` fictional block, `2/2` counterfactual replace, `0.388 ms` unmount) + Arc 140V `tier-m-4b` (`anchor_only` promotion, SHA-256 identical `.aimod`); 10K-turn soak (`-61.22 MB` WS drift, `0` GDI/USER/handle/thread leaks, `0` exceptions/deadlocks) |
| **Track C Async Dual-Brain & Zero-Dep 3-Language SDK v1 (`v0.15.0`)** | **`11.7 ms` ack (`< 650 ms`) · `0 ms` progress block · C#/Py/TS SDKs** | `/v1/jobs/*` background ticket orchestration with `TurnTakingGate` (`0` VAD/TTS/`strict_silence` collisions), 11 MCP tools, and symmetric 17-method zero-dependency C# (`.NET 8`), Python, and TypeScript SDKs |
| **Auto-Forge Studio v3 & 8-Gate `lint-mod` (`v0.14.0`)** | **4 Pack Types · 8/8 Quarantine Gates · SHA-256 Manifest** | Turnkey CLI/API forging for `knowledge`, `roleplay_world`, `persona_skill`, and `model_roster` packs (`manifest_version: "1.0"`), 8-gate static/probe linter (`ek_cli.py lint-mod`), and 1-click crystallized knowledge promotion |
| **`Tier-M` (`4B–8B` GPU) Parity & VRAM-Pinned Engram (`v0.13.0`)** | **Same SHA-256 `.aimod` · `16K` ctx · STFQ NPC Multiplexer** | Official `tier-m-4b` / `tier-m-8b` GPU profiles with `pin_engram_to_device()`, automatic `anchor_only` DialogueBank promotion on `>=3B`, cross-tier LoRA isolation, and multi-tier adapter forging |
| **Hybrid Tier-Aware `DialogueBank`, `UtteranceBridge` & 5-Subroute RP (`v0.12.2`)** | **`11–14 ms` avg instant RP · `mode="auto"` (`<=2B` / `>=3B`)** | Tier-aware `DialogueBank` (`hybrid_bank_first` on `<=2B`, automatic `anchor_only` switch on `>=3B`, `priority`-ranked Stage-2 triggers), deterministic `UtteranceBridge` (`< 0.2 ms`), 5-subroute `RoleplayWorldEngine` with data-driven domain-focus L2 grounding & romance-drift suppression, multilingual `PersonaBridge` section markers & canonical alias lookup, multi-layer OpenVINO `Sidecar LoRA`, and `:18088` port isolation with `--startup-nonce` |
| **Native Beginner Game Launcher GUI & Dialogue Quality Hardening (`v0.10.6`)** | **`ek_cli.py game-gui` · Anti-Loop RP · Tone-Locked 1.7B** | High-DPI dark `tkinter` launcher with foreground surfacing, small NPU (`arch < 4000`) auto-avoidance, opening-line Japanese tone/gender inference for generated NPCs, unquoted narration/stray-English/register-drift filters, per-turn randomized `rng_seed` + self-repetition guard, `jinja2` + pure-Python Qwen3 ChatML fallback, pure-ASCII CRLF `.bat`, `py -0p` Python `3.11–3.13` discovery, and PEP 562 lazy imports |
| **Game Roleplay World Engine & Coexistence (`v0.10.0`)** | **`mod_kind: "roleplay_world"` · `0` VRAM** | Data-driven 3-tier `PersonaBridge` (`persona_rules.json`), tolerant Custom OpenAI-compatible path/key + `READY` probe fast-path, `--game-safe` / `START-ENGRAM-GAME.bat` (`NPU 28L -> Intel GPU 28L -> CPU 28L 4-6T BelowNormal`) |
| **Frontline Agentic Triage & Tool Guard (`v0.9.0`)** | **`100.0%` (`36/36`) · `-77.8%` upstream calls** | 6-axis 108-turn real-NPU audit: `local_first` tool calling (`0` fabricated args, `3 ms` destructive hold), `model_roster.aimod` 4-worker routing, `0` offline guessing (`450.2 ms` median) |
| **Pre-Crystallized `.aimod` Pure-NPU Grounded Q&A** | **`87.5%` (`21/24`)** | `2.86 MB` 36-topic pack, **`0` external LLM**, **`100%` (`6/6`)** hallucination guard, **`0.58 ms`** Shelf Auto-Recall (`83.3%`, `32.0 tok/s`), **`+4.4 MB`** RAM delta |
| **On-Demand SSD Deep Vault (`30.5 GB` `Qwen4` `mmap`)** | **`0.0 MB` idle/evicted RAM** | 1-time cold extraction (`~3.46 GB` Private RAM, `--cpu-moe` Vulkan Hybrid) -> `.aimod` crystallization -> **`~0.51 s` TTFT** pure-NPU paraphrased recall; `3,584 MB` hard clamp & `0%` iGPU in 3D-game coexist mode |
| **2-Slot LoRA Hot-Swap** | **`0.013 ms`** | `0` graph recompiles (`compile_count = 1`, `MODE_STATIC_RANK`) |
| **0%-GPU Spatial Screen OCR** | **`55.0 ms`** warm average | Win32 GDI + warm WinRT `Windows.Media.Ocr`, `0%` 3D-GPU load |
| **Sentence-Streaming TTS + 50 Hz Lip-Sync** | **`867 ms`** first-audio-ready | **`3.39×` faster** than full-response wait (`2,934.8 ms`), `0` dropped/duplicate chars |
| **Single-NPU `P2 → P0` 1-Token Preemption** | **`41.88 ms`** | `0` recompiles, `0` KV corruption, live cooperative yield |
| **3D Gaming UMA Coexistence (`Arc 140V` load)** | **`5.33×` fewer `<30 FPS` drops** | **`-1.32 GB`** Private RAM saved under sustained GPU load |
| **Dual-Core 52K Profile — `balanced`** | **`28L` `1.52B` · `~30.6 tok/s`** | `< 2.0 GB` Working Set (default general-purpose NPU core) |
| **Dual-Core 52K Profile — `ultra-slim`** | **`24L` `1.16B` · `~39.4–44.5 tok/s`** | `~1.70 GB` Working Set (3D gaming coexistence profile) |

---

## Key Features

- **Hybrid Tier-Aware `DialogueBank`, `UtteranceBridge`, 5-Subroute Roleplay & `:18088` Isolation (`v0.12.2`)**: Pure-data `dialogue_bank.json` with `mode="auto"` and `priority`-ranked Stage-2 topic triggers delivers **`11–14 ms` average instant responses** on `<= 2B` cores (`hybrid_bank_first`) and automatically switches to `anchor_only` on `>= 3B` cores without cartridge edits; adds data-driven domain-focused L2 fact grounding & romance-drift suppression for Stage-3 freeform replies, deterministic `UtteranceBridge` localization, 5-subroute `RoleplayWorldEngine` dispatch (probe, JSON planner, 2nd-person dossier, `[mood]` multibeat walk-up, grounded chat), multilingual `PersonaBridge` section headers & alias lookup, multi-layer OpenVINO `Sidecar LoRA`, and `:18088` game-launcher port isolation with `--startup-nonce`.
- **Native Beginner Game Launcher GUI & Dialogue Quality Hardening (`v0.10.6`)**: `poc\ek_cli.py game-gui` provides a zero-dependency, high-DPI dark `tkinter` companion launcher with foreground surfacing, automatic `TCL_LIBRARY`/`TK_LIBRARY` repair, small legacy NPU (`arch < 4000`) auto-avoidance, PII-masked crash & HTTP error diagnostics, manual `Auto / NPU / GPU / CPU` switching, a 1-click speed test, and 1-click clipboard copy cards. Roleplay synthesis adds opening-line Japanese gender/personality/register inference for generated NPCs, unquoted stage-direction stripping, stray lowercase English & casual-register guards, topic-gated lore injection, per-turn randomized `rng_seed` (`top_p=0.80`/`top_k=24`/`repetition_penalty>=1.15`), and self-repetition retries, alongside `jinja2` + pure-Python Qwen3 ChatML fallback and PEP 562 lazy imports.
- **Generic Roleplay World Engine, 3-Tier `PersonaBridge` & Game-Safe Coexistence (`v0.10.0`)**: Mount any pure-data `mod_kind: "roleplay_world"` `.aimod` cartridge with declarative `persona_rules.json` (3-tier gender/rank/tone/relationship distillation, sanitizer & anti-parroting/pronoun retry guard), tolerant Custom OpenAI-compatible client paths & optional API keys with an instant `READY` connection-probe fast-path, and `--game-safe` / `START-ENGRAM-GAME.bat` (`NPU 28L -> Intel GPU 28L -> CPU 28L 4-6T BelowNormal`) to keep 3D games smooth on both Copilot+ and standard gaming PCs.
- **Frontline Agentic Receptionist, Local Tool Guard & `model_roster.aimod` (`100.0%` `36/36`, `-77.8%` Upstream Calls)**: `tools_triage_mode="local_first"` handles local read/write tool schemas directly on the 1.7B NPU with a 2-gate anti-fabrication & destructive-action `ASK_USER` guard (`0` invented file paths, `3 ms` destructive confirmation hold), routes heavy math/code/vision/security tasks dynamically across hot-swappable `model_roster.aimod` worker cards with `Tier3PIIScrubber`, and returns honest `ABSTAIN_CAPABILITY` explanations (`0` guessing) when offline.
- **Pre-Crystallized `.aimod` Pure-NPU Grounded Synthesis (`87.5%` `21/24`, `0` External LLM)**: Mount a `2.86 MB` 36-topic pure-data knowledge pack (`+4.4 MB` RAM) to answer technical engineering questions directly on the 48 TOPS NPU with **`100%` (`6/6`)** out-of-cartridge hallucination blocking, **`0.58 ms`** Shelf Auto-Recall (`83.3%` at `32.0 tok/s`), and zero external inference server calls.
- **On-Demand SSD Deep Vault (`30.5 GB` `Qwen4` `mmap` + `--cpu-moe` Vulkan Hybrid)**: Keep **`0.0 MB` idle/evicted RAM** until an unseen query arrives; run a 1-time cold extraction (`~3.46 GB` Private RAM), purify via `CJKPurityGate` (`0` Simplified-CN), crystallize into `.aimod`, and serve all subsequent paraphrased queries directly on the NPU at **`~0.51 s` TTFT** (automatic `3,584 MB` Win32 hard clamp & `0%` iGPU in 3D-game coexist mode).
- **Batch `.aimod` Knowledge Pack Forging CLI (`forge_aimod_via_architecture.py` & `mod_studio.py`)**: Distill structured topic specs (such as [`05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json`](./05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json)) from **any OpenAI-compatible `/v1` teacher server** (`llama-server`, `vLLM`, `LM Studio`, etc. via default `--teacher-profile current`) — with optional `ArcHitecture` Cockpit profile switching, Japanese correction, and `ControlVector` orchestration — into resumable, verified pure-data `.aimod` cartridges (`0` Simplified-CN via `CJKPurityGate`).
- **Zero-Browser Native Desktop GUI & Win32 Tray Supervisor (`~20 MB` Open / `0 MB` Closed)**: Instant `< 0.2 s` dark-slate Tkinter/ttk cockpit with live NPU boot progress, 1-click live `日本語 ⇄ English` UI switching, core profile toggle (`balanced` ⇄ `ultra-slim`), 2-Slot LoRA mixer (`Σα ≤ 1.05`), `.aimod.zip` pure-data importer, SSD Deep Vault controls, JA⇄EN translator/glossary, and 6-check Setup Doctor — closing the window frees `100%` of UI RAM while keeping Engram resident in the system tray (optional Web Mod Studio stays live at `http://127.0.0.1:18080/ui`).
- **Ready-to-Use Japanese & English Conversation Cartridges (`Slot-A`)**: Bootstrap automatically compiles pure-data `ja_conversation.aimod` (default) and `en_conversation.aimod` onto `runtime/mods_shelf/` — mount `en_conversation.aimod` in 1 click from the Mod Shelf to hot-swap `Slot-A` (`base_lang`) to natural English chat and self-introduction with `0` graph recompiles.
- **Auto Game Mode (`AutoGameWatcher`)**: Hysteresis-guarded Win32 process watcher automatically shifts from `balanced` to `ultra-slim` when a 3D game or editor launches, then restores cleanly on exit.
- **Real-Time Translation & Dynamic Glossary**: `Slot-B` bidirectional JA⇄EN translation cartridge with `< 0.1 ms` runtime terminology anchoring and duplicate-free incremental TTS commits.
- **Sensory I/O & 3D Avatar Event Bus (`/v1/hud/events`)**: Zero-extra-dependency SSE stream carrying spatial screen OCR blocks, `gaze_target_xy`, `emotion_hint`, and `50 Hz` `rms_envelope_50hz` + `viseme_peaks` lip-sync frames.
- **1-Hop Delegation & PII Scrubber**: Star-topology `HostRouterFSM` with `Tier3PIIScrubber` (irreversible secret masking + bidirectional `<LOCAL_PATH_N>` restoration) and local skill crystallization (`99_user_crystallized.aimod`).

---

## Ecosystem & Documentation

- **Companion App — `reverie-core`** (2.5D Resident Companion): Pairs over `/v1/hud/events` SSE and `/v1/voice/*` for real-time lip-syncing avatar companionship and background task delegation.
- **Game & App Multi-Language SDK v1 (Zero Dependencies)**: [C# (`.NET 8`)](./sdk/godot_csharp/) · [Python](./sdk/python/engram_kernel_client.py) · [TypeScript](./sdk/typescript/engram_kernel_client.ts) — Single-file, zero-external-dependency clients for non-blocking chat, `< 5 ms` scene-driven mod swaps, 50 Hz HUD SSE, and Track C `/v1/jobs/*`.
- **v1.0 GA Handbook & ABI Compatibility Reference (JA/EN)**: [`./08_manuals/07_V1_0_GA_HANDBOOK_AND_ABI_COMPATIBILITY_JA_EN.md`](./08_manuals/07_V1_0_GA_HANDBOOK_AND_ABI_COMPATIBILITY_JA_EN.md) — SemVer `v1.x` compatibility contract, Forward-Tolerant loader rules, Studio v3 / `lint-mod` commands, and certification guide.
- **v1.0 ABI/Schema/API Freeze Specification (JA)**: [`./docs/STAGE36_V1_0_ABI_AND_API_FREEZE_SPEC_JA.md`](./docs/STAGE36_V1_0_ABI_AND_API_FREEZE_SPEC_JA.md) — Formal SemVer `v1.x` binary/schema/HTTP/SSE/MCP/SDK freeze specification and CI breaking-change guard.
- **Zero-Dependency MCP Server (`v1.0.0`, 11 Tools)**: Run `poc\ek_cli.py mcp --daemon-url http://127.0.0.1:18080` to expose `stdio` JSON-RPC 2.0 tools (`ek_status`, `ek_ask`, `ek_mount_mod`, `ek_switch_profile`, `ek_compile_mod`, `ek_triage_query`, `ek_submit_job`, `ek_job_status`, `ek_cancel_job`, `ek_ready_notifications`, `ek_introspect_mods`) to IDEs and coding agents.
- **Developer Authoring & Ops Manual**: [`./08_manuals/01_DEVELOPER_AIMOD_AUTHORING_TUNING_AND_OPS_MANUAL.md`](./08_manuals/01_DEVELOPER_AIMOD_AUTHORING_TUNING_AND_OPS_MANUAL.md) — Cartridge authoring, tuning, dual-core hot-swap, translation, OCR HUD, streaming voice, and preemption operations.
- **Full Research Chronology & Stage 1–36 Audits (JA)**: [`./docs/RESEARCH_CHRONOLOGY_JA.md`](./docs/RESEARCH_CHRONOLOGY_JA.md) — Complete verbatim engineering log, architecture specs, and hardware audit links from Stage 1 through Stage 36 (`v1.0.0` GA).
- **v1.0 Release Roadmap & ABI Freeze Plan (JA)**: [`./docs/V1_0_ROADMAP_JA.md`](./docs/V1_0_ROADMAP_JA.md) — `Tier-M` GPU parity, turnkey `.aimod` Studio v3, async dual-brain SDK v1, and quantitative `v1.0.0` Go/No-Go exit gates.
- **Clean Public Export Tool**: [`./poc/scripts/export_public_repo.py`](./poc/scripts/export_public_repo.py) — Non-destructive standalone Git exporter and 5-gate leak/size/artifact auditor.

---

## License

Licensed under the **Apache License, Version 2.0** — see [`./LICENSE`](./LICENSE) and [`./NOTICE`](./NOTICE).

> *Note: `engram-kernel-ai` ships code, specs, and tooling only. No proprietary model weights, private runtime configs, or executable `.aimod` artifacts are distributed in this repository.*
