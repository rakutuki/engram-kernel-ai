# Stage-16C+16D (v0.4 UX Finale): Setup Doctor & 1-Click Agent/SDK Onboarding, GUI Mod Studio Async Forge Tab (Live Fact-Token Guard & Colab Bundle Exporter), and Hysteresis-Guarded 3D-Game Auto-Coexistence Mode

## 0. Background & Mission

With Stage-16A+16B (`commit 7fd1cfa`, all **28/28 regression suites / 131 checks PASS**, `0 bytes` diff in `poc/ek_core/`), `engram-kernel-ai` now provides:
- `START-ENGRAM-TRAY.bat` & `poc/poc_a_router/ek_tray.pyw` (64-bit Pure Win32 `ctypes` windowless tray supervisor, `0` GDI handle leaks, 2 MiB×2 rotating logs, UAC-free login auto-start toggle),
- `POST /v1/core/switch_profile` (`balanced` 28L ⇄ `ultra-slim` 24L live NPU hot-switch in `~4.18 s` with `+0.0 MB` peak Working Set spike and `-499.3 MB` steady-state RAM savings), and
- `Cockpit v2` (`POST /v1/mods/tune` `0.132 ms` 2-Slot LoRA Live Mixer with `Σα = 1.00` auto-normalization + `POST /v1/mods/import` 0-byte pre-extraction `.aimod.zip` pure-data quarantine installer).

Now we complete **Stage-16C + Stage-16D — the finale of the `v0.4` GUI & Onboarding Roadmap** (`08_manuals/03_GUI_LAUNCHER_TRAY_AND_COCKPIT_V2_DESIGN_SPEC.md` §2 & §5):
1. **Stage-16C — Setup Doctor & 1-Click Agent/SDK Onboarding (`GET /v1/system/doctor`, `POST /v1/system/doctor/action`)**: Give first-time and multi-PC users a 1-screen, zero-PII diagnostic dashboard checking NPU silicon & OpenVINO runtime, dual-core IR/NTFS ACL/blob cache health, ModShelf & Crystallized Vault status, redacted upstream worker health, and Hermes `engram-local` profile status — paired with 1-click copyable connection snippets for OpenAI SDK, MCP `stdio`, Hermes CLI, and Godot 4 C# (`EngramKernelClient.cs`).
2. **Stage-16D (Part 1) — GUI Mod Studio Tab & Serialized Async Job Runner (`/v1/studio/*`)**: Let creators author or load recipes directly in Cockpit without hand-editing JSON, featuring **real-time `_FACT_TOKEN_RE` missing-token validation** (`POST /v1/studio/validate`), serialized background forging (`POST /v1/studio/jobs` supporting `cpu-fast` and `b70-ssh` with automatic 4-gate pure-data/finite-tensor/zero-leak post-forge verification & shelf registration), and **1-click Colab Forge Bundle `.zip` export** (`POST /v1/studio/export_colab_bundle`) for users without a local B70 GPU.
3. **Stage-16D (Part 2) — Hysteresis-Guarded 3D-Game Auto-Coexistence Mode (`AutoGameWatcher`)**: Using zero-subprocess Win32 `CreateToolhelp32Snapshot` process polling (`< 0.5 ms`), automatically switch the resident NPU daemon from `balanced` (28L) to `ultra-slim` (24L, `persist_config=False`) when a watched 3D engine/game (`Godot*.exe`, `UnrealEditor*.exe`, `Unity.exe`, etc.) runs, with anti-flap enter/exit cooldown hysteresis so rapid Godot F5 playtest restarts never thrash the NPU pipeline!

## 1. Non-Negotiable Hard Invariants

1. **Layer-0 (`poc/ek_core/`) 0-Byte Diff & Zero-Dependency Freeze**:
   - `git diff -- poc/ek_core/` MUST remain **0 bytes**.
   - Add **0** extra packages to `poc\.venv` (stdlib `ctypes`, `winreg`, `zipfile`, `sqlite3`, `threading`, `fnmatch` + single-file zero-CDN `ui_cockpit.html` `< 85 KB` only).
   - All `75/75` Stage-8 `.aimod` benchmark files AND all `39/39` official showcase `.aimod` files in `runtime/mods_shelf/` MUST remain SHA-256 identical at completion (any GUI Studio test cartridges built during verification must use temporary `mod_id` / output directories and be cleaned up after test assertions).
2. **Loopback Security, Operational Continuity & Privacy-by-Design**:
   - Every new diagnostic, studio, and auto-game endpoint (`/v1/system/doctor*`, `/v1/studio/*`, `/v1/core/auto_game_config`) MUST enforce loopback-only origin (`127.0.0.1` / `::1` -> `HTTP 403` otherwise).
   - **Strict Zero-PII Redaction in Doctor & Studio APIs**: `GET /v1/system/doctor` and `/v1/studio/jobs*` MUST scrub private LAN IPv4 addresses (`10.*`, `192.168.*`, `172.16-31.*` -> `<LAN_HOST>`) and Windows user home paths (`C:\Users\<Name>\...` -> `<USER_HOME>\...` or `<REPO_ROOT>\...`) in all returned JSON display strings and copyable snippets so sharing screenshots or diagnostic JSON never leaks PII!
   - Never run blanket `taskkill /IM python.exe` or `pythonw.exe`; never leave `HKCU\...\Run\EngramKernelTray` enabled; trigger **0** browser/Edge popups during automated tests; leave `AutoGameWatcher` defaulting to `enabled: False` and `runtime/gateway_config.json` on `balanced` (`qwen3-1.7b-52k-triage-v2-int4-ov`); confirm Desktop `:8080/health == 200 OK` (`loaded: true`).
   - **0** private LAN IPs, OS usernames, or Simplified-CN characters in any added/modified repository file (`PRIVATE_IP_RE` scan == `0` hits).

## 2. Step-by-Step Implementation & Execution Plan

### Track 16-5: Setup Doctor & 1-Click External Onboarding (`GET /v1/system/doctor` & `POST /v1/system/doctor/action`)
1. **Diagnostic Engine (`poc/poc_a_router/setup_doctor.py` + `ek_daemon.py` routes, loopback-only)**:
   - Implement `run_setup_doctor(runtime: ResidentKernelRuntime) -> dict[str, Any]` (`< 200 ms`, non-disruptive, zero NPU pipeline reload):
     1. **`npu_silicon`**: Inspect `openvino.Core().available_devices`, `NPU` full device name (e.g., `Intel(R) AI Boost`), `openvino` & `openvino_genai` versions, and active `lora_bridge` `MODE_STATIC_RANK` readiness (`ok` / `warn` / `error`).
     2. **`dual_core_models`**: Verify both official profiles (`balanced`: `qwen3-1.7b-52k-triage-v2-int4-ov`, `ultra-slim`: `ek-1.16b-52k-v3-triage-v2-int4-ov`) — checking XML/BIN existence, NTFS ACL readability, Triage-v2 manifest presence, and precompiled `.blob` cache presence under `poc/.cache/ov_cache/`.
     3. **`mods_and_vault`**: Count pure-data `.aimod` packages in `ModShelf`, dual-core LoRA packages, and writable `99_user_crystallized.aimod` overlay health.
     4. **`upstream_and_privacy`**: Probe configured `upstream_url` (fast `350 ms` health/models check) while redacting any private LAN IP in returned `display_url` (`http://<LAN_HOST>:8080/...`), reporting `Tier3PIIScrubber` & `direct_delegate` status.
     5. **`agent_integrations`**: Check whether isolated Hermes profile `engram-local` exists (without reading or altering `default` / `cloud-dev` secrets) and whether `sdk/godot_csharp/EngramKernelClient.cs` & `.agents/skills/aimod-studio/SKILL.md` are present.
     6. **`overall_status`** (`"healthy"` | `"degraded"` | `"action_needed"`) + **`snippets`** (100% PII/IP/username-free copyable blocks using `<REPO_ROOT>` or relative repo commands for `openai_python`, `curl_chat`, `mcp_servers_json`, `hermes_cli`, and `godot_csharp`).
   - Implement `POST /v1/system/doctor/action` (loopback-only) supporting safe non-destructive actions:
     - `{"action": "rescan_shelf"}`: Re-scans `ModShelf` directories and returns updated counts.
     - `{"action": "ensure_hermes_profile", "dry_run": bool}`: Runs `setup_hermes_dogfood.py` isolated `engram-local` profile check/sync while guaranteeing `default` / `cloud-dev` profiles remain untouched.

### Track 16-6: GUI Mod Studio API & Serialized Async Job Runner (`/v1/studio/*`)
1. **Studio Endpoints in `ek_daemon.py` (backed by `poc/scripts/mod_studio.py`, loopback-only)**:
   - **`GET /v1/studio/recipes`**: Return clean metadata + seed templates from `poc/studio_recipes/*.json` so the GUI can populate a starter template with 1 click.
   - **`POST /v1/studio/validate`**: Validate a draft recipe dict in `< 20 ms` without writing to repo:
     - Check required fields, `slot_role in ("base_lang", "domain", "none")`, zero private IP / OS user path / Simplified-CN / benchmark token leaks, and run `_item_passes_quality_and_zero_leak` on every `seed_examples` entry.
     - Return `{"valid": bool, "seed_results": [{"index": i, "ok": bool, "reason": str, "required_fact_tokens": [...], "missing_fact_tokens": [...]}], "warnings": [...]}` (emitting a helpful non-blocking warning if `slot_role == "domain"` and `default_alpha > 0.60`, recommending `0.45–0.55` for 2-slot stacking!).
   - **`POST /v1/studio/jobs` & `GET /v1/studio/jobs` / `GET /v1/studio/jobs/<job_id>`**:
     - Run at most `1` active forge job at a time (`HTTP 409 job_already_running` if busy) on a background daemon thread.
     - Write recipe to `poc/.cache/mod_studio/gui_jobs/<job_id>/recipe.json` (plus any inline `knowledge_markdown` text saved to `poc/.cache/mod_studio/gui_jobs/<job_id>/assets/knowledge.md` so users can paste Markdown knowledge directly in the GUI without manual file creation!).
     - Support `backend in ("cpu-fast", "b70-ssh")`, `expand_count` (`0..240`), `train_steps` (`default 320`), and `install_shelf` (`bool`, targeting a configurable shelf dir or `runtime/mods_shelf/`).
     - Automatically run post-forge verification (`verify_studio_pure_data_strict`, zero `-wal`/`-shm`, finite `np.isfinite` check across all dual-core `.safetensors`, and `_PRIVATE_IP_RE == 0` on `manifest.json`), trigger `ModShelf` rescan when installed, and redact all logs via `redact_b70_text`.
   - **`POST /v1/studio/export_colab_bundle`**:
     - Given a validated draft recipe (and optional inline `knowledge_markdown`), build an in-memory or `poc/.cache/mod_studio/colab_bundles/<slug>_colab_bundle.zip` containing `recipe.json`, `assets/` (if any), `Stage15_Aimod_Mod_Studio_Colab.ipynb`, and a short `README_COLAB_FORGE.txt`, returning `zip_base64`, `filename`, and `size_bytes` (zero private IP / OS username asserted!) for 1-click browser download.

### Track 16-7: Hysteresis-Guarded 3D-Game Auto-Coexistence Watcher (`AutoGameWatcher`)
1. **Zero-Subprocess Win32 Process Watcher & Hysteresis Controller (`poc/poc_a_router/auto_game_watcher.py`, integrated into `ek_daemon.py` & `ek_tray.pyw`)**:
   - Enumerate running process executable names on Windows via `ctypes` `CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)` + `Process32FirstW` / `Process32NextW` (`PROCESSENTRY32W`, proper `CloseHandle` cleanup, `0` handle leaks, `< 1 ms` per snapshot, injectable `process_lister` callable for deterministic unit tests!).
   - Default watched patterns: `["Godot*.exe", "UnrealEditor*.exe", "Unity.exe", "*Beyond_the_Dust*.exe"]` (case-insensitive `fnmatch`), `enabled: False` by default, `poll_interval_sec: 5.0`, `enter_polls: 2`, `exit_cooldown_polls: 3` (`~15 s` cooldown so Godot Stop -> F5 scene restarts never thrash between 24L and 28L!).
   - **State Machine Rules**:
     - When `enabled=True` and a watched process is detected for `enter_polls` consecutive checks while `core_profile == "balanced"`: remember `pre_game_profile = "balanced"` and call `switch_core_profile("ultra-slim", persist_config=False)` (`persist_config=False` ensures `runtime/gateway_config.json` keeps `balanced` as the saved boot default!).
     - If the user manually calls `POST /v1/core/switch_profile` while a game session is active, set `manual_override_active = True` and suppress automatic switching until all watched game processes exit for `exit_cooldown_polls`.
     - When all watched processes remain absent for `exit_cooldown_polls` consecutive checks and `auto_switched_active == True`: call `switch_core_profile(pre_game_profile, persist_config=False)` and clear `auto_switched_active`.
   - Expose `GET /v1/core/auto_game_config` and `POST /v1/core/auto_game_config` (loopback-only: `enabled`, `watch_patterns`, `poll_interval_sec`, `enter_polls`, `exit_cooldown_polls`, plus current `detected_games`, `auto_switched_active`, `manual_override_active` also surfaced in `GET /v1/status`).
   - Add **`Auto Game-Mode (3D -> Ultra-Slim)`** checkmark toggle to `ek_tray.pyw`'s Win32 right-click context menu!

### Track 16-8: `Cockpit v2.1` Tabbed UI Upgrade, Live NPU Silicon Audit & Suite #29 (`29/29` Suites / `136` Checks PASS)
1. **Upgrade `poc/poc_a_router/ui_cockpit.html` (`< 85 KB`, Single-File Offline HTML, `0` External CDN)**:
   - Organize Cockpit cleanly with top-level view tabs (`[ Operations & Mixer ]`, `[ Mod Studio ]`, `[ Setup Doctor ]`) while keeping the persistent header bar (`Core Profile` switcher + new `Auto-Game` pill toggle + live RAM/tok/s telemetry):
     - **`Operations & Mixer` Tab**: Existing Gateway ROI, ModShelf 3-tier manager, Drag & Drop `.aimod.zip` Quarantine Dropzone, 2-Slot LoRA & CVec Live Mixer (`Σα` bar + `Auto-Normalize`), Crystallized Vault, and Test Chat.
     - **`Mod Studio` Tab**: 1-click starter template selector (`/v1/studio/recipes`), `mod_id` / `display_name` / `slot_role` / `default_alpha` / `cvec_weight` / `keywords` / optional inline Markdown knowledge box, interactive Seed Examples builder with **`[ Validate Recipe & Fact Tokens ]`** highlighting any dropped `_FACT_TOKEN_RE` numbers/codes in red/green per seed, **`[ Quick Test Build (cpu-fast) ]`** / **`[ Forge Dual-Core on B70 ]`** async job launcher with live phase progress bar, and **`[ Export Colab Forge Bundle (.zip) ]`** download button.
     - **`Setup Doctor` Tab**: 6 diagnostic health cards (`NPU Silicon`, `Dual-Core Models & Cache`, `ModShelf & Vault`, `Upstream & PII Guard`, `Agent/SDK Readiness`, `Auto-Game Watcher`), `[ Re-Run Diagnostics ]` & `[ Ensure Hermes engram-local Profile ]` buttons, and 1-click `[ Copy ]` cards for OpenAI SDK, MCP `stdio`, Hermes CLI, and Godot 4 C#.
2. **Live 48 TOPS NPU Silicon E2E Audit & Suite #29 (`poc/poc_a_router/run_stage16cd_doctor_studio_and_autogame.py`)**:
   - Run a live 48 TOPS NPU verification on an ephemeral loopback port testing:
     1. `GET /v1/system/doctor` on real `Intel(R) AI Boost` NPU confirming `overall_status == "healthy"`, both `balanced` & `ultra-slim` IRs + `.blob` caches detected, and `0` private LAN IP / OS username hits in the entire raw JSON response & snippets!
     2. Async `/v1/studio/validate` (catching an intentionally dropped numeric fact token `fact_token_dropped`, then passing once fixed) -> `/v1/studio/jobs` (`backend="cpu-fast"`, inline `knowledge_markdown`, temporary shelf) -> automatic 4-gate post-forge verification -> live NPU mount & grounded factual recall -> `/v1/studio/export_colab_bundle` valid zero-PII ZIP verification!
     3. Live `AutoGameWatcher` hysteresis on real 48 TOPS NPU: simulate `Godot_v4.3_win64.exe` appearing for 2 polls -> verify automatic live NPU switch `balanced (28L) -> ultra-slim (24L)` (`persist_config=False`, `gateway_config.json` untouched on disk!) -> simulate brief 1-poll F5 restart dropout -> verify **zero thrash** (stays on `ultra-slim`!) -> simulate 3-poll game exit cooldown -> verify automatic live NPU restore `ultra-slim (24L) -> balanced (28L)`!
     4. Win32 `CreateToolhelp32Snapshot` 100-iteration handle-leak check (`0` leaked Win32 handles) + `ek_tray.pyw --headless-self-check` with Auto-Game menu item check.
   - Implement **Suite #29 (`--self-check`, 5 fast deterministic checks)** and run **all 29/29 regression suites (`136` checks)** confirming `100%` exit code `0`, `poc/ek_core/` `0-byte` diff, `75/75` Stage-8 + `39/39` official showcase `.aimod` SHA-256 invariance, `runtime/gateway_config.json` on `balanced`, `AutoGameWatcher` `enabled=False`, `HKCU\...\Run` clean, Desktop `:8080/health == 200 OK`, and `0` PII/IP/username/Simplified-CN hits.
   - Write the complete Japanese audit report to `05_poc_and_eval/results/STAGE16CD_SETUP_DOCTOR_STUDIO_GUI_AND_AUTO_GAME_AUDIT.md` (leave uncommitted for review).

※進捗ログ・最終完了報告・監査レポート（`STAGE16CD_SETUP_DOCTOR_STUDIO_GUI_AND_AUTO_GAME_AUDIT.md`）の解説本文はすべて日本語で出力してください。
