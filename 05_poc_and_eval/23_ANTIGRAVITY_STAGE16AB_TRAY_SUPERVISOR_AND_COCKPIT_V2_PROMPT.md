# Stage-16A+16B (v0.4 UX Track 1): Zero-Console Windows 11 System Tray Supervisor (`ek_tray.pyw`), ~1.5s Live Dual-Core NPU Hot-Switch (`balanced` ⇄ `ultra-slim`), and `Cockpit v2` (2-Slot LoRA Live Mixer + Drag-and-Drop Pure-Data `.aimod.zip` Quarantine Installer)

## 0. Background & Mission

With `v0.3.0` (`tag: v0.3.0`, 27/27 regression suites / 126 checks PASS) and the developer / AI-agent `.aimod` manuals (`commit 35d3e1c`) complete, `engram-kernel-ai` now runs two official 48 TOPS `Intel(R) AI Boost` NPU core profiles (`balanced` 28L 1.52B & `ultra-slim` 24L 1.16B `~39.4 tok/s`), `0.013 ms` zero-recompile 2-slot LoRA (`MODE_STATIC_RANK`), and the `.aimod` Mod Studio.

Now we enter **Stage-16A + Stage-16B (`v0.4` UX Foundation)**, following the architecture specification in **`08_manuals/03_GUI_LAUNCHER_TRAY_AND_COCKPIT_V2_DESIGN_SPEC.md`**:
1. **Eliminate Console Window Clutter (`ek_tray.pyw` + `START-ENGRAM-TRAY.bat`)**: Build a zero-dependency Pure Win32 `ctypes` system tray supervisor running windowless under `poc\.venv\Scripts\pythonw.exe` (keeping `START-ENGRAM-GATEWAY.bat` intact for console debugging) with dynamic 4-state GDI tray icons, rotating daemon logs, UAC-free login auto-start toggle, and clean child PID lifecycle management.
2. **~1.5s Live Dual-Core NPU Hot-Switch (`POST /v1/core/switch_profile`)**: Enable 1-click live switching between `balanced` (`qwen3-1.7b-52k`, 28L) and `ultra-slim` (`ek-1.16b-52k`, 24L) directly from both the Tray right-click menu and `Cockpit v2` header — draining in-flight turns under `_lock`, closing & GC-releasing the old NPU pipeline **before** allocating the new one (zero dual-model Working Set spike), and automatically re-resolving all mounted `.aimod` `adapters/<core_family>/` folders!
3. **`Cockpit v2` (`ui_cockpit.html`): 2-Slot LoRA & CVec Live Mixer (`POST /v1/mods/tune`) + Drag-and-Drop Pure-Data Quarantine Installer (`POST /v1/mods/import`)**: Add `< 1 ms` zero-retrain `alpha` / `cvec_weight` live sliders with a **`Σα = alpha_A + alpha_B <= 1.05` Combined Alpha Budget Meter & 1-click Auto-Normalize (`Σα = 1.00`)**, cartridge persistence/reset, and a drag-and-drop `.aimod.zip` quarantine dropzone that blocks `.py`/`.dll`/`.exe`/Zip-Slip before writing a single byte to `runtime/mods_shelf/`.

## 1. Non-Negotiable Hard Invariants

1. **Layer-0 (`poc/ek_core/`) 0-Byte Diff & Zero-Dependency Freeze**:
   - `git diff -- poc/ek_core/` MUST remain **0 bytes**.
   - Add **0** extra packages to `poc\.venv` (use standard-library Python `ctypes`, `winreg`, `zipfile`, `sqlite3`, and single-file zero-CDN vanilla HTML/CSS/JS only).
   - All `75/75` Stage-8 `.aimod` benchmark files AND all `39/39` official showcase `.aimod` files in `runtime/mods_shelf/` MUST match their pre-run SHA-256 hashes at the end of verification (run `persist=True` write tests on temporary cloned `.aimod` copies or verify exact restoration).
2. **Process, Loopback Security & Privacy Invariants**:
   - All management mutations (`/v1/core/switch_profile`, `/v1/mods/tune`, `/v1/mods/import`) MUST enforce loopback-only client origin (`127.0.0.1` / `::1`; reject non-loopback callers with `HTTP 403`).
   - Never run blanket `taskkill /IM python.exe` or `taskkill /IM pythonw.exe`; track and terminate only owned child PIDs.
   - Do NOT leave `HKCU\Software\Microsoft\Windows\CurrentVersion\Run\EngramKernelTray` enabled after automated tests, and do NOT trigger browser/Edge popups during automated tests or CI.
   - Default `runtime/gateway_config.json` MUST remain set to `balanced` (`qwen3-1.7b-52k-triage-v2-int4-ov`) at completion, and Desktop `:8080/health` MUST remain `HTTP 200 OK` (`loaded: true`).
   - **0** private LAN IPs (`192.168.*`, `10.*`, `172.16-31.*`), OS usernames, or Simplified-CN characters in any modified/added repository file (`PRIVATE_IP_RE` scan == `0` hits).

## 2. Step-by-Step Implementation & Execution Plan

### Track 16-1: Live Dual-Core NPU Hot-Switch (`POST /v1/core/switch_profile`)
1. **In-Process Core Reload in `ResidentKernelRuntime` (`poc/poc_a_router/ek_daemon.py` & `poc/ek_cli.py`)**:
   - Inject an optional `core_factory` callback (wrapping `ek_cli._create_core_and_backend`) into `ResidentKernelRuntime` when running in direct OpenVINO HAL mode.
   - Implement `switch_core_profile(self, core_profile: str, *, persist_config: bool = True) -> dict[str, Any]` protected by `self._lock`:
     - Validate `core_profile in ("balanced", "ultra-slim")`. If already active, return `{"status": "ok", "noop": True, "core_profile": self._core_profile, ...}` immediately.
     - Capture current `profile_name`, `persona_id`, `load_order`, `pinned` state, and any runtime `alpha`/`cvec` overrides.
     - **Zero Dual-WS Overlap**: Call `self._hal_backend.close()`, drop references to the previous `core_adapter` / `hal_backend` / `lora_bridge`, and run `gc.collect()` **before** invoking `core_factory(core_profile=core_profile, ...)` so 28L and 24L NPU pipelines never coexist in RAM.
     - Re-activate the current `ProfileConfig(active_core_family=new_family)` on `self._loader`, mount on the new `hal_backend`, sync the new `lora_bridge` (re-applying any active runtime `alpha`/`cvec` overrides), and rebind `HostRouterFSM.core`.
     - When `persist_config=True` and a gateway config file path is configured, atomically update `ov_model` (and `core_profile`) via `promote_gateway_model.py` helper logic (preserving backup).
     - Return `elapsed_ms`, `previous_core_profile`, `core_profile`, `active_core_family`, `model_id`, and `active_lora_slots`. Provide a clean rollback attempt to the previous profile if loading fails, plus optional exit-code `42` (`RESTART_REQUESTED_EXIT_CODE = 42`) supervisor respawn support.
   - Expose `POST /v1/core/switch_profile` (loopback-only guard) in `ResidentMicroDaemonServer`.

### Track 16-2: Zero-Console Windows 11 System Tray Supervisor (`poc/poc_a_router/ek_tray.pyw` + `START-ENGRAM-TRAY.bat`)
1. **Pure Win32 `ctypes` Tray Supervisor (`poc/poc_a_router/ek_tray.pyw`)**:
   - Implement a windowless Win32 message-loop & supervisor using only `ctypes` (`user32`, `shell32`, `gdi32`, `kernel32`) and `winreg`:
     - **Single-Instance Guard**: Acquire named mutex `Local\EngramKernelTraySupervisor_v04` (customizable via `--mutex-name` for isolated testing). If already held, open `http://127.0.0.1:<port>/ui` in Edge `--app` mode (unless `--no-open-on-duplicate`) and exit `0`.
     - **Dynamic GDI State Icons (`create_state_hicon`)**: Programmatically render crisp 32x32 ARGB/DIB `HICON` handles in memory (with proper `DestroyIcon` cleanup, zero leaked GDI handles!) for 4 states: `starting` (amber), `balanced` (blue), `ultra-slim` (emerald), and `error` (red), updating tooltip text (`Shell_NotifyIconW(NIM_MODIFY, ...)`) from `GET /v1/status`.
     - **Windowless Child Daemon Management**: Bootstrap `runtime/gateway_config.json` via `setup_hermes_dogfood.py` if missing; spawn `poc\.venv\Scripts\python.exe poc\ek_cli.py serve --config-file runtime\gateway_config.json` with `CREATE_NO_WINDOW`, streaming stdout/stderr to rotating `runtime/logs/ek_daemon.log` (`2 MB × 2` files). Auto-respawn immediately if child exits with code `42`.
     - **Native Win32 Context Menu (`WM_RBUTTONUP` / `WM_LBUTTONDBLCLK`)**:
       - `Open Engram Cockpit (/ui)` (double-click default action; launches Edge `--app=http://127.0.0.1:18080/ui` with fallback to default browser)
       - `Core: Balanced (28L Universal - 1.52B)` (radio checkmark; calls `POST /v1/core/switch_profile`)
       - `Core: Ultra-Slim (24L Gaming - ~40 tok/s)` (radio checkmark; calls `POST /v1/core/switch_profile`)
       - `Open Daemon Log (ek_daemon.log)`
       - `Run at Windows Login` (UAC-free `HKCU\Software\Microsoft\Windows\CurrentVersion\Run` `EngramKernelTray` toggle)
       - `Restart NPU Daemon` / `Quit Engram Kernel` (gracefully terminates owned child PID only, removes tray icon `NIM_DELETE`, exits `0`).
     - **Deterministic CI Self-Check Flag (`--headless-self-check`)**: Verify GDI `HICON` creation/destruction across all 4 states, mutex acquisition/duplicate detection, dry-run login registry command formatting, and ephemeral-port child daemon spawn -> status poll -> graceful child PID termination without opening any UI window or touching live `:18080`.
2. **Launcher Script (`START-ENGRAM-TRAY.bat`)**:
   - Launch `start "" "poc\.venv\Scripts\pythonw.exe" "poc\poc_a_router\ek_tray.pyw" %*` and exit immediately with zero persistent console window (leaving `START-ENGRAM-GATEWAY.bat` untouched).

### Track 16-3: `Cockpit v2` — 2-Slot LoRA Live Mixer (`POST /v1/mods/tune`) & Drag-and-Drop Quarantine Installer (`POST /v1/mods/import`)
1. **2-Slot LoRA & Control Vector Live Mixer (`POST /v1/mods/tune`, loopback-only)**:
   - Support live zero-retrain tuning of mounted `.aimod` adapters (`0.0 <= alpha <= 1.25`, `0.0 <= cvec_weight <= 0.15`):
     - `persist=False` (default `< 1 ms` live preview): store per-`mod_id` runtime overrides in `ResidentKernelRuntime`, immediately re-binding `OpenVINOLoRARuntimeBridge` (`bind_slots`) and `hal_backend` Control Vector weights without touching disk.
     - `persist=True` (`< 5 ms` save to cartridge): back up `studio_meta.original_default_alpha` / `original_cvec_weight` on first edit, atomically update `manifest.json` (`PRIVATE_IP_RE` zero-leak asserted), reload manifest metadata, and re-sync active slots.
     - `reset_default=True`: clear runtime overrides for `mod_id` (and restore `studio_meta.original_*` if `persist=True`).
     - `normalize_two_slot_budget=True`: when both `base_lang` (Slot-A) and `domain` (Slot-B) are active and `alpha_A + alpha_B > target_budget` (`default target_budget = 1.00`), scale both proportionally so `alpha_A + alpha_B == target_budget`.
     - Return `active_lora_slots`, `active_cvec_mods`, `combined_lora_alpha`, and `budget_status` (`"safe"` `<= 1.05`, `"caution"` `<= 1.15`, `"over_amplified"` `> 1.15`). Also include `combined_lora_alpha` and `lora_budget_status` in `GET /v1/status`.
2. **Drag-and-Drop Pure-Data Quarantine Installer (`POST /v1/mods/import`, loopback-only)**:
   - Accept `{filename, zip_base64, overwrite=True, mount=False, pin=False}` (or local `source_dir`):
     - Enforce `<= 64 MB` compressed / `<= 128 MB` uncompressed limits.
     - **Pre-Extraction Quarantine**: Inspect every `ZipInfo` entry before writing a single byte to disk. Reject `..`, leading `/` or `\`, drive letters, or symlinks with `HTTP 400`. Ignore harmless OS metadata files (`.DS_Store`, `Thumbs.db`, `__MACOSX/*`), and if ANY entry has a non-whitelisted or executable extension outside `{".safetensors", ".egm", ".db", ".json", ".vec"}` (e.g., `.py`, `.dll`, `.exe`, `.bat`, `.ps1`, `.sh`, `.pkl`, `.md`), immediately abort with **`HTTP 403 mod_security_violation`** and `0` bytes written to disk!
     - Extract inside workspace staging `poc/.cache/mod_imports/<uuid>/` (never `%TEMP%` `Move-Item`!), locate root `manifest.json` (supporting either top-level files or single `<name>.aimod/` top folder inside the ZIP), assert zero private LAN IP / OS user path in `.json` files, normalize any `memory/*.db` to `PRAGMA journal_mode=DELETE` (removing any `-wal`/`-shm`), and run `verify_studio_pure_data_strict()`.
     - Copy verified directory via `shutil.copytree` into target shelf directory (`runtime/mods_shelf/<slug>.aimod`), clean up staging in `finally:`, trigger `ModShelf` rescan, optionally mount/pin, and return SHA-256 file count, size MB, and `supported_core_families`.
3. **Upgrade `poc/poc_a_router/ui_cockpit.html` to `Cockpit v2` (Zero External CDN, Offline Single-File `< 65 KB`)**:
   - **Header Core Profile Switcher**: Interactive `[ Balanced 28L | Ultra-Slim 24L ]` toggle pill showing active core family, switching spinner, and elapsed-ms toast via `POST /v1/core/switch_profile`.
   - **2-Slot LoRA & CVec Live Mixer Panel**: Live sliders for active Slot-A (`base_lang`) & Slot-B (`domain`) `alpha` and `cvec_weight`, visual `Σα` Combined Alpha Budget bar (`Safe <= 1.05` green / `Caution` amber / `Over-Amplified > 1.15` red), `[ Auto-Normalize Σα=1.00 ]` button, and `[ Preview (<1ms) ]` / `[ Save to Cartridge ]` / `[ Reset ]` buttons.
   - **Drag & Drop `.aimod.zip` Safe Installer Dropzone**: Drag-and-drop / file-picker `.aimod.zip` uploader reading Base64 via browser `FileReader`, calling `POST /v1/mods/import`, and displaying green pure-data verification badges or red `HTTP 403 Pure-Data Quarantine Blocked` alerts.

### Track 16-4: Real 48 TOPS NPU Silicon E2E Audit & Suite #28 (`28/28` Suites / `131` Checks PASS)
1. **Real 48 TOPS NPU Silicon E2E Verification (`Intel(R) AI Boost`)**:
   Run an automated live-silicon audit on an ephemeral loopback port verifying:
   - **Live Dual-Core Hot-Switch under Mounted Dual-Core LoRA**: Start on `balanced` (28L) with `persona_tactical_navigator` + `skill_structured_analyst` mounted -> verify response & `adapters/qwen3-1.7b-52k` binding -> call `POST /v1/core/switch_profile` (`ultra-slim`) -> verify `< 3.5 s` warm switch, peak Working Set `< 2.15 GB` (confirming zero dual-pipeline overlap), automatic `adapters/ek-1.16b-52k` binding, and `0-ULP` phase-gated triage parity -> switch back to `balanced` (28L) and verify full restoration.
   - **Live 2-Slot LoRA Mixer Fact-Fidelity Lift**: On real NPU with both `persona_tactical_navigator` (`base_lang`) and `skill_structured_analyst` (`domain`) mounted simultaneously, compare over-amplified `0.85 + 0.85 = 1.70` vs `POST /v1/mods/tune` `normalize_two_slot_budget=True` (`Σα = 1.00`) across 6 grounded `[VERIFIED_FACTS]` prompts: record `< 1 ms` live apply latency, style/structure adherence, and grounded numeric/code fact accuracy!
   - **Live Quarantine Import Audit**: Package a valid `.aimod.zip` -> import via `POST /v1/mods/import` into a temporary shelf -> mount & query -> verify `HTTP 200`; then test 3 hostile ZIP payloads (`evil_hook.py`, `native.dll`, `../../traversal.json`) and assert `HTTP 403` / `HTTP 400` with `0` files created on shelf.
   - **Tray Supervisor E2E Check**: Execute `ek_tray.pyw --headless-self-check` AND verify `pythonw.exe` background tray startup + clean child PID shutdown (`0` orphan processes, `0` leftover `HKCU\...\Run` keys).
2. **Suite #28 (`poc/poc_a_router/run_stage16ab_tray_and_cockpit_v2.py --self-check`) & Full 28/28 CI**:
   - Implement Suite #28 with 5 fast deterministic self-checks:
     1. `TraySupervisor` headless self-check (4-state GDI `HICON` create/destroy, named mutex single-instance guard, dry-run `HKCU` login auto-start command builder, owned-PID child lifecycle).
     2. `POST /v1/core/switch_profile` in-process core swap (`balanced` ⇄ `ultra-slim`), `old_backend.close()`-before-load ordering assertion, automatic `adapters/<core_family>/` re-resolution, and non-loopback `HTTP 403` guard.
     3. `POST /v1/mods/tune` `< 1 ms` live runtime override, `normalize_two_slot_budget` (`Σα = 1.00`), `persist=True` backup + `reset_default=True` exact byte/value restoration.
     4. `POST /v1/mods/import` valid `.aimod.zip` pure-data import + SQLite `journal_mode=DELETE` normalization vs pre-extraction rejection (`HTTP 403` / `HTTP 400`) of `.py`, `.dll`, `.exe`, `.pkl`, and `..` Zip-Slip payloads.
     5. `Cockpit v2` (`ui_cockpit.html`) offline zero-CDN check (`0` external `http://`/`https://` script/css tags), presence of Core Switcher / 2-Slot Mixer / D&D Importer bindings, `poc/ek_core/` `0-byte` diff, `75/75` Stage-8 + `39/39` Stage-15 `.aimod` SHA-256 invariance, and `PRIVATE_IP_RE == 0` hits.
   - Register Suite #28 in the master regression runner (if centralized) and execute **all 28/28 regression suites (`131` checks)**, confirming `100%` exit code `0`, `runtime/gateway_config.json` on `balanced`, Desktop `:8080/health == 200 OK`, and `git diff -- poc/ek_core/` == `0 bytes`.
   - Write the complete Japanese silicon & UX audit report to `05_poc_and_eval/results/STAGE16AB_TRAY_SUPERVISOR_AND_COCKPIT_V2_AUDIT.md` (leave uncommitted for review).

※進捗ログ・最終完了報告・監査レポート（`STAGE16AB_TRAY_SUPERVISOR_AND_COCKPIT_V2_AUDIT.md`）の解説本文はすべて日本語で出力してください。
