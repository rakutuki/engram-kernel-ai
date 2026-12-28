# Stage-23 (`v0.7.1`): Zero-Dependency Native Desktop Cockpit GUI (`tkinter/ttk`), `< 0.2 s` Live NPU Boot Progress, Live `日本語 ⇄ English` UI Switching & `0 MB` Closed-to-Tray Memory Release

## 0. Background & Mission

During live pre-release dogfooding of **`engram-kernel-ai v0.7.0`** (`7fc5ff1`, **34/34 regression suites PASS**, `0 bytes` diff in `poc/ek_core/`), three critical first-time user UX & resource improvements were identified:

1. **27.4-Second Silent NPU Startup Blind Window**: Launching `START-ENGRAM-TRAY.bat` runs `pythonw.exe` with zero console window, while `ek_cli.py serve` previously compiled/loaded the 28L `balanced` OpenVINO NPU pipeline (`~26.8 s` load + `~0.55 s` warmup) *before* binding `127.0.0.1:18080`. Any user opening `/ui` during the first ~27 seconds hit `ERR_CONNECTION_REFUSED`.
2. **Browser RAM Overhead vs. Native Desktop GUI**: Opening Edge or Firefox just to check status, switch cores, or toggle translation consumes `150–300 MB` of browser RAM—counter to `engram-kernel-ai`'s *"Minimal Core, Maximal Moddability."* philosophy. Python 3.13 in `poc\.venv` already ships stdlib `tkinter` / `tkinter.ttk` (Tcl `8.6`) with **`0` extra pip packages**. Running a sleek, dark-slate **Native Desktop Cockpit App (`poc/poc_a_router/ek_gui.pyw`)** as an **on-demand separate UI process** uses only **`~18–25 MB`** while open and releases **`100%` (`0 MB`)** of GUI RAM the moment the user closes the window (`[×]`) back to system tray residency—while preserving `http://127.0.0.1:18080/ui` (`ui_cockpit.html`) for headless API compatibility and full browser-based Mod Studio authoring.
3. **Live `日本語 ⇄ English` (`JP | EN`) GUI Language Toggle**: Both the Native Desktop GUI, the Win32 System Tray menu, and the Web Cockpit (`/ui`) must auto-detect Windows OS locale on first launch (`ja` on Japanese Windows, `en` otherwise) and let the user switch **`日本語 ⇄ English`** live in 1 click without restarting the NPU daemon.
4. **Daemon Log Hygiene (`WinError 10053`)**: When `ek_tray.pyw` (`timeout=1.2 s`) or a browser aborts an in-flight `/v1/status` or SSE socket, `ResidentMicroDaemonServer` previously printed noisy `ConnectionAbortedError: [WinError 10053]` tracebacks to `runtime/logs/ek_daemon.log`.

Follow **`GEMINI.md` §4 (4-Tier Quota-Saving Subagent Routing Policy)** throughout execution.

---

## 1. Non-Negotiable Hard Invariants

1. **Layer-0 (`poc/ek_core/`) 0-Byte Diff & Zero Extra Dependencies**:
   - `git diff v0.2.0 -- poc/ek_core/` and `git diff -- poc/ek_core/` MUST remain **`0 bytes`**.
   - Add **`0` extra pip packages** to `poc\.venv` or `requirements-runtime.txt` (`tkinter`, `tkinter.ttk`, `tkinter.filedialog`, `ctypes`, `locale`, `urllib.request`, `threading`, `queue`, `json` are 100% Python stdlib).
   - Live `runtime/gateway_config.json`, `75/75` Stage-8 `.aimod` files, and `51/51` `runtime/mods_shelf/` `.aimod` files MUST remain untouched at exit.
2. **Zero-PII, Standing README Rules & Strictly Local Execution**:
   - **Zero PII**: Never write OS usernames (`C:\Users\<USER>\...`), machine hostnames, real private LAN IPs, or tokens in any tracked file (use `<WORKSPACE_ROOT>` / `<REPO_ROOT>`).
   - **Preserve Latest README Decisions**: Keep the official catchcopy (**「基礎は最小、拡張幅は最大級！」** / ***"Minimal Core, Maximal Moddability."***), the pure-English `06_reports/assets/engram_kernel_architecture_overview.svg`, **zero `15-Second Demo` / `15秒デモ` sections** in `README.md` / `README.ja.md` (while retaining `docs/assets/RECORDING_GUIDE.md` on disk), and **zero `Godot` front-door wording** in `README.md` / `README.ja.md` / SVG (use general `Game & App C# SDK (.NET 8)` / `ゲーム・アプリ連携 C# SDK（.NET 8）` wording while keeping `./sdk/godot_csharp/` paths intact).
   - **Do NOT push to GitHub or Hugging Face during this stage**: Leave the local working tree uncommitted at completion for independent audit.
3. **Silent Zero-Popup Headless Verification & `cp932` Safety**:
   - All automated tests (`--self-check`, `--headless-self-check`) MUST construct Tk widgets in withdrawn mode (`root.withdraw()` before `update_idletasks()`), spawn `0` browser windows, play `0` audio (`play_audio=False`), avoid `HKCU\...\Run` mutations, and configure `sys.stdout.reconfigure(encoding="utf-8", errors="replace")`.

---

## 2. Step-by-Step Implementation Plan

### Track 23-1: Early `< 0.2 s` HTTP Port Bind (`startup_phase`) & Client-Disconnect Log Hygiene (`poc/poc_a_router/ek_daemon.py`, `poc/ek_cli.py`)

1. **Immediate `< 0.2 s` HTTP Listener Before Heavy NPU Model Load**:
   - Update `poc/ek_cli.py` (`cmd_serve`) and `ResidentMicroDaemonServer` (`poc/poc_a_router/ek_daemon.py`) so that when `ek_cli.py serve` starts:
     - `ResidentMicroDaemonServer` binds `(host, port)` (`127.0.0.1:18080`) and starts accepting HTTP requests **within `< 0.2 s`**, while the OpenVINO `LLMPipeline` load & warmup runs on a background initialization worker (or staged runtime bootstrap).
     - **100% Backward Compatibility**: Existing unit/integration tests that pass an already-loaded `ResidentKernelRuntime` into `ResidentMicroDaemonServer(runtime=rt, ...)` MUST continue to start immediately in `ready=True` (`status="ok"`, `startup_phase="ready"`) with zero API breakage.
   - **Lifecycle Fields on `GET /health` & `GET /v1/status`**:
     - While loading/warming up: return `HTTP 200` JSON containing:
       ```json
       {
         "status": "starting",
         "ready": false,
         "startup_phase": "loading_core",
         "startup_elapsed_ms": 12450.0,
         "startup_detail": "Loading OpenVINO NPU core (balanced / 28L)...",
         "core_profile": "balanced",
         "device": "starting"
       }
       ```
       (`startup_phase` values: `"loading_core"` -> `"warming_up"` -> `"ready"` | `"error"`).
     - Once initialized: return `HTTP 200` with `"status": "ok"`, `"ready": true`, `"startup_phase": "ready"`, `"startup_elapsed_ms": <total_boot_ms>`, merged into the existing full `rt.get_status()` payload (preserving every existing key!).
     - If NPU/GPU/CPU initialization fails permanently: set `"status": "error"`, `"ready": false`, `"startup_phase": "error"`, `"startup_error": "<sanitized message>"` so the Native GUI and Setup Doctor can display an actionable error instead of hanging silently.
   - **Graceful `HTTP 503` Guard During Boot**:
     - If an inference/mutation endpoint requiring the live `ResidentKernelRuntime` (e.g. `POST /v1/chat/completions`, `/v1/translate`, `/v1/core/switch_profile`, `/v1/mods/*`) is called while `ready is False`, return `HTTP 503` JSON (`{"error": "core_loading", "ready": false, "startup_phase": ..., "retry_after_sec": 2}`) with header `Retry-After: 2` (while `GET /`, `GET /ui`, `GET /health`, and `GET /v1/status` always return `HTTP 200` immediately!).
2. **Silence Harmless Client-Disconnect Exceptions (`WinError 10053` / `10054` / `BrokenPipeError`)**:
   - Define `_CLIENT_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)` (plus `OSError` with `winerror in (10053, 10054)`).
   - Catch `_CLIENT_DISCONNECT_ERRORS` cleanly inside `_send_json`, `_send_html`, `_send_sse`, and override `handle_error(self, request, client_address)` on `ThreadingHTTPServer` so aborted local status polls or closed SSE tabs produce **`0` traceback spam** in `runtime/logs/ek_daemon.log` (real unexpected exceptions continue to log full tracebacks).

---

### Track 23-2: Shared Bilingual (`ja` ⇄ `en`) Localization & Persistent Preferences (`poc/poc_a_router/ui_i18n.py`)

1. **Pure-Stdlib Localization Catalog (`poc/poc_a_router/ui_i18n.py`)**:
   - Support `"ja"` (natural, idiomatic Japanese; **`0` Simplified-Chinese leak characters** like `载`, `换`, `设`, `诊`, `运`, `关`) and `"en"` (concise technical English) with strict key parity (`assert set(STRINGS["ja"]) == set(STRINGS["en"])`).
   - **OS Locale Auto-Detection (`detect_default_ui_lang()`)**:
     - On Windows, inspect `ctypes.windll.kernel32.GetUserDefaultUILanguage()` (`(lang_id & 0x3FF) == 0x11` -> `"ja"`), falling back to `locale.getlocale()` -> `"ja"` if Japanese, else `"en"`.
   - **Gitignored Preference Persistence (`runtime/ui_prefs.json`)**:
     - `load_ui_prefs(repo_root)` / `save_ui_prefs(repo_root, prefs)` reading/writing atomic UTF-8 JSON `{ "lang": "ja" | "en" }` under `runtime/ui_prefs.json` (verify `runtime/` is already gitignored and excluded by `export_public_repo.py`).

---

### Track 23-3: Zero-Dependency Dark-Slate Native Desktop Cockpit (`poc/poc_a_router/ek_gui.pyw`)

1. **Process & Memory Model (`~20 MB` Open, `0 MB` Closed)**:
   - Implement `poc/poc_a_router/ek_gui.pyw` as a **standalone on-demand UI process** communicating with `http://127.0.0.1:18080` over loopback HTTP (`urllib.request.ProxyHandler({})` explicit direct no-proxy opener so browser/system proxy misconfigurations NEVER affect the native app!).
   - **High-DPI & Single-Instance Focus**:
     - Enable Per-Monitor DPI awareness on startup via `ctypes` (`SetProcessDpiAwarenessContext(-4)` with fallback to `SetProcessDPIAware()`).
     - Enforce single GUI window instance via Win32 Named Mutex (`Local\EngramKernelNativeGui_v07`): if `ek_gui.pyw` is already open when the user clicks `Open Cockpit` or runs `START-ENGRAM-TRAY.bat` again, find the existing window (`FindWindowW`) and bring it to foreground (`SW_RESTORE` + `SetForegroundWindow`) instead of opening duplicate windows.
   - **True `0 MB` Close-to-Tray Lifecycle**:
     - Closing the window (`[×]` / `WM_DELETE_WINDOW`) stops background worker threads, destroys the Tk root, releases the GUI mutex, and **exits `ek_gui.pyw` (`sys.exit(0)`)** so `100%` of UI memory returns to the OS while `ek_tray.pyw` + `ek_daemon.py` remain resident.
     - Display a reassuring footer caption:
       - JA: `ウィンドウを閉じてもタスクトレイ常駐は継続します（UIメモリ 0 MB へ完全解放）`
       - EN: `Closing this window keeps Engram resident in the system tray (frees 100% UI RAM)`
2. **Dark-Slate Visual Styling & Non-Blocking Threading**:
   - Configure a custom `ttk.Style` (`theme_use("clam")`) matching the official architecture palette:
     - Window / canvas bg `#0B1120`, card surface `#162033`, input bg `#0F172A`, border `#334155`, primary text `#F8FAFC`, muted text `#94A3B8`, accents: Sky `#38BDF8` (`balanced`), Emerald `#34D399` (`ultra-slim` / `PASS`), Amber `#FBBF24` (`starting` / `WARN`), Red `#F87171` (`offline` / `FAIL`).
   - **Strict Non-Blocking UI Rule**: NEVER call `urllib.request` synchronously on the Tk main thread. Use a lightweight daemon worker thread + `queue.Queue` + `root.after(150, ...)` UI pump so window dragging, tab switching, and `[日本語 | EN]` toggling always respond in `< 16 ms` even while the daemon is loading or running inference!
3. **Top Status Header & Instant Boot Progress Experience**:
   - Opens within **`< 0.2 s`** of `START-ENGRAM-TRAY.bat` launch.
   - Header left: `engram-kernel-ai` title + live colored status pill:
     - **Booting / Connecting** (`ConnectionRefused` while daemon process spawns, or `/v1/status` returns `ready == False`): Amber badge **`起動中 / LOADING`** + indeterminate/elapsed progress bar + live elapsed timer (`NPU コアをロード中... 14.2秒 (初回は20〜30秒かかります)` / `Loading NPU Core... 14.2s (takes ~20-30s)`). As soon as `ready == True`, automatically transition to `稼働中 / ONLINE`, load shelf/doctor data, and hide the boot banner!
     - **Online (`ready == True`)**: Sky-blue (`balanced`) or Emerald (`ultra-slim`) badge showing **`稼働中 · Intel(R) AI Boost · Balanced 28L (:18080)`** (or GPU/CPU fallback badge if `fallback_active`).
     - **Offline** (daemon not running after grace window): Red **`停止中 / OFFLINE`** badge + `[デーモンを起動 / Start Daemon]` button (which invokes `ek_tray.pyw` if not running).
   - Header right: **1-Click `[日本語 | EN]` Toggle Button** — flips `"ja" <-> "en"` live across all tabs/widgets in `< 50 ms`, saves `runtime/ui_prefs.json`, and updates window title.
4. **4 Focused Native Tabs for Daily Operations**:
   - **Tab 1 — `概要・コア制御` / `Overview & Core`**:
     - Core Profile cards/buttons (`Balanced 28L (汎用)` ⇄ `Ultra-Slim 24L (省メモリ・ゲーム共存)`) calling `POST /v1/core/switch_profile`,
     - Runtime feature toggles: `自動ゲーム連動 (AutoGameWatcher)`, `Turbo 投機デコード`, `透過 HUD 表示 (Alt+Shift+H)`, `音声通訳キャプチャ (Alt+Shift+V)`, `TTS 読み上げミュート (Alt+Shift+M)`, and 1-click `今すぐ画面 OCR 翻訳 (Alt+Shift+T)` button,
     - **Quick NPU Test Prompt Box**: 1-line input + `[送信 / Send]` button calling `POST /v1/chat/completions` asynchronously and displaying response text + latency / device badge so users can test the core immediately without opening a browser or CLI.
   - **Tab 2 — `Mod管理・ミキサー` / `Mod Shelf & Mixer`**:
     - List of `.aimod` cartridges from `GET /v1/mods/shelf` with Mount / Unmount buttons (`POST /v1/mods/mount`, `/v1/mods/unmount`),
     - 2-Slot LoRA Alpha sliders (`Slot-A`, `Slot-B` with `Σα ≤ 1.05` live readout) & Control Vector slider + `[適用 / Apply]` (`POST /v1/mods/tune`),
     - `[.aimod.zip を追加 / Import .aimod.zip]` file picker (`POST /v1/mods/import`).
   - **Tab 3 — `翻訳・用語集` / `Translate & Glossary`**:
     - Quick JA ⇄ EN translation input/output panes (`POST /v1/translate`),
     - Dynamic Glossary list (`GET /v1/glossary`) with source/target add (`POST /v1/glossary/upsert`) and delete (`POST /v1/glossary/delete`).
   - **Tab 4 — `診断・詳細ツール` / `Setup Doctor & Tools`**:
     - 6-check Setup Doctor status table (`GET /v1/system/doctor?refresh=1`) with `[再診断 / Refresh]` button,
     - Action buttons: `[デーモンログを開く / Open Daemon Log]` and `[ブラウザで Web Mod Studio (/ui) を開く / Open Web Mod Studio (/ui)]` (for advanced cartridge authoring jobs).
5. **Headless Self-Check Mode (`python poc/poc_a_router/ek_gui.pyw --headless-self-check`)**:
   - Instantiates the GUI with `withdraw=True` against a mock/ephemeral loopback server simulating `"starting"` -> `"ok"`, verifies `"ja" -> "en" -> "ja"` live text updates, verifies memory footprint `< 45 MB`, and exits `0` with `0` visible window flashes.

---

### Track 23-4: Tray Integration, Launchers, Bilingual Web `/ui` Fallback & Docs (`ek_tray.pyw`, `START-ENGRAM-TRAY.bat`, `OPEN-ENGRAM-GUI.bat`, `ui_cockpit.html`, `README.md`, `README.ja.md`)

1. **`poc/poc_a_router/ek_tray.pyw` Updates**:
   - Default `CMD_OPEN_UI` (tray icon double-click & top menu item `Engram 管理画面を開く` / `Open Engram Cockpit`) to spawn **`ek_gui.pyw` (Native Desktop GUI)** via `pythonw.exe` (0 browser RAM!).
   - Add secondary menu item `ブラウザで Web Mod Studio (/ui) を開く` / `Open Web Mod Studio (/ui in Browser)` calling the existing browser launcher (`http://127.0.0.1:18080/ui`).
   - Add tray menu item `表示言語: 日本語 ⇄ English` / `Language: English ⇄ 日本語` toggling `runtime/ui_prefs.json` and dynamically localizing all tray right-click menu labels & tray icon tooltips (`Starting NPU...` / `NPU 起動中...`, etc.).
   - **Smart Startup Window Behavior**:
     - Add CLI flags `--minimized` (alias `--no-open-gui-on-start`) and `--open-gui-on-start`.
     - When launched interactively via **`START-ENGRAM-TRAY.bat`** (without `--minimized` or `--headless-self-check`), automatically spawn `ek_gui.pyw` in `< 0.2 s` so the user **immediately sees the Native GUI with the live NPU loading progress bar**!
     - When registered in Windows Login autostart (`HKCU\Software\Microsoft\Windows\CurrentVersion\Run`), include `--minimized` in the command string so logging into Windows boots silently into the system tray without popping up a window on every PC reboot.
2. **Root Batch Launchers (Pure ASCII + CRLF `\r\n`)**:
   - Keep `START-ENGRAM-TRAY.bat` pure ASCII + CRLF (`--enable-hotkeys %*`, opening the Native GUI on interactive launch unless `--minimized` is passed).
   - Add `OPEN-ENGRAM-GUI.bat` (pure ASCII + CRLF) to open `ek_gui.pyw` directly anytime (or start `ek_tray.pyw` if neither tray nor daemon is running).
   - Ensure `poc/scripts/export_public_repo.py` includes all new tracked files (`ui_i18n.py`, `ek_gui.pyw`, `OPEN-ENGRAM-GUI.bat`, `run_stage23_native_gui_and_i18n.py`).
3. **Web Cockpit (`ui_cockpit.html`) Compatibility + Boot Banner + `[JP | EN]` Toggle**:
   - Keep `GET /ui` (`ui_cockpit.html`, `< 128 KB`, `0` external `http(s)://` URLs) 100% functional for existing Stage-16..21 tests, adding:
     - Top-bar `[JP | EN]` toggle button localizing primary navigation tabs, section headers, and status badges (syncing with `localStorage` + optional `GET/POST /v1/ui/prefs` or client dictionary),
     - A clean non-blocking `"Loading NPU Core..."` / `"NPU コアをロード中..."` banner whenever `/v1/status` reports `ready === false`, auto-clearing once `ready === true`.
4. **Documentation Sync (`README.md`, `README.ja.md`, `docs/RESEARCH_CHRONOLOGY_JA.md`)**:
   - Update `README.md` and `README.ja.md` Quickstart Step 3 & Key Features to highlight the **Zero-Browser Native Desktop GUI (`~20 MB` while open, `0 MB` when closed to tray, live NPU boot progress, 1-click `日本語 ⇄ English` UI switch)** alongside the optional `/ui` Web Mod Studio.
   - Append Stage-23 summary to `docs/RESEARCH_CHRONOLOGY_JA.md`.

---

### Track 23-5: Suite #35 (`poc/poc_a_router/run_stage23_native_gui_and_i18n.py`) & Full `35/35` Audit

1. **Create `poc/poc_a_router/run_stage23_native_gui_and_i18n.py` (`--self-check`, 5 deterministic checks, `0` popups)**:
   - **Check 1 (Early `< 0.2 s` HTTP Port Bind & `503` Boot Guard + `0` Disconnect Tracebacks)**: Simulate a delayed core loader (`0.6 s` synthetic load); assert `/v1/status` responds in `< 200 ms` with `status == "starting"` and `ready is False`, `/v1/chat/completions` returns `503` with `Retry-After`, `/v1/status` transitions cleanly to `ready is True`, and an intentionally aborted raw TCP client socket on `/v1/status` produces **`0` traceback lines**.
   - **Check 2 (`ui_i18n.py` Parity, Locale Detection & Zero Simplified-CN Leak)**: Verify `set(STRINGS["ja"]) == set(STRINGS["en"])`, mock locale `0x0411 -> "ja"` / `0x0409 -> "en"`, temp `ui_prefs.json` round-trip, and scan all `"ja"` strings + `ui_cockpit.html` for `0` Simplified-CN-only codepoints.
   - **Check 3 (Headless Native GUI Lifecycle, Live `JA ⇄ EN` Switch & RAM Budget)**: Run `ek_gui.pyw` in withdrawn mode against the ephemeral loopback daemon; assert `"starting" -> "ok"` header transition, live `"ja" -> "en" -> "ja"` toggle updates tab/header widgets in `< 50 ms`, private RAM stays `< 45 MB` while open, and closing the window exits the subprocess cleanly (`exit_code == 0`, `0` lingering UI processes = `0 MB` closed RAM).
   - **Check 4 (Localized System Tray & `--minimized` Login Autostart Guard)**: Run `ek_tray.pyw --headless-self-check` plus unit assertions confirming bilingual menu labels (`ja` / `en`), `CMD_OPEN_UI` targeting `ek_gui.pyw`, and `--minimized` included on login autostart command builders without mutating live Windows registry.
   - **Check 5 (Stage-21 Public Release Gate & Clean Export Re-Verification)**: Execute `run_stage21_oss_release_readiness.py --self-check` (`5/5 PASS`) verifying `0` broken README links, `0` OS username leaks, `0` private LAN IPs, and `100%` clean `export_public_repo.py` `git log -p --all` audit.
2. **Register Suite #35 & Run Full Regression (`35/35` Suites PASS)**:
   - Register Suite #35 in the master regression runner (`poc/scripts/` / suite index), run all **35/35 suites**, verify `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`**, and write the Japanese audit report **`05_poc_and_eval/results/STAGE23_NATIVE_GUI_AND_I18N_AUDIT.md`** (leave working tree uncommitted for independent review).
