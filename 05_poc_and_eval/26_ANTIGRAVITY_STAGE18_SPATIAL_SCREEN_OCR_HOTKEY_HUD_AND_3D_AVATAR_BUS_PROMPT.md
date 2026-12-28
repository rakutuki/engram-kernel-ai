# Stage-18 (v0.5 Track 2): 0%-GPU Spatial Window & Region-Aware Fast Screen OCR (`/v1/perception/*`), Global Hotkey Click-Through Overlay HUD (`ek_tray.pyw`), and 3D-Avatar Speech-Bubble Event Bus (`/v1/hud/events`)

## 0. Background & Mission

With Stage-17 (`commit fca2874`, all **30/30 regression suites / 141 checks PASS**, `0 bytes` diff in `poc/ek_core/` across `v0.2.0 -> Stage-17`), `engram-kernel-ai` now delivers:
- Triage-bypassed direct NPU translation (`/v1/translate`) + `prompt_lookup` (`+0 MB` RAM, `0.015 ms` toggle) achieving **`45.25 tok/s` & `299.7 ms` TTFT** on 28L `balanced` NPU within `< 2.0 GB` Working Set,
- Desktop `Arc Pro B70`-forged dual-core `skill_translate_ja_en.aimod` (`Slot-B: domain`, `12/12` placeholder preservation, composing cleanly at `Σα = 1.00` with `Slot-A` `persona_warm_partner` at `45.74 tok/s`),
- `0.041 ms` `{Gn}`-anchored `DynamicGlossaryEngine` (`/v1/glossary/*`, `0% -> 100%` fictional term adherence), and
- Stateful live-stream cumulative revision (`/v1/translate/session`, `committed_text` + `provisional_text` + duplicate-free `tts_commit_delta`).

Now we enter **Stage-18 (`v0.5` Track 2 / Phase B — "Eyes & Overlay HUD")** per `08_manuals/04_TRANSLATION_GLOSSARY_AND_SPECULATIVE_TURBO_SPEC.md` §5:
1. **0%-GPU Spatial Window & Region-Aware Fast Screen OCR (`poc/poc_a_router/screen_perception.py`, `/v1/perception/windows`, `/v1/perception/screen`, `/v1/perception/translate_query`)**:
   - Important environment fact verified on this Windows 11 PC: `poc\.venv` has **no `Pillow`/`cv2`/`mss`/`winrt`** (and `0` pip installs are allowed!), while **Windows 11 built-in `Windows.Media.Ocr.OcrEngine` natively has BOTH `en-US` and `ja` recognizer packs installed on the OS!**
   - Combine Pure Win32 `ctypes` (`EnumWindows`, `DwmGetWindowAttribute`, `CreateDIBSection`, `BitBlt` / `PrintWindow(PW_RENDERFULLCONTENT=2)`) in-memory 32-bit BMP capture (`0` GDI leaks, `0%` 3D-GPU impact) with a **persistent warm background WinRT `Windows.Media.Ocr` JSONL worker** (`CREATE_NO_WINDOW`, `0` per-capture process-spawn overhead -> `< 100 ms` warm OCR!) returning word/line bounding boxes grouped into spatial regions (`top-left`, `bottom-center` subtitle band, `bottom-right` chat log, `center` dialog, etc.)!
   - Enable **spatial natural queries for `reverie-core` & hotkey users** (`POST /v1/perception/translate_query`): resolve `"window_query"` (e.g., `"Discord"`, `"Godot"`, `"foreground"`), `"region_hint"` (`"bottom-right"` / `"右下"`, `"subtitle"` / `"字幕"`, `"center"`), and optional `"speaker_hint"` (`"Alice"`), isolate ONLY the target text block + its screen `bbox: [x, y, w, h]`, translate it via Stage-17's `TranslationService` (`literal_clean` OR `persona_explain` with auto-matched `game:<exe>` glossary scope!), and broadcast to `/v1/hud/events` in **`< 1.0 s` end-to-end**!
2. **Local HUD & Future 3D-Avatar Speech-Bubble Event Bus (`poc/poc_a_router/hud_event_bus.py`, `GET /v1/hud/events` SSE, `GET /v1/hud/recent`, `POST /v1/hud/publish`)**:
   - Stream standardized zero-PII `HudOverlayEvent` packets carrying `source_bbox: [x, y, w, h]` (so a future 3D VRM character overlay can orient its gaze/callout arrow toward the exact screen region!), `speaker_label`, `committed_text`, `provisional_text`, `tts_commit_delta`, `persona_id`, `emotion_hint` (`"neutral" | "warm" | "alert" | "thinking"`), and `ttl_ms`.
3. **Click-Through Win32 Transparent Overlay HUD & Global Hotkey (`Alt+Shift+T`) in `ek_tray.pyw`**:
   - Add a focus-preserving, click-through topmost layered HUD window (`WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE` — zero focus theft or mouse blocking over borderless 3D games, excluded from self-OCR via `exclude_self=True`!) subscribing to `/v1/hud/events`, plus opt-in global hotkeys (`Alt+Shift+T` instant foreground/subtitle OCR translate, `Alt+Shift+H` toggle HUD visibility).

## 1. Non-Negotiable Hard Invariants

1. **Layer-0 (`poc/ek_core/`) 0-Byte Diff & Zero-Dependency Freeze**:
   - `git diff v0.2.0 -- poc/ek_core/` and `git diff -- poc/ek_core/` MUST remain **0 bytes**.
   - Add **0** extra packages to `poc\.venv` (use stdlib `ctypes`, `subprocess`, `struct`, `zlib`, `base64`, `threading` + OS-native WinRT `Windows.Media.Ocr` via persistent warm `powershell.exe -NoProfile` stdio worker + single-file zero-CDN `ui_cockpit.html` `< 108 KB`).
   - All `75/75` Stage-8 `.aimod` files AND all `51/51` official `runtime/mods_shelf/` dual-core LoRA `.aimod` files (`39` Stage-15 + `12` Stage-17 `skill_translate_ja_en.aimod`) MUST remain SHA-256 identical.
2. **Zero-Popup, Handle-Leak Immunity, Loopback Security & Zero-PII**:
   - **Loopback-only (`127.0.0.1` / `::1` -> `HTTP 403` otherwise)** on `/v1/perception/*` and `/v1/hud/*`.
   - **Strict Zero-PII & No Persistent Screen Captures**: Never persist raw user desktop screenshots to git or permanent disk (pass capture buffers in memory or clean up ephemeral staging inside `finally:` immediately after OCR), and scrub all returned window titles / file paths via `scrub_pii_text` (`<LAN_HOST>`, `<USER_HOME>`, `<REPO_ROOT>`).
   - **Zero Unsolicited Desktop Disruption During Tests/CI**: During `--self-check` and `--live-npu-bench`, render synthetic test bitmaps off-screen via Win32 GDI `CreateDIBSection` + `DrawTextW` (never flashing visible windows or registering global OS hotkeys in automated tests, and never stealing user focus!).
   - **0 GDI / USER / Win32 Handle Leaks & 0 Orphan Workers**: Verify `0` leaked GDI handles across 50 capture + HUD render cycles, and guarantee the persistent warm WinRT OCR worker PID is deterministically terminated in `close()` (never blanket `taskkill /IM powershell.exe` or `python.exe`).
   - **0** private LAN IPs, OS usernames, or Simplified-CN characters in any added/modified repository file (`PRIVATE_IP_RE == 0` hits).

## 2. Step-by-Step Implementation & Execution Plan

### Track 18-1: 0%-GPU Spatial Window & Region-Aware Fast Screen OCR (`poc/poc_a_router/screen_perception.py`)
1. **Win32 Window Topology & In-Memory 32-bit BMP Capture (`0` GDI Leaks)**:
   - Implement `list_visible_windows(*, exclude_pids: set[int] = ...) -> list[dict[str, Any]]` using `EnumWindows`, `IsWindowVisible`, `GetWindowTextW`, `DwmGetWindowAttribute(DWMWA_EXTENDED_FRAME_BOUNDS=9)` (fallback `GetWindowRect`), and process basename lookup — returning `{hwnd, pid, process_name, title_redacted, bbox: [x, y, w, h], is_foreground}` while filtering out zero-size, cloaked, or Engram's own HUD/Cockpit windows (`exclude_self=True`).
   - Implement `capture_rect_or_window_bmp(...) -> tuple[bytes, list[int], dict[str, Any]]` using `CreateDIBSection` (32-bit BGRA top-down/bottom-up BMP) + `PrintWindow(PW_RENDERFULLCONTENT=2)` / `BitBlt(SRCCOPY)` with unconditional `DeleteObject` / `DeleteDC` / `ReleaseDC` cleanup in `finally:`.
   - Also implement a pure-GDI off-screen synthetic test-frame generator `render_synthetic_multiregion_bmp(blocks: Sequence[dict[str, Any]], width=1280, height=720) -> bytes` (`CreateCompatibleDC` + `CreateDIBSection` + `CreateFontW` + `DrawTextW`) so CI and live NPU benchmarks can test exact multi-region EN/JA spatial OCR deterministically with zero screen popups!
2. **Warm Persistent WinRT `Windows.Media.Ocr` Worker & Spatial Region Clustering**:
   - Implement `WarmWinRtOcrWorker` launching at most 1 owned `powershell.exe -NoProfile` (`CREATE_NO_WINDOW`) process on first OCR call that keeps `[Windows.Media.Ocr.OcrEngine]` (`en-US` and `ja`, plus `"auto"` dual/primary language selection) warm in memory and reads/writes single-line JSON over stdin/stdout (`< 100 ms` warm recognition per frame, owned-PID clean shutdown in `close()`).
   - Cluster recognized OCR lines by vertical & horizontal proximity into coherent `SpatialTextBlock` items:
     - Compute normalized center `(cx, cy)` relative to the captured window/screen and assign `region_tag` (`"top-left"`, `"top-center"`, `"top-right"`, `"center-left"`, `"center"`, `"center-right"`, `"bottom-left"`, `"bottom-center"`, `"bottom-right"`), `is_subtitle_band` (`cy >= 0.68` and centered horizontally), and optional `speaker_prefix` (e.g., `"Alice:"`, `"[Commander]"`).
3. **Endpoints in `ek_daemon.py` (loopback-only)**:
   - `GET /v1/perception/windows`: List visible windows (PII-scrubbed titles, process names, `bbox`).
   - `POST /v1/perception/screen`: Accept `{window_query="foreground", crop_bbox=None, ocr_lang="auto"|"en"|"ja", image_bmp_base64=None, exclude_self=True}` -> return structured `blocks` (`region_tag`, `is_subtitle_band`, `speaker_prefix`, `bbox`, `text`), `capture_ms`, and `ocr_ms`.
   - `POST /v1/perception/translate_query`: Accept `{window_query="foreground", region_hint="auto", speaker_hint="", target_lang="ja"|"en", style_mode="literal_clean"|"persona_explain", scopes=None, image_bmp_base64=None, emit_hud=True}`:
     - Resolve the best-matching `SpatialTextBlock`(s) (matching `speaker_hint` first, then `region_hint` aliases including Japanese `"右下"->"bottom-right"`, `"左上"->"top-left"`, `"字幕"|"下"->"subtitle"`, `"中央"->"center"`, defaulting `"auto"` to `is_subtitle_band` or largest central/active block!).
     - Automatically append `f"game:{stem}"` / `f"app:{stem}"` to `scopes` based on the matched window's `process_name` so app/game-specific glossaries activate automatically!
     - Translate via Stage-17 `TranslationService.run_oneshot`, publish a `HudOverlayEvent` when `emit_hud=True`, and return `{matched_window, selected_block, translation, hud_event_id, total_wall_ms}`.

### Track 18-2: Local HUD & 3D-Avatar Speech-Bubble Event Bus (`poc/poc_a_router/hud_event_bus.py`)
1. **Multi-Subscriber Pub/Sub & 3D-Avatar-Ready Schema**:
   - Implement thread-safe `HudEventBus` (`deque(maxlen=64)` ring buffer + per-subscriber `queue.Queue` for zero-polling SSE streaming, automatic PII scrubbing via `scrub_pii_obj`).
   - Standardize `HudOverlayEvent`:
     `{event_id, timestamp, event_type, source_window, source_bbox: [x, y, w, h], gaze_target_xy: [gx, gy], region_tag, speaker_label, source_text, committed_text, provisional_text, tts_commit_delta, persona_id, style_mode, emotion_hint, ttl_ms}`.
   - Infer lightweight `emotion_hint` (`"alert"` on `Warning/Error/Alert/異常/警告/危険/!`, `"thinking"` on `?`/`？`, `"warm"` when `style_mode=="persona_explain"`, else `"neutral"`) so downstream 3D VRM avatar overlays can drive facial blendshapes & gaze `[gx, gy]` out of the box!
   - Wire `GET /v1/hud/events` (`text/event-stream` SSE with heartbeat comments + optional `?replay=N`), `GET /v1/hud/recent`, `POST /v1/hud/publish`, and `POST /v1/hud/clear` (all loopback-only), plus optional `emit_hud: bool = False` flag on `/v1/translate` and `/v1/translate/session` so live-stream cumulative captions can also stream straight to the HUD / 3D Avatar bus!

### Track 18-3: Click-Through Win32 Transparent Overlay HUD & Global Hotkeys in `ek_tray.pyw`
1. **Focus-Safe Click-Through Layered Window (`HudOverlayWindow` inside `poc/poc_a_router/ek_tray.pyw`)**:
   - Create a Pure Win32 64-bit safe borderless overlay window (`WS_POPUP` with `WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE`) titled `"EngramKernelHudOverlay"` (explicitly skipped by `screen_perception.py` when `exclude_self=True`!).
   - Render a clean rounded dark-glass subtitle banner (showing `speaker_label` / `region_tag` badge, `committed_text` in crisp white, `provisional_text` in soft cyan, and auto-hiding on `WM_TIMER` after `ttl_ms`) using 32-bit premultiplied ARGB `CreateDIBSection` + `UpdateLayeredWindow` with strict GDI cleanup (`0` GDI leaks across repeated renders!).
   - Include an off-screen headless render verifier `verify_hud_renderer_headless(cycles=50)` checking `GR_GDIOBJECTS` & `GR_USEROBJECTS` handle deltas (`== 0`) without showing a visible window during CI!
2. **Tray Menu & Optional Global Hotkeys (`Alt+Shift+T` / `Alt+Shift+H`)**:
   - Add `Translate Active Screen Now (Alt+Shift+T)` and `HUD Overlay Enabled (Alt+Shift+H)` items to `ek_tray.pyw`'s right-click menu, plus a background `/v1/hud/events` listener when HUD is enabled.
   - Register `RegisterHotKey` (`MOD_ALT | MOD_SHIFT | MOD_NOREPEAT`) **only** in interactive tray runs when `--enable-hotkeys` (default in `START-ENGRAM-TRAY.bat`, disabled automatically in `--headless-self-check`, graceful non-fatal warning if hotkey is already taken by another app) and always call `UnregisterHotKey` on exit.

### Track 18-4: Cockpit `Screen & HUD Bus` Inspector, Live 48 TOPS NPU Benchmark & Suite #31 (`31/31` Suites / `146` Checks PASS)
1. **Cockpit UI Integration (`poc/poc_a_router/ui_cockpit.html`, `< 108 KB`, `0` External URLs)**:
   - Inside the `Translate & Glossary` tab, add a compact **`Screen OCR & 3D-HUD Bus`** panel allowing 1-click Window List inspection, spatial `region_hint` / `speaker_hint` translation trigger, and live `/v1/hud/recent` event inspector showing `source_bbox`, `gaze_target_xy`, and `emotion_hint`.
2. **Real 48 TOPS NPU Silicon E2E Benchmark & Suite #31 (`poc/poc_a_router/run_stage18_screen_ocr_and_hud_bus.py`)**:
   - Run a zero-popup live 48 TOPS NPU benchmark (`--live-npu-bench`) using `render_synthetic_multiregion_bmp` (`1280x720` frame containing: (1) `top-left`: `"SYSTEM: FPS 120 | NPU Ready"`, (2) `bottom-center` subtitle band: `"The Starlight Beacon on Chronos Spire requires 3 Resonance Crystals."`, and (3) `bottom-right` squad chat: `"Alice: Warning! The Void Engine drained 42.5% of the Eclipse Ward!"`):
     1. **Warm WinRT Spatial OCR Latency & Accuracy**: Measure cold vs 5-run warm `POST /v1/perception/screen` latency (verifying warm OCR `< 150 ms`, accurate `top-left` / `bottom-center` (`is_subtitle_band=True`) / `bottom-right` (`speaker_prefix="Alice"`) clustering, `0%` GPU interference, and `0` GDI leaks).
     2. **End-to-End `"画面の右下のアリスがなんて言ってるか相棒口調で教えて"` Spatial Query (`< 1.0 s`)**: Call `POST /v1/perception/translate_query` with `region_hint="右下"`, `speaker_hint="Alice"`, `style_mode="persona_explain"` (with `persona_warm_partner` + `skill_translate_ja_en` + dynamic glossary terms registered under `game:synthetic_hud`) -> verify ONLY Alice's block is selected, all glossary terms (`虚無機関`, `蝕の結界`) and `42.5%` survive 100% in warm partner voice, and total capture+OCR+NPU latency is recorded!
     3. **3D-Avatar HUD Event Bus SSE & Self-Exclusion Proof**: Verify a live `GET /v1/hud/events` SSE subscriber receives the `HudOverlayEvent` within `< 20 ms` of completion with valid `source_bbox`, `gaze_target_xy`, `emotion_hint="alert"`, and `tts_commit_delta`, and verify `exclude_self=True` excludes `"EngramKernelHudOverlay"`.
     4. **50-Cycle GDI/USER Handle-Leak & Owned OCR Worker Cleanup Audit**: Verify `0` leaked GDI/USER handles across 50 capture + HUD layered-render cycles and `0` orphan `powershell.exe` OCR workers after `runtime.close()`.
   - Implement **Suite #31 (`--self-check`, 5 fast deterministic checks)** and run **all 31/31 regression suites (`146` checks)** confirming `100%` exit code `0` (updating any `ui_cockpit.html` `< 108 KB` size assertions in Suites #28–#30 consistently), `poc/ek_core/` `0-byte` diff, `75/75` Stage-8 + `51/51` official shelf `.aimod` SHA-256 invariance, Desktop `:8080/health == 200`, `HKCU\...\Run` clean, and `PRIVATE_IP_RE == 0`.
   - Write the complete Japanese audit report to `05_poc_and_eval/results/STAGE18_SPATIAL_SCREEN_OCR_AND_HUD_BUS_AUDIT.md` (leave uncommitted for review).

※進捗ログ・最終完了報告・監査レポート（`STAGE18_SPATIAL_SCREEN_OCR_AND_HUD_BUS_AUDIT.md`）の解説本文はすべて日本語で出力してください。
