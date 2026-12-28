# Stage-21 (`v0.7.0` Public Beta): One-Click `SETUP-ENGRAM.bat`, Core Weights Bootstrapper, `NPU -> GPU -> CPU` Auto-Fallback, Bilingual README & Zero-PII Clean Public Export

## 0. Background & Mission

`engram-kernel-ai` has reached **`v0.6.0`** (`1da0390`, annotated tag `v0.6.0`, **33/33 regression suites / 156 checks PASS**, `0 bytes` diff in `poc/ek_core/` across `v0.2.0 -> v0.6.0`), paired with companion partner **`reverie-core v0.3.0`** (`9cf83b9`, `11/11` suites PASS).

Before publishing `engram-kernel-ai` to public GitHub, **Stage-21 (`v0.7.0`)** eliminates every third-party onboarding barrier so any developer who runs `git clone` on Windows 10/11 (whether on a 48 TOPS Lunar Lake Copilot+ PC **or** a standard GPU/CPU PC without an NPU) can install, obtain weights, launch the tray/Cockpit, and verify health in minutes — while providing a deterministic, non-destructive clean public Git export verified to have **0 PII / 0 local usernames / 0 LAN IPs across 100% of `git log -p`**.

Follow **`GEMINI.md` §4 (4-Tier Quota-Saving Subagent Routing Policy)** throughout execution.

## 1. Non-Negotiable Hard Invariants

1. **Layer-0 (`poc/ek_core/`) 0-Byte Diff & Existing Dev Venv Safety**:
   - `git diff v0.2.0 -- poc/ek_core/` and `git diff -- poc/ek_core/` MUST remain **0 bytes**.
   - **Protect Existing `poc\.venv`**: Add **0** extra packages to the live `poc\.venv`, and ensure `SETUP-ENGRAM.bat` NEVER deletes, downgrades, or modifies an already-healthy `poc\.venv` unless `--recreate-venv` is explicitly passed.
   - All `75/75` Stage-8 `.aimod` files and `51/51` official `runtime/mods_shelf/` `.aimod` files MUST remain SHA-256 identical, and live `runtime/gateway_config.json` MUST remain intact at exit.
2. **Non-Destructive Git History Policy**:
   - **NEVER run `git filter-branch`, `git filter-repo`, or destructive `git reset` on the local `main` branch** — all existing local commits and annotated tags (`v0.2.0` .. `v0.6.0`) MUST remain 100% intact.
   - Public history cleaning is achieved by (a) sanitizing any remaining local absolute paths/IPs in tracked files on `main`, and (b) building `poc/scripts/export_public_repo.py` which materializes a standalone, squashed/clean public Git repository in a separate staging directory (tested in `%TEMP%` during `--self-check`, never tracked in Git) and audits `git log -p --all` on that exported repo.
3. **Silent Zero-Popup & `cp932` Safety**:
   - All tests (`--self-check`), doctor checks, and bootstrapper smoke runs MUST execute with `play_audio=False`, zero browser launches (`--open-ui` off), zero `CeVIO-*` probing, zero `HKCU\...\Run` mutations, and `sys.stdout.reconfigure(encoding="utf-8", errors="replace")`.

## 2. Step-by-Step Implementation Plan

### Track 21-1: `NPU -> GPU -> CPU` Automatic OpenVINO Device Fallback (`poc/poc_a_router/device_resolver.py`, `poc/poc_b_socket/ov_lora_runtime.py`, `poc/poc_a_router/hal_core_adapter.py`, `ek_daemon.py`, `setup_doctor.py`, `ui_cockpit.html`)
1. **`resolve_openvino_device()` (`poc/poc_a_router/device_resolver.py`)**:
   - Query `openvino.Core().available_devices` safely (caching available device list + full `FULL_DEVICE_NAME` strings).
   - Support `requested_device` values `"auto"`, `"NPU"`, `"GPU"`, `"CPU"` (plus indexed `"GPU.0"`, `"GPU.1"`), and boolean `strict_device: bool = False`:
     - When `requested_device.lower() == "auto"`: pick `"NPU"` if present -> else `"GPU"` if present -> else `"CPU"`.
     - When `requested_device.upper() == "NPU"` and `"NPU"` is NOT in `available_devices`:
       - If `strict_device=True`: raise a clear `RuntimeError` (preserving strict benchmark enforcement).
       - If `strict_device=False` (default for tray/daemon user launch): gracefully fall back to `"GPU"` -> `"CPU"`, recording `fallback_active=True`, `requested_device="NPU"`, `resolved_device=...`, and `fallback_reason="NPU not detected on this system; auto-selected <DEV>"`.
   - **Device-Safe OpenVINO Property Filter (`filter_ov_config_for_device(ov_config, resolved_device)`)**:
     - Strip all `NPU`-specific keys (`NPU_USE_NPUW`, `NPUW_*`, `NPU_COMPILATION_MODE_PARAMS`, etc.) whenever `not resolved_device.upper().startswith("NPU")`, preventing OpenVINO `GPU`/`CPU` plugin `Unsupported property` exceptions!
     - If `AdapterConfig` (`MODE_STATIC_RANK`) or `prompt_lookup` raises an unsupported-feature warning/error on a fallback device during pipeline init, gracefully degrade to base `LLMPipeline` without crashing the daemon and surface `adapter_hw_mode` in `/v1/status`.
2. **Daemon, Tray, Setup Doctor & Cockpit Integration**:
   - Expose `device_info` (`requested_device`, `resolved_device`, `available_devices`, `device_full_name`, `fallback_active`, `fallback_reason`) in `GET /v1/status` and `GET /v1/system/doctor`.
   - In `Setup Doctor`, treat non-NPU PCs running cleanly on `GPU` or `CPU` fallback as **`WARN` ("Running on GPU/CPU fallback — 48 TOPS Intel NPU recommended for 0%-GPU game coexistence")** rather than a hard `FAIL`, so non-NPU users get an encouraging green/amber diagnostic!
   - Update `ui_cockpit.html` (staying `< 122 KB` with `0` external URLs) to show the active `resolved_device` badge in the top bar.

### Track 21-2: Core Weights & Shelf Bootstrapper + HF Release Packager (`runtime/models_manifest.json`, `runtime/gateway_config.example.json`, `poc/scripts/bootstrap_models.py`)
1. **Tracked Zero-PII Config Templates**:
   - Create `runtime/gateway_config.example.json` (defaulting `"ov_device": "auto"`, `"core_profile": "balanced"`, `"upstream_url": ""`, zero LAN IPs, zero usernames) and `runtime/models_manifest.json` describing:
     - `balanced` (`qwen3-1.7b-52k-triage-v2-int4-ov`) & `ultra-slim` (`ek-1.16b-52k-v3`) expected files (`openvino_model.xml`, `openvino_model.bin`, `openvino_tokenizer.xml`, `config.json`, triage/friction sidecar metadata), approximate sizes, license (`Apache-2.0`, base `Qwen/Qwen3-1.7B`), and configurable Hugging Face repo ID (`ENGRAM_HF_REPO_ID`, default placeholder `rakutuki/engram-kernel-52k-ov`).
2. **`poc/scripts/bootstrap_models.py` (Pure-Stdlib HTTPS + 3-Mode Resolution)**:
   - `--check`: Fast `< 0.5 s` offline verification of local core IRs, `runtime/gateway_config.json` (copying from `gateway_config.example.json` ONLY if `gateway_config.json` does not exist!), and `runtime/mods_shelf/`.
   - `--download [--profile balanced|ultra-slim|all] [--repo-id ...] [--base-url ...]`: Pure-stdlib `urllib.request` downloader with HTTP `Range` resume, progress indicator, atomic `.part` rename, and SHA-256 verification (testable locally against an ephemeral `127.0.0.1` loopback HTTP server in Suite #34 with zero external internet access required!).
   - `--prepare-hf-bundle --out-dir <DIR>`: Packages a ready-to-upload Hugging Face folder metadata skeleton (or symlinks/copies verified local IR files + auto-generated bilingual `README.md` Model Card with `license: apache-2.0`, `base_model: Qwen/Qwen3-1.7B`, SHA-256 manifest, and zero-PII scan) so publishing weights to Hugging Face takes a single `hf upload` command.
   - Clear guidance printout for `--build-from-stock` pointing to the reproducible Stage-12/13 surgery scripts when building directly from official `Qwen/Qwen3-1.7B`.

### Track 21-3: One-Click `SETUP-ENGRAM.bat` & Lightweight Runtime Lockfiles (`SETUP-ENGRAM.bat`, `requirements-runtime.txt`, `requirements-studio-optional.txt`, `LICENSE`, `NOTICE`)
1. **Dependency Split**:
   - Create `requirements-runtime.txt` containing ONLY the minimal packages required to run `engram-kernel-ai` daemon, tray, NPU/GPU/CPU OpenVINO GenAI runtime, `.aimod` compiler, OCR/Voice bridges, and Cockpit (`openvino`, `openvino-genai`, `openvino-tokenizers`, `safetensors`, `numpy`, `psutil` pinned to compatible versions matching the verified environment — exclude multi-GB `torch`!).
   - Create `requirements-studio-optional.txt` documenting optional PyTorch / NNCF packages needed only for local LoRA training / quantization surgery.
2. **`SETUP-ENGRAM.bat` (Idempotent, Non-Destructive One-Click Installer)**:
   - Supports interactive double-click AND headless CLI flags: `--verify-only`, `--skip-download`, `--skip-warmup`, `--with-studio`, `--non-interactive`.
   - Step 1: Locate Python `3.11–3.13` (`py -3.12` / `py -3.11` / `py -3.13` / `python`).
   - Step 2: If `poc\.venv\Scripts\python.exe` already exists, skip creation & pip install unless `--upgrade-deps` or `--recreate-venv` is passed (protecting developer workstations!). Otherwise create `poc\.venv` and `pip install -r requirements-runtime.txt`.
   - Step 3: Run `bootstrap_models.py --check` (or `--download` when weights are missing and `--skip-download` is not set), materialize `runtime/gateway_config.json` from `gateway_config.example.json` if absent.
   - Step 4: Unless `--skip-warmup` is passed, run a silent 1-token device probe & Setup Doctor CLI summary (`play_audio=False`), printing the exact next command (`START-ENGRAM-TRAY.bat`).
3. **OSS Licensing (`LICENSE` & `NOTICE`)**:
   - Add root `LICENSE` (standard full Apache License 2.0 text) and `NOTICE` (attributing `engram-kernel-ai` contributors and documenting that derived 52K core weights build upon `Qwen/Qwen3-1.7B`, Apache License 2.0).

### Track 21-4: Tracked-File Path Scrubbing, Non-Destructive Clean Public Exporter (`poc/scripts/export_public_repo.py`) & Bilingual `README.md` / `README.ja.md`
1. **Sanitize Tracked Files on `main` (Zero Raw Usernames / Zero Real LAN IPs)**:
   - Scan all `git ls-files` in `engram-kernel-ai`. Replace any remaining hardcoded Windows user directory paths (`C:\Users\<USER>\...`), personal machine hostnames, or real private LAN IPs in tracked Markdown/prompts/scripts with `<WORKSPACE_ROOT>`, `<USER_HOME>`, or `<LAN_UPSTREAM_HOST>` (preserving synthetic test-only IPs in security unit tests via explicit documented test fixtures).
2. **Bilingual Showcase `README.md` (English) + `README.ja.md` (Japanese) + `docs/RESEARCH_CHRONOLOGY_JA.md`**:
   - Preserve the entire current Stage 1–20 technical chronology & audit links verbatim in **`docs/RESEARCH_CHRONOLOGY_JA.md`** (updating it with Stage-21!).
   - Author a crisp, high-impact **`README.md` (English)** and **`README.ja.md` (Japanese)** cross-linked at line 1 (`[English](./README.md) | [日本語](./README.ja.md)`), featuring:
     - Architecture SVG (`./06_reports/assets/engram_kernel_architecture_overview.svg`) & 15-second demo GIF slot (`docs/assets/RECORDING_GUIDE.md` explaining the 15s capture recipe),
     - 30-second "Why Modding AI?" value proposition (`One Cartridge, Any Engine Tier`, pure-data `.aimod`, `0%` 3D-GPU NPU residency, automatic `NPU -> GPU -> CPU` fallback),
     - **3-Step Windows Quickstart** (`git clone` -> `SETUP-ENGRAM.bat` -> `START-ENGRAM-TRAY.bat`),
     - **Verified Lunar Lake 48 TOPS NPU Benchmark Table** (`0.013 ms` 2-Slot LoRA, `55.0 ms` `0%`-GPU Spatial OCR, `867 ms` [`3.39×`] Sentence-Streaming TTS + 50 Hz Lip-Sync, `41.88 ms` `P2 -> P0` 1-Token Preemption, `5.33×` fewer 30-FPS drops during 3D gaming),
     - Ecosystem links (`reverie-core` 2.5D Resident Companion, Godot 4 C# SDK `sdk/godot_csharp/`, Zero-Dep MCP Server, Developer Manual `08_manuals/`, Research Chronology `docs/RESEARCH_CHRONOLOGY_JA.md`, Apache-2.0 License).
3. **Non-Destructive Public Git Exporter & History Auditor (`poc/scripts/export_public_repo.py`)**:
   - Copies only clean `git ls-files` (supporting an optional `--exclude-internal-prompts` flag if the owner chooses, defaulting to keeping sanitized docs while strictly excluding any untracked caches, `.venv`, `poc/.cache`, `runtime/gateway_config.json`, `.aimod` caches, `.blob` files) into `--out-dir <TARGET>` (`git init -b main` + single clean initial commit `feat: initial public release of engram-kernel-ai v0.7.0`).
   - Runs built-in **`audit_public_git_repo(target_dir)`** over `git log -p --all` verifying:
     1. `0` matches for current OS username (`getpass.getuser()`, case-insensitive),
     2. `0` non-fixture private LAN IPs,
     3. `0` tracked files `> 10 MiB`,
     4. `0` forbidden binary/runtime extensions (`.blob`, `.venv`, `gateway_config.json`),
     5. Presence of `LICENSE`, `NOTICE`, `README.md`, `README.ja.md`, `SETUP-ENGRAM.bat`, `requirements-runtime.txt`.

### Track 21-5: Suite #34 (`34/34` Suites / `161` Checks PASS) & Audit Report
1. **`poc/poc_a_router/run_stage21_oss_release_readiness.py` (`--self-check`, 5 checks in `< 10 s`)**:
   - **Check 1**: `resolve_openvino_device()` unit & live fallback matrix (`auto` on `["CPU"]` -> `CPU`; `NPU` non-strict on `["GPU", "CPU"]` -> `GPU` with `NPUW_*` keys stripped; `NPU` strict on `["CPU"]` -> raises `RuntimeError`; live CPU fallback 1-step smoke or mock pipeline check).
   - **Check 2**: `bootstrap_models.py` loopback HTTP download + Range resume + SHA-256 tamper rejection + `--prepare-hf-bundle` Model Card & `NOTICE` generation in a temp folder.
   - **Check 3**: `SETUP-ENGRAM.bat --verify-only --non-interactive` exit code `0` without mutating existing `poc\.venv` or `runtime/gateway_config.json`.
   - **Check 4**: Tracked files (`git ls-files`) Zero-Username / Zero-Real-LAN-IP / `LICENSE` + `NOTICE` + bilingual `README.md` & `README.ja.md` + `docs/RESEARCH_CHRONOLOGY_JA.md` link integrity check.
   - **Check 5**: End-to-end `export_public_repo.py` into a temporary directory -> full `git log -p --all` audit passes `100%` (`0` PII, `0` large binaries) -> cleanup temp directory.
2. **Full Regression Pass (`34/34` Suites / `161` Checks)**:
   - Run all 34 regression suites confirming `100%` PASS, `git diff v0.2.0 -- poc/ek_core/` == `0 bytes`, `75/75` Stage-8 & `51/51` shelf `.aimod` SHA-256 unchanged, and write `05_poc_and_eval/results/STAGE21_OSS_RELEASE_READINESS_AUDIT.md` in Japanese (leave working tree uncommitted for independent review).
