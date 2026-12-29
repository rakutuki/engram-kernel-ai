# Stage-26 (`v0.8.0` Release Integration) Antigravity Prompt: Non-Force Incremental Public Exporter, Bilingual `v0.8.0` Documentation Sync, Local `main` Fast-Forward Merge & `dist_public` Staging

## 0. Role, Baseline & Non-Negotiable Release Rules

You are **Antigravity**, release & systems integration lead working on `engram-kernel-ai` (`%USERPROFILE%\hermes_workspace\engram-kernel-ai`) on Windows 11.

Read `05_poc_and_eval\V080_MAIN_MERGE_AND_PUBLIC_RELEASE_PLAN_JA.md` first.
We are promoting **`feat/v08-ssd-deep-vault` (`cc61acd`)** — containing Stage-24 / 24.1 (On-Demand SSD Deep Vault + `4.04x` `hybrid_cmoe` speedup + `forge_aimod_via_architecture.py` batch `.aimod` factory) and Stage-25 / 25.1 (`2.86 MB` Pre-Crystallized `.aimod` Pack + **`87.5%` [`21/24`]** Pure-NPU Grounded Synthesis with `0` `llama-server` & `0` LAN) — into **`v0.8.0`** on local **`main`** and staging the incremental **`v0.8.0`** commit inside **`..\dist_public\engram-kernel-ai-public`** on top of the live public commit **`32e56b6` (`v0.7.1`)**.

### Hard Release Rules (Zero Exceptions)
1. **NO `git push` to Remote Yet**: Stage and tag **`v0.8.0`** cleanly on local `main` AND inside `..\dist_public\engram-kernel-ai-public` (parent = `32e56b6`), **but DO NOT run `git push` to GitHub or Hugging Face!** Final remote push happens only after independent post-export review.
2. **Preserve Public Git History (`32e56b6` / `v0.7.1`)**: NEVER delete `.git` inside `..\dist_public\engram-kernel-ai-public`! `v0.8.0` in `..\dist_public\engram-kernel-ai-public` MUST be a fast-forward child commit whose `HEAD~1` is `32e56b6` (keeping tag `v0.7.1` on `32e56b6` and adding annotated tag `v0.8.0` on the new `HEAD`).
3. **Layer-0 Microkernel Freeze**: `git diff v0.2.0 -- poc/ek_core/` == **`0 bytes`**, and **`0` extra `pip` packages**.
4. **Front-Door Hygiene & Zero PII**:
   - Preserve catchcopy **「基礎は最小、拡張幅は最大級！」** (`README.ja.md`) / ***"Minimal Core, Maximal Moddability."*** (`README.md`).
   - **Zero visible `Godot` prose mentions** in front-door `README.md` / `README.ja.md` (use "3D Games" / "3D ゲーム" and "Game & App C# SDK (`.NET 8`)" — note the link path `./sdk/godot_csharp/` is fine, just zero visible prose word `Godot`!), and **zero `15秒デモ` / `15-second demo` placeholders**.
   - **Zero OS usernames, zero real RFC1918 private LAN IPv4 addresses, zero tokens, and zero raw Simplified-CN characters** across the entire exported repo and `git log -p --all`.
   - Preserve `runtime/gateway_config.json`, `runtime/mods_shelf/qwen4_tech_core_ja.aimod`, and live `:18080` daemon state completely untouched.

---

## 1. Step-by-Step Implementation & Release Staging Tracks

### Track 26-A: Add `--incremental` Fast-Forward Mode to `poc/scripts/export_public_repo.py`

1. Extend `export_public_repo()` and CLI flags in `poc/scripts/export_public_repo.py` with **`--incremental`** (`incremental: bool = False`) and optional **`--tag <TAG_NAME>`** (e.g. `--tag v0.8.0`):
   - When `incremental=True`:
     - Require `(dst_root / ".git").is_dir()` (raise a clear `FileNotFoundError` if missing instead of running `git init`).
     - Record `parent_sha = git rev-parse HEAD` before syncing.
     - Collect `files = collect_exportable_files(...)`.
     - Remove any non-`.git` files/empty directories inside `dst_root` that are NO LONGER in `files` (so deleted/renamed tracked files are cleanly staged as deletions), and copy all files in `files` into `dst_root`.
     - Ensure release git author config (`engram-kernel-ai-release <release@engram-kernel-ai.local>`), run `git add -A`, and create the new commit (`commit --no-verify -m <commit_message>`) if `git status --porcelain` is non-empty.
     - If `--tag <TAG_NAME>` is provided, create/update an annotated tag (`git tag -a <TAG_NAME> -m <commit_message>`).
     - Run `audit_public_git_repo(dst_root)` across the full multi-commit `git log -p --all` history (`32e56b6..HEAD`) and return `parent_sha`, `commit_sha`, `tag`, `exported_file_count`, and `audit`!
   - Update default `--commit-message` to `"engram-kernel-ai v0.8.0: Pre-Crystallized .aimod Pack Forging, 87.5% Pure-NPU Grounded Synthesis & SSD Deep Vault"`.
   - Keep existing `--overwrite` fresh-init behavior 100% backward-compatible for clean-room tests (`run_stage21_oss_release_readiness.py`).

---

### Track 26-B: `v0.8.0` Version Bump & Documentation Sync (`README.md`, `README.ja.md`, `docs/`, `08_manuals/`, `ek_gui.pyw`)

1. **Update `README.md` (English) and `README.ja.md` (Japanese) Symmetrically to `v0.8.0`**:
   - Update title header from `v0.7.1 Public Beta` -> **`v0.8.0 Public Beta`**, and update Layer-0 freeze bullet from `v0.2.0 → v0.6.0` -> **`v0.2.0 → v0.8.0` (`0 bytes` diff)**.
   - Add the two verified `v0.8.0` milestones to **Verified Hardware Benchmarks** AND **Key Features** in both languages:
     1. **Pre-Crystallized `.aimod` Pure-NPU Grounded Q&A (`2.86 MB` 36-Topic Pack, `0` external LLM)**: **`87.5%` (`21/24`)** (`100%` `6/6` out-of-cartridge hallucination guard, **`0.58 ms`** Shelf Auto-Recall at `83.3%` / `32.0 tok/s`, **`+4.4 MB`** RAM delta).
     2. **On-Demand SSD Deep Vault (`30.5 GB` `Qwen4` `mmap` + `--cpu-moe` Vulkan Hybrid)**: **`0.0 MB` idle/evicted RAM** (1-time cold extraction at `~3.46 GB` Private RAM -> `.aimod` crystallization -> **`~0.51 s` TTFT** pure-NPU paraphrased recall; automatic `3,584 MB` hard clamp & `0%` iGPU in 3D-game coexist mode).
     3. **Batch `.aimod` Knowledge Pack Forging CLI (`poc/scripts/forge_aimod_via_architecture.py` & `mod_studio.py`)**: Distills topic specs (`05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json`) from **any OpenAI-compatible `/v1` teacher server** (with optional `ArcHitecture` Cockpit profile switching, Japanese correction, and `ControlVector` support) into verified pure-data `.aimod` cartridges (`0` Simplified-CN via `CJKPurityGate`).
   - Update the Research Chronology link description from `Stage 1–21` -> **`Stage 1–26`**.
2. **Update `docs/RESEARCH_CHRONOLOGY_JA.md` & `08_manuals/01_DEVELOPER_AIMOD_AUTHORING_TUNING_AND_OPS_MANUAL.md`**:
   - Append concise entries for Stage 22–26 (`v0.7.0` -> `v0.7.1` -> `v0.8.0` Stage-24, 24.1, 25, 25.1, 26) with links to `06_reports/24_...md` through `06_reports/28_...md` in `docs/RESEARCH_CHRONOLOGY_JA.md`.
   - Add a practical `v0.8.0` usage section in `08_manuals/01_DEVELOPER_AIMOD_AUTHORING_TUNING_AND_OPS_MANUAL.md` showing:
     - How to batch-forge a multi-topic `.aimod` pack via `forge_aimod_via_architecture.py` (both generic OpenAI `/v1` server example using `127.0.0.1` / `<PRIVATE_LAN_HOST>` and `ArcHitecture` `--teacher-profile qwen4_f --auto-switch-profile`),
     - How to configure On-Demand SSD Deep Vault (`local_ssd_mmap`, `hybrid_cmoe`, `game_safe_coexist`) from Native Desktop GUI (`OPEN-ENGRAM-GUI.bat`) or `/v1/vault/configure`.
   - Update version display string in `poc/poc_a_router/ek_gui.pyw` (and `06_reports/assets/engram_kernel_architecture_overview.svg` ONLY if it has a `v0.7.x` version badge; do NOT modify historical `STAGE21..23` audit reports!). Check `run_stage21_oss_release_readiness.py` and `run_stage23_native_gui_and_i18n.py` to ensure no test hardcodes `"v0.7.1"`.

---

### Track 26-C: Release Audit Suite #38, Local `main` Merge (`v0.8.0`), and Incremental `dist_public` Staging

1. **Create `poc/poc_a_router/run_stage26_v080_release_audit.py` (`Suite #38`, `< 15 s` `--self-check`)**:
   - Check 1: `git diff v0.2.0 -- poc/ek_core/` == `0 bytes`.
   - Check 2: `README.md` & `README.ja.md` `v0.8.0` parity, required catchcopies present, `0` visible `Godot` prose mentions (excluding `./sdk/godot_csharp/` URL target), `0` `15秒` / `15-second` placeholders, `0` Simplified-CN characters.
   - Check 3: Temp-repo test of `export_public_repo.py --incremental --tag v0.8.0` verifying parent commit SHA preservation (`HEAD~1 == initial_sha`), deleted-file cleanup, annotated tag creation, and `audit_public_git_repo()` `5/5 PASS`.
   - Check 4: Zero-PII / Zero-LAN-IP / Zero-Username / Zero-Simplified-CN scan across all Stage 24–26 reports, specs, prompts, and code files.
2. **Run Full 38/38 Regression Verification (`Stage 1` through `Stage 26`)**:
   - Confirm all **38/38** suites exit `0`!
   - Write final release audit report `06_reports/28_stage26_v080_release_and_public_export_audit.md` and commit everything cleanly on `feat/v08-ssd-deep-vault`.
3. **Fast-Forward Merge into Local `main` & Stage Incremental `..\dist_public\engram-kernel-ai-public`**:
   - Checkout local `main` (`e12f8ea`), run `git merge --ff-only feat/v08-ssd-deep-vault` (since `feat/v08-ssd-deep-vault` branched directly from `e12f8ea`, this will be a 100% clean fast-forward!), and create local annotated tag `v0.8.0`.
   - Run `poc/scripts/export_public_repo.py --out-dir ..\dist_public\engram-kernel-ai-public --incremental --tracked-only --tag v0.8.0 --json` (note: check whether `32e56b6` included or excluded `*_PROMPT.md` — `32e56b6` included all tracked prompts [`30` files], so keep consistent flags so existing files aren't unexpectedly mass-deleted, or verify `git diff --stat v0.7.1..v0.8.0` inside `..\dist_public\engram-kernel-ai-public` shows ONLY genuine `v0.8.0` additions & updates!).
   - Verify inside `..\dist_public\engram-kernel-ai-public`:
     - `git rev-parse v0.7.1` == `32e56b6...` and `git rev-parse HEAD~1` == `git rev-parse v0.7.1`!
     - `audit_public_git_repo` == **`PASSED` (`0` violations)** + `0` raw Simplified-CN characters across all tracked files!
     - **`git status` clean, and DO NOT run `git push`!** Report exact commit hashes and `git diff --stat v0.7.1..v0.8.0` for final review.
