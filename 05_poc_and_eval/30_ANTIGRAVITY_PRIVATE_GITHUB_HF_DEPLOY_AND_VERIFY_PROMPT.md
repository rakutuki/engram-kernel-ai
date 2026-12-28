# Stage-22: Strictly Private GitHub (`engram-kernel-ai` + `reverie-core`) & Private Hugging Face (`engram-kernel-52k-ov`) Deployment & Clean-Room Verification

## 0. Background & Mission

Both repositories and the sanitized Hugging Face core weights bundle have completed full OSS release readiness and 5-gate Zero-PII audits:
- **`engram-kernel-ai` (`v0.7.0`)**: 34/34 suites (161 checks) PASS, `0 bytes` diff in `poc/ek_core/`, all 26 core weight file SHA-256 digests pinned in `runtime/models_manifest.json`, and `poc/scripts/bootstrap_models.py` upgraded with Private Hugging Face Bearer token resolution + cross-origin CDN/S3 redirect `Authorization` stripping (`_SafeAuthRedirectHandler`).
- **`reverie-core` (`v0.3.1`, `25a01c3`)**: 12/12 suites (36 checks) PASS, `SETUP-REVERIE.bat`, `PREVIEW-REVERIE-DEMO.bat`, Apache-2.0 `LICENSE`, bilingual `README.md` / `README.ja.md`, and clean public exporter.
- **Pre-audited Staging Packages in `<WORKSPACE_ROOT>\dist_public\`**:
  - `engram-kernel-ai-public` (clean 1-commit Git repository, 0 PII in `git log -p --all`)
  - `reverie-core-public` (clean 1-commit Git repository, 0 PII in `git log -p --all`)
  - `hf_engram_kernel_52k_ov` (30 files, `1,454.53 MiB`, 28L `balanced` + 24L `ultra-slim` OpenVINO INT4 IR + Model Card + `LICENSE` + `NOTICE` + `models_manifest.sha256.json`, `pii_findings == 0`)

Your mission is to deploy all three packages **STRICTLY AS PRIVATE (`private=True` / `--private`)** to Hugging Face Hub and GitHub using the user's pre-authenticated local CLI sessions (`gh` and `huggingface_hub`), and then perform a live clean-room clone & authenticated SHA-256 download rehearsal in `%TEMP%` to prove everything works end-to-end before the owner ever flips visibility to Public.

Follow **`GEMINI.md` §4 (4-Tier Quota-Saving Subagent Routing Policy)** throughout execution.

## 1. Non-Negotiable Security & Privacy Invariants

1. **STRICTLY PRIVATE ONLY (`isPrivate == true` / `private == True`)**:
   - **NEVER pass `--public` or `private=False` anywhere.**
   - Every remote repository MUST be verified via API (`HfApi().repo_info(...).private is True` on Hugging Face; `gh repo view ... --json isPrivate,visibility` -> `isPrivate == true` & `visibility == "PRIVATE"` on GitHub) **BOTH BEFORE uploading/pushing AND AFTER uploading/pushing**. If any target repo exists and is NOT private, ABORT immediately without pushing!
2. **Zero Token / Credential Exposure**:
   - NEVER print, log, echo, or write any token (`hf_...`, `gho_...`, `ghp_...`, `Authorization` headers) to stdout, stderr, files, or audit reports.
   - NEVER ask the user to paste tokens in chat. If `AUTH-GITHUB-AND-HF.bat --status-only` exits non-zero, stop immediately and instruct the user in Japanese to run `AUTH-GITHUB-AND-HF.bat` once in their terminal.
3. **Zero Mutation of Local Dev Git History**:
   - Do NOT add public `origin` remotes to or push raw history from the local R&D repositories (`<WORKSPACE_ROOT>\engram-kernel-ai` or `<WORKSPACE_ROOT>\reverie-core`). Push **ONLY** from the sanitized single-commit repositories in `<WORKSPACE_ROOT>\dist_public\engram-kernel-ai-public` and `<WORKSPACE_ROOT>\dist_public\reverie-core-public`!
   - `git diff v0.2.0 -- poc/ek_core/` MUST remain `0 bytes`.

## 2. Step-by-Step Execution Plan

### Step 1: Pre-Flight Auth, SHA-256 Manifest & Clean Export Sync
1. Ensure `%ProgramFiles%\GitHub CLI` is on `PATH` if installed there, then execute `AUTH-GITHUB-AND-HF.bat --status-only`.
   - Verify exit code `0` (`GitHub CLI: 1`, `Hugging Face (Write): 1`).
   - Query authenticated account handles safely:
     - `GH_USER`: `gh api user --jq .login`
     - `HF_USER`: `huggingface_hub.whoami()["name"]`
2. Verify `runtime/models_manifest.json` has all 26 non-null 64-hex SHA-256 digests matching `..\dist_public\hf_engram_kernel_52k_ov\models_manifest.sha256.json`. If `HF_USER` differs from the default namespace in `runtime/models_manifest.json` (`hf_repo_id_default`) or `README.md` / `README.ja.md` clone URLs (`GH_USER`), align `hf_repo_id_default` to `<HF_USER>/engram-kernel-52k-ov` (and GitHub URLs if needed), re-run `poc\poc_a_router\run_stage21_oss_release_readiness.py --self-check`, and refresh `..\dist_public\engram-kernel-ai-public` and `..\dist_public\reverie-core-public` via `export_public_repo.py --overwrite` confirming `100%` Zero-PII audit PASS!

### Step 2: Private Hugging Face Model Hub Deployment (`<HF_USER>/engram-kernel-52k-ov`)
1. Using `poc\.venv\Scripts\python.exe` and `huggingface_hub.HfApi`:
   - Call `api.create_repo(repo_id=f"{hf_user}/engram-kernel-52k-ov", repo_type="model", private=True, exist_ok=True)`.
   - **Pre-Upload Privacy Gate**: Call `info = api.repo_info(repo_id=..., repo_type="model")` and assert `info.private is True` (abort immediately if not `True`!).
   - Upload `..\dist_public\hf_engram_kernel_52k_ov` via `api.upload_folder(repo_id=..., repo_type="model", folder_path=..., commit_message="feat: initial private staging upload of 52K dual-core OpenVINO INT4 weights (v0.7.0)")`.
   - **Post-Upload Privacy & Anonymous-Deny Verification**:
     - Re-check `api.repo_info(...).private is True` and verify all `30` expected files exist in `[s.rfilename for s in info.siblings]`.
     - Send an **unauthenticated** `urllib.request` (`headers={"User-Agent": "engram-privacy-probe"}`, NO token) to `https://huggingface.co/<HF_USER>/engram-kernel-52k-ov/resolve/main/models_manifest.sha256.json` and verify it returns **`HTTP 401` / `403` / `404`** — proving that unauthenticated outsiders CANNOT access the private weights!

### Step 3: Private GitHub Deployment (`<GH_USER>/engram-kernel-ai` & `<GH_USER>/reverie-core`)
1. **Re-audit both staging directories** (`export_public_repo.py --audit-only`) right before pushing to guarantee `0` OS usernames, `0` unannotated LAN IPs, and `1` clean commit on `main`.
2. **Deploy `<GH_USER>/engram-kernel-ai` (Private)**:
   - Check if `gh repo view <GH_USER>/engram-kernel-ai` exists; if not, run `gh repo create <GH_USER>/engram-kernel-ai --private --description "Microkernel Modding AI runtime for 48 TOPS Copilot+ PC NPUs with 0.013ms pure-data .aimod hot-swap & 0%-GPU game coexistence"`.
   - **Pre-Push Privacy Gate**: Assert `gh repo view <GH_USER>/engram-kernel-ai --json isPrivate,visibility` returns `isPrivate == true` and `visibility == "PRIVATE"`.
   - Inside `..\dist_public\engram-kernel-ai-public`: create annotated tag `v0.7.0` (`git tag -f -a v0.7.0 -m "engram-kernel-ai v0.7.0 Public Beta (Private Staging)"`), set `origin` to `https://github.com/<GH_USER>/engram-kernel-ai.git`, run `git push -u origin main --force` and `git push origin v0.7.0 --force`.
   - **Post-Push Privacy Gate**: Re-assert `isPrivate == true` and `visibility == "PRIVATE"`.
3. **Deploy `<GH_USER>/reverie-core` (Private)**:
   - Check if `gh repo view <GH_USER>/reverie-core` exists; if not, run `gh repo create <GH_USER>/reverie-core --private --description "27 MB Zero-GPU Resident 2.5D Companion AI Orchestrator with 50 Hz Lip-Sync & Async Dual-Brain Execution"`.
   - **Pre-Push Privacy Gate**: Assert `isPrivate == true` and `visibility == "PRIVATE"`.
   - Inside `..\dist_public\reverie-core-public`: create annotated tag `v0.3.1` (`git tag -f -a v0.3.1 -m "reverie-core v0.3.1 Public Beta (Private Staging)"`), set `origin` to `https://github.com/<GH_USER>/reverie-core.git`, run `git push -u origin main --force` and `git push origin v0.3.1 --force`.
   - **Post-Push Privacy Gate**: Re-assert `isPrivate == true` and `visibility == "PRIVATE"`.

### Step 4: Live Clean-Room Clone & Private Authenticated Weight Download Rehearsal
1. Create a temporary directory under `%TEMP%\engram_private_rehearsal_<pid>` (always cleaned up in `finally:`).
2. `gh repo clone <GH_USER>/engram-kernel-ai` and `gh repo clone <GH_USER>/reverie-core` into that clean-room directory, verifying tags `v0.7.0` and `v0.3.1` arrived intact and `git log --oneline` shows exactly `1` clean commit each.
3. Verify `bootstrap_models.py` authenticated download from the **Private** Hugging Face repo:
   - Using `poc\.venv\Scripts\python.exe`, run `download_file_resumable()` (with local cached HF token auto-resolved by `resolve_hf_token()` + `_SafeAuthRedirectHandler`) into a temporary models dir for both a metadata file (`config.json` / `openvino_tokenizer.bin`, testing LFS/CDN redirect auth-stripping!) and verify **strict SHA-256 verification succeeds (`status == "downloaded"`)** against the pinned hash in `runtime/models_manifest.json`!
4. Run `SETUP-REVERIE.bat --verify-only --non-interactive` / standalone check and `Suite #34` (`run_stage21_oss_release_readiness.py --self-check`) to verify zero regressions.
5. Write a concise Japanese verification report to `<WORKSPACE_ROOT>\engram-kernel-ai\05_poc_and_eval\results\STAGE22_PRIVATE_DEPLOY_REHEARSAL_AUDIT.md` recording the verified Private URLs, `isPrivate=true` / `private=True` checks, anonymous `401/404` block check, clean-room clone & LFS SHA-256 download results, and the exact 3 steps for the owner to inspect on the web and flip to Public whenever ready.

※進捗報告・最終サマリ・監査レポート（`STAGE22_PRIVATE_DEPLOY_REHEARSAL_AUDIT.md`）はすべて日本語で出力し、トークン文字列やローカル OS ユーザー名は一切出力しないでください。
