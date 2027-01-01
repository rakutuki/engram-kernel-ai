"""Stage-26 (`v0.8.0` Release Integration) Release Audit & Regression Suite #38.

Verifies all v0.8.0 release invariants in < 15 seconds with zero mutations to the
workspace, `poc/ek_core/`, `runtime/gateway_config.json`, or `..\\dist_public\\`:

  Check 1: Layer-0 microkernel freeze (`git diff v0.2.0 -- poc/ek_core/` == 0 bytes).
  Check 2: Bilingual front-door README parity (`README.md` & `README.ja.md`):
           v0.8.0 header, catchcopies, v0.8.0 benchmark highlights, 0 visible
           "Godot" prose mentions (excluding `./sdk/godot_csharp/` link paths),
           0 "15秒" / "15-second" placeholders, and 0 Simplified-CN characters.
  Check 3: Non-destructive `export_public_repo.py --incremental --tag v0.8.0` E2E
           on a temporary Git repo: parent SHA preservation (`HEAD~1 == initial_sha`),
           deleted-file cleanup, annotated tag creation, guard checks (`--incremental`
           + `--overwrite` rejected, missing `.git` rejected), and 5/5 `audit_public_git_repo`.
  Check 4: Zero-PII / Zero-OS-Username / Zero-Private-LAN-IP / Zero-Raw-Simplified-CN
           scan across all Stage 24-26 reports, specs, prompts, docs, and code files.
"""

from __future__ import annotations

import argparse
import getpass
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _run_git(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )


def _strip_markdown_link_targets(text: str) -> str:
    """Replace Markdown link/image URL targets `](...)` with `](<URL>)` for prose scans."""
    return re.sub(r"\]\([^)\s]+\)", "](<URL>)", text)


# ==============================================================================
# Check 1: Layer-0 Microkernel Freeze (`poc/ek_core/` == 0 bytes since v0.2.0)
# ==============================================================================
def check_1_layer0_freeze() -> dict[str, Any]:
    res = _run_git(["diff", "v0.2.0", "--", "poc/ek_core/"], cwd=REPO_ROOT)
    diff_bytes = len(res.stdout.encode("utf-8"))
    assert diff_bytes == 0, f"Layer-0 freeze violated! git diff v0.2.0 -- poc/ek_core/ = {diff_bytes} bytes"
    return {
        "layer0_diff_bytes_since_v020": diff_bytes,
        "frozen": True,
    }


# ==============================================================================
# Check 2: Bilingual Front-Door README v0.8.0 Parity & Hygiene
# ==============================================================================
def check_2_readme_v080_parity_and_hygiene() -> dict[str, Any]:
    from poc_a_router.cjk_purity_gate import audit_cjk_purity

    en_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    ja_text = (REPO_ROOT / "README.ja.md").read_text(encoding="utf-8")

    # Version & Layer-0 freeze parity
    assert "v0.8.0" in en_text and "v0.8.0" in ja_text, "Both READMEs must advertise v0.8.0"
    assert "v0.2.0" in en_text and "v0.8.0" in en_text
    assert "v0.2.0" in ja_text and "v0.8.0" in ja_text

    # Required catchcopies
    assert "Minimal Core, Maximal Moddability." in en_text, "Missing English catchcopy in README.md"
    assert "基礎は最小、拡張幅は最大級！" in ja_text, "Missing Japanese catchcopy in README.ja.md"

    # Required v0.8.0 verified benchmarks & features
    for token in ("87.5%", "21/24", "2.86 MB", "0.58 ms", "SSD Deep Vault", "0.0 MB", "forge_aimod_via_architecture.py"):
        assert token in en_text, f"Missing v0.8.0 highlight {token!r} in README.md"
        assert token in ja_text, f"Missing v0.8.0 highlight {token!r} in README.ja.md"

    # Zero visible "Godot" prose mentions (URL targets like ./sdk/godot_csharp/ are allowed)
    en_prose = _strip_markdown_link_targets(en_text)
    ja_prose = _strip_markdown_link_targets(ja_text)
    godot_en = re.findall(r"godot", en_prose, re.IGNORECASE)
    godot_ja = re.findall(r"godot", ja_prose, re.IGNORECASE)
    assert not godot_en, f"Visible Godot prose mention found in README.md: {godot_en}"
    assert not godot_ja, f"Visible Godot prose mention found in README.ja.md: {godot_ja}"

    # Zero "15秒" / "15-second" demo placeholders
    for label, txt in (("README.md", en_text), ("README.ja.md", ja_text)):
        assert "15秒" not in txt, f"Found forbidden '15秒' placeholder in {label}"
        assert not re.search(r"15[- ]second", txt, re.IGNORECASE), (
            f"Found forbidden '15-second' placeholder in {label}"
        )

    # Zero Simplified-CN characters
    en_cjk = audit_cjk_purity(en_text, target_lang="en")
    ja_cjk = audit_cjk_purity(ja_text, target_lang="ja")
    assert en_cjk.clean, f"Simplified-CN hits in README.md: {en_cjk}"
    assert ja_cjk.clean, f"Simplified-CN hits in README.ja.md: {ja_cjk}"

    # SVG badge check
    svg_text = (REPO_ROOT / "06_reports" / "assets" / "engram_kernel_architecture_overview.svg").read_text(
        encoding="utf-8"
    )
    assert any(v in svg_text for v in ("v0.8.0", "v0.9.0", "v0.10.0", "v0.10.1", "v0.10.2", "v0.10.3", "v0.10.4", "v0.10.5", "v0.10.6", "v0.11.0", "v0.12.0", "v0.12.1", "v0.12.2")), "Architecture overview SVG badge must show v0.8.0+"

    return {
        "en_v080_ok": True,
        "ja_v080_ok": True,
        "visible_godot_prose_hits": 0,
        "demo_15s_placeholder_hits": 0,
        "simplified_cn_hits": 0,
        "svg_badge_v080": True,
    }


# ==============================================================================
# Check 3: Incremental Public Exporter (`--incremental --tag v0.8.0`) E2E
# ==============================================================================
def check_3_incremental_public_exporter() -> dict[str, Any]:
    from scripts.export_public_repo import (
        REQUIRED_PUBLIC_FILES,
        audit_public_git_repo,
        export_public_repo,
    )

    with tempfile.TemporaryDirectory(prefix="ek_stage26_inc_") as td:
        tmp = Path(td)
        src_dir = tmp / "src_repo"
        pub_dir = tmp / "engram-kernel-ai-public"
        src_dir.mkdir(parents=True, exist_ok=True)

        # Build a clean minimal synthetic Git source repo with all REQUIRED_PUBLIC_FILES
        for rel in REQUIRED_PUBLIC_FILES:
            fp = src_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(f"synthetic public release file: {rel}\n", encoding="utf-8")
        stale_src = src_dir / "docs" / "obsolete_v071_note.md"
        stale_src.parent.mkdir(parents=True, exist_ok=True)
        stale_src.write_text("obsolete note present in v0.7.1 only\n", encoding="utf-8")

        _run_git(["init", "-b", "main"], cwd=src_dir)
        _run_git(["config", "user.name", "engram-test"], cwd=src_dir)
        _run_git(["config", "user.email", "test@engram.local"], cwd=src_dir)
        _run_git(["add", "--all"], cwd=src_dir)
        _run_git(["commit", "--no-verify", "-m", "v0.7.1 source baseline"], cwd=src_dir)

        # Guard 1: incremental on missing directory must raise FileNotFoundError
        missing_raised = False
        try:
            export_public_repo(src_dir, pub_dir, incremental=True)
        except FileNotFoundError:
            missing_raised = True
        assert missing_raised, "Expected FileNotFoundError when --incremental target has no .git"

        # Guard 2: combining incremental + overwrite must raise ValueError
        combo_raised = False
        try:
            export_public_repo(src_dir, pub_dir, incremental=True, overwrite=True)
        except ValueError:
            combo_raised = True
        assert combo_raised, "Expected ValueError when combining --incremental and --overwrite"

        # Step A: create synthetic baseline v0.7.1 public repo via fresh export
        base_res = export_public_repo(
            src_dir,
            pub_dir,
            include_untracked_clean=False,
            commit_message="engram-kernel-ai v0.7.1: baseline",
            overwrite=False,
            incremental=False,
            tag="v0.7.1",
        )
        assert base_res["audit"]["passed"] is True
        parent_sha = base_res["commit_sha"]
        assert (pub_dir / "docs" / "obsolete_v071_note.md").is_file()

        # Mutate source repo to simulate v0.7.1 -> v0.8.0 (delete 1, add 1, modify 1)
        stale_src.unlink()
        (src_dir / "README.md").write_text("# engram-kernel-ai v0.8.0\n", encoding="utf-8")
        new_spec = src_dir / "05_poc_and_eval" / "specs" / "sample.json"
        new_spec.parent.mkdir(parents=True, exist_ok=True)
        new_spec.write_text('{"version": "0.8.0"}\n', encoding="utf-8")
        _run_git(["add", "--all"], cwd=src_dir)
        _run_git(["commit", "--no-verify", "-m", "v0.8.0 source update"], cwd=src_dir)

        # Step B: run --incremental --tag v0.8.0
        inc_res = export_public_repo(
            src_dir,
            pub_dir,
            include_untracked_clean=False,
            commit_message="engram-kernel-ai v0.8.0: incremental release test",
            incremental=True,
            tag="v0.8.0",
        )
        assert inc_res["mode"] == "incremental"
        assert inc_res["parent_sha"] == parent_sha
        assert inc_res["commit_created"] is True
        assert inc_res["removed_file_count"] == 1
        assert inc_res["tag"] == "v0.8.0"
        assert not (pub_dir / "docs" / "obsolete_v071_note.md").exists(), "Obsolete file was not deleted!"
        assert (pub_dir / "05_poc_and_eval" / "specs" / "sample.json").is_file()
        assert "v0.8.0" in (pub_dir / "README.md").read_text(encoding="utf-8")

        # Verify Git parent chain and tags
        head_sha = _run_git(["rev-parse", "HEAD"], cwd=pub_dir).stdout.strip()
        head_parent = _run_git(["rev-parse", "HEAD~1"], cwd=pub_dir).stdout.strip()
        v071_sha = _run_git(["rev-parse", "v0.7.1^{commit}"], cwd=pub_dir).stdout.strip()
        v080_sha = _run_git(["rev-parse", "v0.8.0^{commit}"], cwd=pub_dir).stdout.strip()
        tag_type = _run_git(["cat-file", "-t", "v0.8.0"], cwd=pub_dir).stdout.strip()

        assert head_sha == inc_res["commit_sha"]
        assert head_parent == parent_sha == v071_sha, (
            f"Parent chain broken: HEAD~1={head_parent}, parent={parent_sha}, v0.7.1={v071_sha}"
        )
        assert v080_sha == head_sha
        assert tag_type == "tag", f"Expected annotated tag object, got {tag_type}"

        # Full multi-commit 5-gate audit
        audit = audit_public_git_repo(pub_dir)
        assert audit["passed"] is True, f"Multi-commit incremental audit failed: {audit}"
        assert all(audit["checks"].values())

        # Step C: idempotent second run with no source changes -> 0 new commits
        inc_noop = export_public_repo(
            src_dir,
            pub_dir,
            include_untracked_clean=False,
            commit_message="engram-kernel-ai v0.8.0: noop check",
            incremental=True,
            tag="v0.8.0",
        )
        assert inc_noop["commit_created"] is False
        assert inc_noop["commit_sha"] == head_sha

    return {
        "missing_git_guard_ok": missing_raised,
        "overwrite_combo_guard_ok": combo_raised,
        "parent_sha_preserved": True,
        "deleted_file_cleaned": True,
        "annotated_tag_v080_ok": True,
        "audit_5of5_passed": True,
        "idempotent_noop_ok": True,
    }


# ==============================================================================
# Check 4: Stage 24-26 Zero-PII / Zero-LAN-IP / Zero-Username / Zero-CN Scan
# ==============================================================================
def check_4_stage24_to_26_hygiene_scan() -> dict[str, Any]:
    from poc_a_router.cjk_purity_gate import SIMPLIFIED_CN_EXCLUSIVE_CHARS
    from scripts.export_public_repo import PRIVATE_LAN_IP_RE, _is_allowlisted_ip

    stage_targets: list[str] = [
        "README.md",
        "README.ja.md",
        "docs/RESEARCH_CHRONOLOGY_JA.md",
        "08_manuals/01_DEVELOPER_AIMOD_AUTHORING_TUNING_AND_OPS_MANUAL.md",
        "05_poc_and_eval/V080_MAIN_MERGE_AND_PUBLIC_RELEASE_PLAN_JA.md",
        "05_poc_and_eval/32_ANTIGRAVITY_STAGE24_SSD_DEEP_VAULT_AND_CRYSTALLIZATION_PROMPT.md",
        "05_poc_and_eval/33_ANTIGRAVITY_STAGE24_1_QWEN4_TURBO_VAULT_AND_AUTO_HANDOFF_PROMPT.md",
        "05_poc_and_eval/34_ANTIGRAVITY_STAGE25_PRECRYSTALLIZED_QWEN4_PACK_AND_NPU_BENCH_PROMPT.md",
        "05_poc_and_eval/35_ANTIGRAVITY_STAGE25_1_NPU_SYNTHESIS_PRECISION_AND_RRF_TRIAGE_PROMPT.md",
        "05_poc_and_eval/36_ANTIGRAVITY_STAGE26_V080_MAIN_MERGE_AND_PUBLIC_EXPORT_PROMPT.md",
        "05_poc_and_eval/specs/qwen4_tech_core_36topics_ja.json",
        "06_reports/24_stage24_ssd_deep_vault_audit.md",
        "06_reports/25_stage24_1_standalone_qwen4_turbo_and_batch_forge_audit.md",
        "06_reports/26_stage25_precrystallized_qwen4_npu_intelligence_audit.md",
        "06_reports/27_stage25_1_npu_synthesis_precision_audit.md",
        "06_reports/assets/engram_kernel_architecture_overview.svg",
        "poc/scripts/export_public_repo.py",
        "poc/scripts/forge_aimod_via_architecture.py",
        "poc/poc_a_router/ssd_deep_vault.py",
        "poc/poc_a_router/vault_crystallizer.py",
        "poc/poc_a_router/cjk_purity_gate.py",
        "poc/poc_a_router/ek_gui.pyw",
        "poc/poc_a_router/ui_i18n.py",
        "poc/poc_a_router/run_stage24_ssd_deep_vault.py",
        "poc/poc_a_router/run_stage25_precrystallized_npu_bench.py",
        "poc/poc_a_router/run_stage26_v080_release_audit.py",
    ]
    stage26_report = REPO_ROOT / "06_reports" / "28_stage26_v080_release_and_public_export_audit.md"
    if stage26_report.is_file():
        stage_targets.append("06_reports/28_stage26_v080_release_and_public_export_audit.md")

    user = getpass.getuser().strip()
    user_re = re.compile(re.escape(user), re.IGNORECASE) if user else None

    username_hits: list[str] = []
    ip_hits: list[str] = []
    cn_hits: list[str] = []

    for rel in stage_targets:
        fp = REPO_ROOT / rel
        assert fp.is_file(), f"Missing Stage 24-26 file: {rel}"
        txt = fp.read_text(encoding="utf-8")

        if user_re is not None and user_re.search(txt):
            username_hits.append(rel)

        for m in PRIVATE_LAN_IP_RE.finditer(txt):
            ip_val = m.group(1)
            if not _is_allowlisted_ip(rel, ip_val):
                ip_hits.append(f"{rel}:{ip_val}")

        bad_chars = sorted({ch for ch in txt if ch in SIMPLIFIED_CN_EXCLUSIVE_CHARS})
        if bad_chars:
            cn_hits.append(f"{rel}:count={len(bad_chars)}")

    assert not username_hits, f"OS username leaked in Stage 24-26 files: {username_hits}"
    assert not ip_hits, f"Private LAN IPv4 leaked in Stage 24-26 files: {ip_hits}"
    assert not cn_hits, f"Raw Simplified-CN characters found in Stage 24-26 files: {cn_hits}"

    return {
        "scanned_files": len(stage_targets),
        "username_hits": 0,
        "private_lan_ip_hits": 0,
        "raw_simplified_cn_hits": 0,
    }


def run_self_check() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks = [
        ("Check 1: Layer-0 Freeze (v0.2.0 -> v0.8.0)", check_1_layer0_freeze),
        ("Check 2: Bilingual README v0.8.0 Parity & Hygiene", check_2_readme_v080_parity_and_hygiene),
        ("Check 3: Incremental Public Exporter (--incremental --tag)", check_3_incremental_public_exporter),
        ("Check 4: Stage 24-26 Zero-PII / LAN-IP / Simplified-CN Scan", check_4_stage24_to_26_hygiene_scan),
    ]
    results: dict[str, Any] = {}
    for label, fn in checks:
        tc0 = time.perf_counter()
        detail = fn()
        dt = round(time.perf_counter() - tc0, 3)
        results[label] = {"status": "PASS", "elapsed_s": dt, "detail": detail}
        print(f"[PASS] {label} ({dt:.2f}s)")

    total_s = round(time.perf_counter() - t0, 3)
    summary = {
        "suite": "Stage-26 v0.8.0 Release Audit (Suite #38)",
        "passed": True,
        "checks_passed": len(checks),
        "checks_total": len(checks),
        "elapsed_s": total_s,
        "results": results,
    }
    print(f"\n[SUMMARY] Stage-26 Suite #38 PASS ({len(checks)}/{len(checks)} checks in {total_s:.2f}s)")
    return summary


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Stage-26 (v0.8.0) Release Audit Suite #38")
    parser.add_argument("--self-check", action="store_true", help="Run all 4 deterministic release audit checks (< 15 s)")
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    args = parser.parse_args(argv)

    summary = run_self_check()
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
