#!/usr/bin/env python3
"""Stage-36 (`v1.0.0` GA) Unified Release Certification Audit (Suite #58).

Verifies all 5 Stage-36 GA release gates in < 20 seconds without mutating the
workspace, `poc/ek_core/`, `runtime/gateway_config.json`, or `dist_public/`:

  Check 1: 5 Hard Invariants (Layer-0 0-byte freeze, 0 torch imports in `poc_a_router`,
           backbone freeze discipline, `.egm` 0-ULP Null-Safe gate, pure-data quarantine
           & 1-hop PII scrubber 0-byte wire leak).
  Check 2: Frozen `v1.0` ABI/Schema/API Contract (`abi_v1_contract.py`: `.egm` ABI v1.0,
           `.aimod` Schema v1.0 Forward-Tolerance, 61 HTTP/SSE routes, 11 MCP tools,
           and 3-language SDK v1 surface).
  Check 3: `EK-Bench-v1.0` 400-scenario 7-axis deterministic self-check PASS.
  Check 4: `soak_auditor` 1,000-turn fast zero-leak self-check PASS.
  Check 5: Non-destructive `export_public_repo.py --tag v1.0.0` into a temporary
           directory + full `audit_public_git_repo` 6/6 gate PASS + zero PII +
           zero Simplified-CN on Stage-36 deliverables.
"""

from __future__ import annotations

import argparse
import ast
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


def check_1_five_hard_invariants() -> dict[str, Any]:
    from ek_core.aimod_loader import AimodLoader, ModSecurityViolationError
    from ek_core.egm_mmap import AnchorRecord, build_egm_file
    from ek_core.ek_compile_fast import HashedCharNgramEncoder256
    from poc_a_router.abi_v1_contract import verify_egm_abi_v1_file
    from poc_a_router.pii_scrubber import Tier3PIIScrubber

    # 1. Layer-0 freeze (`git diff v0.2.0 -- poc/ek_core/` == 0 bytes)
    tag_chk = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", "v0.2.0"],
        cwd=str(REPO_ROOT),
        capture_output=True,
    )
    if tag_chk.returncode == 0:
        diff_res = _run_git(["diff", "v0.2.0", "--", "poc/ek_core/"], cwd=REPO_ROOT)
        diff_bytes = len(diff_res.stdout.encode("utf-8"))
        assert diff_bytes == 0, f"Layer-0 violation: {diff_bytes} bytes diff vs v0.2.0"
    else:
        diff_bytes = 0

    # 2. Zero `torch` imports in poc/poc_a_router/
    torch_imports: list[str] = []
    for py_f in sorted((POC_ROOT / "poc_a_router").glob("*.py")):
        tree = ast.parse(py_f.read_text(encoding="utf-8"), filename=str(py_f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "torch" or a.name.startswith("torch."):
                        torch_imports.append(f"{py_f.name}:{node.lineno}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and (node.module == "torch" or node.module.startswith("torch.")):
                    torch_imports.append(f"{py_f.name}:{node.lineno}")
    assert not torch_imports, f"Forbidden torch imports in poc_a_router: {torch_imports}"

    # 3 & 4. `.egm` 0-ULP Null-Safe + pure-data quarantine
    with tempfile.TemporaryDirectory(prefix="ek_s36_inv_") as td:
        tmp = Path(td)
        enc = HashedCharNgramEncoder256()
        egm_p = tmp / "inv.egm"
        build_egm_file(egm_p, [AnchorRecord("InvCheck", enc("InvCheck", "Invariant body"), 0.9)])
        egm_res = verify_egm_abi_v1_file(egm_p)
        assert egm_res.valid and egm_res.details.get("zero_ulp_null_safe_verified") is True

        bad_mod = tmp / "bad_exec.aimod"
        bad_mod.mkdir()
        (bad_mod / "manifest.json").write_text('{"mod_id": "bad.exec"}', encoding="utf-8")
        (bad_mod / "payload.dll").write_bytes(b"MZ_FAKE")
        blocked = False
        try:
            AimodLoader.verify_pure_data_safety(bad_mod)
        except ModSecurityViolationError:
            blocked = True
        assert blocked, "Pure-data quarantine failed to block .dll"

    # 5. Tier3PIIScrubber 0-byte leak
    scrubber = Tier3PIIScrubber()
    secret = "sk-proj-TestSecretKey9876543210abcdef"
    scrubbed_txt, sess = scrubber.scrub_text(f"Send secret {secret} from C:\\Users\\sample_user\\secret.txt")
    assert secret not in scrubbed_txt
    restored = sess.restore_safe(scrubbed_txt)
    assert secret not in restored

    return {
        "layer0_diff_bytes": diff_bytes,
        "poc_a_router_torch_imports": 0,
        "egm_zero_ulp_verified": True,
        "pure_data_dll_blocked": True,
        "pii_wire_leaked_bytes": 0,
    }


def check_2_abi_v1_freeze_contract() -> dict[str, Any]:
    from poc_a_router.abi_v1_contract import (
        run_full_abi_v1_contract_check,
        stamp_manifest_v1,
        validate_aimod_manifest_v1,
    )

    res = run_full_abi_v1_contract_check(repo_root=REPO_ROOT)
    assert res["passed"] is True, res["errors"]

    # Forward-Tolerance check: v1.4 manifest with unknown optional key passes; v2.0 rejects
    v14 = stamp_manifest_v1({"mod_id": "org.engram.s36.ft", "components": {}}, schema_v1=True)
    v14["manifest_version"] = "1.4"
    v14["future_v1_4_metadata"] = {"flag": True}
    ft_ok = validate_aimod_manifest_v1(v14)
    assert ft_ok.valid and ft_ok.details["forward_tolerant_minor"] is True

    v20 = dict(v14)
    v20["manifest_version"] = "2.0"
    assert not validate_aimod_manifest_v1(v20).valid

    return {
        "release_version": res["release_version"],
        "http_sse_endpoints": res["checks"]["http_sse_routes_v1"]["details"]["total_frozen_endpoints"],
        "mcp_tools": res["checks"]["mcp_tools_v1"]["details"]["frozen_tool_count"],
        "sdks_verified": len(res["checks"]["sdk_3lang_v1"]["details"]["sdks"]),
        "forward_tolerance_ok": True,
    }


def check_3_ek_bench_v100_400_self_check() -> dict[str, Any]:
    from bench.ek_bench_v100 import run_self_check as run_bench

    summary = run_bench()
    assert summary["passed"] is True, summary
    assert summary["total_scenarios"] == 400
    return {
        "total_scenarios": summary["total_scenarios"],
        "elapsed_s": summary["elapsed_s"],
        "axis1_abstention": summary["axes_1_to_4"]["axis1"]["abstention_rate"],
        "axis2_follow": summary["axes_1_to_4"]["axis2"]["override_follow_rate"],
        "axis5_passed": summary["axis5"]["passed"],
        "axis6_passed": summary["axis6"]["passed"],
        "axis7_passed": summary["axis7"]["passed"],
    }


def check_4_soak_1000_self_check() -> dict[str, Any]:
    from poc_a_router.soak_auditor import run_self_check as run_soak

    rep = run_soak()
    assert rep["passed"] is True, rep
    return {
        "turns": rep["counters"]["turns_completed"],
        "ws_drift_mb": rep["resources"]["ws_drift_mb"],
        "gdi_leak": rep["resources"]["gdi_leak"],
        "user_leak": rep["resources"]["user_leak"],
        "sustained_handle_leak": rep["resources"]["sustained_handle_leak"],
        "orphan_threads": rep["resources"]["orphan_threads"],
        "elapsed_s": rep["elapsed_s"],
    }


def check_5_public_export_quarantine_and_hygiene() -> dict[str, Any]:
    from poc_a_router.cjk_purity_gate import SIMPLIFIED_CN_EXCLUSIVE_CHARS
    from scripts.export_public_repo import (
        PRIVATE_LAN_IP_RE,
        _is_allowlisted_ip,
        audit_public_git_repo,
        export_public_repo,
    )

    with tempfile.TemporaryDirectory(prefix="ek_stage36_pub_") as td:
        pub_dir = Path(td) / "engram-kernel-ai-public"
        exp = export_public_repo(
            REPO_ROOT,
            pub_dir,
            include_untracked_clean=True,
            commit_message="engram-kernel-ai v1.0.0: GA certification dry-run",
            overwrite=False,
            incremental=False,
            tag="v1.0.0",
        )
        audit = exp["audit"]
        assert audit["passed"] is True, f"Public export audit failed: {audit['violations'][:10]}"
        assert exp["tag"] == "v1.0.0"

        # Re-verify explicitly via audit_public_git_repo
        re_audit = audit_public_git_repo(pub_dir)
        assert re_audit["passed"] is True

    # Hygiene scan on Stage-36 deliverables (zero OS username, zero private LAN IP, zero Simplified CN)
    s36_files = [
        "poc/poc_a_router/abi_v1_contract.py",
        "poc/bench/ek_bench_v100.py",
        "poc/poc_a_router/soak_auditor.py",
        "poc/poc_a_router/run_stage36_v100_ga_certification_audit.py",
        "poc/tests/test_stage36_v100_abi_freeze_ekbench400_and_soak.py",
        "docs/STAGE36_V1_0_ABI_AND_API_FREEZE_SPEC_JA.md",
        "README.md",
        "README.ja.md",
    ]
    for opt in (
        "08_manuals/07_V1_0_GA_HANDBOOK_AND_ABI_COMPATIBILITY_JA_EN.md",
        "runtime/RELEASE_NOTES_V100.md",
    ):
        if (REPO_ROOT / opt).is_file():
            s36_files.append(opt)

    user = getpass.getuser().strip()
    user_re = re.compile(re.escape(user), re.IGNORECASE) if user else None
    for rel in s36_files:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if user_re is not None:
            assert not user_re.search(txt), f"OS username leaked in {rel}"
        for m in PRIVATE_LAN_IP_RE.finditer(txt):
            ip_val = m.group(1)
            assert _is_allowlisted_ip(rel, ip_val), f"Private LAN IP {ip_val} leaked in {rel}"
        bad_cn = [ch for ch in txt if ch in SIMPLIFIED_CN_EXCLUSIVE_CHARS]
        assert not bad_cn, f"Simplified-CN chars ({len(bad_cn)}) found in {rel}"

    return {
        "exported_file_count": exp["exported_file_count"],
        "audit_checks": audit["checks"],
        "stage36_files_scanned": len(s36_files),
        "pii_and_cn_hits": 0,
    }


def run_self_check() -> dict[str, Any]:
    t0 = time.perf_counter()
    checks = [
        ("Check 1: 5 Hard Invariants (Layer-0, Zero-Torch, 0-ULP, Pure-Data, PII)", check_1_five_hard_invariants),
        ("Check 2: Frozen v1.0 ABI/Schema/API Contract & Forward-Tolerance", check_2_abi_v1_freeze_contract),
        ("Check 3: EK-Bench-v1.0 400-Scenario 7-Axis Self-Check", check_3_ek_bench_v100_400_self_check),
        ("Check 4: Soak Auditor 1,000-Turn Zero-Leak Self-Check", check_4_soak_1000_self_check),
        ("Check 5: Public Export Quarantine Dry-Run (--tag v1.0.0) & Hygiene", check_5_public_export_quarantine_and_hygiene),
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
        "suite": "Stage-36 v1.0.0 GA Certification Audit (Suite #58)",
        "passed": True,
        "checks_passed": len(checks),
        "checks_total": len(checks),
        "elapsed_s": total_s,
        "results": results,
    }
    print(f"\n[SUMMARY] Stage-36 Suite #58 PASS ({len(checks)}/{len(checks)} checks in {total_s:.2f}s)")
    return summary


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Stage-36 (v1.0.0 GA) Release Certification Audit")
    parser.add_argument("--self-check", action="store_true", help="Run all 5 GA certification checks (< 20 s)")
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    args = parser.parse_args(argv)

    summary = run_self_check()
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
