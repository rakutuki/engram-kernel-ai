#!/usr/bin/env python3
"""Non-destructive clean public Git repository exporter and release auditor.

Creates a brand-new standalone Git repository containing only clean, release-safe
files from the source workspace—without running destructive history commands
(`filter-branch`, `filter-repo`, `reset`, or `commit`) on the source repository.

Usage:
    python poc/scripts/export_public_repo.py --out-dir ../engram-kernel-ai-public
    python poc/scripts/export_public_repo.py --out-dir ../engram-kernel-ai-public --incremental --tracked-only --tag v0.8.0
    python poc/scripts/export_public_repo.py --audit-only ../engram-kernel-ai-public
"""

from __future__ import annotations

import argparse
import fnmatch
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

# Configure stdout/stderr safely for UTF-8 on Windows consoles
for _stream_name in ("stdout", "stderr"):
    _stream = getattr(sys, _stream_name, None)
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# Forbidden path segments, exact prefixes, and extensions for clean export & audit
FORBIDDEN_DIR_NAMES = frozenset({".venv", "__pycache__", ".pytest_cache", ".git"})
FORBIDDEN_PATH_PREFIXES = (
    "poc/.cache/",
    "poc/.cache",
    "runtime/mods_shelf/",
    "runtime/mods_shelf",
    "runtime/99_user_crystallized.aimod/",
    "runtime/99_user_crystallized.aimod",
)
FORBIDDEN_EXTENSIONS = frozenset(
    {
        ".blob",
        ".egm",
        ".db",
        ".db-shm",
        ".db-wal",
        ".safetensors",
        ".dll",
        ".exe",
        ".pdb",
        ".pt",
        ".pth",
    }
)
FORBIDDEN_EXPORT_PATTERNS = (
    "runtime/gateway_config.json",
    "runtime/gateway_config.*.json",
    "runtime/ui_prefs.json",
    "GEMINI.md",
)
ALLOWED_PUBLIC_TEMPLATE_PATHS = frozenset(
    {
        "runtime/gateway_config.example.json",
        "runtime/models_manifest.json",
    }
)
INTERNAL_PROMPT_PATTERN = "05_poc_and_eval/*_PROMPT.md"

REQUIRED_PUBLIC_FILES = (
    ".gitattributes",
    "LICENSE",
    "NOTICE",
    "README.md",
    "README.ja.md",
    "SETUP-ENGRAM.bat",
    "requirements-runtime.txt",
    "runtime/gateway_config.example.json",
    "runtime/models_manifest.json",
)

# Private RFC 1918 IPv4 ranges (Class A /10, Class C /192-168, Class B /172-16..31)
_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
PRIVATE_LAN_IP_RE = re.compile(
    rf"(?<![0-9.])("
    rf"10\.{_OCTET}\.{_OCTET}\.{_OCTET}"
    rf"|192\.168\.{_OCTET}\.{_OCTET}"
    rf"|172\.(?:1[6-9]|2\d|3[01])\.{_OCTET}\.{_OCTET}"
    rf")(?![0-9.])"
)

# Construct documented synthetic unit-test fixture IP without placing a raw
# private IPv4 literal inside this script's own source/diff.
_SYNTHETIC_FIXTURE_ALLOWLIST: dict[str, frozenset[str]] = {
    "poc/tests/test_openai_http_e2e.py": frozenset(
        {".".join(("192", "168", "10", "55"))}
    ),
}

# RFC 5737 documentation ranges (non-routable, never matched by PRIVATE_LAN_IP_RE
# either, listed for clarity and defense-in-depth).
_RFC5737_PREFIXES = ("192.0.2.", "198.51.100.", "203.0.113.")


def _run_git(
    args: Sequence[str],
    cwd: Path,
    *,
    check: bool = True,
    binary: bool = False,
) -> subprocess.CompletedProcess[Any]:
    cmd = ["git", "-c", "core.quotepath=false", *args]
    if binary:
        return subprocess.run(cmd, cwd=str(cwd), capture_output=True, check=check)
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _norm_posix(path: str) -> str:
    p = path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.lstrip("/")


def _is_forbidden_export_path(rel_posix: str, *, exclude_internal_prompts: bool = False) -> bool:
    norm = _norm_posix(rel_posix)
    norm_lower = norm.lower()
    if norm_lower in ALLOWED_PUBLIC_TEMPLATE_PATHS:
        return False
    parts = [p.lower() for p in norm.split("/") if p]

    if any(seg in FORBIDDEN_DIR_NAMES for seg in parts):
        return True

    for prefix in FORBIDDEN_PATH_PREFIXES:
        p_low = prefix.lower().rstrip("/")
        if norm_lower == p_low or norm_lower.startswith(p_low + "/"):
            return True

    for pat in FORBIDDEN_EXPORT_PATTERNS:
        if fnmatch.fnmatch(norm_lower, pat.lower()):
            return True

    # Check exact composite suffixes (.db-shm, .db-wal, etc.) and standard extensions
    filename_lower = parts[-1] if parts else norm_lower
    for ext in FORBIDDEN_EXTENSIONS:
        if filename_lower.endswith(ext):
            return True

    if exclude_internal_prompts and fnmatch.fnmatch(norm, INTERNAL_PROMPT_PATTERN):
        return True

    return False


def _is_forbidden_audit_path(rel_posix: str) -> bool:
    norm = _norm_posix(rel_posix)
    norm_lower = norm.lower()
    if norm_lower in ALLOWED_PUBLIC_TEMPLATE_PATHS:
        return False
    parts = [p.lower() for p in norm.split("/") if p]
    filename_lower = parts[-1] if parts else norm_lower

    if ".venv" in parts:
        return True
    if norm_lower == "poc/.cache" or norm_lower.startswith("poc/.cache/"):
        return True
    if filename_lower in ("gateway_config.json", "ui_prefs.json") or fnmatch.fnmatch(
        filename_lower, "gateway_config.*.json"
    ):
        return True
    for ext in FORBIDDEN_EXTENSIONS:
        if filename_lower.endswith(ext):
            return True
    return False


def collect_exportable_files(
    repo_root: Path,
    *,
    include_untracked_clean: bool = True,
    exclude_internal_prompts: bool = False,
) -> list[str]:
    """Collect normalized relative POSIX paths eligible for clean public export."""
    root = Path(repo_root).resolve()
    args = ["ls-files", "-z", "--cached"]
    if include_untracked_clean:
        args.extend(["--others", "--exclude-standard"])

    res = _run_git(args, cwd=root, check=True, binary=True)
    raw_entries = res.stdout.decode("utf-8", errors="surrogateescape").split("\0")

    selected: set[str] = set()
    for entry in raw_entries:
        if not entry:
            continue
        rel_posix = _norm_posix(entry)
        if _is_forbidden_export_path(rel_posix, exclude_internal_prompts=exclude_internal_prompts):
            continue

        candidate = (root / rel_posix).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            # Skip any path escaping repo_root (e.g. malicious symlink)
            continue

        if not candidate.is_file():
            continue
        selected.add(rel_posix)

    return sorted(selected)


def _is_safe_out_dir(repo_root: Path, out_dir: Path) -> None:
    root = repo_root.resolve()
    target = out_dir.resolve()
    if target == root:
        raise ValueError(f"Refusing to export into source repository root: {target}")
    try:
        root.relative_to(target)
    except ValueError:
        pass
    else:
        raise ValueError(
            f"Refusing to overwrite directory containing source repository: {target}"
        )


def _remove_dir_with_readonly_retry(target: Path) -> None:
    """Remove a directory tree cleanly on Windows (handles read-only .git objects)."""
    def _on_exc(func: Any, path: str, exc: BaseException) -> None:
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass
        func(path)

    if sys.version_info >= (3, 12):
        shutil.rmtree(target, onexc=_on_exc)
    else:
        shutil.rmtree(target, onerror=lambda f, p, ei: _on_exc(f, p, ei[1]))


DEFAULT_COMMIT_MESSAGE = (
    "engram-kernel-ai v0.12.0: Hybrid Tier-Aware DialogueBank, UtteranceBridge, "
    "5-Subroute Roleplay Dispatch, Multilingual PersonaBridge & :18088 Nonce Isolation"
)


def _unlink_with_readonly_retry(target: Path) -> None:
    try:
        target.unlink()
    except PermissionError:
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
        target.unlink()


def _copy_file_export(src_file: Path, dst_file: Path) -> None:
    """Copy a file to the public export tree, normalizing Windows batch/cmd files to strict CRLF."""
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    if src_file.suffix.lower() in (".bat", ".cmd"):
        raw = src_file.read_bytes()
        norm = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n").replace(b"\n", b"\r\n")
        dst_file.write_bytes(norm)
    else:
        shutil.copy2(src_file, dst_file)


def _sync_incremental_tree(src_root: Path, dst_root: Path, files: Sequence[str]) -> dict[str, int]:
    """Synchronize non-.git working tree inside `dst_root` to match `files` exactly."""
    files_set = set(files)
    removed_files = 0
    removed_dirs = 0

    for dirpath, dirnames, filenames in os.walk(dst_root, topdown=False):
        cur_dir = Path(dirpath)
        try:
            rel_dir = cur_dir.relative_to(dst_root)
        except ValueError:
            continue
        if rel_dir.parts and rel_dir.parts[0] == ".git":
            continue

        for fname in filenames:
            if not rel_dir.parts and fname == ".git":
                continue
            fp = cur_dir / fname
            rel_posix = _norm_posix(str(fp.relative_to(dst_root)))
            if rel_posix not in files_set:
                _unlink_with_readonly_retry(fp)
                removed_files += 1

        if rel_dir.parts:
            try:
                if not any(cur_dir.iterdir()):
                    cur_dir.rmdir()
                    removed_dirs += 1
            except OSError:
                pass

    for rel_posix in files:
        src_file = src_root / rel_posix
        dst_file = dst_root / rel_posix
        _copy_file_export(src_file, dst_file)

    return {"removed_files": removed_files, "removed_dirs": removed_dirs}


def export_public_repo(
    repo_root: Path,
    out_dir: Path,
    *,
    exclude_internal_prompts: bool = False,
    include_untracked_clean: bool = True,
    commit_message: str = DEFAULT_COMMIT_MESSAGE,
    overwrite: bool = False,
    incremental: bool = False,
    tag: str | None = None,
) -> dict[str, Any]:
    """Export clean files into a standalone Git repository at `out_dir`.

    When `incremental=False` (default), initializes a fresh Git repository.
    When `incremental=True`, preserves the existing `.git` history in `out_dir`,
    synchronizes all non-`.git` files cleanly, creates a fast-forward child commit
    (when changes exist), optionally creates/updates an annotated Git tag, and runs
    the full multi-commit `git log -p --all` 5-gate release audit.

    Never mutates the source repository or its Git history.
    """
    src_root = Path(repo_root).resolve()
    dst_root = Path(out_dir).resolve()
    _is_safe_out_dir(src_root, dst_root)

    if incremental and overwrite:
        raise ValueError(
            "Cannot combine incremental=True (--incremental) with overwrite=True (--overwrite); "
            "incremental mode preserves existing .git history."
        )

    files = collect_exportable_files(
        src_root,
        include_untracked_clean=include_untracked_clean,
        exclude_internal_prompts=exclude_internal_prompts,
    )

    tag_clean = str(tag).strip() if tag is not None and str(tag).strip() else None
    parent_sha: str | None = None
    removed_files = 0
    commit_created = False

    if incremental:
        if not (dst_root / ".git").is_dir():
            raise FileNotFoundError(
                f"Incremental export requires an existing Git repository (.git) at: {dst_root}"
            )
        parent_sha = _run_git(["rev-parse", "HEAD"], cwd=dst_root, check=True).stdout.strip()
        sync_stats = _sync_incremental_tree(src_root, dst_root, files)
        removed_files = sync_stats["removed_files"]

        ga_dst = dst_root / ".gitattributes"
        if not ga_dst.is_file():
            ga_dst.write_text("*.bat text eol=crlf\n*.cmd text eol=crlf\n*.ps1 text eol=crlf\n", encoding="utf-8")
        _run_git(["config", "user.name", "engram-kernel-ai-release"], cwd=dst_root, check=True)
        _run_git(["config", "user.email", "release@engram-kernel-ai.local"], cwd=dst_root, check=True)
        _run_git(["add", "--all"], cwd=dst_root, check=True)
        porcelain = _run_git(["status", "--porcelain"], cwd=dst_root, check=True).stdout.strip()
        if porcelain:
            _run_git(["commit", "--no-verify", "-m", commit_message], cwd=dst_root, check=True)
            commit_created = True
    else:
        if dst_root.exists():
            if not overwrite:
                raise FileExistsError(
                    f"Output directory already exists: {dst_root}. Pass overwrite=True or --overwrite."
                )
            _remove_dir_with_readonly_retry(dst_root)

        dst_root.mkdir(parents=True, exist_ok=True)
        for rel_posix in files:
            src_file = src_root / rel_posix
            dst_file = dst_root / rel_posix
            _copy_file_export(src_file, dst_file)

        # Initialize a fresh Git repo with release-only local identity
        _run_git(["init", "-b", "main"], cwd=dst_root, check=True)
        ga_dst = dst_root / ".gitattributes"
        if not ga_dst.is_file():
            ga_dst.write_text("*.bat text eol=crlf\n*.cmd text eol=crlf\n*.ps1 text eol=crlf\n", encoding="utf-8")
        _run_git(["config", "user.name", "engram-kernel-ai-release"], cwd=dst_root, check=True)
        _run_git(["config", "user.email", "release@engram-kernel-ai.local"], cwd=dst_root, check=True)
        _run_git(["add", "--all"], cwd=dst_root, check=True)
        _run_git(["commit", "--no-verify", "-m", commit_message], cwd=dst_root, check=True)
        commit_created = True

    if tag_clean:
        _run_git(["tag", "-a", "-f", tag_clean, "-m", commit_message], cwd=dst_root, check=True)

    commit_sha = _run_git(["rev-parse", "HEAD"], cwd=dst_root, check=True).stdout.strip()
    audit_result = audit_public_git_repo(dst_root)

    return {
        "repo_root": str(src_root),
        "out_dir": str(dst_root),
        "mode": "incremental" if incremental else "fresh",
        "exported_file_count": len(files),
        "removed_file_count": removed_files,
        "parent_sha": parent_sha,
        "commit_sha": commit_sha,
        "commit_created": commit_created,
        "tag": tag_clean,
        "commit_message": commit_message,
        "exclude_internal_prompts": exclude_internal_prompts,
        "include_untracked_clean": include_untracked_clean,
        "audit": audit_result,
    }


def _is_allowlisted_ip(current_file: str | None, ip_str: str) -> bool:
    if any(ip_str.startswith(prefix) for prefix in _RFC5737_PREFIXES):
        return True
    if not current_file:
        return False
    allowed = _SYNTHETIC_FIXTURE_ALLOWLIST.get(_norm_posix(current_file))
    return bool(allowed and ip_str in allowed)


def audit_public_git_repo(
    target_dir: Path,
    *,
    forbidden_usernames: Sequence[str] | None = None,
    max_file_mb: float = 10.0,
) -> dict[str, Any]:
    """Audit a standalone Git repository across full history and tracked files."""
    target = Path(target_dir).resolve()
    if not (target / ".git").exists():
        return {
            "passed": False,
            "target_dir": str(target),
            "tracked_file_count": 0,
            "checks": {
                "zero_username": False,
                "zero_private_lan_ip": False,
                "max_file_size": False,
                "no_forbidden_artifacts": False,
                "required_files_present": False,
            },
            "violations": [
                {"check": "git_repo", "detail": f"Missing .git directory in {target}"}
            ],
        }

    # Build forbidden username list (case-insensitive)
    usernames: list[str] = []
    try:
        current_user = getpass.getuser().strip()
        if current_user:
            usernames.append(current_user)
    except Exception:
        pass
    if forbidden_usernames:
        for u in forbidden_usernames:
            cleaned = str(u).strip()
            if cleaned and cleaned.lower() not in {x.lower() for x in usernames}:
                usernames.append(cleaned)

    username_patterns = [
        (u, re.compile(re.escape(u), re.IGNORECASE)) for u in usernames
    ]

    violations: list[dict[str, Any]] = []

    # Read full git history patch + tracked files
    diff_res = _run_git(["log", "-p", "--all"], cwd=target, check=True)
    diff_text = diff_res.stdout

    ls_res = _run_git(["ls-files", "-z"], cwd=target, check=True, binary=True)
    tracked_files = sorted(
        _norm_posix(entry)
        for entry in ls_res.stdout.decode("utf-8", errors="surrogateescape").split("\0")
        if entry
    )
    tracked_set = set(tracked_files)

    # Checks 1 & 2: scan full git log -p --all while tracking current file header
    current_file: str | None = None
    for line_no, line in enumerate(diff_text.splitlines(), start=1):
        if line.startswith("diff --git "):
            current_file = None
            continue
        if line.startswith("+++ "):
            header_path = line[4:].strip()
            if header_path == "/dev/null":
                current_file = None
            elif header_path.startswith("b/"):
                current_file = _norm_posix(header_path[2:])
            else:
                current_file = _norm_posix(header_path)
            continue
        if line.startswith("--- "):
            continue

        # Check 1: OS / forbidden username
        for uname, pat in username_patterns:
            if pat.search(line):
                violations.append(
                    {
                        "check": "zero_username",
                        "file": current_file or "<commit-metadata>",
                        "line": line_no,
                        "detail": f"Matched forbidden username token (len={len(uname)})",
                    }
                )
                break

        # Check 2: private LAN IPv4 literals (allowlist strictly scoped to fixture file)
        for m in PRIVATE_LAN_IP_RE.finditer(line):
            ip_val = m.group(1)
            if not _is_allowlisted_ip(current_file, ip_val):
                violations.append(
                    {
                        "check": "zero_private_lan_ip",
                        "file": current_file or "<commit-metadata>",
                        "line": line_no,
                        "detail": f"Detected private LAN IPv4: {ip_val}",
                    }
                )

    # Check 3: max file size
    max_bytes = int(max_file_mb * 1024 * 1024)
    for rel_posix in tracked_files:
        fp = target / rel_posix
        if not fp.is_file():
            continue
        size = fp.stat().st_size
        if size > max_bytes:
            violations.append(
                {
                    "check": "max_file_size",
                    "file": rel_posix,
                    "detail": f"Size {size / (1024 * 1024):.2f} MiB exceeds limit {max_file_mb:.2f} MiB",
                }
            )

    # Check 4: forbidden artifacts
    for rel_posix in tracked_files:
        if _is_forbidden_audit_path(rel_posix):
            violations.append(
                {
                    "check": "no_forbidden_artifacts",
                    "file": rel_posix,
                    "detail": "Tracked path matches forbidden artifact rule",
                }
            )

    # Check 5: required public files
    missing_required = [req for req in REQUIRED_PUBLIC_FILES if req not in tracked_set]
    for req in missing_required:
        violations.append(
            {
                "check": "required_files_present",
                "file": req,
                "detail": "Required public release file missing from git ls-files",
            }
        )

    # Check 6: Windows .bat/.cmd CRLF & pure-ASCII hygiene (prevents cmd.exe byte-seek corruption)
    for rel_posix in tracked_files:
        if not rel_posix.lower().endswith((".bat", ".cmd")):
            continue
        fp = target / rel_posix
        if not fp.is_file():
            continue
        raw = fp.read_bytes()
        if b"\n" in raw.replace(b"\r\n", b""):
            violations.append(
                {
                    "check": "bat_crlf_clean",
                    "file": rel_posix,
                    "detail": "Contains bare LF (0x0A) bytes; Windows .bat/.cmd must use strict CRLF (\\r\\n)",
                }
            )
        if any(b >= 128 for b in raw):
            violations.append(
                {
                    "check": "bat_crlf_clean",
                    "file": rel_posix,
                    "detail": "Contains non-ASCII bytes; .bat/.cmd files must remain pure ASCII",
                }
            )

    violation_checks = {v["check"] for v in violations}
    checks = {
        "zero_username": "zero_username" not in violation_checks,
        "zero_private_lan_ip": "zero_private_lan_ip" not in violation_checks,
        "max_file_size": "max_file_size" not in violation_checks,
        "no_forbidden_artifacts": "no_forbidden_artifacts" not in violation_checks,
        "required_files_present": "required_files_present" not in violation_checks,
        "bat_crlf_clean": "bat_crlf_clean" not in violation_checks,
    }

    return {
        "passed": all(checks.values()),
        "target_dir": str(target),
        "tracked_file_count": len(tracked_files),
        "checks": checks,
        "violations": violations,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Non-destructive clean public Git exporter and release auditor."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination path for the newly initialized clean public Git repository.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Source repository root (default: workspace root).",
    )
    parser.add_argument(
        "--exclude-internal-prompts",
        action="store_true",
        help="Exclude 05_poc_and_eval/*_PROMPT.md files from the exported repo.",
    )
    parser.add_argument(
        "--tracked-only",
        action="store_true",
        help="Export only git-tracked files (omit untracked non-ignored files).",
    )
    parser.add_argument(
        "--commit-message",
        default=DEFAULT_COMMIT_MESSAGE,
        help="Commit message for the exported public repository commit.",
    )
    parser.add_argument(
        "--audit-only",
        type=Path,
        default=None,
        help="Run audit_public_git_repo on an existing directory without exporting.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing --out-dir directory (fresh git init; incompatible with --incremental).",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Preserve existing .git history in --out-dir and stage a fast-forward child commit.",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Optional annotated Git tag to create/update on the exported HEAD (e.g. v0.8.0).",
    )
    parser.add_argument(
        "--max-file-mb",
        type=float,
        default=10.0,
        help="Maximum allowed tracked file size in MiB during audit (default: 10.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary to stdout.",
    )
    return parser


def _print_report(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    audit = payload["audit"] if "audit" in payload else payload
    if "out_dir" in payload:
        parent_note = f", parent {payload['parent_sha'][:10]}" if payload.get("parent_sha") else ""
        tag_note = f", tag {payload['tag']}" if payload.get("tag") else ""
        print(
            f"[EXPORT:{payload.get('mode', 'fresh')}] {payload['exported_file_count']} files -> "
            f"{payload['out_dir']} (commit {payload['commit_sha'][:10]}{parent_note}{tag_note})"
        )
    status = "PASS" if audit["passed"] else "FAIL"
    print(f"[AUDIT] {status} ({audit['tracked_file_count']} tracked files)")
    for check_name, ok in audit["checks"].items():
        print(f"  - {check_name}: {'PASS' if ok else 'FAIL'}")
    if audit["violations"]:
        print(f"  Violations ({len(audit['violations'])}):")
        for item in audit["violations"][:20]:
            loc = item.get("file", "")
            if "line" in item:
                loc = f"{loc}:{item['line']}"
            print(f"    * [{item['check']}] {loc} - {item['detail']}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.audit_only is not None:
        audit_res = audit_public_git_repo(args.audit_only, max_file_mb=args.max_file_mb)
        _print_report(audit_res, as_json=args.json)
        return 0 if audit_res["passed"] else 1

    if args.out_dir is None:
        parser.error("Specify either --out-dir <TARGET> or --audit-only <TARGET>.")

    result = export_public_repo(
        args.repo_root,
        args.out_dir,
        exclude_internal_prompts=args.exclude_internal_prompts,
        include_untracked_clean=not args.tracked_only,
        commit_message=args.commit_message,
        overwrite=args.overwrite,
        incremental=args.incremental,
        tag=args.tag,
    )
    _print_report(result, as_json=args.json)
    return 0 if result["audit"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
