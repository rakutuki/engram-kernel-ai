#!/usr/bin/env python3
"""Bootstrap helper for engram-kernel-ai OpenVINO IR core models.

Pure Python standard library only (zero third-party dependencies).
Supports:
  - Fast offline local readiness check & safe gateway_config.json initialization (--check)
  - Resumable HTTP Range downloader with strict SHA-256 verification (--download)
  - Hugging Face release bundle builder with zero-PII audit (--prepare-hf-bundle)
  - Reproducible Stage-12/13/13.5 surgery guide from Qwen/Qwen3-1.7B (--build-from-stock)
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import ipaddress
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable

# Reconfigure stdout/stderr to UTF-8 safely on Windows consoles.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent
DEFAULT_MODELS_DIR = POC_ROOT / ".cache" / "ov_models"
DEFAULT_RUNTIME_DIR = REPO_ROOT / "runtime"
DEFAULT_CONFIG_PATH = DEFAULT_RUNTIME_DIR / "gateway_config.json"
DEFAULT_EXAMPLE_CONFIG_PATH = DEFAULT_RUNTIME_DIR / "gateway_config.example.json"
DEFAULT_MANIFEST_PATH = DEFAULT_RUNTIME_DIR / "models_manifest.json"
DEFAULT_MODS_SHELF_DIR = DEFAULT_RUNTIME_DIR / "mods_shelf"

USER_AGENT = "engram-kernel-ai-bootstrap/1.0"
DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_GENERIC_USERNAMES = {
    "user",
    "admin",
    "administrator",
    "root",
    "test",
    "runner",
    "system",
    "owner",
    "guest",
    "default",
    "public",
}
_BINARY_SKIP_EXTS = {
    ".bin",
    ".safetensors",
    ".blob",
    ".gguf",
    ".onnx",
    ".pt",
    ".pth",
    ".egm",
    ".db",
    ".db-shm",
    ".db-wal",
    ".dll",
    ".exe",
    ".pyd",
    ".so",
    ".zip",
    ".gz",
    ".tar",
}
_TEXT_SCAN_EXTS = {
    ".json",
    ".md",
    ".txt",
    ".yaml",
    ".yml",
    ".jinja",
    ".toml",
    ".ini",
    ".cfg",
    ".xml",
}
_TEXT_SCAN_NAMES = {"LICENSE", "NOTICE", "README"}
_IPV4_RE = re.compile(r"(?<!\d)(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})(?!\d)")
_HOME_PATH_RE = re.compile(
    r"(?i)(?:[a-z]:[\\/]+users[\\/]+|/home/)([a-z0-9._-]{2,})"
)
_HOME_PLACEHOLDERS = {
    "username",
    "yourname",
    "your_user",
    "user",
    "public",
    "default",
    "example",
    "someone",
    "all users",
}
_DOC_NETWORKS = (
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
)
_PRIVATE_LAN_NETWORKS = (
    ipaddress.IPv4Network((0x0A000000, 8)),   # RFC 1918 class-A private range
    ipaddress.IPv4Network((0xAC100000, 12)),  # RFC 1918 class-B private range
    ipaddress.IPv4Network((0xC0A80000, 16)),  # RFC 1918 class-C private range
    ipaddress.IPv4Network((0x64400000, 10)),  # RFC 6598 CGNAT range
)
_CONTENT_RANGE_TOTAL_RE = re.compile(r"bytes\s+(?:\d+-\d+|\*)/(\d+|\*)")
_CONTENT_RANGE_START_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")


def _log(msg: str, *, quiet: bool = False) -> None:
    if not quiet:
        print(msg, file=sys.stderr, flush=True)


def load_manifest(manifest_path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    """Load and lightly validate runtime/models_manifest.json."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Models manifest not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("profiles"), dict):
        raise ValueError(f"Invalid models manifest format in {path}")
    return data


def compute_sha256(path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Compute lowercase hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest().lower()


def _resolve_defaults(
    repo_root: Path | None,
    models_dir: Path | None,
    config_path: Path | None,
    manifest_path: Path | None,
) -> tuple[Path, Path, Path, Path, Path, Path]:
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    resolved_models = (
        Path(models_dir).resolve()
        if models_dir is not None
        else (root / "poc" / ".cache" / "ov_models")
    )
    resolved_config = (
        Path(config_path).resolve()
        if config_path is not None
        else (root / "runtime" / "gateway_config.json")
    )
    resolved_example = root / "runtime" / "gateway_config.example.json"
    resolved_manifest = (
        Path(manifest_path).resolve()
        if manifest_path is not None
        else (root / "runtime" / "models_manifest.json")
    )
    resolved_shelf = root / "runtime" / "mods_shelf"
    return (
        root,
        resolved_models,
        resolved_config,
        resolved_example,
        resolved_manifest,
        resolved_shelf,
    )


def check_local_bootstrap(
    *,
    repo_root: Path | None = None,
    models_dir: Path | None = None,
    config_path: Path | None = None,
    manifest_path: Path | None = None,
    ensure_config: bool = True,
    ensure_shelf_dir: bool = True,
) -> dict[str, Any]:
    """Perform a fast (<0.5s) offline check of local core IRs, config, and mods shelf.

    If `config_path` does not exist and `ensure_config=True` and
    `runtime/gateway_config.example.json` exists, copies the example template
    into `config_path` via `shutil.copyfile`. Existing `config_path` is NEVER modified.
    """
    t0 = time.perf_counter()
    (
        root,
        resolved_models,
        resolved_config,
        resolved_example,
        resolved_manifest,
        resolved_shelf,
    ) = _resolve_defaults(repo_root, models_dir, config_path, manifest_path)

    manifest = load_manifest(resolved_manifest)

    # Config initialization (strictly non-destructive).
    config_action = "missing"
    if resolved_config.is_file():
        config_action = "kept_existing"
    elif ensure_config and resolved_example.is_file():
        resolved_config.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolved_example, resolved_config)
        config_action = "initialized_from_example"

    # Mods shelf check.
    shelf_action = "exists" if resolved_shelf.is_dir() else "missing"
    if not resolved_shelf.is_dir() and ensure_shelf_dir:
        resolved_shelf.mkdir(parents=True, exist_ok=True)
        shelf_action = "created"
    if ensure_shelf_dir and resolved_shelf.is_dir():
        ja_mod_mf = resolved_shelf / "ja_conversation.aimod" / "manifest.json"
        if not ja_mod_mf.is_file() and (root / "poc" / "scripts" / "build_ja_conversation_mod.py").is_file():
            try:
                from build_ja_conversation_mod import build_ja_conversation_mod  # type: ignore[import-not-found]

                build_ja_conversation_mod(repo_root=root, shelf_dir=resolved_shelf)
            except Exception:
                pass
        en_mod_mf = resolved_shelf / "en_conversation.aimod" / "manifest.json"
        if not en_mod_mf.is_file() and (root / "poc" / "scripts" / "build_en_conversation_mod.py").is_file():
            try:
                from build_en_conversation_mod import build_en_conversation_mod  # type: ignore[import-not-found]

                build_en_conversation_mod(repo_root=root, shelf_dir=resolved_shelf)
            except Exception:
                pass

    # Profile checks (stat-only for <0.5s speed; no multi-hundred-MB hashing here).
    profile_reports: dict[str, Any] = {}
    any_ready = False
    for prof_name, prof_spec in manifest["profiles"].items():
        dir_name = str(prof_spec["dir_name"])
        prof_dir = resolved_models / dir_name
        required_files = [
            f for f in prof_spec.get("files", []) if bool(f.get("required", True))
        ]
        missing_files: list[str] = []
        size_warnings: list[dict[str, Any]] = []
        present_count = 0
        present_bytes = 0
        for entry in required_files:
            rel_path = str(entry["path"])
            fp = prof_dir / rel_path
            if not fp.is_file():
                missing_files.append(rel_path)
                continue
            st_size = fp.stat().st_size
            if st_size <= 0:
                missing_files.append(rel_path)
                continue
            present_count += 1
            present_bytes += st_size
            approx = entry.get("approx_bytes")
            if isinstance(approx, int) and approx > 0 and st_size != approx:
                size_warnings.append(
                    {"path": rel_path, "actual_bytes": st_size, "approx_bytes": approx}
                )
        complete = len(missing_files) == 0 and len(required_files) > 0
        is_opt_in = bool(prof_spec.get("opt_in", False))
        prof_tier = str(prof_spec.get("tier") or ("M" if prof_name.startswith("tier-m") else "S")).upper()
        manifest_status = str(prof_spec.get("status") or "ready")
        if complete:
            install_status = "ready"
        elif is_opt_in and not prof_dir.is_dir():
            install_status = "local_build_required" if manifest_status == "local_build_required" else "not_installed_opt_in"
        elif manifest_status == "local_build_required" and len(required_files) == 0:
            xml_local = (prof_dir / "openvino_model.xml").is_file() and (prof_dir / "openvino_model.bin").is_file()
            complete = xml_local
            install_status = "ready" if xml_local else "local_build_required"
        else:
            install_status = "missing"
        if complete:
            any_ready = True
        profile_reports[prof_name] = {
            "tier": prof_tier,
            "opt_in": is_opt_in,
            "status": install_status,
            "dir_name": dir_name,
            "core_family": prof_spec.get("core_family"),
            "num_layers": prof_spec.get("num_layers"),
            "approx_size_mb": prof_spec.get("approx_size_mb"),
            "model_dir": str(prof_dir),
            "dir_exists": prof_dir.is_dir(),
            "complete": complete,
            "required_count": len(required_files),
            "present_count": present_count,
            "present_bytes": present_bytes,
            "missing_files": missing_files,
            "size_warnings": size_warnings,
        }

    balanced_ready = bool(profile_reports.get("balanced", {}).get("complete", False))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": balanced_ready or any_ready,
        "balanced_ready": balanced_ready,
        "any_profile_ready": any_ready,
        "repo_root": str(root),
        "manifest_path": str(resolved_manifest),
        "models_dir": str(resolved_models),
        "config_path": str(resolved_config),
        "config_exists": resolved_config.is_file(),
        "config_action": config_action,
        "mods_shelf_dir": str(resolved_shelf),
        "mods_shelf_exists": resolved_shelf.is_dir(),
        "mods_shelf_action": shelf_action,
        "profiles": profile_reports,
        "elapsed_ms": elapsed_ms,
    }


def resolve_download_url(
    file_path: str,
    dir_name: str,
    *,
    repo_id: str | None = None,
    base_url: str | None = None,
    manifest: dict[str, Any] | None = None,
    profile_spec: dict[str, Any] | None = None,
) -> str:
    """Resolve download URL for a profile file (supports per-profile `hf_repo_id` override)."""
    clean_rel = file_path.lstrip("/")
    if base_url:
        return f"{base_url.rstrip('/')}/{dir_name}/{clean_rel}"
    env_key = str((manifest or {}).get("hf_repo_env") or "ENGRAM_HF_REPO_ID")
    prof_repo = str((profile_spec or {}).get("hf_repo_id") or "").strip()
    default_repo = str(
        prof_repo
        or (manifest or {}).get("hf_repo_id_default")
        or "rakutuki/engram-kernel-52k-ov"
    )
    resolved_repo = (repo_id or os.environ.get(env_key) or default_repo).strip()
    return f"https://huggingface.co/{resolved_repo}/resolve/main/{dir_name}/{clean_rel}"


def _verify_and_promote_part(
    part_path: Path,
    dest_path: Path,
    expected_sha256: str | None,
) -> str:
    """Verify SHA-256 (strict when expected_sha256 is set) and atomically replace dest_path."""
    actual_sha256 = compute_sha256(part_path)
    if expected_sha256 is not None and str(expected_sha256).strip() != "":
        expected_low = str(expected_sha256).strip().lower()
        if actual_sha256 != expected_low:
            try:
                part_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(
                f"SHA-256 mismatch for {dest_path.name}: "
                f"expected {expected_low}, got {actual_sha256}"
            )
    os.replace(part_path, dest_path)
    return actual_sha256


def _stream_response_to_file(
    resp: Any,
    part_path: Path,
    mode: str,
    start_offset: int,
    label: str,
    *,
    chunk_size: int,
    quiet: bool,
) -> int:
    total_bytes: int | None = None
    content_length = resp.headers.get("Content-Length")
    if content_length and str(content_length).isdigit():
        total_bytes = start_offset + int(content_length)
    content_range = resp.headers.get("Content-Range")
    if content_range:
        m = _CONTENT_RANGE_TOTAL_RE.match(content_range.strip())
        if m and m.group(1).isdigit():
            total_bytes = int(m.group(1))

    written = start_offset
    last_report_t = time.monotonic()
    last_pct = -1
    with part_path.open(mode) as f:
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            f.write(chunk)
            written += len(chunk)
            if not quiet:
                now = time.monotonic()
                if total_bytes and total_bytes > 0:
                    pct = int(written * 100 / total_bytes)
                    if pct != last_pct and (pct == 100 or pct % 10 == 0 or now - last_report_t >= 2.0):
                        _log(
                            f"  [{label}] {pct:3d}% ({written:,} / {total_bytes:,} bytes)",
                            quiet=quiet,
                        )
                        last_pct = pct
                        last_report_t = now
                elif now - last_report_t >= 2.0:
                    _log(f"  [{label}] {written:,} bytes", quiet=quiet)
                    last_report_t = now
    return written


def resolve_hf_token(explicit_token: str | None = None) -> str | None:
    """Resolve an optional Hugging Face access token from explicit arg, env vars, or local HF cache.

    Never prints or logs the token value. Returns None when no token is configured (anonymous public access).
    """
    if explicit_token is not None:
        cleaned = str(explicit_token).strip()
        return cleaned or None

    for env_var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_var, "").strip()
        if val:
            return val

    candidate_paths: list[Path] = []
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        candidate_paths.append(Path(hf_home) / "token")
    candidate_paths.append(Path.home() / ".cache" / "huggingface" / "token")

    for p in candidate_paths:
        try:
            if p.is_file():
                tok = p.read_text(encoding="utf-8", errors="ignore").strip()
                if tok:
                    return tok
        except OSError:
            continue
    return None


def _is_trusted_hf_auth_host(hostname: str | None, *, allow_loopback: bool = False) -> bool:
    host = (hostname or "").strip().lower()
    if not host:
        return False
    if host == "huggingface.co" or host.endswith(".huggingface.co") or host == "hf.co" or host.endswith(".hf.co"):
        return True
    if allow_loopback and host in ("127.0.0.1", "localhost", "::1"):
        return True
    return False


class _SafeAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when following cross-origin redirects (e.g. HF -> S3/CDN signed URLs)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = (urllib.parse.urlparse(req.full_url).hostname or "").lower()
        new_host = (urllib.parse.urlparse(newurl).hostname or "").lower()
        if old_host != new_host:
            for hdr_map in (new_req.headers, new_req.unredirected_hdrs):
                for key in list(hdr_map.keys()):
                    if key.lower() == "authorization":
                        del hdr_map[key]
        return new_req


def download_file_resumable(
    url: str,
    dest_path: Path,
    expected_sha256: str | None = None,
    *,
    hf_token: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    timeout: int = 60,
    retries: int = 3,
    quiet: bool = False,
) -> dict[str, Any]:
    """Download `url` to `dest_path` using `<dest>.part` in the same dir with HTTP Range resume.

    Handles HTTP 206 (append), HTTP 200 (truncate/write from 0), and HTTP 416 (verify or restart).
    Automatically attaches `Authorization: Bearer <token>` on trusted Hugging Face hosts (supporting
    Private HF repositories) while stripping `Authorization` on cross-host CDN/S3 redirects.
    Performs strict SHA-256 verification before atomic `os.replace(part_path, dest_path)`.
    """
    parsed_url = urllib.parse.urlparse(str(url))
    parsed_scheme = parsed_url.scheme.lower()
    if parsed_scheme not in ("http", "https"):
        raise ValueError(f"Unsupported URL scheme {parsed_scheme!r}; only http/https are permitted.")
    resolved_token = resolve_hf_token(hf_token)
    attach_auth = bool(
        resolved_token
        and _is_trusted_hf_auth_host(
            parsed_url.hostname,
            allow_loopback=(hf_token is not None),
        )
    )
    opener = urllib.request.build_opener(_SafeAuthRedirectHandler)
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")

    # Skip if already present and verified.
    if dest.is_file() and dest.stat().st_size > 0:
        if expected_sha256 is not None and str(expected_sha256).strip() != "":
            existing_sha = compute_sha256(dest)
            if existing_sha == str(expected_sha256).strip().lower():
                _log(f"  [SKIP] {dest.name} (SHA-256 verified)", quiet=quiet)
                return {
                    "path": str(dest),
                    "bytes": dest.stat().st_size,
                    "sha256": existing_sha,
                    "status": "skipped_verified",
                    "resumed_from_bytes": 0,
                }
            _log(f"  [REDOWNLOAD] {dest.name} failed existing SHA-256 check", quiet=quiet)
        else:
            _log(f"  [SKIP] {dest.name} (already exists)", quiet=quiet)
            return {
                "path": str(dest),
                "bytes": dest.stat().st_size,
                "sha256": None,
                "status": "skipped_existing",
                "resumed_from_bytes": 0,
            }

    restarted_on_416 = False
    resumed_from = 0
    attempt = 0

    while True:
        existing_bytes = part_path.stat().st_size if part_path.is_file() else 0
        headers = {"User-Agent": USER_AGENT}
        if attach_auth and resolved_token:
            headers["Authorization"] = f"Bearer {resolved_token}"
        if existing_bytes > 0:
            headers["Range"] = f"bytes={existing_bytes}-"
            resumed_from = existing_bytes
        else:
            resumed_from = 0

        req = urllib.request.Request(url, headers=headers)
        try:
            with opener.open(req, timeout=timeout) as resp:
                status_code = getattr(resp, "status", None) or resp.getcode()
                if status_code == 206 and existing_bytes > 0:
                    content_range = resp.headers.get("Content-Range", "")
                    m_start = _CONTENT_RANGE_START_RE.match(content_range.strip())
                    if m_start and int(m_start.group(1)) != existing_bytes:
                        _log(
                            f"  [WARN] {dest.name} Content-Range start mismatch "
                            f"({content_range!r}); restarting from 0",
                            quiet=quiet,
                        )
                        part_path.unlink(missing_ok=True)
                        resumed_from = 0
                        continue
                    _log(
                        f"  [RESUME] {dest.name} from byte {existing_bytes:,}",
                        quiet=quiet,
                    )
                    final_bytes = _stream_response_to_file(
                        resp,
                        part_path,
                        "ab",
                        existing_bytes,
                        dest.name,
                        chunk_size=chunk_size,
                        quiet=quiet,
                    )
                else:
                    # HTTP 200 OK (or server ignored Range): write fresh from offset 0.
                    resumed_from = 0
                    _log(f"  [GET] {dest.name}", quiet=quiet)
                    final_bytes = _stream_response_to_file(
                        resp,
                        part_path,
                        "wb",
                        0,
                        dest.name,
                        chunk_size=chunk_size,
                        quiet=quiet,
                    )
                break
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and existing_bytes > 0:
                cr = exc.headers.get("Content-Range", "") if exc.headers else ""
                m_total = _CONTENT_RANGE_TOTAL_RE.match(cr.strip())
                remote_total = (
                    int(m_total.group(1))
                    if (m_total and m_total.group(1).isdigit())
                    else None
                )
                if remote_total is not None and remote_total == existing_bytes:
                    _log(
                        f"  [416] {dest.name} already complete ({existing_bytes:,} bytes); verifying",
                        quiet=quiet,
                    )
                    final_bytes = existing_bytes
                    break
                if not restarted_on_416:
                    _log(
                        f"  [416] {dest.name} invalid partial offset ({existing_bytes:,}); restarting from 0",
                        quiet=quiet,
                    )
                    part_path.unlink(missing_ok=True)
                    restarted_on_416 = True
                    resumed_from = 0
                    continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            attempt += 1
            if attempt > retries:
                raise RuntimeError(
                    f"Download failed for {url} after {retries} retries: {exc}"
                ) from exc
            wait_s = min(2 ** attempt, 5)
            _log(
                f"  [RETRY {attempt}/{retries}] {dest.name} ({exc}); waiting {wait_s}s",
                quiet=quiet,
            )
            time.sleep(wait_s)

    if not part_path.is_file():
        raise RuntimeError(f"Missing temporary download file: {part_path}")

    verified_sha = _verify_and_promote_part(part_path, dest, expected_sha256)
    return {
        "path": str(dest),
        "bytes": dest.stat().st_size if dest.is_file() else final_bytes,
        "sha256": verified_sha,
        "status": "resumed" if resumed_from > 0 else "downloaded",
        "resumed_from_bytes": resumed_from,
    }


def download_profile(
    profile_name: str,
    *,
    models_dir: Path | None = None,
    manifest_path: Path | None = None,
    repo_id: str | None = None,
    base_url: str | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Download all required files for a profile (`balanced`, `ultra-slim`, or `all`)."""
    resolved_manifest = (
        Path(manifest_path).resolve()
        if manifest_path is not None
        else DEFAULT_MANIFEST_PATH
    )
    resolved_models = (
        Path(models_dir).resolve() if models_dir is not None else DEFAULT_MODELS_DIR
    )
    manifest = load_manifest(resolved_manifest)
    available = manifest["profiles"]

    target = str(profile_name).strip().lower()
    if target == "all":
        # Default "all" covers standard non-opt-in Tier-S profiles (~1.5 GB total)
        selected_profiles = [
            k for k, v in available.items() if not bool(v.get("opt_in", False))
        ] or list(available.keys())
    elif target == "all-tiers":
        selected_profiles = [
            k for k, v in available.items() if len(v.get("files") or []) > 0
        ]
    elif target in available:
        selected_profiles = [target]
    else:
        raise ValueError(
            f"Unknown profile {profile_name!r}; expected one of {list(available.keys()) + ['all', 'all-tiers']}"
        )

    results: dict[str, list[dict[str, Any]]] = {}
    for prof in selected_profiles:
        spec = available[prof]
        if str(spec.get("status") or "") == "local_build_required" and not (spec.get("files") or []):
            raise RuntimeError(
                f"Opt-in Tier-M profile {prof!r} requires local OpenVINO IR conversion "
                f"(base_model={spec.get('base_model')!r}; Stage 33-B local builder) "
                f"or placing openvino_model.xml/.bin into '{resolved_models / str(spec['dir_name'])}'."
            )
        dir_name = str(spec["dir_name"])
        dest_dir = (resolved_models / dir_name).resolve()
        try:
            dest_dir.relative_to(resolved_models)
        except ValueError as exc:
            raise ValueError(f"Manifest dir_name escapes models_dir: {dir_name!r}") from exc
        dest_dir.mkdir(parents=True, exist_ok=True)
        _log(f"[DOWNLOAD] profile={prof} dir={dest_dir}", quiet=quiet)
        prof_results: list[dict[str, Any]] = []
        for entry in spec.get("files", []):
            if not bool(entry.get("required", True)):
                continue
            rel_path = str(entry["path"])
            file_dest = (dest_dir / rel_path).resolve()
            try:
                file_dest.relative_to(dest_dir)
            except ValueError as exc:
                raise ValueError(f"Manifest file path escapes profile dir: {rel_path!r}") from exc
            expected_sha = entry.get("sha256")
            url = resolve_download_url(
                rel_path,
                dir_name,
                repo_id=repo_id,
                base_url=base_url,
                manifest=manifest,
                profile_spec=spec,
            )
            res = download_file_resumable(
                url,
                file_dest,
                expected_sha256=expected_sha,
                quiet=quiet,
            )
            prof_results.append(res)
        results[prof] = prof_results

    return {
        "ok": True,
        "profiles": selected_profiles,
        "models_dir": str(resolved_models),
        "results": results,
    }


def _is_private_non_fixture_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    if ip.version != 4:
        return False
    if ip.is_loopback or ip.is_unspecified:
        return False
    for net in _DOC_NETWORKS:
        if ip in net:
            return False
    for net in _PRIVATE_LAN_NETWORKS:
        if ip in net:
            return True
    return False


def scan_dir_for_pii(
    target_dir: Path,
    *,
    extra_forbidden: Iterable[str] | None = None,
) -> list[dict[str, str]]:
    """Scan all text/JSON/MD files in `target_dir` for OS usernames, home paths, and private LAN IPs."""
    findings: list[dict[str, str]] = []
    username = ""
    try:
        username = getpass.getuser().strip()
    except Exception:
        username = os.environ.get("USERNAME", "").strip()

    user_re: re.Pattern[str] | None = None
    if len(username) >= 3 and username.lower() not in _GENERIC_USERNAMES:
        user_re = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(username)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )

    forbidden_terms = [t.strip() for t in (extra_forbidden or []) if t and t.strip()]

    for root_dir, _dirs, files in os.walk(target_dir):
        for fname in files:
            fpath = Path(root_dir) / fname
            ext = fpath.suffix.lower()
            if ext in _BINARY_SKIP_EXTS:
                continue
            if ext not in _TEXT_SCAN_EXTS and fname not in _TEXT_SCAN_NAMES:
                continue
            try:
                text = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(fpath.relative_to(target_dir))

            if user_re is not None and user_re.search(text):
                findings.append(
                    {"file": rel, "kind": "os_username", "detail": "matched local OS username"}
                )

            for m_home in _HOME_PATH_RE.finditer(text):
                seg = m_home.group(1).strip().lower()
                if seg not in _HOME_PLACEHOLDERS:
                    findings.append(
                        {"file": rel, "kind": "home_path", "detail": m_home.group(0)}
                    )

            seen_ips: set[str] = set()
            for m_ip in _IPV4_RE.finditer(text):
                ip_str = m_ip.group(1)
                if ip_str in seen_ips:
                    continue
                if _is_private_non_fixture_ip(ip_str):
                    seen_ips.add(ip_str)
                    findings.append(
                        {"file": rel, "kind": "private_lan_ip", "detail": ip_str}
                    )

            text_low = text.lower()
            for term in forbidden_terms:
                if term.lower() in text_low:
                    findings.append(
                        {"file": rel, "kind": "forbidden_term", "detail": term}
                    )

    return findings


def _render_hf_model_card(manifest: dict[str, Any], profiles: list[str]) -> str:
    base_model = manifest.get("base_model", "Qwen/Qwen3-1.7B")
    rows_en = []
    rows_ja = []
    for prof in profiles:
        spec = manifest["profiles"][prof]
        rows_en.append(
            f"| `{prof}` | `{spec['dir_name']}` | `{spec.get('core_family', '')}` | "
            f"{spec.get('num_layers', '')}L | ~{spec.get('approx_size_mb', '')} MB |"
        )
        rows_ja.append(
            f"| `{prof}` | `{spec['dir_name']}` | `{spec.get('core_family', '')}` | "
            f"{spec.get('num_layers', '')}層 | 約 {spec.get('approx_size_mb', '')} MB |"
        )
    table_en = "\n".join(rows_en)
    table_ja = "\n".join(rows_ja)
    return f"""---
license: apache-2.0
base_model: {base_model}
tags:
  - openvino
  - npu
  - int4
  - qwen3
  - engram-kernel
---

# engram-kernel-ai 52K Slim OpenVINO Core Models

52K-vocabulary slimmed, INT4-compressed OpenVINO IR core models derived from
[`{base_model}`](https://huggingface.co/{base_model}) (Apache License 2.0) for
Intel AI Boost NPU (`NPU40XX`), iGPU, and CPU inference inside `engram-kernel-ai`.

## Included Profiles

| Profile | Directory | `core_family` | Layers | Size |
| --- | --- | --- | --- | --- |
{table_en}

## Quick Start

```powershell
poc\\.venv\\Scripts\\python.exe poc\\scripts\\bootstrap_models.py --download --profile balanced
```

## License & Attribution

Licensed under the Apache License, Version 2.0. See `LICENSE` and `NOTICE`.
Base model weights derived from `{base_model}` (Copyright Alibaba Cloud, Apache-2.0).

---

## 日本語概要

本リポジトリは [`{base_model}`](https://huggingface.co/{base_model})（Apache License 2.0）をベースに、
語彙手術（151,936 → 52,224 語彙）・In-Graph Triage v2 ヘッド接合・INT4 量子化を施した
`engram-kernel-ai` 向け OpenVINO IR コアモデル群です。

| プロファイル | ディレクトリ | `core_family` | 層数 | 目安サイズ |
| --- | --- | --- | --- | --- |
{table_ja}

ライセンスは Apache License 2.0 です。詳細は `LICENSE` および `NOTICE` を参照してください。
"""


def _sanitize_copied_metadata_file(dst_file: Path, repo_root: Path) -> bool:
    """Scrub local developer home/workspace paths from copied text metadata (.xml/.json)
    such as NNCF <rt_info> statistics_path or build provenance manifests without touching
    binary .bin weights or source cache files.
    """
    if dst_file.suffix.lower() not in (".xml", ".json", ".txt", ".md"):
        return False
    raw = dst_file.read_text(encoding="utf-8")
    updated = raw

    ws_root = repo_root.resolve().parent
    home_dir = Path.home().resolve()
    for src_path, token in ((ws_root, "<WORKSPACE_ROOT>"), (home_dir, "<USER_HOME>")):
        s_win = str(src_path)
        s_esc = s_win.replace("\\", "\\\\")
        s_posix = s_win.replace("\\", "/")
        for variant in (s_esc, s_win, s_posix):
            if variant:
                updated = re.sub(re.escape(variant), lambda _m, t=token: t, updated, flags=re.IGNORECASE)

    try:
        uname = getpass.getuser().strip()
    except Exception:
        uname = ""
    if len(uname) >= 3:
        for pat, repl in (
            (rf"C:\\\\Users\\\\{re.escape(uname)}", "<USER_HOME>"),
            (rf"C:\\Users\\{re.escape(uname)}", "<USER_HOME>"),
            (rf"C:/Users/{re.escape(uname)}", "<USER_HOME>"),
        ):
            updated = re.sub(pat, lambda _m, r=repl: r, updated, flags=re.IGNORECASE)

    if updated != raw:
        dst_file.write_text(updated, encoding="utf-8", newline="\n")
        return True
    return False


def prepare_hf_bundle(
    out_dir: Path,
    profiles: list[str] | None = None,
    *,
    models_dir: Path | None = None,
    manifest_path: Path | None = None,
    mode: str = "copy",
    repo_root: Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Package a ready-to-upload Hugging Face bundle with Model Card, LICENSE/NOTICE,
    SHA-256 manifest, and strict zero-PII audit.
    """
    if mode not in ("copy", "symlink", "skeleton"):
        raise ValueError(f"Unsupported bundle mode {mode!r}; expected copy, symlink, or skeleton")

    root, resolved_models, _cfg, _ex, resolved_manifest, _shelf = _resolve_defaults(
        repo_root, models_dir, None, manifest_path
    )
    manifest = load_manifest(resolved_manifest)
    available = manifest["profiles"]
    selected = (
        list(profiles)
        if profiles
        else [k for k, v in available.items() if not bool(v.get("opt_in", False))] or list(available.keys())
    )
    for prof in selected:
        if prof not in available:
            raise ValueError(
                f"Unknown profile {prof!r}; expected one of {list(available.keys())}"
            )

    bundle_dir = Path(out_dir).resolve()
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # README.md Model Card
    (bundle_dir / "README.md").write_text(
        _render_hf_model_card(manifest, selected),
        encoding="utf-8",
        newline="\n",
    )

    # LICENSE and NOTICE
    for legal_name in ("LICENSE", "NOTICE"):
        src_legal = root / legal_name
        if not src_legal.is_file():
            raise FileNotFoundError(f"Required legal file missing: {src_legal}")
        shutil.copyfile(src_legal, bundle_dir / legal_name)

    sha_manifest: dict[str, Any] = {
        "schema_version": manifest.get("schema_version", "1.0"),
        "license": manifest.get("license", "Apache-2.0"),
        "base_model": manifest.get("base_model", "Qwen/Qwen3-1.7B"),
        "hf_repo_env": manifest.get("hf_repo_env", "ENGRAM_HF_REPO_ID"),
        "hf_repo_id_default": manifest.get(
            "hf_repo_id_default", "rakutuki/engram-kernel-52k-ov"
        ),
        "bundle_mode": mode,
        "profiles": {},
    }

    for prof in selected:
        spec = available[prof]
        dir_name = str(spec["dir_name"])
        src_prof_dir = resolved_models / dir_name
        dst_prof_dir = bundle_dir / dir_name
        dst_prof_dir.mkdir(parents=True, exist_ok=True)

        entries_out: list[dict[str, Any]] = []
        for entry in spec.get("files", []):
            rel_path = str(entry["path"])
            required = bool(entry.get("required", True))
            src_file = src_prof_dir / rel_path
            dst_file = dst_prof_dir / rel_path

            if mode == "skeleton":
                entries_out.append(
                    {
                        "path": rel_path,
                        "approx_bytes": entry.get("approx_bytes"),
                        "sha256": None,
                        "required": required,
                        "included": False,
                    }
                )
                continue

            if not src_file.is_file():
                if required:
                    raise FileNotFoundError(
                        f"Required file missing for profile '{prof}': {src_file}"
                    )
                continue

            dst_file.parent.mkdir(parents=True, exist_ok=True)
            if mode == "copy":
                shutil.copyfile(src_file, dst_file)
                _sanitize_copied_metadata_file(dst_file, root)
                hash_target = dst_file
            else:
                if dst_file.exists() or dst_file.is_symlink():
                    dst_file.unlink()
                os.symlink(src_file, dst_file)
                hash_target = src_file

            digest = compute_sha256(hash_target)
            size_b = hash_target.stat().st_size
            entries_out.append(
                {
                    "path": rel_path,
                    "bytes": size_b,
                    "approx_bytes": entry.get("approx_bytes"),
                    "sha256": digest,
                    "required": required,
                    "included": True,
                }
            )
            _log(f"  [{mode.upper()}] {dir_name}/{rel_path} ({size_b:,} B)", quiet=quiet)

        sha_manifest["profiles"][prof] = {
            "dir_name": dir_name,
            "core_family": spec.get("core_family"),
            "num_layers": spec.get("num_layers"),
            "approx_size_mb": spec.get("approx_size_mb"),
            "files": entries_out,
        }

    manifest_out = bundle_dir / "models_manifest.sha256.json"
    manifest_out.write_text(
        json.dumps(sha_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Zero-PII gate across all text/JSON/MD files in out_dir.
    pii_findings = scan_dir_for_pii(bundle_dir)
    if pii_findings:
        summary = "; ".join(
            f"{f['file']} [{f['kind']}: {f['detail']}]" for f in pii_findings[:10]
        )
        raise RuntimeError(
            f"Zero-PII audit failed for HF bundle {bundle_dir}: {summary}"
        )

    _log(f"[OK] HF bundle ready at {bundle_dir} (mode={mode}, pii_findings=0)", quiet=quiet)
    return {
        "ok": True,
        "out_dir": str(bundle_dir),
        "mode": mode,
        "profiles": selected,
        "manifest_sha256_path": str(manifest_out),
        "pii_findings": 0,
    }


def print_build_from_stock_guide() -> None:
    """Print reproducible Stage-12/13/13.5 surgery commands starting from official Qwen/Qwen3-1.7B."""
    guide = """\
Reproducible Build from Official Qwen/Qwen3-1.7B (Apache-2.0)
=============================================================

Prerequisites:
  - Optional Studio dependencies installed (see requirements-studio-optional.txt)
  - Official stock model exported to OpenVINO FP16 & INT4 under:
      poc\\.cache\\ov_models\\qwen3-1.7b-fp16-ov
      poc\\.cache\\ov_models\\qwen3-1.7b-int4-awq-ov

Step 1 (Stage-12): Zero-Training 52K BPE Vocabulary Surgery (151,936 -> 52,224)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage12_vocab_surgery_52k.py --mode surgery

Step 2 (Stage-13): Zero-Drift 52K INT4 Direct Slicing + In-Graph Triage Head (v1)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage13_zero_drift_and_triage_head.py --mode track13a
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage13_zero_drift_and_triage_head.py --mode track13b

Step 3 (Stage-13.5): Pre-lm_head Single-MatMul Fusion & Triage v2 (`balanced` profile)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage13_5_pre_lmhead_and_friction.py --mode build

Output directory (`balanced` profile):
  poc\\.cache\\ov_models\\qwen3-1.7b-52k-triage-v2-int4-ov

Optional `ultra-slim` (24L / 1.164B / 52K) profile:
  See poc\\poc_b_socket\\run_stage14a_slim_prep_and_bundle.py through
  run_stage14e_npu40xx_quant_rescue_and_promotion.py for the 24-layer slimming & QAT pipeline.
"""
    print(guide, end="")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="engram-kernel-ai core model bootstrap helper (pure stdlib)"
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="Fast offline readiness check")
    action.add_argument("--download", action="store_true", help="Resumable HTTP Range download")
    action.add_argument(
        "--prepare-hf-bundle",
        action="store_true",
        help="Prepare Hugging Face release bundle with zero-PII audit",
    )
    action.add_argument(
        "--build-from-stock",
        action="store_true",
        help="Print reproducible Stage-12/13/13.5 build commands from Qwen/Qwen3-1.7B",
    )

    parser.add_argument("--repo-root", type=Path, default=None, help="Repository root override")
    parser.add_argument("--models-dir", type=Path, default=None, help="OpenVINO models dir override")
    parser.add_argument("--config-path", type=Path, default=None, help="gateway_config.json path override")
    parser.add_argument("--manifest", type=Path, default=None, help="models_manifest.json path override")
    parser.add_argument("--no-init-config", action="store_true", help="Do not create gateway_config.json if missing")
    parser.add_argument("--json", action="store_true", help="Output structured JSON to stdout")

    # --download options
    parser.add_argument(
        "--profile",
        type=str,
        default="balanced",
        help="Profile to download: balanced, ultra-slim, or all",
    )
    parser.add_argument("--repo-id", type=str, default=None, help="Hugging Face repo ID override")
    parser.add_argument("--base-url", type=str, default=None, help="Direct HTTP mirror base URL override")

    # --prepare-hf-bundle options
    parser.add_argument("--out-dir", type=Path, default=None, help="Output bundle directory")
    parser.add_argument(
        "--profiles",
        type=str,
        default="balanced,ultra-slim",
        help="Comma-separated profile names for --prepare-hf-bundle",
    )
    parser.add_argument(
        "--mode",
        choices=("copy", "symlink", "skeleton"),
        default="copy",
        help="Bundle packaging mode (default: copy)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.check:
            report = check_local_bootstrap(
                repo_root=args.repo_root,
                models_dir=args.models_dir,
                config_path=args.config_path,
                manifest_path=args.manifest,
                ensure_config=not args.no_init_config,
                ensure_shelf_dir=not args.no_init_config,
            )
            if args.json:
                print(json.dumps(report, indent=2, ensure_ascii=False))
            else:
                print(
                    f"[CHECK] balanced_ready={report['balanced_ready']} "
                    f"config={report['config_action']} "
                    f"mods_shelf={report['mods_shelf_action']} "
                    f"elapsed_ms={report['elapsed_ms']}"
                )
                for name, p in report["profiles"].items():
                    status = "READY" if p["complete"] else f"MISSING({len(p['missing_files'])})"
                    print(
                        f"  - {name:10s}: {status} ({p['present_count']}/{p['required_count']} files) "
                        f"[{p['dir_name']}]"
                    )
            return 0 if report["balanced_ready"] else 2

        if args.download:
            result = download_profile(
                args.profile,
                models_dir=args.models_dir,
                manifest_path=args.manifest,
                repo_id=args.repo_id,
                base_url=args.base_url,
                quiet=bool(args.json),
            )
            if args.json:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                print(f"[OK] Downloaded profile(s): {', '.join(result['profiles'])}")
            return 0

        if args.prepare_hf_bundle:
            if args.out_dir is None:
                parser.error("--prepare-hf-bundle requires --out-dir")
            profs = [p.strip() for p in args.profiles.split(",") if p.strip()]
            result = prepare_hf_bundle(
                args.out_dir,
                profiles=profs,
                models_dir=args.models_dir,
                manifest_path=args.manifest,
                mode=args.mode,
                repo_root=args.repo_root,
                quiet=bool(args.json),
            )
            if args.json:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                print(f"[OK] Prepared HF bundle: {result['out_dir']} (mode={result['mode']})")
            return 0

        if args.build_from_stock:
            print_build_from_stock_guide()
            return 0
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
