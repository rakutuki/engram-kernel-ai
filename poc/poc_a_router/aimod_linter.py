"""Stage-34: Deterministic 8-Gate `.aimod` Quarantine & Quality Linter (`ek_cli.py lint-mod`).

Audits either an unpacked `.aimod/` directory or a redistributable `.aimod.zip`
package against all 8 Stage-34 release gates and emits a reproducible SHA-256
signing manifest:

  Gate 1 (`pure_data_quarantine`):
      Strict pure-data extension whitelist, zero executable/script/pickle files,
      zero SQLite WAL/SHM sidecars, zero symlinks, NTFS ADS (`:`) & Windows
      reserved device name rejection, and pre-extract Zip-Slip / streaming
      ZIP-bomb quarantine for `.aimod.zip`.
  Gate 2 (`egm_binary_abi`):
      64-byte `EGM1` ABI v0.1 header alignment, `d_engram == 256`, exact file size
      (`64 + num_slots * 264`), finite positive `scale` / non-negative `salience`
      across all populated slots, and 258-byte `trigger.vec` integrity.
  Gate 3 (`json_schema_integrity`):
      Strict schema & path validation for `manifest.json`, `persona_rules.json`
      (PersonaBridge 2.0 regexes, overrides, story_locks, route_markers),
      `utterance_bridge.json`, `dialogue_bank.json`, `roster_cards.json`,
      `adapter_config.json`, and `voice_contract.json`.
  Gate 4 (`placeholder_hygiene`):
      Zero unexpanded/invalid template placeholders (any `{...}` not in allowed
      runtime/stat/capture slots, `{}`, `{{...}}`, `%s`/`%d`, `${...}`, `<<...>>`,
      `TODO`/`TBD`/`FIXME`, unapproved `[TAG]`, or `{slot}` inside `fallback_contextual`).
  Gate 5 (`cjk_purity`):
      Zero Simplified-Chinese-only characters / calques via `audit_cjk_purity()`
      (plus backtick-immune `find_qwenese_chars()` on RP payloads) across all JSON
      and all non-FTS SQLite TEXT columns.
  Gate 6 (`pii_and_leak_quarantine`):
      Zero private RFC1918/CGNAT LAN IPs, OS user home paths, secret/API key
      patterns, or non-placeholder email addresses across all JSON and SQLite TEXT columns.
  Gate 7 (`l2_self_recall`):
      SQLite `integrity_check == "ok"`, non-WAL journal mode, corruption resistance,
      and deterministic L2 hybrid self-probe recall >= `min_l2_recall` (default 90%).
  Gate 8 (`zero_ulp_phase_gate_and_adapters`):
      `EgmMultiModBlender` Null-Safe zero-flag + populated `.egm` slot `alpha=0.0`
      0-ULP non-interference, mandatory `.safetensors` presence for declared families,
      finite tensor + `A`/`B` rank/pair + `CoreProfileSpec` GQA shape parity, and
      real tensor-product `alpha=0.0` 0-ULP non-interference verification.

Strictly resides in `poc/poc_a_router/` (Layer-0 `poc/ek_core/` untouched = 0 bytes,
zero `torch` imports).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import struct
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from safetensors.numpy import load_file as np_load_safetensors

from ek_core.aimod_loader import AimodLoader, ModSecurityViolationError
from ek_core.egm_mmap import (
    D_ENGRAM,
    HEADER_SIZE,
    HEADER_STRUCT,
    SLOT_SIZE,
    SLOT_STRUCT,
    EgmCartridge,
    EgmMultiModBlender,
)
from ek_core.ek_compile_fast import HashedCharNgramEncoder256
from ek_core.slim_db import SlimHybridDB
from ek_core.span_hasher import probes_for_anchor

from .abi_v1_contract import validate_aimod_manifest_v1
from .agent_matcher import AgentCapabilityCard
from .cjk_purity_gate import audit_cjk_purity, find_qwenese_chars
from .core_profiles import OFFICIAL_CORE_PROFILES, CoreProfileSpec

ALLOWED_PURE_DATA_EXTS: frozenset[str] = frozenset(
    {".safetensors", ".egm", ".db", ".sqlite", ".json", ".vec"}
)
FORBIDDEN_EXTS: frozenset[str] = frozenset(
    {
        ".dll",
        ".so",
        ".dylib",
        ".exe",
        ".pyd",
        ".py",
        ".pyc",
        ".pyo",
        ".bat",
        ".cmd",
        ".ps1",
        ".vbs",
        ".sh",
        ".pkl",
        ".pickle",
        ".js",
        ".mjs",
        ".cjs",
        ".jar",
        ".msi",
        ".scr",
        ".com",
    }
)
MAX_ZIP_COMPRESSED_BYTES = 64 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED_BYTES = 128 * 1024 * 1024
MAX_ZIP_MEMBER_COUNT = 4096

_MOD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,79}$")
_WIN_RESERVED_DEVICE_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(10)),
        *(f"LPT{i}" for i in range(10)),
        "COM\u00b9",
        "COM\u00b2",
        "COM\u00b3",
        "LPT\u00b9",
        "LPT\u00b2",
        "LPT\u00b3",
    }
)

# Gate 4 placeholder patterns
_ANY_BRACE_TOKEN_RE = re.compile(r"\{([^{}]*)\}")
_VALID_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_VALID_INDEX_RE = re.compile(r"^\d+$")
_DOUBLE_BRACE_RE = re.compile(r"\{\{[^{}]*\}\}")
_PRINTF_PLACEHOLDER_RE = re.compile(r"(?<!%)%(?:\([A-Za-z_][A-Za-z0-9_]*\))?[sdif]")
_SHELL_VAR_RE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")
_ANGLE_PLACEHOLDER_RE = re.compile(r"<<[^<>\n]{1,40}>>|<PLACEHOLDER\b[^>]*>", re.IGNORECASE)
_TODO_MARKER_RE = re.compile(r"\b(?:TODO|TBD|FIXME|XXX)\b")
_MOOD_BRACKET_RE = re.compile(r"\[([A-Za-z0-9_ -]{1,32})\]")

_BASE_RUNTIME_SLOTS: frozenset[str] = frozenset(
    {
        "first_person",
        "second_person",
        "player_callsign",
        "comrade",
        "mission",
        "home",
        # Built-in PersonaBridge 2.0 `_GENERIC_STAT_PATTERNS` keys:
        "sorties_together",
        "came_home_together",
        "their_kills_with_you",
        "your_kills_with_them",
        "you_covered_them",
        "wingmates_lost_together",
        "conversations",
        "completed_sorties",
        "total_kills",
    }
)
_KNOWN_ARCHETYPE_KEYS: frozenset[str] = frozenset(
    {
        "female_hothead",
        "female_steady",
        "female_joker",
        "female_nervous",
        "female_grim",
        "female_polite",
        "female_default_casual",
        "male_hothead",
        "male_steady",
        "male_joker",
        "male_nervous",
        "male_nervous_polite",
        "male_grim",
        "male_default_casual",
        "male_default_polite",
        "neutral_trainee_polite",
        "neutral_active_polite",
        "neutral_default",
    }
)
_DEFAULT_MOOD_TAGS: frozenset[str] = frozenset(
    {"neutral", "happy", "shy", "sad", "annoyed", "surprised", "serious"}
)
_REGEX_KEY_NAMES: frozenset[str] = frozenset(
    {
        "pattern",
        "regex",
        "name_patterns",
        "player_handle_patterns",
        "recent_openings_patterns",
        "system_patterns",
        "forbidden_reply_patterns",
        "first_draft_patterns",
        "no_romance_patterns",
    }
)

# Gate 6 PII / secret / private IP patterns (parity with Tier3PIIScrubber)
_PRIVATE_LAN_IP_RE = re.compile(
    r"\b(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r")\b"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\/\s\"']+", re.IGNORECASE)
_UNIX_USER_PATH_RE = re.compile(r"(?:/home/|/Users/)[^/\s\"']+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
_SAFE_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {"example.com", "example.org", "example.net", "localhost.localdomain", "test.invalid"}
)
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{16,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github_fine_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{24,}\b")),
    ("jwt_token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
    ("pem_private_key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
)

_CORE_FAMILY_SPEC_MAP: dict[str, CoreProfileSpec] = {
    spec.core_family: spec for spec in OFFICIAL_CORE_PROFILES.values()
}


@dataclass
class GateResult:
    gate_id: int
    name: str
    passed: bool
    applicable: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "name": self.name,
            "passed": bool(self.passed),
            "applicable": bool(self.applicable),
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "details": dict(self.details),
        }


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_relative_segments(raw_path: str) -> tuple[list[str] | None, str | None]:
    """Validate a relative path against traversal, NTFS ADS (`:`), control chars, and Win32 device names."""
    if not raw_path or not isinstance(raw_path, str):
        return None, "empty path"
    if any(ord(c) < 32 for c in raw_path):
        return None, "control character in path"
    if ":" in raw_path:
        return None, "colon (drive prefix or NTFS alternate data stream) forbidden in path"
    norm = raw_path.replace("\\", "/")
    if norm.startswith("/"):
        return None, "absolute path rejected"
    parts = [p for p in norm.split("/") if p != ""]
    if not parts:
        return None, "empty path segments"
    for seg in parts:
        if seg in (".", ".."):
            return None, f"path traversal segment {seg!r} rejected"
        if seg.endswith(" ") or seg.endswith("."):
            return None, f"trailing space/dot in path segment {seg!r} rejected"
        stem = seg.split(".", 1)[0].upper()
        if stem in _WIN_RESERVED_DEVICE_NAMES:
            return None, f"Windows reserved device name {seg!r} rejected"
    return parts, None


def _resolve_under_root(root: Path, rel_path: str) -> Path | None:
    """Resolve `rel_path` strictly under `root`; returns `None` on traversal, ADS, or device names."""
    parts, err = _validate_relative_segments(str(rel_path or "").strip())
    if err is not None or not parts:
        return None
    root_res = root.resolve()
    cand = (root_res / Path(*parts)).resolve()
    try:
        cand.relative_to(root_res)
    except ValueError:
        return None
    return cand


def _pre_quarantine_and_extract_zip(
    zip_path: Path, extract_root: Path
) -> tuple[Path | None, list[str], list[str], dict[str, Any]]:
    """Run zero-byte-write pre-extraction quarantine + streaming byte-cap enforcement on `.aimod.zip`."""
    errors: list[str] = []
    warnings: list[str] = []
    meta: dict[str, Any] = {"source_kind": "zip"}

    comp_size = zip_path.stat().st_size
    meta["archive_bytes"] = comp_size
    meta["archive_sha256"] = _sha256_file(zip_path)
    if comp_size > MAX_ZIP_COMPRESSED_BYTES:
        errors.append(
            f"Archive size {comp_size} exceeds {MAX_ZIP_COMPRESSED_BYTES} B safety cap"
        )
        return None, errors, warnings, meta

    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except zipfile.BadZipFile as exc:
        errors.append(f"Corrupt ZIP archive: {exc}")
        return None, errors, warnings, meta

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_MEMBER_COUNT:
            errors.append(
                f"ZIP archive member count {len(infos)} exceeds safety cap {MAX_ZIP_MEMBER_COUNT}"
            )
            return None, errors, warnings, meta

        total_declared = 0
        valid_members: list[tuple[zipfile.ZipInfo, list[str]]] = []

        for info in infos:
            raw_name = info.filename
            if info.is_dir():
                if raw_name.strip("/\\"):
                    _, derr = _validate_relative_segments(raw_name.rstrip("/\\"))
                    if derr is not None:
                        errors.append(f"Zip-Slip/unsafe directory rejected ({derr}): {raw_name!r}")
                continue
            parts, seg_err = _validate_relative_segments(raw_name)
            if seg_err is not None or not parts:
                errors.append(f"Zip-Slip/unsafe path rejected ({seg_err}): {raw_name!r}")
                continue
            # Reject Unix symlinks (mode 0o120000)
            unix_mode = (info.external_attr >> 16) & 0o170000
            if unix_mode == 0o120000:
                errors.append(f"Symlink entry rejected in ZIP: {raw_name!r}")
                continue
            # Skip macOS/Windows archive junk metadata
            if parts[0] == "__MACOSX" or parts[-1] in (".DS_Store", "Thumbs.db"):
                warnings.append(f"Ignored OS archive metadata entry: {raw_name}")
                continue

            if int(info.file_size) < 0:
                errors.append(f"Negative declared file_size in ZIP entry: {raw_name!r}")
                continue
            total_declared += int(info.file_size)
            if total_declared > MAX_ZIP_UNCOMPRESSED_BYTES:
                errors.append(
                    f"Declared uncompressed ZIP payload exceeds {MAX_ZIP_UNCOMPRESSED_BYTES} B limit"
                )
                break

            fname = parts[-1].lower()
            if fname.endswith(("-wal", "-shm", "-journal")):
                errors.append(f"SQLite WAL/SHM sidecar forbidden in archive: {raw_name}")
                continue
            ext = Path(fname).suffix.lower()
            if ext in FORBIDDEN_EXTS:
                errors.append(f"Forbidden executable/script file in archive: {raw_name}")
                continue
            if ext not in ALLOWED_PURE_DATA_EXTS:
                errors.append(f"Non-whitelisted extension {ext!r} in archive: {raw_name}")
                continue
            valid_members.append((info, parts))

        meta["member_count"] = len(valid_members)
        meta["declared_uncompressed_bytes"] = total_declared

        if errors:
            return None, errors, warnings, meta
        if not valid_members:
            errors.append("ZIP archive contains zero valid pure-data files")
            return None, errors, warnings, meta

        # Determine if all files sit under a single top-level directory (e.g. `my.aimod/...`)
        top_dirs = {parts[0] for _, parts in valid_members if len(parts) > 1}
        has_root_files = any(len(parts) == 1 for _, parts in valid_members)
        strip_prefix = len(top_dirs) == 1 and not has_root_files

        out_dir = (extract_root / "unpacked.aimod").resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        actual_written = 0
        for info, parts in valid_members:
            rel_parts = parts[1:] if strip_prefix else parts
            dst = (out_dir / Path(*rel_parts)).resolve()
            try:
                dst.relative_to(out_dir)
            except ValueError:
                errors.append(f"Resolved archive path escapes target root: {info.filename!r}")
                return None, errors, warnings, meta
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, dst.open("wb") as dst_f:
                while True:
                    buf = src_f.read(65536)
                    if not buf:
                        break
                    actual_written += len(buf)
                    if actual_written > MAX_ZIP_UNCOMPRESSED_BYTES:
                        errors.append(
                            f"Actual streamed ZIP bytes ({actual_written}) exceeded "
                            f"{MAX_ZIP_UNCOMPRESSED_BYTES} B ZIP-bomb cap"
                        )
                        meta["uncompressed_bytes"] = actual_written
                        return None, errors, warnings, meta
                    dst_f.write(buf)

        meta["uncompressed_bytes"] = actual_written
        return out_dir, errors, warnings, meta


def _check_gate1_pure_data(mod_dir: Path, *, zip_meta: Mapping[str, Any] | None = None) -> GateResult:
    errors: list[str] = []
    warnings: list[str] = []
    files: list[str] = []

    root = mod_dir.resolve()
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            errors.append(f"Symlink forbidden inside cartridge: {p.relative_to(root).as_posix()}")
            continue
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        _, seg_err = _validate_relative_segments(rel)
        if seg_err is not None:
            errors.append(f"Unsafe relative path ({seg_err}): {rel}")
            continue
        files.append(rel)
        low_name = p.name.lower()
        if low_name.endswith(("-wal", "-shm", "-journal")):
            errors.append(f"SQLite WAL/SHM/journal sidecar forbidden: {rel}")
            continue
        ext = p.suffix.lower()
        if ext in FORBIDDEN_EXTS:
            errors.append(f"Forbidden executable/script extension {ext!r}: {rel}")
            continue
        if ext not in ALLOWED_PURE_DATA_EXTS:
            errors.append(f"Non-whitelisted extension {ext!r}: {rel}")

    if not files:
        errors.append("Cartridge directory is empty")

    if not errors:
        try:
            AimodLoader.verify_pure_data_safety(root)
        except ModSecurityViolationError as exc:
            errors.append(f"Layer-0 pure-data quarantine failed: {exc}")

    details: dict[str, Any] = {"file_count": len(files), "files": files}
    if zip_meta:
        details.update(zip_meta)
    return GateResult(
        gate_id=1,
        name="pure_data_quarantine",
        passed=len(errors) == 0,
        applicable=True,
        errors=errors,
        warnings=warnings,
        details=details,
    )


def _check_gate2_egm_abi(mod_dir: Path, manifest: Mapping[str, Any] | None) -> GateResult:
    errors: list[str] = []
    warnings: list[str] = []
    root = mod_dir.resolve()

    egm_paths: list[Path] = []
    seen_resolved: set[Path] = set()

    comps = manifest.get("components") if isinstance(manifest, Mapping) and isinstance(manifest.get("components"), Mapping) else {}
    l1_decl = comps.get("l1_engram")
    if isinstance(l1_decl, Mapping) and l1_decl.get("path"):
        resolved = _resolve_under_root(root, str(l1_decl["path"]))
        if resolved is None:
            errors.append(f"manifest.components.l1_engram.path unsafe or escapes root: {l1_decl['path']!r}")
        elif not resolved.is_file():
            errors.append(f"Declared l1_engram file missing: {l1_decl['path']!r}")
        else:
            egm_paths.append(resolved)
            seen_resolved.add(resolved)
    elif isinstance(l1_decl, str) and l1_decl.strip():
        resolved = _resolve_under_root(root, l1_decl)
        if resolved is None or not resolved.is_file():
            errors.append(f"Declared l1_engram file missing or invalid: {l1_decl!r}")
        else:
            egm_paths.append(resolved)
            seen_resolved.add(resolved)

    for p in sorted(root.rglob("*.egm")):
        rp = p.resolve()
        if rp not in seen_resolved:
            egm_paths.append(rp)
            seen_resolved.add(rp)

    vec_paths = sorted(p.resolve() for p in root.rglob("*.vec"))
    act_decl = manifest.get("activation") if isinstance(manifest, Mapping) and isinstance(manifest.get("activation"), Mapping) else {}
    if isinstance(act_decl, Mapping) and act_decl.get("trigger_vec"):
        tvec = _resolve_under_root(root, str(act_decl["trigger_vec"]))
        if tvec is None or not tvec.is_file():
            errors.append(f"Declared activation.trigger_vec missing or unsafe: {act_decl['trigger_vec']!r}")
        elif tvec not in vec_paths:
            vec_paths.append(tvec)

    if not egm_paths and not vec_paths and not errors:
        return GateResult(
            gate_id=2,
            name="egm_binary_abi",
            passed=True,
            applicable=False,
            details={"reason": "no_egm_or_vec_present"},
        )

    egm_summaries: list[dict[str, Any]] = []
    for egm_p in egm_paths:
        rel = egm_p.relative_to(root).as_posix()
        raw = egm_p.read_bytes()
        fsize = len(raw)
        if fsize < HEADER_SIZE:
            errors.append(f"{rel}: file smaller than 64B EGM1 header ({fsize} B)")
            continue
        magic, abi_ver, d_eng, num_heads, quant_type, hook_mask, num_slots, domain_sig, hash_algo = HEADER_STRUCT.unpack_from(raw, 0)
        if magic != b"EGM1":
            errors.append(f"{rel}: invalid magic {magic!r} (expected b'EGM1')")
            continue
        if abi_ver != 1:
            errors.append(f"{rel}: unsupported abi_version={abi_ver} (expected 1)")
        if d_eng != D_ENGRAM:
            errors.append(f"{rel}: invalid d_engram={d_eng} (expected {D_ENGRAM})")
        if num_heads < 1:
            errors.append(f"{rel}: invalid num_heads={num_heads}")
        if quant_type != 1:
            errors.append(f"{rel}: unsupported quant_type={quant_type} (expected 1)")
        if hash_algo not in (1, 2):
            errors.append(f"{rel}: unsupported hash_algo={hash_algo} (expected 1 or 2)")
        if num_slots < 1:
            errors.append(f"{rel}: num_slots must be >= 1 (got {num_slots})")

        expected_size = HEADER_SIZE + int(num_slots) * SLOT_SIZE
        if fsize != expected_size:
            errors.append(
                f"{rel}: size mismatch {fsize} B != 64 + {num_slots} * 264 ({expected_size} B)"
            )
            continue

        populated = 0
        bad_slots = 0
        for s_idx in range(int(num_slots)):
            off = HEADER_SIZE + s_idx * SLOT_SIZE
            unpacked = SLOT_STRUCT.unpack_from(raw, off)
            vtag = unpacked[0]
            if vtag == 0:
                continue
            populated += 1
            scale = float(unpacked[1])
            salience = float(unpacked[2])
            if (not math.isfinite(scale)) or scale <= 0.0 or (not math.isfinite(salience)) or salience < 0.0:
                bad_slots += 1
        if bad_slots > 0:
            errors.append(f"{rel}: {bad_slots} populated slot(s) have non-finite or invalid scale/salience")

        egm_summaries.append(
            {
                "path": rel,
                "abi_version": int(abi_ver),
                "d_engram": int(d_eng),
                "num_slots": int(num_slots),
                "populated_slots": populated,
                "hash_algo": int(hash_algo),
                "file_bytes": fsize,
            }
        )

    vec_summaries: list[dict[str, Any]] = []
    for vp in vec_paths:
        rel = vp.relative_to(root).as_posix()
        vb = vp.read_bytes()
        if len(vb) != 258:
            errors.append(f"{rel}: trigger vector must be 258 bytes (got {len(vb)})")
            continue
        scale = float(struct.unpack_from("<e", vb, 0)[0])
        if not math.isfinite(scale) or scale < 0.0:
            errors.append(f"{rel}: invalid fp16 scale={scale}")
        vec_summaries.append({"path": rel, "bytes": len(vb), "scale": round(scale, 6)})

    return GateResult(
        gate_id=2,
        name="egm_binary_abi",
        passed=len(errors) == 0,
        applicable=True,
        errors=errors,
        warnings=warnings,
        details={"egm_files": egm_summaries, "vec_files": vec_summaries},
    )


def _validate_regex(pattern: Any, ctx: str, errors: list[str]) -> re.Pattern[str] | None:
    if not isinstance(pattern, str) or not pattern:
        errors.append(f"{ctx}: regex pattern must be a non-empty string")
        return None
    try:
        return re.compile(pattern)
    except re.error as exc:
        errors.append(f"{ctx}: invalid regex {pattern!r}: {exc}")
        return None


def _validate_route_marker_node(node: Any, ctx: str, errors: list[str]) -> None:
    if isinstance(node, str):
        return
    if isinstance(node, list):
        for i, item in enumerate(node):
            _validate_route_marker_node(item, f"{ctx}[{i}]", errors)
        return
    if isinstance(node, Mapping):
        for k, v in node.items():
            if k not in ("all_of", "any_of"):
                errors.append(f"{ctx}: unsupported route_markers key {k!r}")
            elif not isinstance(v, list):
                errors.append(f"{ctx}.{k}: must be a list")
            else:
                for i, sub in enumerate(v):
                    _validate_route_marker_node(sub, f"{ctx}.{k}[{i}]", errors)
        return
    errors.append(f"{ctx}: unsupported route_markers node type {type(node).__name__}")


def _resolve_component_path(
    root: Path,
    manifest: Mapping[str, Any],
    comp_key: str,
    fallback_candidates: Iterable[str],
) -> tuple[Path | None, str | None]:
    """Resolve optional component file path; returns `(path, traversal_error)`."""
    comps = manifest.get("components") if isinstance(manifest.get("components"), Mapping) else {}
    decl = comps.get(comp_key)
    rel: str | None = None
    if isinstance(decl, Mapping) and decl.get("path"):
        rel = str(decl["path"])
    elif isinstance(decl, str) and decl.strip():
        rel = decl.strip()

    if rel is not None:
        resolved = _resolve_under_root(root, rel)
        if resolved is None:
            return None, f"components.{comp_key} path unsafe or escapes root: {rel!r}"
        if not resolved.is_file():
            return None, f"Declared components.{comp_key} file missing: {rel!r}"
        return resolved, None

    for cand in fallback_candidates:
        resolved = _resolve_under_root(root, cand)
        if resolved is not None and resolved.is_file():
            return resolved, None
    return None, None


def _check_gate3_json_schema(
    mod_dir: Path,
) -> tuple[GateResult, dict[str, Any]]:
    """Validate all JSON files & component schemas; also returns loaded parsed objects."""
    errors: list[str] = []
    warnings: list[str] = []
    root = mod_dir.resolve()
    parsed_ctx: dict[str, Any] = {
        "manifest": None,
        "persona_rules": None,
        "utterance_bridge": None,
        "dialogue_bank": None,
        "roster_cards": None,
        "all_json": {},
    }

    for jp in sorted(root.rglob("*.json")):
        rel = jp.relative_to(root).as_posix()
        try:
            obj = json.loads(jp.read_text(encoding="utf-8"))
            parsed_ctx["all_json"][rel] = obj
        except Exception as exc:
            errors.append(f"{rel}: invalid JSON ({exc})")

    # 1. manifest.json (mandatory)
    manifest_obj = parsed_ctx["all_json"].get("manifest.json")
    if manifest_obj is None:
        errors.append("Missing required manifest.json at cartridge root")
        return (
            GateResult(3, "json_schema_integrity", False, True, errors, warnings, {}),
            parsed_ctx,
        )
    if not isinstance(manifest_obj, dict):
        errors.append("manifest.json must be a JSON object")
        return (
            GateResult(3, "json_schema_integrity", False, True, errors, warnings, {}),
            parsed_ctx,
        )
    parsed_ctx["manifest"] = manifest_obj

    mod_id = str(manifest_obj.get("mod_id") or "").strip()
    if not mod_id:
        errors.append("manifest.json missing required 'mod_id'")
    elif not _MOD_ID_RE.match(mod_id) or ".." in mod_id:
        errors.append(f"manifest.json invalid 'mod_id': {mod_id!r}")

    # Stage-36 v1.0 Schema & Forward-Tolerance validation (accepts 0.1..0.3, 1.0, and 1.<minor>)
    manifest_v1_res = validate_aimod_manifest_v1(manifest_obj)
    for err_msg in manifest_v1_res.errors:
        if err_msg not in errors:
            errors.append(err_msg)
    for warn_msg in manifest_v1_res.warnings:
        if warn_msg not in warnings:
            warnings.append(warn_msg)

    mod_kind = str(
        manifest_obj.get("mod_kind")
        or (
            manifest_obj.get("conversation_meta", {}).get("mod_kind")
            if isinstance(manifest_obj.get("conversation_meta"), Mapping)
            else ""
        )
        or "knowledge"
    ).strip().lower()

    comps = manifest_obj.get("components")
    if comps is not None and not isinstance(comps, dict):
        errors.append("manifest.json 'components' must be a JSON object")
        comps = {}
    elif comps is None:
        comps = {}

    # Verify ALL component path references stay within cartridge root and avoid ADS/traversal
    for ckey, cval in comps.items():
        cpath: str | None = None
        if isinstance(cval, str):
            cpath = cval
        elif isinstance(cval, Mapping) and cval.get("path"):
            cpath = str(cval["path"])
        if cpath:
            res = _resolve_under_root(root, cpath)
            if res is None:
                errors.append(f"manifest.components.{ckey} path unsafe or escapes root: {cpath!r}")
            elif ckey not in ("sidecar_lora", "persona_cvec") and not res.exists():
                errors.append(f"manifest.components.{ckey} target not found: {cpath!r}")
        if ckey in ("sidecar_lora", "persona_cvec") and isinstance(cval, Mapping):
            peft_fn = cval.get("peft_filename")
            if peft_fn and _resolve_under_root(root, str(peft_fn)) is None:
                errors.append(f"manifest.components.{ckey}.peft_filename unsafe: {peft_fn!r}")

    # 2. persona_rules.json
    pr_path, pr_err = _resolve_component_path(
        root, manifest_obj, "persona_rules", ("persona_rules.json", "config/persona_rules.json", "data/persona_rules.json")
    )
    if pr_err:
        errors.append(pr_err)
    elif pr_path is not None:
        pr_rel = pr_path.relative_to(root).as_posix()
        if pr_rel != "persona_rules.json":
            warnings.append(
                f"persona_rules located at {pr_rel!r}; placing at root 'persona_rules.json' is recommended for mtime caching"
            )
        pr = parsed_ctx["all_json"].get(pr_rel)
        if not isinstance(pr, dict):
            errors.append(f"{pr_rel} must be a JSON object")
        else:
            parsed_ctx["persona_rules"] = pr
            rp_pol = pr.get("romance_policy")
            if rp_pol is not None and rp_pol not in ("standard", "proactive_intimate"):
                errors.append(f"{pr_rel}: invalid romance_policy {rp_pol!r}")
            mt_mode = pr.get("mood_tag_mode")
            if mt_mode is not None and mt_mode not in ("auto", "always", "off"):
                errors.append(f"{pr_rel}: invalid mood_tag_mode {mt_mode!r}")

            for list_key in (
                "mood_tags",
                "domain_focus_keywords",
                "mechanics_meta_keywords",
                "romance_focus_keywords",
                "contextual_bypass_signals",
            ):
                if list_key in pr and not isinstance(pr[list_key], list):
                    errors.append(f"{pr_rel}.{list_key} must be a list")

            overrides = pr.get("character_overrides")
            if overrides is not None:
                if not isinstance(overrides, dict):
                    errors.append(f"{pr_rel}.character_overrides must be an object")
                else:
                    for cid, cov in overrides.items():
                        if not isinstance(cov, dict):
                            errors.append(f"{pr_rel}.character_overrides.{cid} must be an object")
                            continue
                        g = cov.get("gender")
                        if g is not None and g not in ("female", "male", "neutral"):
                            errors.append(f"{pr_rel}.character_overrides.{cid}.gender invalid: {g!r}")
                        reg = cov.get("speech_register")
                        if reg is not None and reg not in ("casual", "polite", ""):
                            errors.append(
                                f"{pr_rel}.character_overrides.{cid}.speech_register invalid: {reg!r}"
                            )

            for idx, pat in enumerate(pr.get("name_patterns") or []):
                _validate_regex(pat, f"{pr_rel}.name_patterns[{idx}]", errors)
            for idx, entry in enumerate(pr.get("role_lexicon") or []):
                if isinstance(entry, Mapping):
                    _validate_regex(entry.get("pattern"), f"{pr_rel}.role_lexicon[{idx}].pattern", errors)

            rm = pr.get("route_markers")
            if isinstance(rm, Mapping):
                for rk, rv in rm.items():
                    _validate_route_marker_node(rv, f"{pr_rel}.route_markers.{rk}", errors)

            ce = pr.get("context_extractors")
            if isinstance(ce, Mapping):
                for idx, pat in enumerate(ce.get("player_handle_patterns") or []):
                    _validate_regex(pat, f"{pr_rel}.context_extractors.player_handle_patterns[{idx}]", errors)
                for sec in ("world_state_rules", "mood_patterns", "trait_patterns"):
                    for idx, item in enumerate(ce.get(sec) or []):
                        if not isinstance(item, Mapping):
                            errors.append(f"{pr_rel}.context_extractors.{sec}[{idx}] must be an object")
                            continue
                        _validate_regex(item.get("pattern"), f"{pr_rel}.context_extractors.{sec}[{idx}].pattern", errors)
                        if not isinstance(item.get("label_ja"), str):
                            errors.append(f"{pr_rel}.context_extractors.{sec}[{idx}].label_ja must be a string")
                for idx, sp in enumerate(ce.get("stat_patterns") or []):
                    if not isinstance(sp, Mapping):
                        errors.append(f"{pr_rel}.context_extractors.stat_patterns[{idx}] must be an object")
                        continue
                    skey = str(sp.get("key") or "").strip()
                    if not _VALID_IDENT_RE.match(skey):
                        errors.append(f"{pr_rel}.context_extractors.stat_patterns[{idx}].key invalid: {skey!r}")
                    compiled = _validate_regex(
                        sp.get("pattern"), f"{pr_rel}.context_extractors.stat_patterns[{idx}].pattern", errors
                    )
                    if compiled is not None and compiled.groups < 1:
                        errors.append(
                            f"{pr_rel}.context_extractors.stat_patterns[{idx}].pattern must have >=1 capture group"
                        )
                for idx, pat in enumerate(ce.get("recent_openings_patterns") or []):
                    _validate_regex(pat, f"{pr_rel}.context_extractors.recent_openings_patterns[{idx}]", errors)

            all_locks: list[Any] = []
            if isinstance(pr.get("story_locks"), list):
                all_locks.extend(pr["story_locks"])
            if isinstance(ce, Mapping) and isinstance(ce.get("story_locks"), list):
                all_locks.extend(ce["story_locks"])
            for idx, sl in enumerate(all_locks):
                if not isinstance(sl, Mapping):
                    errors.append(f"{pr_rel}.story_locks[{idx}] must be an object")
                    continue
                if not str(sl.get("lock_id") or "").strip():
                    errors.append(f"{pr_rel}.story_locks[{idx}] missing required 'lock_id'")
                for pi, pat in enumerate(sl.get("system_patterns") or []):
                    _validate_regex(pat, f"{pr_rel}.story_locks[{idx}].system_patterns[{pi}]", errors)
                for pi, pat in enumerate(sl.get("forbidden_reply_patterns") or []):
                    _validate_regex(pat, f"{pr_rel}.story_locks[{idx}].forbidden_reply_patterns[{pi}]", errors)

    # 3. utterance_bridge.json
    ub_path, ub_err = _resolve_component_path(
        root, manifest_obj, "utterance_bridge", ("utterance_bridge.json", "data/utterance_bridge.json")
    )
    if ub_err:
        errors.append(ub_err)
    elif ub_path is not None:
        ub_rel = ub_path.relative_to(root).as_posix()
        ub = parsed_ctx["all_json"].get(ub_rel)
        if not isinstance(ub, dict):
            errors.append(f"{ub_rel} must be a JSON object")
        else:
            parsed_ctx["utterance_bridge"] = ub
            for sec_name in ("player_utterances", "npc_greetings"):
                sec = ub.get(sec_name)
                if sec is None:
                    continue
                if not isinstance(sec, Mapping):
                    errors.append(f"{ub_rel}.{sec_name} must be an object")
                    continue
                exact = sec.get("exact")
                if exact is not None:
                    if not isinstance(exact, Mapping):
                        errors.append(f"{ub_rel}.{sec_name}.exact must be an object")
                    else:
                        for ek, ev in exact.items():
                            if isinstance(ev, Mapping):
                                if not (str(ev.get("ja") or "").strip() or str(ev.get("target") or "").strip()):
                                    errors.append(f"{ub_rel}.{sec_name}.exact[{ek!r}] missing 'ja'/'target'")
                            elif not isinstance(ev, str) or not ev.strip():
                                errors.append(f"{ub_rel}.{sec_name}.exact[{ek!r}] must be non-empty string or object")
                tmpls = sec.get("templates")
                if tmpls is not None:
                    if not isinstance(tmpls, list):
                        errors.append(f"{ub_rel}.{sec_name}.templates must be a list")
                    else:
                        for idx, tm in enumerate(tmpls):
                            if not isinstance(tm, Mapping):
                                errors.append(f"{ub_rel}.{sec_name}.templates[{idx}] must be an object")
                                continue
                            _validate_regex(tm.get("regex"), f"{ub_rel}.{sec_name}.templates[{idx}].regex", errors)
                            ja_t = tm.get("ja_template") if tm.get("ja_template") is not None else tm.get("ja")
                            if not isinstance(ja_t, str) or not ja_t.strip():
                                errors.append(f"{ub_rel}.{sec_name}.templates[{idx}] missing 'ja_template'/'ja'")

    # 4. dialogue_bank.json
    db_path, db_err = _resolve_component_path(
        root, manifest_obj, "dialogue_bank", ("dialogue_bank.json", "data/dialogue_bank.json")
    )
    if db_err:
        errors.append(db_err)
    elif db_path is not None:
        db_rel = db_path.relative_to(root).as_posix()
        dbj = parsed_ctx["all_json"].get(db_rel)
        if not isinstance(dbj, dict):
            errors.append(f"{db_rel} must be a JSON object")
        else:
            parsed_ctx["dialogue_bank"] = dbj
            dmode = dbj.get("default_mode", "auto")
            if dmode not in ("auto", "hybrid_bank_first", "anchor_only", "off"):
                errors.append(f"{db_rel}.default_mode invalid: {dmode!r}")
            t_trigs = dbj.get("topic_triggers")
            if t_trigs is not None:
                if not isinstance(t_trigs, Mapping):
                    errors.append(f"{db_rel}.topic_triggers must be an object")
                else:
                    for tid, trig in t_trigs.items():
                        if not isinstance(trig, Mapping):
                            errors.append(f"{db_rel}.topic_triggers.{tid} must be an object")
                            continue
                        if "priority" in trig and not _is_strict_int(trig["priority"]):
                            errors.append(f"{db_rel}.topic_triggers.{tid}.priority must be int (not bool)")
                        if "min_ngram_sim" in trig:
                            if isinstance(trig["min_ngram_sim"], bool):
                                errors.append(f"{db_rel}.topic_triggers.{tid}.min_ngram_sim must be numeric (not bool)")
                            else:
                                try:
                                    sim = float(trig["min_ngram_sim"])
                                    if not (0.0 <= sim <= 1.0):
                                        errors.append(
                                            f"{db_rel}.topic_triggers.{tid}.min_ngram_sim out of [0,1]: {sim}"
                                        )
                                except (TypeError, ValueError):
                                    errors.append(f"{db_rel}.topic_triggers.{tid}.min_ngram_sim must be numeric")
            entries = dbj.get("entries")
            if entries is not None:
                if not isinstance(entries, list):
                    errors.append(f"{db_rel}.entries must be a list")
                else:
                    for idx, ent in enumerate(entries):
                        if not isinstance(ent, Mapping):
                            errors.append(f"{db_rel}.entries[{idx}] must be an object")
                            continue
                        if not str(ent.get("topic_id") or "").strip():
                            errors.append(f"{db_rel}.entries[{idx}] missing required 'topic_id'")
                        if not str(ent.get("text") or "").strip():
                            errors.append(f"{db_rel}.entries[{idx}] missing required 'text'")

                        raw_imin = ent.get("intimacy_min", 0)
                        raw_imax = ent.get("intimacy_max", 3)
                        if not _is_strict_int(raw_imin) or not _is_strict_int(raw_imax):
                            errors.append(
                                f"{db_rel}.entries[{idx}] intimacy_min/intimacy_max must be integers "
                                f"(got {raw_imin!r}, {raw_imax!r})"
                            )
                        elif int(raw_imin) > int(raw_imax):
                            errors.append(
                                f"{db_rel}.entries[{idx}] intimacy_min ({raw_imin}) > intimacy_max ({raw_imax})"
                            )

                        raw_cids = ent.get("character_ids", [])
                        raw_archs = ent.get("archetypes", [])
                        if not isinstance(raw_cids, list) or any(not isinstance(x, str) for x in raw_cids):
                            errors.append(f"{db_rel}.entries[{idx}].character_ids must be a list of strings")
                            raw_cids = []
                        if not isinstance(raw_archs, list) or any(not isinstance(x, str) for x in raw_archs):
                            errors.append(f"{db_rel}.entries[{idx}].archetypes must be a list of strings")
                            raw_archs = []
                        if not raw_cids and not raw_archs:
                            warnings.append(
                                f"{db_rel}.entries[{idx}] has neither character_ids nor archetypes (unreachable line)"
                            )
                        for ak in raw_archs:
                            if ak and ak.lower() not in _KNOWN_ARCHETYPE_KEYS:
                                warnings.append(
                                    f"{db_rel}.entries[{idx}] archetype {ak!r} is not a standard DialogueBank archetype key"
                                )

    # 5. model_roster (`roster_cards.json`)
    rc_path, rc_err = _resolve_component_path(
        root, manifest_obj, "roster_cards", ("roster_cards.json",)
    )
    if rc_err:
        errors.append(rc_err)
    elif rc_path is not None:
        rc_rel = rc_path.relative_to(root).as_posix()
        rc_obj = parsed_ctx["all_json"].get(rc_rel)
        raw_cards: Any = None
        if isinstance(rc_obj, list):
            raw_cards = rc_obj
        elif isinstance(rc_obj, Mapping):
            raw_cards = rc_obj.get("cards", rc_obj.get("workers"))
        if not isinstance(raw_cards, list):
            errors.append(f"{rc_rel} must be a list of worker cards or dict with 'cards'/'workers'")
        else:
            parsed_ctx["roster_cards"] = raw_cards
            for idx, card in enumerate(raw_cards):
                if not isinstance(card, Mapping):
                    errors.append(f"{rc_rel}[{idx}] must be an object")
                    continue
                try:
                    c_obj = AgentCapabilityCard.from_dict(dict(card))
                    if c_obj.tier not in (1, 2, 3):
                        errors.append(f"{rc_rel}[{idx}] invalid tier={c_obj.tier} (expected 1, 2, or 3)")
                except Exception as exc:
                    errors.append(f"{rc_rel}[{idx}] invalid AgentCapabilityCard: {exc}")
    elif mod_kind == "model_roster":
        errors.append("mod_kind='model_roster' requires roster_cards.json")

    # 6. adapters/*/adapter_config.json & voice_contract.json
    adapters_dir = root / "adapters"
    if adapters_dir.is_dir():
        for fam_dir in sorted(p for p in adapters_dir.iterdir() if p.is_dir()):
            ac_p = fam_dir / "adapter_config.json"
            if ac_p.is_file():
                ac = parsed_ctx["all_json"].get(ac_p.relative_to(root).as_posix())
                if not isinstance(ac, Mapping):
                    errors.append(f"{ac_p.relative_to(root).as_posix()} must be an object")
                else:
                    if not _is_strict_int(ac.get("r")) or int(ac["r"]) <= 0:
                        errors.append(f"{ac_p.relative_to(root).as_posix()}: 'r' must be positive int")
                    if not isinstance(ac.get("target_modules"), list) or not ac["target_modules"]:
                        errors.append(f"{ac_p.relative_to(root).as_posix()}: 'target_modules' must be non-empty list")
            vc_p = fam_dir / "voice_contract.json"
            if vc_p.is_file():
                vc = parsed_ctx["all_json"].get(vc_p.relative_to(root).as_posix())
                if not isinstance(vc, Mapping):
                    errors.append(f"{vc_p.relative_to(root).as_posix()} must be an object")
                else:
                    srole = vc.get("slot_role")
                    if srole is not None and srole not in ("base_lang", "domain"):
                        errors.append(f"{vc_p.relative_to(root).as_posix()}: invalid slot_role {srole!r}")

    return (
        GateResult(
            gate_id=3,
            name="json_schema_integrity",
            passed=len(errors) == 0,
            applicable=True,
            errors=errors,
            warnings=warnings,
            details={
                "mod_id": mod_id,
                "mod_kind": mod_kind,
                "manifest_version": manifest_v1_res.details.get("manifest_version", "0.1"),
                "engram_abi": manifest_v1_res.details.get("engram_abi", "0.1"),
                "forward_tolerant_minor": bool(manifest_v1_res.details.get("forward_tolerant_minor", False)),
                "unknown_optional_keys_ignored": list(
                    manifest_v1_res.details.get("unknown_optional_keys_ignored") or []
                ),
                "json_file_count": len(parsed_ctx["all_json"]),
            },
        ),
        parsed_ctx,
    )


def _has_unbalanced_braces(text: str) -> bool:
    depth = 0
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return True
    return depth != 0


def _collect_allowed_dialogue_slots(parsed_ctx: Mapping[str, Any]) -> tuple[set[str], set[str]]:
    """Collect valid runtime slots and mood tags from `persona_rules` / `dialogue_bank`."""
    allowed_slots = set(_BASE_RUNTIME_SLOTS)
    allowed_moods = set(_DEFAULT_MOOD_TAGS)

    pr = parsed_ctx.get("persona_rules")
    if isinstance(pr, Mapping):
        for mt in pr.get("mood_tags") or []:
            s = str(mt).strip()
            if s:
                allowed_moods.add(s)
        ce = pr.get("context_extractors")
        if isinstance(ce, Mapping):
            for sp in ce.get("stat_patterns") or []:
                if isinstance(sp, Mapping) and sp.get("key"):
                    allowed_slots.add(str(sp["key"]).strip())

    dbj = parsed_ctx.get("dialogue_bank")
    if isinstance(dbj, Mapping):
        utm = dbj.get("utterance_topic_map")
        if isinstance(utm, Mapping):
            for v in utm.values():
                if isinstance(v, Mapping) and v.get("arg0_slot"):
                    for part in re.split(r"[|,]+", str(v["arg0_slot"])):
                        p = part.strip()
                        if p:
                            allowed_slots.add(p)

    return allowed_slots, allowed_moods


def _scan_generic_placeholders(text: str, ctx: str, errors: list[str]) -> None:
    if _DOUBLE_BRACE_RE.search(text):
        errors.append(f"{ctx}: unexpanded double-brace placeholder detected")
    if _SHELL_VAR_RE.search(text):
        errors.append(f"{ctx}: unexpanded ${{...}} placeholder detected")
    if _ANGLE_PLACEHOLDER_RE.search(text):
        errors.append(f"{ctx}: unexpanded <<...>>/<PLACEHOLDER> marker detected")
    if _TODO_MARKER_RE.search(text):
        errors.append(f"{ctx}: unresolved TODO/TBD/FIXME/XXX marker detected")


def _walk_json_strings(
    obj: Any,
    prefix: str,
    fn: Any,
    *,
    skip_keys: frozenset[str] = frozenset(),
) -> None:
    if isinstance(obj, str):
        fn(prefix, obj)
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if str(k) in skip_keys:
                continue
            _walk_json_strings(v, f"{prefix}.{k}", fn, skip_keys=skip_keys)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _walk_json_strings(v, f"{prefix}[{i}]", fn, skip_keys=skip_keys)


def _check_gate4_placeholders(mod_dir: Path, parsed_ctx: Mapping[str, Any]) -> GateResult:
    errors: list[str] = []
    warnings: list[str] = []
    allowed_slots, allowed_moods = _collect_allowed_dialogue_slots(parsed_ctx)

    # 1. dialogue_bank.json strict slot & mood tag audit
    dbj = parsed_ctx.get("dialogue_bank")
    if isinstance(dbj, Mapping):
        for idx, ent in enumerate(dbj.get("entries") or []):
            if not isinstance(ent, Mapping):
                continue
            txt = str(ent.get("text") or "")
            ctx = f"dialogue_bank.entries[{idx}]"
            _scan_generic_placeholders(txt, ctx, errors)
            if _PRINTF_PLACEHOLDER_RE.search(txt):
                errors.append(f"{ctx}: unexpanded printf placeholder (%s/%d) in dialogue text")
            if _has_unbalanced_braces(txt):
                errors.append(f"{ctx}: unbalanced braces '{{' / '}}' in dialogue text")
            else:
                for m in _ANY_BRACE_TOKEN_RE.finditer(txt):
                    token = m.group(1)
                    if not token:
                        errors.append(f"{ctx}: empty brace placeholder '{{}}' forbidden in dialogue_bank")
                    elif not _VALID_IDENT_RE.match(token):
                        errors.append(f"{ctx}: invalid placeholder '{{{token}}}' forbidden in dialogue_bank")
                    elif token not in allowed_slots:
                        errors.append(
                            f"{ctx}: unknown unexpanded runtime slot '{{{token}}}' "
                            f"(not in allowed runtime/stat slots)"
                        )
            for m in _MOOD_BRACKET_RE.finditer(txt):
                tag = m.group(1).strip()
                if tag not in allowed_moods and tag.lower() not in allowed_moods:
                    errors.append(f"{ctx}: unapproved bracket tag '[{tag}]' (not in mood_tags)")

        # `fallback_contextual` lines are NEVER template-expanded at runtime -> zero `{...}` permitted
        fb = dbj.get("fallback_contextual")
        if isinstance(fb, Mapping):
            for fkey, lines in fb.items():
                if not isinstance(lines, list):
                    continue
                for li, line in enumerate(lines):
                    s = str(line or "")
                    ctx = f"dialogue_bank.fallback_contextual.{fkey}[{li}]"
                    _scan_generic_placeholders(s, ctx, errors)
                    if "{" in s or "}" in s:
                        errors.append(f"{ctx}: braces '{{'/'}}' forbidden in fallback_contextual (never expanded)")
                    if _PRINTF_PLACEHOLDER_RE.search(s):
                        errors.append(f"{ctx}: printf placeholder forbidden in fallback_contextual")

    # 2. utterance_bridge.json template capture parity
    ub = parsed_ctx.get("utterance_bridge")
    if isinstance(ub, Mapping):
        for sec_name in ("player_utterances", "npc_greetings"):
            sec = ub.get(sec_name)
            if not isinstance(sec, Mapping):
                continue
            exact = sec.get("exact")
            if isinstance(exact, Mapping):
                for ek, ev in exact.items():
                    ja_v = ev if isinstance(ev, str) else (ev.get("ja") or ev.get("target") or "" if isinstance(ev, Mapping) else "")
                    if isinstance(ja_v, str):
                        ctx = f"utterance_bridge.{sec_name}.exact[{ek!r}]"
                        _scan_generic_placeholders(ja_v, ctx, errors)
                        if "{" in ja_v or "}" in ja_v:
                            errors.append(f"{ctx}: unexpanded brace in exact translation")
            for idx, tm in enumerate(sec.get("templates") or []):
                if not isinstance(tm, Mapping):
                    continue
                ctx = f"utterance_bridge.{sec_name}.templates[{idx}]"
                pat = str(tm.get("regex") or "")
                ja_t = str(tm.get("ja_template") if tm.get("ja_template") is not None else (tm.get("ja") or ""))
                _scan_generic_placeholders(ja_t, ctx, errors)
                try:
                    compiled = re.compile(pat)
                except re.error:
                    continue
                named_groups = set(compiled.groupindex.keys())
                if _has_unbalanced_braces(ja_t):
                    errors.append(f"{ctx}: unbalanced braces in ja_template")
                else:
                    for m in _ANY_BRACE_TOKEN_RE.finditer(ja_t):
                        g = m.group(1)
                        if not g or not _VALID_IDENT_RE.match(g) or g not in named_groups:
                            errors.append(
                                f"{ctx}: template slot '{{{g}}}' not captured by regex named groups {sorted(named_groups)}"
                            )
                if _PRINTF_PLACEHOLDER_RE.search(ja_t) and "arg0" not in named_groups:
                    errors.append(f"{ctx}: '%s' in ja_template without '(?P<arg0>...)' capture group")

    # 3. persona_rules.json `context_extractors` capture group parity + non-regex placeholder scan
    pr = parsed_ctx.get("persona_rules")
    if isinstance(pr, Mapping):
        ce = pr.get("context_extractors")
        if isinstance(ce, Mapping):
            for sec in ("world_state_rules", "mood_patterns", "trait_patterns"):
                for idx, item in enumerate(ce.get(sec) or []):
                    if not isinstance(item, Mapping):
                        continue
                    pat = str(item.get("pattern") or "")
                    lbl = str(item.get("label_ja") or "")
                    ctx = f"persona_rules.context_extractors.{sec}[{idx}]"
                    _scan_generic_placeholders(lbl, ctx, errors)
                    try:
                        compiled = re.compile(pat)
                    except re.error:
                        continue
                    if _has_unbalanced_braces(lbl):
                        errors.append(f"{ctx}: unbalanced braces in label_ja")
                    else:
                        for m in _ANY_BRACE_TOKEN_RE.finditer(lbl):
                            tok = m.group(1)
                            if _VALID_INDEX_RE.match(tok):
                                g_idx = int(tok)
                                if g_idx >= compiled.groups:
                                    errors.append(
                                        f"{ctx}: '{{{g_idx}}}' exceeds capture group count ({compiled.groups})"
                                    )
                            else:
                                errors.append(
                                    f"{ctx}: slot '{{{tok}}}' unsupported in context_extractors.label_ja"
                                )
        _walk_json_strings(
            pr,
            "persona_rules.json",
            lambda path_ctx, s: _scan_generic_placeholders(s, path_ctx, errors),
            skip_keys=_REGEX_KEY_NAMES,
        )

    # 4. Generic placeholder scan on remaining JSON files & L2 DB text cells
    for rel, obj in (parsed_ctx.get("all_json") or {}).items():
        if rel in ("dialogue_bank.json", "utterance_bridge.json", "persona_rules.json"):
            continue
        _walk_json_strings(
            obj,
            rel,
            lambda path_ctx, s: _scan_generic_placeholders(s, path_ctx, errors),
        )

    for db_p in _discover_l2_dbs(mod_dir, parsed_ctx.get("manifest")):
        rel = db_p.relative_to(mod_dir.resolve()).as_posix()
        for ctx_label, txt in _iter_db_text_cells(db_p, rel):
            _scan_generic_placeholders(txt, ctx_label, errors)

    return GateResult(
        gate_id=4,
        name="placeholder_hygiene",
        passed=len(errors) == 0,
        applicable=True,
        errors=errors[:30],
        warnings=warnings,
        details={
            "allowed_runtime_slot_count": len(allowed_slots),
            "total_violations": len(errors),
        },
    )


def _discover_l2_dbs(mod_dir: Path, manifest: Mapping[str, Any] | None) -> list[Path]:
    root = mod_dir.resolve()
    dbs: list[Path] = []
    seen: set[Path] = set()
    if isinstance(manifest, Mapping):
        comps = manifest.get("components")
        if isinstance(comps, Mapping):
            l2 = comps.get("l2_search")
            rel = l2.get("path") if isinstance(l2, Mapping) else (l2 if isinstance(l2, str) else None)
            if rel:
                res = _resolve_under_root(root, str(rel))
                if res is not None and res.is_file():
                    dbs.append(res)
                    seen.add(res)
    for ext in ("*.db", "*.sqlite"):
        for p in sorted(root.rglob(ext)):
            rp = p.resolve()
            if rp not in seen:
                dbs.append(rp)
                seen.add(rp)
    return dbs


def _iter_db_text_cells(db_path: Path, rel_label: str) -> Iterable[tuple[str, str]]:
    """Safely yield `(ctx_label, text)` across all non-FTS user tables (corruption-resilient)."""
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error:
        return
    try:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table'"
        ).fetchall()
        for tname, tsql in tables:
            tname_s = str(tname or "")
            tsql_l = str(tsql or "").lower()
            if (
                not tname_s
                or tname_s.startswith("sqlite_")
                or "using fts" in tsql_l
                or tname_s.endswith(("_data", "_idx", "_content", "_docsize", "_config"))
            ):
                continue
            q_table = '"' + tname_s.replace('"', '""') + '"'
            col_info = conn.execute(f"PRAGMA table_info({q_table})").fetchall()
            text_cols = [
                str(c[1])
                for c in col_info
                if str(c[2] or "").upper() in ("", "TEXT", "VARCHAR", "CHAR", "CLOB")
            ]
            if not text_cols:
                continue
            cols_sql = ", ".join('"' + c.replace('"', '""') + '"' for c in text_cols)
            rows = conn.execute(f"SELECT {cols_sql} FROM {q_table}").fetchall()
            for r_idx, row in enumerate(rows):
                for col_name, val in zip(text_cols, row):
                    if isinstance(val, str) and val:
                        yield f"{rel_label}:{tname_s}[{r_idx}].{col_name}", val
    except sqlite3.Error:
        return
    finally:
        conn.close()


def _check_gate5_cjk_purity(
    mod_dir: Path, parsed_ctx: Mapping[str, Any], *, target_lang: str = "ja"
) -> GateResult:
    errors: list[str] = []
    checked_fields = 0

    def _audit_str(ctx: str, s: str, *, strict_backtick_free: bool = False) -> None:
        nonlocal checked_fields
        if not s:
            return
        checked_fields += 1
        rep = audit_cjk_purity(s, target_lang=target_lang)
        if rep.simplified_cn_hits > 0:
            samples = list(rep.matched_chars) + list(rep.matched_phrases)
            sample = ", ".join(samples[:6])
            errors.append(
                f"{ctx}: Simplified-CN contamination ({rep.simplified_cn_hits} hit(s): {sample!r})"
            )
            return
        if strict_backtick_free:
            # Guard RP payloads against hiding Simplified-CN inside Markdown backticks
            raw_hits = find_qwenese_chars(s)
            if raw_hits:
                errors.append(
                    f"{ctx}: Simplified-CN detected inside code/backtick span: {''.join(raw_hits[:6])!r}"
                )

    rp_files = {"dialogue_bank.json", "persona_rules.json", "utterance_bridge.json"}
    for rel, obj in (parsed_ctx.get("all_json") or {}).items():
        strict_bt = Path(rel).name in rp_files
        _walk_json_strings(
            obj,
            rel,
            lambda c, s, _sb=strict_bt: _audit_str(c, s, strict_backtick_free=_sb),
        )

    for db_p in _discover_l2_dbs(mod_dir, parsed_ctx.get("manifest")):
        rel = db_p.relative_to(mod_dir.resolve()).as_posix()
        for ctx_label, txt in _iter_db_text_cells(db_p, rel):
            _audit_str(ctx_label, txt)

    return GateResult(
        gate_id=5,
        name="cjk_purity",
        passed=len(errors) == 0,
        applicable=True,
        errors=errors[:30],
        details={"checked_text_fields": checked_fields, "total_violations": len(errors)},
    )


def _check_gate6_pii_and_leaks(mod_dir: Path, parsed_ctx: Mapping[str, Any]) -> GateResult:
    errors: list[str] = []
    scanned = 0

    def _scan_text(ctx: str, s: str) -> None:
        nonlocal scanned
        if not s:
            return
        scanned += 1
        m_ip = _PRIVATE_LAN_IP_RE.search(s)
        if m_ip:
            errors.append(f"{ctx}: private LAN/CGNAT IP detected ({m_ip.group(0)})")
        if _WIN_USER_PATH_RE.search(s):
            errors.append(f"{ctx}: Windows OS user path (C:\\Users\\...) detected")
        if _UNIX_USER_PATH_RE.search(s):
            errors.append(f"{ctx}: Unix OS user path (/home/... or /Users/...) detected")
        for s_label, s_re in _SECRET_PATTERNS:
            if s_re.search(s):
                errors.append(f"{ctx}: secret/credential pattern detected ({s_label})")
        for m_em in _EMAIL_RE.finditer(s):
            dom = m_em.group(1).lower()
            if dom not in _SAFE_EMAIL_DOMAINS:
                errors.append(f"{ctx}: non-placeholder email domain detected ({dom})")

    for rel, obj in (parsed_ctx.get("all_json") or {}).items():
        _walk_json_strings(obj, rel, _scan_text)

    for db_p in _discover_l2_dbs(mod_dir, parsed_ctx.get("manifest")):
        rel = db_p.relative_to(mod_dir.resolve()).as_posix()
        for ctx_label, txt in _iter_db_text_cells(db_p, rel):
            _scan_text(ctx_label, txt)

    return GateResult(
        gate_id=6,
        name="pii_and_leak_quarantine",
        passed=len(errors) == 0,
        applicable=True,
        errors=errors[:30],
        details={"scanned_fields": scanned, "total_violations": len(errors)},
    )


def _build_self_probe_query(title: str, content: str, tags: list[str]) -> str:
    """Build a deterministic self-retrieval query from a chunk's salient terms."""
    clean_title = re.sub(r"^\[[^\]]+\]\s*", "", str(title or "")).strip()
    terms, syms = SlimHybridDB.extract_fts_query_terms(f"{clean_title}\n{content[:320]}")
    parts: list[str] = []
    if clean_title:
        parts.append(clean_title[:64])
    for tok in syms[:3] + terms[:4] + [t for t in tags if ":" not in t][:2]:
        t = str(tok).strip()
        if t and t not in parts:
            parts.append(t)
    return " ".join(parts[:6]).strip() or content[:64].strip()


def _check_gate7_l2_self_recall(
    mod_dir: Path,
    manifest: Mapping[str, Any] | None,
    *,
    min_l2_recall: float = 0.90,
    max_l2_probes: int = 32,
) -> GateResult:
    errors: list[str] = []
    warnings: list[str] = []
    root = mod_dir.resolve()
    dbs = _discover_l2_dbs(root, manifest)

    comps = manifest.get("components") if isinstance(manifest, Mapping) and isinstance(manifest.get("components"), Mapping) else {}
    l2_decl = comps.get("l2_search")
    if l2_decl and not dbs:
        errors.append(f"Declared l2_search DB missing: {l2_decl!r}")
        return GateResult(7, "l2_self_recall", False, True, errors, warnings, {})

    if not dbs:
        return GateResult(
            gate_id=7,
            name="l2_self_recall",
            passed=True,
            applicable=False,
            details={"reason": "no_l2_db_present"},
        )

    enc = HashedCharNgramEncoder256()
    total_probes = 0
    total_hits = 0
    db_reports: list[dict[str, Any]] = []

    for db_p in dbs:
        rel = db_p.relative_to(root).as_posix()
        try:
            conn = sqlite3.connect(f"file:{db_p.as_posix()}?mode=ro", uri=True)
        except sqlite3.Error as exc:
            errors.append(f"{rel}: failed to open SQLite DB ({exc})")
            continue
        try:
            ic_row = conn.execute("PRAGMA integrity_check").fetchone()
            if not ic_row or str(ic_row[0]).lower() != "ok":
                errors.append(f"{rel}: PRAGMA integrity_check failed: {ic_row!r}")
                continue
            jm_row = conn.execute("PRAGMA journal_mode").fetchone()
            jmode = str(jm_row[0]).lower() if jm_row else ""
            if jmode == "wal":
                errors.append(f"{rel}: SQLite journal_mode is 'wal' (must be finalized to 'delete')")
            has_chunks = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
            ).fetchone()
            if not has_chunks:
                warnings.append(f"{rel}: no 'chunks' table found")
                continue
            all_rows = conn.execute(
                "SELECT chunk_id, title, content, tags_json FROM chunks ORDER BY rowid ASC"
            ).fetchall()
        except sqlite3.Error as exc:
            errors.append(f"{rel}: corrupt SQLite database ({exc})")
            continue
        finally:
            conn.close()

        if not all_rows:
            warnings.append(f"{rel}: chunks table is empty (0 chunks)")
            db_reports.append({"path": rel, "chunks": 0, "probes": 0, "recall": 1.0})
            continue

        n = len(all_rows)
        cap = max(1, int(max_l2_probes))
        if n <= cap:
            sample_rows = all_rows
        else:
            indices = sorted({int(i * (n - 1) / (cap - 1)) for i in range(cap)})
            sample_rows = [all_rows[i] for i in indices]

        hits = 0
        misses: list[str] = []
        try:
            db = SlimHybridDB(db_p, readonly=True)
        except sqlite3.Error as exc:
            errors.append(f"{rel}: failed to mount SlimHybridDB ({exc})")
            continue
        try:
            for cid, title, content, tags_j in sample_rows:
                try:
                    raw_tags = json.loads(tags_j or "[]") if tags_j else []
                    tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
                except Exception:
                    tags = []
                query = _build_self_probe_query(str(title or ""), str(content or ""), tags)
                q_vec = enc(query, query)
                res = db.search_hybrid(query, query_vec_256=q_vec, top_k=5)
                if any(h.chunk_id == str(cid) for h in res):
                    hits += 1
                else:
                    misses.append(str(cid))
        except sqlite3.Error as exc:
            errors.append(f"{rel}: SQLite query failure during self-recall ({exc})")
            continue
        finally:
            db.close()

        recall = hits / len(sample_rows)
        total_probes += len(sample_rows)
        total_hits += hits
        db_reports.append(
            {
                "path": rel,
                "chunks": n,
                "probes": len(sample_rows),
                "hits": hits,
                "recall": round(recall, 4),
                "sample_misses": misses[:5],
            }
        )
        if recall < float(min_l2_recall):
            errors.append(
                f"{rel}: L2 self-recall {recall:.1%} ({hits}/{len(sample_rows)}) < threshold {min_l2_recall:.1%}"
            )

    agg_recall = (total_hits / total_probes) if total_probes > 0 else 1.0
    return GateResult(
        gate_id=7,
        name="l2_self_recall",
        passed=len(errors) == 0,
        applicable=True,
        errors=errors,
        warnings=warnings,
        details={
            "aggregate_recall": round(agg_recall, 4),
            "min_l2_recall": float(min_l2_recall),
            "total_probes": total_probes,
            "total_hits": total_hits,
            "databases": db_reports,
        },
    )


def _extract_first_populated_egm_vec(egm_path: Path) -> np.ndarray | None:
    """Dequantize the first populated `.egm` slot into a real `float32[256]` vector."""
    raw = egm_path.read_bytes()
    if len(raw) < HEADER_SIZE:
        return None
    magic, _abi, d_eng, _nh, _qt, _hm, num_slots, _ds, _ha = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != b"EGM1" or d_eng != D_ENGRAM or len(raw) != HEADER_SIZE + int(num_slots) * SLOT_SIZE:
        return None
    for s_idx in range(int(num_slots)):
        off = HEADER_SIZE + s_idx * SLOT_SIZE
        unpacked = SLOT_STRUCT.unpack_from(raw, off)
        if unpacked[0] != 0:
            scale = float(unpacked[1])
            payload = np.asarray(unpacked[3:], dtype=np.float32)
            return payload * np.float32(scale)
    return None


def _check_gate8_zero_ulp_and_adapters(
    mod_dir: Path, manifest: Mapping[str, Any] | None
) -> GateResult:
    errors: list[str] = []
    warnings: list[str] = []
    root = mod_dir.resolve()
    details: dict[str, Any] = {
        "egm_zero_ulp_checked": False,
        "egm_populated_slot_zero_ulp_checked": False,
        "adapter_families_checked": [],
        "safetensors_checked": 0,
        "tensors_checked": 0,
        "lora_pairs_verified": 0,
    }

    # 1. `.egm` Null-Safe zero-flag & real populated-slot alpha=0.0 0-ULP verification
    egm_files = sorted(root.rglob("*.egm"))
    if egm_files:
        for egm_p in egm_files:
            rel = egm_p.relative_to(root).as_posix()
            try:
                with EgmCartridge(mod_id="lint_probe", path=egm_p) as cart:
                    blender = EgmMultiModBlender([cart])
                    unseen_probes = probes_for_anchor(
                        "__ek_lint_unregistered_null_probe_9f8e7d6c__",
                        prefer_xxh3=cart.prefer_xxh3,
                    )
                    res = blender.query_probes(unseen_probes)
                    if not res.zero_flag or any(v != 0.0 for v in res.vector_256):
                        errors.append(
                            f"{rel}: Null-Safe gate violated on unregistered probe (zero_flag={res.zero_flag})"
                        )
                    base = np.linspace(-1.25, 1.25, D_ENGRAM, dtype=np.float32)
                    pop_vec = _extract_first_populated_egm_vec(egm_p)
                    if pop_vec is not None:
                        if not bool(np.isfinite(pop_vec).all()):
                            errors.append(f"{rel}: populated slot dequantized to non-finite values")
                        else:
                            out = base + np.float32(0.0) * pop_vec
                            if not np.array_equal(base, out):
                                errors.append(
                                    f"{rel}: alpha=0.0 phase-gate violated 0-ULP on populated slot vector"
                                )
                            details["egm_populated_slot_zero_ulp_checked"] = True
                    details["egm_zero_ulp_checked"] = True
            except Exception as exc:
                errors.append(f"{rel}: failed EgmCartridge zero-ULP probe ({exc})")

    # 2. Adapter families & safetensors mandatory presence + pair/rank/shape + real-product 0-ULP
    comps = manifest.get("components") if isinstance(manifest, Mapping) and isinstance(manifest.get("components"), Mapping) else {}
    target_abi = manifest.get("target_abi") if isinstance(manifest, Mapping) and isinstance(manifest.get("target_abi"), Mapping) else {}

    has_lora_decl = isinstance(comps.get("sidecar_lora"), Mapping) or isinstance(comps.get("sidecar_lora"), str)
    has_cvec_decl = isinstance(comps.get("persona_cvec"), Mapping) or isinstance(comps.get("persona_cvec"), str)

    declared_families: list[str] = []
    for src in (
        (comps.get("sidecar_lora") or {}).get("supported_core_families")
        if isinstance(comps.get("sidecar_lora"), Mapping)
        else None,
        (comps.get("persona_cvec") or {}).get("supported_core_families")
        if isinstance(comps.get("persona_cvec"), Mapping)
        else None,
        target_abi.get("supported_core_families") if isinstance(target_abi, Mapping) else None,
    ):
        if isinstance(src, list):
            for fam in src:
                fs = str(fam).strip()
                if fs and fs not in declared_families:
                    declared_families.append(fs)

    adapters_root = root / "adapters"
    for fam in declared_families:
        fam_dir = _resolve_under_root(root, f"adapters/{fam}")
        if fam_dir is None or not fam_dir.is_dir():
            errors.append(f"Declared supported_core_family directory missing: adapters/{fam}")
            continue
        if has_lora_decl:
            has_any_lora = any(
                (fam_dir / fn).is_file()
                for fn in ("peft_lora.safetensors", "sidecar_lora.safetensors", "adapter_model.safetensors")
            )
            if not has_any_lora:
                errors.append(f"Declared sidecar_lora missing .safetensors inside adapters/{fam}")
        if has_cvec_decl and not (fam_dir / "persona_cvec.safetensors").is_file():
            errors.append(f"Declared persona_cvec missing persona_cvec.safetensors inside adapters/{fam}")

    st_files = sorted(root.rglob("*.safetensors"))
    if not egm_files and not st_files and not declared_families and not has_lora_decl and not has_cvec_decl:
        return GateResult(
            gate_id=8,
            name="zero_ulp_phase_gate_and_adapters",
            passed=True,
            applicable=False,
            details={"reason": "no_egm_or_adapters_present"},
        )

    checked_families: set[str] = set()
    for st_p in st_files:
        rel = st_p.relative_to(root).as_posix()
        try:
            tensors = np_load_safetensors(str(st_p))
        except Exception as exc:
            errors.append(f"{rel}: failed to load safetensors ({exc})")
            continue
        details["safetensors_checked"] += 1
        if not tensors:
            errors.append(f"{rel}: safetensors file contains zero tensors")
            continue

        fam_spec: CoreProfileSpec | None = None
        expected_rank: int | None = None
        rel_parts = st_p.relative_to(root).parts
        if len(rel_parts) >= 3 and rel_parts[0] == "adapters":
            fam_name = rel_parts[1]
            checked_families.add(fam_name)
            fam_spec = _CORE_FAMILY_SPEC_MAP.get(fam_name)
            ac_p = st_p.parent / "adapter_config.json"
            if ac_p.is_file():
                try:
                    ac_obj = json.loads(ac_p.read_text(encoding="utf-8"))
                    if _is_strict_int(ac_obj.get("r")) and int(ac_obj["r"]) > 0:
                        expected_rank = int(ac_obj["r"])
                except Exception:
                    pass

        proj_dims = fam_spec.lora_projection_dims() if fam_spec is not None else {}

        # Per-tensor finiteness & shape validation
        for tname, arr in tensors.items():
            details["tensors_checked"] += 1
            if np.issubdtype(arr.dtype, np.floating) and not bool(np.isfinite(arr).all()):
                errors.append(f"{rel}:{tname}: contains NaN or Inf values")
                continue

            if arr.ndim == 1 and arr.size > 0:
                base_v = np.linspace(-0.75, 0.75, arr.size, dtype=np.float32)
                delta_v = arr.astype(np.float32)
                if not np.array_equal(base_v, base_v + np.float32(0.0) * delta_v):
                    errors.append(f"{rel}:{tname}: alpha=0.0 cvec 0-ULP check failed")
                if fam_spec is not None and st_p.name == "persona_cvec.safetensors":
                    if arr.shape != (fam_spec.hidden_size,):
                        errors.append(
                            f"{rel}:{tname}: cvec shape {arr.shape} != expected ({fam_spec.hidden_size},) for {fam_spec.core_family}"
                        )
            elif arr.ndim == 2 and fam_spec is not None:
                for proj_key, (in_d, out_d) in proj_dims.items():
                    if f".{proj_key}.lora_A." in tname:
                        if arr.shape[1] != in_d:
                            errors.append(
                                f"{rel}:{tname}: lora_A in_dim {arr.shape[1]} != {in_d} for {fam_spec.core_family}"
                            )
                    elif f".{proj_key}.lora_B." in tname:
                        if arr.shape[0] != out_d:
                            errors.append(
                                f"{rel}:{tname}: lora_B out_dim {arr.shape[0]} != {out_d} for {fam_spec.core_family}"
                            )
                if st_p.name == "sidecar_lora.safetensors" and "self_attn.o_proj" in proj_dims:
                    o_in, o_out = proj_dims["self_attn.o_proj"]
                    if tname.endswith(".A") and arr.shape[0] != o_in:
                        errors.append(
                            f"{rel}:{tname}: sidecar A rows {arr.shape[0]} != {o_in} for {fam_spec.core_family}"
                        )
                    elif tname.endswith(".B") and arr.shape[1] != o_out:
                        errors.append(
                            f"{rel}:{tname}: sidecar B cols {arr.shape[1]} != {o_out} for {fam_spec.core_family}"
                        )

        # Pair completeness, rank parity & REAL tensor-product alpha=0.0 0-ULP check
        peft_a = {k[:-len(".lora_A.weight")]: k for k in tensors if k.endswith(".lora_A.weight")}
        peft_b = {k[:-len(".lora_B.weight")]: k for k in tensors if k.endswith(".lora_B.weight")}
        for prefix in sorted(set(peft_a) | set(peft_b)):
            if prefix not in peft_a or prefix not in peft_b:
                errors.append(f"{rel}: unpaired PEFT LoRA key for {prefix!r}")
                continue
            a_arr = tensors[peft_a[prefix]].astype(np.float32)
            b_arr = tensors[peft_b[prefix]].astype(np.float32)
            if a_arr.ndim != 2 or b_arr.ndim != 2:
                errors.append(f"{rel}:{prefix}: PEFT LoRA A/B must be 2D")
                continue
            if a_arr.shape[0] != b_arr.shape[1]:
                errors.append(
                    f"{rel}:{prefix}: PEFT LoRA rank mismatch A={a_arr.shape} vs B={b_arr.shape}"
                )
                continue
            if expected_rank is not None and a_arr.shape[0] != expected_rank:
                errors.append(
                    f"{rel}:{prefix}: PEFT LoRA rank {a_arr.shape[0]} != adapter_config.r ({expected_rank})"
                )
                continue
            x = np.linspace(-0.5, 0.5, a_arr.shape[1], dtype=np.float32)
            lora_delta = (x @ a_arr.T) @ b_arr.T
            if not bool(np.isfinite(lora_delta).all()):
                errors.append(f"{rel}:{prefix}: PEFT LoRA product produced NaN/Inf")
                continue
            base_out = np.linspace(-1.0, 1.0, b_arr.shape[0], dtype=np.float32)
            if not np.array_equal(base_out, base_out + np.float32(0.0) * lora_delta):
                errors.append(f"{rel}:{prefix}: PEFT LoRA alpha=0.0 0-ULP check failed")
            details["lora_pairs_verified"] += 1

        side_a = {k[:-2]: k for k in tensors if k.endswith(".A")}
        side_b = {k[:-2]: k for k in tensors if k.endswith(".B")}
        for prefix in sorted(set(side_a) | set(side_b)):
            if prefix not in side_a or prefix not in side_b:
                errors.append(f"{rel}: unpaired sidecar LoRA key for {prefix!r}")
                continue
            a_arr = tensors[side_a[prefix]].astype(np.float32)
            b_arr = tensors[side_b[prefix]].astype(np.float32)
            if a_arr.ndim != 2 or b_arr.ndim != 2:
                errors.append(f"{rel}:{prefix}: sidecar LoRA A/B must be 2D")
                continue
            if a_arr.shape[1] != b_arr.shape[0]:
                errors.append(
                    f"{rel}:{prefix}: sidecar LoRA rank mismatch A={a_arr.shape} vs B={b_arr.shape}"
                )
                continue
            if expected_rank is not None and a_arr.shape[1] != expected_rank:
                errors.append(
                    f"{rel}:{prefix}: sidecar LoRA rank {a_arr.shape[1]} != adapter_config.r ({expected_rank})"
                )
                continue
            x = np.linspace(-0.5, 0.5, a_arr.shape[0], dtype=np.float32)
            lora_delta = (x @ a_arr) @ b_arr
            if not bool(np.isfinite(lora_delta).all()):
                errors.append(f"{rel}:{prefix}: sidecar LoRA product produced NaN/Inf")
                continue
            base_out = np.linspace(-1.0, 1.0, b_arr.shape[1], dtype=np.float32)
            if not np.array_equal(base_out, base_out + np.float32(0.0) * lora_delta):
                errors.append(f"{rel}:{prefix}: sidecar LoRA alpha=0.0 0-ULP check failed")
            details["lora_pairs_verified"] += 1

    details["adapter_families_checked"] = sorted(checked_families)
    if adapters_root.is_dir() and not st_files:
        errors.append("adapters/ directory exists but contains no .safetensors files")

    return GateResult(
        gate_id=8,
        name="zero_ulp_phase_gate_and_adapters",
        passed=len(errors) == 0,
        applicable=True,
        errors=errors[:30],
        warnings=warnings,
        details=details,
    )


def _compute_sha256_manifest(mod_dir: Path) -> tuple[dict[str, str], str]:
    """Compute per-file SHA-256 digests and a deterministic aggregate `cartridge_sha256`."""
    root = mod_dir.resolve()
    file_hashes: dict[str, str] = {}
    agg = hashlib.sha256()
    for p in sorted(f for f in root.rglob("*") if f.is_file()):
        rel = p.relative_to(root).as_posix()
        digest = _sha256_file(p)
        file_hashes[rel] = digest
        agg.update(f"{rel}\t{digest}\n".encode("utf-8"))
    return file_hashes, agg.hexdigest()


def lint_aimod(
    target_path: str | Path,
    *,
    min_l2_recall: float = 0.90,
    max_l2_probes: int = 32,
    strict: bool = False,
    target_lang: str = "ja",
) -> dict[str, Any]:
    """Run all 8 deterministic Stage-34 quarantine & quality gates on `.aimod` or `.aimod.zip`."""
    t0 = time.perf_counter()
    target = Path(target_path).resolve()
    if not target.exists():
        raise FileNotFoundError(f"Cartridge target not found: {target}")

    is_zip = target.is_file() and target.suffix.lower() == ".zip"
    if not is_zip and not target.is_dir():
        raise ValueError(f"Expected an .aimod directory or .aimod.zip archive, got: {target}")

    tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
    zip_meta: dict[str, Any] | None = None
    try:
        if is_zip:
            tmp_ctx = tempfile.TemporaryDirectory(prefix="ek_lint_zip_")
            mod_dir, z_errs, z_warns, zip_meta = _pre_quarantine_and_extract_zip(
                target, Path(tmp_ctx.name)
            )
            if mod_dir is None:
                g1 = GateResult(
                    gate_id=1,
                    name="pure_data_quarantine",
                    passed=False,
                    applicable=True,
                    errors=z_errs,
                    warnings=z_warns,
                    details=zip_meta,
                )
                gates = [g1] + [
                    GateResult(
                        gate_id=gid,
                        name=gname,
                        passed=False,
                        applicable=False,
                        errors=["Skipped because Gate 1 pre-extraction quarantine failed"],
                    )
                    for gid, gname in (
                        (2, "egm_binary_abi"),
                        (3, "json_schema_integrity"),
                        (4, "placeholder_hygiene"),
                        (5, "cjk_purity"),
                        (6, "pii_and_leak_quarantine"),
                        (7, "l2_self_recall"),
                        (8, "zero_ulp_phase_gate_and_adapters"),
                    )
                ]
                return {
                    "status": "fail",
                    "passed": False,
                    "strict": bool(strict),
                    "target_name": target.name,
                    "source_kind": "zip",
                    "gates_passed": 0,
                    "gates_total": 8,
                    "gates": [g.to_dict() for g in gates],
                    "errors": list(z_errs),
                    "warnings": list(z_warns),
                    "sha256_manifest": {
                        "archive_sha256": zip_meta.get("archive_sha256"),
                        "cartridge_sha256": None,
                        "files": {},
                    },
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
        else:
            mod_dir = target

        g1 = _check_gate1_pure_data(mod_dir, zip_meta=zip_meta)
        g3, parsed_ctx = _check_gate3_json_schema(mod_dir)
        manifest = parsed_ctx.get("manifest")
        g2 = _check_gate2_egm_abi(mod_dir, manifest)
        g4 = _check_gate4_placeholders(mod_dir, parsed_ctx)
        g5 = _check_gate5_cjk_purity(mod_dir, parsed_ctx, target_lang=target_lang)
        g6 = _check_gate6_pii_and_leaks(mod_dir, parsed_ctx)
        g7 = _check_gate7_l2_self_recall(
            mod_dir,
            manifest,
            min_l2_recall=min_l2_recall,
            max_l2_probes=max_l2_probes,
        )
        g8 = _check_gate8_zero_ulp_and_adapters(mod_dir, manifest)

        gates = [g1, g2, g3, g4, g5, g6, g7, g8]
        all_errors: list[str] = []
        all_warnings: list[str] = []
        for g in gates:
            for e in g.errors:
                all_errors.append(f"[G{g.gate_id}:{g.name}] {e}")
            for w in g.warnings:
                all_warnings.append(f"[G{g.gate_id}:{g.name}] {w}")

        if strict and all_warnings:
            for g in gates:
                if g.warnings:
                    g.passed = False

        gates_passed = sum(1 for g in gates if g.passed)
        overall_pass = (gates_passed == 8) and (len(all_errors) == 0) and (not strict or len(all_warnings) == 0)

        file_hashes, cartridge_sha256 = _compute_sha256_manifest(mod_dir)
        sha_summary: dict[str, Any] = {
            "cartridge_sha256": cartridge_sha256,
            "file_count": len(file_hashes),
            "files": file_hashes,
        }
        if zip_meta and zip_meta.get("archive_sha256"):
            sha_summary["archive_sha256"] = zip_meta["archive_sha256"]

        return {
            "status": "pass" if overall_pass else "fail",
            "passed": overall_pass,
            "strict": bool(strict),
            "target_name": target.name,
            "source_kind": "zip" if is_zip else "directory",
            "mod_id": str(manifest.get("mod_id", "")) if isinstance(manifest, Mapping) else "",
            "mod_kind": str(g3.details.get("mod_kind", "")),
            "gates_passed": gates_passed,
            "gates_total": 8,
            "gates": [g.to_dict() for g in gates],
            "errors": all_errors,
            "warnings": all_warnings,
            "sha256_manifest": sha_summary,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def format_lint_report_text(report: Mapping[str, Any]) -> str:
    """Format an 8-gate lint report into concise human-readable terminal output."""
    lines = [
        f"=== Engram Kernel AI `.aimod` 8-Gate Linter ({report.get('target_name')}) ===",
        f"Result : {'PASS' if report.get('passed') else 'FAIL'} "
        f"({report.get('gates_passed')}/{report.get('gates_total')} gates, {report.get('elapsed_ms')} ms)",
        f"Mod ID : {report.get('mod_id') or '(unknown)'} | Kind: {report.get('mod_kind') or '(unknown)'}",
    ]
    sha_m = report.get("sha256_manifest") or {}
    if sha_m.get("cartridge_sha256"):
        lines.append(f"SHA256 : {sha_m['cartridge_sha256']} ({sha_m.get('file_count', 0)} files)")
    if sha_m.get("archive_sha256"):
        lines.append(f"ZIPSHA : {sha_m['archive_sha256']}")

    for g in report.get("gates") or []:
        tag = "PASS" if g.get("passed") else "FAIL"
        if g.get("passed") and not g.get("applicable", True):
            tag = "SKIP"
        lines.append(f"  [G{g['gate_id']}] {tag:4s} {g['name']}")
        for err in (g.get("errors") or [])[:5]:
            lines.append(f"         ERR : {err}")
        for warn in (g.get("warnings") or [])[:3]:
            lines.append(f"         WARN: {warn}")
    return "\n".join(lines)
