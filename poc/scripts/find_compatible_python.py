#!/usr/bin/env python3
"""Compatible Python 3.11-3.13 discovery helper (supports `py -0p` vendor PEP-514 tags & `uv`).

Solves the case where default `python` on PATH is bleeding-edge 3.14/3.15+ (unsupported by
prebuilt OpenVINO wheels) while a compatible CPython 3.11-3.13 is already installed under a
vendor PEP-514 tag such as `-V:Astral\\CPython3.12.10` or `%APPDATA%\\uv\\python\\`.

Search priority:
  1. Explicit `--python <exe>` if version is 3.11-3.13.
  2. Standard `py -3.12`, `py -3.11`, `py -3.13`.
  3. Full `py -0p` scan (including vendor-prefixed tags like `Astral\\CPython3.12.10`).
  4. `uv python find ">=3.11,<3.14"` and standard `%APPDATA%\\uv\\python\\` /
     `%LOCALAPPDATA%\\Programs\\Python\\` user directories.
  5. `python` on `PATH` if 3.11-3.13.

Zero external dependencies (pure Python stdlib).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Sequence

SUPPORTED_MINORS: tuple[tuple[int, int], ...] = ((3, 12), (3, 11), (3, 13))
PREFERRED_MINOR_ORDER: dict[tuple[int, int], int] = {
    (3, 12): 0,
    (3, 11): 1,
    (3, 13): 2,
}

# Matches both modern `py -0p` lines:
#   -V:3.15[-64] *  C:\...\pythoncore-3.15-64\python.exe
#   -V:Astral\CPython3.12.10  C:\...\cpython-3.12.10-windows-x86_64-none\python.exe
# and legacy `py -0p` lines:
#   -3.12-64 *      C:\Users\...\Python312\python.exe
_PY_0P_LINE_RE = re.compile(
    r"^\s*(?:-V:)?(\S+)(?:\s+\*)?\s+([A-Za-z]:\\.+?python(?:\d+(?:\.\d+)?)?\.exe)\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Py0pEntry:
    """Single parsed entry from `py -0p` output."""

    tag: str
    executable: str
    is_default: bool = False


@dataclass(frozen=True)
class PythonCandidate:
    """Verified compatible Python 3.11-3.13 runtime candidate."""

    executable: str
    version: tuple[int, int, int]
    arch_bits: int
    source: str

    @property
    def version_str(self) -> str:
        return f"{self.version[0]}.{self.version[1]}.{self.version[2]}"

    def sort_key(self) -> tuple[int, int, int, str]:
        minor_rank = PREFERRED_MINOR_ORDER.get((self.version[0], self.version[1]), 99)
        arch_rank = 0 if self.arch_bits >= 64 else 1
        return (arch_rank, minor_rank, -self.version[2], self.executable.lower())

    def to_dict(self) -> dict[str, Any]:
        return {
            "executable": self.executable,
            "version": self.version_str,
            "arch_bits": self.arch_bits,
            "source": self.source,
        }


def parse_py_0p_output(output: str) -> list[Py0pEntry]:
    """Parse all entries from `py -0p`, including vendor-prefixed PEP-514 tags."""
    entries: list[Py0pEntry] = []
    if not output:
        return entries
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _PY_0P_LINE_RE.match(raw_line)
        if not m:
            continue
        tag = m.group(1).strip()
        exe = m.group(2).strip().strip('"')
        # Detect default star marker between tag and executable path
        between_start = m.end(1)
        between_end = m.start(2)
        is_def = "*" in raw_line[between_start:between_end]
        entries.append(Py0pEntry(tag=tag, executable=exe, is_default=is_def))
    return entries


def probe_python_executable(exe_path: str, *, timeout_sec: float = 8.0) -> tuple[tuple[int, int, int], int] | None:
    """Execute a candidate Python binary and return `((major, minor, micro), arch_bits)`."""
    if not exe_path:
        return None
    try:
        out = subprocess.check_output(
            [
                str(exe_path),
                "-c",
                "import sys, struct; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}|{struct.calcsize(\"P\")*8}')",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        ).strip()
    except Exception:
        return None
    parts = out.split("|")
    if len(parts) != 2:
        return None
    try:
        ver_parts = tuple(int(x) for x in parts[0].split(".")[:3])
        if len(ver_parts) != 3:
            return None
        bits = int(parts[1])
        return (ver_parts[0], ver_parts[1], ver_parts[2]), bits
    except ValueError:
        return None


def _is_supported(ver: tuple[int, int, int]) -> bool:
    return (ver[0], ver[1]) in SUPPORTED_MINORS


def _default_run_cmd(cmd: Sequence[str]) -> str | None:
    try:
        return subprocess.check_output(
            list(cmd),
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8.0,
        )
    except Exception:
        return None


def _default_exists(path: str) -> bool:
    return bool(path) and Path(path).is_file()


def _default_glob(pattern: str) -> list[str]:
    return sorted(glob.glob(pattern))


def _default_which(name: str) -> str | None:
    return shutil.which(name)


def find_compatible_python(
    *,
    explicit_python: str | None = None,
    run_cmd: Callable[[Sequence[str]], str | None] = _default_run_cmd,
    probe_fn: Callable[[str], tuple[tuple[int, int, int], int] | None] = probe_python_executable,
    exists_fn: Callable[[str], bool] = _default_exists,
    glob_fn: Callable[[str], list[str]] = _default_glob,
    which_fn: Callable[[str], str | None] = _default_which,
    env: dict[str, str] | None = None,
) -> PythonCandidate | None:
    """Discover the best compatible Python 3.11-3.13 executable on Windows."""
    env_map = env if env is not None else dict(os.environ)
    seen: set[str] = set()

    def _verify(exe: str, source: str) -> PythonCandidate | None:
        clean = str(exe or "").strip().strip('"')
        if not clean:
            return None
        norm_key = clean.lower()
        if norm_key in seen:
            return None
        seen.add(norm_key)
        if not exists_fn(clean):
            return None
        probed = probe_fn(clean)
        if probed is None:
            return None
        ver, bits = probed
        if not _is_supported(ver):
            return None
        return PythonCandidate(executable=clean, version=ver, arch_bits=bits, source=source)

    # 1. Explicit --python <exe>
    if explicit_python:
        cand = _verify(explicit_python, "explicit")
        if cand is not None:
            return cand

    # 2. Standard py launcher tags (3.12 > 3.11 > 3.13)
    for tag in ("-3.12", "-3.11", "-3.13"):
        exe_out = run_cmd(["py", tag, "-c", "import sys; print(sys.executable)"])
        if exe_out:
            first_line = exe_out.strip().splitlines()[0].strip()
            cand = _verify(first_line, f"py {tag}")
            if cand is not None:
                return cand

    # 3. Full `py -0p` scan (catches vendor PEP-514 tags like `Astral\CPython3.12.10`)
    py0p_out = run_cmd(["py", "-0p"])
    if py0p_out:
        py0p_candidates: list[PythonCandidate] = []
        for entry in parse_py_0p_output(py0p_out):
            cand = _verify(entry.executable, f"py -0p ({entry.tag})")
            if cand is not None:
                py0p_candidates.append(cand)
        if py0p_candidates:
            py0p_candidates.sort(key=lambda c: c.sort_key())
            return py0p_candidates[0]

    # 4. `uv python find` + standard uv / PythonCore user directories
    uv_candidates: list[PythonCandidate] = []
    if which_fn("uv"):
        uv_out = run_cmd(["uv", "python", "find", ">=3.11,<3.14"])
        if uv_out:
            first_line = uv_out.strip().splitlines()[0].strip()
            cand = _verify(first_line, "uv python find")
            if cand is not None:
                uv_candidates.append(cand)

    appdata = env_map.get("APPDATA", "")
    localappdata = env_map.get("LOCALAPPDATA", "")
    patterns: list[tuple[str, str]] = []
    if appdata:
        patterns.append((os.path.join(appdata, "uv", "python", "cpython-3.1[123]*", "python.exe"), "appdata-uv"))
    if localappdata:
        patterns.append((os.path.join(localappdata, "Programs", "Python", "Python31[123]", "python.exe"), "localappdata-python"))

    for pat, src in patterns:
        for path in glob_fn(pat):
            cand = _verify(path, src)
            if cand is not None:
                uv_candidates.append(cand)
    if uv_candidates:
        uv_candidates.sort(key=lambda c: c.sort_key())
        return uv_candidates[0]

    # 5. Default `python` on PATH
    py_path = which_fn("python")
    if py_path:
        cand = _verify(py_path, "PATH python")
        if cand is not None:
            return cand

    return None


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Find a compatible Python 3.11-3.13 executable (including py -0p vendor tags).")
    p.add_argument("--python", default=None, help="Explicit Python executable path to validate first")
    p.add_argument("--json", action="store_true", help="Print JSON metadata instead of plain executable path")
    args = p.parse_args(list(argv) if argv is not None else None)

    cand = find_compatible_python(explicit_python=args.python)
    if cand is None:
        if args.json:
            print(json.dumps({"found": False}, ensure_ascii=False))
        return 1
    if args.json:
        print(json.dumps({"found": True, **cand.to_dict()}, ensure_ascii=False, indent=2))
    else:
        print(cand.executable)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
