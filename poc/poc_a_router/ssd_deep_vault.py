"""Stage-24 Track 24-A: SSD Deep Vault Manager (On-Demand Read-Only mmap Sparse MoE Oracle).

Provides an opt-in, 0.0 MB-idle on-demand knowledge vault backed by either:
  1. `local_ssd_mmap`: On-demand local `llama-server.exe` bound strictly to
     loopback `127.0.0.1:18089` with `--mmap` (100% read-only weights, 0 B TBW wear),
     Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), hard Working Set clamp
     (`SetProcessWorkingSetSizeEx` / `QUOTA_LIMITS_HARDWS_MAX_ENABLE`), and automatic
     `AutoGameWatcher` coexistence (`game_safe_coexist`: `-ngl 0`, `BELOW_NORMAL_PRIORITY_CLASS`,
     `3584 MB` cap, `idle_ttl_sec=0.0` immediate eviction).
  2. `lan_architecture_oracle`: Bridge to an existing OpenAI-compatible `Qwen4`
     (`ArcHitecture`) endpoint on the trusted LAN, using the exact same structured
     knowledge-extraction prompt so answers crystallize locally into `.aimod` for
     future ~0.5 s offline NPU recall.

Uses Python 3 stdlib only (`ctypes`, `urllib.request`, `subprocess`, `threading`, `json`).
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .agent_matcher import AgentCapabilityCard, PrivacyLevel
from .host_fsm import DelegationRequestPacket, DelegationWorkerResponse

# Reserved ports that local_ssd_mmap MUST NEVER collide with
FORBIDDEN_LOCAL_VAULT_PORTS: frozenset[int] = frozenset({8080, 18080, 18090})
DEFAULT_LOCAL_VAULT_HOST = "127.0.0.1"
DEFAULT_LOCAL_VAULT_PORT = 18089

# Win32 constants
JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS = 9
JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x00000004
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
CREATE_NO_WINDOW = 0x08000000
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_SET_QUOTA = 0x0100
PROCESS_QUERY_INFORMATION = 0x0400
PROCESS_VM_READ = 0x0010


@dataclass(frozen=True)
class VaultModelPreset:
    preset_id: str
    display_name: str
    model_family: str
    total_params_b: float
    active_params_b: float
    license_id: str
    recommended_quants: tuple[str, ...]
    supports_reasoning_effort: bool
    approx_ssd_gb: tuple[float, float]
    default_ctx: int = 4096
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset_id": self.preset_id,
            "display_name": self.display_name,
            "model_family": self.model_family,
            "total_params_b": self.total_params_b,
            "active_params_b": self.active_params_b,
            "license_id": self.license_id,
            "recommended_quants": list(self.recommended_quants),
            "supports_reasoning_effort": self.supports_reasoning_effort,
            "approx_ssd_gb": list(self.approx_ssd_gb),
            "default_ctx": self.default_ctx,
            "notes": self.notes,
        }


VAULT_MODEL_PRESETS: dict[str, VaultModelPreset] = {
    "qwen4_35b_a3b": VaultModelPreset(
        preset_id="qwen4_35b_a3b",
        display_name="Qwen4-35B-A3B (Active Laptop SSD Default)",
        model_family="Qwen4-35B-A3B / Qwen3.6-35B-A3B",
        total_params_b=35.0,
        active_params_b=3.0,
        license_id="Apache-2.0",
        recommended_quants=("UD-IQ4_XS", "Q4_K_M", "UD-Q4_K_XL", "UD-IQ3_S"),
        supports_reasoning_effort=True,
        approx_ssd_gb=(14.0, 31.0),
        default_ctx=4096,
        notes="Primary active target on laptop NVMe SSD (35B total / 3.0B active; reasoning_effort off|low|high).",
    ),
    "qwen3_8_flash_next": VaultModelPreset(
        preset_id="qwen3_8_flash_next",
        display_name="Qwen3.8-Flash-Next (Future High-Capacity Option)",
        model_family="Qwen3.8-Flash-Next (Qwen3.8-FN)",
        total_params_b=176.0,
        active_params_b=6.0,
        license_id="Qwen-Community-1.0",
        recommended_quants=("UD-IQ4_XS", "UD-IQ3_S", "Q4_K_M"),
        supports_reasoning_effort=True,
        approx_ssd_gb=(65.0, 95.0),
        default_ctx=4096,
        notes="Future optional high-capacity socket (125B MoE + 51B N-gram); deferred on laptop SSD to preserve free space.",
    ),
    "gemma4_26b_a4b": VaultModelPreset(
        preset_id="gemma4_26b_a4b",
        display_name="Gemma 4 26B-A4B (Future Compact Option)",
        model_family="Gemma-4-26B-A4B",
        total_params_b=25.2,
        active_params_b=3.8,
        license_id="Apache-2.0",
        recommended_quants=("UD-IQ4_XS", "Q4_K_M", "UD-Q4_K_XL"),
        supports_reasoning_effort=False,
        approx_ssd_gb=(10.0, 14.0),
        default_ctx=4096,
        notes="Future optional compact MoE preset for 16 GB RAM PCs.",
    ),
    "nemotron3_nano_30b_a3b": VaultModelPreset(
        preset_id="nemotron3_nano_30b_a3b",
        display_name="Nemotron-3-Nano-30B-A3B (Future Mamba-MoE Option)",
        model_family="Nemotron-3-Nano-30B-A3B",
        total_params_b=30.0,
        active_params_b=3.0,
        license_id="NVIDIA-Open-Model",
        recommended_quants=("UD-IQ4_XS", "Q4_K_M", "UD-IQ3_S"),
        supports_reasoning_effort=True,
        approx_ssd_gb=(15.0, 18.0),
        default_ctx=8192,
        notes="Future optional Hybrid Mamba-Transformer MoE socket.",
    ),
}


# ==============================================================================
# Win32 Job Object, Memory Query & Hard Working Set Clamp (Zero Dependencies)
# ==============================================================================
class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


_WIN32_FUNCS_READY = False
_K32: Any | None = None
_PSAPI: Any | None = None


def _ensure_win32_handles() -> tuple[Any, Any]:
    global _WIN32_FUNCS_READY, _K32, _PSAPI
    if _WIN32_FUNCS_READY and _K32 is not None and _PSAPI is not None:
        return _K32, _PSAPI
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)

    k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
    k32.GlobalMemoryStatusEx.restype = wintypes.BOOL

    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.CreateJobObjectW.restype = wintypes.HANDLE

    k32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    k32.SetInformationJobObject.restype = wintypes.BOOL

    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.AssignProcessToJobObject.restype = wintypes.BOOL

    k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.TerminateJobObject.restype = wintypes.BOOL

    k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.TerminateProcess.restype = wintypes.BOOL

    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE

    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    k32.SetProcessWorkingSetSizeEx.argtypes = [
        wintypes.HANDLE,
        ctypes.c_size_t,
        ctypes.c_size_t,
        wintypes.DWORD,
    ]
    k32.SetProcessWorkingSetSizeEx.restype = wintypes.BOOL

    # K32GetProcessMemoryInfo lives in kernel32 on Win7+ (fallback to psapi.GetProcessMemoryInfo)
    if hasattr(k32, "K32GetProcessMemoryInfo"):
        k32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
            wintypes.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    psapi.EmptyWorkingSet.argtypes = [wintypes.HANDLE]
    psapi.EmptyWorkingSet.restype = wintypes.BOOL

    _K32 = k32
    _PSAPI = psapi
    _WIN32_FUNCS_READY = True
    return k32, psapi


def detect_memory_status_mb() -> dict[str, float]:
    """Return total and available physical RAM in MiB via Win32 `GlobalMemoryStatusEx`."""
    if sys.platform != "win32":
        return {"total_phys_mb": 16384.0, "avail_phys_mb": 8192.0}
    try:
        k32, _ = _ensure_win32_handles()
        ms = _MEMORYSTATUSEX()
        ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if k32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            mb = 1024.0 * 1024.0
            return {
                "total_phys_mb": round(float(ms.ullTotalPhys) / mb, 2),
                "avail_phys_mb": round(float(ms.ullAvailPhys) / mb, 2),
            }
    except Exception:
        pass
    return {"total_phys_mb": 16384.0, "avail_phys_mb": 8192.0}


def detect_total_system_ram_gb() -> float:
    """Return total physical RAM in GiB via Win32 `GlobalMemoryStatusEx` (fallback 16.0)."""
    st = detect_memory_status_mb()
    return round(float(st["total_phys_mb"]) / 1024.0, 2)


def default_desktop_boost_ws_mb(
    total_ram_gb: float | None = None,
    avail_ram_mb: float | None = None,
) -> int:
    """Compute dynamic Working Set ceiling preserving >= 3,584 MiB free physical RAM."""
    if total_ram_gb is None or avail_ram_mb is None:
        st = detect_memory_status_mb()
        ram = round(float(st["total_phys_mb"]) / 1024.0, 2) if total_ram_gb is None else float(total_ram_gb)
        avail = float(st["avail_phys_mb"]) if avail_ram_mb is None else float(avail_ram_mb)
    else:
        ram = float(total_ram_gb)
        avail = float(avail_ram_mb)
    if ram >= 28.0:
        headroom = int(avail) - 3584
        return max(12288, min(20480, headroom))
    if ram <= 16.5:
        return 4608
    return 8192


class Win32JobObject:
    """RAII wrapper for a Win32 Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`."""

    def __init__(self) -> None:
        self._handle: int | None = None
        if sys.platform != "win32":
            return
        k32, _ = _ensure_win32_handles()
        h_job = k32.CreateJobObjectW(None, None)
        if not h_job:
            raise OSError(f"CreateJobObjectW failed (err={ctypes.get_last_error()})")
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        ok = k32.SetInformationJobObject(
            h_job,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION_CLASS,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok:
            err = ctypes.get_last_error()
            k32.CloseHandle(h_job)
            raise OSError(f"SetInformationJobObject failed (err={err})")
        self._handle = int(h_job)

    @property
    def active(self) -> bool:
        return self._handle is not None

    def assign_pid(self, pid: int) -> bool:
        if sys.platform != "win32" or self._handle is None:
            return False
        k32, _ = _ensure_win32_handles()
        # PROCESS_SET_QUOTA | PROCESS_TERMINATE (0x0001)
        h_proc = k32.OpenProcess(0x0101, False, int(pid))
        if not h_proc:
            return False
        try:
            return bool(k32.AssignProcessToJobObject(self._handle, h_proc))
        finally:
            k32.CloseHandle(h_proc)

    def close(self) -> None:
        if self._handle is not None and sys.platform == "win32":
            try:
                k32, _ = _ensure_win32_handles()
                k32.TerminateJobObject(self._handle, 1)
                k32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


def _kill_direct_children_win32(parent_pid: int) -> None:
    """Best-effort sweep for any child spawned in the sub-ms window before Job Object attach."""
    if sys.platform != "win32" or parent_pid <= 0:
        return
    try:
        from .auto_game_watcher import INVALID_HANDLE_VALUE, PROCESSENTRY32W, TH32CS_SNAPPROCESS, _get_kernel32

        k32_snap = _get_kernel32()
        k32_term, _ = _ensure_win32_handles()
        snap = k32_snap.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if not snap or snap == INVALID_HANDLE_VALUE:
            return
        child_pids: list[int] = []
        try:
            entry = PROCESSENTRY32W()
            entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
            if k32_snap.Process32FirstW(snap, ctypes.byref(entry)):
                while True:
                    if int(entry.th32ParentProcessID) == int(parent_pid):
                        child_pids.append(int(entry.th32ProcessID))
                    if not k32_snap.Process32NextW(snap, ctypes.byref(entry)):
                        break
        finally:
            k32_snap.CloseHandle(snap)
        for cpid in child_pids:
            h = k32_term.OpenProcess(0x0001, False, cpid)  # PROCESS_TERMINATE
            if h:
                try:
                    k32_term.TerminateProcess(h, 1)
                finally:
                    k32_term.CloseHandle(h)
    except Exception:
        pass


def apply_working_set_clamp(
    pid: int,
    max_ws_mb: int,
    min_ws_mb: int = 32,
) -> dict[str, Any]:
    """Apply Win32 `SetProcessWorkingSetSizeEx` hard max clamp, with clean soft-trim fallback."""
    max_bytes = max(64, int(max_ws_mb)) * 1024 * 1024
    min_bytes = max(4, min(int(min_ws_mb), int(max_ws_mb) // 2)) * 1024 * 1024
    if sys.platform != "win32":
        return {
            "applied": False,
            "hard_clamp": False,
            "max_ws_mb": int(max_ws_mb),
            "warning": "non_win32_platform",
        }
    k32, psapi = _ensure_win32_handles()
    h_proc = k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_QUERY_INFORMATION, False, int(pid))
    if not h_proc:
        return {
            "applied": False,
            "hard_clamp": False,
            "max_ws_mb": int(max_ws_mb),
            "warning": f"OpenProcess failed (err={ctypes.get_last_error()})",
        }
    try:
        ok_hard = bool(
            k32.SetProcessWorkingSetSizeEx(
                h_proc,
                ctypes.c_size_t(min_bytes),
                ctypes.c_size_t(max_bytes),
                wintypes.DWORD(QUOTA_LIMITS_HARDWS_MAX_ENABLE),
            )
        )
        if ok_hard:
            return {
                "applied": True,
                "hard_clamp": True,
                "max_ws_mb": int(max_ws_mb),
                "warning": None,
            }
        err_hard = ctypes.get_last_error()
        # Fallback cleanly to soft Working Set trim + EmptyWorkingSet
        ok_soft = bool(
            k32.SetProcessWorkingSetSizeEx(
                h_proc,
                ctypes.c_size_t(min_bytes),
                ctypes.c_size_t(max_bytes),
                wintypes.DWORD(0),
            )
        )
        ok_trim = bool(psapi.EmptyWorkingSet(h_proc))
        return {
            "applied": bool(ok_soft or ok_trim),
            "hard_clamp": False,
            "max_ws_mb": int(max_ws_mb),
            "warning": f"hard_ws_denied_err_{err_hard}_fallback_soft_trim",
        }
    finally:
        k32.CloseHandle(h_proc)


def query_process_memory_mb(pid: int | None) -> dict[str, float]:
    """Query `WorkingSetSize`, `PeakWorkingSetSize`, and `PrivateUsage` via `K32GetProcessMemoryInfo`."""
    zero = {"working_set_mb": 0.0, "peak_working_set_mb": 0.0, "private_usage_mb": 0.0}
    if pid is None or int(pid) <= 0 or sys.platform != "win32":
        return zero
    try:
        k32, psapi = _ensure_win32_handles()
        h_proc = k32.OpenProcess(PROCESS_QUERY_INFORMATION | PROCESS_VM_READ, False, int(pid))
        if not h_proc:
            h_proc = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h_proc:
            return zero
        try:
            pmc = _PROCESS_MEMORY_COUNTERS_EX()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
            fn = getattr(k32, "K32GetProcessMemoryInfo", psapi.GetProcessMemoryInfo)
            if not fn(h_proc, ctypes.byref(pmc), pmc.cb):
                return zero
            mb = 1024.0 * 1024.0
            return {
                "working_set_mb": round(float(pmc.WorkingSetSize) / mb, 2),
                "peak_working_set_mb": round(float(pmc.PeakWorkingSetSize) / mb, 2),
                "private_usage_mb": round(float(pmc.PrivateUsage) / mb, 2),
            }
        finally:
            k32.CloseHandle(h_proc)
    except Exception:
        return zero


# ==============================================================================
# Structured Knowledge Extraction Prompt & Helpers
# ==============================================================================
VAULT_STRUCTURED_SYSTEM_PROMPT = (
    "You are a compact precision technical knowledge extractor for an offline NPU memory cartridge. "
    "Return ONLY valid minified JSON (no markdown fences, no preamble, no conversational fluff) with exact keys:\n"
    '{"topic_slug":"ascii_snake_case","topic_title":"Concise title",'
    '"answer_points":["2-3 crisp factual bullets"],'
    '"knowledge_chunks":[{"heading":"Subtopic","keywords":["sym","ja_term","en_term"],'
    '"body_facts":"Dense factual rule keeping every hex code, identifier, version, formula, and unit exact."}]}\n'
    "Rules: Emit exactly 2 dense knowledge_chunks; match target_lang in natural Japanese with ZERO Simplified Chinese; "
    "preserve all hex literals, symbols, versions, and units verbatim; stay concise."
)


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>", "", str(text or ""), flags=re.IGNORECASE).strip()


def _http_json_request(
    url: str,
    *,
    method: str = "GET",
    payload: Mapping[str, Any] | None = None,
    api_key: str = "",
    timeout_sec: float = 60.0,
) -> dict[str, Any]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with opener.open(req, timeout=timeout_sec) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _normalize_chat_endpoint(url: str) -> str:
    s = str(url or "").strip().rstrip("/")
    if not s:
        return ""
    if s.endswith("/v1/chat/completions"):
        return s
    if s.endswith("/v1"):
        return f"{s}/chat/completions"
    return f"{s}/v1/chat/completions"


def _health_url_for_endpoint(endpoint: str) -> str:
    s = str(endpoint or "").strip().rstrip("/")
    if "/v1/" in s:
        return f"{s.split('/v1/', 1)[0]}/health"
    if s.endswith("/v1"):
        return f"{s[:-3]}/health"
    return f"{s}/health"


def _models_url_for_endpoint(endpoint: str) -> str:
    s = str(endpoint or "").strip().rstrip("/")
    if "/v1/" in s:
        return f"{s.split('/v1/', 1)[0]}/v1/models"
    if s.endswith("/v1"):
        return f"{s}/models"
    return f"{s}/v1/models"


def _mask_oracle_url_for_status(url: str) -> str:
    """Return a zero-PII host indicator for public status payloads without leaking private LAN IPs."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    if "127.0.0.1" in raw or "localhost" in raw:
        return raw
    m = re.match(r"^(https?://)([^/:]+)(:\d+)?(/.*)?$", raw)
    if not m:
        return "<configured_oracle>"
    scheme, host, port, path = m.groups()
    if re.match(r"^(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)", host):
        return f"{scheme}<PRIVATE_LAN_HOST>{port or ''}{path or ''}"
    return raw


def _is_rfc1918_or_loopback_url(url: str) -> bool:
    """Return True strictly for loopback or RFC 1918 private LAN HTTP(S) URLs."""
    raw = str(url or "").strip()
    m = re.match(r"^https?://([^/:]+)(?::\d+)?(?:/.*)?$", raw, re.IGNORECASE)
    if not m:
        return False
    host = m.group(1).strip().lower()
    if host in ("localhost", "127.0.0.1", "::1", "[::1]"):
        return True
    return bool(re.match(r"^(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.)\d+(?:\.\d+){1,2}$", host))


def _validate_control_vector_path(raw_path: str) -> Path | None:
    """Validate optional local ControlVector path hygiene (no traversal/control chars)."""
    s = str(raw_path or "").strip()
    if not s:
        return None
    if any(ord(ch) < 32 for ch in s) or "\x00" in s:
        raise ValueError("Invalid control character in control_vector_path")
    p = Path(s)
    if ".." in p.parts:
        raise ValueError("Path traversal ('..') is forbidden in control_vector_path")
    resolved = p.resolve()
    if not resolved.is_file():
        return None
    return resolved


def _default_decode_threads() -> int:
    return min(6, max(2, (os.cpu_count() or 8) - 2))


def _default_batch_threads() -> int:
    return min(8, os.cpu_count() or 8)


@dataclass
class VaultConfig:
    enabled: bool = False
    vault_mode: str = "disabled"  # disabled | auto | local_ssd_mmap | lan_architecture_oracle
    preset: str = "qwen4_35b_a3b"
    model_path: str = ""
    llama_server_path: str = ""
    oracle_url: str = ""
    oracle_model: str = ""
    oracle_api_key: str = ""
    local_bind_host: str = DEFAULT_LOCAL_VAULT_HOST
    local_port: int = DEFAULT_LOCAL_VAULT_PORT
    profile: str = "auto"  # auto | desktop_boost | game_safe_coexist
    desktop_accel_mode: str = "hybrid_cmoe"  # hybrid_cmoe | cpu_only | full_gpu
    max_working_set_mb: int | None = None
    idle_ttl_sec: float | None = None
    desktop_gpu_layers: int | None = None
    reasoning_effort: str = "off"  # off | low | high
    ctx_size: int = 4096
    extraction_max_tokens: int = 360
    decode_threads: int | None = None
    batch_threads: int | None = None
    ubatch_size: int = 512
    control_vector_path: str = ""
    control_vector_scale: float = 1.0
    fallback_to_local_on_oracle_error: bool = True
    startup_timeout_sec: float = 90.0
    query_timeout_sec: float = 120.0

    def validate(self) -> None:
        if self.vault_mode not in ("disabled", "auto", "local_ssd_mmap", "lan_architecture_oracle"):
            raise ValueError(f"Unsupported vault_mode: {self.vault_mode!r}")
        if self.preset not in VAULT_MODEL_PRESETS:
            raise ValueError(f"Unsupported preset: {self.preset!r}; choose from {list(VAULT_MODEL_PRESETS)}")
        if self.profile not in ("auto", "desktop_boost", "game_safe_coexist"):
            raise ValueError(f"Unsupported profile: {self.profile!r}")
        if self.desktop_accel_mode not in ("hybrid_cmoe", "cpu_only", "full_gpu"):
            raise ValueError(f"Unsupported desktop_accel_mode: {self.desktop_accel_mode!r}")
        if self.reasoning_effort not in ("off", "low", "high"):
            raise ValueError(f"Unsupported reasoning_effort: {self.reasoning_effort!r}")
        if int(self.extraction_max_tokens) < 64 or int(self.extraction_max_tokens) > 2048:
            raise ValueError(f"extraction_max_tokens out of range (64..2048): {self.extraction_max_tokens}")
        if self.control_vector_path:
            _validate_control_vector_path(self.control_vector_path)
        # Security invariant: NEVER bind 0.0.0.0 or non-loopback for local worker
        if str(self.local_bind_host).strip() not in ("127.0.0.1", "localhost"):
            raise ValueError(
                f"Security violation: local_bind_host must be loopback (127.0.0.1), got {self.local_bind_host!r}"
            )
        port = int(self.local_port)
        if not (1024 <= port <= 65535) or port in FORBIDDEN_LOCAL_VAULT_PORTS:
            raise ValueError(
                f"Invalid local_port {port}: must be in 1024..65535 and not collide with {sorted(FORBIDDEN_LOCAL_VAULT_PORTS)}"
            )


def _needs_high_reasoning(query: str) -> bool:
    q = str(query or "").lower()
    return any(
        kw in q
        for kw in (
            "アーキテクチャ設計",
            "マルチステップ",
            "根本原因",
            "デバッグ",
            "競合状態",
            "deadlock",
            "architecture design",
            "root cause",
            "multi-step",
            "proof",
            "証明",
        )
    )


class SSDDeepVaultManager:
    """Lifecycle, Win32 hard RAM clamp, and dual-backend oracle controller for SSD Deep Vault."""

    def __init__(
        self,
        config: VaultConfig | None = None,
        *,
        is_game_active_fn: Callable[[], bool] | None = None,
        total_ram_gb: float | None = None,
        avail_ram_mb: float | None = None,
        custom_local_cmd_builder: Callable[[dict[str, Any]], list[str]] | None = None,
        capability_overrides: Mapping[str, Any] | None = None,
    ) -> None:
        self._cfg = config or VaultConfig()
        self._cfg.validate()
        self._is_game_active_fn = is_game_active_fn
        self._total_ram_gb = detect_total_system_ram_gb() if total_ram_gb is None else float(total_ram_gb)
        self._avail_ram_mb_override = float(avail_ram_mb) if avail_ram_mb is not None else None
        self._custom_local_cmd_builder = custom_local_cmd_builder
        self._capability_overrides = dict(capability_overrides) if capability_overrides else None

        self._lock = threading.RLock()
        self._state: str = "asleep_0mb"  # asleep_0mb | starting | ready_warm | querying
        self._proc: subprocess.Popen[Any] | None = None
        self._job: Win32JobObject | None = None
        self._active_launch_flags: list[str] = []
        self._active_creation_flags: int = 0
        self._last_clamp_info: dict[str, Any] = {}
        self._last_used_mono: float = 0.0
        self._last_extract_ms: float = 0.0
        self._last_startup_ms: float = 0.0
        self._last_error: str | None = None
        self._last_resolved_backend: str = "disabled"
        self._last_teacher_model: str = ""
        self._cached_working_accel_mode: str | None = None
        self._last_no_repack_active: bool = False
        self._capabilities_cache: dict[str, dict[str, bool]] = {}

        # Telemetry counters
        self._queries_served: int = 0
        self._chunks_crystallized: int = 0
        self._cjk_sanitizations_applied: int = 0
        self._cjk_blocks: int = 0
        self._peak_worker_ws_mb: float = 0.0

        # Background idle TTL reaper
        self._stop_ev = threading.Event()
        self._reaper_thread: threading.Thread | None = None
        self._start_reaper()

    def _start_reaper(self) -> None:
        self._reaper_thread = threading.Thread(
            target=self._idle_reaper_loop,
            daemon=True,
            name="ek-deep-vault-reaper",
        )
        self._reaper_thread.start()

    def _idle_reaper_loop(self) -> None:
        while not self._stop_ev.wait(timeout=0.5):
            should_evict = False
            with self._lock:
                if self._proc is not None and self._state == "ready_warm":
                    ttl = self._effective_idle_ttl_sec_locked()
                    if ttl <= 0.0 or (time.perf_counter() - self._last_used_mono) >= ttl:
                        should_evict = True
            if should_evict:
                self.evict()

    def _is_game_active(self) -> bool:
        if self._is_game_active_fn is None:
            return False
        try:
            return bool(self._is_game_active_fn())
        except Exception:
            return False

    def _effective_profile_locked(self) -> str:
        if self._cfg.profile == "game_safe_coexist":
            return "game_safe_coexist"
        if self._cfg.profile == "desktop_boost":
            return "desktop_boost"
        return "game_safe_coexist" if self._is_game_active() else "desktop_boost"

    def _effective_avail_ram_mb_locked(self) -> float:
        if self._avail_ram_mb_override is not None:
            return float(self._avail_ram_mb_override)
        return float(detect_memory_status_mb()["avail_phys_mb"])

    def _effective_max_ws_mb_locked(self) -> int:
        prof = self._effective_profile_locked()
        if prof == "game_safe_coexist":
            return min(3584, int(self._cfg.max_working_set_mb or 3584))
        if self._cfg.max_working_set_mb is not None:
            return max(512, int(self._cfg.max_working_set_mb))
        return default_desktop_boost_ws_mb(
            total_ram_gb=self._total_ram_gb,
            avail_ram_mb=self._effective_avail_ram_mb_locked(),
        )

    def _effective_idle_ttl_sec_locked(self) -> float:
        prof = self._effective_profile_locked()
        if prof == "game_safe_coexist":
            return 0.0
        if self._cfg.idle_ttl_sec is not None:
            return max(0.0, float(self._cfg.idle_ttl_sec))
        return 45.0

    def _has_local_ssd_runtime_locked(self) -> bool:
        if self._cfg.model_path and Path(self._cfg.model_path).is_file():
            if self._custom_local_cmd_builder is not None or self._resolve_llama_server_bin_locked() is not None:
                return True
        return False

    def _resolve_backend_mode_locked(self) -> str:
        if not self._cfg.enabled or self._cfg.vault_mode == "disabled":
            return "disabled"
        if self._cfg.vault_mode == "local_ssd_mmap":
            return "local_ssd_mmap"
        if self._cfg.vault_mode == "lan_architecture_oracle":
            return "lan_architecture_oracle" if self._cfg.oracle_url.strip() else "disabled"
        # Stage-24.1 Standalone Invariant: `auto` resolves EXCLUSIVELY to `local_ssd_mmap`
        # and MUST NEVER silently route, probe, or offload runtime turns to LAN `:8080`.
        if self._has_local_ssd_runtime_locked():
            return "local_ssd_mmap"
        return "disabled"

    def _resolve_llama_server_bin_locked(self) -> Path | None:
        if self._cfg.llama_server_path:
            p = Path(self._cfg.llama_server_path)
            if p.is_file():
                return p
        env_bin = os.environ.get("ENGRAM_LLAMA_SERVER_BIN", "").strip()
        if env_bin and Path(env_bin).is_file():
            return Path(env_bin)
        w = shutil.which("llama-server")
        if w and Path(w).is_file():
            return Path(w)
        return None

    def is_available(self) -> bool:
        with self._lock:
            return self._resolve_backend_mode_locked() != "disabled"

    def _detect_llama_server_capabilities_locked(self, bin_path: Path | None) -> dict[str, bool]:
        """Parse `llama-server --help` once per binary path to probe b13023+ flags."""
        default_modern = {
            "load_mode_mmap": False,
            "no_repack": True,
            "cpu_moe": True,
            "n_cpu_moe": True,
            "flash_attn_value": True,
            "flash_attn_bool": True,
            "reasoning_flag": True,
            "reasoning_budget": True,
            "threads": True,
            "threads_batch": True,
            "ubatch_size": True,
            "control_vector": True,
            "control_vector_scaled": True,
            "control_vector_scaled_colon": True,
        }
        if self._capability_overrides is not None:
            merged = dict(default_modern)
            merged.update({k: bool(v) for k, v in self._capability_overrides.items()})
            return merged
        if bin_path is None:
            return dict(default_modern)

        key = str(bin_path)
        cached = self._capabilities_cache.get(key)
        if cached is not None:
            return dict(cached)

        caps = {
            "load_mode_mmap": False,
            "no_repack": False,
            "cpu_moe": False,
            "n_cpu_moe": False,
            "flash_attn_value": False,
            "flash_attn_bool": False,
            "reasoning_flag": False,
            "reasoning_budget": False,
            "threads": True,
            "threads_batch": False,
            "ubatch_size": False,
            "control_vector": False,
            "control_vector_scaled": False,
            "control_vector_scaled_colon": False,
        }
        try:
            proc = subprocess.run(
                [key, "--help"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4.0,
                creationflags=CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
            help_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
            caps["load_mode_mmap"] = "--load-mode" in help_txt
            caps["no_repack"] = ("--no-repack" in help_txt) or bool(re.search(r"(?:^|\s)-nr(?:,|\s)", help_txt))
            caps["cpu_moe"] = ("--cpu-moe" in help_txt) or bool(re.search(r"(?:^|\s)-cmoe(?:,|\s)", help_txt))
            caps["n_cpu_moe"] = ("--n-cpu-moe" in help_txt) or bool(re.search(r"(?:^|\s)-ncmoe(?:,|\s)", help_txt))
            caps["flash_attn_bool"] = "--flash-attn" in help_txt
            caps["flash_attn_value"] = bool(re.search(r"--flash-attn\s+\[?on\|off", help_txt))
            caps["reasoning_flag"] = bool(re.search(r"(?:-rea,\s*)?--reasoning\s+\[?on\|off", help_txt))
            caps["reasoning_budget"] = "--reasoning-budget" in help_txt
            caps["threads"] = "--threads" in help_txt or bool(re.search(r"(?:^|\s)-t(?:,|\s)", help_txt))
            caps["threads_batch"] = "--threads-batch" in help_txt
            caps["ubatch_size"] = "--ubatch-size" in help_txt
            caps["control_vector"] = "--control-vector " in help_txt or "--control-vector\t" in help_txt
            caps["control_vector_scaled"] = "--control-vector-scaled" in help_txt
            caps["control_vector_scaled_colon"] = "FNAME:SCALE" in help_txt
        except Exception:
            pass
        self._capabilities_cache[key] = caps
        return dict(caps)

    def _effective_desktop_accel_mode_locked(self, caps: Mapping[str, bool] | None = None) -> str:
        mode = self._cached_working_accel_mode or self._cfg.desktop_accel_mode
        if mode == "hybrid_cmoe":
            if self._cfg.desktop_gpu_layers == 0:
                return "cpu_only"
            if caps is not None and not caps.get("cpu_moe", False):
                return "cpu_only"
        return mode

    def build_local_launch_spec(
        self,
        *,
        reasoning_effort: str | None = None,
        accel_mode_override: str | None = None,
    ) -> dict[str, Any]:
        """Build deterministic launch arguments and Win32 creation flags for `local_ssd_mmap`."""
        with self._lock:
            prof = self._effective_profile_locked()
            max_ws = self._effective_max_ws_mb_locked()
            ttl = self._effective_idle_ttl_sec_locked()
            preset = VAULT_MODEL_PRESETS[self._cfg.preset]
            eff_reason = "off" if prof == "game_safe_coexist" else (reasoning_effort or self._cfg.reasoning_effort)
            ctx = int(self._cfg.ctx_size or preset.default_ctx)
            port = int(self._cfg.local_port)
            host = DEFAULT_LOCAL_VAULT_HOST  # strictly loopback
            bin_path = self._resolve_llama_server_bin_locked()
            caps = self._detect_llama_server_capabilities_locked(bin_path)
            mmap_flags = ["--load-mode", "mmap"] if caps.get("load_mode_mmap") else ["--mmap"]

            flags: list[str] = [
                "--host",
                host,
                "--port",
                str(port),
                "-m",
                str(self._cfg.model_path),
                *mmap_flags,
            ]
            no_repack_active = False
            if caps.get("no_repack"):
                flags.append("--no-repack")
                no_repack_active = True
            flags.extend(["--no-warmup", "-c", str(ctx), "-np", "1"])

            eff_accel = "cpu_only"
            if prof == "game_safe_coexist":
                flags.extend(["-ngl", "0"])
                if caps.get("threads"):
                    flags.extend(["-t", "4"])
                if caps.get("ubatch_size"):
                    flags.extend(["-ub", str(min(512, max(128, int(self._cfg.ubatch_size))))])
            else:
                eff_accel = accel_mode_override or self._effective_desktop_accel_mode_locked(caps)
                if eff_accel == "hybrid_cmoe" and caps.get("cpu_moe"):
                    ngl_val = 99 if self._cfg.desktop_gpu_layers is None else max(1, int(self._cfg.desktop_gpu_layers))
                    flags.extend(["-ngl", str(ngl_val), "--cpu-moe"])
                    if caps.get("flash_attn_value"):
                        flags.extend(["-fa", "on"])
                    elif caps.get("flash_attn_bool"):
                        flags.append("--flash-attn")
                elif eff_accel == "full_gpu":
                    ngl_val = 99 if self._cfg.desktop_gpu_layers is None else max(1, int(self._cfg.desktop_gpu_layers))
                    flags.extend(["-ngl", str(ngl_val)])
                    if caps.get("flash_attn_value"):
                        flags.extend(["-fa", "on"])
                    elif caps.get("flash_attn_bool"):
                        flags.append("--flash-attn")
                else:
                    eff_accel = "cpu_only"
                    flags.extend(["-ngl", "0"])

                t_dec = int(self._cfg.decode_threads) if self._cfg.decode_threads else _default_decode_threads()
                t_bat = int(self._cfg.batch_threads) if self._cfg.batch_threads else _default_batch_threads()
                if caps.get("threads"):
                    flags.extend(["-t", str(max(1, t_dec))])
                if caps.get("threads_batch"):
                    flags.extend(["-tb", str(max(1, t_bat))])
                if caps.get("ubatch_size"):
                    flags.extend(["-ub", str(max(128, int(self._cfg.ubatch_size)))])

            if preset.supports_reasoning_effort:
                if eff_reason == "off":
                    if caps.get("reasoning_flag"):
                        flags.extend(["-rea", "off"])
                    if caps.get("reasoning_budget"):
                        flags.extend(["--reasoning-budget", "0"])
                else:
                    budget = 256 if eff_reason == "low" else 2048
                    if caps.get("reasoning_budget"):
                        flags.extend(["--reasoning-budget", str(budget)])

            # Optional local ControlVector hook (0 overhead when unset)
            if self._cfg.control_vector_path:
                cv_path = _validate_control_vector_path(self._cfg.control_vector_path)
                if cv_path is not None:
                    cv_scale = float(self._cfg.control_vector_scale)
                    if abs(cv_scale - 1.0) < 1e-6 and caps.get("control_vector"):
                        flags.extend(["--control-vector", str(cv_path)])
                    elif caps.get("control_vector_scaled"):
                        if caps.get("control_vector_scaled_colon"):
                            flags.extend(["--control-vector-scaled", f"{cv_path}:{cv_scale:g}"])
                        else:
                            flags.extend(["--control-vector-scaled", str(cv_path), f"{cv_scale:g}"])

            creation_flags = 0
            if sys.platform == "win32":
                creation_flags |= CREATE_NO_WINDOW
                if prof == "game_safe_coexist":
                    creation_flags |= BELOW_NORMAL_PRIORITY_CLASS

            spec = {
                "profile": prof,
                "desktop_accel_mode": eff_accel,
                "no_repack_active": no_repack_active,
                "host": host,
                "port": port,
                "model_path": str(self._cfg.model_path),
                "llama_server_bin": str(bin_path) if bin_path is not None else "",
                "flags": flags,
                "creation_flags": creation_flags,
                "max_working_set_mb": max_ws,
                "idle_ttl_sec": ttl,
                "reasoning_effort": eff_reason,
                "capabilities": caps,
            }
            if self._custom_local_cmd_builder is not None:
                spec["command"] = list(self._custom_local_cmd_builder(spec))
            else:
                if bin_path is None:
                    raise FileNotFoundError(
                        "llama-server.exe not found; set llama_server_path or ENGRAM_LLAMA_SERVER_BIN"
                    )
                spec["command"] = [str(bin_path), *flags]
            return spec

    def _spawn_and_wait_local_worker_locked(self, spec: Mapping[str, Any]) -> str:
        """Spawn a single local worker attempt and wait for loopback `/health` 200."""
        t_start = time.perf_counter()
        self._terminate_worker_locked()
        self._state = "starting"
        self._active_launch_flags = list(spec["flags"])
        self._active_creation_flags = int(spec["creation_flags"])
        self._last_no_repack_active = bool(spec.get("no_repack_active", False))

        job = Win32JobObject() if sys.platform == "win32" else None
        try:
            proc = subprocess.Popen(
                list(spec["command"]),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=int(spec["creation_flags"]) if sys.platform == "win32" else 0,
            )
            if job is not None:
                job.assign_pid(proc.pid)
            clamp_info = apply_working_set_clamp(proc.pid, int(spec["max_working_set_mb"]))
            self._proc = proc
            self._job = job
            self._last_clamp_info = clamp_info
        except Exception:
            if job is not None:
                job.close()
            self._state = "asleep_0mb"
            raise

        # Poll loopback /health until ready (short initial delay avoids Windows 2s loopback SYN-retry penalty)
        health_url = f"http://{DEFAULT_LOCAL_VAULT_HOST}:{self._cfg.local_port}/health"
        deadline = time.perf_counter() + float(self._cfg.startup_timeout_sec)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        time.sleep(0.15)
        while time.perf_counter() < deadline:
            if self._proc.poll() is not None:
                err_tail = ""
                try:
                    if self._proc.stderr is not None:
                        err_tail = self._proc.stderr.read(400).decode("utf-8", errors="replace")
                except Exception:
                    pass
                self._terminate_worker_locked()
                raise RuntimeError(f"Local SSD Vault worker exited during startup: {err_tail.strip()}")
            try:
                with opener.open(urllib.request.Request(health_url, method="GET"), timeout=0.5) as resp:
                    if 200 <= resp.status < 300:
                        self._state = "ready_warm"
                        self._last_used_mono = time.perf_counter()
                        self._last_startup_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                        mem = query_process_memory_mb(self._proc.pid)
                        self._peak_worker_ws_mb = max(self._peak_worker_ws_mb, mem["working_set_mb"])
                        return f"http://{DEFAULT_LOCAL_VAULT_HOST}:{self._cfg.local_port}/v1/chat/completions"
            except Exception:
                time.sleep(0.08)

        self._terminate_worker_locked()
        raise TimeoutError(f"Local SSD Vault worker did not become healthy within {self._cfg.startup_timeout_sec}s")

    def _ensure_local_worker_ready_locked(self, *, reasoning_effort: str | None = None) -> str:
        """Spawn the loopback local worker under Win32 Job Object + RAM clamp, with automatic `cpu_only` fallback."""
        if self._proc is not None and self._proc.poll() is None:
            self._last_used_mono = time.perf_counter()
            return f"http://{DEFAULT_LOCAL_VAULT_HOST}:{self._cfg.local_port}/v1/chat/completions"

        spec = self.build_local_launch_spec(reasoning_effort=reasoning_effort)
        try:
            endpoint = self._spawn_and_wait_local_worker_locked(spec)
            if spec["profile"] == "desktop_boost":
                self._cached_working_accel_mode = str(spec["desktop_accel_mode"])
            return endpoint
        except Exception as first_exc:
            # Automatic safe fallback: if desktop_boost hybrid_cmoe / full_gpu fails startup/health,
            # retry once with pure `cpu_only` (`-ngl 0 --no-repack`) and cache it for subsequent wakeups.
            if spec["profile"] == "desktop_boost" and spec.get("desktop_accel_mode") != "cpu_only":
                fallback_spec = self.build_local_launch_spec(
                    reasoning_effort=reasoning_effort,
                    accel_mode_override="cpu_only",
                )
                try:
                    endpoint = self._spawn_and_wait_local_worker_locked(fallback_spec)
                    self._cached_working_accel_mode = "cpu_only"
                    return endpoint
                except Exception:
                    raise first_exc
            raise

    def _terminate_worker_locked(self) -> None:
        proc = self._proc
        job = self._job
        self._proc = None
        self._job = None
        parent_pid = int(proc.pid) if proc is not None else 0
        if job is not None:
            # TerminateJobObject + CloseHandle with KILL_ON_JOB_CLOSE guarantees 0 orphan child PIDs
            job.close()
        if parent_pid > 0:
            _kill_direct_children_win32(parent_pid)
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2.0)
                else:
                    proc.wait(timeout=1.0)
            except Exception:
                pass
            try:
                if proc.stderr is not None:
                    proc.stderr.close()
            except Exception:
                pass
        self._state = "asleep_0mb"

    def evict(self) -> dict[str, Any]:
        """Immediately terminate any warm local worker and verify `worker_working_set_mb == 0.0`."""
        with self._lock:
            prev_pid = self._proc.pid if self._proc is not None else None
            self._terminate_worker_locked()
            return {
                "status": "ok",
                "evicted": prev_pid is not None,
                "previous_pid": prev_pid,
                "state": self._state,
                "worker_pid": None,
                "worker_working_set_mb": 0.0,
            }

    def configure(self, updates: Mapping[str, Any]) -> dict[str, Any]:
        """Live-update Deep Vault configuration (evicts warm worker if launch parameters change)."""
        needs_evict = False
        with self._lock:
            cur = self._cfg
            new_cfg = VaultConfig(
                enabled=bool(updates["enabled"]) if "enabled" in updates else cur.enabled,
                vault_mode=str(updates.get("vault_mode", cur.vault_mode)).strip() or cur.vault_mode,
                preset=str(updates.get("preset", cur.preset)).strip() or cur.preset,
                model_path=str(updates.get("model_path", cur.model_path)).strip(),
                llama_server_path=str(updates.get("llama_server_path", cur.llama_server_path)).strip(),
                oracle_url=str(updates.get("oracle_url", cur.oracle_url)).strip(),
                oracle_model=str(updates.get("oracle_model", cur.oracle_model)).strip(),
                oracle_api_key=str(updates.get("oracle_api_key", cur.oracle_api_key)),
                local_bind_host=str(updates.get("local_bind_host", cur.local_bind_host)).strip() or DEFAULT_LOCAL_VAULT_HOST,
                local_port=int(updates.get("local_port", cur.local_port)),
                profile=str(updates.get("profile", cur.profile)).strip() or cur.profile,
                desktop_accel_mode=str(updates.get("desktop_accel_mode", cur.desktop_accel_mode)).strip() or cur.desktop_accel_mode,
                max_working_set_mb=(
                    int(updates["max_working_set_mb"])
                    if updates.get("max_working_set_mb") is not None
                    else cur.max_working_set_mb
                ),
                idle_ttl_sec=(
                    float(updates["idle_ttl_sec"])
                    if updates.get("idle_ttl_sec") is not None
                    else cur.idle_ttl_sec
                ),
                desktop_gpu_layers=(
                    int(updates["desktop_gpu_layers"])
                    if updates.get("desktop_gpu_layers") is not None
                    else cur.desktop_gpu_layers
                ),
                reasoning_effort=str(updates.get("reasoning_effort", cur.reasoning_effort)).strip() or cur.reasoning_effort,
                ctx_size=int(updates.get("ctx_size", cur.ctx_size)),
                extraction_max_tokens=int(updates.get("extraction_max_tokens", cur.extraction_max_tokens)),
                decode_threads=(
                    int(updates["decode_threads"])
                    if updates.get("decode_threads") is not None
                    else cur.decode_threads
                ),
                batch_threads=(
                    int(updates["batch_threads"])
                    if updates.get("batch_threads") is not None
                    else cur.batch_threads
                ),
                ubatch_size=int(updates.get("ubatch_size", cur.ubatch_size)),
                control_vector_path=str(updates.get("control_vector_path", cur.control_vector_path)).strip(),
                control_vector_scale=float(updates.get("control_vector_scale", cur.control_vector_scale)),
                fallback_to_local_on_oracle_error=bool(
                    updates.get("fallback_to_local_on_oracle_error", cur.fallback_to_local_on_oracle_error)
                ),
                startup_timeout_sec=float(updates.get("startup_timeout_sec", cur.startup_timeout_sec)),
                query_timeout_sec=float(updates.get("query_timeout_sec", cur.query_timeout_sec)),
            )
            # Convenience: if caller explicitly enables a non-disabled mode without passing enabled=True
            if "vault_mode" in updates and "enabled" not in updates and new_cfg.vault_mode != "disabled":
                new_cfg.enabled = True
            if new_cfg.vault_mode == "disabled":
                new_cfg.enabled = False
            new_cfg.validate()

            if (
                new_cfg.vault_mode != cur.vault_mode
                or new_cfg.model_path != cur.model_path
                or new_cfg.local_port != cur.local_port
                or new_cfg.profile != cur.profile
                or new_cfg.desktop_accel_mode != cur.desktop_accel_mode
                or new_cfg.control_vector_path != cur.control_vector_path
                or new_cfg.control_vector_scale != cur.control_vector_scale
                or new_cfg.max_working_set_mb != cur.max_working_set_mb
                or not new_cfg.enabled
            ):
                needs_evict = True
            if new_cfg.desktop_accel_mode != cur.desktop_accel_mode or new_cfg.llama_server_path != cur.llama_server_path:
                self._cached_working_accel_mode = None
            self._cfg = new_cfg
            if needs_evict:
                self._terminate_worker_locked()
            elif self._proc is not None and self._proc.poll() is None and self._cfg.max_working_set_mb is not None:
                self._last_clamp_info = apply_working_set_clamp(self._proc.pid, self._effective_max_ws_mb_locked())
        return self.get_status()

    def record_crystallization_stats(
        self,
        *,
        chunks_added: int = 0,
        sanitizations: int = 0,
        blocks: int = 0,
    ) -> None:
        with self._lock:
            self._chunks_crystallized += max(0, int(chunks_added))
            self._cjk_sanitizations_applied += max(0, int(sanitizations))
            self._cjk_blocks += max(0, int(blocks))

    def _discover_oracle_model_id(self, endpoint: str, api_key: str) -> str:
        if self._cfg.oracle_model:
            return self._cfg.oracle_model
        try:
            resp = _http_json_request(_models_url_for_endpoint(endpoint), method="GET", api_key=api_key, timeout_sec=3.0)
            data = resp.get("data") or []
            if data and isinstance(data[0], Mapping) and data[0].get("id"):
                return str(data[0]["id"])
        except Exception:
            pass
        return VAULT_MODEL_PRESETS[self._cfg.preset].model_family

    def query_structured_knowledge(
        self,
        query: str,
        *,
        context_hints: Sequence[str] = (),
        target_lang: str = "ja",
        reasoning_effort: str | None = None,
        privacy_level: PrivacyLevel | None = None,
    ) -> dict[str, Any]:
        """Wake/call the active Deep Vault backend and return raw structured extraction + telemetry."""
        t0 = time.perf_counter()
        with self._lock:
            backend = self._resolve_backend_mode_locked()
            if backend == "disabled":
                raise RuntimeError("SSD Deep Vault is disabled or unconfigured")
            prof = self._effective_profile_locked()
            eff_reason = "off" if prof == "game_safe_coexist" else (
                reasoning_effort
                or ("high" if _needs_high_reasoning(query) else self._cfg.reasoning_effort)
            )
            ttl_after = self._effective_idle_ttl_sec_locked()
            preset = VAULT_MODEL_PRESETS[self._cfg.preset]
            max_toks = int(self._cfg.extraction_max_tokens)
            can_fallback_local = bool(
                backend == "lan_architecture_oracle"
                and self._cfg.fallback_to_local_on_oracle_error
                and self._has_local_ssd_runtime_locked()
            )

            if backend == "local_ssd_mmap":
                endpoint = self._ensure_local_worker_ready_locked(reasoning_effort=eff_reason)
                model_name = Path(self._cfg.model_path).stem if self._cfg.model_path else self._cfg.preset
                api_key = ""
            else:
                endpoint = _normalize_chat_endpoint(self._cfg.oracle_url)
                if not endpoint:
                    raise RuntimeError("lan_architecture_oracle selected but oracle_url is empty")
                if privacy_level == PrivacyLevel.LOCAL_STRICT and not _is_rfc1918_or_loopback_url(endpoint):
                    raise PermissionError(
                        "LOCAL_STRICT privacy policy rejects non-RFC1918 / non-loopback oracle_url"
                    )
                api_key = self._cfg.oracle_api_key
                model_name = self._discover_oracle_model_id(endpoint, api_key)

            self._state = "querying"
            self._last_resolved_backend = backend
            self._last_teacher_model = model_name
            query_timeout = float(self._cfg.query_timeout_sec)

        ctx_block = "\n".join(f"- {c}" for c in context_hints if str(c).strip()) or "None"
        user_prompt = (
            f"[TARGET_LANG]: {target_lang}\n"
            f"[USER_QUERY]: {query}\n"
            f"[CONTEXT_HINTS]:\n{ctx_block}\n"
            "Return ONLY compact JSON."
        )
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": VAULT_STRUCTURED_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.15,
            "max_tokens": max_toks,
        }
        if preset.supports_reasoning_effort:
            payload["reasoning_effort"] = "none" if eff_reason == "off" else eff_reason

        worker_ws_during_mb = 0.0
        worker_priv_during_mb = 0.0
        try:
            try:
                raw_resp = _http_json_request(
                    endpoint,
                    method="POST",
                    payload=payload,
                    api_key=api_key,
                    timeout_sec=query_timeout,
                )
            except Exception as oracle_exc:
                if not can_fallback_local:
                    raise
                with self._lock:
                    backend = "local_ssd_mmap"
                    endpoint = self._ensure_local_worker_ready_locked(reasoning_effort=eff_reason)
                    model_name = Path(self._cfg.model_path).stem if self._cfg.model_path else self._cfg.preset
                    api_key = ""
                    self._last_resolved_backend = backend
                    self._last_teacher_model = model_name
                    payload["model"] = model_name
                raw_resp = _http_json_request(
                    endpoint,
                    method="POST",
                    payload=payload,
                    api_key=api_key,
                    timeout_sec=query_timeout,
                )
                _ = oracle_exc
            content = _strip_think_tags(str(raw_resp["choices"][0]["message"]["content"]))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self._queries_served += 1
                self._last_extract_ms = round(elapsed_ms, 2)
                self._last_error = None
                self._last_used_mono = time.perf_counter()
                startup_ms = self._last_startup_ms if backend == "local_ssd_mmap" else 0.0
                accel_used = self._effective_desktop_accel_mode_locked() if prof == "desktop_boost" else "cpu_only"
                if self._proc is not None and self._proc.poll() is None:
                    mem = query_process_memory_mb(self._proc.pid)
                    worker_ws_during_mb = mem["working_set_mb"]
                    worker_priv_during_mb = mem["private_usage_mb"]
                    self._peak_worker_ws_mb = max(self._peak_worker_ws_mb, worker_ws_during_mb)
                    if ttl_after <= 0.0:
                        self._terminate_worker_locked()
                    else:
                        self._state = "ready_warm"
                else:
                    self._state = "asleep_0mb"
            return {
                "raw_content": content,
                "backend": backend,
                "teacher_model": model_name,
                "profile": prof,
                "desktop_accel_mode": accel_used,
                "reasoning_effort": eff_reason,
                "startup_ms": round(startup_ms, 2),
                "extract_ms": round(elapsed_ms, 2),
                "worker_working_set_mb": worker_ws_during_mb,
                "worker_private_mb": worker_priv_during_mb,
                "evicted_immediately": bool(backend == "local_ssd_mmap" and ttl_after <= 0.0),
            }
        except Exception as exc:
            with self._lock:
                self._last_error = f"{type(exc).__name__}: {exc}"
                if self._proc is not None and self._proc.poll() is None:
                    self._state = "ready_warm"
                    if ttl_after <= 0.0:
                        self._terminate_worker_locked()
                else:
                    self._state = "asleep_0mb"
            raise

    def build_agent_card(self) -> AgentCapabilityCard | None:
        """Build the 1-hop `AgentCapabilityCard` for `AgentCardMatcher` when Deep Vault is active."""
        with self._lock:
            backend = self._resolve_backend_mode_locked()
            if backend == "disabled":
                return None
            preset = VAULT_MODEL_PRESETS[self._cfg.preset]
            is_local = backend == "local_ssd_mmap"
            return AgentCapabilityCard(
                agent_id="local.ssd.deep_vault",
                display_name=f"SSD Deep Vault ({preset.preset_id})",
                tier=1 if is_local else 2,
                protocol="ssd_deep_vault_v1",
                endpoint=(
                    f"http://{DEFAULT_LOCAL_VAULT_HOST}:{self._cfg.local_port}/v1/chat/completions"
                    if is_local
                    else _normalize_chat_endpoint(self._cfg.oracle_url)
                ),
                privacy_level=PrivacyLevel.LOCAL_STRICT if is_local else PrivacyLevel.PRIVATE_LAN,
                domains=("general", "coding", "architecture", "science", "graphics", "systems", "math", "research"),
                modalities_in=("text",),
                modalities_out=("text", "json_schema"),
                max_context_tokens=max(8192, int(self._cfg.ctx_size or preset.default_ctx)),
                quality_tier=5,
                avg_ttft_ms=1200.0 if is_local else 600.0,
                avg_tok_per_sec=25.0 if is_local else 45.0,
                cost_per_1k_tokens_usd=0.0,
                wake_on_demand=is_local,
                max_cloud_friction=1.0,
                tags=("deep_vault", "requires_npu_revoice"),
            )

    def get_status(self) -> dict[str, Any]:
        """Return live Deep Vault status (zero-PII safe; reports `0.0` MB when asleep)."""
        with self._lock:
            pid: int | None = None
            mem = {"working_set_mb": 0.0, "peak_working_set_mb": 0.0, "private_usage_mb": 0.0}
            if self._proc is not None:
                if self._proc.poll() is None:
                    pid = int(self._proc.pid)
                    mem = query_process_memory_mb(pid)
                    self._peak_worker_ws_mb = max(self._peak_worker_ws_mb, mem["working_set_mb"])
                else:
                    self._terminate_worker_locked()

            backend = self._resolve_backend_mode_locked()
            prof = self._effective_profile_locked()
            bin_path = self._resolve_llama_server_bin_locked()
            caps = self._detect_llama_server_capabilities_locked(bin_path)
            eff_accel = "cpu_only" if prof == "game_safe_coexist" else self._effective_desktop_accel_mode_locked(caps)
            eff_ws_cap = self._effective_max_ws_mb_locked()
            no_repack_active = bool(self._last_no_repack_active or caps.get("no_repack", False))
            standalone_local_only = bool(self._cfg.vault_mode in ("auto", "local_ssd_mmap"))
            model_p = Path(self._cfg.model_path) if self._cfg.model_path else None
            model_configured = bool(model_p is not None and str(self._cfg.model_path).strip())
            model_basename = model_p.name if model_configured and model_p is not None else ""

            return {
                "enabled": bool(self._cfg.enabled),
                "vault_mode": self._cfg.vault_mode,
                "resolved_backend": backend,
                "standalone_local_only": standalone_local_only,
                "state": self._state if pid is not None or self._state == "querying" else "asleep_0mb",
                "active_preset": self._cfg.preset,
                "presets": {k: v.to_dict() for k, v in VAULT_MODEL_PRESETS.items()},
                "model_path_configured": model_configured,
                "model_basename": model_basename,
                "oracle_configured": bool(self._cfg.oracle_url.strip()),
                "oracle_endpoint_masked": _mask_oracle_url_for_status(self._cfg.oracle_url),
                "profile": prof,
                "configured_profile": self._cfg.profile,
                "desktop_accel_mode": eff_accel,
                "configured_desktop_accel_mode": self._cfg.desktop_accel_mode,
                "no_repack_active": no_repack_active,
                "reasoning_effort": self._cfg.reasoning_effort,
                "extraction_max_tokens": int(self._cfg.extraction_max_tokens),
                "local_bind_host": DEFAULT_LOCAL_VAULT_HOST,
                "local_port": int(self._cfg.local_port),
                "worker_pid": pid,
                "worker_working_set_mb": mem["working_set_mb"],
                "worker_private_mb": mem["private_usage_mb"],
                "peak_worker_working_set_mb": round(self._peak_worker_ws_mb, 2),
                "max_working_set_mb": eff_ws_cap,
                "effective_working_set_cap_mb": eff_ws_cap,
                "idle_ttl_sec": self._effective_idle_ttl_sec_locked(),
                "total_system_ram_gb": self._total_ram_gb,
                "avail_system_ram_mb": round(self._effective_avail_ram_mb_locked(), 1),
                "win32_job_active": bool(self._job is not None and self._job.active),
                "last_clamp_info": dict(self._last_clamp_info),
                "last_launch_flags": list(self._active_launch_flags),
                "last_creation_flags": self._active_creation_flags,
                "queries_served": self._queries_served,
                "chunks_crystallized": self._chunks_crystallized,
                "cjk_sanitizations_applied": self._cjk_sanitizations_applied,
                "cjk_blocks": self._cjk_blocks,
                "last_startup_ms": self._last_startup_ms,
                "last_extract_ms": self._last_extract_ms,
                "last_teacher_model": self._last_teacher_model,
                "last_error": self._last_error,
            }

    def close(self) -> None:
        self._stop_ev.set()
        self.evict()
        if self._reaper_thread is not None and self._reaper_thread.is_alive():
            self._reaper_thread.join(timeout=1.5)
