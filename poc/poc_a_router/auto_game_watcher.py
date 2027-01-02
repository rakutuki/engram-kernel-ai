"""Stage-16D Part 2 (Track 16-7): Hysteresis-Guarded 3D-Game Auto-Coexistence Watcher.

Monitors running processes using zero-subprocess Win32 `CreateToolhelp32Snapshot`
(`TH32CS_SNAPPROCESS`, < 0.5 ms per poll, strict `CloseHandle` cleanup -> 0 leaked handles)
and automatically switches the resident NPU daemon between `balanced` (28L) and `ultra-slim`
(24L, `persist_config=False`) with enter/exit cooldown hysteresis so rapid Godot F5 playtest
restarts never thrash the NPU pipeline.

Hard Invariants:
- Defaults to `enabled = False` (opt-in safe default).
- Automatic switches ALWAYS pass `persist_config=False` so `runtime/gateway_config.json`
  keeps `balanced` as the boot default.
- Manual user `POST /v1/core/switch_profile` during a game session activates
  `manual_override_active = True` and suppresses automatic switching until all watched
  games remain absent for `exit_cooldown_polls` consecutive checks.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import fnmatch
import threading
import time
from typing import Any, Callable, Sequence

TH32CS_SNAPPROCESS = 0x00000002
INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
MAX_PATH = 260

DEFAULT_WATCH_PATTERNS: tuple[str, ...] = (
    "Godot*.exe",
    "UnrealEditor*.exe",
    "Unity.exe",
    "*Beyond_the_Dust*.exe",
)


class PROCESSENTRY32W(ctypes.Structure):
    """64-bit safe Win32 `PROCESSENTRY32W` structure for `Process32FirstW`/`Process32NextW`."""

    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),  # ULONG_PTR (8 bytes on 64-bit Windows)
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * MAX_PATH),
    ]


_KERNEL32_CACHE: Any | None = None


def _get_kernel32() -> Any:
    global _KERNEL32_CACHE
    if _KERNEL32_CACHE is not None:
        return _KERNEL32_CACHE
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32W)]
    k32.Process32NextW.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    k32.GetCurrentProcess.argtypes = []
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetProcessHandleCount.restype = wintypes.BOOL
    _KERNEL32_CACHE = k32
    return k32


def get_current_process_handle_count() -> int:
    """Return the current process Win32 handle count for 0-leak verification."""
    k32 = _get_kernel32()
    cnt = wintypes.DWORD(0)
    if not k32.GetProcessHandleCount(k32.GetCurrentProcess(), ctypes.byref(cnt)):
        return -1
    return int(cnt.value)


def list_running_process_names_win32() -> list[str]:
    """Enumerate running executable basenames via Win32 `CreateToolhelp32Snapshot` (< 0.5 ms, 0 handle leaks)."""
    k32 = _get_kernel32()
    snap = k32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if not snap or snap == INVALID_HANDLE_VALUE:
        raise OSError(f"CreateToolhelp32Snapshot failed (err={ctypes.get_last_error()})")
    names: list[str] = []
    try:
        entry = PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(PROCESSENTRY32W)
        if k32.Process32FirstW(snap, ctypes.byref(entry)):
            while True:
                exe = str(entry.szExeFile or "").strip()
                if exe:
                    names.append(exe)
                if not k32.Process32NextW(snap, ctypes.byref(entry)):
                    break
    finally:
        k32.CloseHandle(snap)
    return names


def match_watched_games(process_names: Sequence[str], patterns: Sequence[str]) -> list[str]:
    """Return sorted unique process names matching any case-insensitive fnmatch pattern."""
    norm_pats = [str(p).strip().lower() for p in patterns if str(p).strip()]
    if not norm_pats:
        return []
    matched: set[str] = set()
    for raw in process_names:
        name = str(raw or "").strip()
        if not name:
            continue
        low = name.lower()
        for pat in norm_pats:
            if fnmatch.fnmatch(low, pat):
                matched.add(name)
                break
    return sorted(matched)


class AutoGameWatcher:
    """Hysteresis-guarded background watcher for automatic `balanced` <-> `ultra-slim` switching."""

    def __init__(
        self,
        *,
        get_core_profile: Callable[[], str],
        switch_core_profile: Callable[[str, bool], dict[str, Any]],
        process_lister: Callable[[], Sequence[str]] | None = None,
        enabled: bool = False,
        watch_patterns: Sequence[str] = DEFAULT_WATCH_PATTERNS,
        poll_interval_sec: float = 5.0,
        enter_polls: int = 2,
        exit_cooldown_polls: int = 3,
    ) -> None:
        self._get_core_profile = get_core_profile
        self._switch_core_profile = switch_core_profile
        self._process_lister: Callable[[], Sequence[str]] = (
            process_lister if process_lister is not None else list_running_process_names_win32
        )

        self._lock = threading.RLock()
        self._enabled = bool(enabled)
        self._watch_patterns: list[str] = [str(p).strip() for p in watch_patterns if str(p).strip()] or list(
            DEFAULT_WATCH_PATTERNS
        )
        self._poll_interval_sec = max(0.2, min(120.0, float(poll_interval_sec)))
        self._enter_polls = max(1, min(30, int(enter_polls)))
        self._exit_cooldown_polls = max(1, min(60, int(exit_cooldown_polls)))

        self._detected_games: list[str] = []
        self._consecutive_game_polls: int = 0
        self._consecutive_absent_polls: int = 0
        self._auto_switched_active: bool = False
        self._pre_game_profile: str | None = None
        self._manual_override_active: bool = False
        self._last_poll_ts: float | None = None
        self._last_poll_ms: float = 0.0
        self._last_action: str = "idle"
        self._last_error: str | None = None
        self._switch_count: int = 0

        self._stop_ev = threading.Event()
        self._wake_ev = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_ev.clear()
            self._wake_ev.clear()
            self._thread = threading.Thread(
                target=self._loop,
                daemon=True,
                name="ek-auto-game-watcher",
            )
            self._thread.start()

    def stop(self, timeout_sec: float = 2.0) -> None:
        self._stop_ev.set()
        self._wake_ev.set()
        with self._lock:
            t = self._thread
            self._thread = None
        if t is not None and t.is_alive():
            t.join(timeout=timeout_sec)

    def _loop(self) -> None:
        while not self._stop_ev.is_set():
            with self._lock:
                enabled = self._enabled
                interval = self._poll_interval_sec
            if enabled:
                try:
                    self.poll_once()
                except Exception as exc:
                    with self._lock:
                        self._last_error = f"{type(exc).__name__}: {exc}"
            self._wake_ev.wait(timeout=interval if enabled else 2.0)
            self._wake_ev.clear()

    def get_config_and_state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self._enabled,
                "watch_patterns": list(self._watch_patterns),
                "poll_interval_sec": self._poll_interval_sec,
                "enter_polls": self._enter_polls,
                "exit_cooldown_polls": self._exit_cooldown_polls,
                "detected_games": list(self._detected_games),
                "consecutive_game_polls": self._consecutive_game_polls,
                "consecutive_absent_polls": self._consecutive_absent_polls,
                "auto_switched_active": self._auto_switched_active,
                "pre_game_profile": self._pre_game_profile,
                "manual_override_active": self._manual_override_active,
                "last_poll_ts": self._last_poll_ts,
                "last_poll_ms": round(self._last_poll_ms, 3),
                "last_action": self._last_action,
                "last_error": self._last_error,
                "switch_count": self._switch_count,
            }

    def configure(
        self,
        *,
        enabled: bool | None = None,
        watch_patterns: Sequence[str] | None = None,
        poll_interval_sec: float | None = None,
        enter_polls: int | None = None,
        exit_cooldown_polls: int | None = None,
        poll_now: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if enabled is not None:
                new_en = bool(enabled)
                if not new_en and self._enabled:
                    # Turning watcher OFF clears transient streaks & override flags safely
                    self._consecutive_game_polls = 0
                    self._consecutive_absent_polls = 0
                    self._manual_override_active = False
                    self._last_action = "disabled"
                self._enabled = new_en
            if watch_patterns is not None:
                cleaned = [str(p).strip() for p in watch_patterns if str(p).strip()]
                if not cleaned:
                    raise ValueError("watch_patterns must contain at least one pattern")
                self._watch_patterns = cleaned
            if poll_interval_sec is not None:
                val = float(poll_interval_sec)
                if not (0.2 <= val <= 120.0):
                    raise ValueError("poll_interval_sec must be within [0.2, 120.0]")
                self._poll_interval_sec = val
            if enter_polls is not None:
                iv = int(enter_polls)
                if not (1 <= iv <= 30):
                    raise ValueError("enter_polls must be within [1, 30]")
                self._enter_polls = iv
            if exit_cooldown_polls is not None:
                iv = int(exit_cooldown_polls)
                if not (1 <= iv <= 60):
                    raise ValueError("exit_cooldown_polls must be within [1, 60]")
                self._exit_cooldown_polls = iv
            should_start = self._enabled and (self._thread is None or not self._thread.is_alive())
        if should_start:
            self.start()
        self._wake_ev.set()
        if poll_now:
            self.poll_once()
        return self.get_config_and_state()

    def notify_manual_profile_switch(self, target_profile: str) -> None:
        """Suppress automatic switching for the remainder of the current game session after manual override."""
        with self._lock:
            game_session_live = bool(
                self._detected_games or self._auto_switched_active or self._consecutive_game_polls > 0
            )
            if game_session_live:
                self._manual_override_active = True
                self._auto_switched_active = False
                self._pre_game_profile = None
                self._last_action = f"manual_override:{target_profile}"

    def poll_once(self) -> dict[str, Any]:
        """Execute one deterministic hysteresis tick (also called by the background polling loop)."""
        t0 = time.perf_counter()
        with self._lock:
            patterns = list(self._watch_patterns)
            enabled = self._enabled

        try:
            procs = list(self._process_lister())
            matched = match_watched_games(procs, patterns)
            poll_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            with self._lock:
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._last_poll_ts = round(time.time(), 3)
                self._last_poll_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return self.get_config_and_state()

        pending_switch_target: str | None = None
        pending_action_label: str | None = None

        with self._lock:
            self._detected_games = matched
            self._last_poll_ts = round(time.time(), 3)
            self._last_poll_ms = poll_ms
            self._last_error = None

            if not enabled:
                self._consecutive_game_polls = 0
                self._consecutive_absent_polls = 0
                return self.get_config_and_state()

            if matched:
                self._consecutive_game_polls += 1
                self._consecutive_absent_polls = 0

                if (
                    (not self._manual_override_active)
                    and (not self._auto_switched_active)
                    and (self._consecutive_game_polls >= self._enter_polls)
                ):
                    cur_prof = str(self._get_core_profile() or "").strip().lower()
                    if cur_prof == "balanced":
                        self._pre_game_profile = cur_prof
                        pending_switch_target = "ultra-slim"
                        pending_action_label = "auto_enter_ultra_slim"
                    elif cur_prof.startswith("tier-m"):
                        self._last_action = "skipped_on_tier_m"
            else:
                self._consecutive_absent_polls += 1
                self._consecutive_game_polls = 0

                if self._consecutive_absent_polls >= self._exit_cooldown_polls:
                    if self._manual_override_active:
                        self._manual_override_active = False
                        self._last_action = "manual_override_cleared"
                    if self._auto_switched_active:
                        restore_prof = self._pre_game_profile or "balanced"
                        cur_prof = str(self._get_core_profile() or "").strip().lower()
                        if cur_prof != restore_prof:
                            pending_switch_target = restore_prof
                            pending_action_label = f"auto_exit_restore_{restore_prof}"
                        else:
                            self._auto_switched_active = False
                            self._pre_game_profile = None
                            self._last_action = f"auto_exit_already_{restore_prof}"

        # Perform actual NPU core switch OUTSIDE watcher lock so status polling never deadlocks
        if pending_switch_target is not None:
            try:
                self._switch_core_profile(pending_switch_target, False)
                with self._lock:
                    if pending_action_label == "auto_enter_ultra_slim":
                        self._auto_switched_active = True
                    else:
                        self._auto_switched_active = False
                        self._pre_game_profile = None
                    self._switch_count += 1
                    self._last_action = str(pending_action_label)
            except Exception as exc:
                with self._lock:
                    self._last_error = f"switch({pending_switch_target}) failed: {type(exc).__name__}: {exc}"
                    if pending_action_label == "auto_enter_ultra_slim":
                        self._pre_game_profile = None
                    self._last_action = "switch_error"

        return self.get_config_and_state()
