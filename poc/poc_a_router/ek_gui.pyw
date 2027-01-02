"""Zero-Dependency Dark-Slate Native Desktop Cockpit GUI (`ek_gui.pyw`).

Stage-23–36 (`v1.0.0` GA) On-Demand Desktop UI Process:
- 100% Python stdlib (`tkinter`, `tkinter.ttk`, `tkinter.filedialog`, `ctypes`, `urllib.request`,
  `threading`, `queue`, `json`, `base64`, `subprocess`, `socket`, `webbrowser`). Zero extra pip packages.
- Memory model: ~18-25 MB while open, 100% (0 MB) released immediately when closed (`[x]`),
  while `ek_tray.pyw` + `ek_daemon.py` continue running silently in the system tray.
- Opens in < 0.2 s showing live NPU boot progress (`GET /v1/status` `startup_phase` / `ready`)
  instead of browser `ERR_CONNECTION_REFUSED`.
- Live 1-click `日本語 <-> English` switching persisted in `runtime/ui_prefs.json` & `/v1/ui/prefs`.
- Strict non-blocking Tk UI loop: all loopback HTTP calls run on worker threads with explicit
  `ProxyHandler({})` so OS/browser proxy settings never interfere with `127.0.0.1`.
"""

from __future__ import annotations

import argparse
import base64
import ctypes
from ctypes import wintypes
import json
import os
import queue
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent


def _load_ui_i18n_lightweight() -> Any:
    """Import sibling `ui_i18n.py` directly without triggering heavy `poc_a_router/__init__.py` imports."""
    import importlib.util

    existing = sys.modules.get("ek_ui_i18n")
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location("ek_ui_i18n", SCRIPT_DIR / "ui_i18n.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load ui_i18n.py from {SCRIPT_DIR}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ek_ui_i18n"] = mod
    spec.loader.exec_module(mod)
    return mod


_i18n = _load_ui_i18n_lightweight()
load_ui_prefs = _i18n.load_ui_prefs
normalize_lang = _i18n.normalize_lang
save_ui_prefs = _i18n.save_ui_prefs
t = _i18n.t

DEFAULT_GUI_MUTEX_NAME = r"Local\EngramKernelNativeGui_v07"
TRAY_MUTEX_NAME = r"Local\EngramKernelTraySupervisor_v04"
GUI_TITLE_MARKER = "Engram Kernel Cockpit"
ERROR_ALREADY_EXISTS = 183
SW_RESTORE = 9
SYNCHRONIZE = 0x00100000

# Official Dark-Slate Architecture Palette
PALETTE: dict[str, str] = {
    "bg": "#0B1120",
    "surface": "#162033",
    "input": "#0F172A",
    "border": "#334155",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "sky": "#38BDF8",
    "emerald": "#34D399",
    "violet": "#A78BFA",
    "amber": "#FBBF24",
    "red": "#F87171",
    "btn_hover": "#1E2D45",
}


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _enable_high_dpi_awareness() -> None:
    """Enable Per-Monitor v2 DPI awareness on Windows so fonts render crisp on HiDPI screens."""
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 == -4
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
            if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
                return
        if hasattr(user32, "SetProcessDPIAware"):
            user32.SetProcessDPIAware()
    except Exception:
        pass


def _focus_existing_gui_window(title_marker: str = GUI_TITLE_MARKER) -> bool:
    """Bring an already-running Native Desktop Cockpit window to the foreground on Windows."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
        user32.FindWindowW.restype = wintypes.HWND
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.ShowWindow.restype = wintypes.BOOL
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.IsWindowVisible.argtypes = [wintypes.HWND]
        user32.IsWindowVisible.restype = wintypes.BOOL

        # Fast exact-title lookup for both JA and EN titles first
        found_hwnd = 0
        for lang_code in ("ja", "en"):
            hwnd = int(user32.FindWindowW(None, t("app_title", lang_code)) or 0)
            if hwnd:
                found_hwnd = hwnd
                break

        if not found_hwnd:
            ENUM_PROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            matches: list[int] = []

            def _cb(hwnd: int, _lparam: int) -> bool:
                if not user32.IsWindowVisible(hwnd):
                    return True
                ln = user32.GetWindowTextLengthW(hwnd)
                if ln <= 0:
                    return True
                buf = ctypes.create_unicode_buffer(ln + 1)
                user32.GetWindowTextW(hwnd, buf, ln + 1)
                if title_marker in buf.value:
                    matches.append(int(hwnd))
                    return False
                return True

            user32.EnumWindows(ENUM_PROC(_cb), 0)
            if matches:
                found_hwnd = matches[0]

        if found_hwnd:
            user32.ShowWindow(found_hwnd, SW_RESTORE)
            user32.SetForegroundWindow(found_hwnd)
            return True
    except Exception:
        pass
    return False


class _GuiSingleInstanceMutex:
    """Win32 Named Mutex preventing duplicate Native GUI windows."""

    def __init__(self, name: str = DEFAULT_GUI_MUTEX_NAME) -> None:
        self.name = str(name)
        self._handle: int | None = None
        self.already_exists = False

    def acquire(self) -> bool:
        if sys.platform != "win32":
            return True
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        ctypes.set_last_error(0)
        h = kernel32.CreateMutexW(None, False, self.name)
        err = ctypes.get_last_error()
        if not h:
            return True
        self._handle = int(h)
        if err == ERROR_ALREADY_EXISTS:
            self.already_exists = True
            return False
        self.already_exists = False
        return True

    def release(self) -> None:
        if self._handle and sys.platform == "win32":
            try:
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
                kernel32.CloseHandle.restype = wintypes.BOOL
                kernel32.CloseHandle(wintypes.HANDLE(self._handle))
            except Exception:
                pass
            self._handle = None


def _is_win32_mutex_present(name: str) -> bool:
    if sys.platform != "win32":
        return False
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.OpenMutexW.restype = wintypes.HANDLE
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL
        h = kernel32.OpenMutexW(SYNCHRONIZE, False, name)
        if h:
            kernel32.CloseHandle(h)
            return True
    except Exception:
        pass
    return False


def _is_tcp_port_open(host: str, port: int, timeout_sec: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_sec):
            return True
    except OSError:
        return False


def _spawn_tray_minimized(repo_root: Path = REPO_ROOT) -> bool:
    """Spawn `ek_tray.pyw --enable-hotkeys --minimized` cleanly via pythonw.exe."""
    pyw = repo_root / "poc" / ".venv" / "Scripts" / "pythonw.exe"
    if not pyw.is_file():
        pyw = Path(sys.executable)
    tray_script = repo_root / "poc" / "poc_a_router" / "ek_tray.pyw"
    if not tray_script.is_file():
        return False
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        subprocess.Popen(
            [str(pyw), str(tray_script), "--enable-hotkeys", "--minimized"],
            cwd=str(repo_root),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=flags,
        )
        return True
    except Exception:
        return False


def _open_web_studio_in_browser(ui_url: str) -> str:
    """Launch Web Mod Studio (`/ui`) in Edge `--app` mode on Windows or default browser."""
    if sys.platform == "win32":
        for cand in (
            shutil.which("msedge"),
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        ):
            if cand and Path(cand).is_file():
                flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )
                subprocess.Popen(
                    [str(cand), f"--app={ui_url}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=flags,
                )
                return f"edge_app:{cand}"
    webbrowser.open(ui_url, new=2)
    return "default_browser"


def _resolve_default_port(repo_root: Path = REPO_ROOT) -> int:
    cfg_p = repo_root / "runtime" / "gateway_config.json"
    if cfg_p.is_file():
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            if cfg.get("port") is not None:
                return int(cfg["port"])
        except Exception:
            pass
    return 18080


class _DirectLoopbackHttp:
    """Zero-proxy loopback HTTP helper (`ProxyHandler({})`) immune to system/browser proxy configs."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request_json(
        self,
        path: str,
        *,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
        timeout_sec: float = 5.0,
    ) -> tuple[int, dict[str, Any]]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return int(resp.status), json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except Exception:
                parsed = {"error": f"http_{err.code}", "message": raw[:300]}
            return int(err.code), parsed


class EngramNativeCockpitApp:
    """Dark-Slate Tkinter/ttk Native Desktop Cockpit App (`~20 MB` open, `0 MB` closed)."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 18080,
        repo_root: Path = REPO_ROOT,
        initial_lang: str | None = None,
        withdraw: bool = False,
        poll_interval_sec: float = 1.0,
        offline_grace_sec: float = 6.0,
        mutex: _GuiSingleInstanceMutex | None = None,
    ) -> None:
        self.host = str(host or "127.0.0.1")
        self.port = int(port)
        self.repo_root = Path(repo_root).resolve()
        self.base_url = f"http://{self.host}:{self.port}"
        self.ui_url = f"{self.base_url}/ui"
        self.http = _DirectLoopbackHttp(self.base_url)
        self.withdraw = bool(withdraw)
        self.poll_interval_sec = max(0.1, float(poll_interval_sec))
        self.offline_grace_sec = max(0.5, float(offline_grace_sec))
        self._mutex = mutex

        saved = load_ui_prefs(self.repo_root)
        self.lang: str = normalize_lang(initial_lang) if initial_lang else str(saved.get("lang", "ja"))

        self._started_mono = time.perf_counter()
        self._stop_event = threading.Event()
        self._ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._closed = False
        self._last_status: dict[str, Any] = {}
        self._last_ready = False
        self._initial_data_loaded = False
        self._status_state = "starting"  # starting | online | offline | error
        self._boot_elapsed_s = 0.0
        self._boot_phase = "loading_core"
        self._boot_detail = ""
        self._boot_error = ""
        self._updating_vars = False
        self._slot_a_id: str | None = None
        self._slot_b_id: str | None = None
        self._cvec_id: str | None = None
        self._slot_a_name = ""
        self._slot_b_name = ""
        self._cvec_name = ""
        self._shelf_items_by_id: dict[str, dict[str, Any]] = {}
        self._glossary_entries: dict[str, dict[str, Any]] = {}
        self._last_lang_switch_ms: float = 0.0

        self.root = tk.Tk()
        if self.withdraw:
            # Withdraw BEFORE any layout/update_idletasks so headless CI produces 0 window flashes.
            self.root.withdraw()
        self.root.title(t("app_title", self.lang))
        self.root.geometry("980x760")
        self.root.minsize(840, 640)
        self.root.configure(bg=PALETTE["bg"])
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self._configure_styles()
        self._build_layout()
        self.apply_language()
        self._render_header_and_boot_banner()

        if not self.withdraw:
            self.root.deiconify()

        self._poll_thread = threading.Thread(target=self._poll_status_loop, daemon=True, name="ek-gui-poll")
        self._poll_thread.start()
        self._after_id: str | None = self.root.after(100, self._drain_ui_queue)

    # ------------------------------------------------------------------
    # Styling & Layout
    # ------------------------------------------------------------------

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        font_family = "Yu Gothic UI" if sys.platform == "win32" else "TkDefaultFont"
        self._font_family = font_family
        style.configure(".", background=PALETTE["bg"], foreground=PALETTE["text"], font=(font_family, 10))
        style.configure("TFrame", background=PALETTE["bg"])
        style.configure("Card.TFrame", background=PALETTE["surface"], relief="flat")
        style.configure("Header.TFrame", background=PALETTE["surface"])
        style.configure("Footer.TFrame", background=PALETTE["surface"])
        style.configure("TLabel", background=PALETTE["bg"], foreground=PALETTE["text"], font=(font_family, 10))
        style.configure("Card.TLabel", background=PALETTE["surface"], foreground=PALETTE["text"], font=(font_family, 10))
        style.configure("Muted.TLabel", background=PALETTE["bg"], foreground=PALETTE["muted"], font=(font_family, 9))
        style.configure("CardMuted.TLabel", background=PALETTE["surface"], foreground=PALETTE["muted"], font=(font_family, 9))
        style.configure("Title.TLabel", background=PALETTE["surface"], foreground=PALETTE["text"], font=(font_family, 13, "bold"))
        style.configure("Section.TLabel", background=PALETTE["surface"], foreground=PALETTE["sky"], font=(font_family, 10, "bold"))

        style.configure(
            "Dark.TButton",
            background=PALETTE["input"],
            foreground=PALETTE["text"],
            bordercolor=PALETTE["border"],
            lightcolor=PALETTE["border"],
            darkcolor=PALETTE["border"],
            padding=(10, 5),
            font=(font_family, 9, "bold"),
        )
        style.map(
            "Dark.TButton",
            background=[("active", PALETTE["btn_hover"]), ("disabled", PALETTE["bg"])],
            foreground=[("disabled", PALETTE["muted"])],
        )
        style.configure(
            "Accent.TButton",
            background="#0284C7",
            foreground="#F8FAFC",
            bordercolor=PALETTE["sky"],
            padding=(12, 6),
            font=(font_family, 9, "bold"),
        )
        style.map(
            "Accent.TButton",
            background=[("active", "#0EA5E9"), ("disabled", PALETTE["border"])],
        )
        style.configure(
            "Emerald.TButton",
            background="#059669",
            foreground="#F8FAFC",
            bordercolor=PALETTE["emerald"],
            padding=(12, 6),
            font=(font_family, 9, "bold"),
        )
        style.map("Emerald.TButton", background=[("active", "#10B981")])
        style.configure(
            "Violet.TButton",
            background="#7C3AED",
            foreground="#F8FAFC",
            bordercolor=PALETTE["violet"],
            padding=(10, 6),
            font=(font_family, 9, "bold"),
        )
        style.map("Violet.TButton", background=[("active", "#8B5CF6")])
        style.configure(
            "Lang.TButton",
            background="#1E293B",
            foreground=PALETTE["sky"],
            bordercolor=PALETTE["sky"],
            padding=(10, 4),
            font=(font_family, 9, "bold"),
        )
        style.map("Lang.TButton", background=[("active", "#334155")])

        style.configure(
            "Card.TCheckbutton",
            background=PALETTE["surface"],
            foreground=PALETTE["text"],
            font=(font_family, 9),
        )
        style.map("Card.TCheckbutton", background=[("active", PALETTE["surface"])])

        style.configure(
            "Dark.TEntry",
            fieldbackground=PALETTE["input"],
            foreground=PALETTE["text"],
            insertcolor=PALETTE["text"],
            bordercolor=PALETTE["border"],
            padding=(6, 4),
        )
        style.configure(
            "Dark.TCombobox",
            fieldbackground=PALETTE["input"],
            background=PALETTE["surface"],
            foreground=PALETTE["text"],
            bordercolor=PALETTE["border"],
        )
        style.configure(
            "Dark.TNotebook",
            background=PALETTE["bg"],
            borderwidth=0,
            tabmargins=(8, 6, 8, 0),
        )
        style.configure(
            "Dark.TNotebook.Tab",
            background=PALETTE["surface"],
            foreground=PALETTE["muted"],
            padding=(14, 7),
            font=(font_family, 10, "bold"),
            borderwidth=0,
        )
        style.map(
            "Dark.TNotebook.Tab",
            background=[("selected", "#1E293B"), ("active", PALETTE["btn_hover"])],
            foreground=[("selected", PALETTE["sky"]), ("active", PALETTE["text"])],
        )
        style.configure(
            "Dark.Treeview",
            background=PALETTE["input"],
            fieldbackground=PALETTE["input"],
            foreground=PALETTE["text"],
            bordercolor=PALETTE["border"],
            rowheight=26,
            font=(font_family, 9),
        )
        style.configure(
            "Dark.Treeview.Heading",
            background=PALETTE["surface"],
            foreground=PALETTE["muted"],
            bordercolor=PALETTE["border"],
            font=(font_family, 9, "bold"),
        )
        style.map("Dark.Treeview", background=[("selected", "#1E3A5F")], foreground=[("selected", "#F8FAFC")])
        style.configure(
            "Boot.Horizontal.TProgressbar",
            troughcolor=PALETTE["input"],
            background=PALETTE["amber"],
            bordercolor=PALETTE["border"],
            lightcolor=PALETTE["amber"],
            darkcolor=PALETTE["amber"],
        )
        style.configure("Dark.Horizontal.TScale", background=PALETTE["surface"], troughcolor=PALETTE["input"])

    def _build_layout(self) -> None:
        # 1. Top Status Header
        header = ttk.Frame(self.root, style="Header.TFrame", padding=(14, 10))
        header.pack(fill="x", side="top")

        left_hdr = ttk.Frame(header, style="Header.TFrame")
        left_hdr.pack(side="left", fill="x", expand=True)

        self.lbl_brand = ttk.Label(left_hdr, style="Title.TLabel")
        self.lbl_brand.pack(side="left")

        self.lbl_status_pill = tk.Label(
            left_hdr,
            text="",
            bg="#3B2F12",
            fg=PALETTE["amber"],
            font=(self._font_family, 9, "bold"),
            padx=10,
            pady=3,
            bd=0,
        )
        self.lbl_status_pill.pack(side="left", padx=(12, 8))

        self.btn_start_daemon = ttk.Button(
            left_hdr,
            style="Accent.TButton",
            command=self._on_start_daemon_click,
        )

        right_hdr = ttk.Frame(header, style="Header.TFrame")
        right_hdr.pack(side="right")
        self.btn_lang_toggle = ttk.Button(
            right_hdr,
            style="Lang.TButton",
            command=self.toggle_language,
        )
        self.btn_lang_toggle.pack(side="right")

        # 2. Live Boot Progress Banner (packed right below header when starting/error)
        self.boot_frame = tk.Frame(self.root, bg="#1F2937", highlightbackground=PALETTE["amber"], highlightthickness=1)
        boot_inner = tk.Frame(self.boot_frame, bg="#1F2937", padx=14, pady=8)
        boot_inner.pack(fill="x")
        self.lbl_boot_title = tk.Label(
            boot_inner,
            text="",
            bg="#1F2937",
            fg=PALETTE["amber"],
            font=(self._font_family, 10, "bold"),
            anchor="w",
        )
        self.lbl_boot_title.pack(fill="x")
        self.lbl_boot_detail = tk.Label(
            boot_inner,
            text="",
            bg="#1F2937",
            fg=PALETTE["muted"],
            font=(self._font_family, 9),
            anchor="w",
        )
        self.lbl_boot_detail.pack(fill="x", pady=(2, 4))
        self.boot_progress = ttk.Progressbar(
            boot_inner,
            mode="indeterminate",
            style="Boot.Horizontal.TProgressbar",
        )
        self.boot_progress.pack(fill="x")
        self._boot_banner_visible = False

        # 3. Footer Reassurance Caption (packed side="bottom" BEFORE expanding notebook so it never clips!)
        footer = ttk.Frame(self.root, style="Footer.TFrame", padding=(14, 7))
        footer.pack(fill="x", side="bottom")
        self.lbl_footer_note = ttk.Label(footer, style="CardMuted.TLabel")
        self.lbl_footer_note.pack(side="left")
        self.lbl_footer_right = ttk.Label(footer, style="CardMuted.TLabel")
        self.lbl_footer_right.pack(side="right")

        # 4. Main 5-Tab Notebook
        self.notebook = ttk.Notebook(self.root, style="Dark.TNotebook")
        self.notebook.pack(fill="both", expand=True, padx=10, pady=(6, 4))

        self.tab_overview = ttk.Frame(self.notebook, padding=10)
        self.tab_mods = ttk.Frame(self.notebook, padding=10)
        self.tab_vault = ttk.Frame(self.notebook, padding=10)
        self.tab_translate = ttk.Frame(self.notebook, padding=10)
        self.tab_doctor = ttk.Frame(self.notebook, padding=10)
        self.tab_jobs = ttk.Frame(self.notebook, padding=10)

        self.notebook.add(self.tab_overview, text="")
        self.notebook.add(self.tab_mods, text="")
        self.notebook.add(self.tab_vault, text="")
        self.notebook.add(self.tab_translate, text="")
        self.notebook.add(self.tab_doctor, text="")
        self.notebook.add(self.tab_jobs, text="")

        self._build_tab_overview()
        self._build_tab_mods()
        self._build_tab_vault()
        self._build_tab_translate()
        self._build_tab_doctor()
        self._build_tab_jobs()

    def _build_tab_overview(self) -> None:
        # Core Profile Card
        core_card = ttk.Frame(self.tab_overview, style="Card.TFrame", padding=12)
        core_card.pack(fill="x", pady=(0, 8))
        self.lbl_sec_core = ttk.Label(core_card, style="Section.TLabel")
        self.lbl_sec_core.pack(anchor="w")

        btn_row_s = ttk.Frame(core_card, style="Card.TFrame")
        btn_row_s.pack(fill="x", pady=(8, 4))
        self.btn_core_bal = ttk.Button(
            btn_row_s,
            style="Accent.TButton",
            command=lambda: self._on_switch_core("balanced"),
        )
        self.btn_core_bal.pack(side="left", padx=(0, 6))
        self.btn_core_slim = ttk.Button(
            btn_row_s,
            style="Emerald.TButton",
            command=lambda: self._on_switch_core("ultra-slim"),
        )
        self.btn_core_slim.pack(side="left")

        btn_row_m = ttk.Frame(core_card, style="Card.TFrame")
        btn_row_m.pack(fill="x", pady=(0, 4))
        self.btn_core_tier_m_4b = ttk.Button(
            btn_row_m,
            style="Violet.TButton",
            command=lambda: self._on_switch_core("tier-m-4b"),
        )
        self.btn_core_tier_m_4b.pack(side="left", padx=(0, 6))
        self.btn_core_tier_m_8b = ttk.Button(
            btn_row_m,
            style="Violet.TButton",
            command=lambda: self._on_switch_core("tier-m-8b"),
        )
        self.btn_core_tier_m_8b.pack(side="left")
        self.lbl_core_meta = ttk.Label(core_card, style="CardMuted.TLabel")
        self.lbl_core_meta.pack(anchor="w")
        self.lbl_v1_telemetry = ttk.Label(core_card, style="CardMuted.TLabel")
        self.lbl_v1_telemetry.pack(anchor="w", pady=(2, 0))

        # Runtime Toggles Card
        tog_card = ttk.Frame(self.tab_overview, style="Card.TFrame", padding=12)
        tog_card.pack(fill="x", pady=(0, 8))
        self.lbl_sec_toggles = ttk.Label(tog_card, style="Section.TLabel")
        self.lbl_sec_toggles.pack(anchor="w", pady=(0, 6))

        self.var_auto_game = tk.BooleanVar(value=False)
        self.var_turbo = tk.BooleanVar(value=False)
        self.var_voice_cap = tk.BooleanVar(value=False)
        self.var_tts_mute = tk.BooleanVar(value=False)

        self.chk_auto_game = ttk.Checkbutton(
            tog_card,
            variable=self.var_auto_game,
            style="Card.TCheckbutton",
            command=self._on_toggle_auto_game,
        )
        self.chk_auto_game.pack(anchor="w", pady=2)

        self.chk_turbo = ttk.Checkbutton(
            tog_card,
            variable=self.var_turbo,
            style="Card.TCheckbutton",
            command=self._on_toggle_turbo,
        )
        self.chk_turbo.pack(anchor="w", pady=2)

        self.chk_voice_cap = ttk.Checkbutton(
            tog_card,
            variable=self.var_voice_cap,
            style="Card.TCheckbutton",
            command=self._on_toggle_voice_capture,
        )
        self.chk_voice_cap.pack(anchor="w", pady=2)

        self.chk_tts_mute = ttk.Checkbutton(
            tog_card,
            variable=self.var_tts_mute,
            style="Card.TCheckbutton",
            command=self._on_toggle_tts_mute,
        )
        self.chk_tts_mute.pack(anchor="w", pady=2)

        hud_row = ttk.Frame(tog_card, style="Card.TFrame")
        hud_row.pack(fill="x", pady=(6, 0))
        self.btn_ocr_now = ttk.Button(hud_row, style="Accent.TButton", command=self._on_ocr_now)
        self.btn_ocr_now.pack(side="left", padx=(0, 8))
        self.btn_clear_hud = ttk.Button(hud_row, style="Dark.TButton", command=self._on_clear_hud)
        self.btn_clear_hud.pack(side="left", padx=(0, 8))
        self.lbl_hud_note = ttk.Label(hud_row, style="CardMuted.TLabel")
        self.lbl_hud_note.pack(side="left", padx=(4, 0))

        # Quick NPU Test Prompt Card
        chat_card = ttk.Frame(self.tab_overview, style="Card.TFrame", padding=12)
        chat_card.pack(fill="both", expand=True)
        chat_hdr = ttk.Frame(chat_card, style="Card.TFrame")
        chat_hdr.pack(fill="x", pady=(0, 6))
        self.lbl_sec_chat = ttk.Label(chat_hdr, style="Section.TLabel")
        self.lbl_sec_chat.pack(side="left")
        self.lbl_chat_meta = ttk.Label(chat_hdr, style="CardMuted.TLabel")
        self.lbl_chat_meta.pack(side="right")

        prompt_row = ttk.Frame(chat_card, style="Card.TFrame")
        prompt_row.pack(fill="x", pady=(0, 6))
        self.ent_chat = ttk.Entry(prompt_row, style="Dark.TEntry")
        self.ent_chat.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.ent_chat.bind("<Return>", lambda _e: self._on_send_chat())
        self.btn_chat_send = ttk.Button(prompt_row, style="Accent.TButton", command=self._on_send_chat)
        self.btn_chat_send.pack(side="right")

        self.txt_chat_out = tk.Text(
            chat_card,
            height=7,
            bg=PALETTE["input"],
            fg=PALETTE["text"],
            insertbackground=PALETTE["text"],
            relief="flat",
            wrap="word",
            font=(self._font_family, 10),
            padx=8,
            pady=6,
            state="disabled",
        )
        self.txt_chat_out.pack(fill="both", expand=True)

    def _build_tab_mods(self) -> None:
        # Pack bottom 2-Slot LoRA Mixer card FIRST (side="bottom") so Apply / Normalize buttons NEVER clip!
        mixer_card = ttk.Frame(self.tab_mods, style="Card.TFrame", padding=(12, 10))
        mixer_card.pack(side="bottom", fill="x", pady=(8, 0))
        mx_hdr = ttk.Frame(mixer_card, style="Card.TFrame")
        mx_hdr.pack(fill="x", pady=(0, 6))
        self.lbl_sec_mixer = ttk.Label(mx_hdr, style="Section.TLabel")
        self.lbl_sec_mixer.pack(side="left")
        self.lbl_lora_budget = tk.Label(
            mx_hdr,
            text="",
            bg=PALETTE["surface"],
            fg=PALETTE["emerald"],
            font=(self._font_family, 9, "bold"),
        )
        self.lbl_lora_budget.pack(side="right")

        self.var_alpha_a = tk.DoubleVar(value=0.0)
        self.var_alpha_b = tk.DoubleVar(value=0.0)
        self.var_cvec = tk.DoubleVar(value=0.0)

        self.lbl_slot_a = ttk.Label(mixer_card, style="Card.TLabel")
        self.lbl_slot_a.pack(anchor="w")
        row_a = ttk.Frame(mixer_card, style="Card.TFrame")
        row_a.pack(fill="x", pady=(0, 3))
        self.scale_a = ttk.Scale(
            row_a, from_=0.0, to=1.2, variable=self.var_alpha_a, style="Dark.Horizontal.TScale",
            command=lambda _v: self._update_budget_label(),
        )
        self.scale_a.pack(side="left", fill="x", expand=True)
        self.lbl_val_a = ttk.Label(row_a, text="0.00", width=6, style="Card.TLabel")
        self.lbl_val_a.pack(side="right", padx=(6, 0))

        self.lbl_slot_b = ttk.Label(mixer_card, style="Card.TLabel")
        self.lbl_slot_b.pack(anchor="w")
        row_b = ttk.Frame(mixer_card, style="Card.TFrame")
        row_b.pack(fill="x", pady=(0, 3))
        self.scale_b = ttk.Scale(
            row_b, from_=0.0, to=1.2, variable=self.var_alpha_b, style="Dark.Horizontal.TScale",
            command=lambda _v: self._update_budget_label(),
        )
        self.scale_b.pack(side="left", fill="x", expand=True)
        self.lbl_val_b = ttk.Label(row_b, text="0.00", width=6, style="Card.TLabel")
        self.lbl_val_b.pack(side="right", padx=(6, 0))

        self.lbl_cvec = ttk.Label(mixer_card, style="Card.TLabel")
        self.lbl_cvec.pack(anchor="w")
        row_c = ttk.Frame(mixer_card, style="Card.TFrame")
        row_c.pack(fill="x", pady=(0, 8))
        self.scale_c = ttk.Scale(
            row_c, from_=0.0, to=0.25, variable=self.var_cvec, style="Dark.Horizontal.TScale",
            command=lambda _v: self._update_budget_label(),
        )
        self.scale_c.pack(side="left", fill="x", expand=True)
        self.lbl_val_c = ttk.Label(row_c, text="0.000", width=6, style="Card.TLabel")
        self.lbl_val_c.pack(side="right", padx=(6, 0))

        mx_btns = ttk.Frame(mixer_card, style="Card.TFrame")
        mx_btns.pack(fill="x", pady=(2, 2))
        self.btn_apply_mixer = ttk.Button(mx_btns, style="Accent.TButton", command=self._on_apply_mixer)
        self.btn_apply_mixer.pack(side="left", padx=(0, 8))
        self.btn_norm_budget = ttk.Button(mx_btns, style="Dark.TButton", command=self._on_normalize_budget)
        self.btn_norm_budget.pack(side="left")

        # Top Mod Shelf Card expands cleanly in remaining space above mixer_card
        shelf_card = ttk.Frame(self.tab_mods, style="Card.TFrame", padding=(12, 10))
        shelf_card.pack(side="top", fill="both", expand=True)

        hdr = ttk.Frame(shelf_card, style="Card.TFrame")
        hdr.pack(fill="x", pady=(0, 6))
        self.lbl_sec_mods = ttk.Label(hdr, style="Section.TLabel")
        self.lbl_sec_mods.pack(side="left")
        self.lbl_mod_feedback = ttk.Label(hdr, style="CardMuted.TLabel")
        self.lbl_mod_feedback.pack(side="right")

        mod_btns = ttk.Frame(shelf_card, style="Card.TFrame")
        mod_btns.pack(side="bottom", fill="x", pady=(8, 0))
        self.btn_mod_mount = ttk.Button(mod_btns, style="Accent.TButton", command=self._on_mount_selected_mod)
        self.btn_mod_mount.pack(side="left", padx=(0, 6))
        self.btn_mod_unmount = ttk.Button(mod_btns, style="Dark.TButton", command=self._on_unmount_selected_mod)
        self.btn_mod_unmount.pack(side="left", padx=(0, 6))
        self.btn_mod_refresh = ttk.Button(mod_btns, style="Dark.TButton", command=self._refresh_shelf_async)
        self.btn_mod_refresh.pack(side="left", padx=(0, 6))
        self.btn_mod_lint = ttk.Button(mod_btns, style="Violet.TButton", command=self._on_lint_selected_mod)
        self.btn_mod_lint.pack(side="left", padx=(0, 6))
        self.btn_mod_import = ttk.Button(mod_btns, style="Emerald.TButton", command=self._on_import_zip)
        self.btn_mod_import.pack(side="right")

        tree_wrap = ttk.Frame(shelf_card, style="Card.TFrame")
        tree_wrap.pack(side="top", fill="both", expand=True)
        self.tree_mods = ttk.Treeview(
            tree_wrap,
            columns=("mod_id", "name", "tier", "mode"),
            show="headings",
            style="Dark.Treeview",
            height=6,
        )
        self.tree_mods.column("mod_id", width=220, anchor="w")
        self.tree_mods.column("name", width=260, anchor="w")
        self.tree_mods.column("tier", width=110, anchor="center")
        self.tree_mods.column("mode", width=90, anchor="center")
        mods_scroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree_mods.yview)
        self.tree_mods.configure(yscrollcommand=mods_scroll.set)
        mods_scroll.pack(side="right", fill="y")
        self.tree_mods.pack(side="left", fill="both", expand=True)

    def _build_tab_translate(self) -> None:
        tr_card = ttk.Frame(self.tab_translate, style="Card.TFrame", padding=12)
        tr_card.pack(fill="x", pady=(0, 8))

        tr_top = ttk.Frame(tr_card, style="Card.TFrame")
        tr_top.pack(fill="x", pady=(0, 6))
        self.lbl_sec_tr = ttk.Label(tr_top, style="Section.TLabel")
        self.lbl_sec_tr.pack(side="left")
        self.lbl_tr_meta = ttk.Label(tr_top, style="CardMuted.TLabel")
        self.lbl_tr_meta.pack(side="right")

        dir_row = ttk.Frame(tr_card, style="Card.TFrame")
        dir_row.pack(fill="x", pady=(0, 6))
        self.lbl_tr_dir = ttk.Label(dir_row, style="Card.TLabel")
        self.lbl_tr_dir.pack(side="left", padx=(0, 6))
        self.var_tr_dir = tk.StringVar(value="en_ja")
        self.cmb_tr_dir = ttk.Combobox(dir_row, state="readonly", width=26, style="Dark.TCombobox")
        self.cmb_tr_dir.pack(side="left", padx=(0, 8))
        self.btn_translate = ttk.Button(dir_row, style="Accent.TButton", command=self._on_translate)
        self.btn_translate.pack(side="left")

        panes = ttk.Frame(tr_card, style="Card.TFrame")
        panes.pack(fill="x")
        panes.columnconfigure(0, weight=1)
        panes.columnconfigure(1, weight=1)

        self.lbl_tr_in = ttk.Label(panes, style="CardMuted.TLabel")
        self.lbl_tr_in.grid(row=0, column=0, sticky="w")
        self.lbl_tr_out = ttk.Label(panes, style="CardMuted.TLabel")
        self.lbl_tr_out.grid(row=0, column=1, sticky="w", padx=(8, 0))

        self.txt_tr_in = tk.Text(
            panes, height=4, bg=PALETTE["input"], fg=PALETTE["text"],
            insertbackground=PALETTE["text"], relief="flat", wrap="word", font=(self._font_family, 10), padx=6, pady=4,
        )
        self.txt_tr_in.grid(row=1, column=0, sticky="nsew", pady=(2, 0))
        self.txt_tr_out = tk.Text(
            panes, height=4, bg=PALETTE["input"], fg=PALETTE["sky"],
            insertbackground=PALETTE["text"], relief="flat", wrap="word", font=(self._font_family, 10), padx=6, pady=4,
            state="disabled",
        )
        self.txt_tr_out.grid(row=1, column=1, sticky="nsew", padx=(8, 0), pady=(2, 0))

        # Dynamic Glossary Card
        gl_card = ttk.Frame(self.tab_translate, style="Card.TFrame", padding=12)
        gl_card.pack(fill="both", expand=True)
        gl_hdr = ttk.Frame(gl_card, style="Card.TFrame")
        gl_hdr.pack(fill="x", pady=(0, 6))
        self.lbl_sec_gl = ttk.Label(gl_hdr, style="Section.TLabel")
        self.lbl_sec_gl.pack(side="left")
        self.lbl_gl_feedback = ttk.Label(gl_hdr, style="CardMuted.TLabel")
        self.lbl_gl_feedback.pack(side="right")

        form_row = ttk.Frame(gl_card, style="Card.TFrame")
        form_row.pack(fill="x", pady=(0, 6))
        self.lbl_gl_src = ttk.Label(form_row, style="Card.TLabel")
        self.lbl_gl_src.pack(side="left", padx=(0, 4))
        self.ent_gl_src = ttk.Entry(form_row, width=18, style="Dark.TEntry")
        self.ent_gl_src.pack(side="left", padx=(0, 8))
        self.lbl_gl_tgt = ttk.Label(form_row, style="Card.TLabel")
        self.lbl_gl_tgt.pack(side="left", padx=(0, 4))
        self.ent_gl_tgt = ttk.Entry(form_row, width=18, style="Dark.TEntry")
        self.ent_gl_tgt.pack(side="left", padx=(0, 8))
        self.lbl_gl_scope = ttk.Label(form_row, style="Card.TLabel")
        self.lbl_gl_scope.pack(side="left", padx=(0, 4))
        self.ent_gl_scope = ttk.Entry(form_row, width=12, style="Dark.TEntry")
        self.ent_gl_scope.insert(0, "global")
        self.ent_gl_scope.pack(side="left", padx=(0, 8))
        self.btn_gl_add = ttk.Button(form_row, style="Accent.TButton", command=self._on_add_glossary)
        self.btn_gl_add.pack(side="left", padx=(0, 6))
        self.btn_gl_del = ttk.Button(form_row, style="Dark.TButton", command=self._on_delete_glossary)
        self.btn_gl_del.pack(side="left")

        self.tree_glossary = ttk.Treeview(
            gl_card,
            columns=("src", "tgt", "scope"),
            show="headings",
            style="Dark.Treeview",
            height=6,
        )
        self.tree_glossary.column("src", width=220, anchor="w")
        self.tree_glossary.column("tgt", width=220, anchor="w")
        self.tree_glossary.column("scope", width=130, anchor="center")
        self.tree_glossary.pack(fill="both", expand=True)

    def _build_tab_doctor(self) -> None:
        # Pack bottom tools_card FIRST (side="bottom") so action buttons never clip on HiDPI displays.
        tools_card = ttk.Frame(self.tab_doctor, style="Card.TFrame", padding=12)
        tools_card.pack(side="bottom", fill="x", pady=(8, 0))
        self.lbl_sec_tools = ttk.Label(tools_card, style="Section.TLabel")
        self.lbl_sec_tools.pack(anchor="w", pady=(0, 6))
        t_row = ttk.Frame(tools_card, style="Card.TFrame")
        t_row.pack(fill="x", pady=(0, 6))
        self.btn_open_log = ttk.Button(t_row, style="Dark.TButton", command=self._on_open_daemon_log)
        self.btn_open_log.pack(side="left", padx=(0, 8))
        self.btn_open_web = ttk.Button(t_row, style="Accent.TButton", command=self._on_open_web_studio)
        self.btn_open_web.pack(side="left")
        self.lbl_tools_hint = ttk.Label(tools_card, style="CardMuted.TLabel")
        self.lbl_tools_hint.pack(anchor="w")

        doc_card = ttk.Frame(self.tab_doctor, style="Card.TFrame", padding=12)
        doc_card.pack(side="top", fill="both", expand=True)

        hdr = ttk.Frame(doc_card, style="Card.TFrame")
        hdr.pack(fill="x", pady=(0, 6))
        self.lbl_sec_doc = ttk.Label(hdr, style="Section.TLabel")
        self.lbl_sec_doc.pack(side="left")
        self.btn_doc_refresh = ttk.Button(hdr, style="Accent.TButton", command=self._refresh_doctor_async)
        self.btn_doc_refresh.pack(side="right")

        self.tree_doctor = ttk.Treeview(
            doc_card,
            columns=("check", "status", "summary"),
            show="headings",
            style="Dark.Treeview",
            height=7,
        )
        self.tree_doctor.column("check", width=180, anchor="w")
        self.tree_doctor.column("status", width=90, anchor="center")
        self.tree_doctor.column("summary", width=520, anchor="w")
        self.tree_doctor.tag_configure("ok", foreground=PALETTE["emerald"])
        self.tree_doctor.tag_configure("warn", foreground=PALETTE["amber"])
        self.tree_doctor.tag_configure("error", foreground=PALETTE["red"])
        self.tree_doctor.pack(fill="both", expand=True)

    def _build_tab_vault(self) -> None:
        # Deep Vault Status & Quick Evict Card
        st_card = ttk.Frame(self.tab_vault, style="Card.TFrame", padding=12)
        st_card.pack(fill="x", pady=(0, 8))
        self.lbl_sec_vault = ttk.Label(st_card, style="Section.TLabel")
        self.lbl_sec_vault.pack(anchor="w")

        badge_row = ttk.Frame(st_card, style="Card.TFrame")
        badge_row.pack(fill="x", pady=(8, 6))
        self.lbl_vault_state_badge = tk.Label(
            badge_row,
            text="",
            bg="#15322A",
            fg=PALETTE["emerald"],
            font=(self._font_family, 9, "bold"),
            padx=10,
            pady=3,
            bd=0,
        )
        self.lbl_vault_state_badge.pack(side="left", padx=(0, 8))

        self.lbl_vault_profile_badge = tk.Label(
            badge_row,
            text="",
            bg="#1E293B",
            fg=PALETTE["sky"],
            font=(self._font_family, 9, "bold"),
            padx=10,
            pady=3,
            bd=0,
        )
        self.lbl_vault_profile_badge.pack(side="left", padx=(0, 8))

        self.btn_vault_evict = ttk.Button(badge_row, style="Accent.TButton", command=self._on_vault_evict)
        self.btn_vault_evict.pack(side="right", padx=(6, 0))
        self.btn_vault_refresh = ttk.Button(badge_row, command=self._refresh_vault_topics_async)
        self.btn_vault_refresh.pack(side="right")

        self.lbl_vault_summary = ttk.Label(st_card, style="CardMuted.TLabel", wraplength=760)
        self.lbl_vault_summary.pack(anchor="w", pady=(2, 0))

        # Crystallized Topics Card
        topics_card = ttk.Frame(self.tab_vault, style="Card.TFrame", padding=12)
        topics_card.pack(fill="both", expand=True)
        self.lbl_sec_vault_topics = ttk.Label(topics_card, style="Section.TLabel")
        self.lbl_sec_vault_topics.pack(anchor="w")

        cols = ("slug", "title", "chunks", "preview")
        self.tree_vault_topics = ttk.Treeview(
            topics_card,
            columns=cols,
            show="headings",
            style="Dark.Treeview",
            height=9,
        )
        self.tree_vault_topics.column("slug", width=155, anchor="w")
        self.tree_vault_topics.column("title", width=180, anchor="w")
        self.tree_vault_topics.column("chunks", width=75, anchor="center")
        self.tree_vault_topics.column("preview", width=330, anchor="w")
        self.tree_vault_topics.pack(fill="both", expand=True, pady=(8, 8))

        act_row = ttk.Frame(topics_card, style="Card.TFrame")
        act_row.pack(fill="x")
        self.btn_vault_export = ttk.Button(act_row, style="Accent.TButton", command=self._on_vault_export)
        self.btn_vault_export.pack(side="left", padx=(0, 8))
        self.btn_vault_promote = ttk.Button(act_row, style="Emerald.TButton", command=self._on_vault_promote)
        self.btn_vault_promote.pack(side="left", padx=(0, 8))
        self.btn_vault_forget = ttk.Button(act_row, command=self._on_vault_forget)
        self.btn_vault_forget.pack(side="left", padx=(0, 8))
        self.lbl_vault_feedback = ttk.Label(act_row, style="CardMuted.TLabel")
        self.lbl_vault_feedback.pack(side="left", padx=(8, 0))
        self._last_vault_status: dict[str, Any] = {}

    def _build_tab_jobs(self) -> None:
        jobs_card = ttk.Frame(self.tab_jobs, style="Card.TFrame", padding=12)
        jobs_card.pack(fill="both", expand=True)

        hdr = ttk.Frame(jobs_card, style="Card.TFrame")
        hdr.pack(fill="x", pady=(0, 6))
        self.lbl_sec_jobs = ttk.Label(hdr, style="Section.TLabel")
        self.lbl_sec_jobs.pack(side="left")
        self.lbl_jobs_feedback = ttk.Label(hdr, style="CardMuted.TLabel")
        self.lbl_jobs_feedback.pack(side="right")

        self.lbl_turn_taking = ttk.Label(jobs_card, style="CardMuted.TLabel")
        self.lbl_turn_taking.pack(anchor="w", pady=(0, 8))

        act_row = ttk.Frame(jobs_card, style="Card.TFrame")
        act_row.pack(side="bottom", fill="x", pady=(8, 0))
        self.btn_jobs_refresh = ttk.Button(act_row, style="Accent.TButton", command=self._refresh_jobs_async)
        self.btn_jobs_refresh.pack(side="left", padx=(0, 8))
        self.btn_job_cancel = ttk.Button(act_row, style="Dark.TButton", command=self._on_cancel_selected_job)
        self.btn_job_cancel.pack(side="left", padx=(0, 8))
        self.btn_jobs_flush = ttk.Button(act_row, style="Emerald.TButton", command=self._on_flush_job_notifications)
        self.btn_jobs_flush.pack(side="left")

        tree_wrap = ttk.Frame(jobs_card, style="Card.TFrame")
        tree_wrap.pack(side="top", fill="both", expand=True)
        self.tree_jobs = ttk.Treeview(
            tree_wrap,
            columns=("job_id", "state", "lane", "progress"),
            show="headings",
            style="Dark.Treeview",
            height=10,
        )
        self.tree_jobs.column("job_id", width=165, anchor="w")
        self.tree_jobs.column("state", width=110, anchor="center")
        self.tree_jobs.column("lane", width=120, anchor="center")
        self.tree_jobs.column("progress", width=340, anchor="w")
        jobs_scroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree_jobs.yview)
        self.tree_jobs.configure(yscrollcommand=jobs_scroll.set)
        jobs_scroll.pack(side="right", fill="y")
        self.tree_jobs.pack(side="left", fill="both", expand=True)
        self._last_turn_taking: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Live Bilingual Language Switching (`ja` <-> `en`)
    # ------------------------------------------------------------------

    def set_language(self, lang: str, *, persist: bool = True) -> float:
        """Switch all labels/tabs/window title live in < 50 ms without restarting the daemon."""
        t0 = time.perf_counter()
        self.lang = normalize_lang(lang)
        self.apply_language()
        self._render_header_and_boot_banner()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._last_lang_switch_ms = elapsed_ms
        if persist:
            try:
                save_ui_prefs(self.repo_root, {"lang": self.lang})
            except Exception:
                pass
            self._run_async(
                lambda: self.http.request_json("/v1/ui/prefs", method="POST", payload={"lang": self.lang}, timeout_sec=1.5),
                None,
            )
        return elapsed_ms

    def toggle_language(self) -> float:
        return self.set_language("en" if self.lang == "ja" else "ja", persist=True)

    def apply_language(self) -> None:
        L = self.lang
        self.root.title(t("app_title", L))
        self.lbl_brand.configure(text=t("brand_title", L))
        self.btn_lang_toggle.configure(text=t("lang_toggle_btn", L))
        self.btn_start_daemon.configure(text=t("btn_start_daemon", L))
        self.lbl_footer_note.configure(text=t("footer_tray_note", L))
        self.lbl_footer_right.configure(text=t("footer_port_info", L, url=self.base_url))

        self.notebook.tab(0, text=t("tab_overview", L))
        self.notebook.tab(1, text=t("tab_mods", L))
        self.notebook.tab(2, text=t("tab_vault", L))
        self.notebook.tab(3, text=t("tab_translate", L))
        self.notebook.tab(4, text=t("tab_doctor", L))
        self.notebook.tab(5, text=t("tab_jobs", L))

        # Tab 1
        self.lbl_sec_core.configure(text=t("sec_core_profile", L))
        self.btn_core_bal.configure(text=t("btn_core_balanced", L))
        self.btn_core_slim.configure(text=t("btn_core_ultraslim", L))
        self.btn_core_tier_m_4b.configure(text=t("btn_core_tier_m_4b", L))
        self.btn_core_tier_m_8b.configure(text=t("btn_core_tier_m_8b", L))
        self.lbl_sec_toggles.configure(text=t("sec_runtime_toggles", L))
        self.chk_auto_game.configure(text=t("chk_auto_game", L))
        self.chk_turbo.configure(text=t("chk_turbo", L))
        self.chk_voice_cap.configure(text=t("chk_voice_capture", L))
        self.chk_tts_mute.configure(text=t("chk_tts_mute", L))
        self.btn_ocr_now.configure(text=t("btn_ocr_now", L))
        self.btn_clear_hud.configure(text=t("btn_clear_hud", L))
        self.lbl_hud_note.configure(text=t("chk_hud_note", L))
        self.lbl_sec_chat.configure(text=t("sec_quick_chat", L))
        self.btn_chat_send.configure(text=t("btn_send", L))
        if not self.lbl_chat_meta.cget("text"):
            self.lbl_chat_meta.configure(text=t("chat_ready_hint", L))

        # Tab 2
        self.lbl_sec_mods.configure(text=t("sec_mod_shelf", L))
        self.tree_mods.heading("mod_id", text=t("col_mod_id", L))
        self.tree_mods.heading("name", text=t("col_mod_name", L))
        self.tree_mods.heading("tier", text=t("col_mod_tier", L))
        self.tree_mods.heading("mode", text=t("col_mod_mode", L))
        self.btn_mod_mount.configure(text=t("btn_mod_mount", L))
        self.btn_mod_unmount.configure(text=t("btn_mod_unmount", L))
        self.btn_mod_refresh.configure(text=t("btn_mod_refresh", L))
        self.btn_mod_lint.configure(text=t("btn_mod_lint", L))
        self.btn_mod_import.configure(text=t("btn_mod_import", L))
        self.lbl_sec_mixer.configure(text=t("sec_lora_mixer", L))
        self.btn_apply_mixer.configure(text=t("btn_apply_mixer", L))
        self.btn_norm_budget.configure(text=t("btn_normalize_budget", L))
        self._update_mixer_labels()

        # Tab 3
        self.lbl_sec_tr.configure(text=t("sec_quick_translate", L))
        self.lbl_tr_dir.configure(text=t("lbl_tr_dir", L))
        cur_idx = self.cmb_tr_dir.current() if self.cmb_tr_dir.current() in (0, 1) else 0
        self.cmb_tr_dir.configure(values=[t("dir_en_ja", L), t("dir_ja_en", L)])
        self.cmb_tr_dir.current(cur_idx)
        self.btn_translate.configure(text=t("btn_translate", L))
        self.lbl_tr_in.configure(text=t("lbl_tr_input", L))
        self.lbl_tr_out.configure(text=t("lbl_tr_output", L))
        self.lbl_sec_gl.configure(text=t("sec_glossary", L))
        self.lbl_gl_src.configure(text=t("lbl_gl_src", L))
        self.lbl_gl_tgt.configure(text=t("lbl_gl_tgt", L))
        self.lbl_gl_scope.configure(text=t("lbl_gl_scope", L))
        self.btn_gl_add.configure(text=t("btn_gl_add", L))
        self.btn_gl_del.configure(text=t("btn_gl_delete", L))
        self.tree_glossary.heading("src", text=t("col_gl_src", L))
        self.tree_glossary.heading("tgt", text=t("col_gl_tgt", L))
        self.tree_glossary.heading("scope", text=t("col_gl_scope", L))

        # Tab 4
        self.lbl_sec_doc.configure(text=t("sec_doctor", L))
        self.tree_doctor.heading("check", text=t("col_doc_check", L))
        self.tree_doctor.heading("status", text=t("col_doc_status", L))
        self.tree_doctor.heading("summary", text=t("col_doc_summary", L))
        self.btn_doc_refresh.configure(text=t("btn_doctor_refresh", L))
        self.lbl_sec_tools.configure(text=t("sec_tools", L))
        self.btn_open_log.configure(text=t("btn_open_log", L))
        self.btn_open_web.configure(text=t("btn_open_web_studio", L))
        self.lbl_tools_hint.configure(text=t("lbl_tools_hint", L))

        # Deep Vault Tab
        self.lbl_sec_vault.configure(text=t("sec_vault_status", L))
        self.btn_vault_evict.configure(text=t("btn_vault_evict", L))
        self.btn_vault_refresh.configure(text=t("btn_vault_refresh", L))
        self.lbl_sec_vault_topics.configure(text=t("sec_vault_topics", L))
        self.tree_vault_topics.heading("slug", text=t("col_vault_slug", L))
        self.tree_vault_topics.heading("title", text=t("col_vault_title", L))
        self.tree_vault_topics.heading("chunks", text=t("col_vault_chunks", L))
        self.tree_vault_topics.heading("preview", text=t("col_vault_preview", L))
        self.btn_vault_export.configure(text=t("btn_vault_export", L))
        self.btn_vault_promote.configure(text=t("btn_vault_promote", L))
        self.btn_vault_forget.configure(text=t("btn_vault_forget", L))
        self._render_vault_status_badges(self._last_vault_status)

        # Track C Jobs Tab
        self.lbl_sec_jobs.configure(text=t("sec_jobs_status", L))
        self.btn_jobs_refresh.configure(text=t("btn_jobs_refresh", L))
        self.btn_job_cancel.configure(text=t("btn_job_cancel", L))
        self.btn_jobs_flush.configure(text=t("btn_jobs_flush", L))
        self.tree_jobs.heading("job_id", text=t("col_job_id", L))
        self.tree_jobs.heading("state", text=t("col_job_state", L))
        self.tree_jobs.heading("lane", text=t("col_job_lane", L))
        self.tree_jobs.heading("progress", text=t("col_job_progress", L))
        self._render_turn_taking_label(self._last_turn_taking)

    # ------------------------------------------------------------------
    # Background Polling & Non-Blocking Worker Queue
    # ------------------------------------------------------------------

    def _run_async(self, fn: Callable[[], Any], on_done: Callable[[Any, Exception | None], None] | None) -> None:
        def _worker() -> None:
            try:
                res = fn()
                if on_done is not None and not self._stop_event.is_set():
                    self._ui_queue.put(("callback", (on_done, res, None)))
            except Exception as exc:
                if on_done is not None and not self._stop_event.is_set():
                    self._ui_queue.put(("callback", (on_done, None, exc)))

        threading.Thread(target=_worker, daemon=True, name="ek-gui-worker").start()

    def _poll_status_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                code, st = self.http.request_json("/v1/status", method="GET", timeout_sec=1.2)
                if code == 200 and isinstance(st, dict):
                    self._ui_queue.put(("status", st))
                else:
                    self._ui_queue.put(("conn_err", f"HTTP {code}"))
            except Exception as exc:
                self._ui_queue.put(("conn_err", str(exc)))
            wait_s = 0.25 if (self._status_state == "starting") else self.poll_interval_sec
            self._stop_event.wait(wait_s)

    def _drain_ui_queue(self) -> None:
        if self._closed:
            return
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "status":
                    self._handle_status_update(payload)
                elif kind == "conn_err":
                    self._handle_conn_error(str(payload))
                elif kind == "callback":
                    cb, res, err = payload
                    try:
                        cb(res, err)
                    except Exception:
                        pass
        except queue.Empty:
            pass

        if self._status_state == "starting":
            # Keep elapsed timer smooth while waiting for NPU boot
            if self._boot_elapsed_s <= 0.0:
                self._boot_elapsed_s = time.perf_counter() - self._started_mono
            self._render_header_and_boot_banner()

        if not self._closed:
            self._after_id = self.root.after(120, self._drain_ui_queue)

    def _handle_conn_error(self, _err: str) -> None:
        elapsed = time.perf_counter() - self._started_mono
        self._boot_elapsed_s = elapsed
        if elapsed < self.offline_grace_sec and not self._last_ready:
            self._status_state = "starting"
            self._boot_phase = "connecting"
            self._boot_detail = f"Waiting for {self.base_url}..."
        else:
            self._status_state = "offline"
            self._last_ready = False
        self._render_header_and_boot_banner()

    def _handle_status_update(self, st: dict[str, Any]) -> None:
        self._last_status = st
        ready = st.get("ready")
        st_str = str(st.get("status") or "ok").lower()
        phase = str(st.get("startup_phase") or ("ready" if ready is not False else "loading_core")).lower()

        if ready is False or st_str == "starting" or phase in ("loading_core", "warming_up", "error"):
            self._last_ready = False
            self._boot_phase = phase
            self._boot_elapsed_s = float(st.get("startup_elapsed_ms", 0.0)) / 1000.0
            self._boot_detail = str(st.get("startup_detail") or "")
            if st_str == "error" or phase == "error":
                self._status_state = "error"
                self._boot_error = str(st.get("startup_error") or self._boot_detail or "Startup error")
            else:
                self._status_state = "starting"
            self._render_header_and_boot_banner()
            return

        # Online / Ready
        was_ready = self._last_ready
        self._last_ready = True
        self._status_state = "online"
        self._render_header_and_boot_banner()
        self._sync_controls_from_status(st)

        if not was_ready or not self._initial_data_loaded:
            self._initial_data_loaded = True
            self._refresh_shelf_async()
            self._refresh_vault_topics_async()
            self._refresh_glossary_async()
            self._refresh_doctor_async()
            self._refresh_jobs_async()

    def _render_header_and_boot_banner(self) -> None:
        L = self.lang
        st = self._last_status

        if self._status_state == "online":
            c_prof = str(st.get("core_profile") or "balanced").lower()
            if c_prof == "ultra-slim":
                prof_txt = "Ultra-Slim 24L"
            elif c_prof == "tier-m-4b":
                prof_txt = "Tier-M 4B 36L"
            elif c_prof == "tier-m-8b":
                prof_txt = "Tier-M 8B 36L"
            elif c_prof == "balanced":
                prof_txt = "Balanced 28L"
            else:
                prof_txt = c_prof
            dev_info = st.get("device_info") or {}
            dev_txt = str(st.get("device") or dev_info.get("device_full_name") or "NPU")[:28]
            fallback = bool(dev_info.get("fallback_active", False))
            if fallback:
                pill_bg, pill_fg = "#3B2F12", PALETTE["amber"]
            elif c_prof == "ultra-slim":
                pill_bg, pill_fg = "#0D3326", PALETTE["emerald"]
            elif c_prof.startswith("tier-m"):
                pill_bg, pill_fg = "#2A1F47", PALETTE["violet"]
            else:
                pill_bg, pill_fg = "#0C2D42", PALETTE["sky"]
            pill_text = f"● {t('status_online', L)} · {dev_txt} · {prof_txt} (:{self.port})"
            self.lbl_status_pill.configure(text=pill_text, bg=pill_bg, fg=pill_fg)
            self.btn_start_daemon.pack_forget()
            self._set_boot_banner_visible(False)
            return

        if self._status_state == "starting":
            self.lbl_status_pill.configure(
                text=f"● {t('status_starting', L)}",
                bg="#3B2F12",
                fg=PALETTE["amber"],
            )
            self.btn_start_daemon.pack_forget()
            el = max(0.0, self._boot_elapsed_s)
            if self._boot_phase == "warming_up":
                b_title = t("boot_banner_warmup", L, elapsed=el)
            elif self._boot_phase == "connecting":
                b_title = t("boot_banner_connecting", L, elapsed=el)
            else:
                b_title = t("boot_banner_title", L, elapsed=el)
            self.lbl_boot_title.configure(text=b_title, fg=PALETTE["amber"])
            self.lbl_boot_detail.configure(text=self._boot_detail)
            self.boot_frame.configure(highlightbackground=PALETTE["amber"])
            self._set_boot_banner_visible(True, animate=True)
            return

        if self._status_state == "error":
            self.lbl_status_pill.configure(
                text=f"● {t('status_error', L)}",
                bg="#3F1515",
                fg=PALETTE["red"],
            )
            self.btn_start_daemon.pack(side="left", padx=(6, 0))
            self.lbl_boot_title.configure(
                text=t("boot_banner_error", L, error=self._boot_error),
                fg=PALETTE["red"],
            )
            self.lbl_boot_detail.configure(text=self._boot_detail)
            self.boot_frame.configure(highlightbackground=PALETTE["red"])
            self._set_boot_banner_visible(True, animate=False)
            return

        # Offline
        self.lbl_status_pill.configure(
            text=f"● {t('status_offline', L)}",
            bg="#3F1515",
            fg=PALETTE["red"],
        )
        self.btn_start_daemon.pack(side="left", padx=(6, 0))
        self._set_boot_banner_visible(False)

    def _set_boot_banner_visible(self, visible: bool, *, animate: bool = True) -> None:
        if visible:
            if not self._boot_banner_visible:
                self.boot_frame.pack(fill="x", padx=10, pady=(6, 0), before=self.notebook)
                self._boot_banner_visible = True
            if animate:
                try:
                    self.boot_progress.start(14)
                except Exception:
                    pass
            else:
                try:
                    self.boot_progress.stop()
                except Exception:
                    pass
        else:
            if self._boot_banner_visible:
                try:
                    self.boot_progress.stop()
                except Exception:
                    pass
                self.boot_frame.pack_forget()
                self._boot_banner_visible = False

    def _sync_controls_from_status(self, st: dict[str, Any]) -> None:
        self._updating_vars = True
        try:
            c_prof = str(st.get("core_profile") or "balanced")
            dev = str(st.get("device") or "-")
            mem = (st.get("memory_mb") or {}).get("working_set_mb", 0.0)
            mods_n = len(st.get("mods") or [])
            self.lbl_core_meta.configure(
                text=t("lbl_core_active", self.lang, profile=c_prof, device=dev, ram_mb=float(mem), mods=mods_n)
            )
            abi_v = str(st.get("egm_abi_version") or "1.0")
            schema_v = str(st.get("aimod_schema_version") or "1.0")
            er = st.get("engram_residency") or {}
            er_mode = str(er.get("mode") or "dram_prefetch")
            er_pinned = int(er.get("pinned_total_bytes", 0) or 0)
            er_txt = f"{er_mode} ({er_pinned / 1024.0:.1f} KB)" if er_pinned > 0 else er_mode
            aj = st.get("async_jobs") or {}
            aj_active = int(aj.get("active_jobs", aj.get("active_count", 0)) or 0)
            aj_pending = int(aj.get("held_notifications", aj.get("pending_notifications", 0)) or 0)
            self.lbl_v1_telemetry.configure(
                text=t(
                    "lbl_v1_telemetry",
                    self.lang,
                    abi=abi_v,
                    schema=schema_v,
                    engram=er_txt,
                    active=aj_active,
                    pending=aj_pending,
                )
            )
            sw_supported = bool(st.get("core_switch_supported", True))
            avail_list = st.get("available_core_profiles") or []
            avail_map = {
                str(p.get("profile_name") or "").lower(): bool(p.get("model_exists", False))
                for p in avail_list
                if isinstance(p, dict)
            }
            for pname, btn in (
                ("balanced", self.btn_core_bal),
                ("ultra-slim", self.btn_core_slim),
                ("tier-m-4b", self.btn_core_tier_m_4b),
                ("tier-m-8b", self.btn_core_tier_m_8b),
            ):
                if not sw_supported:
                    enabled = False
                elif avail_map:
                    enabled = avail_map.get(pname, False)
                else:
                    enabled = not pname.startswith("tier-m")
                btn.configure(state=("normal" if enabled else "disabled"))
            ag = st.get("auto_game") or {}
            tb = st.get("turbo_status") or {}
            vc = st.get("voice") or {}
            self.var_auto_game.set(bool(ag.get("enabled", False)))
            self.var_turbo.set(bool(tb.get("turbo_enabled", False)))
            self.var_voice_cap.set(bool(vc.get("capture_active", False)))
            self.var_tts_mute.set(bool(vc.get("tts_muted", False)))

            slots = st.get("active_lora_slots") or {}
            sa = slots.get("base_lang")
            sb = slots.get("domain")
            cvecs = st.get("active_cvec_mods") or []
            self._slot_a_id = str(sa["mod_id"]) if isinstance(sa, dict) and sa.get("mod_id") else None
            self._slot_b_id = str(sb["mod_id"]) if isinstance(sb, dict) and sb.get("mod_id") else None
            self._slot_a_name = str(sa.get("display_name") or sa.get("mod_id") or "") if isinstance(sa, dict) else ""
            self._slot_b_name = str(sb.get("display_name") or sb.get("mod_id") or "") if isinstance(sb, dict) else ""
            if isinstance(sa, dict):
                self.var_alpha_a.set(float(sa.get("alpha", 0.0)))
            else:
                self.var_alpha_a.set(0.0)
            if isinstance(sb, dict):
                self.var_alpha_b.set(float(sb.get("alpha", 0.0)))
            else:
                self.var_alpha_b.set(0.0)
            if cvecs and isinstance(cvecs[0], dict):
                self._cvec_id = str(cvecs[0].get("mod_id") or "") or None
                self._cvec_name = str(cvecs[0].get("display_name") or cvecs[0].get("mod_id") or "")
                self.var_cvec.set(float(cvecs[0].get("weight", 0.0)))
            else:
                self._cvec_id = None
                self._cvec_name = ""
                self.var_cvec.set(0.0)
            self._update_mixer_labels()
            dv = st.get("deep_vault") or {}
            self._last_vault_status = dict(dv) if isinstance(dv, dict) else {}
            self._render_vault_status_badges(self._last_vault_status)
        finally:
            self._updating_vars = False

    def _render_vault_status_badges(self, dv: dict[str, Any]) -> None:
        L = self.lang
        v_state = str(dv.get("state") or "asleep_0mb")
        ws_mb = float(dv.get("worker_working_set_mb", 0.0) or 0.0)
        if v_state == "starting":
            st_txt = t("vault_state_starting", L)
            st_bg, st_fg = "#3B2F12", PALETTE["amber"]
        elif v_state == "querying":
            st_txt = t("vault_state_querying", L, mb=ws_mb)
            st_bg, st_fg = "#3B2F12", PALETTE["amber"]
        elif v_state == "ready_warm":
            st_txt = t("vault_state_ready", L, mb=ws_mb)
            st_bg, st_fg = "#1E293B", PALETTE["sky"]
        else:
            st_txt = t("vault_state_asleep", L)
            st_bg, st_fg = "#15322A", PALETTE["emerald"]
        self.lbl_vault_state_badge.configure(text=st_txt, bg=st_bg, fg=st_fg)

        prof = str(dv.get("profile") or "desktop_boost")
        cap_mb = int(dv.get("effective_working_set_cap_mb", dv.get("max_working_set_mb", 12288)) or 12288)
        accel_raw = str(dv.get("desktop_accel_mode") or "hybrid_cmoe")
        accel_key = (
            "vault_accel_hybrid_cmoe"
            if accel_raw == "hybrid_cmoe"
            else ("vault_accel_full_gpu" if accel_raw == "full_gpu" else "vault_accel_cpu_only")
        )
        if prof == "game_safe_coexist":
            prof_txt = t("vault_profile_game", L, cap_gb=cap_mb / 1024.0)
        else:
            prof_txt = t("vault_profile_desktop", L, accel=t(accel_key, L), cap=cap_mb)
        self.lbl_vault_profile_badge.configure(text=prof_txt)

        self.lbl_vault_summary.configure(
            text=t(
                "vault_summary_line",
                L,
                mode=str(dv.get("vault_mode") or "disabled"),
                preset=str(dv.get("active_preset") or "qwen4_35b_a3b"),
                queries=int(dv.get("queries_served", 0) or 0),
                chunks=int(dv.get("chunks_crystallized", 0) or 0),
                sanitized=int(dv.get("cjk_sanitizations_applied", 0) or 0),
            )
        )

    def _refresh_vault_topics_async(self) -> None:
        def _done(res: Any, err: Exception | None) -> None:
            if err is not None or not isinstance(res, tuple):
                return
            code, data = res
            if code != 200 or not isinstance(data, dict):
                return
            for iid in self.tree_vault_topics.get_children():
                self.tree_vault_topics.delete(iid)
            for item in data.get("topics") or []:
                slug = str(item.get("topic_slug") or "")
                title = str(item.get("topic_title") or slug)
                cnt = int(item.get("chunk_count", 0) or 0)
                prev = str(item.get("preview") or "")
                self.tree_vault_topics.insert("", "end", values=(slug, title, cnt, prev))

        self._run_async(lambda: self.http.request_json("/v1/vault/topics", method="GET", timeout_sec=3.0), _done)

    def _on_vault_evict(self) -> None:
        def _done(res: Any, err: Exception | None) -> None:
            if err is not None:
                self.lbl_vault_feedback.configure(text=str(err))
                return
            code, data = res
            if code != 200:
                self.lbl_vault_feedback.configure(text=str(data.get("message") or f"HTTP {code}"))
                return
            self.lbl_vault_feedback.configure(text=t("msg_vault_evicted", self.lang))

        self._run_async(
            lambda: self.http.request_json("/v1/vault/evict", method="POST", payload={}, timeout_sec=5.0),
            _done,
        )

    def _selected_vault_slug(self) -> str:
        sel = self.tree_vault_topics.selection()
        if not sel:
            return ""
        vals = self.tree_vault_topics.item(sel[0], "values")
        return str(vals[0]) if vals else ""

    def _on_vault_export(self) -> None:
        slug = self._selected_vault_slug()
        if not slug:
            self.lbl_vault_feedback.configure(text=t("msg_vault_select_topic", self.lang))
            return

        def _done(res: Any, err: Exception | None) -> None:
            if err is not None:
                self.lbl_vault_feedback.configure(text=str(err))
                return
            code, data = res
            if code != 200:
                self.lbl_vault_feedback.configure(text=str(data.get("message") or f"HTTP {code}"))
                return
            mod_id = str((data or {}).get("mod_id") or f"user.vault.{slug}")
            self.lbl_vault_feedback.configure(text=t("msg_vault_exported", self.lang, mod_id=mod_id))
            self._refresh_shelf_async()

        self._run_async(
            lambda: self.http.request_json(
                "/v1/vault/export_aimod", method="POST", payload={"topic_slug": slug}, timeout_sec=15.0
            ),
            _done,
        )

    def _on_vault_promote(self) -> None:
        slug = self._selected_vault_slug()
        payload: dict[str, Any] = {
            "topics": [slug] if slug else "*",
            "register_to_shelf": True,
            "export_zip": False,
        }
        if slug:
            payload["mod_id"] = f"user.promoted.{slug}"

        def _done(res: Any, err: Exception | None) -> None:
            if err is not None:
                self.lbl_vault_feedback.configure(text=str(err))
                return
            code, data = res
            if code != 200:
                self.lbl_vault_feedback.configure(text=str(data.get("message") or f"HTTP {code}"))
                return
            mod_id = str((data or {}).get("mod_id") or payload.get("mod_id") or "promoted.aimod")
            self.lbl_vault_feedback.configure(text=t("msg_vault_promoted", self.lang, mod_id=mod_id))
            self._refresh_shelf_async()

        self._run_async(
            lambda: self.http.request_json(
                "/v1/crystallized/promote", method="POST", payload=payload, timeout_sec=20.0
            ),
            _done,
        )

    def _on_vault_forget(self) -> None:
        slug = self._selected_vault_slug()
        if not slug:
            self.lbl_vault_feedback.configure(text=t("msg_vault_select_topic", self.lang))
            return

        def _done(res: Any, err: Exception | None) -> None:
            if err is not None:
                self.lbl_vault_feedback.configure(text=str(err))
                return
            code, data = res
            if code != 200:
                self.lbl_vault_feedback.configure(text=str(data.get("message") or f"HTTP {code}"))
                return
            self.lbl_vault_feedback.configure(text=t("msg_vault_forgotten", self.lang, slug=slug))
            self._refresh_vault_topics_async()

        self._run_async(
            lambda: self.http.request_json(
                "/v1/vault/forget", method="POST", payload={"topic_slug": slug}, timeout_sec=5.0
            ),
            _done,
        )

    # ------------------------------------------------------------------
    # Tab 6 Actions (Track C Async Dual-Brain Jobs & Turn-Taking Gate)
    # ------------------------------------------------------------------

    def _render_turn_taking_label(self, tt: dict[str, Any], *, pending_override: int | None = None) -> None:
        gate = tt.get("turn_taking_gate") if isinstance(tt.get("turn_taking_gate"), dict) else tt
        mode = str(gate.get("presence_mode") or "active")
        vad = "ON" if gate.get("vad_speaking") else "OFF"
        tts = "ON" if gate.get("tts_playing") else "OFF"
        if pending_override is not None:
            pending = int(pending_override)
        else:
            pending = int(
                tt.get("pending_notifications", gate.get("held_notifications", gate.get("pending_count", 0))) or 0
            )
        self.lbl_turn_taking.configure(
            text=t("lbl_turn_taking", self.lang, mode=mode, vad=vad, tts=tts, pending=pending)
        )

    def _refresh_jobs_async(self) -> None:
        def _work() -> tuple[tuple[int, dict[str, Any]], tuple[int, dict[str, Any]]]:
            r_jobs = self.http.request_json("/v1/jobs?limit=50", method="GET", timeout_sec=3.0)
            r_tt = self.http.request_json("/v1/jobs/turn_taking", method="GET", timeout_sec=3.0)
            return r_jobs, r_tt

        def _done(res: Any, err: Exception | None) -> None:
            if err is not None or not isinstance(res, tuple):
                return
            (c_j, d_j), (c_t, d_t) = res
            pending_from_jobs: int | None = None
            if c_j == 200 and isinstance(d_j, dict):
                if "pending_notifications" in d_j:
                    pending_from_jobs = int(d_j.get("pending_notifications") or 0)
                for iid in self.tree_jobs.get_children():
                    self.tree_jobs.delete(iid)
                for j in d_j.get("jobs") or []:
                    if not isinstance(j, dict):
                        continue
                    jid = str(j.get("job_id") or "")
                    if not jid:
                        continue
                    res_sum = str(j.get("result_summary") or "").strip()
                    err_msg = str(j.get("error_message") or "").strip()
                    cur_step = str(j.get("current_step") or "").strip()
                    pct = float(j.get("progress_pct", 0.0) or 0.0)
                    title = str(j.get("title") or "").strip()
                    if res_sum:
                        prog_txt = res_sum
                    elif err_msg:
                        prog_txt = f"ERROR: {err_msg}"
                    elif cur_step:
                        prog_txt = f"{pct:.0f}% · {cur_step}"
                    else:
                        prog_txt = str(j.get("progress_summary") or j.get("summary") or title)
                    self.tree_jobs.insert(
                        "",
                        "end",
                        iid=jid,
                        values=(
                            jid,
                            str(j.get("state") or ""),
                            str(j.get("worker_lane") or ""),
                            prog_txt[:90],
                        ),
                    )
            if c_t == 200 and isinstance(d_t, dict):
                merged_tt = dict(d_t)
                if pending_from_jobs is not None:
                    merged_tt["pending_notifications"] = pending_from_jobs
                self._last_turn_taking = merged_tt
                self._render_turn_taking_label(merged_tt, pending_override=pending_from_jobs)

        self._run_async(_work, _done)

    def _on_cancel_selected_job(self) -> None:
        sel = self.tree_jobs.selection()
        if not sel:
            self.lbl_jobs_feedback.configure(text=t("msg_select_job", self.lang))
            return
        jid = sel[0]
        safe_jid = urllib.parse.quote(str(jid), safe="")

        def _done(res: Any, err: Exception | None) -> None:
            if err is not None:
                self.lbl_jobs_feedback.configure(text=str(err))
                return
            code, data = res
            if code == 200:
                self.lbl_jobs_feedback.configure(text=t("msg_job_cancelled", self.lang, job_id=jid))
                self._refresh_jobs_async()
            else:
                self.lbl_jobs_feedback.configure(text=str(data.get("message") or f"HTTP {code}"))

        self._run_async(
            lambda: self.http.request_json(f"/v1/jobs/{safe_jid}/cancel", method="POST", payload={}, timeout_sec=5.0),
            _done,
        )

    def _on_flush_job_notifications(self) -> None:
        def _done(res: Any, err: Exception | None) -> None:
            if err is not None:
                self.lbl_jobs_feedback.configure(text=str(err))
                return
            code, data = res
            if code == 200 and isinstance(data, dict):
                cnt = len(data.get("notifications") or [])
                self.lbl_jobs_feedback.configure(text=t("msg_jobs_flushed", self.lang, count=cnt))
                self._refresh_jobs_async()
            else:
                self.lbl_jobs_feedback.configure(text=str((data or {}).get("message") or f"HTTP {code}"))

        self._run_async(
            lambda: self.http.request_json("/v1/jobs/ready_notifications?flush=1&consume=0", method="GET", timeout_sec=5.0),
            _done,
        )

    def _update_mixer_labels(self) -> None:
        empty_txt = t("lbl_slot_empty", self.lang)
        self.lbl_slot_a.configure(text=t("lbl_slot_a", self.lang, name=self._slot_a_name or empty_txt))
        self.lbl_slot_b.configure(text=t("lbl_slot_b", self.lang, name=self._slot_b_name or empty_txt))
        self.lbl_cvec.configure(text=t("lbl_cvec", self.lang, name=self._cvec_name or empty_txt))
        self._update_budget_label()

    def _update_budget_label(self) -> None:
        a = float(self.var_alpha_a.get())
        b = float(self.var_alpha_b.get())
        c = float(self.var_cvec.get())
        self.lbl_val_a.configure(text=f"{a:.2f}")
        self.lbl_val_b.configure(text=f"{b:.2f}")
        self.lbl_val_c.configure(text=f"{c:.3f}")
        tot = a + b
        if tot <= 1.05 + 1e-9:
            band, col = t("band_safe", self.lang), PALETTE["emerald"]
        elif tot <= 1.15 + 1e-9:
            band, col = t("band_caution", self.lang), PALETTE["amber"]
        else:
            band, col = t("band_over", self.lang), PALETTE["red"]
        self.lbl_lora_budget.configure(
            text=t("lbl_lora_budget", self.lang, total=tot, band=band),
            fg=col,
        )

    # ------------------------------------------------------------------
    # Tab 1 Actions
    # ------------------------------------------------------------------

    def _on_start_daemon_click(self) -> None:
        if self.withdraw:
            return
        if _spawn_tray_minimized(self.repo_root):
            self._started_mono = time.perf_counter()
            self._status_state = "starting"
            self._boot_phase = "connecting"
            self._boot_detail = t("msg_daemon_starting_launched", self.lang)
            self._render_header_and_boot_banner()

    def _on_switch_core(self, target_profile: str) -> None:
        self.lbl_core_meta.configure(text=t("lbl_core_switching", self.lang))
        self._run_async(
            lambda: self.http.request_json(
                "/v1/core/switch_profile",
                method="POST",
                payload={"core_profile": target_profile, "persist_config": True},
                timeout_sec=120.0,
            ),
            lambda res, err: self._on_generic_status_feedback(self.lbl_core_meta, res, err),
        )

    def _on_toggle_auto_game(self) -> None:
        if self._updating_vars:
            return
        val = bool(self.var_auto_game.get())
        self._run_async(
            lambda: self.http.request_json("/v1/core/auto_game_config", method="POST", payload={"enabled": val}),
            None,
        )

    def _on_toggle_turbo(self) -> None:
        if self._updating_vars:
            return
        mode = "auto" if self.var_turbo.get() else "off"
        self._run_async(
            lambda: self.http.request_json("/v1/core/turbo_config", method="POST", payload={"speculative_mode": mode}),
            None,
        )

    def _on_toggle_voice_capture(self) -> None:
        if self._updating_vars:
            return
        if self.var_voice_cap.get():
            path = "/v1/voice/capture/start"
            payload: dict[str, Any] = {
                "source": "mic",
                "target_lang": "ja",
                "speak_tts": not self.var_tts_mute.get(),
                "play_audio": not self.var_tts_mute.get(),
                "emit_hud": True,
            }
        else:
            path = "/v1/voice/capture/stop"
            payload = {}
        self._run_async(lambda: self.http.request_json(path, method="POST", payload=payload), None)

    def _on_toggle_tts_mute(self) -> None:
        if self._updating_vars:
            return
        muted = bool(self.var_tts_mute.get())
        self._run_async(
            lambda: self.http.request_json("/v1/voice/tts/stop", method="POST", payload={"muted": muted}),
            None,
        )

    def _on_ocr_now(self) -> None:
        self._run_async(
            lambda: self.http.request_json(
                "/v1/perception/translate_query",
                method="POST",
                payload={
                    "window_query": "foreground",
                    "region_hint": "auto",
                    "target_lang": "ja" if self.lang == "ja" else "en",
                    "style_mode": "literal_clean",
                    "emit_hud": True,
                },
                timeout_sec=30.0,
            ),
            lambda res, err: self._on_generic_status_feedback(self.lbl_chat_meta, res, err),
        )

    def _on_clear_hud(self) -> None:
        self._run_async(lambda: self.http.request_json("/v1/hud/clear", method="POST", payload={}), None)

    def _on_send_chat(self) -> None:
        prompt = self.ent_chat.get().strip()
        if not prompt:
            return
        self.lbl_chat_meta.configure(text=t("chat_sending", self.lang))
        self.btn_chat_send.configure(state="disabled")
        t0 = time.perf_counter()

        def _done(res: Any, err: Exception | None) -> None:
            self.btn_chat_send.configure(state="normal")
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if err is not None:
                self._set_text_readonly(self.txt_chat_out, f"Error: {err}")
                self.lbl_chat_meta.configure(text=f"Error ({dt_ms:.0f} ms)")
                return
            code, data = res
            if code != 200:
                self._set_text_readonly(self.txt_chat_out, data.get("message") or str(data))
                self.lbl_chat_meta.configure(text=f"HTTP {code}")
                return
            choices = data.get("choices") or []
            answer = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
            meta = data.get("ek_meta") or {}
            dev = self._last_status.get("device") or "NPU"
            route = meta.get("route") or meta.get("action") or "local"
            self._set_text_readonly(self.txt_chat_out, answer)
            self.lbl_chat_meta.configure(text=f"{dev} · {route} · {dt_ms:.0f} ms")

        self._run_async(
            lambda: self.http.request_json(
                "/v1/chat/completions",
                method="POST",
                payload={"messages": [{"role": "user", "content": prompt}], "max_tokens": 256},
                timeout_sec=90.0,
            ),
            _done,
        )

    # ------------------------------------------------------------------
    # Tab 2 Actions (Mod Shelf & Mixer)
    # ------------------------------------------------------------------

    def _refresh_shelf_async(self) -> None:
        def _done(res: Any, err: Exception | None) -> None:
            if err is not None or not res:
                return
            code, data = res
            if code != 200 or not isinstance(data, dict):
                return
            self._populate_mods_tree(data)

        self._run_async(lambda: self.http.request_json("/v1/mods/shelf", method="GET", timeout_sec=3.0), _done)

    def _populate_mods_tree(self, data: dict[str, Any]) -> None:
        for item in self.tree_mods.get_children():
            self.tree_mods.delete(item)
        self._shelf_items_by_id.clear()
        seen_ids: set[str] = set()
        tier_specs = (
            (("pinned_mods", "pinned"), "Pinned"),
            (("auto_paged_mods", "auto_paged"), "Auto-Paged"),
            (("shelf_mods", "shelf"), "Shelf"),
        )
        for keys, tier_label in tier_specs:
            entries = None
            for k in keys:
                if data.get(k) is not None:
                    entries = data.get(k)
                    break
            for m in entries or []:
                if not isinstance(m, dict):
                    continue
                mid = str(m.get("mod_id") or "")
                if not mid or mid in seen_ids:
                    continue
                seen_ids.add(mid)
                self._shelf_items_by_id[mid] = m
                self.tree_mods.insert(
                    "",
                    "end",
                    iid=mid,
                    values=(
                        mid,
                        str(m.get("display_name") or mid),
                        tier_label,
                        str(m.get("override_mode") or "blend"),
                    ),
                )

    def _on_mount_selected_mod(self) -> None:
        sel = self.tree_mods.selection()
        if not sel:
            self.lbl_mod_feedback.configure(text=t("msg_select_mod", self.lang))
            return
        mid = sel[0]
        info = self._shelf_items_by_id.get(mid) or {}
        mpath = info.get("path") or info.get("mod_dir")
        if mpath:
            call = lambda: self.http.request_json(
                "/v1/mods/mount", method="POST", payload={"path": str(mpath), "activate": True}
            )
        else:
            call = lambda: self.http.request_json(
                "/v1/mods/pin", method="POST", payload={"mod_id": mid, "pinned": True}
            )

        def _done(res: Any, err: Exception | None) -> None:
            self._on_generic_status_feedback(self.lbl_mod_feedback, res, err)
            self._refresh_shelf_async()

        self._run_async(call, _done)

    def _on_unmount_selected_mod(self) -> None:
        sel = self.tree_mods.selection()
        if not sel:
            self.lbl_mod_feedback.configure(text=t("msg_select_mod", self.lang))
            return
        mid = sel[0]

        def _done(res: Any, err: Exception | None) -> None:
            self._on_generic_status_feedback(self.lbl_mod_feedback, res, err)
            self._refresh_shelf_async()

        self._run_async(
            lambda: self.http.request_json("/v1/mods/unmount", method="POST", payload={"mod_id": mid}),
            _done,
        )

    def _on_lint_selected_mod(self) -> None:
        sel = self.tree_mods.selection()
        if not sel:
            self.lbl_mod_feedback.configure(text=t("msg_select_mod", self.lang))
            return
        mid = sel[0]
        info = self._shelf_items_by_id.get(mid) or {}
        payload: dict[str, Any] = {"mod_id": mid, "target_lang": self.lang}
        mpath = info.get("path") or info.get("mod_dir")
        if mpath:
            payload["path"] = str(mpath)

        def _done(res: Any, err: Exception | None) -> None:
            if err is not None:
                self.lbl_mod_feedback.configure(text=str(err))
                return
            code, data = res
            if code != 200 or not isinstance(data, dict):
                self.lbl_mod_feedback.configure(text=str((data or {}).get("message") or f"HTTP {code}"))
                return
            passed = int(data.get("gates_passed", data.get("passed_gates", 0)) or 0)
            total = int(data.get("gates_total", data.get("total_gates", 8)) or 8)
            if data.get("passed"):
                self.lbl_mod_feedback.configure(
                    text=t("msg_lint_pass", self.lang, passed=passed, total=total, mod_id=mid)
                )
            else:
                failed_list = [
                    f"G{g.get('gate_id')}:{g.get('name')}"
                    for g in (data.get("gates") or [])
                    if isinstance(g, dict) and not g.get("passed", True)
                ] or [str(x) for x in (data.get("failed_gates") or [])]
                failed = ",".join(failed_list[:4]) or "error"
                self.lbl_mod_feedback.configure(
                    text=t("msg_lint_fail", self.lang, passed=passed, total=total, failed=failed)
                )

        self._run_async(
            lambda: self.http.request_json("/v1/mods/lint", method="POST", payload=payload, timeout_sec=15.0),
            _done,
        )

    def _on_apply_mixer(self) -> None:
        calls: list[dict[str, Any]] = []
        if self._slot_a_id:
            p_a: dict[str, Any] = {"mod_id": self._slot_a_id, "alpha": round(float(self.var_alpha_a.get()), 3), "persist": False}
            if self._cvec_id == self._slot_a_id:
                p_a["cvec_weight"] = round(float(self.var_cvec.get()), 4)
            calls.append(p_a)
        if self._slot_b_id:
            p_b: dict[str, Any] = {"mod_id": self._slot_b_id, "alpha": round(float(self.var_alpha_b.get()), 3), "persist": False}
            if self._cvec_id == self._slot_b_id:
                p_b["cvec_weight"] = round(float(self.var_cvec.get()), 4)
            calls.append(p_b)
        if self._cvec_id and self._cvec_id not in (self._slot_a_id, self._slot_b_id):
            calls.append({"mod_id": self._cvec_id, "cvec_weight": round(float(self.var_cvec.get()), 4), "persist": False})
        if not calls:
            return

        def _work() -> tuple[int, dict[str, Any]]:
            last: tuple[int, dict[str, Any]] = (200, {"status": "ok"})
            for pl in calls:
                last = self.http.request_json("/v1/mods/tune", method="POST", payload=pl)
            return last

        self._run_async(_work, lambda res, err: self._on_generic_status_feedback(self.lbl_mod_feedback, res, err))

    def _on_normalize_budget(self) -> None:
        self._run_async(
            lambda: self.http.request_json(
                "/v1/mods/tune",
                method="POST",
                payload={"normalize_two_slot_budget": True, "target_budget": 1.00, "persist": False},
            ),
            lambda res, err: self._on_generic_status_feedback(self.lbl_mod_feedback, res, err),
        )

    def _on_import_zip(self) -> None:
        if self.withdraw:
            return
        fp = filedialog.askopenfilename(
            parent=self.root,
            title=t("btn_mod_import", self.lang),
            filetypes=[("Aimod ZIP", "*.zip"), ("All files", "*.*")],
        )
        if not fp:
            return
        p = Path(fp)

        def _work() -> tuple[int, dict[str, Any]]:
            b64 = base64.b64encode(p.read_bytes()).decode("ascii")
            return self.http.request_json(
                "/v1/mods/import",
                method="POST",
                payload={"filename": p.name, "zip_base64": b64, "overwrite": True, "mount": False, "pin": False},
                timeout_sec=30.0,
            )

        def _done(res: Any, err: Exception | None) -> None:
            if err is not None:
                self.lbl_mod_feedback.configure(text=t("msg_import_err", self.lang, error=str(err)))
                return
            code, data = res
            if code == 200:
                self.lbl_mod_feedback.configure(text=t("msg_import_ok", self.lang, mod_id=data.get("mod_id", p.name)))
                self._refresh_shelf_async()
            else:
                self.lbl_mod_feedback.configure(
                    text=t("msg_import_err", self.lang, error=data.get("message") or f"HTTP {code}")
                )

        self._run_async(_work, _done)

    # ------------------------------------------------------------------
    # Tab 3 Actions (Translate & Glossary)
    # ------------------------------------------------------------------

    def _on_translate(self) -> None:
        src_text = self.txt_tr_in.get("1.0", "end").strip()
        if not src_text:
            return
        is_en_ja = self.cmb_tr_dir.current() != 1
        src_lang, tgt_lang = ("en", "ja") if is_en_ja else ("ja", "en")
        self.lbl_tr_meta.configure(text=t("tr_working", self.lang))
        t0 = time.perf_counter()

        def _done(res: Any, err: Exception | None) -> None:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if err is not None:
                self._set_text_readonly(self.txt_tr_out, f"Error: {err}")
                self.lbl_tr_meta.configure(text="Error")
                return
            code, data = res
            if code != 200:
                self._set_text_readonly(self.txt_tr_out, data.get("message") or str(data))
                self.lbl_tr_meta.configure(text=f"HTTP {code}")
                return
            out = str(data.get("translated_text") or data.get("text") or "")
            self._set_text_readonly(self.txt_tr_out, out)
            self.lbl_tr_meta.configure(text=f"{src_lang.upper()}→{tgt_lang.upper()} · {dt_ms:.0f} ms")

        self._run_async(
            lambda: self.http.request_json(
                "/v1/translate",
                method="POST",
                payload={"text": src_text, "source_lang": src_lang, "target_lang": tgt_lang},
                timeout_sec=60.0,
            ),
            _done,
        )

    def _refresh_glossary_async(self) -> None:
        def _done(res: Any, err: Exception | None) -> None:
            if err is not None or not res:
                return
            code, data = res
            if code != 200 or not isinstance(data, dict):
                return
            for item in self.tree_glossary.get_children():
                self.tree_glossary.delete(item)
            self._glossary_entries.clear()
            for ent in data.get("entries") or []:
                if not isinstance(ent, dict):
                    continue
                eid = str(ent.get("entry_id") or f"{ent.get('scope','global')}:{ent.get('source_term','')}")
                self._glossary_entries[eid] = ent
                self.tree_glossary.insert(
                    "",
                    "end",
                    iid=eid,
                    values=(
                        str(ent.get("source_term") or ""),
                        str(ent.get("target_term") or ""),
                        str(ent.get("scope") or "global"),
                    ),
                )

        self._run_async(lambda: self.http.request_json("/v1/glossary", method="GET", timeout_sec=3.0), _done)

    def _on_add_glossary(self) -> None:
        src = self.ent_gl_src.get().strip()
        tgt = self.ent_gl_tgt.get().strip()
        scope = self.ent_gl_scope.get().strip() or "global"
        if not src or not tgt:
            self.lbl_gl_feedback.configure(text=t("msg_empty_glossary", self.lang))
            return

        def _done(res: Any, err: Exception | None) -> None:
            self._on_generic_status_feedback(self.lbl_gl_feedback, res, err)
            if err is None and res and res[0] == 200:
                self.ent_gl_src.delete(0, "end")
                self.ent_gl_tgt.delete(0, "end")
                self._refresh_glossary_async()

        self._run_async(
            lambda: self.http.request_json(
                "/v1/glossary/upsert",
                method="POST",
                payload={"source_term": src, "target_term": tgt, "scope": scope},
            ),
            _done,
        )

    def _on_delete_glossary(self) -> None:
        sel = self.tree_glossary.selection()
        if not sel:
            self.lbl_gl_feedback.configure(text=t("msg_select_glossary", self.lang))
            return
        eid = sel[0]
        ent = self._glossary_entries.get(eid) or {}
        payload: dict[str, Any] = (
            {"entry_id": ent["entry_id"]}
            if ent.get("entry_id")
            else {"source_term": ent.get("source_term"), "scope": ent.get("scope", "global")}
        )

        def _done(res: Any, err: Exception | None) -> None:
            self._on_generic_status_feedback(self.lbl_gl_feedback, res, err)
            self._refresh_glossary_async()

        self._run_async(
            lambda: self.http.request_json("/v1/glossary/delete", method="POST", payload=payload),
            _done,
        )

    # ------------------------------------------------------------------
    # Tab 4 Actions (Setup Doctor & Tools)
    # ------------------------------------------------------------------

    def _refresh_doctor_async(self) -> None:
        def _done(res: Any, err: Exception | None) -> None:
            if err is not None or not res:
                return
            code, data = res
            if code != 200 or not isinstance(data, dict):
                return
            for item in self.tree_doctor.get_children():
                self.tree_doctor.delete(item)
            checks = data.get("checks") or {}
            for cname, cinfo in checks.items():
                if not isinstance(cinfo, dict):
                    continue
                st = str(cinfo.get("status") or "ok").lower()
                tag = st if st in ("ok", "warn", "error") else "ok"
                self.tree_doctor.insert(
                    "",
                    "end",
                    values=(str(cname), st.upper(), str(cinfo.get("summary") or "")),
                    tags=(tag,),
                )

        self._run_async(
            lambda: self.http.request_json("/v1/system/doctor?refresh=1", method="GET", timeout_sec=10.0),
            _done,
        )

    def _on_open_daemon_log(self) -> None:
        if self.withdraw:
            return
        log_path = self.repo_root / "runtime" / "logs" / "ek_daemon.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if not log_path.exists():
            log_path.write_text("", encoding="utf-8")
        try:
            os.startfile(str(log_path))  # type: ignore[attr-defined]
        except Exception as exc:
            messagebox.showerror("Engram", str(exc), parent=self.root)

    def _on_open_web_studio(self) -> None:
        if self.withdraw:
            return
        _open_web_studio_in_browser(self.ui_url)

    # ------------------------------------------------------------------
    # Helpers & Clean 0 MB Exit
    # ------------------------------------------------------------------

    def _set_text_readonly(self, widget: tk.Text, content: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", content)
        widget.configure(state="disabled")

    def _on_generic_status_feedback(self, label: ttk.Label, res: Any, err: Exception | None) -> None:
        if err is not None:
            label.configure(text=f"Error: {err}")
            return
        code, data = res
        if code == 503:
            label.configure(text=t("msg_daemon_not_ready", self.lang))
        elif code == 200:
            label.configure(text=t("msg_action_ok", self.lang))
        else:
            label.configure(text=f"HTTP {code}: {data.get('message', '')}")

    def close(self) -> None:
        """Stop workers, destroy Tk root, release GUI mutex -> exit process cleanly (0 MB UI RAM)."""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._after_id is not None:
            try:
                self.root.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        try:
            self.boot_progress.stop()
        except Exception:
            pass
        try:
            self.root.quit()
        except Exception:
            pass
        try:
            self.root.destroy()
        except Exception:
            pass
        if self._mutex is not None:
            self._mutex.release()

    def run(self) -> int:
        try:
            self.root.mainloop()
        finally:
            self.close()
        return 0


# ==============================================================================
# Headless CI Self-Check (`--headless-self-check`, 0 visible window flashes)
# ==============================================================================

def run_headless_self_check() -> dict[str, Any]:
    """Verify withdrawn Tk lifecycle, starting->ok boot banner, live JA<->EN toggle & <45 MB RAM."""
    t0 = time.perf_counter()
    state = {"ready": False, "phase": "loading_core", "elapsed_ms": 120.0}

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def _send(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/health", "/v1/status"):
                if not state["ready"]:
                    self._send(
                        200,
                        {
                            "status": "starting",
                            "ready": False,
                            "startup_phase": state["phase"],
                            "startup_elapsed_ms": state["elapsed_ms"],
                            "startup_detail": "Loading OpenVINO NPU core (balanced / 28L)...",
                            "core_profile": "balanced",
                            "device": "starting",
                        },
                    )
                else:
                    self._send(
                        200,
                        {
                            "status": "ok",
                            "ready": True,
                            "version": "1.0.0",
                            "api_version": "1.0",
                            "egm_abi_version": "1.0",
                            "aimod_schema_version": "1.0",
                            "startup_phase": "ready",
                            "startup_elapsed_ms": 310.0,
                            "core_profile": "balanced",
                            "device": "Intel(R) AI Boost",
                            "device_info": {"resolved_device": "NPU", "fallback_active": False},
                            "engram_residency": {"mode": "dram_prefetch", "pinned_total_bytes": 0},
                            "async_jobs": {"active_jobs": 0, "held_notifications": 0},
                            "core_switch_supported": True,
                            "available_core_profiles": [
                                {"profile_name": "balanced", "tier": "S", "model_exists": True},
                                {"profile_name": "ultra-slim", "tier": "S", "model_exists": True},
                                {"profile_name": "tier-m-4b", "tier": "M", "model_exists": False},
                                {"profile_name": "tier-m-8b", "tier": "M", "model_exists": False},
                            ],
                            "mods": ["demo.mod"],
                            "memory_mb": {"working_set_mb": 1450.0},
                            "auto_game": {"enabled": False},
                            "turbo_status": {"turbo_enabled": False},
                            "voice": {"capture_active": False, "tts_muted": False},
                            "active_lora_slots": {"base_lang": None, "domain": None},
                            "active_cvec_mods": [],
                            "deep_vault": {
                                "enabled": True,
                                "vault_mode": "local_ssd_mmap",
                                "state": "asleep_0mb",
                                "active_preset": "qwen4_35b_a3b",
                                "profile": "desktop_boost",
                                "desktop_accel_mode": "hybrid_cmoe",
                                "no_repack_active": True,
                                "standalone_local_only": True,
                                "worker_working_set_mb": 0.0,
                                "max_working_set_mb": 16384,
                                "effective_working_set_cap_mb": 16384,
                                "queries_served": 0,
                                "chunks_crystallized": 0,
                                "cjk_sanitizations_applied": 0,
                            },
                        },
                    )
                return
            if self.path == "/v1/vault/topics":
                self._send(200, {"status": "ok", "topic_count": 0, "topics": []})
                return
            if self.path == "/v1/mods/shelf":
                self._send(
                    200,
                    {
                        "pinned_mods": [
                            {
                                "mod_id": "demo.mod",
                                "display_name": "Demo Cartridge",
                                "override_mode": "blend",
                            }
                        ],
                        "auto_paged_mods": [],
                        "shelf_mods": [],
                    },
                )
                return
            if self.path == "/v1/glossary":
                self._send(200, {"entries": [], "total_count": 0})
                return
            if self.path.startswith("/v1/system/doctor"):
                self._send(200, {"checks": {"npu_silicon": {"status": "ok", "summary": "Mock NPU OK"}}})
                return
            if self.path.startswith("/v1/jobs/turn_taking"):
                self._send(
                    200,
                    {
                        "status": "ok",
                        "turn_taking_gate": {
                            "presence_mode": "active",
                            "vad_speaking": False,
                            "tts_playing": False,
                        },
                    },
                )
                return
            if self.path.startswith("/v1/jobs"):
                self._send(200, {"status": "ok", "jobs": [], "count": 0, "pending_notifications": 0})
                return
            self._send(200, {"status": "ok"})

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln) if ln > 0 else b"{}"
            self._send(200, {"status": "ok"})

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    httpd.daemon_threads = True
    port = int(httpd.server_address[1])
    srv_t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    srv_t.start()

    with tempfile.TemporaryDirectory(prefix="ek_gui_ci_") as td:
        tmp_repo = Path(td)
        app = EngramNativeCockpitApp(
            host="127.0.0.1",
            port=port,
            repo_root=tmp_repo,
            initial_lang="ja",
            withdraw=True,
            poll_interval_sec=0.15,
            offline_grace_sec=3.0,
        )
        try:
            # 1. Pump until "starting" boot banner is visible
            deadline = time.perf_counter() + 4.0
            while time.perf_counter() < deadline:
                app.root.update()
                if app._status_state == "starting" and app._boot_banner_visible:
                    break
                time.sleep(0.03)
            assert app._status_state == "starting", f"Expected starting state, got {app._status_state!r}"
            assert app._boot_banner_visible is True, "Boot progress banner did not show while starting"
            starting_pill = str(app.lbl_status_pill.cget("text"))

            # 2. Live language toggle ja -> en -> ja (< 50 ms each)
            sw_en_ms = app.set_language("en", persist=True)
            app.root.update_idletasks()
            tab0_en = str(app.notebook.tab(0, "text"))
            assert tab0_en == "Overview & Core", f"Expected English tab title, got {tab0_en!r}"
            assert sw_en_ms < 50.0, f"JA->EN switch too slow: {sw_en_ms:.2f} ms"

            sw_ja_ms = app.set_language("ja", persist=True)
            app.root.update_idletasks()
            tab0_ja = str(app.notebook.tab(0, "text"))
            assert tab0_ja == "概要・コア制御", f"Expected Japanese tab title, got {tab0_ja!r}"
            assert sw_ja_ms < 50.0, f"EN->JA switch too slow: {sw_ja_ms:.2f} ms"

            # 3. Flip mock daemon -> ready=True and verify transition to online & banner auto-hide
            state["ready"] = True
            deadline2 = time.perf_counter() + 4.0
            while time.perf_counter() < deadline2:
                app.root.update()
                if app._status_state == "online" and not app._boot_banner_visible:
                    break
                time.sleep(0.03)
            assert app._status_state == "online", f"Expected online state, got {app._status_state!r}"
            assert app._boot_banner_visible is False, "Boot banner did not hide after ready=True"
            online_pill = str(app.lbl_status_pill.cget("text"))
            assert "Intel(R) AI Boost" in online_pill
            # Wait briefly for async shelf load and verify pinned_mods populated & Mod tab buttons unclipped
            deadline3 = time.perf_counter() + 2.0
            while time.perf_counter() < deadline3:
                app.root.update()
                if len(app.tree_mods.get_children()) >= 1:
                    break
                time.sleep(0.03)
            assert len(app.tree_mods.get_children()) == 1, "Expected pinned_mods to populate tree_mods!"
            app.notebook.select(1)
            app.root.update_idletasks()
            assert app.btn_apply_mixer.winfo_reqheight() >= 24 and app.btn_norm_budget.winfo_reqheight() >= 24

            # 4. Measure private RAM footprint while Tk app is alive (< 45 MB budget)
            private_mb = 0.0
            try:
                import psutil

                mi = psutil.Process(os.getpid()).memory_info()
                private_mb = round(getattr(mi, "private", mi.rss) / (1024.0 * 1024.0), 1)
            except Exception:
                private_mb = 0.0
            assert private_mb == 0.0 or private_mb < 45.0, f"Native GUI private RAM exceeded 45 MB: {private_mb} MB"
        finally:
            app.close()
            httpd.shutdown()
            httpd.server_close()

    return {
        "status": "ok",
        "starting_pill": starting_pill,
        "online_pill": online_pill,
        "ja_to_en_ms": round(sw_en_ms, 2),
        "en_to_ja_ms": round(sw_ja_ms, 2),
        "private_mb": private_mb,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Engram Kernel Zero-Dependency Native Desktop Cockpit GUI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--lang", choices=["auto", "ja", "en"], default="auto")
    p.add_argument("--mutex-name", default=DEFAULT_GUI_MUTEX_NAME)
    p.add_argument("--no-mutex", action="store_true")
    p.add_argument("--ensure-tray", action="store_true", help="Start ek_tray.pyw --minimized if neither tray nor daemon is running")
    p.add_argument("--withdraw", action="store_true", help="Create Tk window in withdrawn headless mode")
    p.add_argument(
        "--headless-self-check",
        "--headless-self-test",
        dest="headless_self_check",
        action="store_true",
        help="Run headless CI self-check and exit 0",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.headless_self_check:
        res = run_headless_self_check()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    _enable_high_dpi_awareness()
    port = int(args.port) if args.port is not None else _resolve_default_port(REPO_ROOT)

    mutex: _GuiSingleInstanceMutex | None = None
    if not args.no_mutex:
        mutex = _GuiSingleInstanceMutex(args.mutex_name)
        if not mutex.acquire():
            _focus_existing_gui_window()
            mutex.release()
            return 0

    if args.ensure_tray and not args.withdraw:
        if not _is_win32_mutex_present(TRAY_MUTEX_NAME) and not _is_tcp_port_open(args.host, port):
            _spawn_tray_minimized(REPO_ROOT)

    init_lang = None if args.lang == "auto" else args.lang
    app = EngramNativeCockpitApp(
        host=args.host,
        port=port,
        repo_root=REPO_ROOT,
        initial_lang=init_lang,
        withdraw=bool(args.withdraw),
        mutex=mutex,
    )
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
