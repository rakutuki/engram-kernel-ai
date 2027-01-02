"""Zero-Dependency Pure Win32 `ctypes` Windows 11 System Tray Supervisor (`ek_tray.pyw`).

Implements Stage-16A–36 (`v1.0.0` GA UX Supervisor):
- Runs completely windowless under `poc\\.venv\\Scripts\\pythonw.exe` (0 persistent console windows).
- Zero extra third-party packages (stdlib `ctypes`, `winreg`, `subprocess`, `urllib.request`,
  `threading`, `json`, `argparse` only).
- Single-instance enforcement via Win32 Named Mutex (`Local\\EngramKernelTraySupervisor_v04`).
- Programmatic in-memory 32x32 ARGB GDI `HICON` generation across 4 runtime states
  (`starting` amber, `balanced` blue, `ultra-slim` emerald, `error` red) with strict `DestroyIcon`
  cleanup (0 leaked GDI handles).
- Owned child PID lifecycle management (`CREATE_NO_WINDOW`, rotating 2 MiB x 2 `ek_daemon.log`,
  automatic respawn on exit code `42`, NEVER blanket `taskkill /IM python.exe`).
- Native Win32 right-click context menu (`Open Cockpit /ui`, `Core: Balanced 28L`,
  `Core: Ultra-Slim 24L`, `Open Daemon Log`, UAC-free `Run at Windows Login`,
  `Restart NPU Daemon`, `Quit Engram Kernel`).
- Deterministic CI `--headless-self-check` mode (no GUI window, no browser popups, no registry writes).
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows fallback
    winreg = None  # type: ignore[assignment]

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))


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

DEFAULT_MUTEX_NAME = r"Local\EngramKernelTraySupervisor_v04"
RUN_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_REG_VALUE_NAME = "EngramKernelTray"
RESTART_REQUESTED_EXIT_CODE = 42

DEFAULT_LOG_MAX_BYTES = 2 * 1024 * 1024  # 2 MiB x 2 rotating files
DEFAULT_LOG_BACKUPS = 1

# Valid supervisor tray states -> (R, G, B) badge colors
TRAY_STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "starting": (251, 191, 36),   # Amber
    "balanced": (56, 189, 248),   # Blue (28L Universal)
    "ultra-slim": (52, 211, 153), # Emerald (24L Gaming)
    "error": (248, 113, 113),     # Red
}

# Win32 Constants
WM_DESTROY = 0x0002
WM_COMMAND = 0x0111
WM_TIMER = 0x0113
WM_HOTKEY = 0x0312
WM_USER = 0x0400
WM_TRAYICON = WM_USER + 20
WM_HUD_EVENT = WM_USER + 21
WM_LBUTTONDBLCLK = 0x0203
WM_RBUTTONUP = 0x0205

WS_POPUP = 0x80000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000
HUD_WINDOW_EX_STYLE = WS_EX_TOPMOST | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
HUD_WINDOW_TITLE = "EngramKernelHudOverlay"

SW_HIDE = 0
SW_SHOWNOACTIVATE = 4
ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0x00
AC_SRC_ALPHA = 0x01

MOD_ALT = 0x0001
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000
VK_T = 0x54
VK_H = 0x48
VK_V = 0x56
VK_M = 0x4D
HOTKEY_TRANSLATE_ID = 1
HOTKEY_TOGGLE_HUD_ID = 2
HOTKEY_VOICE_CAPTURE_ID = 3
HOTKEY_TTS_MUTE_ID = 4

NIM_ADD = 0x00000000
NIM_MODIFY = 0x00000001
NIM_DELETE = 0x00000002
NIF_MESSAGE = 0x00000001
NIF_ICON = 0x00000002
NIF_TIP = 0x00000004

MF_STRING = 0x00000000
MF_GRAYED = 0x00000001
MF_CHECKED = 0x00000008
MF_SEPARATOR = 0x00000800
TPM_RIGHTBUTTON = 0x0002
TPM_LEFTALIGN = 0x0000
TPM_BOTTOMALIGN = 0x0020

DIB_RGB_COLORS = 0
BI_RGB = 0
ERROR_ALREADY_EXISTS = 183
GR_GDIOBJECTS = 0
GR_USEROBJECTS = 1
SM_CXSCREEN = 0
SM_CYSCREEN = 1
TRANSPARENT = 1
FW_SEMIBOLD = 600
FW_BOLD = 700
DEFAULT_CHARSET = 1
OUT_DEFAULT_PRECIS = 0
CLIP_DEFAULT_PRECIS = 0
ANTIALIASED_QUALITY = 4
DEFAULT_PITCH = 0
DT_LEFT = 0x00000000
DT_WORDBREAK = 0x00000010
DT_NOPREFIX = 0x00000800
DT_END_ELLIPSIS = 0x00008000

HUD_EMOTION_ACCENT_RGB: dict[str, tuple[int, int, int]] = {
    "neutral": (56, 189, 248),
    "warm": (251, 191, 36),
    "alert": (248, 113, 113),
    "thinking": (167, 139, 250),
}

# Menu command IDs
CMD_OPEN_UI = 1001
CMD_CORE_BALANCED = 1002
CMD_CORE_ULTRASLIM = 1003
CMD_OPEN_LOG = 1004
CMD_TOGGLE_LOGIN = 1005
CMD_RESTART_DAEMON = 1006
CMD_QUIT = 1007
CMD_TOGGLE_AUTO_GAME = 1008
CMD_TOGGLE_TURBO = 1009
CMD_TRANSLATE_SCREEN = 1010
CMD_TOGGLE_HUD = 1011
CMD_TOGGLE_VOICE_CAPTURE = 1012
CMD_TOGGLE_TTS_MUTE = 1013
CMD_OPEN_WEB_UI = 1014
CMD_TOGGLE_LANG = 1015
CMD_CORE_TIER_M_4B = 1016
CMD_CORE_TIER_M_8B = 1017

TIMER_POLL_ID = 2001
TIMER_AUTOQUIT_ID = 2002
TIMER_HUD_HIDE_ID = 2003

# 64-bit safe ctypes integer aliases
LRESULT = ctypes.c_ssize_t
WPARAM = ctypes.c_size_t
LPARAM = ctypes.c_ssize_t
HCURSOR = wintypes.HANDLE
HBRUSH = wintypes.HANDLE


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


class SIZE(ctypes.Structure):
    _fields_ = [("cx", wintypes.LONG), ("cy", wintypes.LONG)]


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", WPARAM),
        ("lParam", LPARAM),
        ("time", wintypes.DWORD),
        ("pt", POINT),
    ]


WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, WPARAM, LPARAM)


class WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", HCURSOR),
        ("hbrBackground", HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
    ]


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class NOTIFYICONDATAW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("hWnd", wintypes.HWND),
        ("uID", wintypes.UINT),
        ("uFlags", wintypes.UINT),
        ("uCallbackMessage", wintypes.UINT),
        ("hIcon", wintypes.HICON),
        ("szTip", wintypes.WCHAR * 128),
        ("dwState", wintypes.DWORD),
        ("dwStateMask", wintypes.DWORD),
        ("szInfo", wintypes.WCHAR * 256),
        ("uTimeoutOrVersion", wintypes.UINT),
        ("szInfoTitle", wintypes.WCHAR * 64),
        ("dwInfoFlags", wintypes.DWORD),
        ("guidItem", GUID),
        ("hBalloonIcon", wintypes.HICON),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class ICONINFO(ctypes.Structure):
    _fields_ = [
        ("fIcon", wintypes.BOOL),
        ("xHotspot", wintypes.DWORD),
        ("yHotspot", wintypes.DWORD),
        ("hbmMask", wintypes.HBITMAP),
        ("hbmColor", wintypes.HBITMAP),
    ]


def _setup_win32_apis() -> tuple[Any, Any, Any, Any]:
    """Bind Win32 DLL prototypes with strict 64-bit pointer safety."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    # kernel32
    kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
    kernel32.GetModuleHandleW.restype = wintypes.HMODULE
    kernel32.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE

    # user32
    user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
    user32.RegisterClassW.restype = wintypes.ATOM
    user32.UnregisterClassW.argtypes = [wintypes.LPCWSTR, wintypes.HINSTANCE]
    user32.UnregisterClassW.restype = wintypes.BOOL
    user32.CreateWindowExW.argtypes = [
        wintypes.DWORD,
        wintypes.LPCWSTR,
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HWND,
        wintypes.HMENU,
        wintypes.HINSTANCE,
        wintypes.LPVOID,
    ]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    user32.DestroyWindow.restype = wintypes.BOOL
    user32.DefWindowProcW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
    user32.DefWindowProcW.restype = LRESULT
    user32.GetMessageW.argtypes = [ctypes.POINTER(MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
    user32.GetMessageW.restype = wintypes.BOOL
    user32.TranslateMessage.argtypes = [ctypes.POINTER(MSG)]
    user32.TranslateMessage.restype = wintypes.BOOL
    user32.DispatchMessageW.argtypes = [ctypes.POINTER(MSG)]
    user32.DispatchMessageW.restype = LRESULT
    user32.PostQuitMessage.argtypes = [ctypes.c_int]
    user32.PostQuitMessage.restype = None
    user32.SetTimer.argtypes = [wintypes.HWND, ctypes.c_size_t, wintypes.UINT, wintypes.LPVOID]
    user32.SetTimer.restype = ctypes.c_size_t
    user32.KillTimer.argtypes = [wintypes.HWND, ctypes.c_size_t]
    user32.KillTimer.restype = wintypes.BOOL
    user32.CreatePopupMenu.argtypes = []
    user32.CreatePopupMenu.restype = wintypes.HMENU
    user32.AppendMenuW.argtypes = [wintypes.HMENU, wintypes.UINT, ctypes.c_size_t, wintypes.LPCWSTR]
    user32.AppendMenuW.restype = wintypes.BOOL
    user32.TrackPopupMenu.argtypes = [
        wintypes.HMENU,
        wintypes.UINT,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HWND,
        wintypes.LPVOID,
    ]
    user32.TrackPopupMenu.restype = wintypes.BOOL
    user32.DestroyMenu.argtypes = [wintypes.HMENU]
    user32.DestroyMenu.restype = wintypes.BOOL
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.GetCursorPos.argtypes = [ctypes.POINTER(POINT)]
    user32.GetCursorPos.restype = wintypes.BOOL
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, WPARAM, LPARAM]
    user32.PostMessageW.restype = wintypes.BOOL
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.CreateIconIndirect.argtypes = [ctypes.POINTER(ICONINFO)]
    user32.CreateIconIndirect.restype = wintypes.HICON
    user32.DestroyIcon.argtypes = [wintypes.HICON]
    user32.DestroyIcon.restype = wintypes.BOOL
    user32.GetGuiResources.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    user32.GetGuiResources.restype = wintypes.DWORD
    user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.ShowWindow.restype = wintypes.BOOL
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int
    user32.FillRect.argtypes = [wintypes.HDC, ctypes.POINTER(RECT), wintypes.HBRUSH]
    user32.FillRect.restype = ctypes.c_int
    user32.DrawTextW.argtypes = [
        wintypes.HDC,
        wintypes.LPCWSTR,
        ctypes.c_int,
        ctypes.POINTER(RECT),
        wintypes.UINT,
    ]
    user32.DrawTextW.restype = ctypes.c_int
    user32.UpdateLayeredWindow.argtypes = [
        wintypes.HWND,
        wintypes.HDC,
        ctypes.POINTER(POINT),
        ctypes.POINTER(SIZE),
        wintypes.HDC,
        ctypes.POINTER(POINT),
        wintypes.COLORREF,
        ctypes.POINTER(BLENDFUNCTION),
        wintypes.DWORD,
    ]
    user32.UpdateLayeredWindow.restype = wintypes.BOOL
    user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
    user32.RegisterHotKey.restype = wintypes.BOOL
    user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
    user32.UnregisterHotKey.restype = wintypes.BOOL

    # gdi32
    gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC,
        ctypes.POINTER(BITMAPINFO),
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.CreateBitmap.argtypes = [ctypes.c_int, ctypes.c_int, wintypes.UINT, wintypes.UINT, wintypes.LPVOID]
    gdi32.CreateBitmap.restype = wintypes.HBITMAP
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.CreateSolidBrush.argtypes = [wintypes.COLORREF]
    gdi32.CreateSolidBrush.restype = wintypes.HBRUSH
    gdi32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
    gdi32.SetBkMode.restype = ctypes.c_int
    gdi32.SetTextColor.argtypes = [wintypes.HDC, wintypes.COLORREF]
    gdi32.SetTextColor.restype = wintypes.COLORREF
    gdi32.CreateFontW.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPCWSTR,
    ]
    gdi32.CreateFontW.restype = wintypes.HFONT

    # shell32
    shell32.Shell_NotifyIconW.argtypes = [wintypes.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
    shell32.Shell_NotifyIconW.restype = wintypes.BOOL

    return user32, shell32, gdi32, kernel32


_WIN32_APIS: tuple[Any, Any, Any, Any] | None = None


def _win32() -> tuple[Any, Any, Any, Any]:
    global _WIN32_APIS
    if _WIN32_APIS is None:
        _WIN32_APIS = _setup_win32_apis()
    return _WIN32_APIS


def get_process_gdi_object_count() -> int:
    """Return current process GDI object count for leak-free verification."""
    user32, _shell32, _gdi32, kernel32 = _win32()
    return int(user32.GetGuiResources(kernel32.GetCurrentProcess(), GR_GDIOBJECTS))


def get_process_user_object_count() -> int:
    """Return current process USER object count for leak-free verification."""
    user32, _shell32, _gdi32, kernel32 = _win32()
    return int(user32.GetGuiResources(kernel32.GetCurrentProcess(), GR_USEROBJECTS))


def _rgb(r: int, g: int, b: int) -> int:
    return (int(r) & 0xFF) | ((int(g) & 0xFF) << 8) | ((int(b) & 0xFF) << 16)


def _render_hud_banner_into_dib(
    mem_dc: int,
    bits_ptr: int,
    width: int,
    height: int,
    event: dict[str, Any],
) -> None:
    """Render a clean dark-glass subtitle banner into a 32-bit premultiplied ARGB DIB (0 GDI leaks)."""
    user32, _s, gdi32, _k = _win32()
    emo = str(event.get("emotion_hint") or "neutral").strip().lower()
    acc_r, acc_g, acc_b = HUD_EMOTION_ACCENT_RGB.get(emo, HUD_EMOTION_ACCENT_RGB["neutral"])

    bg_brush = gdi32.CreateSolidBrush(_rgb(15, 23, 42))
    acc_brush = gdi32.CreateSolidBrush(_rgb(acc_r, acc_g, acc_b))
    hdr_font = gdi32.CreateFontW(
        -15, 0, 0, 0, FW_BOLD, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
        CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, "Yu Gothic UI",
    )
    body_font = gdi32.CreateFontW(
        -22, 0, 0, 0, FW_SEMIBOLD, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
        CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY, DEFAULT_PITCH, "Yu Gothic UI",
    )
    old_font = None
    try:
        full_rc = RECT(0, 0, width, height)
        user32.FillRect(mem_dc, ctypes.byref(full_rc), bg_brush)
        top_bar = RECT(0, 0, width, 4)
        user32.FillRect(mem_dc, ctypes.byref(top_bar), acc_brush)
        gdi32.SetBkMode(mem_dc, TRANSPARENT)

        spk = str(event.get("speaker_label") or "").strip()
        rtag = str(event.get("region_tag") or "center").strip()
        header_parts = [p for p in (spk, rtag.upper(), emo.upper()) if p]
        header_txt = " · ".join(header_parts) if header_parts else "ENGRAM HUD"
        if hdr_font:
            old_font = gdi32.SelectObject(mem_dc, hdr_font)
        gdi32.SetTextColor(mem_dc, _rgb(acc_r, acc_g, acc_b))
        hdr_rc = RECT(18, 12, width - 18, 36)
        user32.DrawTextW(mem_dc, header_txt, -1, ctypes.byref(hdr_rc), DT_LEFT | DT_NOPREFIX | DT_END_ELLIPSIS)

        committed = str(event.get("committed_text") or "").strip()
        provisional = str(event.get("provisional_text") or "").strip()
        if body_font:
            gdi32.SelectObject(mem_dc, body_font)
        if committed:
            gdi32.SetTextColor(mem_dc, _rgb(248, 250, 252))
            com_rc = RECT(18, 40, width - 18, height - (34 if provisional else 12))
            user32.DrawTextW(mem_dc, committed, -1, ctypes.byref(com_rc), DT_LEFT | DT_WORDBREAK | DT_NOPREFIX)
        if provisional:
            gdi32.SetTextColor(mem_dc, _rgb(103, 232, 249))
            prov_top = height - 34 if committed else 40
            prov_rc = RECT(18, prov_top, width - 18, height - 10)
            user32.DrawTextW(mem_dc, provisional, -1, ctypes.byref(prov_rc), DT_LEFT | DT_WORDBREAK | DT_NOPREFIX)

        # GDI DrawTextW zeroes pixel alpha bytes; restore opaque alpha inside rounded pill (ULW uses SourceConstantAlpha=232).
        total_px = width * height
        buf = bytearray(ctypes.string_at(bits_ptr, total_px * 4))
        buf[3::4] = b"\xff" * total_px
        # Smoothly round the 4 corners (radius=12px) to transparent (0,0,0,0)
        rad = 12
        r2 = rad * rad
        for cy_off in range(rad):
            dy = rad - 1 - cy_off
            for cx_off in range(rad):
                dx = rad - 1 - cx_off
                if dx * dx + dy * dy > r2:
                    for px_x, px_y in (
                        (cx_off, cy_off),
                        (width - 1 - cx_off, cy_off),
                        (cx_off, height - 1 - cy_off),
                        (width - 1 - cx_off, height - 1 - cy_off),
                    ):
                        off = (px_y * width + px_x) * 4
                        buf[off : off + 4] = b"\x00\x00\x00\x00"
        ctypes.memmove(bits_ptr, (ctypes.c_ubyte * len(buf)).from_buffer(buf), len(buf))
    finally:
        if old_font:
            gdi32.SelectObject(mem_dc, old_font)
        if hdr_font:
            gdi32.DeleteObject(hdr_font)
        if body_font:
            gdi32.DeleteObject(body_font)
        if acc_brush:
            gdi32.DeleteObject(acc_brush)
        if bg_brush:
            gdi32.DeleteObject(bg_brush)


def verify_hud_renderer_headless(*, cycles: int = 50, width: int = 780, height: int = 144) -> dict[str, Any]:
    """Run N off-screen HUD layered-banner renders and verify 0 GDI & 0 USER handle leaks (0 popups)."""
    t0 = time.perf_counter()
    user32, _s, gdi32, _k = _win32()
    sample_events = [
        {"speaker_label": "Alice", "region_tag": "bottom-right", "emotion_hint": "alert",
         "committed_text": "警告！虚無機関が蝕の結界を42.5%消耗したよ！", "provisional_text": ""},
        {"speaker_label": "Partner", "region_tag": "bottom-center", "emotion_hint": "warm",
         "committed_text": "星明りの灯台には共鳴結晶が3個必要だよ。", "provisional_text": "今すぐ確認しよう..."},
        {"speaker_label": "", "region_tag": "center", "emotion_hint": "thinking",
         "committed_text": "Are you sure you want to proceed?", "provisional_text": ""},
        {"speaker_label": "System", "region_tag": "top-left", "emotion_hint": "neutral",
         "committed_text": "NPU Ready | 45 tok/s", "provisional_text": ""},
    ]

    def _one_render(ev: dict[str, Any]) -> None:
        screen_dc = user32.GetDC(None)
        if not screen_dc:
            raise OSError("GetDC(NULL) failed")
        mem_dc = None
        hbmp = None
        old_obj = None
        try:
            mem_dc = gdi32.CreateCompatibleDC(screen_dc)
            bmi = BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = width
            bmi.bmiHeader.biHeight = -height
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = BI_RGB
            bits_ptr = ctypes.c_void_p()
            hbmp = gdi32.CreateDIBSection(screen_dc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0)
            if not hbmp or not bits_ptr.value:
                raise OSError("CreateDIBSection failed")
            old_obj = gdi32.SelectObject(mem_dc, hbmp)
            _render_hud_banner_into_dib(mem_dc, bits_ptr.value, width, height, ev)
        finally:
            if mem_dc and old_obj:
                gdi32.SelectObject(mem_dc, old_obj)
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if mem_dc:
                gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(None, screen_dc)

    # Warm up font/GDI caches once before baseline
    _one_render(sample_events[0])
    gdi_before = get_process_gdi_object_count()
    user_before = get_process_user_object_count()
    for i in range(max(1, int(cycles))):
        _one_render(sample_events[i % len(sample_events)])
    gdi_after = get_process_gdi_object_count()
    user_after = get_process_user_object_count()

    gdi_delta = max(0, gdi_after - gdi_before)
    user_delta = max(0, user_after - user_before)
    assert gdi_delta == 0, f"HUD renderer GDI leak: before={gdi_before}, after={gdi_after}"
    assert user_delta == 0, f"HUD renderer USER leak: before={user_before}, after={user_after}"
    return {
        "cycles": int(cycles),
        "gdi_before": gdi_before,
        "gdi_after": gdi_after,
        "gdi_leaked": gdi_delta,
        "user_before": user_before,
        "user_after": user_after,
        "user_leaked": user_delta,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


class HudOverlayWindow:
    """Click-through topmost layered subtitle HUD (`WS_EX_TRANSPARENT | WS_EX_NOACTIVATE`).

    Never steals keyboard/mouse focus over 3D games and is excluded from self-OCR via `HUD_WINDOW_TITLE`.
    """

    def __init__(self, *, width: int = 780, height: int = 144, bottom_margin: int = 64) -> None:
        self.width = int(width)
        self.height = int(height)
        self.bottom_margin = int(bottom_margin)
        self._class_name = f"EngramKernelHudOverlayCls_{os.getpid()}_{int(time.time() * 1000) % 100000}"
        self._hwnd: int | None = None
        self._wndproc_ref: Any = None
        self._class_registered = False

    def _wnd_proc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        user32, _s, _g, _k = _win32()
        if msg == WM_TIMER and int(wparam) == TIMER_HUD_HIDE_ID:
            user32.KillTimer(hwnd, TIMER_HUD_HIDE_ID)
            user32.ShowWindow(hwnd, SW_HIDE)
            return 0
        return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def ensure_created(self) -> int:
        if self._hwnd:
            return self._hwnd
        user32, _s, _g, kernel32 = _win32()
        hinst = kernel32.GetModuleHandleW(None)
        if not self._class_registered:
            self._wndproc_ref = WNDPROC(self._wnd_proc)
            wc = WNDCLASSW()
            wc.lpfnWndProc = self._wndproc_ref
            wc.hInstance = hinst
            wc.lpszClassName = self._class_name
            if not user32.RegisterClassW(ctypes.byref(wc)):
                raise OSError("RegisterClassW for HudOverlayWindow failed")
            self._class_registered = True

        scr_w = int(user32.GetSystemMetrics(SM_CXSCREEN)) or 1920
        scr_h = int(user32.GetSystemMetrics(SM_CYSCREEN)) or 1080
        w = min(self.width, max(360, scr_w - 80))
        h = self.height
        x = max(0, (scr_w - w) // 2)
        y = max(0, scr_h - h - self.bottom_margin)
        self.width = w
        self.height = h

        hwnd = user32.CreateWindowExW(
            HUD_WINDOW_EX_STYLE,
            self._class_name,
            HUD_WINDOW_TITLE,
            WS_POPUP,
            x,
            y,
            w,
            h,
            None,
            None,
            hinst,
            None,
        )
        if not hwnd:
            raise OSError("CreateWindowExW for HudOverlayWindow failed")
        self._hwnd = int(hwnd)
        return self._hwnd

    def show_event(self, event: dict[str, Any]) -> None:
        if str(event.get("event_type") or "").lower() == "clear":
            self.hide()
            return
        hwnd = self.ensure_created()
        user32, _s, gdi32, _k = _win32()
        screen_dc = user32.GetDC(None)
        if not screen_dc:
            return
        mem_dc = None
        hbmp = None
        old_obj = None
        try:
            mem_dc = gdi32.CreateCompatibleDC(screen_dc)
            bmi = BITMAPINFO()
            bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.bmiHeader.biWidth = self.width
            bmi.bmiHeader.biHeight = -self.height
            bmi.bmiHeader.biPlanes = 1
            bmi.bmiHeader.biBitCount = 32
            bmi.bmiHeader.biCompression = BI_RGB
            bits_ptr = ctypes.c_void_p()
            hbmp = gdi32.CreateDIBSection(
                screen_dc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0
            )
            if not hbmp or not bits_ptr.value:
                return
            old_obj = gdi32.SelectObject(mem_dc, hbmp)
            _render_hud_banner_into_dib(mem_dc, bits_ptr.value, self.width, self.height, event)

            scr_w = int(user32.GetSystemMetrics(SM_CXSCREEN)) or 1920
            scr_h = int(user32.GetSystemMetrics(SM_CYSCREEN)) or 1080
            dst_pt = POINT(max(0, (scr_w - self.width) // 2), max(0, scr_h - self.height - self.bottom_margin))
            src_pt = POINT(0, 0)
            sz = SIZE(self.width, self.height)
            bf = BLENDFUNCTION(AC_SRC_OVER, 0, 232, AC_SRC_ALPHA)
            user32.UpdateLayeredWindow(
                hwnd,
                screen_dc,
                ctypes.byref(dst_pt),
                ctypes.byref(sz),
                mem_dc,
                ctypes.byref(src_pt),
                0,
                ctypes.byref(bf),
                ULW_ALPHA,
            )
            user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
            ttl = max(500, min(60000, int(event.get("ttl_ms") or 7000)))
            user32.SetTimer(hwnd, TIMER_HUD_HIDE_ID, ttl, None)
        finally:
            if mem_dc and old_obj:
                gdi32.SelectObject(mem_dc, old_obj)
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if mem_dc:
                gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(None, screen_dc)

    def hide(self) -> None:
        if not self._hwnd:
            return
        user32, _s, _g, _k = _win32()
        user32.KillTimer(self._hwnd, TIMER_HUD_HIDE_ID)
        user32.ShowWindow(self._hwnd, SW_HIDE)

    def destroy(self) -> None:
        user32, _s, _g, kernel32 = _win32()
        if self._hwnd:
            try:
                user32.KillTimer(self._hwnd, TIMER_HUD_HIDE_ID)
                user32.DestroyWindow(self._hwnd)
            except Exception:
                pass
            self._hwnd = None
        if self._class_registered:
            try:
                user32.UnregisterClassW(self._class_name, kernel32.GetModuleHandleW(None))
            except Exception:
                pass
            self._class_registered = False


def create_state_hicon(state: str, size: int = 32) -> int:
    """Programmatically synthesize a crisp 32x32 ARGB Win32 `HICON` in memory (zero image files).

    Caller MUST destroy the returned handle via `destroy_hicon(hicon)` to guarantee 0 leaked GDI objects.
    """
    norm_state = str(state or "starting").strip().lower()
    if norm_state not in TRAY_STATE_COLORS:
        norm_state = "starting"
    r_col, g_col, b_col = TRAY_STATE_COLORS[norm_state]

    user32, _shell32, gdi32, _kernel32 = _win32()
    w = max(16, int(size))
    h = w

    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = w
    bmi.bmiHeader.biHeight = -h  # top-down DIB
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = BI_RGB

    bits_ptr = ctypes.c_void_p()
    hdc = user32.GetDC(None)
    if not hdc:
        raise OSError("GetDC(None) failed")
    hbm_color = None
    hbm_mask = None
    try:
        hbm_color = gdi32.CreateDIBSection(hdc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits_ptr), None, 0)
        if not hbm_color or not bits_ptr.value:
            raise OSError("CreateDIBSection failed")

        # Draw crisp circular badge with dark inner core + crisp white "E" glyph (premultiplied BGRA)
        buf = bytearray(w * h * 4)
        cx = (w - 1) * 0.5
        cy = (h - 1) * 0.5
        outer_r = w * 0.47
        ring_inner_r = w * 0.36
        # Normalized "E" glyph coordinates inside [-1, 1]
        for y in range(h):
            dy = y - cy
            for x in range(w):
                dx = x - cx
                dist = (dx * dx + dy * dy) ** 0.5
                if dist > outer_r + 0.8:
                    continue
                alpha = max(0.0, min(1.0, (outer_r + 0.6 - dist) / 1.2))
                if dist >= ring_inner_r:
                    pr, pg, pb = r_col, g_col, b_col
                else:
                    # Dark slate core background (#0f172a) with crisp white "E"
                    nx = dx / (w * 0.25)
                    ny = dy / (h * 0.25)
                    in_e = (
                        (-0.68 <= nx <= -0.25 and -0.78 <= ny <= 0.78)
                        or (-0.68 <= nx <= 0.65 and -0.78 <= ny <= -0.42)
                        or (-0.68 <= nx <= 0.50 and -0.18 <= ny <= 0.18)
                        or (-0.68 <= nx <= 0.65 and 0.42 <= ny <= 0.78)
                    )
                    if in_e:
                        pr, pg, pb = 248, 250, 252
                    else:
                        pr, pg, pb = 15, 23, 42

                ia = int(round(alpha * 255))
                idx = (y * w + x) * 4
                buf[idx + 0] = int((pb * ia) // 255)
                buf[idx + 1] = int((pg * ia) // 255)
                buf[idx + 2] = int((pr * ia) // 255)
                buf[idx + 3] = ia

        ctypes.memmove(bits_ptr.value, (ctypes.c_ubyte * len(buf)).from_buffer(buf), len(buf))
        hbm_mask = gdi32.CreateBitmap(w, h, 1, 1, None)
        if not hbm_mask:
            raise OSError("CreateBitmap mask failed")

        ii = ICONINFO()
        ii.fIcon = True
        ii.xHotspot = 0
        ii.yHotspot = 0
        ii.hbmMask = hbm_mask
        ii.hbmColor = hbm_color
        hicon = user32.CreateIconIndirect(ctypes.byref(ii))
        if not hicon:
            raise OSError("CreateIconIndirect failed")
        return int(hicon)
    finally:
        if hbm_color:
            gdi32.DeleteObject(hbm_color)
        if hbm_mask:
            gdi32.DeleteObject(hbm_mask)
        user32.ReleaseDC(None, hdc)


def destroy_hicon(hicon: int | None) -> bool:
    if not hicon:
        return False
    user32, _shell32, _gdi32, _kernel32 = _win32()
    return bool(user32.DestroyIcon(wintypes.HICON(int(hicon))))


class SingleInstanceMutex:
    """Win32 Named Mutex guard preventing duplicate tray supervisor instances."""

    def __init__(self, name: str = DEFAULT_MUTEX_NAME) -> None:
        self.name = str(name)
        self._handle: int | None = None
        self.already_exists: bool = False

    def acquire(self) -> bool:
        """Acquire mutex; returns True if primary instance, False if already running."""
        _u, _s, _g, kernel32 = _win32()
        ctypes.set_last_error(0)
        h = kernel32.CreateMutexW(None, False, self.name)
        err = ctypes.get_last_error()
        if not h:
            raise OSError(f"CreateMutexW({self.name!r}) failed (err={err})")
        self._handle = int(h)
        if err == ERROR_ALREADY_EXISTS:
            self.already_exists = True
            return False
        self.already_exists = False
        return True

    def release(self) -> None:
        if self._handle:
            _u, _s, _g, kernel32 = _win32()
            kernel32.CloseHandle(wintypes.HANDLE(self._handle))
            self._handle = None


def build_login_autostart_command(repo_root: Path = REPO_ROOT) -> str:
    """Build UAC-free HKCU Run command string (`pythonw.exe` + `ek_tray.pyw --enable-hotkeys --minimized`)."""
    root = Path(repo_root).resolve()
    pyw = root / "poc" / ".venv" / "Scripts" / "pythonw.exe"
    tray_script = root / "poc" / "poc_a_router" / "ek_tray.pyw"
    return f'"{pyw}" "{tray_script}" --enable-hotkeys --minimized'


def is_login_autostart_enabled(value_name: str = RUN_REG_VALUE_NAME) -> bool:
    if winreg is None:
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_READ) as key:
            val, _rtype = winreg.QueryValueEx(key, value_name)
            return bool(str(val or "").strip())
    except FileNotFoundError:
        return False
    except OSError:
        return False


def set_login_autostart(
    enabled: bool,
    *,
    repo_root: Path = REPO_ROOT,
    value_name: str = RUN_REG_VALUE_NAME,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Toggle UAC-free `HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run` entry."""
    cmd = build_login_autostart_command(repo_root)
    if dry_run or winreg is None:
        return {
            "enabled": bool(enabled),
            "dry_run": True,
            "registry_path": f"HKCU\\{RUN_REG_PATH}\\{value_name}",
            "command": cmd if enabled else None,
        }
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, RUN_REG_PATH, 0, winreg.KEY_SET_VALUE) as key:
        if enabled:
            winreg.SetValueEx(key, value_name, 0, winreg.REG_SZ, cmd)
        else:
            try:
                winreg.DeleteValue(key, value_name)
            except FileNotFoundError:
                pass
    return {
        "enabled": bool(enabled),
        "dry_run": False,
        "registry_path": f"HKCU\\{RUN_REG_PATH}\\{value_name}",
        "command": cmd if enabled else None,
    }


class RotatingLogWriter:
    """Thread-safe zero-dependency rotating log file writer (`2 MiB x 2` files by default)."""

    def __init__(
        self,
        log_path: Path,
        *,
        max_bytes: int = DEFAULT_LOG_MAX_BYTES,
        backup_count: int = DEFAULT_LOG_BACKUPS,
    ) -> None:
        self.log_path = Path(log_path).resolve()
        self.max_bytes = max(4096, int(max_bytes))
        self.backup_count = max(1, int(backup_count))
        self._lock = threading.Lock()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def _rotate_if_needed_locked(self, incoming_bytes: int) -> None:
        if not self.log_path.exists():
            return
        try:
            cur_size = self.log_path.stat().st_size
        except OSError:
            return
        if cur_size + incoming_bytes <= self.max_bytes:
            return
        oldest = self.log_path.with_name(f"{self.log_path.name}.{self.backup_count}")
        if oldest.exists():
            try:
                oldest.unlink()
            except OSError:
                pass
        for idx in range(self.backup_count - 1, 0, -1):
            src = self.log_path.with_name(f"{self.log_path.name}.{idx}")
            dst = self.log_path.with_name(f"{self.log_path.name}.{idx + 1}")
            if src.exists():
                try:
                    os.replace(src, dst)
                except OSError:
                    pass
        bak1 = self.log_path.with_name(f"{self.log_path.name}.1")
        try:
            os.replace(self.log_path, bak1)
        except OSError:
            pass

    def write_line(self, text: str) -> None:
        line = text if text.endswith("\n") else (text + "\n")
        raw = line.encode("utf-8", errors="replace")
        with self._lock:
            self._rotate_if_needed_locked(len(raw))
            with self.log_path.open("ab") as fh:
                fh.write(raw)

    def info(self, msg: str) -> None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        self.write_line(f"[{ts}] [ek_tray] {msg}")


def launch_native_gui_window(
    *,
    repo_root: Path = REPO_ROOT,
    host: str = "127.0.0.1",
    port: int = 18080,
) -> str:
    """Open the zero-dependency Native Desktop Cockpit (`ek_gui.pyw`) via pythonw.exe (~20 MB, 0 browser RAM)."""
    root = Path(repo_root).resolve()
    gui_script = root / "poc" / "poc_a_router" / "ek_gui.pyw"
    if not gui_script.is_file():
        return launch_cockpit_window(f"http://{host}:{port}/ui")
    pyw = root / "poc" / ".venv" / "Scripts" / "pythonw.exe"
    if not pyw.is_file():
        pyw = Path(sys.executable)
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(
        [str(pyw), str(gui_script), "--host", str(host), "--port", str(int(port))],
        cwd=str(root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        creationflags=flags,
    )
    return f"native_gui:{gui_script}"


def launch_cockpit_window(ui_url: str) -> str:
    """Open Cockpit v2 in Edge `--app` frameless mode (or default browser fallback)."""
    edge_candidates = [
        shutil.which("msedge"),
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for cand in edge_candidates:
        if cand and Path(cand).is_file():
            flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            subprocess.Popen(
                [str(cand), f"--app={ui_url}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=flags,
            )
            return f"edge_app:{cand}"
    import webbrowser

    webbrowser.open(ui_url, new=2)
    return "default_browser"


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout_sec: float = 2.0,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return json.loads(resp.read().decode("utf-8"))


class EngramTraySupervisor:
    """Windowless Windows 11 system tray supervisor managing the owned child NPU daemon PID."""

    def __init__(
        self,
        *,
        repo_root: Path = REPO_ROOT,
        config_path: Path | None = None,
        log_path: Path | None = None,
        host: str = "127.0.0.1",
        port: int | None = None,
        mutex_name: str = DEFAULT_MUTEX_NAME,
        open_ui_on_duplicate: bool = True,
        extra_serve_args: Sequence[str] = (),
        child_cmd_override: Sequence[str] | None = None,
        auto_quit_after_sec: float = 0.0,
        no_bootstrap: bool = False,
        enable_hotkeys: bool = False,
        hud_enabled: bool = True,
        open_gui_on_start: bool = True,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.config_path = (
            Path(config_path).resolve()
            if config_path is not None
            else (self.repo_root / "runtime" / "gateway_config.json")
        )
        self.log_path = (
            Path(log_path).resolve()
            if log_path is not None
            else (self.repo_root / "runtime" / "logs" / "ek_daemon.log")
        )
        self.host = str(host or "127.0.0.1")
        self._explicit_port = int(port) if port is not None else None
        self.port = self._resolve_initial_port()
        self.mutex_name = str(mutex_name)
        self.open_ui_on_duplicate = bool(open_ui_on_duplicate)
        self.open_gui_on_start = bool(open_gui_on_start)
        self.extra_serve_args = list(extra_serve_args)
        self.child_cmd_override = list(child_cmd_override) if child_cmd_override is not None else None
        self.auto_quit_after_sec = max(0.0, float(auto_quit_after_sec))
        self.no_bootstrap = bool(no_bootstrap)
        self.enable_hotkeys = bool(enable_hotkeys)
        self._hud_enabled = bool(hud_enabled)
        self._ui_lang: str = str(load_ui_prefs(self.repo_root).get("lang", "ja"))
        self._registered_hotkeys: list[int] = []
        self._hud_window: HudOverlayWindow | None = None
        self._hud_queue_lock = threading.Lock()
        self._pending_hud_events: list[dict[str, Any]] = []
        self._hud_sse_thread: threading.Thread | None = None
        self._hud_sse_stop = threading.Event()
        self._translating_screen = False
        self._voice_capture_active = False
        self._tts_muted = False

        self.logger = RotatingLogWriter(self.log_path)
        self._mutex = SingleInstanceMutex(self.mutex_name)
        self._proc_lock = threading.RLock()
        self._child_proc: subprocess.Popen[bytes] | None = None
        self._child_pid: int | None = None
        self._stopping = False
        self._switching = False

        self._state: str = "starting"
        self._last_status: dict[str, Any] = {}
        self._tooltip: str = t("tray_tip_starting", self._ui_lang, port=self.port)[:127]

        self._hwnd: int | None = None
        self._wndproc_ref: Any = None
        self._class_name: str = f"EngramKernelTrayWnd_{os.getpid()}_{int(time.time() * 1000) % 100000}"
        self._hicons: dict[str, int] = {}
        self._nid_added: bool = False

    def _resolve_initial_port(self) -> int:
        if self._explicit_port is not None:
            return self._explicit_port
        if self.config_path.is_file():
            try:
                cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
                if cfg.get("port") is not None:
                    return int(cfg["port"])
            except Exception:
                pass
        return 18080

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def ui_url(self) -> str:
        return f"{self.base_url}/ui"

    @property
    def owned_child_pid(self) -> int | None:
        with self._proc_lock:
            return self._child_pid

    def build_daemon_command(self) -> list[str]:
        if self.child_cmd_override is not None:
            return list(self.child_cmd_override)
        py_exe = self.repo_root / "poc" / ".venv" / "Scripts" / "python.exe"
        if not py_exe.is_file():
            py_exe = Path(sys.executable)
        ek_cli = self.repo_root / "poc" / "ek_cli.py"
        cmd = [str(py_exe), str(ek_cli), "serve", "--config-file", str(self.config_path)]
        if self._explicit_port is not None:
            cmd.extend(["--port", str(self._explicit_port)])
        if self.host and self.host != "127.0.0.1":
            cmd.extend(["--host", self.host])
        cmd.extend(self.extra_serve_args)
        return cmd

    def ensure_gateway_config_bootstrapped(self) -> bool:
        """Auto-run setup_hermes_dogfood.py windowless if gateway_config.json is missing."""
        if self.no_bootstrap or self.child_cmd_override is not None or self.config_path.is_file():
            return True
        py_exe = self.repo_root / "poc" / ".venv" / "Scripts" / "python.exe"
        setup_py = self.repo_root / "poc" / "scripts" / "setup_hermes_dogfood.py"
        if not py_exe.is_file() or not setup_py.is_file():
            self.logger.info(f"Cannot bootstrap config: missing {py_exe} or {setup_py}")
            return False
        self.logger.info("runtime/gateway_config.json missing; bootstrapping via setup_hermes_dogfood.py...")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        res = subprocess.run(
            [str(py_exe), str(setup_py), "--install-hermes-profile"],
            cwd=str(self.repo_root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=flags,
            check=False,
        )
        out_txt = (res.stdout or b"").decode("utf-8", errors="replace")
        for line in out_txt.splitlines():
            self.logger.write_line(f"[bootstrap] {line}")
        if res.returncode == 0:
            self.port = self._resolve_initial_port()
            return True
        self.logger.info(f"Bootstrap failed with exit code {res.returncode}")
        return False

    def _pipe_reader_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stdout
        if stream is not None:
            try:
                for raw_line in iter(stream.readline, b""):
                    if not raw_line:
                        break
                    self.logger.write_line(raw_line.decode("utf-8", errors="replace").rstrip("\r\n"))
            except Exception:
                pass
            finally:
                try:
                    stream.close()
                except Exception:
                    pass
        rc = proc.wait()
        self.logger.info(f"Child daemon PID={proc.pid} exited with code {rc}")
        respawn = False
        with self._proc_lock:
            if self._child_proc is proc:
                self._child_proc = None
                self._child_pid = None
                if not self._stopping:
                    if rc == RESTART_REQUESTED_EXIT_CODE:
                        respawn = True
                    else:
                        self._state = "error"
                        self._tooltip = f"Engram Kernel [:{self.port}] Stopped (exit {rc})"
        if respawn:
            self.logger.info("Exit code 42 detected; auto-respawning NPU daemon...")
            self.start_child_daemon()

    def start_child_daemon(self) -> int | None:
        """Spawn owned child daemon with `CREATE_NO_WINDOW` (zero console window)."""
        with self._proc_lock:
            if self._child_proc is not None and self._child_proc.poll() is None:
                return int(self._child_proc.pid)
            if not self.ensure_gateway_config_bootstrapped():
                self._state = "error"
                self._tooltip = f"Engram Kernel [:{self.port}] Config bootstrap failed"
                return None

            cmd = self.build_daemon_command()
            self._state = "starting"
            self._tooltip = f"Engram Kernel [:{self.port}] Starting NPU..."
            self.logger.info(f"Spawning child daemon: {' '.join(cmd)}")
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=flags,
            )
            self._child_proc = proc
            self._child_pid = int(proc.pid)
            t = threading.Thread(target=self._pipe_reader_loop, args=(proc,), daemon=True, name="ek-tray-logpipe")
            t.start()
            return self._child_pid

    def stop_child_daemon(self, timeout_sec: float = 5.0) -> bool:
        """Gracefully terminate ONLY the owned child daemon PID (never blanket taskkill)."""
        with self._proc_lock:
            proc = self._child_proc
        if proc is None:
            return True
        pid = proc.pid
        if proc.poll() is None:
            self.logger.info(f"Stopping owned child daemon PID={pid}...")
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                self.logger.info(f"Child PID={pid} did not exit in {timeout_sec}s; forcing kill on owned PID only")
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
        with self._proc_lock:
            if self._child_proc is proc:
                self._child_proc = None
                self._child_pid = None
        return proc.poll() is not None

    def restart_child_daemon(self) -> int | None:
        self.logger.info("Restarting owned NPU daemon...")
        self._state = "starting"
        self._tooltip = f"Engram Kernel [:{self.port}] Restarting..."
        self._update_tray_icon()
        self.stop_child_daemon()
        return self.start_child_daemon()

    def poll_daemon_status(self, timeout_sec: float = 1.2) -> dict[str, Any] | None:
        """Poll `GET /v1/status` and update supervisor state + localized tooltip string."""
        self._ui_lang = str(load_ui_prefs(self.repo_root).get("lang", self._ui_lang))
        try:
            st = _http_json(f"{self.base_url}/v1/status", method="GET", timeout_sec=timeout_sec)
        except Exception:
            with self._proc_lock:
                alive = self._child_proc is not None and self._child_proc.poll() is None
            if self._switching or alive:
                self._state = "starting"
                key = "tray_tip_switching" if self._switching else "tray_tip_starting"
                self._tooltip = t(key, self._ui_lang, port=self.port)[:127]
            else:
                self._state = "error"
                self._tooltip = t("tray_tip_offline", self._ui_lang, port=self.port)[:127]
            return None

        self._last_status = st
        if self._switching:
            self._state = "starting"
            self._tooltip = t("tray_tip_switching", self._ui_lang, port=self.port)[:127]
            return st

        st_str = str(st.get("status") or "ok").lower()
        if st.get("ready") is False or st_str == "starting":
            if st_str == "error" or str(st.get("startup_phase") or "").lower() == "error":
                self._state = "error"
                self._tooltip = t("tray_tip_offline", self._ui_lang, port=self.port)[:127]
            else:
                self._state = "starting"
                el_s = float(st.get("startup_elapsed_ms", 0.0)) / 1000.0
                base_tip = t("tray_tip_starting", self._ui_lang, port=self.port)
                self._tooltip = (f"{base_tip} ({el_s:.0f}s)" if el_s > 0.0 else base_tip)[:127]
            return st

        c_prof = str(st.get("core_profile") or "balanced").strip().lower()
        self._state = "ultra-slim" if c_prof == "ultra-slim" else "balanced"
        dev_short = "NPU" if "npu" in str(st.get("device", "")).lower() or "boost" in str(st.get("device", "")).lower() else str(st.get("device", "HAL"))[:16]
        mods_cnt = len(st.get("mods") or [])
        ag = st.get("auto_game") or {}
        ag_tag = " Auto-Game" if ag.get("auto_switched_active") else ""
        tb = st.get("turbo_status") or {}
        tb_tag = " Turbo" if tb.get("turbo_enabled") else ""
        aj = st.get("async_jobs") or {}
        aj_active = int(aj.get("active_jobs", aj.get("active_count", 0)) or 0)
        aj_tag = f" Jobs:{aj_active}" if aj_active > 0 else ""
        if c_prof == "ultra-slim":
            prof_label = f"Ultra-Slim (24L{ag_tag})"
        elif c_prof == "tier-m-4b":
            prof_label = "Tier-M 4B (36L GPU)"
        elif c_prof == "tier-m-8b":
            prof_label = "Tier-M 8B (36L dGPU)"
        else:
            prof_label = "Balanced (28L)"
        mods_lbl = f"Mod {mods_cnt}件" if self._ui_lang == "ja" else f"{mods_cnt} Mods"
        tip = f"Engram Kernel v1.0 [:{self.port}] {prof_label}{tb_tag}{aj_tag} | {dev_short} | {mods_lbl}"
        self._tooltip = tip[:127]
        return st

    def request_toggle_turbo(self) -> None:
        """Toggle opt-in NPU Turbo Speculative Mode (`off` <-> `auto`) asynchronously."""
        cur_en = bool((self._last_status.get("turbo_status") or {}).get("turbo_enabled", False))
        target_mode = "off" if cur_en else "auto"

        def _worker() -> None:
            try:
                res = _http_json(
                    f"{self.base_url}/v1/core/turbo_config",
                    method="POST",
                    payload={"speculative_mode": target_mode},
                    timeout_sec=15.0,
                )
                self.logger.info(
                    f"Turbo Speculative Mode toggled -> mode={res.get('speculative_mode')} "
                    f"(effective={res.get('effective_mode')})"
                )
            except Exception as exc:
                self.logger.info(f"Turbo Speculative Mode toggle failed: {exc}")
            finally:
                self.poll_daemon_status()
                self._update_tray_icon()

        threading.Thread(target=_worker, daemon=True, name="ek-tray-turbo").start()

    def request_translate_active_screen(self) -> None:
        """Trigger instant active-window/subtitle OCR translation (`POST /v1/perception/translate_query`)."""
        if self._translating_screen:
            return
        self._translating_screen = True

        def _worker() -> None:
            try:
                res = _http_json(
                    f"{self.base_url}/v1/perception/translate_query",
                    method="POST",
                    payload={
                        "window_query": "foreground",
                        "region_hint": "auto",
                        "target_lang": "ja",
                        "style_mode": "literal_clean",
                        "emit_hud": True,
                    },
                    timeout_sec=30.0,
                )
                self.logger.info(
                    f"Screen OCR translate done in {res.get('total_wall_ms')} ms "
                    f"(hud_event_id={res.get('hud_event_id')})"
                )
            except Exception as exc:
                self.logger.info(f"Screen OCR translate failed: {exc}")
            finally:
                self._translating_screen = False

        threading.Thread(target=_worker, daemon=True, name="ek-tray-screen-ocr").start()

    def toggle_hud_overlay(self) -> None:
        self._hud_enabled = not self._hud_enabled
        self.logger.info(f"HUD Overlay toggled -> enabled={self._hud_enabled}")
        if not self._hud_enabled:
            if self._hud_window is not None:
                self._hud_window.hide()
            self._stop_hud_sse_listener()
        else:
            self._start_hud_sse_listener()

    def request_toggle_voice_capture(self) -> None:
        """Toggle opt-in Voice Interpreter Mic/Loopback capture (`Alt+Shift+V`)."""
        target_active = not self._voice_capture_active

        def _worker() -> None:
            try:
                if target_active:
                    res = _http_json(
                        f"{self.base_url}/v1/voice/capture/start",
                        method="POST",
                        payload={
                            "source": "mic",
                            "target_lang": "ja",
                            "speak_tts": not self._tts_muted,
                            "play_audio": not self._tts_muted,
                            "emit_hud": True,
                        },
                        timeout_sec=5.0,
                    )
                    self._voice_capture_active = bool(res.get("capture_active", True))
                else:
                    res = _http_json(
                        f"{self.base_url}/v1/voice/capture/stop",
                        method="POST",
                        payload={},
                        timeout_sec=5.0,
                    )
                    self._voice_capture_active = bool(res.get("capture_active", False))
                self.logger.info(f"Voice Interpreter Capture toggled -> active={self._voice_capture_active}")
            except Exception as exc:
                self.logger.info(f"Voice Interpreter Capture toggle failed: {exc}")

        threading.Thread(target=_worker, daemon=True, name="ek-tray-voice-cap").start()

    def request_toggle_tts_mute(self) -> None:
        """Toggle TTS Read-Aloud Mute/Unmute and immediately flush active audio on mute (`Alt+Shift+M`)."""
        target_muted = not self._tts_muted

        def _worker() -> None:
            try:
                res = _http_json(
                    f"{self.base_url}/v1/voice/tts/stop",
                    method="POST",
                    payload={"muted": target_muted},
                    timeout_sec=5.0,
                )
                self._tts_muted = bool(res.get("tts_muted", target_muted))
                self.logger.info(f"TTS Read-Aloud Mute toggled -> muted={self._tts_muted}")
            except Exception as exc:
                self._tts_muted = target_muted
                self.logger.info(f"TTS Mute toggle failed: {exc}")

        threading.Thread(target=_worker, daemon=True, name="ek-tray-tts-mute").start()

    def _start_hud_sse_listener(self) -> None:
        if self._stopping or not self._hud_enabled:
            return
        if self._hud_sse_thread is not None and self._hud_sse_thread.is_alive():
            return
        self._hud_sse_stop.clear()

        def _sse_loop() -> None:
            url = f"{self.base_url}/v1/hud/events"
            while not self._stopping and not self._hud_sse_stop.is_set() and self._hud_enabled:
                try:
                    req = urllib.request.Request(url, headers={"Accept": "text/event-stream"})
                    with urllib.request.urlopen(req, timeout=25.0) as resp:
                        for raw_line in resp:
                            if self._stopping or self._hud_sse_stop.is_set() or not self._hud_enabled:
                                break
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line.startswith("data:"):
                                continue
                            payload_str = line[5:].strip()
                            if not payload_str:
                                continue
                            try:
                                ev = json.loads(payload_str)
                            except Exception:
                                continue
                            with self._hud_queue_lock:
                                self._pending_hud_events.append(ev)
                                if len(self._pending_hud_events) > 32:
                                    self._pending_hud_events = self._pending_hud_events[-32:]
                            if self._hwnd:
                                user32, _s, _g, _k = _win32()
                                user32.PostMessageW(self._hwnd, WM_HUD_EVENT, 0, 0)
                except Exception:
                    if self._stopping or self._hud_sse_stop.is_set():
                        break
                    time.sleep(1.5)

        self._hud_sse_thread = threading.Thread(target=_sse_loop, daemon=True, name="ek-tray-hud-sse")
        self._hud_sse_thread.start()

    def _stop_hud_sse_listener(self) -> None:
        self._hud_sse_stop.set()

    def _register_global_hotkeys(self) -> None:
        if not self.enable_hotkeys or not self._hwnd:
            return
        user32, _s, _g, _k = _win32()
        mods = MOD_ALT | MOD_SHIFT | MOD_NOREPEAT
        for hk_id, vk, label in (
            (HOTKEY_TRANSLATE_ID, VK_T, "Alt+Shift+T"),
            (HOTKEY_TOGGLE_HUD_ID, VK_H, "Alt+Shift+H"),
            (HOTKEY_VOICE_CAPTURE_ID, VK_V, "Alt+Shift+V"),
            (HOTKEY_TTS_MUTE_ID, VK_M, "Alt+Shift+M"),
        ):
            if user32.RegisterHotKey(self._hwnd, hk_id, mods, vk):
                self._registered_hotkeys.append(hk_id)
                self.logger.info(f"Registered global hotkey {label}")
            else:
                self.logger.info(f"Warning: global hotkey {label} already in use by another app (non-fatal)")

    def _unregister_global_hotkeys(self) -> None:
        if not self._hwnd or not self._registered_hotkeys:
            return
        user32, _s, _g, _k = _win32()
        for hk_id in list(self._registered_hotkeys):
            try:
                user32.UnregisterHotKey(self._hwnd, hk_id)
            except Exception:
                pass
        self._registered_hotkeys.clear()

    def request_toggle_auto_game(self) -> None:
        """Toggle 3D-Game Auto-Coexistence mode (`POST /v1/core/auto_game_config`) asynchronously."""
        cur_en = bool((self._last_status.get("auto_game") or {}).get("enabled", False))
        target_en = not cur_en

        def _worker() -> None:
            try:
                res = _http_json(
                    f"{self.base_url}/v1/core/auto_game_config",
                    method="POST",
                    payload={"enabled": target_en},
                    timeout_sec=5.0,
                )
                self.logger.info(f"Auto Game-Mode toggled -> enabled={res.get('enabled')}")
            except Exception as exc:
                self.logger.info(f"Auto Game-Mode toggle failed: {exc}")
            finally:
                self.poll_daemon_status()
                self._update_tray_icon()

        threading.Thread(target=_worker, daemon=True, name="ek-tray-autogame").start()

    def request_core_profile_switch(self, target_profile: str) -> None:
        """Trigger live `POST /v1/core/switch_profile` on a background thread (non-blocking UI)."""
        if self._switching:
            return
        self._switching = True
        self._state = "starting"
        self._tooltip = f"Engram Kernel [:{self.port}] Switching -> {target_profile}..."
        self._update_tray_icon()

        def _worker() -> None:
            try:
                self.logger.info(f"Requesting live core profile switch -> {target_profile}")
                res = _http_json(
                    f"{self.base_url}/v1/core/switch_profile",
                    method="POST",
                    payload={"core_profile": target_profile, "persist_config": True},
                    timeout_sec=120.0,
                )
                self.logger.info(
                    f"Core profile switched -> {res.get('core_profile')} ({res.get('active_core_family')}) "
                    f"in {res.get('elapsed_ms')} ms"
                )
            except Exception as exc:
                self.logger.info(f"Core profile switch failed: {exc}")
            finally:
                self._switching = False
                self.poll_daemon_status()
                self._update_tray_icon()

        threading.Thread(target=_worker, daemon=True, name="ek-tray-switch").start()

    # ------------------------------------------------------------------
    # Win32 Tray Icon & Native Context Menu
    # ------------------------------------------------------------------

    def _init_icons(self) -> None:
        for st_name in TRAY_STATE_COLORS:
            if st_name not in self._hicons:
                self._hicons[st_name] = create_state_hicon(st_name, size=32)

    def _destroy_icons(self) -> None:
        for hicon in self._hicons.values():
            destroy_hicon(hicon)
        self._hicons.clear()

    def _build_nid(self) -> NOTIFYICONDATAW:
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = self._hwnd
        nid.uID = 1
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP
        nid.uCallbackMessage = WM_TRAYICON
        nid.hIcon = self._hicons.get(self._state) or next(iter(self._hicons.values()))
        nid.szTip = self._tooltip[:127]
        return nid

    def _update_tray_icon(self) -> None:
        if not self._hwnd or not self._nid_added:
            return
        _u, shell32, _g, _k = _win32()
        nid = self._build_nid()
        shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(nid))

    def get_localized_menu_labels(self, lang: str | None = None) -> dict[int, str]:
        """Return localized Win32 right-click context menu labels for the given language."""
        L = normalize_lang(lang) if lang is not None else str(load_ui_prefs(self.repo_root).get("lang", self._ui_lang))
        tb_mode = str((self._last_status.get("turbo_status") or {}).get("speculative_mode") or "off")
        return {
            CMD_OPEN_UI: t("tray_open_gui", L),
            CMD_OPEN_WEB_UI: t("tray_open_web_ui", L),
            CMD_TRANSLATE_SCREEN: t("tray_translate_screen", L),
            CMD_TOGGLE_HUD: t("tray_toggle_hud", L),
            CMD_TOGGLE_VOICE_CAPTURE: t("tray_voice_capture", L),
            CMD_TOGGLE_TTS_MUTE: t("tray_tts_mute", L),
            CMD_CORE_BALANCED: t("tray_core_balanced", L),
            CMD_CORE_ULTRASLIM: t("tray_core_ultraslim", L),
            CMD_CORE_TIER_M_4B: t("tray_core_tier_m_4b", L),
            CMD_CORE_TIER_M_8B: t("tray_core_tier_m_8b", L),
            CMD_TOGGLE_AUTO_GAME: t("tray_auto_game", L),
            CMD_TOGGLE_TURBO: t("tray_turbo", L, mode=tb_mode),
            CMD_TOGGLE_LANG: t("tray_lang_toggle", L),
            CMD_OPEN_LOG: t("tray_open_log", L),
            CMD_TOGGLE_LOGIN: t("tray_run_at_login", L),
            CMD_RESTART_DAEMON: t("tray_restart_daemon", L),
            CMD_QUIT: t("tray_quit", L),
        }

    def toggle_ui_language(self) -> str:
        """Toggle persisted UI language (`ja` <-> `en`) and refresh tooltip immediately."""
        cur = str(load_ui_prefs(self.repo_root).get("lang", self._ui_lang))
        nxt = "en" if cur == "ja" else "ja"
        self._ui_lang = str(save_ui_prefs(self.repo_root, {"lang": nxt}).get("lang", nxt))
        self.logger.info(f"UI language switched -> {self._ui_lang}")
        self.poll_daemon_status(timeout_sec=0.8)
        self._update_tray_icon()
        return self._ui_lang

    def _show_context_menu(self) -> None:
        if not self._hwnd:
            return
        user32, _s, _g, _k = _win32()
        hmenu = user32.CreatePopupMenu()
        if not hmenu:
            return
        try:
            self._ui_lang = str(load_ui_prefs(self.repo_root).get("lang", self._ui_lang))
            labels = self.get_localized_menu_labels(self._ui_lang)
            cur_prof = str(self._last_status.get("core_profile") or self._state).lower()
            avail_map = {
                str(p.get("profile_name") or "").lower(): bool(p.get("model_exists", False))
                for p in (self._last_status.get("available_core_profiles") or [])
                if isinstance(p, dict)
            }
            bal_flags = MF_STRING | (MF_CHECKED if cur_prof == "balanced" else 0) | (MF_GRAYED if self._switching else 0)
            slim_flags = MF_STRING | (MF_CHECKED if cur_prof == "ultra-slim" else 0) | (MF_GRAYED if self._switching else 0)
            tm4_ready = avail_map.get("tier-m-4b", False)
            tm8_ready = avail_map.get("tier-m-8b", False)
            tm4_flags = MF_STRING | (MF_CHECKED if cur_prof == "tier-m-4b" else 0) | (MF_GRAYED if (self._switching or not tm4_ready) else 0)
            tm8_flags = MF_STRING | (MF_CHECKED if cur_prof == "tier-m-8b" else 0) | (MF_GRAYED if (self._switching or not tm8_ready) else 0)
            ag_enabled = bool((self._last_status.get("auto_game") or {}).get("enabled", False))
            ag_flags = MF_STRING | (MF_CHECKED if ag_enabled else 0)
            tb_status = self._last_status.get("turbo_status") or {}
            tb_enabled = bool(tb_status.get("turbo_enabled", False))
            tb_flags = MF_STRING | (MF_CHECKED if tb_enabled else 0)
            hud_flags = MF_STRING | (MF_CHECKED if self._hud_enabled else 0)
            tr_scr_flags = MF_STRING | (MF_GRAYED if self._translating_screen else 0)
            v_status = self._last_status.get("voice") or {}
            v_cap_on = bool(v_status.get("capture_active", self._voice_capture_active))
            v_muted = bool(v_status.get("tts_muted", self._tts_muted))
            v_cap_flags = MF_STRING | (MF_CHECKED if v_cap_on else 0)
            v_mute_flags = MF_STRING | (MF_CHECKED if v_muted else 0)
            login_flags = MF_STRING | (MF_CHECKED if is_login_autostart_enabled() else 0)

            user32.AppendMenuW(hmenu, MF_STRING, CMD_OPEN_UI, labels[CMD_OPEN_UI])
            user32.AppendMenuW(hmenu, MF_STRING, CMD_OPEN_WEB_UI, labels[CMD_OPEN_WEB_UI])
            user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
            user32.AppendMenuW(hmenu, tr_scr_flags, CMD_TRANSLATE_SCREEN, labels[CMD_TRANSLATE_SCREEN])
            user32.AppendMenuW(hmenu, hud_flags, CMD_TOGGLE_HUD, labels[CMD_TOGGLE_HUD])
            user32.AppendMenuW(hmenu, v_cap_flags, CMD_TOGGLE_VOICE_CAPTURE, labels[CMD_TOGGLE_VOICE_CAPTURE])
            user32.AppendMenuW(hmenu, v_mute_flags, CMD_TOGGLE_TTS_MUTE, labels[CMD_TOGGLE_TTS_MUTE])
            user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
            user32.AppendMenuW(hmenu, bal_flags, CMD_CORE_BALANCED, labels[CMD_CORE_BALANCED])
            user32.AppendMenuW(hmenu, slim_flags, CMD_CORE_ULTRASLIM, labels[CMD_CORE_ULTRASLIM])
            user32.AppendMenuW(hmenu, tm4_flags, CMD_CORE_TIER_M_4B, labels[CMD_CORE_TIER_M_4B])
            user32.AppendMenuW(hmenu, tm8_flags, CMD_CORE_TIER_M_8B, labels[CMD_CORE_TIER_M_8B])
            user32.AppendMenuW(hmenu, ag_flags, CMD_TOGGLE_AUTO_GAME, labels[CMD_TOGGLE_AUTO_GAME])
            user32.AppendMenuW(hmenu, tb_flags, CMD_TOGGLE_TURBO, labels[CMD_TOGGLE_TURBO])
            user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
            user32.AppendMenuW(hmenu, MF_STRING, CMD_TOGGLE_LANG, labels[CMD_TOGGLE_LANG])
            user32.AppendMenuW(hmenu, MF_STRING, CMD_OPEN_LOG, labels[CMD_OPEN_LOG])
            user32.AppendMenuW(hmenu, login_flags, CMD_TOGGLE_LOGIN, labels[CMD_TOGGLE_LOGIN])
            user32.AppendMenuW(hmenu, MF_STRING, CMD_RESTART_DAEMON, labels[CMD_RESTART_DAEMON])
            user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
            user32.AppendMenuW(hmenu, MF_STRING, CMD_QUIT, labels[CMD_QUIT])

            pt = POINT()
            user32.GetCursorPos(ctypes.byref(pt))
            user32.SetForegroundWindow(self._hwnd)
            user32.TrackPopupMenu(hmenu, TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON, pt.x, pt.y, 0, self._hwnd, None)
            user32.PostMessageW(self._hwnd, 0, 0, 0)
        finally:
            user32.DestroyMenu(hmenu)

    def _on_menu_command(self, cmd_id: int) -> None:
        if cmd_id == CMD_OPEN_UI:
            launch_native_gui_window(repo_root=self.repo_root, host=self.host, port=self.port)
        elif cmd_id == CMD_OPEN_WEB_UI:
            launch_cockpit_window(self.ui_url)
        elif cmd_id == CMD_TOGGLE_LANG:
            self.toggle_ui_language()
        elif cmd_id == CMD_CORE_BALANCED:
            self.request_core_profile_switch("balanced")
        elif cmd_id == CMD_CORE_ULTRASLIM:
            self.request_core_profile_switch("ultra-slim")
        elif cmd_id == CMD_CORE_TIER_M_4B:
            self.request_core_profile_switch("tier-m-4b")
        elif cmd_id == CMD_CORE_TIER_M_8B:
            self.request_core_profile_switch("tier-m-8b")
        elif cmd_id == CMD_TOGGLE_AUTO_GAME:
            self.request_toggle_auto_game()
        elif cmd_id == CMD_TOGGLE_TURBO:
            self.request_toggle_turbo()
        elif cmd_id == CMD_TRANSLATE_SCREEN:
            self.request_translate_active_screen()
        elif cmd_id == CMD_TOGGLE_HUD:
            self.toggle_hud_overlay()
        elif cmd_id == CMD_TOGGLE_VOICE_CAPTURE:
            self.request_toggle_voice_capture()
        elif cmd_id == CMD_TOGGLE_TTS_MUTE:
            self.request_toggle_tts_mute()
        elif cmd_id == CMD_OPEN_LOG:
            if not self.log_path.exists():
                self.logger.info("Log file opened from tray menu")
            try:
                os.startfile(str(self.log_path))  # type: ignore[attr-defined]
            except Exception as exc:
                self.logger.info(f"Failed to open log file: {exc}")
        elif cmd_id == CMD_TOGGLE_LOGIN:
            cur = is_login_autostart_enabled()
            res = set_login_autostart(not cur, repo_root=self.repo_root)
            self.logger.info(f"Run at Windows Login -> {res['enabled']}")
        elif cmd_id == CMD_RESTART_DAEMON:
            threading.Thread(target=self.restart_child_daemon, daemon=True, name="ek-tray-restart").start()
        elif cmd_id == CMD_QUIT:
            self._initiate_shutdown()

    def _initiate_shutdown(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        self._stop_hud_sse_listener()
        self._unregister_global_hotkeys()
        if self._hud_window is not None:
            self._hud_window.destroy()
            self._hud_window = None
        self.logger.info("Quit requested; shutting down owned child daemon and removing tray icon...")
        self.stop_child_daemon()
        user32, shell32, _g, _k = _win32()
        if self._hwnd and self._nid_added:
            nid = self._build_nid()
            shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
            self._nid_added = False
        if self._hwnd:
            user32.KillTimer(self._hwnd, TIMER_POLL_ID)
            if self.auto_quit_after_sec > 0.0:
                user32.KillTimer(self._hwnd, TIMER_AUTOQUIT_ID)
            user32.DestroyWindow(self._hwnd)

    def _wnd_proc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        user32, _s, _g, _k = _win32()
        if msg == WM_TRAYICON:
            ev = int(lparam) & 0xFFFF
            if ev == WM_LBUTTONDBLCLK:
                launch_native_gui_window(repo_root=self.repo_root, host=self.host, port=self.port)
                return 0
            if ev == WM_RBUTTONUP:
                self._show_context_menu()
                return 0
        elif msg == WM_COMMAND:
            cmd_id = int(wparam) & 0xFFFF
            self._on_menu_command(cmd_id)
            return 0
        elif msg == WM_HOTKEY:
            hk_id = int(wparam)
            if hk_id == HOTKEY_TRANSLATE_ID:
                self.request_translate_active_screen()
                return 0
            if hk_id == HOTKEY_TOGGLE_HUD_ID:
                self.toggle_hud_overlay()
                return 0
            if hk_id == HOTKEY_VOICE_CAPTURE_ID:
                self.request_toggle_voice_capture()
                return 0
            if hk_id == HOTKEY_TTS_MUTE_ID:
                self.request_toggle_tts_mute()
                return 0
        elif msg == WM_HUD_EVENT:
            with self._hud_queue_lock:
                evs = list(self._pending_hud_events)
                self._pending_hud_events.clear()
            if self._hud_enabled and evs:
                if self._hud_window is None:
                    self._hud_window = HudOverlayWindow()
                self._hud_window.show_event(evs[-1])
            return 0
        elif msg == WM_TIMER:
            if int(wparam) == TIMER_AUTOQUIT_ID:
                self._initiate_shutdown()
                return 0
            if int(wparam) == TIMER_POLL_ID:
                self.poll_daemon_status(timeout_sec=0.8)
                self._update_tray_icon()
                next_ms = 300 if (self._state == "starting" or self._switching) else 3000
                user32.SetTimer(hwnd, TIMER_POLL_ID, next_ms, None)
                return 0
        elif msg == WM_DESTROY:
            user32.PostQuitMessage(0)
            return 0
        return int(user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def run(self) -> int:
        """Start the Win32 message loop and supervise the child NPU daemon."""
        if not self._mutex.acquire():
            self.logger.info("Another EngramTraySupervisor instance is already running.")
            if self.open_ui_on_duplicate:
                launch_native_gui_window(repo_root=self.repo_root, host=self.host, port=self.port)
            self._mutex.release()
            return 0

        user32, shell32, _gdi32, kernel32 = _win32()
        hinst = kernel32.GetModuleHandleW(None)
        self._init_icons()
        self._wndproc_ref = WNDPROC(self._wnd_proc)

        wc = WNDCLASSW()
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.lpszClassName = self._class_name
        atom = user32.RegisterClassW(ctypes.byref(wc))
        if not atom:
            self._destroy_icons()
            self._mutex.release()
            raise OSError("RegisterClassW failed")

        try:
            hwnd = user32.CreateWindowExW(
                0,
                self._class_name,
                "EngramKernelTraySupervisor",
                0,
                0,
                0,
                0,
                0,
                None,
                None,
                hinst,
                None,
            )
            if not hwnd:
                raise OSError("CreateWindowExW failed")
            self._hwnd = int(hwnd)

            nid = self._build_nid()
            if not shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(nid)):
                raise OSError("Shell_NotifyIconW(NIM_ADD) failed")
            self._nid_added = True

            self.start_child_daemon()
            if self.open_gui_on_start and self.auto_quit_after_sec <= 0.0:
                launch_native_gui_window(repo_root=self.repo_root, host=self.host, port=self.port)
            self._register_global_hotkeys()
            if self._hud_enabled:
                self._start_hud_sse_listener()
            user32.SetTimer(self._hwnd, TIMER_POLL_ID, 350, None)
            if self.auto_quit_after_sec > 0.0:
                user32.SetTimer(self._hwnd, TIMER_AUTOQUIT_ID, max(200, int(self.auto_quit_after_sec * 1000)), None)

            msg = MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
            return 0
        finally:
            self._stopping = True
            self._stop_hud_sse_listener()
            self._unregister_global_hotkeys()
            if self._hud_window is not None:
                self._hud_window.destroy()
                self._hud_window = None
            self.stop_child_daemon()
            if self._hwnd and self._nid_added:
                nid = self._build_nid()
                shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
                self._nid_added = False
            self._destroy_icons()
            try:
                user32.UnregisterClassW(self._class_name, hinst)
            except Exception:
                pass
            self._mutex.release()


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_headless_self_check() -> dict[str, Any]:
    """Deterministic CI self-check (0 GUI windows, 0 browser popups, 0 registry writes, 0 live :18080 impact)."""
    t0 = time.perf_counter()

    # 1. GDI HICON creation & zero-leak destruction across all 4 states
    # Warm up Win32 GDI subsystem once so one-time process stock objects are initialized before baseline.
    warm_h = create_state_hicon("starting", size=32)
    assert warm_h > 0 and destroy_hicon(warm_h)
    gdi_before = get_process_gdi_object_count()
    created_icons: dict[str, int] = {}
    for _cycle in range(2):
        for st_name in ("starting", "balanced", "ultra-slim", "error"):
            hicon = create_state_hicon(st_name, size=32)
            assert hicon > 0, f"create_state_hicon({st_name!r}) returned invalid handle {hicon}"
            created_icons[st_name] = hicon
        for st_name, hicon in created_icons.items():
            assert destroy_hicon(hicon), f"destroy_hicon({st_name!r}) returned False"
    gdi_after = get_process_gdi_object_count()
    assert gdi_after <= gdi_before, f"GDI handle leak detected: before={gdi_before}, after={gdi_after}"

    # 2. Win32 Named Mutex single-instance acquisition & duplicate detection
    test_mutex_name = rf"Local\EngramTraySelfCheck_{os.getpid()}_{int(time.time() * 1000) % 100000}"
    m1 = SingleInstanceMutex(test_mutex_name)
    m2 = SingleInstanceMutex(test_mutex_name)
    try:
        assert m1.acquire() is True and m1.already_exists is False
        assert m2.acquire() is False and m2.already_exists is True
    finally:
        m2.release()
        m1.release()

    # 3. Dry-run UAC-free HKCU Run command formatting (zero registry mutation!)
    dry_on = set_login_autostart(True, repo_root=REPO_ROOT, dry_run=True)
    dry_off = set_login_autostart(False, repo_root=REPO_ROOT, dry_run=True)
    assert dry_on["dry_run"] is True and "pythonw.exe" in str(dry_on["command"]) and "ek_tray.pyw" in str(dry_on["command"])
    assert dry_off["dry_run"] is True and dry_off["command"] is None

    # 4. Ephemeral-port owned child process spawn -> status poll -> rotating log -> graceful PID stop
    eph_port = _find_free_loopback_port()
    with tempfile.TemporaryDirectory(prefix="ek_tray_ci_") as tmp:
        td = Path(tmp)
        log_file = td / "ek_daemon.log"
        # Tiny ephemeral stdlib HTTP child simulating /v1/status & /v1/core/switch_profile
        child_code = (
            "import json, sys; from http.server import BaseHTTPRequestHandler, HTTPServer\n"
            f"port = {eph_port}\n"
            "state = {'core_profile': 'balanced', 'device': 'Intel(R) AI Boost', 'mods': ['m1'], 'auto_game': {'enabled': False, 'auto_switched_active': False}, 'turbo_status': {'speculative_mode': 'off', 'turbo_enabled': False, 'effective_mode': 'off'}}\n"
            "class H(BaseHTTPRequestHandler):\n"
            "  def log_message(self, *a): pass\n"
            "  def do_GET(self):\n"
            "    raw = json.dumps({'status':'ok', **state}).encode()\n"
            "    self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length', str(len(raw))); self.end_headers(); self.wfile.write(raw)\n"
            "  def do_POST(self):\n"
            "    ln = int(self.headers.get('Content-Length','0')); d = json.loads(self.rfile.read(ln) or b'{}')\n"
            "    if self.path == '/v1/core/auto_game_config':\n"
            "      state['auto_game']['enabled'] = bool(d.get('enabled', state['auto_game']['enabled']))\n"
            "      raw = json.dumps({'status':'ok', **state['auto_game']}).encode()\n"
            "    elif self.path == '/v1/core/turbo_config':\n"
            "      m = str(d.get('speculative_mode', 'off'))\n"
            "      state['turbo_status'].update({'speculative_mode': m, 'turbo_enabled': m != 'off', 'effective_mode': 'prompt_lookup' if m != 'off' else 'off'})\n"
            "      raw = json.dumps({'status':'ok', **state['turbo_status']}).encode()\n"
            "    else:\n"
            "      state['core_profile'] = d.get('core_profile', state['core_profile'])\n"
            "      raw = json.dumps({'status':'ok', 'core_profile': state['core_profile'], 'elapsed_ms': 1.0}).encode()\n"
            "    self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length', str(len(raw))); self.end_headers(); self.wfile.write(raw)\n"
            "print('[mock_daemon] started', flush=True)\n"
            "HTTPServer(('127.0.0.1', port), H).serve_forever()\n"
        )
        py_exe = REPO_ROOT / "poc" / ".venv" / "Scripts" / "python.exe"
        sup = EngramTraySupervisor(
            repo_root=REPO_ROOT,
            log_path=log_file,
            host="127.0.0.1",
            port=eph_port,
            mutex_name=test_mutex_name,
            open_ui_on_duplicate=False,
            child_cmd_override=[str(py_exe), "-c", child_code],
            no_bootstrap=True,
        )
        pid = sup.start_child_daemon()
        assert pid is not None and pid > 0, "Failed to spawn child daemon"
        try:
            st = None
            deadline = time.perf_counter() + 8.0
            while time.perf_counter() < deadline:
                st = sup.poll_daemon_status(timeout_sec=0.5)
                if st is not None:
                    break
                time.sleep(0.1)
            assert st is not None and sup._state == "balanced", f"Expected balanced state, got {sup._state!r}"
            assert "Balanced (28L)" in sup._tooltip
            # Verify live switch poll transition to ultra-slim
            _http_json(
                f"{sup.base_url}/v1/core/switch_profile",
                method="POST",
                payload={"core_profile": "ultra-slim", "persist_config": False},
                timeout_sec=2.0,
            )
            st2 = sup.poll_daemon_status(timeout_sec=1.0)
            assert st2 is not None and sup._state == "ultra-slim" and "Ultra-Slim (24L)" in sup._tooltip
            # Verify Auto Game-Mode toggle menu command
            assert CMD_TOGGLE_AUTO_GAME == 1008
            _http_json(
                f"{sup.base_url}/v1/core/auto_game_config",
                method="POST",
                payload={"enabled": True},
                timeout_sec=2.0,
            )
            st3 = sup.poll_daemon_status(timeout_sec=1.0)
            assert st3 is not None and bool((st3.get("auto_game") or {}).get("enabled")) is True
            # Verify Turbo Speculative Mode toggle menu command
            assert CMD_TOGGLE_TURBO == 1009
            _http_json(
                f"{sup.base_url}/v1/core/turbo_config",
                method="POST",
                payload={"speculative_mode": "auto"},
                timeout_sec=2.0,
            )
            st4 = sup.poll_daemon_status(timeout_sec=1.0)
            assert st4 is not None and bool((st4.get("turbo_status") or {}).get("turbo_enabled")) is True
            assert "Turbo" in sup._tooltip
            # Verify Stage-18 HUD overlay & Stage-19 Voice menu commands / hotkey IDs
            assert CMD_TRANSLATE_SCREEN == 1010 and CMD_TOGGLE_HUD == 1011
            assert CMD_TOGGLE_VOICE_CAPTURE == 1012 and CMD_TOGGLE_TTS_MUTE == 1013
            assert HOTKEY_VOICE_CAPTURE_ID == 3 and HOTKEY_TTS_MUTE_ID == 4
            assert HUD_WINDOW_TITLE == "EngramKernelHudOverlay"
            assert (HUD_WINDOW_EX_STYLE & WS_EX_TRANSPARENT) != 0 and (HUD_WINDOW_EX_STYLE & WS_EX_NOACTIVATE) != 0
            assert (HUD_WINDOW_EX_STYLE & WS_EX_TOPMOST) != 0 and (HUD_WINDOW_EX_STYLE & WS_EX_LAYERED) != 0
            hud_render_check = verify_hud_renderer_headless(cycles=50)
            assert hud_render_check["gdi_leaked"] == 0 and hud_render_check["user_leaked"] == 0
        finally:
            stopped = sup.stop_child_daemon(timeout_sec=4.0)
            assert stopped is True and sup.owned_child_pid is None

        log_txt = log_file.read_text(encoding="utf-8") if log_file.exists() else ""
        assert "[mock_daemon] started" in log_txt, "RotatingLogWriter did not capture child stdout"

        # Verify RotatingLogWriter rotates cleanly when exceeding max_bytes
        rot = RotatingLogWriter(td / "rot.log", max_bytes=4096, backup_count=1)
        for i in range(120):
            rot.write_line(f"line-{i:04d} " + ("x" * 60))
        assert (td / "rot.log").is_file() and (td / "rot.log.1").is_file(), "RotatingLogWriter did not rotate"

    return {
        "status": "ok",
        "gdi_before": gdi_before,
        "gdi_after": gdi_after,
        "gdi_leaked": max(0, gdi_after - gdi_before),
        "states_verified": list(created_icons.keys()),
        "mutex_guard_ok": True,
        "autostart_dry_run_ok": True,
        "child_pid_lifecycle_ok": True,
        "log_rotation_ok": True,
        "auto_game_menu_ok": True,
        "turbo_menu_ok": True,
        "hud_overlay_menu_ok": True,
        "voice_menu_ok": True,
        "hud_renderer_50cycles": hud_render_check,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Engram Kernel Zero-Console Windows 11 System Tray Supervisor")
    p.add_argument("--config-file", type=Path, default=None, help="Path to gateway_config.json")
    p.add_argument("--log-file", type=Path, default=None, help="Path to rotating ek_daemon.log")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=None, help="Optional port override (defaults to config port or 18080)")
    p.add_argument("--mutex-name", default=DEFAULT_MUTEX_NAME)
    p.add_argument("--no-open-on-duplicate", action="store_true")
    p.add_argument("--auto-quit-after-sec", type=float, default=0.0, help="Optional auto-exit timer for automated E2E verification")
    p.add_argument("--no-bootstrap", action="store_true")
    p.add_argument("--enable-hotkeys", action="store_true", help="Register Alt+Shift+T/H/V/M global hotkeys")
    p.add_argument("--disable-hud", action="store_true", help="Start with click-through HUD overlay disabled")
    p.add_argument(
        "--minimized",
        "--no-open-gui-on-start",
        dest="minimized",
        action="store_true",
        help="Start silently in the system tray without opening the Native GUI window (used for Windows login autostart)",
    )
    p.add_argument(
        "--open-gui-on-start",
        dest="minimized",
        action="store_false",
        help="Open the Native Desktop GUI immediately on startup (default for interactive launches)",
    )
    p.add_argument("--headless-self-check", action="store_true", help="Run deterministic headless CI verification and exit")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args, unknown = parser.parse_known_args(list(argv) if argv is not None else None)
    if args.headless_self_check:
        res = run_headless_self_check()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    sup = EngramTraySupervisor(
        repo_root=REPO_ROOT,
        config_path=args.config_file,
        log_path=args.log_file,
        host=args.host,
        port=args.port,
        mutex_name=args.mutex_name,
        open_ui_on_duplicate=not bool(args.no_open_on_duplicate),
        extra_serve_args=unknown,
        auto_quit_after_sec=args.auto_quit_after_sec,
        no_bootstrap=bool(args.no_bootstrap),
        enable_hotkeys=bool(args.enable_hotkeys),
        hud_enabled=not bool(args.disable_hud),
        open_gui_on_start=not bool(args.minimized),
    )
    return int(sup.run())


if __name__ == "__main__":
    raise SystemExit(main())
