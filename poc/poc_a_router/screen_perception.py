"""Stage-18 Track 18-1: 0%-GPU Spatial Window & Region-Aware Fast Screen OCR (`/v1/perception/*`).

Zero extra packages beyond Python stdlib (`ctypes`, `subprocess`, `struct`, `base64`, `threading`)
and Windows 11 OS-native WinRT `Windows.Media.Ocr.OcrEngine` (with `en-US` and `ja` packs).

Key capabilities:
  1. Pure Win32 `ctypes` window topology (`EnumWindows`, `DwmGetWindowAttribute`, process basename
     lookup, PII title redaction, and self-HUD/Cockpit exclusion via `exclude_self=True`).
  2. Zero-GDI-leak in-memory 32-bit BMP capture (`CreateDIBSection`, `PrintWindow(PW_RENDERFULLCONTENT=2)`
     with `BitBlt` fallback) — 0% 3D-GPU interference, zero persistent screenshots on disk.
  3. Pure-GDI off-screen synthetic multi-region test frame renderer (`render_synthetic_multiregion_bmp`)
     so automated CI & live NPU benchmarks verify multi-region EN/JA spatial OCR with zero screen popups.
  4. Persistent warm background WinRT `Windows.Media.Ocr` stdio JSONL worker (`WarmWinRtOcrWorker`,
     `CREATE_NO_WINDOW`, lazy-started on first OCR request, deterministic owned-PID shutdown in `close()`).
  5. Spatial region clustering (`top-left` .. `bottom-right`, `is_subtitle_band`, `speaker_prefix`)
     and natural spatial query resolution (`右下` -> `bottom-right`, `字幕` -> `subtitle`, `speaker_hint`).
"""

from __future__ import annotations

import atexit
import base64
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import threading
import time
import zlib
from typing import Any, Mapping, Sequence

from poc_a_router.setup_doctor import scrub_pii_text

# Self window titles excluded when `exclude_self=True`
SELF_WINDOW_TITLES: tuple[str, ...] = (
    "EngramKernelHudOverlay",
    "EngramKernelTraySupervisor",
    "Engram Kernel Cockpit",
)

# Win32 Constants
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
PW_RENDERFULLCONTENT = 0x00000002
SRCCOPY = 0x00CC0020
BI_RGB = 0
DIB_RGB_COLORS = 0
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
GR_GDIOBJECTS = 0
GR_USEROBJECTS = 1
TRANSPARENT = 1
FW_SEMIBOLD = 600
FW_BOLD = 700
DEFAULT_CHARSET = 1
OUT_DEFAULT_PRECIS = 0
CLIP_DEFAULT_PRECIS = 0
CLEARTYPE_QUALITY = 5
DEFAULT_PITCH = 0
DT_LEFT = 0x00000000
DT_WORDBREAK = 0x00000010
DT_NOPREFIX = 0x00000800
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
SM_CXSCREEN = 0
SM_CYSCREEN = 1

# Japanese & English spatial region alias mapping
REGION_HINT_ALIASES: dict[str, str] = {
    "": "auto",
    "auto": "auto",
    "自動": "auto",
    "any": "auto",
    "subtitle": "subtitle",
    "subtitles": "subtitle",
    "caption": "subtitle",
    "captions": "subtitle",
    "字幕": "subtitle",
    "下": "subtitle",
    "下部": "subtitle",
    "下中央": "subtitle",
    "bottom": "subtitle",
    "bottom-center": "bottom-center",
    "bottom center": "bottom-center",
    "bottom_center": "bottom-center",
    "bottom-right": "bottom-right",
    "bottom right": "bottom-right",
    "bottom_right": "bottom-right",
    "br": "bottom-right",
    "右下": "bottom-right",
    "bottom-left": "bottom-left",
    "bottom left": "bottom-left",
    "bottom_left": "bottom-left",
    "bl": "bottom-left",
    "左下": "bottom-left",
    "top-left": "top-left",
    "top left": "top-left",
    "top_left": "top-left",
    "tl": "top-left",
    "左上": "top-left",
    "top-center": "top-center",
    "top center": "top-center",
    "top_center": "top-center",
    "top": "top-center",
    "上": "top-center",
    "上部": "top-center",
    "上中央": "top-center",
    "top-right": "top-right",
    "top right": "top-right",
    "top_right": "top-right",
    "tr": "top-right",
    "右上": "top-right",
    "center-left": "center-left",
    "center left": "center-left",
    "center_left": "center-left",
    "left": "center-left",
    "左": "center-left",
    "center": "center",
    "middle": "center",
    "dialog": "center",
    "中央": "center",
    "真ん中": "center",
    "中心": "center",
    "ダイアログ": "center",
    "center-right": "center-right",
    "center right": "center-right",
    "center_right": "center-right",
    "right": "center-right",
    "右": "center-right",
}

_SPEAKER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*\[([^\[\]\n]{1,28})\]\s*[:：]?\s*(.*)$"),
    re.compile(r"^\s*【([^【】\n]{1,28})】\s*[:：]?\s*(.*)$"),
    re.compile(r"^\s*<([^<>\n]{1,24})>\s*(.*)$"),
    re.compile(r"^\s*([A-Za-z][A-Za-z0-9_.\- ]{0,22}|[\u3040-\u30ff\u4e00-\u9fff]{1,12})\s*[:：]\s+(.*)$"),
)

_NON_SPEAKER_PREFIXES: frozenset[str] = frozenset(
    {"http", "https", "warning", "error", "alert", "info", "note", "tip", "system", "fps", "status"}
)

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_CJK_INTER_SPACE_RE = re.compile(
    r"(?<=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff、。！？「」『』（）【】])\s+(?=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff、。！？「」『』（）【】：:!])"
)
_CJK_NUM_PCT_RE = re.compile(r"(?<=\d)\s+%")


def _normalize_cjk_ocr_spacing(text: str) -> str:
    """Collapse spurious inter-character spaces emitted by Windows.Media.Ocr `ja` recognizer."""
    if not text or not _CJK_RE.search(text):
        return text
    out = _CJK_INTER_SPACE_RE.sub("", text)
    out = _CJK_NUM_PCT_RE.sub("%", out)
    return out


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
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


ENUMWINDOWSPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

_WIN32_APIS: tuple[Any, Any, Any, Any] | None = None


def _win32() -> tuple[Any, Any, Any, Any]:
    global _WIN32_APIS
    if _WIN32_APIS is not None:
        return _WIN32_APIS

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    try:
        dwmapi: Any = ctypes.WinDLL("dwmapi", use_last_error=True)
    except OSError:
        dwmapi = None

    # kernel32
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL

    # user32
    user32.EnumWindows.argtypes = [ENUMWINDOWSPROC, wintypes.LPARAM]
    user32.EnumWindows.restype = wintypes.BOOL
    user32.IsWindowVisible.argtypes = [wintypes.HWND]
    user32.IsWindowVisible.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [wintypes.HWND]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
    user32.GetWindowRect.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.GetDC.argtypes = [wintypes.HWND]
    user32.GetDC.restype = wintypes.HDC
    user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    user32.PrintWindow.restype = wintypes.BOOL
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
    user32.GetGuiResources.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    user32.GetGuiResources.restype = wintypes.DWORD
    user32.GetSystemMetrics.argtypes = [ctypes.c_int]
    user32.GetSystemMetrics.restype = ctypes.c_int

    # gdi32
    gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
    gdi32.CreateCompatibleDC.restype = wintypes.HDC
    gdi32.DeleteDC.argtypes = [wintypes.HDC]
    gdi32.DeleteDC.restype = wintypes.BOOL
    gdi32.CreateDIBSection.argtypes = [
        wintypes.HDC,
        ctypes.POINTER(BITMAPINFO),
        wintypes.UINT,
        ctypes.POINTER(ctypes.c_void_p),
        wintypes.HANDLE,
        wintypes.DWORD,
    ]
    gdi32.CreateDIBSection.restype = wintypes.HBITMAP
    gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
    gdi32.SelectObject.restype = wintypes.HGDIOBJ
    gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
    gdi32.DeleteObject.restype = wintypes.BOOL
    gdi32.BitBlt.argtypes = [
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.HDC,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.DWORD,
    ]
    gdi32.BitBlt.restype = wintypes.BOOL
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

    if dwmapi is not None:
        dwmapi.DwmGetWindowAttribute.argtypes = [
            wintypes.HWND,
            wintypes.DWORD,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        dwmapi.DwmGetWindowAttribute.restype = ctypes.c_long

    _WIN32_APIS = (user32, gdi32, kernel32, dwmapi)
    return _WIN32_APIS


def get_process_gdi_and_user_counts() -> tuple[int, int]:
    """Return `(gdi_objects, user_objects)` for current process leak auditing."""
    user32, _g, kernel32, _d = _win32()
    hproc = kernel32.GetCurrentProcess()
    return (
        int(user32.GetGuiResources(hproc, GR_GDIOBJECTS)),
        int(user32.GetGuiResources(hproc, GR_USEROBJECTS)),
    )


def _rgb(r: int, g: int, b: int) -> int:
    return (int(r) & 0xFF) | ((int(g) & 0xFF) << 8) | ((int(b) & 0xFF) << 16)


def _get_process_basename(pid: int) -> str:
    if pid <= 0:
        return ""
    _u, _g, kernel32, _d = _win32()
    hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, wintypes.DWORD(pid))
    if not hproc:
        return ""
    try:
        buf_len = wintypes.DWORD(512)
        buf = ctypes.create_unicode_buffer(buf_len.value)
        if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(buf_len)):
            return os.path.basename(buf.value)
        return ""
    finally:
        kernel32.CloseHandle(hproc)


def _get_window_bbox(hwnd: int) -> list[int]:
    user32, _g, _k, dwmapi = _win32()
    rect = RECT()
    if dwmapi is not None:
        hr = dwmapi.DwmGetWindowAttribute(
            wintypes.HWND(hwnd),
            wintypes.DWORD(DWMWA_EXTENDED_FRAME_BOUNDS),
            ctypes.byref(rect),
            wintypes.DWORD(ctypes.sizeof(RECT)),
        )
        if hr == 0:
            w = rect.right - rect.left
            h = rect.bottom - rect.top
            if w > 0 and h > 0:
                return [int(rect.left), int(rect.top), int(w), int(h)]
    if user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
        return [int(rect.left), int(rect.top), max(0, int(rect.right - rect.left)), max(0, int(rect.bottom - rect.top))]
    return [0, 0, 0, 0]


def _is_window_cloaked(hwnd: int) -> bool:
    _u, _g, _k, dwmapi = _win32()
    if dwmapi is None:
        return False
    cloaked = wintypes.DWORD(0)
    hr = dwmapi.DwmGetWindowAttribute(
        wintypes.HWND(hwnd),
        wintypes.DWORD(DWMWA_CLOAKED),
        ctypes.byref(cloaked),
        wintypes.DWORD(ctypes.sizeof(wintypes.DWORD)),
    )
    return hr == 0 and int(cloaked.value) != 0


def is_self_window_entry(entry: Mapping[str, Any], *, exclude_pids: set[int] | None = None) -> bool:
    """Return True if a window entry belongs to Engram Kernel's own HUD / Tray / Cockpit."""
    if exclude_pids and int(entry.get("pid") or 0) in exclude_pids:
        return True
    title = str(entry.get("title_redacted") or entry.get("title") or "").strip()
    for self_t in SELF_WINDOW_TITLES:
        if title == self_t or title.startswith(self_t):
            return True
    return False


def filter_window_list(
    windows: Sequence[Mapping[str, Any]],
    *,
    exclude_self: bool = True,
    exclude_pids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Filter window list applying `exclude_self` (also usable on synthetic window tables in tests)."""
    out: list[dict[str, Any]] = []
    for w in windows:
        item = dict(w)
        if exclude_self and is_self_window_entry(item, exclude_pids=exclude_pids):
            continue
        out.append(item)
    return out


def list_visible_windows(
    *,
    exclude_self: bool = True,
    exclude_pids: set[int] | None = None,
    min_size: int = 24,
) -> list[dict[str, Any]]:
    """Enumerate visible, uncloaked desktop windows with PII-scrubbed titles and DWM bounds."""
    user32, _g, _k, _d = _win32()
    fg_hwnd = int(user32.GetForegroundWindow() or 0)
    excl_pids = set(exclude_pids) if exclude_pids is not None else set()
    if exclude_self:
        excl_pids.add(os.getpid())

    collected: list[dict[str, Any]] = []

    def _cb(hwnd_val: int, _lparam: int) -> bool:
        hwnd = int(hwnd_val)
        if not user32.IsWindowVisible(wintypes.HWND(hwnd)):
            return True
        if user32.IsIconic(wintypes.HWND(hwnd)):
            return True
        if _is_window_cloaked(hwnd):
            return True
        tlen = int(user32.GetWindowTextLengthW(wintypes.HWND(hwnd)))
        if tlen <= 0:
            return True
        buf = ctypes.create_unicode_buffer(tlen + 2)
        user32.GetWindowTextW(wintypes.HWND(hwnd), buf, tlen + 1)
        raw_title = buf.value.strip()
        if not raw_title:
            return True

        pid_dw = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid_dw))
        pid = int(pid_dw.value)
        bbox = _get_window_bbox(hwnd)
        if bbox[2] < min_size or bbox[3] < min_size:
            return True

        entry = {
            "hwnd": hwnd,
            "pid": pid,
            "process_name": _get_process_basename(pid),
            "title_redacted": scrub_pii_text(raw_title),
            "bbox": bbox,
            "is_foreground": (hwnd == fg_hwnd),
        }
        if exclude_self and is_self_window_entry(entry, exclude_pids=excl_pids):
            return True
        collected.append(entry)
        return True

    cb_ref = ENUMWINDOWSPROC(_cb)
    user32.EnumWindows(cb_ref, 0)

    # Sort foreground first, keeping natural Z-order otherwise
    collected.sort(key=lambda x: (0 if x["is_foreground"] else 1))
    return collected


def resolve_window_query(
    window_query: str = "foreground",
    *,
    windows: Sequence[Mapping[str, Any]] | None = None,
    exclude_self: bool = True,
) -> dict[str, Any] | None:
    """Resolve a window query (`foreground`, `screen`, `Discord`, `Godot`, hwnd int) to a window."""
    q = str(window_query or "foreground").strip()
    q_low = q.lower()
    if q_low in ("screen", "desktop", "full", "fullscreen"):
        user32, _g, _k, _d = _win32()
        w = int(user32.GetSystemMetrics(SM_CXSCREEN)) or 1920
        h = int(user32.GetSystemMetrics(SM_CYSCREEN)) or 1080
        return {
            "hwnd": 0,
            "pid": 0,
            "process_name": "desktop",
            "title_redacted": "Primary Screen",
            "bbox": [0, 0, w, h],
            "is_foreground": False,
        }

    win_list = (
        filter_window_list(windows, exclude_self=exclude_self)
        if windows is not None
        else list_visible_windows(exclude_self=exclude_self)
    )
    if not win_list:
        return None

    if q_low in ("", "foreground", "active", "current"):
        for w in win_list:
            if w.get("is_foreground"):
                return dict(w)
        return dict(win_list[0])

    if q.isdigit():
        target_hwnd = int(q)
        for w in win_list:
            if int(w.get("hwnd") or 0) == target_hwnd:
                return dict(w)

    # Exact process stem or substring match on process_name / title_redacted
    scored: list[tuple[int, dict[str, Any]]] = []
    for w in win_list:
        pname = str(w.get("process_name") or "").lower()
        pstem = Path(pname).stem if pname else ""
        title = str(w.get("title_redacted") or "").lower()
        score = 0
        if q_low == pstem or q_low == pname:
            score = 100
        elif q_low in pstem or q_low in pname:
            score = 80
        elif q_low in title:
            score = 65
        if score > 0:
            if w.get("is_foreground"):
                score += 10
            scored.append((score, dict(w)))
    if scored:
        scored.sort(key=lambda pair: -pair[0])
        return scored[0][1]
    return None


def _pack_bgra_as_bmp32(width: int, height: int, bgra_bottom_up: bytes) -> bytes:
    """Wrap raw 32-bit bottom-up BGRA scanlines into a standard in-memory BMP file."""
    pixel_size = width * height * 4
    bf_off_bits = 14 + 40
    bf_size = bf_off_bits + pixel_size
    file_hdr = struct.pack("<2sIHHI", b"BM", bf_size, 0, 0, bf_off_bits)
    info_hdr = struct.pack(
        "<IiiHHIIiiII",
        40,
        width,
        height,  # positive height = standard bottom-up DIB
        1,
        32,
        BI_RGB,
        pixel_size,
        2835,
        2835,
        0,
        0,
    )
    return file_hdr + info_hdr + bgra_bottom_up


def parse_bmp_dimensions(bmp_bytes: bytes) -> tuple[int, int]:
    """Read `(width, height)` from an in-memory BMP header."""
    if len(bmp_bytes) < 26 or bmp_bytes[:2] != b"BM":
        raise ValueError("Invalid BMP payload (missing 'BM' signature)")
    w, h = struct.unpack_from("<ii", bmp_bytes, 18)
    return abs(int(w)), abs(int(h))


def capture_rect_or_window_bmp(
    *,
    hwnd: int | None = None,
    crop_bbox: Sequence[int] | None = None,
    window_bbox: Sequence[int] | None = None,
) -> tuple[bytes, list[int], dict[str, Any]]:
    """Capture a window or screen region into an in-memory 32-bit BMP with 0 GDI leaks.

    Returns `(bmp_bytes, captured_screen_bbox, meta)`.
    """
    t0 = time.perf_counter()
    user32, gdi32, _k, _d = _win32()

    if crop_bbox is not None and len(crop_bbox) == 4:
        x, y, w, h = (int(v) for v in crop_bbox)
        use_print_window = False
    elif hwnd and int(hwnd) > 0:
        wb = list(window_bbox) if (window_bbox and len(window_bbox) == 4) else _get_window_bbox(int(hwnd))
        x, y, w, h = (int(v) for v in wb)
        use_print_window = True
    else:
        w = int(user32.GetSystemMetrics(SM_CXSCREEN)) or 1920
        h = int(user32.GetSystemMetrics(SM_CYSCREEN)) or 1080
        x, y = 0, 0
        use_print_window = False

    w = max(16, min(4096, w))
    h = max(16, min(2160, h))

    screen_dc = user32.GetDC(None)
    if not screen_dc:
        raise OSError("GetDC(NULL) failed")
    mem_dc = None
    hbmp = None
    old_obj = None
    method_used = "bitblt"
    try:
        mem_dc = gdi32.CreateCompatibleDC(screen_dc)
        if not mem_dc:
            raise OSError("CreateCompatibleDC failed")

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = h  # bottom-up standard BMP
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        bits_ptr = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(
            screen_dc,
            ctypes.byref(bmi),
            DIB_RGB_COLORS,
            ctypes.byref(bits_ptr),
            None,
            0,
        )
        if not hbmp or not bits_ptr.value:
            raise OSError("CreateDIBSection failed")

        old_obj = gdi32.SelectObject(mem_dc, hbmp)

        captured_ok = False
        if use_print_window and hwnd:
            if user32.PrintWindow(wintypes.HWND(int(hwnd)), mem_dc, PW_RENDERFULLCONTENT):
                method_used = "print_window_full"
                captured_ok = True
        if not captured_ok:
            ok_blt = gdi32.BitBlt(mem_dc, 0, 0, w, h, screen_dc, x, y, SRCCOPY)
            if not ok_blt:
                raise OSError("BitBlt screen capture failed")
            method_used = "bitblt"

        pixel_size = w * h * 4
        raw_pixels = ctypes.string_at(bits_ptr.value, pixel_size)
        bmp_bytes = _pack_bgra_as_bmp32(w, h, raw_pixels)
    finally:
        if mem_dc and old_obj:
            gdi32.SelectObject(mem_dc, old_obj)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if mem_dc:
            gdi32.DeleteDC(mem_dc)
        if screen_dc:
            user32.ReleaseDC(None, screen_dc)

    capture_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return bmp_bytes, [x, y, w, h], {"capture_method": method_used, "capture_ms": capture_ms, "width": w, "height": h}


def render_synthetic_multiregion_bmp(
    blocks: Sequence[Mapping[str, Any]],
    *,
    width: int = 1280,
    height: int = 720,
    bg_rgb: tuple[int, int, int] = (14, 18, 28),
) -> bytes:
    """Render an off-screen 32-bit BMP containing crisp multi-region text panels (0 screen popups, 0 GDI leaks).

    Each item in `blocks` accepts:
      - `text`: str
      - `bbox`: `[x, y, w, h]`
      - `font_size`: optional int (default 26)
      - `font_name`: optional str (default `"Yu Gothic UI"` if CJK else `"Segoe UI"`)
      - `panel_rgb`: optional `(r, g, b)` (default `(24, 32, 48)`)
      - `fg_rgb`: optional `(r, g, b)` (default `(246, 250, 255)`)
    """
    user32, gdi32, _k, _d = _win32()
    w = max(64, int(width))
    h = max(64, int(height))

    mem_dc = gdi32.CreateCompatibleDC(None)
    if not mem_dc:
        raise OSError("CreateCompatibleDC(NULL) failed")
    hbmp = None
    old_bmp = None
    bg_brush = None
    try:
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = h  # standard bottom-up BMP
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        bits_ptr = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(
            mem_dc,
            ctypes.byref(bmi),
            DIB_RGB_COLORS,
            ctypes.byref(bits_ptr),
            None,
            0,
        )
        if not hbmp or not bits_ptr.value:
            raise OSError("CreateDIBSection failed")

        old_bmp = gdi32.SelectObject(mem_dc, hbmp)
        bg_brush = gdi32.CreateSolidBrush(_rgb(*bg_rgb))
        full_rc = RECT(0, 0, w, h)
        user32.FillRect(mem_dc, ctypes.byref(full_rc), bg_brush)
        gdi32.SetBkMode(mem_dc, TRANSPARENT)

        for blk in blocks:
            txt = str(blk.get("text") or "")
            bx, by, bw, bh = (int(v) for v in blk.get("bbox", [20, 20, 400, 100]))
            panel_rgb = tuple(blk.get("panel_rgb") or (24, 34, 52))
            fg_rgb = tuple(blk.get("fg_rgb") or (248, 250, 255))
            font_size = int(blk.get("font_size") or 26)
            default_font = "Yu Gothic UI" if _CJK_RE.search(txt) else "Segoe UI"
            font_name = str(blk.get("font_name") or default_font)

            p_brush = gdi32.CreateSolidBrush(_rgb(*panel_rgb))
            hfont = gdi32.CreateFontW(
                -font_size,
                0,
                0,
                0,
                FW_SEMIBOLD,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_DEFAULT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                CLEARTYPE_QUALITY,
                DEFAULT_PITCH,
                font_name,
            )
            old_font = None
            try:
                panel_rc = RECT(bx, by, bx + bw, by + bh)
                user32.FillRect(mem_dc, ctypes.byref(panel_rc), p_brush)
                if hfont:
                    old_font = gdi32.SelectObject(mem_dc, hfont)
                gdi32.SetTextColor(mem_dc, _rgb(*fg_rgb))
                pad = 12
                text_rc = RECT(bx + pad, by + pad, max(bx + pad + 10, bx + bw - pad), max(by + pad + 10, by + bh - pad))
                user32.DrawTextW(mem_dc, txt, -1, ctypes.byref(text_rc), DT_LEFT | DT_WORDBREAK | DT_NOPREFIX)
            finally:
                if old_font:
                    gdi32.SelectObject(mem_dc, old_font)
                if hfont:
                    gdi32.DeleteObject(hfont)
                if p_brush:
                    gdi32.DeleteObject(p_brush)

        raw_pixels = ctypes.string_at(bits_ptr.value, w * h * 4)
        return _pack_bgra_as_bmp32(w, h, raw_pixels)
    finally:
        if bg_brush:
            gdi32.DeleteObject(bg_brush)
        if old_bmp:
            gdi32.SelectObject(mem_dc, old_bmp)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(mem_dc)


# =============================================================================
# Persistent Warm WinRT `Windows.Media.Ocr` Stdio JSONL Worker
# =============================================================================

_WINRT_OCR_WORKER_PS1 = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.SoftwareBitmap, Windows.Foundation, ContentType=WindowsRuntime]
[void][Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Foundation, ContentType=WindowsRuntime]
[void][Windows.Storage.Streams.DataWriter, Windows.Foundation, ContentType=WindowsRuntime]
[void][Windows.Globalization.Language, Windows.Foundation, ContentType=WindowsRuntime]

$script:AsTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRtOp {
    param($WinRtOp, [Type]$ResultType)
    $m = $script:AsTaskGeneric.MakeGenericMethod($ResultType)
    $t = $m.Invoke($null, @($WinRtOp))
    $t.Wait(-1) | Out-Null
    return $t.Result
}

$script:Engines = @{}
$availTags = @([Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag })
foreach ($tag in $availTags) {
    try {
        $langObj = [Windows.Globalization.Language]::new($tag)
        $eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langObj)
        if ($null -ne $eng) { $script:Engines[$tag.ToLowerInvariant()] = $eng }
    } catch {}
}

function Select-OcrEngine {
    param([string]$Requested)
    $r = if ($Requested) { $Requested.Trim().ToLowerInvariant() } else { 'auto' }
    if ($r -eq 'ja' -or $r -eq 'ja-jp') {
        if ($script:Engines.ContainsKey('ja')) { return @('ja', $script:Engines['ja']) }
    }
    if ($r -eq 'en' -or $r -eq 'en-us') {
        if ($script:Engines.ContainsKey('en-us')) { return @('en-US', $script:Engines['en-us']) }
    }
    if ($r -eq 'auto') {
        if ($script:Engines.ContainsKey('en-us')) { return @('en-US', $script:Engines['en-us']) }
        if ($script:Engines.ContainsKey('ja')) { return @('ja', $script:Engines['ja']) }
    }
    foreach ($k in $script:Engines.Keys) {
        return @($k, $script:Engines[$k])
    }
    throw 'No Windows.Media.Ocr recognizer languages available'
}

$readyMsg = @{ ready = $true; worker_pid = $PID; languages = $availTags } | ConvertTo-Json -Compress
[Console]::Out.WriteLine($readyMsg)
[Console]::Out.Flush()

while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line) { break }
    if ($line.Length -eq 0) { continue }
    if ($line -eq 'QUIT') { break }
    $reqId = 0
    try {
        $tab1 = $line.IndexOf([char]9)
        $tab2 = if ($tab1 -ge 0) { $line.IndexOf([char]9, $tab1 + 1) } else { -1 }
        if ($tab1 -lt 0 -or $tab2 -lt 0) { throw 'Malformed OCR wire frame' }
        $reqId = [int]$line.Substring(0, $tab1)
        $langReq = $line.Substring($tab1 + 1, $tab2 - $tab1 - 1)
        $payloadStr = $line.Substring($tab2 + 1)
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        if ($payloadStr.StartsWith('Z:')) {
            $compBytes = [System.Convert]::FromBase64String($payloadStr.Substring(2))
            $inMs = [System.IO.MemoryStream]::new($compBytes)
            $outMs = [System.IO.MemoryStream]::new()
            try {
                $ds = [System.IO.Compression.DeflateStream]::new($inMs, [System.IO.Compression.CompressionMode]::Decompress)
                try { $ds.CopyTo($outMs) } finally { $ds.Dispose() }
                $bmpBytes = $outMs.ToArray()
            } finally {
                $inMs.Dispose()
                $outMs.Dispose()
            }
        } else {
            $bmpBytes = [System.Convert]::FromBase64String($payloadStr)
        }
        $stream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
        $writer = [Windows.Storage.Streams.DataWriter]::new($stream.GetOutputStreamAt(0))
        $softwareBmp = $null
        try {
            $writer.WriteBytes($bmpBytes)
            $storeOp = $writer.StoreAsync()
            $null = Await-WinRtOp $storeOp ([uint32])
            $writer.DetachStream() | Out-Null
            $stream.Seek(0)
            $decoder = Await-WinRtOp ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
            $softwareBmp = Await-WinRtOp ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
            $sel = Select-OcrEngine $langReq
            $usedLang = $sel[0]
            $engine = $sel[1]
            $ocrRes = Await-WinRtOp ($engine.RecognizeAsync($softwareBmp)) ([Windows.Media.Ocr.OcrResult])
            $outLines = New-Object System.Collections.ArrayList
            foreach ($ol in $ocrRes.Lines) {
                $minX = 1e9; $minY = 1e9; $maxX = -1e9; $maxY = -1e9
                $wArr = New-Object System.Collections.ArrayList
                foreach ($wd in $ol.Words) {
                    $br = $wd.BoundingRect
                    $wx = [int][Math]::Round($br.X)
                    $wy = [int][Math]::Round($br.Y)
                    $ww = [int][Math]::Round($br.Width)
                    $wh = [int][Math]::Round($br.Height)
                    if ($wx -lt $minX) { $minX = $wx }
                    if ($wy -lt $minY) { $minY = $wy }
                    if (($wx + $ww) -gt $maxX) { $maxX = $wx + $ww }
                    if (($wy + $wh) -gt $maxY) { $maxY = $wy + $wh }
                    [void]$wArr.Add(@{ text = $wd.Text; bbox = @($wx, $wy, $ww, $wh) })
                }
                if ($minX -gt $maxX) { $minX = 0; $minY = 0; $maxX = 0; $maxY = 0 }
                [void]$outLines.Add(@{
                    text = $ol.Text
                    bbox = @([int]$minX, [int]$minY, [int]([Math]::Max(0, $maxX - $minX)), [int]([Math]::Max(0, $maxY - $minY)))
                    words = @($wArr)
                })
            }
            $sw.Stop()
            $resp = @{
                id = $reqId
                ok = $true
                lang = $usedLang
                ocr_ms = [Math]::Round($sw.Elapsed.TotalMilliseconds, 2)
                lines = @($outLines)
            }
        } finally {
            if ($null -ne $softwareBmp) { try { $softwareBmp.Dispose() } catch {} }
            if ($null -ne $writer) { try { $writer.Dispose() } catch {} }
            if ($null -ne $stream) { try { $stream.Dispose() } catch {} }
        }
        [Console]::Out.WriteLine(($resp | ConvertTo-Json -Compress -Depth 6))
        [Console]::Out.Flush()
    } catch {
        $errResp = @{
            id = $reqId
            ok = $false
            error = $_.Exception.Message
            lines = @()
        }
        [Console]::Out.WriteLine(($errResp | ConvertTo-Json -Compress))
        [Console]::Out.Flush()
    }
}
"""


class WarmWinRtOcrWorker:
    """Persistent warm Windows 11 `Windows.Media.Ocr` stdio worker (0 per-frame spawn overhead)."""

    def __init__(self, *, startup_timeout_sec: float = 15.0) -> None:
        self._startup_timeout_sec = float(startup_timeout_sec)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._worker_pid: int | None = None
        self._available_languages: list[str] = []
        self._req_seq: int = 0
        self._closed: bool = False
        atexit.register(self.close)

    @property
    def worker_pid(self) -> int | None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return int(self._proc.pid)
            return None

    @property
    def available_languages(self) -> list[str]:
        with self._lock:
            return list(self._available_languages)

    def _ensure_started_locked(self) -> subprocess.Popen[str]:
        if self._closed:
            raise RuntimeError("WarmWinRtOcrWorker is already closed")
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        enc_cmd = base64.b64encode(_WINRT_OCR_WORKER_PS1.encode("utf-16-le")).decode("ascii")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-EncodedCommand",
                enc_cmd,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=flags,
        )
        assert proc.stdout is not None and proc.stdin is not None
        ready_line = proc.stdout.readline()
        if not ready_line:
            err_txt = (proc.stderr.read() if proc.stderr else "")[:400]
            try:
                proc.kill()
            except Exception:
                pass
            raise RuntimeError(f"WinRT OCR worker failed to start: {err_txt}")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            try:
                proc.kill()
            except Exception:
                pass
            raise RuntimeError(f"Unexpected WinRT OCR ready banner: {ready}")

        self._proc = proc
        self._worker_pid = int(proc.pid)
        self._available_languages = [str(x) for x in (ready.get("languages") or [])]
        return proc

    def recognize_bmp(self, bmp_bytes: bytes, *, ocr_lang: str = "auto") -> dict[str, Any]:
        """Recognize text lines + bounding boxes from an in-memory BMP via warm WinRT OCR."""
        lang_norm = str(ocr_lang or "auto").strip().lower()
        if lang_norm not in ("auto", "en", "en-us", "ja", "ja-jp"):
            raise ValueError(f"Unsupported ocr_lang {ocr_lang!r}; use 'auto', 'en', or 'ja'")

        if len(bmp_bytes) >= 65536:
            # Raw deflate (wbits=-15) matches .NET DeflateStream directly, shrinking 3.7 MB BMP -> ~40 KB
            comp_obj = zlib.compressobj(level=1, method=zlib.DEFLATED, wbits=-15)
            wire_payload = "Z:" + base64.b64encode(comp_obj.compress(bmp_bytes) + comp_obj.flush()).decode("ascii")
        else:
            wire_payload = base64.b64encode(bmp_bytes).decode("ascii")
        t0 = time.perf_counter()
        with self._lock:
            was_cold = self._proc is None or self._proc.poll() is not None
            proc = self._ensure_started_locked()
            assert proc.stdin is not None and proc.stdout is not None

            def _call(lang_code: str) -> dict[str, Any]:
                self._req_seq += 1
                req_id = self._req_seq
                proc.stdin.write(f"{req_id}\t{lang_code}\t{wire_payload}\n")
                proc.stdin.flush()
                raw_resp = proc.stdout.readline()
                if not raw_resp:
                    raise RuntimeError("WinRT OCR worker terminated unexpectedly")
                data = json.loads(raw_resp)
                if not data.get("ok"):
                    raise RuntimeError(f"WinRT OCR error: {data.get('error')}")
                return data

            res = _call(lang_norm)
            # In 'auto' mode, if primary en-US returns 0 lines and 'ja' pack is installed, retry with 'ja'
            if lang_norm == "auto" and not res.get("lines") and "ja" in [x.lower() for x in self._available_languages]:
                res_ja = _call("ja")
                if res_ja.get("lines"):
                    res = res_ja

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "lang": str(res.get("lang") or lang_norm),
            "ocr_ms": float(res.get("ocr_ms") or wall_ms),
            "wall_ms": wall_ms,
            "cold_start": was_cold,
            "lines": list(res.get("lines") or []),
            "worker_pid": self._worker_pid,
        }

    def close(self) -> None:
        """Deterministically shut down ONLY this owned OCR worker PID (0 orphan powershell.exe)."""
        with self._lock:
            self._closed = True
            proc = self._proc
            self._proc = None
            self._worker_pid = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        finally:
            for st in (proc.stdin, proc.stdout, proc.stderr):
                if st is not None:
                    try:
                        st.close()
                    except Exception:
                        pass


# =============================================================================
# Spatial Region Clustering & Natural Query Resolution
# =============================================================================


def normalize_region_hint(hint: str | None) -> str:
    s = str(hint or "auto").strip().lower()
    if s in REGION_HINT_ALIASES:
        return REGION_HINT_ALIASES[s]
    # Substring fallback for natural Japanese phrases like "画面の右下"
    for alias, canonical in (
        ("右下", "bottom-right"),
        ("左下", "bottom-left"),
        ("右上", "top-right"),
        ("左上", "top-left"),
        ("字幕", "subtitle"),
        ("下中央", "subtitle"),
        ("中央", "center"),
        ("真ん中", "center"),
        ("ダイアログ", "center"),
    ):
        if alias in s:
            return canonical
    return "auto"


def extract_speaker_prefix(text: str) -> str:
    """Extract optional speaker label such as `Alice:`, `[Commander]`, `【アリス】` from block text."""
    first_line = str(text or "").strip().splitlines()[0].strip() if str(text or "").strip() else ""
    if not first_line:
        return ""
    for pat in _SPEAKER_PATTERNS:
        m = pat.match(first_line)
        if m:
            cand = m.group(1).strip()
            if cand and cand.lower() not in _NON_SPEAKER_PREFIXES and len(cand) <= 28:
                return cand
    return ""


def _compute_region_tag(cx: float, cy: float) -> tuple[str, bool]:
    v = "top" if cy < 0.33 else ("center" if cy < 0.67 else "bottom")
    h = "left" if cx < 0.33 else ("center" if cx < 0.67 else "right")
    tag = "center" if (v == "center" and h == "center") else f"{v}-{h}"
    is_subtitle = bool(cy >= 0.68 and 0.18 <= cx <= 0.82)
    return tag, is_subtitle


def _lines_belong_to_same_block(cluster_bbox: list[int], line_bbox: list[int], avg_line_h: float) -> bool:
    cx1, cy1, cw, ch = cluster_bbox
    cx2, cy2 = cx1 + cw, cy1 + ch
    lx1, ly1, lw, lh = line_bbox
    lx2, ly2 = lx1 + lw, ly1 + lh

    # Vertical distance (allow slight overlap or up to ~1.45 line-heights gap)
    v_gap = max(0, max(ly1 - cy2, cy1 - ly2))
    v_thresh = max(24.0, avg_line_h * 1.45, lh * 1.45)
    if v_gap > v_thresh:
        return False

    # Horizontal proximity / overlap (prevent merging distinct left/center/right panels!)
    h_overlap = min(cx2, lx2) - max(cx1, lx1)
    if h_overlap > 0:
        return True
    h_gap = max(lx1 - cx2, cx1 - lx2)
    return h_gap <= max(36.0, avg_line_h * 1.6)


def cluster_ocr_lines_to_blocks(
    lines: Sequence[Mapping[str, Any]],
    *,
    frame_width: int,
    frame_height: int,
    frame_origin: tuple[int, int] = (0, 0),
) -> list[dict[str, Any]]:
    """Cluster raw OCR lines by spatial proximity into coherent `SpatialTextBlock` dicts."""
    fw = max(1, int(frame_width))
    fh = max(1, int(frame_height))
    ox, oy = int(frame_origin[0]), int(frame_origin[1])

    clean_lines: list[dict[str, Any]] = []
    for ln in lines:
        txt = str(ln.get("text") or "").strip()
        if not txt:
            continue
        bb = ln.get("bbox") or [0, 0, 0, 0]
        x, y, w, h = (int(bb[0]), int(bb[1]), max(1, int(bb[2])), max(1, int(bb[3])))
        clean_lines.append({"text": txt, "bbox": [x, y, w, h]})

    # Sort top-to-bottom, then left-to-right
    clean_lines.sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))

    clusters: list[dict[str, Any]] = []
    for ln in clean_lines:
        lb = ln["bbox"]
        best_idx = -1
        best_dist = 1e12
        for idx, cl in enumerate(clusters):
            if _lines_belong_to_same_block(cl["rel_bbox"], lb, cl["avg_h"]):
                # Prefer closest vertical neighbor
                cy_cl = cl["rel_bbox"][1] + cl["rel_bbox"][3]
                dist = abs(lb[1] - cy_cl) + 0.1 * abs(lb[0] - cl["rel_bbox"][0])
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
        if best_idx >= 0:
            cl = clusters[best_idx]
            cl["lines"].append(ln)
            x1 = min(cl["rel_bbox"][0], lb[0])
            y1 = min(cl["rel_bbox"][1], lb[1])
            x2 = max(cl["rel_bbox"][0] + cl["rel_bbox"][2], lb[0] + lb[2])
            y2 = max(cl["rel_bbox"][1] + cl["rel_bbox"][3], lb[1] + lb[3])
            cl["rel_bbox"] = [x1, y1, x2 - x1, y2 - y1]
            cl["avg_h"] = sum(x["bbox"][3] for x in cl["lines"]) / len(cl["lines"])
        else:
            clusters.append({"lines": [ln], "rel_bbox": list(lb), "avg_h": float(lb[3])})

    blocks: list[dict[str, Any]] = []
    for b_idx, cl in enumerate(clusters):
        # Order lines within cluster top-to-bottom
        cl["lines"].sort(key=lambda item: (item["bbox"][1], item["bbox"][0]))
        joined = " ".join(item["text"] for item in cl["lines"]).strip()
        joined = _normalize_cjk_ocr_spacing(joined)
        joined = scrub_pii_text(joined)
        rx, ry, rw, rh = cl["rel_bbox"]
        cx_norm = min(1.0, max(0.0, (rx + rw * 0.5) / fw))
        cy_norm = min(1.0, max(0.0, (ry + rh * 0.5) / fh))
        region_tag, is_sub = _compute_region_tag(cx_norm, cy_norm)
        speaker = extract_speaker_prefix(joined)
        blocks.append(
            {
                "block_id": f"blk_{b_idx:02d}",
                "region_tag": region_tag,
                "is_subtitle_band": is_sub,
                "speaker_prefix": speaker,
                "bbox": [ox + rx, oy + ry, rw, rh],
                "relative_bbox": [rx, ry, rw, rh],
                "center_norm": [round(cx_norm, 3), round(cy_norm, 3)],
                "line_count": len(cl["lines"]),
                "text": joined,
            }
        )
    return blocks


def select_target_block(
    blocks: Sequence[Mapping[str, Any]],
    *,
    region_hint: str = "auto",
    speaker_hint: str = "",
) -> dict[str, Any] | None:
    """Select the single best-matching `SpatialTextBlock` for a natural spatial query."""
    if not blocks:
        return None
    norm_region = normalize_region_hint(region_hint)
    spk_q = str(speaker_hint or "").strip().lower()

    best_score = -1e9
    best_blk: dict[str, Any] | None = None
    for blk in blocks:
        score = 0.0
        rtag = str(blk.get("region_tag") or "")
        is_sub = bool(blk.get("is_subtitle_band", False))
        spk = str(blk.get("speaker_prefix") or "").lower()
        txt = str(blk.get("text") or "")
        txt_low = txt.lower()

        if spk_q:
            if spk and (spk == spk_q or spk_q in spk or spk in spk_q):
                score += 120.0
            elif spk_q in txt_low:
                score += 85.0
            else:
                score -= 25.0

        if norm_region == "subtitle":
            if is_sub:
                score += 65.0
            elif rtag == "bottom-center":
                score += 50.0
            elif rtag.startswith("bottom-"):
                score += 20.0
        elif norm_region != "auto":
            if rtag == norm_region:
                score += 65.0
            else:
                # Partial edge affinity
                want_parts = set(norm_region.split("-"))
                have_parts = set(rtag.split("-"))
                if want_parts & have_parts:
                    score += 15.0
        else:
            # Auto mode: prioritize subtitle band, then center dialog, then informative length
            if is_sub:
                score += 40.0
            elif rtag == "center":
                score += 25.0
            elif rtag == "bottom-right":
                score += 15.0

        # Light tie-breaker favoring substantial text over tiny HUD FPS labels
        score += min(len(txt), 200) * 0.05
        if score > best_score:
            best_score = score
            best_blk = dict(blk)

    return best_blk


def infer_app_glossary_scopes(process_name: str = "", window_title: str = "") -> list[str]:
    """Derive `game:<stem>` and `app:<stem>` glossary scopes from the matched window's process name."""
    raw = str(process_name or "").strip()
    if not raw:
        return []
    stem = Path(raw).stem.strip().lower()
    stem = re.sub(r"[^a-z0-9_\-]+", "_", stem).strip("_")
    if not stem or stem in ("desktop", "unknown", "explorer"):
        return []
    return [f"game:{stem}", f"app:{stem}"]


class ScreenPerceptionService:
    """High-level spatial screen capture + warm WinRT OCR facade managed by ResidentKernelRuntime."""

    def __init__(self, *, ocr_worker: WarmWinRtOcrWorker | None = None) -> None:
        self._worker = ocr_worker if ocr_worker is not None else WarmWinRtOcrWorker()
        self._owns_worker = ocr_worker is None

    @property
    def worker_pid(self) -> int | None:
        return self._worker.worker_pid

    def list_windows(self, *, exclude_self: bool = True) -> list[dict[str, Any]]:
        return list_visible_windows(exclude_self=exclude_self)

    def perceive_screen(
        self,
        *,
        window_query: str = "foreground",
        crop_bbox: Sequence[int] | None = None,
        ocr_lang: str = "auto",
        image_bmp_base64: str | None = None,
        exclude_self: bool = True,
        synthetic_process_name: str | None = None,
        synthetic_window_title: str | None = None,
        synthetic_origin: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Capture (or decode provided BMP) and run warm spatial WinRT OCR."""
        t0 = time.perf_counter()
        if image_bmp_base64:
            t_cap = time.perf_counter()
            try:
                bmp_bytes = base64.b64decode(str(image_bmp_base64).strip(), validate=True)
            except Exception as exc:
                raise ValueError(f"Invalid base64 in 'image_bmp_base64': {exc}") from exc
            w, h = parse_bmp_dimensions(bmp_bytes)
            ox = int(synthetic_origin[0]) if (synthetic_origin and len(synthetic_origin) >= 2) else 0
            oy = int(synthetic_origin[1]) if (synthetic_origin and len(synthetic_origin) >= 2) else 0
            cap_bbox = [ox, oy, w, h]
            capture_ms = round((time.perf_counter() - t_cap) * 1000.0, 2)
            matched_win = {
                "hwnd": 0,
                "pid": 0,
                "process_name": str(synthetic_process_name or "synthetic_frame.exe"),
                "title_redacted": scrub_pii_text(str(synthetic_window_title or "Synthetic Capture Frame")),
                "bbox": cap_bbox,
                "is_foreground": True,
            }
            capture_method = "provided_bmp_base64"
        else:
            matched_win = resolve_window_query(window_query, exclude_self=exclude_self)
            if matched_win is None and crop_bbox is None:
                raise ValueError(f"No matching visible window found for window_query={window_query!r}")
            bmp_bytes, cap_bbox, cap_meta = capture_rect_or_window_bmp(
                hwnd=int(matched_win["hwnd"]) if matched_win else None,
                crop_bbox=crop_bbox,
                window_bbox=matched_win["bbox"] if matched_win else None,
            )
            capture_ms = float(cap_meta["capture_ms"])
            capture_method = str(cap_meta["capture_method"])
            w, h = int(cap_meta["width"]), int(cap_meta["height"])

        ocr_res = self._worker.recognize_bmp(bmp_bytes, ocr_lang=ocr_lang)
        blocks = cluster_ocr_lines_to_blocks(
            ocr_res["lines"],
            frame_width=w,
            frame_height=h,
            frame_origin=(cap_bbox[0], cap_bbox[1]),
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "status": "ok",
            "matched_window": matched_win,
            "capture_bbox": cap_bbox,
            "capture_method": capture_method,
            "capture_ms": capture_ms,
            "ocr_lang_used": ocr_res["lang"],
            "ocr_ms": ocr_res["ocr_ms"],
            "ocr_wall_ms": ocr_res["wall_ms"],
            "ocr_cold_start": ocr_res["cold_start"],
            "total_ms": total_ms,
            "line_count": len(ocr_res["lines"]),
            "blocks": blocks,
        }

    def close(self) -> None:
        if self._owns_worker:
            self._worker.close()
