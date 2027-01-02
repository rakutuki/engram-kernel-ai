"""Beginner-Friendly Native `tkinter` Game Launcher GUI for `engram-kernel-ai` (`v1.0.0` GA).

100% Python stdlib (`tkinter`, `ttk`, `ctypes`, `subprocess`, `urllib.request`,
`threading`, `json`, `atexit`, `socket`) and 100% game-agnostic:
- All game-specific titles, guidance text, and copyable API fields load dynamically
  from optional `launcher_ui.json` (or `manifest.json["launcher_ui"]`) inside the
  mounted `.aimod` cartridge.
- Manual hardware mode switcher (`Auto / NPU / GPU / CPU`) + optional `24L ultra-slim`
  toggle, persisted in a gitignored JSON preferences file.
- Spawns `ek_cli.py serve --game-safe` on Windows with `CREATE_NO_WINDOW` (`0x08000000`)
  so there is zero black console flash, and cleanly terminates the child server on
  `WM_DELETE_WINDOW` and `atexit` (`0` orphan processes).
- Built-in 1-click asynchronous speed benchmark, 1-click settings copy buttons,
  and PII-masked diagnostic log copy.
"""

from __future__ import annotations

import argparse
import atexit
from collections import deque
import ctypes
from dataclasses import dataclass, field
import getpass
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.request
import uuid

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_a_router.core_profiles import OFFICIAL_CORE_PROFILES
from poc_a_router.device_resolver import probe_openvino_devices

CREATE_NO_WINDOW = 0x08000000
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 18088
LEGACY_DEFAULT_PORT = 18080
RESERVED_SKIP_PORTS: frozenset[int] = frozenset({18090})
PORT_FALLBACK_CANDIDATES: tuple[int, ...] = (
    18088,
    18089,
    18091,
    18092,
    18093,
    18094,
    18095,
    18096,
    18097,
    18098,
    18099,
)
DEFAULT_PREFS_PATH = REPO_ROOT / "runtime" / "game_launcher_prefs.json"

PALETTE: dict[str, str] = {
    "bg": "#0F172A",
    "card": "#1E293B",
    "card_border": "#334155",
    "input_bg": "#0B1222",
    "accent": "#38BDF8",
    "accent_dark": "#0284C7",
    "green": "#22C55E",
    "green_bg": "#0F291E",
    "amber": "#F59E0B",
    "amber_bg": "#2B2111",
    "red": "#EF4444",
    "red_bg": "#2C1418",
    "stopped_bg": "#1E293B",
    "text": "#F8FAFC",
    "muted": "#94A3B8",
    "disabled": "#64748B",
    "btn_bg": "#334155",
    "btn_hover": "#475569",
}

HELPER_NOTE_JA = (
    "💡 デスクトップ版 Core Ultra 等の小型NPUで応答が遅い場合や、"
    "GeForce / Radeon 搭載PCでは『CPU 省負荷』が快適です"
)

SPEED_TEST_MESSAGES: list[dict[str, str]] = [
    {"role": "system", "content": "女性パイロットとして短く返答"},
    {"role": "user", "content": "調子はどう？準備はできてる？"},
]

_RFC1918_RE = re.compile(
    r"\b(?:"
    r"10\.(?:\d{1,3}\.){2}\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|"
    r"100\.(?:6[4-9]|[7-9]\d|1[0-1]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
    r")\b"
)
_WIN_USERS_RE = re.compile(r"(?i)([A-Z]:\\Users\\)([^\\/\s\"'<>|]+)")
_UNIX_USERS_RE = re.compile(r"(/(?:home|Users)/)([^/\\\s\"'<>|]+)")
_SECRET_RE = re.compile(
    r"(?i)\b(?:sk-[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|bearer\s+[A-Za-z0-9\-._~+/]+=*)\b"
)


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _ensure_tcl_tk_library_env() -> dict[str, str]:
    """Ensure `TCL_LIBRARY` / `TK_LIBRARY` are populated for Astral/uv venvs before `tk.Tk()`."""
    resolved: dict[str, str] = {}
    if sys.platform != "win32":
        return resolved
    bases: list[Path] = []
    for raw in (getattr(sys, "base_prefix", None), sys.prefix, Path(sys.executable).resolve().parent.parent):
        if raw:
            p = Path(raw)
            if p not in bases:
                bases.append(p)
    if not os.environ.get("TCL_LIBRARY"):
        for base in bases:
            for cand in (base / "tcl" / "tcl8.6", base / "lib" / "tcl8.6", base / "tcl8.6"):
                if (cand / "init.tcl").is_file():
                    os.environ["TCL_LIBRARY"] = str(cand)
                    resolved["TCL_LIBRARY"] = str(cand)
                    break
            if "TCL_LIBRARY" in resolved:
                break
    if not os.environ.get("TK_LIBRARY"):
        for base in bases:
            for cand in (base / "tcl" / "tk8.6", base / "lib" / "tk8.6", base / "tk8.6"):
                if (cand / "tk.tcl").is_file():
                    os.environ["TK_LIBRARY"] = str(cand)
                    resolved["TK_LIBRARY"] = str(cand)
                    break
            if "TK_LIBRARY" in resolved:
                break
    return resolved


def _write_crash_log_and_notify(
    exc: BaseException,
    *,
    prefs_file: str | Path | None = None,
    show_dialog: bool = True,
) -> Path | None:
    """Write a PII-scrubbed startup crash trace and show a Win32 dialog when running console-less."""
    import traceback

    crash_dir = Path(prefs_file).resolve().parent if prefs_file else (REPO_ROOT / "runtime")
    log_path = crash_dir / "launcher_crash.log"
    tb_raw = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    tb_clean = scrub_launcher_text(tb_raw)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    payload = f"[{stamp}] GameLauncher GUI error:\n{tb_clean}\n"
    written_path: Path | None = None
    try:
        crash_dir.mkdir(parents=True, exist_ok=True)
        log_path.write_text(payload, encoding="utf-8")
        written_path = log_path
    except Exception:
        written_path = None

    if sys.stderr is not None:
        try:
            sys.stderr.write(payload)
            sys.stderr.flush()
        except Exception:
            pass
    elif show_dialog and sys.platform == "win32":
        try:
            msg = (
                "GUI ランチャーの起動中にエラーが発生しました。\n\n"
                f"{scrub_launcher_text(f'{type(exc).__name__}: {exc}')}\n\n"
                "詳細ログ: launcher_crash.log\n"
                "※ コンソールモードで起動するには --no-gui オプションを付けて実行してください。"
            )
            ctypes.windll.user32.MessageBoxW(0, msg, "Engram Game Launcher Error", 0x10)
        except Exception:
            pass
    return written_path


def enable_high_dpi_awareness() -> str:
    """Enable Per-Monitor v2 DPI awareness on Windows before `tk.Tk()`."""
    if sys.platform != "win32":
        return "non_win32"
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # type: ignore[attr-defined]
        return "shcore_per_monitor_v2"
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        return "user32_system_aware"
    except Exception:
        return "unavailable"


def scrub_launcher_text(
    text: str,
    *,
    username: str | None = None,
    userprofile: str | None = None,
) -> str:
    """Scrub OS username, `%USERPROFILE%`, RFC1918 LAN IPs, and secrets to safe tokens."""
    if not text:
        return ""
    out = str(text)

    # 1. Scrub high-entropy secrets first
    out = _SECRET_RE.sub("<REDACTED_SECRET>", out)

    # 2. Scrub explicit %USERPROFILE% / home directory paths (both slash variants)
    prof_candidates: list[str] = []
    if userprofile:
        prof_candidates.append(str(userprofile))
    else:
        env_up = os.environ.get("USERPROFILE")
        if env_up:
            prof_candidates.append(env_up)
        try:
            home_str = str(Path.home())
            if home_str not in prof_candidates:
                prof_candidates.append(home_str)
        except Exception:
            pass

    for raw_prof in prof_candidates:
        norm = raw_prof.rstrip("\\/")
        if len(norm) >= 4:
            for variant in {norm, norm.replace("\\", "/"), norm.replace("/", "\\")}:
                out = re.compile(re.escape(variant), re.IGNORECASE).sub("<USER>", out)

    # 3. Scrub generic C:\Users\<name> and /home/<name>
    out = _WIN_USERS_RE.sub(r"\1<USER>", out)
    out = _UNIX_USERS_RE.sub(r"\1<USER>", out)

    # 4. Scrub explicit OS username tokens
    uname = username if username is not None else ""
    if not uname:
        try:
            uname = getpass.getuser()
        except Exception:
            uname = os.environ.get("USERNAME", "")
    if uname and len(uname) >= 2:
        out = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(uname)}(?![A-Za-z0-9_])", re.IGNORECASE).sub("<USER>", out)

    # 5. Scrub RFC1918 / Tailscale private IPs (preserving 127.0.0.1 loopback)
    out = _RFC1918_RE.sub("<PRIVATE_IP>", out)
    return out


@dataclass(frozen=True)
class LauncherCopyRow:
    """One read-only setting row with a 1-click copy button."""

    label: str
    value: str


@dataclass(frozen=True)
class LauncherUIConfig:
    """Dynamic UI metadata loaded from `.aimod/launcher_ui.json` or generic defaults."""

    window_title: str
    guide_text: str
    copy_rows: tuple[LauncherCopyRow, ...]
    primary_model_id: str
    source: str = "default"


def _render_ui_template(raw: str, *, host: str, port: int, model_id: str) -> str:
    rendered = (
        str(raw)
        .replace("{host}", str(host))
        .replace("{port}", str(int(port)))
        .replace("{model}", str(model_id))
        .replace("{model_id}", str(model_id))
    )
    return scrub_launcher_text(rendered)


def load_launcher_ui_config(
    mod_paths: Sequence[str | Path] = (),
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> LauncherUIConfig:
    """Load optional `launcher_ui.json` or `manifest.json["launcher_ui"]` from mounted `.aimod`."""
    primary_model = "default"
    raw_ui: dict[str, Any] | None = None
    source = "default"

    for mp_raw in mod_paths:
        mp = Path(mp_raw)
        if not mp.is_dir():
            continue
        mf_path = mp / "manifest.json"
        mf_data: dict[str, Any] = {}
        if mf_path.is_file():
            try:
                loaded = json.loads(mf_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    mf_data = loaded
            except Exception:
                mf_data = {}

        if primary_model == "default":
            aliases = mf_data.get("model_aliases")
            if isinstance(aliases, list) and aliases and str(aliases[0]).strip():
                primary_model = str(aliases[0]).strip()
            elif mf_data.get("mod_id"):
                primary_model = str(mf_data["mod_id"]).strip()

        ui_file = mp / "launcher_ui.json"
        if ui_file.is_file():
            try:
                parsed = json.loads(ui_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    raw_ui = parsed
                    source = "launcher_ui.json"
                    break
            except Exception:
                pass

        mf_ui = mf_data.get("launcher_ui")
        if isinstance(mf_ui, dict):
            raw_ui = mf_ui
            source = "manifest.json"
            break

    if raw_ui and str(raw_ui.get("primary_model_id") or "").strip():
        primary_model = str(raw_ui["primary_model_id"]).strip()

    default_title = "Engram Local AI Game Launcher"
    default_guide = "ゲームの「設定 ＞ AIチャット（カスタムAPI / その他）」へ以下をコピーしてください"
    default_rows_raw = [
        {"label": "アドレス", "value": "http://{host}:{port}/v1"},
        {"label": "API キー", "value": "engram-local"},
        {"label": "モデル", "value": "{model_id}"},
    ]

    title = scrub_launcher_text(str((raw_ui or {}).get("window_title") or default_title))
    guide = scrub_launcher_text(str((raw_ui or {}).get("guide_text") or default_guide))
    rows_src = (raw_ui or {}).get("copy_rows")
    if not isinstance(rows_src, list) or not rows_src:
        rows_src = default_rows_raw

    rows: list[LauncherCopyRow] = []
    for item in rows_src:
        if not isinstance(item, dict):
            continue
        lbl = scrub_launcher_text(str(item.get("label") or "").strip())
        val = _render_ui_template(str(item.get("value") or ""), host=host, port=port, model_id=primary_model)
        if lbl:
            rows.append(LauncherCopyRow(label=lbl, value=val))
    if not rows:
        rows = [
            LauncherCopyRow(
                label=r["label"],
                value=_render_ui_template(r["value"], host=host, port=port, model_id=primary_model),
            )
            for r in default_rows_raw
        ]

    return LauncherUIConfig(
        window_title=title,
        guide_text=guide,
        copy_rows=tuple(rows),
        primary_model_id=primary_model,
        source=source,
    )


VALID_LAUNCHER_CORE_PROFILES: tuple[str, ...] = ("auto", "balanced", "ultra-slim", "tier-m-4b", "tier-m-8b")


def detect_installed_core_profiles(*, ov_models_root: Path | None = None) -> dict[str, bool]:
    """Check which official core profiles have their OpenVINO IR (`openvino_model.xml`) installed on disk."""
    availability: dict[str, bool] = {}
    for prof_name, spec in OFFICIAL_CORE_PROFILES.items():
        model_dir = (
            (Path(ov_models_root).resolve() / spec.model_dir_name)
            if ov_models_root is not None
            else spec.model_dir
        )
        availability[prof_name] = (model_dir / "openvino_model.xml").is_file()
    availability["auto"] = bool(availability.get("balanced", False) or availability.get("ultra-slim", False))
    return availability


@dataclass
class LauncherPrefs:
    """User preferences persisted to `game_launcher_prefs.json`."""

    device_mode: str = "auto"  # "auto" | "NPU" | "GPU" | "CPU"
    ultra_slim: bool = False
    port: int = DEFAULT_PORT
    gpu_device: str = "GPU"
    core_profile: str = "auto"  # "auto" | "balanced" | "ultra-slim" | "tier-m-4b" | "tier-m-8b"

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_mode": self.device_mode,
            "ultra_slim": bool(self.ultra_slim),
            "port": int(self.port),
            "gpu_device": self.gpu_device,
            "core_profile": self.core_profile,
        }


def _normalize_device_mode(raw: str | None) -> tuple[str, str | None]:
    """Normalize persisted or CLI device mode into (primary_mode, optional_gpu_subdevice)."""
    tok = str(raw or "auto").strip()
    low = tok.lower()
    if low == "auto" or not tok:
        return "auto", None
    up = tok.upper()
    if up.startswith("NPU"):
        return "NPU", None
    if up.startswith("GPU"):
        return "GPU", up
    if up.startswith("CPU"):
        return "CPU", None
    return "auto", None


def load_launcher_prefs(prefs_path: Path, *, default_port: int = DEFAULT_PORT) -> LauncherPrefs:
    """Load launcher preferences JSON gracefully (never raises on missing/corrupt file)."""
    if not prefs_path.is_file():
        return LauncherPrefs(port=int(default_port))
    try:
        data = json.loads(prefs_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return LauncherPrefs(port=int(default_port))
        mode, sub_gpu = _normalize_device_mode(data.get("device_mode"))
        gpu_dev = str(data.get("gpu_device") or sub_gpu or "GPU").strip().upper()
        if not gpu_dev.startswith("GPU"):
            gpu_dev = "GPU"
        port_val = int(data.get("port") or default_port)
        if not (1 <= port_val <= 65535):
            port_val = int(default_port)
        raw_cp = str(data.get("core_profile") or "").strip().lower()
        ultra = bool(data.get("ultra_slim", False))
        if raw_cp in VALID_LAUNCHER_CORE_PROFILES:
            cp = raw_cp
            if cp == "ultra-slim":
                ultra = True
            elif cp.startswith("tier-m"):
                ultra = False
        else:
            cp = "ultra-slim" if ultra else "auto"
        return LauncherPrefs(
            device_mode=mode,
            ultra_slim=ultra,
            port=port_val,
            gpu_device=gpu_dev,
            core_profile=cp,
        )
    except Exception:
        return LauncherPrefs(port=int(default_port))


def save_launcher_prefs(prefs_path: Path, prefs: LauncherPrefs) -> bool:
    """Persist launcher preferences atomically to JSON."""
    try:
        prefs_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = prefs_path.with_suffix(prefs_path.suffix + ".tmp")
        tmp.write_text(json.dumps(prefs.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(prefs_path)
        return True
    except Exception:
        return False


@dataclass(frozen=True)
class DeviceOptionInfo:
    """Hardware radio button descriptor."""

    key: str  # "auto" | "NPU" | "GPU" | "CPU"
    label: str
    available: bool
    detail: str = ""


def detect_device_options(
    *,
    available_devices: Sequence[str] | None = None,
    device_names: Mapping[str, str] | None = None,
) -> tuple[list[DeviceOptionInfo], list[str], dict[str, str]]:
    """Build the 4 UI radio options and GPU subdevice list from OpenVINO probe."""
    if available_devices is None:
        devs, probed_names = probe_openvino_devices()
    else:
        devs = [str(d).strip() for d in available_devices if str(d).strip()]
        probed_names = {}

    names: dict[str, str] = dict(probed_names)
    if device_names is not None:
        for k, v in device_names.items():
            names[str(k)] = str(v)

    npu_devs = [d for d in devs if d.upper().startswith("NPU")]
    gpu_devs = [d for d in devs if d.upper().startswith("GPU")]
    has_npu = len(npu_devs) > 0
    has_gpu = len(gpu_devs) > 0
    has_cpu = True  # CPU is always available as universal fallback

    npu_detail = names.get(npu_devs[0], "") if has_npu else "未検出"
    gpu_detail = names.get(gpu_devs[0], "") if has_gpu else "未検出"
    cpu_detail = names.get("CPU", "")

    npu_suffix = f" [{npu_detail}]" if (has_npu and npu_detail) else ("" if has_npu else "（未検出）")
    gpu_suffix = (
        f" [{gpu_detail}]"
        if (has_gpu and len(gpu_devs) == 1 and gpu_detail)
        else (f"（{len(gpu_devs)}基検出）" if len(gpu_devs) > 1 else ("" if has_gpu else "（未検出）"))
    )

    options = [
        DeviceOptionInfo(
            key="auto",
            label="おまかせ自動（高速 NPU 搭載ノートPC 等におすすめ）",
            available=True,
            detail="NPU → Intel GPU → CPU 省負荷",
        ),
        DeviceOptionInfo(
            key="NPU",
            label=f"NPU モード（GPU・CPU負荷ゼロ）{npu_suffix}",
            available=has_npu,
            detail=npu_detail,
        ),
        DeviceOptionInfo(
            key="GPU",
            label=f"GPU モード（Intel Arc / 内蔵GPU）{gpu_suffix}",
            available=has_gpu,
            detail=gpu_detail,
        ),
        DeviceOptionInfo(
            key="CPU",
            label="CPU 省負荷モード（ゲームFPS保護・おすすめ）",
            available=has_cpu,
            detail=cpu_detail,
        ),
    ]
    return options, gpu_devs, names


@dataclass(frozen=True)
class SpeedTestResult:
    """Result of the 1-click asynchronous roleplay speed benchmark."""

    ok: bool
    elapsed_sec: float
    device_label: str
    level: str  # "fast" | "moderate" | "slow_suggest_cpu" | "slow" | "error"
    message: str
    reply_preview: str = ""
    suggest_cpu_switch: bool = False


def _canonical_device_kind(device: str) -> str:
    """Map either OpenVINO token (`NPU`/`GPU.0`/`CPU`) or FULL_DEVICE_NAME (`Intel(R) AI Boost`) to canonical kind."""
    raw = str(device or "").strip()
    up = raw.upper()
    if up.startswith("NPU") or "AI BOOST" in up or "NPU" in up:
        return "NPU"
    if up.startswith("GPU"):
        return up if "." in up else "GPU"
    if any(tok in up for tok in ("ARC", "IRIS", "UHD", "GRAPHICS", "IGPU", "DGPU", "RADEON", "GEFORCE")):
        return "GPU"
    if up.startswith("CPU") or any(tok in up for tok in ("CORE(", "RYZEN", "XEON", "PENTIUM", "CELERON", "CPU")):
        return "CPU"
    return up or "CPU"


def classify_speed_test(
    elapsed_sec: float,
    resolved_device: str,
    *,
    reply_preview: str = "",
) -> SpeedTestResult:
    """Classify end-to-end speed test latency and build beginner-friendly Japanese advice."""
    dev_short = _canonical_device_kind(resolved_device)
    dev_up = dev_short.upper()

    if elapsed_sec <= 3.5:
        return SpeedTestResult(
            ok=True,
            elapsed_sec=round(elapsed_sec, 2),
            device_label=dev_short,
            level="fast",
            message=f"⚡ 実測: {elapsed_sec:.1f}秒（{dev_short}）— とても快適です！",
            reply_preview=scrub_launcher_text(reply_preview),
            suggest_cpu_switch=False,
        )
    if elapsed_sec <= 6.5:
        return SpeedTestResult(
            ok=True,
            elapsed_sec=round(elapsed_sec, 2),
            device_label=dev_short,
            level="moderate",
            message=f"⚡ 実測: {elapsed_sec:.1f}秒（{dev_short}）— 正常に動作しています",
            reply_preview=scrub_launcher_text(reply_preview),
            suggest_cpu_switch=False,
        )
    if dev_up.startswith("NPU") or dev_up.startswith("GPU"):
        return SpeedTestResult(
            ok=True,
            elapsed_sec=round(elapsed_sec, 2),
            device_label=dev_short,
            level="slow_suggest_cpu",
            message=f"⚡ 実測: {elapsed_sec:.1f}秒 — 少し重めです。「CPU 省負荷」に切り替えて速度を比較してみてください",
            reply_preview=scrub_launcher_text(reply_preview),
            suggest_cpu_switch=True,
        )
    return SpeedTestResult(
        ok=True,
        elapsed_sec=round(elapsed_sec, 2),
        device_label=dev_short,
        level="slow",
        message=f"⚡ 実測: {elapsed_sec:.1f}秒（{dev_short}）— 少し重めです。「超軽量モデル (24L)」もお試しください",
        reply_preview=scrub_launcher_text(reply_preview),
        suggest_cpu_switch=False,
    )


def format_device_ja(device: str) -> str:
    canon = _canonical_device_kind(device)
    if canon == "NPU":
        return "NPU"
    if canon.startswith("GPU"):
        return canon if "." in canon else "GPU"
    if canon == "CPU":
        return "CPU 省負荷"
    return canon or "自動"


def _resolve_child_python_executable(explicit_python: str | Path | None = None) -> str:
    """Resolve `python.exe` (not `pythonw.exe`) so child stdio pipes work cleanly with CREATE_NO_WINDOW."""
    if explicit_python:
        return str(explicit_python)
    cur = Path(sys.executable)
    if cur.name.lower() == "pythonw.exe":
        cand = cur.with_name("python.exe")
        if cand.is_file():
            return str(cand)
    venv_py = POC_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return str(venv_py)
    return str(cur)


def _is_tcp_port_open(host: str, port: int, timeout_sec: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_sec):
            return True
    except OSError:
        return False


def find_available_launcher_port(
    host: str,
    preferred_port: int = DEFAULT_PORT,
    *,
    port_check_fn: Callable[[str, int], bool] = _is_tcp_port_open,
    exclude_ports: Sequence[int] = (),
) -> int | None:
    """Pick an unused loopback port, prioritizing `preferred_port` then `18088, 18089, 18091..18099` (skipping 18090)."""
    excluded = set(RESERVED_SKIP_PORTS) | {int(p) for p in exclude_ports}
    candidates: list[int] = []
    pref = int(preferred_port)
    if 1 <= pref <= 65535 and pref not in excluded:
        candidates.append(pref)
    for cand in PORT_FALLBACK_CANDIDATES:
        if cand not in excluded and cand not in candidates:
            candidates.append(cand)
    for cand in candidates:
        if not port_check_fn(host, cand):
            return cand
    return None


class GameLauncherController:
    """Headless controller managing hardware mode selection, prefs, child server, and speed tests."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_HOST,
        port: int | None = None,
        mod_paths: Sequence[str | Path] = (),
        mod_shelf_dirs: Sequence[str | Path] = (),
        prefs_file: str | Path | None = None,
        available_devices: Sequence[str] | None = None,
        device_names: Mapping[str, str] | None = None,
        extra_serve_args: Sequence[str] = (),
        python_executable: str | Path | None = None,
        popen_factory: Callable[..., Any] | None = None,
        http_opener: urllib.request.OpenerDirector | None = None,
        port_check_fn: Callable[[str, int], bool] | None = None,
        installed_core_profiles: Mapping[str, bool] | None = None,
        register_atexit: bool = True,
    ) -> None:
        self.host = str(host or DEFAULT_HOST)
        self.mod_paths: list[str] = [str(Path(p).resolve()) for p in mod_paths if str(p).strip()]
        self.mod_shelf_dirs: list[str] = [str(Path(d).resolve()) for d in mod_shelf_dirs if str(d).strip()]
        self.prefs_path = Path(prefs_file).resolve() if prefs_file else DEFAULT_PREFS_PATH
        self.extra_serve_args = list(extra_serve_args)
        self.python_executable = _resolve_child_python_executable(python_executable)
        self._popen_factory = popen_factory or subprocess.Popen
        self._http_opener = http_opener or urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self._port_check_fn = port_check_fn or _is_tcp_port_open
        self._strict_profile_guard = installed_core_profiles is not None
        if installed_core_profiles is not None:
            self.installed_core_profiles: dict[str, bool] = {
                str(k).strip().lower(): bool(v) for k, v in installed_core_profiles.items()
            }
            if "auto" not in self.installed_core_profiles:
                self.installed_core_profiles["auto"] = bool(
                    self.installed_core_profiles.get("balanced", True)
                    or self.installed_core_profiles.get("ultra-slim", False)
                )
        else:
            self.installed_core_profiles = detect_installed_core_profiles()

        self.device_options, self.gpu_subdevices, self.device_names = detect_device_options(
            available_devices=available_devices,
            device_names=device_names,
        )
        self._available_keys = {opt.key for opt in self.device_options if opt.available}

        loaded = load_launcher_prefs(self.prefs_path, default_port=port or DEFAULT_PORT)
        if port is not None:
            loaded.port = int(port)
        if loaded.device_mode not in self._available_keys:
            loaded.device_mode = "auto"
        if self.gpu_subdevices and loaded.gpu_device not in self.gpu_subdevices:
            loaded.gpu_device = self.gpu_subdevices[0]
        elif not self.gpu_subdevices:
            loaded.gpu_device = "GPU"
        self._profile_fallback_from: str | None = None
        loaded_cp = str(loaded.core_profile or ("ultra-slim" if loaded.ultra_slim else "auto")).strip().lower()
        any_installed = any(self.installed_core_profiles.values())
        if (not self.is_core_profile_installed(loaded_cp)) and (
            self._strict_profile_guard or loaded_cp.startswith("tier-m") or any_installed
        ):
            self._profile_fallback_from = loaded_cp
            loaded.core_profile = "auto"
            loaded.ultra_slim = False
        self.prefs = loaded

        self._lock = threading.RLock()
        self._proc: Any | None = None
        self._log_thread: threading.Thread | None = None
        self._log_lines: deque[str] = deque(maxlen=300)
        self._expected_startup_nonce: str | None = None
        self._nonce_relocation_attempted: bool = False
        self._port_relocated_from: int | None = None
        if self._profile_fallback_from:
            if self.prefs_path.is_file():
                save_launcher_prefs(self.prefs_path, self.prefs)
            self.append_log(
                f"[launcher] Saved core_profile '{self._profile_fallback_from}' is not installed; "
                "automatically fell back to 'auto'."
            )

        # Auto-relocate legacy :18080 prefs if an external process already occupies :18080
        if port is None and self.prefs.port == LEGACY_DEFAULT_PORT:
            if self._port_check_fn(self.host, LEGACY_DEFAULT_PORT):
                new_port = find_available_launcher_port(
                    self.host,
                    DEFAULT_PORT,
                    port_check_fn=self._port_check_fn,
                    exclude_ports=(LEGACY_DEFAULT_PORT,),
                )
                if new_port is not None and new_port != self.prefs.port:
                    self._port_relocated_from = self.prefs.port
                    self.prefs.port = new_port
                    save_launcher_prefs(self.prefs_path, self.prefs)
                    self.append_log(
                        f"[launcher] Port {LEGACY_DEFAULT_PORT} is already in use by another process; "
                        f"automatically switched game launcher port to {new_port}."
                    )

        self.ui_config = load_launcher_ui_config(self.mod_paths, host=self.host, port=self.prefs.port)

        self.state: str = "stopped"  # "stopped" | "starting" | "running" | "error"
        self.status_detail: str = ""
        self.runtime_device: str = ""
        self.runtime_core_profile: str = ""
        self.runtime_engram_mode: str = ""
        self.runtime_dialogue_bank_mode: str = ""
        self.runtime_api_version: str = "1.0"
        self.last_error: str = ""
        self._active_launch_signature: tuple[str, bool, str, str] | None = None
        self._atexit_registered = False
        if register_atexit:
            atexit.register(self._atexit_cleanup)
            self._atexit_registered = True

    def _atexit_cleanup(self) -> None:
        try:
            self.stop_server(timeout_sec=4.0)
        except Exception:
            pass

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.prefs.port}"

    def effective_ov_device(self) -> str:
        """Return the concrete `--ov-device` argument for the current selection."""
        mode = self.prefs.device_mode
        cp = str(self.prefs.core_profile or ("ultra-slim" if self.prefs.ultra_slim else "auto")).strip().lower()
        if cp.startswith("tier-m") and mode in ("auto", "NPU"):
            if "GPU" in self._available_keys:
                if self.gpu_subdevices and self.prefs.gpu_device in self.gpu_subdevices:
                    return self.prefs.gpu_device
                if self.gpu_subdevices:
                    return self.gpu_subdevices[0]
                return "GPU"
            return "CPU"
        if mode == "GPU":
            if self.gpu_subdevices and self.prefs.gpu_device in self.gpu_subdevices:
                return self.prefs.gpu_device
            if self.gpu_subdevices:
                return self.gpu_subdevices[0]
            return "GPU"
        return mode

    def current_signature(self) -> tuple[str, bool, str, str]:
        return (
            self.prefs.device_mode,
            bool(self.prefs.ultra_slim),
            self.effective_ov_device(),
            str(self.prefs.core_profile or "auto"),
        )

    @property
    def has_pending_changes(self) -> bool:
        with self._lock:
            if self.state not in ("starting", "running") or self._active_launch_signature is None:
                return False
            return self.current_signature() != self._active_launch_signature

    def set_selection(
        self,
        *,
        device_mode: str | None = None,
        ultra_slim: bool | None = None,
        gpu_device: str | None = None,
        core_profile: str | None = None,
        persist: bool = True,
    ) -> LauncherPrefs:
        with self._lock:
            if device_mode is not None:
                norm_mode, sub_gpu = _normalize_device_mode(device_mode)
                if norm_mode not in self._available_keys:
                    raise ValueError(f"Hardware mode '{device_mode}' is not available on this PC")
                self.prefs.device_mode = norm_mode
                if sub_gpu and sub_gpu in self.gpu_subdevices:
                    self.prefs.gpu_device = sub_gpu
            if gpu_device is not None:
                g_up = str(gpu_device).strip().upper()
                if not self.gpu_subdevices or g_up in self.gpu_subdevices or g_up == "GPU":
                    self.prefs.gpu_device = g_up
            if core_profile is not None:
                cp = str(core_profile).strip().lower()
                if cp not in VALID_LAUNCHER_CORE_PROFILES:
                    raise ValueError(f"Unsupported core_profile '{core_profile}'")
                self.prefs.core_profile = cp
                self.prefs.ultra_slim = (cp == "ultra-slim")
            elif ultra_slim is not None:
                self.prefs.ultra_slim = bool(ultra_slim)
                if self.prefs.ultra_slim:
                    self.prefs.core_profile = "ultra-slim"
                elif self.prefs.core_profile == "ultra-slim":
                    self.prefs.core_profile = "auto"
            if persist:
                eff_cp = str(self.prefs.core_profile or ("ultra-slim" if self.prefs.ultra_slim else "auto")).strip().lower()
                any_installed = any(self.installed_core_profiles.values())
                profile_blocked = (not self.is_core_profile_installed(eff_cp)) and (
                    self._strict_profile_guard or eff_cp.startswith("tier-m") or any_installed
                )
                if not profile_blocked:
                    save_launcher_prefs(self.prefs_path, self.prefs)
            return LauncherPrefs(**self.prefs.to_dict())

    def append_log(self, line: str) -> None:
        cleaned = scrub_launcher_text(line.rstrip("\r\n"))
        if not cleaned:
            return
        with self._lock:
            self._log_lines.append(cleaned)

    def _relocate_port_locked(self, *, reason: str, exclude_current: bool = True) -> int | None:
        """Switch to a free fallback port (`18088, 18089, 18091..18099`, skipping `18090`) and refresh UI config."""
        old_port = int(self.prefs.port)
        excl = (old_port,) if exclude_current else ()
        pref = DEFAULT_PORT if old_port == LEGACY_DEFAULT_PORT else old_port
        new_port = find_available_launcher_port(
            self.host,
            pref,
            port_check_fn=self._port_check_fn,
            exclude_ports=excl,
        )
        if new_port is None or new_port == old_port:
            return None
        self._port_relocated_from = old_port
        self.prefs.port = new_port
        self.ui_config = load_launcher_ui_config(self.mod_paths, host=self.host, port=self.prefs.port)
        save_launcher_prefs(self.prefs_path, self.prefs)
        self.append_log(
            f"[launcher] Port {old_port} unavailable ({reason}); "
            f"relocated to http://{self.host}:{new_port}/v1 (copyable settings updated)."
        )
        return new_port

    def build_serve_command(self) -> list[str]:
        """Construct the `ek_cli.py serve --game-safe` command line for current selection."""
        eff_dev = self.effective_ov_device()
        cp = str(self.prefs.core_profile or ("ultra-slim" if self.prefs.ultra_slim else "auto")).strip().lower()
        cmd: list[str] = [
            self.python_executable,
            str(POC_ROOT / "ek_cli.py"),
            "serve",
            "--game-safe",
            "--host",
            self.host,
            "--port",
            str(self.prefs.port),
            "--profile",
            "gaming",
            "--ov-device",
            eff_dev,
        ]
        if self._expected_startup_nonce:
            cmd.extend(["--startup-nonce", self._expected_startup_nonce])
        if cp == "ultra-slim" or self.prefs.ultra_slim:
            cmd.extend(["--core-profile", "ultra-slim"])
            if self.prefs.device_mode in ("auto", "CPU"):
                cmd.append("--prefer-cpu-slim")
        elif cp in ("balanced", "tier-m-4b", "tier-m-8b"):
            cmd.extend(["--core-profile", cp])
        for mp in self.mod_paths:
            cmd.extend(["--mod", mp])
        for sd in self.mod_shelf_dirs:
            cmd.extend(["--mod-shelf", sd])
        cmd.extend(self.extra_serve_args)
        return cmd

    def _drain_proc_stdout(self, proc: Any) -> None:
        stream = getattr(proc, "stdout", None)
        if stream is None:
            return
        try:
            for line in iter(stream.readline, ""):
                if not line:
                    break
                self.append_log(line)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def is_core_profile_installed(self, profile_name: str | None = None) -> bool:
        """Return True if the requested (or active) core profile's OpenVINO IR is present."""
        cp = str(
            profile_name
            if profile_name is not None
            else (self.prefs.core_profile or ("ultra-slim" if self.prefs.ultra_slim else "auto"))
        ).strip().lower()
        if cp == "auto":
            return bool(
                self.installed_core_profiles.get("auto")
                or self.installed_core_profiles.get("balanced")
                or self.installed_core_profiles.get("ultra-slim")
            )
        return bool(self.installed_core_profiles.get(cp, False))

    def get_core_profile_guidance(self, profile_name: str | None = None) -> dict[str, Any]:
        """Return IP-neutral installation status, hardware routing note, and 3D-game coexistence guidance."""
        cp = str(
            profile_name
            if profile_name is not None
            else (self.prefs.core_profile or ("ultra-slim" if self.prefs.ultra_slim else "auto"))
        ).strip().lower()
        installed = self.is_core_profile_installed(cp)
        eff_dev = self.effective_ov_device()
        if not installed:
            spec = OFFICIAL_CORE_PROFILES.get(cp)
            dir_hint = spec.model_dir_name if spec is not None else cp
            warn = (
                f"未導入モデル ({cp}): {dir_hint} が見つかりません。"
                "導入済みプロファイル（auto / balanced / ultra-slim / 導入済み Tier-M）を選択してください。"
            )
            return {
                "profile": cp,
                "installed": False,
                "effective_device": eff_dev,
                "summary_ja": f"⚠ {warn}",
                "warning_ja": warn,
            }
        if cp in ("auto", "balanced"):
            summary = "通常プレイ推奨: 省電力 NPU 1.7B（GPU負荷ゼロ・3D描画と完全分離 / RAM約1〜2GB）"
        elif cp == "ultra-slim":
            summary = "超軽量 24L: 低RAM・高FPS維持向け（NPU/CPU省スレッド実行）"
        elif cp == "tier-m-4b":
            route_note = (
                f"NPU非対応のため {eff_dev} へ自動切替・"
                if self.prefs.device_mode in ("auto", "NPU")
                else f"{eff_dev} 実行・"
            )
            summary = (
                f"自由会話重視 Tier-M 4B（{route_note}UMA/VRAM約3.5GB増・3D描画とGPU共有／anchor_only自動昇格）"
            )
        elif cp == "tier-m-8b":
            summary = f"上位プロ構成 Tier-M 8B（{eff_dev} 実行・12GB+ dGPU 推奨／anchor_only自動昇格）"
        else:
            summary = f"プロファイル: {cp} ({eff_dev})"
        return {
            "profile": cp,
            "installed": True,
            "effective_device": eff_dev,
            "summary_ja": summary,
            "warning_ja": "",
        }

    def start_server(self) -> None:
        """Spawn the child micro-daemon without any console window flash."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            cp = str(self.prefs.core_profile or ("ultra-slim" if self.prefs.ultra_slim else "auto")).strip().lower()
            any_installed = any(self.installed_core_profiles.values())
            if (not self.is_core_profile_installed(cp)) and (
                self._strict_profile_guard or cp.startswith("tier-m") or any_installed
            ):
                guide = self.get_core_profile_guidance(cp)
                self.state = "error"
                self.last_error = guide["warning_ja"]
                self.status_detail = guide["warning_ja"]
                self.append_log(f"[launcher ERROR] {guide['warning_ja']}")
                return
            if self._port_check_fn(self.host, self.prefs.port):
                relocated = self._relocate_port_locked(reason="occupied before launch", exclude_current=True)
                if relocated is None:
                    self.state = "error"
                    self.last_error = f"ポート {self.prefs.port} および代替ポートがすべて使用中です。"
                    self.status_detail = self.last_error
                    self.append_log(f"[launcher ERROR] {self.last_error}")
                    return
            self._expected_startup_nonce = uuid.uuid4().hex
            self._nonce_relocation_attempted = False
            save_launcher_prefs(self.prefs_path, self.prefs)
            cmd = self.build_serve_command()
            self.last_error = ""
            self.runtime_device = ""
            self.runtime_core_profile = ""
            self.status_detail = "AIモデル準備中...（初回は数十秒かかります）"
            self.state = "starting"
            self._active_launch_signature = self.current_signature()

            env = os.environ.copy()
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            popen_kwargs: dict[str, Any] = {
                "cwd": str(REPO_ROOT),
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "env": env,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = CREATE_NO_WINDOW

            self.append_log(
                f"[launcher] Starting server (mode={self.prefs.device_mode}, "
                f"ov_device={self.effective_ov_device()}, ultra_slim={self.prefs.ultra_slim}, "
                f"port={self.prefs.port})"
            )
            try:
                proc = self._popen_factory(cmd, **popen_kwargs)
            except Exception as exc:
                self.state = "error"
                self.last_error = scrub_launcher_text(f"{type(exc).__name__}: {exc}")
                self.status_detail = self.last_error
                self.append_log(f"[launcher ERROR] Failed to spawn server: {self.last_error}")
                return

            self._proc = proc
            t = threading.Thread(target=self._drain_proc_stdout, args=(proc,), daemon=True)
            self._log_thread = t
            t.start()

    def stop_server(self, *, timeout_sec: float = 8.0) -> bool:
        """Terminate child server cleanly and wait for TCP port release (`0` orphan processes)."""
        with self._lock:
            proc = self._proc
            self._proc = None
            self._active_launch_signature = None
            self._expected_startup_nonce = None

        terminated_cleanly = True
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=max(1.0, timeout_sec * 0.5))
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            proc.wait(timeout=max(1.0, timeout_sec * 0.5))
                        except subprocess.TimeoutExpired:
                            terminated_cleanly = False
            except Exception as exc:
                terminated_cleanly = False
                self.append_log(f"[launcher WARN] Stop exception: {type(exc).__name__}: {exc}")

        # Wait briefly for loopback port release so immediate restarts never hit WinError 10048
        deadline = time.monotonic() + min(3.0, max(0.5, timeout_sec * 0.4))
        while time.monotonic() < deadline:
            if not self._port_check_fn(self.host, self.prefs.port):
                break
            time.sleep(0.08)

        with self._lock:
            self.state = "stopped"
            self.status_detail = ""
            self.runtime_device = ""
            self.runtime_core_profile = ""
        self.append_log("[launcher] Server stopped.")
        return terminated_cleanly

    def restart_server(self) -> None:
        """Stop existing child server, wait for port release, and start with updated settings."""
        self.stop_server()
        self.start_server()

    def poll_health(self, *, timeout_sec: float = 1.5) -> dict[str, Any]:
        """Poll `/health` on loopback and verify both child liveness and `startup_nonce` ownership."""
        with self._lock:
            proc = self._proc
            cur_state = self.state
            expected_nonce = self._expected_startup_nonce
            cur_port = int(self.prefs.port)

        if proc is None:
            if cur_state != "error":
                with self._lock:
                    self.state = "stopped"
            return {"state": self.state, "ready": False}

        rc = proc.poll()
        if rc is not None:
            with self._lock:
                self._proc = None
                self._active_launch_signature = None
                self._expected_startup_nonce = None
                last_line = self._log_lines[-1] if self._log_lines else f"exit code {rc}"
                self.state = "error"
                self.last_error = scrub_launcher_text(f"サーバーが予期せず終了しました (code={rc}): {last_line}")
                self.status_detail = self.last_error
            return {"state": "error", "ready": False, "error": self.last_error}

        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        try:
            with self._http_opener.open(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
        except Exception:
            return {"state": self.state, "ready": False}

        if not isinstance(data, dict):
            return {"state": self.state, "ready": False}

        # Re-check child process liveness after HTTP roundtrip
        if proc.poll() is not None:
            with self._lock:
                self._proc = None
                self._active_launch_signature = None
                self._expected_startup_nonce = None
                self.state = "error"
                self.last_error = "サーバー子プロセスが起動直後に終了しました。"
                self.status_detail = self.last_error
            return {"state": "error", "ready": False, "error": self.last_error}

        # Verify ownership handshake: service_id & startup_nonce must match our spawned child
        resp_service_id = data.get("service_id")
        resp_nonce = data.get("startup_nonce")
        service_mismatch = resp_service_id is not None and str(resp_service_id) != "engram-kernel-ai"
        nonce_mismatch = bool(expected_nonce) and (str(resp_nonce or "") != str(expected_nonce))
        if service_mismatch or nonce_mismatch:
            self.append_log(
                f"[launcher WARN] Port {cur_port} responded with foreign/unowned process "
                f"(service_id={resp_service_id!r}, nonce_match={not nonce_mismatch}); rejecting false-positive ready."
            )
            with self._lock:
                can_relocate = not self._nonce_relocation_attempted
                if can_relocate:
                    self._nonce_relocation_attempted = True
            if can_relocate:
                self.stop_server(timeout_sec=3.0)
                with self._lock:
                    new_port = self._relocate_port_locked(
                        reason=f"foreign process on port {cur_port}",
                        exclude_current=True,
                    )
                if new_port is not None:
                    self.start_server()
                    return {
                        "state": self.state,
                        "ready": False,
                        "relocated_port": new_port,
                        "foreign_process_detected": True,
                    }
            err_msg = (
                f"ポート {cur_port} で別のプロセスが応答しています（起動ノンス不一致）。"
                "別ポートを指定して再起動してください。"
            )
            with self._lock:
                self.state = "error"
                self.last_error = err_msg
                self.status_detail = err_msg
            return {"state": "error", "ready": False, "error": err_msg, "foreign_process_detected": True}

        if data.get("ready") is True:
            dev_info = data.get("device_info") if isinstance(data.get("device_info"), dict) else {}
            dev = str(
                dev_info.get("resolved_device")
                or data.get("ov_device")
                or data.get("device")
                or self.effective_ov_device()
            )
            c_prof = str(data.get("core_profile") or ("ultra-slim" if self.prefs.ultra_slim else "balanced"))
            er = data.get("engram_residency") if isinstance(data.get("engram_residency"), dict) else {}
            er_mode = str(er.get("mode") or "dram_prefetch")
            spec = OFFICIAL_CORE_PROFILES.get(c_prof)
            db_mode = str(
                data.get("dialogue_bank_mode")
                or (spec.default_dialogue_bank_mode if spec is not None else "hybrid_bank_first")
            )
            api_v = str(data.get("api_version") or "1.0")
            with self._lock:
                self.state = "running"
                self.runtime_device = dev
                self.runtime_core_profile = c_prof
                self.runtime_engram_mode = er_mode
                self.runtime_dialogue_bank_mode = db_mode
                self.runtime_api_version = api_v
                self.last_error = ""
                self.status_detail = ""
            return {"state": "running", "ready": True, "device": dev, "core_profile": c_prof}

        if data.get("startup_phase") == "error" or data.get("status") == "error":
            err = scrub_launcher_text(str(data.get("startup_error") or data.get("startup_detail") or "起動に失敗しました"))
            with self._lock:
                self.state = "error"
                self.last_error = err
                self.status_detail = err
            return {"state": "error", "ready": False, "error": err}

        detail = scrub_launcher_text(str(data.get("startup_detail") or "AIモデル準備中...（初回は数十秒かかります）"))
        with self._lock:
            self.state = "starting"
            self.status_detail = detail
        return {"state": "starting", "ready": False, "detail": detail}

    def status_pill_text(self) -> tuple[str, str]:
        """Return `(pill_text, state_key)` for the top status banner."""
        with self._lock:
            st = self.state
            dev = self.runtime_device or self.effective_ov_device()
            c_prof = self.runtime_core_profile or ("ultra-slim" if self.prefs.ultra_slim else "balanced")
        if st == "running":
            _spec = OFFICIAL_CORE_PROFILES.get(c_prof)
            layers = (
                f"{_spec.num_layers}L"
                if _spec is not None
                else ("24L" if c_prof == "ultra-slim" else "28L")
            )
            dev_ja = format_device_ja(dev)
            return f"● 起動完了！（ゲーム内で会話できます — 実行中: {dev_ja} / {layers}）", "running"
        if st == "starting":
            return "◐ AIモデル準備中...（初回は数十秒かかります）", "starting"
        if st == "error":
            return "● エラー発生（ログをコピーして詳細を確認してください）", "error"
        return "● 停止中", "stopped"

    def run_speed_test(self, *, timeout_sec: float = 60.0) -> SpeedTestResult:
        """Send a short Japanese roleplay greeting to `/v1/chat/completions` and time end-to-end latency."""
        with self._lock:
            if self.state != "running":
                return SpeedTestResult(
                    ok=False,
                    elapsed_sec=0.0,
                    device_label="",
                    level="error",
                    message="速度テストはサーバーが『起動完了』のときに実行できます。",
                )
            resolved_dev = self.runtime_device or self.effective_ov_device()
            model_id = self.ui_config.primary_model_id

        payload = json.dumps(
            {
                "model": model_id,
                "messages": SPEED_TEST_MESSAGES,
                "max_tokens": 48,
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer engram-local",
            },
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with self._http_opener.open(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8", errors="replace"))
            elapsed = time.perf_counter() - t0
            preview = ""
            choices = body.get("choices") if isinstance(body, dict) else None
            if isinstance(choices, list) and choices:
                msg = choices[0].get("message") if isinstance(choices[0], dict) else None
                if isinstance(msg, dict):
                    preview = str(msg.get("content") or "").strip().replace("\n", " ")[:80]
            res = classify_speed_test(elapsed, resolved_dev, reply_preview=preview)
            self.append_log(f"[speed-test] {res.message}")
            return res
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            detail_suffix = ""
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    raw_err = exc.read().decode("utf-8", errors="replace").strip()
                    if raw_err:
                        parsed_err = json.loads(raw_err)
                        if isinstance(parsed_err, dict) and parsed_err.get("message"):
                            detail_suffix = f" — {parsed_err['message']}"
                        else:
                            detail_suffix = f" — {raw_err[:200]}"
                except Exception:
                    pass
            err_msg = scrub_launcher_text(f"速度テスト失敗 ({type(exc).__name__}: {exc}{detail_suffix})")
            if "ZE_RESULT_ERROR_DEVICE_LOST" in detail_suffix or "intel_npu" in detail_suffix:
                err_msg = (
                    "NPU ドライバがリセットされました（ZE_RESULT_ERROR_DEVICE_LOST）。"
                    "下の『CPU 省負荷モード』を選んで再起動してください（NPU 利用時は Intel NPU ドライバ更新もお試しください）。"
                )
            self.append_log(f"[speed-test ERROR] {err_msg}")
            return SpeedTestResult(
                ok=False,
                elapsed_sec=round(elapsed, 2),
                device_label=resolved_dev,
                level="error",
                message=f"⚠ {err_msg}",
            )

    def get_masked_diagnostic_logs(self, *, max_lines: int = 50) -> str:
        """Return PII-scrubbed diagnostic header + last `max_lines` daemon log lines."""
        with self._lock:
            lines = list(self._log_lines)[-max(1, int(max_lines)) :]
            st = self.state
            dev = self.runtime_device or self.effective_ov_device()
            prof = self.runtime_core_profile or ("ultra-slim" if self.prefs.ultra_slim else "balanced")
        header = [
            "=== Engram Game Launcher Diagnostic Log (PII Auto-Masked) ===",
            f"State: {st} | Mode: {self.prefs.device_mode} | Device: {dev} | Profile: {prof} | Port: {self.prefs.port}",
            f"Available OpenVINO Devices: {[o.key for o in self.device_options if o.available and o.key != 'auto']}",
            "-------------------------------------------------------------",
        ]
        body = lines if lines else ["(ログはまだありません)"]
        return scrub_launcher_text("\n".join(header + body))


def _pick_ui_font_family(root: Any) -> str:
    try:
        from tkinter import font as tkfont

        fams = set(tkfont.families(root))
        for cand in ("Yu Gothic UI", "Meiryo UI", "Meiryo", "Segoe UI"):
            if cand in fams:
                return cand
    except Exception:
        pass
    return "Yu Gothic UI"


class GameLauncherApp:
    """Compact high-DPI dark-themed `tkinter` desktop window for `GameLauncherController`."""

    def __init__(
        self,
        controller: GameLauncherController,
        *,
        autostart: bool = True,
        hidden_for_self_check: bool = False,
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.controller = controller
        self.dpi_mode = enable_high_dpi_awareness()
        self.root = tk.Tk()
        if hidden_for_self_check:
            self.root.withdraw()

        self.font_family = _pick_ui_font_family(self.root)
        self.root.title(controller.ui_config.window_title)
        self.root.configure(bg=PALETTE["bg"])
        self.root.resizable(True, True)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._closed = False
        self._poll_after_id: str | None = None
        self._speed_running = False
        self._copy_buttons: list[tuple[Any, str]] = []
        self._copy_row_widgets: list[tuple[Any, Any]] = []
        self._footer_port_label: Any | None = None
        self._rendered_port: int = int(controller.prefs.port)
        self._radio_widgets: dict[str, Any] = {}

        self.device_var = tk.StringVar(value=controller.prefs.device_mode)
        self.gpu_var = tk.StringVar(value=controller.prefs.gpu_device)
        self.ultra_slim_var = tk.BooleanVar(value=bool(controller.prefs.ultra_slim))
        self.core_profile_var = tk.StringVar(
            value=str(controller.prefs.core_profile or ("ultra-slim" if controller.prefs.ultra_slim else "auto"))
        )
        self.status_text_var = tk.StringVar(value="● 停止中")
        self.v1_runtime_var = tk.StringVar(value="v1.0.0 GA · ABI v1.0 · DialogueBank: auto")
        self.profile_guide_var = tk.StringVar(value="")
        self.speed_result_var = tk.StringVar(value="")

        self._configure_ttk_styles()
        self._build_ui()
        self._apply_dpi_geometry()
        self._refresh_ui_state()

        if not hidden_for_self_check:
            self._bring_to_front()
        if autostart and not hidden_for_self_check:
            self.root.after(150, self._on_start_or_restart)
        if not hidden_for_self_check:
            self._schedule_poll()

    def _bring_to_front(self) -> None:
        """Ensure the newly created GUI window surfaces above Explorer/browser after console exit."""
        try:
            self.root.deiconify()
            self.root.lift()
            self.root.attributes("-topmost", True)
            self.root.focus_force()
            self.root.after(450, self._clear_topmost)
        except Exception:
            pass

    def _clear_topmost(self) -> None:
        if self._closed:
            return
        try:
            self.root.attributes("-topmost", False)
        except Exception:
            pass

    def _configure_ttk_styles(self) -> None:
        style = self.ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "Dark.TCombobox",
            fieldbackground=PALETTE["input_bg"],
            background=PALETTE["card"],
            foreground=PALETTE["text"],
            bordercolor=PALETTE["card_border"],
            arrowcolor=PALETTE["accent"],
        )

    def _apply_dpi_geometry(self) -> None:
        self.root.update_idletasks()
        try:
            dpi = float(self.root.winfo_fpixels("1i"))
            scale = max(1.0, dpi / 96.0)
        except Exception:
            scale = 1.0
        target_w = max(int(540 * min(scale, 1.35)), self.root.winfo_reqwidth() + 16)
        target_h = max(int(500 * min(scale, 1.35)), self.root.winfo_reqheight() + 16)
        self.root.minsize(min(target_w, 520), min(target_h, 480))
        self.root.geometry(f"{target_w}x{target_h}")

    def _build_ui(self) -> None:
        tk = self.tk
        ff = self.font_family

        outer = tk.Frame(self.root, bg=PALETTE["bg"], padx=14, pady=12)
        outer.pack(fill="both", expand=True)

        # 1. Status Indicator Pill
        self.status_frame = tk.Frame(
            outer,
            bg=PALETTE["stopped_bg"],
            highlightbackground=PALETTE["card_border"],
            highlightthickness=1,
            padx=12,
            pady=9,
        )
        self.status_frame.pack(fill="x", pady=(0, 10))
        self.status_label = tk.Label(
            self.status_frame,
            textvariable=self.status_text_var,
            bg=PALETTE["stopped_bg"],
            fg=PALETTE["text"],
            font=(ff, 10, "bold"),
            anchor="w",
            justify="left",
            wraplength=490,
        )
        self.status_label.pack(fill="x")

        # 2. Hardware Mode Selector Card
        hw_card = tk.Frame(
            outer,
            bg=PALETTE["card"],
            highlightbackground=PALETTE["card_border"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        hw_card.pack(fill="x", pady=(0, 10))

        tk.Label(
            hw_card,
            text="動作モード（ハードウェア切替）",
            bg=PALETTE["card"],
            fg=PALETTE["accent"],
            font=(ff, 10, "bold"),
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        for opt in self.controller.device_options:
            row = tk.Frame(hw_card, bg=PALETTE["card"])
            row.pack(fill="x", pady=1)
            rb = tk.Radiobutton(
                row,
                text=opt.label,
                variable=self.device_var,
                value=opt.key,
                command=self._on_option_changed,
                bg=PALETTE["card"],
                fg=PALETTE["text"] if opt.available else PALETTE["disabled"],
                activebackground=PALETTE["card"],
                activeforeground=PALETTE["accent"],
                selectcolor=PALETTE["bg"],
                disabledforeground=PALETTE["disabled"],
                font=(ff, 9),
                anchor="w",
                state=("normal" if opt.available else "disabled"),
            )
            rb.pack(side="left", anchor="w")
            self._radio_widgets[opt.key] = rb

            if opt.key == "GPU" and len(self.controller.gpu_subdevices) > 1:
                self.gpu_combo = self.ttk.Combobox(
                    row,
                    textvariable=self.gpu_var,
                    values=self.controller.gpu_subdevices,
                    state="readonly",
                    width=8,
                    style="Dark.TCombobox",
                    font=(ff, 9),
                )
                self.gpu_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_option_changed())
                self.gpu_combo.pack(side="right", padx=(6, 0))

        tk.Label(
            hw_card,
            text=HELPER_NOTE_JA,
            bg=PALETTE["card"],
            fg=PALETTE["muted"],
            font=(ff, 8),
            anchor="w",
            justify="left",
            wraplength=490,
        ).pack(fill="x", pady=(6, 6))

        self.ultra_slim_cb = tk.Checkbutton(
            hw_card,
            text="超軽量モデルを使う（低スペックPC向け 24L ultra-slim）",
            variable=self.ultra_slim_var,
            command=self._on_option_changed,
            bg=PALETTE["card"],
            fg=PALETTE["text"],
            activebackground=PALETTE["card"],
            activeforeground=PALETTE["accent"],
            selectcolor=PALETTE["bg"],
            font=(ff, 9),
            anchor="w",
        )
        self.ultra_slim_cb.pack(fill="x", pady=(0, 6))

        prof_row = tk.Frame(hw_card, bg=PALETTE["card"])
        prof_row.pack(fill="x", pady=(0, 8))
        tk.Label(
            prof_row,
            text="モデル階層 (v1.0.0):",
            bg=PALETTE["card"],
            fg=PALETTE["muted"],
            font=(ff, 9),
        ).pack(side="left", padx=(0, 8))
        self.core_profile_combo = self.ttk.Combobox(
            prof_row,
            textvariable=self.core_profile_var,
            values=list(VALID_LAUNCHER_CORE_PROFILES),
            state="readonly",
            width=16,
            style="Dark.TCombobox",
            font=(ff, 9),
        )
        self.core_profile_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_profile_combo_changed())
        self.core_profile_combo.pack(side="left")
        self.v1_runtime_label = tk.Label(
            prof_row,
            textvariable=self.v1_runtime_var,
            bg=PALETTE["card"],
            fg=PALETTE["muted"],
            font=(ff, 8),
            anchor="e",
        )
        self.v1_runtime_label.pack(side="right", fill="x", expand=True, padx=(8, 0))

        self.profile_guide_label = tk.Label(
            hw_card,
            textvariable=self.profile_guide_var,
            bg=PALETTE["card"],
            fg=PALETTE["muted"],
            font=(ff, 8),
            anchor="w",
            justify="left",
            wraplength=490,
        )
        self.profile_guide_label.pack(fill="x", pady=(0, 8))

        # Action Buttons Row
        btn_row = tk.Frame(hw_card, bg=PALETTE["card"])
        btn_row.pack(fill="x")

        self.primary_btn = tk.Button(
            btn_row,
            text="▶ 起動",
            command=self._on_start_or_restart,
            bg=PALETTE["accent"],
            fg="#0F172A",
            activebackground=PALETTE["accent_dark"],
            activeforeground=PALETTE["text"],
            relief="flat",
            font=(ff, 9, "bold"),
            padx=12,
            pady=6,
            cursor="hand2",
        )
        self.primary_btn.pack(side="left", padx=(0, 6))

        self.stop_btn = tk.Button(
            btn_row,
            text="■ 停止",
            command=self._on_stop,
            bg=PALETTE["btn_bg"],
            fg=PALETTE["text"],
            activebackground=PALETTE["btn_hover"],
            activeforeground=PALETTE["text"],
            relief="flat",
            font=(ff, 9),
            padx=10,
            pady=6,
            cursor="hand2",
        )
        self.stop_btn.pack(side="left", padx=(0, 6))

        self.speed_btn = tk.Button(
            btn_row,
            text="⚡ かんたん速度テスト",
            command=self._on_speed_test,
            bg=PALETTE["btn_bg"],
            fg=PALETTE["text"],
            activebackground=PALETTE["btn_hover"],
            activeforeground=PALETTE["text"],
            disabledforeground=PALETTE["disabled"],
            relief="flat",
            font=(ff, 9, "bold"),
            padx=10,
            pady=6,
            cursor="hand2",
        )
        self.speed_btn.pack(side="right")

        self.speed_label = tk.Label(
            hw_card,
            textvariable=self.speed_result_var,
            bg=PALETTE["card"],
            fg=PALETTE["accent"],
            font=(ff, 9, "bold"),
            anchor="w",
            justify="left",
            wraplength=490,
        )
        self.speed_label.pack(fill="x", pady=(6, 0))

        # 3. Game Settings 1-Click Copy Card
        cfg_card = tk.Frame(
            outer,
            bg=PALETTE["card"],
            highlightbackground=PALETTE["card_border"],
            highlightthickness=1,
            padx=12,
            pady=10,
        )
        cfg_card.pack(fill="x", pady=(0, 10))

        tk.Label(
            cfg_card,
            text=self.controller.ui_config.guide_text,
            bg=PALETTE["card"],
            fg=PALETTE["accent"],
            font=(ff, 9, "bold"),
            anchor="w",
            justify="left",
            wraplength=490,
        ).pack(fill="x", pady=(0, 8))

        for item in self.controller.ui_config.copy_rows:
            r = tk.Frame(cfg_card, bg=PALETTE["card"])
            r.pack(fill="x", pady=3)
            tk.Label(
                r,
                text=item.label,
                width=11,
                anchor="w",
                bg=PALETTE["card"],
                fg=PALETTE["muted"],
                font=(ff, 9),
            ).pack(side="left")

            ent = tk.Entry(
                r,
                bg=PALETTE["input_bg"],
                fg=PALETTE["text"],
                readonlybackground=PALETTE["input_bg"],
                insertbackground=PALETTE["text"],
                relief="flat",
                highlightthickness=1,
                highlightbackground=PALETTE["card_border"],
                font=("Consolas", 9),
            )
            ent.insert(0, item.value)
            ent.configure(state="readonly")
            ent.pack(side="left", fill="x", expand=True, padx=(4, 6), ipady=3)

            btn = tk.Button(
                r,
                text="コピー",
                bg=PALETTE["btn_bg"],
                fg=PALETTE["text"],
                activebackground=PALETTE["accent"],
                activeforeground="#0F172A",
                relief="flat",
                font=(ff, 8, "bold"),
                width=9,
                pady=3,
                cursor="hand2",
            )
            btn.configure(command=lambda b=btn, v=item.value: self._copy_value(b, v, "コピー"))
            btn.pack(side="right")
            self._copy_buttons.append((btn, item.value))
            self._copy_row_widgets.append((ent, btn))

        # 4. Compact Footer
        footer = tk.Frame(outer, bg=PALETTE["bg"])
        footer.pack(fill="x")

        self._footer_port_label = tk.Label(
            footer,
            text=f"{self.controller.host}:{self.controller.prefs.port} | 個人パス自動マスク済",
            bg=PALETTE["bg"],
            fg=PALETTE["muted"],
            font=(ff, 8),
            anchor="w",
        )
        self._footer_port_label.pack(side="left")

        self.log_copy_btn = tk.Button(
            footer,
            text="ログをコピー（個人パス自動マスク）",
            command=self._on_copy_logs,
            bg=PALETTE["card"],
            fg=PALETTE["muted"],
            activebackground=PALETTE["btn_hover"],
            activeforeground=PALETTE["text"],
            relief="flat",
            font=(ff, 8),
            padx=8,
            pady=4,
            cursor="hand2",
        )
        self.log_copy_btn.pack(side="right")

    def _copy_value(self, button: Any, text: str, default_label: str) -> None:
        safe = scrub_launcher_text(text)
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(safe)
            self.root.update()
        except Exception:
            pass
        button.configure(text="✓ コピー済", bg=PALETTE["green"], fg="#0F172A")
        self.root.after(
            1500,
            lambda: (
                not self._closed
                and button.configure(text=default_label, bg=PALETTE["btn_bg"], fg=PALETTE["text"])
            ),
        )

    def _on_copy_logs(self) -> None:
        logs = self.controller.get_masked_diagnostic_logs(max_lines=50)
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(logs)
            self.root.update()
        except Exception:
            pass
        self.log_copy_btn.configure(text="✓ ログをコピー済", fg=PALETTE["green"])
        self.root.after(
            1500,
            lambda: (
                not self._closed
                and self.log_copy_btn.configure(text="ログをコピー（個人パス自動マスク）", fg=PALETTE["muted"])
            ),
        )

    def _on_profile_combo_changed(self) -> None:
        cp = str(self.core_profile_var.get() or "auto").strip().lower()
        self.ultra_slim_var.set(cp == "ultra-slim")
        try:
            self.controller.set_selection(
                device_mode=self.device_var.get(),
                core_profile=cp,
                gpu_device=self.gpu_var.get(),
                persist=self.controller.is_core_profile_installed(cp),
            )
        except ValueError:
            pass
        self._refresh_ui_state()

    def _on_option_changed(self) -> None:
        is_slim = bool(self.ultra_slim_var.get())
        cur_cp = str(self.core_profile_var.get() or "auto").strip().lower()
        if is_slim:
            cur_cp = "ultra-slim"
            self.core_profile_var.set("ultra-slim")
        elif cur_cp == "ultra-slim":
            cur_cp = "auto"
            self.core_profile_var.set("auto")
        try:
            self.controller.set_selection(
                device_mode=self.device_var.get(),
                ultra_slim=is_slim,
                core_profile=cur_cp,
                gpu_device=self.gpu_var.get(),
                persist=True,
            )
        except ValueError:
            pass
        self._refresh_ui_state()

    def _on_start_or_restart(self) -> None:
        self._on_option_changed()
        self.speed_result_var.set("")
        if self.controller.state in ("starting", "running"):
            self.primary_btn.configure(state="disabled")
            self.stop_btn.configure(state="disabled")
            self.status_text_var.set("◐ モードを切り替えて再起動しています...")

            def _worker() -> None:
                self.controller.restart_server()
                if not self._closed:
                    self.root.after(0, self._refresh_ui_state)

            threading.Thread(target=_worker, daemon=True).start()
        else:
            self.controller.start_server()
            self._refresh_ui_state()

    def _on_stop(self) -> None:
        self.speed_result_var.set("")
        self.stop_btn.configure(state="disabled")
        self.primary_btn.configure(state="disabled")
        self.status_text_var.set("◐ サーバーを停止しています...")

        def _worker() -> None:
            self.controller.stop_server()
            if not self._closed:
                self.root.after(0, self._refresh_ui_state)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_speed_test(self) -> None:
        if self._speed_running or self.controller.state != "running":
            return
        self._speed_running = True
        self.speed_btn.configure(state="disabled", text="⏳ 計測中...")
        self.speed_result_var.set("⏳ 短い日本語セリフの応答速度を計測しています...")
        self.speed_label.configure(fg=PALETTE["amber"])

        def _worker() -> None:
            res = self.controller.run_speed_test()
            if not self._closed:
                self.root.after(0, lambda r=res: self._finish_speed_test(r))

        threading.Thread(target=_worker, daemon=True).start()

    def _finish_speed_test(self, res: SpeedTestResult) -> None:
        self._speed_running = False
        self.speed_result_var.set(res.message)
        color_map = {
            "fast": PALETTE["green"],
            "moderate": PALETTE["accent"],
            "slow_suggest_cpu": PALETTE["amber"],
            "slow": PALETTE["amber"],
            "error": PALETTE["red"],
        }
        self.speed_label.configure(fg=color_map.get(res.level, PALETTE["text"]))
        self._refresh_ui_state()

    def _sync_copy_rows_if_port_changed(self) -> None:
        cur_port = int(self.controller.prefs.port)
        if cur_port == self._rendered_port:
            return
        self._rendered_port = cur_port
        self._copy_buttons.clear()
        for idx, item in enumerate(self.controller.ui_config.copy_rows):
            if idx >= len(self._copy_row_widgets):
                break
            ent, btn = self._copy_row_widgets[idx]
            ent.configure(state="normal")
            ent.delete(0, "end")
            ent.insert(0, item.value)
            ent.configure(state="readonly")
            btn.configure(command=lambda b=btn, v=item.value: self._copy_value(b, v, "コピー"))
            self._copy_buttons.append((btn, item.value))
        if self._footer_port_label is not None:
            self._footer_port_label.configure(
                text=f"{self.controller.host}:{cur_port} | 個人パス自動マスク済"
            )

    def _refresh_ui_state(self) -> None:
        if self._closed:
            return
        self._sync_copy_rows_if_port_changed()
        pill_text, st = self.controller.status_pill_text()
        self.status_text_var.set(pill_text)

        pill_styles = {
            "running": (PALETTE["green_bg"], PALETTE["green"], PALETTE["green"]),
            "starting": (PALETTE["amber_bg"], PALETTE["amber"], PALETTE["amber"]),
            "error": (PALETTE["red_bg"], PALETTE["red"], PALETTE["red"]),
            "stopped": (PALETTE["stopped_bg"], PALETTE["card_border"], PALETTE["muted"]),
        }
        bg_c, bd_c, fg_c = pill_styles.get(st, pill_styles["stopped"])
        self.status_frame.configure(bg=bg_c, highlightbackground=bd_c)
        self.status_label.configure(bg=bg_c, fg=fg_c)
        if st == "running":
            er = self.controller.runtime_engram_mode or "dram_prefetch"
            dbm = self.controller.runtime_dialogue_bank_mode or "hybrid_bank_first"
            apiv = self.controller.runtime_api_version or "1.0"
            self.v1_runtime_var.set(f"v1.0.0 · API v{apiv} · Engram:{er} · Bank:{dbm}")
        else:
            cp = str(self.controller.prefs.core_profile or "auto")
            self.v1_runtime_var.set(f"v1.0.0 GA · ABI v1.0 · Profile:{cp}")

        guide = self.controller.get_core_profile_guidance()
        self.profile_guide_var.set(guide["summary_ja"])
        self.profile_guide_label.configure(
            fg=(PALETTE["amber"] if not guide["installed"] else PALETTE["muted"])
        )

        pending = self.controller.has_pending_changes
        if not guide["installed"]:
            self.primary_btn.configure(
                text="⚠ 未導入モデルのため起動不可",
                bg=PALETTE["btn_bg"],
                fg=PALETTE["disabled"],
                state="disabled",
            )
            self.stop_btn.configure(state=("normal" if st in ("starting", "running") else "disabled"))
        elif st in ("starting", "running"):
            if pending:
                self.primary_btn.configure(
                    text="↻ このモードに切り替えて再起動",
                    bg=PALETTE["amber"],
                    fg="#0F172A",
                    state="normal",
                )
            else:
                self.primary_btn.configure(
                    text="↻ このモードで再起動",
                    bg=PALETTE["btn_bg"],
                    fg=PALETTE["text"],
                    state="normal",
                )
            self.stop_btn.configure(state="normal")
        else:
            self.primary_btn.configure(
                text="▶ 起動",
                bg=PALETTE["accent"],
                fg="#0F172A",
                state="normal",
            )
            self.stop_btn.configure(state="disabled")

        if not self._speed_running:
            self.speed_btn.configure(
                text="⚡ かんたん速度テスト",
                state=("normal" if st == "running" else "disabled"),
            )

    def _schedule_poll(self) -> None:
        if self._closed:
            return
        self._poll_after_id = self.root.after(1000, self._poll_tick)

    def _poll_tick(self) -> None:
        if self._closed:
            return

        def _bg() -> None:
            self.controller.poll_health(timeout_sec=1.0)
            if not self._closed:
                self.root.after(0, self._after_poll)

        threading.Thread(target=_bg, daemon=True).start()

    def _after_poll(self) -> None:
        if self._closed:
            return
        self._refresh_ui_state()
        self._schedule_poll()

    def _on_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._poll_after_id is not None:
            try:
                self.root.after_cancel(self._poll_after_id)
            except Exception:
                pass
        try:
            self.controller.stop_server(timeout_sec=5.0)
        finally:
            try:
                self.root.destroy()
            except Exception:
                pass

    def run(self) -> int:
        try:
            self.root.mainloop()
        finally:
            if not self._closed:
                self._closed = True
                self.controller.stop_server(timeout_sec=5.0)
        return 0

    def run_self_check_snapshot(self) -> dict[str, Any]:
        """Validate rendered widget state and return a JSON-safe smoke snapshot."""
        self.root.update_idletasks()
        labels_to_audit = [
            self.root.title(),
            self.status_text_var.get(),
            self.controller.ui_config.guide_text,
            *[f"{r.label}={r.value}" for r in self.controller.ui_config.copy_rows],
            self.controller.get_masked_diagnostic_logs(max_lines=10),
        ]
        snap = {
            "status": "ok",
            "dpi_mode": self.dpi_mode,
            "font_family": self.font_family,
            "window_title": self.root.title(),
            "radio_keys": list(self._radio_widgets.keys()),
            "available_modes": [o.key for o in self.controller.device_options if o.available],
            "copy_row_count": len(self._copy_buttons),
            "ui_source": self.controller.ui_config.source,
            "prefs_device_mode": self.controller.prefs.device_mode,
            "prefs_ultra_slim": self.controller.prefs.ultra_slim,
            "audited_text_samples": len(labels_to_audit),
        }
        self._on_close()
        return snap


def run_console_fallback(controller: GameLauncherController, *, autostart: bool = True) -> int:
    """Interactive numbered console switcher used only if `_tkinter` is unavailable."""
    _configure_utf8_stdio()
    if sys.stdin is None or sys.stdout is None:
        return 1
    print(f"=== {controller.ui_config.window_title} (コンソール互換モード) ===")
    print("※ tkinter が利用できない Python 環境のため、コンソール切替モードで起動しました。")
    print(controller.ui_config.guide_text)
    for row in controller.ui_config.copy_rows:
        print(f"  - {row.label}: {row.value}")
    print(HELPER_NOTE_JA)

    if autostart:
        controller.start_server()

    try:
        while True:
            controller.poll_health()
            pill, _ = controller.status_pill_text()
            print(f"\n状態: {pill}")
            print("[1] おまかせ自動  [2] NPU  [3] GPU  [4] CPU 省負荷  [5] 24L超軽量切替  [6] 速度テスト  [0] 終了")
            try:
                choice = input("選択> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if choice == "0":
                break
            mode_map = {"1": "auto", "2": "NPU", "3": "GPU", "4": "CPU"}
            if choice in mode_map:
                try:
                    controller.set_selection(device_mode=mode_map[choice])
                    controller.restart_server()
                except ValueError as exc:
                    print(f"[選択不可] {exc}")
            elif choice == "5":
                controller.set_selection(ultra_slim=not controller.prefs.ultra_slim)
                controller.restart_server()
            elif choice == "6":
                res = controller.run_speed_test()
                print(res.message)
    finally:
        controller.stop_server()
    return 0


def run_game_gui_cli(args: argparse.Namespace) -> int:
    """Entry point invoked by `ek_cli.py game-gui`."""
    _configure_utf8_stdio()
    _ensure_tcl_tk_library_env()
    prefs_file = getattr(args, "prefs_file", None)
    self_check = bool(getattr(args, "self_check", False))
    autostart = not bool(getattr(args, "no_autostart", False))

    try:
        controller = GameLauncherController(
            host=getattr(args, "host", DEFAULT_HOST),
            port=getattr(args, "port", DEFAULT_PORT),
            mod_paths=getattr(args, "mod", None) or (),
            mod_shelf_dirs=getattr(args, "mod_shelf", None) or (),
            prefs_file=prefs_file,
        )

        try:
            import tkinter as _tk  # noqa: F401
        except Exception as exc:
            if self_check:
                print(
                    json.dumps(
                        {
                            "status": "fallback_no_tkinter",
                            "error": scrub_launcher_text(f"{type(exc).__name__}: {exc}"),
                            "available_modes": [o.key for o in controller.device_options if o.available],
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return 0
            if sys.stdin is None or sys.stdout is None:
                _write_crash_log_and_notify(exc, prefs_file=prefs_file, show_dialog=True)
                return 1
            return run_console_fallback(controller, autostart=autostart)

        app = GameLauncherApp(
            controller,
            autostart=autostart,
            hidden_for_self_check=self_check,
        )
        if self_check:
            snap = app.run_self_check_snapshot()
            print(json.dumps(snap, ensure_ascii=False, indent=2))
            return 0
        return app.run()
    except Exception as exc:
        _write_crash_log_and_notify(exc, prefs_file=prefs_file, show_dialog=not self_check)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="game_launcher_gui", description="Engram Local AI Native Game Launcher GUI")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--mod", action="append", default=[])
    p.add_argument("--mod-shelf", action="append", default=[])
    p.add_argument("--prefs-file", default=None)
    p.add_argument("--no-autostart", action="store_true", default=False)
    p.add_argument("--self-check", action="store_true", default=False)
    args = p.parse_args(list(argv) if argv is not None else None)
    return run_game_gui_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
