"""Stage-21 Track 21-1: Automatic OpenVINO Device Resolver & Property Filter (`NPU -> GPU -> CPU`).

Provides graceful, zero-crash OpenVINO device resolution so the same `engram-kernel-ai`
runtime works out-of-the-box on both 48 TOPS Copilot+ PC NPUs and standard GPU/CPU Windows PCs,
while keeping `--strict-device` available for strict benchmark enforcement.

Hard Invariants:
- 0 bytes diff in `poc/ek_core/`.
- 0 extra external packages beyond Python stdlib + existing `openvino`.
- Strips all NPU-only properties (`NPU_USE_NPUW`, `NPUW_*`, `NPU_*`, `PREFILL_HINT`,
  `MAX_PROMPT_LEN`, `MIN_RESPONSE_LEN`) whenever the resolved device is not an NPU,
  preventing OpenVINO `GPU` / `CPU` plugin `Unsupported property` exceptions.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

_PROBE_LOCK = threading.Lock()
_PROBE_CACHE: tuple[list[str], dict[str, str]] | None = None
_PROBE_TS: float = 0.0
_PROBE_TTL_SEC: float = 300.0

_NPU_ONLY_EXACT_KEYS: frozenset[str] = frozenset(
    {
        "NPU_USE_NPUW",
        "NPU_COMPILATION_MODE_PARAMS",
        "PREFILL_HINT",
        "MAX_PROMPT_LEN",
        "MIN_RESPONSE_LEN",
    }
)
_NPU_ONLY_PREFIXES: tuple[str, ...] = ("NPU_", "NPUW_")


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


@dataclass(frozen=True)
class DeviceResolution:
    """Resolved OpenVINO target device and fallback diagnostic metadata."""

    requested_device: str
    resolved_device: str
    available_devices: tuple[str, ...]
    device_full_name: str
    fallback_active: bool
    fallback_reason: str | None
    strict_device: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_device": self.requested_device,
            "resolved_device": self.resolved_device,
            "available_devices": list(self.available_devices),
            "device_full_name": self.device_full_name,
            "fallback_active": bool(self.fallback_active),
            "fallback_reason": self.fallback_reason,
            "strict_device": bool(self.strict_device),
        }


def probe_openvino_devices(*, force_refresh: bool = False) -> tuple[list[str], dict[str, str]]:
    """Safely query `openvino.Core().available_devices` and `FULL_DEVICE_NAME` strings with TTL caching."""
    global _PROBE_CACHE, _PROBE_TS
    now = time.monotonic()
    with _PROBE_LOCK:
        if (not force_refresh) and _PROBE_CACHE is not None and (now - _PROBE_TS) < _PROBE_TTL_SEC:
            devs, names = _PROBE_CACHE
            return list(devs), dict(names)

    devices: list[str] = []
    names: dict[str, str] = {}
    try:
        import openvino as ov  # type: ignore[import-not-found]

        core = ov.Core()
        devices = [str(d) for d in core.available_devices]
        for dev in devices:
            try:
                names[dev] = str(core.get_property(dev, "FULL_DEVICE_NAME"))
            except Exception:
                names[dev] = f"OpenVINO({dev})"
    except Exception:
        devices = []
        names = {}

    with _PROBE_LOCK:
        _PROBE_CACHE = (list(devices), dict(names))
        _PROBE_TS = time.monotonic()
    return devices, names


def _normalize_device_token(raw: str | None) -> str:
    tok = str(raw or "auto").strip()
    if not tok:
        return "auto"
    if tok.lower() == "auto":
        return "auto"
    return tok.upper()


def _find_exact_or_gpu(target: str, avail: Sequence[str]) -> str | None:
    """Match an exact device token (case-insensitive) or generic 'GPU' -> first 'GPU.*'."""
    t_up = target.upper()
    for d in avail:
        if d.upper() == t_up:
            return d
    if t_up == "GPU":
        for d in avail:
            if d.upper().startswith("GPU"):
                return d
    if t_up == "NPU":
        for d in avail:
            if d.upper().startswith("NPU"):
                return d
    return None


def _pick_best_available(avail: Sequence[str]) -> str:
    """Select preferred device in NPU -> GPU -> CPU order."""
    npu = _find_exact_or_gpu("NPU", avail)
    if npu is not None:
        return npu
    gpu = _find_exact_or_gpu("GPU", avail)
    if gpu is not None:
        return gpu
    cpu = _find_exact_or_gpu("CPU", avail)
    if cpu is not None:
        return cpu
    return avail[0] if avail else "CPU"


def resolve_openvino_device(
    requested_device: str = "auto",
    *,
    strict_device: bool = False,
    available_devices: Sequence[str] | None = None,
    device_names: Mapping[str, str] | None = None,
    force_refresh: bool = False,
) -> DeviceResolution:
    """Resolve OpenVINO target device with graceful `NPU -> GPU -> CPU` fallback unless `strict_device=True`.

    Args:
        requested_device: `"auto"`, `"NPU"`, `"GPU"`, `"CPU"`, or indexed `"GPU.0"`, `"GPU.1"`.
        strict_device: When True, raise `RuntimeError` if an explicitly requested device is missing.
        available_devices: Optional override list for deterministic unit testing.
        device_names: Optional override `device -> FULL_DEVICE_NAME` mapping for unit testing.
        force_refresh: Bypass cached `openvino.Core()` probe when probing live hardware.
    """
    req_norm = _normalize_device_token(requested_device)

    if available_devices is None:
        avail_list, probed_names = probe_openvino_devices(force_refresh=force_refresh)
    else:
        avail_list = [str(d).strip() for d in available_devices if str(d).strip()]
        probed_names = {}

    name_map: dict[str, str] = dict(probed_names)
    if device_names is not None:
        for k, v in device_names.items():
            name_map[str(k)] = str(v)

    def _full_name(dev: str) -> str:
        if dev in name_map:
            return name_map[dev]
        for k, v in name_map.items():
            if k.upper() == dev.upper():
                return v
        return f"OpenVINO({dev})"

    # Case 1: Auto selection (`NPU -> GPU -> CPU`)
    if req_norm == "auto":
        resolved = _pick_best_available(avail_list)
        has_npu = _find_exact_or_gpu("NPU", avail_list) is not None
        fallback_active = not has_npu and (not resolved.upper().startswith("NPU"))
        fallback_reason = (
            f"NPU not detected on this system; auto-selected {resolved}"
            if fallback_active
            else None
        )
        return DeviceResolution(
            requested_device="auto",
            resolved_device=resolved,
            available_devices=tuple(avail_list),
            device_full_name=_full_name(resolved),
            fallback_active=fallback_active,
            fallback_reason=fallback_reason,
            strict_device=bool(strict_device),
        )

    # Case 2: Explicit device present in available_devices
    matched = _find_exact_or_gpu(req_norm, avail_list)
    if matched is not None:
        return DeviceResolution(
            requested_device=req_norm,
            resolved_device=matched,
            available_devices=tuple(avail_list),
            device_full_name=_full_name(matched),
            fallback_active=False,
            fallback_reason=None,
            strict_device=bool(strict_device),
        )

    # Case 3: Explicit device NOT available
    avail_str = ", ".join(avail_list) if avail_list else "none"
    if strict_device:
        raise RuntimeError(
            f"Requested OpenVINO device '{req_norm}' is not available on this system "
            f"(available_devices=[{avail_str}]). Remove --strict-device or pass --ov-device auto "
            f"to enable automatic GPU/CPU fallback."
        )

    # Graceful fallback: NPU -> GPU -> CPU (or GPU.X -> other GPU -> CPU)
    if req_norm.startswith("NPU"):
        fallback_dev = _find_exact_or_gpu("GPU", avail_list) or _find_exact_or_gpu("CPU", avail_list) or "CPU"
        reason = f"NPU not detected on this system; auto-selected {fallback_dev}"
    elif req_norm.startswith("GPU"):
        fallback_dev = _find_exact_or_gpu("GPU", avail_list) or _find_exact_or_gpu("CPU", avail_list) or "CPU"
        reason = f"Requested device {req_norm} not detected on this system; auto-selected {fallback_dev}"
    else:
        fallback_dev = _pick_best_available(avail_list)
        reason = f"Requested device {req_norm} not detected on this system; auto-selected {fallback_dev}"

    return DeviceResolution(
        requested_device=req_norm,
        resolved_device=fallback_dev,
        available_devices=tuple(avail_list),
        device_full_name=_full_name(fallback_dev),
        fallback_active=True,
        fallback_reason=reason,
        strict_device=False,
    )


def filter_ov_config_for_device(ov_config: Mapping[str, Any] | None, resolved_device: str) -> dict[str, Any]:
    """Strip all NPU-only OpenVINO properties whenever `resolved_device` is not an NPU.

    Prevents OpenVINO GPU/CPU plugins from raising `Unsupported property` exceptions when
    keys such as `NPU_USE_NPUW`, `NPUW_*`, `NPU_COMPILATION_MODE_PARAMS`, `PREFILL_HINT`,
    `MAX_PROMPT_LEN`, or `MIN_RESPONSE_LEN` are present in a shared config dictionary.
    """
    if not ov_config:
        return {}
    is_npu = str(resolved_device or "").strip().upper().startswith("NPU")
    if is_npu:
        return dict(ov_config)

    filtered: dict[str, Any] = {}
    for k, v in ov_config.items():
        ku = str(k).strip().upper()
        if ku in _NPU_ONLY_EXACT_KEYS or ku.startswith(_NPU_ONLY_PREFIXES):
            continue
        filtered[k] = v
    return filtered


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="device_resolver",
        description="Silent OpenVINO device probe & NPU -> GPU -> CPU fallback resolver.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Requested OpenVINO device: auto, NPU, GPU, CPU, GPU.0, etc. (default: auto)",
    )
    parser.add_argument(
        "--strict-device",
        action="store_true",
        help="Exit non-zero if the requested device is unavailable.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON resolution output.",
    )
    args = parser.parse_args(argv)
    try:
        res = resolve_openvino_device(
            args.device,
            strict_device=bool(args.strict_device),
            force_refresh=True,
        )
    except RuntimeError as exc:
        if args.json:
            print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"[device_resolver ERROR] {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"status": "ok", **res.to_dict()}, ensure_ascii=False, indent=2))
    else:
        fb = f" [FALLBACK: {res.fallback_reason}]" if res.fallback_active and res.fallback_reason else ""
        print(
            f"[OpenVINO Device] resolved={res.resolved_device} "
            f"({res.device_full_name}) | requested={res.requested_device} | "
            f"available={list(res.available_devices)}{fb}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
