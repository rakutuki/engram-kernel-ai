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
import ctypes
import json
import os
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


# ---------------------------------------------------------------------------
# Stage-28: Generic `--game-safe` Hardware Coexistence Profile
# ---------------------------------------------------------------------------

_WINDOWS_BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


@dataclass(frozen=True)
class GameSafePlan:
    """Hardware-aware game coexistence launch plan (`NPU -> Intel GPU -> CPU-Slim`)."""

    requested_device: str
    resolved_device: str
    device_full_name: str
    core_profile: str  # "balanced" (28L) | "ultra-slim" (24L)
    inference_num_threads: int | None
    extra_ov_properties: dict[str, Any]
    apply_below_normal_priority: bool
    prefer_cpu_slim: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_device": self.requested_device,
            "resolved_device": self.resolved_device,
            "device_full_name": self.device_full_name,
            "core_profile": self.core_profile,
            "inference_num_threads": self.inference_num_threads,
            "extra_ov_properties": dict(self.extra_ov_properties),
            "apply_below_normal_priority": bool(self.apply_below_normal_priority),
            "prefer_cpu_slim": bool(self.prefer_cpu_slim),
            "reason": self.reason,
        }


def compute_game_safe_cpu_threads(cpu_count: int | None = None) -> int:
    """Compute game-safe CPU inference threads (`4` on 6-8 cores, `4-6` on 12-24 cores) with BelowNormal active."""
    cores = int(cpu_count) if cpu_count is not None else int(os.cpu_count() or 4)
    if cores >= 6:
        return max(2, min(6, max(4, cores // 2)))
    return max(2, cores // 2)


def probe_npu_architecture(device: str = "NPU") -> int | None:
    """Return numeric OpenVINO NPU `DEVICE_ARCHITECTURE` (e.g. `3720` or `4000`) when available."""
    try:
        import openvino as ov  # type: ignore[import-not-found]

        arch_str = str(ov.Core().get_property(device, "DEVICE_ARCHITECTURE") or "").strip()
        digits = "".join(ch for ch in arch_str if ch.isdigit())
        return int(digits) if digits else None
    except Exception:
        return None


def resolve_game_safe_profile(
    requested_device: str = "auto",
    *,
    prefer_cpu_slim: bool = False,
    strict_device: bool = False,
    available_devices: Sequence[str] | None = None,
    device_names: Mapping[str, str] | None = None,
    cpu_count: int | None = None,
    force_refresh: bool = False,
    npu_arch_override: int | None = None,
) -> GameSafePlan:
    """Resolve optimal `--game-safe` device, core profile (`balanced`/`ultra-slim`), and CPU cap.

    Policy:
    - NPU detected (and requested is auto/NPU): `NPU` + `balanced` (28L INT4, 0% GPU/CPU hit).
    - No NPU + Intel GPU detected (unless `--prefer-cpu-slim`): `GPU` + `balanced` (28L INT4).
    - CPU default fallback (non-NPU discrete GPU PCs or `--ov-device CPU` with `prefer_cpu_slim=False`):
      `CPU` + `balanced` (28L 1.7B INT4) + `4-6` threads (`INFERENCE_NUM_THREADS`) + `BelowNormal` priority.
    - Explicit `--prefer-cpu-slim` (`prefer_cpu_slim=True`, low-RAM PCs):
      `CPU` + `ultra-slim` (24L INT4) + `4-6` threads + `BelowNormal` priority.
    """
    res = resolve_openvino_device(
        requested_device,
        strict_device=strict_device,
        available_devices=available_devices,
        device_names=device_names,
        force_refresh=force_refresh,
    )
    resolved = res.resolved_device
    full_name = res.device_full_name

    # If user explicitly asked for --prefer-cpu-slim in auto mode and we landed on GPU (non-NPU), shift to CPU-Slim.
    # Explicit GPU requests (e.g. --ov-device GPU / GPU.0) are always honored.
    if prefer_cpu_slim and res.requested_device == "auto" and resolved.upper().startswith("GPU"):
        cpu_res = resolve_openvino_device(
            "CPU",
            strict_device=False,
            available_devices=available_devices if available_devices is not None else res.available_devices,
            device_names=device_names,
            force_refresh=False,
        )
        resolved = cpu_res.resolved_device
        full_name = cpu_res.device_full_name

    dev_up = resolved.upper()
    if dev_up.startswith("NPU"):
        # In `auto` mode, avoid small legacy NPUs (arch < 4000, e.g. 3720 11-13 TOPS) which frequently
        # hit Level Zero ZE_RESULT_ERROR_DEVICE_LOST on 28L LLM graphs; explicit `--ov-device NPU` is still honored.
        npu_arch = (
            npu_arch_override
            if npu_arch_override is not None
            else (probe_npu_architecture(resolved) if available_devices is None else None)
        )
        if res.requested_device == "auto" and npu_arch is not None and npu_arch < 4000:
            cpu_res = resolve_openvino_device(
                "CPU",
                strict_device=False,
                available_devices=available_devices if available_devices is not None else res.available_devices,
                device_names=device_names,
                force_refresh=False,
            )
            threads = compute_game_safe_cpu_threads(cpu_count)
            cpu_profile = "ultra-slim" if prefer_cpu_slim else "balanced"
            profile_desc = "24L ultra-slim INT4" if prefer_cpu_slim else "28L balanced INT4"
            return GameSafePlan(
                requested_device=res.requested_device,
                resolved_device=cpu_res.resolved_device,
                device_full_name=cpu_res.device_full_name,
                core_profile=cpu_profile,
                inference_num_threads=threads,
                extra_ov_properties={
                    "INFERENCE_NUM_THREADS": threads,
                    "PERFORMANCE_HINT": "LATENCY",
                },
                apply_below_normal_priority=True,
                prefer_cpu_slim=bool(prefer_cpu_slim),
                reason=(
                    f"Small NPU (arch {npu_arch}) detected; auto-selected CPU game-safe mode "
                    f"({profile_desc}, INFERENCE_NUM_THREADS={threads}, BelowNormal priority)"
                ),
            )
        return GameSafePlan(
            requested_device=res.requested_device,
            resolved_device=resolved,
            device_full_name=full_name,
            core_profile="balanced",
            inference_num_threads=None,
            extra_ov_properties={},
            apply_below_normal_priority=False,
            prefer_cpu_slim=bool(prefer_cpu_slim),
            reason="NPU resident mode (28L balanced INT4; 0% 3D GPU / CPU contention)",
        )

    if dev_up.startswith("GPU"):
        return GameSafePlan(
            requested_device=res.requested_device,
            resolved_device=resolved,
            device_full_name=full_name,
            core_profile="balanced",
            inference_num_threads=None,
            extra_ov_properties={},
            apply_below_normal_priority=False,
            prefer_cpu_slim=bool(prefer_cpu_slim),
            reason="Intel GPU fallback mode (28L balanced INT4; use --prefer-cpu-slim to free iGPU)",
        )

    threads = compute_game_safe_cpu_threads(cpu_count)
    cpu_profile = "ultra-slim" if prefer_cpu_slim else "balanced"
    profile_desc = "24L ultra-slim INT4" if prefer_cpu_slim else "28L balanced INT4"
    return GameSafePlan(
        requested_device=res.requested_device,
        resolved_device=resolved,
        device_full_name=full_name,
        core_profile=cpu_profile,
        inference_num_threads=threads,
        extra_ov_properties={
            "INFERENCE_NUM_THREADS": threads,
            "PERFORMANCE_HINT": "LATENCY",
        },
        apply_below_normal_priority=True,
        prefer_cpu_slim=bool(prefer_cpu_slim),
        reason=(
            f"CPU game-safe fallback ({profile_desc}, INFERENCE_NUM_THREADS={threads}, "
            "BelowNormal process priority)"
        ),
    )


def apply_below_normal_process_priority() -> bool:
    """Lower current process scheduling priority to BelowNormal on Windows (protects game FPS)."""
    if sys.platform != "win32":
        return False
    try:
        k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = k32.GetCurrentProcess()
        ok = bool(k32.SetPriorityClass(handle, _WINDOWS_BELOW_NORMAL_PRIORITY_CLASS))
        return ok
    except Exception:
        return False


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
