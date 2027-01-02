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
_GPU_MEM_CACHE: dict[str, tuple[float, "GpuMemoryInfo"]] = {}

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


# ---------------------------------------------------------------------------
# Stage-33: GPU VRAM Probing & Tier-Aware Profile Device Resolution
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GpuMemoryInfo:
    """Hardware memory & capability snapshot for an OpenVINO GPU device."""

    device: str
    available: bool
    full_device_name: str = ""
    device_type: str = "UNKNOWN"  # "DISCRETE" | "INTEGRATED" | "UNKNOWN"
    total_vram_bytes: int = 0
    total_vram_gb: float = 0.0
    supports_usm: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": self.device,
            "available": bool(self.available),
            "full_device_name": self.full_device_name,
            "device_type": self.device_type,
            "total_vram_bytes": int(self.total_vram_bytes),
            "total_vram_gb": round(float(self.total_vram_gb), 2),
            "supports_usm": bool(self.supports_usm),
        }


def _normalize_device_type_label(raw_val: Any) -> str:
    txt = str(raw_val or "").upper()
    if "DISCRETE" in txt:
        return "DISCRETE"
    if "INTEGRATED" in txt:
        return "INTEGRATED"
    return "UNKNOWN"


def probe_gpu_memory_info(
    device: str = "GPU",
    *,
    force_refresh: bool = False,
) -> GpuMemoryInfo:
    """Query OpenVINO GPU VRAM size, device type (DISCRETE/INTEGRATED), and USM support with TTL cache."""
    dev_key = str(device or "GPU").strip().upper()
    now = time.monotonic()
    with _PROBE_LOCK:
        cached = _GPU_MEM_CACHE.get(dev_key)
        if (not force_refresh) and cached is not None and (now - cached[0]) < _PROBE_TTL_SEC:
            return cached[1]

    info = GpuMemoryInfo(device=dev_key, available=False)
    try:
        import openvino as ov  # type: ignore[import-not-found]

        core = ov.Core()
        avail = [str(d) for d in core.available_devices]
        matched = _find_exact_or_gpu(dev_key, avail)
        if matched is not None:
            full_name = ""
            try:
                full_name = str(core.get_property(matched, "FULL_DEVICE_NAME"))
            except Exception:
                full_name = f"OpenVINO({matched})"
            total_bytes = 0
            try:
                total_bytes = int(core.get_property(matched, "GPU_DEVICE_TOTAL_MEM_SIZE"))
            except Exception:
                total_bytes = 0
            dev_type = "UNKNOWN"
            try:
                dev_type = _normalize_device_type_label(core.get_property(matched, "DEVICE_TYPE"))
            except Exception:
                dev_type = "UNKNOWN"
            supports_usm = False
            try:
                caps = core.get_property(matched, "OPTIMIZATION_CAPABILITIES")
                supports_usm = any("USM" in str(c).upper() for c in caps)
            except Exception:
                supports_usm = False
            info = GpuMemoryInfo(
                device=matched,
                available=True,
                full_device_name=full_name,
                device_type=dev_type,
                total_vram_bytes=total_bytes,
                total_vram_gb=(total_bytes / float(1024 ** 3)) if total_bytes > 0 else 0.0,
                supports_usm=supports_usm,
            )
    except Exception:
        info = GpuMemoryInfo(device=dev_key, available=False)

    with _PROBE_LOCK:
        _GPU_MEM_CACHE[dev_key] = (time.monotonic(), info)
    return info


def probe_all_gpu_memory(
    *,
    available_devices: Sequence[str] | None = None,
    gpu_mem_override: Mapping[str, GpuMemoryInfo] | None = None,
    force_refresh: bool = False,
) -> dict[str, GpuMemoryInfo]:
    """Return `device -> GpuMemoryInfo` for every detected OpenVINO GPU device."""
    if gpu_mem_override is not None:
        return {str(k): v for k, v in gpu_mem_override.items()}
    if available_devices is None:
        avail_list, _ = probe_openvino_devices(force_refresh=force_refresh)
    else:
        avail_list = [str(d).strip() for d in available_devices if str(d).strip()]
    out: dict[str, GpuMemoryInfo] = {}
    for d in avail_list:
        if d.upper().startswith("GPU"):
            out[d] = probe_gpu_memory_info(d, force_refresh=force_refresh)
    return out


def pick_best_gpu_device(
    avail: Sequence[str],
    gpu_mem_map: Mapping[str, GpuMemoryInfo] | None = None,
) -> tuple[str | None, GpuMemoryInfo | None]:
    """Select the strongest GPU device: DISCRETE preferred over INTEGRATED, then largest VRAM."""
    gpu_devs = [d for d in avail if d.upper().startswith("GPU")]
    if not gpu_devs:
        return None, None
    mem_map = dict(gpu_mem_map or {})

    def _rank(dev: str) -> tuple[int, float, int]:
        info = mem_map.get(dev) or mem_map.get(dev.upper())
        if info is None and dev.upper() == "GPU":
            info = mem_map.get("GPU.0")
        if info is None:
            return (0, 0.0, 0)
        is_discrete = 1 if info.device_type == "DISCRETE" else 0
        return (is_discrete, float(info.total_vram_gb), 1 if info.supports_usm else 0)

    best = max(gpu_devs, key=_rank)
    best_info = mem_map.get(best) or mem_map.get(best.upper())
    return best, best_info


@dataclass(frozen=True)
class ProfileDeviceResolution:
    """Tier-aware OpenVINO device resolution with VRAM budget and context bucket recommendations."""

    profile_name: str
    tier: str
    requested_device: str
    resolved_device: str
    available_devices: tuple[str, ...]
    device_full_name: str
    fallback_active: bool
    fallback_reason: str | None
    strict_device: bool
    min_vram_gb: float
    detected_vram_gb: float
    vram_sufficient: bool
    recommended_context_bucket: int
    gpu_memory: GpuMemoryInfo | None = None

    def to_device_resolution(self) -> DeviceResolution:
        return DeviceResolution(
            requested_device=self.requested_device,
            resolved_device=self.resolved_device,
            available_devices=self.available_devices,
            device_full_name=self.device_full_name,
            fallback_active=self.fallback_active,
            fallback_reason=self.fallback_reason,
            strict_device=self.strict_device,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_name": self.profile_name,
            "tier": self.tier,
            "requested_device": self.requested_device,
            "resolved_device": self.resolved_device,
            "available_devices": list(self.available_devices),
            "device_full_name": self.device_full_name,
            "fallback_active": bool(self.fallback_active),
            "fallback_reason": self.fallback_reason,
            "strict_device": bool(self.strict_device),
            "min_vram_gb": float(self.min_vram_gb),
            "detected_vram_gb": round(float(self.detected_vram_gb), 2),
            "vram_sufficient": bool(self.vram_sufficient),
            "recommended_context_bucket": int(self.recommended_context_bucket),
            "gpu_memory": self.gpu_memory.to_dict() if self.gpu_memory is not None else None,
        }


def resolve_device_for_profile(
    profile_spec: Any,
    requested_device: str = "auto",
    *,
    strict_device: bool = False,
    available_devices: Sequence[str] | None = None,
    device_names: Mapping[str, str] | None = None,
    gpu_mem_override: Mapping[str, GpuMemoryInfo] | None = None,
    force_refresh: bool = False,
) -> ProfileDeviceResolution:
    """Resolve OpenVINO device honoring `CoreProfileSpec` tier, allowed devices, and VRAM floor.

    - Tier-S (`tier == "S"`): Delegates 100% identically to `resolve_openvino_device()` (`NPU -> GPU -> CPU`).
    - Tier-M (`tier == "M"`): Prefers strongest GPU (`DISCRETE` > `INTEGRATED`, largest VRAM) -> `CPU`,
      never auto-assigning a 4B-8B model onto NPU fixed 4K buckets, and checks `min_vram_gb`.
    """
    profile_name = str(getattr(profile_spec, "profile_name", "custom"))
    tier = str(getattr(profile_spec, "tier", "S")).upper()
    allowed_devices = tuple(str(d).upper() for d in getattr(profile_spec, "allowed_devices", ("NPU", "GPU", "CPU")))
    min_vram_gb = float(getattr(profile_spec, "min_vram_gb", 0.0))
    max_ctx = int(getattr(profile_spec, "max_context_tokens", 4096))

    # Tier-S: 100% backward-compatible path
    if tier == "S":
        base = resolve_openvino_device(
            requested_device,
            strict_device=strict_device,
            available_devices=available_devices,
            device_names=device_names,
            force_refresh=force_refresh,
        )
        gpu_info = None
        if base.resolved_device.upper().startswith("GPU"):
            gmap = probe_all_gpu_memory(
                available_devices=base.available_devices,
                gpu_mem_override=gpu_mem_override,
                force_refresh=force_refresh,
            )
            gpu_info = gmap.get(base.resolved_device) or gmap.get("GPU")
        return ProfileDeviceResolution(
            profile_name=profile_name,
            tier=tier,
            requested_device=base.requested_device,
            resolved_device=base.resolved_device,
            available_devices=base.available_devices,
            device_full_name=base.device_full_name,
            fallback_active=base.fallback_active,
            fallback_reason=base.fallback_reason,
            strict_device=base.strict_device,
            min_vram_gb=min_vram_gb,
            detected_vram_gb=gpu_info.total_vram_gb if gpu_info is not None else 0.0,
            vram_sufficient=True,
            recommended_context_bucket=max_ctx,
            gpu_memory=gpu_info,
        )

    # Tier-M / Tier-L path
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

    gpu_mem_map = probe_all_gpu_memory(
        available_devices=avail_list,
        gpu_mem_override=gpu_mem_override,
        force_refresh=force_refresh,
    )

    def _full_name(dev: str, info: GpuMemoryInfo | None = None) -> str:
        if info is not None and info.full_device_name:
            return info.full_device_name
        if dev in name_map:
            return name_map[dev]
        for k, v in name_map.items():
            if k.upper() == dev.upper():
                return v
        return f"OpenVINO({dev})"

    def _gpu_ctx_bucket(vram_gb: float) -> int:
        if vram_gb > 0.0 and vram_gb < (min_vram_gb + 2.0):
            return min(max_ctx, 8192)
        return max_ctx

    # Guard: Explicit NPU request on Tier-M where NPU is disallowed
    if req_norm.startswith("NPU") and ("NPU" not in allowed_devices):
        msg = (
            f"Tier-{tier} profile '{profile_name}' requires one of {list(allowed_devices)}; "
            "NPU fixed 4K bucket is not supported for 4B-8B models."
        )
        if strict_device:
            raise RuntimeError(msg)
        best_gpu, best_info = pick_best_gpu_device(avail_list, gpu_mem_map)
        if best_gpu is not None:
            vram = best_info.total_vram_gb if best_info is not None else 0.0
            vram_ok = (vram <= 0.0) or (vram >= min_vram_gb)
            if vram_ok:
                return ProfileDeviceResolution(
                    profile_name=profile_name,
                    tier=tier,
                    requested_device=req_norm,
                    resolved_device=best_gpu,
                    available_devices=tuple(avail_list),
                    device_full_name=_full_name(best_gpu, best_info),
                    fallback_active=True,
                    fallback_reason=f"{msg} Auto-selected {best_gpu}.",
                    strict_device=False,
                    min_vram_gb=min_vram_gb,
                    detected_vram_gb=vram,
                    vram_sufficient=True,
                    recommended_context_bucket=_gpu_ctx_bucket(vram),
                    gpu_memory=best_info,
                )
        cpu_dev = _find_exact_or_gpu("CPU", avail_list) or "CPU"
        return ProfileDeviceResolution(
            profile_name=profile_name,
            tier=tier,
            requested_device=req_norm,
            resolved_device=cpu_dev,
            available_devices=tuple(avail_list),
            device_full_name=_full_name(cpu_dev),
            fallback_active=True,
            fallback_reason=f"{msg} Auto-selected {cpu_dev}.",
            strict_device=False,
            min_vram_gb=min_vram_gb,
            detected_vram_gb=0.0,
            vram_sufficient=False,
            recommended_context_bucket=min(max_ctx, 4096),
            gpu_memory=None,
        )

    # Auto selection for Tier-M: strongest GPU (DISCRETE > INTEGRATED, VRAM >= min_vram_gb) -> CPU
    if req_norm == "auto":
        best_gpu, best_info = pick_best_gpu_device(avail_list, gpu_mem_map)
        if best_gpu is not None:
            vram = best_info.total_vram_gb if best_info is not None else 0.0
            # Unknown VRAM (0.0 on stub/unreported drivers) is allowed with warning-free compatibility;
            # explicitly reported VRAM below min_vram_gb degrades safely to CPU.
            vram_known_insufficient = (best_info is not None and best_info.total_vram_bytes > 0 and vram < min_vram_gb)
            if not vram_known_insufficient:
                return ProfileDeviceResolution(
                    profile_name=profile_name,
                    tier=tier,
                    requested_device="auto",
                    resolved_device=best_gpu,
                    available_devices=tuple(avail_list),
                    device_full_name=_full_name(best_gpu, best_info),
                    fallback_active=False,
                    fallback_reason=None,
                    strict_device=bool(strict_device),
                    min_vram_gb=min_vram_gb,
                    detected_vram_gb=vram,
                    vram_sufficient=True,
                    recommended_context_bucket=_gpu_ctx_bucket(vram),
                    gpu_memory=best_info,
                )
            cpu_dev = _find_exact_or_gpu("CPU", avail_list) or "CPU"
            return ProfileDeviceResolution(
                profile_name=profile_name,
                tier=tier,
                requested_device="auto",
                resolved_device=cpu_dev,
                available_devices=tuple(avail_list),
                device_full_name=_full_name(cpu_dev),
                fallback_active=True,
                fallback_reason=(
                    f"GPU '{best_gpu}' VRAM ({vram:.2f} GB) is below Tier-{tier} minimum "
                    f"({min_vram_gb:.1f} GB) for '{profile_name}'; auto-selected {cpu_dev}"
                ),
                strict_device=bool(strict_device),
                min_vram_gb=min_vram_gb,
                detected_vram_gb=vram,
                vram_sufficient=False,
                recommended_context_bucket=min(max_ctx, 4096),
                gpu_memory=best_info,
            )

        cpu_dev = _find_exact_or_gpu("CPU", avail_list) or "CPU"
        return ProfileDeviceResolution(
            profile_name=profile_name,
            tier=tier,
            requested_device="auto",
            resolved_device=cpu_dev,
            available_devices=tuple(avail_list),
            device_full_name=_full_name(cpu_dev),
            fallback_active=True,
            fallback_reason=f"No OpenVINO GPU detected for Tier-{tier} profile '{profile_name}'; auto-selected {cpu_dev}",
            strict_device=bool(strict_device),
            min_vram_gb=min_vram_gb,
            detected_vram_gb=0.0,
            vram_sufficient=False,
            recommended_context_bucket=min(max_ctx, 4096),
            gpu_memory=None,
        )

    # Explicit GPU / GPU.x request
    if req_norm.startswith("GPU"):
        matched_gpu = _find_exact_or_gpu(req_norm, avail_list)
        if matched_gpu is None:
            if strict_device:
                avail_str = ", ".join(avail_list) if avail_list else "none"
                raise RuntimeError(
                    f"Requested OpenVINO GPU '{req_norm}' for Tier-{tier} profile '{profile_name}' "
                    f"is unavailable (available_devices=[{avail_str}])."
                )
            cpu_dev = _find_exact_or_gpu("CPU", avail_list) or "CPU"
            return ProfileDeviceResolution(
                profile_name=profile_name,
                tier=tier,
                requested_device=req_norm,
                resolved_device=cpu_dev,
                available_devices=tuple(avail_list),
                device_full_name=_full_name(cpu_dev),
                fallback_active=True,
                fallback_reason=f"Requested {req_norm} unavailable for '{profile_name}'; auto-selected {cpu_dev}",
                strict_device=False,
                min_vram_gb=min_vram_gb,
                detected_vram_gb=0.0,
                vram_sufficient=False,
                recommended_context_bucket=min(max_ctx, 4096),
                gpu_memory=None,
            )

        # If generic "GPU" was requested and multiple GPUs exist, pick the strongest one
        if req_norm == "GPU":
            best_gpu, ginfo = pick_best_gpu_device(avail_list, gpu_mem_map)
            if best_gpu is not None:
                matched_gpu = best_gpu
        else:
            ginfo = gpu_mem_map.get(matched_gpu) or gpu_mem_map.get(matched_gpu.upper())

        vram = ginfo.total_vram_gb if ginfo is not None else 0.0
        vram_known_insufficient = (ginfo is not None and ginfo.total_vram_bytes > 0 and vram < min_vram_gb)
        if vram_known_insufficient:
            reason = (
                f"GPU '{matched_gpu}' VRAM ({vram:.2f} GB) is below minimum {min_vram_gb:.1f} GB "
                f"for Tier-{tier} profile '{profile_name}'"
            )
            if strict_device:
                raise RuntimeError(reason)
            cpu_dev = _find_exact_or_gpu("CPU", avail_list) or "CPU"
            return ProfileDeviceResolution(
                profile_name=profile_name,
                tier=tier,
                requested_device=req_norm,
                resolved_device=cpu_dev,
                available_devices=tuple(avail_list),
                device_full_name=_full_name(cpu_dev),
                fallback_active=True,
                fallback_reason=f"{reason}; auto-selected {cpu_dev}",
                strict_device=False,
                min_vram_gb=min_vram_gb,
                detected_vram_gb=vram,
                vram_sufficient=False,
                recommended_context_bucket=min(max_ctx, 4096),
                gpu_memory=ginfo,
            )
        return ProfileDeviceResolution(
            profile_name=profile_name,
            tier=tier,
            requested_device=req_norm,
            resolved_device=matched_gpu,
            available_devices=tuple(avail_list),
            device_full_name=_full_name(matched_gpu, ginfo),
            fallback_active=False,
            fallback_reason=None,
            strict_device=bool(strict_device),
            min_vram_gb=min_vram_gb,
            detected_vram_gb=vram,
            vram_sufficient=True,
            recommended_context_bucket=_gpu_ctx_bucket(vram),
            gpu_memory=ginfo,
        )

    # Explicit CPU (or other allowed device)
    base = resolve_openvino_device(
        req_norm,
        strict_device=strict_device,
        available_devices=avail_list,
        device_names=name_map,
        force_refresh=force_refresh,
    )
    return ProfileDeviceResolution(
        profile_name=profile_name,
        tier=tier,
        requested_device=base.requested_device,
        resolved_device=base.resolved_device,
        available_devices=base.available_devices,
        device_full_name=base.device_full_name,
        fallback_active=base.fallback_active,
        fallback_reason=base.fallback_reason,
        strict_device=base.strict_device,
        min_vram_gb=min_vram_gb,
        detected_vram_gb=0.0,
        vram_sufficient=True,
        recommended_context_bucket=min(max_ctx, 4096) if base.resolved_device.upper() == "CPU" else max_ctx,
        gpu_memory=None,
    )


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
