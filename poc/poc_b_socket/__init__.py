"""PoC-B: Backbone-Agnostic 256d Engram Socket Grafting & Language/Persona Mod Ports.

PyTorch-dependent training/grafting helpers (`socket_hook`, `train_grafting`) are
resolved lazily via PEP 562 `__getattr__` so lightweight `requirements-runtime.txt`
environments (which intentionally omit `torch`) can import pure-runtime submodules
such as `poc_b_socket.npu_speculative_turbo` and `poc_b_socket.backbone_profiles`
without triggering `ModuleNotFoundError: No module named 'torch'`.
"""

from __future__ import annotations

import importlib
from typing import Any

from .backbone_profiles import BACKBONE_PROFILES, BackboneProfile, resolve_profile_from_config

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "EngramKernelGraft": ("socket_hook", "EngramKernelGraft"),
    "EngramNullSafeSocket": ("socket_hook", "EngramNullSafeSocket"),
    "PersonaControlVectorPort": ("socket_hook", "PersonaControlVectorPort"),
    "ZeroRecompileSidecarLoRA": ("socket_hook", "ZeroRecompileSidecarLoRA"),
    "SocketGraftTrainer": ("train_grafting", "SocketGraftTrainer"),
    "TinyEncProjector": ("train_grafting", "TinyEncProjector"),
    "ste_int8_quantize": ("train_grafting", "ste_int8_quantize"),
}

__all__ = [
    "BACKBONE_PROFILES",
    "BackboneProfile",
    "resolve_profile_from_config",
    "EngramNullSafeSocket",
    "ZeroRecompileSidecarLoRA",
    "PersonaControlVectorPort",
    "EngramKernelGraft",
    "TinyEncProjector",
    "SocketGraftTrainer",
    "ste_int8_quantize",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    module = importlib.import_module(f".{mod_name}", __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
