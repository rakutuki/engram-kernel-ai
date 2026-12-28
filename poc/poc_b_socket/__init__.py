"""PoC-B: Backbone-Agnostic 256d Engram Socket Grafting & Language/Persona Mod Ports."""

from .backbone_profiles import BACKBONE_PROFILES, BackboneProfile, resolve_profile_from_config
from .socket_hook import (
    EngramKernelGraft,
    EngramNullSafeSocket,
    PersonaControlVectorPort,
    ZeroRecompileSidecarLoRA,
)
from .train_grafting import SocketGraftTrainer, TinyEncProjector, ste_int8_quantize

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
