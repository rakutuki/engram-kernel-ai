"""engram-kernel-ai: Minimal Core ABI Reference Library (ek_core v0.1)."""

from .aimod_loader import AimodLoader, ModSecurityViolationError, ProfileConfig
from .egm_mmap import EgmCartridge, EgmMultiModBlender, build_egm_file
from .ek_compile_fast import CompileReport, HashedCharNgramEncoder256, compile_aimod_fast
from .engine_hal import (
    BackendStatus,
    EngineCapabilities,
    EngramInput256,
    IEngineBackend,
    OpenVINOEngineBackend,
    PyTorchGraftBackend,
    QuantConfig,
    StepOutput,
    TokenSpan,
)
from .slim_db import SlimHybridDB
from .span_hasher import RollingSpanHasher, extract_trailing_spans, normalize_canonical

__all__ = [
    "RollingSpanHasher",
    "normalize_canonical",
    "extract_trailing_spans",
    "EgmCartridge",
    "EgmMultiModBlender",
    "build_egm_file",
    "SlimHybridDB",
    "CompileReport",
    "HashedCharNgramEncoder256",
    "compile_aimod_fast",
    "AimodLoader",
    "ProfileConfig",
    "ModSecurityViolationError",
    "EngineCapabilities",
    "QuantConfig",
    "BackendStatus",
    "EngramInput256",
    "TokenSpan",
    "StepOutput",
    "IEngineBackend",
    "PyTorchGraftBackend",
    "OpenVINOEngineBackend",
]
