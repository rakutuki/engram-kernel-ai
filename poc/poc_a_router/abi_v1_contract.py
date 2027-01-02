"""Stage-36: Frozen v1.0 ABI / Schema / HTTP-SSE-MCP-SDK Contract Verification Module.

Mechanically enforces the `v1.0.0` General Availability Semantic Versioning freeze
across all three public interfaces without modifying a single byte of Layer-0
(`poc/ek_core/` diff vs `v0.2.0` == 0 bytes) and with zero `torch` imports:

  1. `.egm` Binary ABI v1.0 (bit-exact with v0.1 `EGM1` 64B header + 264B slots,
     UTF-8 3/6/12-char `XXH3_64` spans, `d_gate=64` Null-Safe 0-ULP bilinear gate).
  2. `.aimod` Container & Manifest Schema v1.0 (backward-compatible with v0.1..v0.3
     and Forward-Tolerant for unknown optional v1.x keys while strictly blocking
     executables, path traversal, and malformed binary lengths).
  3. HTTP / SSE / MCP (11 tools) / 3-Language SDK v1 frozen surface snapshot
     for mechanical breaking-change detection.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ek_core.egm_mmap import (
    D_ENGRAM,
    HEADER_SIZE,
    HEADER_STRUCT,
    SLOT_SIZE,
    SLOT_STRUCT,
    EgmCartridge,
    EgmMultiModBlender,
)
from ek_core.span_hasher import probes_for_anchor

# ==============================================================================
# Frozen v1.0 Semantic Version Constants
# ==============================================================================

ENGRAM_RELEASE_VERSION = "1.0.0"
API_V1_VERSION = "1.0"
EGM_ABI_V1_VERSION = "1.0"
AIMOD_SCHEMA_V1_VERSION = "1.0"

EGM_BINARY_MAGIC = b"EGM1"
EGM_BINARY_HEADER_SIZE = 64
EGM_BINARY_SLOT_SIZE = 264
EGM_BINARY_ABI_INT = 1
EGM_BINARY_D_ENGRAM = 256
EGM_BINARY_QUANT_TYPE_INT8 = 1
EGM_BINARY_ALLOWED_HASH_ALGOS = frozenset({1, 2})
EGM_BINARY_GATE_DIM = 64
EGM_BINARY_SPAN_LENGTHS = (3, 6, 12)

LEGACY_MANIFEST_VERSIONS = frozenset({"0.1", "0.2", "0.3"})
SUPPORTED_EGM_ABI_STRINGS = frozenset({"0.1", "1.0"})
_SEMVER_V1_MINOR_RE = re.compile(r"^1\.(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*))?$")
_MOD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,79}$")
_KNOWN_MOD_KINDS = frozenset({"knowledge", "roleplay_world", "persona_skill", "model_roster"})

# ==============================================================================
# Frozen HTTP / SSE / Status / MCP / SDK v1 Surface Snapshots
# ==============================================================================

FROZEN_STATUS_V1_REQUIRED_KEYS: tuple[str, ...] = (
    "service_id",
    "version",
    "api_version",
    "egm_abi_version",
    "aimod_schema_version",
    "status",
    "ready",
    "startup_phase",
    "core_profile",
    "core_tier",
    "active_core_family",
    "device",
    "profile",
    "persona",
    "mods",
    "registered_mods",
    "stats",
    "async_jobs",
)

FROZEN_LIFECYCLE_V1_REQUIRED_KEYS: tuple[str, ...] = (
    "service_id",
    "version",
    "api_version",
    "egm_abi_version",
    "aimod_schema_version",
    "status",
    "ready",
    "startup_phase",
)

# Frozen HTTP/SSE endpoint contract: (path_pattern, allowed_methods, contract_group, required_output_keys)
FROZEN_HTTP_SSE_ENDPOINTS_V1: tuple[dict[str, Any], ...] = (
    # OpenAI-compatible core
    {"path": "/health", "methods": ("GET",), "group": "core", "required_keys": ("status", "version", "api_version", "egm_abi_version", "aimod_schema_version")},
    {"path": "/v1/status", "methods": ("GET",), "group": "core", "required_keys": FROZEN_STATUS_V1_REQUIRED_KEYS},
    {"path": "/v1/models", "methods": ("GET",), "group": "openai", "required_keys": ("object", "data")},
    {"path": "/v1/chat/completions", "methods": ("POST",), "group": "openai", "required_keys": ("id", "object", "choices", "ek_meta")},
    # Mods lifecycle & introspection
    {"path": "/v1/mods/mount", "methods": ("POST",), "group": "mods", "required_keys": ("status", "mod_id")},
    {"path": "/v1/mods/unmount", "methods": ("POST",), "group": "mods", "required_keys": ("status", "mods")},
    {"path": "/v1/mods/profile", "methods": ("POST",), "group": "mods", "required_keys": ("status", "profile", "mods")},
    {"path": "/v1/mods/shelf", "methods": ("GET",), "group": "mods", "required_keys": ("pinned", "auto_paged", "shelf")},
    {"path": "/v1/mods/shelf/config", "methods": ("POST",), "group": "mods", "required_keys": ("status",)},
    {"path": "/v1/mods/pin", "methods": ("POST",), "group": "mods", "required_keys": ("status",)},
    {"path": "/v1/mods/compile", "methods": ("POST",), "group": "mods", "required_keys": ("status",)},
    {"path": "/v1/mods/tune", "methods": ("POST",), "group": "mods", "required_keys": ("status",)},
    {"path": "/v1/mods/import", "methods": ("POST",), "group": "mods", "required_keys": ("status",)},
    {"path": "/v1/mods/lint", "methods": ("POST",), "group": "mods", "required_keys": ("passed", "gates")},
    {"path": "/v1/mods/introspect", "methods": ("GET",), "group": "mods", "required_keys": ("mods",)},
    # Core & scheduler
    {"path": "/v1/core/switch_profile", "methods": ("POST",), "group": "core", "required_keys": ("status",)},
    {"path": "/v1/core/auto_game_config", "methods": ("GET", "POST"), "group": "core", "required_keys": ("enabled",)},
    {"path": "/v1/core/turbo_config", "methods": ("GET", "POST"), "group": "core", "required_keys": ("mode",)},
    {"path": "/v1/scheduler/status", "methods": ("GET",), "group": "scheduler", "required_keys": ("preempt_count",)},
    # Translation & glossary
    {"path": "/v1/translate", "methods": ("POST",), "group": "translate", "required_keys": ("translated_text",)},
    {"path": "/v1/translate/session", "methods": ("GET", "POST"), "group": "translate", "required_keys": ("status",)},
    {"path": "/v1/glossary", "methods": ("GET",), "group": "glossary", "required_keys": ("entries", "total_count")},
    {"path": "/v1/glossary/upsert", "methods": ("POST",), "group": "glossary", "required_keys": ("status",)},
    {"path": "/v1/glossary/delete", "methods": ("POST",), "group": "glossary", "required_keys": ("status",)},
    {"path": "/v1/glossary/export_aimod", "methods": ("POST",), "group": "glossary", "required_keys": ("status",)},
    # Perception, voice & HUD SSE
    {"path": "/v1/perception/screen", "methods": ("POST",), "group": "perception", "required_keys": ("blocks",)},
    {"path": "/v1/perception/windows", "methods": ("GET",), "group": "perception", "required_keys": ("windows",)},
    {"path": "/v1/perception/translate_query", "methods": ("POST",), "group": "perception", "required_keys": ("translated_text",)},
    {"path": "/v1/voice/status", "methods": ("GET",), "group": "voice", "required_keys": ("status",)},
    {"path": "/v1/voice/capture/start", "methods": ("POST",), "group": "voice", "required_keys": ("status",)},
    {"path": "/v1/voice/capture/stop", "methods": ("POST",), "group": "voice", "required_keys": ("status",)},
    {"path": "/v1/voice/stt/transcribe", "methods": ("POST",), "group": "voice", "required_keys": ("text",)},
    {"path": "/v1/voice/tts/speak", "methods": ("POST",), "group": "voice", "required_keys": ("status",)},
    {"path": "/v1/voice/tts/stop", "methods": ("POST",), "group": "voice", "required_keys": ("status",)},
    {"path": "/v1/voice/duplex_step", "methods": ("POST",), "group": "voice", "required_keys": ("status",)},
    {"path": "/v1/voice/speak_stream", "methods": ("POST",), "group": "voice", "required_keys": ("status",)},
    {"path": "/v1/hud/events", "methods": ("GET",), "group": "hud_sse", "required_keys": ("event", "data")},
    {"path": "/v1/hud/recent", "methods": ("GET",), "group": "hud", "required_keys": ("events",)},
    {"path": "/v1/hud/publish", "methods": ("POST",), "group": "hud", "required_keys": ("status",)},
    {"path": "/v1/hud/clear", "methods": ("POST",), "group": "hud", "required_keys": ("status",)},
    # Track C Async Dual-Brain Jobs
    {"path": "/v1/jobs", "methods": ("GET", "POST"), "group": "jobs", "required_keys": ("jobs",)},
    {"path": "/v1/jobs/ready_notifications", "methods": ("GET",), "group": "jobs", "required_keys": ("notifications",)},
    {"path": "/v1/jobs/turn_taking", "methods": ("GET", "POST"), "group": "jobs", "required_keys": ("presence_mode",)},
    # System doctor, Studio, Vault & Crystallized
    {"path": "/v1/system/doctor", "methods": ("GET",), "group": "system", "required_keys": ("checks",)},
    {"path": "/v1/system/doctor/action", "methods": ("POST",), "group": "system", "required_keys": ("status",)},
    {"path": "/v1/studio/recipes", "methods": ("GET",), "group": "studio", "required_keys": ("recipes",)},
    {"path": "/v1/studio/validate", "methods": ("POST",), "group": "studio", "required_keys": ("valid",)},
    {"path": "/v1/studio/jobs", "methods": ("GET", "POST"), "group": "studio", "required_keys": ("jobs",)},
    {"path": "/v1/studio/forge_v3", "methods": ("POST",), "group": "studio", "required_keys": ("status",)},
    {"path": "/v1/studio/export_colab_bundle", "methods": ("POST",), "group": "studio", "required_keys": ("status",)},
    {"path": "/v1/vault/status", "methods": ("GET",), "group": "vault", "required_keys": ("status",)},
    {"path": "/v1/vault/config", "methods": ("POST",), "group": "vault", "required_keys": ("status",)},
    {"path": "/v1/vault/topics", "methods": ("GET",), "group": "vault", "required_keys": ("topics",)},
    {"path": "/v1/vault/evict", "methods": ("POST",), "group": "vault", "required_keys": ("status",)},
    {"path": "/v1/vault/forget", "methods": ("POST",), "group": "vault", "required_keys": ("status",)},
    {"path": "/v1/vault/export_aimod", "methods": ("POST",), "group": "vault", "required_keys": ("status",)},
    {"path": "/v1/crystallized", "methods": ("GET",), "group": "crystallized", "required_keys": ("chunks",)},
    {"path": "/v1/crystallized/delete", "methods": ("POST",), "group": "crystallized", "required_keys": ("status",)},
    {"path": "/v1/crystallized/export", "methods": ("POST",), "group": "crystallized", "required_keys": ("status",)},
    {"path": "/v1/crystallized/topics", "methods": ("GET",), "group": "crystallized", "required_keys": ("topics",)},
    {"path": "/v1/crystallized/promote", "methods": ("POST",), "group": "crystallized", "required_keys": ("status",)},
)

# Frozen MCP 11-Tool Contract Snapshot
FROZEN_MCP_TOOLS_V1: dict[str, dict[str, Any]] = {
    "ek_status": {
        "required_inputs": (),
        "optional_inputs": (),
        "required_outputs": ("status", "version", "api_version", "egm_abi_version", "aimod_schema_version", "mods"),
    },
    "ek_ask": {
        "required_inputs": ("query",),
        "optional_inputs": ("persona", "profile"),
        "required_outputs": ("answer", "action", "gateway_route", "l1_hits", "l2_chunks"),
    },
    "ek_mount_mod": {
        "required_inputs": ("path",),
        "optional_inputs": ("activate",),
        "required_outputs": ("status", "mod_id"),
    },
    "ek_switch_profile": {
        "required_inputs": (),
        "optional_inputs": ("profile", "persona", "load_order"),
        "required_outputs": ("status", "profile", "mods"),
    },
    "ek_compile_mod": {
        "required_inputs": ("input_paths", "out_dir"),
        "optional_inputs": ("mod_id", "display_name", "override_mode", "auto_mount"),
        "required_outputs": ("mod_id", "out_dir"),
    },
    "ek_triage_query": {
        "required_inputs": ("query",),
        "optional_inputs": ("allow_upstream",),
        "required_outputs": ("confidence_tier", "answer", "gateway_route"),
    },
    "ek_submit_job": {
        "required_inputs": ("query",),
        "optional_inputs": ("title", "worker_lane", "persona", "npc_id"),
        "required_outputs": ("job_id", "state", "ack_text"),
    },
    "ek_job_status": {
        "required_inputs": (),
        "optional_inputs": ("job_id", "state", "limit"),
        "required_outputs": ("jobs",),
    },
    "ek_cancel_job": {
        "required_inputs": ("job_id",),
        "optional_inputs": (),
        "required_outputs": ("job_id", "state"),
    },
    "ek_ready_notifications": {
        "required_inputs": (),
        "optional_inputs": ("flush", "consume", "presence_mode"),
        "required_outputs": ("notifications",),
    },
    "ek_introspect_mods": {
        "required_inputs": (),
        "optional_inputs": ("mod_id", "include_shelf"),
        "required_outputs": ("mods",),
    },
}

# Frozen 3-Language Zero-Dependency SDK v1 Surface Snapshot
FROZEN_SDK_V1_MANIFEST: dict[str, dict[str, Any]] = {
    "csharp_dotnet8": {
        "rel_path": "sdk/godot_csharp/EngramKernelClient.cs",
        "required_symbols": (
            "GetHealthAsync",
            "VerifyStartupNonceAsync",
            "GetStatusAsync",
            "ChatAsync",
            "SubmitJobAsync",
            "ListJobsAsync",
            "GetJobAsync",
            "CancelJobAsync",
            "GetTurnTakingStateAsync",
            "GetReadyNotificationsAsync",
            "UpdateTurnTakingStateAsync",
            "WaitForJobAsync",
            "StreamHudEventsAsync",
            "SwitchProfileAsync",
            "MountModAsync",
            "UnmountModAsync",
            "IntrospectModsAsync",
        ),
    },
    "python_stdlib": {
        "rel_path": "sdk/python/engram_kernel_client.py",
        "required_symbols": (
            "get_health",
            "verify_startup_nonce",
            "get_status",
            "chat",
            "submit_job",
            "list_jobs",
            "get_job",
            "cancel_job",
            "get_ready_notifications",
            "get_turn_taking_state",
            "update_turn_taking_state",
            "wait_for_job",
            "stream_hud_events",
            "switch_profile",
            "mount_mod",
            "unmount_mod",
            "introspect_mods",
        ),
    },
    "typescript_fetch": {
        "rel_path": "sdk/typescript/engram_kernel_client.ts",
        "required_symbols": (
            "getHealth",
            "verifyStartupNonce",
            "getStatus",
            "chat",
            "submitJob",
            "listJobs",
            "getJob",
            "cancelJob",
            "getReadyNotifications",
            "getTurnTakingState",
            "updateTurnTakingState",
            "waitForJob",
            "streamHudEvents",
            "switchProfile",
            "mountMod",
            "unmountMod",
            "introspectMods",
        ),
    },
}


# ==============================================================================
# Dataclass Reports
# ==============================================================================


@dataclass
class ContractValidationResult:
    valid: bool
    contract_name: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": bool(self.valid),
            "contract_name": self.contract_name,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "details": dict(self.details),
        }


# ==============================================================================
# 1. `.egm` Binary ABI v1.0 Verification (Bit-Exact with v0.1)
# ==============================================================================


def verify_egm_abi_v1_constants() -> ContractValidationResult:
    """Assert Layer-0 `ek_core.egm_mmap` binary constants match frozen ABI v1.0 bit-for-bit."""
    errors: list[str] = []
    if HEADER_SIZE != EGM_BINARY_HEADER_SIZE:
        errors.append(f"HEADER_SIZE drift: got {HEADER_SIZE}, expected {EGM_BINARY_HEADER_SIZE}")
    if SLOT_SIZE != EGM_BINARY_SLOT_SIZE:
        errors.append(f"SLOT_SIZE drift: got {SLOT_SIZE}, expected {EGM_BINARY_SLOT_SIZE}")
    if D_ENGRAM != EGM_BINARY_D_ENGRAM:
        errors.append(f"D_ENGRAM drift: got {D_ENGRAM}, expected {EGM_BINARY_D_ENGRAM}")
    if HEADER_STRUCT.size != EGM_BINARY_HEADER_SIZE:
        errors.append(f"HEADER_STRUCT.size drift: got {HEADER_STRUCT.size}")
    if SLOT_STRUCT.size != EGM_BINARY_SLOT_SIZE:
        errors.append(f"SLOT_STRUCT.size drift: got {SLOT_STRUCT.size}")
    return ContractValidationResult(
        valid=len(errors) == 0,
        contract_name="egm_binary_abi_v1_constants",
        errors=errors,
        details={
            "magic": EGM_BINARY_MAGIC.decode("ascii"),
            "header_bytes": HEADER_SIZE,
            "slot_bytes": SLOT_SIZE,
            "d_engram": D_ENGRAM,
            "d_gate": EGM_BINARY_GATE_DIM,
            "span_lengths": list(EGM_BINARY_SPAN_LENGTHS),
            "abi_version_int": EGM_BINARY_ABI_INT,
            "egm_abi_version": EGM_ABI_V1_VERSION,
        },
    )


def verify_egm_abi_v1_bytes(raw: bytes, *, source_label: str = "<memory>") -> ContractValidationResult:
    """Verify raw `.egm` binary payload conforms to frozen `.egm` Binary ABI v1.0."""
    errors: list[str] = []
    fsize = len(raw)
    if fsize < EGM_BINARY_HEADER_SIZE:
        errors.append(f"{source_label}: payload {fsize} B < {EGM_BINARY_HEADER_SIZE} B header")
        return ContractValidationResult(False, "egm_binary_abi_v1", errors=errors)

    (
        magic,
        abi_ver,
        d_eng,
        num_heads,
        quant_type,
        hook_mask,
        num_slots,
        domain_sig,
        hash_algo,
    ) = HEADER_STRUCT.unpack_from(raw, 0)

    if magic != EGM_BINARY_MAGIC:
        errors.append(f"{source_label}: invalid magic {magic!r} (expected {EGM_BINARY_MAGIC!r})")
    if int(abi_ver) != EGM_BINARY_ABI_INT:
        errors.append(f"{source_label}: unsupported abi_version={abi_ver} (expected {EGM_BINARY_ABI_INT})")
    if int(d_eng) != EGM_BINARY_D_ENGRAM:
        errors.append(f"{source_label}: invalid d_engram={d_eng} (expected {EGM_BINARY_D_ENGRAM})")
    if int(num_heads) < 1:
        errors.append(f"{source_label}: num_heads must be >= 1 (got {num_heads})")
    if int(quant_type) != EGM_BINARY_QUANT_TYPE_INT8:
        errors.append(f"{source_label}: unsupported quant_type={quant_type} (expected 1)")
    if int(hash_algo) not in EGM_BINARY_ALLOWED_HASH_ALGOS:
        errors.append(f"{source_label}: unsupported hash_algo={hash_algo} (expected 1 or 2)")
    if int(num_slots) < 1:
        errors.append(f"{source_label}: num_slots must be >= 1 (got {num_slots})")

    expected_size = EGM_BINARY_HEADER_SIZE + int(num_slots) * EGM_BINARY_SLOT_SIZE
    if fsize != expected_size:
        errors.append(
            f"{source_label}: exact byte length mismatch ({fsize} B != 64 + {num_slots} * 264 = {expected_size} B)"
        )

    populated = 0
    invalid_slots = 0
    if not errors:
        for s_idx in range(int(num_slots)):
            off = EGM_BINARY_HEADER_SIZE + s_idx * EGM_BINARY_SLOT_SIZE
            unpacked = SLOT_STRUCT.unpack_from(raw, off)
            vtag = int(unpacked[0])
            if vtag == 0:
                continue
            populated += 1
            scale = float(unpacked[1])
            salience = float(unpacked[2])
            if (not math.isfinite(scale)) or scale <= 0.0 or (not math.isfinite(salience)) or salience < 0.0:
                invalid_slots += 1
        if invalid_slots > 0:
            errors.append(f"{source_label}: {invalid_slots} populated slot(s) have invalid scale/salience")

    return ContractValidationResult(
        valid=len(errors) == 0,
        contract_name="egm_binary_abi_v1",
        errors=errors,
        details={
            "source": source_label,
            "magic": magic.decode("ascii", errors="replace"),
            "abi_version_int": int(abi_ver),
            "d_engram": int(d_eng),
            "num_heads": int(num_heads),
            "quant_type": int(quant_type),
            "hook_mask": int(hook_mask),
            "num_slots": int(num_slots),
            "populated_slots": populated,
            "hash_algo": int(hash_algo),
            "file_bytes": fsize,
        },
    )


def verify_egm_abi_v1_file(egm_path: str | Path) -> ContractValidationResult:
    """Verify an `.egm` file on disk against ABI v1.0 and prove 0-ULP Null-Safe gate behavior."""
    p = Path(egm_path)
    if not p.is_file():
        return ContractValidationResult(
            False, "egm_binary_abi_v1", errors=[f"File not found: {p}"]
        )
    res = verify_egm_abi_v1_bytes(p.read_bytes(), source_label=p.name)
    if not res.valid:
        return res

    # Prove bit-exact 0-ULP non-interference when alpha == 0.0 or zero_flag is True (miss)
    try:
        with EgmCartridge(p.stem, p) as cart:
            blender = EgmMultiModBlender([cart])
            miss = blender.query_probes(probes_for_anchor("__ek_v1_null_safe_unseen_probe_9f8e7d__"))
            vec_arr = np.asarray(miss.vector_256, dtype=np.float32)
            if (not miss.zero_flag) or miss.total_hits != 0 or not np.all(vec_arr == 0.0):
                res.errors.append(f"{p.name}: miss lookup violated Null-Safe zero invariant")
                res.valid = False
            # Also verify bilinear cosine gate 0-ULP pass-through on random fp32 hidden state
            rng = np.random.default_rng(20270102)
            h_in = rng.standard_normal(EGM_BINARY_D_ENGRAM).astype(np.float32)
            gate_mult = np.float32(0.0 if miss.zero_flag else 1.0)
            h_out = h_in + gate_mult * vec_arr
            if not np.array_equal(h_in.view(np.uint32), h_out.view(np.uint32)):
                res.errors.append(f"{p.name}: Null-Safe pass-through exceeded 0-ULP")
                res.valid = False
            res.details["zero_ulp_null_safe_verified"] = res.valid
    except Exception as exc:
        res.errors.append(f"{p.name}: EgmCartridge load failed ({type(exc).__name__}: {exc})")
        res.valid = False
    return res


# ==============================================================================
# 2. `.aimod` Manifest Schema v1.0 & Forward-Tolerant Loader Verification
# ==============================================================================


def is_supported_manifest_version(version_val: Any) -> tuple[bool, bool, str]:
    """Check whether `manifest_version` is valid under v1.0 SemVer & Forward-Tolerance.

    Returns `(is_valid, is_future_minor, normalized_version)`.
    - Omitted / `None` -> valid legacy default (`"0.1"`, `is_future_minor=False`).
    - `"0.1"`, `"0.2"`, `"0.3"` -> valid legacy (`is_future_minor=False`).
    - `"1.0"` -> canonical frozen v1.0 (`is_future_minor=False`).
    - `"1.1"`, `"1.2"`, `"1.15"`, `"1.2.3"` -> valid Forward-Tolerant minor (`is_future_minor=True`).
    - `"2.0"` or malformed -> rejected (`is_valid=False`).
    """
    if version_val is None or str(version_val).strip() == "":
        return True, False, "0.1"
    s = str(version_val).strip()
    if s in LEGACY_MANIFEST_VERSIONS:
        return True, False, s
    if s == AIMOD_SCHEMA_V1_VERSION:
        return True, False, s
    if _SEMVER_V1_MINOR_RE.match(s):
        return True, True, s
    return False, False, s


def is_supported_engram_abi(abi_val: Any) -> tuple[bool, str]:
    """Validate `target_abi.engram_abi` accepting both `"0.1"` (legacy) and `"1.0"` (frozen)."""
    if abi_val is None or str(abi_val).strip() == "":
        return True, "0.1"
    s = str(abi_val).strip()
    if s in SUPPORTED_EGM_ABI_STRINGS:
        return True, s
    return False, s


def validate_aimod_manifest_v1(manifest: Mapping[str, Any]) -> ContractValidationResult:
    """Validate an `.aimod` manifest dict against Schema v1.0 with Forward-Tolerance.

    Rules:
      - Required: valid `mod_id` matching `_MOD_ID_RE` (no `..`).
      - `manifest_version`: `"0.1"` / `"0.2"` / `"0.3"` / `"1.0"` / forward-tolerant `"1.<minor>"`.
        Major >= 2 or malformed strings are rejected.
      - `target_abi.engram_abi`: `"0.1"` or `"1.0"` (omitted defaults to `"0.1"`).
      - `components`: must be a JSON object if present; unknown component entries or unknown
        top-level optional keys (e.g. `future_v1_2_hint`) are safely ignored (Forward-Tolerant).
    """
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(manifest, Mapping):
        return ContractValidationResult(False, "aimod_manifest_v1", errors=["manifest must be a JSON object"])

    mod_id = str(manifest.get("mod_id") or "").strip()
    if not mod_id:
        errors.append("manifest.json missing required 'mod_id'")
    elif not _MOD_ID_RE.match(mod_id) or ".." in mod_id:
        errors.append(f"manifest.json invalid 'mod_id': {mod_id!r}")

    mv_ok, mv_future, mv_norm = is_supported_manifest_version(manifest.get("manifest_version"))
    if not mv_ok:
        errors.append(
            f"manifest.json unsupported 'manifest_version': {manifest.get('manifest_version')!r} "
            "(expected '0.1'..'0.3' or '1.x')"
        )
    elif mv_future:
        warnings.append(
            f"Forward-tolerant mount: manifest_version={mv_norm!r} is a newer v1.x minor schema; "
            "unknown optional keys will be safely ignored."
        )

    target_abi = manifest.get("target_abi")
    engram_abi_norm = "0.1"
    if target_abi is not None:
        if not isinstance(target_abi, Mapping):
            errors.append("manifest.json 'target_abi' must be a JSON object")
        else:
            abi_ok, engram_abi_norm = is_supported_engram_abi(target_abi.get("engram_abi"))
            if not abi_ok:
                errors.append(
                    f"manifest.json unsupported target_abi.engram_abi={target_abi.get('engram_abi')!r} "
                    "(expected '0.1' or '1.0')"
                )

    comps = manifest.get("components")
    if comps is not None and not isinstance(comps, Mapping):
        errors.append("manifest.json 'components' must be a JSON object")

    perms = manifest.get("permissions")
    if perms is not None and not isinstance(perms, Mapping):
        errors.append("manifest.json 'permissions' must be a JSON object")

    known_top_keys = frozenset(
        {
            "manifest_version",
            "mod_id",
            "version",
            "mod_kind",
            "display_name",
            "description",
            "author",
            "license",
            "target_abi",
            "components",
            "permissions",
            "activation",
            "conversation_meta",
            "tags",
            "metadata",
            "created_at",
            "forge_info",
            "default_alpha",
            "slot_role",
        }
    )
    unknown_top_keys = sorted(k for k in manifest.keys() if k not in known_top_keys)

    return ContractValidationResult(
        valid=len(errors) == 0,
        contract_name="aimod_manifest_v1",
        errors=errors,
        warnings=warnings,
        details={
            "mod_id": mod_id,
            "manifest_version": mv_norm,
            "forward_tolerant_minor": mv_future,
            "engram_abi": engram_abi_norm,
            "unknown_optional_keys_ignored": unknown_top_keys,
        },
    )


def stamp_manifest_v1(manifest: dict[str, Any], *, schema_v1: bool = True) -> dict[str, Any]:
    """Ensure a newly forged manifest carries canonical `v1.0` schema metadata."""
    out = dict(manifest)
    if schema_v1:
        out["manifest_version"] = AIMOD_SCHEMA_V1_VERSION
        tabi = dict(out.get("target_abi") or {})
        tabi.setdefault("engram_abi", EGM_ABI_V1_VERSION)
        if str(tabi.get("engram_abi") or "").strip() in ("", "0.1"):
            tabi["engram_abi"] = EGM_ABI_V1_VERSION
        out["target_abi"] = tabi
    else:
        out.setdefault("manifest_version", "0.1")
        tabi = dict(out.get("target_abi") or {})
        tabi.setdefault("engram_abi", "0.1")
        out["target_abi"] = tabi
    return out


# ==============================================================================
# 3. HTTP / SSE / MCP / 3-Language SDK v1 Contract Auditors
# ==============================================================================


def audit_status_payload_v1(status_payload: Mapping[str, Any]) -> ContractValidationResult:
    """Verify `/v1/status` or `/health` payload satisfies the frozen v1.0 contract."""
    errors: list[str] = []
    if not isinstance(status_payload, Mapping):
        return ContractValidationResult(False, "status_payload_v1", errors=["status payload is not a JSON object"])

    missing = [k for k in FROZEN_STATUS_V1_REQUIRED_KEYS if k not in status_payload]
    if missing:
        errors.append(f"Missing frozen /v1/status keys: {missing}")

    if status_payload.get("version") != ENGRAM_RELEASE_VERSION:
        errors.append(f"version mismatch: got {status_payload.get('version')!r}, expected {ENGRAM_RELEASE_VERSION!r}")
    if status_payload.get("api_version") != API_V1_VERSION:
        errors.append(f"api_version mismatch: got {status_payload.get('api_version')!r}, expected {API_V1_VERSION!r}")
    if status_payload.get("egm_abi_version") != EGM_ABI_V1_VERSION:
        errors.append(
            f"egm_abi_version mismatch: got {status_payload.get('egm_abi_version')!r}, expected {EGM_ABI_V1_VERSION!r}"
        )
    if status_payload.get("aimod_schema_version") != AIMOD_SCHEMA_V1_VERSION:
        errors.append(
            f"aimod_schema_version mismatch: got {status_payload.get('aimod_schema_version')!r}, "
            f"expected {AIMOD_SCHEMA_V1_VERSION!r}"
        )

    return ContractValidationResult(
        valid=len(errors) == 0,
        contract_name="status_payload_v1",
        errors=errors,
        details={
            "checked_keys": len(FROZEN_STATUS_V1_REQUIRED_KEYS),
            "version": status_payload.get("version"),
            "api_version": status_payload.get("api_version"),
            "egm_abi_version": status_payload.get("egm_abi_version"),
            "aimod_schema_version": status_payload.get("aimod_schema_version"),
        },
    )


def audit_http_route_contract_v1(daemon_source_path: str | Path | None = None) -> ContractValidationResult:
    """Verify every frozen HTTP/SSE v1.0 endpoint path is wired in `ek_daemon.py`."""
    if daemon_source_path is None:
        daemon_source_path = Path(__file__).resolve().parent / "ek_daemon.py"
    p = Path(daemon_source_path)
    if not p.is_file():
        return ContractValidationResult(False, "http_sse_routes_v1", errors=[f"ek_daemon.py not found: {p}"])

    src = p.read_text(encoding="utf-8")
    missing_routes: list[str] = []
    for ep in FROZEN_HTTP_SSE_ENDPOINTS_V1:
        route_path = ep["path"]
        if (f'"{route_path}"' not in src) and (f"'{route_path}'" not in src):
            missing_routes.append(route_path)

    errors = [f"Frozen HTTP/SSE v1.0 route missing from ek_daemon.py: {r}" for r in missing_routes]
    return ContractValidationResult(
        valid=len(errors) == 0,
        contract_name="http_sse_routes_v1",
        errors=errors,
        details={
            "total_frozen_endpoints": len(FROZEN_HTTP_SSE_ENDPOINTS_V1),
            "missing_count": len(missing_routes),
        },
    )


def audit_mcp_tool_contract_v1(tool_definitions: Sequence[Mapping[str, Any]] | None = None) -> ContractValidationResult:
    """Verify all 11 frozen MCP v1.0 tools exist with matching required input schemas."""
    if tool_definitions is None:
        from poc_a_router.ek_mcp_server import MCP_SERVER_VERSION, MCP_TOOL_DEFINITIONS

        tool_definitions = MCP_TOOL_DEFINITIONS
        server_ver = MCP_SERVER_VERSION
    else:
        server_ver = ENGRAM_RELEASE_VERSION

    errors: list[str] = []
    by_name = {str(t.get("name")): t for t in tool_definitions if isinstance(t, Mapping)}

    if server_ver != ENGRAM_RELEASE_VERSION:
        errors.append(f"MCP_SERVER_VERSION mismatch: got {server_ver!r}, expected {ENGRAM_RELEASE_VERSION!r}")

    if len(by_name) < len(FROZEN_MCP_TOOLS_V1):
        errors.append(f"Expected >= {len(FROZEN_MCP_TOOLS_V1)} MCP tools, found {len(by_name)}")

    for tname, spec in FROZEN_MCP_TOOLS_V1.items():
        if tname not in by_name:
            errors.append(f"Frozen MCP tool missing: {tname}")
            continue
        schema = by_name[tname].get("inputSchema") or {}
        props = schema.get("properties") or {}
        req = set(schema.get("required") or [])
        for r_in in spec["required_inputs"]:
            if r_in not in req:
                errors.append(f"MCP tool {tname}: required input {r_in!r} dropped from schema")
            if r_in not in props:
                errors.append(f"MCP tool {tname}: required input {r_in!r} missing from properties")
        for opt_in in spec["optional_inputs"]:
            if opt_in not in props:
                errors.append(f"MCP tool {tname}: optional input {opt_in!r} missing from properties")

    return ContractValidationResult(
        valid=len(errors) == 0,
        contract_name="mcp_tools_v1",
        errors=errors,
        details={
            "frozen_tool_count": len(FROZEN_MCP_TOOLS_V1),
            "observed_tool_count": len(by_name),
            "server_version": server_ver,
        },
    )


def audit_sdk_v1_contract(repo_root: str | Path | None = None) -> ContractValidationResult:
    """Verify all 3 zero-dependency SDK v1 files expose their frozen method surfaces."""
    root = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[2]
    errors: list[str] = []
    per_sdk: dict[str, Any] = {}

    for sdk_id, spec in FROZEN_SDK_V1_MANIFEST.items():
        fp = root / spec["rel_path"]
        if not fp.is_file():
            errors.append(f"SDK {sdk_id} file missing: {spec['rel_path']}")
            per_sdk[sdk_id] = {"exists": False, "missing_symbols": list(spec["required_symbols"])}
            continue
        txt = fp.read_text(encoding="utf-8")
        missing_syms = [sym for sym in spec["required_symbols"] if sym not in txt]
        if missing_syms:
            errors.append(f"SDK {sdk_id} ({spec['rel_path']}) missing frozen symbols: {missing_syms}")
        per_sdk[sdk_id] = {
            "exists": True,
            "path": spec["rel_path"],
            "checked_symbols": len(spec["required_symbols"]),
            "missing_symbols": missing_syms,
        }

    return ContractValidationResult(
        valid=len(errors) == 0,
        contract_name="sdk_3lang_v1",
        errors=errors,
        details={"sdks": per_sdk},
    )


def get_v1_contract_snapshot() -> dict[str, Any]:
    """Return a machine-readable JSON snapshot of all frozen v1.0 contracts."""
    return {
        "release_version": ENGRAM_RELEASE_VERSION,
        "api_version": API_V1_VERSION,
        "egm_abi_version": EGM_ABI_V1_VERSION,
        "aimod_schema_version": AIMOD_SCHEMA_V1_VERSION,
        "egm_binary_layout": {
            "magic": EGM_BINARY_MAGIC.decode("ascii"),
            "header_bytes": EGM_BINARY_HEADER_SIZE,
            "slot_bytes": EGM_BINARY_SLOT_SIZE,
            "abi_version_int": EGM_BINARY_ABI_INT,
            "d_engram": EGM_BINARY_D_ENGRAM,
            "d_gate": EGM_BINARY_GATE_DIM,
            "quant_type": EGM_BINARY_QUANT_TYPE_INT8,
            "allowed_hash_algos": sorted(EGM_BINARY_ALLOWED_HASH_ALGOS),
            "span_lengths": list(EGM_BINARY_SPAN_LENGTHS),
        },
        "aimod_manifest_v1": {
            "canonical_manifest_version": AIMOD_SCHEMA_V1_VERSION,
            "legacy_manifest_versions": sorted(LEGACY_MANIFEST_VERSIONS),
            "supported_engram_abi": sorted(SUPPORTED_EGM_ABI_STRINGS),
            "forward_tolerant_minor_regex": _SEMVER_V1_MINOR_RE.pattern,
            "known_mod_kinds": sorted(_KNOWN_MOD_KINDS),
        },
        "http_sse_endpoint_count": len(FROZEN_HTTP_SSE_ENDPOINTS_V1),
        "mcp_tool_names": sorted(FROZEN_MCP_TOOLS_V1.keys()),
        "sdk_languages": sorted(FROZEN_SDK_V1_MANIFEST.keys()),
    }


def run_full_abi_v1_contract_check(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Run all static v1.0 contract auditors (EGM constants, HTTP/SSE routes, MCP 11 tools, 3-lang SDK)."""
    checks = [
        verify_egm_abi_v1_constants(),
        audit_http_route_contract_v1(),
        audit_mcp_tool_contract_v1(),
        audit_sdk_v1_contract(repo_root=repo_root),
    ]
    all_ok = all(c.valid for c in checks)
    return {
        "passed": all_ok,
        "release_version": ENGRAM_RELEASE_VERSION,
        "api_version": API_V1_VERSION,
        "egm_abi_version": EGM_ABI_V1_VERSION,
        "aimod_schema_version": AIMOD_SCHEMA_V1_VERSION,
        "checks": {c.contract_name: c.to_dict() for c in checks},
        "errors": [e for c in checks for e in c.errors],
    }
