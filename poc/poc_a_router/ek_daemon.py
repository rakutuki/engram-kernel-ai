"""Zero-Dependency Resident NPU Micro-Daemon (OpenAI-Compatible API + <5ms Mod Hot-Swap).

Implements Stage-6..32.1 (`v0.12.2`) Resident NPU Micro-Daemon (origin: Stage-6 Track 6-B):
- Strictly Python stdlib (`http.server.ThreadingHTTPServer`, `threading.RLock`, `json`, `time`)
  plus existing `ek_core` / `poc_a_router` (zero external web frameworks such as FastAPI/Uvicorn).
- Single `threading.RLock` serializes inference turns and atomic Mod/Profile hot-swaps so
  concurrent clients never corrupt NPU pipeline state or mounted `.aimod` handles.
- Enforces `AimodLoader.verify_pure_data_safety()` on dynamic `/v1/mods/mount`, rejecting
  forbidden executables (`.dll`/`.exe`/`.so`/`.pyd`/`.ps1`/`.bat`) with HTTP 403 while
  leaving the active session completely untouched.

Endpoints:
  GET  /                     -> Engram Kernel Cockpit single-file HTML5 UI (offline, zero CDN)
  GET  /ui                   -> Engram Kernel Cockpit single-file HTML5 UI
  GET  /health               -> Health, device, active profile/persona/mods, memory & counters
  GET  /v1/status            -> Alias of /health with full runtime status telemetry
  GET  /v1/models            -> OpenAI-compatible model listing
  POST /v1/chat/completions  -> OpenAI Chat Completions compatible + `ek_meta` routing metadata
  POST /v1/mods/profile      -> <5ms zero-recompile profile / persona / load_order hot-switch
  POST /v1/mods/mount        -> Dynamic `.aimod` registration + mount (pure-data verified)
  POST /v1/mods/unmount      -> Dynamic `.aimod` unmount (zero leak, zero NPU recompile)
  GET  /v1/mods/shelf        -> 3-tier ModShelf status (Pinned / Auto-Paged / Shelf / Quarantined)
  POST /v1/mods/shelf/config -> Live update of Auto-Recall toggle, LRU cap, TTL, shelf dirs & rescan
  POST /v1/mods/pin          -> Pin / unpin / promote Auto-Paged -> Pinned / reorder Load-Order
  POST /v1/mods/compile      -> Compile local Markdown/code folder into `.aimod` on the fly
  GET  /v1/telemetry/recent  -> Ring-buffer X-Ray telemetry of recent turns (up to 50)
  GET  /v1/crystallized      -> List crystallized chunks & verified delegations in 99_user_crystallized
  POST /v1/crystallized/delete -> Forget/delete individual crystallized chunk/delegation
  POST /v1/crystallized/export -> Scrub PII and export crystallized topic as standalone `.aimod`
  GET  /v1/gateway/stats     -> First-line triage gateway ROI stats & route breakdown
  POST /v1/gateway/config    -> Live update of upstream_url/model/tier, PII scrub & passthrough threshold
  POST /v1/core/switch_profile -> ~1.5s live Dual-Core NPU hot-switch (`balanced` <-> `ultra-slim`, loopback-only)
  POST /v1/mods/tune         -> <1ms live 2-slot LoRA & CVec mixer + cartridge persistence/reset (loopback-only)
  POST /v1/mods/import       -> Drag-and-drop `.aimod.zip` pure-data quarantine installer (loopback-only)
  GET  /v1/system/doctor     -> Zero-PII Setup Doctor diagnostics & 1-click onboarding snippets (loopback-only)
  POST /v1/system/doctor/action -> Safe doctor actions (`rescan_shelf`, `ensure_hermes_profile`, loopback-only)
  GET  /v1/studio/recipes    -> Starter Mod Studio recipes from `poc/studio_recipes/*.json` (loopback-only)
  POST /v1/studio/validate   -> <20ms draft recipe + `_FACT_TOKEN_RE` missing-token guard (loopback-only)
  POST /v1/studio/jobs       -> Serialized (max 1 active -> HTTP 409) async forge job runner (loopback-only)
  GET  /v1/studio/jobs[/<id>]-> Poll serialized forge job progress & redacted logs (loopback-only)
  POST /v1/studio/export_colab_bundle -> Zero-PII Colab Forge Bundle `.zip` exporter (loopback-only)
  GET/POST /v1/core/auto_game_config -> Hysteresis-guarded 3D-game auto-coexistence watcher config (loopback-only)
"""

from __future__ import annotations

import base64
import gc
import hashlib
import io
import json
import os
import queue
import re
import shutil
import sqlite3
import sys
import threading
import time
import uuid
import zipfile
from collections import deque
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import parse_qs, urlsplit

from ek_core.aimod_loader import ActiveProfileMount, AimodLoader, ModSecurityViolationError, ProfileConfig
from ek_core.egm_mmap import LookupResult
from ek_core.ek_compile_fast import HashedCharNgramEncoder256, compile_aimod_fast
from ek_core.engine_hal import IEngineBackend
from ek_core.slim_db import SlimHybridDB
from ek_core.span_hasher import RollingSpanHasher
from poc_a_router.abi_v1_contract import (
    AIMOD_SCHEMA_V1_VERSION,
    API_V1_VERSION,
    EGM_ABI_V1_VERSION,
    ENGRAM_RELEASE_VERSION,
)
from poc_a_router.agent_matcher import (
    AgentCapabilityCard,
    AgentCardMatcher,
    DelegationRequirement,
    PrivacyLevel,
    RoutingPolicyProfile,
)
from poc_a_router.auto_game_watcher import AutoGameWatcher, DEFAULT_WATCH_PATTERNS
from poc_a_router.npc_request_multiplexer import (
    MultiplexConfig,
    MultiplexQueueFullError,
    MultiplexTimeoutError,
    NPCRequestMultiplexer,
    normalize_npc_id,
)
from poc_a_router.cjk_purity_gate import build_npu_52k_normalization_prompt, extract_technical_invariants
from poc_a_router.glossary_engine import DynamicGlossaryEngine
from poc_a_router.async_dual_brain_jobs import (
    BackgroundJobRegistry,
    JobCapacityError,
    classify_async_dual_brain_intent,
    deep_scrub_obj,
)
from poc_a_router.hud_event_bus import HudEventBus
from poc_a_router.setup_doctor import scrub_pii_obj
from poc_a_router.ssd_deep_vault import SSDDeepVaultManager, VaultConfig
from poc_a_router.vault_crystallizer import (
    export_vault_topic_aimod,
    forget_vault_entries,
    list_vault_topics,
    parse_vault_extraction,
    sanitize_topic_slug,
)
from poc_a_router.npu_preempt_scheduler import (
    ExecutionLease,
    NPUPriority,
    PreemptibleNPUScheduler,
    parse_npu_priority,
)
from poc_a_router.screen_perception import (
    ScreenPerceptionService,
    infer_app_glossary_scopes,
    select_target_block,
)
from poc_a_router.translation_service import TranslationService
from poc_a_router.voice_io_service import VoiceIOService
from poc_a_router.voice_stream_pipeline import SentenceStreamChunker, StreamingVoiceUtteranceRunner
from poc_b_socket.npu_speculative_turbo import (
    DEFAULT_DRAFT_MODEL_DIR,
    SpeculativeTurboController,
    normalize_speculative_mode,
)
from poc_a_router.core_profiles import (
    OFFICIAL_CORE_PROFILES,
    VALID_CORE_PROFILES,
    detect_core_family_from_model_dir,
    detect_core_profile_from_model_dir,
    get_core_profile_by_family,
    get_core_profile_spec,
    resolve_core_profile_model_dir,
)
from poc_a_router.hal_core_adapter import (
    DirectHALCoreAdapter,
    _extract_user_supplied_payload_symbols,
    _infer_delegation_metadata,
    _is_self_contained_local_text_task,
)
from poc_a_router.harness_gateway import (
    GatewayConfig,
    GatewayROIStats,
    GatewayRoute,
    HarnessPassthroughGuard,
    PassthroughDecision,
    VALID_TOOLS_TRIAGE_MODES,
    build_gateway_headers,
    compute_messages_char_count,
    encode_openai_sse_chunks,
    extract_last_user_query,
    extract_message_text,
    forward_passthrough_to_upstream,
    has_multimodal_image_input,
    is_abstention_answer,
)
from poc_a_router.local_tool_triage import (
    build_local_ask_user_response,
    build_local_tool_call_response,
    build_tool_result_synthesis_prompt,
    evaluate_local_tool_turn,
    inspect_local_first_eligibility,
)
from poc_a_router.roster_aimod import sync_matcher_from_roster_aimod
from poc_a_router.host_fsm import (
    ActionType,
    DelegationRequestPacket,
    DelegationWorkerResponse,
    HostRouterFSM,
    LocalCoreInterface,
    MicroDecisionFrame,
    default_verification_gate,
)
from poc_a_router.mod_shelf import ModShelfManager
from poc_a_router.openai_core_adapter import (
    DEFAULT_PERSONA_MODS,
    OpenAIWorkerTransport,
    make_http_health_probe,
)
from poc_a_router.pii_scrubber import Tier3PIIScrubber
from poc_a_router.roleplay_engine import (
    RoleplayWorldEngine,
    detect_connection_test_probe,
    is_roleplay_world_manifest,
)
from poc_a_router.setup_doctor import run_setup_doctor, run_setup_doctor_action
from poc_a_router.studio_service import (
    StudioJobBusyError,
    StudioJobManager,
    export_colab_forge_bundle,
    list_studio_recipes,
    validate_draft_recipe,
)

try:
    import psutil as _psutil
except Exception:  # pragma: no cover - optional fallback
    _psutil = None

DAEMON_PRESET_POLICIES: dict[str, RoutingPolicyProfile] = {
    "gaming": RoutingPolicyProfile(profile_name="gaming", max_delegation_tier=0),
    "dev_lan": RoutingPolicyProfile(profile_name="dev_lan", max_delegation_tier=2),
    "cloud_max": RoutingPolicyProfile(profile_name="cloud_max", max_delegation_tier=3),
}

_MAX_REQUEST_BODY_BYTES = 4 * 1024 * 1024  # 4 MiB safety cap
_MAX_PERCEPTION_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB cap for base64 32-bit BMP frames
_MAX_VOICE_REQUEST_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB cap for base64 PCM WAV payloads
_MAX_IMPORT_REQUEST_BODY_BYTES = 96 * 1024 * 1024  # 96 MiB cap for base64-encoded <=64 MiB .aimod.zip
_MAX_IMPORT_ZIP_BYTES = 64 * 1024 * 1024  # 64 MiB compressed archive limit
_MAX_IMPORT_UNCOMPRESSED_BYTES = 128 * 1024 * 1024  # 128 MiB extracted total limit
RESTART_REQUESTED_EXIT_CODE = 42
_COCKPIT_HTML_PATH = Path(__file__).resolve().parent / "ui_cockpit.html"
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_FORBIDDEN_WRITE_ROOTS: frozenset[str] = frozenset(
    {"windows", "program files", "program files (x86)", "programdata", "system32"}
)
ALLOWED_PURE_DATA_EXTS: frozenset[str] = frozenset({".safetensors", ".egm", ".db", ".sqlite", ".json", ".vec"})
_IGNORED_OS_ARCHIVE_BASENAMES: frozenset[str] = frozenset({".ds_store", "thumbs.db"})
_LOOPBACK_ADDRS: frozenset[str] = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost"})
_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\/\s\"']+", re.IGNORECASE)
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_CLIENT_DISCONNECT_ERRORS = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def _is_client_disconnect_error(exc: BaseException | None) -> bool:
    """Return True for benign local client-disconnect socket errors (e.g. WinError 10053/10054)."""
    if exc is None:
        return False
    if isinstance(exc, _CLIENT_DISCONNECT_ERRORS):
        return True
    if isinstance(exc, OSError):
        winerr = getattr(exc, "winerror", None)
        if winerr in (10053, 10054):
            return True
        if getattr(exc, "errno", None) in (32, 104, 10053, 10054):
            return True
    return False


def _sanitize_startup_error(msg: str) -> str:
    """Strip local OS user paths and RFC1918 IPs from startup error telemetry."""
    s = _WIN_USER_PATH_RE.sub("<USER_HOME>", str(msg or ""))
    s = _PRIVATE_IP_RE.sub("<LAN_HOST>", s)
    return s[:600]


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer suppressing benign WinError 10053/10054 client-abort tracebacks."""

    def handle_error(self, request: Any, client_address: Any) -> None:
        _exc_type, exc_val, _tb = sys.exc_info()
        if _is_client_disconnect_error(exc_val):
            return
        super().handle_error(request, client_address)


def is_loopback_client(client_ip: str | None, forwarded_for: str | None = None) -> bool:
    """Enforce strict loopback-only access for local management mutation endpoints."""
    ip = str(client_ip or "").strip().lower()
    if ip not in _LOOPBACK_ADDRS:
        return False
    if forwarded_for is not None and str(forwarded_for).strip():
        hops = [h.strip().lower() for h in str(forwarded_for).split(",") if h.strip()]
        if any(h not in _LOOPBACK_ADDRS for h in hops):
            return False
    return True


def compute_lora_budget(active_lora_slots: Mapping[str, Any]) -> tuple[float, str]:
    """Compute combined 2-slot LoRA alpha (`alpha_A + alpha_B`) and safety band."""
    slot_a = active_lora_slots.get("base_lang") if isinstance(active_lora_slots, Mapping) else None
    slot_b = active_lora_slots.get("domain") if isinstance(active_lora_slots, Mapping) else None
    a_val = float(slot_a.get("alpha", 0.0)) if isinstance(slot_a, Mapping) else 0.0
    b_val = float(slot_b.get("alpha", 0.0)) if isinstance(slot_b, Mapping) else 0.0
    combined = round(a_val + b_val, 4)
    if combined <= 1.05 + 1e-9:
        status = "safe"
    elif combined <= 1.15 + 1e-9:
        status = "caution"
    else:
        status = "over_amplified"
    return combined, status


def _normalize_sqlite_delete_journal(db_path: Path) -> None:
    """Convert any SQLite `.db` inside an imported cartridge to clean `journal_mode=DELETE`."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.commit()
    finally:
        conn.close()
    for suffix in ("-wal", "-shm"):
        side = Path(f"{db_path}{suffix}")
        if side.exists():
            side.unlink()


def _verify_pure_data_strict_dir(mod_dir: Path) -> list[str]:
    """Run Layer-0 `AimodLoader.verify_pure_data_safety` + strict Stage-15/16 pure-data whitelist."""
    AimodLoader.verify_pure_data_safety(mod_dir)
    rel_files: list[str] = []
    for p in sorted(mod_dir.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in ALLOWED_PURE_DATA_EXTS:
            raise ModSecurityViolationError(
                f"Disallowed file '{p.relative_to(mod_dir)}' (ext={ext!r}) in pure-data .aimod cartridge!"
            )
        rel_files.append(p.relative_to(mod_dir).as_posix())
    return rel_files


def _assert_json_zero_private_leak(mod_dir: Path) -> None:
    """Reject any `.json` file containing RFC1918 private LAN IPs or Windows OS user paths."""
    for jf in sorted(mod_dir.rglob("*.json")):
        if not jf.is_file():
            continue
        txt = jf.read_text(encoding="utf-8")
        if _PRIVATE_IP_RE.search(txt):
            raise ModSecurityViolationError(
                f"Private LAN IP address detected inside '{jf.relative_to(mod_dir)}'!"
            )
        if _WIN_USER_PATH_RE.search(txt):
            raise ModSecurityViolationError(
                f"Local OS user path detected inside '{jf.relative_to(mod_dir)}'!"
            )


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Atomically write JSON after asserting zero private LAN IP / OS user path leakage."""
    raw = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if _PRIVATE_IP_RE.search(raw):
        raise ValueError(f"Refusing to write private LAN IP into '{path.name}'")
    if _WIN_USER_PATH_RE.search(raw):
        raise ValueError(f"Refusing to write local OS user path into '{path.name}'")
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_text(raw, encoding="utf-8")
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _update_gateway_config_profile_atomic(
    gateway_config_path: Path,
    *,
    profile_name: str,
    target_model_dir: Path,
) -> dict[str, Any]:
    """Update `gateway_config.json` with a non-destructive backup on live profile switch."""
    cfg_p = gateway_config_path.resolve()
    if not cfg_p.is_file():
        return {"persisted": False, "reason": "config_file_missing"}
    bak_p = cfg_p.parent / "gateway_config.pre_stage16_switch.bak.json"
    if not bak_p.exists():
        shutil.copyfile(cfg_p, bak_p)
    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    cfg["ov_model"] = str(target_model_dir.resolve())
    cfg["core_profile"] = str(profile_name)
    cfg.setdefault("use_triage_head", "auto")
    tmp_p = cfg_p.parent / f".{cfg_p.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_p, cfg_p)
    finally:
        if tmp_p.exists():
            try:
                tmp_p.unlink()
            except OSError:
                pass
    return {"persisted": True, "backup_path": str(bak_p), "config_path": str(cfg_p)}


def _validate_local_path(
    raw_path: str | Path,
    *,
    must_exist: bool = False,
    expect_dir: bool = False,
    forbid_system_write: bool = False,
) -> Path:
    """Validate local filesystem paths against null bytes, path traversal, and unsafe system targets."""
    s = str(raw_path).strip()
    if not s:
        raise ValueError("Path must not be empty")
    if "\x00" in s or len(s) > 512:
        raise ValueError("Invalid path format")
    low = s.lower()
    if low.startswith(("http://", "https://", "file://", "ftp://", "\\\\")):
        raise ValueError("Remote URLs and UNC network paths are not permitted")
    raw_p = Path(s)
    if ".." in raw_p.parts:
        raise ValueError("Relative parent traversal ('..') is not permitted in path")
    resolved = raw_p.resolve()
    if forbid_system_write:
        if resolved == resolved.parent:
            raise ValueError("Cannot write directly to filesystem root")
        parts_low = [part.lower() for part in resolved.parts]
        if any(part in _FORBIDDEN_WRITE_ROOTS for part in parts_low[:3]):
            raise ValueError(f"Refusing to write inside protected system directory: '{resolved}'")
    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Path not found: '{resolved}'")
    if expect_dir and resolved.exists() and not resolved.is_dir():
        raise ValueError(f"Expected a directory path, got file: '{resolved}'")
    return resolved


def _sanitize_mod_id(raw: str, fallback: str) -> str:
    s = str(raw or "").strip()
    if not s:
        s = fallback
    if ".." in s or "/" in s or "\\" in s or not _SAFE_SLUG_RE.match(s):
        raise ValueError(f"Invalid mod_id {s!r}; use only [A-Za-z0-9._-] without '..'")
    return s


def _safe_folder_slug(raw: str, fallback: str = "custom_pack") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw or "").strip()).strip("_")
    return (cleaned[:48] or fallback).lower()


def _current_process_memory_mb() -> dict[str, float]:
    if _psutil is None:
        return {"working_set_mb": 0.0, "private_mb": 0.0, "uss_mb": 0.0}
    proc = _psutil.Process(os.getpid())
    mi = proc.memory_info()
    ws = mi.rss / (1024.0 * 1024.0)
    priv = getattr(mi, "private", mi.vms) / (1024.0 * 1024.0)
    try:
        uss = proc.memory_full_info().uss / (1024.0 * 1024.0)
    except Exception:
        uss = priv
    return {
        "working_set_mb": round(ws, 1),
        "private_mb": round(priv, 1),
        "uss_mb": round(uss, 1),
    }


@dataclass
class DaemonRuntimeStats:
    total_turns: int = 0
    l1_engram_hit_turns: int = 0
    l1_engram_hits_total: int = 0
    l2_chunk_hit_turns: int = 0
    l2_chunks_used_total: int = 0
    verified_l2_cache_hits: int = 0
    delegated_turns: int = 0
    auto_recall_turns: int = 0
    last_turn_wall_ms: float = 0.0
    last_ttft_ms: float = 0.0
    last_tpot_ms: float = 0.0
    last_throughput_tok_s: float = 0.0
    throughput_sum_tok_s: float = 0.0
    throughput_samples: int = 0


class ResidentKernelRuntime:
    """Thread-safe in-process state container behind the HTTP micro-daemon."""

    def __init__(
        self,
        core_adapter: LocalCoreInterface,
        hal_backend: IEngineBackend | None = None,
        *,
        model_id: str = "ek-1.5b-resident",
        engine_name: str | None = None,
        device_label: str | None = None,
        overlay_mod_dir: str | Path | None = None,
        initial_mod_paths: Sequence[str | Path] = (),
        initial_profile: str = "gaming",
        initial_persona: str = "ja_natural_default",
        extra_worker_cards: Sequence[AgentCapabilityCard] = (),
        active_core_family: str | None = None,
        core_profile: str | None = None,
        check_worker_health: bool = True,
        worker_timeout_sec: float = 60.0,
        mod_shelf_dirs: Sequence[str | Path] = (),
        max_auto_mods: int = 3,
        auto_mod_ttl_sec: float = 600.0,
        auto_recall_enabled: bool | None = None,
        telemetry_history_size: int = 50,
        upstream_url: str | None = None,
        upstream_model: str = "upstream-default",
        upstream_tier: int = 3,
        upstream_api_key: str = "",
        force_pii_scrub: bool = False,
        passthrough_char_threshold: int = 3200,
        direct_delegate: bool = False,
        tools_triage_mode: str = "strict_passthrough",
        core_factory: Callable[..., tuple[LocalCoreInterface, IEngineBackend | None]] | None = None,
        gateway_config_path: str | Path | None = None,
        ov_device: str = "NPU",
        strict_device: bool = False,
        device_info: Mapping[str, Any] | None = None,
        ov_cache_dir: str | Path | None = None,
        ov_max_prompt_len: int = 2048,
        use_triage_head: str | bool = "auto",
        enable_lora_slots: str | bool = "auto",
        speculative_mode: str = "off",
        glossary_store_path: str | Path | None = None,
        auto_game_enabled: bool = False,
        auto_game_watch_patterns: Sequence[str] = DEFAULT_WATCH_PATTERNS,
        auto_game_poll_interval_sec: float = 5.0,
        auto_game_enter_polls: int = 2,
        auto_game_exit_cooldown_polls: int = 3,
        auto_game_process_lister: Callable[[], Sequence[str]] | None = None,
        studio_jobs_root: str | Path | None = None,
        deep_vault_config: VaultConfig | Mapping[str, Any] | None = None,
        deep_vault_manager: SSDDeepVaultManager | None = None,
    ) -> None:
        if initial_profile not in DAEMON_PRESET_POLICIES:
            raise ValueError(
                f"Unknown profile {initial_profile!r}; expected one of {list(DAEMON_PRESET_POLICIES.keys())}"
            )
        norm_tools_mode = str(tools_triage_mode or "strict_passthrough").strip().lower()
        if norm_tools_mode not in VALID_TOOLS_TRIAGE_MODES:
            raise ValueError(
                f"Unknown tools_triage_mode {tools_triage_mode!r}; expected one of {sorted(VALID_TOOLS_TRIAGE_MODES)}"
            )

        self._lock = threading.RLock()
        self._started_at = time.time()
        self._started_mono = time.perf_counter()
        self._core = core_adapter
        self._hal = hal_backend
        self._core_factory = core_factory
        self._gateway_config_path = Path(gateway_config_path).resolve() if gateway_config_path else None
        self._ov_device = str(ov_device or "NPU").strip()
        self._strict_device = bool(strict_device)
        self._ov_cache_dir = Path(ov_cache_dir).resolve() if ov_cache_dir else None
        self._ov_max_prompt_len = int(ov_max_prompt_len)
        self._use_triage_head = use_triage_head
        self._enable_lora_slots = enable_lora_slots
        self._speculative_mode = normalize_speculative_mode(speculative_mode)
        core_turbo = getattr(core_adapter, "turbo_controller", None)
        if core_turbo is not None:
            self._turbo_controller: SpeculativeTurboController = core_turbo
        else:
            self._turbo_controller = SpeculativeTurboController(
                mode=self._speculative_mode,
                device=self._ov_device,
                draft_model_dir=DEFAULT_DRAFT_MODEL_DIR,
                pipeline_prompt_lookup_ready=False,
                draft_model_loaded=False,
            )
            if hasattr(core_adapter, "turbo_controller"):
                try:
                    setattr(core_adapter, "turbo_controller", self._turbo_controller)
                except Exception:
                    pass
        if glossary_store_path is not None:
            g_store: Path | None = Path(glossary_store_path).resolve()
        elif gateway_config_path is not None:
            g_store = Path(gateway_config_path).resolve().parent / "dynamic_glossary.json"
        elif overlay_mod_dir is not None:
            g_store = Path(overlay_mod_dir).resolve().parent / "dynamic_glossary.json"
        else:
            g_store = None
        self._glossary = DynamicGlossaryEngine(store_path=g_store)
        self._translator = TranslationService(self._glossary)
        self._roleplay_engine = RoleplayWorldEngine()
        self._hud_bus = HudEventBus(max_history=64)
        self._perception = ScreenPerceptionService()
        self._voice_io = VoiceIOService(hud_bus=self._hud_bus)
        self._scheduler = PreemptibleNPUScheduler()
        self._runtime_alpha_overrides: dict[str, float] = {}
        self._runtime_cvec_overrides: dict[str, float] = {}
        self._restart_requested: bool = False
        self._model_id = str(model_id)
        hal_model_path = getattr(hal_backend, "_model_path", None) if hal_backend is not None else None
        if active_core_family and str(active_core_family).strip():
            self._active_core_family = str(active_core_family).strip()
        elif hal_model_path is not None:
            self._active_core_family = detect_core_family_from_model_dir(hal_model_path)
        else:
            self._active_core_family = "EK-1.5B-v1"
        if core_profile and str(core_profile).strip():
            self._core_profile = str(core_profile).strip().lower()
        elif hal_model_path is not None:
            self._core_profile = detect_core_profile_from_model_dir(hal_model_path)
        else:
            self._core_profile = "custom"
        _init_tier = "S"
        if self._core_profile in OFFICIAL_CORE_PROFILES:
            _init_tier = OFFICIAL_CORE_PROFILES[self._core_profile].tier
        self._multiplexer = NPCRequestMultiplexer(
            MultiplexConfig.from_capabilities(
                getattr(hal_backend, "capabilities", None) if hal_backend is not None else None,
                tier=_init_tier,
            ),
            scheduler=self._scheduler,
        )
        self._extra_cards = list(extra_worker_cards)
        self._check_worker_health = bool(check_worker_health)
        self._worker_timeout_sec = float(worker_timeout_sec)
        self._encoder = HashedCharNgramEncoder256()
        self._overlay_mod_dir = Path(overlay_mod_dir).resolve() if overlay_mod_dir is not None else None

        if hal_backend is not None:
            self._engine_mode = "openvino_direct_hal"
            self._engine_name = engine_name or type(hal_backend).__name__
            self._device_label = device_label or hal_backend.capabilities.device_name or hal_backend.capabilities.tier
        else:
            self._engine_mode = "openai_http" if hasattr(core_adapter, "endpoint_url") else "local_core"
            self._engine_name = engine_name or type(core_adapter).__name__
            self._device_label = device_label or ("http" if self._engine_mode == "openai_http" else "in-process")

        raw_dev_info = device_info if isinstance(device_info, Mapping) else getattr(core_adapter, "device_info", None)
        if isinstance(raw_dev_info, Mapping):
            self._device_info: dict[str, Any] = {
                "requested_device": str(raw_dev_info.get("requested_device") or self._ov_device),
                "resolved_device": str(raw_dev_info.get("resolved_device") or self._ov_device.upper()),
                "available_devices": list(raw_dev_info.get("available_devices") or []),
                "device_full_name": str(raw_dev_info.get("device_full_name") or self._device_label),
                "fallback_active": bool(raw_dev_info.get("fallback_active", False)),
                "fallback_reason": raw_dev_info.get("fallback_reason"),
            }
        else:
            res_dev = str(getattr(hal_backend, "_device", None) or (self._ov_device.upper() if self._ov_device.lower() != "auto" else "AUTO"))
            self._device_info = {
                "requested_device": str(self._ov_device),
                "resolved_device": res_dev,
                "available_devices": [res_dev] if res_dev not in ("", "AUTO") else [],
                "device_full_name": str(self._device_label),
                "fallback_active": False,
                "fallback_reason": None,
            }

        self._loader = AimodLoader(overlay_mod_dir=overlay_mod_dir)
        self._profile_name: str = initial_profile
        self._persona_id: str = initial_persona
        self._load_order: tuple[str, ...] = ()
        self._last_hot_swap_ms: float = 0.0
        self._stats = DaemonRuntimeStats()
        self._telemetry_ring: deque[dict[str, Any]] = deque(maxlen=max(1, int(telemetry_history_size)))
        self._turn_seq: int = 0
        self._fsm: HostRouterFSM | None = None
        self._policy: RoutingPolicyProfile = DAEMON_PRESET_POLICIES[initial_profile]
        self._mod_shelf: ModShelfManager | None = None
        self._gateway_config = GatewayConfig(
            upstream_url=(str(upstream_url).strip() or None) if upstream_url is not None else None,
            upstream_model=str(upstream_model or "upstream-default").strip() or "upstream-default",
            upstream_tier=int(upstream_tier),
            upstream_api_key=str(upstream_api_key or ""),
            force_pii_scrub=bool(force_pii_scrub),
            passthrough_char_threshold=max(0, int(passthrough_char_threshold)),
            upstream_timeout_sec=float(worker_timeout_sec),
            direct_delegate=bool(direct_delegate),
            tools_triage_mode=norm_tools_mode,
        )
        self._gateway_stats = GatewayROIStats()
        self._closed = False

        if deep_vault_manager is not None:
            self._deep_vault = deep_vault_manager
        else:
            if isinstance(deep_vault_config, VaultConfig):
                dv_cfg = deep_vault_config
            elif isinstance(deep_vault_config, Mapping):
                dv_cfg = VaultConfig(
                    **{k: v for k, v in deep_vault_config.items() if hasattr(VaultConfig, k)}
                )
            else:
                dv_cfg = VaultConfig()
            self._deep_vault = SSDDeepVaultManager(
                dv_cfg,
                is_game_active_fn=self._is_auto_game_active_safe,
            )

        try:
            mounted_ids: list[str] = []
            for mp in initial_mod_paths:
                reg = self._loader.register_mod(mp)
                if reg.mod_id not in mounted_ids:
                    mounted_ids.append(reg.mod_id)

            # Embedded Fixed Mode invariant: when --mod-shelf is not specified and auto_recall
            # is not explicitly enabled, keep _mod_shelf = None (0 B overhead, 0.00 ms lookup).
            shelf_list = [Path(d) for d in (mod_shelf_dirs or ())]
            if shelf_list or auto_recall_enabled is True:
                resolved_auto = True if auto_recall_enabled is None else bool(auto_recall_enabled)
                self._mod_shelf = ModShelfManager(
                    shelf_dirs=shelf_list,
                    pinned_mod_ids=mounted_ids,
                    auto_recall_enabled=resolved_auto,
                    max_auto_mods=max_auto_mods,
                    auto_mod_ttl_sec=auto_mod_ttl_sec,
                )

            self._activate_locked(self._profile_name, self._persona_id, tuple(mounted_ids))
            # Stage-31: Prewarm pure-data JSON caches for any roleplay_world cartridge (zero .egm/.db I/O)
            if self._mod_shelf is not None:
                for _se in self._mod_shelf.catalog.entries.values():
                    if is_roleplay_world_manifest(_se.manifest):
                        self._roleplay_engine.prewarm_mod(_se.path, _se.manifest)
            _registered_mods = getattr(self._loader, "_registered", {})
            for _mid in mounted_ids:
                _reg = _registered_mods.get(_mid)
                if _reg is not None and is_roleplay_world_manifest(_reg.manifest):
                    self._roleplay_engine.prewarm_mod(_reg.root_dir, _reg.manifest)
        except Exception:
            self._loader.close()
            raise

        self._auto_game_watcher = AutoGameWatcher(
            get_core_profile=lambda: self._core_profile,
            switch_core_profile=lambda prof, persist: self.switch_core_profile(
                prof,
                persist_config=persist,
                _initiated_by_auto_game=True,
            ),
            process_lister=auto_game_process_lister,
            enabled=bool(auto_game_enabled),
            watch_patterns=auto_game_watch_patterns,
            poll_interval_sec=auto_game_poll_interval_sec,
            enter_polls=auto_game_enter_polls,
            exit_cooldown_polls=auto_game_exit_cooldown_polls,
        )
        if bool(auto_game_enabled):
            self._auto_game_watcher.start()

        self._studio_v3_lock = threading.Lock()
        self._studio_jobs = StudioJobManager(
            jobs_root=Path(studio_jobs_root) if studio_jobs_root is not None else None,
            on_shelf_installed=self._on_studio_shelf_installed,
        )
        self._job_registry = BackgroundJobRegistry(
            hud_bus=self._hud_bus,
            scheduler=self._scheduler,
            voice_io=self._voice_io,
            is_game_active_fn=self._is_auto_game_active_safe,
            has_local_igpu_fn=self._has_local_igpu_safe,
            roster_worker_selector_fn=self._select_roster_worker_for_job,
            deep_vault_executor_fn=self._execute_deep_vault_job_query,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    def _is_auto_game_active_safe(self) -> bool:
        watcher = getattr(self, "_auto_game_watcher", None)
        if watcher is None:
            return False
        st = watcher.get_config_and_state()
        return bool(st.get("auto_switched_active") or st.get("detected_games"))

    def _has_local_igpu_safe(self) -> bool:
        avail = self._device_info.get("available_devices") or []
        for dev in avail:
            if str(dev).upper().startswith("GPU"):
                return True
        return str(self._device_info.get("resolved_device", "")).upper().startswith("GPU")

    def _select_roster_worker_for_job(self, query_scrubbed: str) -> str | None:
        with self._lock:
            policy = self._policy
            gw_cfg = self._gateway_config
            fsm = self._fsm
        if policy.max_delegation_tier < 2:
            return None
        if fsm is not None:
            matcher = getattr(fsm, "agent_matcher", None)
            if matcher is not None and hasattr(matcher, "match"):
                try:
                    hits = matcher.match(query_scrubbed, max_tier=policy.max_delegation_tier, top_k=1)
                    if hits:
                        top_card = hits[0][0] if isinstance(hits[0], tuple) else hits[0]
                        wid = getattr(top_card, "worker_id", None) or getattr(top_card, "card_id", None)
                        if wid:
                            return str(wid)
                except Exception:
                    pass
        if gw_cfg.upstream_url:
            return f"upstream:{gw_cfg.upstream_model}"
        return None

    def _execute_deep_vault_job_query(self, query_scrubbed: str) -> str | None:
        dv = getattr(self, "_deep_vault", None)
        if dv is None:
            return None
        try:
            st = dv.get_status()
            if not st.get("enabled"):
                return None
            return f"SSD Deep Vault ローカル照合（登録トピック {int(st.get('topic_count', 0))} 件）を確認しました。"
        except Exception:
            return None

    def _normalize_cjk_with_npu_52k(self, tainted_text: str, target_lang: str) -> str:
        invs = extract_technical_invariants(tainted_text)
        prompt = build_npu_52k_normalization_prompt(
            tainted_text, target_lang=target_lang, invariants=invs
        )
        p_id = "en_natural_default" if str(target_lang or "ja").lower().startswith("en") else self._persona_id
        return self._core.synthesize_with_persona(
            user_query=prompt,
            structured_facts=[tainted_text],
            persona_id=p_id,
            mode="SYNTHESIZE",
        )

    @property
    def hal_backend(self) -> IEngineBackend | None:
        return self._hal

    @property
    def restart_requested(self) -> bool:
        return self._restart_requested

    def _apply_runtime_adapter_overrides_locked(self, mount: ActiveProfileMount | None) -> None:
        """Apply in-memory live LoRA alpha & CVec weight overrides to an ActiveProfileMount (0 B disk I/O)."""
        if mount is None:
            return
        for role in ("base_lang", "domain"):
            if role in mount.selected_lora_slots:
                mid, pth, alp = mount.selected_lora_slots[role]
                if mid in self._runtime_alpha_overrides:
                    mount.selected_lora_slots[role] = (mid, pth, float(self._runtime_alpha_overrides[mid]))
        if mount.active_cvec_paths:
            updated_cv: list[tuple[str, Path, float]] = []
            for mid, pth, wt in mount.active_cvec_paths:
                eff_wt = float(self._runtime_cvec_overrides[mid]) if mid in self._runtime_cvec_overrides else float(wt)
                updated_cv.append((mid, pth, eff_wt))
            mount.active_cvec_paths[:] = updated_cv

    def _collect_active_adapter_telemetry_locked(self) -> tuple[dict[str, Any], list[dict[str, Any]], float, str]:
        mount = self._loader.active_mount
        active_lora_slots: dict[str, Any] = {"base_lang": None, "domain": None}
        active_cvec_mods: list[dict[str, Any]] = []
        if mount is not None:
            for role in ("base_lang", "domain"):
                if role in mount.selected_lora_slots:
                    mid, pth, alp = mount.selected_lora_slots[role]
                    reg = self._loader._registered.get(mid)
                    disp = reg.display_name if reg is not None else mid
                    orig_a = None
                    if reg is not None:
                        orig_a = (reg.manifest.get("studio_meta") or {}).get("original_default_alpha")
                        if orig_a is None:
                            orig_a = ((reg.manifest.get("components") or {}).get("sidecar_lora") or {}).get("default_alpha")
                    active_lora_slots[role] = {
                        "mod_id": mid,
                        "display_name": disp,
                        "path": str(pth),
                        "alpha": round(float(alp), 4),
                        "default_alpha": round(float(orig_a), 4) if orig_a is not None else round(float(alp), 4),
                        "is_overridden": mid in self._runtime_alpha_overrides,
                    }
            for mid, pth, wt in mount.active_cvec_paths:
                reg = self._loader._registered.get(mid)
                disp = reg.display_name if reg is not None else mid
                orig_w = None
                if reg is not None:
                    orig_w = (reg.manifest.get("studio_meta") or {}).get("original_cvec_weight")
                    if orig_w is None:
                        orig_w = ((reg.manifest.get("components") or {}).get("persona_cvec") or {}).get("weight")
                active_cvec_mods.append(
                    {
                        "mod_id": mid,
                        "display_name": disp,
                        "path": str(pth),
                        "weight": round(float(wt), 4),
                        "default_weight": round(float(orig_w), 4) if orig_w is not None else round(float(wt), 4),
                        "is_overridden": mid in self._runtime_cvec_overrides,
                    }
                )
        combined_alpha, budget_status = compute_lora_budget(active_lora_slots)
        return active_lora_slots, active_cvec_mods, combined_alpha, budget_status

    def _rebind_active_adapters_fast_locked(self) -> float:
        """Re-bind active LoRA & CVec weights in < 1 ms without reopening .egm/.db handles."""
        t0 = time.perf_counter()
        mount = self._loader.active_mount
        if mount is None:
            return 0.0
        self._apply_runtime_adapter_overrides_locked(mount)
        lora_bridge = getattr(self._core, "lora_bridge", None)
        if lora_bridge is not None and hasattr(lora_bridge, "sync_from_mount"):
            lora_bridge.sync_from_mount(mount)
        if self._hal is not None:
            # Fast-path for OpenVINO LLMPipeline (avoids re-reading .safetensors from disk)
            if (
                hasattr(self._hal, "_adapter_state")
                and getattr(self._hal, "_static_infer_req", None) is None
                and isinstance(getattr(self._hal, "_adapter_state", None), dict)
            ):
                slot_a = mount.selected_lora_slots.get("base_lang")
                slot_b = mount.selected_lora_slots.get("domain")
                self._hal._adapter_state.update(
                    {
                        "lora_slot_a_bound": slot_a is not None,
                        "lora_slot_b_bound": slot_b is not None,
                        "cvec_bound": bool(mount.active_cvec_paths),
                        "alpha_a": float(slot_a[2]) if slot_a is not None else 0.0,
                        "alpha_b": float(slot_b[2]) if slot_b is not None else 0.0,
                    }
                )
            else:
                self._hal.mount_aimod_profile(mount)
        return (time.perf_counter() - t0) * 1000.0

    def _activate_locked(
        self,
        profile_name: str,
        persona_id: str,
        load_order: tuple[str, ...],
    ) -> float:
        """Atomically activate profile + load_order and rebuild HostRouterFSM (caller holds _lock)."""
        if profile_name not in DAEMON_PRESET_POLICIES:
            raise ValueError(
                f"Unknown profile {profile_name!r}; choose from {list(DAEMON_PRESET_POLICIES.keys())}"
            )
        policy = DAEMON_PRESET_POLICIES[profile_name]
        prof_cfg = ProfileConfig(
            profile_name=policy.profile_name,
            load_order=load_order,
            active_core_family=self._active_core_family,
            max_delegation_tier=policy.max_delegation_tier,
            active_persona_id=persona_id,
        )
        t0 = time.perf_counter()
        mount = self._loader.activate_profile(prof_cfg)
        self._apply_runtime_adapter_overrides_locked(mount)
        if self._hal is not None:
            self._hal.mount_aimod_profile(mount)
        if hasattr(self._core, "sync_engram_residency"):
            try:
                self._core.sync_engram_residency(mount)
            except Exception:
                pass
        lora_bridge = getattr(self._core, "lora_bridge", None)
        if lora_bridge is not None and hasattr(lora_bridge, "sync_from_mount"):
            lora_bridge.sync_from_mount(mount)

        cards = list(self._extra_cards)
        for cf in mount.active_agent_card_files:
            cards.append(AgentCapabilityCard.from_json_file(cf))
        api_keys_by_agent: dict[str, str] = {}
        if self._gateway_config.upstream_configured:
            up_id = self._gateway_config.upstream_model or "upstream-default"
            up_priv = "PUBLIC_SAFE" if self._gateway_config.should_scrub_pii else "PRIVATE_LAN"
            cards.append(
                AgentCapabilityCard.from_dict(
                    {
                        "agent_id": up_id,
                        "display_name": f"Gateway Upstream ({up_id})",
                        "tier": int(self._gateway_config.upstream_tier),
                        "endpoint": str(self._gateway_config.upstream_url),
                        "privacy_level": up_priv,
                        "capabilities": {
                            "domains": ["coding", "architecture", "security", "math", "general"],
                            "max_context_tokens": 32768,
                        },
                        "performance_profile": {
                            "quality_tier": 5,
                            "cost_per_1k_tokens_usd": 0.0,
                        },
                    }
                )
            )
            if self._gateway_config.upstream_api_key:
                api_keys_by_agent[up_id] = self._gateway_config.upstream_api_key
        vault_card = self._deep_vault.build_agent_card()
        if vault_card is not None:
            cards.append(vault_card)

        http_probe = make_http_health_probe(timeout_ms=350) if self._check_worker_health else None

        def _composite_health_probe(card: AgentCapabilityCard) -> bool:
            if card.agent_id == "local.ssd.deep_vault":
                return self._deep_vault.is_available()
            return True if http_probe is None else http_probe(card)

        base_transport = OpenAIWorkerTransport(
            api_keys_by_agent=api_keys_by_agent,
            timeout_sec=self._gateway_config.upstream_timeout_sec,
        )

        def _composite_worker_transport(card: AgentCapabilityCard, packet: DelegationRequestPacket) -> Any:
            if card.agent_id == "local.ssd.deep_vault":
                t_lang = "en" if str(self._persona_id or "").lower().startswith("en") else "ja"
                try:
                    self._hud_bus.publish(
                        event_type="vault_lookup_started",
                        speaker_label="SSD Deep Vault",
                        source_text=packet.goal[:160],
                        committed_text="書庫（SSD Deep Vault）から専門知識を照会しています...",
                        persona_id=self._persona_id,
                        emotion_hint="thinking",
                        ttl_ms=5000,
                    )
                except Exception:
                    pass
                v_out = self._deep_vault.query_structured_knowledge(
                    packet.goal,
                    context_hints=packet.distilled_context,
                    target_lang=t_lang,
                    privacy_level=card.privacy_level,
                )
                raw_content = str(v_out.get("raw_content") or "")
                parsed_v = parse_vault_extraction(raw_content, fallback_query=packet.goal)
                from poc_a_router.host_fsm import DelegationWorkerResponse

                return DelegationWorkerResponse(
                    key_points=list(parsed_v.answer_points) or [raw_content[:300]],
                    summary=parsed_v.topic_title,
                    raw_vault_json=raw_content,
                    teacher_model=str(v_out.get("teacher_model") or self._deep_vault.get_status().get("active_preset", "")),
                )
            return base_transport(card, packet)

        def _on_vault_crystallized(ev_info: dict[str, Any]) -> None:
            self._deep_vault.record_crystallization_stats(
                chunks_added=int(ev_info.get("chunks_written", 0)),
                sanitizations=int(ev_info.get("sanitizations_applied", 0)),
                blocks=int(ev_info.get("cjk_blocks", 0)),
            )
            if ev_info.get("ok"):
                try:
                    self._hud_bus.publish(
                        event_type="vault_crystallized",
                        speaker_label="SSD Deep Vault",
                        source_text=str(ev_info.get("topic_slug") or ""),
                        committed_text=(
                            f"書庫から調べて記憶カートリッジ({ev_info.get('topic_slug')}, "
                            f"{ev_info.get('chunks_written')}チャンク)にまとめておいたよ！"
                        ),
                        persona_id=self._persona_id,
                        emotion_hint="warm",
                        ttl_ms=6500,
                    )
                except Exception:
                    pass

        effective_blender = mount.engram_blender
        if hasattr(self._core, "get_engram_accelerator"):
            try:
                accel_blender = self._core.get_engram_accelerator()
                if accel_blender is not None:
                    effective_blender = accel_blender
            except Exception:
                pass
        matcher = AgentCardMatcher(cards, health_probe=_composite_health_probe)
        fsm = HostRouterFSM(
            core=self._core,
            matcher=matcher,
            worker_transport=_composite_worker_transport,
            engram_blender=effective_blender,
            readonly_l2_dbs=mount.readonly_dbs,
            overlay_crystallized_db=mount.overlay_db,
            direct_delegate=self._gateway_config.direct_delegate,
            cjk_normalizer_fn=self._normalize_cjk_with_npu_52k,
            overlay_mod_dir=self._overlay_mod_dir,
            on_vault_crystallized=_on_vault_crystallized,
        )
        if self._gateway_config.upstream_configured:
            fsm.scrubber = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")
        switch_ms = (time.perf_counter() - t0) * 1000.0

        self._profile_name = profile_name
        self._persona_id = persona_id
        self._load_order = load_order
        self._policy = policy
        self._fsm = fsm
        self._last_hot_swap_ms = switch_ms
        return switch_ms

    def _ensure_mod_shelf_locked(self) -> ModShelfManager:
        """Lazily attach ModShelfManager only when explicitly configured via API (keeps Fixed Mode 0 B)."""
        if self._mod_shelf is None:
            self._mod_shelf = ModShelfManager(
                shelf_dirs=(),
                pinned_mod_ids=self._load_order,
                auto_recall_enabled=False,
                max_auto_mods=3,
                auto_mod_ttl_sec=600.0,
            )
        return self._mod_shelf

    def _evict_auto_mods_locked(self) -> list[str]:
        """Lazily evict expired/overflow auto-paged Mods and release their .egm/.db handles."""
        if self._mod_shelf is None:
            return []
        evicted = self._mod_shelf.evict_expired_and_overflow()
        if evicted:
            self._activate_locked(
                self._profile_name,
                self._persona_id,
                self._mod_shelf.combined_load_order,
            )
        return evicted

    def _active_mods_cover_query_locked(
        self,
        user_query: str,
        q_vec: Sequence[float],
    ) -> bool:
        """Check in < 1 ms (0 LLM tokens) whether currently active Mods genuinely cover this query."""
        assert self._fsm is not None
        q_terms, q_syms = SlimHybridDB.extract_fts_query_terms(user_query)
        q_short = SlimHybridDB._extract_short_cjk_compounds(user_query, include_decomposed=True)
        salient = {t.lower() for t in (*q_terms, *q_short) if len(t) >= 2}
        specific_long_syms = [
            s for s in q_syms
            if len(s) >= 4
            and not s.lower().startswith(("http", "sk-", "ghp_", "akia", "bearer", "users"))
        ]

        # 1. Check active L2 DBs for genuine lexical/symbol coverage (immune to 3-char L1 span collisions)
        any_ro_l2 = False
        if self._fsm.readonly_l2_dbs:
            for db in reversed(self._fsm.readonly_l2_dbs):
                if not db.has_chunks():
                    continue
                any_ro_l2 = True
                hits = db.search_hybrid(user_query, query_vec_256=q_vec, top_k=3)
                if not hits:
                    continue
                top_hay = "\n".join(f"{h.title}\n{h.content}" for h in hits[:2]).lower()
                if specific_long_syms:
                    covered = False
                    for sym in specific_long_syms:
                        sl = sym.lower()
                        if sl in top_hay:
                            covered = True
                            break
                        if "." in sl:
                            parts = [p for p in sl.split(".") if len(p) >= 3]
                            if parts and all(p in top_hay for p in parts):
                                covered = True
                                break
                else:
                    covered = sum(1 for t in salient if t in top_hay) >= 2
                if covered:
                    if self._mod_shelf is not None and db.mod_id:
                        self._mod_shelf.touch_auto_mod(db.mod_id)
                    return True

        # 2. L1-only Mods (no L2 chunks mounted): allow O(1) L1 Engram hit check
        if (not any_ro_l2) and self._fsm.engram_blender is not None:
            hasher = RollingSpanHasher()
            probes = hasher.scan_prompt_text(user_query)
            engram_res = self._fsm.engram_blender.query_probes(probes)
            if engram_res.total_hits > 0:
                if self._mod_shelf is not None:
                    for mid in engram_res.matched_mods:
                        self._mod_shelf.touch_auto_mod(mid)
                return True

        # 3. Check 99_user_crystallized overlay DB (strict symbol match avoids cross-topic hijack)
        if self._fsm.overlay_db is not None and self._fsm.overlay_db.has_chunks():
            if self._fsm.overlay_db.find_verified_delegation(user_query, query_vec_256=q_vec) is not None:
                return True
            ov_hits = self._fsm.overlay_db.search_hybrid(user_query, query_vec_256=q_vec, top_k=2)
            if ov_hits:
                top_hay = f"{ov_hits[0].title}\n{ov_hits[0].content}".lower()
                if specific_long_syms:
                    if any(s.lower() in top_hay for s in specific_long_syms):
                        return True
                elif sum(1 for t in salient if t in top_hay) >= 2:
                    return True

        return False

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            uptime_s = time.perf_counter() - self._started_mono
            avg_tps = (
                (self._stats.throughput_sum_tok_s / self._stats.throughput_samples)
                if self._stats.throughput_samples > 0
                else 0.0
            )
            active_lora_slots, active_cvec_mods, combined_alpha, budget_status = (
                self._collect_active_adapter_telemetry_locked()
            )
            lora_bridge = getattr(self._core, "lora_bridge", None)
            lora_runtime_tel = (
                lora_bridge.get_telemetry() if (lora_bridge is not None and hasattr(lora_bridge, "get_telemetry")) else None
            )
            adapter_hw_mode = (
                lora_runtime_tel.get("adapter_hw_mode") or lora_runtime_tel.get("backend_mode")
                if isinstance(lora_runtime_tel, Mapping)
                else (
                    self._core.get_adapter_hw_mode()
                    if hasattr(self._core, "get_adapter_hw_mode")
                    else "none"
                )
            )
            _active_spec = (
                OFFICIAL_CORE_PROFILES.get(self._core_profile)
                or get_core_profile_by_family(self._active_core_family)
            )
            _core_tier = _active_spec.tier if _active_spec is not None else "S"
            _avail_core_profiles = [sp.to_dict() for sp in OFFICIAL_CORE_PROFILES.values()]
            _engram_residency = (
                self._core.get_engram_residency_status()
                if hasattr(self._core, "get_engram_residency_status")
                else None
            )
            _gpu_mem_dict: dict[str, Any] | None = None
            try:
                from poc_a_router.device_resolver import probe_gpu_memory_info

                _gmi = probe_gpu_memory_info("GPU")
                if _gmi.available:
                    _gpu_mem_dict = _gmi.to_dict()
            except Exception:
                _gpu_mem_dict = None
            return {
                "service_id": "engram-kernel-ai",
                "version": ENGRAM_RELEASE_VERSION,
                "api_version": API_V1_VERSION,
                "egm_abi_version": EGM_ABI_V1_VERSION,
                "aimod_schema_version": AIMOD_SCHEMA_V1_VERSION,
                "status": "ok",
                "ready": True,
                "startup_phase": "ready",
                "model_id": self._model_id,
                "core_profile": self._core_profile,
                "core_tier": _core_tier,
                "active_core_family": self._active_core_family,
                "core_switch_supported": self._core_factory is not None,
                "available_core_profiles": _avail_core_profiles,
                "gpu_memory": _gpu_mem_dict,
                "engram_residency": _engram_residency,
                "engine_mode": self._engine_mode,
                "engine_name": self._engine_name,
                "device": self._device_label,
                "device_info": dict(self._device_info),
                "adapter_hw_mode": adapter_hw_mode,
                "use_triage_head": bool(getattr(self._core, "use_triage_head", False)),
                "triage_fusion_mode": getattr(self._core, "triage_fusion_mode", None),
                "sensor_layer": getattr(self._core, "sensor_layer", None),
                "active_lora_slots": active_lora_slots,
                "active_cvec_mods": active_cvec_mods,
                "combined_lora_alpha": combined_alpha,
                "lora_budget_status": budget_status,
                "lora_runtime": lora_runtime_tel,
                "uptime_s": round(uptime_s, 2),
                "profile": self._profile_name,
                "max_delegation_tier": self._policy.max_delegation_tier,
                "persona": self._persona_id,
                "available_personas": list(DEFAULT_PERSONA_MODS.keys()),
                "mods": list(self._load_order),
                "pinned_mods": (
                    list(self._mod_shelf.pinned_order)
                    if self._mod_shelf is not None
                    else list(self._load_order)
                ),
                "auto_paged_mods": (
                    list(self._mod_shelf.auto_paged_ids) if self._mod_shelf is not None else []
                ),
                "auto_recall_enabled": bool(
                    self._mod_shelf is not None and self._mod_shelf.auto_recall_enabled
                ),
                "shelf_mod_count": (
                    len(self._mod_shelf.catalog.entries) if self._mod_shelf is not None else 0
                ),
                "quarantined_mod_count": (
                    len(self._mod_shelf.catalog.quarantined) if self._mod_shelf is not None else 0
                ),
                "overlay_mounted": self._loader._overlay_db is not None,
                "registered_mods": sorted(self._loader._registered.keys()),
                "last_hot_swap_ms": round(self._last_hot_swap_ms, 3),
                "stats": {
                    "total_turns": self._stats.total_turns,
                    "l1_engram_hit_turns": self._stats.l1_engram_hit_turns,
                    "l1_engram_hits_total": self._stats.l1_engram_hits_total,
                    "l2_chunk_hit_turns": self._stats.l2_chunk_hit_turns,
                    "l2_chunks_used_total": self._stats.l2_chunks_used_total,
                    "verified_l2_cache_hits": self._stats.verified_l2_cache_hits,
                    "delegated_turns": self._stats.delegated_turns,
                    "auto_recall_turns": self._stats.auto_recall_turns,
                    "last_turn_wall_ms": round(self._stats.last_turn_wall_ms, 2),
                    "last_ttft_ms": round(self._stats.last_ttft_ms, 2),
                    "last_tpot_ms": round(self._stats.last_tpot_ms, 2),
                    "last_throughput_tok_s": round(self._stats.last_throughput_tok_s, 2),
                    "avg_throughput_tok_s": round(avg_tps, 2),
                },
                "memory_mb": _current_process_memory_mb(),
                "gateway": self._gateway_stats.to_dict(config=self._gateway_config),
                "auto_game": self._auto_game_watcher.get_config_and_state(),
                "turbo_status": self._turbo_controller.get_status(),
                "glossary_count": self._glossary.list_entries()["total_count"],
                "voice": self._voice_io.get_lightweight_status(),
                "scheduler": self._scheduler.get_status(),
                "deep_vault": self._deep_vault.get_status(),
                "async_jobs": self._job_registry.get_status_summary(),
            }

    @property
    def job_registry(self) -> BackgroundJobRegistry:
        return self._job_registry

    def submit_async_job(
        self,
        body: Mapping[str, Any],
        *,
        header_npc_id: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise ValueError("Request body must be a JSON object")
        query = str(body.get("query") or body.get("prompt") or "").strip()
        if not query:
            raise ValueError("Field 'query' is required and must be non-empty")
        npc_id = normalize_npc_id(
            body.get("npc_id") or body.get("character_id"),
            header_npc_id=header_npc_id,
            model=body.get("model"),
        )
        persona = str(body.get("persona") or self._persona_id).strip() or self._persona_id
        preferred_lane = body.get("worker_lane") or body.get("preferred_lane")
        raw_depth = body.get("delegation_depth", 0)
        if isinstance(raw_depth, bool):
            raise ValueError("Field 'delegation_depth' must be integer 0 (not boolean)")
        try:
            depth = int(raw_depth)
        except Exception as exc:
            raise ValueError("Field 'delegation_depth' must be an integer") from exc
        parent_job_id = body.get("parent_job_id")
        return self._job_registry.submit_job(
            query=query,
            title=str(body["title"]) if body.get("title") is not None else None,
            persona_id=persona,
            npc_id=npc_id,
            preferred_lane=str(preferred_lane) if preferred_lane is not None else None,
            metadata=body.get("metadata") if isinstance(body.get("metadata"), Mapping) else None,
            delegation_depth=depth,
            parent_job_id=str(parent_job_id) if parent_job_id is not None else None,
        )

    def list_async_jobs(self, *, state: str | None = None, limit: int = 50) -> dict[str, Any]:
        return self._job_registry.list_jobs(state=state, limit=limit)

    def get_async_job(self, job_id: str) -> dict[str, Any]:
        return self._job_registry.get_job(job_id)

    def cancel_async_job(self, job_id: str) -> dict[str, Any]:
        return self._job_registry.cancel_job(job_id)

    def get_ready_job_notifications(self, *, flush: bool = True, consume: bool = False) -> dict[str, Any]:
        return self._job_registry.get_ready_notifications(flush=flush, consume=consume)

    def get_turn_taking_state(self) -> dict[str, Any]:
        return {"status": "ok", "turn_taking_gate": self._job_registry.turn_taking_gate.get_state()}

    def update_turn_taking_state(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(body, Mapping):
            raise ValueError("Request body must be a JSON object")

        def _opt_bool(key: str, default: bool | None = None) -> bool | None:
            if key not in body or body[key] is None:
                return default
            val = body[key]
            if not isinstance(val, bool):
                raise ValueError(f"Field '{key}' must be a boolean")
            return val

        min_gap = body.get("min_silence_gap_sec")
        return self._job_registry.update_turn_taking_state(
            vad_speaking=_opt_bool("vad_speaking"),
            tts_playing=_opt_bool("tts_playing"),
            presence_mode=str(body["presence_mode"]) if body.get("presence_mode") is not None else None,
            min_silence_gap_sec=min_gap,
            speech_ended_now=bool(_opt_bool("speech_ended_now", False)),
            flush=bool(_opt_bool("flush", True)),
        )

    def introspect_mods(
        self,
        *,
        mod_id: str | None = None,
        include_shelf: bool = True,
    ) -> dict[str, Any]:
        """Return PII-safe structural metadata for mounted, registered, and shelf `.aimod` cartridges."""
        target_id = str(mod_id).strip() if mod_id is not None and str(mod_id).strip() else None
        with self._lock:
            active_set = set(self._load_order)
            pinned_set = (
                set(self._mod_shelf.pinned_order) if self._mod_shelf is not None else set(self._load_order)
            )
            auto_paged_set = (
                set(self._mod_shelf.auto_paged_ids) if self._mod_shelf is not None else set()
            )
            records: dict[str, dict[str, Any]] = {}

            def _summarize_mod(mid: str, mod_dir: Path, manifest: Mapping[str, Any], *, source: str) -> dict[str, Any]:
                mod_kind = str(manifest.get("mod_kind") or ("roleplay_world" if is_roleplay_world_manifest(manifest) else "knowledge"))
                components = {
                    "has_egm": bool(list(mod_dir.glob("*.egm"))) if mod_dir.is_dir() else False,
                    "has_db": bool(list(mod_dir.glob("*.db"))) if mod_dir.is_dir() else False,
                    "has_lora": (
                        (mod_dir / "adapter_lora.safetensors").is_file()
                        or (mod_dir / "adapter_lora.npz").is_file()
                        or (mod_dir / "adapters").is_dir()
                    ) if mod_dir.is_dir() else False,
                    "has_cvec": (
                        (mod_dir / "control_vector.npy").is_file()
                        or (mod_dir / "control_vector.bin").is_file()
                    ) if mod_dir.is_dir() else False,
                    "has_persona_rules": (mod_dir / "persona_rules.json").is_file() if mod_dir.is_dir() else False,
                    "has_dialogue_bank": (mod_dir / "dialogue_bank.json").is_file() if mod_dir.is_dir() else False,
                    "has_utterance_bridge": (mod_dir / "utterance_bridge.json").is_file() if mod_dir.is_dir() else False,
                    "has_roster_cards": (mod_dir / "roster_cards.json").is_file() if mod_dir.is_dir() else False,
                }
                rp_cfg = manifest.get("roleplay") if isinstance(manifest.get("roleplay"), Mapping) else {}
                return {
                    "mod_id": mid,
                    "display_name": str(manifest.get("display_name") or manifest.get("name") or mid),
                    "mod_kind": mod_kind,
                    "version": str(manifest.get("version") or "0.1.0"),
                    "manifest_version": str(manifest.get("manifest_version") or "0.1"),
                    "override_mode": str(manifest.get("override_mode") or "blend"),
                    "active": mid in active_set,
                    "pinned": mid in pinned_set,
                    "auto_paged": mid in auto_paged_set,
                    "source": source,
                    "dialogue_bank_mode": str(rp_cfg.get("dialogue_bank_mode") or "") if rp_cfg else None,
                    "components": components,
                    "pure_data_verified": True,
                }

            for mid, reg in self._loader._registered.items():
                if target_id and mid != target_id:
                    continue
                records[mid] = _summarize_mod(mid, Path(reg.root_dir), reg.manifest, source="registered")

            if include_shelf and self._mod_shelf is not None:
                for mid, entry in self._mod_shelf.catalog.entries.items():
                    if target_id and mid != target_id:
                        continue
                    if mid not in records:
                        records[mid] = _summarize_mod(mid, Path(entry.path), entry.manifest, source="shelf")

            if target_id and target_id not in records:
                raise KeyError(f"Mod not found: {target_id!r}")

            items = [records[k] for k in sorted(records.keys())]
            out = {
                "status": "ok",
                "profile": self._profile_name,
                "persona": self._persona_id,
                "active_load_order": list(self._load_order),
                "total": len(items),
                "mods": items,
            }
            return deep_scrub_obj(out)

    @property
    def scheduler(self) -> PreemptibleNPUScheduler:
        return self._scheduler

    @property
    def multiplexer(self) -> NPCRequestMultiplexer:
        return self._multiplexer

    def get_scheduler_status(self) -> dict[str, Any]:
        st = self._scheduler.get_status()
        st["multiplexer"] = self._multiplexer.get_status()
        return st

    def get_gateway_stats(self) -> dict[str, Any]:
        with self._lock:
            return self._gateway_stats.to_dict(config=self._gateway_config)

    def configure_gateway(
        self,
        *,
        upstream_url: str | None = None,
        clear_upstream_url: bool = False,
        upstream_model: str | None = None,
        upstream_tier: int | None = None,
        upstream_api_key: str | None = None,
        force_pii_scrub: bool | None = None,
        passthrough_char_threshold: int | None = None,
        upstream_timeout_sec: float | None = None,
        direct_delegate: bool | None = None,
        tools_triage_mode: str | None = None,
        reset_stats: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            need_reactivate = False
            if clear_upstream_url:
                self._gateway_config.upstream_url = None
                need_reactivate = True
            elif upstream_url is not None:
                cleaned = str(upstream_url).strip()
                if cleaned and not cleaned.startswith(("http://", "https://")):
                    raise ValueError(f"Invalid upstream_url (must start with http:// or https://): {upstream_url!r}")
                self._gateway_config.upstream_url = cleaned or None
                need_reactivate = True

            if upstream_model is not None:
                m_str = str(upstream_model).strip()
                if not m_str:
                    raise ValueError("upstream_model must not be empty")
                self._gateway_config.upstream_model = m_str
                need_reactivate = True

            if upstream_tier is not None:
                t_val = int(upstream_tier)
                if t_val not in (1, 2, 3):
                    raise ValueError("upstream_tier must be 1, 2, or 3")
                self._gateway_config.upstream_tier = t_val
                need_reactivate = True

            if upstream_api_key is not None:
                self._gateway_config.upstream_api_key = str(upstream_api_key)
                need_reactivate = True

            if force_pii_scrub is not None:
                self._gateway_config.force_pii_scrub = bool(force_pii_scrub)
                need_reactivate = True

            if passthrough_char_threshold is not None:
                thr = int(passthrough_char_threshold)
                if thr < 0:
                    raise ValueError("passthrough_char_threshold must be >= 0")
                self._gateway_config.passthrough_char_threshold = thr

            if upstream_timeout_sec is not None:
                to_s = float(upstream_timeout_sec)
                if to_s <= 0.0:
                    raise ValueError("upstream_timeout_sec must be > 0")
                self._gateway_config.upstream_timeout_sec = to_s
                need_reactivate = True

            if direct_delegate is not None:
                self._gateway_config.direct_delegate = bool(direct_delegate)
                if self._fsm is not None:
                    self._fsm.direct_delegate = self._gateway_config.direct_delegate

            if tools_triage_mode is not None:
                tm = str(tools_triage_mode).strip().lower()
                if tm not in VALID_TOOLS_TRIAGE_MODES:
                    raise ValueError(
                        f"Unknown tools_triage_mode {tools_triage_mode!r}; expected one of {sorted(VALID_TOOLS_TRIAGE_MODES)}"
                    )
                self._gateway_config.tools_triage_mode = tm

            if reset_stats:
                self._gateway_stats.reset()

            if need_reactivate:
                self._activate_locked(self._profile_name, self._persona_id, self._load_order)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            res = self._gateway_stats.to_dict(config=self._gateway_config)
            res["config_elapsed_ms"] = round(elapsed_ms, 3)
            return res

    def get_models_payload(self) -> dict[str, Any]:
        with self._lock:
            created_ts = int(self._started_at)
            items: list[dict[str, Any]] = [
                {
                    "id": self._model_id,
                    "object": "model",
                    "created": created_ts,
                    "owned_by": "engram-kernel-ai",
                    "device": self._device_label,
                    "mod_kind": "core",
                }
            ]
            seen_ids: set[str] = {self._model_id}

            def _append_mod_models(mod_id: str, mod_path: Path, manifest: Mapping[str, Any]) -> None:
                mk = str(manifest.get("mod_kind") or (manifest.get("conversation_meta") or {}).get("mod_kind") or "knowledge")
                dname = str(manifest.get("display_name") or mod_id)
                aliases: list[str] = []
                raw_aliases = manifest.get("model_aliases")
                if isinstance(raw_aliases, (list, tuple)):
                    aliases.extend(str(a).strip() for a in raw_aliases if str(a).strip())
                if is_roleplay_world_manifest(manifest):
                    stem = mod_path.stem.strip()
                    if stem and stem not in aliases:
                        aliases.append(stem)
                for candidate_id in (*aliases, mod_id):
                    if candidate_id and candidate_id not in seen_ids:
                        seen_ids.add(candidate_id)
                        items.append(
                            {
                                "id": candidate_id,
                                "object": "model",
                                "created": created_ts,
                                "owned_by": "engram-kernel-ai",
                                "device": self._device_label,
                                "mod_id": mod_id,
                                "mod_kind": mk,
                                "display_name": dname,
                            }
                        )

            for mid in self._load_order:
                reg = self._loader._registered.get(mid)
                if reg is not None:
                    _append_mod_models(mid, reg.root_dir, reg.manifest)

            if self._mod_shelf is not None:
                for entry in self._mod_shelf.catalog.entries.values():
                    _append_mod_models(entry.mod_id, entry.path, entry.manifest)

            return {
                "object": "list",
                "data": items,
            }

    def _matches_model_token(self, token: str, mod_id: str, mod_path: Path, manifest: Mapping[str, Any]) -> bool:
        tok_low = token.strip().lower()
        if not tok_low:
            return False
        if tok_low == mod_id.strip().lower():
            return True
        if tok_low == mod_path.stem.strip().lower():
            return True
        raw_aliases = manifest.get("model_aliases")
        if isinstance(raw_aliases, (list, tuple)):
            for a in raw_aliases:
                if tok_low == str(a).strip().lower():
                    return True
        return False

    def _resolve_roleplay_target_locked(
        self,
        requested_model: str | None,
    ) -> tuple[str | None, Path | None, dict[str, Any] | None]:
        """Resolve & auto-prioritize a `roleplay_world` `.aimod` from mounted mods or ModShelf."""
        req = str(requested_model or "").strip()

        # 1. Explicit model="<mod_id>" / alias resolution (mounted first, then ModShelf)
        if req and req.lower() not in (self._model_id.lower(), "default", "local", "engram-local"):
            for mid, reg in self._loader._registered.items():
                if self._matches_model_token(req, mid, reg.root_dir, reg.manifest):
                    if mid not in self._load_order or (self._load_order and self._load_order[0] != mid):
                        new_order = tuple([mid, *[m for m in self._load_order if m != mid]])
                        self._activate_locked(self._profile_name, self._persona_id, new_order)
                    if is_roleplay_world_manifest(reg.manifest):
                        return mid, reg.root_dir, reg.manifest
                    return None, None, None

            if self._mod_shelf is not None:
                for entry in self._mod_shelf.catalog.entries.values():
                    if self._matches_model_token(req, entry.mod_id, entry.path, entry.manifest):
                        AimodLoader.verify_pure_data_safety(entry.path)
                        if entry.mod_id not in self._loader._registered:
                            self._loader.register_mod(entry.path)
                        new_order = tuple([entry.mod_id, *[m for m in self._load_order if m != entry.mod_id]])
                        self._activate_locked(self._profile_name, self._persona_id, new_order)
                        reg_now = self._loader._registered.get(entry.mod_id)
                        if reg_now is not None and is_roleplay_world_manifest(reg_now.manifest):
                            return entry.mod_id, reg_now.root_dir, reg_now.manifest
                        return None, None, None

        # 2. Fallback: active mounted `roleplay_world` mod in current load_order
        for mid in self._load_order:
            reg = self._loader._registered.get(mid)
            if reg is not None and is_roleplay_world_manifest(reg.manifest):
                return mid, reg.root_dir, reg.manifest
        return None, None, None

    def _resolve_roleplay_mod_lora_spec_locked(
        self,
        rp_mod_id: str,
        rp_mod_dir: Path | None,
        rp_manifest: Mapping[str, Any] | None,
    ) -> tuple[tuple[str, Path, float], str, bool] | None:
        """Resolve `((mod_id, peft_path, alpha), slot_role, isolate_slots)` for a `roleplay_world` `.aimod`."""
        if rp_mod_dir is None or not isinstance(rp_manifest, Mapping):
            return None
        comps = rp_manifest.get("components")
        if not isinstance(comps, Mapping):
            return None
        lora_cfg = comps.get("sidecar_lora")
        if not isinstance(lora_cfg, Mapping):
            return None

        try:
            default_alpha = float(lora_cfg.get("default_alpha", 0.75))
        except (TypeError, ValueError):
            default_alpha = 0.75
        slot_role = str(lora_cfg.get("slot_role") or "base_lang").strip().lower()
        if slot_role not in ("base_lang", "domain"):
            slot_role = "base_lang"
        isolate_slots = bool(lora_cfg.get("isolate_slots", True))

        mod_root = Path(rp_mod_dir).resolve()
        active_fam = str(self._active_core_family or "").strip()
        family_slug = active_fam.lower().replace("_", "-")
        fam_dirs: list[Path] = []
        if family_slug:
            fam_dirs.append(mod_root / "adapters" / family_slug)
        if active_fam and active_fam != family_slug:
            fam_dirs.append(mod_root / "adapters" / active_fam)

        target_abi = rp_manifest.get("target_abi")
        target_fam_raw = (
            str(target_abi.get("core_family", "any"))
            if isinstance(target_abi, Mapping)
            else "any"
        )
        target_fam_slug = target_fam_raw.strip().lower().replace("_", "-")
        direct_path_compatible = target_fam_slug in ("", "any", family_slug)

        candidates: list[Path] = []
        peft_fname = str(lora_cfg.get("peft_filename") or "").strip()
        if peft_fname:
            for fdir in fam_dirs:
                candidates.append(fdir / peft_fname)
        rel_path = str(lora_cfg.get("path") or "").strip()
        if rel_path:
            p_rel = mod_root / rel_path
            if p_rel.is_dir():
                if family_slug:
                    candidates.append(p_rel / family_slug / (peft_fname or "peft_lora.safetensors"))
                if active_fam and active_fam != family_slug:
                    candidates.append(p_rel / active_fam / (peft_fname or "peft_lora.safetensors"))
                if direct_path_compatible:
                    candidates.append(p_rel / "peft_lora.safetensors")
            elif direct_path_compatible:
                candidates.append(p_rel)
        for fdir in fam_dirs:
            for fname in ("peft_lora.safetensors", "adapter_model.safetensors", "sidecar_lora.safetensors"):
                candidates.append(fdir / fname)

        from poc_b_socket.ov_lora_runtime import resolve_peft_lora_companion

        seen: set[str] = set()
        for cand in candidates:
            try:
                resolved = cand.resolve()
                resolved.relative_to(mod_root)
            except Exception:
                continue
            key = str(resolved)
            if key in seen:
                continue
            seen.add(key)
            if not resolved.is_file():
                continue
            peft_p = resolve_peft_lora_companion(resolved)
            if peft_p is not None and peft_p.is_file():
                try:
                    peft_res = peft_p.resolve()
                    peft_res.relative_to(mod_root)
                except Exception:
                    continue
                return ((str(rp_mod_id), peft_res, default_alpha), slot_role, isolate_slots)
        return None

    def _any_mounted_db_contains_long_symbol_locked(self, long_syms: Sequence[str]) -> bool:
        """Fast SQLite FTS/LIKE check across all mounted L2 & overlay DBs for >=6-char symbols."""
        assert self._fsm is not None
        if not long_syms:
            return True
        dbs = list(self._fsm.readonly_l2_dbs)
        if self._fsm.overlay_db is not None:
            dbs.append(self._fsm.overlay_db)
        for db in dbs:
            if not db.has_chunks():
                continue
            for sym in long_syms:
                sl = sym.lower()
                try:
                    row = db.conn.execute(
                        "SELECT 1 FROM chunks WHERE lower(title) LIKE ? OR lower(content) LIKE ? LIMIT 1",
                        (f"%{sl}%", f"%{sl}%"),
                    ).fetchone()
                    if row is not None:
                        return True
                    if "." in sl:
                        parts = [p for p in sl.split(".") if len(p) >= 3]
                        if len(parts) >= 2:
                            cond = " AND ".join("(lower(title) LIKE ? OR lower(content) LIKE ?)" for _ in parts)
                            params: list[str] = []
                            for p in parts:
                                params.extend([f"%{p}%", f"%{p}%"])
                            row2 = db.conn.execute(
                                f"SELECT 1 FROM chunks WHERE {cond} LIMIT 1",
                                tuple(params),
                            ).fetchone()
                            if row2 is not None:
                                return True
                except Exception:
                    continue
        return False

    def _l2_contains_any_long_symbol_locked(
        self,
        long_syms: Sequence[str],
        chunk_ids: Sequence[str],
    ) -> bool:
        """Check in < 0.5 ms whether any referenced L2/overlay chunk actually defines the queried symbol."""
        assert self._fsm is not None
        if not long_syms or not chunk_ids:
            return False
        sym_lows = [s.lower() for s in long_syms]
        placeholders = ",".join("?" for _ in chunk_ids)
        dbs = list(self._fsm.readonly_l2_dbs)
        if self._fsm.overlay_db is not None:
            dbs.append(self._fsm.overlay_db)
        for db in dbs:
            try:
                rows = db.conn.execute(
                    f"SELECT title, content FROM chunks WHERE chunk_id IN ({placeholders})",
                    tuple(chunk_ids),
                ).fetchall()
            except Exception:
                continue
            for title, content in rows:
                hay = f"{title}\n{content}".lower()
                for sym in sym_lows:
                    if sym in hay:
                        return True
                    if "." in sym:
                        parts = [p for p in sym.split(".") if len(p) >= 3]
                        if parts and all(p in hay for p in parts):
                            return True
        return False

    def _has_clear_local_l1_hit_locked(self, query_text: str) -> bool:
        """0-token check whether mounted L1 Engram or ModShelf has a clear specification hit."""
        assert self._fsm is not None
        hasher = RollingSpanHasher()
        probes = hasher.scan_prompt_text(query_text)
        if self._fsm.engram_blender is not None:
            res = self._fsm.engram_blender.query_probes(probes)
            if res.total_hits > 0:
                return True
        if self._mod_shelf is not None and self._mod_shelf.auto_recall_enabled:
            matches = self._mod_shelf.lookup_shelf(query_text, max_results=1)
            if matches and matches[0].score >= 1.15:
                return True
        return False

    def mount_roster_aimod(self, mod_dir: str | Path, *, replace: bool = True) -> list[str]:
        """Load a pure-data `model_roster.aimod` cartridge into the active `AgentCardMatcher`."""
        with self._lock:
            if self._fsm is None:
                raise RuntimeError("Kernel FSM is not initialized")
            return sync_matcher_from_roster_aimod(self._fsm.matcher, mod_dir, replace=replace)

    def _execute_passthrough_and_record(
        self,
        *,
        payload: dict[str, Any],
        messages: list[Any],
        config: GatewayConfig,
        guard_decision: PassthroughDecision,
        active_policy: RoutingPolicyProfile,
        active_persona: str,
        allow_upstream: bool,
        crystallize_pure_qa: bool = False,
        user_query_for_cryst: str = "",
        q_vec_for_cryst: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        resp_pt, ek_meta_pt = forward_passthrough_to_upstream(
            payload=payload,
            config=config,
            guard_decision=guard_decision,
            model_id=str(payload.get("model") or self._model_id),
            profile_name=active_policy.profile_name,
            persona_id=active_persona,
            allow_upstream=allow_upstream,
            matcher=self._fsm.matcher if self._fsm is not None else None,
            delegation_req=(
                _infer_delegation_metadata(
                    extract_last_user_query(messages),
                    has_image_input=has_multimodal_image_input(messages),
                )[0]
                if self._fsm is not None and self._fsm.matcher.cards
                else None
            ),
            policy=active_policy,
        )
        ek_meta_pt["direct_delegate_used"] = False
        ek_meta_pt["tools_triage_mode"] = config.tools_triage_mode
        route_enum = GatewayRoute(str(ek_meta_pt["gateway_route"]))
        q_preview = extract_last_user_query(messages) or f"[{route_enum.value}]"
        ch0_msg = (resp_pt.get("choices") or [{}])[0].get("message", {})
        ans_preview = str(ch0_msg.get("content") or "")
        has_tool_calls = bool(ch0_msg.get("tool_calls") or ch0_msg.get("function_call"))
        if not ans_preview and ch0_msg.get("tool_calls"):
            ans_preview = f"[tool_calls: {len(ch0_msg['tool_calls'])}] " + json.dumps(
                ch0_msg["tool_calls"][0].get("function", {}), ensure_ascii=False
            )

        with self._lock:
            # Stage-11 Track 11-A/11-C: When a qa_intercept fallback gets a pure, verified
            # specification answer (no tool_calls) for a symbol-bearing unknown query, scrub PII
            # and crystallize it into 99_user_crystallized so Pass-2 absorbs locally with 0-Network.
            if (
                crystallize_pure_qa
                and route_enum == GatewayRoute.PASSTHROUGH_TOOL
                and (not has_tool_calls)
                and ans_preview.strip()
                and (not is_abstention_answer(ans_preview))
                and user_query_for_cryst.strip()
                and self._loader._overlay_db is not None
                and (not self._loader._overlay_db.readonly)
            ):
                _, q_syms_c = SlimHybridDB.extract_fts_query_terms(user_query_for_cryst)
                long_syms_c = [
                    s for s in q_syms_c
                    if len(s) >= 6
                    and not s.lower().startswith(("http", "sk-", "ghp_", "akia", "bearer", "users"))
                    and ("/" not in s)
                    and ("\\" not in s)
                ]
                if long_syms_c:
                    pkt_check = DelegationRequestPacket(
                        request_id="qa_intercept_cryst",
                        mode="SYNTHESIZE",
                        goal=user_query_for_cryst,
                        distilled_context=[],
                        constraints=[],
                        privacy_scrubbed=bool(ek_meta_pt.get("pii_scrubbed", False)),
                    )
                    resp_check = DelegationWorkerResponse(
                        key_points=[ans_preview],
                        summary=ans_preview[:240],
                    )
                    if default_verification_gate(pkt_check, resp_check):
                        c_scrubber = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")
                        p_goal, p_sess = c_scrubber.scrub_text(user_query_for_cryst)
                        p_ans, p_sess = c_scrubber.scrub_text(ans_preview, p_sess)
                        p_orig, _ = c_scrubber.scrub_text(user_query_for_cryst, p_sess)
                        self._loader._overlay_db.record_verified_delegation(
                            query_text=p_goal,
                            distilled_answer=p_ans,
                            worker_agent_id=config.upstream_model,
                            domain_tag="general",
                            vec_256=q_vec_for_cryst,
                            original_query=p_orig,
                        )
                        ek_meta_pt["verified_and_cached"] = True

            self._stats.total_turns += 1
            self._stats.last_turn_wall_ms = float(ek_meta_pt.get("turn_wall_ms") or 0.0)
            if route_enum in (GatewayRoute.PASSTHROUGH_TOOL, GatewayRoute.PASSTHROUGH_COMPLEX):
                self._stats.delegated_turns += 1
            self._gateway_stats.record(
                route=route_enum,
                upstream_called=bool(ek_meta_pt.get("upstream_called", False)),
                pii_scrubbed=bool(ek_meta_pt.get("pii_scrubbed", False)),
                redacted_secret_count=int(ek_meta_pt.get("redacted_secret_count", 0)),
                query_chars=guard_decision.total_message_chars,
                answer_chars=len(ans_preview),
                tokens_generated=int(ek_meta_pt.get("tokens_generated", 0)),
            )
            self._turn_seq += 1
            self._telemetry_ring.append(
                {
                    "turn_id": self._turn_seq,
                    "timestamp": round(time.time(), 3),
                    "query_preview": q_preview[:240],
                    "answer_preview": ans_preview[:360],
                    "active_mods": list(self._load_order),
                    **ek_meta_pt,
                }
            )
        return resp_pt

    def handle_chat_completion(
        self,
        payload: dict[str, Any],
        *,
        header_priority: str | None = None,
        header_npc_id: str | None = None,
        allow_async_job_fastpath: bool = True,
    ) -> dict[str, Any]:
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Field 'messages' must be a non-empty list")

        priority = parse_npu_priority(
            payload.get("priority"),
            header_value=header_priority,
            default=NPUPriority.P1_INTERACTIVE,
        )
        npc_id = normalize_npc_id(
            payload.get("npc_id") or payload.get("character_id"),
            header_npc_id=header_npc_id,
            model=payload.get("model"),
        )

        req_persona = payload.get("persona")
        req_profile = payload.get("profile")
        if req_profile is not None and str(req_profile) not in DAEMON_PRESET_POLICIES:
            raise ValueError(
                f"Unknown override profile {req_profile!r}; choose from {list(DAEMON_PRESET_POLICIES.keys())}"
            )
        req_allow_upstream = payload.get("ek_allow_upstream", True)
        if not isinstance(req_allow_upstream, bool):
            req_allow_upstream = bool(req_allow_upstream)

        # Stage-28 Fast-Path 1: Deterministic connection test probe (e.g. "Reply with the one word READY.")
        probe_word = detect_connection_test_probe(messages)
        if probe_word is not None:
            ek_meta_probe = {
                "action": ActionType.ANSWER.value,
                "gateway_route": GatewayRoute.ROLEPLAY_WORLD.value,
                "rp_subroute": "connection_probe",
                "dialogue_source": "bypass_route",
                "matched_topic_id": None,
                "bank_lookup_ms": 0.0,
                "lora_active": False,
                "lora_alpha": 0.0,
                "upstream_called": False,
                "upstream_error": None,
                "degraded": False,
                "test_probe": True,
                "turn_wall_ms": 0.1,
                "profile": str(req_profile or self._profile_name),
                "persona": str(req_persona or self._persona_id),
            }
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": str(payload.get("model") or self._model_id),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": probe_word},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 1, "total_tokens": 1},
                "ek_meta": ek_meta_probe,
            }

        # Stage-35 Fast-Path 1b/1c: Track C Async Dual-Brain job submission & 0 ms live progress inquiry
        last_user_text = ""
        for _m in reversed(messages):
            if isinstance(_m, Mapping) and str(_m.get("role", "")).lower() == "user":
                last_user_text = str(_m.get("content") or "").strip()
                break

        explicit_async_job = bool(payload.get("async_job", False))
        auto_async_triage = bool(payload.get("auto_async_triage", False))
        job_summary_now = self._job_registry.get_status_summary() if allow_async_job_fastpath else {"active_jobs": 0, "total_jobs": 0}
        triage_track_c = (
            classify_async_dual_brain_intent(
                last_user_text,
                active_job_count=int(job_summary_now["active_jobs"]),
                recent_job_count=int(job_summary_now["total_jobs"]),
            )
            if (allow_async_job_fastpath and (explicit_async_job or auto_async_triage or int(job_summary_now["total_jobs"]) > 0))
            else {"intent": "normal_realtime", "triage_ms": 0.0}
        )

        if allow_async_job_fastpath and (explicit_async_job or (auto_async_triage and triage_track_c["intent"] == "heavy_async_task")):
            job_resp = self.submit_async_job(
                {
                    "query": last_user_text or "background task",
                    "title": payload.get("job_title"),
                    "persona": req_persona or self._persona_id,
                    "npc_id": npc_id,
                    "worker_lane": payload.get("worker_lane"),
                    "delegation_depth": payload.get("delegation_depth", 0),
                    "parent_job_id": payload.get("parent_job_id"),
                },
                header_npc_id=header_npc_id,
            )
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": str(payload.get("model") or self._model_id),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": job_resp["ack_text"]},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": max(1, len(job_resp["ack_text"]) // 2), "total_tokens": max(1, len(job_resp["ack_text"]) // 2)},
                "ek_meta": {
                    "action": ActionType.ANSWER.value,
                    "gateway_route": "async_dual_brain",
                    "async_job_id": job_resp["job_id"],
                    "job_state": job_resp["state"],
                    "worker_lane": job_resp["worker_lane"],
                    "worker_id": job_resp["worker_id"],
                    "ack_latency_ms": job_resp["ack_latency_ms"],
                    "job_blocking_ms": 0.0,
                    "upstream_called": False,
                    "turn_wall_ms": job_resp["ack_latency_ms"],
                    "profile": str(req_profile or self._profile_name),
                    "persona": str(req_persona or self._persona_id),
                },
            }

        if allow_async_job_fastpath and int(job_summary_now["total_jobs"]) > 0 and triage_track_c["intent"] == "progress_inquiry":
            t_prog0 = time.perf_counter()
            prog_reply, prog_snap = self._job_registry.format_progress_reply(
                persona_id=str(req_persona or self._persona_id)
            )
            prog_ms = round((time.perf_counter() - t_prog0) * 1000.0, 3)
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": str(payload.get("model") or self._model_id),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": prog_reply},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": max(1, len(prog_reply) // 2), "total_tokens": max(1, len(prog_reply) // 2)},
                "ek_meta": {
                    "action": ActionType.ANSWER.value,
                    "gateway_route": "async_job_progress",
                    "job_blocking_ms": 0.0,
                    "active_job_count": prog_snap["active_count"],
                    "active_jobs": prog_snap["active_jobs"],
                    "one_line_summary": prog_snap["one_line_summary"],
                    "upstream_called": False,
                    "turn_wall_ms": prog_ms,
                    "profile": str(req_profile or self._profile_name),
                    "persona": str(req_persona or self._persona_id),
                },
            }

        # Stage-28 Fast-Path 2: `mod_kind: "roleplay_world"` NPC dialogue engine
        # Bypasses PASSTHROUGH_COMPLEX and technical QA `<|ek_abstain|>` so long game system
        # prompts stay 100% local via PersonaBridge + <2ms background lore injection.
        with self._lock:
            lora_bridge_pre = getattr(self._core, "lora_bridge", None)
            pre_mount = self._loader.active_mount
            def _is_rp_slot(slot_tuple: Any) -> bool:
                if not slot_tuple or not isinstance(slot_tuple, tuple):
                    return False
                reg_m = self._loader._registered.get(str(slot_tuple[0]))
                return bool(reg_m is not None and is_roleplay_world_manifest(reg_m.manifest))

            pre_slot_a: Any = pre_mount.selected_lora_slots.get("base_lang") if pre_mount is not None else None
            pre_slot_b: Any = pre_mount.selected_lora_slots.get("domain") if pre_mount is not None else None
            if _is_rp_slot(pre_slot_a):
                pre_slot_a = None
            if _is_rp_slot(pre_slot_b):
                pre_slot_b = None
            if lora_bridge_pre is not None:
                sa_pre = getattr(lora_bridge_pre, "_slot_a", None)
                sb_pre = getattr(lora_bridge_pre, "_slot_b", None)
                if pre_slot_a is None and sa_pre is not None and getattr(sa_pre, "mod_id", None) and getattr(sa_pre, "peft_path", None):
                    cand_a = (sa_pre.mod_id, sa_pre.peft_path, sa_pre.alpha)
                    if not _is_rp_slot(cand_a):
                        pre_slot_a = cand_a
                if pre_slot_b is None and sb_pre is not None and getattr(sb_pre, "mod_id", None) and getattr(sb_pre, "peft_path", None):
                    cand_b = (sb_pre.mod_id, sb_pre.peft_path, sb_pre.alpha)
                    if not _is_rp_slot(cand_b):
                        pre_slot_b = cand_b
            rp_mod_id, rp_mod_dir, rp_manifest = self._resolve_roleplay_target_locked(payload.get("model"))
        if rp_mod_id is not None:
            with self._multiplexer.acquire_infer(npc_id=npc_id, priority=priority, label="roleplay_world") as lease:
                cb_scope = (
                    self._core.active_token_callback_scope(lambda _sub: not lease.should_abort()[0])
                    if (priority == NPUPriority.P2_BACKGROUND and hasattr(self._core, "active_token_callback_scope"))
                    else None
                )
                if cb_scope is not None:
                    cb_scope.__enter__()
                try:
                    with self._lock:
                        assert self._fsm is not None
                        req_temp = payload.get("temperature")
                        req_max_tok = payload.get("max_tokens")
                        raw_bank_mode = payload.get("dialogue_bank_mode")
                        req_bank_mode = (
                            str(raw_bank_mode).strip().lower()
                            if isinstance(raw_bank_mode, str)
                            and str(raw_bank_mode).strip().lower() in ("auto", "hybrid_bank_first", "anchor_only", "off")
                            else None
                        )
                        lora_bridge = getattr(self._core, "lora_bridge", None)
                        rp_lora_bound = False
                        rp_lora_active = False
                        rp_lora_mod_id: str | None = None
                        rp_lora_alpha: float = 0.0
                        rp_lora_backend_mode: str | None = (
                            str(getattr(lora_bridge, "backend_mode_label", "") or "") or None
                            if lora_bridge is not None
                            else None
                        )
                        saved_slot_a: Any = pre_slot_a
                        saved_slot_b: Any = pre_slot_b
                        try:
                            if lora_bridge is not None and hasattr(lora_bridge, "bind_slots"):
                                rp_lora_spec = self._resolve_roleplay_mod_lora_spec_locked(
                                    rp_mod_id, rp_mod_dir, rp_manifest
                                )
                                if rp_lora_spec is not None:
                                    rp_slot, rp_slot_role, rp_isolate = rp_lora_spec
                                    if rp_isolate:
                                        tmp_a, tmp_b = (rp_slot, None) if rp_slot_role != "domain" else (None, rp_slot)
                                    else:
                                        tmp_a, tmp_b = (
                                            (rp_slot, saved_slot_b)
                                            if rp_slot_role != "domain"
                                            else (saved_slot_a, rp_slot)
                                        )
                                    lora_bridge.bind_slots(slot_a=tmp_a, slot_b=tmp_b)
                                    rp_lora_bound = True
                                    rp_lora_active = bool(
                                        hasattr(lora_bridge, "has_active_neural_lora")
                                        and lora_bridge.has_active_neural_lora()
                                    )
                                    if rp_lora_active:
                                        rp_lora_mod_id = str(rp_slot[0])
                                        rp_lora_alpha = round(float(rp_slot[2]), 4)
                                    else:
                                        rp_lora_backend_mode = (
                                            str(getattr(lora_bridge, "backend_mode_label", "") or "") or rp_lora_backend_mode
                                        )
                                elif saved_slot_a is not None or saved_slot_b is not None:
                                    # Isolate non-LoRA roleplay mods from unrelated resident assistant LoRAs
                                    lora_bridge.bind_slots(slot_a=None, slot_b=None)
                                    rp_lora_bound = True

                            rp_res = self._roleplay_engine.run_turn(
                                core_adapter=self._core,
                                messages=messages,
                                active_mod_id=rp_mod_id,
                                mod_dir=rp_mod_dir,
                                manifest=rp_manifest,
                                dbs=self._fsm.readonly_l2_dbs,
                                requested_temperature=float(req_temp) if req_temp is not None else None,
                                requested_max_tokens=int(req_max_tok) if req_max_tok is not None else None,
                                active_core_family=self._active_core_family,
                                active_model_id=self._model_id,
                                dialogue_bank_mode=req_bank_mode,
                            )
                        finally:
                            if rp_lora_bound and lora_bridge is not None and hasattr(lora_bridge, "bind_slots"):
                                lora_bridge.bind_slots(slot_a=saved_slot_a, slot_b=saved_slot_b)

                        self._stats.total_turns += 1
                        if rp_res.lore_chunk_ids:
                            self._stats.l2_chunk_hit_turns += 1
                            self._stats.l2_chunks_used_total += len(rp_res.lore_chunk_ids)
                        self._stats.last_turn_wall_ms = rp_res.turn_wall_ms
                        self._stats.last_ttft_ms = rp_res.ttft_ms
                        self._stats.last_tpot_ms = rp_res.tpot_ms
                        self._stats.last_throughput_tok_s = rp_res.throughput_tok_s
                        if rp_res.throughput_tok_s > 0.0:
                            self._stats.throughput_sum_tok_s += rp_res.throughput_tok_s
                            self._stats.throughput_samples += 1

                        self._gateway_stats.record(
                            route=GatewayRoute.ROLEPLAY_WORLD,
                            upstream_called=False,
                            pii_scrubbed=False,
                            redacted_secret_count=0,
                            query_chars=compute_messages_char_count(messages),
                            answer_chars=len(rp_res.reply_text),
                            tokens_generated=rp_res.tokens_generated,
                        )
                        persona_meta = rp_res.persona.to_meta_dict() if rp_res.persona is not None else {}
                        # PII-free 1-line live roleplay diagnostic log for launcher console
                        _p_diag = rp_res.persona
                        if _p_diag is not None:
                            from poc_a_router.dialogue_bank import derive_archetype_keys as _derive_arch

                            _diag_arch = (_derive_arch(_p_diag) or ("none",))[0]
                            _diag_cid = _p_diag.character_id or "none"
                            _diag_name = _p_diag.character_name or "none"
                            _diag_gender = _p_diag.gender or "none"
                            _diag_role = _p_diag.role_label or "none"
                        else:
                            _diag_arch = "none"
                            _diag_cid = "none"
                            _diag_name = "none"
                            _diag_gender = "none"
                            _diag_role = "none"
                        print(
                            f"[ek_roleplay] route={getattr(rp_res, 'rp_subroute', 'roleplay_chat')} "
                            f"char_id={_diag_cid} name={_diag_name} gender={_diag_gender} "
                            f"role={_diag_role} arch={_diag_arch} "
                            f"topic={getattr(rp_res, 'matched_topic_id', None) or 'none'} "
                            f"src={getattr(rp_res, 'dialogue_source', 'llm_freeform')} "
                            f"({round(float(rp_res.turn_wall_ms), 1)}ms)",
                            flush=True,
                        )
                        eff_lora_active = bool(
                            rp_lora_active
                            and (not rp_res.is_test_probe)
                            and (not getattr(rp_res, "lora_bypassed", False))
                        )
                        ek_meta_rp = {
                            "action": ActionType.ANSWER.value,
                            "gateway_route": GatewayRoute.ROLEPLAY_WORLD.value,
                            "rp_subroute": getattr(rp_res, "rp_subroute", "roleplay_chat"),
                            "dialogue_source": getattr(rp_res, "dialogue_source", "llm_freeform"),
                            "dialogue_bank_mode": str(
                                getattr(rp_res, "dialogue_bank_mode", None) or req_bank_mode or "auto"
                            ),
                            "matched_topic_id": getattr(rp_res, "matched_topic_id", None),
                            "bank_lookup_ms": round(float(getattr(rp_res, "bank_lookup_ms", 0.0)), 3),
                            "utterance_bridge_hits": int(getattr(rp_res, "utterance_bridge_hits", 0)),
                            "upstream_called": False,
                            "upstream_error": None,
                            "degraded": False,
                            "mod_kind": "roleplay_world",
                            "roleplay_mod_id": rp_res.mod_id,
                            "lora_active": eff_lora_active,
                            "lora_mod_id": rp_lora_mod_id if eff_lora_active else None,
                            "lora_alpha": rp_lora_alpha if eff_lora_active else 0.0,
                            "lora_backend_mode": rp_lora_backend_mode,
                            "l2_chunks_used": list(rp_res.lore_chunk_ids),
                            "lore_lookup_ms": rp_res.lore_lookup_ms,
                            "turn_wall_ms": rp_res.turn_wall_ms,
                            "ttft_ms": round(rp_res.ttft_ms, 2),
                            "tpot_ms": round(rp_res.tpot_ms, 2),
                            "throughput_tok_s": round(rp_res.throughput_tok_s, 2),
                            "tokens_generated": rp_res.tokens_generated,
                            "persona_meta": persona_meta,
                            "sanitize_meta": rp_res.sanitize_meta,
                            "retried_for_purity": rp_res.retried_for_purity,
                            "cjk_clean": bool(rp_res.sanitize_meta.get("cjk_clean", True)),
                            "epistemic_guardrail_triggered": False,
                            "profile": str(req_profile or self._profile_name),
                            "persona": str(req_persona or self._persona_id),
                            "priority": priority.label,
                            "scheduler_wait_ms": round(lease.wait_ms, 2),
                            "preempted": lease.is_preempted,
                        }
                        self._turn_seq += 1
                        self._telemetry_ring.append(
                            {
                                "turn_id": self._turn_seq,
                                "timestamp": round(time.time(), 3),
                                "query_preview": extract_last_user_query(messages)[:240],
                                "answer_preview": rp_res.reply_text[:360],
                                "active_mods": list(self._load_order),
                                **ek_meta_rp,
                            }
                        )
                        return {
                            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": str(payload.get("model") or rp_res.mod_id),
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": rp_res.reply_text},
                                    "finish_reason": "preempted" if lease.is_preempted else "stop",
                                }
                            ],
                            "usage": {
                                "prompt_tokens": 0,
                                "completion_tokens": rp_res.tokens_generated,
                                "total_tokens": rp_res.tokens_generated,
                            },
                            "ek_meta": ek_meta_rp,
                        }
                finally:
                    if cb_scope is not None:
                        cb_scope.__exit__(None, None, None)

        # Stage-10/11: 0-token (<0.5 ms) HarnessPassthroughGuard BEFORE any LLM inference.
        # In pure Embedded Fixed Mode (no ModShelf & no upstream_url), non-tool prompts bypass
        # complex passthrough completely (0.00 ms added overhead).
        p0_ctx = self._scheduler.p0_arrival_guard() if priority == NPUPriority.P0_REALTIME else None
        if p0_ctx is not None:
            p0_ctx.__enter__()
        try:
            with self._lock:
                active_persona = str(req_persona) if req_persona else self._persona_id
                active_policy = (
                    DAEMON_PRESET_POLICIES[str(req_profile)] if req_profile else self._policy
                )
                if not req_allow_upstream:
                    active_policy = DAEMON_PRESET_POLICIES["gaming"]
                gw_cfg_snapshot = GatewayConfig(
                    upstream_url=self._gateway_config.upstream_url,
                    upstream_model=self._gateway_config.upstream_model,
                    upstream_tier=self._gateway_config.upstream_tier,
                    upstream_api_key=self._gateway_config.upstream_api_key,
                    force_pii_scrub=self._gateway_config.force_pii_scrub,
                    passthrough_char_threshold=self._gateway_config.passthrough_char_threshold,
                    upstream_timeout_sec=self._gateway_config.upstream_timeout_sec,
                    direct_delegate=self._gateway_config.direct_delegate,
                    tools_triage_mode=self._gateway_config.tools_triage_mode,
                )
                check_complex = gw_cfg_snapshot.upstream_configured or (self._mod_shelf is not None)
                guard_dec = HarnessPassthroughGuard.inspect(
                    payload,
                    char_threshold=gw_cfg_snapshot.passthrough_char_threshold if check_complex else 0,
                    has_clear_local_l1_hit=self._has_clear_local_l1_hit_locked if check_complex else None,
                    tools_triage_mode=gw_cfg_snapshot.tools_triage_mode,
                )
        finally:
            if p0_ctx is not None:
                p0_ctx.__exit__(None, None, None)

        if guard_dec.should_passthrough:
            allow_up = bool(req_allow_upstream and active_policy.max_delegation_tier > 0)
            return self._execute_passthrough_and_record(
                payload=payload,
                messages=messages,
                config=gw_cfg_snapshot,
                guard_decision=guard_dec,
                active_policy=active_policy,
                active_persona=active_persona,
                allow_upstream=allow_up,
            )

        user_query = extract_last_user_query(messages)
        if not user_query and guard_dec.local_first_mode != "synthesize_tool_result":
            raise ValueError("No non-empty 'user' message found in 'messages'")

        req_has_image = has_multimodal_image_input(messages)
        qa_intercept_tools = bool(guard_dec.qa_intercept_tools_attached)
        qa_fallback_reason: str | None = None
        qa_fallback_q_vec: Sequence[float] | None = None

        with self._multiplexer.acquire_infer(npc_id=npc_id, priority=priority, label="chat_completions") as lease:
            # Stage-27 (v0.9.0) `local_first` tool-calling & tool-result synthesis path
            if guard_dec.local_first_mode == "synthesize_tool_result":
                t_lf = time.perf_counter()
                elig = inspect_local_first_eligibility(payload)
                sys_p, usr_p = build_tool_result_synthesis_prompt(
                    user_query=user_query,
                    tool_name=elig.tool_name_executed,
                    tool_result_text=elig.tool_result_text,
                )
                with self._lock:
                    if hasattr(self._core, "generate_direct_chat"):
                        gen_out = self._core.generate_direct_chat(
                            messages=[
                                {"role": "system", "content": sys_p},
                                {"role": "user", "content": usr_p},
                            ],
                            max_new_tokens=220,
                            temperature=0.1,
                            cvec_phase_gate=False,
                        )
                        raw_syn = gen_out.get("text", "") if isinstance(gen_out, dict) else str(gen_out or "")
                        synth_text = str(raw_syn or "").strip()
                    else:
                        synth_text = self._core.synthesize_with_persona(
                            user_query=user_query,
                            structured_facts=[elig.tool_result_text],
                            persona_id=active_persona,
                            mode="SYNTHESIZE",
                        )
                    wall_ms = (time.perf_counter() - t_lf) * 1000.0
                    self._gateway_stats.record(
                        route=GatewayRoute.LOCAL_DIRECT,
                        upstream_called=False,
                        pii_scrubbed=False,
                        redacted_secret_count=0,
                        query_chars=compute_messages_char_count(messages),
                        answer_chars=len(synth_text),
                        tokens_generated=0,
                    )
                    ek_meta_syn = {
                        "action": ActionType.ANSWER.value,
                        "gateway_route": GatewayRoute.LOCAL_DIRECT.value,
                        "upstream_called": False,
                        "upstream_error": None,
                        "degraded": False,
                        "tools_triage_mode": gw_cfg_snapshot.tools_triage_mode,
                        "local_tool_synthesized": elig.tool_name_executed,
                        "turn_wall_ms": round(wall_ms, 2),
                        "profile": active_policy.profile_name,
                        "persona": active_persona,
                    }
                    return {
                        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": str(payload.get("model") or self._model_id),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": synth_text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                        "ek_meta": ek_meta_syn,
                    }

            if guard_dec.local_first_mode == "local_tool_candidate" and isinstance(payload.get("tools"), list):
                t_lt = time.perf_counter()
                with self._lock:
                    def _npu_tool_extract(prompt_txt: str) -> str:
                        if hasattr(self._core, "generate_direct_chat"):
                            gen_out = self._core.generate_direct_chat(
                                messages=[
                                    {"role": "system", "content": "Strict JSON argument extractor. Output only one JSON object."},
                                    {"role": "user", "content": prompt_txt},
                                ],
                                max_new_tokens=128,
                                temperature=0.0,
                                cvec_phase_gate=False,
                            )
                            raw_t = gen_out.get("text", "") if isinstance(gen_out, dict) else str(gen_out or "")
                            return str(raw_t or "")
                        return ""

                    lt_res = evaluate_local_tool_turn(
                        user_query=user_query,
                        tools=payload["tools"],
                        extract_fn=_npu_tool_extract,
                    )
                    if lt_res.outcome in ("call_tool", "ask_user"):
                        wall_ms = (time.perf_counter() - t_lt) * 1000.0
                        route_lt = lt_res.route or (
                            GatewayRoute.LOCAL_TOOL_CALL
                            if lt_res.outcome == "call_tool"
                            else GatewayRoute.LOCAL_ASK_USER
                        )
                        self._gateway_stats.record(
                            route=route_lt,
                            upstream_called=False,
                            pii_scrubbed=False,
                            redacted_secret_count=0,
                            query_chars=compute_messages_char_count(messages),
                            answer_chars=len(lt_res.ask_user_text or json.dumps(lt_res.arguments, ensure_ascii=False)),
                            tokens_generated=0,
                        )
                        ek_meta_lt = {
                            "action": (lt_res.action or ActionType.ASK_USER).value,
                            "gateway_route": route_lt.value,
                            "upstream_called": False,
                            "upstream_error": None,
                            "degraded": False,
                            "tools_triage_mode": gw_cfg_snapshot.tools_triage_mode,
                            "local_tool_name": lt_res.tool_name,
                            "missing_params": list(lt_res.missing_params),
                            "rejected_reason": lt_res.rejected_reason,
                            "turn_wall_ms": round(wall_ms, 2),
                            "profile": active_policy.profile_name,
                            "persona": active_persona,
                        }
                        if lt_res.outcome == "call_tool" and lt_res.tool_name:
                            return build_local_tool_call_response(
                                model_id=str(payload.get("model") or self._model_id),
                                tool_name=lt_res.tool_name,
                                arguments=lt_res.arguments,
                                ek_meta=ek_meta_lt,
                            )
                        return build_local_ask_user_response(
                            model_id=str(payload.get("model") or self._model_id),
                            question_text=lt_res.ask_user_text,
                            ek_meta=ek_meta_lt,
                        )

            cb_scope = (
                self._core.active_token_callback_scope(lambda _sub: not lease.should_abort()[0])
                if (priority == NPUPriority.P2_BACKGROUND and hasattr(self._core, "active_token_callback_scope"))
                else None
            )
            if cb_scope is not None:
                cb_scope.__enter__()
            try:
                return self._handle_chat_completion_scheduled(
                    payload=payload,
                    messages=messages,
                    user_query=user_query,
                    req_persona=req_persona,
                    req_profile=req_profile,
                    req_allow_upstream=req_allow_upstream,
                    gw_cfg_snapshot=gw_cfg_snapshot,
                    guard_dec=guard_dec,
                    qa_intercept_tools=qa_intercept_tools,
                    priority=priority,
                    lease=lease,
                )
            finally:
                if cb_scope is not None:
                    cb_scope.__exit__(None, None, None)

    def _handle_chat_completion_scheduled(
        self,
        *,
        payload: dict[str, Any],
        messages: list[dict[str, Any]],
        user_query: str,
        req_persona: Any,
        req_profile: Any,
        req_allow_upstream: bool,
        gw_cfg_snapshot: GatewayConfig,
        guard_dec: PassthroughDecision,
        qa_intercept_tools: bool,
        priority: NPUPriority,
        lease: ExecutionLease,
    ) -> dict[str, Any]:
        qa_fallback_reason: str | None = None
        qa_fallback_q_vec: Sequence[float] | None = None

        with self._lock:
            assert self._fsm is not None
            active_persona = str(req_persona) if req_persona else self._persona_id
            active_policy = (
                DAEMON_PRESET_POLICIES[str(req_profile)] if req_profile else self._policy
            )
            if not req_allow_upstream:
                active_policy = DAEMON_PRESET_POLICIES["gaming"]

            q_vec = self._encoder(user_query[:32], user_query)
            auto_recalled_mods: list[str] = []
            evicted_auto_mods: list[str] = []
            shelf_lookup_ms: float = 0.0
            auto_recall_active = bool(self._mod_shelf is not None and self._mod_shelf.auto_recall_enabled)

            # Detached ModShelf path: completely bypassed (0.00 ms, 0 B) in Embedded Fixed Mode
            if self._mod_shelf is not None:
                evicted_start = self._evict_auto_mods_locked()
                if evicted_start:
                    evicted_auto_mods.extend(evicted_start)

                if auto_recall_active and not self._active_mods_cover_query_locked(user_query, q_vec):
                    t_shelf = time.perf_counter()
                    matches = self._mod_shelf.lookup_shelf(user_query, query_vec_256=q_vec, max_results=2)
                    shelf_lookup_ms = (time.perf_counter() - t_shelf) * 1000.0
                    if matches:
                        valid_matches = []
                        for m in matches:
                            try:
                                if m.entry.mod_id not in self._loader._registered:
                                    self._loader.register_mod(m.entry.path)
                                else:
                                    AimodLoader.verify_pure_data_safety(m.entry.path)
                                valid_matches.append(m)
                            except ModSecurityViolationError:
                                self._mod_shelf.catalog.scan_all()
                        if valid_matches:
                            added, evicted_lru = self._mod_shelf.stage_auto_recalled(valid_matches)
                            if added or evicted_lru:
                                self._activate_locked(
                                    self._profile_name,
                                    self._persona_id,
                                    self._mod_shelf.combined_load_order,
                                )
                                auto_recalled_mods = [m.entry.mod_id for m in added]
                                if evicted_lru:
                                    evicted_auto_mods.extend(evicted_lru)

            if hasattr(self._core, "active_tool_schemas"):
                self._core.active_tool_schemas = self._loader.select_turn_tools(user_query, max_tools=3)

            # Stage-11 Track 11-A (`qa_intercept`): For ambient `tools`-attached agent requests,
            # only attempt local NPU QA when mounted Mods, 99_user_crystallized, or ModShelf auto-recall
            # yielded clear local evidence. Otherwise seamlessly fall back to PASSTHROUGH_TOOL (0 NPU tokens).
            if qa_intercept_tools:
                has_local_evidence = bool(auto_recalled_mods) or self._active_mods_cover_query_locked(
                    user_query, q_vec
                )
                if not has_local_evidence:
                    qa_fallback_reason = "qa_intercept_no_local_evidence"
                    qa_fallback_q_vec = q_vec
                else:
                    # Also block secret-bearing or unseen-long-symbol queries from local intercept
                    _, qi_pii = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH").scrub_text(user_query)
                    _, qi_syms = SlimHybridDB.extract_fts_query_terms(user_query)
                    qi_long_syms = [
                        s for s in qi_syms
                        if len(s) >= 6
                        and not s.lower().startswith(("http", "sk-", "ghp_", "akia", "bearer", "users"))
                        and ("/" not in s)
                        and ("\\" not in s)
                    ]
                    if qi_pii.redacted_secret_count > 0 or (
                        qi_long_syms
                        and (not auto_recalled_mods)
                        and (not self._any_mounted_db_contains_long_symbol_locked(qi_long_syms))
                    ):
                        qa_fallback_reason = "qa_intercept_ungrounded_or_secret"
                        qa_fallback_q_vec = q_vec

            if qa_fallback_reason is None:
                metrics_before = len(self._core.call_metrics) if isinstance(self._core, DirectHALCoreAdapter) else 0
                t0 = time.perf_counter()

                _, pre_pii_sess = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH").scrub_text(user_query)
                has_secret_in_query = pre_pii_sess.redacted_secret_count > 0

                _, q_syms_pre = SlimHybridDB.extract_fts_query_terms(user_query)
                payload_syms_pre_low = {s.lower() for s in _extract_user_supplied_payload_symbols(user_query)}
                long_syms_pre = [
                    s for s in q_syms_pre
                    if len(s) >= 6
                    and s.lower() not in payload_syms_pre_low
                    and not s.lower().startswith(("http", "sk-", "ghp_", "akia", "bearer", "users"))
                    and ("/" not in s)
                    and ("\\" not in s)
                ]
                pre_missing_sym = (
                    bool(long_syms_pre)
                    and (not auto_recalled_mods)
                    and (not self._any_mounted_db_contains_long_symbol_locked(long_syms_pre))
                )

                # Fast-path 0-Token Gateway Escalation:
                # (a) Secret-bearing debug query with no shelf match -> scrub on Host CPU & delegate 1-hop.
                # (b) Explicit >=6-char symbol completely absent from all mounted L2 & overlay DBs ->
                #     delegate 1-hop when upstream is configured, or abstain immediately in 0-Network mode
                #     so compact 1.7B never fabricates or wastes 2K NPU tokens on unseen identifiers.
                has_delegate_target = (
                    self._gateway_config.upstream_configured
                    or self._deep_vault.is_available()
                    or bool(self._fsm.matcher.cards)
                )
                if (
                    (not qa_intercept_tools)
                    and (not _is_self_contained_local_text_task(user_query))
                    and (has_secret_in_query or pre_missing_sym)
                    and (not auto_recalled_mods)
                    and has_delegate_target
                    and req_allow_upstream
                    and active_policy.max_delegation_tier > 0
                ):
                    vault_only = (not self._gateway_config.upstream_configured) and self._deep_vault.is_available()
                    if len(self._fsm.matcher.cards) > 1 and not vault_only:
                        del_req_fast, del_mode_fast = _infer_delegation_metadata(
                            user_query,
                            allow_scrubbed_cloud_fallback=True,
                            has_image_input=has_multimodal_image_input(messages),
                        )
                    else:
                        del_mode_fast = "SYNTHESIZE"
                        del_req_fast = DelegationRequirement(
                            domain="security" if has_secret_in_query else "general",
                            min_quality=3,
                            sensitivity=(
                                PrivacyLevel.LOCAL_STRICT
                                if (vault_only and self._deep_vault.get_status().get("resolved_backend") == "local_ssd_mmap")
                                else (
                                    PrivacyLevel.PUBLIC_SAFE
                                    if self._gateway_config.should_scrub_pii
                                    else PrivacyLevel.PRIVATE_LAN
                                )
                            ),
                            allow_scrubbed_cloud_fallback=(
                                False if vault_only else self._gateway_config.should_scrub_pii
                            ),
                        )
                    sec_frame = MicroDecisionFrame(
                        action=ActionType.DELEGATE,
                        confidence=0.95,
                        requires_grounding=True,
                        delegation_mode=del_mode_fast,
                        delegation_goal=user_query,
                        delegation_req=del_req_fast,
                    )
                    rep = self._fsm._execute_single_hop_delegation(
                        user_query=user_query,
                        frame=sec_frame,
                        engram_res=LookupResult(True, [0.0] * 256, [], 0),
                        l2_evidence=[],
                        persona_id=active_persona,
                        policy=active_policy,
                        query_vec_256=q_vec,
                        guardrail_fired=False,
                        steps=1,
                        allow_async_defer=False,
                        direct_delegate=gw_cfg_snapshot.direct_delegate,
                    )
                    rep.l2_auto_prefetched = False
                elif pre_missing_sym and (not req_allow_upstream):
                    from poc_a_router.host_fsm import TurnExecutionReport

                    rep = TurnExecutionReport(
                        final_user_text=(
                            f"マウント済みの知識Modおよび結晶化キャッシュ内に `{', '.join(long_syms_pre[:3])}` "
                            "の該当する仕様・根拠が見つかりませんでした（推測回答を遮断しました）。"
                        ),
                        final_action_taken=ActionType.ANSWER,
                        epistemic_guardrail_triggered=True,
                        fsm_steps=0,
                    )
                else:
                    # During qa_intercept, run local-only policy first so if NPU wants to escalate
                    # or abstains, we seamlessly fall back via PASSTHROUGH_TOOL with full `tools` schema.
                    turn_policy = DAEMON_PRESET_POLICIES["gaming"] if qa_intercept_tools else active_policy
                    req_has_image = has_multimodal_image_input(messages)
                    prev_img_flag = getattr(self._core, "turn_has_image_input", False)
                    if hasattr(self._core, "turn_has_image_input"):
                        self._core.turn_has_image_input = req_has_image
                    try:
                        rep = self._fsm.run_turn(
                            user_query=user_query,
                            persona_id=active_persona,
                            policy=turn_policy,
                            query_vec_256=q_vec,
                            direct_delegate=gw_cfg_snapshot.direct_delegate,
                        )
                    finally:
                        if hasattr(self._core, "turn_has_image_input"):
                            self._core.turn_has_image_input = prev_img_flag

                # Deterministic Epistemic Missing-Symbol & Ungrounded PII Debug Guards:
                # 1) If the query names a specific >=6-char identifier absent from all referenced
                #    L2/overlay chunks, never allow 1.7B general-knowledge fabrication.
                # 2) If the query carries sensitive PII/local paths with zero local grounding
                #    and an upstream worker is configured, escalate cleanly via scrubbed 1-hop delegation.
                _, q_syms_post = SlimHybridDB.extract_fts_query_terms(user_query)
                long_syms_post = [
                    s for s in q_syms_post
                    if len(s) >= 6
                    and s.lower() not in payload_syms_pre_low
                    and not s.lower().startswith(("http", "sk-", "ghp_", "akia", "bearer", "users"))
                    and ("/" not in s)
                    and ("\\" not in s)
                ]
                missing_sym_ungrounded = False
                if long_syms_post and (not rep.used_verified_l2_cache):
                    if not self._l2_contains_any_long_symbol_locked(long_syms_post, rep.l2_chunks_used):
                        missing_sym_ungrounded = True

                has_pii_in_query = bool(pre_pii_sess.forward_map)
                ungrounded_pii_debug = (
                    has_pii_in_query
                    and (not rep.used_verified_l2_cache)
                    and (not auto_recalled_mods)
                    and (not self._l2_contains_any_long_symbol_locked(long_syms_post, rep.l2_chunks_used) if long_syms_post else True)
                )

                # In qa_intercept mode, if NPU abstained, lacked grounding, or requested clarification,
                # never stop at a plain-text "I don't know"; fall back seamlessly to PASSTHROUGH_TOOL.
                if qa_intercept_tools and (
                    rep.final_action_taken in (ActionType.ASK_USER, ActionType.DELEGATE)
                    or is_abstention_answer(rep.final_user_text)
                    or missing_sym_ungrounded
                    or ungrounded_pii_debug
                    or (not rep.l2_chunks_used and not rep.used_verified_l2_cache and rep.l1_engram_hits == 0)
                ):
                    qa_fallback_reason = "qa_intercept_abstention_fallback"
                    qa_fallback_q_vec = q_vec

            if qa_fallback_reason is None:
                # Gateway Upstream Escalation: when NPU honestly abstains, hits a deterministic
                # missing-symbol gap, or faces an ungrounded PII debug query with an upstream worker
                # configured within policy, execute scrubbed 1-hop delegation + VerificationGate +
                # 99_user_crystallized crystallization.
                needs_escalation = (
                    rep.final_action_taken in (ActionType.ANSWER, ActionType.ASK_USER)
                    and (not rep.upstream_failed)
                    and (not rep.used_verified_l2_cache)
                    and (
                        is_abstention_answer(rep.final_user_text)
                        or missing_sym_ungrounded
                        or ungrounded_pii_debug
                    )
                )

                if (
                    needs_escalation
                    and (self._gateway_config.upstream_configured or self._deep_vault.is_available())
                    and req_allow_upstream
                    and active_policy.max_delegation_tier > 0
                ):
                    vault_only_esc = (not self._gateway_config.upstream_configured) and self._deep_vault.is_available()
                    esc_frame = MicroDecisionFrame(
                        action=ActionType.DELEGATE,
                        confidence=0.85,
                        requires_grounding=True,
                        delegation_mode="SYNTHESIZE",
                        delegation_goal=user_query,
                        delegation_req=DelegationRequirement(
                            domain="security" if has_pii_in_query else "general",
                            min_quality=3,
                            sensitivity=(
                                PrivacyLevel.LOCAL_STRICT
                                if (vault_only_esc and self._deep_vault.get_status().get("resolved_backend") == "local_ssd_mmap")
                                else (
                                    PrivacyLevel.PUBLIC_SAFE
                                    if self._gateway_config.should_scrub_pii
                                    else PrivacyLevel.PRIVATE_LAN
                                )
                            ),
                            allow_scrubbed_cloud_fallback=(
                                False if vault_only_esc else self._gateway_config.should_scrub_pii
                            ),
                        ),
                    )
                    rep = self._fsm._execute_single_hop_delegation(
                        user_query=user_query,
                        frame=esc_frame,
                        engram_res=LookupResult(True, [0.0] * 256, [], 0),
                        l2_evidence=[],
                        persona_id=active_persona,
                        policy=active_policy,
                        query_vec_256=q_vec,
                        guardrail_fired=rep.epistemic_guardrail_triggered,
                        steps=rep.fsm_steps + 1,
                        allow_async_defer=False,
                        direct_delegate=gw_cfg_snapshot.direct_delegate,
                    )
                    rep.l2_auto_prefetched = False
                elif (
                    missing_sym_ungrounded
                    and (self._mod_shelf is not None or self._gateway_config.upstream_configured or not req_allow_upstream)
                    and rep.final_action_taken == ActionType.ANSWER
                    and not is_abstention_answer(rep.final_user_text)
                ):
                    # Offline / 0-Network epistemic shield: replace ungrounded fabrication with honest abstention
                    rep.final_user_text = (
                        f"マウント済みの知識Modおよび結晶化キャッシュ内に `{', '.join(long_syms_post[:3])}` "
                        "の該当する仕様・根拠が見つかりませんでした（推測回答を遮断しました）。"
                    )
                    rep.epistemic_guardrail_triggered = True

                turn_wall_ms = (time.perf_counter() - t0) * 1000.0

                # Refresh LRU/TTL timestamps at turn completion so Idle TTL measures true idle time
                # after NPU/GPU inference finishes (not including generation latency).
                if self._mod_shelf is not None:
                    for mid in auto_recalled_mods:
                        self._mod_shelf.touch_auto_mod(mid, increment_hits=False)
                    if rep.l2_chunks_used:
                        used_set = set(rep.l2_chunks_used)
                        for db in self._fsm.readonly_l2_dbs:
                            if not db.mod_id or db.mod_id in auto_recalled_mods:
                                continue
                            if db.mod_id in self._mod_shelf._auto_paged:
                                try:
                                    placeholders = ",".join("?" for _ in used_set)
                                    hit_row = db.conn.execute(
                                        f"SELECT 1 FROM chunks WHERE chunk_id IN ({placeholders}) LIMIT 1",
                                        tuple(used_set),
                                    ).fetchone()
                                    if hit_row is not None:
                                        self._mod_shelf.touch_auto_mod(db.mod_id)
                                except Exception:
                                    pass

                ttft_ms = 0.0
                tpot_ms = 0.0
                tok_s = 0.0
                gen_tokens = 0
                decide_wall_ms = 0.0
                decide_tokens = 0
                decide_calls = 0
                triage_tokens: list[str] = []
                triage_head_used = False
                if isinstance(self._core, DirectHALCoreAdapter):
                    triage_head_used = bool(self._core.use_triage_head)
                    turn_calls = self._core.call_metrics[metrics_before:]
                    if turn_calls:
                        ttft_ms = float(turn_calls[0].ttft_ms)
                        gen_tokens = sum(int(c.tokens_generated) for c in turn_calls)
                        valid_tpots = [c.tpot_ms for c in turn_calls if c.tpot_ms > 0]
                        tpot_ms = float(sum(valid_tpots) / len(valid_tpots)) if valid_tpots else 0.0
                        valid_tps = [c.throughput_tok_s for c in turn_calls if c.throughput_tok_s > 0]
                        tok_s = float(sum(valid_tps) / len(valid_tps)) if valid_tps else 0.0
                        d_calls = [c for c in turn_calls if c.phase == "decide"]
                        decide_calls = len(d_calls)
                        decide_wall_ms = float(sum(c.wall_ms for c in d_calls))
                        decide_tokens = sum(int(c.tokens_generated) for c in d_calls)
                        triage_tokens = [c.triage_token for c in d_calls if c.triage_token]
                    # Cap historical call_metrics list to prevent unbounded RAM growth in long-running daemon
                    if len(self._core.call_metrics) > 256:
                        del self._core.call_metrics[:-128]

                self._stats.total_turns += 1
                if rep.l1_engram_hits > 0:
                    self._stats.l1_engram_hit_turns += 1
                    self._stats.l1_engram_hits_total += int(rep.l1_engram_hits)
                if rep.l2_chunks_used:
                    self._stats.l2_chunk_hit_turns += 1
                    self._stats.l2_chunks_used_total += len(rep.l2_chunks_used)
                if rep.used_verified_l2_cache:
                    self._stats.verified_l2_cache_hits += 1
                if rep.final_action_taken == ActionType.DELEGATE:
                    self._stats.delegated_turns += 1
                if auto_recalled_mods:
                    self._stats.auto_recall_turns += 1
                self._stats.last_turn_wall_ms = turn_wall_ms
                self._stats.last_ttft_ms = ttft_ms
                self._stats.last_tpot_ms = tpot_ms
                self._stats.last_throughput_tok_s = tok_s
                if tok_s > 0.0:
                    self._stats.throughput_sum_tok_s += tok_s
                    self._stats.throughput_samples += 1

                # Classify turn uniquely into canonical GatewayRoute
                has_cryst_chunk = bool(rep.used_verified_l2_cache) or any(
                    str(cid).startswith("verified_del_") for cid in rep.l2_chunks_used
                )
                upstream_called = False
                if rep.final_action_taken == ActionType.ABSTAIN_CAPABILITY:
                    gateway_route = GatewayRoute.CAPABILITY_ABSTAIN
                    upstream_called = False
                elif rep.final_action_taken == ActionType.ASK_USER:
                    gateway_route = GatewayRoute.LOCAL_ASK_USER
                    upstream_called = False
                elif rep.upstream_failed:
                    gateway_route = GatewayRoute.FAILSAFE_ABSTAIN
                    upstream_called = True
                elif rep.final_action_taken == ActionType.DELEGATE and rep.delegated_worker_id:
                    gateway_route = GatewayRoute.DELEGATED_UPSTREAM
                    upstream_called = True
                elif has_cryst_chunk and (not is_abstention_answer(rep.final_user_text)):
                    gateway_route = GatewayRoute.CRYSTALLIZED_HIT
                elif auto_recalled_mods and (not is_abstention_answer(rep.final_user_text)):
                    gateway_route = GatewayRoute.SHELF_RECALLED
                elif is_abstention_answer(rep.final_user_text):
                    gateway_route = GatewayRoute.FAILSAFE_ABSTAIN
                else:
                    gateway_route = GatewayRoute.LOCAL_DIRECT

                self._gateway_stats.record(
                    route=gateway_route,
                    upstream_called=upstream_called,
                    pii_scrubbed=bool(rep.pii_scrubbed),
                    redacted_secret_count=int(rep.redacted_secret_count),
                    query_chars=compute_messages_char_count(messages),
                    answer_chars=len(rep.final_user_text or ""),
                    tokens_generated=gen_tokens,
                )

                ek_meta = {
                    "action": rep.final_action_taken.value,
                    "gateway_route": gateway_route.value,
                    "upstream_called": upstream_called,
                    "upstream_error": rep.upstream_error,
                    "degraded": bool(rep.upstream_failed or gateway_route == GatewayRoute.FAILSAFE_ABSTAIN),
                    "direct_delegate_used": bool(getattr(rep, "direct_delegate_used", False)),
                    "tools_triage_mode": gw_cfg_snapshot.tools_triage_mode,
                    "fsm_steps": rep.fsm_steps,
                    "l1_engram_hits": rep.l1_engram_hits,
                    "l2_chunks_used": list(rep.l2_chunks_used),
                    "used_verified_l2_cache": bool(rep.used_verified_l2_cache or has_cryst_chunk),
                    "verified_and_cached": bool(rep.verified_and_cached),
                    "pii_scrubbed": bool(rep.pii_scrubbed),
                    "redacted_secret_count": int(rep.redacted_secret_count),
                    "epistemic_guardrail_triggered": bool(rep.epistemic_guardrail_triggered),
                    "delegated_worker_id": rep.delegated_worker_id,
                    "direct_artifact": rep.direct_artifact,
                    "turn_wall_ms": round(turn_wall_ms, 2),
                    "ttft_ms": round(ttft_ms, 2),
                    "tpot_ms": round(tpot_ms, 2),
                    "throughput_tok_s": round(tok_s, 2),
                    "tokens_generated": gen_tokens,
                    "decide_calls": decide_calls,
                    "decide_wall_ms": round(decide_wall_ms, 2),
                    "decide_tokens_generated": decide_tokens,
                    "triage_head_used": triage_head_used,
                    "triage_tokens": triage_tokens,
                    "cloud_friction_score": round(float(getattr(rep, "cloud_friction_score", 0.0)), 4),
                    "rerouted_by_friction": bool(getattr(rep, "rerouted_by_friction", False)),
                    "blocked_cloud_agents": list(getattr(rep, "blocked_cloud_agents", ())),
                    "profile": active_policy.profile_name,
                    "persona": active_persona,
                    "l2_auto_prefetched": bool(rep.l2_auto_prefetched),
                    "auto_recalled_mods": list(auto_recalled_mods),
                    "evicted_auto_mods": list(evicted_auto_mods),
                    "shelf_lookup_ms": round(shelf_lookup_ms, 3),
                    "auto_recall_enabled": auto_recall_active,
                    "priority": priority.label,
                    "scheduler_wait_ms": round(lease.wait_ms, 2),
                    "preempted": lease.is_preempted,
                }

                self._turn_seq += 1
                self._telemetry_ring.append(
                    {
                        "turn_id": self._turn_seq,
                        "timestamp": round(time.time(), 3),
                        "query_preview": user_query[:240],
                        "answer_preview": rep.final_user_text[:360],
                        "active_mods": list(self._load_order),
                        **ek_meta,
                    }
                )

                resp_obj: dict[str, Any] = {
                    "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": str(payload.get("model") or self._model_id),
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": rep.final_user_text,
                            },
                            "finish_reason": "preempted" if lease.is_preempted else "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": gen_tokens,
                        "total_tokens": gen_tokens,
                    },
                    "ek_meta": ek_meta,
                }
                if lease.is_preempted:
                    resp_obj["status"] = "preempted"
                    resp_obj["preempted"] = True
                    resp_obj["partial_text"] = rep.final_user_text
                return resp_obj

        # Seamless PASSTHROUGH_TOOL fallback for qa_intercept when local evidence is absent or abstained
        allow_up_fb = bool(req_allow_upstream and active_policy.max_delegation_tier > 0)
        fb_decision = PassthroughDecision(
            should_passthrough=True,
            route=GatewayRoute.PASSTHROUGH_TOOL,
            reason=qa_fallback_reason or "qa_intercept_fallback",
            total_message_chars=guard_dec.total_message_chars,
            inspect_ms=guard_dec.inspect_ms,
        )
        return self._execute_passthrough_and_record(
            payload=payload,
            messages=messages,
            config=gw_cfg_snapshot,
            guard_decision=fb_decision,
            active_policy=active_policy,
            active_persona=active_persona,
            allow_upstream=allow_up_fb,
            crystallize_pure_qa=True,
            user_query_for_cryst=user_query,
            q_vec_for_cryst=qa_fallback_q_vec,
        )

    def switch_profile(
        self,
        *,
        profile: str | None = None,
        persona: str | None = None,
        load_order: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            new_profile = str(profile) if profile is not None else self._profile_name
            new_persona = str(persona) if persona is not None else self._persona_id
            if load_order is not None:
                if not isinstance(load_order, (list, tuple)):
                    raise ValueError("'load_order' must be a list of registered mod_ids")
                new_order = tuple(str(m) for m in load_order)
                for m_id in new_order:
                    if m_id not in self._loader._registered:
                        raise ValueError(f"Mod {m_id!r} is not registered; mount it first via /v1/mods/mount")
                if self._mod_shelf is not None:
                    self._mod_shelf.sync_pinned_order(new_order)
                    new_order = self._mod_shelf.combined_load_order
            else:
                new_order = self._load_order

            if new_profile not in DAEMON_PRESET_POLICIES:
                raise ValueError(
                    f"Unknown profile {new_profile!r}; choose from {list(DAEMON_PRESET_POLICIES.keys())}"
                )

            switch_ms = self._activate_locked(new_profile, new_persona, new_order)
            return {
                "status": "ok",
                "profile": self._profile_name,
                "max_delegation_tier": self._policy.max_delegation_tier,
                "persona": self._persona_id,
                "mods": list(self._load_order),
                "switch_elapsed_ms": round(switch_ms, 3),
            }

    def mount_mod(self, mod_path: str | Path, *, activate: bool = True) -> dict[str, Any]:
        path_str = str(mod_path).strip()
        if not path_str:
            raise ValueError("Field 'path' is required to mount an .aimod package")
        mod_dir = _validate_local_path(path_str, must_exist=True, expect_dir=True)

        with self._lock:
            # Pure-data security validation runs BEFORE any state mutation
            reg = self._loader.register_mod(mod_dir)
            switch_ms = 0.0
            if activate:
                if self._mod_shelf is not None:
                    self._mod_shelf.pin_mod(reg.mod_id)
                    new_order = self._mod_shelf.combined_load_order
                else:
                    new_order = tuple([m for m in self._load_order if m != reg.mod_id] + [reg.mod_id])
                switch_ms = self._activate_locked(self._profile_name, self._persona_id, new_order)
            return {
                "status": "ok",
                "mod_id": reg.mod_id,
                "display_name": reg.display_name,
                "activated": bool(activate),
                "mods": list(self._load_order),
                "switch_elapsed_ms": round(switch_ms, 3),
            }

    def unmount_mod(self, mod_id: str) -> dict[str, Any]:
        target = str(mod_id).strip()
        if not target:
            raise ValueError("Field 'mod_id' is required")

        with self._lock:
            if target == "*":
                if self._mod_shelf is not None:
                    self._mod_shelf.sync_pinned_order(())
                    self._mod_shelf._auto_paged.clear()
                new_order: tuple[str, ...] = ()
            else:
                if target not in self._load_order:
                    raise KeyError(f"Mod {target!r} is not currently mounted (active={list(self._load_order)})")
                if self._mod_shelf is not None:
                    self._mod_shelf.unpin_mod(target)
                    new_order = self._mod_shelf.combined_load_order
                else:
                    new_order = tuple(m for m in self._load_order if m != target)

            switch_ms = self._activate_locked(self._profile_name, self._persona_id, new_order)
            return {
                "status": "ok",
                "unmounted_mod_id": target,
                "mods": list(self._load_order),
                "switch_elapsed_ms": round(switch_ms, 3),
            }

    def get_shelf_status(self) -> dict[str, Any]:
        with self._lock:
            if self._mod_shelf is None:
                pinned: list[dict[str, Any]] = []
                for idx, mid in enumerate(self._load_order):
                    reg = self._loader._registered.get(mid)
                    omode = "blend"
                    if reg is not None:
                        ec = reg.manifest.get("components", {}).get("l1_engram", {})
                        if isinstance(ec, dict):
                            omode = str(ec.get("override_mode", "blend"))
                    pinned.append(
                        {
                            "mod_id": mid,
                            "display_name": reg.display_name if reg is not None else mid,
                            "override_mode": omode,
                            "version": str(reg.manifest.get("version", "0.1.0")) if reg is not None else "0.1.0",
                            "path": str(reg.root_dir) if reg is not None else "",
                            "keywords": list(reg.keywords[:16]) if reg is not None else [],
                            "has_trigger_vec": bool(reg and reg.trigger_vec_blob is not None),
                            "tier": "pinned",
                            "load_order_index": idx,
                        }
                    )
                return {
                    "status": "ok",
                    "auto_recall_enabled": False,
                    "max_auto_mods": 3,
                    "auto_mod_ttl_sec": 600.0,
                    "shelf_dirs": [],
                    "pinned_mods": pinned,
                    "auto_paged_mods": [],
                    "shelf_mods": [],
                    "quarantined_mods": [],
                    "evicted_auto_mods": [],
                }

            evicted = self._evict_auto_mods_locked()
            snap = self._mod_shelf.build_snapshot(self._loader._registered)
            snap["evicted_auto_mods"] = evicted
            return snap

    def configure_shelf(
        self,
        *,
        auto_recall_enabled: bool | None = None,
        max_auto_mods: int | None = None,
        auto_mod_ttl_sec: float | None = None,
        add_shelf_dir: str | Path | None = None,
        shelf_dirs: Sequence[str | Path] | None = None,
        rescan: bool = False,
        clear_auto_paged: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            shelf = self._ensure_mod_shelf_locked()
            if auto_recall_enabled is not None:
                shelf.auto_recall_enabled = bool(auto_recall_enabled)
            if max_auto_mods is not None:
                val = int(max_auto_mods)
                if val < 0 or val > 64:
                    raise ValueError("max_auto_mods must be between 0 and 64")
                shelf.max_auto_mods = val
            if auto_mod_ttl_sec is not None:
                ttl = float(auto_mod_ttl_sec)
                if ttl < 0.0:
                    raise ValueError("auto_mod_ttl_sec must be >= 0")
                shelf.auto_mod_ttl_sec = ttl

            need_scan = bool(rescan)
            if shelf_dirs is not None:
                if not isinstance(shelf_dirs, (list, tuple)):
                    raise ValueError("'shelf_dirs' must be a list of directory paths")
                validated = [_validate_local_path(d, must_exist=True, expect_dir=True) for d in shelf_dirs]
                shelf.catalog._shelf_dirs = list(dict.fromkeys(validated))
                need_scan = True
            if add_shelf_dir is not None and str(add_shelf_dir).strip():
                v_dir = _validate_local_path(add_shelf_dir, must_exist=True, expect_dir=True)
                shelf.catalog.add_shelf_dir(v_dir, scan=False)
                need_scan = True
            if need_scan:
                shelf.catalog.scan_all()

            evicted: list[str] = []
            if clear_auto_paged and shelf._auto_paged:
                evicted.extend(sorted(shelf._auto_paged.keys()))
                shelf._auto_paged.clear()
                self._activate_locked(self._profile_name, self._persona_id, shelf.combined_load_order)
            else:
                evicted.extend(self._evict_auto_mods_locked())

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            snap = shelf.build_snapshot(self._loader._registered)
            snap["evicted_auto_mods"] = evicted
            snap["config_elapsed_ms"] = round(elapsed_ms, 3)
            return snap

    def pin_or_reorder_mod(
        self,
        *,
        mod_id: str | None = None,
        action: str | None = None,
        pinned: bool | None = None,
        pinned_order: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            shelf = self._ensure_mod_shelf_locked()
            self._evict_auto_mods_locked()

            if pinned_order is not None:
                if not isinstance(pinned_order, (list, tuple)):
                    raise ValueError("'pinned_order' must be a list of mod_ids")
                for mid in pinned_order:
                    s_mid = str(mid)
                    if s_mid not in self._loader._registered:
                        if s_mid in shelf.catalog.entries:
                            self._loader.register_mod(shelf.catalog.entries[s_mid].path)
                        else:
                            raise KeyError(f"Unknown mod_id {s_mid!r}")
                shelf.sync_pinned_order([str(m) for m in pinned_order])
            else:
                target = str(mod_id or "").strip()
                if not target:
                    raise ValueError("Field 'mod_id' or 'pinned_order' is required")
                resolved_action = (
                    str(action).strip().lower()
                    if action is not None
                    else ("pin" if pinned is True else ("unpin" if pinned is False else "pin"))
                )
                if resolved_action not in ("pin", "unpin", "move_up", "move_down"):
                    raise ValueError(
                        f"Unsupported action {resolved_action!r}; choose pin, unpin, move_up, or move_down"
                    )

                if resolved_action == "pin":
                    if target not in self._loader._registered:
                        if target in shelf.catalog.entries:
                            self._loader.register_mod(shelf.catalog.entries[target].path)
                        else:
                            raise KeyError(f"Mod {target!r} not found in registered mods or ModShelf")
                    shelf.pin_mod(target)
                elif resolved_action == "unpin":
                    if not shelf.unpin_mod(target):
                        raise KeyError(f"Mod {target!r} is not currently mounted")
                else:
                    if not shelf.move_pinned(target, resolved_action):
                        raise ValueError(f"Cannot {resolved_action} mod {target!r} in pinned load order")

            switch_ms = self._activate_locked(
                self._profile_name,
                self._persona_id,
                shelf.combined_load_order,
            )
            snap = shelf.build_snapshot(self._loader._registered)
            snap["mods"] = list(self._load_order)
            snap["switch_elapsed_ms"] = round(switch_ms, 3)
            return snap

    def compile_mod_from_local(
        self,
        *,
        source_path: str | Path | None = None,
        input_paths: Sequence[str | Path] | None = None,
        mod_id: str | None = None,
        display_name: str | None = None,
        override_mode: str = "blend",
        out_dir: str | Path | None = None,
        mount: bool = False,
        register_to_shelf: bool = True,
    ) -> dict[str, Any]:
        raw_inputs: list[str | Path] = []
        if input_paths:
            raw_inputs.extend(input_paths)
        if source_path is not None and str(source_path).strip():
            raw_inputs.append(source_path)
        if not raw_inputs:
            raise ValueError("Field 'source_path' (or 'input_paths') is required")

        validated_inputs = [_validate_local_path(p, must_exist=True) for p in raw_inputs]
        omode = str(override_mode or "blend").strip().lower()
        if omode not in ("blend", "replace"):
            raise ValueError("override_mode must be 'blend' or 'replace'")

        base_slug = _safe_folder_slug(validated_inputs[0].stem or validated_inputs[0].name)
        safe_mod_id = _sanitize_mod_id(mod_id or "", fallback=f"user.cockpit.{base_slug}")
        safe_display = str(display_name or "").strip() or validated_inputs[0].name

        with self._lock:
            if out_dir is not None and str(out_dir).strip():
                target_out = _validate_local_path(out_dir, forbid_system_write=True)
            elif self._mod_shelf is not None and self._mod_shelf.catalog.shelf_dirs:
                target_out = (self._mod_shelf.catalog.shelf_dirs[0] / f"{base_slug}.aimod").resolve()
            elif self._overlay_mod_dir is not None:
                target_out = (self._overlay_mod_dir.parent / f"{base_slug}.aimod").resolve()
            else:
                target_out = (Path(__file__).resolve().parents[1] / ".cache" / "compiled_mods" / f"{base_slug}.aimod").resolve()

            target_out = _validate_local_path(target_out, forbid_system_write=True)
            report = compile_aimod_fast(
                input_paths=validated_inputs,
                out_mod_dir=target_out,
                mod_id=safe_mod_id,
                display_name=safe_display,
                override_mode=omode,
            )
            AimodLoader.verify_pure_data_safety(target_out)

            if register_to_shelf and self._mod_shelf is not None:
                self._mod_shelf.catalog.index_mod_dir(target_out)

            switch_ms = 0.0
            if mount:
                reg = self._loader.register_mod(target_out)
                if self._mod_shelf is not None:
                    self._mod_shelf.pin_mod(reg.mod_id)
                    new_order = self._mod_shelf.combined_load_order
                else:
                    new_order = tuple([m for m in self._load_order if m != reg.mod_id] + [reg.mod_id])
                switch_ms = self._activate_locked(self._profile_name, self._persona_id, new_order)

            return {
                "status": "ok",
                "mod_id": safe_mod_id,
                "display_name": safe_display,
                "out_path": str(target_out),
                "mounted": bool(mount),
                "registered_to_shelf": bool(register_to_shelf and self._mod_shelf is not None),
                "switch_elapsed_ms": round(switch_ms, 3),
                "compile_report": dict(report.__dict__),
            }

    def get_recent_telemetry(self, *, limit: int = 50) -> dict[str, Any]:
        capped = max(1, min(int(limit), 50))
        with self._lock:
            items = list(self._telemetry_ring)[-capped:]
            items.reverse()  # newest first for Cockpit X-Ray feed
            return {
                "status": "ok",
                "count": len(items),
                "turns": items,
            }

    def list_crystallized(self) -> dict[str, Any]:
        with self._lock:
            ov = self._loader._overlay_db
            if ov is None:
                return {
                    "status": "ok",
                    "overlay_mounted": False,
                    "chunks": [],
                    "delegations": [],
                    "domain_tags": [],
                }
            cur = ov.conn.cursor()
            c_rows = cur.execute(
                "SELECT rowid, chunk_id, title, content, source_uri, tags_json FROM chunks ORDER BY rowid DESC"
            ).fetchall()
            d_rows = cur.execute(
                "SELECT id, query_text, distilled_answer, worker_agent_id, domain_tag, reuse_count, created_at "
                "FROM verified_delegations ORDER BY id DESC"
            ).fetchall()

            del_by_chunk = {f"verified_del_{r[0]}": r for r in d_rows}
            chunks_out: list[dict[str, Any]] = []
            tags_set: set[str] = set()
            for rowid, cid, title, content, src_uri, tags_json in c_rows:
                parsed_tags = json.loads(tags_json) if tags_json else []
                d_match = del_by_chunk.get(cid)
                domain_tag = str(d_match[4]) if d_match else ""
                if domain_tag:
                    tags_set.add(domain_tag)
                chunks_out.append(
                    {
                        "rowid": int(rowid),
                        "chunk_id": str(cid),
                        "title": str(title),
                        "content": str(content),
                        "source_uri": str(src_uri),
                        "tags": parsed_tags,
                        "delegation_id": int(d_match[0]) if d_match else None,
                        "domain_tag": domain_tag,
                        "worker_agent_id": str(d_match[3]) if d_match else None,
                        "reuse_count": int(d_match[5]) if d_match else None,
                        "created_at": str(d_match[6]) if d_match else None,
                    }
                )

            dels_out = [
                {
                    "id": int(r[0]),
                    "chunk_id": f"verified_del_{r[0]}",
                    "query_text": str(r[1]),
                    "distilled_answer": str(r[2]),
                    "worker_agent_id": str(r[3]),
                    "domain_tag": str(r[4]),
                    "reuse_count": int(r[5]),
                    "created_at": str(r[6]),
                }
                for r in d_rows
            ]
            return {
                "status": "ok",
                "overlay_mounted": True,
                "chunks": chunks_out,
                "delegations": dels_out,
                "domain_tags": sorted(tags_set),
            }

    def delete_crystallized(
        self,
        *,
        chunk_id: str | None = None,
        delegation_id: int | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            ov = self._loader._overlay_db
            if ov is None or ov.readonly:
                raise ValueError("No writable 99_user_crystallized overlay DB mounted")

            target_cid = str(chunk_id or "").strip()
            target_did = int(delegation_id) if delegation_id is not None else None
            if not target_cid and target_did is None:
                raise ValueError("Field 'chunk_id' or 'delegation_id' is required")
            if not target_cid and target_did is not None:
                target_cid = f"verified_del_{target_did}"
            if target_did is None and target_cid.startswith("verified_del_"):
                tail = target_cid[len("verified_del_") :]
                if tail.isdigit():
                    target_did = int(tail)

            cur = ov.conn.cursor()
            deleted_chunk = False
            deleted_del = False

            c_row = cur.execute(
                "SELECT rowid, title, content, tags_json FROM chunks WHERE chunk_id = ?",
                (target_cid,),
            ).fetchone()
            if c_row is not None:
                rowid, old_title, old_content, old_tags_json = c_row
                old_tags_text = " ".join(json.loads(old_tags_json)) if old_tags_json else ""
                cur.execute(
                    "INSERT INTO chunks_fts(chunks_fts, rowid, title, content, tags_text) "
                    "VALUES('delete', ?, ?, ?, ?)",
                    (rowid, old_title, old_content, old_tags_text),
                )
                cur.execute("DELETE FROM chunks WHERE rowid = ?", (rowid,))
                deleted_chunk = True

            if target_did is not None:
                res = cur.execute("DELETE FROM verified_delegations WHERE id = ?", (target_did,))
                if res.rowcount > 0:
                    deleted_del = True

            ov.conn.commit()
            if not deleted_chunk and not deleted_del:
                raise KeyError(f"Crystallized entry not found (chunk_id={target_cid!r}, delegation_id={target_did!r})")

            rem_chunks = int(cur.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            return {
                "status": "ok",
                "deleted_chunk_id": target_cid if deleted_chunk else None,
                "deleted_delegation_id": target_did if deleted_del else None,
                "remaining_chunks": rem_chunks,
            }

    def export_crystallized(
        self,
        *,
        domain_or_tag: str = "*",
        new_mod_id: str | None = None,
        display_name: str | None = None,
        out_dir: str | Path | None = None,
        register_to_shelf: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            ov = self._loader._overlay_db
            if ov is None:
                raise ValueError("No 99_user_crystallized overlay DB mounted")

            tag_str = str(domain_or_tag or "*").strip() or "*"
            tag_slug = "all" if tag_str in ("*", "all") else _safe_folder_slug(tag_str, fallback="topic")
            safe_mod_id = _sanitize_mod_id(new_mod_id or "", fallback=f"user.crystallized.{tag_slug}")
            safe_display = str(display_name or "").strip() or f"Crystallized Pack ({tag_str})"

            if out_dir is not None and str(out_dir).strip():
                target_out = _validate_local_path(out_dir, forbid_system_write=True)
            elif self._mod_shelf is not None and self._mod_shelf.catalog.shelf_dirs:
                target_out = (self._mod_shelf.catalog.shelf_dirs[0] / f"{tag_slug}_crystallized.aimod").resolve()
            elif self._overlay_mod_dir is not None:
                target_out = (self._overlay_mod_dir.parent / f"{tag_slug}_crystallized.aimod").resolve()
            else:
                target_out = (
                    Path(__file__).resolve().parents[1] / ".cache" / "exported_mods" / f"{tag_slug}_crystallized.aimod"
                ).resolve()

            target_out = _validate_local_path(target_out, forbid_system_write=True)
            report = self._loader.export_crystallized_topic(
                domain_or_tag=tag_str,
                out_mod_dir=target_out,
                new_mod_id=safe_mod_id,
                display_name=safe_display,
            )
            AimodLoader.verify_pure_data_safety(target_out)

            if register_to_shelf and self._mod_shelf is not None:
                self._mod_shelf.catalog.index_mod_dir(target_out)

            return {
                "status": "ok",
                "mod_id": safe_mod_id,
                "display_name": safe_display,
                "domain_or_tag": tag_str,
                "out_path": str(target_out),
                "compile_report": dict(report.__dict__),
            }

    def lint_mod_cartridge(
        self,
        *,
        mod_id: str | None = None,
        path: str | None = None,
        strict: bool = False,
        min_l2_recall: float = 0.90,
        target_lang: str = "ja",
    ) -> dict[str, Any]:
        """Stage-34: Run the 8-gate `.aimod` quarantine & quality linter (loopback-only)."""
        from .aimod_linter import lint_aimod
        from .setup_doctor import scrub_pii_obj

        repo_root = Path(__file__).resolve().parents[2]

        target_path: Path | None = None
        if mod_id:
            mid = str(mod_id).strip()
            with self._lock:
                reg = self._loader._registered.get(mid)
                if reg is not None:
                    reg_dir = getattr(reg, "mod_dir", None) or getattr(reg, "root_dir", None) or getattr(reg, "path", None)
                    if reg_dir is not None:
                        target_path = Path(reg_dir).resolve()
                elif self._mod_shelf is not None:
                    rec = self._mod_shelf.catalog.get(mid)
                    if rec is not None:
                        rec_dir = getattr(rec, "mod_dir", None) or getattr(rec, "path", None)
                        if rec_dir is not None:
                            target_path = Path(rec_dir).resolve()
            if target_path is None:
                raise KeyError(f"Mod {mid!r} is not registered or present on ModShelf")
        elif path:
            target_path = _validate_local_path(path, forbid_system_write=False)
        else:
            raise ValueError("Provide either 'mod_id' or 'path' to lint")

        report = lint_aimod(
            target_path,
            min_l2_recall=float(min_l2_recall),
            strict=bool(strict),
            target_lang=str(target_lang or "ja"),
        )
        return scrub_pii_obj(report, repo_root=repo_root)

    def list_crystallized_topics(self) -> dict[str, Any]:
        """Stage-34: List all promotable topics across `99_user_crystallized` tables."""
        from .crystallized_promoter import list_promotable_topics

        with self._lock:
            ov = self._loader._overlay_db
            if ov is None:
                return {"status": "ok", "count": 0, "topics": []}
            topics = list_promotable_topics(ov)
            return {"status": "ok", "count": len(topics), "topics": topics}

    def _assert_not_mounted_or_registered_dir(self, target_dir: Path) -> None:
        """Reject overwriting a directory currently registered/mounted in AimodLoader."""
        t_res = target_dir.resolve()
        for mid, reg in self._loader._registered.items():
            reg_dir = getattr(reg, "mod_dir", None) or getattr(reg, "root_dir", None) or getattr(reg, "path", None)
            if reg_dir is not None and Path(reg_dir).resolve() == t_res:
                raise ValueError(
                    f"Refusing to overwrite currently registered/mounted cartridge {mid!r} at {t_res}"
                )

    @staticmethod
    def _validate_studio_input_path(raw_path: str | Path) -> Path:
        """Validate a read-only input path for Studio v3, blocking sensitive credential dirs."""
        p = _validate_local_path(raw_path, forbid_system_write=False)
        blocked_parts = {".ssh", ".aws", ".gnupg", ".kube", ".azure", ".gcp"}
        for part in p.parts:
            low = part.lower()
            if low in blocked_parts or low == ".env" or low.startswith(".env."):
                raise ValueError(f"Access to sensitive path segment {part!r} is forbidden")
        return p

    def promote_crystallized(
        self,
        *,
        topics: Any = "*",
        mod_id: str | None = None,
        display_name: str | None = None,
        out_dir: str | None = None,
        override_mode: str = "blend",
        export_zip: bool = False,
        include_zip_base64: bool = False,
        skip_tainted_cjk: bool = False,
        register_to_shelf: bool = True,
    ) -> dict[str, Any]:
        """Stage-34: Promote crystallized overlay topics into a lint-verified standalone `.aimod`."""
        from .crystallized_promoter import (
            promote_crystallized_to_aimod,
            validate_safe_aimod_out_dir,
        )
        from .setup_doctor import scrub_pii_obj

        repo_root = Path(__file__).resolve().parents[2]

        with self._lock:
            ov = self._loader._overlay_db
            if ov is None:
                raise ValueError("No writable 99_user_crystallized overlay DB mounted")

            topic_label = (
                str(topics).strip()
                if isinstance(topics, str)
                else ("_".join(str(x) for x in topics[:2]) if isinstance(topics, (list, tuple)) else "all")
            )
            slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", topic_label).strip("_") or "all"
            if out_dir:
                target_out = _validate_local_path(out_dir, forbid_system_write=True)
            elif self._mod_shelf is not None and self._mod_shelf.catalog.shelf_dirs:
                target_out = (self._mod_shelf.catalog.shelf_dirs[0] / f"{slug}_promoted.aimod").resolve()
            else:
                target_out = (
                    Path(__file__).resolve().parents[1] / ".cache" / "promoted_mods" / f"{slug}_promoted.aimod"
                ).resolve()
            target_out = validate_safe_aimod_out_dir(
                _validate_local_path(target_out, forbid_system_write=True)
            )
            self._assert_not_mounted_or_registered_dir(target_out)

            res = promote_crystallized_to_aimod(
                ov,
                topics=topics,
                out_mod_dir=target_out,
                mod_id=mod_id,
                display_name=display_name,
                override_mode=override_mode,
                export_zip=bool(export_zip),
                include_zip_base64=bool(include_zip_base64),
                skip_tainted_cjk=bool(skip_tainted_cjk),
            )
            if register_to_shelf and self._mod_shelf is not None:
                self._mod_shelf.catalog.index_mod_dir(target_out)
            return scrub_pii_obj(res, repo_root=repo_root)

    def forge_studio_v3(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """Stage-34: Turnkey Studio v3 4-pack forge (`knowledge` / `roleplay_world` / `model_roster`)."""
        from .crystallized_promoter import (
            atomic_publish_staged_dir,
            validate_safe_aimod_out_dir,
        )
        from scripts.studio_v3_forge import (
            forge_knowledge_pack,
            forge_model_roster_pack,
            forge_roleplay_world_pack,
        )
        from .setup_doctor import scrub_pii_obj

        repo_root = Path(__file__).resolve().parents[2]

        if not self._studio_v3_lock.acquire(blocking=False):
            raise StudioJobBusyError("Another Studio v3 forge request is currently running")
        try:
            pack_kind = str(body.get("pack_kind") or "knowledge").strip().lower()
            if pack_kind == "roleplay_world" and bool(body.get("with_lora", False)):
                if self._studio_jobs.list_jobs().get("active_job_id"):
                    raise StudioJobBusyError(
                        "Cannot run Studio v3 with_lora while another Studio forge job is active"
                    )

            mod_id = str(body.get("mod_id") or "").strip()
            if not mod_id:
                raise ValueError("Missing required 'mod_id'")
            slug = re.sub(r"[^A-Za-z0-9._-]+", "_", mod_id.split(".")[-1]).strip("._-") or "studio_v3_pack"
            out_raw = body.get("out_dir")
            if out_raw:
                out_dir = _validate_local_path(out_raw, forbid_system_write=True)
            else:
                out_dir = (
                    Path(__file__).resolve().parents[1] / ".cache" / "mod_studio" / "v3_out" / f"{slug}.aimod"
                ).resolve()
            out_dir = validate_safe_aimod_out_dir(
                _validate_local_path(out_dir, forbid_system_write=True)
            )
            with self._lock:
                self._assert_not_mounted_or_registered_dir(out_dir)

            if pack_kind == "knowledge":
                in_paths = [
                    self._validate_studio_input_path(p)
                    for p in (body.get("input_paths") or [])
                    if str(p).strip()
                ]
                res = forge_knowledge_pack(
                    mod_id=mod_id,
                    display_name=str(body.get("display_name") or mod_id),
                    out_mod_dir=out_dir,
                    input_paths=in_paths,
                    inline_markdown=str(body.get("inline_markdown") or ""),
                    topics=list(body.get("topics") or []),
                    keywords=list(body.get("keywords") or []),
                    override_mode=str(body.get("override_mode") or "blend"),
                    export_zip=bool(body.get("export_zip", False)),
                )
            elif pack_kind == "roleplay_world":
                lore_paths = [
                    self._validate_studio_input_path(p)
                    for p in (body.get("lore_paths") or [])
                    if str(p).strip()
                ]
                chars_p = body.get("characters_path")
                res = forge_roleplay_world_pack(
                    mod_id=mod_id,
                    display_name=str(body.get("display_name") or mod_id),
                    out_mod_dir=out_dir,
                    lore_paths=lore_paths,
                    lore_markdown=str(body.get("lore_markdown") or ""),
                    characters_path=self._validate_studio_input_path(chars_p) if chars_p else None,
                    characters=body.get("characters"),
                    world_spec=body.get("world_spec"),
                    override_mode=str(body.get("override_mode") or "blend"),
                    dialogue_bank_mode=str(body.get("dialogue_bank_mode") or "auto"),
                    with_lora=bool(body.get("with_lora", False)),
                    lora_backend=str(body.get("lora_backend") or "cpu-fast"),
                    include_tier_m=bool(body.get("include_tier_m", False)),
                    export_zip=bool(body.get("export_zip", False)),
                )
            elif pack_kind == "model_roster":
                wp = body.get("workers_path")
                res = forge_model_roster_pack(
                    mod_id=mod_id,
                    out_mod_dir=out_dir,
                    workers_path=self._validate_studio_input_path(wp) if wp else None,
                    workers=body.get("workers"),
                    version=str(body.get("version") or "1.0.0"),
                    override_mode=str(body.get("override_mode") or "replace"),
                    description=str(body.get("description") or "Pure-data model roster cartridge."),
                    include_l2_summary=bool(body.get("include_l2_summary", True)),
                    export_zip=bool(body.get("export_zip", False)),
                )
            else:
                raise ValueError(
                    f"Unsupported pack_kind {pack_kind!r}; expected 'knowledge', 'roleplay_world', or 'model_roster'"
                )

            if bool(body.get("install_shelf", False)):
                with self._lock:
                    if self._mod_shelf is not None and self._mod_shelf.catalog.shelf_dirs:
                        shelf_root = Path(self._mod_shelf.catalog.shelf_dirs[0]).resolve()
                        shelf_dst = validate_safe_aimod_out_dir(shelf_root / out_dir.name)
                        self._assert_not_mounted_or_registered_dir(shelf_dst)
                        if shelf_dst != out_dir:
                            s_stage = (
                                shelf_root / f".stage_{shelf_dst.name}_{uuid.uuid4().hex[:8]}"
                            ).resolve()
                            try:
                                shutil.copytree(out_dir, s_stage)
                                atomic_publish_staged_dir(s_stage, shelf_dst)
                            finally:
                                if s_stage.exists():
                                    shutil.rmtree(s_stage, ignore_errors=True)
                        self._mod_shelf.catalog.index_mod_dir(shelf_dst)
                        res["installed_shelf_path"] = str(shelf_dst)

            return scrub_pii_obj(res, repo_root=repo_root)
        finally:
            self._studio_v3_lock.release()

    def switch_core_profile(
        self,
        core_profile: str,
        *,
        persist_config: bool = True,
        ov_models_root: str | Path | None = None,
        _initiated_by_auto_game: bool = False,
    ) -> dict[str, Any]:
        """Atomically hot-switch between official NPU core profiles (`balanced` <-> `ultra-slim`).

        Drains in-flight requests under `self._lock`, closes and GC-releases the previous NPU
        pipeline BEFORE allocating the new one (zero dual-model Working Set spike), and
        automatically re-resolves all mounted `.aimod` `adapters/<core_family>/` folders.
        """
        target_profile = str(core_profile or "").strip().lower()
        if target_profile not in VALID_CORE_PROFILES:
            raise ValueError(
                f"Unknown core_profile {core_profile!r}; expected one of {list(VALID_CORE_PROFILES)}"
            )

        if not _initiated_by_auto_game:
            self._auto_game_watcher.notify_manual_profile_switch(target_profile)

        t0 = time.perf_counter()
        with self._lock:
            if target_profile == self._core_profile:
                slots, cvecs, comb_a, b_stat = self._collect_active_adapter_telemetry_locked()
                return {
                    "status": "ok",
                    "noop": True,
                    "elapsed_ms": 0.0,
                    "previous_core_profile": self._core_profile,
                    "core_profile": self._core_profile,
                    "active_core_family": self._active_core_family,
                    "model_id": self._model_id,
                    "active_lora_slots": slots,
                    "active_cvec_mods": cvecs,
                    "combined_lora_alpha": comb_a,
                    "lora_budget_status": b_stat,
                    "config_persisted": False,
                }

            if self._core_factory is None:
                raise ValueError(
                    "Live core profile hot-switch is unavailable (requires direct OpenVINO HAL mode with core_factory)"
                )

            prev_profile = self._core_profile
            prev_family = self._active_core_family
            prev_model_id = self._model_id
            prev_profile_name = self._profile_name
            prev_persona_id = self._persona_id
            prev_load_order = tuple(self._load_order)
            had_lora_bridge = getattr(self._core, "lora_bridge", None) is not None
            mounted_paths = [
                self._loader._registered[mid].root_dir
                for mid in prev_load_order
                if mid in self._loader._registered
            ]
            if not mounted_paths and self._mod_shelf is not None:
                mounted_paths = [e.path for e in self._mod_shelf.catalog.entries.values()]

            spec = get_core_profile_spec(target_profile)
            ov_root_p = Path(ov_models_root).resolve() if ov_models_root is not None else None
            target_model_dir = resolve_core_profile_model_dir(target_profile, ov_models_root=ov_root_p)
            if spec.opt_in and not (target_model_dir / "openvino_model.xml").is_file():
                raise FileNotFoundError(
                    f"Opt-in Tier-{spec.tier} profile '{target_profile}' is not installed at "
                    f"'{target_model_dir}'. Keeping active '{self._core_profile}' core untouched."
                )
            want_lora: str | bool = True if had_lora_bridge else self._enable_lora_slots

            # Step 1: Close old HAL backend & release ALL pipeline/adapter references BEFORE
            # allocating the new pipeline (guarantees zero dual-model Working Set spike on NPU).
            old_core = self._core
            old_hal = self._hal
            old_bridge = getattr(old_core, "lora_bridge", None)
            if old_bridge is not None:
                try:
                    cache_d = getattr(old_bridge, "_adapter_cache", None)
                    if isinstance(cache_d, dict):
                        cache_d.clear()
                    setattr(old_bridge, "_zero_a", None)
                    setattr(old_bridge, "_zero_b", None)
                except Exception:
                    pass
            if old_core is not None:
                for attr_name in ("lora_bridge", "backend", "_backend"):
                    if hasattr(old_core, attr_name):
                        try:
                            setattr(old_core, attr_name, None)
                        except Exception:
                            pass
            self._core = None  # type: ignore[assignment]
            self._hal = None
            if self._fsm is not None:
                self._fsm.core = None  # type: ignore[assignment]
                self._fsm = None
            if old_hal is not None:
                try:
                    old_hal.close()
                except Exception:
                    pass
            del old_bridge, old_core, old_hal
            gc.collect()
            if os.name == "nt":
                try:
                    import ctypes

                    k32 = ctypes.WinDLL("kernel32", use_last_error=False)
                    k32.GetCurrentProcess.restype = ctypes.c_void_p
                    k32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
                    k32.SetProcessWorkingSetSize(k32.GetCurrentProcess(), ctypes.c_size_t(-1), ctypes.c_size_t(-1))
                except Exception:
                    pass

            # Step 2: Construct new core adapter & HAL backend via injected core_factory
            def _invoke_factory(prof: str, mdir: Path) -> tuple[LocalCoreInterface, IEngineBackend | None]:
                kwargs_f: dict[str, Any] = {
                    "core_profile": prof,
                    "ov_model": str(mdir),
                    "ov_device": self._ov_device,
                    "ov_cache_dir": str(self._ov_cache_dir) if self._ov_cache_dir else None,
                    "ov_max_prompt_len": self._ov_max_prompt_len,
                    "use_triage_head": self._use_triage_head,
                    "enable_lora_slots": want_lora,
                    "initial_mod_paths": mounted_paths,
                }
                try:
                    return self._core_factory(  # type: ignore[misc]
                        **kwargs_f,
                        speculative_mode=self._speculative_mode,
                        strict_device=self._strict_device,
                    )
                except TypeError:
                    try:
                        return self._core_factory(**kwargs_f, speculative_mode=self._speculative_mode)  # type: ignore[misc]
                    except TypeError:
                        return self._core_factory(**kwargs_f)  # type: ignore[misc]

            try:
                new_core, new_hal = _invoke_factory(target_profile, target_model_dir)
            except Exception as load_exc:
                # Attempt clean rollback to previous core profile
                rollback_ok = False
                if prev_profile in VALID_CORE_PROFILES:
                    try:
                        prev_model_dir = resolve_core_profile_model_dir(prev_profile, ov_models_root=ov_root_p)
                        rb_core, rb_hal = _invoke_factory(prev_profile, prev_model_dir)
                        self._core = rb_core
                        self._hal = rb_hal
                        self._core_profile = prev_profile
                        self._active_core_family = prev_family
                        self._model_id = prev_model_id
                        self._multiplexer.reconfigure_for_capabilities(
                            getattr(rb_hal, "capabilities", None) if rb_hal is not None else None,
                            tier=OFFICIAL_CORE_PROFILES[prev_profile].tier,
                        )
                        self._activate_locked(prev_profile_name, prev_persona_id, prev_load_order)
                        rollback_ok = True
                    except Exception:
                        rollback_ok = False
                if not rollback_ok:
                    self._restart_requested = True
                raise RuntimeError(
                    f"Core profile switch '{prev_profile}' -> '{target_profile}' failed "
                    f"(rollback={'ok' if rollback_ok else 'failed_restart_42'}): {type(load_exc).__name__}: {load_exc}"
                ) from load_exc

            # Step 3: Bind new pipeline, re-resolve mounted adapters/<new_core_family>/, rebind FSM
            self._core = new_core
            self._hal = new_hal
            new_turbo = getattr(new_core, "turbo_controller", None)
            if new_turbo is not None:
                self._turbo_controller = new_turbo
            elif hasattr(new_core, "turbo_controller"):
                try:
                    setattr(new_core, "turbo_controller", self._turbo_controller)
                except Exception:
                    pass
            self._core_profile = target_profile
            hal_mp = getattr(new_hal, "_model_path", None) if new_hal is not None else None
            self._active_core_family = (
                detect_core_family_from_model_dir(hal_mp) if hal_mp is not None else spec.core_family
            )
            self._model_id = Path(hal_mp).name if hal_mp is not None else spec.model_dir_name
            if new_hal is not None:
                self._engine_mode = "openvino_direct_hal"
                self._engine_name = type(new_hal).__name__
                self._device_label = new_hal.capabilities.device_name or new_hal.capabilities.tier
            new_dev_info = getattr(new_core, "device_info", None)
            if isinstance(new_dev_info, Mapping):
                self._device_info = {
                    "requested_device": str(new_dev_info.get("requested_device") or self._ov_device),
                    "resolved_device": str(new_dev_info.get("resolved_device") or self._ov_device.upper()),
                    "available_devices": list(new_dev_info.get("available_devices") or []),
                    "device_full_name": str(new_dev_info.get("device_full_name") or self._device_label),
                    "fallback_active": bool(new_dev_info.get("fallback_active", False)),
                    "fallback_reason": new_dev_info.get("fallback_reason"),
                }

            self._multiplexer.reconfigure_for_capabilities(
                getattr(new_hal, "capabilities", None) if new_hal is not None else None,
                tier=spec.tier,
            )
            self._activate_locked(prev_profile_name, prev_persona_id, prev_load_order)

            # Step 4: Optionally persist new ov_model + core_profile into gateway_config.json
            persist_info: dict[str, Any] = {"persisted": False}
            if persist_config and self._gateway_config_path is not None and self._gateway_config_path.is_file():
                persist_info = _update_gateway_config_profile_atomic(
                    self._gateway_config_path,
                    profile_name=target_profile,
                    target_model_dir=Path(hal_mp) if hal_mp is not None else target_model_dir,
                )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            slots, cvecs, comb_a, b_stat = self._collect_active_adapter_telemetry_locked()
            return {
                "status": "ok",
                "noop": False,
                "elapsed_ms": round(elapsed_ms, 2),
                "previous_core_profile": prev_profile,
                "core_profile": self._core_profile,
                "active_core_family": self._active_core_family,
                "model_id": self._model_id,
                "active_lora_slots": slots,
                "active_cvec_mods": cvecs,
                "combined_lora_alpha": comb_a,
                "lora_budget_status": b_stat,
                "config_persisted": bool(persist_info.get("persisted", False)),
                "memory_mb": _current_process_memory_mb(),
            }

    def _persist_mod_manifest_tuning_locked(
        self,
        mod_id: str,
        *,
        alpha: float | None = None,
        cvec_weight: float | None = None,
        reset_default: bool = False,
    ) -> bool:
        """Persist tuned alpha/cvec_weight into `<mod>/manifest.json` with first-edit backup & exact reset."""
        reg = self._loader._registered.get(mod_id)
        if reg is None:
            raise KeyError(f"Mod {mod_id!r} is not registered")
        manifest_path = reg.root_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"manifest.json not found for mod {mod_id!r}")

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        comps = manifest.setdefault("components", {})
        studio_meta = manifest.get("studio_meta")
        had_studio_meta = isinstance(studio_meta, dict)
        if not had_studio_meta:
            studio_meta = {}
            manifest["studio_meta"] = studio_meta

        changed = False
        lora_cfg = comps.get("sidecar_lora")
        cvec_cfg = comps.get("persona_cvec")

        if reset_default:
            if isinstance(lora_cfg, dict) and "original_default_alpha" in studio_meta:
                lora_cfg["default_alpha"] = float(studio_meta.pop("original_default_alpha"))
                changed = True
            if isinstance(cvec_cfg, dict) and "original_cvec_weight" in studio_meta:
                cvec_cfg["weight"] = float(studio_meta.pop("original_cvec_weight"))
                changed = True
            if (not had_studio_meta) and not studio_meta:
                manifest.pop("studio_meta", None)
        else:
            if alpha is not None and isinstance(lora_cfg, dict):
                if "original_default_alpha" not in studio_meta:
                    studio_meta["original_default_alpha"] = float(lora_cfg.get("default_alpha", 0.8))
                lora_cfg["default_alpha"] = round(float(alpha), 4)
                changed = True
            if cvec_weight is not None and isinstance(cvec_cfg, dict):
                if "original_cvec_weight" not in studio_meta:
                    studio_meta["original_cvec_weight"] = float(cvec_cfg.get("weight", 0.06))
                cvec_cfg["weight"] = round(float(cvec_weight), 4)
                changed = True

        if changed:
            _atomic_write_json(manifest_path, manifest)
            self._loader.register_mod(reg.root_dir)
            if self._mod_shelf is not None:
                try:
                    self._mod_shelf.catalog.index_mod_dir(reg.root_dir)
                except Exception:
                    pass
        return changed

    def tune_mod_adapters(
        self,
        *,
        mod_id: str | None = None,
        alpha: float | None = None,
        cvec_weight: float | None = None,
        persist: bool = False,
        reset_default: bool = False,
        normalize_two_slot_budget: bool = False,
        target_budget: float = 1.00,
    ) -> dict[str, Any]:
        """Live `< 1 ms` 2-Slot LoRA & Control Vector mixer with optional cartridge persistence/reset."""
        if alpha is not None:
            a_val = float(alpha)
            if a_val < 0.0 or a_val > 1.25:
                raise ValueError(f"alpha must be within [0.0, 1.25] (got {a_val})")
        else:
            a_val = None

        if cvec_weight is not None:
            c_val = float(cvec_weight)
            if c_val < 0.0 or c_val > 0.15:
                raise ValueError(f"cvec_weight must be within [0.0, 0.15] (got {c_val})")
        else:
            c_val = None

        tb_val = float(target_budget)
        if tb_val < 0.05 or tb_val > 1.25:
            raise ValueError(f"target_budget must be within [0.05, 1.25] (got {tb_val})")

        t0 = time.perf_counter()
        with self._lock:
            mount = self._loader.active_mount
            if mount is None:
                raise ValueError("No active profile mount")

            persisted_mods: list[str] = []
            normalized = False

            if normalize_two_slot_budget:
                slot_a = mount.selected_lora_slots.get("base_lang")
                slot_b = mount.selected_lora_slots.get("domain")
                if slot_a is not None and slot_b is not None:
                    mid_a, pth_a, cur_a = slot_a
                    mid_b, pth_b, cur_b = slot_b
                    total = float(cur_a) + float(cur_b)
                    if total > tb_val + 1e-9 and total > 1e-9:
                        scale = tb_val / total
                        new_a = round(float(cur_a) * scale, 4)
                        new_b = round(tb_val - new_a, 4)
                        self._runtime_alpha_overrides[mid_a] = new_a
                        self._runtime_alpha_overrides[mid_b] = new_b
                        mount.selected_lora_slots["base_lang"] = (mid_a, pth_a, new_a)
                        mount.selected_lora_slots["domain"] = (mid_b, pth_b, new_b)
                        normalized = True
                        if persist:
                            if self._persist_mod_manifest_tuning_locked(mid_a, alpha=new_a):
                                persisted_mods.append(mid_a)
                            if self._persist_mod_manifest_tuning_locked(mid_b, alpha=new_b):
                                persisted_mods.append(mid_b)
            else:
                target_mid = str(mod_id or "").strip()
                if not target_mid:
                    raise ValueError("Field 'mod_id' is required unless 'normalize_two_slot_budget' is true")
                if target_mid not in self._loader._registered:
                    raise KeyError(f"Mod {target_mid!r} is not registered")

                if reset_default:
                    self._runtime_alpha_overrides.pop(target_mid, None)
                    self._runtime_cvec_overrides.pop(target_mid, None)
                    if persist:
                        if self._persist_mod_manifest_tuning_locked(target_mid, reset_default=True):
                            persisted_mods.append(target_mid)
                    reg = self._loader._registered[target_mid]
                    comps = reg.manifest.get("components") or {}
                    def_alpha = float((comps.get("sidecar_lora") or {}).get("default_alpha", 0.8))
                    def_cvec = float((comps.get("persona_cvec") or {}).get("weight", 0.06))
                    for role in ("base_lang", "domain"):
                        if role in mount.selected_lora_slots and mount.selected_lora_slots[role][0] == target_mid:
                            _, pth, _ = mount.selected_lora_slots[role]
                            mount.selected_lora_slots[role] = (target_mid, pth, def_alpha)
                    for idx, (cmid, cpth, _cwt) in enumerate(mount.active_cvec_paths):
                        if cmid == target_mid:
                            mount.active_cvec_paths[idx] = (cmid, cpth, def_cvec)
                else:
                    if a_val is None and c_val is None:
                        raise ValueError("Provide 'alpha', 'cvec_weight', 'reset_default=true', or 'normalize_two_slot_budget=true'")
                    if a_val is not None:
                        self._runtime_alpha_overrides[target_mid] = round(a_val, 4)
                    if c_val is not None:
                        self._runtime_cvec_overrides[target_mid] = round(c_val, 4)
                    if persist:
                        if self._persist_mod_manifest_tuning_locked(
                            target_mid,
                            alpha=a_val,
                            cvec_weight=c_val,
                        ):
                            persisted_mods.append(target_mid)
                        # Once persisted to manifest, runtime override matches manifest cleanly
                        if a_val is not None:
                            self._runtime_alpha_overrides.pop(target_mid, None)
                        if c_val is not None:
                            self._runtime_cvec_overrides.pop(target_mid, None)
                        # Sync mount base values from reloaded manifest
                        reg = self._loader._registered[target_mid]
                        comps = reg.manifest.get("components") or {}
                        if a_val is not None:
                            for role in ("base_lang", "domain"):
                                if role in mount.selected_lora_slots and mount.selected_lora_slots[role][0] == target_mid:
                                    _, pth, _ = mount.selected_lora_slots[role]
                                    mount.selected_lora_slots[role] = (
                                        target_mid,
                                        pth,
                                        float((comps.get("sidecar_lora") or {}).get("default_alpha", a_val)),
                                    )
                        if c_val is not None:
                            for idx, (cmid, cpth, _cwt) in enumerate(mount.active_cvec_paths):
                                if cmid == target_mid:
                                    mount.active_cvec_paths[idx] = (
                                        cmid,
                                        cpth,
                                        float((comps.get("persona_cvec") or {}).get("weight", c_val)),
                                    )

            rebind_ms = self._rebind_active_adapters_fast_locked()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            slots, cvecs, comb_a, b_stat = self._collect_active_adapter_telemetry_locked()
            return {
                "status": "ok",
                "elapsed_ms": round(elapsed_ms, 3),
                "rebind_ms": round(rebind_ms, 3),
                "persisted": bool(persist and persisted_mods),
                "persisted_mods": persisted_mods,
                "reset_default": bool(reset_default),
                "normalized": normalized,
                "active_lora_slots": slots,
                "active_cvec_mods": cvecs,
                "combined_lora_alpha": comb_a,
                "budget_status": b_stat,
                "lora_budget_status": b_stat,
            }

    def import_aimod_package(
        self,
        *,
        filename: str | None = None,
        zip_base64: str | None = None,
        source_dir: str | Path | None = None,
        overwrite: bool = True,
        mount: bool = False,
        pin: bool = False,
        target_shelf_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Quarantine-verified `.aimod.zip` (or local folder) pure-data installer into ModShelf.

        Pre-extraction quarantine rejects Zip-Slip / symlinks (`HTTP 400`) and ANY non-whitelisted
        or executable file extension (`HTTP 403 mod_security_violation`) BEFORE writing 1 byte to disk.
        """
        t0 = time.perf_counter()
        has_zip = zip_base64 is not None and str(zip_base64).strip() != ""
        has_dir = source_dir is not None and str(source_dir).strip() != ""
        if not has_zip and not has_dir:
            raise ValueError("Provide either 'zip_base64' or 'source_dir' to import an .aimod package")

        poc_root = Path(__file__).resolve().parents[1]
        repo_root = poc_root.parent
        staging_root = poc_root / ".cache" / "mod_imports" / uuid.uuid4().hex

        zip_bytes: bytes | None = None
        safe_zip_entries: list[tuple[zipfile.ZipInfo, Path]] = []

        # Phase 1: Pre-Extraction Quarantine (0 bytes written to disk on rejection!)
        if has_zip:
            b64_raw = str(zip_base64).strip()
            if "," in b64_raw[:64] and b64_raw[:32].lower().startswith("data:"):
                b64_raw = b64_raw.split(",", 1)[1]
            try:
                zip_bytes = base64.b64decode(b64_raw, validate=True)
            except Exception as exc:
                raise ValueError(f"Invalid base64 payload in 'zip_base64': {exc}") from exc
            if len(zip_bytes) == 0:
                raise ValueError("Empty ZIP archive payload")
            if len(zip_bytes) > _MAX_IMPORT_ZIP_BYTES:
                raise ValueError(
                    f"Compressed archive size ({len(zip_bytes)} bytes) exceeds 64 MiB limit"
                )
            try:
                zf_probe = zipfile.ZipFile(io.BytesIO(zip_bytes), "r")
            except zipfile.BadZipFile as exc:
                raise ValueError(f"Corrupt or invalid ZIP archive: {exc}") from exc

            with zf_probe:
                total_uncomp = 0
                for info in zf_probe.infolist():
                    raw_name = info.filename
                    if "\x00" in raw_name:
                        raise ValueError(f"Null byte in ZIP entry path: {raw_name!r}")
                    norm_slash = raw_name.replace("\\", "/")
                    if norm_slash.startswith("/") or _DRIVE_PREFIX_RE.match(norm_slash):
                        raise ValueError(f"Absolute path / drive letter rejected in ZIP entry: {raw_name!r}")
                    parts = [p for p in norm_slash.split("/") if p]
                    if any(p == ".." for p in parts):
                        raise ValueError(f"Zip-Slip parent traversal ('..') rejected: {raw_name!r}")
                    unix_mode = (info.external_attr >> 16) & 0o170000
                    if unix_mode == 0o120000:
                        raise ValueError(f"Symbolic link entry rejected in ZIP archive: {raw_name!r}")
                    if info.is_dir() or norm_slash.endswith("/"):
                        continue
                    if not parts:
                        continue
                    # Ignore harmless OS archive metadata only
                    if parts[0] == "__MACOSX" or parts[-1].lower() in _IGNORED_OS_ARCHIVE_BASENAMES:
                        continue
                    ext = Path(parts[-1]).suffix.lower()
                    if ext not in ALLOWED_PURE_DATA_EXTS:
                        raise ModSecurityViolationError(
                            f"Pure-Data Quarantine blocked disallowed file '{norm_slash}' (ext={ext!r}) prior to extraction!"
                        )
                    total_uncomp += max(0, int(info.file_size))
                    if total_uncomp > _MAX_IMPORT_UNCOMPRESSED_BYTES:
                        raise ValueError(
                            f"Uncompressed archive size ({total_uncomp} bytes) exceeds 128 MiB limit"
                        )
                    safe_zip_entries.append((info, Path(*parts)))

                if not safe_zip_entries:
                    raise ValueError("ZIP archive contains no valid pure-data .aimod files")
        else:
            src_dir_p = _validate_local_path(str(source_dir), must_exist=True, expect_dir=True)
            _verify_pure_data_strict_dir(src_dir_p)

        # Phase 2: Workspace Staging Extraction (never OS %TEMP%; inherits workspace NTFS ACL)
        staging_root.mkdir(parents=True, exist_ok=True)
        try:
            if has_zip:
                assert zip_bytes is not None
                actual_bytes_written = 0
                with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                    for info, rel_p in safe_zip_entries:
                        dest = (staging_root / rel_p).resolve()
                        if staging_root.resolve() not in dest.parents:
                            raise ValueError(f"Resolved ZIP target escapes staging directory: {info.filename!r}")
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info, "r") as src_fh, dest.open("wb") as dst_fh:
                            while True:
                                chunk = src_fh.read(65536)
                                if not chunk:
                                    break
                                actual_bytes_written += len(chunk)
                                if actual_bytes_written > _MAX_IMPORT_UNCOMPRESSED_BYTES:
                                    raise ValueError("Actual extracted bytes exceeded 128 MiB limit")
                                dst_fh.write(chunk)
            else:
                src_dir_p = _validate_local_path(str(source_dir), must_exist=True, expect_dir=True)
                shutil.copytree(src_dir_p, staging_root / src_dir_p.name)

            # Locate cartridge root containing manifest.json (top-level or single <name>.aimod/ folder)
            if (staging_root / "manifest.json").is_file():
                mod_root = staging_root
                top_folder_hint = Path(str(filename or "")).stem.removesuffix(".aimod")
            else:
                subdirs = [d for d in staging_root.iterdir() if d.is_dir()]
                top_files = [f for f in staging_root.iterdir() if f.is_file()]
                if len(subdirs) == 1 and not top_files and (subdirs[0] / "manifest.json").is_file():
                    mod_root = subdirs[0]
                    top_folder_hint = subdirs[0].name.removesuffix(".aimod")
                else:
                    raise ValueError(
                        "manifest.json not found at archive root or inside a single top-level .aimod folder"
                    )

            # Phase 3: Privacy zero-leak check, SQLite DELETE normalization & strict pure-data verification
            _assert_json_zero_private_leak(mod_root)
            for db_f in sorted(mod_root.rglob("*.db")):
                if db_f.is_file():
                    _normalize_sqlite_delete_journal(db_f)

            rel_files = _verify_pure_data_strict_dir(mod_root)
            manifest = json.loads((mod_root / "manifest.json").read_text(encoding="utf-8"))
            raw_mod_id = str(manifest.get("mod_id", "")).strip()
            if not raw_mod_id:
                raise ValueError("manifest.json is missing required non-empty 'mod_id'")
            safe_mod_id = _sanitize_mod_id(raw_mod_id, fallback="imported.mod")
            display_name = str(manifest.get("display_name", safe_mod_id)).strip() or safe_mod_id

            # Compute SHA-256 inventory & total size
            total_bytes = 0
            sha256_map: dict[str, str] = {}
            for rf in rel_files:
                fp = mod_root / rf
                data_b = fp.read_bytes()
                total_bytes += len(data_b)
                sha256_map[rf] = hashlib.sha256(data_b).hexdigest()

            target_abi = manifest.get("target_abi") or {}
            supported_fams = list(target_abi.get("supported_core_families") or [])
            if not supported_fams:
                adapters_dir = mod_root / "adapters"
                if adapters_dir.is_dir():
                    supported_fams = sorted(d.name for d in adapters_dir.iterdir() if d.is_dir())
            if not supported_fams:
                cf = str(target_abi.get("core_family", "any"))
                supported_fams = [cf]

            slug = _safe_folder_slug(
                top_folder_hint or safe_mod_id.split(".")[-1],
                fallback="imported_mod",
            )

            with self._lock:
                if target_shelf_dir is not None and str(target_shelf_dir).strip():
                    shelf_root = _validate_local_path(target_shelf_dir, forbid_system_write=True)
                elif self._mod_shelf is not None and self._mod_shelf.catalog.shelf_dirs:
                    shelf_root = self._mod_shelf.catalog.shelf_dirs[0]
                else:
                    shelf_root = (repo_root / "runtime" / "mods_shelf").resolve()
                shelf_root.mkdir(parents=True, exist_ok=True)
                dest_dir = (shelf_root / f"{slug}.aimod").resolve()
                dest_dir = _validate_local_path(dest_dir, forbid_system_write=True)
                if dest_dir.exists():
                    if not overwrite:
                        raise ValueError(f"Target cartridge '{dest_dir.name}' already exists (set overwrite=true)")
                    shutil.rmtree(dest_dir)

                shutil.copytree(mod_root, dest_dir)
                _verify_pure_data_strict_dir(dest_dir)

                if self._mod_shelf is not None:
                    if shelf_root not in self._mod_shelf.catalog.shelf_dirs:
                        self._mod_shelf.catalog.add_shelf_dir(shelf_root, scan=False)
                    self._mod_shelf.catalog.scan_all()

                switch_ms = 0.0
                actually_mounted = False
                actually_pinned = False
                if mount or pin:
                    reg = self._loader.register_mod(dest_dir)
                    if self._mod_shelf is not None:
                        self._mod_shelf.pin_mod(reg.mod_id)
                        new_order = self._mod_shelf.combined_load_order
                        actually_pinned = True
                    else:
                        new_order = tuple([m for m in self._load_order if m != reg.mod_id] + [reg.mod_id])
                        actually_pinned = bool(pin)
                    switch_ms = self._activate_locked(self._profile_name, self._persona_id, new_order)
                    actually_mounted = True

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "status": "ok",
                    "pure_data_verified": True,
                    "mod_id": safe_mod_id,
                    "display_name": display_name,
                    "installed_path": str(dest_dir),
                    "folder_name": dest_dir.name,
                    "file_count": len(rel_files),
                    "sha256_file_count": len(sha256_map),
                    "total_size_mb": round(total_bytes / (1024.0 * 1024.0), 4),
                    "supported_core_families": supported_fams,
                    "mounted": actually_mounted,
                    "pinned": actually_pinned,
                    "switch_elapsed_ms": round(switch_ms, 3),
                    "elapsed_ms": round(elapsed_ms, 2),
                }
        finally:
            shutil.rmtree(staging_root, ignore_errors=True)

    # ------------------------------------------------------------------
    # Stage-16C+16D: Setup Doctor, GUI Mod Studio & Auto-Game Watcher
    # ------------------------------------------------------------------

    def _on_studio_shelf_installed(self, installed_dir: Path) -> None:
        with self._lock:
            if self._mod_shelf is not None:
                shelf_parent = installed_dir.parent.resolve()
                if shelf_parent not in self._mod_shelf.shelf_dirs:
                    self._mod_shelf.add_shelf_dir(shelf_parent)
                self._mod_shelf.rescan()

    def get_setup_doctor(
        self,
        *,
        daemon_port: int = 18080,
        force_ov_refresh: bool = False,
        ov_models_root: str | Path | None = None,
        ov_cache_dir: str | Path | None = None,
        hermes_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        return run_setup_doctor(
            self,
            ov_models_root=Path(ov_models_root) if ov_models_root else None,
            ov_cache_dir=Path(ov_cache_dir) if ov_cache_dir else None,
            hermes_dir=Path(hermes_dir) if hermes_dir else None,
            daemon_port=int(daemon_port),
            force_ov_refresh=bool(force_ov_refresh),
        )

    def execute_setup_doctor_action(
        self,
        *,
        action: str,
        dry_run: bool = False,
        daemon_port: int = 18080,
        hermes_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        return run_setup_doctor_action(
            self,
            action=action,
            dry_run=bool(dry_run),
            hermes_dir=Path(hermes_dir) if hermes_dir else None,
            daemon_port=int(daemon_port),
        )

    def get_studio_recipes(self) -> dict[str, Any]:
        return list_studio_recipes()

    def validate_studio_recipe_draft(
        self,
        draft: Mapping[str, Any],
        *,
        knowledge_markdown: str | None = None,
    ) -> dict[str, Any]:
        return validate_draft_recipe(draft, knowledge_markdown=knowledge_markdown)

    def start_studio_forge_job(
        self,
        *,
        recipe: Mapping[str, Any],
        backend: str = "cpu-fast",
        expand_count: int = 12,
        train_steps: int = 320,
        install_shelf: bool = False,
        target_shelf_dir: str | Path | None = None,
        knowledge_markdown: str | None = None,
    ) -> dict[str, Any]:
        return self._studio_jobs.start_job(
            recipe=recipe,
            backend=backend,
            expand_count=expand_count,
            train_steps=train_steps,
            install_shelf=install_shelf,
            target_shelf_dir=target_shelf_dir,
            knowledge_markdown=knowledge_markdown,
        )

    def list_studio_forge_jobs(self) -> dict[str, Any]:
        return self._studio_jobs.list_jobs()

    def get_studio_forge_job(self, job_id: str) -> dict[str, Any]:
        return self._studio_jobs.get_job(job_id)

    def export_studio_colab_bundle(
        self,
        draft: Mapping[str, Any],
        *,
        knowledge_markdown: str | None = None,
    ) -> dict[str, Any]:
        return export_colab_forge_bundle(draft, knowledge_markdown=knowledge_markdown)

    def get_auto_game_config(self) -> dict[str, Any]:
        return {"status": "ok", **self._auto_game_watcher.get_config_and_state()}

    def configure_auto_game(
        self,
        *,
        enabled: bool | None = None,
        watch_patterns: Sequence[str] | None = None,
        poll_interval_sec: float | None = None,
        enter_polls: int | None = None,
        exit_cooldown_polls: int | None = None,
        poll_now: bool = False,
    ) -> dict[str, Any]:
        st = self._auto_game_watcher.configure(
            enabled=enabled,
            watch_patterns=watch_patterns,
            poll_interval_sec=poll_interval_sec,
            enter_polls=enter_polls,
            exit_cooldown_polls=exit_cooldown_polls,
            poll_now=poll_now,
        )
        return {"status": "ok", **st}

    def poll_auto_game_once(self) -> dict[str, Any]:
        return {"status": "ok", **self._auto_game_watcher.poll_once()}

    # ------------------------------------------------------------------
    # Stage-17: Opt-In NPU Turbo Booster, Dynamic Glossary & Live Translator
    # ------------------------------------------------------------------

    def get_turbo_config(self) -> dict[str, Any]:
        with self._lock:
            return {"status": "ok", **self._turbo_controller.get_status()}

    def configure_turbo(
        self,
        *,
        speculative_mode: str | None = None,
        num_assistant_tokens: int | None = None,
        max_ngram_size: int | None = None,
        draft_device: str | None = None,
        persist_config: bool = False,
    ) -> dict[str, Any]:
        """Dynamically toggle Turbo Speculative Decoding (`< 0.05 ms` for off/auto/prompt_lookup)."""
        t0 = time.perf_counter()
        with self._lock:
            needs_reload, sw_ms = self._turbo_controller.update_config(
                mode=speculative_mode,
                num_assistant_tokens=num_assistant_tokens,
                max_ngram_size=max_ngram_size,
                draft_device=draft_device,
            )
            self._speculative_mode = self._turbo_controller.mode
            reloaded_pipeline = False

            # Only reload pipeline under _lock if switching draft_model ON/OFF on a supported device
            if (
                needs_reload
                and self._core_factory is not None
                and self._core_profile in VALID_CORE_PROFILES
                and self._turbo_controller.mode == "draft_model"
                and (self._ov_device != "NPU" or self._turbo_controller.allow_experimental_npu_draft)
            ):
                cur_prof = self._core_profile
                self._core_profile = "_reloading_turbo"
                try:
                    self.switch_core_profile(cur_prof, persist_config=False, _initiated_by_auto_game=True)
                    reloaded_pipeline = True
                except Exception:
                    self._core_profile = cur_prof
                    raise

            persisted = False
            if persist_config and self._gateway_config_path is not None and self._gateway_config_path.is_file():
                cfg = json.loads(self._gateway_config_path.read_text(encoding="utf-8"))
                cfg["speculative_mode"] = self._speculative_mode
                tmp_p = self._gateway_config_path.parent / f".{self._gateway_config_path.name}.{uuid.uuid4().hex[:8]}.tmp"
                try:
                    tmp_p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                    os.replace(tmp_p, self._gateway_config_path)
                    persisted = True
                finally:
                    if tmp_p.exists():
                        try:
                            tmp_p.unlink()
                        except OSError:
                            pass

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            st = self._turbo_controller.get_status()
            return {
                "status": "ok",
                "reloaded_pipeline": reloaded_pipeline,
                "config_persisted": persisted,
                "switch_ms": sw_ms,
                "elapsed_ms": elapsed_ms,
                **st,
            }

    def list_glossary(self, *, scope: str | None = None) -> dict[str, Any]:
        return self._glossary.list_entries(scope=scope)

    def upsert_glossary(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(body.get("entries"), list):
            items = body["entries"]
        else:
            items = [body]
        return self._glossary.upsert_entries(items)

    def delete_glossary(
        self,
        *,
        entry_id: str | None = None,
        source_term: str | None = None,
        scope: str | None = None,
        clear_scope: bool = False,
    ) -> dict[str, Any]:
        return self._glossary.delete_entries(
            entry_id=entry_id,
            source_term=source_term,
            scope=scope,
            clear_scope=clear_scope,
        )

    def export_glossary_aimod(
        self,
        *,
        scope: str = "global",
        mod_id: str | None = None,
        display_name: str | None = None,
        out_dir: str | Path | None = None,
        register_to_shelf: bool = True,
        mount: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            sc_clean = str(scope or "global").strip() or "global"
            slug = "all" if sc_clean == "*" else _safe_folder_slug(sc_clean, fallback="global")
            if out_dir is not None and str(out_dir).strip():
                target_out = _validate_local_path(out_dir, forbid_system_write=True)
            elif self._mod_shelf is not None and self._mod_shelf.catalog.shelf_dirs:
                target_out = (self._mod_shelf.catalog.shelf_dirs[0] / f"glossary_{slug}.aimod").resolve()
            elif self._overlay_mod_dir is not None:
                target_out = (self._overlay_mod_dir.parent / f"glossary_{slug}.aimod").resolve()
            else:
                target_out = (
                    Path(__file__).resolve().parents[1] / ".cache" / "exported_mods" / f"glossary_{slug}.aimod"
                ).resolve()
            target_out = _validate_local_path(target_out, forbid_system_write=True)
            res = self._glossary.export_scope_to_aimod(
                scope=sc_clean,
                out_dir=target_out,
                mod_id=mod_id,
                display_name=display_name,
            )
            if register_to_shelf and self._mod_shelf is not None:
                self._mod_shelf.catalog.index_mod_dir(target_out)
            if mount:
                reg = self._loader.register_mod(target_out)
                if self._mod_shelf is not None:
                    self._mod_shelf.pin_mod(reg.mod_id)
                    new_order = self._mod_shelf.combined_load_order
                else:
                    new_order = tuple([m for m in self._load_order if m != reg.mod_id] + [reg.mod_id])
                self._activate_locked(self._profile_name, self._persona_id, new_order)
                res["mounted"] = True
            else:
                res["mounted"] = False
            return res

    def _resolve_translate_skill_slot_b_locked(self) -> tuple[str, Path, float] | None:
        """Locate `skill_translate_ja_en` Slot-B adapter for the active core family without altering load_order."""
        target_id = TranslationService.TRANSLATE_SKILL_MOD_ID
        candidates: list[Path] = []
        if target_id in self._loader._registered:
            candidates.append(self._loader._registered[target_id].root_dir)
        if self._mod_shelf is not None:
            for ent in self._mod_shelf.catalog.entries.values():
                if ent.mod_id == target_id or ent.path.name == "skill_translate_ja_en.aimod":
                    candidates.append(ent.path)
            for sdir in self._mod_shelf.catalog.shelf_dirs:
                cand = sdir / "skill_translate_ja_en.aimod"
                if cand.is_dir():
                    candidates.append(cand)
        repo_shelf = Path(__file__).resolve().parents[2] / "runtime" / "mods_shelf" / "skill_translate_ja_en.aimod"
        if repo_shelf.is_dir():
            candidates.append(repo_shelf)

        for mod_root in candidates:
            mf_p = mod_root / "manifest.json"
            if not mf_p.is_file():
                continue
            try:
                mf = json.loads(mf_p.read_text(encoding="utf-8"))
                lora_cfg = (mf.get("components") or {}).get("sidecar_lora") or {}
                def_alpha = float(lora_cfg.get("default_alpha", 0.75))
                fam_dir = mod_root / "adapters" / self._active_core_family
                for fname in ("peft_lora.safetensors", "sidecar_lora.safetensors"):
                    fp = fam_dir / fname
                    if fp.is_file():
                        return (str(mf.get("mod_id", target_id)), fp, def_alpha)
            except Exception:
                continue
        return None

    def _make_direct_translate_generator(
        self,
        *,
        style_mode: str,
        saved_slot_a: Any,
        saved_slot_b: Any,
        trans_slot_b: Any,
        token_callback: Callable[[str], bool] | None = None,
        lease: ExecutionLease | None = None,
    ) -> Callable[[list[dict[str, str]], int, str, bool], dict[str, Any]]:
        """Create a single-pass HAL generator temporarily binding Slot-B `skill_translate_ja_en` safely."""

        def _gen(
            messages: list[dict[str, str]],
            max_new_tokens: int,
            eff_style: str,
            prefer_prompt_lookup: bool,
        ) -> dict[str, Any]:
            lora_bridge = getattr(self._core, "lora_bridge", None)
            active_slot_a_info = None
            active_slot_b_info = None
            comb_alpha = 0.0

            if lora_bridge is not None and hasattr(lora_bridge, "bind_slots"):
                if eff_style == "literal_clean":
                    tmp_a = None
                    if trans_slot_b is not None:
                        b_mid, b_pth, b_alp = trans_slot_b
                        tmp_b = (b_mid, b_pth, round(min(float(b_alp), 0.45), 4))
                    else:
                        tmp_b = saved_slot_b
                else:
                    tmp_a = saved_slot_a
                    tmp_b = trans_slot_b if trans_slot_b is not None else saved_slot_b
                    if tmp_a is not None and tmp_b is not None:
                        a_mid, a_pth, a_alp = tmp_a
                        b_mid, b_pth, b_alp = tmp_b
                        new_a = round(min(0.65, max(0.55, float(a_alp) * 0.78)), 4)
                        new_b = round(max(0.25, min(0.45, 1.00 - new_a)), 4)
                        tmp_a = (a_mid, a_pth, new_a)
                        tmp_b = (b_mid, b_pth, new_b)

                lora_bridge.bind_slots(slot_a=tmp_a, slot_b=tmp_b)
                active_slot_a_info = {"mod_id": tmp_a[0], "alpha": tmp_a[2]} if tmp_a is not None else None
                active_slot_b_info = {"mod_id": tmp_b[0], "alpha": tmp_b[2]} if tmp_b is not None else None
                comb_alpha = round(
                    (float(tmp_a[2]) if tmp_a is not None else 0.0)
                    + (float(tmp_b[2]) if tmp_b is not None else 0.0),
                    4,
                )

            eff_cb: Callable[[str], bool] | None = token_callback
            if eff_cb is None and lease is not None and lease.priority == NPUPriority.P2_BACKGROUND:
                eff_cb = lambda _sub: not lease.should_abort()[0]

            try:
                if hasattr(self._core, "generate_direct_chat"):
                    gen_kwargs: dict[str, Any] = {
                        "max_new_tokens": max_new_tokens,
                        "temperature": 0.0,
                        "cvec_phase_gate": True,
                        "prefer_prompt_lookup": prefer_prompt_lookup,
                    }
                    if eff_cb is not None:
                        gen_kwargs["token_callback"] = eff_cb
                    out = self._core.generate_direct_chat(messages, **gen_kwargs)
                else:
                    usr_txt = messages[-1]["content"] if messages else ""
                    txt = self._core.synthesize_with_persona(
                        user_query=usr_txt,
                        structured_facts=[],
                        persona_id=self._persona_id,
                    )
                    aborted_fb = False
                    if eff_cb is not None:
                        acc: list[str] = []
                        for i in range(0, len(txt), 3):
                            piece = txt[i : i + 3]
                            acc.append(piece)
                            if not bool(eff_cb(piece)):
                                aborted_fb = True
                                break
                        if aborted_fb:
                            txt = "".join(acc)
                    out = {
                        "text": txt,
                        "ttft_ms": 0.0,
                        "tpot_ms": 0.0,
                        "tokens_generated": max(1, len(txt) // 3),
                        "throughput_tok_s": 0.0,
                        "turbo_used": self._turbo_controller.get_status()["effective_mode"],
                        "aborted": aborted_fb,
                    }
                out["slot_a_active"] = active_slot_a_info
                out["slot_b_active"] = active_slot_b_info
                out["combined_lora_alpha"] = comb_alpha
                if lease is not None and lease.is_preempted:
                    out["preempted"] = True
                    out["aborted"] = True
                return out
            finally:
                if lora_bridge is not None and hasattr(lora_bridge, "bind_slots"):
                    lora_bridge.bind_slots(slot_a=saved_slot_a, slot_b=saved_slot_b)

        return _gen

    def translate_oneshot(
        self,
        body: Mapping[str, Any],
        *,
        header_priority: str | None = None,
        default_priority: NPUPriority = NPUPriority.P1_INTERACTIVE,
    ) -> dict[str, Any]:
        t_req = time.perf_counter()
        text = str(body.get("text") or "")
        source_lang = str(body.get("source_lang") or "auto")
        target_lang = str(body.get("target_lang") or "auto")
        scopes = body.get("scopes")
        if scopes is not None and not isinstance(scopes, list):
            raise ValueError("Field 'scopes' must be a list of strings")
        style_mode = str(body.get("style_mode") or "literal_clean")
        max_new_tokens = int(body.get("max_new_tokens", 256))
        if max_new_tokens < 8 or max_new_tokens > 1024:
            raise ValueError("max_new_tokens must be within [8, 1024]")

        priority = parse_npu_priority(
            body.get("priority"),
            header_value=header_priority,
            default=default_priority,
        )
        stream_tts = bool(body.get("stream_tts", False))
        runner: StreamingVoiceUtteranceRunner | None = None

        with self._scheduler.acquire(priority, label="translate_oneshot") as lease:
            with self._lock:
                persona_rule = ""
                mount = self._loader.active_mount
                saved_slot_a = mount.selected_lora_slots.get("base_lang") if mount is not None else None
                saved_slot_b = mount.selected_lora_slots.get("domain") if mount is not None else None
                trans_slot_b = self._resolve_translate_skill_slot_b_locked()
                if style_mode == "persona_explain":
                    slot_a_vc_hdr = ""
                    if saved_slot_a is not None:
                        _, pth_a, _ = saved_slot_a
                        vc_p = Path(pth_a).parent / "voice_contract.json"
                        if vc_p.is_file():
                            try:
                                vc_d = json.loads(vc_p.read_text(encoding="utf-8"))
                                slot_a_vc_hdr = str(vc_d.get("compact_header") or "").strip()
                            except Exception:
                                slot_a_vc_hdr = ""
                    if slot_a_vc_hdr:
                        persona_rule = slot_a_vc_hdr
                    elif isinstance(self._core, DirectHALCoreAdapter):
                        persona_rule = self._core._effective_voice_rule(self._persona_id, cvec_phase_gate=True)
                    else:
                        persona_rule = DEFAULT_PERSONA_MODS.get(self._persona_id, "")
                ro_dbs = list(self._fsm.readonly_l2_dbs) if self._fsm is not None else []
                active_persona = (
                    str(saved_slot_a[0]) if saved_slot_a is not None else self._persona_id
                )

            token_cb: Callable[[str], bool] | None = None
            if stream_tts:
                runner = StreamingVoiceUtteranceRunner(
                    voice_io=self._voice_io,
                    lang=target_lang if target_lang in ("ja", "en") else "auto",
                    voice_hint=str(body.get("voice_hint") or ""),
                    rate=int(body.get("rate", 0)),
                    play_audio=bool(body.get("play_audio", False)),
                    emit_hud=bool(body.get("emit_hud", True)),
                    persona_id=active_persona,
                    speaker_label=str(body.get("speaker_label") or ""),
                    emotion_hint=body.get("emotion_hint"),
                    style_mode=style_mode,
                    source_text=text,
                    region_tag=str(body.get("region_tag") or "bottom-center"),
                    gaze_target_xy=body.get("gaze_target_xy"),
                    ttl_ms=int(body.get("ttl_ms", 8000)),
                    t_request_mono=t_req,
                )
                lease.cancel_event = runner.cancel_event
                runner.start()
                token_cb = lambda sub: runner.on_token(sub, abort_check=lease.should_abort)

            gen_fn = self._make_direct_translate_generator(
                style_mode=style_mode,
                saved_slot_a=saved_slot_a,
                saved_slot_b=saved_slot_b,
                trans_slot_b=trans_slot_b,
                token_callback=token_cb,
                lease=lease,
            )
            res = self._translator.run_oneshot(
                text=text,
                generate_fn=gen_fn,
                source_lang=source_lang,
                target_lang=target_lang,
                scopes=scopes,
                style_mode=style_mode,
                persona_rule=persona_rule,
                readonly_l2_dbs=ro_dbs,
                max_new_tokens=max_new_tokens,
            )

        res["priority"] = priority.label
        res["scheduler_wait_ms"] = round(lease.wait_ms, 2)
        if lease.is_preempted:
            res["status"] = "preempted"
            res["preempted"] = True
            res["partial_text"] = str(res.get("translated_text") or "")

        if runner is not None:
            t_gen_done_ms = (time.perf_counter() - t_req) * 1000.0
            cancelled = lease.is_preempted or lease.is_barge_in_cancelled or runner.cancel_event.is_set()
            chunks = runner.finish(cancelled=cancelled)
            first_audio = runner.first_audio_ready_ms
            speedup = round(t_gen_done_ms / first_audio, 2) if (first_audio and first_audio > 0.0) else 0.0
            res["stream_tts"] = {
                "utterance_id": runner.utterance_id,
                "chunks_count": len(chunks),
                "chunks": chunks,
                "first_audio_ready_ms": round(first_audio, 2) if first_audio is not None else None,
                "first_chunk_text_ms": round(runner.first_chunk_text_ms, 2) if runner.first_chunk_text_ms is not None else None,
                "total_generation_ms": round(t_gen_done_ms, 2),
                "total_wall_ms": round((time.perf_counter() - t_req) * 1000.0, 2),
                "speedup_vs_full_wait": speedup,
                "barge_in_cancelled": bool(lease.is_barge_in_cancelled or runner.cancel_event.is_set()),
            }
        elif bool(body.get("emit_hud", False)) and not lease.is_preempted:
            ev = self._hud_bus.publish(
                event_type="translate",
                source_bbox=body.get("source_bbox"),
                region_tag=str(body.get("region_tag") or "bottom-center"),
                speaker_label=str(body.get("speaker_label") or ""),
                source_text=text,
                committed_text=str(res.get("translated_text") or ""),
                provisional_text="",
                tts_commit_delta=str(res.get("translated_text") or ""),
                persona_id=active_persona,
                style_mode=style_mode,
                ttl_ms=int(body.get("ttl_ms", 7000)),
            )
            res["hud_event_id"] = ev["event_id"]
        return res

    def translate_session_chunk(
        self,
        body: Mapping[str, Any],
        *,
        header_priority: str | None = None,
        default_priority: NPUPriority = NPUPriority.P1_INTERACTIVE,
    ) -> dict[str, Any]:
        session_id = str(body.get("session_id") or "")
        chunk_text = str(body.get("chunk_text") or "")
        source_lang = str(body.get("source_lang") or "auto")
        target_lang = str(body.get("target_lang") or "ja")
        scopes = body.get("scopes")
        if scopes is not None and not isinstance(scopes, list):
            raise ValueError("Field 'scopes' must be a list of strings")
        is_utterance_end = bool(body.get("is_utterance_end", False))
        reset = bool(body.get("reset", False))
        max_new_tokens = int(body.get("max_new_tokens", 256))
        if max_new_tokens < 8 or max_new_tokens > 1024:
            raise ValueError("max_new_tokens must be within [8, 1024]")

        priority = parse_npu_priority(
            body.get("priority"),
            header_value=header_priority,
            default=default_priority,
        )

        with self._scheduler.acquire(priority, label="translate_session") as lease:
            with self._lock:
                mount = self._loader.active_mount
                saved_slot_a = mount.selected_lora_slots.get("base_lang") if mount is not None else None
                saved_slot_b = mount.selected_lora_slots.get("domain") if mount is not None else None
                trans_slot_b = self._resolve_translate_skill_slot_b_locked()
                ro_dbs = list(self._fsm.readonly_l2_dbs) if self._fsm is not None else []
                active_persona = self._persona_id

            gen_fn = self._make_direct_translate_generator(
                style_mode="literal_clean",
                saved_slot_a=saved_slot_a,
                saved_slot_b=saved_slot_b,
                trans_slot_b=trans_slot_b,
                lease=lease,
            )
            res = self._translator.run_session_chunk(
                session_id=session_id,
                chunk_text=chunk_text,
                generate_fn=gen_fn,
                source_lang=source_lang,
                target_lang=target_lang,
                scopes=scopes,
                is_utterance_end=is_utterance_end,
                reset=reset,
                readonly_l2_dbs=ro_dbs,
                max_new_tokens=max_new_tokens,
            )

        res["priority"] = priority.label
        res["scheduler_wait_ms"] = round(lease.wait_ms, 2)
        if lease.is_preempted:
            res["status"] = "preempted"
            res["preempted"] = True
            res["partial_text"] = str(res.get("provisional_text") or res.get("committed_text") or "")

        if bool(body.get("emit_hud", False)) and not lease.is_preempted:
            ev = self._hud_bus.publish(
                event_type="live_caption",
                source_bbox=body.get("source_bbox"),
                region_tag=str(body.get("region_tag") or "bottom-center"),
                speaker_label=str(body.get("speaker_label") or session_id),
                source_text=str(res.get("source_buffer") or chunk_text),
                committed_text=str(res.get("committed_text") or ""),
                provisional_text=str(res.get("provisional_text") or ""),
                tts_commit_delta=str(res.get("tts_commit_delta") or ""),
                persona_id=active_persona,
                style_mode="literal_clean",
                ttl_ms=int(body.get("ttl_ms", 8000)),
            )
            res["hud_event_id"] = ev["event_id"]
        return res

    # ------------------------------------------------------------------
    # Stage-18: Spatial Screen OCR (`/v1/perception/*`) & HUD Bus (`/v1/hud/*`)
    # ------------------------------------------------------------------

    @property
    def hud_bus(self) -> HudEventBus:
        return self._hud_bus

    @property
    def perception_service(self) -> ScreenPerceptionService:
        return self._perception

    def list_perception_windows(self, *, exclude_self: bool = True) -> dict[str, Any]:
        t0 = time.perf_counter()
        wins = self._perception.list_windows(exclude_self=bool(exclude_self))
        return {
            "status": "ok",
            "exclude_self": bool(exclude_self),
            "count": len(wins),
            "windows": wins,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def perceive_screen(self, body: Mapping[str, Any]) -> dict[str, Any]:
        window_query = str(body.get("window_query") or "foreground")
        crop_bbox = body.get("crop_bbox")
        if crop_bbox is not None:
            if not isinstance(crop_bbox, list) or len(crop_bbox) != 4:
                raise ValueError("Field 'crop_bbox' must be [x, y, w, h]")
        ocr_lang = str(body.get("ocr_lang") or "auto")
        image_bmp_base64 = body.get("image_bmp_base64")
        if image_bmp_base64 is not None and not isinstance(image_bmp_base64, str):
            raise ValueError("Field 'image_bmp_base64' must be a base64 string")
        exclude_self = bool(body.get("exclude_self", True))
        return self._perception.perceive_screen(
            window_query=window_query,
            crop_bbox=crop_bbox,
            ocr_lang=ocr_lang,
            image_bmp_base64=image_bmp_base64,
            exclude_self=exclude_self,
            synthetic_process_name=body.get("synthetic_process_name"),
            synthetic_window_title=body.get("synthetic_window_title"),
            synthetic_origin=body.get("synthetic_origin"),
        )

    def perceive_and_translate_query(
        self,
        body: Mapping[str, Any],
        *,
        header_priority: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        per_res = self.perceive_screen(body)
        blocks = per_res.get("blocks") or []
        region_hint = str(body.get("region_hint") or "auto")
        speaker_hint = str(body.get("speaker_hint") or "")
        selected = select_target_block(blocks, region_hint=region_hint, speaker_hint=speaker_hint)
        if selected is None:
            raise ValueError("No text blocks were recognized in the captured screen/window")

        matched_win = per_res.get("matched_window") or {}
        auto_scopes = infer_app_glossary_scopes(
            str(matched_win.get("process_name") or ""),
            str(matched_win.get("title_redacted") or ""),
        )
        raw_scopes = body.get("scopes")
        if raw_scopes is None:
            base_scopes = ["global"]
        elif isinstance(raw_scopes, list):
            base_scopes = [str(s).strip() for s in raw_scopes if str(s).strip()] or ["global"]
        else:
            raise ValueError("Field 'scopes' must be a list of strings")

        effective_scopes: list[str] = []
        for sc in list(base_scopes) + auto_scopes:
            if sc not in effective_scopes:
                effective_scopes.append(sc)

        target_lang = str(body.get("target_lang") or "ja")
        source_lang = str(body.get("source_lang") or "auto")
        style_mode = str(body.get("style_mode") or "literal_clean")
        max_new_tokens = int(body.get("max_new_tokens", 256))
        stream_tts = bool(body.get("stream_tts", False))
        speaker_lbl = str(selected.get("speaker_prefix") or speaker_hint or "").strip()

        t_tr = time.perf_counter()
        trans_res = self.translate_oneshot(
            {
                "text": str(selected["text"]),
                "source_lang": source_lang,
                "target_lang": target_lang,
                "style_mode": style_mode,
                "scopes": effective_scopes,
                "max_new_tokens": max_new_tokens,
                "priority": body.get("priority"),
                "stream_tts": stream_tts,
                "play_audio": bool(body.get("play_audio", False)),
                "voice_hint": str(body.get("voice_hint") or ""),
                "rate": int(body.get("rate", 0)),
                "speaker_label": speaker_lbl,
                "region_tag": str(selected.get("region_tag") or "center"),
                "emotion_hint": body.get("emotion_hint"),
                "emit_hud": bool(body.get("emit_hud", True)) if stream_tts else False,
            },
            header_priority=header_priority,
            default_priority=NPUPriority.P0_REALTIME,
        )
        translate_ms = round((time.perf_counter() - t_tr) * 1000.0, 2)

        hud_event: dict[str, Any] | None = None
        if bool(body.get("emit_hud", True)) and not bool(trans_res.get("preempted", False)):
            with self._lock:
                mount = self._loader.active_mount
                slot_a_id = (
                    str(mount.selected_lora_slots["base_lang"][0])
                    if (mount is not None and "base_lang" in mount.selected_lora_slots)
                    else self._persona_id
                )
            hud_event = self._hud_bus.publish(
                event_type="screen_translate",
                source_window=matched_win,
                source_bbox=selected.get("bbox"),
                region_tag=str(selected.get("region_tag") or "center"),
                speaker_label=speaker_lbl,
                source_text=str(selected.get("text") or ""),
                committed_text=str(trans_res.get("translated_text") or ""),
                provisional_text="",
                tts_commit_delta=str(trans_res.get("translated_text") or ""),
                persona_id=slot_a_id,
                style_mode=style_mode,
                emotion_hint=body.get("emotion_hint"),
                ttl_ms=int(body.get("ttl_ms", 8000)),
            )

        total_wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        out_p: dict[str, Any] = {
            "status": "preempted" if bool(trans_res.get("preempted", False)) else "ok",
            "preempted": bool(trans_res.get("preempted", False)),
            "matched_window": matched_win,
            "selected_block": selected,
            "all_blocks_count": len(blocks),
            "auto_scopes": auto_scopes,
            "effective_scopes": effective_scopes,
            "translation": trans_res,
            "hud_event_id": hud_event["event_id"] if hud_event is not None else None,
            "hud_event": hud_event,
            "capture_ms": per_res.get("capture_ms", 0.0),
            "ocr_ms": per_res.get("ocr_ms", 0.0),
            "ocr_wall_ms": per_res.get("ocr_wall_ms", 0.0),
            "translate_ms": translate_ms,
            "total_wall_ms": total_wall_ms,
        }
        if "stream_tts" in trans_res:
            out_p["stream_tts"] = trans_res["stream_tts"]
        if bool(trans_res.get("preempted", False)):
            out_p["partial_text"] = str(trans_res.get("partial_text") or trans_res.get("translated_text") or "")
        return out_p

    def get_hud_recent(self, *, limit: int = 20) -> dict[str, Any]:
        events = self._hud_bus.get_recent(limit=limit)
        return {
            "status": "ok",
            "count": len(events),
            "subscribers": self._hud_bus.subscriber_count,
            "events": events,
        }

    def publish_hud_event(self, body: Mapping[str, Any]) -> dict[str, Any]:
        ev = self._hud_bus.publish_from_payload(body)
        return {"status": "ok", "event_id": ev["event_id"], "event": ev}

    def clear_hud_events(self) -> dict[str, Any]:
        return self._hud_bus.clear(clear_history=True)

    # ------------------------------------------------------------------
    # Stage-19: 0%-GPU Local Voice Input/Output Bridge (`/v1/voice/*`)
    # ------------------------------------------------------------------

    @property
    def voice_io(self) -> VoiceIOService:
        return self._voice_io

    def get_voice_status(self, *, probe_voices: bool = False) -> dict[str, Any]:
        return self._voice_io.get_status(probe_voices=probe_voices)

    def voice_stt_transcribe(self, body: Mapping[str, Any]) -> dict[str, Any]:
        wav_b64 = body.get("audio_wav_base64")
        if not isinstance(wav_b64, str) or not wav_b64.strip():
            raise ValueError("Field 'audio_wav_base64' must be a non-empty base64 string")
        lang = str(body.get("lang") or "auto")
        return self._voice_io.transcribe_wav(audio_wav_base64=wav_b64, lang=lang)

    def voice_tts_speak(self, body: Mapping[str, Any]) -> dict[str, Any]:
        text = str(body.get("text") or "").strip()
        if not text:
            raise ValueError("Field 'text' must be a non-empty string")
        with self._lock:
            active_persona = str(body.get("persona_id") or self._persona_id)
        return self._voice_io.speak_text(
            text=text,
            lang=str(body.get("lang") or "auto"),
            voice_hint=str(body.get("voice_hint") or ""),
            rate=int(body.get("rate", 0)),
            play_audio=bool(body.get("play_audio", False)),
            include_wav_base64=bool(body.get("include_wav_base64", False)),
            emit_hud=bool(body.get("emit_hud", True)),
            persona_id=active_persona,
            speaker_label=str(body.get("speaker_label") or ""),
            emotion_hint=body.get("emotion_hint"),
            style_mode=str(body.get("style_mode") or "literal_clean"),
            source_text=str(body.get("source_text") or ""),
            region_tag=str(body.get("region_tag") or "bottom-center"),
            ttl_ms=int(body.get("ttl_ms", 8000)),
            silent_hold_ms=int(body.get("silent_hold_ms", 0)),
        )

    def voice_tts_stop(self, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        set_muted = None
        if isinstance(body, Mapping) and "muted" in body:
            set_muted = bool(body.get("muted"))
        return self._voice_io.stop_tts(set_muted=set_muted)

    def voice_speak_stream(
        self,
        body: Mapping[str, Any],
        *,
        header_priority: str | None = None,
    ) -> dict[str, Any]:
        """Stage-20: Stream NPU tokens -> two-gear SentenceStreamChunker -> async CPU TTS + 50 Hz SSE."""
        t0 = time.perf_counter()
        prompt = str(body.get("prompt") or "").strip()
        raw_messages = body.get("messages")
        if raw_messages is not None:
            if not isinstance(raw_messages, list) or not raw_messages:
                raise ValueError("Field 'messages' must be a non-empty list when provided")
            messages: list[dict[str, str]] = [
                {"role": str(m.get("role") or "user"), "content": str(m.get("content") or "")}
                for m in raw_messages
                if isinstance(m, Mapping)
            ]
            if not messages:
                raise ValueError("Field 'messages' must contain valid role/content objects")
        else:
            if not prompt:
                raise ValueError("Provide either non-empty 'prompt' or 'messages'")
            messages = [{"role": "user", "content": prompt}]

        max_new_tokens = int(body.get("max_new_tokens", 160))
        if max_new_tokens < 8 or max_new_tokens > 1024:
            raise ValueError("max_new_tokens must be within [8, 1024]")
        temperature = float(body.get("temperature", 0.0))
        if temperature < 0.0 or temperature > 2.0:
            raise ValueError("temperature must be within [0.0, 2.0]")

        priority = parse_npu_priority(
            body.get("priority"),
            header_value=header_priority,
            default=NPUPriority.P0_REALTIME,
        )
        req_persona = str(body.get("persona_id") or "").strip()
        system_prompt = str(body.get("system_prompt") or "").strip()
        lang = str(body.get("lang") or "auto")
        voice_hint = str(body.get("voice_hint") or "")
        rate = int(body.get("rate", 0))
        play_audio = bool(body.get("play_audio", False))
        emit_hud = bool(body.get("emit_hud", True))
        speaker_label = str(body.get("speaker_label") or "")
        emotion_hint = body.get("emotion_hint")
        gaze_target_xy = body.get("gaze_target_xy")
        region_tag = str(body.get("region_tag") or "bottom-center")
        ttl_ms = int(body.get("ttl_ms", 8000))

        # Quick lock-free/microsecond metadata snapshot for persona & system prompt
        with self._lock:
            mount = self._loader.active_mount
            slot_a_id = (
                str(mount.selected_lora_slots["base_lang"][0])
                if (mount is not None and "base_lang" in mount.selected_lora_slots)
                else ""
            )
            active_persona = req_persona or slot_a_id or self._persona_id
            default_sys = system_prompt
            if not default_sys:
                if mount is not None and "base_lang" in mount.selected_lora_slots:
                    _, pth_a, _ = mount.selected_lora_slots["base_lang"]
                    vc_p = Path(pth_a).parent / "voice_contract.json"
                    if vc_p.is_file():
                        try:
                            vc_d = json.loads(vc_p.read_text(encoding="utf-8"))
                            default_sys = str(vc_d.get("compact_header") or "").strip()
                        except Exception:
                            default_sys = ""
                if not default_sys:
                    default_sys = (
                        "親しみやすく自然な日本語で簡潔に返答してください。"
                        "読点や句点を適切に入れ、聞き取りやすい話し言葉で答えてください。"
                    )

        if messages[0]["role"] != "system" and default_sys:
            messages = [{"role": "system", "content": default_sys}] + messages
        elif messages[0]["role"] == "system" and system_prompt:
            messages = [{"role": "system", "content": system_prompt}] + messages[1:]

        source_preview = prompt or next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        runner = StreamingVoiceUtteranceRunner(
            voice_io=self._voice_io,
            lang=lang,
            voice_hint=voice_hint,
            rate=rate,
            play_audio=play_audio,
            emit_hud=emit_hud,
            persona_id=active_persona,
            speaker_label=speaker_label,
            emotion_hint=emotion_hint,
            style_mode="partner_stream",
            source_text=source_preview[:240],
            region_tag=region_tag,
            gaze_target_xy=gaze_target_xy,
            ttl_ms=ttl_ms,
            t_request_mono=t0,
        )
        runner.start()

        gen_out: dict[str, Any] = {}
        try:
            with self._scheduler.acquire(
                priority,
                cancel_event=runner.cancel_event,
                label="voice_speak_stream",
            ) as lease:
                def _on_tok(subword: str) -> bool:
                    return runner.on_token(subword, abort_check=lease.should_abort)

                if hasattr(self._core, "generate_direct_chat"):
                    try:
                        gen_out = self._core.generate_direct_chat(
                            messages,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            cvec_phase_gate=True,
                            prefer_prompt_lookup=False,
                            token_callback=_on_tok,
                        )
                    except TypeError as te:
                        if "token_callback" not in str(te):
                            raise
                        gen_out = self._core.generate_direct_chat(
                            messages,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            cvec_phase_gate=True,
                            prefer_prompt_lookup=False,
                        )
                        txt_fb = str(gen_out.get("text") or "")
                        aborted_fb = False
                        acc_fb: list[str] = []
                        for i in range(0, len(txt_fb), 3):
                            piece = txt_fb[i : i + 3]
                            acc_fb.append(piece)
                            if not _on_tok(piece):
                                aborted_fb = True
                                break
                        if aborted_fb:
                            gen_out["text"] = "".join(acc_fb)
                            gen_out["aborted"] = True
                else:
                    usr_txt = source_preview
                    txt = self._core.synthesize_with_persona(
                        user_query=usr_txt,
                        structured_facts=[],
                        persona_id=active_persona,
                    )
                    aborted_fb = False
                    acc: list[str] = []
                    for i in range(0, len(txt), 3):
                        piece = txt[i : i + 3]
                        acc.append(piece)
                        if not _on_tok(piece):
                            aborted_fb = True
                            break
                    gen_out = {
                        "text": "".join(acc) if aborted_fb else txt,
                        "ttft_ms": 0.0,
                        "tpot_ms": 0.0,
                        "tokens_generated": max(1, len(txt) // 3),
                        "throughput_tok_s": 0.0,
                        "wall_ms": (time.perf_counter() - t0) * 1000.0,
                        "turbo_used": "off",
                        "aborted": aborted_fb,
                    }

                total_generation_ms = (time.perf_counter() - t0) * 1000.0
                preempted = lease.is_preempted
                barge_in_cancelled = bool(lease.is_barge_in_cancelled or runner.cancel_event.is_set())
                abort_reason = lease.abort_reason or ("cancelled_by_barge_in" if barge_in_cancelled else "")
                sched_wait_ms = lease.wait_ms
        except Exception:
            runner.finish(cancelled=True)
            raise

        chunk_results = runner.finish(cancelled=(preempted or barge_in_cancelled))
        total_wall_ms = (time.perf_counter() - t0) * 1000.0

        full_text = runner.chunker.full_visible_text.strip()
        if not full_text and gen_out.get("text"):
            from poc_a_router.openai_core_adapter import strip_think_tags

            full_text = strip_think_tags(str(gen_out["text"])).strip()

        first_audio = runner.first_audio_ready_ms
        speedup = (
            round(total_generation_ms / first_audio, 2)
            if (first_audio is not None and first_audio > 0.0)
            else 0.0
        )
        status_str = "preempted" if preempted else ("cancelled" if barge_in_cancelled else "ok")
        out: dict[str, Any] = {
            "status": status_str,
            "utterance_id": runner.utterance_id,
            "priority": priority.label,
            "persona_id": active_persona,
            "preempted": preempted,
            "barge_in_cancelled": barge_in_cancelled,
            "abort_reason": abort_reason or None,
            "full_text": full_text,
            "chunks_count": len(chunk_results),
            "chunks": chunk_results,
            "ttft_ms": round(
                runner.ttft_ms if runner.ttft_ms is not None else float(gen_out.get("ttft_ms", 0.0)),
                2,
            ),
            "first_chunk_text_ms": (
                round(runner.first_chunk_text_ms, 2) if runner.first_chunk_text_ms is not None else None
            ),
            "first_audio_ready_ms": (
                round(first_audio, 2) if first_audio is not None else None
            ),
            "total_generation_ms": round(total_generation_ms, 2),
            "total_pipeline_ms": round(total_wall_ms, 2),
            "total_wall_ms": round(total_wall_ms, 2),
            "speedup_vs_full_wait": speedup,
            "scheduler_wait_ms": round(sched_wait_ms, 2),
            "tokens_generated": int(gen_out.get("tokens_generated", 0)),
            "throughput_tok_s": round(float(gen_out.get("throughput_tok_s", 0.0)), 2),
            "token_callbacks_count": runner.token_callbacks_count,
            "enqueue_max_ms": round(runner.enqueue_max_ms, 4),
            "turbo_used": gen_out.get("turbo_used", "off"),
            "worker_error": runner.worker_error,
        }
        if preempted or barge_in_cancelled:
            out["partial_text"] = full_text
        return out

    def voice_duplex_step(
        self,
        body: Mapping[str, Any],
        *,
        header_priority: str | None = None,
    ) -> dict[str, Any]:
        active_persona = self._persona_id
        mount = self._loader.active_mount
        if mount is not None and "base_lang" in mount.selected_lora_slots:
            active_persona = str(mount.selected_lora_slots["base_lang"][0])
        eff_body = dict(body)
        if not eff_body.get("priority") and header_priority:
            eff_body["priority"] = header_priority
        return self._voice_io.duplex_step(
            eff_body,
            translate_session_fn=lambda b: self.translate_session_chunk(
                b,
                default_priority=NPUPriority.P0_REALTIME,
            ),
            translate_oneshot_fn=lambda b: self.translate_oneshot(
                b,
                default_priority=NPUPriority.P0_REALTIME,
            ),
            active_persona_id=active_persona,
        )

    def voice_capture_start(self, body: Mapping[str, Any]) -> dict[str, Any]:
        return self._voice_io.start_capture(body, duplex_callback=self.voice_duplex_step)

    def voice_capture_stop(self) -> dict[str, Any]:
        return self._voice_io.stop_capture()

    # ------------------------------------------------------------------
    # Stage-24: SSD Deep Vault Management API (Loopback-Only)
    # ------------------------------------------------------------------
    @property
    def deep_vault(self) -> SSDDeepVaultManager:
        return self._deep_vault

    def get_vault_status(self) -> dict[str, Any]:
        st = self._deep_vault.get_status()
        with self._lock:
            ov = self._loader._overlay_db
            topics = list_vault_topics(ov) if ov is not None else []
        st["topic_count"] = len(topics)
        return st

    def configure_vault(self, body: Mapping[str, Any]) -> dict[str, Any]:
        st = self._deep_vault.configure(body)
        with self._lock:
            self._activate_locked(self._profile_name, self._persona_id, self._load_order)
        return st

    def evict_vault(self) -> dict[str, Any]:
        return self._deep_vault.evict()

    def list_vault_topics(self) -> dict[str, Any]:
        with self._lock:
            ov = self._loader._overlay_db
            topics = list_vault_topics(ov) if ov is not None else []
        return {
            "status": "ok",
            "overlay_mounted": ov is not None,
            "topic_count": len(topics),
            "topics": topics,
        }

    def forget_vault_topic(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            ov = self._loader._overlay_db
            if ov is None:
                raise ValueError("No 99_user_crystallized overlay DB mounted")
            return forget_vault_entries(
                ov,
                topic_slug=body.get("topic_slug"),
                chunk_id=body.get("chunk_id"),
                overlay_mod_dir=self._overlay_mod_dir,
            )

    def export_vault_aimod(self, body: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            ov = self._loader._overlay_db
            if ov is None:
                raise ValueError("No 99_user_crystallized overlay DB mounted")
            slug = sanitize_topic_slug(str(body.get("topic_slug") or ""), fallback="")
            if not slug:
                raise ValueError("Field 'topic_slug' is required")
            raw_out = body.get("out_dir")
            if raw_out is not None and str(raw_out).strip():
                target_out = _validate_local_path(raw_out, forbid_system_write=True)
            elif self._mod_shelf is not None and self._mod_shelf.catalog.shelf_dirs:
                target_out = (self._mod_shelf.catalog.shelf_dirs[0] / f"vault_{slug}.aimod").resolve()
            elif self._overlay_mod_dir is not None:
                target_out = (self._overlay_mod_dir.parent / "mods_shelf" / f"vault_{slug}.aimod").resolve()
            else:
                target_out = (
                    Path(__file__).resolve().parents[2] / "runtime" / "mods_shelf" / f"vault_{slug}.aimod"
                ).resolve()
            target_out = _validate_local_path(target_out, forbid_system_write=True)
            res = export_vault_topic_aimod(
                ov,
                topic_slug=slug,
                out_dir=target_out,
                mod_id=body.get("mod_id"),
                display_name=body.get("display_name"),
            )
            if bool(body.get("register_to_shelf", True)) and self._mod_shelf is not None:
                self._mod_shelf.catalog.index_mod_dir(target_out)
            return res

    def close(self) -> None:
        self._auto_game_watcher.stop()
        self._job_registry.close()
        self._deep_vault.close()
        self._voice_io.close()
        self._hud_bus.close()
        self._perception.close()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._loader.close()


class ResidentMicroDaemonServer:
    """Zero-dependency HTTP micro-daemon wrapping ResidentKernelRuntime.

    Supports both immediate-ready mode (passing an already-loaded `runtime`) and
    Stage-23 `< 0.2 s` early-bind boot mode (`runtime=None` with `runtime_loader`
    or `attach_runtime()`), exposing live `startup_phase` on `/health` & `/v1/status`
    while returning `HTTP 503` + `Retry-After: 2` on inference/mutation endpoints.
    """

    def __init__(
        self,
        runtime: ResidentKernelRuntime | None = None,
        *,
        host: str = "127.0.0.1",
        port: int = 18080,
        quiet: bool = True,
        runtime_loader: Callable[[Callable[[str, str], None]], ResidentKernelRuntime] | None = None,
        initial_core_profile: str = "balanced",
        initial_startup_detail: str = "Loading OpenVINO core...",
        repo_root: str | Path | None = None,
        startup_nonce: str | None = None,
    ) -> None:
        self.runtime: ResidentKernelRuntime | None = runtime
        self.host = str(host)
        self.requested_port = int(port)
        self.quiet = bool(quiet)
        self._startup_nonce: str | None = (
            str(startup_nonce).strip() or None if startup_nonce is not None else None
        )
        self._repo_root = (
            Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[2]
        )
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

        self._boot_lock = threading.RLock()
        self._boot_mono = time.perf_counter()
        self._boot_total_ms: float | None = 0.0 if runtime is not None else None
        self._startup_phase: str = "ready" if runtime is not None else "loading_core"
        self._startup_detail: str = "" if runtime is not None else str(initial_startup_detail)
        self._startup_error: str | None = None
        self._initial_core_profile: str = str(initial_core_profile or "balanced").strip().lower()
        self._runtime_loader = runtime_loader
        self._loader_thread: threading.Thread | None = None
        self._loader_started: bool = False
        self._loader_done = threading.Event()
        if runtime is not None:
            self._loader_done.set()

    @property
    def bound_port(self) -> int:
        if self._httpd is None:
            return self.requested_port
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.bound_port}"

    @property
    def is_ready(self) -> bool:
        with self._boot_lock:
            return self.runtime is not None and self._startup_phase == "ready"

    def set_startup_phase(self, phase: str, detail: str = "") -> None:
        with self._boot_lock:
            if self.runtime is not None and phase != "error":
                return
            self._startup_phase = str(phase or "loading_core")
            if detail:
                self._startup_detail = str(detail)

    def set_startup_error(self, message: str) -> None:
        with self._boot_lock:
            self._startup_phase = "error"
            self._startup_error = _sanitize_startup_error(message)
            self._startup_detail = self._startup_error
            self._boot_total_ms = round((time.perf_counter() - self._boot_mono) * 1000.0, 1)
            self._loader_done.set()

    def attach_runtime(self, runtime: ResidentKernelRuntime) -> None:
        with self._boot_lock:
            self.runtime = runtime
            self._startup_phase = "ready"
            self._startup_detail = "Ready"
            self._startup_error = None
            self._boot_total_ms = round((time.perf_counter() - self._boot_mono) * 1000.0, 1)
            self._loader_done.set()

    def wait_until_loaded(self, timeout_sec: float | None = None) -> bool:
        return self._loader_done.wait(timeout=timeout_sec)

    def start_runtime_loader(
        self,
        loader: Callable[[Callable[[str, str], None]], ResidentKernelRuntime] | None = None,
    ) -> None:
        with self._boot_lock:
            fn = loader or self._runtime_loader
            if fn is None or self.runtime is not None or self._loader_started:
                return
            self._loader_started = True
            self._loader_done.clear()

        def _bg_boot() -> None:
            try:
                rt_loaded = fn(self.set_startup_phase)
                self.attach_runtime(rt_loaded)
            except Exception as exc:
                self.set_startup_error(f"{type(exc).__name__}: {exc}")
                print(
                    f"[ek_daemon] Background core initialization failed: {type(exc).__name__}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )

        self._loader_thread = threading.Thread(
            target=_bg_boot,
            daemon=True,
            name="ek-daemon-boot-loader",
        )
        self._loader_thread.start()

    def get_lifecycle_status(self) -> dict[str, Any]:
        with self._boot_lock:
            rt = self.runtime
            phase = self._startup_phase
            detail = self._startup_detail
            err = self._startup_error
            core_prof = self._initial_core_profile
            boot_ms = (
                self._boot_total_ms
                if self._boot_total_ms is not None
                else round((time.perf_counter() - self._boot_mono) * 1000.0, 1)
            )
        if rt is not None:
            payload = dict(rt.get_status())
            payload["status"] = "ok"
            payload["ready"] = True
            payload["service_id"] = "engram-kernel-ai"
            payload.setdefault("version", ENGRAM_RELEASE_VERSION)
            payload.setdefault("api_version", API_V1_VERSION)
            payload.setdefault("egm_abi_version", EGM_ABI_V1_VERSION)
            payload.setdefault("aimod_schema_version", AIMOD_SCHEMA_V1_VERSION)
            payload["startup_nonce"] = self._startup_nonce
            payload["startup_phase"] = "ready"
            payload["startup_elapsed_ms"] = float(boot_ms)
            return payload
        if phase == "error":
            return {
                "service_id": "engram-kernel-ai",
                "version": ENGRAM_RELEASE_VERSION,
                "api_version": API_V1_VERSION,
                "egm_abi_version": EGM_ABI_V1_VERSION,
                "aimod_schema_version": AIMOD_SCHEMA_V1_VERSION,
                "startup_nonce": self._startup_nonce,
                "status": "error",
                "ready": False,
                "startup_phase": "error",
                "startup_elapsed_ms": float(boot_ms),
                "startup_detail": detail,
                "startup_error": err or detail,
                "core_profile": core_prof,
                "device": "error",
            }
        return {
            "service_id": "engram-kernel-ai",
            "version": ENGRAM_RELEASE_VERSION,
            "api_version": API_V1_VERSION,
            "egm_abi_version": EGM_ABI_V1_VERSION,
            "aimod_schema_version": AIMOD_SCHEMA_V1_VERSION,
            "startup_nonce": self._startup_nonce,
            "status": "starting",
            "ready": False,
            "startup_phase": phase,
            "startup_elapsed_ms": float(boot_ms),
            "startup_detail": detail,
            "core_profile": core_prof,
            "device": "starting",
        }

    def _not_ready_payload(self) -> dict[str, Any]:
        st = self.get_lifecycle_status()
        is_err = st.get("startup_phase") == "error"
        payload: dict[str, Any] = {
            "error": "core_startup_failed" if is_err else "core_loading",
            "message": st.get("startup_error") if is_err else (st.get("startup_detail") or "Core is still loading"),
            "ready": False,
            "startup_phase": st.get("startup_phase", "loading_core"),
            "startup_elapsed_ms": st.get("startup_elapsed_ms", 0.0),
            "retry_after_sec": 2,
        }
        if is_err and st.get("startup_error"):
            payload["startup_error"] = st["startup_error"]
        return payload

    def _handle_get_ui_prefs(self) -> dict[str, Any]:
        try:
            from poc_a_router.ui_i18n import load_ui_prefs

            return {"status": "ok", **load_ui_prefs(self._repo_root)}
        except Exception:
            return {"status": "ok", "lang": "ja"}

    def _handle_post_ui_prefs(self, body: dict[str, Any]) -> dict[str, Any]:
        lang_raw = body.get("lang")
        if lang_raw is None:
            raise ValueError("Missing 'lang' field (expected 'ja' or 'en')")
        try:
            from poc_a_router.ui_i18n import save_ui_prefs

            saved = save_ui_prefs(self._repo_root, {"lang": str(lang_raw)})
            return {"status": "ok", **saved}
        except ImportError:
            norm = str(lang_raw).strip().lower()
            if norm not in ("ja", "en"):
                raise ValueError(f"Unsupported lang {lang_raw!r}; expected 'ja' or 'en'")
            return {"status": "ok", "lang": norm}

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        quiet = self.quiet
        server_ref = self

        class _EKDaemonHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                if not quiet:
                    super().log_message(format, *args)

            def _send_html(self, status_code: int, raw: bytes) -> None:
                try:
                    self.send_response(status_code)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                except OSError as exc:
                    if not _is_client_disconnect_error(exc):
                        raise
                finally:
                    self.close_connection = True

            def _send_json(
                self,
                status_code: int,
                obj: dict[str, Any],
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(status_code)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    if extra_headers:
                        for hk, hv in extra_headers.items():
                            self.send_header(str(hk), str(hv))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(raw)
                except OSError as exc:
                    if not _is_client_disconnect_error(exc):
                        raise
                finally:
                    self.close_connection = True

            def _send_sse(
                self,
                status_code: int,
                chunks: list[bytes],
                extra_headers: dict[str, str] | None = None,
            ) -> None:
                payload_bytes = b"".join(chunks)
                try:
                    self.send_response(status_code)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Content-Length", str(len(payload_bytes)))
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    if extra_headers:
                        for hk, hv in extra_headers.items():
                            self.send_header(str(hk), str(hv))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for frame in chunks:
                        self.wfile.write(frame)
                        self.wfile.flush()
                except OSError as exc:
                    if not _is_client_disconnect_error(exc):
                        raise
                finally:
                    self.close_connection = True

            @staticmethod
            def _is_local_browser_origin(origin: str | None) -> bool:
                if not origin or not str(origin).strip():
                    return True
                try:
                    u = urlsplit(str(origin).strip())
                except Exception:
                    return False
                host = (u.hostname or "").strip().lower()
                return u.scheme in ("http", "https") and host in ("127.0.0.1", "localhost", "::1")

            def _drain_small_body(self) -> None:
                raw_len = self.headers.get("Content-Length")
                if raw_len:
                    try:
                        n = int(raw_len)
                        if 0 < n <= 65536:
                            _ = self.rfile.read(n)
                    except Exception:
                        pass

            def _enforce_loopback(self, *, drain_body: bool = True) -> bool:
                client_ip = self.client_address[0] if self.client_address else ""
                fwd = self.headers.get("X-Forwarded-For")
                if not is_loopback_client(client_ip, fwd):
                    if drain_body:
                        self._drain_small_body()
                    self._send_json(
                        403,
                        {
                            "error": "forbidden_non_loopback",
                            "message": "Management mutation endpoint is restricted to local loopback (127.0.0.1 / ::1)",
                        },
                    )
                    return False
                origin = self.headers.get("Origin")
                if origin and not self._is_local_browser_origin(origin):
                    if drain_body:
                        self._drain_small_body()
                    self._send_json(
                        403,
                        {
                            "error": "forbidden_cross_origin",
                            "message": "Cross-origin browser requests are forbidden on loopback management endpoints",
                        },
                    )
                    return False
                return True

            def _read_json_body(self, *, max_bytes: int = _MAX_REQUEST_BODY_BYTES) -> dict[str, Any]:
                raw_len = self.headers.get("Content-Length")
                if raw_len is None:
                    raise ValueError("Missing Content-Length header")
                try:
                    length = int(raw_len)
                except ValueError as exc:
                    raise ValueError("Invalid Content-Length header") from exc
                if length < 0 or length > max_bytes:
                    raise ValueError(f"Request body too large ({length} bytes > {max_bytes})")
                body_bytes = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    parsed = json.loads(body_bytes.decode("utf-8"))
                except Exception as exc:
                    raise ValueError(f"Malformed JSON body: {exc}") from exc
                if not isinstance(parsed, dict):
                    raise ValueError("JSON request body must be an object")
                return parsed

            def do_OPTIONS(self) -> None:
                origin = self.headers.get("Origin")
                path = urlsplit(self.path).path.rstrip("/") or "/"
                is_mgmt = (
                    path.startswith(("/v1/studio/", "/v1/mods/", "/v1/crystallized/", "/v1/vault/", "/v1/core/", "/v1/system/", "/v1/jobs/"))
                    or path in ("/v1/jobs", "/v1/translate", "/v1/translate/session", "/v1/ui/prefs")
                )
                self.send_response(204)
                if origin:
                    if self._is_local_browser_origin(origin):
                        self.send_header("Access-Control-Allow-Origin", origin.strip())
                        self.send_header("Vary", "Origin")
                    elif not is_mgmt:
                        self.send_header("Access-Control-Allow-Origin", "*")
                elif not is_mgmt:
                    self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Engram-Priority, X-Engram-NPC-ID")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:
                parsed = urlsplit(self.path)
                path = parsed.path.rstrip("/") or "/"
                qs = parse_qs(parsed.query)
                if path in ("/", "/ui"):
                    if not _COCKPIT_HTML_PATH.is_file():
                        self._send_json(500, {"error": "ui_missing", "message": "ui_cockpit.html not found"})
                        return
                    self._send_html(200, _COCKPIT_HTML_PATH.read_bytes())
                    return
                if path in ("/health", "/v1/status", "/status"):
                    self._send_json(200, server_ref.get_lifecycle_status())
                    return
                if path == "/v1/ui/prefs":
                    self._send_json(200, server_ref._handle_get_ui_prefs())
                    return
                rt = server_ref.runtime
                if rt is None:
                    self._send_json(503, server_ref._not_ready_payload(), extra_headers={"Retry-After": "2"})
                    return
                if path in ("/v1/models", "/models"):
                    self._send_json(200, rt.get_models_payload())
                    return
                if path == "/v1/mods/shelf":
                    self._send_json(200, rt.get_shelf_status())
                    return
                if path == "/v1/telemetry/recent":
                    try:
                        lim = int(qs.get("limit", ["50"])[0])
                    except ValueError:
                        lim = 50
                    self._send_json(200, rt.get_recent_telemetry(limit=lim))
                    return
                if path == "/v1/crystallized":
                    self._send_json(200, rt.list_crystallized())
                    return
                if path == "/v1/crystallized/topics":
                    if not self._enforce_loopback():
                        return
                    self._send_json(200, rt.list_crystallized_topics())
                    return
                if path == "/v1/gateway/stats":
                    self._send_json(200, rt.get_gateway_stats())
                    return
                if path == "/v1/system/doctor":
                    if not self._enforce_loopback():
                        return
                    refresh = qs.get("refresh", ["0"])[0].lower() in ("1", "true", "yes")
                    self._send_json(
                        200,
                        rt.get_setup_doctor(
                            daemon_port=server_ref.bound_port,
                            force_ov_refresh=refresh,
                        ),
                    )
                    return
                if path == "/v1/studio/recipes":
                    if not self._enforce_loopback():
                        return
                    self._send_json(200, rt.get_studio_recipes())
                    return
                if path == "/v1/studio/jobs":
                    if not self._enforce_loopback():
                        return
                    self._send_json(200, rt.list_studio_forge_jobs())
                    return
                if path.startswith("/v1/studio/jobs/"):
                    if not self._enforce_loopback():
                        return
                    job_id = path[len("/v1/studio/jobs/") :].strip("/")
                    try:
                        self._send_json(200, rt.get_studio_forge_job(job_id))
                    except KeyError as exc:
                        self._send_json(404, {"error": "not_found", "message": str(exc)})
                    return
                if path == "/v1/core/auto_game_config":
                    if not self._enforce_loopback():
                        return
                    self._send_json(200, rt.get_auto_game_config())
                    return
                if path == "/v1/core/turbo_config":
                    if not self._enforce_loopback():
                        return
                    self._send_json(200, rt.get_turbo_config())
                    return
                if path == "/v1/glossary":
                    if not self._enforce_loopback():
                        return
                    scope_q = qs.get("scope", [None])[0]
                    self._send_json(200, rt.list_glossary(scope=scope_q))
                    return
                if path == "/v1/perception/windows":
                    if not self._enforce_loopback():
                        return
                    excl = qs.get("exclude_self", ["1"])[0].lower() not in ("0", "false", "no")
                    self._send_json(200, rt.list_perception_windows(exclude_self=excl))
                    return
                if path == "/v1/voice/status":
                    if not self._enforce_loopback():
                        return
                    probe_v = qs.get("probe_voices", ["0"])[0].lower() in ("1", "true", "yes")
                    self._send_json(200, rt.get_voice_status(probe_voices=probe_v))
                    return
                if path == "/v1/scheduler/status":
                    if not self._enforce_loopback():
                        return
                    self._send_json(200, rt.get_scheduler_status())
                    return
                if path == "/v1/vault/status":
                    if not self._enforce_loopback():
                        return
                    self._send_json(200, rt.get_vault_status())
                    return
                if path == "/v1/vault/topics":
                    if not self._enforce_loopback():
                        return
                    self._send_json(200, rt.list_vault_topics())
                    return
                if path == "/v1/hud/recent":
                    if not self._enforce_loopback():
                        return
                    try:
                        lim = int(qs.get("limit", ["20"])[0])
                    except ValueError:
                        lim = 20
                    self._send_json(200, rt.get_hud_recent(limit=lim))
                    return
                if path == "/v1/hud/events":
                    if not self._enforce_loopback():
                        return
                    try:
                        replay_n = int(qs.get("replay", ["0"])[0])
                    except ValueError:
                        replay_n = 0
                    try:
                        max_events = int(qs.get("max_events", ["0"])[0])
                    except ValueError:
                        max_events = 0
                    try:
                        timeout_sec = float(qs.get("timeout_sec", ["0"])[0])
                    except ValueError:
                        timeout_sec = 0.0

                    sub_id, sub_q, replay_items = rt.hud_bus.subscribe(replay=replay_n)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    sent_cnt = 0
                    deadline = (time.perf_counter() + timeout_sec) if timeout_sec > 0.0 else None
                    try:
                        self.wfile.write(b": connected\n\n")
                        self.wfile.flush()
                        for ev in replay_items:
                            frame = f"id: {ev['event_id']}\nevent: {ev['event_type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                            self.wfile.write(frame.encode("utf-8"))
                            self.wfile.flush()
                            sent_cnt += 1
                            if max_events > 0 and sent_cnt >= max_events:
                                return
                        while not rt.hud_bus.is_closed:
                            if deadline is not None:
                                rem = deadline - time.perf_counter()
                                if rem <= 0.0:
                                    return
                                wait_t = min(15.0, rem)
                            else:
                                wait_t = 15.0
                            try:
                                ev_next = sub_q.get(timeout=wait_t)
                            except queue.Empty:
                                if deadline is not None and time.perf_counter() >= deadline:
                                    return
                                self.wfile.write(b": heartbeat\n\n")
                                self.wfile.flush()
                                continue
                            if ev_next is None:
                                return
                            frame = f"id: {ev_next['event_id']}\nevent: {ev_next['event_type']}\ndata: {json.dumps(ev_next, ensure_ascii=False)}\n\n"
                            self.wfile.write(frame.encode("utf-8"))
                            self.wfile.flush()
                            sent_cnt += 1
                            if max_events > 0 and sent_cnt >= max_events:
                                return
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        pass
                    finally:
                        rt.hud_bus.unsubscribe(sub_id)
                    return
                if path == "/v1/mods/introspect":
                    if not self._enforce_loopback():
                        return
                    mid_q = qs.get("mod_id", [None])[0]
                    inc_shelf = qs.get("include_shelf", ["1"])[0].lower() not in ("0", "false", "no")
                    try:
                        self._send_json(200, rt.introspect_mods(mod_id=mid_q, include_shelf=inc_shelf))
                    except KeyError as exc:
                        self._send_json(404, {"error": "not_found", "message": str(exc)})
                    return
                if path == "/v1/jobs":
                    if not self._enforce_loopback():
                        return
                    state_q = qs.get("state", [None])[0]
                    try:
                        lim = int(qs.get("limit", ["50"])[0])
                    except ValueError:
                        lim = 50
                    try:
                        self._send_json(200, rt.list_async_jobs(state=state_q, limit=lim))
                    except ValueError as exc:
                        self._send_json(400, {"error": "bad_request", "message": str(exc)})
                    return
                if path == "/v1/jobs/ready_notifications":
                    if not self._enforce_loopback():
                        return
                    flush_q = qs.get("flush", ["1"])[0].lower() not in ("0", "false", "no")
                    consume_q = qs.get("consume", ["0"])[0].lower() in ("1", "true", "yes")
                    self._send_json(200, rt.get_ready_job_notifications(flush=flush_q, consume=consume_q))
                    return
                if path == "/v1/jobs/turn_taking":
                    if not self._enforce_loopback():
                        return
                    self._send_json(200, rt.get_turn_taking_state())
                    return
                if path.startswith("/v1/jobs/"):
                    if not self._enforce_loopback():
                        return
                    jid = path[len("/v1/jobs/"):].strip("/")
                    if "/" not in jid and jid:
                        try:
                            self._send_json(200, rt.get_async_job(jid))
                        except KeyError as exc:
                            self._send_json(404, {"error": "not_found", "message": str(exc)})
                        return
                self._send_json(404, {"error": "not_found", "path": path})

            def do_POST(self) -> None:
                path = urlsplit(self.path).path.rstrip("/") or "/"
                if (
                    path in (
                        "/v1/core/switch_profile",
                        "/v1/core/turbo_config",
                        "/v1/mods/tune",
                        "/v1/mods/import",
                        "/v1/mods/lint",
                        "/v1/crystallized/promote",
                        "/v1/core/auto_game_config",
                        "/v1/translate",
                        "/v1/translate/session",
                        "/v1/ui/prefs",
                    )
                    or path.startswith("/v1/system/doctor")
                    or path.startswith("/v1/studio/")
                    or path.startswith("/v1/glossary")
                    or path.startswith("/v1/perception/")
                    or path.startswith("/v1/hud/")
                    or path.startswith("/v1/voice/")
                    or path.startswith("/v1/vault/")
                    or path == "/v1/jobs"
                    or path.startswith("/v1/jobs/")
                ):
                    if not self._enforce_loopback():
                        return
                if path == "/v1/mods/import":
                    max_body = _MAX_IMPORT_REQUEST_BODY_BYTES
                elif path.startswith("/v1/perception/"):
                    max_body = _MAX_PERCEPTION_REQUEST_BODY_BYTES
                elif path.startswith("/v1/voice/"):
                    max_body = _MAX_VOICE_REQUEST_BODY_BYTES
                else:
                    max_body = _MAX_REQUEST_BODY_BYTES
                try:
                    body = self._read_json_body(max_bytes=max_body)
                except ValueError as exc:
                    self._send_json(400, {"error": "bad_request", "message": str(exc)})
                    return

                if path == "/v1/ui/prefs":
                    try:
                        self._send_json(200, server_ref._handle_post_ui_prefs(body))
                    except ValueError as exc:
                        self._send_json(400, {"error": "bad_request", "message": str(exc)})
                    return

                rt = server_ref.runtime
                if rt is None:
                    self._send_json(503, server_ref._not_ready_payload(), extra_headers={"Retry-After": "2"})
                    return

                try:
                    if path == "/v1/core/switch_profile":
                        resp = rt.switch_core_profile(
                            str(body.get("core_profile", "")),
                            persist_config=bool(body.get("persist_config", True)),
                            ov_models_root=body.get("ov_models_root"),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/core/auto_game_config":
                        resp = rt.configure_auto_game(
                            enabled=body.get("enabled") if "enabled" in body else None,
                            watch_patterns=body.get("watch_patterns") if "watch_patterns" in body else None,
                            poll_interval_sec=body.get("poll_interval_sec") if "poll_interval_sec" in body else None,
                            enter_polls=body.get("enter_polls") if "enter_polls" in body else None,
                            exit_cooldown_polls=body.get("exit_cooldown_polls") if "exit_cooldown_polls" in body else None,
                            poll_now=bool(body.get("poll_now", False)),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/core/turbo_config":
                        resp = rt.configure_turbo(
                            speculative_mode=body.get("speculative_mode") if "speculative_mode" in body else None,
                            num_assistant_tokens=body.get("num_assistant_tokens") if "num_assistant_tokens" in body else None,
                            max_ngram_size=body.get("max_ngram_size") if "max_ngram_size" in body else None,
                            draft_device=body.get("draft_device") if "draft_device" in body else None,
                            persist_config=bool(body.get("persist_config", False)),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/glossary/upsert":
                        resp = rt.upsert_glossary(body)
                        self._send_json(200, resp)
                        return
                    if path == "/v1/glossary/delete":
                        resp = rt.delete_glossary(
                            entry_id=body.get("entry_id"),
                            source_term=body.get("source_term"),
                            scope=body.get("scope"),
                            clear_scope=bool(body.get("clear_scope", False)),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/glossary/export_aimod":
                        resp = rt.export_glossary_aimod(
                            scope=str(body.get("scope", "global")),
                            mod_id=body.get("mod_id"),
                            display_name=body.get("display_name"),
                            out_dir=body.get("out_dir"),
                            register_to_shelf=bool(body.get("register_to_shelf", True)),
                            mount=bool(body.get("mount", False)),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/translate":
                        resp = rt.translate_oneshot(
                            body,
                            header_priority=self.headers.get("X-Engram-Priority"),
                        )
                        if bool(body.get("stream", False)):
                            ev_data = json.dumps(resp, ensure_ascii=False).encode("utf-8")
                            chunks = [b"data: " + ev_data + b"\n\n", b"data: [DONE]\n\n"]
                            self._send_sse(200, chunks)
                        else:
                            self._send_json(200, resp)
                        return
                    if path == "/v1/translate/session":
                        resp = rt.translate_session_chunk(
                            body,
                            header_priority=self.headers.get("X-Engram-Priority"),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/perception/screen":
                        resp = rt.perceive_screen(body)
                        self._send_json(200, resp)
                        return
                    if path == "/v1/perception/translate_query":
                        resp = rt.perceive_and_translate_query(
                            body,
                            header_priority=self.headers.get("X-Engram-Priority"),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/hud/publish":
                        resp = rt.publish_hud_event(body)
                        self._send_json(200, resp)
                        return
                    if path == "/v1/hud/clear":
                        resp = rt.clear_hud_events()
                        self._send_json(200, resp)
                        return
                    if path == "/v1/voice/stt/transcribe":
                        resp = rt.voice_stt_transcribe(body)
                        self._send_json(200, resp)
                        return
                    if path == "/v1/voice/tts/speak":
                        resp = rt.voice_tts_speak(body)
                        self._send_json(200, resp)
                        return
                    if path == "/v1/voice/speak_stream":
                        resp = rt.voice_speak_stream(
                            body,
                            header_priority=self.headers.get("X-Engram-Priority"),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/voice/tts/stop":
                        resp = rt.voice_tts_stop(body)
                        self._send_json(200, resp)
                        return
                    if path == "/v1/voice/duplex_step":
                        resp = rt.voice_duplex_step(
                            body,
                            header_priority=self.headers.get("X-Engram-Priority"),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/voice/capture/start":
                        resp = rt.voice_capture_start(body)
                        self._send_json(200, resp)
                        return
                    if path == "/v1/voice/capture/stop":
                        resp = rt.voice_capture_stop()
                        self._send_json(200, resp)
                        return
                    if path == "/v1/system/doctor/action":
                        resp = rt.execute_setup_doctor_action(
                            action=str(body.get("action", "")),
                            dry_run=bool(body.get("dry_run", False)),
                            daemon_port=server_ref.bound_port,
                            hermes_dir=body.get("hermes_dir"),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/studio/validate":
                        draft = body.get("recipe") if isinstance(body.get("recipe"), dict) else body
                        resp = rt.validate_studio_recipe_draft(
                            draft,
                            knowledge_markdown=body.get("knowledge_markdown"),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/studio/jobs":
                        draft = body.get("recipe") if isinstance(body.get("recipe"), dict) else body
                        resp = rt.start_studio_forge_job(
                            recipe=draft,
                            backend=str(body.get("backend", "cpu-fast")),
                            expand_count=int(body.get("expand_count", 12)),
                            train_steps=int(body.get("train_steps", 320)),
                            install_shelf=bool(body.get("install_shelf", False)),
                            target_shelf_dir=body.get("target_shelf_dir"),
                            knowledge_markdown=body.get("knowledge_markdown"),
                        )
                        self._send_json(202, resp)
                        return
                    if path == "/v1/studio/export_colab_bundle":
                        draft = body.get("recipe") if isinstance(body.get("recipe"), dict) else body
                        resp = rt.export_studio_colab_bundle(
                            draft,
                            knowledge_markdown=body.get("knowledge_markdown"),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/studio/forge_v3":
                        resp = rt.forge_studio_v3(body)
                        self._send_json(200, resp)
                        return
                    if path == "/v1/mods/lint":
                        resp = rt.lint_mod_cartridge(
                            mod_id=body.get("mod_id"),
                            path=body.get("path"),
                            strict=bool(body.get("strict", False)),
                            min_l2_recall=float(body.get("min_l2_recall", 0.90)),
                            target_lang=str(body.get("target_lang", "ja")),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/mods/tune":
                        resp = rt.tune_mod_adapters(
                            mod_id=body.get("mod_id"),
                            alpha=body.get("alpha"),
                            cvec_weight=body.get("cvec_weight"),
                            persist=bool(body.get("persist", False)),
                            reset_default=bool(body.get("reset_default", False)),
                            normalize_two_slot_budget=bool(body.get("normalize_two_slot_budget", False)),
                            target_budget=float(body.get("target_budget", 1.00)),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/mods/import":
                        resp = rt.import_aimod_package(
                            filename=body.get("filename"),
                            zip_base64=body.get("zip_base64"),
                            source_dir=body.get("source_dir"),
                            overwrite=bool(body.get("overwrite", True)),
                            mount=bool(body.get("mount", False)),
                            pin=bool(body.get("pin", False)),
                            target_shelf_dir=body.get("target_shelf_dir"),
                        )
                        self._send_json(200, resp)
                        return
                    if path in ("/v1/chat/completions", "/chat/completions"):
                        client_ip = self.client_address[0] if self.client_address else ""
                        fwd = self.headers.get("X-Forwarded-For")
                        origin = self.headers.get("Origin")
                        loopback_trusted = (
                            is_loopback_client(client_ip, fwd)
                            and self._is_local_browser_origin(origin)
                        )
                        if bool(body.get("async_job", False)) or bool(body.get("auto_async_triage", False)):
                            if not self._enforce_loopback(drain_body=False):
                                return
                        resp = rt.handle_chat_completion(
                            body,
                            header_priority=self.headers.get("X-Engram-Priority"),
                            header_npc_id=self.headers.get("X-Engram-NPC-ID"),
                            allow_async_job_fastpath=loopback_trusted,
                        )
                        gw_headers = build_gateway_headers(resp.get("ek_meta"))
                        if bool(body.get("stream", False)):
                            self._send_sse(200, encode_openai_sse_chunks(resp), extra_headers=gw_headers)
                        else:
                            self._send_json(200, resp, extra_headers=gw_headers)
                        return
                    if path == "/v1/gateway/config":
                        clear_up = ("upstream_url" in body) and (body.get("upstream_url") in (None, ""))
                        resp = rt.configure_gateway(
                            upstream_url=None if clear_up else body.get("upstream_url"),
                            clear_upstream_url=clear_up,
                            upstream_model=body.get("upstream_model"),
                            upstream_tier=body.get("upstream_tier"),
                            upstream_api_key=body.get("upstream_api_key"),
                            force_pii_scrub=body.get("force_pii_scrub"),
                            passthrough_char_threshold=body.get("passthrough_char_threshold"),
                            upstream_timeout_sec=body.get("upstream_timeout_sec"),
                            direct_delegate=body.get("direct_delegate"),
                            tools_triage_mode=body.get("tools_triage_mode"),
                            reset_stats=bool(body.get("reset_stats", False)),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/mods/profile":
                        resp = rt.switch_profile(
                            profile=body.get("profile"),
                            persona=body.get("persona"),
                            load_order=body.get("load_order"),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/mods/mount":
                        resp = rt.mount_mod(
                            body.get("path", ""),
                            activate=bool(body.get("activate", True)),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/mods/unmount":
                        resp = rt.unmount_mod(str(body.get("mod_id", "")))
                        self._send_json(200, resp)
                        return
                    if path == "/v1/mods/shelf/config":
                        resp = rt.configure_shelf(
                            auto_recall_enabled=body.get("auto_recall_enabled"),
                            max_auto_mods=body.get("max_auto_mods"),
                            auto_mod_ttl_sec=body.get("auto_mod_ttl_sec"),
                            add_shelf_dir=body.get("add_shelf_dir"),
                            shelf_dirs=body.get("shelf_dirs"),
                            rescan=bool(body.get("rescan", False)),
                            clear_auto_paged=bool(body.get("clear_auto_paged", False)),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/mods/pin":
                        resp = rt.pin_or_reorder_mod(
                            mod_id=body.get("mod_id"),
                            action=body.get("action"),
                            pinned=body.get("pinned"),
                            pinned_order=body.get("pinned_order"),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/mods/compile":
                        resp = rt.compile_mod_from_local(
                            source_path=body.get("source_path"),
                            input_paths=body.get("input_paths"),
                            mod_id=body.get("mod_id"),
                            display_name=body.get("display_name"),
                            override_mode=str(body.get("override_mode", "blend")),
                            out_dir=body.get("out_dir"),
                            mount=bool(body.get("mount", False)),
                            register_to_shelf=bool(body.get("register_to_shelf", True)),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/crystallized/delete":
                        resp = rt.delete_crystallized(
                            chunk_id=body.get("chunk_id"),
                            delegation_id=body.get("delegation_id"),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/crystallized/export":
                        resp = rt.export_crystallized(
                            domain_or_tag=str(body.get("domain_or_tag", "*")),
                            new_mod_id=body.get("new_mod_id"),
                            display_name=body.get("display_name"),
                            out_dir=body.get("out_dir"),
                            register_to_shelf=bool(body.get("register_to_shelf", True)),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/crystallized/promote":
                        resp = rt.promote_crystallized(
                            topics=body.get("topics", "*"),
                            mod_id=body.get("mod_id"),
                            display_name=body.get("display_name"),
                            out_dir=body.get("out_dir"),
                            override_mode=str(body.get("override_mode", "blend")),
                            export_zip=bool(body.get("export_zip", False)),
                            include_zip_base64=bool(body.get("include_zip_base64", False)),
                            skip_tainted_cjk=bool(body.get("skip_tainted_cjk", False)),
                            register_to_shelf=bool(body.get("register_to_shelf", True)),
                        )
                        self._send_json(200, resp)
                        return
                    if path == "/v1/vault/config":
                        self._send_json(200, rt.configure_vault(body))
                        return
                    if path == "/v1/vault/evict":
                        self._send_json(200, rt.evict_vault())
                        return
                    if path == "/v1/vault/topics":
                        self._send_json(200, rt.list_vault_topics())
                        return
                    if path == "/v1/vault/forget":
                        self._send_json(200, rt.forget_vault_topic(body))
                        return
                    if path == "/v1/vault/export_aimod":
                        self._send_json(200, rt.export_vault_aimod(body))
                        return
                    if path == "/v1/jobs":
                        resp = rt.submit_async_job(
                            body,
                            header_npc_id=self.headers.get("X-Engram-NPC-ID"),
                        )
                        self._send_json(202, resp)
                        return
                    if path == "/v1/jobs/turn_taking":
                        self._send_json(200, rt.update_turn_taking_state(body))
                        return
                    if path.startswith("/v1/jobs/") and path.endswith("/cancel"):
                        jid = path[len("/v1/jobs/"):-len("/cancel")].strip("/")
                        if jid and "/" not in jid:
                            try:
                                self._send_json(200, rt.cancel_async_job(jid))
                            except KeyError as exc:
                                self._send_json(404, {"error": "not_found", "message": str(exc)})
                            return
                    self._send_json(404, {"error": "not_found", "path": path})
                except JobCapacityError as exc:
                    self._send_json(
                        429,
                        {
                            "error": "job_capacity_exceeded",
                            "message": str(exc),
                        },
                    )
                except StudioJobBusyError as exc:
                    self._send_json(
                        409,
                        {
                            "error": "job_already_running",
                            "message": str(exc),
                        },
                    )
                except MultiplexQueueFullError as exc:
                    self._send_json(
                        429,
                        {
                            "error": "multiplexer_queue_full",
                            "message": str(exc),
                        },
                    )
                except MultiplexTimeoutError as exc:
                    self._send_json(
                        503,
                        {
                            "error": "multiplexer_timeout",
                            "message": str(exc),
                        },
                    )
                except ModSecurityViolationError as exc:
                    self._send_json(
                        403,
                        {
                            "error": "mod_security_violation",
                            "message": str(exc),
                        },
                    )
                except (ValueError, FileNotFoundError) as exc:
                    self._send_json(
                        400,
                        {
                            "error": "bad_request",
                            "message": str(exc),
                        },
                    )
                except KeyError as exc:
                    self._send_json(
                        404,
                        {
                            "error": "not_mounted",
                            "message": str(exc),
                        },
                    )
                except Exception as exc:
                    print(
                        f"[ek_daemon HTTP 500] {self.command} {self.path}: {type(exc).__name__}: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                    self._send_json(
                        500,
                        {
                            "error": "internal_server_error",
                            "message": f"{type(exc).__name__}: {exc}",
                        },
                    )
                    if rt is not None and rt.restart_requested:
                        threading.Thread(target=self.server.shutdown, daemon=True).start()

        return _EKDaemonHandler

    def bind(self) -> str:
        if self._httpd is not None:
            return self.base_url
        self._httpd = _QuietThreadingHTTPServer((self.host, self.requested_port), self._build_handler())
        self._httpd.daemon_threads = True
        if self._runtime_loader is not None and self.runtime is None and not self._loader_started:
            self.start_runtime_loader()
        return self.base_url

    def start_background(self) -> str:
        url = self.bind()
        assert self._httpd is not None
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.1},
            daemon=True,
            name="ek-resident-daemon",
        )
        self._thread.start()
        return url

    def serve_forever(self) -> None:
        self.bind()
        assert self._httpd is not None
        self._httpd.serve_forever(poll_interval=0.2)

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
            try:
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
