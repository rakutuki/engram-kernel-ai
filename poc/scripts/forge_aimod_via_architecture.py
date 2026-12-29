"""Stage-24.1 / v0.8.0 Batch Knowledge Extractor & `.aimod` Forging Pipeline (Generic OpenAI `/v1` + Optional ArcHitecture).

Dedicated offline/batch factory compatible with **any OpenAI-compatible `/v1` teacher
server** (`llama-server`, `vLLM`, `LM Studio`, Ollama OpenAI endpoint, etc. via the
default `--teacher-profile current`) as well as optional **Desktop `ArcHitecture`**
servers (`:8080` API + sibling `:8091` Cockpit `pc-monitor`). Keeps laptop runtime
strictly standalone while letting offline knowledge distillation & Mod Studio dataset
synthesis leverage:
  - Generic OpenAI `/v1/chat/completions` batch extraction out-of-the-box with resumable
    `--checkpoint-jsonl` persistence and zero duplicate HTTP calls.
  - Optional `ArcHitecture` profile guard & safe `X` (`3.8-FN`) <-> `F` (`Qwen4-35B-A3B`)
    switching (`--teacher-profile qwen4_f --auto-switch-profile`) with unconditional
    `try ... finally:` profile + CVec state restoration.
  - First-class Japanese correction (`lang_guard` + natural-Japanese system constraints +
    `CJKPurityGate` 0-Simplified-CN enforcement with automatic retry/purification).
  - First-class `ControlVector` orchestration (`/v1/internal/cvec` + per-request
    `cvec_enabled` / `cvec_scale`, dynamically `False` for `domain` specs and `True`
    for `base_lang`/persona/creative synthesis under `--cvec-mode auto`).
  - Parallel batch extraction (`--concurrency 1..4`) compiling directly into:
      1. Pure-data `.aimod` cartridge (`compile_aimod_fast` + `AimodLoader` +
         `verify_studio_pure_data_strict`), and/or
      2. Zero-PII `mod_studio.py`-compatible recipe JSON (`seed_examples` +
         `knowledge_chunks` + `contrastive_pairs`).

Zero extra pip dependencies (Python 3 stdlib + existing `poc/` modules only).
Zero PII / Zero OS usernames / Zero real private LAN IPv4 literals in any output.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader
from ek_core.ek_compile_fast import compile_aimod_fast
from ek_core.slim_db import SlimHybridDB
from poc_a_router.cjk_purity_gate import audit_cjk_purity
from poc_a_router.pii_scrubber import Tier3PIIScrubber
from poc_a_router.vault_crystallizer import (
    VaultExtractionPayload,
    VaultKnowledgeChunk,
    parse_vault_extraction,
    sanitize_topic_slug,
)

# Zero-PII redaction patterns
_RFC1918_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def redact_zero_pii(text: str) -> str:
    """Redact RFC 1918 LAN IPs, Windows user paths, and emails from any log/artifact."""
    s = str(text or "")
    s = _RFC1918_RE.sub("<PRIVATE_LAN_HOST>", s)
    s = _WIN_USER_PATH_RE.sub("%USERPROFILE%", s)
    s = _EMAIL_RE.sub("<REDACTED_EMAIL>", s)
    return s


def redact_object_zero_pii(obj: Any) -> Any:
    if isinstance(obj, str):
        return redact_zero_pii(obj)
    if isinstance(obj, list):
        return [redact_object_zero_pii(v) for v in obj]
    if isinstance(obj, tuple):
        return [redact_object_zero_pii(v) for v in obj]
    if isinstance(obj, dict):
        return {str(k): redact_object_zero_pii(v) for k, v in obj.items()}
    return obj


@dataclass(frozen=True)
class ArchitectureEndpoints:
    api_base: str
    chat_url: str
    health_url: str
    models_url: str
    cvec_url: str
    cockpit_base: str

    def redacted_summary(self) -> dict[str, str]:
        return {
            "api_base": redact_zero_pii(self.api_base),
            "cockpit_base": redact_zero_pii(self.cockpit_base),
        }


def resolve_architecture_endpoints(
    *,
    architecture_url: str = "",
    cockpit_url: str = "",
    repo_root: Path = REPO_ROOT,
) -> ArchitectureEndpoints:
    """Resolve `:8080` ArcHitecture API and sibling `:8091` Cockpit URLs."""
    raw = str(architecture_url or "").strip() or os.environ.get("EK_ARCHITECTURE_URL", "").strip()
    if not raw:
        gw_path = repo_root / "runtime" / "gateway_config.json"
        if gw_path.is_file():
            try:
                gw = json.loads(gw_path.read_text(encoding="utf-8"))
                raw = str(gw.get("upstream_url", "")).strip()
            except Exception:
                raw = ""
    if not raw:
        raise ValueError(
            "Desktop ArcHitecture URL not configured. Pass --architecture-url, set EK_ARCHITECTURE_URL, "
            "or configure upstream_url in runtime/gateway_config.json."
        )

    s = raw.rstrip("/")
    if "/v1/" in s:
        api_base = s.split("/v1/", 1)[0]
    elif s.endswith("/v1"):
        api_base = s[:-3]
    else:
        api_base = s

    parsed = urllib.parse.urlparse(api_base)
    if not parsed.scheme or not parsed.hostname:
        raise ValueError(f"Invalid architecture_url: {redact_zero_pii(raw)!r}")

    raw_cockpit = str(cockpit_url or "").strip() or os.environ.get("EK_COCKPIT_URL", "").strip()
    if raw_cockpit:
        cockpit_base = raw_cockpit.rstrip("/")
    else:
        cockpit_base = f"{parsed.scheme}://{parsed.hostname}:8091"

    return ArchitectureEndpoints(
        api_base=api_base,
        chat_url=f"{api_base}/v1/chat/completions",
        health_url=f"{api_base}/health",
        models_url=f"{api_base}/v1/models",
        cvec_url=f"{api_base}/v1/internal/cvec",
        cockpit_base=cockpit_base,
    )


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Mapping[str, Any] | None = None,
    api_key: str = "",
    extra_headers: Mapping[str, str] | None = None,
    timeout_sec: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    headers = {"Accept": "application/json"}
    if extra_headers:
        for hk, hv in extra_headers.items():
            headers[str(hk)] = str(hv)
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw) if raw.strip() else {}
            except Exception:
                body = {"raw": raw}
            return int(resp.status), body if isinstance(body, dict) else {"data": body}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw.strip() else {}
        except Exception:
            body = {"raw": raw}
        return int(err.code), body if isinstance(body, dict) else {"data": body}


def _infer_profile_from_model_id(model_id: str) -> str:
    low = str(model_id or "").lower()
    if any(k in low for k in ("qwen4", "architec-q4", "q4-35b", "35b-a3b")):
        return "f"
    if any(k in low for k in ("gsq-rco-iq3-s", "architec-n")):
        return "n"
    if any(k in low for k in ("architec-x-deepseek", "deepseek41", "3.8", "3_8", "xe-strata", "architec-x", "flash-next")):
        return "x"
    if any(k in low for k in ("architec-ud-iq4-xs", "ud-iq4", "architec-h")):
        return "h"
    if any(k in low for k in ("gyro-m", "architec-l")):
        return "l"
    if any(k in low for k in ("ds4", "deepseek")):
        return "n"
    if any(k in low for k in ("m5", "mg")):
        return "m5" if "m5" in low else "mg"
    return "unknown"


def is_profile_matching_target(target_profile: str, *, active_profile: str, model_id: str) -> bool:
    """Check whether live Desktop ArcHitecture matches `--teacher-profile`."""
    if target_profile == "current":
        return True
    ap = str(active_profile or "").strip().lower()
    inferred = _infer_profile_from_model_id(model_id)
    if target_profile == "qwen4_f":
        return ap == "f" or inferred == "f"
    if target_profile == "qwen3_8_fn":
        return ap in ("x", "h", "n") or inferred in ("x", "h", "n")
    return ap == str(target_profile).strip().lower()


def _cockpit_target_profile_id(target_profile: str, available_profiles: Sequence[Mapping[str, Any]] = ()) -> str:
    if target_profile == "qwen4_f":
        return "f"
    if target_profile == "qwen3_8_fn":
        ids = {str(p.get("id", "")).lower() for p in available_profiles if isinstance(p, Mapping)}
        if "x" in ids:
            return "x"
        if "h" in ids:
            return "h"
        return "x"
    return ""


def probe_architecture_server(
    endpoints: ArchitectureEndpoints,
    *,
    api_key: str = "",
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Probe `:8080/health`, `:8080/v1/models`, `:8080/v1/internal/cvec`, and `:8091` Cockpit."""
    probe_errors: list[str] = []
    try:
        health_code, health_body = _http_json(endpoints.health_url, api_key=api_key, timeout_sec=timeout_sec)
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        health_code, health_body = 0, {}
        probe_errors.append(f"health: {type(exc).__name__}: {exc}")

    models_code = 0
    models_body: dict[str, Any] = {}
    try:
        models_code, models_body = _http_json(endpoints.models_url, api_key=api_key, timeout_sec=timeout_sec)
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
        models_code, models_body = 0, {}
        probe_errors.append(f"models: {type(exc).__name__}: {exc}")

    model_id = ""
    if models_code == 200:
        data_list = models_body.get("data") or []
        if isinstance(data_list, list) and data_list and isinstance(data_list[0], Mapping):
            model_id = str(data_list[0].get("id") or "")

    cvec_supported = False
    cvec_state: dict[str, Any] | None = None
    try:
        cv_code, cv_body = _http_json(endpoints.cvec_url, api_key=api_key, timeout_sec=timeout_sec)
        if cv_code == 200 and isinstance(cv_body, dict):
            cvec_supported = True
            cvec_state = cv_body
    except Exception:
        pass

    cockpit_reachable = False
    cockpit_state: dict[str, Any] = {}
    active_profile = ""
    saved_override: dict[str, Any] = {}
    profiles_list: list[dict[str, Any]] = []
    for path in ("/api/state", "/api/status"):
        try:
            c_code, c_body = _http_json(f"{endpoints.cockpit_base}{path}", timeout_sec=timeout_sec)
            if c_code == 200 and isinstance(c_body, dict):
                cockpit_reachable = True
                cockpit_state = c_body
                rt_opts = c_body.get("runtime_options") if isinstance(c_body.get("runtime_options"), Mapping) else c_body
                if isinstance(rt_opts, Mapping):
                    active_profile = str(rt_opts.get("active_profile") or "").strip().lower()
                    if isinstance(rt_opts.get("saved_override"), Mapping):
                        saved_override = dict(rt_opts["saved_override"])
                    if isinstance(rt_opts.get("profiles"), list):
                        profiles_list = [dict(p) for p in rt_opts["profiles"] if isinstance(p, Mapping)]
                break
        except Exception:
            continue

    if not active_profile:
        active_profile = _infer_profile_from_model_id(model_id)

    return {
        "health_ok": bool(health_code == 200 and str(health_body.get("status", "ok")).lower() == "ok"),
        "health_code": health_code,
        "probe_error": redact_zero_pii("; ".join(probe_errors)),
        "model_id": model_id,
        "active_profile": active_profile,
        "cockpit_reachable": cockpit_reachable,
        "cockpit_profiles": profiles_list,
        "cockpit_saved_override": saved_override,
        "cvec_endpoint_supported": cvec_supported,
        "cvec_state": cvec_state,
        "cockpit_state_present": bool(cockpit_state),
    }


def resolve_request_cvec(
    *,
    cvec_mode: str,
    cvec_scale: float | None,
    slot_role: str,
) -> tuple[bool, float]:
    """Compute `(cvec_enabled, cvec_scale)` for a single batch request."""
    mode = str(cvec_mode or "auto").strip().lower()
    if mode == "off":
        return False, 0.0
    if mode == "creative":
        return True, float(1.0 if cvec_scale is None else cvec_scale)
    if mode == "custom":
        scale = float(1.0 if cvec_scale is None else cvec_scale)
        return (scale != 0.0), scale
    # auto: strictly disable CVec for factual domain/API chunks; enable for persona/base_lang/creative synthesis
    role_low = str(slot_role or "domain").strip().lower()
    if role_low in ("base_lang", "persona", "dialogue", "creative"):
        return True, float(1.0 if cvec_scale is None else cvec_scale)
    return False, 0.0


class ArchitectureSessionGuard:
    """Context manager handling Cockpit `X <-> F` switching + `/v1/internal/cvec` restore in `finally:`."""

    def __init__(
        self,
        endpoints: ArchitectureEndpoints,
        *,
        teacher_profile: str = "current",
        auto_switch_profile: bool = False,
        ja_correction: str = "auto",
        cvec_mode: str = "auto",
        cvec_scale: float | None = None,
        slot_role: str = "domain",
        api_key: str = "",
        switch_timeout_sec: float = 120.0,
        poll_interval_sec: float = 0.5,
        initial_probe_retry_sec: float = 20.0,
    ) -> None:
        self.endpoints = endpoints
        self.teacher_profile = str(teacher_profile or "current").strip().lower()
        self.auto_switch_profile = bool(auto_switch_profile)
        self.ja_correction = str(ja_correction or "auto").strip().lower()
        self.cvec_mode = str(cvec_mode or "auto").strip().lower()
        self.cvec_scale = cvec_scale
        self.slot_role = str(slot_role or "domain").strip().lower()
        self.api_key = api_key
        self.switch_timeout_sec = float(switch_timeout_sec)
        self.poll_interval_sec = float(poll_interval_sec)
        self.initial_probe_retry_sec = max(0.0, float(initial_probe_retry_sec))

        self.initial_probe: dict[str, Any] = {}
        self.active_model_id: str = ""
        self.active_profile: str = ""
        self.switched_profile: bool = False
        self.original_profile: str = ""
        self.original_model_id: str = ""
        self.original_override: dict[str, Any] = {}
        self.restored_profile_ok: bool = False
        self.cvec_modified: bool = False
        self.original_cvec_state: dict[str, Any] | None = None
        self.restored_cvec_ok: bool = False

    def _wait_for_health(
        self,
        *,
        expect_target_profile: str | None = None,
        expect_exact_profile: str | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        wait_limit = self.switch_timeout_sec if timeout_sec is None else float(timeout_sec)
        deadline = time.perf_counter() + wait_limit
        last_probe: dict[str, Any] = {}
        while time.perf_counter() < deadline:
            try:
                p = probe_architecture_server(self.endpoints, api_key=self.api_key, timeout_sec=3.0)
                last_probe = p
                if p["health_ok"] and str(p.get("model_id") or "").strip():
                    profile_ok = True
                    if expect_target_profile is not None:
                        profile_ok = is_profile_matching_target(
                            expect_target_profile,
                            active_profile=p["active_profile"],
                            model_id=p["model_id"],
                        )
                    elif expect_exact_profile is not None:
                        want_p = str(expect_exact_profile).strip().lower()
                        ap = str(p.get("active_profile") or "").strip().lower()
                        inferred = _infer_profile_from_model_id(str(p.get("model_id") or ""))
                        profile_ok = (ap == want_p) or (inferred == want_p)
                        if self.original_model_id and str(p.get("model_id") or "") == self.original_model_id:
                            profile_ok = True
                    if profile_ok:
                        return p
            except Exception:
                pass
            time.sleep(self.poll_interval_sec)
        raise TimeoutError(
            f"ArcHitecture did not become healthy (target={expect_target_profile or expect_exact_profile}) "
            f"within {wait_limit}s; last_probe={redact_zero_pii(json.dumps(last_probe, ensure_ascii=False))}"
        )

    def _apply_server_cvec(self, enabled: bool, scale: float) -> bool:
        code, _ = _http_json(
            self.endpoints.cvec_url,
            method="POST",
            payload={"cvec_enabled": bool(enabled), "enabled": bool(enabled), "cvec_scale": float(scale), "scale": float(scale)},
            api_key=self.api_key,
            timeout_sec=10.0,
        )
        return 200 <= code < 300

    def __enter__(self) -> "ArchitectureSessionGuard":
        probe = probe_architecture_server(self.endpoints, api_key=self.api_key)
        if not probe["health_ok"] and self.initial_probe_retry_sec > 0.0:
            deadline = time.perf_counter() + self.initial_probe_retry_sec
            while not probe["health_ok"] and time.perf_counter() < deadline:
                time.sleep(min(2.0, max(0.25, self.poll_interval_sec)))
                probe = probe_architecture_server(self.endpoints, api_key=self.api_key)
        self.initial_probe = probe
        if not probe["health_ok"]:
            raise RuntimeError(
                f"Desktop ArcHitecture API at {redact_zero_pii(self.endpoints.api_base)} is not healthy "
                f"(HTTP {probe['health_code']}; error={probe.get('probe_error') or 'unhealthy'})."
            )

        self.original_profile = str(probe["active_profile"] or "x")
        self.original_model_id = str(probe.get("model_id") or "")
        self.original_override = dict(probe.get("cockpit_saved_override") or {})
        self.active_profile = self.original_profile
        self.active_model_id = self.original_model_id

        if not is_profile_matching_target(
            self.teacher_profile,
            active_profile=self.active_profile,
            model_id=self.active_model_id,
        ):
            if not self.auto_switch_profile:
                raise RuntimeError(
                    f"[Profile Guard] Requested --teacher-profile '{self.teacher_profile}', "
                    f"but Desktop ArcHitecture is currently running profile '{self.active_profile}' "
                    f"(model='{self.active_model_id or 'unknown'}'). "
                    "Switch Desktop ArcHitecture to the 'F' profile (Qwen4-35B-A3B) via Cockpit, "
                    "or re-run with --auto-switch-profile (automatically restores original profile in finally:). / "
                    f"要求プロファイル '{self.teacher_profile}' に対し現在 '{self.active_profile}' が稼働中です。"
                    "Cockpit で 'F' プロファイルへ切り替えるか、--auto-switch-profile を指定してください。"
                )
            if not probe["cockpit_reachable"]:
                raise RuntimeError(
                    f"Cannot auto-switch profile to '{self.teacher_profile}': Cockpit at "
                    f"{redact_zero_pii(self.endpoints.cockpit_base)} is unreachable."
                )
            target_pid = _cockpit_target_profile_id(self.teacher_profile, probe.get("cockpit_profiles") or ())
            cvec_en, cvec_sc = resolve_request_cvec(
                cvec_mode=self.cvec_mode,
                cvec_scale=self.cvec_scale,
                slot_role=self.slot_role,
            )
            sw_payload: dict[str, Any] = {
                "tree": "architec",
                "profile": target_pid,
                "restart": True,
                "lang_guard": self.ja_correction,
                "cvec_enabled": cvec_en,
            }
            if cvec_en:
                sw_payload["cvec_scale"] = cvec_sc
            code, resp = _http_json(
                f"{self.endpoints.cockpit_base}/api/profile/switch",
                method="POST",
                payload=sw_payload,
                extra_headers={"X-Cockpit-Control": "1"},
                timeout_sec=180.0,
            )
            if not (200 <= code < 300):
                raise RuntimeError(
                    f"Cockpit profile switch to '{target_pid}' failed (HTTP {code}): "
                    f"{redact_zero_pii(json.dumps(resp, ensure_ascii=False))}"
                )
            self.switched_profile = True
            post_probe = self._wait_for_health(expect_target_profile=self.teacher_profile)
            self.active_profile = str(post_probe["active_profile"])
            self.active_model_id = str(post_probe["model_id"])
            probe = post_probe

        # Record and optionally toggle `/v1/internal/cvec` if supported by the live server
        if probe.get("cvec_endpoint_supported") and self.cvec_mode in ("off", "creative", "custom"):
            self.original_cvec_state = dict(probe.get("cvec_state") or {})
            want_en, want_sc = resolve_request_cvec(
                cvec_mode=self.cvec_mode,
                cvec_scale=self.cvec_scale,
                slot_role=self.slot_role,
            )
            if self._apply_server_cvec(want_en, want_sc):
                self.cvec_modified = True

        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # Unconditionally restore original Cockpit profile & `/v1/internal/cvec` even on mid-batch exception!
        if self.switched_profile and self.original_profile:
            try:
                restore_payload: dict[str, Any] = {
                    "tree": "architec",
                    "profile": self.original_profile,
                    "restart": True,
                }
                for k in (
                    "lang_guard",
                    "cvec_enabled",
                    "cvec_scale",
                    "cvec_preset",
                    "cvec_mode",
                    "cvec_file",
                    "cvec_dir",
                    "cvec_layers",
                    "m5_behavior_profile",
                ):
                    val = self.original_override.get(k)
                    if val is not None and val != "":
                        restore_payload[k] = val
                code, _ = _http_json(
                    f"{self.endpoints.cockpit_base}/api/profile/switch",
                    method="POST",
                    payload=restore_payload,
                    extra_headers={"X-Cockpit-Control": "1"},
                    timeout_sec=180.0,
                )
                if 200 <= code < 300:
                    post = self._wait_for_health(expect_exact_profile=self.original_profile)
                    self.restored_profile_ok = bool(post.get("health_ok"))
                    if self.cvec_modified:
                        self.restored_cvec_ok = self.restored_profile_ok
            except Exception:
                self.restored_profile_ok = False
        elif self.cvec_modified and self.original_cvec_state is not None:
            try:
                prev_en = bool(
                    self.original_cvec_state.get("cvec_enabled", self.original_cvec_state.get("enabled", False))
                )
                prev_sc = float(
                    self.original_cvec_state.get("cvec_scale", self.original_cvec_state.get("scale", 0.0))
                )
                self.restored_cvec_ok = self._apply_server_cvec(prev_en, prev_sc)
            except Exception:
                self.restored_cvec_ok = False


# ==============================================================================
# Topic Loader & Parallel Batch Extraction
# ==============================================================================
def load_topics_input(
    *,
    topics_file: str | Path | None = None,
    seed_query: str = "",
    expand_count: int = 3,
) -> list[dict[str, str]]:
    """Load topics from JSON, Markdown, simple YAML list, or plain text (zero external deps)."""
    topics: list[dict[str, str]] = []
    if topics_file:
        p = Path(topics_file)
        if not p.is_file():
            raise FileNotFoundError(f"topics_file not found: {redact_zero_pii(str(p))}")
        raw = p.read_text(encoding="utf-8")
        ext = p.suffix.lower()
        if ext == ".json":
            obj = json.loads(raw)
            items = obj.get("topics") if isinstance(obj, dict) else obj
            if isinstance(items, list):
                for idx, it in enumerate(items):
                    if isinstance(it, str) and it.strip():
                        topics.append({"topic": it.strip(), "context": ""})
                    elif isinstance(it, Mapping):
                        t = str(it.get("topic") or it.get("query") or it.get("title") or f"topic_{idx+1}").strip()
                        c = str(it.get("context") or it.get("notes") or "").strip()
                        if t:
                            topics.append({"topic": t, "context": c})
        else:
            for ln in raw.splitlines():
                s = ln.strip()
                if not s or s.startswith("# ") or s.startswith("---"):
                    if s.startswith("## "):
                        s = s[3:].strip()
                    else:
                        continue
                if s.startswith(("- ", "* ")):
                    s = s[2:].strip()
                if s.startswith("topic:"):
                    s = s[6:].strip().strip("\"'")
                if s:
                    topics.append({"topic": s, "context": ""})

    if seed_query.strip():
        sq = seed_query.strip()
        n = max(1, int(expand_count))
        if n == 1:
            topics.append({"topic": sq, "context": ""})
        else:
            aspects = (
                "コア定義と主要パラメータ",
                "内部アルゴリズムとデータ構造",
                "パフォーマンス最適化と境界条件",
                "実践トラブルシュートとエラーコード",
                "運用ベストプラクティスと検証チェック",
            )
            for i in range(n):
                asp = aspects[i % len(aspects)]
                topics.append({"topic": f"{sq} — {asp}", "context": f"Seed query: {sq}"})

    if not topics:
        raise ValueError("Provide either --topics-file or --seed-query")
    return topics


def _build_batch_system_prompt(*, target_lang: str, ja_correction: str, slot_role: str) -> str:
    ja_rule = (
        "Write clean, natural Japanese with ZERO Simplified Chinese characters. "
        if target_lang == "ja" or ja_correction in ("auto", "on")
        else f"Write clean natural {target_lang}. "
    )
    style_rule = (
        "Expressive, natural conversational dialogue examples without stiff refusal boilerplate."
        if slot_role in ("base_lang", "persona", "dialogue", "creative")
        else "Strict technical accuracy preserving every hex code, identifier, constant, version, and unit verbatim."
    )
    return (
        "You are a precision knowledge distiller for Engram Kernel `.aimod` cartridges. "
        "Output ONLY a valid JSON object (no markdown fences, no preamble) with exact keys:\n"
        '{"topic_slug":"ascii_snake_case","topic_title":"Concise title",'
        '"answer_points":["2-3 crisp factual bullets"],'
        '"knowledge_chunks":[{"heading":"Subtopic","keywords":["sym","ja_term","en_term"],'
        '"body_facts":"Self-contained technical facts"}],'
        '"seed_examples":[{"user":"Realistic question","verified_facts":["key fact"],'
        '"assistant_target":"Natural high-quality answer","assistant_neutral_contrast":"Plain neutral answer"}]}\n'
        f"Rules: Emit 2 dense knowledge_chunks and 1-2 seed_examples. {ja_rule}{style_rule}"
    )


def _call_architecture_chat_completion(
    endpoints: ArchitectureEndpoints,
    *,
    model_id: str,
    messages: list[dict[str, str]],
    ja_correction: str,
    cvec_enabled: bool,
    cvec_scale: float,
    temperature: float = 0.25,
    max_tokens: int = 1536,
    api_key: str = "",
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Call `:8080/v1/chat/completions` with `lang_guard`, `cvec`, and thinking disabled (graceful fallback on 400/422)."""
    base_payload: dict[str, Any] = {
        "model": model_id or "architec",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    ext_payload = dict(base_payload)
    if ja_correction in ("auto", "on", "off"):
        ext_payload["lang_guard"] = ja_correction
    ext_payload["cvec_enabled"] = bool(cvec_enabled)
    if cvec_enabled:
        ext_payload["cvec_scale"] = float(cvec_scale)
    ext_payload["chat_template_kwargs"] = {"enable_thinking": False}

    code, resp = _http_json(
        endpoints.chat_url,
        method="POST",
        payload=ext_payload,
        api_key=api_key,
        timeout_sec=timeout_sec,
    )
    if code in (400, 422):
        # Keep thinking disabled while stripping ArcHitecture-specific extensions first
        fallback_nothink = dict(base_payload)
        fallback_nothink["chat_template_kwargs"] = {"enable_thinking": False}
        code, resp = _http_json(
            endpoints.chat_url,
            method="POST",
            payload=fallback_nothink,
            api_key=api_key,
            timeout_sec=timeout_sec,
        )
    if code in (400, 422):
        # Endpoint enforces strict OpenAI request schema -> retry once without extension keys
        code, resp = _http_json(
            endpoints.chat_url,
            method="POST",
            payload=base_payload,
            api_key=api_key,
            timeout_sec=timeout_sec,
        )
    if not (200 <= code < 300):
        raise RuntimeError(f"ArcHitecture chat completion failed (HTTP {code}): {redact_zero_pii(json.dumps(resp))[:300]}")
    return resp


def _topic_checkpoint_key(topic_text: str) -> str:
    return hashlib.sha256(str(topic_text or "").strip().encode("utf-8")).hexdigest()[:24]


def _validate_extracted_chunks_quality(
    payload: VaultExtractionPayload,
    *,
    target_lang: str,
    min_chunks: int = 2,
) -> tuple[bool, str]:
    """Verify per-topic chunk quality gate: >= min_chunks non-empty, 0 Simplified-CN, 0 PII/LAN IP."""
    non_empty = [
        ch
        for ch in payload.knowledge_chunks
        if str(ch.heading or "").strip() and len(str(ch.body_facts or "").strip()) >= 24
    ]
    if len(non_empty) < max(1, int(min_chunks)):
        return False, f"insufficient_chunks({len(non_empty)}<{min_chunks})"
    combined_parts = [payload.topic_title, *payload.answer_points]
    for ch in non_empty:
        combined_parts.append(ch.heading)
        combined_parts.extend(ch.keywords)
        combined_parts.append(ch.body_facts)
    combined = "\n".join(combined_parts)
    if _RFC1918_RE.search(combined) or _WIN_USER_PATH_RE.search(combined) or _EMAIL_RE.search(combined):
        return False, "pii_or_lan_ip_detected"
    purity = audit_cjk_purity(combined, target_lang=target_lang)
    if not purity.clean:
        return False, "cjk_purity_violation"
    return True, "ok"


def _serialize_topic_checkpoint_row(
    item: Mapping[str, Any],
    *,
    teacher_profile: str = "",
    teacher_model: str = "",
) -> dict[str, Any]:
    pl: VaultExtractionPayload = item["payload"]
    return redact_object_zero_pii(
        {
            "topic_key": _topic_checkpoint_key(str(item["topic"])),
            "topic": str(item["topic"]),
            "teacher_profile": teacher_profile,
            "teacher_model": teacher_model,
            "payload": {
                "topic_slug": pl.topic_slug,
                "topic_title": pl.topic_title,
                "answer_points": list(pl.answer_points),
                "knowledge_chunks": [
                    {
                        "heading": ch.heading,
                        "keywords": list(ch.keywords),
                        "body_facts": ch.body_facts,
                    }
                    for ch in pl.knowledge_chunks
                ],
            },
            "seed_examples": list(item.get("seed_examples") or []),
            "cvec_enabled": bool(item.get("cvec_enabled", False)),
            "cvec_scale": float(item.get("cvec_scale", 0.0)),
            "ja_correction": str(item.get("ja_correction", "auto")),
            "retries": int(item.get("retries", 0)),
            "elapsed_ms": float(item.get("elapsed_ms", 0.0)),
            "saved_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }
    )


def _load_checkpoint_jsonl(
    checkpoint_path: Path,
    *,
    target_lang: str,
    min_chunks: int = 2,
) -> dict[str, dict[str, Any]]:
    """Load verified completed topic rows from `--checkpoint-jsonl` (ignores corrupt/invalid lines)."""
    loaded: dict[str, dict[str, Any]] = {}
    if not checkpoint_path.is_file():
        return loaded
    for line in checkpoint_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            row = json.loads(s)
            if not isinstance(row, Mapping):
                continue
            topic_text = str(row.get("topic") or "").strip()
            pl_raw = row.get("payload")
            if not topic_text or not isinstance(pl_raw, Mapping):
                continue
            raw_chunks = pl_raw.get("knowledge_chunks") or []
            chunks: list[VaultKnowledgeChunk] = []
            for ch in raw_chunks:
                if isinstance(ch, Mapping):
                    h = redact_zero_pii(str(ch.get("heading") or "").strip())
                    b = redact_zero_pii(str(ch.get("body_facts") or "").strip())
                    kws = [redact_zero_pii(str(k).strip()) for k in (ch.get("keywords") or []) if str(k).strip()]
                    if h and b:
                        chunks.append(VaultKnowledgeChunk(heading=h, keywords=tuple(kws), body_facts=b))
            payload = VaultExtractionPayload(
                topic_slug=sanitize_topic_slug(str(pl_raw.get("topic_slug") or topic_text)),
                topic_title=redact_zero_pii(str(pl_raw.get("topic_title") or topic_text)),
                answer_points=tuple(
                    redact_zero_pii(str(a).strip()) for a in (pl_raw.get("answer_points") or []) if str(a).strip()
                ),
                knowledge_chunks=tuple(chunks),
            )
            ok_q, _ = _validate_extracted_chunks_quality(payload, target_lang=target_lang, min_chunks=min_chunks)
            if not ok_q:
                continue
            tkey = _topic_checkpoint_key(topic_text)
            loaded[tkey] = {
                "ok": True,
                "from_checkpoint": True,
                "topic": topic_text,
                "payload": payload,
                "seed_examples": list(row.get("seed_examples") or []),
                "cvec_enabled": bool(row.get("cvec_enabled", False)),
                "cvec_scale": float(row.get("cvec_scale", 0.0)),
                "ja_correction": str(row.get("ja_correction", "auto")),
                "retries": int(row.get("retries", 0)),
                "elapsed_ms": float(row.get("elapsed_ms", 0.0)),
                "teacher_profile": str(row.get("teacher_profile") or ""),
                "teacher_model": str(row.get("teacher_model") or ""),
            }
        except Exception:
            continue
    return loaded


def _extract_single_topic_clean(
    endpoints: ArchitectureEndpoints,
    *,
    topic_entry: Mapping[str, str],
    model_id: str,
    target_lang: str,
    ja_correction: str,
    cvec_mode: str,
    cvec_scale: float | None,
    slot_role: str,
    api_key: str = "",
    timeout_sec: float = 120.0,
    min_chunks: int = 2,
) -> dict[str, Any]:
    """Extract a single topic with CJKPurityGate & >=2 chunk quality gate + automatic retry."""
    t0 = time.perf_counter()
    cvec_en, cvec_sc = resolve_request_cvec(cvec_mode=cvec_mode, cvec_scale=cvec_scale, slot_role=slot_role)
    sys_prompt = _build_batch_system_prompt(target_lang=target_lang, ja_correction=ja_correction, slot_role=slot_role)
    topic_text = str(topic_entry.get("topic") or "").strip()
    ctx_text = str(topic_entry.get("context") or "").strip()
    user_msg = f"[TOPIC]: {topic_text}\n[CONTEXT]: {ctx_text or 'None'}\nReturn ONLY valid JSON with 2-3 dense knowledge_chunks."

    scrubber = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")
    retries = 0
    last_raw = ""
    last_reason = "unknown"
    for attempt in range(4):
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ]
        if attempt >= 1:
            if last_reason == "cjk_purity_violation":
                fix_hint = (
                    "Previous output contained Simplified Chinese characters (e.g. non-JIS forms). "
                    "Rewrite the entire JSON in 100% pure natural Japanese (JIS Kanji/Hiragana/Katakana ONLY; "
                    "never output Simplified Chinese characters), keeping all technical identifiers, hex values, "
                    "and numbers unchanged, with 2 to 3 dense knowledge_chunks."
                )
            else:
                fix_hint = (
                    f"Previous output failed quality check ({last_reason}). "
                    "Return ONLY a valid JSON object containing 2 to 3 distinct, non-empty knowledge_chunks "
                    "(each with heading, 4-8 exact technical keywords, and detailed body_facts >= 80 chars) "
                    "in 100% pure natural Japanese with zero Simplified Chinese characters."
                )
            msgs.append({"role": "user", "content": fix_hint})

        try:
            resp = _call_architecture_chat_completion(
                endpoints,
                model_id=model_id,
                messages=msgs,
                ja_correction=("on" if attempt >= 1 else ja_correction),
                cvec_enabled=cvec_en,
                cvec_scale=cvec_sc,
                temperature=0.15 if slot_role == "domain" else 0.45,
                max_tokens=2048,
                api_key=api_key,
                timeout_sec=timeout_sec,
            )
        except Exception as exc:
            last_reason = f"http_error:{type(exc).__name__}"
            retries += 1
            time.sleep(0.5)
            continue

        msg_obj = (resp.get("choices") or [{}])[0].get("message") or {}
        raw = str(msg_obj.get("content") or "").strip()
        if "</think>" in raw.lower():
            raw = re.split(r"</think>", raw, flags=re.IGNORECASE)[-1].strip()
        raw = re.sub(r"<think>[\s\S]*?</think>", "", raw, flags=re.IGNORECASE).strip()
        raw, _ = scrubber.scrub_text(redact_zero_pii(raw))
        last_raw = raw

        if not raw:
            last_reason = "empty_content"
            retries += 1
            continue

        # Require genuine structured JSON with >= min_chunks knowledge_chunks (never accept raw reasoning text)
        raw_obj: dict[str, Any] | None = None
        try:
            m_s = raw.find("{")
            m_e = raw.rfind("}")
            if m_s >= 0 and m_e > m_s:
                cand_obj = json.loads(raw[m_s : m_e + 1])
                if isinstance(cand_obj, dict):
                    raw_obj = cand_obj
        except Exception:
            raw_obj = None

        if not isinstance(raw_obj, dict) or not isinstance(raw_obj.get("knowledge_chunks"), list) or len(raw_obj["knowledge_chunks"]) < min_chunks:
            last_reason = "invalid_or_truncated_json_schema"
            retries += 1
            continue

        purity = audit_cjk_purity(raw, target_lang=target_lang)
        if not purity.clean:
            last_reason = "cjk_purity_violation"
            retries += 1
            continue

        parsed: VaultExtractionPayload = parse_vault_extraction(raw, fallback_query=topic_text)
        ok_q, q_reason = _validate_extracted_chunks_quality(parsed, target_lang=target_lang, min_chunks=min_chunks)
        if not ok_q:
            last_reason = q_reason
            retries += 1
            continue

        seed_examples: list[dict[str, Any]] = []
        if isinstance(raw_obj.get("seed_examples"), list):
            for ex in raw_obj["seed_examples"]:
                if isinstance(ex, Mapping) and ex.get("user") and ex.get("assistant_target"):
                    cand_ex = {
                        "user": redact_zero_pii(str(ex["user"]).strip()),
                        "verified_facts": [
                            redact_zero_pii(str(f).strip())
                            for f in (ex.get("verified_facts") or [])
                            if str(f).strip()
                        ],
                        "assistant_target": redact_zero_pii(str(ex["assistant_target"]).strip()),
                        "assistant_neutral_contrast": redact_zero_pii(
                            str(ex.get("assistant_neutral_contrast") or ex["assistant_target"]).strip()
                        ),
                    }
                    if audit_cjk_purity(json.dumps(cand_ex, ensure_ascii=False), target_lang=target_lang).clean:
                        seed_examples.append(cand_ex)
        return {
            "ok": True,
            "from_checkpoint": False,
            "topic": topic_text,
            "payload": parsed,
            "seed_examples": seed_examples,
            "cvec_enabled": cvec_en,
            "cvec_scale": cvec_sc,
            "ja_correction": ja_correction,
            "retries": retries,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    return {
        "ok": False,
        "topic": topic_text,
        "error": f"quality_gate_blocked_after_retry:{last_reason}",
        "cvec_enabled": cvec_en,
        "cvec_scale": cvec_sc,
        "retries": retries,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "raw_preview": last_raw[:120],
    }


def _finalize_sqlite_delete_journal(db_path: Path) -> None:
    if not db_path.is_file():
        return
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.commit()
    finally:
        conn.close()
    for suf in ("-wal", "-shm"):
        side = Path(str(db_path) + suf)
        if side.exists():
            side.unlink()


def forge_aimod_batch(
    *,
    endpoints: ArchitectureEndpoints,
    topics: Sequence[Mapping[str, str]],
    mod_id: str,
    display_name: str,
    out_aimod: str | Path | None = None,
    out_recipe: str | Path | None = None,
    checkpoint_jsonl: str | Path | None = None,
    teacher_profile: str = "current",
    auto_switch_profile: bool = False,
    ja_correction: str = "auto",
    cvec_mode: str = "auto",
    cvec_scale: float | None = None,
    slot_role: str = "domain",
    target_lang: str = "ja",
    concurrency: int = 2,
    api_key: str = "",
    on_batch_hook: Any | None = None,
) -> dict[str, Any]:
    """Run guarded parallel batch extraction and compile verified `.aimod` and/or Mod Studio recipe."""
    from scripts.mod_studio import verify_studio_pure_data_strict

    t_all = time.perf_counter()
    workers = max(1, min(4, int(concurrency)))

    ckpt_path: Path | None = Path(checkpoint_jsonl).resolve() if checkpoint_jsonl else None
    ckpt_lock = threading.Lock()
    cached_by_key: dict[str, dict[str, Any]] = {}
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        cached_by_key = _load_checkpoint_jsonl(ckpt_path, target_lang=target_lang, min_chunks=2)

    results_by_idx: dict[int, dict[str, Any]] = {}
    pending_entries: list[tuple[int, Mapping[str, str]]] = []
    resumed_count = 0
    for idx, tp in enumerate(topics):
        t_text = str(tp.get("topic") or "").strip()
        tkey = _topic_checkpoint_key(t_text)
        if tkey in cached_by_key:
            results_by_idx[idx] = cached_by_key[tkey]
            resumed_count += 1
        else:
            pending_entries.append((idx, tp))

    used_profile = ""
    used_model_id = ""
    switched_profile = False
    restored_profile_ok = True
    cvec_modified = False
    restored_cvec_ok = True

    if pending_entries:
        with ArchitectureSessionGuard(
            endpoints,
            teacher_profile=teacher_profile,
            auto_switch_profile=auto_switch_profile,
            ja_correction=ja_correction,
            cvec_mode=cvec_mode,
            cvec_scale=cvec_scale,
            slot_role=slot_role,
            api_key=api_key,
        ) as guard:
            used_profile = guard.active_profile
            used_model_id = guard.active_model_id
            if callable(on_batch_hook):
                on_batch_hook(guard)

            def _run_and_ckpt(idx_tp: tuple[int, Mapping[str, str]]) -> tuple[int, dict[str, Any]]:
                i_row, tp_row = idx_tp
                res = _extract_single_topic_clean(
                    endpoints,
                    topic_entry=tp_row,
                    model_id=guard.active_model_id,
                    target_lang=target_lang,
                    ja_correction=ja_correction,
                    cvec_mode=cvec_mode,
                    cvec_scale=cvec_scale,
                    slot_role=slot_role,
                    api_key=api_key,
                )
                if res.get("ok") and ckpt_path is not None:
                    row_json = json.dumps(
                        _serialize_topic_checkpoint_row(
                            res,
                            teacher_profile=guard.active_profile,
                            teacher_model=guard.active_model_id,
                        ),
                        ensure_ascii=False,
                    )
                    with ckpt_lock:
                        with ckpt_path.open("a", encoding="utf-8", newline="\n") as fh:
                            fh.write(row_json + "\n")
                            fh.flush()
                return i_row, res

            with ThreadPoolExecutor(max_workers=workers) as ex:
                futs = [ex.submit(_run_and_ckpt, pair) for pair in pending_entries]
                for fut in as_completed(futs):
                    i_done, r_done = fut.result()
                    results_by_idx[i_done] = r_done

        switched_profile = guard.switched_profile
        restored_profile_ok = guard.restored_profile_ok if guard.switched_profile else True
        cvec_modified = guard.cvec_modified
        restored_cvec_ok = guard.restored_cvec_ok if guard.cvec_modified else True
    else:
        for r in results_by_idx.values():
            if not used_profile and r.get("teacher_profile"):
                used_profile = str(r["teacher_profile"])
            if not used_model_id and r.get("teacher_model"):
                used_model_id = str(r["teacher_model"])
        used_profile = used_profile or teacher_profile

    results = [results_by_idx[i] for i in range(len(topics)) if i in results_by_idx]

    # Guard __exit__ has now unconditionally restored profile & CVec!
    ok_items = [r for r in results if r.get("ok")]
    blocked_items = [r for r in results if not r.get("ok")]
    if not ok_items:
        raise RuntimeError(f"All {len(results)} batch topics failed CJK/extraction gates: {blocked_items}")

    all_chunks: list[dict[str, Any]] = []
    all_keywords: list[str] = []
    seen_kw_lower: set[str] = set()
    all_seeds: list[dict[str, Any]] = []
    contrastive_pairs: list[dict[str, str]] = []
    md_sections: list[str] = [f"# {redact_zero_pii(display_name)}\n"]

    for item in ok_items:
        pl: VaultExtractionPayload = item["payload"]
        topic_kw_added = 0
        for ch in pl.knowledge_chunks:
            all_chunks.append(
                {
                    "topic_slug": pl.topic_slug,
                    "topic_title": pl.topic_title,
                    "heading": ch.heading,
                    "keywords": list(ch.keywords),
                    "body_facts": ch.body_facts,
                }
            )
            for kw in ch.keywords:
                k_clean = str(kw).strip()
                k_low = k_clean.lower()
                if k_clean and k_low not in seen_kw_lower and topic_kw_added < 10:
                    seen_kw_lower.add(k_low)
                    all_keywords.append(k_clean)
                    topic_kw_added += 1
            md_sections.append(
                f"## {pl.topic_title}: {ch.heading}\n\n"
                f"Keywords: {', '.join(ch.keywords)}\n\n"
                f"{ch.body_facts}\n"
            )
        for ex in item.get("seed_examples") or []:
            all_seeds.append(ex)
            contrastive_pairs.append(
                {
                    "prompt": ex["user"],
                    "positive": ex["assistant_target"],
                    "negative": ex["assistant_neutral_contrast"],
                }
            )
        if not item.get("seed_examples") and pl.answer_points:
            ans = " ".join(pl.answer_points)
            all_seeds.append(
                {
                    "user": redact_zero_pii(item["topic"]),
                    "verified_facts": list(pl.answer_points[:2]),
                    "assistant_target": ans,
                    "assistant_neutral_contrast": ans,
                }
            )

    aimod_report: dict[str, Any] | None = None
    if out_aimod:
        out_dir = Path(out_aimod).resolve()
        if out_dir.exists():
            shutil.rmtree(out_dir)
        manifest_keywords = all_keywords[:512] or [sanitize_topic_slug(mod_id.split(".")[-1])]
        with tempfile.TemporaryDirectory(prefix="ek_arch_forge_") as td:
            md_file = Path(td) / f"{sanitize_topic_slug(mod_id.split('.')[-1])}.md"
            md_file.write_text("\n".join(md_sections), encoding="utf-8")
            comp = compile_aimod_fast(
                input_paths=[md_file],
                out_mod_dir=out_dir,
                mod_id=mod_id,
                display_name=redact_zero_pii(display_name),
                override_mode="blend",
                keywords=manifest_keywords,
            )
        _finalize_sqlite_delete_journal(out_dir / "memory" / "docs.db")
        # Enrich manifest provenance strictly zero-PII
        man_p = out_dir / "manifest.json"
        if man_p.is_file():
            man = json.loads(man_p.read_text(encoding="utf-8"))
            man["slot_role"] = slot_role if slot_role in ("base_lang", "domain", "none") else "domain"
            man["batch_forge_provenance"] = {
                "factory": "forge_aimod_via_architecture",
                "endpoint": redact_zero_pii(endpoints.api_base),
                "teacher_profile": used_profile,
                "teacher_model": redact_zero_pii(used_model_id),
                "ja_correction": ja_correction,
                "cvec_mode": cvec_mode,
                "slot_role": slot_role,
                "topics_count": len(ok_items),
                "chunks_count": len(all_chunks),
                "created_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            }
            man_txt = redact_zero_pii(json.dumps(man, indent=2, ensure_ascii=False)) + "\n"
            assert not _RFC1918_RE.search(man_txt), "Private LAN IP leaked into manifest.json!"
            assert audit_cjk_purity(man_txt, target_lang=target_lang).clean, "Simplified-CN leaked into manifest.json!"
            man_p.write_text(man_txt, encoding="utf-8")

        AimodLoader.verify_pure_data_safety(out_dir)
        sec = verify_studio_pure_data_strict(out_dir)
        aimod_report = {
            "out_aimod": redact_zero_pii(str(out_dir)),
            "mod_id": mod_id,
            "pure_data_verified": bool(sec["pure_data_ok"]),
            "file_count": sec["file_count"],
            "manifest_keyword_count": len(manifest_keywords),
            "compile_report": dict(comp.__dict__),
        }

    recipe_report: dict[str, Any] | None = None
    if out_recipe:
        rec_p = Path(out_recipe).resolve()
        rec_p.parent.mkdir(parents=True, exist_ok=True)
        recipe_obj = {
            "mod_id": mod_id,
            "version": "1.0.0",
            "display_name": redact_zero_pii(display_name),
            "description": f"Batch-distilled pure-data recipe ({len(all_chunks)} chunks, {len(all_seeds)} seeds).",
            "slot_role": slot_role if slot_role in ("base_lang", "domain", "none") else "domain",
            "override_mode": "blend",
            "activation": {
                "keywords": all_keywords[:512] or [sanitize_topic_slug(mod_id.split(".")[-1])],
                "min_cosine_sim": 0.25,
            },
            "voice_guidelines": {
                "style_name": redact_zero_pii(display_name),
                "compact_header": "正確な技術事実を簡潔な日本語で回答する。",
                "rules": [
                    "簡体字中国語を一切混入させない。",
                    "数値・16進数・識別子を1文字も改変せず保持する。",
                ],
                "opening_anchors": [],
                "closing_anchors": [],
            },
            "seed_examples": all_seeds,
            "knowledge_chunks": all_chunks,
            "contrastive_pairs": contrastive_pairs,
            "provenance": {
                "factory": "forge_aimod_via_architecture",
                "endpoint": redact_zero_pii(endpoints.api_base),
                "teacher_profile": used_profile,
                "teacher_model": redact_zero_pii(used_model_id),
                "ja_correction": ja_correction,
                "cvec_mode": cvec_mode,
            },
        }
        rec_txt = redact_zero_pii(json.dumps(recipe_obj, indent=2, ensure_ascii=False)) + "\n"
        assert not _RFC1918_RE.search(rec_txt), "Private LAN IP leaked into recipe JSON!"
        assert audit_cjk_purity(rec_txt, target_lang=target_lang).clean, "Simplified-CN leaked into recipe JSON!"
        rec_p.write_text(rec_txt, encoding="utf-8")
        recipe_report = {
            "out_recipe": redact_zero_pii(str(rec_p)),
            "seed_count": len(all_seeds),
            "chunk_count": len(all_chunks),
            "contrastive_count": len(contrastive_pairs),
        }

    return redact_object_zero_pii(
        {
            "status": "ok",
            "endpoints": endpoints.redacted_summary(),
            "teacher_profile_requested": teacher_profile,
            "teacher_profile_used": used_profile,
            "teacher_model": used_model_id,
            "switched_profile": switched_profile,
            "restored_profile_ok": restored_profile_ok,
            "cvec_modified": cvec_modified,
            "restored_cvec_ok": restored_cvec_ok,
            "ja_correction": ja_correction,
            "cvec_mode": cvec_mode,
            "topics_total": len(topics),
            "topics_resumed_from_checkpoint": resumed_count,
            "topics_extracted_fresh": len(pending_entries),
            "topics_succeeded": len(ok_items),
            "topics_blocked": len(blocked_items),
            "chunks_extracted": len(all_chunks),
            "seeds_extracted": len(all_seeds),
            "retries_total": sum(int(r.get("retries", 0)) for r in results),
            "checkpoint_jsonl": redact_zero_pii(str(ckpt_path)) if ckpt_path else None,
            "aimod": aimod_report,
            "recipe": recipe_report,
            "elapsed_s": round(time.perf_counter() - t_all, 2),
        }
    )


def expand_recipe_seeds_via_architecture(
    recipe: Mapping[str, Any],
    *,
    expand_count: int = 48,
    architecture_url: str = "",
    cockpit_url: str = "",
    teacher_profile: str = "current",
    auto_switch_profile: bool = False,
    ja_correction: str = "auto",
    cvec_mode: str = "auto",
    cvec_scale: float | None = None,
    concurrency: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Helper invoked by `mod_studio.py --teacher-backend architecture-lan`."""
    endpoints = resolve_architecture_endpoints(architecture_url=architecture_url, cockpit_url=cockpit_url)
    slot_role = str(recipe.get("slot_role") or "domain")
    mod_id = str(recipe.get("mod_id") or "user.studio.mod")
    display_name = str(recipe.get("display_name") or mod_id)
    seeds = list(recipe.get("seed_examples") or [])
    need = max(1, min(16, (max(1, expand_count - len(seeds)) + 1) // 2))
    topics = [
        {
            "topic": f"{display_name}: {seeds[i % len(seeds)]['user'] if seeds else mod_id} (variation #{i+1})",
            "context": "; ".join(str(r) for r in ((recipe.get("voice_guidelines") or {}).get("rules") or [])[:3]),
        }
        for i in range(need)
    ]
    out_rows: list[dict[str, Any]] = []
    with ArchitectureSessionGuard(
        endpoints,
        teacher_profile=teacher_profile,
        auto_switch_profile=auto_switch_profile,
        ja_correction=ja_correction,
        cvec_mode=cvec_mode,
        cvec_scale=cvec_scale,
        slot_role=slot_role,
    ) as guard:
        with ThreadPoolExecutor(max_workers=max(1, min(4, int(concurrency)))) as ex:
            futs = [
                ex.submit(
                    _extract_single_topic_clean,
                    endpoints,
                    topic_entry=tp,
                    model_id=guard.active_model_id,
                    target_lang="ja",
                    ja_correction=ja_correction,
                    cvec_mode=cvec_mode,
                    cvec_scale=cvec_scale,
                    slot_role=slot_role,
                )
                for tp in topics
            ]
            for fut in as_completed(futs):
                r = fut.result()
                if r.get("ok"):
                    for ex_row in r.get("seed_examples") or []:
                        out_rows.append(ex_row)
    meta = {
        "teacher_backend": "architecture-lan",
        "teacher_profile_used": guard.active_profile,
        "teacher_model": redact_zero_pii(guard.active_model_id),
        "switched_profile": guard.switched_profile,
        "restored_profile_ok": guard.restored_profile_ok if guard.switched_profile else True,
        "ja_correction": ja_correction,
        "cvec_mode": cvec_mode,
        "generated_pairs": len(out_rows),
    }
    return out_rows, meta


# ==============================================================================
# Deterministic Loopback Self-Check (< 5 s, 0 LAN dependency)
# ==============================================================================
def run_self_check() -> dict[str, Any]:
    """Verify profile guard, X->F->X switch/restore on success & exception, CJK retry, CVec, and `.aimod` recall."""
    t0 = time.perf_counter()
    state_lock = threading.Lock()
    mock_state: dict[str, Any] = {
        "active_profile": "x",
        "model_by_profile": {"x": "architec-3.8-fn-ud-iq4-xs", "f": "architec-q4-qwen4-35b-a3b"},
        "cvec_enabled": False,
        "cvec_scale": 0.0,
        "lang_guard": "off",
        "switch_history": [],
        "cvec_history": [],
        "chat_requests": [],
        "inject_cn_once": True,
    }

    class _ReuseHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    class _MockArchHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def _send(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            with state_lock:
                prof = mock_state["active_profile"]
                mid = mock_state["model_by_profile"][prof]
                cv_en = mock_state["cvec_enabled"]
                cv_sc = mock_state["cvec_scale"]
            if self.path == "/health":
                self._send(200, {"status": "ok", "loaded": True})
                return
            if self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": mid, "object": "model"}]})
                return
            if self.path == "/v1/internal/cvec":
                self._send(200, {"cvec_enabled": cv_en, "enabled": cv_en, "cvec_scale": cv_sc, "scale": cv_sc})
                return
            self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            if self.path == "/v1/internal/cvec":
                with state_lock:
                    mock_state["cvec_enabled"] = bool(body.get("cvec_enabled", body.get("enabled", False)))
                    mock_state["cvec_scale"] = float(body.get("cvec_scale", body.get("scale", 0.0)))
                    mock_state["cvec_history"].append((mock_state["cvec_enabled"], mock_state["cvec_scale"]))
                self._send(200, {"ok": True, "cvec_enabled": mock_state["cvec_enabled"], "cvec_scale": mock_state["cvec_scale"]})
                return
            if self.path == "/v1/chat/completions":
                with state_lock:
                    mock_state["chat_requests"].append(
                        {
                            "profile": mock_state["active_profile"],
                            "model": body.get("model"),
                            "lang_guard": body.get("lang_guard"),
                            "cvec_enabled": body.get("cvec_enabled"),
                            "cvec_scale": body.get("cvec_scale"),
                        }
                    )
                    do_taint = bool(mock_state["inject_cn_once"])
                    if do_taint:
                        mock_state["inject_cn_once"] = False

                if do_taint:
                    # Emit Simplified-CN strictly via \uXXXX escapes (zero raw CN literals in source!)
                    tainted = {
                        "topic_slug": "nvme_mmap_zero_copy",
                        "topic_title": "NVMe mmap \u7f13\u5b58\u96f6\u62f7\u8d1d",
                        "answer_points": ["\u8fd9\u4e2a\u5185\u5b58\u7ebf\u7a0b\u4f7f\u7528 --no-repack \u4e0e 0x2000 \u5bf9\u9f50\u3002"],
                        "knowledge_chunks": [
                            {
                                "heading": "--no-repack \u673a\u5236",
                                "keywords": ["mmap", "no-repack", "0x2000"],
                                "body_facts": "\u8fd9\u4e2a\u673a\u5236\u907f\u514d 30.5 GB \u5806\u91cd\u6392\u3002",
                            }
                        ],
                    }
                    content = json.dumps(tainted, ensure_ascii=False)
                else:
                    clean_obj = {
                        "topic_slug": "nvme_mmap_zero_copy",
                        "topic_title": "NVMe SSD mmap ゼロコピー最適化",
                        "answer_points": [
                            "--no-repack 指定により 30.5 GB 重みの起動時ヒープ再配置を回避し 0x2000 ページ境界で遅延読込します。",
                            "hybrid_cmoe では共有密層のみ Arc 140V Vulkan で実行し、疎 MoE エキスパートは CPU mmap に留めます。",
                        ],
                        "knowledge_chunks": [
                            {
                                "heading": "--no-repack によるゼロコピー遅延 mmap",
                                "keywords": ["mmap", "no-repack", "NVMe", "0x2000", "30.5GB", "ゼロコピー"],
                                "body_facts": "llama.cpp b13023 では --no-repack を併用することで 30.5 GB GGUF の起動時再パッキングを完全に抑止し、0x2000 境界の必要ページのみ読み込む。",
                            },
                            {
                                "heading": "hybrid_cmoe と動的 Working Set 上限",
                                "keywords": ["hybrid_cmoe", "cpu-moe", "Arc140V", "WorkingSet", "20480MB"],
                                "body_facts": "-ngl 99 --cpu-moe -fa on により共有密層を iGPU 実行しつつ MoE 層を CPU mmap に維持し、非ゲーム時は最大 20480 MB まで動的許容する。",
                            },
                        ],
                        "seed_examples": [
                            {
                                "user": "llama-server で --no-repack を使う効果は？",
                                "verified_facts": ["30.5 GB GGUF の起動時ヒープ再配置を回避", "0x2000 ページ境界"],
                                "assistant_target": "--no-repack を指定すると 30.5 GB GGUF の起動時ヒープ再配置を防ぎ、0x2000 ページ境界で遅延 mmap 読込できます。",
                                "assistant_neutral_contrast": "--no-repack は 30.5 GB GGUF の起動時再配置を回避し 0x2000 境界で遅延読込します。",
                            }
                        ],
                    }
                    content = json.dumps(clean_obj, ensure_ascii=False)
                self._send(
                    200,
                    {
                        "id": "chatcmpl-mock-arch",
                        "object": "chat.completion",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}}],
                    },
                )
                return
            self._send(404, {"error": "not_found"})

    class _MockCockpitHandler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:
            return

        def _send(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path in ("/api/state", "/api/status"):
                with state_lock:
                    self._send(
                        200,
                        {
                            "runtime_options": {
                                "active_profile": mock_state["active_profile"],
                                "default_profile": "x",
                                "profiles": [{"id": "x", "label": "3.8-FN"}, {"id": "f", "label": "Qwen4-35B-A3B"}],
                                "saved_override": {
                                    "lang_guard": mock_state["lang_guard"],
                                    "cvec_enabled": mock_state["cvec_enabled"],
                                    "cvec_scale": mock_state["cvec_scale"],
                                },
                            }
                        },
                    )
                return
            self._send(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.headers.get("X-Cockpit-Control") != "1":
                self._send(403, {"error": "forbidden: missing X-Cockpit-Control header"})
                return
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln > 0 else {}
            if self.path == "/api/profile/switch":
                with state_lock:
                    new_p = str(body.get("profile") or "x").lower()
                    mock_state["active_profile"] = new_p
                    if "lang_guard" in body:
                        mock_state["lang_guard"] = str(body["lang_guard"])
                    if "cvec_enabled" in body:
                        mock_state["cvec_enabled"] = bool(body["cvec_enabled"])
                        if not mock_state["cvec_enabled"]:
                            mock_state["cvec_scale"] = 0.0
                    if "cvec_scale" in body:
                        mock_state["cvec_scale"] = float(body["cvec_scale"])
                    mock_state["switch_history"].append(new_p)
                self._send(200, {"ok": True, "profile": new_p})
                return
            self._send(404, {"error": "not_found"})

    arch_srv = _ReuseHTTPServer(("127.0.0.1", 0), _MockArchHandler)
    cock_srv = _ReuseHTTPServer(("127.0.0.1", 0), _MockCockpitHandler)
    arch_port = int(arch_srv.server_address[1])
    cock_port = int(cock_srv.server_address[1])
    t_a = threading.Thread(target=arch_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t_c = threading.Thread(target=cock_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t_a.start()
    t_c.start()

    try:
        ep = resolve_architecture_endpoints(
            architecture_url=f"http://127.0.0.1:{arch_port}",
            cockpit_url=f"http://127.0.0.1:{cock_port}",
        )

        # 1. Profile guard: requesting qwen4_f while Desktop runs X (3.8-FN) WITHOUT --auto-switch-profile MUST abort
        guard_aborted = False
        try:
            with ArchitectureSessionGuard(ep, teacher_profile="qwen4_f", auto_switch_profile=False):
                pass
        except RuntimeError as exc:
            guard_aborted = "Profile Guard" in str(exc) and "--auto-switch-profile" in str(exc)
        assert guard_aborted, "Profile guard failed to block qwen4_f on X without --auto-switch-profile!"
        assert len(mock_state["chat_requests"]) == 0

        # 2. Auto switch X -> F -> X + CJK purity retry + CVec auto + .aimod & recipe verification
        with tempfile.TemporaryDirectory(prefix="ek_arch_sc_") as td:
            td_p = Path(td)
            out_mod = td_p / "vault_nvme_mmap.aimod"
            out_rec = td_p / "nvme_mmap_recipe.json"
            rep = forge_aimod_batch(
                endpoints=ep,
                topics=[{"topic": "NVMe SSD mmap --no-repack optimization", "context": "llama.cpp b13023"}],
                mod_id="user.batch.nvme_mmap_opt",
                display_name="NVMe mmap 最適化ガイド",
                out_aimod=out_mod,
                out_recipe=out_rec,
                teacher_profile="qwen4_f",
                auto_switch_profile=True,
                ja_correction="auto",
                cvec_mode="auto",
                slot_role="domain",
                concurrency=2,
            )
            assert rep["switched_profile"] is True and rep["restored_profile_ok"] is True
            assert mock_state["active_profile"] == "x", f"Expected restore to 'x', got {mock_state['active_profile']}"
            assert mock_state["switch_history"] == ["f", "x"], f"Unexpected switch_history={mock_state['switch_history']}"
            assert rep["retries_total"] == 1, "Expected 1 CJK purity retry on tainted first response"
            assert rep["aimod"]["pure_data_verified"] is True
            assert out_mod.is_dir() and out_rec.is_file()
            # Domain slot_role under cvec_mode="auto" MUST send cvec_enabled=False
            assert all(r["cvec_enabled"] is False for r in mock_state["chat_requests"])
            # Live L2 retrieval hit on forged .aimod
            db = SlimHybridDB(out_mod / "memory" / "docs.db", readonly=True)
            try:
                hits = db.search_hybrid("no-repack 0x2000 hybrid_cmoe", top_k=3)
                assert len(hits) >= 1 and any(
                    ("0x2000" in h.content or "no-repack" in h.content or "hybrid_cmoe" in h.content)
                    for h in hits
                )
            finally:
                db.close()

            # 3. Simulated mid-batch exception MUST still restore X profile & CVec in finally:
            mock_state["switch_history"].clear()
            mock_state["cvec_history"].clear()
            mock_state["cvec_enabled"] = False
            mock_state["cvec_scale"] = 0.0
            caught_sim_err = False
            try:
                with ArchitectureSessionGuard(
                    ep,
                    teacher_profile="qwen4_f",
                    auto_switch_profile=True,
                    cvec_mode="creative",
                    cvec_scale=0.85,
                    slot_role="base_lang",
                ) as g_exc:
                    assert mock_state["active_profile"] == "f"
                    assert mock_state["cvec_enabled"] is True and abs(mock_state["cvec_scale"] - 0.85) < 1e-6
                    raise RuntimeError("simulated_mid_batch_crash")
            except RuntimeError as exc:
                caught_sim_err = "simulated_mid_batch_crash" in str(exc)
            assert caught_sim_err
            assert mock_state["active_profile"] == "x", "finally: failed to restore profile X on exception!"
            assert mock_state["cvec_enabled"] is False and mock_state["cvec_scale"] == 0.0, "finally: failed to restore CVec!"
            assert mock_state["switch_history"] == ["f", "x"]

            # 4. Dynamic cvec_mode="auto" check for base_lang vs domain + zero-PII redaction check
            assert resolve_request_cvec(cvec_mode="auto", cvec_scale=None, slot_role="domain") == (False, 0.0)
            assert resolve_request_cvec(cvec_mode="auto", cvec_scale=None, slot_role="base_lang") == (True, 1.0)
            sample_lan_ip = ".".join(("192", "168", "10", "20"))
            assert "<PRIVATE_LAN_HOST>" in redact_zero_pii(f"http://{sample_lan_ip}:8080/v1")
            assert "%USERPROFILE%" in redact_zero_pii("C:\\" + "Users\\" + "SampleUser\\docs\\a.txt")

            # 5. Stage-25 Track 25-A: URLError / ConnectionError resilience in probe_architecture_server()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed_s:
                closed_s.bind(("127.0.0.1", 0))
                dead_port = int(closed_s.getsockname()[1])
            dead_ep = resolve_architecture_endpoints(
                architecture_url=f"http://127.0.0.1:{dead_port}",
                cockpit_url=f"http://127.0.0.1:{dead_port}",
            )
            dead_probe = probe_architecture_server(dead_ep, timeout_sec=0.5)
            assert dead_probe["health_ok"] is False
            assert dead_probe["health_code"] == 0
            assert bool(dead_probe.get("probe_error")), "Expected non-empty redacted probe_error on dead port"
            assert not _RFC1918_RE.search(dead_probe["probe_error"])

            # 6. Stage-25 Track 25-A: Resumable --checkpoint-jsonl idempotency (0 duplicate HTTP calls)
            ckpt_file = td_p / "resume_ckpt.jsonl"
            mock_state["chat_requests"].clear()
            mock_state["inject_cn_once"] = False
            mock_state["switch_history"].clear()
            two_topics = [
                {"topic": "NVMe SSD mmap --no-repack optimization", "context": "llama.cpp b13023"},
                {"topic": "Win32 SetProcessWorkingSetSizeEx HARDWS_MAX", "context": "Windows memory cap"},
            ]
            rep_run1 = forge_aimod_batch(
                endpoints=ep,
                topics=two_topics,
                mod_id="user.batch.ckpt_resume_test",
                display_name="Checkpoint Resume Test",
                out_aimod=td_p / "ckpt_mod_1.aimod",
                checkpoint_jsonl=ckpt_file,
                teacher_profile="current",
                ja_correction="auto",
                cvec_mode="off",
                slot_role="domain",
                concurrency=2,
            )
            calls_after_run1 = len(mock_state["chat_requests"])
            assert calls_after_run1 == 2, f"Expected 2 fresh calls in run1, got {calls_after_run1}"
            assert rep_run1["topics_resumed_from_checkpoint"] == 0
            assert rep_run1["topics_extracted_fresh"] == 2
            assert ckpt_file.is_file() and len(ckpt_file.read_text(encoding="utf-8").splitlines()) == 2

            # Second run with identical checkpoint MUST make 0 additional HTTP calls!
            rep_run2 = forge_aimod_batch(
                endpoints=ep,
                topics=two_topics,
                mod_id="user.batch.ckpt_resume_test",
                display_name="Checkpoint Resume Test",
                out_aimod=td_p / "ckpt_mod_2.aimod",
                checkpoint_jsonl=ckpt_file,
                teacher_profile="current",
                ja_correction="auto",
                cvec_mode="off",
                slot_role="domain",
                concurrency=2,
            )
            calls_after_run2 = len(mock_state["chat_requests"])
            assert calls_after_run2 == calls_after_run1, (
                f"Expected 0 duplicate HTTP calls on checkpoint resume, got +{calls_after_run2 - calls_after_run1}"
            )
            assert rep_run2["topics_resumed_from_checkpoint"] == 2
            assert rep_run2["topics_extracted_fresh"] == 0
            assert rep_run2["aimod"]["pure_data_verified"] is True
    finally:
        arch_srv.shutdown()
        cock_srv.shutdown()
        arch_srv.server_close()
        cock_srv.server_close()

    return {
        "status": "pass",
        "profile_guard_ok": True,
        "switch_restore_success_ok": True,
        "switch_restore_exception_ok": True,
        "cjk_retry_purification_ok": True,
        "cvec_toggle_and_restore_ok": True,
        "forged_aimod_l2_hit_ok": True,
        "probe_urlerror_resilience_ok": True,
        "checkpoint_resume_idempotent_ok": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_stdio()
    ap = argparse.ArgumentParser(
        description=(
            "v0.8.0 Batch Knowledge Extractor & .aimod Forging Pipeline "
            "(works with any OpenAI-compatible /v1 server via --teacher-profile current, "
            "plus optional Desktop ArcHitecture profile switching & ControlVector support)"
        )
    )
    ap.add_argument("--self-check", action="store_true", help="Run deterministic loopback self-check (< 5 s)")
    ap.add_argument(
        "--architecture-url",
        default="",
        help="Any OpenAI-compatible /v1 base or chat URL (e.g. http://127.0.0.1:8080/v1, llama-server, vLLM, LM Studio, or Desktop ArcHitecture :8080)",
    )
    ap.add_argument("--cockpit-url", default="", help="Optional ArcHitecture sibling Cockpit :8091 URL (auto-derived when --auto-switch-profile is used)")
    ap.add_argument(
        "--teacher-profile",
        choices=["current", "qwen3_8_fn", "qwen4_f"],
        default="current",
        help="Teacher profile mode: 'current' (default, works with any OpenAI-compatible /v1 endpoint) or ArcHitecture profile 'qwen3_8_fn'/'qwen4_f'",
    )
    ap.add_argument("--auto-switch-profile", action="store_true", help="Switch Cockpit profile and restore in finally:")
    ap.add_argument("--ja-correction", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--cvec-mode", choices=["auto", "off", "creative", "custom"], default="auto")
    ap.add_argument("--cvec-scale", type=float, default=None)
    ap.add_argument("--slot-role", choices=["domain", "base_lang", "none"], default="domain")
    ap.add_argument("--topics-file", default="", help="Topics input file (JSON/MD/TXT/YAML list)")
    ap.add_argument("--seed-query", default="", help="Seed query to expand into batch topics")
    ap.add_argument("--expand-count", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=2, help="Parallel slots (1..4)")
    ap.add_argument("--mod-id", default="user.batch.forged_pack")
    ap.add_argument("--display-name", default="Batch Forged Knowledge Pack")
    ap.add_argument("--out-aimod", default="", help="Output pure-data .aimod directory")
    ap.add_argument("--out-recipe", default="", help="Output zero-PII Mod Studio recipe JSON path")
    ap.add_argument("--checkpoint-jsonl", default="", help="Resumable per-topic JSONL checkpoint file path")
    ap.add_argument("--target-lang", default="ja")
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.self_check:
        res = run_self_check()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    endpoints = resolve_architecture_endpoints(
        architecture_url=args.architecture_url,
        cockpit_url=args.cockpit_url,
    )
    topics = load_topics_input(
        topics_file=args.topics_file or None,
        seed_query=args.seed_query,
        expand_count=args.expand_count,
    )
    rep = forge_aimod_batch(
        endpoints=endpoints,
        topics=topics,
        mod_id=args.mod_id,
        display_name=args.display_name,
        out_aimod=args.out_aimod or None,
        out_recipe=args.out_recipe or None,
        checkpoint_jsonl=args.checkpoint_jsonl or None,
        teacher_profile=args.teacher_profile,
        auto_switch_profile=bool(args.auto_switch_profile),
        ja_correction=args.ja_correction,
        cvec_mode=args.cvec_mode,
        cvec_scale=args.cvec_scale,
        slot_role=args.slot_role,
        target_lang=args.target_lang,
        concurrency=args.concurrency,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
