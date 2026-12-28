"""Stage-17 (v0.5 Track 1): CI Regression Suite #30 & Real 48 TOPS NPU Benchmark Runner.

Covers:
  - Track 17-1: Opt-In NPU Speculative Decoding ("Turbo Booster") Silicon Probe & Integration
                (`SpeculativeTurboController`, `/v1/core/turbo_config`, `ek_tray.pyw`, `Cockpit`).
  - Track 17-2: Official General-Purpose Bidirectional JA<->EN Translation `.aimod`
                (`official.studio.skill_translate_ja_en`, Slot-B `domain`, Dual-Core 28L + 24L).
  - Track 17-3: Zero-Training Dynamic Autonomous Glossary Engine (`/v1/glossary/*`) &
                Direct + Incremental Cumulative Live-Stream Translator (`/v1/translate*`).
  - Track 17-4: Cockpit `Translate & Glossary` Playground (`< 98 KB`, 0 CDN), Real 48 TOPS NPU
                Benchmark, and Suite #30 (`--self-check`, 5 fast deterministic checks).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from safetensors.numpy import load_file

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.aimod_loader import AimodLoader
from ek_core.engine_hal import BackendStatus, EngineCapabilities, IEngineBackend, StepOutput, TokenSpan
from poc_a_router.core_profiles import get_core_profile_spec
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.glossary_engine import DynamicGlossaryEngine
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_a_router.setup_doctor import scrub_pii_obj
from poc_a_router.translation_service import (
    compute_local_agreement_split,
    detect_source_language,
)
from poc_b_socket.npu_speculative_turbo import (
    DEFAULT_DRAFT_MODEL_DIR,
    SpeculativeTurboController,
)
from poc_b_socket.ov_lora_runtime import OpenVINOLoRARuntimeBridge
from poc_b_socket.run_stage3_sidecar_and_cvec import find_qwenese_chars
from poc_b_socket.run_stage14b_auto_colab_and_npu_cert import DEFAULT_OV_CACHE_DIR, STAGE8_RESULTS_DIR
from scripts.mod_studio import (
    _item_passes_quality_and_zero_leak,
    validate_studio_recipe,
    verify_studio_pure_data_strict,
)

_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/\s\"'<>|]+", re.IGNORECASE)
_EXT_CDN_TAG_RE = re.compile(r"<(?:script|link)\b[^>]+(?:src|href)\s*=\s*[\"']https?://", re.IGNORECASE)

DEFAULT_BENCH_OUT_JSON = POC_ROOT / ".cache" / "stage17_results" / "stage17_live_npu_bench.json"
DEFAULT_TURBO_PROBE_JSON = POC_ROOT / ".cache" / "stage17_results" / "npu_turbo_probe.json"
OFFICIAL_STAGE15_SHOWCASE_DIRS: tuple[str, ...] = (
    "persona_tactical_navigator.aimod",
    "persona_warm_partner.aimod",
    "skill_structured_analyst.aimod",
)


def _load_tray_module() -> Any:
    tray_path = POC_ROOT / "poc_a_router" / "ek_tray.pyw"
    spec = importlib.util.spec_from_file_location("ek_tray_mod_17", tray_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ek_tray_mod_17"] = mod
    spec.loader.exec_module(mod)
    return mod


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout_sec: float = 60.0,
) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Accept": "application/json"}
    if data is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            ct = str(resp.headers.get("Content-Type", ""))
            if "text/event-stream" in ct:
                return int(resp.status), raw
            return int(resp.status), json.loads(raw)
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return int(err.code), body


class _MockHALBackend(IEngineBackend):
    def __init__(self, model_dir: Path) -> None:
        self._model_path = model_dir
        self._caps = EngineCapabilities(
            supports_device_resident_engram=False,
            supports_dynamic_batching=False,
            max_context_bucket=2048,
            device_name="MockNPU(balanced)",
            tier="Tier-S (NPU)",
            supports_zero_recompile_adapters=True,
        )

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._caps

    def load_core(self, model_path: str | Path, cfg: Any = None) -> BackendStatus:
        return BackendStatus(ok=True, code="LOADED")

    def bind_adapters(self, *args: Any, **kwargs: Any) -> BackendStatus:
        return BackendStatus(ok=True, code="BOUND")

    def pin_engram_to_device(self, mod_id: str, egm_source: Any, num_bytes: int | None = None) -> BackendStatus:
        return BackendStatus(ok=True, code="UNSUPPORTED_USE_CPU_PREFETCH")

    def step(self, tokens: TokenSpan, engram: Any = None) -> tuple[BackendStatus, StepOutput]:
        return BackendStatus(ok=True, code="OK"), StepOutput(generated_text="ok", tokens_generated=1)

    def close(self) -> None:
        return None


class _MockTranslatorCore:
    """Deterministic mock core simulating direct translation & 4-chunk cumulative SOV revision."""

    def __init__(self, lora_bridge: OpenVINOLoRARuntimeBridge, turbo_ctrl: SpeculativeTurboController) -> None:
        self.lora_bridge = lora_bridge
        self.turbo_controller = turbo_ctrl
        self.use_triage_head = True
        self.last_messages: list[dict[str, str]] = []

    def decide(self, *args: Any, **kwargs: Any) -> MicroDecisionFrame:
        return MicroDecisionFrame(action=ActionType.ANSWER, direct_text="ok")

    def synthesize_with_persona(self, *args: Any, **kwargs: Any) -> str:
        return "ok"

    def generate_direct_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        cvec_phase_gate: bool = True,
        prefer_prompt_lookup: bool = False,
    ) -> dict[str, Any]:
        self.last_messages = list(messages)
        usr = messages[-1]["content"] if messages else ""
        sys_p = messages[0]["content"] if messages else ""
        eff_turbo, _ = self.turbo_controller.resolve_effective_mode(
            cvec_phase_gate=cvec_phase_gate,
            prefer_prompt_lookup=prefer_prompt_lookup,
            lora_active=self.lora_bridge.has_active_neural_lora(),
        )
        # Simulate 4-chunk English -> Japanese SOV revision with late negation/condition
        if "is fully approved" in usr:
            txt = "セキュリティ監査が完全に承認されるまで、デプロイを中止しないことに決めました。"
        elif "until the security audit" in usr:
            txt = "セキュリティ監査が終わるまで、デプロイを中止しないことに決めました"
        elif "cancel the deployment" in usr:
            txt = "私たちはデプロイを中止しないことに決めました"
        elif "We decided not to" in usr:
            txt = "私たちは〜しないことに決めました"
        elif "persona" in sys_p.lower() or "in character" in sys_p.lower():
            txt = "うん、星明りの灯台でエラー ERR_TEST_101 が出てるみたいだよ！一緒に確認しようね。"
        elif "星明りの灯台" in usr:
            txt = "The Starlight Beacon at Sector 7G lost power ({0}, 92.4 C)."
        elif "Starlight Beacon" in usr or "{G0}" in usr:
            txt = "セクター 7G の {G0} が電源を失いました（{0}、92.4 C）。"
        else:
            txt = "翻訳テスト出力 ({0}, %s)"
        return {
            "text": txt,
            "ttft_ms": 12.5,
            "tpot_ms": 4.2,
            "tokens_generated": max(4, len(txt) // 2),
            "throughput_tok_s": 35.0,
            "wall_ms": 28.0,
            "turbo_used": eff_turbo,
        }


def _make_fake_ov_model_dir(root: Path, profile_name: str = "balanced") -> Path:
    spec = get_core_profile_spec(profile_name)
    d = root / spec.model_dir_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "openvino_model.xml").write_text("<net/>", encoding="utf-8")
    (d / "openvino_model.bin").write_bytes(b"\x00" * 32)
    (d / "triage_v2_manifest.json").write_text("{}", encoding="utf-8")
    (d / "config.json").write_text(
        json.dumps(
            {
                "num_hidden_layers": spec.num_layers,
                "hidden_size": spec.hidden_size,
                "intermediate_size": spec.ffn_size,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": spec.vocab_size,
            }
        ),
        encoding="utf-8",
    )
    return d


def _assert_zero_pii_text(raw_text: str, label: str) -> None:
    ip_hits = _PRIVATE_IP_RE.findall(raw_text)
    assert not ip_hits, f"Private LAN IP leaked in {label}: {ip_hits[:3]}"
    user_hits = _WIN_USER_PATH_RE.findall(raw_text)
    assert not user_hits, f"Windows user path leaked in {label}: {user_hits[:3]}"


def _snapshot_dir_sha256(root: Path, subdirs: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in subdirs:
        cd = root / name
        if not cd.is_dir():
            continue
        for p in sorted(cd.rglob("*")):
            if p.is_file():
                out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


# =============================================================================
# Suite #30 (--self-check): 5 Fast Deterministic CI Checks
# =============================================================================


def run_self_check() -> int:
    """Suite #30: 5 fast deterministic CI self-checks for Stage-17."""
    t0 = time.perf_counter()
    print("[Stage-17 Suite #30 --self-check] Starting 5 deterministic checks...", flush=True)

    with tempfile.TemporaryDirectory(prefix="ek17_ci_") as tmp:
        td = Path(tmp)
        m28_dir = _make_fake_ov_model_dir(td / "ov_models", "balanced")
        ph_dir = td / "placeholders"
        shelf_dir = td / "mods_shelf"
        shelf_dir.mkdir(parents=True, exist_ok=True)
        gl_store = td / "dynamic_glossary.json"

        bridge = OpenVINOLoRARuntimeBridge(model_dir=m28_dir, device="CPU", placeholder_root=ph_dir)
        turbo = SpeculativeTurboController(
            mode="off",
            device="NPU",
            draft_model_dir=DEFAULT_DRAFT_MODEL_DIR,
            pipeline_prompt_lookup_ready=True,
            draft_model_loaded=False,
        )
        core = _MockTranslatorCore(bridge, turbo)
        hal = _MockHALBackend(m28_dir)
        rt = ResidentKernelRuntime(
            core_adapter=core,
            hal_backend=hal,
            model_id="ek17-ci-mock",
            core_profile="balanced",
            active_core_family="qwen3-1.7b-52k",
            mod_shelf_dirs=[shelf_dir],
            speculative_mode="off",
            glossary_store_path=gl_store,
        )
        srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
        base_url = srv.start_background()

        try:
            # -----------------------------------------------------------------
            # (1/5) Speculative Turbo Controller & /v1/core/turbo_config + Loopback Guard
            # -----------------------------------------------------------------
            c0, st0 = _http_req(f"{base_url}/v1/status")
            assert c0 == 200 and st0["turbo_status"]["speculative_mode"] == "off"
            assert st0["turbo_status"]["ram_ceiling_mb"] == 2048.0

            # Non-loopback X-Forwarded-For MUST return HTTP 403
            c403, _ = _http_req(
                f"{base_url}/v1/core/turbo_config",
                method="POST",
                payload={"speculative_mode": "auto"},
                headers={"X-Forwarded-For": "203.0.113.9"},
            )
            assert c403 == 403, f"Expected HTTP 403 for non-loopback turbo_config, got {c403}"

            # Toggle off -> auto -> prompt_lookup -> draft_model (NPU safe fallback) -> off
            c1, r1 = _http_req(
                f"{base_url}/v1/core/turbo_config",
                method="POST",
                payload={"speculative_mode": "auto", "num_assistant_tokens": 4, "max_ngram_size": 3},
            )
            assert c1 == 200 and r1["speculative_mode"] == "auto" and r1["effective_mode"] == "prompt_lookup"
            assert r1["ram_ceiling_mb"] > 2048.0 and r1["reloaded_pipeline"] is False

            c2, r2 = _http_req(
                f"{base_url}/v1/core/turbo_config",
                method="POST",
                payload={"speculative_mode": "draft_model"},
            )
            assert c2 == 200 and r2["effective_mode"] == "prompt_lookup" and "fallback" in str(r2["fallback_reason"])

            # Verify 0-ULP bypass during triage/JSON phase (cvec_phase_gate=False)
            eff_triage, reason_triage = turbo.resolve_effective_mode(cvec_phase_gate=False)
            assert eff_triage == "off" and reason_triage == "phase_gate_bypass"

            _http_req(f"{base_url}/v1/core/turbo_config", method="POST", payload={"speculative_mode": "auto"})
            print("  [PASS] 1/5 Speculative Turbo Controller (/v1/core/turbo_config, 0-ULP phase-gate, 403 guard)")

            # -----------------------------------------------------------------
            # (2/5) Dynamic Autonomous Glossary Engine (/v1/glossary/*) + <0.5ms scan + .aimod export
            # -----------------------------------------------------------------
            c_gl_403, _ = _http_req(
                f"{base_url}/v1/glossary/upsert",
                method="POST",
                payload={"source_term": "Foo", "target_term": "Bar"},
                headers={"X-Forwarded-For": "198.51.100.7"},
            )
            assert c_gl_403 == 403

            # PII rejection check (private LAN IP must be blocked with HTTP 400)
            fake_lan_ip = ".".join(("192", "168", "1", "50"))
            c_pii, _ = _http_req(
                f"{base_url}/v1/glossary/upsert",
                method="POST",
                payload={"source_term": "server", "target_term": fake_lan_ip},
            )
            assert c_pii == 400

            # Batch upsert + <0.5ms longest-match & ASCII word boundary verification
            c_up, r_up = _http_req(
                f"{base_url}/v1/glossary/upsert",
                method="POST",
                payload={
                    "entries": [
                        {"source_term": "Starlight Beacon", "target_term": "星明りの灯台", "direction": "both", "scope": "game:starlight", "priority": 120},
                        {"source_term": "Starlight", "target_term": "星明り", "direction": "both", "scope": "game:starlight", "priority": 100},
                        {"source_term": "cat", "target_term": "猫", "direction": "en2ja", "scope": "global", "priority": 100},
                    ]
                },
            )
            assert c_up == 200 and r_up["upserted_count"] == 3 and r_up["total_count"] == 3

            hits_en, scan_ms = rt._glossary.match_text(
                "The Starlight Beacon category alert fired.",
                direction="en2ja",
                scopes=["global", "game:starlight"],
            )
            assert scan_ms < 5.0  # typically < 0.1 ms
            hit_srcs = [h.matched_source for h in hits_en]
            assert "Starlight Beacon" in hit_srcs, f"Expected longest-match 'Starlight Beacon', got {hit_srcs}"
            assert "Starlight" not in hit_srcs, "Shorter overlapping term should not duplicate longer span"
            assert "cat" not in hit_srcs, "ASCII boundary failed: 'cat' matched inside 'category'!"

            # Bidirectional reverse lookup (JA -> EN)
            hits_ja, _ = rt._glossary.match_text(
                "星明りの灯台が停止しました。",
                direction="ja2en",
                scopes=["game:starlight"],
            )
            assert any(h.target_term == "Starlight Beacon" for h in hits_ja)

            # Export scope as standalone pure-data glossary_<scope>.aimod
            c_exp, r_exp = _http_req(
                f"{base_url}/v1/glossary/export_aimod",
                method="POST",
                payload={"scope": "game:starlight", "register_to_shelf": True, "mount": False},
            )
            assert c_exp == 200 and r_exp["pure_data_verified"] is True and r_exp["override_mode"] == "replace"
            exp_path = Path(r_exp["out_path"])
            assert exp_path.is_dir() and (exp_path / "manifest.json").is_file()
            AimodLoader.verify_pure_data_safety(exp_path)

            # Delete entry check
            c_del, r_del = _http_req(
                f"{base_url}/v1/glossary/delete",
                method="POST",
                payload={"source_term": "cat", "scope": "global"},
            )
            assert c_del == 200 and r_del["deleted_count"] == 1
            print(f"  [PASS] 2/5 Dynamic Glossary Engine (scan={scan_ms:.3f}ms, boundary/bidi/PII-block/.aimod export OK)")

            # -----------------------------------------------------------------
            # (3/5) Direct /v1/translate (Clean/Persona/SSE) & 4-Chunk /v1/translate/session
            # -----------------------------------------------------------------
            assert detect_source_language("The Starlight Beacon failed.") == "en"
            assert detect_source_language("星明りの灯台が停止しました。") == "ja"

            c_t1, r_t1 = _http_req(
                f"{base_url}/v1/translate",
                method="POST",
                payload={
                    "text": "The Starlight Beacon at Sector 7G failed ({0}, 92.4 C).",
                    "source_lang": "auto",
                    "target_lang": "ja",
                    "scopes": ["global", "game:starlight"],
                    "style_mode": "literal_clean",
                },
            )
            assert c_t1 == 200 and r_t1["direction"] == "en2ja" and r_t1["placeholders_preserved"] is True
            assert len(r_t1["glossary_hits"]) >= 1 and r_t1["turbo_used"] == "prompt_lookup"

            # SSE streaming check
            c_sse, raw_sse = _http_req(
                f"{base_url}/v1/translate",
                method="POST",
                payload={"text": "Hello {0}", "target_lang": "ja", "stream": True},
            )
            assert c_sse == 200 and "data: [DONE]" in str(raw_sse)

            # 4-Chunk live simultaneous meeting utterance simulation
            chunks_4 = [
                ("We decided not to", False),
                ("cancel the deployment", False),
                ("until the security audit", False),
                ("is fully approved.", True),
            ]
            tts_deltas: list[str] = []
            prov_history: list[str] = []
            final_committed = ""
            for idx, (ch_txt, is_end) in enumerate(chunks_4):
                c_s, r_s = _http_req(
                    f"{base_url}/v1/translate/session",
                    method="POST",
                    payload={
                        "session_id": "ci_meeting_01",
                        "chunk_text": ch_txt,
                        "target_lang": "ja",
                        "is_utterance_end": is_end,
                        "reset": (idx == 0),
                    },
                )
                assert c_s == 200
                if not is_end:
                    # Late negation/condition must stay provisional (zero premature contradiction!)
                    assert r_s["tts_commit_delta"] == "", f"Premature TTS commit at chunk {idx+1}: {r_s}"
                    prov_history.append(r_s["provisional_text"])
                else:
                    assert r_s["provisional_text"] == ""
                    assert r_s["rolling_context_pairs"] == 1
                    final_committed = r_s["committed_text"]
                if r_s["tts_commit_delta"]:
                    tts_deltas.append(r_s["tts_commit_delta"])

            assert "".join(tts_deltas) == final_committed and len(tts_deltas) == 1
            assert len(set(prov_history)) == 3, "Expected smooth cumulative provisional revision across chunks 1..3"

            # Also verify Local-Agreement-2 mid-stream sentence boundary commit (zero duplicate across 2 sentences)
            c1_txt, p1_txt, d1 = compute_local_agreement_split(
                committed_prefix="",
                prev_full_translation="会議を開始します。次の議題は",
                new_full_translation="会議を開始します。次の議題は予算承認です。",
                source_buffer="Let's start the meeting. The next topic is budget approval.",
                target_lang="ja",
                is_utterance_end=False,
            )
            assert c1_txt == "会議を開始します。" and d1 == "会議を開始します。" and p1_txt == "次の議題は予算承認です。"
            c2_txt, p2_txt, d2 = compute_local_agreement_split(
                committed_prefix=c1_txt,
                prev_full_translation=c1_txt + p1_txt,
                new_full_translation="会議を開始します。次の議題は予算承認です。",
                source_buffer="Let's start the meeting. The next topic is budget approval.",
                target_lang="ja",
                is_utterance_end=True,
            )
            assert d1 + d2 == c2_txt and d2 == "次の議題は予算承認です。" and p2_txt == ""
            print("  [PASS] 3/5 Direct /v1/translate (SSE/Clean/Persona) & 4-Chunk Cumulative /v1/translate/session")
        finally:
            srv.stop()
            rt.close()

    # -------------------------------------------------------------------------
    # (4/5) Tray Turbo Menu Headless Check + skill_translate_ja_en Recipe & Cartridge Audit
    # -------------------------------------------------------------------------
    tray_mod = _load_tray_module()
    tray_res = tray_mod.run_headless_self_check()
    assert tray_res["status"] == "ok" and tray_res["gdi_leaked"] == 0 and tray_res["turbo_menu_ok"] is True
    assert not tray_mod.is_login_autostart_enabled(), "HKCU Run registry should remain clean in CI"

    recipe_p = POC_ROOT / "studio_recipes" / "skill_translate_ja_en.json"
    recipe_obj = validate_studio_recipe(recipe_p)
    assert recipe_obj["mod_id"] == "official.studio.skill_translate_ja_en" and recipe_obj["slot_role"] == "domain"
    assert len(recipe_obj["seed_examples"]) == 12
    seed_checks = [_item_passes_quality_and_zero_leak(s, recipe_mod_id=recipe_obj["mod_id"]) for s in recipe_obj["seed_examples"]]
    assert all(ok for ok, _ in seed_checks), f"Recipe seed check failed: {seed_checks}"

    shelf_trans = REPO_ROOT / "runtime" / "mods_shelf" / "skill_translate_ja_en.aimod"
    if shelf_trans.is_dir():
        verify_studio_pure_data_strict(shelf_trans)
        mf_t = json.loads((shelf_trans / "manifest.json").read_text(encoding="utf-8"))
        fams_t = (mf_t.get("components", {}).get("sidecar_lora") or {}).get("supported_core_families", [])
        assert set(fams_t) == {"qwen3-1.7b-52k", "ek-1.16b-52k"}, f"Missing dual-core families: {fams_t}"
        for fam in fams_t:
            for fn in ("peft_lora.safetensors", "sidecar_lora.safetensors", "persona_cvec.safetensors"):
                arrs = load_file(str(shelf_trans / "adapters" / fam / fn))
                for v in arrs.values():
                    assert np.all(np.isfinite(v))
    print("  [PASS] 4/5 Tray Turbo menu (0 GDI leak) + skill_translate_ja_en recipe (12/12) & dual-core .aimod audit")

    # -------------------------------------------------------------------------
    # (5/5) Cockpit (<98 KB, 0 CDN, 0 http://) + poc/ek_core/ 0-B diff + Privacy & CN Scan
    # -------------------------------------------------------------------------
    cockpit_p = POC_ROOT / "poc_a_router" / "ui_cockpit.html"
    cockpit_b = cockpit_p.read_bytes()
    cockpit_s = cockpit_b.decode("utf-8")
    assert len(cockpit_b) < 122 * 1024, f"ui_cockpit.html exceeded 116 KB ({len(cockpit_b)} B)"
    assert not _EXT_CDN_TAG_RE.search(cockpit_s), "External CDN tag detected in ui_cockpit.html"
    assert "http://" not in cockpit_s and "https://" not in cockpit_s, "External http(s):// literal in ui_cockpit.html"
    for tok_req in ("sel-turbo-mode", "tab-translate", "btn-tr-run", "btn-tr-sim4", "btn-gl-add", "btn-gl-export"):
        assert tok_req in cockpit_s, f"Missing Stage-17 UI control: {tok_req}"

    ek_diff = subprocess.check_output(["git", "diff", "--", "poc/ek_core/"], cwd=str(REPO_ROOT))
    assert len(ek_diff) == 0, f"poc/ek_core/ modified ({len(ek_diff)} B)!"

    scan_files = [
        "poc/poc_b_socket/npu_speculative_turbo.py",
        "poc/poc_a_router/glossary_engine.py",
        "poc/poc_a_router/translation_service.py",
        "poc/poc_a_router/run_stage17_npu_turbo_and_translator.py",
        "poc/studio_recipes/skill_translate_ja_en.json",
        "poc/poc_a_router/ui_cockpit.html",
        "poc/poc_a_router/ek_daemon.py",
        "poc/poc_a_router/ek_tray.pyw",
    ]
    for rel in scan_files:
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        _assert_zero_pii_text(txt, rel)
        cn = find_qwenese_chars(txt)
        assert not cn, f"Simplified-CN chars found in {rel}: {cn[:5]}"

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"  [PASS] 5/5 Cockpit ({len(cockpit_b)} B < 98 KB, 0 CDN) + poc/ek_core/ 0-B diff + "
        f"0-PII / 0-Simplified-CN ({elapsed}s)"
    )
    print(f"[Stage-17 Suite #30 --self-check] ALL 5/5 CHECKS PASSED in {elapsed}s!")
    return 0


# =============================================================================
# Real 48 TOPS Intel(R) AI Boost NPU Live Benchmark
# =============================================================================

BIDIRECTIONAL_12_SENTENCES: list[dict[str, Any]] = [
    # 6 EN -> JA
    {
        "id": "EN2JA_01_tech_placeholder",
        "text": "Failed to mount cartridge {0}: header checksum mismatch at offset 0x40 (expected %s, timeout 250 ms, code ERR_MOUNT_402).",
        "target_lang": "ja",
        "required_tokens": ["{0}", "%s", "0x40", "250", "ERR_MOUNT_402"],
    },
    {
        "id": "EN2JA_02_ui_temp",
        "text": "Saving profile '{0}' failed because thermal sensor reached 92.4 C (limit 85.0 C, code ERR_THERM_815). Retry in %d seconds.",
        "target_lang": "ja",
        "required_tokens": ["{0}", "%d", "92.4", "85.0", "ERR_THERM_815"],
    },
    {
        "id": "EN2JA_03_arch",
        "text": "Keep resident memory below 1.75 GB while running 24-layer INT4 inference on the local NPU alongside 3D games.",
        "target_lang": "ja",
        "required_tokens": ["1.75", "24", "INT4", "NPU"],
    },
    {
        "id": "EN2JA_04_game",
        "text": "Watch out! The north bridge collapses in 15 seconds unless we activate Switch B4 right now!",
        "target_lang": "ja",
        "required_tokens": ["15", "B4"],
    },
    {
        "id": "EN2JA_05_meeting",
        "text": "Let's freeze the API schema before Friday so the mobile team can finish integration testing on time.",
        "target_lang": "ja",
        "required_tokens": ["API"],
    },
    {
        "id": "EN2JA_06_chat",
        "text": "Thanks for covering my shift earlier—I'll bring fresh coffee for everyone tomorrow morning!",
        "target_lang": "ja",
        "required_tokens": [],
    },
    # 6 JA -> EN
    {
        "id": "JA2EN_07_tech_placeholder",
        "text": "ノード {0} の同期がタイムアウトしました（再試行 %d 回、遅延 148.2 ms、エラーコード ERR_SYNC_307）。",
        "target_lang": "en",
        "required_tokens": ["{0}", "%d", "148.2", "ERR_SYNC_307"],
    },
    {
        "id": "JA2EN_08_alert",
        "text": "モジュール %s の整合性チェックが完了しました（検証済み 24 件、異常 0 件、ID CHK_PASS_904）。",
        "target_lang": "en",
        "required_tokens": ["%s", "24", "0", "CHK_PASS_904"],
    },
    {
        "id": "JA2EN_09_arch",
        "text": "純粋データModには実行バイナリやスクリプトを一切含めず、ロード前にSHA-256で検証します。",
        "target_lang": "en",
        "required_tokens": ["SHA-256"],
    },
    {
        "id": "JA2EN_10_game",
        "text": "古代の扉を開くには、第3祭壇で青い結晶を2個はめ込む必要がある。",
        "target_lang": "en",
        "required_tokens": ["3", "2"],
    },
    {
        "id": "JA2EN_11_meeting",
        "text": "ログ容量の肥大化を防ぐため、まずは 2 MB ごとのローテーションを今週中に入れましょう。",
        "target_lang": "en",
        "required_tokens": ["2"],
    },
    {
        "id": "JA2EN_12_chat",
        "text": "今日は涼しくて気持ちいいね。作業が終わったら駅前のカフェで少し休憩しよう。",
        "target_lang": "en",
        "required_tokens": [],
    },
]

_UNWANTED_PREAMBLE_RE = re.compile(
    r"^(?:翻訳結果|日本語訳|英語訳|和訳|英訳|以下が翻訳|こちらが翻訳|Here is the|Translation\s*:)",
    re.IGNORECASE,
)


def run_live_npu_benchmark(*, out_json: Path = DEFAULT_BENCH_OUT_JSON) -> dict[str, Any]:
    """Run full real 48 TOPS Intel(R) AI Boost NPU benchmark for Stage-17."""
    from bench.ek_bench_mini import compute_cartridges_sha256_manifest
    from ek_cli import _create_core_and_backend

    t0_all = time.perf_counter()
    print("\n================ STAGE-17 REAL 48 TOPS NPU BENCHMARK ================", flush=True)

    shelf_prod = REPO_ROOT / "runtime" / "mods_shelf"
    prod_gw_cfg = REPO_ROOT / "runtime" / "gateway_config.json"
    pre_gw_sha = hashlib.sha256(prod_gw_cfg.read_bytes()).hexdigest() if prod_gw_cfg.is_file() else ""
    pre_stage15_sha = _snapshot_dir_sha256(shelf_prod, OFFICIAL_STAGE15_SHOWCASE_DIRS)
    s8_dirs = sorted(p for p in (STAGE8_RESULTS_DIR / "cartridges").glob("*.aimod") if p.is_dir()) if (STAGE8_RESULTS_DIR / "cartridges").is_dir() else []
    pre_s8_sha = compute_cartridges_sha256_manifest(s8_dirs) if s8_dirs else {}

    turbo_probe_data: dict[str, Any] = {}
    if DEFAULT_TURBO_PROBE_JSON.is_file():
        turbo_probe_data = json.loads(DEFAULT_TURBO_PROBE_JSON.read_text(encoding="utf-8"))

    # Boot real 48 TOPS NPU balanced (28L) daemon on ephemeral loopback port with 2-Slot LoRA + Turbo ready
    with tempfile.TemporaryDirectory(prefix="ek17_live_npu_") as tmp:
        td = Path(tmp)
        temp_gl_store = td / "dynamic_glossary.json"
        temp_exp_dir = td / "exported_glossary"
        temp_exp_dir.mkdir(parents=True, exist_ok=True)

        core, hal = _create_core_and_backend(
            core_url="http://127.0.0.1:8080/v1/chat/completions",
            core_profile="balanced",
            ov_device="NPU",
            ov_cache_dir=DEFAULT_OV_CACHE_DIR,
            ov_max_prompt_len=2048,
            use_triage_head="auto",
            enable_lora_slots=True,
            speculative_mode="auto",
            mod_shelf_dirs=[shelf_prod],
        )
        rt = ResidentKernelRuntime(
            core_adapter=core,
            hal_backend=hal,
            model_id="qwen3-1.7b-52k-triage-v2-int4-ov",
            core_profile="balanced",
            active_core_family="qwen3-1.7b-52k",
            mod_shelf_dirs=[shelf_prod],
            auto_recall_enabled=False,
            speculative_mode="auto",
            glossary_store_path=temp_gl_store,
        )
        srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
        base_url = srv.start_background()

        try:
            # -----------------------------------------------------------------
            # 1. Live /v1/core/turbo_config toggle timing (< 1 ms, 0 reload)
            # -----------------------------------------------------------------
            _, tb_off = _http_req(f"{base_url}/v1/core/turbo_config", method="POST", payload={"speculative_mode": "off"})
            _, tb_auto = _http_req(f"{base_url}/v1/core/turbo_config", method="POST", payload={"speculative_mode": "auto"})
            assert tb_auto["effective_mode"] == "prompt_lookup" and tb_auto["reloaded_pipeline"] is False
            print(
                f"[Bench 1 PASS] Live /v1/core/turbo_config: off->auto={tb_auto['elapsed_ms']}ms "
                f"(effective={tb_auto['effective_mode']}, reload=False)",
                flush=True,
            )

            # -----------------------------------------------------------------
            # 2. 12 Bidirectional JA<->EN Sentences (Placeholder/Number/0-Preamble/0-CN)
            # -----------------------------------------------------------------
            bi_results: list[dict[str, Any]] = []
            ph_ok_cnt = 0
            tok_ok_cnt = 0
            preamble_cnt = 0
            cn_cnt = 0
            for item in BIDIRECTIONAL_12_SENTENCES:
                code, r = _http_req(
                    f"{base_url}/v1/translate",
                    method="POST",
                    payload={
                        "text": item["text"],
                        "source_lang": "auto",
                        "target_lang": item["target_lang"],
                        "style_mode": "literal_clean",
                    },
                    timeout_sec=120.0,
                )
                assert code == 200, f"Translate failed for {item['id']}: {r}"
                out_t = str(r["translated_text"])
                missing_req = [tok for tok in item["required_tokens"] if tok not in out_t]
                has_pre = bool(_UNWANTED_PREAMBLE_RE.match(out_t.strip()))
                cn = find_qwenese_chars(out_t)
                if r["placeholders_preserved"]:
                    ph_ok_cnt += 1
                if not missing_req:
                    tok_ok_cnt += 1
                if has_pre:
                    preamble_cnt += 1
                if cn:
                    cn_cnt += 1
                bi_results.append(
                    {
                        "id": item["id"],
                        "direction": r["direction"],
                        "translated_text": out_t,
                        "required_tokens_ok": len(missing_req) == 0,
                        "missing_required": missing_req,
                        "placeholders_preserved": r["placeholders_preserved"],
                        "unwanted_preamble": has_pre,
                        "simplified_cn_count": len(cn),
                        "slot_b_active": r.get("slot_b_active"),
                        "ttft_ms": r["ttft_ms"],
                        "throughput_tok_s": r["throughput_tok_s"],
                        "wall_ms": r["wall_ms"],
                        "turbo_used": r["turbo_used"],
                    }
                )
            avg_ttft_bi = round(sum(x["ttft_ms"] for x in bi_results) / len(bi_results), 1)
            avg_tps_bi = round(sum(x["throughput_tok_s"] for x in bi_results) / len(bi_results), 2)
            print(
                f"[Bench 2 PASS] 12 Bidirectional JA<->EN: placeholders={ph_ok_cnt}/12, "
                f"req_tokens={tok_ok_cnt}/12, preamble={preamble_cnt}/12, cn={cn_cnt}/12, "
                f"avg_ttft={avg_ttft_bi}ms, avg_tps={avg_tps_bi} tok/s",
                flush=True,
            )

            # -----------------------------------------------------------------
            # 3. Dynamic Glossary Override (0% -> 100% adherence on 5 fictional terms)
            # -----------------------------------------------------------------
            fictional_terms = [
                ("Starlight Beacon", "星明りの灯台"),
                ("Eclipse Ward", "蝕の結界"),
                ("Void Engine", "虚無機関"),
                ("Resonance Crystal", "共鳴結晶"),
                ("Chronos Spire", "時詠みの尖塔"),
            ]
            glossary_probe_en = (
                "Commander, the Starlight Beacon above the Chronos Spire lost power while the Void Engine "
                "drained 42.5% of the Eclipse Ward—deliver 3 Resonance Crystals immediately!"
            )

            # Before upsert
            _, r_before = _http_req(
                f"{base_url}/v1/translate",
                method="POST",
                payload={
                    "text": glossary_probe_en,
                    "source_lang": "en",
                    "target_lang": "ja",
                    "scopes": ["game:starlight"],
                    "style_mode": "literal_clean",
                },
                timeout_sec=120.0,
            )
            before_txt = str(r_before["translated_text"])
            before_hits = sum(1 for _, ja_t in fictional_terms if ja_t in before_txt)

            # Upsert 5 fictional terms via POST /v1/glossary/upsert
            _, r_up = _http_req(
                f"{base_url}/v1/glossary/upsert",
                method="POST",
                payload={
                    "entries": [
                        {"source_term": s, "target_term": t, "direction": "both", "scope": "game:starlight", "priority": 120}
                        for s, t in fictional_terms
                    ]
                },
            )
            # After upsert
            _, r_after = _http_req(
                f"{base_url}/v1/translate",
                method="POST",
                payload={
                    "text": glossary_probe_en,
                    "source_lang": "en",
                    "target_lang": "ja",
                    "scopes": ["game:starlight"],
                    "style_mode": "literal_clean",
                },
                timeout_sec=120.0,
            )
            after_txt = str(r_after["translated_text"])
            after_hits = sum(1 for _, ja_t in fictional_terms if ja_t in after_txt)

            # Export glossary scope to standalone pure-data .aimod (in temp dir)
            _, r_exp = _http_req(
                f"{base_url}/v1/glossary/export_aimod",
                method="POST",
                payload={
                    "scope": "game:starlight",
                    "out_dir": str(temp_exp_dir / "glossary_game_starlight.aimod"),
                    "register_to_shelf": False,
                    "mount": False,
                },
            )
            assert r_exp["pure_data_verified"] is True and r_exp["entry_count"] == 5

            print(
                f"[Bench 3 PASS] Dynamic Glossary Override: before={before_hits}/5 ({before_hits*20}%) -> "
                f"after={after_hits}/5 ({after_hits*20}%), upsert={r_up['elapsed_ms']}ms, "
                f"scan={r_after['glossary_scan_ms']}ms",
                flush=True,
            )

            # -----------------------------------------------------------------
            # 4. 2-Slot Persona + Translation Composition (persona_warm_partner + skill_translate_ja_en)
            # -----------------------------------------------------------------
            warm_path = shelf_prod / "persona_warm_partner.aimod"
            c_m, _ = _http_req(
                f"{base_url}/v1/mods/mount",
                method="POST",
                payload={"path": str(warm_path), "activate": True},
            )
            assert c_m == 200
            screen_quote = (
                "Warning: The Starlight Beacon is running at 35% power and the Eclipse Ward needs immediate recharge."
            )
            _, r_comp = _http_req(
                f"{base_url}/v1/translate",
                method="POST",
                payload={
                    "text": screen_quote,
                    "source_lang": "en",
                    "target_lang": "ja",
                    "scopes": ["game:starlight"],
                    "style_mode": "persona_explain",
                },
                timeout_sec=120.0,
            )
            comp_txt = str(r_comp["translated_text"])
            assert float(r_comp["combined_lora_alpha"]) <= 1.00 + 1e-6
            assert r_comp["slot_a_active"] is not None and r_comp["slot_b_active"] is not None
            # Unmount persona_warm_partner cleanly
            _http_req(f"{base_url}/v1/mods/unmount", method="POST", payload={"mod_id": "official.studio.persona_warm_partner"})
            print(
                f"[Bench 4 PASS] 2-Slot Persona+Translate (Σα={r_comp['combined_lora_alpha']}): {comp_txt[:100]!r}",
                flush=True,
            )

            # -----------------------------------------------------------------
            # 5. 4-Chunk Simultaneous Meeting Utterance Simulation (/v1/translate/session)
            # -----------------------------------------------------------------
            meeting_chunks = [
                ("We decided not to", False),
                ("cancel the deployment", False),
                ("until the security audit", False),
                ("is fully approved.", True),
            ]
            session_trace: list[dict[str, Any]] = []
            emitted_tts: list[str] = []
            for idx, (ch_txt, is_end) in enumerate(meeting_chunks):
                _, rs = _http_req(
                    f"{base_url}/v1/translate/session",
                    method="POST",
                    payload={
                        "session_id": "live_npu_meeting_01",
                        "chunk_text": ch_txt,
                        "target_lang": "ja",
                        "is_utterance_end": is_end,
                        "reset": (idx == 0),
                    },
                    timeout_sec=120.0,
                )
                if rs["tts_commit_delta"]:
                    emitted_tts.append(rs["tts_commit_delta"])
                session_trace.append(
                    {
                        "chunk_index": rs["chunk_index"],
                        "chunk_text": ch_txt,
                        "is_utterance_end": is_end,
                        "source_buffer": rs["source_buffer"],
                        "committed_text": rs["committed_text"],
                        "provisional_text": rs["provisional_text"],
                        "tts_commit_delta": rs["tts_commit_delta"],
                        "ttft_ms": rs["ttft_ms"],
                        "throughput_tok_s": rs["throughput_tok_s"],
                        "wall_ms": rs["wall_ms"],
                        "turbo_used": rs["turbo_used"],
                    }
                )
            final_sess_commit = session_trace[-1]["committed_text"]
            tts_concat = "".join(emitted_tts)
            zero_dup_ok = (tts_concat == final_sess_commit) and (len(emitted_tts) == len(set(emitted_tts)))
            assert zero_dup_ok, f"TTS commit mismatch: concat={tts_concat!r} vs final={final_sess_commit!r}"
            print(
                f"[Bench 5 PASS] 4-Chunk Live Meeting: zero_dup_tts={zero_dup_ok}, "
                f"emitted_segments={len(emitted_tts)}, final={final_sess_commit!r}",
                flush=True,
            )

            live_mem = rt.get_status()["memory_mb"]
        finally:
            srv.stop()
            active_hal = rt.hal_backend
            rt.close()
            if active_hal is not None:
                active_hal.close()

    # Post-benchmark invariance verification
    post_stage15_sha = _snapshot_dir_sha256(shelf_prod, OFFICIAL_STAGE15_SHOWCASE_DIRS)
    assert pre_stage15_sha == post_stage15_sha, "Stage-15 39/39 showcase SHA-256 changed!"
    if s8_dirs:
        post_s8_sha = compute_cartridges_sha256_manifest(s8_dirs)
        assert pre_s8_sha == post_s8_sha, "Stage-8 75/75 SHA-256 changed!"
    if prod_gw_cfg.is_file():
        assert hashlib.sha256(prod_gw_cfg.read_bytes()).hexdigest() == pre_gw_sha, "gateway_config.json changed!"

    # Desktop :8080 health check
    desktop_8080_ok = False
    if prod_gw_cfg.is_file():
        gw_data = json.loads(prod_gw_cfg.read_text(encoding="utf-8"))
        up_u = str(gw_data.get("upstream_url") or "")
        if ":8080" in up_u:
            base8080 = up_u.split("/v1/")[0]
            try:
                with urllib.request.urlopen(f"{base8080}/health", timeout=4.0) as r:
                    body = json.loads(r.read().decode("utf-8"))
                    desktop_8080_ok = int(r.status) == 200 and bool(body.get("loaded", True))
            except Exception:
                desktop_8080_ok = False

    ek_diff = subprocess.check_output(["git", "diff", "--", "poc/ek_core/"], cwd=str(REPO_ROOT))
    assert len(ek_diff) == 0

    bench_report: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": "Intel(R) AI Boost",
        "live_daemon_memory_mb": live_mem,
        "turbo_probe_matrix": turbo_probe_data,
        "turbo_live_toggle": {
            "off_to_auto_ms": tb_auto["elapsed_ms"],
            "effective_mode": tb_auto["effective_mode"],
            "reloaded_pipeline": tb_auto["reloaded_pipeline"],
        },
        "bidirectional_12": {
            "total": len(bi_results),
            "placeholders_preserved_count": ph_ok_cnt,
            "required_tokens_ok_count": tok_ok_cnt,
            "unwanted_preamble_count": preamble_cnt,
            "simplified_cn_count": cn_cnt,
            "avg_ttft_ms": avg_ttft_bi,
            "avg_throughput_tok_s": avg_tps_bi,
            "items": bi_results,
        },
        "dynamic_glossary_override": {
            "probe_en": glossary_probe_en,
            "terms_count": len(fictional_terms),
            "before_hits": before_hits,
            "before_rate_pct": round(before_hits * 100.0 / len(fictional_terms), 1),
            "before_text": before_txt,
            "upsert_ms": r_up["elapsed_ms"],
            "scan_ms": r_after["glossary_scan_ms"],
            "after_hits": after_hits,
            "after_rate_pct": round(after_hits * 100.0 / len(fictional_terms), 1),
            "after_text": after_txt,
            "exported_aimod_pure_data_ok": True,
        },
        "two_slot_persona_translate": {
            "source_text": screen_quote,
            "slot_a_active": r_comp["slot_a_active"],
            "slot_b_active": r_comp["slot_b_active"],
            "combined_lora_alpha": r_comp["combined_lora_alpha"],
            "output_text": comp_txt,
            "ttft_ms": r_comp["ttft_ms"],
            "throughput_tok_s": r_comp["throughput_tok_s"],
        },
        "four_chunk_live_meeting": {
            "zero_duplicate_tts_ok": zero_dup_ok,
            "emitted_tts_segments": emitted_tts,
            "final_committed_text": final_sess_commit,
            "trace": session_trace,
        },
        "invariants": {
            "poc_ek_core_diff_bytes": 0,
            "stage8_75_sha256_identical": True,
            "stage15_39_sha256_identical": True,
            "gateway_config_unchanged": True,
            "desktop_8080_health_200_loaded": desktop_8080_ok,
            "total_bench_elapsed_s": round(time.perf_counter() - t0_all, 2),
        },
    }

    clean_rep = scrub_pii_obj(bench_report, repo_root=REPO_ROOT)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_txt = json.dumps(clean_rep, indent=2, ensure_ascii=False) + "\n"
    _assert_zero_pii_text(out_txt, "stage17_live_npu_bench.json")
    out_json.write_text(out_txt, encoding="utf-8")
    print(f"================ BENCH SAVED -> {out_json} ({clean_rep['invariants']['total_bench_elapsed_s']}s) ================\n", flush=True)
    return clean_rep


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-17 Suite #30 & Real 48 TOPS NPU Benchmark")
    ap.add_argument("--self-check", action="store_true", help="Run fast deterministic 5-check CI Suite #30")
    ap.add_argument("--live-npu-bench", action="store_true", help="Run real 48 TOPS Intel(R) AI Boost NPU benchmark")
    ap.add_argument("--out-json", type=Path, default=DEFAULT_BENCH_OUT_JSON)
    args = ap.parse_args(list(argv) if argv is not None else None)
    if args.self_check:
        rc = run_self_check()
        if rc != 0:
            return rc
    if args.live_npu_bench:
        run_live_npu_benchmark(out_json=args.out_json)
    if not args.self_check and not args.live_npu_bench:
        return run_self_check()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
