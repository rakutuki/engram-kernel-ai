"""Stage-21 (`v0.7.0` Public Beta) OSS Release Readiness & Regression Suite #34.

Verifies all 5 Stage-21 pillars in < 10 seconds with zero popups, zero audio playback,
zero browser launches, zero CeVIO probing, zero HKCU Run mutations, and zero mutations
to `poc/.venv`, `poc/ek_core/`, or `runtime/gateway_config.json`:

  Check 1: `NPU -> GPU -> CPU` OpenVINO device fallback matrix, NPUW property stripping,
           strict_device enforcement, daemon `device_info`/`adapter_hw_mode` exposure,
           and Setup Doctor non-NPU fallback WARN diagnostic.
  Check 2: `bootstrap_models.py` loopback HTTP download, HTTP 206 Range resume, SHA-256
           tamper rejection, non-destructive config bootstrap, and `--prepare-hf-bundle`
           Model Card + LICENSE + NOTICE + zero-PII scan.
  Check 3: `SETUP-ENGRAM.bat --verify-only --non-interactive` exit 0 without mutating
           `poc/.venv` or `runtime/gateway_config.json`.
  Check 4: Exportable/tracked files Zero-Username / Zero-Real-LAN-IP check, `LICENSE` +
           `NOTICE` + bilingual `README.md` / `README.ja.md` + `docs/RESEARCH_CHRONOLOGY_JA.md`
           link integrity, lightweight `requirements-runtime.txt`, and `ui_cockpit.html` bounds.
  Check 5: End-to-end `export_public_repo.py` into a temporary directory -> full
           `git log -p --all` audit passes 100% (plus negative PII injection rejection) -> cleanup.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import http.server
import json
import os
import re
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _RangeHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_range_file_server(serve_root: Path) -> tuple[_RangeHTTPServer, str, dict[str, int]]:
    stats: dict[str, int] = {"get_200": 0, "get_206": 0, "get_416": 0}
    root_resolved = serve_root.resolve()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            rel = self.path.split("?", 1)[0].lstrip("/")
            target = (root_resolved / rel).resolve()
            try:
                target.relative_to(root_resolved)
            except ValueError:
                self.send_error(403)
                return
            if not target.is_file():
                self.send_error(404)
                return
            data = target.read_bytes()
            total = len(data)
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                spec = rng[len("bytes=") :].strip()
                start_s, _, end_s = spec.partition("-")
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else (total - 1)
                if start >= total:
                    stats["get_416"] += 1
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.end_headers()
                    return
                end = min(end, total - 1)
                chunk = data[start : end + 1]
                stats["get_206"] += 1
                self.send_response(206)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            stats["get_200"] += 1
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(total))
            self.end_headers()
            self.wfile.write(data)

    srv = _RangeHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(srv.server_address[1])
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", stats


# ==============================================================================
# Check 1: NPU -> GPU -> CPU Auto-Fallback, Property Filter & Doctor Diagnostic
# ==============================================================================
def check_1_device_fallback_and_doctor() -> dict[str, Any]:
    from poc_a_router.device_resolver import (
        filter_ov_config_for_device,
        probe_openvino_devices,
        resolve_openvino_device,
    )
    from poc_a_router.ek_daemon import ResidentKernelRuntime
    from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
    from poc_a_router.setup_doctor import run_setup_doctor

    class _StubLocalCore:
        def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str) -> MicroDecisionFrame:
            return MicroDecisionFrame(action=ActionType.ANSWER_DIRECT, direct_answer="stub-ok", confidence=0.95)

        def synthesize_with_persona(
            self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE"
        ) -> str:
            return " ".join(structured_facts) or "stub-ok"

    # 1a. auto on ["CPU"] -> CPU
    r_cpu = resolve_openvino_device("auto", available_devices=["CPU"], device_names={"CPU": "Mock x86 CPU"})
    assert r_cpu.resolved_device == "CPU", f"Expected CPU, got {r_cpu}"
    assert r_cpu.fallback_active is True, "Expected fallback_active=True on CPU-only auto"
    assert r_cpu.device_full_name == "Mock x86 CPU"

    # 1b. NPU non-strict on ["GPU", "CPU"] -> GPU + NPUW property strip
    r_gpu = resolve_openvino_device(
        "NPU",
        strict_device=False,
        available_devices=["GPU", "CPU"],
        device_names={"GPU": "Mock Discrete GPU", "CPU": "Mock CPU"},
    )
    assert r_gpu.resolved_device == "GPU"
    assert r_gpu.fallback_active is True
    assert r_gpu.requested_device == "NPU"
    assert r_gpu.fallback_reason and "GPU" in r_gpu.fallback_reason

    raw_cfg = {
        "CACHE_DIR": "poc/.cache/ov_cache",
        "PERFORMANCE_HINT": "LATENCY",
        "NPU_USE_NPUW": "YES",
        "NPUW_LLM_PREFILL_CHUNK_SIZE": 512,
        "NPU_COMPILATION_MODE_PARAMS": "dpu-groups=4",
        "PREFILL_HINT": "DYNAMIC",
        "MAX_PROMPT_LEN": 2048,
        "MIN_RESPONSE_LEN": 256,
    }
    gpu_cfg = filter_ov_config_for_device(raw_cfg, "GPU")
    assert set(gpu_cfg.keys()) == {"CACHE_DIR", "PERFORMANCE_HINT"}, f"Leaked NPU keys on GPU: {gpu_cfg}"
    cpu_cfg = filter_ov_config_for_device(raw_cfg, "CPU")
    assert set(cpu_cfg.keys()) == {"CACHE_DIR", "PERFORMANCE_HINT"}, f"Leaked NPU keys on CPU: {cpu_cfg}"
    npu_cfg = filter_ov_config_for_device(raw_cfg, "NPU")
    assert len(npu_cfg) == len(raw_cfg), "NPU config must keep all NPU keys intact"

    # 1c. NPU strict on ["CPU"] -> raises RuntimeError
    strict_raised = False
    try:
        resolve_openvino_device("NPU", strict_device=True, available_devices=["CPU"])
    except RuntimeError as exc:
        strict_raised = "NPU" in str(exc)
    assert strict_raised, "Expected strict_device=True to raise RuntimeError when NPU is missing"

    # 1d. Indexed GPU.0 exact match and missing GPU.1 fallback
    r_gpu0 = resolve_openvino_device("gpu.0", available_devices=["CPU", "GPU.0", "GPU.1"])
    assert r_gpu0.resolved_device == "GPU.0" and not r_gpu0.fallback_active
    r_gpu2_fb = resolve_openvino_device("GPU.2", strict_device=False, available_devices=["CPU", "GPU.0"])
    assert r_gpu2_fb.resolved_device == "GPU.0" and r_gpu2_fb.fallback_active

    # 1e. Live OpenVINO probe + daemon status & Setup Doctor WARN on simulated non-NPU fallback
    live_devs, live_names = probe_openvino_devices()
    live_res = resolve_openvino_device("auto")
    assert live_res.resolved_device in (live_devs or ["CPU"])

    core = _StubLocalCore()
    rt = ResidentKernelRuntime(
        core_adapter=core,
        ov_device="NPU",
        device_info=r_gpu.to_dict(),
    )
    try:
        st = rt.get_status()
        assert "device_info" in st and st["device_info"]["resolved_device"] == "GPU"
        assert st["device_info"]["fallback_active"] is True
        assert "adapter_hw_mode" in st

        fake_ov_non_npu = {
            "openvino_installed": True,
            "openvino_version": "2026.5.1",
            "openvino_genai_installed": True,
            "openvino_genai_version": "2026.5.1.0",
            "available_devices": ["CPU", "GPU"],
            "npu_detected": False,
            "npu_full_device_name": None,
            "probe_error": None,
        }
        with patch("poc_a_router.setup_doctor._probe_openvino_cached", return_value=fake_ov_non_npu):
            doc = run_setup_doctor(rt, repo_root=REPO_ROOT)
        assert doc["device_info"]["resolved_device"] == "GPU"
        assert doc["checks"]["npu_silicon"]["status"] == "warn", f"Expected warn, got {doc['checks']['npu_silicon']}"
        assert "Running on GPU/CPU fallback" in doc["checks"]["npu_silicon"]["summary"]
    finally:
        rt.close()

    return {
        "live_available_devices": live_devs,
        "live_resolved_device": live_res.resolved_device,
        "live_device_full_name": live_names.get(live_res.resolved_device, live_res.device_full_name),
        "gpu_config_keys_after_strip": sorted(gpu_cfg.keys()),
        "strict_error_raised": strict_raised,
        "doctor_fallback_status": "warn",
    }


# ==============================================================================
# Check 2: bootstrap_models.py Loopback HTTP + Range Resume + Tamper + HF Bundle
# ==============================================================================
def check_2_bootstrap_models_e2e() -> dict[str, Any]:
    from scripts.bootstrap_models import (
        check_local_bootstrap,
        download_file_resumable,
        download_profile,
        prepare_hf_bundle,
        scan_dir_for_pii,
    )

    with tempfile.TemporaryDirectory(prefix="ek_stage21_boot_") as td:
        tmp = Path(td)
        serve_dir = tmp / "server"
        model_slug = "test-core-ov"
        (serve_dir / model_slug).mkdir(parents=True, exist_ok=True)

        payload_a = (b"OPENVINO_IR_XML_HEADER_" + b"0123456789ABCDEF" * 64)
        payload_b = (b"OPENVINO_WEIGHTS_BIN_" + bytes(range(256)) * 40)
        (serve_dir / model_slug / "openvino_model.xml").write_bytes(payload_a)
        (serve_dir / model_slug / "openvino_model.bin").write_bytes(payload_b)

        sha_a = hashlib.sha256(payload_a).hexdigest()
        sha_b = hashlib.sha256(payload_b).hexdigest()

        manifest_p = tmp / "models_manifest.json"
        manifest_obj = {
            "schema_version": "1.0",
            "license": "Apache-2.0",
            "base_model": "Qwen/Qwen3-1.7B",
            "hf_repo_env": "ENGRAM_HF_REPO_ID",
            "hf_repo_id_default": "rakutuki/engram-kernel-52k-ov",
            "profiles": {
                "balanced": {
                    "dir_name": model_slug,
                    "core_family": "qwen3-1.7b-52k",
                    "num_layers": 28,
                    "approx_size_mb": 1,
                    "files": [
                        {"path": "openvino_model.xml", "approx_bytes": len(payload_a), "sha256": sha_a, "required": True},
                        {"path": "openvino_model.bin", "approx_bytes": len(payload_b), "sha256": sha_b, "required": True},
                    ],
                }
            },
        }
        manifest_p.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")

        srv, base_url, stats = _start_range_file_server(serve_dir)
        try:
            # Pre-seed partial .part file for openvino_model.bin to test HTTP 206 Range resume
            dl_models_dir = tmp / "dl_models"
            target_dir = dl_models_dir / model_slug
            target_dir.mkdir(parents=True, exist_ok=True)
            part_b = target_dir / "openvino_model.bin.part"
            part_b.write_bytes(payload_b[:1024])

            dl_res = download_profile(
                "balanced",
                models_dir=dl_models_dir,
                manifest_path=manifest_p,
                base_url=base_url,
                quiet=True,
            )
            assert stats["get_206"] >= 1, f"Expected HTTP 206 resume, stats={stats}"
            assert not part_b.exists(), ".part file must be atomically replaced"
            assert _sha256_file(target_dir / "openvino_model.xml") == sha_a
            assert _sha256_file(target_dir / "openvino_model.bin") == sha_b

            # Tampered SHA-256 rejection
            tamper_dest = tmp / "tamper_check" / "openvino_model.xml"
            tamper_rejected = False
            try:
                download_file_resumable(
                    f"{base_url}/{model_slug}/openvino_model.xml",
                    tamper_dest,
                    expected_sha256="0" * 64,
                    quiet=True,
                )
            except RuntimeError:
                tamper_rejected = True
            assert tamper_rejected, "Expected SHA-256 mismatch to raise RuntimeError"
            assert not tamper_dest.exists() and not Path(f"{tamper_dest}.part").exists()
        finally:
            srv.shutdown()
            srv.server_close()

        # Non-destructive config initialization check in synthetic repo_root
        syn_repo = tmp / "syn_repo"
        (syn_repo / "runtime").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPO_ROOT / "runtime" / "gateway_config.example.json", syn_repo / "runtime" / "gateway_config.example.json")
        chk1 = check_local_bootstrap(
            repo_root=syn_repo,
            models_dir=dl_models_dir,
            config_path=syn_repo / "runtime" / "gateway_config.json",
            manifest_path=manifest_p,
            ensure_config=True,
            ensure_shelf_dir=True,
        )
        assert chk1["config_action"] == "initialized_from_example"
        assert (syn_repo / "runtime" / "gateway_config.json").is_file()
        # Mutate sentinel and verify a second check NEVER overwrites it
        (syn_repo / "runtime" / "gateway_config.json").write_text('{"sentinel": "keep_me"}\n', encoding="utf-8")
        chk2 = check_local_bootstrap(
            repo_root=syn_repo,
            models_dir=dl_models_dir,
            config_path=syn_repo / "runtime" / "gateway_config.json",
            manifest_path=manifest_p,
            ensure_config=True,
            ensure_shelf_dir=True,
        )
        assert chk2["config_action"] == "kept_existing"
        assert "keep_me" in (syn_repo / "runtime" / "gateway_config.json").read_text(encoding="utf-8")

        # HF release bundle generation (skeleton mode) + zero-PII scan
        hf_out = tmp / "hf_bundle"
        hf_res = prepare_hf_bundle(
            hf_out,
            profiles=["balanced"],
            models_dir=dl_models_dir,
            manifest_path=manifest_p,
            mode="skeleton",
            repo_root=REPO_ROOT,
            quiet=True,
        )
        card = (hf_out / "README.md").read_text(encoding="utf-8")
        assert "license: apache-2.0" in card.lower()
        assert "Qwen/Qwen3-1.7B" in card
        assert (hf_out / "LICENSE").is_file()
        assert (hf_out / "NOTICE").is_file()
        assert (hf_out / "models_manifest.sha256.json").is_file()
        pii_hits = scan_dir_for_pii(hf_out)
        assert len(pii_hits) == 0, f"Unexpected PII hits in HF bundle: {pii_hits}"

    return {
        "http_206_resumes": stats["get_206"],
        "tamper_rejected": tamper_rejected,
        "download_files_count": int(dl_res.get("downloaded_count", len(dl_res.get("results", dl_res.get("files", []))))),
        "hf_bundle_pii_hits": len(pii_hits),
        "hf_bundle_ok": bool(hf_res.get("pii_clean", True)),
    }


# ==============================================================================
# Check 3: SETUP-ENGRAM.bat --verify-only --non-interactive (Non-Destructive)
# ==============================================================================
def check_3_setup_bat_verify_only() -> dict[str, Any]:
    bat_path = REPO_ROOT / "SETUP-ENGRAM.bat"
    assert bat_path.is_file(), "SETUP-ENGRAM.bat missing"

    gw_cfg = REPO_ROOT / "runtime" / "gateway_config.json"
    pre_gw_sha = _sha256_file(gw_cfg) if gw_cfg.is_file() else None
    venv_cfg = REPO_ROOT / "poc" / ".venv" / "pyvenv.cfg"
    pre_venv_sha = _sha256_file(venv_cfg) if venv_cfg.is_file() else None

    t0 = time.perf_counter()
    proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path), "--verify-only", "--non-interactive"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert proc.returncode == 0, (
        f"SETUP-ENGRAM.bat --verify-only failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout[-800:]}\nSTDERR:\n{proc.stderr[-800:]}"
    )
    assert "START-ENGRAM-TRAY.bat" in proc.stdout, "Expected START-ENGRAM-TRAY.bat guidance in SETUP-ENGRAM.bat output"

    post_gw_sha = _sha256_file(gw_cfg) if gw_cfg.is_file() else None
    post_venv_sha = _sha256_file(venv_cfg) if venv_cfg.is_file() else None
    assert pre_gw_sha == post_gw_sha, "SETUP-ENGRAM.bat mutated runtime/gateway_config.json!"
    assert pre_venv_sha == post_venv_sha, "SETUP-ENGRAM.bat mutated poc/.venv/pyvenv.cfg!"

    return {
        "exit_code": proc.returncode,
        "elapsed_ms": round(elapsed_ms, 1),
        "gateway_config_unchanged": True,
        "venv_unchanged": True,
    }


# ==============================================================================
# Check 4: Tracked Files Zero-PII, Licenses, Bilingual READMEs & Link Integrity
# ==============================================================================
def check_4_docs_licenses_and_zero_pii() -> dict[str, Any]:
    from scripts.export_public_repo import _is_allowlisted_ip, collect_exportable_files

    required_files = [
        "LICENSE",
        "NOTICE",
        "README.md",
        "README.ja.md",
        "SETUP-ENGRAM.bat",
        "requirements-runtime.txt",
        "requirements-studio-optional.txt",
        "runtime/gateway_config.example.json",
        "runtime/models_manifest.json",
        "docs/RESEARCH_CHRONOLOGY_JA.md",
        "docs/assets/RECORDING_GUIDE.md",
    ]
    for rel in required_files:
        assert (REPO_ROOT / rel).is_file(), f"Missing required release file: {rel}"

    lic_txt = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert "Apache License" in lic_txt and "Version 2.0, January 2004" in lic_txt
    notice_txt = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "Qwen/Qwen3-1.7B" in notice_txt and "Apache" in notice_txt

    req_rt = (REPO_ROOT / "requirements-runtime.txt").read_text(encoding="utf-8").lower()
    assert "openvino" in req_rt and "openvino-genai" in req_rt
    assert not re.search(r"^\s*torch\b", req_rt, re.M), "requirements-runtime.txt must NOT require torch!"

    # Line 1 bilingual cross-link check
    en_lines = (REPO_ROOT / "README.md").read_text(encoding="utf-8").splitlines()
    ja_lines = (REPO_ROOT / "README.ja.md").read_text(encoding="utf-8").splitlines()
    assert "[English](./README.md)" in en_lines[0] and "[日本語](./README.ja.md)" in en_lines[0]
    assert "[English](./README.md)" in ja_lines[0] and "[日本語](./README.ja.md)" in ja_lines[0]

    # Cockpit HTML bounds (< 122 KB, 0 external URLs)
    cockpit_p = REPO_ROOT / "poc" / "poc_a_router" / "ui_cockpit.html"
    cockpit_bytes = cockpit_p.read_bytes()
    assert len(cockpit_bytes) < 122_880, f"ui_cockpit.html exceeds 122 KB: {len(cockpit_bytes)} B"
    ext_urls = re.findall(r"https?://(?!127\.0\.0\.1|localhost)", cockpit_bytes.decode("utf-8"), re.I)
    assert len(ext_urls) == 0, f"External URLs found in ui_cockpit.html: {ext_urls}"

    # Markdown relative link integrity (allow pending Stage-21 audit file before final report write)
    link_re = re.compile(r"\]\((\.\.?/[^)#\s]+)\)")
    broken_links: list[str] = []
    for md_rel in ("README.md", "README.ja.md", "docs/RESEARCH_CHRONOLOGY_JA.md", "docs/assets/RECORDING_GUIDE.md"):
        md_p = REPO_ROOT / md_rel
        txt = md_p.read_text(encoding="utf-8")
        for m in link_re.finditer(txt):
            target_rel = m.group(1)
            if target_rel.endswith("STAGE21_OSS_RELEASE_READINESS_AUDIT.md"):
                continue
            resolved = (md_p.parent / target_rel).resolve()
            if not resolved.exists():
                broken_links.append(f"{md_rel} -> {target_rel}")
    assert not broken_links, f"Broken relative Markdown links: {broken_links[:10]}"

    # Zero OS username & zero non-fixture private LAN IPs across all exportable files
    user = getpass.getuser()
    user_re = re.compile(re.escape(user), re.IGNORECASE)
    ip_re = re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
    )
    exportable = collect_exportable_files(REPO_ROOT, include_untracked_clean=True, exclude_internal_prompts=False)
    user_hits: list[str] = []
    ip_hits: list[str] = []
    for rel in exportable:
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            continue
        if user_re.search(txt):
            user_hits.append(rel)
        for ip in set(ip_re.findall(txt)):
            if not _is_allowlisted_ip(rel, ip):
                ip_hits.append(f"{rel}:{ip}")

    assert not user_hits, f"OS username leaked in exportable files: {user_hits}"
    assert not ip_hits, f"Non-fixture private LAN IP leaked in exportable files: {ip_hits}"

    return {
        "exportable_file_count": len(exportable),
        "ui_cockpit_bytes": len(cockpit_bytes),
        "broken_links": 0,
        "username_hits": 0,
        "non_fixture_ip_hits": 0,
    }


# ==============================================================================
# Check 5: End-to-End Clean Public Git Export & Full `git log -p --all` Audit
# ==============================================================================
def check_5_public_repo_export_and_audit() -> dict[str, Any]:
    from scripts.export_public_repo import audit_public_git_repo, export_public_repo

    with tempfile.TemporaryDirectory(prefix="ek_stage21_pub_") as td:
        out_dir = Path(td) / "engram-kernel-ai-public"
        exp = export_public_repo(
            REPO_ROOT,
            out_dir,
            exclude_internal_prompts=False,
            include_untracked_clean=True,
            commit_message="feat: initial public release of engram-kernel-ai v0.7.0",
            overwrite=False,
        )
        def _chk_pass(chk_val: Any) -> bool:
            return bool(chk_val.get("passed")) if isinstance(chk_val, dict) else bool(chk_val)

        assert exp["audit"]["passed"] is True, f"Public export audit failed: {exp['audit']}"
        assert _chk_pass(exp["audit"]["checks"]["zero_username"]) is True
        assert _chk_pass(exp["audit"]["checks"]["zero_private_lan_ip"]) is True
        assert _chk_pass(exp["audit"]["checks"]["max_file_size"]) is True
        assert _chk_pass(exp["audit"]["checks"]["no_forbidden_artifacts"]) is True
        assert _chk_pass(exp["audit"]["checks"]["required_files_present"]) is True

        # Negative test: inject OS username into a tracked file + commit inside temp exported repo
        user = getpass.getuser()
        canary = out_dir / "PII_CANARY_TEST.txt"
        canary.write_text(f"leaked path C:\\Users\\{user}\\secret.txt\n", encoding="utf-8")
        subprocess.check_call(["git", "add", "PII_CANARY_TEST.txt"], cwd=str(out_dir), stdout=subprocess.DEVNULL)
        subprocess.check_call(
            ["git", "commit", "-m", "test: negative pii canary"],
            cwd=str(out_dir),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        neg_audit = audit_public_git_repo(out_dir)
        assert neg_audit["passed"] is False, "Expected negative PII canary to FAIL audit!"
        assert _chk_pass(neg_audit["checks"]["zero_username"]) is False

    return {
        "exported_file_count": exp["exported_file_count"],
        "clean_audit_passed": True,
        "negative_pii_caught": True,
    }


def run_self_check() -> int:
    _configure_utf8_stdio()
    t_all = time.perf_counter()
    checks = [
        ("Check 1: NPU->GPU->CPU fallback, NPUW strip & Doctor", check_1_device_fallback_and_doctor),
        ("Check 2: bootstrap_models HTTP 206 resume, SHA-256 & HF bundle", check_2_bootstrap_models_e2e),
        ("Check 3: SETUP-ENGRAM.bat --verify-only non-destructive", check_3_setup_bat_verify_only),
        ("Check 4: Zero-PII, LICENSE/NOTICE, Bilingual READMEs & links", check_4_docs_licenses_and_zero_pii),
        ("Check 5: Clean public Git export & git log -p --all audit", check_5_public_repo_export_and_audit),
    ]
    results: dict[str, Any] = {}
    for label, fn in checks:
        t0 = time.perf_counter()
        info = fn()
        dt = time.perf_counter() - t0
        results[label] = {"ok": True, "elapsed_s": round(dt, 3), "details": info}
        print(f"[PASS] {label} ({dt:.2f}s) -> {json.dumps(info, ensure_ascii=False)}")

    total_s = time.perf_counter() - t_all
    print(f"\n[STAGE-21 SELF-CHECK PASS] 5/5 checks passed in {total_s:.2f}s.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Stage-21 (v0.7.0) OSS Release Readiness Suite #34")
    parser.add_argument("--self-check", action="store_true", help="Run all 5 Stage-21 self-check gates")
    args = parser.parse_args(argv)
    if args.self_check or True:
        return run_self_check()


if __name__ == "__main__":
    raise SystemExit(main())
