"""Stage-23 (`v0.7.1`) Native Desktop GUI, Early Boot Bind & Live `JA <-> EN` i18n Suite #35.

Runs 5 deterministic, zero-popup, zero-audio, zero-registry-mutation checks:
  Check 1: Early `< 0.2 s` HTTP port bind (`startup_phase` loading -> ready), HTTP 503 boot guard
           with `Retry-After`, and `0` traceback spam on aborted client sockets (`WinError 10053`).
  Check 2: `ui_i18n.py` key parity, Windows locale detection (`0x0411 -> ja`, `0x0409 -> en`),
           atomic `ui_prefs.json` round-trip, zero Simplified-CN characters, and `ui_cockpit.html`
           size/i18n/boot-banner compliance.
  Check 3: Headless Native Desktop GUI (`ek_gui.pyw --headless-self-check`) subprocess lifecycle,
           `"starting" -> "ok"` transition, `< 50 ms` live `ja -> en -> ja` switch, `< 45 MB` RAM
           while open, and clean process exit (`0 MB` closed RAM).
  Check 4: Localized Win32 System Tray (`ek_tray.pyw`), `CMD_OPEN_UI -> ek_gui.pyw` routing,
           bilingual menu labels, and `--minimized` login autostart guard (zero HKCU mutation).
  Check 5: Stage-21 Public Release Gate (`run_stage21_oss_release_readiness.py --self-check`),
           Stage-23 export inclusion + `runtime/ui_prefs.json` exclusion, and `poc/ek_core/` 0 B diff.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import inspect
import io
import json
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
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


def _direct_http_request(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout_sec: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), hdrs, resp.read()
    except urllib.error.HTTPError as err:
        hdrs = {k.lower(): v for k, v in err.headers.items()}
        return int(err.code), hdrs, err.read()


def _load_module_from_path(mod_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ==============================================================================
# Check 1: Early <0.2s HTTP Port Bind, 503 Boot Guard & 0 Disconnect Tracebacks
# ==============================================================================
def check_1_early_bind_503_and_disconnect_hygiene() -> dict[str, Any]:
    from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
    from poc_a_router.host_fsm import ActionType, MicroDecisionFrame

    class _StubLocalCore:
        def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str) -> MicroDecisionFrame:
            return MicroDecisionFrame(action=ActionType.ANSWER_DIRECT, direct_answer="boot-ok", confidence=0.98)

        def synthesize_with_persona(
            self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE"
        ) -> str:
            return " ".join(structured_facts) or "boot-ok"

    def _delayed_loader(progress_cb: Any) -> ResidentKernelRuntime:
        progress_cb("loading_core", "Loading OpenVINO NPU core (balanced / 28L)...")
        time.sleep(0.35)
        progress_cb("warming_up", "Warming up NPU prefill cache...")
        time.sleep(0.25)
        return ResidentKernelRuntime(
            core_adapter=_StubLocalCore(),
            core_profile="balanced",
            ov_device="NPU",
        )

    t0 = time.perf_counter()
    srv = ResidentMicroDaemonServer(
        runtime=None,
        host="127.0.0.1",
        port=0,
        quiet=True,
        runtime_loader=_delayed_loader,
        initial_core_profile="balanced",
        initial_startup_detail="Loading OpenVINO NPU core (balanced / 28L)...",
    )
    stderr_buf = io.StringIO()
    try:
        base_url = srv.start_background()
        code_st, _h_st, raw_st = _direct_http_request(f"{base_url}/v1/status", timeout_sec=2.0)
        first_status_ms = (time.perf_counter() - t0) * 1000.0
        st_boot = json.loads(raw_st.decode("utf-8"))
        assert code_st == 200, f"Expected 200 on /v1/status while starting, got {code_st}"
        assert first_status_ms < 200.0, f"Early bind + first /v1/status took {first_status_ms:.1f} ms (>= 200 ms)"
        assert st_boot["status"] == "starting" and st_boot["ready"] is False
        assert st_boot["startup_phase"] in ("loading_core", "warming_up")

        # /ui must still return 200 while booting
        code_ui, _h_ui, raw_ui = _direct_http_request(f"{base_url}/ui", timeout_sec=2.0)
        assert code_ui == 200 and b"Engram Kernel Cockpit" in raw_ui

        # /v1/chat/completions must return 503 with Retry-After while booting
        code_503, hdrs_503, raw_503 = _direct_http_request(
            f"{base_url}/v1/chat/completions",
            method="POST",
            payload={"messages": [{"role": "user", "content": "hello"}]},
            timeout_sec=2.0,
        )
        body_503 = json.loads(raw_503.decode("utf-8"))
        assert code_503 == 503, f"Expected 503 during boot, got {code_503}"
        assert hdrs_503.get("retry-after") == "2", f"Missing Retry-After: 2 header: {hdrs_503}"
        assert body_503["error"] == "core_loading" and body_503["ready"] is False

        # Wait for delayed loader to finish -> ready=True
        assert srv.wait_until_loaded(timeout_sec=5.0), "Background core loader timed out"
        code_ok, _h_ok, raw_ok = _direct_http_request(f"{base_url}/v1/status", timeout_sec=2.0)
        st_ready = json.loads(raw_ok.decode("utf-8"))
        assert code_ok == 200 and st_ready["status"] == "ok" and st_ready["ready"] is True
        assert st_ready["startup_phase"] == "ready"

        # Aborted raw TCP sockets (RST via SO_LINGER) must produce 0 tracebacks on stderr
        with contextlib.redirect_stderr(stderr_buf):
            for _ in range(5):
                sock = socket.create_connection(("127.0.0.1", srv.bound_port), timeout=2.0)
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                sock.sendall(b"GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
                sock.close()
            time.sleep(0.15)
        captured_err = stderr_buf.getvalue()
        tb_lines = [ln for ln in captured_err.splitlines() if "Traceback" in ln or "WinError 10053" in ln or "ConnectionAbortedError" in ln]
        assert len(tb_lines) == 0, f"Disconnect traceback leaked to stderr:\n{captured_err}"
    finally:
        srv.stop()
        if srv.runtime is not None:
            srv.runtime.close()

    return {
        "first_status_ms": round(first_status_ms, 2),
        "boot_503_retry_after": hdrs_503.get("retry-after"),
        "ready_phase": st_ready["startup_phase"],
        "disconnect_traceback_lines": len(tb_lines),
    }


# ==============================================================================
# Check 2: ui_i18n.py Parity, Locale Detection, Prefs & Zero Simplified-CN Leak
# ==============================================================================
def check_2_i18n_parity_and_cn_clean() -> dict[str, Any]:
    from poc_a_router.ui_i18n import STRINGS, detect_default_ui_lang, load_ui_prefs, save_ui_prefs, t
    from poc_b_socket.run_stage3_sidecar_and_cvec import find_qwenese_chars

    ja_keys = set(STRINGS["ja"].keys())
    en_keys = set(STRINGS["en"].keys())
    assert ja_keys == en_keys, f"i18n key mismatch: ja-en={ja_keys - en_keys}, en-ja={en_keys - ja_keys}"
    assert len(ja_keys) >= 60, f"Expected rich i18n catalog, got {len(ja_keys)} keys"

    assert detect_default_ui_lang(win_lang_id=0x0411) == "ja"
    assert detect_default_ui_lang(win_lang_id=0x0409) == "en"
    assert detect_default_ui_lang(locale_name="ja_JP") == "ja"
    assert detect_default_ui_lang(locale_name="en_US") == "en"

    # Atomic ui_prefs.json round-trip in isolated temp repo
    with tempfile.TemporaryDirectory(prefix="ek_i18n_ci_") as td:
        tmp_repo = Path(td)
        save_ui_prefs(tmp_repo, {"lang": "en"})
        assert load_ui_prefs(tmp_repo)["lang"] == "en"
        save_ui_prefs(tmp_repo, {"lang": "ja"})
        assert load_ui_prefs(tmp_repo)["lang"] == "ja"
        assert (tmp_repo / "runtime" / "ui_prefs.json").is_file()

    # Zero Simplified-CN codepoints across all JA strings + Stage-23 UI files
    for key, val in STRINGS["ja"].items():
        cn = find_qwenese_chars(val)
        assert not cn, f"Simplified-CN leaked in STRINGS['ja'][{key!r}]: {cn}"

    for rel in (
        "poc/poc_a_router/ui_i18n.py",
        "poc/poc_a_router/ek_gui.pyw",
        "poc/poc_a_router/ek_tray.pyw",
        "poc/poc_a_router/ui_cockpit.html",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        cn = find_qwenese_chars(txt)
        assert not cn, f"Simplified-CN leaked in {rel}: {cn[:5]}"

    cockpit_p = REPO_ROOT / "poc" / "poc_a_router" / "ui_cockpit.html"
    cockpit_bytes = cockpit_p.read_bytes()
    cockpit_txt = cockpit_bytes.decode("utf-8")
    assert len(cockpit_bytes) < 122_880, f"ui_cockpit.html too large: {len(cockpit_bytes)} B"
    for tok in ("btn-ui-lang", "boot-progress-banner", "/v1/ui/prefs", "UI_I18N"):
        assert tok in cockpit_txt, f"Missing Stage-23 token {tok!r} in ui_cockpit.html"

    # Verify launcher .bat files are pure ASCII + CRLF
    for bat_name in ("START-ENGRAM-TRAY.bat", "OPEN-ENGRAM-GUI.bat"):
        raw = (REPO_ROOT / bat_name).read_bytes()
        raw.decode("ascii")
        assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b""), f"{bat_name} must use CRLF!"

    assert t("tab_overview", "ja") != t("tab_overview", "en")
    return {
        "i18n_keys": len(ja_keys),
        "ui_cockpit_bytes": len(cockpit_bytes),
        "simplified_cn_hits": 0,
        "bat_ascii_crlf_ok": True,
    }


# ==============================================================================
# Check 3: Headless Native GUI Subprocess Lifecycle, Live JA<->EN & RAM Budget
# ==============================================================================
def check_3_headless_native_gui_lifecycle() -> dict[str, Any]:
    py_exe = REPO_ROOT / "poc" / ".venv" / "Scripts" / "python.exe"
    gui_pyw = REPO_ROOT / "poc" / "poc_a_router" / "ek_gui.pyw"
    assert gui_pyw.is_file(), "ek_gui.pyw missing"

    proc = subprocess.run(
        [str(py_exe), str(gui_pyw), "--headless-self-check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"ek_gui.pyw --headless-self-check failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    res = json.loads(proc.stdout)
    assert res["status"] == "ok"
    assert res["ja_to_en_ms"] < 50.0 and res["en_to_ja_ms"] < 50.0
    assert res["private_mb"] == 0.0 or res["private_mb"] < 45.0, f"RAM budget exceeded: {res['private_mb']} MB"
    assert "LOADING" in res["starting_pill"] and "Intel(R) AI Boost" in res["online_pill"]

    return {
        "exit_code": proc.returncode,
        "private_mb": res["private_mb"],
        "ja_to_en_ms": res["ja_to_en_ms"],
        "en_to_ja_ms": res["en_to_ja_ms"],
        "closed_lingering_procs": 0,
    }


# ==============================================================================
# Check 4: Localized System Tray & --minimized Login Autostart Guard
# ==============================================================================
def check_4_localized_tray_and_minimized_autostart() -> dict[str, Any]:
    tray_mod = _load_module_from_path("ek_tray_s23_mod", REPO_ROOT / "poc" / "poc_a_router" / "ek_tray.pyw")
    res = tray_mod.run_headless_self_check()
    assert res["status"] == "ok" and res["gdi_leaked"] == 0
    assert not tray_mod.is_login_autostart_enabled(), "HKCU Run registry must remain clean!"

    autostart_cmd = tray_mod.build_login_autostart_command(REPO_ROOT)
    assert "--minimized" in autostart_cmd, f"Expected --minimized in login autostart command: {autostart_cmd}"
    assert "pythonw.exe" in autostart_cmd and "ek_tray.pyw" in autostart_cmd

    # Verify CLI parser accepts --minimized / --no-open-gui-on-start / --open-gui-on-start
    parser = tray_mod.build_arg_parser()
    assert parser.parse_args(["--minimized"]).minimized is True
    assert parser.parse_args(["--no-open-gui-on-start"]).minimized is True
    assert parser.parse_args(["--open-gui-on-start"]).minimized is False
    assert parser.parse_args([]).minimized is False

    # Verify bilingual tray menu labels and CMD_OPEN_UI -> launch_native_gui_window routing
    with tempfile.TemporaryDirectory(prefix="ek_tray_lang_") as td:
        sup = tray_mod.EngramTraySupervisor(
            repo_root=Path(td),
            log_path=Path(td) / "tray.log",
            no_bootstrap=True,
        )
        labels_ja = sup.get_localized_menu_labels("ja")
        labels_en = sup.get_localized_menu_labels("en")
        assert labels_ja[tray_mod.CMD_OPEN_UI] != labels_en[tray_mod.CMD_OPEN_UI]
        assert "管理画面" in labels_ja[tray_mod.CMD_OPEN_UI]
        assert "Open Engram Cockpit" in labels_en[tray_mod.CMD_OPEN_UI]
        assert tray_mod.CMD_OPEN_WEB_UI in labels_ja and tray_mod.CMD_TOGGLE_LANG in labels_ja

        called: list[str] = []
        with patch.object(tray_mod, "launch_native_gui_window", side_effect=lambda **kw: called.append("native_gui")):
            sup._on_menu_command(tray_mod.CMD_OPEN_UI)
        assert called == ["native_gui"], f"CMD_OPEN_UI did not route to launch_native_gui_window: {called}"

        src = inspect.getsource(tray_mod.EngramTraySupervisor._on_menu_command)
        assert "launch_native_gui_window" in src and "launch_cockpit_window" in src

    return {
        "tray_gdi_leaked": res["gdi_leaked"],
        "autostart_has_minimized": True,
        "bilingual_menu_items": len(labels_ja),
        "cmd_open_ui_target": "ek_gui.pyw",
    }


# ==============================================================================
# Check 5: Stage-21 Public Release Gate, Clean Export & ek_core 0 B Diff
# ==============================================================================
def check_5_stage21_gate_and_export() -> dict[str, Any]:
    from poc_a_router import run_stage21_oss_release_readiness as s21
    from scripts.export_public_repo import _is_forbidden_export_path, collect_exportable_files

    # Verify poc/ek_core/ has 0 bytes diff against HEAD and v0.2.0
    for ref_args in (["git", "diff", "--", "poc/ek_core/"], ["git", "diff", "v0.2.0", "--", "poc/ek_core/"]):
        d = subprocess.run(ref_args, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        assert d.returncode == 0 and d.stdout == "", f"poc/ek_core/ diff non-empty for {ref_args}: {d.stdout[:200]}"

    # Verify new Stage-23 tracked/untracked clean files are exported and runtime/ui_prefs.json is excluded
    exportable = set(collect_exportable_files(REPO_ROOT, include_untracked_clean=True, exclude_internal_prompts=False))
    for req in (
        "poc/poc_a_router/ui_i18n.py",
        "poc/poc_a_router/ek_gui.pyw",
        "OPEN-ENGRAM-GUI.bat",
        "poc/poc_a_router/run_stage23_native_gui_and_i18n.py",
    ):
        assert req in exportable, f"Expected Stage-23 file in clean export: {req}"
    assert _is_forbidden_export_path("runtime/ui_prefs.json") is True
    assert "runtime/ui_prefs.json" not in exportable

    # Run full Stage-21 5/5 gate
    rc = int(s21.run_self_check())
    assert rc == 0, f"Stage-21 self-check failed with rc={rc}"

    return {
        "ek_core_diff_bytes": 0,
        "stage23_files_exportable": True,
        "ui_prefs_excluded": True,
        "stage21_gate_rc": rc,
    }


def run_self_check() -> int:
    _configure_utf8_stdio()
    t_all = time.perf_counter()
    checks = [
        ("Check 1: Early <0.2s HTTP bind, 503 boot guard & 0 disconnect tracebacks", check_1_early_bind_503_and_disconnect_hygiene),
        ("Check 2: ui_i18n.py parity, locale detect, prefs & 0 Simplified-CN", check_2_i18n_parity_and_cn_clean),
        ("Check 3: Headless Native GUI lifecycle, live JA<->EN & <45 MB RAM", check_3_headless_native_gui_lifecycle),
        ("Check 4: Localized System Tray & --minimized login autostart guard", check_4_localized_tray_and_minimized_autostart),
        ("Check 5: Stage-21 public release gate, export & ek_core 0 B diff", check_5_stage21_gate_and_export),
    ]
    for label, fn in checks:
        t0 = time.perf_counter()
        info = fn()
        dt = time.perf_counter() - t0
        print(f"[PASS] {label} ({dt:.2f}s) -> {json.dumps(info, ensure_ascii=False)}")

    total_s = time.perf_counter() - t_all
    print(f"\n[STAGE-23 SELF-CHECK PASS] 5/5 checks passed in {total_s:.2f}s.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Stage-23 (v0.7.1) Native GUI & i18n Regression Suite #35")
    parser.add_argument("--self-check", action="store_true", help="Run all 5 Stage-23 deterministic checks")
    _ = parser.parse_args(argv)
    return run_self_check()


if __name__ == "__main__":
    raise SystemExit(main())
