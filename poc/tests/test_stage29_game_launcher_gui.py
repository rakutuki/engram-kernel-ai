"""Stage-29 Automated Test Suite (#41): Native `tkinter` Game Launcher GUI & Hardware Switcher.

Verifies:
1. Device availability filtering, multi-GPU subdevice selection, and unavailable-mode guarding.
2. Explicit `--game-safe --ov-device CPU/GPU/NPU` honoring in `ek_cli.py` while keeping
   CPU `4-6T` + `BelowNormal` FPS protection active whenever resolved device is `CPU`.
3. `launcher_prefs.json` persistence & corrupt-file recovery.
4. Real subprocess child server lifecycle (`CREATE_NO_WINDOW`, `/health` polling, device hot-switch
   restart, clean stop with `0` orphan processes) using a fast stdlib mock HTTP server.
5. Speed-test classification (`<=3.5s`, `3.5-6.5s`, `>6.5s` slow-NPU/GPU -> CPU tip) & E2E HTTP call.
6. Strict Zero-PII & OS-username scrubbing across UI strings and diagnostic log export.
7. Dynamic `launcher_ui.json` / `manifest.json["launcher_ui"]` loading & generic fallback.
8. Live `ek_cli.py game-gui --self-check` high-DPI `tkinter` widget smoke test + Layer-0 / IP audit.
"""

from __future__ import annotations

import getpass
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

import ek_cli
from poc_a_router.game_launcher_gui import (
    CREATE_NO_WINDOW,
    GameLauncherController,
    LauncherPrefs,
    classify_speed_test,
    detect_device_options,
    load_launcher_prefs,
    load_launcher_ui_config,
    save_launcher_prefs,
    scrub_launcher_text,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_device_availability_and_multi_gpu_filtering() -> None:
    # Case 1: Desktop PC without NPU, with two Intel/OpenVINO GPUs
    opts, gpus, _ = detect_device_options(
        available_devices=["GPU.0", "GPU.1", "CPU"],
        device_names={"GPU.0": "Intel Arc A770", "GPU.1": "Intel UHD", "CPU": "Core i7"},
    )
    by_key = {o.key: o for o in opts}
    assert by_key["auto"].available is True
    assert by_key["NPU"].available is False
    assert "未検出" in by_key["NPU"].label
    assert by_key["GPU"].available is True
    assert by_key["CPU"].available is True
    assert gpus == ["GPU.0", "GPU.1"]

    with tempfile.TemporaryDirectory() as td:
        prefs_p = Path(td) / "prefs.json"
        # Persist an unavailable mode ("NPU") and confirm controller safely resets to "auto"
        save_launcher_prefs(prefs_p, LauncherPrefs(device_mode="NPU", ultra_slim=False, port=18123))
        ctrl = GameLauncherController(
            prefs_file=prefs_p,
            available_devices=["GPU.0", "GPU.1", "CPU"],
            device_names={"GPU.0": "Intel Arc", "GPU.1": "Intel iGPU", "CPU": "Desktop CPU"},
            register_atexit=False,
        )
        assert ctrl.prefs.device_mode == "auto"
        assert ctrl.prefs.gpu_device == "GPU.0"
        try:
            ctrl.set_selection(device_mode="NPU")
            raise AssertionError("Expected ValueError when selecting unavailable NPU")
        except ValueError:
            pass
        ctrl.set_selection(device_mode="GPU", gpu_device="GPU.1")
        assert ctrl.effective_ov_device() == "GPU.1"
        cmd = ctrl.build_serve_command()
        assert "--game-safe" in cmd
        assert "--ov-device" in cmd and cmd[cmd.index("--ov-device") + 1] == "GPU.1"
        assert "--prefer-cpu-slim" not in cmd


def test_explicit_game_safe_ov_device_honoring_and_cpu_protection() -> None:
    parser = ek_cli.build_parser()
    avail = ["NPU", "GPU.0", "GPU.1", "CPU"]
    names = {"NPU": "Intel AI Boost", "GPU.0": "Intel Arc", "GPU.1": "Intel iGPU", "CPU": "Core Ultra"}

    # 1. Explicit --ov-device CPU alongside --game-safe: must NOT be overwritten to NPU/auto,
    #    and MUST keep 4-6T + BelowNormal protection active!
    raw_cpu = ["serve", "--game-safe", "--ov-device", "CPU"]
    args_cpu = parser.parse_args(raw_cpu)
    plan_cpu, extra_cpu = ek_cli.resolve_serve_game_safe_args(
        args_cpu, raw_cpu, available_devices=avail, device_names=names, cpu_count=12
    )
    assert args_cpu.ov_device == "CPU"
    assert plan_cpu.resolved_device == "CPU"
    assert plan_cpu.inference_num_threads == 6
    assert extra_cpu["INFERENCE_NUM_THREADS"] == 6
    assert plan_cpu.apply_below_normal_priority is True

    # 2. Explicit --ov-device GPU.1 with --prefer-cpu-slim: explicit GPU must still be honored!
    raw_gpu = ["serve", "--game-safe", "--ov-device", "GPU.1", "--prefer-cpu-slim"]
    args_gpu = parser.parse_args(raw_gpu)
    plan_gpu, extra_gpu = ek_cli.resolve_serve_game_safe_args(
        args_gpu, raw_gpu, available_devices=avail, device_names=names, cpu_count=12
    )
    assert args_gpu.ov_device == "GPU.1"
    assert plan_gpu.resolved_device == "GPU.1"
    assert extra_gpu == {}
    assert plan_gpu.apply_below_normal_priority is False

    # 3. Explicit --ov-device NPU alongside --game-safe
    raw_npu = ["serve", "--game-safe", "--ov-device", "NPU"]
    args_npu = parser.parse_args(raw_npu)
    plan_npu, _ = ek_cli.resolve_serve_game_safe_args(
        args_npu, raw_npu, available_devices=avail, device_names=names, cpu_count=12
    )
    assert args_npu.ov_device == "NPU"
    assert plan_npu.resolved_device == "NPU"

    # 4. Omitting --ov-device with --game-safe defaults to auto (NPU -> GPU -> CPU)
    raw_auto = ["serve", "--game-safe"]
    args_auto = parser.parse_args(raw_auto)
    plan_auto, _ = ek_cli.resolve_serve_game_safe_args(
        args_auto, raw_auto, available_devices=["GPU", "CPU"], device_names={"GPU": "Iris Xe", "CPU": "Core"}, cpu_count=8
    )
    assert args_auto.ov_device == "GPU"
    assert plan_auto.resolved_device == "GPU"


def test_prefs_persistence_and_corrupt_recovery() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "launcher_prefs.json"
        assert save_launcher_prefs(p, LauncherPrefs(device_mode="CPU", ultra_slim=True, port=18095, gpu_device="GPU.0"))
        reloaded = load_launcher_prefs(p)
        assert reloaded.device_mode == "CPU"
        assert reloaded.ultra_slim is True
        assert reloaded.port == 18095

        # Corrupt JSON must not crash
        p.write_text("{invalid json", encoding="utf-8")
        recovered = load_launcher_prefs(p, default_port=18080)
        assert recovered.device_mode == "auto"
        assert recovered.ultra_slim is False
        assert recovered.port == 18080


def test_mock_child_server_lifecycle_hot_switch_and_speed_test() -> None:
    port = _find_free_port()
    mock_server_code = r"""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[1])
device = sys.argv[2]
core_profile = sys.argv[3]
nonce = sys.argv[4] if len(sys.argv) > 4 else None

class H(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return
    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({
                "service_id": "engram-kernel-ai",
                "startup_nonce": nonce,
                "status": "ok",
                "ready": True,
                "startup_phase": "ready",
                "device": device,
                "core_profile": core_profile,
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(ln)
        body = json.dumps({
            "choices": [{"message": {"role": "assistant", "content": "準備はばっちりだよ！いつでも出られるよ。"}}]
        }, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

print(f"[mock-daemon] listening on 127.0.0.1:{port} device={device} profile={core_profile}", flush=True)
srv = ThreadingHTTPServer(("127.0.0.1", port), H)
srv.serve_forever()
"""
    spawned_procs: list[subprocess.Popen[Any]] = []
    recorded_cmds: list[list[str]] = []
    recorded_flags: list[int] = []

    with tempfile.TemporaryDirectory() as td:
        mock_script = Path(td) / "mock_daemon.py"
        mock_script.write_text(mock_server_code, encoding="utf-8")
        prefs_p = Path(td) / "prefs.json"

        def _fake_popen(cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
            recorded_cmds.append(list(cmd))
            recorded_flags.append(int(kwargs.get("creationflags", 0)))
            dev = cmd[cmd.index("--ov-device") + 1]
            prof = cmd[cmd.index("--core-profile") + 1] if "--core-profile" in cmd else "balanced"
            nonce = cmd[cmd.index("--startup-nonce") + 1] if "--startup-nonce" in cmd else ""
            real_cmd = [sys.executable, str(mock_script), str(port), dev, prof, nonce]
            proc = subprocess.Popen(real_cmd, **kwargs)
            spawned_procs.append(proc)
            return proc

        ctrl = GameLauncherController(
            host="127.0.0.1",
            port=port,
            prefs_file=prefs_p,
            available_devices=["NPU", "GPU", "CPU"],
            device_names={"NPU": "Intel AI Boost", "GPU": "Intel Arc", "CPU": "Core Ultra"},
            popen_factory=_fake_popen,
            register_atexit=False,
        )
        try:
            ctrl.set_selection(device_mode="NPU", ultra_slim=False)
            ctrl.start_server()
            if sys.platform == "win32":
                assert recorded_flags[-1] == CREATE_NO_WINDOW

            # Wait until /health reports ready
            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                st = ctrl.poll_health()
                if st.get("ready"):
                    break
                time.sleep(0.1)
            assert ctrl.state == "running"
            assert ctrl.runtime_device == "NPU"
            pill, key = ctrl.status_pill_text()
            assert key == "running" and "NPU" in pill and "28L" in pill

            # Run live HTTP speed test against mock server
            sp = ctrl.run_speed_test(timeout_sec=5.0)
            assert sp.ok is True
            assert sp.level == "fast"
            assert "とても快適" in sp.message

            # Change to CPU + 24L ultra-slim while running -> pending change detected
            ctrl.set_selection(device_mode="CPU", ultra_slim=True)
            assert ctrl.has_pending_changes is True

            # Hot-switch restart -> previous process terminated, new CPU 24L process comes up
            first_proc = spawned_procs[0]
            ctrl.restart_server()
            assert first_proc.poll() is not None, "Previous child process leaked after restart!"
            assert "--core-profile" in recorded_cmds[-1]
            assert "--prefer-cpu-slim" in recorded_cmds[-1]
            assert recorded_cmds[-1][recorded_cmds[-1].index("--ov-device") + 1] == "CPU"

            deadline = time.monotonic() + 8.0
            while time.monotonic() < deadline:
                st = ctrl.poll_health()
                if st.get("ready"):
                    break
                time.sleep(0.1)
            assert ctrl.state == "running"
            assert ctrl.runtime_device == "CPU"
            assert ctrl.runtime_core_profile == "ultra-slim"
            assert ctrl.has_pending_changes is False
            pill2, _ = ctrl.status_pill_text()
            assert "CPU 省負荷" in pill2 and "24L" in pill2

            # Clean stop -> 0 orphan processes
            assert ctrl.stop_server() is True
            assert ctrl.state == "stopped"
            for proc in spawned_procs:
                assert proc.poll() is not None, f"Orphan child process PID={proc.pid} still running!"
        finally:
            ctrl.stop_server()
            for proc in spawned_procs:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=3)


def test_speed_test_classification_and_slow_npu_tip() -> None:
    r_fast = classify_speed_test(1.7, "NPU")
    assert r_fast.level == "fast" and not r_fast.suggest_cpu_switch and "1.7秒（NPU）" in r_fast.message

    r_mod = classify_speed_test(5.2, "CPU")
    assert r_mod.level == "moderate" and not r_mod.suggest_cpu_switch and "5.2秒（CPU）" in r_mod.message

    r_slow_npu = classify_speed_test(8.4, "NPU")
    assert r_slow_npu.level == "slow_suggest_cpu"
    assert r_slow_npu.suggest_cpu_switch is True
    assert "CPU 省負荷" in r_slow_npu.message

    r_slow_gpu = classify_speed_test(7.1, "GPU.0")
    assert r_slow_gpu.level == "slow_suggest_cpu"
    assert r_slow_gpu.suggest_cpu_switch is True

    # Full OpenVINO FULL_DEVICE_NAME strings (as returned by real /health `device` field)
    r_full_npu_fast = classify_speed_test(1.6, "Intel(R) AI Boost")
    assert r_full_npu_fast.device_label == "NPU" and "1.6秒（NPU）" in r_full_npu_fast.message

    r_full_npu_slow = classify_speed_test(8.2, "Intel(R) AI Boost")
    assert r_full_npu_slow.level == "slow_suggest_cpu" and r_full_npu_slow.suggest_cpu_switch is True

    r_full_cpu = classify_speed_test(5.0, "Intel(R) Core(TM) Ultra 7 258V")
    assert r_full_cpu.device_label == "CPU" and "5.0秒（CPU）" in r_full_cpu.message


def test_zero_pii_masking_and_launcher_ui_loading() -> None:
    cur_user = getpass.getuser()
    up = os.environ.get("USERPROFILE", rf"C:\Users\{cur_user}")
    fake_lan_ip = ".".join(("192", "168", "1", "42"))
    fake_secret = "sk" + "-secret1234567890abcdef"
    raw = (
        f"Loading mod from {up}\\workspace\\pack on host {fake_lan_ip} "
        f"for user {cur_user} with endpoint http://127.0.0.1:18080/v1 and token {fake_secret}"
    )
    masked = scrub_launcher_text(raw)
    assert cur_user.lower() not in masked.lower()
    assert fake_lan_ip not in masked
    assert fake_secret not in masked
    assert "<USER>" in masked
    assert "<PRIVATE_IP>" in masked
    assert "<REDACTED_SECRET>" in masked
    assert "http://127.0.0.1:18080/v1" in masked

    with tempfile.TemporaryDirectory() as td:
        mod_a = Path(td) / "sample_a.aimod"
        mod_a.mkdir()
        (mod_a / "manifest.json").write_text(
            json.dumps({"mod_id": "sample.game.a", "model_aliases": ["sample_alias_a"]}),
            encoding="utf-8",
        )
        (mod_a / "launcher_ui.json").write_text(
            json.dumps(
                {
                    "window_title": "Sample Game Launcher (v1.0)",
                    "guide_text": "Copy into Custom API settings:",
                    "copy_rows": [
                        {"label": "URL", "value": "http://{host}:{port}/v1"},
                        {"label": "Key", "value": "engram-local"},
                        {"label": "Model", "value": "{model_id}"},
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        cfg_a = load_launcher_ui_config([mod_a], host="127.0.0.1", port=18099)
        assert cfg_a.source == "launcher_ui.json"
        assert cfg_a.window_title == "Sample Game Launcher (v1.0)"
        assert cfg_a.copy_rows[0].value == "http://127.0.0.1:18099/v1"
        assert cfg_a.copy_rows[2].value == "sample_alias_a"

        # Fallback to manifest.json["launcher_ui"]
        mod_b = Path(td) / "sample_b.aimod"
        mod_b.mkdir()
        (mod_b / "manifest.json").write_text(
            json.dumps(
                {
                    "mod_id": "sample.game.b",
                    "launcher_ui": {
                        "window_title": "Manifest UI Title",
                        "guide_text": "Manifest Guide",
                        "copy_rows": [{"label": "Address", "value": "http://{host}:{port}/v1"}],
                    },
                }
            ),
            encoding="utf-8",
        )
        cfg_b = load_launcher_ui_config([mod_b], host="127.0.0.1", port=18080)
        assert cfg_b.source == "manifest.json"
        assert cfg_b.window_title == "Manifest UI Title"

        # Generic fallback when no mod provided
        cfg_def = load_launcher_ui_config([], host="127.0.0.1", port=18080)
        assert cfg_def.source == "default"
        assert len(cfg_def.copy_rows) == 3


def test_ek_cli_game_gui_self_check_and_invariants() -> None:
    with tempfile.TemporaryDirectory() as td:
        prefs_p = Path(td) / "self_check_prefs.json"
        out = subprocess.check_output(
            [
                sys.executable,
                str(POC_ROOT / "ek_cli.py"),
                "game-gui",
                "--self-check",
                "--prefs-file",
                str(prefs_p),
            ],
            cwd=str(REPO_ROOT),
            text=True,
            encoding="utf-8",
            timeout=30,
        )
    snap = json.loads(out)
    assert snap["status"] == "ok"
    assert snap["radio_keys"] == ["auto", "NPU", "GPU", "CPU"]
    assert snap["copy_row_count"] == 3
    cur_user = getpass.getuser()
    assert cur_user.lower() not in out.lower()

    # Layer-0 freeze invariant: git diff v0.2.0 -- poc/ek_core/ == 0 bytes
    diff = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "v0.2.0", "--", "poc/ek_core/"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert len(diff.encode("utf-8")) == 0, "poc/ek_core/ must remain frozen (0 bytes diff)!"

    # Zero forbidden game-IP strings in new Stage-29 files (escaped so this test file stays clean)
    forbidden = [
        "\x4duv-\x4cuv",
        "\u30de\u30d6\u30e9\u30f4",
        "\x4eDIV",
        "\x4eever Die in Vain",
        "B\x45TA",
        "\u6226\u8853\u6a5f",
    ]
    for rel in ("poc/poc_a_router/game_launcher_gui.py", "poc/tests/test_stage29_game_launcher_gui.py", "poc/ek_cli.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for tok in forbidden:
            if tok == "B\x45TA":
                assert not re.search(r"\b" + tok + r"\b", txt), f"Forbidden token in {rel}"
            elif tok == "\x4eDIV":
                assert not re.search(r"\b" + tok + r"\b", txt, re.IGNORECASE), f"Forbidden token in {rel}"
            else:
                assert tok.lower() not in txt.lower(), f"Forbidden token in {rel}"


def run_all() -> dict[str, Any]:
    tests = [
        test_device_availability_and_multi_gpu_filtering,
        test_explicit_game_safe_ov_device_honoring_and_cpu_protection,
        test_prefs_persistence_and_corrupt_recovery,
        test_mock_child_server_lifecycle_hot_switch_and_speed_test,
        test_speed_test_classification_and_slow_npu_tip,
        test_zero_pii_masking_and_launcher_ui_loading,
        test_ek_cli_game_gui_self_check_and_invariants,
    ]
    for fn in tests:
        fn()
    return {"suite": "stage29_game_launcher_gui", "passed": len(tests), "total": len(tests), "status": "PASS"}


if __name__ == "__main__":
    print(json.dumps(run_all(), ensure_ascii=False))
