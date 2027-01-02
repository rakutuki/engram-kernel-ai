"""Unit tests for `game_launcher_gui.py` Tier-M mode switching, missing-model guard, and 3D coexistence guidance."""

from __future__ import annotations

import sys
from pathlib import Path

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_a_router.game_launcher_gui import (  # noqa: E402
    GameLauncherController,
    detect_installed_core_profiles,
    load_launcher_prefs,
)


def test_tier_m_4b_switch_persists_and_reroutes_npu_to_gpu(tmp_path: Path) -> None:
    prefs_path = tmp_path / "game_launcher_prefs.json"
    ctrl = GameLauncherController(
        prefs_file=prefs_path,
        available_devices=["NPU", "GPU.0", "CPU"],
        device_names={"NPU": "Intel(R) AI Boost", "GPU.0": "Intel(R) Arc(TM) 140V GPU", "CPU": "Core Ultra"},
        port_check_fn=lambda _h, _p: False,
        installed_core_profiles={
            "balanced": True,
            "ultra-slim": True,
            "tier-m-4b": True,
            "tier-m-8b": False,
        },
        register_atexit=False,
    )
    # Switch from NPU balanced -> tier-m-4b: NPU auto-reroutes to GPU.0
    ctrl.set_selection(device_mode="NPU", core_profile="tier-m-4b", persist=True)
    assert ctrl.effective_ov_device() == "GPU.0"
    cmd = ctrl.build_serve_command()
    assert "--core-profile" in cmd and cmd[cmd.index("--core-profile") + 1] == "tier-m-4b"
    assert "--ov-device" in cmd and cmd[cmd.index("--ov-device") + 1] == "GPU.0"

    # Reload persisted prefs
    reloaded = load_launcher_prefs(prefs_path)
    assert reloaded.core_profile == "tier-m-4b"
    assert reloaded.ultra_slim is False

    # Guidance clearly explains GPU/UMA sharing & auto-reroute
    guide_4b = ctrl.get_core_profile_guidance("tier-m-4b")
    assert guide_4b["installed"] is True
    assert "GPU" in guide_4b["summary_ja"] and "3D" in guide_4b["summary_ja"]

    # Switch back to balanced (NPU): zero GPU load
    ctrl.set_selection(device_mode="NPU", core_profile="balanced", persist=True)
    assert ctrl.effective_ov_device() == "NPU"
    guide_bal = ctrl.get_core_profile_guidance("balanced")
    assert guide_bal["installed"] is True
    assert "NPU" in guide_bal["summary_ja"]


def test_missing_tier_m_8b_blocked_before_spawning_child(tmp_path: Path) -> None:
    spawn_called = {"count": 0}

    def _fake_popen(*_args, **_kwargs):
        spawn_called["count"] += 1
        raise AssertionError("Should never spawn child for missing model profile")

    ctrl = GameLauncherController(
        prefs_file=tmp_path / "prefs.json",
        available_devices=["NPU", "GPU.0", "CPU"],
        port_check_fn=lambda _h, _p: False,
        popen_factory=_fake_popen,
        installed_core_profiles={
            "balanced": True,
            "ultra-slim": True,
            "tier-m-4b": True,
            "tier-m-8b": False,
        },
        register_atexit=False,
    )
    ctrl.set_selection(device_mode="auto", core_profile="tier-m-8b", persist=True)
    assert ctrl.is_core_profile_installed("tier-m-8b") is False
    guide = ctrl.get_core_profile_guidance("tier-m-8b")
    assert guide["installed"] is False
    assert "未導入" in guide["warning_ja"] and "tier-m-8b" in guide["warning_ja"]

    ctrl.start_server()
    assert spawn_called["count"] == 0
    assert ctrl.state == "error"
    assert "未導入" in ctrl.last_error


def test_detect_installed_core_profiles_checks_openvino_xml(tmp_path: Path) -> None:
    # Synthetic ov_models root with only balanced + tier-m-4b installed
    for name in ("qwen3-1.7b-52k-triage-v2-int4-ov", "qwen3-4b-int4-ov"):
        d = tmp_path / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "openvino_model.xml").write_text("<net/>", encoding="utf-8")

    avail = detect_installed_core_profiles(ov_models_root=tmp_path)
    assert avail["balanced"] is True
    assert avail["tier-m-4b"] is True
    assert avail["ultra-slim"] is False
    assert avail["tier-m-8b"] is False
    assert avail["auto"] is True


def test_uninstalled_profile_selection_does_not_pollute_prefs(tmp_path: Path) -> None:
    prefs_path = tmp_path / "game_launcher_prefs.json"
    ctrl = GameLauncherController(
        prefs_file=prefs_path,
        available_devices=["NPU", "GPU.0", "CPU"],
        port_check_fn=lambda _h, _p: False,
        installed_core_profiles={
            "balanced": True,
            "ultra-slim": True,
            "tier-m-4b": True,
            "tier-m-8b": False,
        },
        register_atexit=False,
    )
    ctrl.set_selection(device_mode="NPU", core_profile="balanced", persist=True)
    assert load_launcher_prefs(prefs_path).core_profile == "balanced"

    # Selecting an uninstalled profile shows warning in memory but MUST NOT overwrite prefs on disk
    ctrl.set_selection(device_mode="auto", core_profile="tier-m-8b", persist=True)
    assert ctrl.prefs.core_profile == "tier-m-8b"
    assert load_launcher_prefs(prefs_path).core_profile == "balanced"


def test_startup_falls_back_to_auto_when_saved_prefs_profile_is_uninstalled(tmp_path: Path) -> None:
    prefs_path = tmp_path / "game_launcher_prefs.json"
    prefs_path.write_text(
        '{"device_mode": "auto", "ultra_slim": false, "core_profile": "tier-m-8b", "gpu_device": "GPU.0", "port": 18089}\n',
        encoding="utf-8",
    )
    ctrl = GameLauncherController(
        prefs_file=prefs_path,
        available_devices=["NPU", "GPU.0", "CPU"],
        port_check_fn=lambda _h, _p: False,
        installed_core_profiles={
            "balanced": True,
            "ultra-slim": True,
            "tier-m-4b": True,
            "tier-m-8b": False,
        },
        register_atexit=False,
    )
    assert ctrl.prefs.core_profile == "auto"
    assert ctrl.prefs.ultra_slim is False
    assert load_launcher_prefs(prefs_path).core_profile == "auto"
    assert ctrl.is_core_profile_installed() is True
