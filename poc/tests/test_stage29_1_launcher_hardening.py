"""Stage-29.1 Automated Regression Suite (#42): `.bat` CRLF/ASCII Hygiene & `py -0p` Vendor Python Discovery.

Verifies:
1. Byte-level `.bat`/`.cmd`/`.ps1` hygiene across `engram-kernel-ai` (`0` bare LF bytes,
   `crlf_count > 0`, and `0` non-ASCII bytes in every `.bat`/`.cmd`).
2. `find_compatible_python.py` `py -0p` vendor PEP-514 tag discovery:
   skips bleeding-edge `3.15` and selects `-V:Astral\\CPython3.12.10`.
3. Explicit `--python`, `uv python find`, and `%APPDATA%\\uv\\python\\` discovery fallbacks.
4. `export_public_repo.py` CRLF auto-normalization on export and `bat_crlf_clean` audit gate.
5. Real `cmd.exe /c SETUP-ENGRAM.bat --verify-only --skip-warmup` and `--python` smoke check,
   plus Layer-0 freeze (`0 bytes` diff) and Zero Game-IP invariant.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from scripts.export_public_repo import audit_public_git_repo, export_public_repo
from scripts.find_compatible_python import find_compatible_python, parse_py_0p_output


def test_engram_bat_and_ps1_byte_level_crlf_ascii_audit() -> None:
    tracked = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files", "*.bat", "*.cmd", "*.ps1"],
        text=True,
        encoding="utf-8",
    ).splitlines()
    extra = ["poc/scripts/find_compatible_python.ps1"]
    checked = sorted(set(tracked) | {e for e in extra if (REPO_ROOT / e).is_file()})
    assert "SETUP-ENGRAM.bat" in checked
    assert "START-ENGRAM-GAME.bat" in checked

    for rel in checked:
        raw = (REPO_ROOT / rel).read_bytes()
        assert raw.count(b"\r\n") > 0, f"{rel} has 0 CRLF line endings"
        assert b"\n" not in raw.replace(b"\r\n", b""), f"{rel} contains bare LF (0x0A) bytes"
        if rel.lower().endswith((".bat", ".cmd")):
            assert all(b < 128 for b in raw), f"{rel} contains non-ASCII bytes"

    gitattrs = (REPO_ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "*.bat text eol=crlf" in gitattrs
    assert "*.cmd text eol=crlf" in gitattrs
    assert "*.ps1 text eol=crlf" in gitattrs


def test_py_0p_vendor_astral_cpython312_discovery_skips_315() -> None:
    exe_315 = r"C:\Tools\pythoncore-3.15-64\python.exe"
    exe_312 = r"C:\Tools\uv\cpython-3.12.10-windows-x86_64-none\python.exe"
    fixture = (
        f"-V:3.15[-64] *  {exe_315}\n"
        f" -V:Astral\\CPython3.12.10  {exe_312}\n"
    )

    parsed = parse_py_0p_output(fixture)
    assert len(parsed) == 2
    assert parsed[0].tag == "3.15[-64]" and parsed[0].is_default is True and parsed[0].executable == exe_315
    assert parsed[1].tag == r"Astral\CPython3.12.10" and parsed[1].executable == exe_312

    def _fake_run(cmd: Any) -> str | None:
        if list(cmd) == ["py", "-0p"]:
            return fixture
        return None

    def _fake_probe(exe: str) -> tuple[tuple[int, int, int], int] | None:
        if exe == exe_315:
            return (3, 15, 0), 64
        if exe == exe_312:
            return (3, 12, 10), 64
        return None

    cand = find_compatible_python(
        run_cmd=_fake_run,
        probe_fn=_fake_probe,
        exists_fn=lambda p: p in (exe_315, exe_312),
        glob_fn=lambda _pat: [],
        which_fn=lambda name: exe_315 if name == "python" else None,
        env={},
    )
    assert cand is not None, "Expected vendor Astral\\CPython3.12.10 to be discovered"
    assert cand.executable == exe_312
    assert cand.version == (3, 12, 10)
    assert "Astral\\CPython3.12.10" in cand.source


def test_explicit_python_and_uv_fallback_discovery() -> None:
    exe_uv = r"C:\Apps\uv\python\cpython-3.12.8-windows-x86_64-none\python.exe"
    exe_311 = r"C:\Apps\Python311\python.exe"

    # 1. Explicit --python wins over everything
    cand_exp = find_compatible_python(
        explicit_python=exe_311,
        run_cmd=lambda _c: None,
        probe_fn=lambda p: ((3, 11, 9), 64) if p == exe_311 else None,
        exists_fn=lambda p: p == exe_311,
        glob_fn=lambda _pat: [],
        which_fn=lambda _n: None,
        env={},
    )
    assert cand_exp is not None and cand_exp.executable == exe_311 and cand_exp.source == "explicit"

    # 2. uv python find / APPDATA uv directory fallback when py launcher is absent
    cand_uv = find_compatible_python(
        run_cmd=lambda cmd: exe_uv if list(cmd)[:3] == ["uv", "python", "find"] else None,
        probe_fn=lambda p: ((3, 12, 8), 64) if p == exe_uv else None,
        exists_fn=lambda p: p == exe_uv,
        glob_fn=lambda _pat: [],
        which_fn=lambda n: r"C:\Apps\uv.exe" if n == "uv" else None,
        env={},
    )
    assert cand_uv is not None and cand_uv.executable == exe_uv and cand_uv.version == (3, 12, 8)


def test_export_public_repo_normalizes_bat_crlf_and_audits() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src_repo"
        out = Path(td) / "pub_repo"
        src.mkdir()
        (src / "runtime").mkdir()

        # Populate minimal required public files + an LF-only .bat file
        for req in (
            "LICENSE",
            "NOTICE",
            "README.md",
            "README.ja.md",
            "requirements-runtime.txt",
            "runtime/gateway_config.example.json",
            "runtime/models_manifest.json",
        ):
            (src / req).write_text("ok\n", encoding="utf-8")
        # Deliberately write LF-only SETUP-ENGRAM.bat in source
        (src / "SETUP-ENGRAM.bat").write_bytes(b"@echo off\necho hello\nexit /b 0\n")

        subprocess.check_call(["git", "-C", str(src), "init", "-b", "main"], stdout=subprocess.DEVNULL)
        subprocess.check_call(["git", "-C", str(src), "config", "user.name", "test"], stdout=subprocess.DEVNULL)
        subprocess.check_call(["git", "-C", str(src), "config", "user.email", "t@example.com"], stdout=subprocess.DEVNULL)
        subprocess.check_call(["git", "-C", str(src), "add", "-A"], stdout=subprocess.DEVNULL)
        subprocess.check_call(["git", "-C", str(src), "commit", "-m", "init"], stdout=subprocess.DEVNULL)

        res = export_public_repo(src, out, overwrite=True)
        assert res["audit"]["passed"] is True
        assert res["audit"]["checks"]["bat_crlf_clean"] is True
        exported_raw = (out / "SETUP-ENGRAM.bat").read_bytes()
        assert exported_raw.count(b"\r\n") == 3
        assert b"\n" not in exported_raw.replace(b"\r\n", b"")

        # Now corrupt the exported .bat with bare LF and confirm audit catches it
        (out / "SETUP-ENGRAM.bat").write_bytes(b"@echo off\necho bad\n")
        bad_audit = audit_public_git_repo(out)
        assert bad_audit["passed"] is False
        assert bad_audit["checks"]["bat_crlf_clean"] is False


def test_setup_engram_bat_cmd_smoke_and_invariants() -> None:
    if sys.platform == "win32":
        cp = subprocess.run(
            ["cmd.exe", "/c", str(REPO_ROOT / "SETUP-ENGRAM.bat"), "--python", sys.executable, "--verify-only", "--skip-warmup"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
        assert cp.returncode == 0, f"SETUP-ENGRAM.bat failed ({cp.returncode}): {cp.stdout}\n{cp.stderr}"
        assert "The system cannot find the batch label" not in cp.stderr

    # Layer-0 freeze check
    diff = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "v0.2.0", "--", "poc/ek_core/"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert len(diff.encode("utf-8")) == 0

    # Zero Game-IP in new Stage-29.1 files
    forbidden = ["\x4duv-\x4cuv", "\u30de\u30d6\u30e9\u30f4", "\x4eDIV", "\x4eever Die in Vain", "B\x45TA", "\u6226\u8853\u6a5f"]
    for rel in (
        "SETUP-ENGRAM.bat",
        "poc/scripts/find_compatible_python.py",
        "poc/scripts/find_compatible_python.ps1",
        "poc/scripts/export_public_repo.py",
        "poc/tests/test_stage29_1_launcher_hardening.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for tok in forbidden:
            if tok == "B\x45TA":
                assert not re.search(r"\b" + tok + r"\b", txt), f"Forbidden token in {rel}"
            elif tok == "\x4eDIV":
                assert not re.search(r"\b" + tok + r"\b", txt, re.IGNORECASE), f"Forbidden token in {rel}"
            else:
                assert tok.lower() not in txt.lower(), f"Forbidden token in {rel}"


def test_clean_runtime_imports_without_torch_or_studio_deps() -> None:
    """Verify runtime CLI, daemon, GUI, and pure-data tools run with zero torch/studio deps."""
    probe_code = """
import importlib, sys
from pathlib import Path

poc_root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(poc_root))

BLOCKED = {
    "torch", "nncf", "huggingface_hub", "peft",
    "datasets", "scipy", "optimum", "accelerate", "bitsandbytes",
}

class _BlockOptionalFinder:
    def find_spec(self, fullname, path=None, target=None):
        top = fullname.split(".")[0]
        if top in BLOCKED:
            raise ModuleNotFoundError(f"Simulated clean runtime: No module named '{top}'", name=top)
        return None

sys.meta_path.insert(0, _BlockOptionalFinder())

# 1. Lazy isolation: importing a lightweight submodule must NOT eagerly load ek_daemon
import poc_a_router.cjk_purity_gate as cjk
assert "poc_a_router.ek_daemon" not in sys.modules, "poc_a_router eagerly imported ek_daemon"
assert cjk.find_qwenese_chars("テスト") == []

# 2. Pure runtime modules must import cleanly without torch/nncf/etc.
for mod in (
    "ek_core",
    "ek_core.aimod_loader",
    "ek_core.engine_hal",
    "poc_b_socket",
    "poc_b_socket.backbone_profiles",
    "poc_b_socket.npu_speculative_turbo",
    "poc_b_socket.ov_lora_runtime",
    "poc_a_router",
    "poc_a_router.studio_service",
    "poc_a_router.ek_daemon",
    "poc_a_router.game_launcher_gui",
    "poc_a_router.ek_mcp_server",
    "poc_a_router.ui_i18n",
    "scripts.bootstrap_models",
    "scripts.mod_studio",
    "ek_cli",
):
    importlib.import_module(mod)

# 3. Package-level lazy re-exports stay intact
import poc_a_router, poc_b_socket
for sym in poc_a_router.__all__:
    assert getattr(poc_a_router, sym) is not None
assert len(poc_b_socket.BACKBONE_PROFILES) > 0

# 4. PyTorch-only symbols raise ModuleNotFoundError('torch') only when explicitly accessed
try:
    _ = poc_b_socket.EngramKernelGraft
    raise AssertionError("Expected ModuleNotFoundError for torch-only EngramKernelGraft")
except ModuleNotFoundError as exc:
    assert exc.name == "torch"

# 5. CLI --help and game-gui --self-check succeed cleanly without torch
import ek_cli
assert ek_cli.main(["game-gui", "--self-check"]) == 0
try:
    ek_cli.main(["--help"])
except SystemExit as exc:
    assert exc.code == 0
print("CLEAN_RUNTIME_TORCH_FREE_OK")
"""
    cp = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", probe_code, str(POC_ROOT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    assert cp.returncode == 0, f"Torch-free runtime probe failed ({cp.returncode}):\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}"
    assert "CLEAN_RUNTIME_TORCH_FREE_OK" in cp.stdout


def test_jinja2_in_requirements_and_zero_jinja2_chat_fallback() -> None:
    """Verify requirements-runtime.txt includes jinja2 AND DirectHALCoreAdapter works even without jinja2."""
    req_txt = (REPO_ROOT / "requirements-runtime.txt").read_text(encoding="utf-8")
    assert re.search(r"(?im)^jinja2\b", req_txt), "requirements-runtime.txt must declare jinja2"

    from poc_a_router.hal_core_adapter import DirectHALCoreAdapter

    msgs = [
        {"role": "system", "content": "テスト指示"},
        {"role": "user", "content": "調子はどう？"},
    ]
    no_think = DirectHALCoreAdapter._render_qwen3_chatml_fallback(msgs, enable_thinking=False)
    think = DirectHALCoreAdapter._render_qwen3_chatml_fallback(msgs, enable_thinking=True)
    assert no_think == (
        "<|im_start|>system\nテスト指示<|im_end|>\n"
        "<|im_start|>user\n調子はどう？<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert think == (
        "<|im_start|>system\nテスト指示<|im_end|>\n"
        "<|im_start|>user\n調子はどう？<|im_end|>\n"
        "<|im_start|>assistant\n"
    )

    # Verify fallback activates transparently when backend.format_chat_prompt raises ImportError('... jinja2 ...')
    from ek_core.engine_hal import OpenVINOEngineBackend

    class _NoJinjaOVBackend(OpenVINOEngineBackend):
        def __init__(self) -> None:
            pass

        def format_chat_prompt(self, messages: Any, enable_thinking: bool = False) -> str:
            raise ImportError("apply_chat_template requires jinja2 to be installed.")

    adapter = object.__new__(DirectHALCoreAdapter)
    adapter.backend = _NoJinjaOVBackend()
    assert adapter._format_chat_prompt_safe(msgs, enable_thinking=False) == no_think
    assert adapter._format_chat_prompt_safe(msgs, enable_thinking=True) == think


def test_roleplay_anti_loop_persona_hygiene_and_small_npu_auto_avoid() -> None:
    """Verify v0.10.5 anti-self-repetition guard, mood-tag boilerplate isolation, and small NPU 3720 auto-avoid."""
    from poc_a_router.device_resolver import resolve_game_safe_profile
    from poc_a_router.persona_bridge import PersonaBridge
    from poc_a_router.roleplay_engine import RoleplayWorldEngine, _needs_quality_retry

    # 1. Mood-tag list `[shy]` & negated `"No pending romance events."` must NOT trigger nervous or intimacy=2
    bridge = PersonaBridge()
    sys_prompt = (
        "Start your reply with one mood tag ([neutral] [happy] [shy] [sad] [annoyed] [surprised] [serious]).\n"
        "WHO YOU ARE:\n"
        "1st Lt. Clara, calm steady veteran officer.\n"
        "EARLIER CONVERSATIONS:\n"
        "No pending romance events.\n"
    )
    p = bridge.distill(sys_prompt, [{"role": "user", "content": "調子はどうだ？"}])
    assert p.personality_key == "steady", f"Expected steady, got {p.personality_key}"
    assert p.intimacy_stage <= 1, f"Expected intimacy<=1, got {p.intimacy_stage}"

    # 2. Self-repetition guard must detect verbatim & prefix echo of prior assistant turns
    prev = ["[shy] え、その、どうしたの？あ、そっちにこだわって…"]
    bad_exact, reason_exact = _needs_quality_retry(
        "[shy] え、その、どうしたの？あ、そっちにこだわって…",
        "機体の調子はどうだ？",
        p,
        prev_assistant_replies=prev,
    )
    assert bad_exact and reason_exact.startswith("self_repetition")

    bad_short, reason_short = _needs_quality_retry("[shy] どうした？", "さっきの出撃のことだけど……", p)
    assert bad_short and reason_short == "degenerate_stub:ultra_short"

    # 3. Conversation window must deduplicate repeated assistant echoes
    dup_msgs = [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "え、その、どうしたの？あ、そっちにこだわって…"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "え、その、どうしたの？あ、そっちにこだわって…"},
        {"role": "user", "content": "q3"},
    ]
    win = RoleplayWorldEngine._build_conversation_window(dup_msgs)
    asst_items = [m for m in win if m["role"] == "assistant"]
    assert len(asst_items) <= 1, f"Expected deduplicated assistant window, got {asst_items}"

    # 4. Small NPU (arch 3720) auto-avoids to CPU in `auto` mode, while explicit `NPU` is still honored
    plan_auto = resolve_game_safe_profile(
        "auto",
        available_devices=["NPU", "CPU"],
        device_names={"NPU": "Intel(R) AI Boost", "CPU": "Intel Core Ultra"},
        npu_arch_override=3720,
    )
    assert plan_auto.resolved_device == "CPU", f"Expected CPU fallback for arch 3720, got {plan_auto}"

    plan_lunar = resolve_game_safe_profile(
        "auto",
        available_devices=["NPU", "CPU"],
        device_names={"NPU": "Intel(R) AI Boost", "CPU": "Intel Core Ultra"},
        npu_arch_override=4000,
    )
    assert plan_lunar.resolved_device == "NPU", f"Expected NPU for arch 4000, got {plan_lunar}"

    plan_explicit = resolve_game_safe_profile(
        "NPU",
        available_devices=["NPU", "CPU"],
        device_names={"NPU": "Intel(R) AI Boost", "CPU": "Intel Core Ultra"},
        npu_arch_override=3720,
    )
    assert plan_explicit.resolved_device == "NPU", f"Expected explicit NPU to be honored, got {plan_explicit}"


def test_opening_line_tone_inference_narration_and_stray_english_filters() -> None:
    """Verify v0.10.6 opening-line male/hothead/casual inference, unquoted narration strip, English & register guards."""
    from poc_a_router.persona_bridge import PersonaBridge
    from poc_a_router.roleplay_engine import _needs_quality_retry, sanitize_roleplay_reply

    bridge = PersonaBridge()
    gen_sys = (
        "You are a fighter pilot. Start with a mood tag ([neutral] [happy] [shy] [sad]).\n"
        "WHO YOU ARE: 2nd Lt. Viper, generated unit member."
    )
    msgs = [
        {"role": "system", "content": gen_sys},
        {"role": "assistant", "content": "次の出撃じゃお前の撃破数を抜いてやる。見てろよ。"},
        {"role": "user", "content": "調子はどうだ？"},
    ]
    p = bridge.distill(gen_sys, msgs)
    assert p.gender == "male", f"Expected male from opening line, got {p.gender}"
    assert p.personality_key == "hothead", f"Expected hothead from opening line, got {p.personality_key}"
    assert p.speech_register == "casual", f"Expected casual register, got {p.speech_register}"
    assert "敬語" in p.distilled_system_ja

    # Unquoted narration sentence stripping
    cleaned_n, meta_n = sanitize_roleplay_reply(
        "[sad] あなたのことを思いながら、少し寂しそうに言う。あの戦いには忘れられないことがあったんだ。",
        persona=p,
        user_query="さっきの出撃のことだけど……",
    )
    assert "寂しそうに言う" not in cleaned_n, f"Narration leaked: {cleaned_n}"
    assert "あの戦いには忘れられないことがあったんだ" in cleaned_n
    assert meta_n["narration_detected"] is True

    # Stray lowercase English prose cleanup + retry detection
    bad_en, reason_en = _needs_quality_retry("[neutral] 今 war の終わりには何をするんだ？", "戦争が終わったら？", p)
    assert bad_en and reason_en == "english_word_leak"
    cleaned_en, _ = sanitize_roleplay_reply("[neutral] 今 war の終わりには何をするんだ？", persona=p)
    assert "war" not in cleaned_en and "戦争" in cleaned_en

    # Polite & feminine register drift detection on casual male character
    bad_pol, reason_pol = _needs_quality_retry("[neutral] 今宵も良い眠れましたね。ごめんなさい。", "調子はどうだ？", p)
    assert bad_pol and reason_pol == "register_drift:polite_on_casual"
    bad_fem, reason_fem = _needs_quality_retry("[neutral] そんなことで戦えないってことはないわ。", "故郷のことを教えて。", p)
    assert bad_fem and reason_fem in ("register_drift:feminine_on_male", "register_drift:intra_reply_clash")


def run_all() -> dict[str, Any]:
    tests = [
        test_engram_bat_and_ps1_byte_level_crlf_ascii_audit,
        test_py_0p_vendor_astral_cpython312_discovery_skips_315,
        test_explicit_python_and_uv_fallback_discovery,
        test_export_public_repo_normalizes_bat_crlf_and_audits,
        test_setup_engram_bat_cmd_smoke_and_invariants,
        test_clean_runtime_imports_without_torch_or_studio_deps,
        test_jinja2_in_requirements_and_zero_jinja2_chat_fallback,
        test_roleplay_anti_loop_persona_hygiene_and_small_npu_auto_avoid,
        test_opening_line_tone_inference_narration_and_stray_english_filters,
    ]
    for fn in tests:
        fn()
    return {"suite": "stage29_1_launcher_hardening", "passed": len(tests), "total": len(tests), "status": "PASS"}


if __name__ == "__main__":
    print(json.dumps(run_all(), ensure_ascii=False))
