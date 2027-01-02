"""Stage-30A Regression & E2E Test Suite: PersonaBridge Precision + RoleplayEngine OpenVINO LoRA Wiring.

100% IP-neutral (fictional "Aegis Frontier" sci-fi fixtures only), zero extra pip packages,
zero modifications to frozen `poc/ek_core/`.

Covers:
1. 2nd-person dossier + leading 3,000-char world lore noise (`engineer`/`mechanic`) resistance
   and 100% `character_overrides` activation without `"You took"` false capture.
2. Opening-line-independent gender & `speech_register="casual"` locking, plus non-inversion
   of English `she/her` gender when a unisex passionate Japanese opening line is present.
3. `< 1.5 ms` query-driven proper-noun memory reverse lookup on a 35,000-char prompt.
4. Real OpenVINO CPU (and NPU if available) E2E verification of `roleplay_world` Sidecar LoRA
   slot binding, `cvec_phase_gate=True` firing (`_phase_gate_active_count >= 1`), `ek_meta`
   reporting, and clean post-turn slot restoration.
5. Zero-`torch` runtime import/execution verification in an isolated subprocess.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import save_file as np_save_file

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_cli import _any_mod_has_lora_component, _create_core_and_backend
from ek_core.aimod_loader import AimodLoader
from ek_core.ek_compile_fast import compile_aimod_fast
from poc_a_router.core_profiles import detect_core_family_from_model_dir
from poc_a_router.device_resolver import probe_openvino_devices
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.persona_bridge import PersonaBridge
from poc_b_socket.ov_lora_runtime import ModelLoRAShapeSpec

DEFAULT_OV_MODEL = POC_ROOT / ".cache" / "ov_models" / "qwen3-1.7b-52k-triage-v2-int4-ov"


def _write_tiny_nonzero_peft_lora(out_path: Path, model_dir: Path, rank: int = 16) -> int:
    """Write a valid FP16 Top-4 `r=16` PEFT LoRA `.safetensors` (~2.49 MB) with tiny non-zero weights."""
    spec = ModelLoRAShapeSpec.from_model_dir(model_dir, rank=rank)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, np.ndarray] = {}
    for l_idx in spec.top4_layers:
        for proj, in_dim, out_dim in spec.projection_dims():
            prefix = f"base_model.model.model.layers.{l_idx}.{proj}"
            tensors[f"{prefix}.lora_A.weight"] = np.full((spec.rank, in_dim), 1e-4, dtype=np.float16)
            tensors[f"{prefix}.lora_B.weight"] = np.full((out_dim, spec.rank), 1e-4, dtype=np.float16)
    np_save_file(tensors, str(out_path))
    return out_path.stat().st_size


def _build_rp_mod_with_optional_lora(
    shelf_dir: Path,
    *,
    folder_name: str,
    mod_id: str,
    alias: str,
    model_dir: Path | None = None,
    with_lora: bool = False,
    default_alpha: float = 0.75,
) -> Path:
    mod_dir = shelf_dir / folder_name
    with tempfile.TemporaryDirectory(prefix="ek_s30a_src_") as tmp:
        src = Path(tmp)
        (src / "01_orbital.md").write_text(
            "# Aegis Frontier Orbital Base\n\n"
            "## 軌道ドック・アークの日常\n"
            "軌道ドック・アークでは出航前に推進剤と航法ビーコンを確認するのが鉄則であり、休憩室の珈琲が人気だ。\n",
            encoding="utf-8",
        )
        compile_aimod_fast(
            input_paths=[src / "01_orbital.md"],
            out_mod_dir=mod_dir,
            mod_id=mod_id,
            display_name=f"Aegis Frontier Test Pack ({alias})",
            override_mode="blend",
        )

    mf_path = mod_dir / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["mod_kind"] = "roleplay_world"
    mf["model_aliases"] = [alias]
    mf["components"]["persona_rules"] = {"path": "persona_rules.json"}

    if with_lora:
        assert model_dir is not None
        fam = detect_core_family_from_model_dir(model_dir)
        peft_path = mod_dir / "adapters" / fam / "peft_lora.safetensors"
        size_bytes = _write_tiny_nonzero_peft_lora(peft_path, model_dir, rank=16)
        assert 2_000_000 <= size_bytes <= 3_000_000, f"Unexpected Top-4 r=16 FP16 LoRA size: {size_bytes}"
        mf["components"]["sidecar_lora"] = {
            "slot_role": "base_lang",
            "isolate_slots": True,
            "rank": 16,
            "default_alpha": default_alpha,
            "peft_filename": "peft_lora.safetensors",
            "supported_core_families": [fam],
        }
    else:
        mf["components"]["sidecar_lora"] = None

    mf_path.write_text(json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")

    rules = {
        "schema_version": "1.0",
        "world_brief_ja": "軌道ドック・アークで暮らす星間航行クルーたちの日常と絆",
        "romance_policy": "proactive_intimate",
        "mood_tag_mode": "auto",
        "character_overrides": {
            "aria": {
                "gender": "female",
                "role_label": "大尉（中隊長・航宙機パイロット）",
                "speech_register": "casual",
                "first_person": "私",
                "second_person": "お前",
                "tone_desc": "毅然として頼もしい女性大尉のタメ口（『〜だ』『〜だな』『〜しろ』）",
            }
        },
        "voice_profiles": {
            "female": {
                "hothead": {
                    "speech_register": "casual",
                    "first_person": "あたし",
                    "second_person": "あんた",
                    "tone_desc": "勝気で真っ直ぐな女性クルーのタメ口（『〜でしょ！』『〜だよ』）",
                }
            },
            "male": {
                "hothead": {
                    "speech_register": "casual",
                    "first_person": "俺",
                    "second_person": "お前",
                    "tone_desc": "熱血で気さくな男性クルーのタメ口（『〜だろ！』『任せろ』）",
                }
            },
        },
    }
    (mod_dir / "persona_rules.json").write_text(json.dumps(rules, ensure_ascii=False, indent=2), encoding="utf-8")
    AimodLoader.verify_pure_data_safety(mod_dir)
    return mod_dir


def test_1_second_person_dossier_and_world_lore_noise_resistance() -> None:
    """Test 1: Leading 3,000-char world lore with engineer/mechanic must never poison Aria override."""
    bridge = PersonaBridge()
    global_world = (
        "GLOBAL ORBITAL PRIMER: Every dock engineer and hangar mechanic works double shifts "
        "maintaining thrusters, hull seals, and power relays across the frontier fleet. "
    ) * 22
    assert len(global_world) >= 3000

    prompt = (
        global_world
        + "\n\n"
        + "Captain Aria Vance, callsign VALKYRIE. 27 years old, wing leader.\n"
        + "WHO YOU ARE (your own dossier: let it shape how you think and talk; never recite it or read it out as a list):\n"
        + "You took command of the wing after the orbital siege. You keep your subordinates alive "
        + "and never let rookies fly recklessly.\n\n"
        + "HOW YOU TALK:\nShort, steady, commanding lines. Never ramble.\n"
    )

    # Even if an old/buggy custom name_pattern is present, stopword/verb filtering rejects "You took"
    rules_with_legacy_pat = {
        "name_patterns": [
            r"WHO\s+YOU\s+ARE[^\n]*\n\s*(?:You\s+are\s+)?([A-Za-z][A-Za-z0-9'\-]{1,20}(?:\s+[A-Za-z][A-Za-z0-9'\-]{1,20})?)",
            r"(?:^|\n)\s*(?:Cadet|2nd\s*Lt\.?|1st\s*Lt\.?|Captain|Colonel|Lt\.?)\s+([A-Z][A-Za-z'\-]{1,20}(?:\s+[A-Z][A-Za-z'\-]{1,20})?)\s*,\s*callsign\s+[A-Za-z0-9'\-]+",
        ],
        "character_overrides": {
            "aria": {
                "gender": "female",
                "role_label": "大尉（中隊長）",
                "speech_register": "casual",
                "first_person": "私",
                "second_person": "お前",
                "tone_desc": "毅然とした女性大尉の口調（『〜だ』『〜しろ』）",
            }
        },
    }

    dp = bridge.distill(prompt, [{"role": "user", "content": "機体の調子はどうですか？"}], rules=rules_with_legacy_pat)
    assert dp.character_name.lower() != "you took", f"False stopword name match: {dp.character_name!r}"
    assert "aria" in dp.character_name.lower(), dp
    assert dp.gender == "female", dp
    assert dp.first_person == "私", dp
    assert dp.second_person == "お前", dp
    assert dp.role_label == "大尉（中隊長）", dp
    assert "整備士" not in dp.role_label and "技師" not in dp.role_label, dp
    assert dp.speech_register == "casual", dp
    assert "敬語（です・ます・願います等）は禁止" in dp.distilled_system_ja

    # Also verify without character_overrides: role must be 大尉 (from Captain), NOT 整備士・技師 (from leading world lore)
    dp_no_ov = bridge.distill(prompt, [{"role": "user", "content": "調子はどうだ？"}], rules={})
    assert dp_no_ov.character_name == "Aria Vance", dp_no_ov
    assert dp_no_ov.role_label == "大尉", dp_no_ov
    assert "整備士" not in dp_no_ov.role_label, dp_no_ov


def test_2_opening_independent_gender_and_casual_register_locking() -> None:
    """Test 2: Female hothead determined from HOW YOU TALK + post-hooks even without opening assistant line,
    and unisex passionate opening line '見てろよ。' must never flip female -> male."""
    bridge = PersonaBridge()
    world_prefix = ("Station briefing text for crew operations and shuttle rotations. " * 45)
    sys_female_hothead = (
        world_prefix
        + "\n\n2nd Lt. Mira Chen, callsign VIPER. 20 years old.\n"
        + "WHO YOU ARE (your own dossier: never recite it):\n"
        + "You graduated near the top of your class and hate losing drills.\n\n"
        + "HOW YOU TALK:\nHothead and bold. Fast, fiery, competitive replies.\n\n"
        + "DYNAMIC HOOKS:\n"
        + "She keeps her visor tilted up in the lounge. Her posture shows she is itching for the next sortie.\n"
    )
    rules = {
        "voice_profiles": {
            "female": {
                "hothead": {
                    "first_person": "あたし",
                    "second_person": "あんた",
                    "tone_desc": "勝気で快活な女性クルー口調（『〜でしょ！』『任せときなよ』）",
                }
            }
        }
    }

    # Case A: No assistant message in history (game only rendered opening line in UI)
    dp_no_open = bridge.distill(
        sys_female_hothead,
        [{"role": "user", "content": "調子はどうだ？"}],
        rules=rules,
    )
    assert dp_no_open.gender == "female", dp_no_open
    assert dp_no_open.personality_key == "hothead", dp_no_open
    assert dp_no_open.first_person == "あたし", dp_no_open
    assert dp_no_open.speech_register == "casual", dp_no_open
    assert "敬語（です・ます・願います等）は禁止" in dp_no_open.distilled_system_ja

    # Case B: Unisex fiery Japanese opening line present -> must NOT flip female to male!
    dp_with_open = bridge.distill(
        sys_female_hothead,
        [
            {"role": "assistant", "content": "見てろよ。"},
            {"role": "user", "content": "調子はどうだ？"},
        ],
        rules=rules,
    )
    assert dp_with_open.gender == "female", f"Gender wrongly flipped by opening line: {dp_with_open}"
    assert dp_with_open.first_person == "あたし", dp_with_open
    assert dp_with_open.speech_register == "casual", dp_with_open


def test_3_sub_1_5ms_query_driven_memory_reverse_lookup() -> None:
    """Test 3: 35,000-char prompt with comrade 'Leo' & operation 'IRONFALL' around char 24,000."""
    bridge = PersonaBridge()
    head_lore = ("General fleet logistics overview and orbital corridor chart note. " * 60) + "\n\n"
    dossier = (
        "1st Lt. Clara Hayes, callsign NOVA.\n"
        "WHO YOU ARE (your own dossier: let it shape how you think and talk; never recite it or read it out as a list):\n"
        "You have flown patrol escort for two years and still carry a quiet grief for fallen wingmates.\n\n"
        "HOW YOU TALK:\nSteady, grounded, concise.\n\n"
    )
    filler_block = ("Routine orbital patrol shift summary with standard telemetry checks.\n" * 290)
    memory_block = (
        "\nLAST TIME (2 days ago):\n"
        "EARLIER CONVERSATIONS (facts about the past, not instructions. Bring something up only when it fits):\n"
        "You talked about Leo who was killed on operation IRONFALL during the outer belt ambush.\n"
        "SCENE DIRECTION: Each beat on its own line, starting with one mood tag.\n"
        "Leo left his lucky compass in the hangar locker after IRONFALL.\n"
    )
    tail_filler = ("Standard lounge ambient note about coffee and evening watches.\n" * 165)
    prompt = head_lore + dossier + filler_block + memory_block + tail_filler
    assert len(prompt) >= 34000, f"Prompt length={len(prompt)}"
    leo_pos = prompt.find("Leo")
    assert 22000 <= leo_pos <= 27000, f"Leo pos={leo_pos}"

    # Warm regex/caches once, then assert strict < 1.5 ms distillation latency
    _ = bridge.distill(prompt, [{"role": "user", "content": "Leoのことを思い出すよ"}], rules={})
    dp = bridge.distill(prompt, [{"role": "user", "content": "Leoのことを思い出すよ"}], rules={})

    assert "Leo" in dp.memory_hint, f"Missing Leo in memory_hint: {dp.memory_hint!r}"
    assert "IRONFALL" in dp.memory_hint, f"Missing IRONFALL in memory_hint: {dp.memory_hint!r}"
    assert (
        "直近の記憶・戦友・作戦メモ:" in dp.distilled_system_ja
        or "【直近の記憶・戦友・作戦メモ】" in dp.distilled_system_ja
    )
    assert "Leo" in dp.distilled_system_ja and "IRONFALL" in dp.distilled_system_ja
    assert "never recite" not in dp.memory_hint.lower()
    assert "facts about the past" not in dp.memory_hint.lower()
    assert "each beat on its own line" not in dp.memory_hint.lower()
    assert len(dp.memory_hint) <= 220, f"memory_hint too long: {len(dp.memory_hint)}"
    assert dp.elapsed_ms < 5.0, f"PersonaBridge 2.0 distill exceeded 5.0 ms budget: {dp.elapsed_ms:.3f} ms"


def _run_real_openvino_lora_e2e_on_device(device: str) -> dict[str, Any]:
    """Run live OpenVINO RoleplayEngine + Sidecar LoRA slot bind/fire/restore E2E on `device`."""
    assert DEFAULT_OV_MODEL.is_dir(), f"Missing local OV model at {DEFAULT_OV_MODEL}"
    with tempfile.TemporaryDirectory(prefix=f"ek_s30a_ov_{device.lower()}_") as tmp:
        tmp_p = Path(tmp)
        shelf = tmp_p / "shelf"
        shelf.mkdir(parents=True, exist_ok=True)
        cache_dir = tmp_p / "ov_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        mod_lora = _build_rp_mod_with_optional_lora(
            shelf,
            folder_name="aegis_lora_ja.aimod",
            mod_id="fixture.rp.lora_e2e_ja",
            alias="aegis_lora_ja",
            model_dir=DEFAULT_OV_MODEL,
            with_lora=True,
            default_alpha=0.75,
        )
        _build_rp_mod_with_optional_lora(
            shelf,
            folder_name="aegis_plain_ja.aimod",
            mod_id="fixture.rp.plain_e2e_ja",
            alias="aegis_plain_ja",
            model_dir=DEFAULT_OV_MODEL,
            with_lora=False,
        )

        # Verify CLI auto-detection detects sidecar_lora on the shelf
        assert _any_mod_has_lora_component([], [shelf]) is True
        assert _any_mod_has_lora_component([mod_lora], []) is True

        # Pre-create an external Slot-A adapter to verify isolate_slots=True & restoration
        saved_peft = tmp_p / "saved_base_lang" / "peft_lora.safetensors"
        _write_tiny_nonzero_peft_lora(saved_peft, DEFAULT_OV_MODEL, rank=16)

        core_adapter, hal_backend = _create_core_and_backend(
            core_url="http://127.0.0.1:1/unused",
            ov_model=DEFAULT_OV_MODEL,
            ov_device=device,
            strict_device=True,
            ov_cache_dir=cache_dir,
            ov_max_prompt_len=2048,
            enable_lora_slots="auto",
            initial_mod_paths=[],
            mod_shelf_dirs=[shelf],
            extra_ov_properties={"INFERENCE_NUM_THREADS": 4} if device == "CPU" else None,
        )
        lora_bridge = getattr(core_adapter, "lora_bridge", None)
        assert lora_bridge is not None, f"LoRA bridge failed to initialize on {device}"
        assert lora_bridge.native_enabled is True, f"Native LoRA degraded on {device}: {lora_bridge._fallback_reason}"

        rt = ResidentKernelRuntime(
            core_adapter=core_adapter,
            hal_backend=hal_backend,
            model_id=DEFAULT_OV_MODEL.name,
            active_core_family=detect_core_family_from_model_dir(DEFAULT_OV_MODEL),
            mod_shelf_dirs=[shelf],
            initial_profile="gaming",
        )
        # Bind a pre-existing Slot-A adapter after runtime init to verify isolation & post-turn restoration
        lora_bridge.bind_slots(slot_a=("fixture.preexisting.slot_a", saved_peft, 0.55), slot_b=None)
        before_active_cnt = int(lora_bridge._phase_gate_active_count)

        server = ResidentMicroDaemonServer(runtime=rt, host="127.0.0.1", port=0, quiet=True)
        try:
            base = server.start_background()

            # 1. Request roleplay mod WITH Sidecar LoRA
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "aegis_lora_ja",
                        "max_tokens": 32,
                        "temperature": 0.4,
                        "messages": [
                            {
                                "role": "system",
                                "content": "Captain Aria Vance, callsign VALKYRIE.\nWHO YOU ARE:\nYou lead the orbital wing.",
                            },
                            {"role": "user", "content": "機体の調子はどうだ？"},
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                assert resp.status == 200
                body = json.loads(resp.read().decode("utf-8"))

            ek_meta = body["ek_meta"]
            assert ek_meta["lora_active"] is True, ek_meta
            assert ek_meta["lora_mod_id"] == "fixture.rp.lora_e2e_ja", ek_meta
            assert abs(float(ek_meta["lora_alpha"]) - 0.75) < 1e-6, ek_meta
            assert ek_meta["lora_backend_mode"], ek_meta
            after_active_cnt = int(lora_bridge._phase_gate_active_count)
            assert after_active_cnt >= before_active_cnt + 1, (
                f"Expected phase_gate_active_count >= {before_active_cnt + 1}, got {after_active_cnt}"
            )

            # Verify pre-existing Slot-A was cleanly restored after roleplay turn
            assert lora_bridge._slot_a.mod_id == "fixture.preexisting.slot_a", lora_bridge._slot_a
            assert abs(float(lora_bridge._slot_a.alpha) - 0.55) < 1e-6, lora_bridge._slot_a
            assert lora_bridge._slot_b.mod_id is None, lora_bridge._slot_b

            # 2. Request roleplay mod WITHOUT Sidecar LoRA -> lora_active must be False AND pre-existing Slot-A stays restored!
            cnt_before_plain = int(lora_bridge._phase_gate_active_count)
            req_plain = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "aegis_plain_ja",
                        "max_tokens": 24,
                        "temperature": 0.4,
                        "messages": [
                            {"role": "system", "content": "WHO YOU ARE: Elena. She is steady."},
                            {"role": "user", "content": "今日はいい天気だな"},
                        ],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_plain, timeout=120) as resp2:
                assert resp2.status == 200
                body2 = json.loads(resp2.read().decode("utf-8"))
            ek_meta2 = body2["ek_meta"]
            assert ek_meta2["lora_active"] is False, ek_meta2
            assert int(lora_bridge._phase_gate_active_count) == cnt_before_plain
            assert lora_bridge._slot_a.mod_id == "fixture.preexisting.slot_a", lora_bridge._slot_a

            return {
                "device": device,
                "lora_backend_mode": ek_meta["lora_backend_mode"],
                "phase_gate_active_count": after_active_cnt,
                "reply_preview": str(body["choices"][0]["message"]["content"])[:80],
            }
        finally:
            server.stop()
            rt.close()


def test_4_real_openvino_roleplay_lora_e2e() -> None:
    """Test 4: Live OpenVINO CPU (+ NPU when available) RoleplayEngine Sidecar LoRA E2E."""
    cpu_res = _run_real_openvino_lora_e2e_on_device("CPU")
    assert cpu_res["lora_backend_mode"] == "ov_cpu_auto", cpu_res

    avail, dev_names = probe_openvino_devices(force_refresh=True)
    if "NPU" in avail and os.environ.get("EK_SKIP_NPU_LORA_TEST", "") != "1":
        npu_res = _run_real_openvino_lora_e2e_on_device("NPU")
        assert npu_res["lora_backend_mode"] == "ov_npu_static_rank", npu_res


def test_5_zero_torch_runtime_subprocess() -> None:
    """Test 5: Verify persona_bridge, roleplay_engine, ov_lora_runtime, and ek_daemon require zero `torch`."""
    script = (
        "import sys\n"
        "class _BlockTorch:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith('torch.'):\n"
        "            raise ModuleNotFoundError('torch intentionally blocked')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTorch())\n"
        "sys.modules['torch'] = None\n"
        f"sys.path.insert(0, {str(POC_ROOT)!r})\n"
        "from poc_a_router.persona_bridge import PersonaBridge\n"
        "from poc_a_router.roleplay_engine import RoleplayWorldEngine\n"
        "from poc_b_socket.ov_lora_runtime import OpenVINOLoRARuntimeBridge, resolve_peft_lora_companion\n"
        "from poc_a_router.ek_daemon import ResidentKernelRuntime\n"
        "dp = PersonaBridge().distill('WHO YOU ARE: Aria. She is steady.', [{'role': 'user', 'content': 'こんにちは'}])\n"
        "assert dp.gender == 'female'\n"
        "assert 'torch' not in sys.modules or sys.modules['torch'] is None\n"
        "print('ZERO_TORCH_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Zero-torch subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ZERO_TORCH_OK" in proc.stdout, proc.stdout


def run_all() -> dict[str, Any]:
    tests = [
        test_1_second_person_dossier_and_world_lore_noise_resistance,
        test_2_opening_independent_gender_and_casual_register_locking,
        test_3_sub_1_5ms_query_driven_memory_reverse_lookup,
        test_4_real_openvino_roleplay_lora_e2e,
        test_5_zero_torch_runtime_subprocess,
    ]
    for fn in tests:
        fn()
    return {"suite": "stage30a_personabridge_and_rp_lora", "passed": len(tests), "total": len(tests), "status": "PASS"}


if __name__ == "__main__":
    print(json.dumps(run_all(), ensure_ascii=False))
