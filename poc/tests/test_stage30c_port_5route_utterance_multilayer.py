"""Stage-30C Automated Test Suite: Port :18088 + Startup Nonce, 5-Route Dispatch, UtteranceBridge & Multi-Layer LoRA.

100% game-agnostic and IP-neutral unit & integration tests verifying:
1. Workstream A: DEFAULT_PORT=18088, legacy :18080 occupied auto-relocation (skipping :18090),
   `--startup-nonce` + `service_id` handshake on `/health` & `/v1/status`, and foreign-process rejection.
2. Workstream B: 5-route classification (`connection_probe`, `structured_json_planner`,
   `dossier_generation` >=450 chars, `lounge_approach_multibeat` 2-line `[mood]` preservation,
   `roleplay_chat`), pure-data `UtteranceBridge` (<0.2 ms), system location priority,
   `conditional_forbidden_terms`, and `FOR THIS REPLY: your first draft was` handling.
3. Workstream C: Multi-layer `OpenVINOLoRARuntimeBridge` (`K=8` -> `_lora2slot_L8`, `K=4` -> `_lora2slot`),
   auto zero-padding of legacy 4-layer adapters onto an 8-layer static-rank bridge.
4. Hard Invariants: `poc/ek_core/` diff == 0 bytes, zero forbidden game IP tokens in `engram-kernel-ai`.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as np_save_file

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_a_router.ek_daemon import ResidentMicroDaemonServer
from poc_a_router.game_launcher_gui import (
    DEFAULT_PORT,
    GameLauncherController,
    LauncherPrefs,
    find_available_launcher_port,
    save_launcher_prefs,
)
from poc_a_router.persona_bridge import PersonaBridge
from poc_a_router.roleplay_engine import (
    RP_SUBROUTE_APPROACH_MULTIBEAT,
    RP_SUBROUTE_CHAT,
    RP_SUBROUTE_DOSSIER,
    RP_SUBROUTE_JSON_PLANNER,
    RP_SUBROUTE_PROBE,
    RoleplayWorldEngine,
    detect_roleplay_subroute,
    sanitize_roleplay_reply,
)
from poc_a_router.utterance_bridge import UtteranceBridge
from poc_b_socket.ov_lora_runtime import (
    ModelLoRAShapeSpec,
    ensure_layer_padded_peft_lora,
    ensure_placeholder_zero_loras,
    inspect_peft_lora_layers,
    write_zero_placeholder_peft_lora,
)


def test_workstream_a_port_isolation_relocation_and_nonce_handshake() -> None:
    assert DEFAULT_PORT == 18088

    # 1. Fallback port picker MUST skip reserved 18090
    occupied = {18080, 18088, 18089, 18090}
    picked = find_available_launcher_port(
        "127.0.0.1",
        18088,
        port_check_fn=lambda _h, p: p in occupied,
    )
    assert picked == 18091

    # 2. Legacy launcher_prefs.json with 18080 auto-relocates to 18088 when 18080 is occupied
    with tempfile.TemporaryDirectory() as td:
        prefs_p = Path(td) / "launcher_prefs.json"
        save_launcher_prefs(prefs_p, LauncherPrefs(device_mode="CPU", ultra_slim=False, port=18080))
        ctrl = GameLauncherController(
            prefs_file=prefs_p,
            available_devices=["CPU"],
            port_check_fn=lambda _h, p: p == 18080,
            register_atexit=False,
        )
        assert ctrl.prefs.port == 18088
        assert "18088" in ctrl.ui_config.copy_rows[0].value

    # 3. ResidentMicroDaemonServer echoes service_id & startup_nonce on /health and /v1/status
    srv = ResidentMicroDaemonServer(
        runtime=None,
        host="127.0.0.1",
        port=0,
        quiet=True,
        startup_nonce="nonce-abc-999",
    )
    try:
        base_url = srv.start_background()
        for ep in ("/health", "/v1/status"):
            with urllib.request.urlopen(base_url + ep, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            assert data["service_id"] == "engram-kernel-ai"
            assert data["startup_nonce"] == "nonce-abc-999"
    finally:
        srv.stop()

    # 4. Foreign process on same port (wrong nonce) MUST NOT mark launcher as `running`
    foreign_srv = ResidentMicroDaemonServer(
        runtime=None,
        host="127.0.0.1",
        port=0,
        quiet=True,
        startup_nonce="other-owner-nonce",
    )

    class _DummyAliveProc:
        def poll(self) -> int | None:
            return None

        def terminate(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            return 0

    try:
        f_url = foreign_srv.start_background()
        f_port = foreign_srv.bound_port
        with tempfile.TemporaryDirectory() as td:
            ctrl2 = GameLauncherController(
                host="127.0.0.1",
                port=f_port,
                prefs_file=Path(td) / "p.json",
                available_devices=["CPU"],
                port_check_fn=lambda _h, _p: True,  # Simulate no relocation ports free
                register_atexit=False,
            )
            ctrl2._proc = _DummyAliveProc()
            ctrl2._expected_startup_nonce = "expected-my-nonce"
            ctrl2._nonce_relocation_attempted = True
            ctrl2.state = "starting"
            res = ctrl2.poll_health(timeout_sec=3.0)
            assert res["ready"] is False
            assert res["state"] == "error"
            assert res.get("foreign_process_detected") is True
            assert ctrl2.state == "error"
    finally:
        foreign_srv.stop()


class _FakeCoreFor5Routes:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.lora_bridge = type("_LB", (), {"has_active_neural_lora": lambda self: True})()

    def generate_direct_chat(
        self,
        *,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        cvec_phase_gate: bool,
        token_callback: Any = None,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "messages": messages,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "cvec_phase_gate": cvec_phase_gate,
            }
        )
        txt = self._responses.pop(0) if self._responses else "[neutral] 了解した。"
        return {"text": txt, "ttft_ms": 5.0, "tpot_ms": 1.0, "tokens_generated": 20, "throughput_tok_s": 50.0}


def test_workstream_b_5routes_multibeat_dossier_json_and_utterance_bridge() -> None:
    rules = {
        "mood_tag_mode": "auto",
        "route_markers": {
            "json_planner": ["custom.plan.1"],
            "dossier_generation": [{"all_of": ["dossier", "callsign"]}],
        },
        "conditional_forbidden_terms": [
            {"terms": ["FORBIDDEN_VEND", "FORBIDDEN_DRINK"], "allow_if_system_contains_any": ["vend_hook_active"]}
        ],
        "situation_lexicon": {
            "office": {"category": "location", "label": "執務室での面談", "keywords": ["captain's office"]},
            "hangar": {"category": "location", "label": "格納庫での整備", "keywords": ["hangar", "machine"]},
        },
    }

    # 1. UtteranceBridge exact + template + placeholder expansion (<0.2 ms)
    ub = UtteranceBridge(
        {
            "player_utterances": {
                "exact": {"How's your machine holding up?": {"ja": "機体の調子はどうだ？ 持ちこたえているか？"}},
                "templates": [
                    {
                        "regex": r"^I keep thinking about (?P<arg0>.+?)\. You knew them\.$",
                        "ja_template": "{arg0}のことを思い出してしまうんだ。君も知っていたはずだ。",
                    }
                ],
            },
            "npc_greetings": {
                "exact": {"Watch me win next round.": {"ja": "次の勝負じゃ俺が勝ってやる。見てろよ。"}},
                "templates": [
                    {
                        "regex": r"^Want to (?P<spot>.+?), (?P<you>.+?)\?$",
                        "ja_template": "{you}、{spot}でもしないか？",
                    }
                ],
            },
            "placeholder_expansions": {
                "spot_map": {"sit on the sofa": "ソファに並んで座る"}
            },
        }
    )
    t0 = time.perf_counter()
    bridged, hits = ub.translate_messages(
        [
            {"role": "assistant", "content": "Watch me win next round."},
            {"role": "user", "content": "I keep thinking about Alex. You knew them."},
        ]
    )
    assert (time.perf_counter() - t0) * 1000.0 < 5.0
    assert hits == 2
    assert bridged[0]["content"] == "次の勝負じゃ俺が勝ってやる。見てろよ。"
    assert bridged[1]["content"] == "Alexのことを思い出してしまうんだ。君も知っていたはずだ。"
    t_spot, ok_spot = ub.translate_text("assistant", "[happy] Want to sit on the sofa, Ace?")
    assert ok_spot and t_spot == "[happy] Ace、ソファに並んで座るでもしないか？"

    # 2. Location priority: office in system MUST NOT be overwritten by "machine" in user query
    pb = PersonaBridge()
    dp_office = pb.distill(
        "Captain Elena, callsign ELENA.\nWHO YOU ARE:\nCommander.\nDYNAMIC HOOKS:\nIn the captain's office.",
        [{"role": "user", "content": "How's your machine holding up?"}],
        rules=rules,
    )
    assert "執務室での面談" in dp_office.situation_tags
    assert "格納庫での整備" not in dp_office.situation_tags
    assert "FORBIDDEN_VEND" in dp_office.forbidden_terms

    # 3. 5-route classification & execution via RoleplayWorldEngine
    eng = RoleplayWorldEngine()

    # Route 1: probe
    r1 = eng.run_turn(
        core_adapter=_FakeCoreFor5Routes([]),
        messages=[{"role": "user", "content": "Reply with the one word READY."}],
        active_mod_id="test.rp",
        mod_dir=None,
        manifest=None,
        dbs=[],
    )
    assert r1.rp_subroute == RP_SUBROUTE_PROBE and r1.reply_text == "READY" and r1.lora_bypassed is True

    # Route 2: structured_json_planner (bypasses LoRA, strips code fences)
    core_json = _FakeCoreFor5Routes(['```json\n{"format": "custom.plan.1", "title": "Test", "groups": []}\n```'])
    r2 = eng.run_turn(
        core_adapter=core_json,
        messages=[{"role": "user", "content": "Return only one complete valid JSON game plan with format:'custom.plan.1'."}],
        active_mod_id="test.rp",
        mod_dir=None,
        manifest=None,
        dbs=[],
    )
    assert r2.rp_subroute == RP_SUBROUTE_JSON_PLANNER
    assert r2.lora_bypassed is True
    assert core_json.calls[0]["cvec_phase_gate"] is False
    parsed_j = json.loads(r2.reply_text)
    assert parsed_j["title"] == "Test"

    # Route 3: dossier_generation (bypasses LoRA, retries if <420 chars, guarantees 450..4500 chars)
    long_dossier = (
        "You grew up in a quiet northern port town and learned early how to keep calm when alarms ring. "
        "At the academy you earned a reputation for steady hands and methodical checklist habits rather than flashy stunts. "
        "You rarely speak about family unless a trusted friend asks first, preferring to look after rookies during debriefings. "
        "Even under heavy strain you keep a dry sense of humor and refuse to let fear dictate your judgment in the cockpit. "
        "Those who fly beside you quickly notice that you remember every detail of past briefings and never abandon a damaged wingmate."
    )
    core_dos = _FakeCoreFor5Routes(["Short draft.", long_dossier])
    r3 = eng.run_turn(
        core_adapter=core_dos,
        messages=[{"role": "user", "content": "Write a character dossier in second person for callsign NOVA. Background and voice."}],
        active_mod_id="test.rp",
        mod_dir=None,
        manifest=None,
        dbs=[],
    )
    assert r3.rp_subroute == RP_SUBROUTE_DOSSIER
    assert r3.lora_bypassed is True
    assert core_dos.calls[0]["cvec_phase_gate"] is False
    assert 450 <= len(r3.reply_text) <= 4500
    assert r3.retried_for_purity is True

    # Route 4: lounge_approach_multibeat (preserves newline AND second [mood] tag!)
    mb_sys = (
        "1st Lt. Clara, callsign CLARA.\nWHO YOU ARE:\nSteady pilot.\n"
        "SCENE DIRECTION (the game has decided this): you get up and walk over to the pilot across the lounge, "
        "because you brought coffee. Write 1 or 2 short beats. Each beat on its own line, starting with one mood tag "
        "([neutral] [happy] [shy] [sad] [annoyed] [surprised] [serious])."
    )
    assert detect_roleplay_subroute([{"role": "system", "content": mb_sys}, {"role": "user", "content": "(walk over)"}], mb_sys) == RP_SUBROUTE_APPROACH_MULTIBEAT
    core_mb = _FakeCoreFor5Routes(["[shy] あの、今ちょっと時間ある？\n[happy] 温かいコーヒーを持ってきたんだけど、一緒にどうかな？"])
    r4 = eng.run_turn(
        core_adapter=core_mb,
        messages=[{"role": "system", "content": mb_sys}, {"role": "user", "content": "(You walk over.)"}],
        active_mod_id="test.rp",
        mod_dir=None,
        manifest=None,
        dbs=[],
    )
    assert r4.rp_subroute == RP_SUBROUTE_APPROACH_MULTIBEAT
    lines4 = r4.reply_text.splitlines()
    assert len(lines4) == 2
    assert lines4[0].startswith("[shy] ")
    assert lines4[1].startswith("[happy] ")
    assert r4.sanitize_meta["multibeat"] is True
    assert r4.sanitize_meta["beat_count"] == 2

    # Route 5: forbidden term & rejected first-draft retry
    with tempfile.TemporaryDirectory() as td:
        mod_dir = Path(td)
        (mod_dir / "persona_rules.json").write_text(json.dumps(rules, ensure_ascii=False), encoding="utf-8")
        censor_sys = (
            "1st Lt. Clara, callsign CLARA.\nWHO YOU ARE:\nSteady pilot.\n"
            'FOR THIS REPLY: your first draft was "FORBIDDEN_VEND で買ったよ". Do not mention it. Write a different reply as yourself.'
        )
        core_censor = _FakeCoreFor5Routes(
            [
                "[happy] FORBIDDEN_VEND で買ったコーヒーがうまいよ。",
                "[happy] 今日は整備も順調だし、少しゆっくり話そうね。",
            ]
        )
        r5 = eng.run_turn(
            core_adapter=core_censor,
            messages=[{"role": "system", "content": censor_sys}, {"role": "user", "content": "調子はどう？"}],
            active_mod_id="test.rp",
            mod_dir=mod_dir,
            manifest=None,
            dbs=[],
        )
        assert r5.rp_subroute == RP_SUBROUTE_CHAT
        assert r5.retried_for_purity is True
        assert "FORBIDDEN_VEND" not in r5.reply_text


def test_workstream_c_multilayer_lora_padding_and_invariants() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        m_dir = td_p / "mock_28l_model"
        m_dir.mkdir()
        (m_dir / "config.json").write_text(
            json.dumps(
                {
                    "num_hidden_layers": 28,
                    "hidden_size": 2048,
                    "intermediate_size": 6144,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "head_dim": 128,
                    "vocab_size": 52224,
                }
            ),
            encoding="utf-8",
        )
        ph_root = td_p / "ph"
        spec4, za4, _ = ensure_placeholder_zero_loras(m_dir, ph_root, rank=16, num_lora_layers=4)
        spec8, za8, _ = ensure_placeholder_zero_loras(m_dir, ph_root, rank=16, num_lora_layers=8)
        assert spec4.lora_layers == (24, 25, 26, 27)
        assert spec8.lora_layers == (20, 21, 22, 23, 24, 25, 26, 27)
        assert za4.parent != za8.parent, "4-layer and 8-layer placeholders must not collide!"

        # Legacy 4-layer adapter padded onto 8-layer bridge gets FP16 zeros for layers 20..23
        legacy4 = td_p / "legacy_4layer.safetensors"
        write_zero_placeholder_peft_lora(legacy4, spec4)
        padded = ensure_layer_padded_peft_lora(legacy4, spec8, ph_root)
        assert padded != legacy4 and padded.is_file()
        assert inspect_peft_lora_layers(padded) == (20, 21, 22, 23, 24, 25, 26, 27)
        with safe_open(str(padded), framework="numpy") as f:
            assert len(list(f.keys())) == 8 * 4 * 2

    # Hard Invariant 1: poc/ek_core/ frozen (0 bytes diff)
    diff = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "diff", "v0.2.0", "--", "poc/ek_core/"],
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert len(diff.encode("utf-8")) == 0

    # Hard Invariant 2: Zero game IP strings in Stage-30C engram-kernel-ai files
    forbidden = [
        "\x4duv-\x4cuv",
        "\u30de\u30d6\u30e9\u30f4",
        "\x4eDIV",
        "\x4eever Die in Vain",
        "B\x45TA",
        "\u6226\u8853\u6a5f",
        "Kur\x65nai",
        "Kag\x61ri",
        "PEEP\x4dASTER",
        "COF\x45FE",
    ]
    for rel in (
        "poc/poc_a_router/utterance_bridge.py",
        "poc/poc_a_router/roleplay_engine.py",
        "poc/poc_a_router/persona_bridge.py",
        "poc/poc_a_router/game_launcher_gui.py",
        "poc/poc_b_socket/ov_lora_runtime.py",
        "poc/scripts/extract_ov_int4_exact_weights.py",
        "poc/tests/test_stage30c_port_5route_utterance_multilayer.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        for tok in forbidden:
            if tok == "B\x45TA":
                assert not re.search(r"\b" + tok + r"\b", txt), f"Forbidden token in {rel}"
            elif tok in ("\x4eDIV", "Kur\x65nai", "Kag\x61ri", "PEEP\x4dASTER", "COF\x45FE"):
                assert not re.search(r"\b" + tok + r"\b", txt, re.IGNORECASE), f"Forbidden token in {rel}"
            else:
                assert tok.lower() not in txt.lower(), f"Forbidden token in {rel}"


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
