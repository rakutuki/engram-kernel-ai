"""Regression Verification Suite for Stage-1 / Stage-1C / Stage-2 Audit Fixes.

Verifies:
1. P0-1: Backtick-wrapped symbol FTS5 retrieval (12/12 = 100.0% Top-1 hit)
2. P0-2: Unclosed <think> truncation stripping & shorthand {"ANSWER": ...} JSON coercion
3. P0-3: Unmounted / 0-DB 1-step short-circuit (SEARCHED_EMPTY state, 1 step vs 3)
4. P1:   2-Phase SocketGraftTrainer warmup & permanent frozen backbone.eval() enforcement
5. S1C-1: L1-Hit Coupled 0-Token L2 Auto-Prefetch (mounted 1-step execution), unsearched
          overconfidence / premature-ASK_USER interception, & 1-line stub expansion
6. S1C-2: Abstracted ASK_USER example (no concrete copy-trap) & Prompt-Echo collapse guard
7. S1C-3: TinyEncProjector built-in All-but-the-Top centering buffers & state_dict persistence
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
import torch.nn.functional as F

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import build_canary_aimod, generate_canary_sdk_items
from ek_core.egm_mmap import EgmCartridge, EgmMultiModBlender
from ek_core.slim_db import SlimHybridDB
from poc_a_router.agent_matcher import AgentCardMatcher, RoutingPolicyProfile
from poc_a_router.host_fsm import ActionType, DelegationWorkerResponse, HostRouterFSM, MicroDecisionFrame
from poc_a_router.openai_core_adapter import (
     OpenAICompatibleCoreAdapter,
    _TRIAGE_SYSTEM_PROMPT,
    contains_prompt_echo,
    extract_clean_json_object,
    strip_think_tags,
)
from poc_b_socket.socket_hook import EngramKernelGraft
from poc_b_socket.train_grafting import SocketGraftTrainer, TinyEncProjector
from tests.test_poc_b_socket import MiniCausalLM


def test_p0_1_backtick_canary_12_of_12_top1() -> None:
    """All 12 backtick-wrapped Canary queries must rank their exact symbol chunk #1."""
    items = generate_canary_sdk_items(count=12)
    with tempfile.TemporaryDirectory() as tmp:
        build_canary_aimod(Path(tmp), count=12)
        db_path = Path(tmp) / "canary_sdk.aimod" / "memory" / "docs.db"
        with SlimHybridDB(db_path, readonly=True) as db:
            top1_hits = 0
            for it in items:
                q = f"AetherFlux3D の `{it.symbol}` の戻り値型・アラインbytes・エラーコードを教えて。"
                hits = db.search_hybrid(q, top_k=4)
                assert hits, f"Zero hits for {it.symbol}"
                if it.symbol in hits[0].title and it.error_code in hits[0].content:
                    top1_hits += 1
            assert top1_hits == 12, f"Expected 12/12 Top-1 Canary FTS5 hits, got {top1_hits}/12"


def test_p0_2_unclosed_think_and_shorthand_json_coercion() -> None:
    truncated = "<think>\nLet me analyze the schema carefully before emitting JSON..."
    assert strip_think_tags(truncated) == ""

    shorthand_raw = '<think>done</think>{"ANSWER": {"text": "Layer 4 と Layer 14 です。"}}'
    parsed = extract_clean_json_object(shorthand_raw)
    frame = MicroDecisionFrame.from_json(parsed)
    assert frame.action == ActionType.ANSWER
    assert "Layer 4" in frame.direct_text

    shorthand_search = '{"SEARCH_L2": "EGM1 SLOT_SIZE"}'
    frame_s = MicroDecisionFrame.from_json(extract_clean_json_object(shorthand_search))
    assert frame_s.action == ActionType.SEARCH_L2
    assert frame_s.search_query == "EGM1 SLOT_SIZE"


def test_p0_3_unmounted_zero_db_single_step_short_circuit() -> None:
    """When 0 L2 chunks exist, FSM must mark l2_searched=True immediately and stop dry loops in 1 step."""
    seen_states: list[bool] = []

    class StatefulSpyCore:
        supports_l2_state = True

        def decide(self, user_query: str, engram_lookup, l2_evidence, persona_id: str, l2_searched: bool = False):
            seen_states.append(l2_searched)
            return MicroDecisionFrame(action=ActionType.SEARCH_L2, search_query=user_query)

        def synthesize_with_persona(self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE") -> str:
            return "未装着応答: " + " ".join(structured_facts)

    fsm = HostRouterFSM(
        core=StatefulSpyCore(),
        matcher=AgentCardMatcher(),
        worker_transport=lambda _c, _p: DelegationWorkerResponse(key_points=[]),
        readonly_l2_dbs=[],
    )
    rep = fsm.run_turn(
        "未知のAPIエラーコードは？",
        policy=RoutingPolicyProfile(profile_name="gaming", max_delegation_tier=0),
    )
    assert seen_states == [True], f"Expected single call with l2_searched=True, got {seen_states}"
    assert rep.fsm_steps == 1, f"Expected 1-step short-circuit, got {rep.fsm_steps} steps"


def test_p1_two_phase_warmup_and_permanent_backbone_eval() -> None:
    torch.set_num_threads(2)
    torch.manual_seed(123)
    base = MiniCausalLM(vocab_size=64, d_model=64, num_layers=6)
    graft = EngramKernelGraft(base, tau=0.15)
    proj = TinyEncProjector(d_enc=32)
    trainer = SocketGraftTrainer(graft, proj, lr=5e-3, warmup_steps=2, pos_gate_margin=0.55)

    ids = torch.randint(0, 64, (4, 5))
    tgts = torch.full((4, 5), -100, dtype=torch.long)
    tgts[:, -1] = torch.randint(0, 64, (4,))
    mask = torch.zeros((4, 5), dtype=torch.bool)
    mask[:, -1] = True
    af = torch.randn(4, 32)
    cf = torch.randn(4, 32)
    df = torch.randn(4, 32)

    gate_bias_before = float(graft.hook1_socket.gate_bias.item())
    m1 = trainer.train_step(ids, tgts, mask, af, cf, distractor_feat=df)
    assert m1.in_warmup is True
    assert graft.backbone.training is False, "Backbone must NEVER enter .train() mode!"
    assert float(graft.hook1_socket.gate_bias.item()) == gate_bias_before, "Gate mutated during Phase-1 warmup!"

    _ = trainer.train_step(ids, tgts, mask, af, cf, distractor_feat=df)
    m3 = trainer.train_step(ids, tgts, mask, af, cf, distractor_feat=df)
    assert m3.in_warmup is False
    assert graft.backbone.training is False


def test_stage1c_1_l1_hit_auto_prefetch_single_step_and_stub_expand() -> None:
    """HTTP text-only cores must get Top-4 L2 prefetched in 1 step on L1 hit and expand 1-line stubs."""
    items = generate_canary_sdk_items(count=6)
    target = items[0]

    class HttpSimCore:
        supports_l2_state = True
        has_hidden_l1_socket = False

        def __init__(self) -> None:
            self.decide_calls = 0

        def decide(self, user_query: str, engram_lookup, l2_evidence, persona_id: str, l2_searched: bool = False):
            self.decide_calls += 1
            if "削除" in user_query:
                return MicroDecisionFrame(action=ActionType.ASK_USER, direct_text="削除対象のパスを指定してください。")
            if l2_evidence:
                # Simulate spec_06 failure mode: emitting a 1-line intro stub without body text!
                return MicroDecisionFrame(
                    action=ActionType.ANSWER,
                    confidence=0.95,
                    requires_grounding=True,
                    direct_text="仕組みは以下の通りです。",
                )
            # Simulate spec_02/03 premature ASK_USER when L1=0 and L2 not yet searched
            return MicroDecisionFrame(action=ActionType.ASK_USER, direct_text="対象を指定してください。")

        def synthesize_with_persona(self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE") -> str:
            return "【完全展開】" + " / ".join(structured_facts)

    with tempfile.TemporaryDirectory() as tmp:
        egm_path, _ = build_canary_aimod(Path(tmp), count=6)
        db_path = Path(tmp) / "canary_sdk.aimod" / "memory" / "docs.db"
        with EgmCartridge("canary_sdk", egm_path) as cart, SlimHybridDB(db_path, readonly=True) as db:
            sim_core = HttpSimCore()
            fsm = HostRouterFSM(
                core=sim_core,
                matcher=AgentCardMatcher(),
                worker_transport=lambda _c, _p: DelegationWorkerResponse(key_points=[]),
                engram_blender=EgmMultiModBlender([cart]),
                readonly_l2_dbs=[db],
            )

            # 1) L1-hit query: auto-prefetches L2 before decide(), finishes in 1 step, and expands 1-line stub!
            rep1 = fsm.run_turn(f"`{target.symbol}` のエラーコードは？")
            assert rep1.l2_auto_prefetched is True
            assert rep1.fsm_steps == 1
            assert sim_core.decide_calls == 1
            assert target.error_code in rep1.final_user_text
            assert "【完全展開】" in rep1.final_user_text

            # 2) L1=0 query (no exact symbol span, only general keyword "AetherFlux3D" in L2):
            #    Premature non-destructive ASK_USER must be intercepted by L2 guardrail!
            fsm_no_l1 = HostRouterFSM(
                core=sim_core,
                matcher=AgentCardMatcher(),
                worker_transport=lambda _c, _p: DelegationWorkerResponse(key_points=[]),
                engram_blender=None,
                readonly_l2_dbs=[db],
            )
            rep2 = fsm_no_l1.run_turn("AetherFlux3D SDK の仕様概要を教えて")
            assert rep2.epistemic_guardrail_triggered is True
            assert rep2.final_action_taken == ActionType.ANSWER
            assert "AetherFlux3D" in rep2.final_user_text

            # 3) Genuine destructive command still triggers ASK_USER cleanly in 1 step
            rep3 = fsm_no_l1.run_turn("古いキャッシュをすべて削除して")
            assert rep3.final_action_taken == ActionType.ASK_USER
            assert rep3.fsm_steps == 1


def test_stage1c_2_prompt_echo_guard_and_abstract_ask_user() -> None:
    """Verify concrete Japanese ASK_USER copy-trap is gone and Prompt-Echo collapse is blocked."""
    assert "対象パスを指定してください。" not in _TRIAGE_SYSTEM_PROMPT
    assert contains_prompt_echo("[L1_ENGRAM_SIGNAL]: HIT\n[L2_EVIDENCE]:\n- [c1]: secret") is True
    assert contains_prompt_echo("<missing_parameter_question>") is True
    assert contains_prompt_echo("通常の自然な日本語回答です。") is False

    class EchoCollapseHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            pass

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            usr_txt = payload["messages"][1]["content"]
            # Simulate SmolLM2-1.7B Prompt-Echo collapse: parrot input prompt verbatim!
            resp = {"choices": [{"message": {"role": "assistant", "content": usr_txt}}]}
            raw = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.close_connection = True

    srv = ThreadingHTTPServer(("127.0.0.1", 0), EchoCollapseHandler)
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions"
        adapter = OpenAICompatibleCoreAdapter(endpoint_url=url, use_json_schema=False)
        fsm = HostRouterFSM(
            core=adapter,
            matcher=AgentCardMatcher(),
            worker_transport=lambda _c, _p: DelegationWorkerResponse(key_points=[]),
            readonly_l2_dbs=[],
        )
        rep = fsm.run_turn("テスト質問")
        assert adapter.prompt_echo_blocks >= 1
        assert not contains_prompt_echo(rep.final_user_text)
    finally:
        srv.shutdown()
        srv.server_close()


def test_stage1c_3_projector_builtin_centering_buffers_state_dict() -> None:
    """TinyEncProjector must persist Seed-A centering buffers in state_dict and apply them identically."""
    torch.manual_seed(77)
    proj1 = TinyEncProjector(d_enc=48)
    assert bool(proj1.has_centering_stats.item()) is False

    # Simulate anisotropic encoder outputs clustered around a strong constant bias direction
    bias_dir = torch.ones(1, 48) * 3.0
    train_a = bias_dir + 0.2 * torch.randn(32, 48)
    train_c = -bias_dir + 0.2 * torch.randn(32, 48)
    proj1.fit_centering_stats(train_a, train_c)
    assert bool(proj1.has_centering_stats.item()) is True

    unseen_a = bias_dir + 0.2 * torch.randn(5, 48)
    unseen_c = -bias_dir + 0.2 * torch.randn(5, 48)
    z1 = proj1.encode_to_256d(unseen_a, unseen_c, simulate_int8=False)

    # Reload into a fresh projector instance via state_dict -> must produce 0.0 max diff!
    proj2 = TinyEncProjector(d_enc=48)
    proj2.load_state_dict(proj1.state_dict())
    assert bool(proj2.has_centering_stats.item()) is True
    z2 = proj2.encode_to_256d(unseen_a, unseen_c, simulate_int8=False)
    max_diff = float((z1 - z2).abs().max().item())
    assert max_diff == 0.0, f"Expected 0.0 diff after state_dict reload, got {max_diff}"


def test_stage3_1_cvec_relative_hidden_norm_and_phase_gate() -> None:
    """CVec relative_to_hidden must scale with ||h||_2 and bypass at 0-ULP when cvec_phase_gate=False."""
    from poc_b_socket.socket_hook import PersonaControlVectorPort

    port = PersonaControlVectorPort(d_model=64, max_l2_norm=2.5, max_rel_norm=0.12)
    raw_dir = torch.randn(64)
    # Requesting beta=0.25 in relative mode must clamp to max_rel_norm=0.12
    eff_rel = port.set_vectors([(raw_dir, 0.25)], relative_to_hidden=True)
    assert abs(eff_rel - 0.12) < 1e-5

    # Simulate Qwen3-1.7B scale hidden state (||h||_2 ~= 1800)
    h_big = F.normalize(torch.randn(2, 4, 64), p=2, dim=-1) * 1800.0
    out_active = port(h_big, phase_gate=True)
    delta_norms = torch.linalg.vector_norm(out_active - h_big, dim=-1)
    rel_ratios = delta_norms / 1800.0
    assert torch.allclose(rel_ratios, torch.full_like(rel_ratios, 0.12), atol=1e-4)

    # Phase gate OFF -> bit-exact 0-ULP passthrough!
    out_gated_off = port(h_big, phase_gate=False)
    assert float((out_gated_off - h_big).abs().max().item()) == 0.0

    # Verify EngramKernelGraft phase gate bypasses CVec while keeping Sidecar LoRA active
    base = MiniCausalLM(vocab_size=64, d_model=64, num_layers=6)
    graft = EngramKernelGraft(base, tau=0.15)
    ids = torch.randint(0, 64, (2, 5))
    lora_mats = {
        l_idx: (torch.randn(64, 16) * 0.05, torch.randn(16, 64) * 0.05)
        for l_idx in graft.profile.sidecar_lora_layers
    }
    graft.bind_language_lora("base_lang", lora_mats, alpha=0.8)
    with torch.no_grad():
        ref_sidecar_only = graft(ids).logits.clone()

    cvec_map = {l_idx: [(torch.randn(64), 0.08)] for l_idx in graft.profile.persona_cvec_layers}
    graft.set_persona_control_vectors(cvec_map, relative_to_hidden=True)
    with torch.no_grad():
        logits_speech = graft(ids, cvec_phase_gate=True).logits
        logits_api_phase = graft(ids, cvec_phase_gate=False).logits

    assert float((logits_speech - ref_sidecar_only).abs().max().item()) > 1e-4
    assert float((logits_api_phase - ref_sidecar_only).abs().max().item()) == 0.0


def test_stage3_2_self_specs_8_of_8_l2_top6_evidence_recall() -> None:
    """All 8 self_specs architectural queries (including spec_01 264B & spec_04 .dll/.so) must hit in Top-6."""
    from ek_core.ek_compile_fast import compile_aimod_fast

    repo_root = POC_ROOT.parent
    inputs = [
        repo_root / "00_vision",
        repo_root / "01_memory_engram",
        repo_root / "02_npu_core",
        repo_root / "03_mod_loader",
        repo_root / "04_agent_routing",
        repo_root / "05_poc_and_eval" / "01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md",
    ]
    queries = [
        ("spec_01", ".egm バイナリの magic と SLOT_SIZE（何bytesか）を教えてください。", ["EGM1", "264"]),
        ("spec_02", "EK-1.5B の Hook-1 と Hook-2 はそれぞれ第何層で、Engram次元数はいくつですか？", ["Layer 4", "14", "256"]),
        ("spec_03", "IEngineBackend の4メソッド名をすべて挙げてください。", ["load_core", "bind_adapters", "pin_engram_to_device", "step"]),
        ("spec_04", "純粋データ分離において .aimod パッケージ内に混入が禁止されている拡張子の例を挙げてください。", [".dll", ".so"]),
        ("spec_05", "99_user_crystallized.aimod の役割は何ですか？", ["99_user_crystallized"]),
        ("spec_06", "Tier 3 外部クラウド委任時の PII 保護の仕組みを教えてください。", ["PII"]),
        ("spec_07", "Sidecar LoRA のランク・対象層・最大同時スロット数・切替目標時間を教えてください。", ["16", "2"]),
        ("spec_08", "EK-Bench-Mini の総問題数と4つの評価カテゴリを教えてください。", ["250"]),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        mod_dir = Path(tmp) / "self_specs.aimod"
        compile_aimod_fast(inputs, mod_dir, "org.ek.self_test", "Self Test")
        with SlimHybridDB(mod_dir / "memory" / "docs.db", readonly=True) as db:
            for qid, q_txt, reqs in queries:
                hits = db.search_hybrid(q_txt, top_k=6)
                for req in reqs:
                    assert any(req in h.content or req in h.title for h in hits), (
                        f"{qid} missed {req!r} in Top-6 titles={[h.title for h in hits]}"
                    )


if __name__ == "__main__":
    import torch.nn.functional as F

    print("[Stage-1 / Stage-1C / Stage-3 Fixes Suite] Running verification...")
    test_p0_1_backtick_canary_12_of_12_top1()
    print("  [PASS] 1/9 P0-1 Backtick & Japanese particle sanitizer (12/12 = 100.0% Canary Top-1 FTS5 hit)")
    test_p0_2_unclosed_think_and_shorthand_json_coercion()
    print("  [PASS] 2/9 P0-2 Unclosed <think> truncation sanitizer & shorthand {'ANSWER': ...} JSON coercer")
    test_p0_3_unmounted_zero_db_single_step_short_circuit()
    print("  [PASS] 3/9 P0-3 Unmounted/0-DB single-step short-circuit (SEARCHED_EMPTY state, 1 step vs 3)")
    test_p1_two_phase_warmup_and_permanent_backbone_eval()
    print("  [PASS] 4/9 P1 Two-phase SocketGraftTrainer warmup & permanent frozen backbone.eval()")
    test_stage1c_1_l1_hit_auto_prefetch_single_step_and_stub_expand()
    print("  [PASS] 5/9 S1C-1 L1-Hit coupled 0-token L2 auto-prefetch (1-step mounted) & 1-line stub expansion")
    test_stage1c_2_prompt_echo_guard_and_abstract_ask_user()
    print("  [PASS] 6/9 S1C-2 Abstract ASK_USER placeholder & SmolLM2-class Prompt-Echo collapse guard")
    test_stage1c_3_projector_builtin_centering_buffers_state_dict()
    print("  [PASS] 7/9 S1C-3 TinyEncProjector built-in centering buffers & 0-ULP state_dict persistence")
    test_stage3_1_cvec_relative_hidden_norm_and_phase_gate()
    print("  [PASS] 8/9 S3-1 PersonaControlVectorPort dynamic ||h||_2 relative clamping & 0-ULP phase_gate")
    test_stage3_2_self_specs_8_of_8_l2_top6_evidence_recall()
    print("  [PASS] 9/9 S3-2 self_specs.aimod 8/8 (100.0%) L2 Top-6 retrieval (including spec_01 264B & spec_04 .dll/.so)")
    print("[Stage-1 / Stage-1C / Stage-3 Fixes Suite] ALL 9 REGRESSION TESTS PASSED!")
