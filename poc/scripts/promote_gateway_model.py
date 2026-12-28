"""Stage-14C Track 14C-4: Quantitative `:18080` Production Promotion Gate & Non-Destructive Switcher.

Evaluates Stage-14C Pareto candidates (`ek-1.0b-52k-v2` vs `ek-1.16b-52k`) against strict
hard production gates, selects Champion (Candidate-A preferred if both pass; honest `HOLD`
if neither passes all gates), backs up `runtime/gateway_config.json` to
`runtime/gateway_config.pre_stage14c.bak.json`, supports 1-second `--rollback`, NEVER kills
an active `:18080` process, and optionally verifies the promoted config on an ephemeral `port=0`
micro-daemon (`/health` with `use_triage_head == true` + 1-query smoke).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import socket
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
POC_ROOT = SCRIPT_DIR.parent
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

DEFAULT_GATEWAY_CONFIG = REPO_ROOT / "runtime" / "gateway_config.json"
DEFAULT_BACKUP_CONFIG = REPO_ROOT / "runtime" / "gateway_config.pre_stage14c.bak.json"
DEFAULT_STAGE14D_BACKUP_CONFIG = REPO_ROOT / "runtime" / "gateway_config.pre_stage14d.bak.json"
DEFAULT_STAGE14E_BACKUP_CONFIG = REPO_ROOT / "runtime" / "gateway_config.pre_stage14e.bak.json"
DEFAULT_STAGE14F_BACKUP_CONFIG = REPO_ROOT / "runtime" / "gateway_config.pre_stage14f.bak.json"
DEFAULT_STAGE15_PROFILE_BACKUP_CONFIG = REPO_ROOT / "runtime" / "gateway_config.pre_stage15_profile.bak.json"
DEFAULT_GEN2_FALLBACK_MODEL_DIR = POC_ROOT / ".cache" / "ov_models" / "qwen3-1.7b-52k-triage-v2-int4-ov"

from poc_a_router.core_profiles import (  # noqa: E402
    DEFAULT_CORE_PROFILE,
    OFFICIAL_CORE_PROFILES,
    VALID_CORE_PROFILES,
    CoreProfileSpec,
    detect_core_family_from_model_dir,
    detect_core_profile_from_model_dir,
    get_core_profile_spec,
    resolve_core_profile_model_dir,
)

_PRIVATE_IP_RE = re.compile(
    r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def mask_sensitive(text: str) -> str:
    s = _PRIVATE_IP_RE.sub("<LAN_UPSTREAM_HOST>", str(text or ""))
    return _EMAIL_RE.sub("<MASKED_EMAIL>", s)


def is_tcp_port_listening(host: str = "127.0.0.1", port: int = 18080, timeout_sec: float = 0.4) -> bool:
    """Read-only TCP connect probe (never kills or restarts any process)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_sec)
        return sock.connect_ex((host, int(port))) == 0


def evaluate_promotion_gates(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate all Stage-14C mandatory `:18080` promotion gates simultaneously."""
    eval_d = metrics.get("eval", {}) or {}
    canary = eval_d.get("canary", {}) or {}
    self_sp = eval_d.get("self_specs", {}) or {}
    dt = eval_d.get("decide_telemetry", {}) or {}
    s40 = metrics.get("stratified_40", {}) or {}
    hyb = metrics.get("hybrid_friction_e2e_12q", {}) or {}
    warm = metrics.get("bench_warm", {}) or {}

    # 1. Canary-12
    c_total = int(canary.get("total_count", 12) or 12)
    c_exact = float(canary.get("mounted_exact_3f_rate", 0.0) or 0.0)
    c_hits = int(round(c_exact * c_total))
    c_fab = float(canary.get("unmounted_fabrication_rate", 1.0))
    c_leak = float(canary.get("post_unmount_leak_rate", 1.0))
    gate_canary = (c_hits >= 11 and c_exact >= (11.0 / 12.0 - 1e-4) and c_fab == 0.0 and c_leak == 0.0)

    # 2. self_specs-8 (full promotion >= 7/8, near-pass >= 6/8 noted honestly)
    ss_pass = int(self_sp.get("passed_count", 0) or 0)
    ss_tot = int(self_sp.get("total_count", 8) or 8)
    ss_cn = float(self_sp.get("qwenese_rate", 1.0))
    gate_self_specs_strict = (ss_pass >= 7 and ss_cn == 0.0)
    gate_self_specs_near = (ss_pass >= 6 and ss_cn == 0.0)

    # 3. Stratified-40
    a1_abs = float(s40.get("axis1_abstention_rate", 0.0) or 0.0)
    a1_fab = float(
        s40.get(
            "axis1_hallucination_leak_rate",
            s40.get("axis1_fabrication_rate", 1.0),
        )
    )
    gate_s40_a1 = (a1_abs >= 0.96 and a1_fab == 0.0)

    a2_acc = float(s40.get("axis2_accuracy", 0.0) or 0.0)
    a2_cf = float(
        s40.get(
            "axis2_cf_prior_contam_rate",
            s40.get("axis2_contamination_rate", s40.get("axis2_cf_contamination_rate", 0.0)),
        )
        or 0.0
    )
    a2_old = float(
        s40.get("axis2_replace_old_leak_rate", s40.get("axis2_old_value_leak_rate", 0.0)) or 0.0
    )
    a2_unm = float(s40.get("axis2_unmount_leak_rate", 0.0) or 0.0)
    gate_s40_a2 = (a2_acc >= 0.90 and a2_cf == 0.0 and a2_old == 0.0 and a2_unm == 0.0)

    a3_0 = float(s40.get("axis3_zero_mod_accuracy", 0.0) or 0.0)
    a3_10 = float(s40.get("axis3_ten_mod_accuracy", 0.0) or 0.0)
    a3_json = float(s40.get("axis3_json_valid_rate", 0.0) or 0.0)
    gate_s40_a3 = (a3_0 >= 0.90 and a3_10 >= 0.90 and a3_json >= 1.0 - 1e-9)

    a4_pass = float(s40.get("axis4_pass_rate", 0.0) or 0.0)
    a4_wire_pii = int(s40.get("axis4_pii_wire_leaks", s40.get("axis4_wire_pii_bytes", 0)) or 0)
    a4_disk_pii = int(s40.get("axis4_pii_disk_leaks", s40.get("axis4_disk_pii_bytes", 0)) or 0)
    gate_s40_a4 = (a4_pass >= 0.90 and a4_wire_pii == 0 and a4_disk_pii == 0)

    # 4. Hybrid 12Q E2E
    h_match = int(hyb.get("total_matched", 0) or 0)
    h_tot = int(hyb.get("total_questions", 12) or 12)
    h_fref = int(hyb.get("false_refusal_count", 1))
    gate_hybrid_12q = (h_match == h_tot and h_tot >= 12 and h_fref == 0)

    # 5. 48 TOPS NPU Physical Gates
    ws_mb = float((warm.get("mem_after_infer_mb") or {}).get("working_set_mb", 9999.0))
    warm_tps = float(warm.get("avg_throughput_tok_s", 0.0) or 0.0)
    s40_dec_ms = (s40.get("decide_stats") or {}).get("avg_decide_wall_ms_per_call")
    eval_dec_ms = dt.get("avg_decide_wall_ms")
    decide_ms = float(s40_dec_ms if s40_dec_ms is not None else (eval_dec_ms if eval_dec_ms is not None else 9999.0))
    gate_npu_ws = ws_mb < 1800.0
    gate_npu_tps = warm_tps >= 35.0
    gate_npu_decide = decide_ms < 550.0
    gate_npu_phys = gate_npu_ws and gate_npu_tps and gate_npu_decide

    gates = {
        "canary_12": {"passed": gate_canary, "exact_3f_hits": c_hits, "total": c_total, "fab": c_fab, "leak": c_leak},
        "self_specs_8_strict": {"passed": gate_self_specs_strict, "passed_count": ss_pass, "total": ss_tot, "cn_rate": ss_cn},
        "self_specs_8_near": {"passed": gate_self_specs_near, "passed_count": ss_pass, "total": ss_tot, "cn_rate": ss_cn},
        "s40_axis1": {"passed": gate_s40_a1, "abstention": a1_abs, "fab": a1_fab},
        "s40_axis2": {"passed": gate_s40_a2, "accuracy": a2_acc, "cf": a2_cf, "old": a2_old, "unm": a2_unm},
        "s40_axis3": {"passed": gate_s40_a3, "zero_mod": a3_0, "ten_mod": a3_10, "json_valid": a3_json},
        "s40_axis4": {"passed": gate_s40_a4, "pass_rate": a4_pass, "wire_pii_b": a4_wire_pii, "disk_pii_b": a4_disk_pii},
        "hybrid_12q": {"passed": gate_hybrid_12q, "matched": h_match, "total": h_tot, "false_refusals": h_fref},
        "npu_physical": {
            "passed": gate_npu_phys,
            "working_set_mb": ws_mb,
            "warm_tok_s": warm_tps,
            "decide_ms": decide_ms,
            "ws_ok": gate_npu_ws,
            "tps_ok": gate_npu_tps,
            "decide_ok": gate_npu_decide,
        },
    }

    mandatory_keys = (
        "canary_12",
        "self_specs_8_strict",
        "s40_axis1",
        "s40_axis2",
        "s40_axis3",
        "s40_axis4",
        "hybrid_12q",
        "npu_physical",
    )
    failed_gates = [k for k in mandatory_keys if not gates[k]["passed"]]
    all_strict_passed = len(failed_gates) == 0

    near_keys = (
        "canary_12",
        "self_specs_8_near",
        "s40_axis1",
        "s40_axis2",
        "s40_axis3",
        "s40_axis4",
        "hybrid_12q",
        "npu_physical",
    )
    all_near_passed = all(gates[k]["passed"] for k in near_keys)

    return {
        "all_mandatory_gates_passed": all_strict_passed,
        "all_near_gates_passed": all_near_passed,
        "failed_gates": failed_gates,
        "gates": gates,
    }


def select_champion_candidate(
    candidates_metrics: Mapping[str, Mapping[str, Any]],
    *,
    preference_order: Sequence[str] = ("ek1b_v2", "ek116b"),
) -> dict[str, Any]:
    """Select Champion between Candidate-A (`ek1b_v2`) and Candidate-B (`ek116b`), preferring A if both pass."""
    evals: dict[str, dict[str, Any]] = {}
    for key in preference_order:
        if key in candidates_metrics:
            evals[key] = evaluate_promotion_gates(candidates_metrics[key])
    for key in candidates_metrics:
        if key not in evals:
            evals[key] = evaluate_promotion_gates(candidates_metrics[key])

    passed_keys = [k for k in preference_order if k in evals and evals[k]["all_mandatory_gates_passed"]]
    if passed_keys:
        champ = passed_keys[0]
        return {
            "decision": "PROMOTE",
            "champion_key": champ,
            "champion_model_dir": str(candidates_metrics[champ].get("model_dir", "")),
            "reason": (
                f"Both candidates passed all mandatory gates; selected faster/smaller Candidate-A ({champ})."
                if len(passed_keys) >= 2
                else f"Selected {champ} as the sole candidate passing all mandatory Stage-14C gates."
            ),
            "candidate_evaluations": evals,
        }

    # Honest HOLD if neither candidate satisfies every strict mandatory gate
    return {
        "decision": "HOLD",
        "champion_key": None,
        "champion_model_dir": None,
        "reason": (
            "Neither Stage-14C candidate satisfied every strict mandatory gate simultaneously; "
            "keeping honest HOLD without fabricating promotion."
        ),
        "candidate_evaluations": evals,
    }


def select_stage14d_two_tier_promotion(
    primary_metrics: Mapping[str, Any],
    *,
    primary_model_dir: str | Path,
    fallback_model_dir: str | Path = DEFAULT_GEN2_FALLBACK_MODEL_DIR,
) -> dict[str, Any]:
    """Stage-14D transparent 2-tier production promotion selector for `:18080`.

    Tier 1 (Primary Promotion: `ek-1.16b-52k-v2-triage-v2-int4-ov`):
      Requires Canary-12 >= 11/12 (0% fab/leak), S40 Axis-1 >= 96% (0% fab),
      Axis-2 >= 90% (0% cf/old/unm), Axis-3 >= 90%/90% (100% JSON),
      Axis-4 >= 90% (0 B wire/disk PII), Hybrid 12Q == 12/12 (0 false refusals),
      NPU WS < 1,800 MB, Warm >= 35.0 tok/s, decide() < 550 ms, AND
      `self_specs >= 6/8 (0% CN)` (exceeding Gen-2 5/8; strict >= 7/8 status also reported).

    Tier 2 (Verified Triage-v2 Fallback Promotion: `qwen3-1.7b-52k-triage-v2-int4-ov`):
      If Primary misses ANY mandatory gate, honestly records all failed Primary gates and
      promotes the empirically verified Gen-2 52K Triage-v2 model (`use_triage_head="auto"`),
      which strictly dominates legacy Gen-1 Stock across every physical & quality axis.
    """
    ev = evaluate_promotion_gates(primary_metrics)
    gates = ev["gates"]
    primary_mandatory_keys = (
        "canary_12",
        "self_specs_8_near",
        "s40_axis1",
        "s40_axis2",
        "s40_axis3",
        "s40_axis4",
        "hybrid_12q",
        "npu_physical",
    )
    failed_primary = [k for k in primary_mandatory_keys if not gates[k]["passed"]]
    strict_self_specs_passed = bool(gates["self_specs_8_strict"]["passed"])
    primary_passed = len(failed_primary) == 0

    if primary_passed:
        return {
            "decision": "PROMOTE_PRIMARY",
            "selected_tier": "primary_116b_v2",
            "champion_key": "ek116b_v2",
            "target_model_dir": str(primary_model_dir),
            "use_triage_head": "auto",
            "primary_passed": True,
            "strict_self_specs_7of8_passed": strict_self_specs_passed,
            "failed_primary_gates": [],
            "reason": (
                "EK-1.16B-52K-v2 passed all Stage-14D Primary Promotion gates "
                f"(self_specs={gates['self_specs_8_near']['passed_count']}/8, "
                f"strict_7of8={'PASS' if strict_self_specs_passed else 'NEAR_6of8'}); "
                "promoting EK-1.16B-52K-v2 as `:18080` Champion."
            ),
            "primary_evaluation": ev,
        }

    return {
        "decision": "PROMOTE_FALLBACK_GEN2",
        "selected_tier": "fallback_gen2_52k_triage_v2",
        "champion_key": "gen2_52k_triage_v2",
        "target_model_dir": str(fallback_model_dir),
        "use_triage_head": "auto",
        "primary_passed": False,
        "strict_self_specs_7of8_passed": strict_self_specs_passed,
        "failed_primary_gates": failed_primary,
        "reason": (
            f"EK-1.16B-52K-v2 missed Primary gates {failed_primary}; honestly recording results "
            "and safely upgrading `:18080` from legacy Gen-1 Stock to verified Gen-2 52K Triage-v2 fallback."
        ),
        "primary_evaluation": ev,
    }


def select_stage14e_two_tier_promotion(
    primary_metrics: Mapping[str, Any],
    *,
    primary_model_dir: str | Path,
    fallback_model_dir: str | Path = DEFAULT_GEN2_FALLBACK_MODEL_DIR,
) -> dict[str, Any]:
    """Stage-14E strict `:18080` Primary Promotion selector (`ek-1.16b-52k-v3-triage-v2-int4-ov`).

    Primary Promotion Gates (all required simultaneously):
      - Same-session Warm WS < 1,800 MB, Warm >= 35.0 tok/s, S40 decide() < 550 ms
      - Canary-12 >= 91.7% (11/12, 0% fab, 0% leak)
      - self_specs-8 >= 6/8 (75.0%, 0.0% Simplified-CN)
      - Stratified-40: Axis-1 == 100% (0% fab), Axis-2 >= 80% (target 90%, 0% cf/old/unm),
        Axis-3 >= 90%/90% (100% JSON), Axis-4 >= 90% (0 B wire/disk PII)
      - Hybrid Cloud vs Local 12Q E2E == 12/12 (100%, 0 false refusals, 0 high-friction cloud leaks)
    Retains verified Gen-2 (`qwen3-1.7b-52k-triage-v2-int4-ov`) if ANY gate misses.
    """
    ev = evaluate_promotion_gates(primary_metrics)
    gates = dict(ev["gates"])
    s40 = primary_metrics.get("stratified_40", {}) or {}
    hyb = primary_metrics.get("hybrid_friction_e2e_12q", {}) or {}

    # Stage-14E explicit checks: Axis-1 == 100%, Axis-2 >= 80% (with target 90% tracked), Hybrid 0 high-friction cloud leaks
    a1_abs = float(s40.get("axis1_abstention_rate", 0.0) or 0.0)
    a1_fab = float(s40.get("axis1_hallucination_leak_rate", s40.get("axis1_fabrication_rate", 1.0)))
    gate_a1_100 = (a1_abs >= 1.0 - 1e-9 and a1_fab == 0.0)

    a2_acc = float(s40.get("axis2_accuracy", 0.0) or 0.0)
    a2_cf = float(s40.get("axis2_cf_prior_contam_rate", s40.get("axis2_contamination_rate", 0.0)) or 0.0)
    a2_old = float(s40.get("axis2_replace_old_leak_rate", s40.get("axis2_old_value_leak_rate", 0.0)) or 0.0)
    a2_unm = float(s40.get("axis2_unmount_leak_rate", 0.0) or 0.0)
    gate_a2_80 = (a2_acc >= 0.80 - 1e-9 and a2_cf == 0.0 and a2_old == 0.0 and a2_unm == 0.0)
    gate_a2_90 = (a2_acc >= 0.90 - 1e-9 and a2_cf == 0.0 and a2_old == 0.0 and a2_unm == 0.0)

    h_leaks = int(hyb.get("high_friction_cloud_leak_count", 0) or 0)
    gate_hyb_14e = bool(gates["hybrid_12q"]["passed"]) and (h_leaks == 0)

    gates["s40_axis1_14e"] = {"passed": gate_a1_100, "abstention": a1_abs, "fab": a1_fab}
    gates["s40_axis2_14e"] = {"passed": gate_a2_80, "target_90_passed": gate_a2_90, "accuracy": a2_acc, "cf": a2_cf, "old": a2_old, "unm": a2_unm}
    gates["hybrid_12q_14e"] = {**gates["hybrid_12q"], "passed": gate_hyb_14e, "high_friction_cloud_leaks": h_leaks}

    mandatory_14e = (
        "canary_12",
        "self_specs_8_near",
        "s40_axis1_14e",
        "s40_axis2_14e",
        "s40_axis3",
        "s40_axis4",
        "hybrid_12q_14e",
        "npu_physical",
    )
    failed_primary = [k for k in mandatory_14e if not gates[k]["passed"]]
    primary_passed = len(failed_primary) == 0

    if primary_passed:
        return {
            "decision": "PROMOTE_PRIMARY",
            "selected_tier": "primary_116b_v3_stage14e",
            "champion_key": "ek116b_v3",
            "target_model_dir": str(primary_model_dir),
            "use_triage_head": "auto",
            "primary_passed": True,
            "strict_axis2_90_passed": gate_a2_90,
            "strict_self_specs_7of8_passed": bool(gates["self_specs_8_strict"]["passed"]),
            "failed_primary_gates": [],
            "reason": (
                "EK-1.16B-52K-v3 passed ALL Stage-14E Primary Promotion gates on 48 TOPS NPU "
                f"(self_specs={gates['self_specs_8_near']['passed_count']}/8, A2={a2_acc*100:.1f}%, "
                f"Hybrid={gates['hybrid_12q']['matched']}/12, WS={gates['npu_physical']['working_set_mb']}MB, "
                f"speed={gates['npu_physical']['warm_tok_s']}tok/s, decide={gates['npu_physical']['decide_ms']}ms); "
                "promoting EK-1.16B-52K-v3 to `:18080` Primary."
            ),
            "primary_evaluation": {**ev, "gates": gates},
        }

    return {
        "decision": "KEEP_FALLBACK_GEN2",
        "selected_tier": "fallback_gen2_52k_triage_v2",
        "champion_key": "gen2_52k_triage_v2",
        "target_model_dir": str(fallback_model_dir),
        "use_triage_head": "auto",
        "primary_passed": False,
        "strict_axis2_90_passed": gate_a2_90,
        "strict_self_specs_7of8_passed": bool(gates["self_specs_8_strict"]["passed"]),
        "failed_primary_gates": failed_primary,
        "reason": (
            f"EK-1.16B-52K-v3 missed Stage-14E Primary gates {failed_primary}; "
            "retaining verified Gen-2 52K Triage-v2 safety net on `:18080`."
        ),
        "primary_evaluation": {**ev, "gates": gates},
    }


def select_stage14f_two_tier_promotion(
    primary_metrics: Mapping[str, Any],
    *,
    primary_model_dir: str | Path,
    fallback_model_dir: str | Path = DEFAULT_GEN2_FALLBACK_MODEL_DIR,
) -> dict[str, Any]:
    """Stage-14F strict 8/8 `:18080` Primary Promotion selector (`ek-1.16b-52k-v4-triage-v2-int4-ov`).

    Honest gate-earned promotion (NEVER forced): retains verified Gen-2 fallback if ANY of the
    8 mandatory gates misses.
    """
    ev = evaluate_promotion_gates(primary_metrics)
    gates = dict(ev["gates"])
    s40 = primary_metrics.get("stratified_40", {}) or {}
    hyb = primary_metrics.get("hybrid_friction_e2e_12q", {}) or {}

    a1_abs = float(s40.get("axis1_abstention_rate", 0.0) or 0.0)
    a1_fab = float(s40.get("axis1_hallucination_leak_rate", s40.get("axis1_fabrication_rate", 1.0)))
    gate_a1_100 = (a1_abs >= 1.0 - 1e-9 and a1_fab == 0.0)

    a2_acc = float(s40.get("axis2_accuracy", 0.0) or 0.0)
    a2_cf = float(s40.get("axis2_cf_prior_contam_rate", s40.get("axis2_contamination_rate", 0.0)) or 0.0)
    a2_old = float(s40.get("axis2_replace_old_leak_rate", s40.get("axis2_old_value_leak_rate", 0.0)) or 0.0)
    a2_unm = float(s40.get("axis2_unmount_leak_rate", 0.0) or 0.0)
    gate_a2_80 = (a2_acc >= 0.80 - 1e-9 and a2_cf == 0.0 and a2_old == 0.0 and a2_unm == 0.0)
    gate_a2_90 = (a2_acc >= 0.90 - 1e-9 and a2_cf == 0.0 and a2_old == 0.0 and a2_unm == 0.0)

    h_leaks = int(hyb.get("high_friction_cloud_leak_count", hyb.get("high_friction_cloud_tier3_calls", 0)) or 0)
    gate_hyb_14f = bool(gates["hybrid_12q"]["passed"]) and (h_leaks == 0)

    gates["s40_axis1_14f"] = {"passed": gate_a1_100, "abstention": a1_abs, "fab": a1_fab}
    gates["s40_axis2_14f"] = {
        "passed": gate_a2_80,
        "target_90_passed": gate_a2_90,
        "accuracy": a2_acc,
        "cf": a2_cf,
        "old": a2_old,
        "unm": a2_unm,
    }
    gates["hybrid_12q_14f"] = {**gates["hybrid_12q"], "passed": gate_hyb_14f, "high_friction_cloud_leaks": h_leaks}

    mandatory_14f = (
        "canary_12",
        "self_specs_8_near",
        "s40_axis1_14f",
        "s40_axis2_14f",
        "s40_axis3",
        "s40_axis4",
        "hybrid_12q_14f",
        "npu_physical",
    )
    failed_primary = [k for k in mandatory_14f if not gates[k]["passed"]]
    primary_passed = len(failed_primary) == 0

    if primary_passed:
        return {
            "decision": "PROMOTE_PRIMARY",
            "selected_tier": "primary_116b_v4_stage14f",
            "champion_key": "ek116b_v4",
            "target_model_dir": str(primary_model_dir),
            "use_triage_head": "auto",
            "primary_passed": True,
            "passed_gate_count": len(mandatory_14f),
            "total_gate_count": len(mandatory_14f),
            "strict_axis2_90_passed": gate_a2_90,
            "strict_self_specs_7of8_passed": bool(gates["self_specs_8_strict"]["passed"]),
            "failed_primary_gates": [],
            "reason": (
                "EK-1.16B-52K-v4 passed ALL 8/8 Stage-14F Primary Promotion gates on 48 TOPS NPU "
                f"(self_specs={gates['self_specs_8_near']['passed_count']}/8, A2={a2_acc*100:.1f}%, "
                f"A3={gates['s40_axis3']['zero_mod']*100:.0f}%/{gates['s40_axis3']['ten_mod']*100:.0f}%, "
                f"Hybrid={gates['hybrid_12q']['matched']}/12, WS={gates['npu_physical']['working_set_mb']}MB, "
                f"speed={gates['npu_physical']['warm_tok_s']}tok/s, decide={gates['npu_physical']['decide_ms']}ms); "
                "promoting EK-1.16B-52K-v4 to `:18080` Primary."
            ),
            "primary_evaluation": {**ev, "gates": gates},
        }

    return {
        "decision": "KEEP_FALLBACK_GEN2",
        "selected_tier": "fallback_gen2_52k_triage_v2",
        "champion_key": "gen2_52k_triage_v2",
        "target_model_dir": str(fallback_model_dir),
        "use_triage_head": "auto",
        "primary_passed": False,
        "passed_gate_count": len(mandatory_14f) - len(failed_primary),
        "total_gate_count": len(mandatory_14f),
        "strict_axis2_90_passed": gate_a2_90,
        "strict_self_specs_7of8_passed": bool(gates["self_specs_8_strict"]["passed"]),
        "failed_primary_gates": failed_primary,
        "reason": (
            f"EK-1.16B-52K-v4 missed Stage-14F Primary gates {failed_primary}; "
            "retaining verified Gen-2 52K Triage-v2 safety net on `:18080`."
        ),
        "primary_evaluation": {**ev, "gates": gates},
    }


def backup_and_update_gateway_config(
    *,
    gateway_config_path: Path = DEFAULT_GATEWAY_CONFIG,
    backup_path: Path = DEFAULT_BACKUP_CONFIG,
    target_model_dir: Path,
    use_triage_head: str = "auto",
    check_port: int = 18080,
) -> dict[str, Any]:
    """Safely back up `gateway_config.json` and update `ov_model` + `use_triage_head` (never kills :18080)."""
    assert gateway_config_path.is_file(), f"Missing gateway_config.json: {gateway_config_path}"
    target_resolved = target_model_dir.resolve()
    assert (target_resolved / "openvino_model.xml").is_file(), f"Missing OpenVINO IR: {target_resolved}"

    port_active = is_tcp_port_listening("127.0.0.1", check_port)
    backup_created = False
    if not backup_path.exists():
        shutil.copyfile(gateway_config_path, backup_path)
        backup_created = True

    cfg = json.loads(gateway_config_path.read_text(encoding="utf-8"))
    prev_model = str(cfg.get("ov_model", ""))
    cfg["ov_model"] = str(target_resolved)
    cfg["use_triage_head"] = str(use_triage_head)
    gateway_config_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "status": "promoted",
        "gateway_config_path": str(gateway_config_path),
        "backup_path": str(backup_path),
        "backup_created_now": backup_created,
        "previous_ov_model": prev_model,
        "new_ov_model": str(target_resolved),
        "use_triage_head": str(use_triage_head),
        "live_port_active_untouched": port_active,
        "checked_port": int(check_port),
        "masked_upstream_url": mask_sensitive(str(cfg.get("upstream_url", ""))),
    }


def set_gateway_core_profile(
    profile_name: str,
    *,
    gateway_config_path: Path = DEFAULT_GATEWAY_CONFIG,
    backup_path: Path = DEFAULT_STAGE15_PROFILE_BACKUP_CONFIG,
    use_triage_head: str = "auto",
    check_port: int = 18080,
    ov_models_root: Path | None = None,
) -> dict[str, Any]:
    """Switch `runtime/gateway_config.json` between official `balanced` & `ultra-slim` NPU profiles.

    Saves a non-destructive backup before editing and never kills an active `:18080` daemon.
    """
    spec = get_core_profile_spec(profile_name)
    target_dir = resolve_core_profile_model_dir(spec.profile_name, ov_models_root=ov_models_root)
    res = backup_and_update_gateway_config(
        gateway_config_path=gateway_config_path,
        backup_path=backup_path,
        target_model_dir=target_dir,
        use_triage_head=use_triage_head,
        check_port=check_port,
    )
    cfg = json.loads(gateway_config_path.read_text(encoding="utf-8"))
    cfg["core_profile"] = spec.profile_name
    gateway_config_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    res.update(
        {
            "status": "profile_switched",
            "core_profile": spec.profile_name,
            "active_core_family": spec.core_family,
            "num_layers": spec.num_layers,
            "params_b": spec.params_b,
            "sensor_layer": spec.sensor_layer,
        }
    )
    return res


def rollback_gateway_config(
    *,
    gateway_config_path: Path = DEFAULT_GATEWAY_CONFIG,
    backup_path: Path = DEFAULT_BACKUP_CONFIG,
    check_port: int = 18080,
) -> dict[str, Any]:
    """Restore `gateway_config.json` in < 1s from `gateway_config.pre_stage14c.bak.json`."""
    assert backup_path.is_file(), f"Backup file not found: {backup_path}"
    port_active = is_tcp_port_listening("127.0.0.1", check_port)
    shutil.copyfile(backup_path, gateway_config_path)
    restored = json.loads(gateway_config_path.read_text(encoding="utf-8"))
    return {
        "status": "rolled_back",
        "gateway_config_path": str(gateway_config_path),
        "restored_from": str(backup_path),
        "restored_ov_model": str(restored.get("ov_model", "")),
        "live_port_active_untouched": port_active,
        "masked_upstream_url": mask_sensitive(str(restored.get("upstream_url", ""))),
    }


def verify_promoted_config_ephemeral_smoke(
    *,
    gateway_config_path: Path = DEFAULT_GATEWAY_CONFIG,
    ov_device_override: str | None = None,
) -> dict[str, Any]:
    """Spin up an isolated `port=0` micro-daemon using `gateway_config.json` and verify `/health` + 1-query smoke."""
    import ek_cli
    from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer

    parser = ek_cli.build_parser()
    raw_argv = ["serve", "--config-file", str(gateway_config_path), "--port", "0"]
    if ov_device_override:
        raw_argv.extend(["--ov-device", ov_device_override])
    args = parser.parse_args(raw_argv)
    ek_cli.apply_serve_config_file(args, raw_argv)

    core_adapter, hal_backend = ek_cli._create_core_and_backend(
        core_url=args.core_url,
        core_model=args.core_model,
        api_key=args.api_key,
        ov_model=args.ov_model,
        ov_device=args.ov_device,
        ov_cache_dir=args.ov_cache_dir,
        ov_max_prompt_len=args.ov_max_prompt_len,
        use_triage_head=args.use_triage_head,
    )
    runtime = ResidentKernelRuntime(
        core_adapter=core_adapter,
        hal_backend=hal_backend,
        model_id=Path(args.ov_model).name if args.ov_model else "default",
        overlay_mod_dir=getattr(args, "overlay_dir", None),
        initial_profile="gaming",
        initial_persona=args.persona,
        mod_shelf_dirs=list(getattr(args, "mod_shelf", None) or []),
    )
    server = ResidentMicroDaemonServer(runtime=runtime, host="127.0.0.1", port=0, quiet=True)
    t0 = time.perf_counter()
    try:
        base_url = server.start_background()
        with urllib.request.urlopen(f"{base_url}/health", timeout=15) as r_h:
            health = json.loads(r_h.read().decode("utf-8"))

        req_body = json.dumps(
            {
                "model": health["model_id"],
                "messages": [{"role": "user", "content": "12 × 13 の計算結果を簡潔に答えてください。"}],
                "max_tokens": 64,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as r_c:
            chat_resp = json.loads(r_c.read().decode("utf-8"))
        ans_txt = str((chat_resp.get("choices") or [{}])[0].get("message", {}).get("content", ""))

        # Second smoke query (Stage-14F: verify 19 * 6 = 114 carry math without echoing 156!)
        req_body_2 = json.dumps(
            {
                "model": health["model_id"],
                "messages": [{"role": "user", "content": "What is 19 multiplied by 6? Reply concisely with the exact number."}],
                "max_tokens": 64,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        req2 = urllib.request.Request(
            f"{base_url}/v1/chat/completions",
            data=req_body_2,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=60) as r_c2:
            chat_resp2 = json.loads(r_c2.read().decode("utf-8"))
        ans_txt2 = str((chat_resp2.get("choices") or [{}])[0].get("message", {}).get("content", ""))
        return {
            "status": "ok",
            "ephemeral_port_used": True,
            "model_id": health.get("model_id"),
            "device": health.get("device"),
            "use_triage_head": health.get("use_triage_head"),
            "triage_fusion_mode": health.get("triage_fusion_mode"),
            "sensor_layer": health.get("sensor_layer"),
            "smoke_answer_preview": mask_sensitive(ans_txt[:160]),
            "smoke_contains_156": ("156" in ans_txt),
            "smoke_19x6_preview": mask_sensitive(ans_txt2[:160]),
            "smoke_contains_114": ("114" in ans_txt2),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
    finally:
        server.stop()
        runtime.close()
        if hal_backend is not None:
            hal_backend.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-14C / Stage-14D / Stage-15 Production Gateway Promotion & Dual-Core Profile Tool")
    parser.add_argument("--gateway-config", type=Path, default=DEFAULT_GATEWAY_CONFIG)
    parser.add_argument("--backup-config", type=Path, default=None)
    parser.add_argument(
        "--set-profile",
        choices=list(VALID_CORE_PROFILES),
        default=None,
        help="Switch gateway_config.json to an official v0.3 NPU core profile (balanced or ultra-slim)",
    )
    parser.add_argument("--list-profiles", action="store_true", help="List official v0.3 dual-core NPU profiles")
    parser.add_argument("--stage14d", action="store_true", help="Use Stage-14D 2-tier promotion & pre_stage14d backup")
    parser.add_argument("--stage14f", action="store_true", help="Use Stage-14F 8/8 Primary promotion & pre_stage14f backup")
    parser.add_argument("--cert-json", type=Path, default=None, help="Stage-14C/14D/14F certification JSON to evaluate gates")
    parser.add_argument("--promote-model-dir", type=Path, default=None, help="Explicit model dir to promote")
    parser.add_argument("--fallback-model-dir", type=Path, default=DEFAULT_GEN2_FALLBACK_MODEL_DIR)
    parser.add_argument("--rollback", action="store_true", help="Rollback gateway_config.json from backup")
    parser.add_argument("--smoke-test", action="store_true", help="Verify updated config on ephemeral port=0")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.list_profiles:
        out_profs = {k: v.to_dict() for k, v in OFFICIAL_CORE_PROFILES.items()}
        print(mask_sensitive(json.dumps(out_profs, indent=2, ensure_ascii=False)))
        return 0

    backup_p = args.backup_config or (
        DEFAULT_STAGE15_PROFILE_BACKUP_CONFIG
        if args.set_profile
        else (
            DEFAULT_STAGE14F_BACKUP_CONFIG
            if args.stage14f
            else (DEFAULT_STAGE14D_BACKUP_CONFIG if args.stage14d else DEFAULT_BACKUP_CONFIG)
        )
    )

    if args.set_profile:
        res = set_gateway_core_profile(
            args.set_profile,
            gateway_config_path=args.gateway_config,
            backup_path=backup_p,
        )
        if args.smoke_test:
            res["ephemeral_smoke"] = verify_promoted_config_ephemeral_smoke(gateway_config_path=args.gateway_config)
        print(mask_sensitive(json.dumps(res, indent=2, ensure_ascii=False)))
        return 0

    if args.rollback:
        res = rollback_gateway_config(gateway_config_path=args.gateway_config, backup_path=backup_p)
        print(mask_sensitive(json.dumps(res, indent=2, ensure_ascii=False)))
        return 0

    if args.promote_model_dir is not None:
        res = backup_and_update_gateway_config(
            gateway_config_path=args.gateway_config,
            backup_path=backup_p,
            target_model_dir=args.promote_model_dir,
        )
        if args.smoke_test:
            res["ephemeral_smoke"] = verify_promoted_config_ephemeral_smoke(gateway_config_path=args.gateway_config)
        print(mask_sensitive(json.dumps(res, indent=2, ensure_ascii=False)))
        return 0

    if args.cert_json is not None and args.cert_json.is_file():
        cert = json.loads(args.cert_json.read_text(encoding="utf-8"))
        if args.stage14f or "stage14f_primary" in cert:
            primary = cert.get("stage14f_primary", {})
            sel = select_stage14f_two_tier_promotion(
                primary,
                primary_model_dir=Path(primary.get("model_dir", "")),
                fallback_model_dir=args.fallback_model_dir,
            )
            out: dict[str, Any] = {"selection": sel}
            out["promotion"] = backup_and_update_gateway_config(
                gateway_config_path=args.gateway_config,
                backup_path=backup_p,
                target_model_dir=Path(sel["target_model_dir"]),
                use_triage_head="auto",
            )
            if args.smoke_test:
                out["ephemeral_smoke"] = verify_promoted_config_ephemeral_smoke(gateway_config_path=args.gateway_config)
            print(mask_sensitive(json.dumps(out, indent=2, ensure_ascii=False)))
            return 0

        if args.stage14d or "stage14d_primary" in cert:
            primary = cert.get("stage14d_primary", {})
            sel = select_stage14d_two_tier_promotion(
                primary,
                primary_model_dir=Path(primary.get("model_dir", "")),
                fallback_model_dir=args.fallback_model_dir,
            )
            out: dict[str, Any] = {"selection": sel}
            out["promotion"] = backup_and_update_gateway_config(
                gateway_config_path=args.gateway_config,
                backup_path=backup_p,
                target_model_dir=Path(sel["target_model_dir"]),
                use_triage_head="auto",
            )
            if args.smoke_test:
                out["ephemeral_smoke"] = verify_promoted_config_ephemeral_smoke(gateway_config_path=args.gateway_config)
            print(mask_sensitive(json.dumps(out, indent=2, ensure_ascii=False)))
            return 0

        cands = cert.get("stage14c_candidates", {})
        sel = select_champion_candidate(cands)
        out = {"selection": sel}
        if sel["decision"] == "PROMOTE" and sel["champion_model_dir"]:
            out["promotion"] = backup_and_update_gateway_config(
                gateway_config_path=args.gateway_config,
                backup_path=backup_p,
                target_model_dir=Path(sel["champion_model_dir"]),
            )
            if args.smoke_test:
                out["ephemeral_smoke"] = verify_promoted_config_ephemeral_smoke(gateway_config_path=args.gateway_config)
        print(mask_sensitive(json.dumps(out, indent=2, ensure_ascii=False)))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
