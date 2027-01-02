"""Stage-34 Self-Check & E2E Audit: Studio v3 4-Pack Forge, 8-Gate Linter & Daemon API.

Usage:
    poc\\.venv\\Scripts\\python.exe poc\\poc_a_router\\run_stage34_studio_v3_e2e_audit.py --self-check
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.ek_compile_fast import HashedCharNgramEncoder256
from ek_core.slim_db import SlimHybridDB
from poc_a_router.aimod_linter import lint_aimod
from poc_a_router.crystallized_promoter import list_promotable_topics, promote_crystallized_to_aimod
from poc_a_router.ek_daemon import ResidentKernelRuntime
from scripts.studio_v3_forge import (
    forge_knowledge_pack,
    forge_model_roster_pack,
    forge_roleplay_world_pack,
)


class _DummyCore:
    """Minimal offline core stub for Daemon Stage-34 API self-check."""

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 64) -> str:
        return "了解しました。"

    def close(self) -> None:
        return None


def run_self_check() -> dict[str, Any]:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ek_stage34_audit_") as td:
        root = Path(td)

        # 1. Knowledge pack (AST + MD) + 8-gate lint
        src = root / "sample.py"
        src.write_text(
            '"""Orbital relay router."""\n'
            "def route_signal(chan: str) -> str:\n"
            '    """Route channel signal cleanly."""\n'
            "    return chan\n",
            encoding="utf-8",
        )
        k_out = root / "know.aimod"
        k_res = forge_knowledge_pack(
            mod_id="audit.knowledge.relay",
            display_name="Relay Spec",
            out_mod_dir=k_out,
            input_paths=[src],
            export_zip=True,
        )
        assert k_res["lint_report"]["passed"] is True
        assert lint_aimod(k_res["zip_package"]["path"])["passed"] is True

        # 2. Roleplay world pack (100% IP-neutral) + 8-gate lint
        lore = root / "world.md"
        lore.write_text(
            "# 観測所アークライト\n\n"
            "## 気象観測ルール\n"
            "気圧計 P-12 が 960 hPa を下回ると自動退避信号 SIG-4 が送信される。\n",
            encoding="utf-8",
        )
        chars = root / "chars.json"
        chars.write_text(
            json.dumps(
                [
                    {
                        "character_id": "sora",
                        "display_name": "ソラ",
                        "gender": "female",
                        "role_label": "観測主任",
                        "speech_register": "polite",
                        "domain_facts": "気圧計P-12と自動退避信号SIG-4の監視責任者。",
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        rp_out = root / "rp.aimod"
        rp_res = forge_roleplay_world_pack(
            mod_id="audit.rp.arclight",
            display_name="観測所アークライト",
            out_mod_dir=rp_out,
            lore_paths=[lore],
            characters_path=chars,
        )
        assert rp_res["lint_report"]["passed"] is True

        # 3. Model roster pack + 8-gate lint
        ros_out = root / "roster.aimod"
        ros_res = forge_model_roster_pack(
            mod_id="audit.roster.v3",
            out_mod_dir=ros_out,
            workers=[
                {
                    "agent_id": "local_core",
                    "display_name": "Local Core",
                    "tier": 1,
                    "protocol": "openai_chat_v1",
                    "endpoint": "http://127.0.0.1:18080/v1",
                    "privacy_level": "LOCAL_STRICT",
                    "capabilities": {
                        "domains": ["general"],
                        "modalities_in": ["text"],
                        "modalities_out": ["text"],
                        "max_context_tokens": 4096,
                        "max_cloud_friction": 0.0,
                        "tags": ["local"],
                    },
                    "performance_profile": {
                        "quality_tier": 2,
                        "avg_ttft_ms": 120.0,
                        "avg_tok_per_sec": 40.0,
                        "cost_per_1k_tokens_usd": 0.0,
                        "wake_on_demand": False,
                    },
                }
            ],
        )
        assert ros_res["lint_report"]["passed"] is True

        # 4. Daemon API integration (`lint_mod_cartridge`, `list_crystallized_topics`, `promote_crystallized`, `forge_studio_v3`)
        overlay_dir = root / "99_user_crystallized.aimod"
        (overlay_dir / "memory").mkdir(parents=True)
        ov_db = SlimHybridDB(overlay_dir / "memory" / "verified.db", readonly=False, mod_id="99_user_crystallized")
        enc = HashedCharNgramEncoder256()
        try:
            sample_lan_ip = ".".join(("10", "0", "5", "9"))
            ov_db.record_verified_delegation(
                query_text="観測所の警報コードは？",
                distilled_answer=f"自動退避信号 SIG-4 が発報されます (確認ノード {sample_lan_ip})。",
                worker_agent_id="local_core",
                domain_tag="arclight_ops",
                vec_256=enc("arclight_ops", "SIG-4"),
            )
            assert len(list_promotable_topics(ov_db)) >= 1
            prom_out = root / "prom.aimod"
            prom_res = promote_crystallized_to_aimod(
                ov_db,
                topics="arclight_ops",
                out_mod_dir=prom_out,
                export_zip=True,
            )
            assert prom_res["lint_report"]["passed"] is True
        finally:
            ov_db.close()

        rt = ResidentKernelRuntime(
            core_adapter=_DummyCore(),
            overlay_mod_dir=overlay_dir,
            check_worker_health=False,
        )
        try:
            rt.mount_mod(str(rp_out), activate=True)
            api_lint = rt.lint_mod_cartridge(mod_id="audit.rp.arclight")
            assert api_lint["passed"] is True
            api_topics = rt.list_crystallized_topics()
            assert api_topics["count"] >= 1
            api_prom = rt.promote_crystallized(
                topics="arclight_ops",
                out_dir=str(root / "api_prom.aimod"),
                export_zip=True,
                register_to_shelf=False,
            )
            assert api_prom["lint_report"]["passed"] is True
            api_v3 = rt.forge_studio_v3(
                {
                    "pack_kind": "knowledge",
                    "mod_id": "audit.api.v3know",
                    "display_name": "API Forged Knowledge",
                    "out_dir": str(root / "api_v3.aimod"),
                    "inline_markdown": "# 衛星通信メモ\n\n周波数帯 KA-28 を使用する。",
                }
            )
            assert api_v3["lint_report"]["passed"] is True
        finally:
            rt.close()

    return {
        "status": "PASS",
        "stage": "34",
        "checks": [
            "knowledge_ast_and_zip_lint_8of8",
            "roleplay_world_turnkey_lint_8of8",
            "model_roster_lint_8of8",
            "crystallized_promoter_pii_scrub_lint_8of8",
            "daemon_stage34_apis",
        ],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-34 Studio v3 & 8-Gate Linter E2E Audit")
    parser.add_argument("--self-check", action="store_true", help="Run offline E2E self-check")
    args = parser.parse_args()
    if not args.self_check:
        parser.print_help()
        return 0
    res = run_self_check()
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
