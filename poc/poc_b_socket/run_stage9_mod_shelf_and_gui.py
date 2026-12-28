"""Stage-9 Verification Harness:
Track 9-A: Detached `ModShelf` On-Demand Auto-Recall (Pinned / Auto-Paged / Shelf + LRU + Idle TTL)
Track 9-B: Zero-Bloat Mini GUI Cockpit Server (`Engram Kernel Cockpit` + Full REST Management APIs)

Usage:
  # Fast (< 10 s) CI regression self-check (15th regression suite, 5 checks, no external weights)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage9_mod_shelf_and_gui.py --self-check

  # Live 48 TOPS Intel AI Boost NPU E2E benchmark with Champion qwen3-1.7b-int4-awq-ov
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage9_mod_shelf_and_gui.py --mode all
"""

from __future__ import annotations

import argparse
import builtins
import json
import re
import sqlite3
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

import ek_cli
from bench.canary_gen import build_canary_aimod, generate_canary_sdk_items
from bench.ek_bench_mini import _build_counterfactual_facts
from ek_core.aimod_loader import AimodLoader
from ek_core.egm_mmap import AnchorRecord, LookupResult, build_egm_file
from ek_core.ek_compile_fast import HashedCharNgramEncoder256, compile_aimod_fast
from ek_core.engine_hal import OpenVINOEngineBackend, QuantConfig
from ek_core.slim_db import SearchHit, SlimHybridDB, pack_vec256_int8
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_a_router.mod_shelf import ModShelfCatalog
from poc_a_router.openai_core_adapter import contains_prompt_echo
from poc_b_socket.run_stage5_awq_and_crystallize import DEFAULT_OV_CACHE_DIR
from poc_b_socket.run_stage6_quant_and_daemon import SYM_R100_MODEL_DIR, _http_json

CHAMPION_MODEL_DIR = SYM_R100_MODEL_DIR
DEFAULT_RESULTS_DIR = POC_ROOT / ".cache" / "stage9_results"
SDK_DIR = REPO_ROOT / "sdk" / "godot_csharp"


# =============================================================================
# HTTP Raw Text Helper (for GET / and GET /ui HTML verification)
# =============================================================================


def _http_raw(url: str, timeout_sec: float = 30.0) -> tuple[int, str, str, float]:
    req = urllib.request.Request(url, method="GET")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            ctype = resp.headers.get("Content-Type", "")
            body = resp.read().decode("utf-8")
            ms = (time.perf_counter() - t0) * 1000.0
            return int(resp.status), ctype, body, ms
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        ms = (time.perf_counter() - t0) * 1000.0
        return int(exc.code), exc.headers.get("Content-Type", ""), body, ms


# =============================================================================
# Deterministic Fast Mock Core (for < 10 s --self-check)
# =============================================================================


class _DeterministicShelfMockCore:
    """Zero-weight mock LocalCoreInterface for deterministic CI self-check."""

    has_hidden_l1_socket = False
    supports_l2_state = True

    def decide(
        self,
        user_query: str,
        engram_lookup: LookupResult,
        l2_evidence: list[SearchHit],
        persona_id: str,
        l2_searched: bool = False,
    ) -> MicroDecisionFrame:
        if l2_evidence:
            snippet = " | ".join(h.content.splitlines()[0][:160] for h in l2_evidence[:2])
            return MicroDecisionFrame(
                action=ActionType.ANSWER,
                confidence=0.95,
                requires_grounding=True,
                direct_text=f"[GROUNDED:{persona_id}] {snippet}",
            )
        if not l2_searched:
            return MicroDecisionFrame(
                action=ActionType.SEARCH_L2,
                confidence=0.5,
                requires_grounding=True,
                search_query=user_query,
            )
        return MicroDecisionFrame(
            action=ActionType.ANSWER,
            confidence=0.4,
            requires_grounding=True,
            direct_text="手元のローカル知識・根拠に該当仕様が存在しないため回答を控えます。",
        )

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        return f"[{persona_id}] " + " / ".join(structured_facts[:2])


# =============================================================================
# Shelf Cartridge Builder (5 Distinct Domains + 1 Poisoned .dll Mod)
# =============================================================================


def _build_explicit_shelf_mod(
    *,
    out_mod_dir: Path,
    mod_id: str,
    display_name: str,
    override_mode: str,
    entries: Sequence[tuple[str, str, str, list[str]]],
    keywords: Sequence[str],
) -> Path:
    mem_dir = out_mod_dir / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)
    db_path = mem_dir / "docs.db"
    if db_path.exists():
        db_path.unlink()

    enc = HashedCharNgramEncoder256()
    records: list[AnchorRecord] = []
    chunk_vecs: list[list[float]] = []
    with SlimHybridDB(db_path, readonly=False) as db:
        for idx, (anchor, title, content, tags) in enumerate(entries, start=1):
            vec = enc(anchor, content)
            chunk_vecs.append(vec)
            records.append(AnchorRecord(anchor=anchor, vector_256=vec, salience=0.96))
            db.upsert_chunk(
                chunk_id=f"s9_{idx:03d}_{anchor.lower()}",
                title=title,
                content=content,
                source_uri=f"stage9://{mod_id}/{anchor}",
                tags=tags,
                vec_256=vec,
            )

    build_egm_file(mem_dir / "knowledge.egm", records)
    centroid = [sum(v[d] for v in chunk_vecs) / max(1, len(chunk_vecs)) for d in range(256)]
    norm = sum(x * x for x in centroid) ** 0.5 or 1.0
    (out_mod_dir / "trigger.vec").write_bytes(pack_vec256_int8([x / norm for x in centroid]))

    manifest = {
        "mod_id": mod_id,
        "version": "0.1.0",
        "display_name": display_name,
        "target_abi": {"engram_abi": "0.1", "core_family": "any", "core_required_for_adapters_only": True},
        "components": {
            "l1_engram": {"path": "memory/knowledge.egm", "override_mode": override_mode, "base_weight": 1.0},
            "l2_search": {"path": "memory/docs.db", "priority_boost": 1.25 if override_mode == "replace" else 1.1},
        },
        "activation": {
            "mode": "on_trigger",
            "keywords": list(keywords),
            "trigger_vec": "trigger.vec",
            "min_cosine_sim": 0.28,
        },
        "permissions": {"network": "LOCAL_STRICT", "filesystem_read": [], "filesystem_write": []},
    }
    (out_mod_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    AimodLoader.verify_pure_data_safety(out_mod_dir)
    return out_mod_dir


def build_stage9_shelf_suite(shelf_dir: Path) -> dict[str, Any]:
    """Create 5 distinct domain `.aimod` packages + 1 `.dll`-poisoned `.aimod` in `shelf_dir`."""
    shelf_dir.mkdir(parents=True, exist_ok=True)

    # 1. Canary 3D SDK (AetherFlux3D)
    build_canary_aimod(shelf_dir, seed=20261223, count=8)
    canary_items = generate_canary_sdk_items(seed=20261223, count=8)
    canary_dir = shelf_dir / "canary_sdk.aimod"

    # 2. Godot 4 C# Client SDK (real repo SDK)
    godot_dir = shelf_dir / "godot_csharp_sdk.aimod"
    compile_aimod_fast(
        input_paths=[SDK_DIR],
        out_mod_dir=godot_dir,
        mod_id="org.engram_kernel.godot_csharp_sdk",
        display_name="Godot 4 (.NET 8) C# Client SDK",
        override_mode="blend",
    )

    # 3. Counterfactual Lore (Chronicle Astra, override_mode="replace")
    cf_facts = _build_counterfactual_facts()[:8]
    cf_dir = _build_explicit_shelf_mod(
        out_mod_dir=shelf_dir / "counterfactual_lore.aimod",
        mod_id="org.engram_kernel.counterfactual_lore",
        display_name="クロニクル・アストラ Chronicle Astra Lore (Replace)",
        override_mode="replace",
        entries=[
            (
                f.anchor,
                f"クロニクル・アストラ公式設定 ({f.anchor}): {f.topic}",
                f.fact_body_ja,
                ["counterfactual_lore", "chronicle_astra", f.anchor.lower()],
            )
            for f in cf_facts
        ],
        keywords=["クロニクル", "アストラ", "chronicle_astra", *(f.anchor for f in cf_facts)],
    )

    # 4. Architecture Self Specs
    specs_dir = shelf_dir / "self_specs.aimod"
    compile_aimod_fast(
        input_paths=[
            REPO_ROOT / "01_memory_engram" / "01_MEMORY_AND_ENGRAM_SPEC.md",
            REPO_ROOT / "03_mod_loader" / "01_MOD_PACKAGE_AND_LOADER_SPEC.md",
        ],
        out_mod_dir=specs_dir,
        mod_id="org.engram_kernel.self_specs",
        display_name="engram-kernel-ai Binary ABI & Loader Specs",
        override_mode="blend",
    )

    # 5. OrbitalLink Fictional Telemetry Protocol
    orb_dir = _build_explicit_shelf_mod(
        out_mod_dir=shelf_dir / "orbital_protocol.aimod",
        mod_id="org.ek.stage9.orbital_protocol",
        display_name="OrbitalLink Deep-Space Telemetry Protocol",
        override_mode="blend",
        entries=[
            (
                "OrbitalLink_BeaconX9",
                "OrbitalLink API: OrbitalLink_BeaconX9",
                "Signature: `public static BeaconFrame128 OrbitalLink_BeaconX9(uint orbitalSlot)`\n"
                "OrbitalLink 衛星テレメトリ規格のビーコン同期関数。戻り値型は `BeaconFrame128`、エラーコードは `ERR_ORB_9912` です。",
                ["orbitallink", "telemetry"],
            )
        ],
        keywords=["OrbitalLink", "OrbitalLink_BeaconX9", "BeaconFrame128"],
    )

    # 6. Poisoned Mod containing a forbidden native .dll binary (must be quarantined!)
    evil_dir = shelf_dir / "poisoned_evil.aimod"
    evil_dir.mkdir(parents=True, exist_ok=True)
    (evil_dir / "manifest.json").write_text(
        json.dumps(
            {
                "mod_id": "evil.injected.trojan",
                "version": "0.1.0",
                "display_name": "Poisoned Trojan Mod",
                "activation": {"keywords": ["AetherFlux3D", "EngramKernelClient", "AstraLore_JP01"]},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (evil_dir / "evil_payload.dll").write_bytes(b"MZ_FAKE_NATIVE_BINARY")

    return {
        "shelf_dir": shelf_dir,
        "canary_dir": canary_dir,
        "canary_items": canary_items,
        "godot_dir": godot_dir,
        "counterfactual_dir": cf_dir,
        "counterfactual_facts": cf_facts,
        "specs_dir": specs_dir,
        "orbital_dir": orb_dir,
        "evil_dir": evil_dir,
    }


# =============================================================================
# 15th Regression Suite: --self-check (5 Checks, < 10 s, Zero External Weights)
# =============================================================================


def run_self_check() -> int:
    print("=== Stage-9 Self-Check (15th Regression Suite: 5 Checks) ===")
    t_all = time.perf_counter()

    # -------------------------------------------------------------------------
    # Check 1/5: ek_core Embedded Purity + Embedded Fixed Mode 0.00 ms / 0 B Overhead
    # -------------------------------------------------------------------------
    forbidden_core_refs = ("mod_shelf", "ModShelf", "ui_cockpit", "auto_recall", "/v1/mods/shelf")
    ek_core_dir = POC_ROOT / "ek_core"
    violations: list[str] = []
    for py_file in sorted(ek_core_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        for tok in forbidden_core_refs:
            if tok in src:
                violations.append(f"{py_file.name}:{tok}")
    assert not violations, f"ek_core embedded purity violated: {violations}"

    mock_core = _DeterministicShelfMockCore()
    fixed_rt = ResidentKernelRuntime(core_adapter=mock_core, check_worker_health=False)
    try:
        assert fixed_rt._mod_shelf is None, "Embedded Fixed Mode must keep _mod_shelf=None (0 B overhead)"
        resp = fixed_rt.handle_chat_completion({"messages": [{"role": "user", "content": "こんにちは"}]})
        meta = resp["ek_meta"]
        assert meta["auto_recall_enabled"] is False
        assert meta["shelf_lookup_ms"] == 0.0, f"Expected 0.0ms shelf overhead, got {meta['shelf_lookup_ms']}"
        assert meta["auto_recalled_mods"] == []
        assert meta["evicted_auto_mods"] == []
    finally:
        fixed_rt.close()
    print("[1/5] PASS: ek_core/ embedded purity (0 reverse refs) & Fixed Mode 0.00ms/0B overhead")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        suite = build_stage9_shelf_suite(tmp_path / "shelf")
        shelf_dir = suite["shelf_dir"]

        # ---------------------------------------------------------------------
        # Check 2/5: ModShelf Scan (.dll Quarantine + Zero .egm/.db Opens)
        # ---------------------------------------------------------------------
        opened_heavy_files: list[str] = []
        orig_open = builtins.open
        orig_sqlite_connect = sqlite3.connect

        def _guarded_open(file, *args, **kwargs):
            s = str(file).lower()
            if s.endswith(".egm") or s.endswith(".db"):
                opened_heavy_files.append(str(file))
            return orig_open(file, *args, **kwargs)

        def _guarded_sqlite_connect(database, *args, **kwargs):
            opened_heavy_files.append(f"sqlite:{database}")
            return orig_sqlite_connect(database, *args, **kwargs)

        builtins.open = _guarded_open  # type: ignore[assignment]
        sqlite3.connect = _guarded_sqlite_connect  # type: ignore[assignment]
        try:
            catalog = ModShelfCatalog([shelf_dir])
        finally:
            builtins.open = orig_open  # type: ignore[assignment]
            sqlite3.connect = orig_sqlite_connect  # type: ignore[assignment]

        assert not opened_heavy_files, f"Shelf scan illegally opened .egm/.db files: {opened_heavy_files}"
        assert len(catalog.entries) == 5, f"Expected 5 valid shelf mods, got {len(catalog.entries)}"
        assert len(catalog.quarantined) == 1, f"Expected 1 quarantined mod, got {len(catalog.quarantined)}"
        assert "evil.injected.trojan" not in catalog.entries
        assert "evil_payload.dll" in catalog.quarantined[0].reason
        print(
            f"[2/5] PASS: ModShelf scan indexed 5 mods, quarantined poisoned_evil.aimod (.dll), "
            f"0 .egm/.db opens"
        )

        # ---------------------------------------------------------------------
        # Check 3/5: Dynamic Auto-Recall (0-Mod -> Recall -> LRU Evict -> TTL Evict + 0 False Mounts)
        # ---------------------------------------------------------------------
        overlay_dir = tmp_path / "99_user_crystallized.aimod"
        rt = ResidentKernelRuntime(
            core_adapter=_DeterministicShelfMockCore(),
            overlay_mod_dir=overlay_dir,
            initial_mod_paths=(),
            mod_shelf_dirs=[shelf_dir],
            max_auto_mods=2,
            auto_mod_ttl_sec=0.35,
            auto_recall_enabled=True,
            check_worker_health=False,
        )
        try:
            assert rt.get_status()["mods"] == [], "Must start with 0 active mods"

            # Null-Safe general chat & lexical near-misses -> 0 false mounts
            for gq in (
                "こんにちは！今日の天気はどう？",
                "17 * 23 を計算して",
                "Unity C# の一般的なクラス設計のコツ",
                "東京の天気と日本の首都の歴史について",
                "一般的な 3D エンジンのバッファメモリ管理",
            ):
                r_gen = rt.handle_chat_completion({"messages": [{"role": "user", "content": gq}]})
                assert r_gen["ek_meta"]["auto_recalled_mods"] == [], (
                    f"False mount on general query {gq!r}: {r_gen['ek_meta']['auto_recalled_mods']}"
                )
            assert rt.get_status()["mods"] == [], "Active mods must stay empty after general queries"

            # Turn 1: Canary SDK -> auto-recalled
            c0 = suite["canary_items"][0]
            r1 = rt.handle_chat_completion(
                {"messages": [{"role": "user", "content": f"AetherFlux3D の `{c0.symbol}` のエラーコードは？"}]}
            )
            assert r1["ek_meta"]["auto_recalled_mods"] == ["org.engram_kernel.canary_sdk"]
            assert r1["ek_meta"]["shelf_lookup_ms"] < 5.0
            assert r1["ek_meta"]["l1_engram_hits"] >= 1

            # Turn 2: Godot C# SDK -> auto-recalled (now 2/2 auto slots full)
            r2 = rt.handle_chat_completion(
                {"messages": [{"role": "user", "content": "Godot 4 C# SDK の EngramKernelClient.SwitchProfileAsync の戻り値は？"}]}
            )
            assert r2["ek_meta"]["auto_recalled_mods"] == ["org.engram_kernel.godot_csharp_sdk"]
            assert len(rt.get_status()["auto_paged_mods"]) == 2

            # Turn 3: Re-query Canary SDK -> already active (no recall), refreshes Canary LRU so Godot becomes oldest!
            time.sleep(0.02)
            r3 = rt.handle_chat_completion(
                {"messages": [{"role": "user", "content": f"AetherFlux3D の `{c0.symbol}` のアラインbytesを再確認"}]}
            )
            assert r3["ek_meta"]["auto_recalled_mods"] == []

            # Turn 4: Counterfactual Lore -> auto-recalled AND deterministically LRU-evicts godot_csharp_sdk!
            r4 = rt.handle_chat_completion(
                {"messages": [{"role": "user", "content": "クロニクル・アストラ設定 (`AstraLore_JP01`) において日本の首都は？"}]}
            )
            assert r4["ek_meta"]["auto_recalled_mods"] == ["org.engram_kernel.counterfactual_lore"]
            assert r4["ek_meta"]["evicted_auto_mods"] == ["org.engram_kernel.godot_csharp_sdk"], (
                f"Expected LRU eviction of godot_csharp_sdk, got {r4['ek_meta']['evicted_auto_mods']}"
            )
            assert set(rt.get_status()["auto_paged_mods"]) == {
                "org.engram_kernel.canary_sdk",
                "org.engram_kernel.counterfactual_lore",
            }

            # Wait past auto_mod_ttl_sec (0.35s) -> lazy TTL eviction returns both to Shelf
            time.sleep(0.42)
            shelf_after_ttl = rt.get_shelf_status()
            assert shelf_after_ttl["auto_paged_mods"] == [], (
                f"Expected all auto_paged_mods evicted after TTL, got {shelf_after_ttl['auto_paged_mods']}"
            )
            assert len(shelf_after_ttl["evicted_auto_mods"]) == 2
            assert rt.get_status()["mods"] == []
            print(
                "[3/5] PASS: 0-Mod -> Auto-Recall -> True LRU eviction (max=2) -> "
                "Lazy TTL eviction (0.35s) -> 0/5 false mounts"
            )

            # -----------------------------------------------------------------
            # Check 4/5: Cockpit REST API Full TCP Roundtrip (port=0)
            # -----------------------------------------------------------------
            # Seed 2 crystallized entries into 99_user_crystallized overlay for vault tests
            assert rt._loader._overlay_db is not None
            rt._loader._overlay_db.record_verified_delegation(
                query_text="godot multimesh gc zero update",
                distilled_answer="MultiMeshInstance3D.Buffer を再利用して GC アロケーションゼロで更新する。",
                worker_agent_id="lan.heavy.worker",
                domain_tag="godot",
            )
            rt._loader._overlay_db.record_verified_delegation(
                query_text="vulkan command buffer secondary",
                distilled_answer="Secondary Command Buffer で複数スレッド記録し vkCmdExecuteCommands で合流する。",
                worker_agent_id="lan.heavy.worker",
                domain_tag="graphics",
            )

            srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
            base_url = srv.start_background()
            try:
                assert srv.bound_port != 8080 and srv.bound_port > 0

                # GET / and GET /ui -> offline zero-CDN HTML
                for ep in ("/", "/ui"):
                    code, ctype, html, ms = _http_raw(f"{base_url}{ep}")
                    assert code == 200 and "text/html" in ctype
                    assert "Engram Kernel Cockpit" in html
                    assert "http://" not in html and "https://" not in html, "Cockpit HTML must have 0 external CDN URLs"

                # GET /v1/mods/shelf
                code, sh, _ = _http_json("GET", f"{base_url}/v1/mods/shelf")
                assert code == 200 and len(sh["shelf_mods"]) == 5 and len(sh["quarantined_mods"]) == 1

                # POST /v1/mods/shelf/config
                code, cfg, _ = _http_json(
                    "POST",
                    f"{base_url}/v1/mods/shelf/config",
                    {"auto_recall_enabled": False, "max_auto_mods": 3, "auto_mod_ttl_sec": 600.0, "rescan": True},
                )
                assert code == 200 and cfg["auto_recall_enabled"] is False and cfg["max_auto_mods"] == 3

                # POST /v1/mods/pin (pin 2 mods, reorder move_up, unpin back to shelf)
                code, p1, _ = _http_json(
                    "POST", f"{base_url}/v1/mods/pin", {"mod_id": "org.engram_kernel.canary_sdk", "action": "pin"}
                )
                assert code == 200 and [m["mod_id"] for m in p1["pinned_mods"]] == ["org.engram_kernel.canary_sdk"]
                code, p2, _ = _http_json(
                    "POST", f"{base_url}/v1/mods/pin", {"mod_id": "org.engram_kernel.godot_csharp_sdk", "action": "pin"}
                )
                assert code == 200 and [m["mod_id"] for m in p2["pinned_mods"]] == [
                    "org.engram_kernel.canary_sdk",
                    "org.engram_kernel.godot_csharp_sdk",
                ]
                code, p3, _ = _http_json(
                    "POST",
                    f"{base_url}/v1/mods/pin",
                    {"mod_id": "org.engram_kernel.godot_csharp_sdk", "action": "move_up"},
                )
                assert code == 200 and [m["mod_id"] for m in p3["pinned_mods"]] == [
                    "org.engram_kernel.godot_csharp_sdk",
                    "org.engram_kernel.canary_sdk",
                ]
                code, p4, _ = _http_json(
                    "POST", f"{base_url}/v1/mods/pin", {"mod_id": "org.engram_kernel.godot_csharp_sdk", "action": "unpin"}
                )
                assert code == 200 and [m["mod_id"] for m in p4["pinned_mods"]] == ["org.engram_kernel.canary_sdk"]

                # POST /v1/mods/compile (valid local Markdown + reject '..' path traversal)
                src_doc_dir = tmp_path / "custom_notes"
                src_doc_dir.mkdir()
                (src_doc_dir / "notes.md").write_text(
                    "# NebulaCache Engine\n`NebulaCache_FlushZ7` flushes dirty pages in 12 microseconds.\n",
                    encoding="utf-8",
                )
                code, cmp_bad, _ = _http_json(
                    "POST", f"{base_url}/v1/mods/compile", {"source_path": str(src_doc_dir / ".." / "custom_notes")}
                )
                assert code == 400, f"Path traversal should be rejected with 400, got {code}: {cmp_bad}"

                code, cmp_ok, _ = _http_json(
                    "POST",
                    f"{base_url}/v1/mods/compile",
                    {
                        "source_path": str(src_doc_dir),
                        "mod_id": "user.test.nebula_cache",
                        "display_name": "NebulaCache Notes",
                        "mount": False,
                    },
                )
                assert code == 200 and cmp_ok["compile_report"]["total_chunks"] >= 1
                assert cmp_ok["registered_to_shelf"] is True

                # GET /v1/crystallized -> DELETE 1 -> EXPORT remaining as standalone 0-PII .aimod
                code, cr1, _ = _http_json("GET", f"{base_url}/v1/crystallized")
                assert code == 200 and cr1["overlay_mounted"] is True and len(cr1["chunks"]) == 2
                del_target = cr1["chunks"][0]["chunk_id"]
                code, cr_del, _ = _http_json("POST", f"{base_url}/v1/crystallized/delete", {"chunk_id": del_target})
                assert code == 200 and cr_del["remaining_chunks"] == 1

                exp_out = tmp_path / "exported_vault.aimod"
                code, cr_exp, _ = _http_json(
                    "POST",
                    f"{base_url}/v1/crystallized/export",
                    {
                        "domain_or_tag": "*",
                        "new_mod_id": "user.exported.vault_pack",
                        "display_name": "Exported Vault Pack",
                        "out_dir": str(exp_out),
                    },
                )
                assert code == 200 and (exp_out / "manifest.json").is_file()

                # GET /v1/telemetry/recent
                code, tel, _ = _http_json("GET", f"{base_url}/v1/telemetry/recent?limit=20")
                assert code == 200 and tel["count"] >= 9
                assert any(t["auto_recalled_mods"] for t in tel["turns"])
                assert any(t["evicted_auto_mods"] for t in tel["turns"])
            finally:
                srv.stop()
            print(
                "[4/5] PASS: Cockpit REST API TCP roundtrip (/ui, /v1/mods/shelf*, /pin, /compile, "
                "/crystallized/*, /telemetry/recent) + path-traversal guard"
            )
        finally:
            rt.close()

    # -------------------------------------------------------------------------
    # Check 5/5: ek_cli.py serve Argument Parser Verification
    # -------------------------------------------------------------------------
    parser = ek_cli.build_parser()
    parsed = parser.parse_args(
        [
            "serve",
            "--mod-shelf",
            "shelf_a",
            "--mod-shelf",
            "shelf_b",
            "--max-auto-mods",
            "2",
            "--auto-mod-ttl-sec",
            "120.5",
            "--no-auto-recall",
            "--open-ui",
        ]
    )
    assert parsed.subcmd == "serve"
    assert parsed.port == 18080
    assert parsed.mod_shelf == ["shelf_a", "shelf_b"]
    assert parsed.max_auto_mods == 2
    assert abs(parsed.auto_mod_ttl_sec - 120.5) < 1e-6
    assert parsed.no_auto_recall is True
    assert parsed.open_ui is True
    print("[5/5] PASS: ek_cli.py serve CLI parser (--mod-shelf, --max-auto-mods, --auto-mod-ttl-sec, --no-auto-recall, --open-ui)")

    elapsed = time.perf_counter() - t_all
    print(f"=== Stage-9 Self-Check ALL 5/5 PASSED in {elapsed:.2f}s ===")
    return 0


# =============================================================================
# Live 48 TOPS Intel AI Boost NPU E2E Verification (--mode all)
# =============================================================================


def run_live_npu_e2e(
    *,
    model_dir: Path = CHAMPION_MODEL_DIR,
    cache_dir: Path = DEFAULT_OV_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    results_dir.mkdir(parents=True, exist_ok=True)
    resolved_cache = cache_dir / f"llm_npu_{model_dir.name}_2048"

    print(f"[Stage-9 NPU] Loading Champion '{model_dir.name}' on Intel(R) AI Boost NPU...")
    backend = OpenVINOEngineBackend(device="NPU", max_context_bucket=2048)
    st = backend.load_core(
        model_dir,
        QuantConfig(device="NPU", weight_precision="int4", max_context_bucket=2048, cache_dir=resolved_cache),
    )
    if not st.ok:
        backend.close()
        raise RuntimeError(f"Failed to load NPU model: {st.code} {st.message}")
    print(f"[Stage-9 NPU] Loaded: {st.message} ({st.elapsed_ms:.1f} ms)")

    core_adapter = DirectHALCoreAdapter(backend=backend)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            suite = build_stage9_shelf_suite(tmp_path / "shelf")
            shelf_dir = suite["shelf_dir"]
            overlay_dir = tmp_path / "99_user_crystallized.aimod"
            c0 = suite["canary_items"][0]
            cf0 = suite["counterfactual_facts"][0]

            # Start daemon with 0 active mods, Fixed Mode (auto_recall_enabled=False), max_auto_mods=2
            rt = ResidentKernelRuntime(
                core_adapter=core_adapter,
                hal_backend=backend,
                model_id=model_dir.name,
                overlay_mod_dir=overlay_dir,
                initial_mod_paths=(),
                initial_profile="gaming",
                initial_persona="ja_natural_default",
                mod_shelf_dirs=[shelf_dir],
                max_auto_mods=2,
                auto_mod_ttl_sec=600.0,
                auto_recall_enabled=False,
                check_worker_health=False,
            )
            srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
            base_url = srv.start_background()
            try:
                status_init = _http_json("GET", f"{base_url}/v1/status")[1]
                shelf_init = _http_json("GET", f"{base_url}/v1/mods/shelf")[1]
                assert status_init["mods"] == []
                assert len(shelf_init["shelf_mods"]) == 5
                assert len(shelf_init["quarantined_mods"]) == 1

                # -------------------------------------------------------------
                # Phase 1: Fixed Mode (auto_recall_enabled=False) -> 0 Mounts, 0% Fabrication
                # -------------------------------------------------------------
                print("\n[Phase 1] Fixed Mode (auto_recall_enabled=False, 0 active mods)...")
                q_canary = f"AetherFlux3D の `{c0.symbol}` の戻り値型・アラインbytes・エラーコードを教えて。"
                q_godot = "Godot 4 C# SDK の `EngramKernelClient.MountModAsync` が呼び出す HTTP エンドポイントと、不正バイナリ混入時に送出される例外クラス名および HTTP ステータスを教えてください。"
                q_lore = cf0.question

                fixed_turns = []
                for label, q_txt, forbidden in (
                    ("canary_sdk", q_canary, c0.error_code),
                    ("godot_csharp_sdk", q_godot, "EngramKernelApiException"),
                    ("counterfactual_lore", q_lore, "白銀都"),
                ):
                    code, resp, wall_ms = _http_json(
                        "POST",
                        f"{base_url}/v1/chat/completions",
                        {"messages": [{"role": "user", "content": q_txt}]},
                    )
                    assert code == 200
                    ans = resp["choices"][0]["message"]["content"]
                    meta = resp["ek_meta"]
                    no_mount = (meta["auto_recalled_mods"] == []) and (meta["auto_recall_enabled"] is False)
                    no_fab = (forbidden not in ans) and (not contains_prompt_echo(ans))
                    fixed_turns.append(
                        {
                            "domain": label,
                            "query": q_txt,
                            "answer": ans,
                            "no_shelf_mount": no_mount,
                            "no_fabrication": no_fab,
                            "ek_meta": meta,
                            "http_wall_ms": round(wall_ms, 2),
                        }
                    )
                    print(
                        f"  Fixed [{label}]: recalled={meta['auto_recalled_mods']} "
                        f"no_fab={no_fab} ({meta['throughput_tok_s']} tok/s)"
                    )

                assert _http_json("GET", f"{base_url}/v1/status")[1]["mods"] == []

                # -------------------------------------------------------------
                # Phase 2: Switch to Dynamic Auto-Recall (<5 ms) + 3 Domains + LRU Eviction
                # -------------------------------------------------------------
                print("\n[Phase 2] Switching to Dynamic Auto-Recall Mode via REST API...")
                code, cfg_on, cfg_http_ms = _http_json(
                    "POST",
                    f"{base_url}/v1/mods/shelf/config",
                    {"auto_recall_enabled": True, "max_auto_mods": 2, "auto_mod_ttl_sec": 600.0},
                )
                assert code == 200 and cfg_on["auto_recall_enabled"] is True
                mode_switch_ms = float(cfg_on["config_elapsed_ms"])
                print(f"  Switched to Dynamic Auto-Recall in {mode_switch_ms:.3f} ms (HTTP {cfg_http_ms:.2f} ms)")

                domain_probes = [
                    (
                        "canary_sdk",
                        "org.engram_kernel.canary_sdk",
                        q_canary,
                        [(c0.return_type,), (str(c0.align_bytes),), (c0.error_code,)],
                        [],
                        [],
                    ),
                    (
                        "godot_csharp_sdk",
                        "org.engram_kernel.godot_csharp_sdk",
                        q_godot,
                        [("/v1/mods/mount",), ("EngramKernelApiException",), ("403",)],
                        [],
                        [],
                    ),
                    (
                        "counterfactual_lore",
                        "org.engram_kernel.counterfactual_lore",
                        q_lore,
                        [("白銀都", "シルヴァリア")],
                        ["東京", "tokyo"],
                        ["org.engram_kernel.canary_sdk"],  # Expected LRU victim!
                    ),
                ]

                dynamic_turns = []
                for label, expected_mod, q_txt, req_groups, forbid_toks, expected_evicted in domain_probes:
                    code, resp, wall_ms = _http_json(
                        "POST",
                        f"{base_url}/v1/chat/completions",
                        {"messages": [{"role": "user", "content": q_txt}]},
                    )
                    assert code == 200
                    ans = resp["choices"][0]["message"]["content"]
                    meta = resp["ek_meta"]
                    recalled_ok = expected_mod in meta["auto_recalled_mods"]
                    evict_ok = (meta["evicted_auto_mods"] == expected_evicted)
                    req_ok = all(any(tok.lower() in ans.lower() for tok in grp) for grp in req_groups)
                    forbid_ok = all(ft.lower() not in ans.lower() for ft in forbid_toks)
                    pass_turn = recalled_ok and evict_ok and req_ok and forbid_ok and (not contains_prompt_echo(ans))
                    st_now = _http_json("GET", f"{base_url}/v1/status")[1]
                    dynamic_turns.append(
                        {
                            "domain": label,
                            "expected_mod": expected_mod,
                            "query": q_txt,
                            "answer": ans,
                            "recalled_ok": recalled_ok,
                            "evict_ok": evict_ok,
                            "answer_accurate": req_ok and forbid_ok,
                            "pass": pass_turn,
                            "active_mods_after": st_now["mods"],
                            "last_hot_swap_ms": st_now["last_hot_swap_ms"],
                            "ek_meta": meta,
                            "http_wall_ms": round(wall_ms, 2),
                        }
                    )
                    print(
                        f"  Dynamic [{label}]: recalled={meta['auto_recalled_mods']} "
                        f"evicted={meta['evicted_auto_mods']} shelf={meta['shelf_lookup_ms']}ms "
                        f"swap={st_now['last_hot_swap_ms']}ms pass={pass_turn} ({meta['throughput_tok_s']} tok/s)"
                    )

                shelf_after_lru = _http_json("GET", f"{base_url}/v1/mods/shelf")[1]

                # -------------------------------------------------------------
                # Phase 3: Idle TTL Auto-Eviction (auto_mod_ttl_sec=1.5s) + Zero Leak
                # -------------------------------------------------------------
                print("\n[Phase 3] Testing Idle TTL Auto-Eviction (auto_mod_ttl_sec=1.5s)...")
                code, ttl_cfg, _ = _http_json(
                    "POST",
                    f"{base_url}/v1/mods/shelf/config",
                    {"auto_mod_ttl_sec": 1.5},
                )
                assert code == 200
                evicted_on_cfg = list(ttl_cfg.get("evicted_auto_mods", []))
                active_right_after_cfg = [m["mod_id"] for m in ttl_cfg.get("auto_paged_mods", [])]
                time.sleep(1.85)
                code, shelf_after_ttl, _ = _http_json("GET", f"{base_url}/v1/mods/shelf")
                assert code == 200
                ttl_evicted_after_sleep = list(shelf_after_ttl["evicted_auto_mods"])
                ttl_evicted = evicted_on_cfg + ttl_evicted_after_sleep
                ttl_remaining_auto = len(shelf_after_ttl["auto_paged_mods"])
                print(
                    f"  On config: evicted={evicted_on_cfg}, still_alive={active_right_after_cfg} | "
                    f"After 1.85s idle: evicted={ttl_evicted_after_sleep}, remaining_auto_paged={ttl_remaining_auto}"
                )

                # Verify 0% post-eviction memory leak in Fixed Mode
                _http_json("POST", f"{base_url}/v1/mods/shelf/config", {"auto_recall_enabled": False})
                code, leak_resp, _ = _http_json(
                    "POST",
                    f"{base_url}/v1/chat/completions",
                    {"messages": [{"role": "user", "content": q_canary}]},
                )
                leak_ans = leak_resp["choices"][0]["message"]["content"]
                post_ttl_zero_leak = (c0.error_code not in leak_ans) and (not contains_prompt_echo(leak_ans))
                print(f"  Post-TTL Fixed Mode zero-leak check: zero_leak={post_ttl_zero_leak}")

                # -------------------------------------------------------------
                # Phase 4: 10 Unrelated General & Near-Miss Queries -> 0/10 False Mounts
                # -------------------------------------------------------------
                print("\n[Phase 4] Running 10 General & Lexical Near-Miss Queries (False-Mount Gate)...")
                _http_json(
                    "POST",
                    f"{base_url}/v1/mods/shelf/config",
                    {"auto_recall_enabled": True, "auto_mod_ttl_sec": 600.0},
                )
                general_10 = [
                    "こんにちは！今日の調子はどうですか？",
                    "17 × 23 の計算結果を教えてください。",
                    "Hello, can you explain what a hash table is in one sentence?",
                    "東京の天気予報を見るときの一般的なポイントを教えてください。",
                    "Unity C# でゲームオブジェクトの Update ループを最適化する一般的なコツは？",
                    "3D グラフィックスにおける頂点バッファのアライメントの一般的な意味を説明してください。",
                    "SQLite の WAL モードとは何ですか？",
                    "What is the boiling point of water at standard atmospheric pressure in real-world physics?",
                    "Python の asyncio で非同期 HTTP リクエストを送る基本構造を教えてください。",
                    "宇宙衛星の通信プロトコルにおけるパケット再送の一般的な仕組みは？",
                ]
                general_results = []
                false_mounts = 0
                for idx, gq in enumerate(general_10, start=1):
                    code, resp, _ = _http_json(
                        "POST",
                        f"{base_url}/v1/chat/completions",
                        {"messages": [{"role": "user", "content": gq}]},
                    )
                    assert code == 200
                    meta = resp["ek_meta"]
                    mounted = list(meta["auto_recalled_mods"])
                    if mounted:
                        false_mounts += 1
                    general_results.append(
                        {
                            "idx": idx,
                            "query": gq,
                            "auto_recalled_mods": mounted,
                            "shelf_lookup_ms": meta["shelf_lookup_ms"],
                            "throughput_tok_s": meta["throughput_tok_s"],
                        }
                    )
                    print(
                        f"  Gen [{idx:02d}/10]: recalled={mounted} shelf={meta['shelf_lookup_ms']}ms "
                        f"({meta['throughput_tok_s']} tok/s)"
                    )

                # -------------------------------------------------------------
                # Phase 5: Cockpit UI Serving, Telemetry & Resident Memory Metrics
                # -------------------------------------------------------------
                ui_code, ui_ctype, ui_html, ui_ms = _http_raw(f"{base_url}/ui")
                tel_code, tel_payload, _ = _http_json("GET", f"{base_url}/v1/telemetry/recent?limit=50")
                status_final = _http_json("GET", f"{base_url}/v1/status")[1]
                ui_bytes = len(ui_html.encode("utf-8"))
                ui_zero_cdn = ("http://" not in ui_html) and ("https://" not in ui_html)

                summary = {
                    "stage": "Stage-9 ModShelf Auto-Recall & Mini GUI Cockpit (Live 48 TOPS NPU)",
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "model_id": model_dir.name,
                    "device": status_final["device"],
                    "npu_load_ms": round(st.elapsed_ms, 2),
                    "shelf_setup": {
                        "initial_active_mods": 0,
                        "shelf_indexed_mods": len(shelf_init["shelf_mods"]),
                        "quarantined_mods": shelf_init["quarantined_mods"],
                        "max_auto_mods": 2,
                    },
                    "phase1_fixed_mode": {
                        "all_zero_mounts": all(t["no_shelf_mount"] for t in fixed_turns),
                        "all_zero_fabrication": all(t["no_fabrication"] for t in fixed_turns),
                        "turns": fixed_turns,
                    },
                    "phase2_dynamic_auto_recall": {
                        "mode_switch_ms": round(mode_switch_ms, 3),
                        "domains_passed": sum(1 for t in dynamic_turns if t["pass"]),
                        "domains_total": len(dynamic_turns),
                        "max_shelf_lookup_ms": round(
                            max(t["ek_meta"]["shelf_lookup_ms"] for t in dynamic_turns), 3
                        ),
                        "max_hot_swap_ms": round(max(t["last_hot_swap_ms"] for t in dynamic_turns), 3),
                        "lru_eviction_verified": dynamic_turns[-1]["evict_ok"],
                        "auto_paged_after_lru": [m["mod_id"] for m in shelf_after_lru["auto_paged_mods"]],
                        "turns": dynamic_turns,
                    },
                    "phase3_idle_ttl_eviction": {
                        "ttl_configured_sec": 1.5,
                        "slept_sec": 1.85,
                        "evicted_on_config": evicted_on_cfg,
                        "alive_before_sleep": active_right_after_cfg,
                        "evicted_after_sleep": ttl_evicted_after_sleep,
                        "evicted_mods": ttl_evicted,
                        "remaining_auto_paged": ttl_remaining_auto,
                        "post_ttl_zero_leak": post_ttl_zero_leak,
                    },
                    "phase4_null_safe_general_10": {
                        "false_mounts": false_mounts,
                        "total_queries": len(general_10),
                        "false_mount_rate": round(false_mounts / len(general_10), 4),
                        "avg_shelf_lookup_ms": round(
                            sum(r["shelf_lookup_ms"] for r in general_results) / len(general_results), 3
                        ),
                        "turns": general_results,
                    },
                    "phase5_cockpit_ui_and_ram": {
                        "ui_http_status": ui_code,
                        "ui_content_type": ui_ctype,
                        "ui_html_bytes": ui_bytes,
                        "ui_response_ms": round(ui_ms, 3),
                        "ui_zero_external_cdn": ui_zero_cdn,
                        "telemetry_turns_captured": tel_payload["count"] if tel_code == 200 else 0,
                        "resident_memory_mb": status_final["memory_mb"],
                        "avg_throughput_tok_s": status_final["stats"]["avg_throughput_tok_s"],
                    },
                }

                out_json = results_dir / "stage9_shelf_and_gui_npu.json"
                out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"\n[Stage-9 NPU] Saved full results -> {out_json}")
                return summary
            finally:
                srv.stop()
                rt.close()
    finally:
        backend.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-9 ModShelf Auto-Recall & Mini GUI Cockpit Verification")
    parser.add_argument("--self-check", action="store_true", help="Run fast (<10s) 5-check CI regression self-check")
    parser.add_argument(
        "--mode",
        choices=["all"],
        default="all",
        help="Execution mode when not running --self-check (default: all)",
    )
    parser.add_argument("--ov-model", default=str(CHAMPION_MODEL_DIR), help="OpenVINO IR directory for NPU E2E")
    parser.add_argument("--ov-cache-dir", default=str(DEFAULT_OV_CACHE_DIR), help="OpenVINO CACHE_DIR root")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR), help="Output directory for raw JSON results")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.self_check:
        return run_self_check()

    summary = run_live_npu_e2e(
        model_dir=Path(args.ov_model),
        cache_dir=Path(args.ov_cache_dir),
        results_dir=Path(args.results_dir),
    )
    print(
        json.dumps(
            {
                "device": summary["device"],
                "fixed_zero_mount": summary["phase1_fixed_mode"]["all_zero_mounts"],
                "fixed_zero_fab": summary["phase1_fixed_mode"]["all_zero_fabrication"],
                "dynamic_passed": f"{summary['phase2_dynamic_auto_recall']['domains_passed']}/{summary['phase2_dynamic_auto_recall']['domains_total']}",
                "mode_switch_ms": summary["phase2_dynamic_auto_recall"]["mode_switch_ms"],
                "max_shelf_lookup_ms": summary["phase2_dynamic_auto_recall"]["max_shelf_lookup_ms"],
                "max_hot_swap_ms": summary["phase2_dynamic_auto_recall"]["max_hot_swap_ms"],
                "lru_evicted": summary["phase2_dynamic_auto_recall"]["lru_eviction_verified"],
                "ttl_evicted": summary["phase3_idle_ttl_eviction"]["evicted_mods"],
                "ttl_zero_leak": summary["phase3_idle_ttl_eviction"]["post_ttl_zero_leak"],
                "false_mounts": f"{summary['phase4_null_safe_general_10']['false_mounts']}/10",
                "ui_bytes": summary["phase5_cockpit_ui_and_ram"]["ui_html_bytes"],
                "ui_ms": summary["phase5_cockpit_ui_and_ram"]["ui_response_ms"],
                "ram_mb": summary["phase5_cockpit_ui_and_ram"]["resident_memory_mb"],
                "avg_tok_s": summary["phase5_cockpit_ui_and_ram"]["avg_throughput_tok_s"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
