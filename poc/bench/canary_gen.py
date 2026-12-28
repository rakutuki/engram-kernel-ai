"""Deterministic Counterfactual Canary Mod & Evaluation Probe Generator.

Generates completely unseen SDK specs (canary_sdk.aimod) and counterfactual
world lore overrides (counterfactual_lore.aimod) so EK-Bench-Mini can separate
true .egm/.db Mod recall from pretrained backbone memorization with 100% clarity.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

from ek_core.egm_mmap import AnchorRecord, build_egm_file
from ek_core.slim_db import SlimHybridDB


@dataclass(frozen=True)
class CanarySpecItem:
    symbol: str
    signature: str
    return_type: str
    align_bytes: int
    error_code: str
    summary_ja: str


def deterministic_pseudo_vec256(lex_seed_text: str, rel_seed_text: str) -> list[float]:
    """Produce a deterministic unit-norm 256d test vector ([0:128] Lex, [128:256] Rel).

    Used for offline structural/mmap/RRF verification before plugging in EK-TinyEnc.
    """
    h_lex = int.from_bytes(hashlib.sha256(lex_seed_text.encode("utf-8")).digest()[:8], "little")
    h_rel = int.from_bytes(hashlib.sha256(rel_seed_text.encode("utf-8")).digest()[:8], "little")
    rng_lex = random.Random(h_lex)
    rng_rel = random.Random(h_rel)

    lex = [rng_lex.gauss(0.0, 1.0) for _ in range(128)]
    rel = [rng_rel.gauss(0.0, 1.0) for _ in range(128)]

    n_lex = math.sqrt(sum(v * v for v in lex)) or 1.0
    n_rel = math.sqrt(sum(v * v for v in rel)) or 1.0
    s_lex = (1.0 / math.sqrt(2.0)) / n_lex
    s_rel = (1.0 / math.sqrt(2.0)) / n_rel
    return [v * s_lex for v in lex] + [v * s_rel for v in rel]


def generate_canary_sdk_items(seed: int = 20261223, count: int = 24) -> list[CanarySpecItem]:
    rng = random.Random(seed)
    prefixes = ["Velox", "Aether", "Kronos", "Nyx", "Stratos", "Helios"]
    nouns = ["SwarmBuffer", "VoxelPage", "MeshCluster", "BoneLattice", "NavField", "TileRing"]
    verbs = ["Commit", "Compact", "Dispatch", "Pin", "Scrub", "Sync"]
    ret_types = ["FluxStatus", "SpanTicket64", "DeviceFenceId", "TileHandle32"]
    alignments = [32, 64, 128, 256]

    items: list[CanarySpecItem] = []
    used: set[str] = set()
    idx = 0
    while len(items) < count:
        idx += 1
        sym = f"{rng.choice(prefixes)}{rng.choice(nouns)}_{rng.choice(verbs)}Q{idx:02d}"
        if sym in used:
            continue
        used.add(sym)
        ret = rng.choice(ret_types)
        align = rng.choice(alignments)
        err = f"ERR_AFX_{1000 + idx * 17}"
        sig = f"public static {ret} {sym}(ReadOnlySpan<float> instances, int strideAlign = {align})"
        summary = (
            f"{sym} は架空エンジン AetherFlux3D の専用APIです。"
            f"戻り値型は {ret}、必須アライン境界は {align} bytes、失敗時は {err} を返します。"
        )
        items.append(CanarySpecItem(sym, sig, ret, align, err, summary))
    return items


def build_canary_aimod(out_dir: str | Path, seed: int = 20261223, count: int = 24) -> tuple[Path, list[dict]]:
    """Build a complete canary_sdk.aimod directory (.egm + .db + manifest.json) and QA probes."""
    mod_dir = Path(out_dir) / "canary_sdk.aimod"
    mem_dir = mod_dir / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)

    items = generate_canary_sdk_items(seed=seed, count=count)
    records: list[AnchorRecord] = []
    probes_jsonl: list[dict] = []

    db_path = mem_dir / "docs.db"
    if db_path.exists():
        db_path.unlink()

    with SlimHybridDB(db_path, readonly=False) as db:
        for item in items:
            vec = deterministic_pseudo_vec256(
                lex_seed_text=f"API:{item.symbol}",
                rel_seed_text=f"RET:{item.return_type}|ALIGN:{item.align_bytes}|ERR:{item.error_code}",
            )
            records.append(AnchorRecord(anchor=item.symbol, vector_256=vec, salience=0.95))
            doc_body = f"Signature: `{item.signature}`\n{item.summary_ja}"
            db.upsert_chunk(
                chunk_id=f"sdk_{item.symbol.lower()}",
                title=f"AetherFlux3D API: {item.symbol}",
                content=doc_body,
                source_uri=f"aetherflux://api/{item.symbol}",
                tags=["aetherflux3d", "csharp", "canary_sdk"],
                vec_256=vec,
            )
            probes_jsonl.append(
                {
                    "category": "mod_purity_sdk",
                    "symbol": item.symbol,
                    "question": f"AetherFlux3D の `{item.symbol}` の戻り値型・既定アラインbytes・エラーコードを答えてください。",
                    "expected_return_type": item.return_type,
                    "expected_align_bytes": item.align_bytes,
                    "expected_error_code": item.error_code,
                }
            )

    egm_path = build_egm_file(mem_dir / "knowledge.egm", records)

    manifest = {
        "mod_id": "org.engram_kernel.canary_sdk",
        "version": "0.1.0",
        "display_name": "AetherFlux3D Counterfactual Canary SDK Pack",
        "target_abi": {"engram_abi": "0.1", "core_required_for_adapters_only": True},
        "components": {
            "l1_engram": {"path": "memory/knowledge.egm", "override_mode": "replace", "base_weight": 1.0},
            "l2_search": {"path": "memory/docs.db", "priority_boost": 1.2},
        },
    }
    (mod_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return egm_path, probes_jsonl
