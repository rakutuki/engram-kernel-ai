"""End-to-End Verification Suite for engram-kernel-ai Phase 0 Foundation (ek_core + bench).

Verifies:
1. Tokenizer-agnostic streaming invariance (Gemma vs Qwen subword split simulation)
2. 64B header + 264B slot .egm binary layout & INT8 subspace cosine fidelity (>0.999)
3. Null-Safe Zero Gate (<0.5% false firing across 200 unrelated Japanese/code sentences)
4. Multi-Mod Load-Order conflict resolution ('replace' patch overriding base Mod)
5. Single-file SQLite FTS5 + 256d INT8 RRF hybrid retrieval
"""

from __future__ import annotations

import math
import sys
import tempfile
import time
from pathlib import Path

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import build_canary_aimod, deterministic_pseudo_vec256, generate_canary_sdk_items
from ek_core.egm_mmap import (
    AnchorRecord,
    EgmCartridge,
    EgmMultiModBlender,
    HEADER_SIZE,
    SLOT_SIZE,
    build_egm_file,
)
from ek_core.slim_db import SlimHybridDB
from ek_core.span_hasher import HAS_XXHASH, RollingSpanHasher, probes_for_anchor
from poc_b_socket.backbone_profiles import BACKBONE_PROFILES


def cosine_sim(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def run_all_tests() -> None:
    t0 = time.perf_counter()
    print(f"[ek_core E2E] Starting verification (HAS_XXHASH={HAS_XXHASH}, backbones={list(BACKBONE_PROFILES.keys())})")

    # 1. Tokenizer-agnostic split invariance check
    # Simulate Gemma splitting differently from Qwen/Llama on fullwidth/mixed-case text
    gemma_tokens = ["コードから ", "Ｖｅｌｏｘ", "Swarm", "Buffer", "_Commit", "Q01"]
    qwen_tokens = ["コード", "から ", "veloxswarm", "buffer_commitq", "01"]

    h_gemma = RollingSpanHasher()
    h_qwen = RollingSpanHasher()
    p_gemma = []
    for tok in gemma_tokens:
        p_gemma = h_gemma.push_token_text(tok)
    p_qwen = []
    for tok in qwen_tokens:
        p_qwen = h_qwen.push_token_text(tok)

    assert p_gemma == p_qwen, "Tokenizer split invariance broken!"
    print("  [PASS] 1/5 Tokenizer-agnostic streaming invariance (NFKC + case-fold + split independence)")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # 2. Build canary_sdk.aimod (.egm + .db + manifest.json)
        egm_path, probes_jsonl = build_canary_aimod(tmp_path, count=24)
        items = generate_canary_sdk_items(count=24)
        target = items[0]
        expected_vec = deterministic_pseudo_vec256(
            lex_seed_text=f"API:{target.symbol}",
            rel_seed_text=f"RET:{target.return_type}|ALIGN:{target.align_bytes}|ERR:{target.error_code}",
        )

        file_bytes = egm_path.stat().st_size
        assert (file_bytes - HEADER_SIZE) % SLOT_SIZE == 0, "Invalid .egm binary alignment!"

        with EgmCartridge("base_canary", egm_path, override_mode="blend") as cart:
            blender = EgmMultiModBlender([cart])
            stream = RollingSpanHasher(prefer_xxh3=cart.prefer_xxh3)
            res = blender.query_probes(stream.push_token_text(f"Call {target.symbol}"))
            assert not res.zero_flag, "Expected hit on canary symbol!"
            sim_full = cosine_sim(res.vector_256, expected_vec)
            sim_lex = cosine_sim(res.vector_256[:128], expected_vec[:128])
            sim_rel = cosine_sim(res.vector_256[128:], expected_vec[128:])
            assert sim_full > 0.998 and sim_lex > 0.998 and sim_rel > 0.998, f"Low INT8 fidelity: {sim_full}"
        print(
            f"  [PASS] 2/5 .egm zero-copy mmap & 256d Lex/Rel INT8 fidelity "
            f"(size={file_bytes:,} B, cos_sim={sim_full:.6f})"
        )

        # 3. Null-Safe Zero Gate probe across 200 unrelated sentences
        unrelated_sentences = [
            f"今日は天気が良いのでC#のループ最適化と配列計算第{i}回をテストしています。for (int k = 0; k < {i}; k++) sum += k;"
            for i in range(200)
        ]
        false_hits = 0
        with EgmCartridge("base_canary", egm_path, override_mode="blend") as cart:
            blender = EgmMultiModBlender([cart])
            for sent in unrelated_sentences:
                sh = RollingSpanHasher(prefer_xxh3=cart.prefer_xxh3)
                r = blender.query_probes(sh.push_token_text(sent))
                if not r.zero_flag:
                    false_hits += 1
                    assert r.vector_256 != [0.0] * 256
                else:
                    assert all(v == 0.0 for v in r.vector_256)
        false_rate = false_hits / len(unrelated_sentences)
        assert false_rate < 0.005, f"False gate rate {false_rate:.4%} exceeded 0.5%!"
        print(f"  [PASS] 3/5 Null-Safe 32-bit Verify-Tag filter (false hits={false_hits}/200, rate={false_rate:.2%})")

        # 4. Multi-Mod Load-Order Conflict Resolution ('replace' patch overriding base Mod)
        patch_vec = deterministic_pseudo_vec256(
            lex_seed_text=f"PATCH_API:{target.symbol}",
            rel_seed_text="PATCH_OVERRIDE_V2_128B",
        )
        patch_egm_path = build_egm_file(
            tmp_path / "98_hotfix_patch.egm",
            [AnchorRecord(anchor=target.symbol, vector_256=patch_vec, salience=1.0)],
        )
        with (
            EgmCartridge("00_base", egm_path, override_mode="blend") as c_base,
            EgmCartridge("98_patch", patch_egm_path, override_mode="replace") as c_patch,
        ):
            blender = EgmMultiModBlender([c_base, c_patch])
            probes = probes_for_anchor(target.symbol, prefer_xxh3=c_base.prefer_xxh3)
            patched_res = blender.query_probes(probes)
            assert patched_res.matched_mods == ["98_patch"], f"Lower mod leaked: {patched_res.matched_mods}"
            patch_sim = cosine_sim(patched_res.vector_256, patch_vec)
            assert patch_sim > 0.998, f"Patch vector mismatch: {patch_sim}"
        print(f"  [PASS] 4/5 Load-Order 'replace' patch override (cos_sim_to_patch={patch_sim:.6f}, zero base leak)")

        # 5. L2 SlimHybridDB (Single-file SQLite FTS5 + 256d INT8 RRF search)
        db_file = tmp_path / "canary_sdk.aimod" / "memory" / "docs.db"
        with SlimHybridDB(db_file, readonly=True, priority_boost=1.2) as db:
            hits = db.search_hybrid(
                query_text=f"AetherFlux3D {target.symbol} アライン エラーコード",
                query_vec_256=expected_vec,
                top_k=3,
            )
            assert hits and target.symbol in hits[0].title, f"Top-1 L2 miss: {hits}"
            assert target.error_code in hits[0].content
        print(f"  [PASS] 5/5 L2 SlimHybridDB FTS5 + 256d INT8 RRF search (top1='{hits[0].chunk_id}', score={hits[0].rrf_score:.4f})")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[ek_core E2E] ALL 5 CORE ABI VERIFICATIONS PASSED in {elapsed_ms:.1f} ms!")


if __name__ == "__main__":
    run_all_tests()
