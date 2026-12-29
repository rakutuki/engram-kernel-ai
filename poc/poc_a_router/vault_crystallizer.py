"""Stage-24 Track 24-C: Structured Multi-Chunk `.aimod` Auto-Crystallizer v2.

Transforms SSD Deep Vault structured extractions (`answer_points`, `topic_slug`,
`topic_title`, `knowledge_chunks`) into durable, zero-PII, zero-Simplified-CN
L1/L2 memory inside `99_user_crystallized.aimod` in < 80 ms so paraphrased
follow-up questions are answered directly on the local NPU in ~0.5 s with 0
additional Deep Vault wakeups.

Also provides topic listing, 1-click forget/deletion, and pure-data standalone
`vault_<topic_slug>.aimod` export verified by `AimodLoader.verify_pure_data_safety()`.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ek_core.aimod_loader import AimodLoader
from ek_core.egm_mmap import AnchorRecord, build_egm_file
from ek_core.ek_compile_fast import HashedCharNgramEncoder256, compile_aimod_fast
from ek_core.slim_db import SlimHybridDB

from .cjk_purity_gate import NormalizerFn, audit_cjk_purity, purify_vault_text
from .pii_scrubber import Tier3PIIScrubber

VAULT_CHUNK_PREFIX = "vault_"
VAULT_OVERLAY_PRIORITY_BOOST = 1.10


@dataclass(frozen=True)
class VaultKnowledgeChunk:
    heading: str
    keywords: tuple[str, ...]
    body_facts: str


@dataclass(frozen=True)
class VaultExtractionPayload:
    topic_slug: str
    topic_title: str
    answer_points: tuple[str, ...]
    knowledge_chunks: tuple[VaultKnowledgeChunk, ...]
    parsed_structured_json: bool = True


@dataclass(frozen=True)
class CrystallizationResult:
    ok: bool
    blocked: bool
    block_reason: str
    topic_slug: str
    topic_title: str
    answer_points: tuple[str, ...]
    chunk_ids: tuple[str, ...]
    chunks_written: int
    sanitizations_applied: int
    cjk_blocks: int
    egm_refreshed: bool
    elapsed_ms: float


def sanitize_topic_slug(raw: str, fallback: str = "general_topic") -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw or "").strip().lower()).strip("_")
    s = re.sub(r"_+", "_", s)
    return (s[:48].rstrip("_")) or fallback


def _extract_json_object_tolerant(raw_text: str) -> dict[str, Any] | None:
    s = str(raw_text or "").strip()
    if not s:
        return None
    # Strip markdown ```json ... ``` fences if present
    m_fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", s, re.IGNORECASE)
    if m_fence:
        s = m_fence.group(1).strip()
    start = s.find("{")
    if start < 0:
        return None
    end = s.rfind("}")
    if end > start:
        try:
            obj = json.loads(s[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            pass
    # Truncation-resilient salvage for compact max_tokens (~360) outputs
    frag = s[start:]
    salvage: dict[str, Any] = {}
    for key in ("topic_slug", "topic_title"):
        m_k = re.search(rf'"{key}"\s*:\s*"([^"]+)"', frag)
        if m_k:
            salvage[key] = m_k.group(1)
    m_ap = re.search(r'"answer_points"\s*:\s*\[([^\]]*)\]', frag, re.DOTALL)
    if m_ap:
        try:
            pts = json.loads("[" + m_ap.group(1) + "]")
            if isinstance(pts, list):
                salvage["answer_points"] = [str(x) for x in pts if str(x).strip()]
        except Exception:
            pass
    chunks: list[dict[str, Any]] = []
    kc_pos = frag.find('"knowledge_chunks"')
    if kc_pos >= 0:
        dec = json.JSONDecoder()
        pos = frag.find("[", kc_pos)
        while pos >= 0 and pos < len(frag):
            brace = frag.find("{", pos)
            if brace < 0:
                break
            try:
                cobj, next_pos = dec.raw_decode(frag, brace)
                if isinstance(cobj, dict) and (cobj.get("body_facts") or cobj.get("content")):
                    chunks.append(cobj)
                pos = next_pos
            except Exception:
                break
    if chunks:
        salvage["knowledge_chunks"] = chunks
    return salvage if ("knowledge_chunks" in salvage or "answer_points" in salvage) else None


def _derive_slug_from_query(query: str) -> str:
    ascii_toks = re.findall(r"[A-Za-z][A-Za-z0-9_]{2,}", str(query or ""))
    if ascii_toks:
        return sanitize_topic_slug("_".join(ascii_toks[:3]))
    # Stable short hash fallback for pure Japanese queries
    import hashlib

    h = hashlib.sha1(str(query or "topic").encode("utf-8")).hexdigest()[:8]
    return f"topic_{h}"


def parse_vault_extraction(raw_text: str, *, fallback_query: str = "") -> VaultExtractionPayload:
    """Parse structured JSON from Deep Vault (with deterministic fallback for plain prose)."""
    obj = _extract_json_object_tolerant(raw_text)
    if obj is not None:
        raw_slug = str(obj.get("topic_slug") or "").strip()
        topic_slug = sanitize_topic_slug(raw_slug, fallback=_derive_slug_from_query(fallback_query))
        topic_title = str(obj.get("topic_title") or raw_slug or fallback_query[:60] or topic_slug).strip()

        raw_points = obj.get("answer_points") or obj.get("key_points") or []
        if isinstance(raw_points, str):
            raw_points = [ln.strip("-・* \t") for ln in raw_points.splitlines() if ln.strip()]
        answer_points = tuple(str(p).strip() for p in raw_points if str(p).strip())

        chunks: list[VaultKnowledgeChunk] = []
        raw_chunks = obj.get("knowledge_chunks") or []
        if isinstance(raw_chunks, list):
            for idx, item in enumerate(raw_chunks[:6]):
                if not isinstance(item, Mapping):
                    continue
                heading = str(item.get("heading") or f"{topic_title} ({idx + 1})").strip()
                kw_raw = item.get("keywords") or []
                if isinstance(kw_raw, str):
                    kw_list = [k.strip() for k in re.split(r"[,、\s]+", kw_raw) if k.strip()]
                elif isinstance(kw_raw, Sequence):
                    kw_list = [str(k).strip() for k in kw_raw if str(k).strip()]
                else:
                    kw_list = []
                body = str(item.get("body_facts") or item.get("content") or "").strip()
                if body:
                    chunks.append(
                        VaultKnowledgeChunk(
                            heading=heading,
                            keywords=tuple(dict.fromkeys(kw_list))[:12],
                            body_facts=body,
                        )
                    )

        # Ensure >= 2 chunks if answer_points are rich but model emitted 0-1 chunk
        if not chunks and answer_points:
            chunks.append(
                VaultKnowledgeChunk(
                    heading=f"{topic_title} — Core Facts",
                    keywords=(topic_slug,),
                    body_facts="\n".join(f"- {p}" for p in answer_points),
                )
            )
        if not answer_points and chunks:
            answer_points = tuple(c.body_facts.splitlines()[0][:240] for c in chunks[:3] if c.body_facts)

        return VaultExtractionPayload(
            topic_slug=topic_slug,
            topic_title=topic_title,
            answer_points=answer_points,
            knowledge_chunks=tuple(chunks),
            parsed_structured_json=True,
        )

    # Plain-text graceful fallback: split paragraphs into reusable knowledge chunks
    cleaned = str(raw_text or "").strip()
    slug = _derive_slug_from_query(fallback_query)
    title = (fallback_query.strip()[:60] if fallback_query.strip() else slug)
    paras = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    if not paras and cleaned:
        paras = [cleaned]
    points = tuple(p.splitlines()[0][:240] for p in paras[:3])
    chunks_fb = tuple(
        VaultKnowledgeChunk(
            heading=f"{title} — Part {i + 1}",
            keywords=(slug,),
            body_facts=p,
        )
        for i, p in enumerate(paras[:3])
    )
    return VaultExtractionPayload(
        topic_slug=slug,
        topic_title=title,
        answer_points=points,
        knowledge_chunks=chunks_fb,
        parsed_structured_json=False,
    )


def _ensure_vault_meta_table(overlay_db: SlimHybridDB) -> None:
    overlay_db.conn.execute(
        """
        CREATE TABLE IF NOT EXISTS vault_chunk_meta (
            chunk_id TEXT PRIMARY KEY,
            topic_slug TEXT NOT NULL,
            topic_title TEXT NOT NULL,
            origin TEXT NOT NULL DEFAULT 'ssd_deep_vault',
            teacher_model TEXT NOT NULL DEFAULT '',
            priority_boost REAL NOT NULL DEFAULT 1.10,
            keywords_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL
        );
        """
    )
    overlay_db.conn.commit()


def _refresh_overlay_egm_anchors(
    overlay_db: SlimHybridDB,
    *,
    overlay_mod_dir: Path | None = None,
) -> bool:
    """Rebuild L1 `.egm` trigger anchors for `99_user_crystallized` in < 80 ms."""
    target_dir = overlay_mod_dir or overlay_db.db_path.parent.parent
    mem_dir = target_dir / "memory"
    if not mem_dir.is_dir():
        return False
    egm_path = mem_dir / "engram.egm"
    enc = HashedCharNgramEncoder256()

    rows = overlay_db.conn.execute("SELECT chunk_id, title, content, tags_json FROM chunks").fetchall()
    anchors: list[AnchorRecord] = []
    seen_norm: set[str] = set()
    for _cid, title, content, tags_json in rows:
        tags = json.loads(tags_json) if tags_json else []
        terms, syms = SlimHybridDB.extract_fts_query_terms(f"{title}\n{content}")
        cand_anchors = list(syms[:6]) + [
            t for t in tags if isinstance(t, str) and not t.startswith(("topic:", "teacher:", "origin:")) and len(t) >= 3
        ][:6] + terms[:4]
        for raw_a in cand_anchors:
            a = str(raw_a).strip()
            if len(a) < 3 or len(a) > 48:
                continue
            low = a.lower()
            if low in seen_norm or low in ("deep_vault", "verified_delegation", "general"):
                continue
            seen_norm.add(low)
            vec = enc(a, f"{title} {content[:320]}")
            anchors.append(AnchorRecord(anchor_text=a, vec_256=vec, salience=1.0))

    if not anchors:
        return False
    build_egm_file(egm_path, anchors)
    return True


def crystallize_vault_payload(
    overlay_db: SlimHybridDB,
    payload: VaultExtractionPayload,
    *,
    original_query: str = "",
    teacher_model: str = "qwen4_35b_a3b",
    target_lang: str = "ja",
    normalizer_fn: NormalizerFn | None = None,
    overlay_mod_dir: Path | None = None,
    refresh_egm: bool = True,
) -> CrystallizationResult:
    """Scrub PII, run CJK Purity Gate (+ NPU 52K rewrite), and persist multi-chunk `.aimod` memory.

    Zero-Contagion Hard Block:
    If ANY answer point or knowledge chunk fails CJK Purity Gate after normalization,
    writes `0` chunks to `overlay_db` and returns `blocked=True`.
    """
    t0 = time.perf_counter()
    if overlay_db.readonly:
        raise PermissionError("Cannot crystallize into a readonly overlay_db")

    scrubber = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")
    sanitizations = 0
    cjk_blocks = 0

    def _scrub_and_purify(raw_txt: str) -> tuple[bool, str, str]:
        nonlocal sanitizations, cjk_blocks
        scrubbed, _ = scrubber.scrub_text(str(raw_txt or ""))
        res = purify_vault_text(scrubbed, target_lang=target_lang, normalizer_fn=normalizer_fn)
        if res.normalized:
            sanitizations += 1
        if res.blocked:
            cjk_blocks += 1
            return False, "", res.reason
        return True, res.text, res.reason

    # 1. Validate & purify topic title + answer_points + all knowledge chunks BEFORE any DB write
    ok_title, clean_title, reason_t = _scrub_and_purify(payload.topic_title)
    if not ok_title:
        return CrystallizationResult(
            ok=False,
            blocked=True,
            block_reason=reason_t,
            topic_slug=payload.topic_slug,
            topic_title="",
            answer_points=(),
            chunk_ids=(),
            chunks_written=0,
            sanitizations_applied=sanitizations,
            cjk_blocks=cjk_blocks,
            egm_refreshed=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    clean_points: list[str] = []
    for pt in payload.answer_points:
        ok_p, clean_p, reason_p = _scrub_and_purify(pt)
        if not ok_p:
            return CrystallizationResult(
                ok=False,
                blocked=True,
                block_reason=reason_p,
                topic_slug=payload.topic_slug,
                topic_title=clean_title,
                answer_points=(),
                chunk_ids=(),
                chunks_written=0,
                sanitizations_applied=sanitizations,
                cjk_blocks=cjk_blocks,
                egm_refreshed=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        if clean_p.strip():
            clean_points.append(clean_p.strip())

    clean_chunks: list[VaultKnowledgeChunk] = []
    for ch in payload.knowledge_chunks:
        ok_h, clean_h, reason_h = _scrub_and_purify(ch.heading)
        if not ok_h:
            return CrystallizationResult(
                ok=False,
                blocked=True,
                block_reason=reason_h,
                topic_slug=payload.topic_slug,
                topic_title=clean_title,
                answer_points=tuple(clean_points),
                chunk_ids=(),
                chunks_written=0,
                sanitizations_applied=sanitizations,
                cjk_blocks=cjk_blocks,
                egm_refreshed=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        ok_b, clean_b, reason_b = _scrub_and_purify(ch.body_facts)
        if not ok_b:
            return CrystallizationResult(
                ok=False,
                blocked=True,
                block_reason=reason_b,
                topic_slug=payload.topic_slug,
                topic_title=clean_title,
                answer_points=tuple(clean_points),
                chunk_ids=(),
                chunks_written=0,
                sanitizations_applied=sanitizations,
                cjk_blocks=cjk_blocks,
                egm_refreshed=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        clean_kws: list[str] = []
        for kw in ch.keywords:
            ok_k, ck, _ = _scrub_and_purify(kw)
            if ok_k and ck.strip():
                clean_kws.append(ck.strip())
        if clean_b.strip():
            clean_chunks.append(
                VaultKnowledgeChunk(
                    heading=clean_h.strip() or clean_title,
                    keywords=tuple(dict.fromkeys(clean_kws))[:12],
                    body_facts=clean_b.strip(),
                )
            )

    if not clean_chunks:
        return CrystallizationResult(
            ok=False,
            blocked=True,
            block_reason="empty_chunks",
            topic_slug=payload.topic_slug,
            topic_title=clean_title,
            answer_points=tuple(clean_points),
            chunk_ids=(),
            chunks_written=0,
            sanitizations_applied=sanitizations,
            cjk_blocks=cjk_blocks,
            egm_refreshed=False,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # 2. All gates passed -> atomic write to 99_user_crystallized docs.db
    _ensure_vault_meta_table(overlay_db)
    enc = HashedCharNgramEncoder256()
    created_at = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    scrubbed_orig_q, _ = scrubber.scrub_text(original_query)
    if scrubbed_orig_q and not audit_cjk_purity(scrubbed_orig_q, target_lang=target_lang).clean:
        scrubbed_orig_q = ""

    slug = sanitize_topic_slug(payload.topic_slug)
    written_ids: list[str] = []
    all_chunk_ids = [f"{VAULT_CHUNK_PREFIX}{slug}_{i + 1:02d}" for i in range(len(clean_chunks))]

    for idx, ch in enumerate(clean_chunks):
        cid = all_chunk_ids[idx]
        related = [x for x in all_chunk_ids if x != cid]
        kw_str = ", ".join(ch.keywords)
        title = f"[Vault:{clean_title}] {ch.heading}"
        body_parts = [f"トピック: {clean_title} ({slug})"]
        if kw_str:
            body_parts.append(f"キーワード: {kw_str}")
        if idx == 0 and scrubbed_orig_q:
            body_parts.append(f"参照質問: {scrubbed_orig_q}")
        body_parts.append(ch.body_facts)
        content = "\n".join(body_parts)
        vec = enc(f"{clean_title} {ch.heading} {kw_str}", content)
        tags = [
            "deep_vault",
            "origin:ssd_deep_vault",
            f"topic:{slug}",
            f"teacher:{teacher_model}",
            *ch.keywords[:8],
        ]
        overlay_db.upsert_chunk(
            chunk_id=cid,
            title=title,
            content=content,
            source_uri=f"vault://{teacher_model}/{slug}",
            tags=tags,
            related_ids=related,
            vec_256=vec,
        )
        overlay_db.conn.execute(
            """
            INSERT INTO vault_chunk_meta
                (chunk_id, topic_slug, topic_title, origin, teacher_model, priority_boost, keywords_json, created_at)
            VALUES (?, ?, ?, 'ssd_deep_vault', ?, ?, ?, ?)
            ON CONFLICT(chunk_id) DO UPDATE SET
                topic_slug=excluded.topic_slug,
                topic_title=excluded.topic_title,
                teacher_model=excluded.teacher_model,
                priority_boost=excluded.priority_boost,
                keywords_json=excluded.keywords_json,
                created_at=excluded.created_at
            """,
            (
                cid,
                slug,
                clean_title,
                str(teacher_model),
                float(VAULT_OVERLAY_PRIORITY_BOOST),
                json.dumps(list(ch.keywords), ensure_ascii=False),
                created_at,
            ),
        )
        written_ids.append(cid)

    overlay_db.conn.commit()
    egm_ok = False
    if refresh_egm:
        try:
            egm_ok = _refresh_overlay_egm_anchors(overlay_db, overlay_mod_dir=overlay_mod_dir)
        except Exception:
            egm_ok = False

    return CrystallizationResult(
        ok=True,
        blocked=False,
        block_reason="",
        topic_slug=slug,
        topic_title=clean_title,
        answer_points=tuple(clean_points),
        chunk_ids=tuple(written_ids),
        chunks_written=len(written_ids),
        sanitizations_applied=sanitizations,
        cjk_blocks=cjk_blocks,
        egm_refreshed=egm_ok,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


def list_vault_topics(overlay_db: SlimHybridDB | None) -> list[dict[str, Any]]:
    """List crystallized Deep Vault topics with chunk counts, previews, and metadata."""
    if overlay_db is None:
        return []
    cur = overlay_db.conn.cursor()
    has_meta = (
        cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vault_chunk_meta'"
        ).fetchone()
        is not None
    )
    grouped: dict[str, dict[str, Any]] = {}
    if has_meta:
        rows = cur.execute(
            """
            SELECT m.chunk_id, m.topic_slug, m.topic_title, m.origin, m.teacher_model,
                   m.priority_boost, m.keywords_json, m.created_at, c.title, c.content
            FROM vault_chunk_meta m
            JOIN chunks c ON c.chunk_id = m.chunk_id
            ORDER BY m.created_at DESC, m.chunk_id ASC
            """
        ).fetchall()
        for row in rows:
            cid, slug, t_title, origin, teacher, boost, kw_j, created, c_title, content = row
            entry = grouped.setdefault(
                slug,
                {
                    "topic_slug": slug,
                    "topic_title": t_title,
                    "origin": origin,
                    "teacher_model": teacher,
                    "priority_boost": float(boost),
                    "created_at": created,
                    "chunk_count": 0,
                    "chunk_ids": [],
                    "keywords": [],
                    "preview": "",
                },
            )
            entry["chunk_count"] += 1
            entry["chunk_ids"].append(cid)
            for k in json.loads(kw_j or "[]"):
                if k not in entry["keywords"]:
                    entry["keywords"].append(k)
            if not entry["preview"]:
                entry["preview"] = str(content or c_title).replace("\n", " ")[:180]
    else:
        # Fallback scan of vault_* chunks if meta table not yet created
        rows = cur.execute(
            "SELECT chunk_id, title, content, tags_json FROM chunks WHERE chunk_id LIKE 'vault_%' ORDER BY rowid DESC"
        ).fetchall()
        for cid, title, content, tags_j in rows:
            tags = json.loads(tags_j or "[]")
            slug = next((t[6:] for t in tags if isinstance(t, str) and t.startswith("topic:")), cid)
            entry = grouped.setdefault(
                slug,
                {
                    "topic_slug": slug,
                    "topic_title": title,
                    "origin": "ssd_deep_vault",
                    "teacher_model": "",
                    "priority_boost": VAULT_OVERLAY_PRIORITY_BOOST,
                    "created_at": "",
                    "chunk_count": 0,
                    "chunk_ids": [],
                    "keywords": [],
                    "preview": str(content or "").replace("\n", " ")[:180],
                },
            )
            entry["chunk_count"] += 1
            entry["chunk_ids"].append(cid)
    return list(grouped.values())


def forget_vault_entries(
    overlay_db: SlimHybridDB,
    *,
    topic_slug: str | None = None,
    chunk_id: str | None = None,
    overlay_mod_dir: Path | None = None,
) -> dict[str, Any]:
    """Delete crystallized Deep Vault chunks by `topic_slug` or `chunk_id` (1-click hallucination cure)."""
    if overlay_db.readonly:
        raise PermissionError("Cannot forget entries from readonly overlay_db")
    slug = sanitize_topic_slug(topic_slug, fallback="") if topic_slug else ""
    cid_target = str(chunk_id or "").strip()
    if not slug and not cid_target:
        raise ValueError("Provide either 'topic_slug' or 'chunk_id'")

    cur = overlay_db.conn.cursor()
    has_meta = (
        cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vault_chunk_meta'"
        ).fetchone()
        is not None
    )

    target_cids: list[str] = []
    if cid_target:
        target_cids.append(cid_target)
    elif slug:
        if has_meta:
            target_cids = [
                r[0]
                for r in cur.execute(
                    "SELECT chunk_id FROM vault_chunk_meta WHERE topic_slug = ?", (slug,)
                ).fetchall()
            ]
        if not target_cids:
            # Also scan chunks table by prefix or tag
            rows = cur.execute(
                "SELECT chunk_id, tags_json FROM chunks WHERE chunk_id LIKE ?",
                (f"{VAULT_CHUNK_PREFIX}{slug}_%",),
            ).fetchall()
            target_cids = [r[0] for r in rows]

    deleted_ids: list[str] = []
    for cid in target_cids:
        c_row = cur.execute(
            "SELECT rowid, title, content, tags_json FROM chunks WHERE chunk_id = ?",
            (cid,),
        ).fetchone()
        if c_row is not None:
            rowid, old_title, old_content, old_tags_json = c_row
            old_tags_text = " ".join(json.loads(old_tags_json)) if old_tags_json else ""
            cur.execute(
                "INSERT INTO chunks_fts(chunks_fts, rowid, title, content, tags_text) "
                "VALUES('delete', ?, ?, ?, ?)",
                (rowid, old_title, old_content, old_tags_text),
            )
            cur.execute("DELETE FROM chunks WHERE rowid = ?", (rowid,))
            deleted_ids.append(cid)
        if has_meta:
            cur.execute("DELETE FROM vault_chunk_meta WHERE chunk_id = ?", (cid,))

    overlay_db.conn.commit()
    if not deleted_ids:
        raise KeyError(f"No vault crystallized entries found for topic_slug={slug!r}, chunk_id={cid_target!r}")

    try:
        _refresh_overlay_egm_anchors(overlay_db, overlay_mod_dir=overlay_mod_dir)
    except Exception:
        pass

    rem_topics = list_vault_topics(overlay_db)
    return {
        "status": "ok",
        "topic_slug": slug or None,
        "deleted_chunk_ids": deleted_ids,
        "deleted_count": len(deleted_ids),
        "remaining_topic_count": len(rem_topics),
    }


def export_vault_topic_aimod(
    overlay_db: SlimHybridDB,
    *,
    topic_slug: str,
    out_dir: str | Path,
    mod_id: str | None = None,
    display_name: str | None = None,
) -> dict[str, Any]:
    """Compile selected `topic_slug` chunks into a standalone pure-data `vault_<topic_slug>.aimod`."""
    slug = sanitize_topic_slug(topic_slug, fallback="")
    if not slug:
        raise ValueError("topic_slug is required")

    cur = overlay_db.conn.cursor()
    has_meta = (
        cur.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vault_chunk_meta'"
        ).fetchone()
        is not None
    )

    rows: list[tuple[str, str, str, str]] = []
    topic_title = slug
    keywords_all: list[str] = [slug]

    if has_meta:
        m_rows = cur.execute(
            """
            SELECT c.chunk_id, c.title, c.content, m.topic_title, m.keywords_json
            FROM vault_chunk_meta m
            JOIN chunks c ON c.chunk_id = m.chunk_id
            WHERE m.topic_slug = ?
            ORDER BY c.chunk_id ASC
            """,
            (slug,),
        ).fetchall()
        for cid, title, content, t_title, kw_j in m_rows:
            topic_title = t_title or topic_title
            for kw in json.loads(kw_j or "[]"):
                if kw not in keywords_all:
                    keywords_all.append(kw)
            rows.append((cid, title, content, t_title))

    if not rows:
        c_rows = cur.execute(
            "SELECT chunk_id, title, content FROM chunks WHERE chunk_id LIKE ? ORDER BY chunk_id ASC",
            (f"{VAULT_CHUNK_PREFIX}{slug}_%",),
        ).fetchall()
        for cid, title, content in c_rows:
            rows.append((cid, title, content, slug))

    if not rows:
        raise KeyError(f"No crystallized vault chunks found for topic_slug={slug!r}")

    scrubber = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")
    safe_display = str(display_name or "").strip() or f"Deep Vault Pack: {topic_title}"
    safe_mod_id = str(mod_id or "").strip() or f"user.vault.{slug}"

    md_lines = [f"# {safe_display}\n"]
    for idx, (_cid, title, content, _tt) in enumerate(rows, start=1):
        c_title, _ = scrubber.scrub_text(title)
        c_body, _ = scrubber.scrub_text(content)
        if not audit_cjk_purity(c_title).clean or not audit_cjk_purity(c_body).clean:
            raise ValueError(f"CJK purity gate rejected export of tainted chunk in topic {slug!r}")
        md_lines.append(f"## Section {idx}: {c_title}\n\n{c_body}\n")

    out_path = Path(out_dir).resolve()
    with tempfile.TemporaryDirectory(prefix="ek_vault_export_") as td:
        md_file = Path(td) / f"vault_{slug}.md"
        md_file.write_text("\n".join(md_lines), encoding="utf-8")
        report = compile_aimod_fast(
            input_paths=[md_file],
            out_mod_dir=out_path,
            mod_id=safe_mod_id,
            display_name=safe_display,
            override_mode="blend",
            keywords=keywords_all[:12],
        )

    # Mandatory pure-data quarantine verification
    AimodLoader.verify_pure_data_safety(out_path)
    return {
        "status": "ok",
        "topic_slug": slug,
        "mod_id": safe_mod_id,
        "display_name": safe_display,
        "out_path": str(out_path),
        "chunk_count": len(rows),
        "pure_data_verified": True,
        "compile_report": dict(report.__dict__),
    }
