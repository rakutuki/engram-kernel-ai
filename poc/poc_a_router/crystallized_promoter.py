"""Stage-34: Unified Crystallized Overlay (`99_user_crystallized.aimod`) Topic Promoter.

Bridges all three crystallized sources stored in `99_user_crystallized.aimod`
(`vault_chunk_meta` / `vault_*` chunks, `verified_delegations`, and general `chunks`)
into a single turnkey promotion pipeline:
  1. Discover & summarize all promotable topics (`list_promotable_topics`)
  2. Extract selected topic(s), re-scrub PII / private LAN IPs / OS user paths via
     `Tier3PIIScrubber`, and enforce `CJKPurityGate` (zero Simplified-CN contagion)
  3. Compile standalone pure-data `.aimod` into a sibling staging directory via
     `compile_aimod_fast` + SQLite `PRAGMA journal_mode=DELETE` finalization
  4. Enforce the full 8-gate `lint_aimod` quarantine BEFORE touching `out_mod_dir`
  5. Atomically publish verified staging output to `out_mod_dir` (guarded by
     `validate_safe_aimod_out_dir`), optionally emit `.aimod.zip` & install to shelf

Strictly resides in `poc/poc_a_router/` (Layer-0 `poc/ek_core/` untouched = 0 bytes,
zero `torch` imports).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Mapping, Sequence

from ek_core.aimod_loader import AimodLoader
from ek_core.ek_compile_fast import compile_aimod_fast
from ek_core.slim_db import SlimHybridDB

from .aimod_linter import lint_aimod
from .cjk_purity_gate import audit_cjk_purity, find_qwenese_chars
from .pii_scrubber import Tier3PIIScrubber

REPO_ROOT = Path(__file__).resolve().parents[2]
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_MOD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,79}$")
_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\/\s\"']+", re.IGNORECASE)
_UNIX_USER_PATH_RE = re.compile(r"(?:/home/|/Users/)[^/\s\"']+")


def _safe_json_list(raw: Any) -> list[Any]:
    """Defensively parse a JSON array column without aborting on malformed rows."""
    if isinstance(raw, list):
        return raw
    if not raw or not isinstance(raw, str):
        return []
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def _sanitize_slug(raw: str, fallback: str = "promoted_topic") -> str:
    cleaned = _SAFE_SLUG_RE.sub("_", str(raw or "").strip().lower()).strip("._-")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned[:48].rstrip("_") or fallback


def _sanitize_mod_id(raw: str, fallback: str) -> str:
    cand = str(raw or "").strip()
    if cand and _MOD_ID_RE.match(cand) and ".." not in cand:
        return cand
    safe = _sanitize_slug(cand, fallback="promoted")
    fb = str(fallback).strip()
    if fb and _MOD_ID_RE.match(fb) and ".." not in fb:
        return fb
    return f"user.promoted.{safe}"


def validate_safe_aimod_out_dir(out_mod_dir: str | Path) -> Path:
    """Strictly validate an `.aimod` output directory before staging or replacement.

    Guards against accidental or adversarial recursive deletion of arbitrary user,
    workspace, shelf, or live overlay directories:
      - Must end with `.aimod` and have a non-empty stem (`len(name) > 6`)
      - Must not be a file or symlink
      - Must not equal or be an ancestor of cwd, `REPO_ROOT`, `Path.home()`, or
        `99_user_crystallized.aimod`
      - If it already exists and is non-empty, it MUST contain `manifest.json`
    """
    raw = Path(out_mod_dir)
    if raw.is_symlink():
        raise ValueError(f"Refusing to write to symlink output path: {raw}")
    resolved = raw.resolve()
    name_low = resolved.name.lower()
    if not name_low.endswith(".aimod") or len(resolved.name) <= 6:
        raise ValueError(
            f"Output path must be a named '<slug>.aimod' directory (got {resolved.name!r})"
        )
    if name_low == "99_user_crystallized.aimod":
        raise ValueError("Refusing to overwrite live '99_user_crystallized.aimod' overlay directory")

    protected_roots = [Path.cwd().resolve(), REPO_ROOT.resolve(), Path.home().resolve()]
    for prot in protected_roots:
        if resolved == prot or resolved in prot.parents:
            raise ValueError(f"Refusing to target protected directory or ancestor: {resolved}")

    if resolved.exists():
        if not resolved.is_dir():
            raise ValueError(f"Output path exists and is not a directory: {resolved}")
        if any(resolved.iterdir()) and not (resolved / "manifest.json").is_file():
            raise ValueError(
                f"Refusing to replace non-empty directory lacking manifest.json: {resolved}"
            )
    return resolved


def atomic_publish_staged_dir(stage_dir: Path, out_path: Path) -> None:
    """Replace `out_path` with verified `stage_dir` (rolling back if replacement fails)."""
    backup_path: Path | None = None
    if out_path.exists():
        backup_path = out_path.parent / f".bak_{out_path.name}_{uuid.uuid4().hex[:8]}"
        os.replace(str(out_path), str(backup_path))
    try:
        os.replace(str(stage_dir), str(out_path))
    except Exception:
        if backup_path is not None and backup_path.exists() and not out_path.exists():
            try:
                os.replace(str(backup_path), str(out_path))
            except Exception:
                pass
        raise
    else:
        if backup_path is not None and backup_path.exists():
            shutil.rmtree(backup_path, ignore_errors=True)


def _resolve_overlay_db_path(overlay_target: SlimHybridDB | str | Path) -> tuple[SlimHybridDB, bool]:
    """Return `(db, should_close)` from either a `SlimHybridDB` or an overlay dir / `.db` path."""
    if isinstance(overlay_target, SlimHybridDB):
        return overlay_target, False
    p = Path(overlay_target).resolve()
    if p.is_file():
        return SlimHybridDB(p, readonly=True), True
    for rel in ("memory/verified.db", "memory/docs.db", "l2_hybrid.sqlite"):
        cand = p / rel
        if cand.is_file():
            return SlimHybridDB(cand, readonly=True), True
    raise FileNotFoundError(f"No crystallized SQLite DB found under {p}")


def _finalize_sqlite_delete_mode(db_path: Path) -> None:
    """Convert SQLite DB to portable `journal_mode=DELETE` and remove `-wal`/`-shm` sidecars."""
    if not db_path.is_file():
        return
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.commit()
    finally:
        conn.close()
    for suffix in ("-wal", "-shm", "-journal"):
        side = Path(f"{db_path}{suffix}")
        if side.exists():
            side.unlink()


def _build_aimod_zip_bytes(mod_dir: Path) -> tuple[bytes, str]:
    """Create a deterministic, pure-data `.aimod.zip` archive and its SHA-256 hex digest."""
    root = Path(mod_dir).resolve()
    top_name = root.name if root.name.endswith(".aimod") else f"{root.name}.aimod"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath in sorted(p for p in root.rglob("*") if p.is_file()):
            rel = fpath.relative_to(root).as_posix()
            arcname = f"{top_name}/{rel}"
            zi = zipfile.ZipInfo(arcname, date_time=(2027, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, fpath.read_bytes())
    raw_bytes = buf.getvalue()
    return raw_bytes, hashlib.sha256(raw_bytes).hexdigest()


def _scrub_strict_text(scrubber: Tier3PIIScrubber, text: str) -> str:
    """Scrub PII/secrets/IPs/paths and guarantee zero residual private IP or OS home paths."""
    cleaned, _ = scrubber.scrub_text(str(text or ""))
    cleaned = _PRIVATE_IP_RE.sub("<PRIVATE_IP_REDACTED>", cleaned)
    cleaned = _WIN_USER_PATH_RE.sub("<LOCAL_PATH_REDACTED>", cleaned)
    cleaned = _UNIX_USER_PATH_RE.sub("<LOCAL_PATH_REDACTED>", cleaned)
    return cleaned


def list_promotable_topics(overlay_target: SlimHybridDB | str | Path | None) -> list[dict[str, Any]]:
    """List all promotable crystallized topics across vault chunks, delegations, and general chunks."""
    if overlay_target is None:
        return []
    db, should_close = _resolve_overlay_db_path(overlay_target)
    try:
        cur = db.conn.cursor()
        tables = {
            r[0]
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        grouped: dict[str, dict[str, Any]] = {}

        def _ensure_bucket(slug: str, title: str, source_kind: str) -> dict[str, Any]:
            key = _sanitize_slug(slug, fallback="general")
            entry = grouped.get(key)
            if entry is None:
                entry = {
                    "topic_slug": key,
                    "topic_title": str(title or key),
                    "sources": [],
                    "chunk_count": 0,
                    "delegation_count": 0,
                    "total_items": 0,
                    "keywords": [],
                    "preview": "",
                }
                grouped[key] = entry
            if source_kind not in entry["sources"]:
                entry["sources"].append(source_kind)
            return entry

        seen_chunk_ids: set[str] = set()

        # 1. Deep Vault structured metadata (`vault_chunk_meta`)
        if "vault_chunk_meta" in tables and "chunks" in tables:
            rows = cur.execute(
                """
                SELECT m.chunk_id, m.topic_slug, m.topic_title, m.keywords_json, c.title, c.content
                FROM vault_chunk_meta m
                JOIN chunks c ON c.chunk_id = m.chunk_id
                ORDER BY m.created_at DESC, m.chunk_id ASC
                """
            ).fetchall()
            for cid, slug, t_title, kw_j, c_title, content in rows:
                seen_chunk_ids.add(str(cid))
                entry = _ensure_bucket(str(slug), str(t_title or c_title), "ssd_deep_vault")
                entry["chunk_count"] += 1
                entry["total_items"] += 1
                for kw in _safe_json_list(kw_j):
                    kws = str(kw).strip()
                    if kws and kws not in entry["keywords"]:
                        entry["keywords"].append(kws)
                if not entry["preview"]:
                    entry["preview"] = str(content or c_title).replace("\n", " ")[:180]

        # 2. Verified delegations (`verified_delegations`)
        if "verified_delegations" in tables:
            d_rows = cur.execute(
                """
                SELECT id, query_text, distilled_answer, domain_tag
                FROM verified_delegations
                ORDER BY id DESC
                """
            ).fetchall()
            for _did, q_text, ans_text, d_tag in d_rows:
                slug = _sanitize_slug(str(d_tag or "general"), fallback="general")
                entry = _ensure_bucket(slug, str(d_tag or slug), "verified_delegation")
                entry["delegation_count"] += 1
                entry["total_items"] += 1
                if not entry["preview"]:
                    entry["preview"] = str(ans_text or q_text).replace("\n", " ")[:180]

        # 3. Remaining general chunks (excluding `verified_del_*` mirrors and already-counted vault chunks)
        if "chunks" in tables:
            c_rows = cur.execute(
                "SELECT chunk_id, title, content, tags_json FROM chunks ORDER BY rowid DESC"
            ).fetchall()
            for cid, title, content, tags_j in c_rows:
                cid_s = str(cid)
                if cid_s in seen_chunk_ids or cid_s.startswith("verified_del_"):
                    continue
                tags = _safe_json_list(tags_j)
                topic_tag = next(
                    (t[6:] for t in tags if isinstance(t, str) and t.startswith("topic:") and len(t) > 6),
                    "",
                )
                if not topic_tag:
                    plain_tags = [
                        t
                        for t in tags
                        if isinstance(t, str)
                        and ":" not in t
                        and t.lower() not in ("deep_vault", "verified_delegation", "general")
                    ]
                    topic_tag = plain_tags[0] if plain_tags else "general"
                entry = _ensure_bucket(topic_tag, str(title or topic_tag), "crystallized_chunk")
                entry["chunk_count"] += 1
                entry["total_items"] += 1
                for t in tags:
                    ts = str(t).strip()
                    if ts and ":" not in ts and ts not in entry["keywords"]:
                        entry["keywords"].append(ts)
                if not entry["preview"]:
                    entry["preview"] = str(content or title).replace("\n", " ")[:180]

        return sorted(grouped.values(), key=lambda x: (-int(x["total_items"]), str(x["topic_slug"])))
    finally:
        if should_close:
            db.close()


def promote_crystallized_to_aimod(
    overlay_target: SlimHybridDB | str | Path,
    *,
    topics: Sequence[str] | str = "*",
    out_mod_dir: str | Path,
    mod_id: str | None = None,
    display_name: str | None = None,
    override_mode: str = "blend",
    export_zip: bool = False,
    zip_out_path: str | Path | None = None,
    include_zip_base64: bool = False,
    skip_tainted_cjk: bool = False,
    min_l2_recall: float = 0.90,
    target_lang: str = "ja",
    install_shelf_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Promote selected topics from `99_user_crystallized` into a lint-verified standalone `.aimod`."""
    t0 = time.perf_counter()
    out_path = validate_safe_aimod_out_dir(out_mod_dir)

    if isinstance(topics, str):
        requested_raw = [t.strip() for t in re.split(r"[,;\s]+", topics) if t.strip()]
    else:
        requested_raw = [str(t).strip() for t in topics if str(t).strip()]
    select_all = (not requested_raw) or any(t in ("*", "all", "ALL") for t in requested_raw)
    requested_slugs = {_sanitize_slug(t) for t in requested_raw if t not in ("*", "all", "ALL")}
    requested_raw_lower = {t.lower() for t in requested_raw if t not in ("*", "all", "ALL")}

    db, should_close = _resolve_overlay_db_path(overlay_target)
    records: list[tuple[str, str, list[str]]] = []
    matched_topics: set[str] = set()
    keywords_all: list[str] = []

    try:
        cur = db.conn.cursor()
        tables = {
            r[0]
            for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        seen_chunk_ids: set[str] = set()

        # 1. Deep Vault chunks
        if "vault_chunk_meta" in tables and "chunks" in tables:
            v_rows = cur.execute(
                """
                SELECT m.chunk_id, m.topic_slug, m.topic_title, m.keywords_json, c.title, c.content
                FROM vault_chunk_meta m
                JOIN chunks c ON c.chunk_id = m.chunk_id
                ORDER BY m.chunk_id ASC
                """
            ).fetchall()
            for cid, slug, t_title, kw_j, c_title, content in v_rows:
                slug_norm = _sanitize_slug(str(slug))
                if select_all or slug_norm in requested_slugs or str(slug).lower() in requested_raw_lower:
                    seen_chunk_ids.add(str(cid))
                    matched_topics.add(slug_norm)
                    kws = [str(k).strip() for k in _safe_json_list(kw_j) if str(k).strip()]
                    records.append((str(c_title or t_title), str(content or ""), [slug_norm, *kws]))

        # 2. Verified delegations
        if "verified_delegations" in tables:
            d_rows = cur.execute(
                """
                SELECT id, query_text, distilled_answer, domain_tag
                FROM verified_delegations
                ORDER BY id ASC
                """
            ).fetchall()
            for did, q_text, ans_text, d_tag in d_rows:
                slug_norm = _sanitize_slug(str(d_tag or "general"), fallback="general")
                if select_all or slug_norm in requested_slugs or str(d_tag or "").lower() in requested_raw_lower:
                    matched_topics.add(slug_norm)
                    orig_q = str(q_text or "")
                    if "chunks" in tables:
                        mirror = cur.execute(
                            "SELECT title FROM chunks WHERE chunk_id = ?",
                            (f"verified_del_{did}",),
                        ).fetchone()
                        if mirror and mirror[0]:
                            orig_q = str(mirror[0])
                    body = f"Question: {orig_q}\n\nVerified Answer:\n{ans_text}"
                    records.append((orig_q[:120] or f"Delegation #{did}", body, [slug_norm]))

        # 3. General chunks
        if "chunks" in tables:
            c_rows = cur.execute(
                "SELECT chunk_id, title, content, tags_json FROM chunks ORDER BY rowid ASC"
            ).fetchall()
            for cid, title, content, tags_j in c_rows:
                cid_s = str(cid)
                if cid_s in seen_chunk_ids or cid_s.startswith("verified_del_"):
                    continue
                tags = _safe_json_list(tags_j)
                topic_tag = next(
                    (t[6:] for t in tags if isinstance(t, str) and t.startswith("topic:") and len(t) > 6),
                    "",
                )
                plain_tags = [
                    str(t).strip()
                    for t in tags
                    if isinstance(t, str)
                    and ":" not in t
                    and t.lower() not in ("deep_vault", "verified_delegation", "general")
                ]
                slug_norm = _sanitize_slug(topic_tag or (plain_tags[0] if plain_tags else "general"), fallback="general")
                tag_matches = any(
                    _sanitize_slug(t) in requested_slugs or t.lower() in requested_raw_lower
                    for t in [topic_tag, *plain_tags]
                    if t
                )
                if select_all or slug_norm in requested_slugs or tag_matches:
                    matched_topics.add(slug_norm)
                    records.append((str(title or cid_s), str(content or ""), [slug_norm, *plain_tags[:6]]))
    finally:
        if should_close:
            db.close()

    if not records:
        raise KeyError(f"No crystallized items matched topics={topics!r}")

    # 4. Re-scrub PII & enforce CJK Purity Gate
    scrubber = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")
    clean_sections: list[tuple[str, str]] = []
    skipped_cjk = 0
    pii_scrubbed_items = 0

    for raw_title, raw_body, kws in records:
        c_title = _scrub_strict_text(scrubber, raw_title)
        c_body = _scrub_strict_text(scrubber, raw_body)
        if c_title != raw_title or c_body != raw_body:
            pii_scrubbed_items += 1
        cjk_t = audit_cjk_purity(c_title, target_lang=target_lang)
        cjk_b = audit_cjk_purity(c_body, target_lang=target_lang)
        raw_hits = find_qwenese_chars(c_title) + find_qwenese_chars(c_body)
        if not cjk_t.clean or not cjk_b.clean or raw_hits:
            if skip_tainted_cjk:
                skipped_cjk += 1
                continue
            hits = (
                list(cjk_t.matched_chars)
                + list(cjk_t.matched_phrases)
                + list(cjk_b.matched_chars)
                + list(cjk_b.matched_phrases)
                + list(raw_hits)
            )
            raise ValueError(
                f"CJK purity gate rejected crystallized promotion (Simplified-CN detected: {', '.join(hits[:6])})"
            )
        clean_sections.append((c_title.strip() or "Crystallized Entry", c_body.strip()))
        for kw in kws:
            c_kw = _scrub_strict_text(scrubber, kw).strip()
            if c_kw and audit_cjk_purity(c_kw, target_lang=target_lang).clean and c_kw not in keywords_all:
                keywords_all.append(c_kw)

    if not clean_sections:
        raise ValueError("All matched crystallized entries were filtered out by CJK purity quarantine")

    topic_label = (
        sorted(matched_topics)[0]
        if len(matched_topics) == 1
        else f"bundle_{len(matched_topics)}_topics"
    )
    safe_slug = _sanitize_slug(topic_label, fallback="crystallized_pack")
    safe_mod_id = _sanitize_mod_id(mod_id or "", fallback=f"user.promoted.{safe_slug}")
    safe_display = _scrub_strict_text(
        scrubber,
        str(display_name or "").strip() or f"Promoted Knowledge Pack ({topic_label})",
    )
    if override_mode not in ("blend", "replace"):
        override_mode = "blend"

    # 5. Build in sibling staging directory -> run full 8-gate lint -> atomic publish
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = (out_path.parent / f".stage_{out_path.name}_{uuid.uuid4().hex[:8]}").resolve()
    try:
        with tempfile.TemporaryDirectory(prefix="ek_promote_") as td:
            md_lines = [f"# {safe_display}\n"]
            for idx, (sec_title, sec_body) in enumerate(clean_sections, start=1):
                md_lines.append(f"## {idx}. {sec_title}\n\n{sec_body}\n")
            md_path = Path(td) / f"{safe_slug}.md"
            md_path.write_text("\n".join(md_lines), encoding="utf-8")

            compile_rep = compile_aimod_fast(
                input_paths=[md_path],
                out_mod_dir=stage_dir,
                mod_id=safe_mod_id,
                display_name=safe_display,
                override_mode=override_mode,
                keywords=keywords_all[:16],
            )

        compile_rep_path = stage_dir / "compile_report.json"
        if compile_rep_path.is_file():
            rep_txt = _scrub_strict_text(scrubber, compile_rep_path.read_text(encoding="utf-8"))
            compile_rep_path.write_text(rep_txt, encoding="utf-8")

        docs_db = stage_dir / "memory" / "docs.db"
        if docs_db.is_file():
            conn = sqlite3.connect(str(docs_db))
            try:
                conn.execute("UPDATE chunks SET source_uri = ?", (f"crystallized://{safe_slug}",))
                conn.commit()
            finally:
                conn.close()
            _finalize_sqlite_delete_mode(docs_db)

        manifest_path = stage_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault("mod_kind", "knowledge")
        manifest.setdefault("permissions", {})["pure_data_only"] = True
        manifest["promotion_meta"] = {
            "promoted_from": "99_user_crystallized",
            "topics": sorted(matched_topics),
            "promoted_entries": len(clean_sections),
            "pii_scrubbed_entries": pii_scrubbed_items,
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        AimodLoader.verify_pure_data_safety(stage_dir)

        lint_report = lint_aimod(
            stage_dir,
            min_l2_recall=min_l2_recall,
            target_lang=target_lang,
        )
        if not lint_report["passed"]:
            failed_gates = [g["name"] for g in lint_report["gates"] if not g["passed"]]
            raise ValueError(
                f"Promoted cartridge failed 8-gate lint-mod quarantine (failed gates: {failed_gates}; "
                f"errors: {lint_report['errors'][:5]})"
            )

        atomic_publish_staged_dir(stage_dir, out_path)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    # Refresh target_name in lint_report to reflect published directory name
    lint_report["target_name"] = out_path.name

    # 6. Optional `.aimod.zip` packaging
    zip_info: dict[str, Any] | None = None
    if export_zip or zip_out_path is not None:
        zip_bytes, zip_sha = _build_aimod_zip_bytes(out_path)
        z_dst = (
            Path(zip_out_path).resolve()
            if zip_out_path is not None
            else out_path.with_name(f"{out_path.name}.zip")
        )
        z_dst.parent.mkdir(parents=True, exist_ok=True)
        z_dst.write_bytes(zip_bytes)
        zip_info = {
            "path": str(z_dst),
            "filename": z_dst.name,
            "size_bytes": len(zip_bytes),
            "sha256": zip_sha,
        }
        if include_zip_base64:
            zip_info["zip_base64"] = base64.b64encode(zip_bytes).decode("ascii")

    # 7. Optional shelf installation (atomic staged copy preserving readable parent NTFS ACLs)
    installed_shelf_path: str | None = None
    if install_shelf_dir is not None:
        shelf_root = Path(install_shelf_dir).resolve()
        shelf_root.mkdir(parents=True, exist_ok=True)
        dst_shelf = validate_safe_aimod_out_dir(shelf_root / out_path.name)
        if dst_shelf != out_path:
            shelf_stage = (shelf_root / f".stage_{dst_shelf.name}_{uuid.uuid4().hex[:8]}").resolve()
            try:
                shutil.copytree(out_path, shelf_stage)
                atomic_publish_staged_dir(shelf_stage, dst_shelf)
            finally:
                if shelf_stage.exists():
                    shutil.rmtree(shelf_stage, ignore_errors=True)
        installed_shelf_path = str(dst_shelf)

    return {
        "status": "ok",
        "mod_id": safe_mod_id,
        "display_name": safe_display,
        "topics": sorted(matched_topics),
        "promoted_entries": len(clean_sections),
        "skipped_cjk_entries": skipped_cjk,
        "pii_scrubbed_entries": pii_scrubbed_items,
        "out_dir": str(out_path),
        "installed_shelf_path": installed_shelf_path,
        "zip_package": zip_info,
        "compile_report": dict(compile_rep.__dict__),
        "lint_report": lint_report,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
