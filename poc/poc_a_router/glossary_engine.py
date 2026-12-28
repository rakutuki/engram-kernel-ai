"""Stage-17 Track 17-3: Zero-Training Dynamic Autonomous Glossary Engine (`/v1/glossary/*`).

Provides:
  - `< 0.5 ms` in-memory longest-match span scanning (case-insensitive ASCII boundary-aware +
    CJK substring matching) across scoped glossary entries (`global`, `game:*`, `project:*`, etc.).
  - Bidirectional automatic indexing for `direction="both"` entries so a single upsert such as
    `(source_term="Starlight Beacon", target_term="星明りの灯台", direction="both")` serves
    both EN->JA and JA->EN translations seamlessly.
  - Atomic Zero-PII JSON persistence (`runtime/dynamic_glossary.json` by default).
  - 1-click export of any scope into a pure-data `glossary_<scope>.aimod` cartridge via
    Layer-0 `compile_aimod_fast(..., override_mode="replace")` with zero `poc/ek_core/` edits.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ek_core.aimod_loader import AimodLoader
from ek_core.ek_compile_fast import compile_aimod_fast

VALID_GLOSSARY_DIRECTIONS: tuple[str, ...] = ("both", "en2ja", "ja2en")

_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:[\\/]Users[\\/][^\\/\s\"'<>|]+", re.IGNORECASE)
_SAFE_SCOPE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,63}$")
_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_ASCII_WORD_CHAR_RE = re.compile(r"[A-Za-z0-9_]")


def _contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def _validate_no_pii_text(value: str, field_name: str) -> None:
    if _PRIVATE_IP_RE.search(value):
        raise ValueError(f"Private LAN IP address is not allowed in glossary field '{field_name}'")
    if _WIN_USER_PATH_RE.search(value):
        raise ValueError(f"Local OS user path is not allowed in glossary field '{field_name}'")


def _normalize_scope(scope: str | None) -> str:
    s = str(scope or "global").strip()
    if not s:
        return "global"
    if not _SAFE_SCOPE_RE.match(s):
        raise ValueError(
            f"Invalid glossary scope {scope!r}; use 1-64 chars matching [A-Za-z0-9._:/-]"
        )
    return s


def _normalize_direction(direction: str | None) -> str:
    d = str(direction or "both").strip().lower()
    if d not in VALID_GLOSSARY_DIRECTIONS:
        raise ValueError(
            f"Invalid glossary direction {direction!r}; expected one of {list(VALID_GLOSSARY_DIRECTIONS)}"
        )
    return d


def _safe_scope_slug(scope: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(scope or "global").strip()).strip("_")
    return (cleaned[:40] or "global").lower()


def make_glossary_entry_id(scope: str, direction: str, source_term: str) -> str:
    return f"{scope.lower()}::{direction.lower()}::{source_term.strip().lower()}"


@dataclass(frozen=True)
class GlossaryEntry:
    entry_id: str
    source_term: str
    target_term: str
    direction: str = "both"
    scope: str = "global"
    priority: int = 100
    notes: str = ""
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GlossaryEntry":
        src = str(data.get("source_term") or "").strip()
        tgt = str(data.get("target_term") or "").strip()
        if not src or not tgt:
            raise ValueError("Both 'source_term' and 'target_term' must be non-empty")
        _validate_no_pii_text(src, "source_term")
        _validate_no_pii_text(tgt, "target_term")
        scope = _normalize_scope(data.get("scope"))
        direction = _normalize_direction(data.get("direction"))
        priority = int(data.get("priority", 100))
        notes = str(data.get("notes") or "").strip()
        if notes:
            _validate_no_pii_text(notes, "notes")
        entry_id = str(data.get("entry_id") or "").strip() or make_glossary_entry_id(scope, direction, src)
        updated_at = float(data.get("updated_at") or time.time())
        return cls(
            entry_id=entry_id,
            source_term=src,
            target_term=tgt,
            direction=direction,
            scope=scope,
            priority=priority,
            notes=notes,
            updated_at=updated_at,
        )


@dataclass(frozen=True)
class GlossaryMatch:
    entry_id: str
    matched_source: str
    target_term: str
    scope: str
    priority: int
    direction: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _CompiledRule:
    entry_id: str
    src_original: str
    src_lower: str
    target_term: str
    scope: str
    priority: int
    direction: str
    notes: str
    is_ascii_word: bool
    boundary_re: re.Pattern[str] | None


class DynamicGlossaryEngine:
    """Thread-safe zero-training runtime glossary with `< 0.5 ms` longest-match scanner."""

    def __init__(self, store_path: str | Path | None = None) -> None:
        self._lock = threading.RLock()
        self._store_path: Path | None = Path(store_path).resolve() if store_path is not None else None
        self._entries: dict[str, GlossaryEntry] = {}
        self._compiled_by_dir: dict[str, list[_CompiledRule]] = {"en2ja": [], "ja2en": []}
        self._dirty_index: bool = True
        if self._store_path is not None and self._store_path.is_file():
            self._load_from_disk_locked()

    @property
    def store_path(self) -> Path | None:
        return self._store_path

    def _load_from_disk_locked(self) -> None:
        assert self._store_path is not None
        try:
            raw = json.loads(self._store_path.read_text(encoding="utf-8"))
        except Exception:
            return
        rows = raw.get("entries", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
        self._entries.clear()
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            try:
                ent = GlossaryEntry.from_dict(row)
                self._entries[ent.entry_id] = ent
            except Exception:
                continue
        self._dirty_index = True

    def _save_to_disk_locked(self) -> None:
        if self._store_path is None:
            return
        self._store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "updated_at": round(time.time(), 3),
            "entries": [e.to_dict() for e in self._sorted_entries_locked()],
        }
        raw = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        if _PRIVATE_IP_RE.search(raw) or _WIN_USER_PATH_RE.search(raw):
            raise ValueError("Refusing to persist glossary containing private IP or OS user path")
        tmp = self._store_path.parent / f".{self._store_path.name}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            tmp.write_text(raw, encoding="utf-8")
            os.replace(tmp, self._store_path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    def _sorted_entries_locked(self) -> list[GlossaryEntry]:
        return sorted(
            self._entries.values(),
            key=lambda e: (-e.priority, -len(e.source_term), e.scope.lower(), e.source_term.lower()),
        )

    @staticmethod
    def _compile_rule(
        entry: GlossaryEntry,
        src_text: str,
        tgt_text: str,
        eff_dir: str,
    ) -> _CompiledRule:
        s_clean = src_text.strip()
        is_cjk = _contains_cjk(s_clean)
        starts_word = bool(s_clean and _ASCII_WORD_CHAR_RE.match(s_clean[0]))
        ends_word = bool(s_clean and _ASCII_WORD_CHAR_RE.match(s_clean[-1]))
        is_ascii_word = (not is_cjk) and (starts_word or ends_word)
        bre: re.Pattern[str] | None = None
        if is_ascii_word:
            pat = re.escape(s_clean)
            if starts_word:
                pat = r"(?<![A-Za-z0-9_])" + pat
            if ends_word:
                # Allow simple English plural suffix ('s'/'es') for multi-word or >=5-char ASCII terms
                if eff_dir in ("en2ja", "both") and (len(s_clean) >= 5 or " " in s_clean) and not s_clean.lower().endswith("s"):
                    pat = pat + r"(?:es|s)?"
                pat = pat + r"(?![A-Za-z0-9_])"
            bre = re.compile(pat, re.IGNORECASE)
        return _CompiledRule(
            entry_id=entry.entry_id,
            src_original=s_clean,
            src_lower=s_clean.lower(),
            target_term=tgt_text.strip(),
            scope=entry.scope,
            priority=entry.priority,
            direction=eff_dir,
            notes=entry.notes,
            is_ascii_word=is_ascii_word,
            boundary_re=bre,
        )

    def _rebuild_index_locked(self) -> None:
        by_dir: dict[str, list[_CompiledRule]] = {"en2ja": [], "ja2en": []}
        for ent in self._entries.values():
            if ent.direction == "en2ja":
                by_dir["en2ja"].append(self._compile_rule(ent, ent.source_term, ent.target_term, "en2ja"))
            elif ent.direction == "ja2en":
                by_dir["ja2en"].append(self._compile_rule(ent, ent.source_term, ent.target_term, "ja2en"))
            else:
                # direction == "both": support forward AND reverse lookup cleanly
                src_cjk = _contains_cjk(ent.source_term)
                tgt_cjk = _contains_cjk(ent.target_term)
                if src_cjk and not tgt_cjk:
                    by_dir["ja2en"].append(self._compile_rule(ent, ent.source_term, ent.target_term, "both"))
                    by_dir["en2ja"].append(self._compile_rule(ent, ent.target_term, ent.source_term, "both"))
                elif tgt_cjk and not src_cjk:
                    by_dir["en2ja"].append(self._compile_rule(ent, ent.source_term, ent.target_term, "both"))
                    by_dir["ja2en"].append(self._compile_rule(ent, ent.target_term, ent.source_term, "both"))
                else:
                    # Both same script (e.g. technical acronym / proper noun): index forward for both
                    by_dir["en2ja"].append(self._compile_rule(ent, ent.source_term, ent.target_term, "both"))
                    by_dir["ja2en"].append(self._compile_rule(ent, ent.source_term, ent.target_term, "both"))
                    if ent.target_term.lower() != ent.source_term.lower():
                        by_dir["ja2en"].append(self._compile_rule(ent, ent.target_term, ent.source_term, "both"))

        for d_key in ("en2ja", "ja2en"):
            # Longest-match first, then highest priority
            by_dir[d_key].sort(key=lambda r: (-len(r.src_original), -r.priority, r.src_lower))
        self._compiled_by_dir = by_dir
        self._dirty_index = False

    def list_entries(self, *, scope: str | None = None) -> dict[str, Any]:
        with self._lock:
            all_ents = self._sorted_entries_locked()
            scopes = sorted({e.scope for e in all_ents})
            if scope is not None and str(scope).strip() and str(scope).strip() != "*":
                norm_sc = _normalize_scope(scope)
                filtered = [e for e in all_ents if e.scope == norm_sc]
            else:
                filtered = all_ents
            return {
                "status": "ok",
                "total_count": len(all_ents),
                "filtered_count": len(filtered),
                "scopes": scopes,
                "entries": [e.to_dict() for e in filtered],
            }

    def upsert_entries(self, items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not items:
            raise ValueError("Provide at least one glossary entry to upsert")
        t0 = time.perf_counter()
        parsed: list[GlossaryEntry] = []
        now = round(time.time(), 3)
        for raw in items:
            if not isinstance(raw, Mapping):
                raise ValueError("Each glossary item must be a JSON object")
            d = dict(raw)
            d["updated_at"] = now
            parsed.append(GlossaryEntry.from_dict(d))

        with self._lock:
            upserted_ids: list[str] = []
            for ent in parsed:
                self._entries[ent.entry_id] = ent
                upserted_ids.append(ent.entry_id)
            self._dirty_index = True
            self._rebuild_index_locked()
            self._save_to_disk_locked()
            total = len(self._entries)
            scopes = sorted({e.scope for e in self._entries.values()})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "ok",
            "upserted_count": len(upserted_ids),
            "upserted_ids": upserted_ids,
            "total_count": total,
            "scopes": scopes,
            "elapsed_ms": round(elapsed_ms, 3),
        }

    def delete_entries(
        self,
        *,
        entry_id: str | None = None,
        source_term: str | None = None,
        scope: str | None = None,
        clear_scope: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        with self._lock:
            removed_ids: list[str] = []
            if entry_id and str(entry_id).strip():
                eid = str(entry_id).strip()
                if eid in self._entries:
                    self._entries.pop(eid)
                    removed_ids.append(eid)
            elif clear_scope and scope and str(scope).strip():
                norm_sc = _normalize_scope(scope)
                for eid in [k for k, v in self._entries.items() if v.scope == norm_sc]:
                    self._entries.pop(eid)
                    removed_ids.append(eid)
            elif source_term and str(source_term).strip():
                src_low = str(source_term).strip().lower()
                norm_sc = _normalize_scope(scope) if (scope and str(scope).strip()) else None
                for eid in [
                    k
                    for k, v in self._entries.items()
                    if v.source_term.lower() == src_low and (norm_sc is None or v.scope == norm_sc)
                ]:
                    self._entries.pop(eid)
                    removed_ids.append(eid)
            else:
                raise ValueError("Provide 'entry_id', 'source_term', or ('scope' + clear_scope=true)")

            if removed_ids:
                self._dirty_index = True
                self._rebuild_index_locked()
                self._save_to_disk_locked()
            total = len(self._entries)
            scopes = sorted({e.scope for e in self._entries.values()})
        return {
            "status": "ok",
            "deleted_count": len(removed_ids),
            "deleted_ids": removed_ids,
            "total_count": total,
            "scopes": scopes,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def match_text(
        self,
        text: str,
        *,
        direction: str = "en2ja",
        scopes: Sequence[str] | None = None,
        max_matches: int = 16,
    ) -> tuple[list[GlossaryMatch], float]:
        """Scan `text` in `< 0.5 ms` using longest-match + ASCII boundary / CJK substring rules."""
        t0 = time.perf_counter()
        if not text or not text.strip():
            return [], 0.0
        eff_dir = "ja2en" if str(direction).lower() == "ja2en" else "en2ja"
        allowed_scopes: set[str] | None = None
        if scopes is not None:
            cleaned = [str(s).strip() for s in scopes if str(s).strip()]
            if cleaned and "*" not in cleaned:
                allowed_scopes = set(cleaned)

        text_low = text.lower()
        hits: list[GlossaryMatch] = []
        claimed_spans: list[tuple[int, int]] = []
        seen_src: set[str] = set()

        with self._lock:
            if self._dirty_index:
                self._rebuild_index_locked()
            rules = self._compiled_by_dir.get(eff_dir, ())

            for rule in rules:
                if allowed_scopes is not None and rule.scope not in allowed_scopes:
                    continue
                if rule.src_lower in seen_src:
                    continue
                # Fast O(n) substring reject before regex boundary verification
                pos = text_low.find(rule.src_lower)
                if pos < 0:
                    continue

                matched_span: tuple[int, int] | None = None
                if rule.boundary_re is not None:
                    for m in rule.boundary_re.finditer(text):
                        sp = (m.start(), m.end())
                        if not any(sp[0] < c_end and c_start < sp[1] for c_start, c_end in claimed_spans):
                            matched_span = sp
                            break
                else:
                    # CJK / symbol substring scan checking non-overlap with longer claimed spans
                    search_from = pos
                    slen = len(rule.src_lower)
                    while search_from >= 0:
                        sp = (search_from, search_from + slen)
                        if not any(sp[0] < c_end and c_start < sp[1] for c_start, c_end in claimed_spans):
                            matched_span = sp
                            break
                        search_from = text_low.find(rule.src_lower, search_from + 1)

                if matched_span is None:
                    continue
                claimed_spans.append(matched_span)
                seen_src.add(rule.src_lower)
                hits.append(
                    GlossaryMatch(
                        entry_id=rule.entry_id,
                        matched_source=rule.src_original,
                        target_term=rule.target_term,
                        scope=rule.scope,
                        priority=rule.priority,
                        direction=rule.direction,
                        notes=rule.notes,
                    )
                )
                if len(hits) >= max_matches:
                    break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return hits, round(elapsed_ms, 4)

    def export_scope_to_aimod(
        self,
        *,
        scope: str = "global",
        out_dir: str | Path,
        mod_id: str | None = None,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        """Compile a glossary scope into a standalone pure-data `glossary_<scope>.aimod` cartridge."""
        t0 = time.perf_counter()
        raw_sc = str(scope or "global").strip() or "global"
        slug = "all" if raw_sc == "*" else _safe_scope_slug(raw_sc)
        with self._lock:
            all_ents = self._sorted_entries_locked()
            if raw_sc == "*":
                selected = all_ents
            else:
                norm_sc = _normalize_scope(raw_sc)
                selected = [e for e in all_ents if e.scope == norm_sc]
        if not selected:
            raise ValueError(f"No glossary entries found for scope {raw_sc!r}")

        safe_mod_id = str(mod_id or f"user.glossary.{slug}").strip()
        safe_display = str(display_name or f"Dynamic Glossary ({raw_sc})").strip()
        out_path = Path(out_dir).resolve()

        md_lines = [
            f"# Dynamic Translation Glossary ({raw_sc})",
            "",
            "以下の対訳表は `[GLOSSARY_STRICT]` として厳格に適用される用語集です。",
            "",
            "| Source Term | Target Term | Direction | Priority | Notes |",
            "| :--- | :--- | :---: | :---: | :--- |",
        ]
        for ent in selected:
            notes_esc = ent.notes.replace("|", "/")
            md_lines.append(
                f"| {ent.source_term} | {ent.target_term} | {ent.direction} | {ent.priority} | {notes_esc} |"
            )
        md_lines.append("")
        md_lines.append("## Strict Term Directives")
        for ent in selected:
            md_lines.append(f"- GLOSSARY_STRICT: {ent.source_term} -> {ent.target_term} ({ent.direction})")

        md_text = "\n".join(md_lines) + "\n"
        _validate_no_pii_text(md_text, "exported_glossary_markdown")

        # Write temporary source markdown inside workspace cache (never %TEMP% Move-Item!)
        poc_root = Path(__file__).resolve().parents[1]
        tmp_src_root = poc_root / ".cache" / "glossary_export_tmp" / uuid.uuid4().hex
        tmp_src_root.mkdir(parents=True, exist_ok=True)
        try:
            src_md = tmp_src_root / f"glossary_{slug}.md"
            src_md.write_text(md_text, encoding="utf-8")
            rep = compile_aimod_fast(
                input_paths=[src_md],
                out_mod_dir=out_path,
                mod_id=safe_mod_id,
                display_name=safe_display,
                override_mode="replace",
            )
            AimodLoader.verify_pure_data_safety(out_path)
        finally:
            import shutil

            shutil.rmtree(tmp_src_root, ignore_errors=True)

        return {
            "status": "ok",
            "scope": raw_sc,
            "entry_count": len(selected),
            "mod_id": safe_mod_id,
            "display_name": safe_display,
            "override_mode": "replace",
            "out_path": str(out_path),
            "folder_name": out_path.name,
            "pure_data_verified": True,
            "compile_report": dict(rep.__dict__),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
