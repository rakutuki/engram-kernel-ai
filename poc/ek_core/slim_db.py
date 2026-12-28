"""L2 Slim Hybrid Search & Verified Delegation Cache in a Single SQLite File (.db).

Implements 01_MEMORY_AND_ENGRAM_SPEC.md §4 and 04_agent_routing §5 Stage 1:
- Zero external database daemon or heavy GraphRAG engine
- FTS5 trigram/unicode61 BM25 lexical search (supports CJK + code symbols)
- 256d INT8 quantized vector scan + Reciprocal Rank Fusion (RRF)
- verified_delegations table for 2-stage Knowledge Return
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .egm_mmap import D_ENGRAM, quantize_int8_slot

VEC_STRUCT = struct.Struct("<e256b")  # 2B fp16 scale + 256B int8 = 258 bytes


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    title: str
    content: str
    source_uri: str
    tags: list[str]
    related_ids: list[str]
    rrf_score: float


def pack_vec256_int8(vec: Sequence[float]) -> bytes:
    scale, q = quantize_int8_slot(vec)
    return VEC_STRUCT.pack(scale, *q)


def dot_vec256_int8(blob_a: bytes, blob_b: bytes) -> float:
    ua = VEC_STRUCT.unpack(blob_a)
    ub = VEC_STRUCT.unpack(blob_b)
    scale = float(ua[0]) * float(ub[0])
    if scale <= 0.0:
        return 0.0
    qa = ua[1:]
    qb = ub[1:]
    acc = 0
    for i in range(D_ENGRAM):
        acc += qa[i] * qb[i]
    return acc * scale


class SlimHybridDB:
    """Single-file SQLite hybrid knowledge pack (.db)."""

    def __init__(
        self,
        db_path: str | Path,
        readonly: bool = False,
        priority_boost: float = 1.0,
        *,
        mod_id: str = "",
        override_mode: str = "blend",
    ) -> None:
        self.db_path = Path(db_path)
        self.readonly = readonly
        self.priority_boost = float(priority_boost)
        self.mod_id = str(mod_id)
        self.override_mode = str(override_mode) if str(override_mode) in ("blend", "replace") else "blend"

        if readonly:
            uri = f"file:{self.db_path.as_posix()}?mode=ro"
            self.conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
            self._init_schema()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                chunk_id TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                source_uri TEXT NOT NULL DEFAULT '',
                tags_json TEXT NOT NULL DEFAULT '[]',
                related_ids_json TEXT NOT NULL DEFAULT '[]',
                vec256_blob BLOB
            );
            """
        )
        try:
            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    title, content, tags_text,
                    content='',
                    tokenize='trigram'
                );
                """
            )
            self._fts_mode = "trigram"
        except sqlite3.OperationalError:
            cur.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    title, content, tags_text,
                    content='',
                    tokenize='unicode61'
                );
                """
            )
            self._fts_mode = "unicode61"

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS verified_delegations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query_text TEXT NOT NULL,
                distilled_answer TEXT NOT NULL,
                worker_agent_id TEXT NOT NULL,
                domain_tag TEXT NOT NULL DEFAULT '',
                reuse_count INTEGER NOT NULL DEFAULT 1,
                vec256_blob BLOB,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        self.conn.commit()

    def upsert_chunk(
        self,
        chunk_id: str,
        title: str,
        content: str,
        source_uri: str = "",
        tags: Sequence[str] = (),
        related_ids: Sequence[str] = (),
        vec_256: Sequence[float] | None = None,
    ) -> None:
        if self.readonly:
            raise PermissionError("Cannot write to readonly SlimHybridDB")
        blob = pack_vec256_int8(vec_256) if vec_256 is not None else None
        tags_list = list(tags)
        rel_list = list(related_ids)

        cur = self.conn.cursor()
        existing = cur.execute(
            "SELECT rowid, title, content, tags_json FROM chunks WHERE chunk_id = ?",
            (chunk_id,),
        ).fetchone()
        if existing is not None:
            rowid, old_title, old_content, old_tags_json = existing
            old_tags_text = " ".join(json.loads(old_tags_json)) if old_tags_json else ""
            # Contentless FTS5 (`content=''`) requires the special 'delete' command with prior values
            cur.execute(
                "INSERT INTO chunks_fts(chunks_fts, rowid, title, content, tags_text) VALUES('delete', ?, ?, ?, ?)",
                (rowid, old_title, old_content, old_tags_text),
            )
            cur.execute(
                """
                UPDATE chunks
                SET title=?, content=?, source_uri=?, tags_json=?, related_ids_json=?, vec256_blob=?
                WHERE rowid=?
                """,
                (title, content, source_uri, json.dumps(tags_list), json.dumps(rel_list), blob, rowid),
            )
        else:
            cur.execute(
                """
                INSERT INTO chunks (chunk_id, title, content, source_uri, tags_json, related_ids_json, vec256_blob)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (chunk_id, title, content, source_uri, json.dumps(tags_list), json.dumps(rel_list), blob),
            )
            rowid = cur.lastrowid

        cur.execute(
            "INSERT INTO chunks_fts (rowid, title, content, tags_text) VALUES (?, ?, ?, ?)",
            (rowid, title, content, " ".join(tags_list)),
        )
        self.conn.commit()

    def record_verified_delegation(
        self,
        query_text: str,
        distilled_answer: str,
        worker_agent_id: str,
        domain_tag: str = "",
        vec_256: Sequence[float] | None = None,
        original_query: str | None = None,
    ) -> None:
        if self.readonly:
            raise PermissionError("Cannot write to readonly SlimHybridDB")
        norm_q = " ".join(query_text.strip().lower().split())
        existing = self.conn.execute(
            "SELECT id, reuse_count FROM verified_delegations WHERE lower(trim(query_text)) = ?",
            (norm_q,),
        ).fetchone()
        if existing is not None:
            row_id = int(existing[0])
            self.conn.execute(
                "UPDATE verified_delegations SET distilled_answer=?, worker_agent_id=?, reuse_count=reuse_count+1 WHERE id=?",
                (distilled_answer, worker_agent_id, row_id),
            )
            self.conn.commit()
        else:
            blob = pack_vec256_int8(vec_256) if vec_256 is not None else None
            cur = self.conn.execute(
                """
                INSERT INTO verified_delegations (query_text, distilled_answer, worker_agent_id, domain_tag, vec256_blob)
                VALUES (?, ?, ?, ?, ?)
                """,
                (norm_q, distilled_answer, worker_agent_id, domain_tag, blob),
            )
            row_id = int(cur.lastrowid)
            self.conn.commit()

        # Preserve user's original query symbols alongside core's summarized delegation_goal so both
        # offline paraphrased SEARCH_L2 and standalone .aimod L1 .egm anchor compilation retain identifiers.
        orig = (original_query or "").strip()
        goal_clean = query_text.strip()
        if orig and orig.lower() not in norm_q:
            rich_q = orig if goal_clean.lower() in orig.lower() else f"{orig} ({goal_clean})"
        else:
            rich_q = goal_clean

        tag_label = domain_tag.strip() or "general"
        self.upsert_chunk(
            chunk_id=f"verified_del_{row_id}",
            title=f"Crystallized [{tag_label}]: {rich_q[:140]}",
            content=f"質問: {rich_q}\n検証済み知見: {distilled_answer.strip()}",
            source_uri=f"verified://{worker_agent_id}",
            tags=["verified_delegation", tag_label],
            vec_256=vec_256,
        )

    def find_verified_delegation(
        self,
        query_text: str,
        query_vec_256: Sequence[float] | None = None,
        min_vec_sim: float = 0.88,
    ) -> tuple[str, str, int] | None:
        """Recall a previously verified external delegation (answer, worker_id, reuse_count)."""
        norm_q = " ".join(query_text.strip().lower().split())
        cur = self.conn.cursor()
        exact = cur.execute(
            "SELECT id, distilled_answer, worker_agent_id, reuse_count FROM verified_delegations WHERE query_text = ?",
            (norm_q,),
        ).fetchone()
        if exact is not None:
            if not self.readonly:
                cur.execute("UPDATE verified_delegations SET reuse_count = reuse_count + 1 WHERE id = ?", (exact[0],))
                self.conn.commit()
            return exact[1], exact[2], int(exact[3]) + (0 if self.readonly else 1)

        if query_vec_256 is not None:
            q_blob = pack_vec256_int8(query_vec_256)
            rows = cur.execute(
                "SELECT id, distilled_answer, worker_agent_id, reuse_count, vec256_blob "
                "FROM verified_delegations WHERE vec256_blob IS NOT NULL"
            ).fetchall()
            best_row = None
            best_sim = min_vec_sim
            for row in rows:
                sim = dot_vec256_int8(q_blob, row[4])
                if sim >= best_sim:
                    best_sim = sim
                    best_row = row
            if best_row is not None:
                if not self.readonly:
                    cur.execute(
                        "UPDATE verified_delegations SET reuse_count = reuse_count + 1 WHERE id = ?",
                        (best_row[0],),
                    )
                    self.conn.commit()
                return best_row[1], best_row[2], int(best_row[3]) + (0 if self.readonly else 1)
        return None

    def has_chunks(self) -> bool:
        return self.conn.execute("SELECT 1 FROM chunks LIMIT 1").fetchone() is not None

    _STOP_SHORT_CJK = frozenset({
        "これ", "それ", "あれ", "何で", "どの", "この", "その", "ため", "こと", "もの",
        "よう", "から", "まで", "について", "教え", "くだ", "さい", "挙げ", "すべ", "それぞ",
        "第何", "何層", "元数",
    })

    _PROHIBITION_QUERY_CUES: tuple[str, ...] = (
        "禁止", "不可", "ブロック", "拒否", "許されない", "許可されない", "排除", "廃止",
        "混入", "prohibited", "forbidden", "blocked", "disallowed", "denied", "not allowed",
        "disallow", "reject", "ban",
    )
    _PROHIBITION_DOC_CUES: tuple[str, ...] = (
        "完全禁止", "禁止", "不可", "ブロック", "拒否", "排除", "廃止", "許されない",
        "許可しない", "forbidden", "prohibited", "blocked", "disallowed", "rejected",
        "denied", "must not", "never",
    )
    _PROHIBITION_STRONG_CUES: tuple[str, ...] = (
        "完全禁止", "禁止", "拒否", "ブロック", "forbidden", "prohibited", "blocked",
        "disallowed", "denied", "rejected",
    )
    _PROHIBITION_TITLE_CUES: tuple[str, ...] = (
        "削った", "禁止", "排除", "制限", "拒否", "ブロック", "セキュリティ",
        "security", "forbidden", "prohibited", "blocked", "denied", "restriction",
    )
    _CLAUSE_SPLIT_RE = re.compile(r"[\n。、;|]+")
    _ENUM_ITEM_RE = re.compile(r"(?:`[^`]{1,40}`|\.[A-Za-z0-9]{2,6}\b|[A-Z][A-Z0-9_]{3,}\b)")

    @classmethod
    def is_prohibition_query(cls, query_text: str) -> bool:
        q_low = (query_text or "").lower()
        return any(cue in q_low for cue in cls._PROHIBITION_QUERY_CUES)

    @classmethod
    def prohibition_evidence_multiplier(cls, title: str, content: str) -> float:
        """Generic boost for chunks that explicitly state prohibition/rejection rules & concrete items.

        Avoids hardcoding domain-specific strings: inspects individual clauses for co-occurrence of
        prohibition markers and concrete enumerated/code-formatted items so explicit rule clauses
        outrank general overview paragraphs that merely list allowed items.
        """
        best_clause_mult = 1.0
        for clause in cls._CLAUSE_SPLIT_RE.split(content or ""):
            c_low = clause.lower()
            if not any(cue in c_low for cue in cls._PROHIBITION_DOC_CUES):
                continue
            items = cls._ENUM_ITEM_RE.findall(clause)
            has_slash_enum = (" / " in clause) or bool(re.search(r"[`A-Za-z0-9]\s*/\s*[`A-Za-z0-9]", clause))
            is_strong = any(cue in c_low for cue in cls._PROHIBITION_STRONG_CUES)
            if len(items) >= 2 or (len(items) >= 1 and has_slash_enum):
                cand = 1.60 if is_strong else 1.40
            elif len(items) == 1:
                cand = 1.25 if is_strong else 1.12
            elif has_slash_enum and is_strong:
                cand = 1.22
            else:
                cand = 1.0
            if cand > best_clause_mult:
                best_clause_mult = cand

        if best_clause_mult > 1.0:
            t_low = (title or "").lower()
            if any(tc in t_low for tc in cls._PROHIBITION_TITLE_CUES):
                best_clause_mult += 0.12
        return best_clause_mult

    @staticmethod
    def extract_fts_query_terms(query_text: str) -> tuple[list[str], list[str]]:
        """Strip backticks/quotes/punctuation and return (all_3plus_terms, specific_code_symbols).

        Separates Kanji and Katakana spans (so '純粋データ分離' does not glue into an unmatchable
        7-char trigram phrase) and splits snake_case sub-tokens (e.g. 'SLOT_SIZE' -> 'slot').
        """
        if not query_text:
            return [], []

        raw_ascii = re.findall(r"[A-Za-z0-9_][A-Za-z0-9_.\-]{2,}", query_text)
        ascii_terms: list[str] = []
        sub_ascii_terms: list[str] = []
        specific_symbols: list[str] = []
        seen: set[str] = set()
        for raw in raw_ascii:
            t = raw.strip(".-")
            if len(t) < 3 or t.lower() in seen:
                continue
            seen.add(t.lower())
            ascii_terms.append(t)
            is_camel_case = any(c.isupper() for c in t[1:]) and any(c.islower() for c in t)
            has_digit_and_alpha = any(c.isdigit() for c in t) and any(c.isalpha() for c in t)
            is_allcaps_const = t.isupper() and len(t) >= 3
            if "_" in t or is_camel_case or has_digit_and_alpha or is_allcaps_const:
                specific_symbols.append(t)
            if "." in t and not re.search(r"\d\.\d", t):
                # Expand qualified `ClassName.MethodName` (never splitting version/decimal tokens like `EK-1.5B`)
                for dot_part in t.split("."):
                    dp = dot_part.strip("-")
                    dpl = dp.lower()
                    if (
                        len(dp) >= 3
                        and dp[0].isalpha()
                        and dpl not in seen
                        and dpl not in ("com", "org", "net", "txt", "json", "md", "py", "cs")
                    ):
                        seen.add(dpl)
                        sub_ascii_terms.append(dp)
                        dp_camel = any(c.isupper() for c in dp[1:]) and any(c.islower() for c in dp)
                        dp_digit = any(c.isdigit() for c in dp) and any(c.isalpha() for c in dp)
                        dp_caps = dp.isupper() and len(dp) >= 3
                        if "_" in dp or dp_camel or dp_digit or dp_caps:
                            specific_symbols.append(dp)
            if "_" in t:
                for part in t.split("_"):
                    pl = part.strip(".-").lower()
                    if len(pl) >= 3 and pl not in seen and pl not in ("size", "type", "mode", "name", "info", "data"):
                        seen.add(pl)
                        sub_ascii_terms.append(part.strip(".-"))

        specific_symbols.sort(key=lambda s: ("_" in s, len(s)), reverse=True)

        # Extract Katakana (>= 3 chars, excluding middle-dot '・' \u30FB) and Kanji (>= 3 chars) SEPARATELY
        cjk_terms: list[str] = []
        for pattern in (r"[\u30A0-\u30FA\u30FC-\u30FF]{3,}", r"[\u4E00-\u9FFF]{3,}"):
            for span in re.findall(pattern, query_text):
                if span not in seen:
                    seen.add(span)
                    cjk_terms.append(span)

        ordered = (
            list(specific_symbols)
            + [t for t in ascii_terms if t not in specific_symbols]
            + sub_ascii_terms
            + cjk_terms
        )
        return ordered, specific_symbols

    @classmethod
    def _extract_short_cjk_compounds(cls, query_text: str, include_decomposed: bool = False) -> list[str]:
        """Extract 2-char Kanji/Katakana technical compounds (optionally decomposing 3+ Kanji compounds)."""
        if not query_text:
            return []
        out: list[str] = []
        seen: set[str] = set()
        for pattern in (r"[\u4E00-\u9FFF]{2,}", r"[\u30A0-\u30FA\u30FC-\u30FF]{2,}"):
            for span in re.findall(pattern, query_text):
                if len(span) == 2:
                    if span not in cls._STOP_SHORT_CJK and span not in seen:
                        seen.add(span)
                        out.append(span)
                elif include_decomposed and len(span) == 3 and pattern.startswith(r"[\u4E00") and span[-1] in "数時率値":
                    stem = span[:2]
                    if stem not in cls._STOP_SHORT_CJK and stem not in seen:
                        seen.add(stem)
                        out.append(stem)
                elif include_decomposed and len(span) >= 4 and pattern.startswith(r"[\u4E00"):
                    for i in range(0, len(span) - 1, 2):
                        sub = span[i : i + 2]
                        if len(sub) == 2 and sub not in cls._STOP_SHORT_CJK and sub not in seen:
                            seen.add(sub)
                            out.append(sub)
        return out

    def search_hybrid(
        self,
        query_text: str,
        query_vec_256: Sequence[float] | None = None,
        top_k: int = 6,
        rrf_k: int = 60,
    ) -> list[SearchHit]:
        cur = self.conn.cursor()
        rrf_scores: dict[int, float] = {}

        clean_terms, specific_symbols = self.extract_fts_query_terms(query_text)
        short_cjk = self._extract_short_cjk_compounds(query_text)

        # 1a. Dedicated exact-symbol boost so specific API/constant names always outrank shared project names
        for sym in specific_symbols[:4]:
            try:
                sym_rows = cur.execute(
                    "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 10",
                    (f'"{sym}"',),
                ).fetchall()
                for rank_idx, (rid,) in enumerate(sym_rows):
                    rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 1.85 / (rrf_k + rank_idx + 1)
            except sqlite3.OperationalError:
                pass

        # 1b. IDF-weighted per-term FTS5 RRF so rare discriminative terms ('拡張子', 'slot') outrank ubiquitous 'aimod'
        for term in clean_terms[:10]:
            try:
                t_rows = cur.execute(
                    "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT 25",
                    (f'"{term}"',),
                ).fetchall()
                if t_rows:
                    idf_w = 1.45 / math.log2(2.0 + len(t_rows))
                    for rank_idx, (rid,) in enumerate(t_rows):
                        rrf_scores[rid] = rrf_scores.get(rid, 0.0) + idf_w / (rrf_k + rank_idx + 1)
            except sqlite3.OperationalError:
                pass

        # 1c. 2-char Kanji/Katakana compound match (e.g. '禁止', '最大', '切替') via indexed/fast LIKE
        for sc in short_cjk[:8]:
            kw = f"%{sc}%"
            s_rows = cur.execute(
                "SELECT rowid FROM chunks WHERE title LIKE ? OR content LIKE ? LIMIT 20",
                (kw, kw),
            ).fetchall()
            if s_rows:
                idf_w = 1.25 / math.log2(2.0 + len(s_rows))
                for rank_idx, (rid,) in enumerate(s_rows):
                    rrf_scores[rid] = rrf_scores.get(rid, 0.0) + idf_w / (rrf_k + rank_idx + 1)

        if not rrf_scores and query_text.strip():
            sanitized_kw = re.sub(r"[`'\"()（）「」『』。、？！?!]", " ", query_text).strip()
            for part in [sanitized_kw, *(clean_terms[:3])]:
                if not part:
                    continue
                kw = f"%{part}%"
                rows = cur.execute(
                    "SELECT rowid FROM chunks WHERE title LIKE ? OR content LIKE ? LIMIT 15",
                    (kw, kw),
                ).fetchall()
                for rank_idx, (rid,) in enumerate(rows):
                    rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 0.8 / (rrf_k + rank_idx + 1)
                if rrf_scores:
                    break

        if query_vec_256 is not None:
            q_blob = pack_vec256_int8(query_vec_256)
            vec_rows = cur.execute(
                "SELECT rowid, vec256_blob FROM chunks WHERE vec256_blob IS NOT NULL"
            ).fetchall()
            scored = [(dot_vec256_int8(q_blob, b), rid) for rid, b in vec_rows]
            scored.sort(key=lambda x: x[0], reverse=True)
            for rank_idx, (sim, rid) in enumerate(scored[:20]):
                if sim > 0.0:
                    rrf_scores[rid] = rrf_scores.get(rid, 0.0) + 0.9 / (rrf_k + rank_idx + 1)

        if not rrf_scores:
            return []

        # 2. Structural spec-table / code-definition & prohibition-clause reranking
        q_low = query_text.lower()
        wants_spec_detail = any(
            k in q_low
            for k in ("size", "byte", "magic", "slot", "拡張子", "禁止", "メソッド", "一覧", "構造", "フォーマット", "サイズ")
        )
        wants_prohibition = self.is_prohibition_query(query_text)
        # Technical ASCII terms for generic definition-heading matching (bold item / section title)
        def_terms = [t.lower() for t in clean_terms if t.isascii() and len(t) >= 3][:4]
        bold_item_re = re.compile(r"\*\*([^*]{2,90})\*\*")
        top_candidates = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[: max(top_k * 4, 24)]
        cand_rows: list[tuple[float, tuple]] = []
        for rid, base_score in top_candidates:
            row = cur.execute(
                "SELECT chunk_id, title, content, source_uri, tags_json, related_ids_json FROM chunks WHERE rowid=?",
                (rid,),
            ).fetchone()
            if row is None:
                continue
            adj_score = base_score
            title_txt, body = row[1], row[2]
            if wants_spec_detail:
                has_table_or_code = ("| :" in body) or ("| ---" in body) or ("```" in body)
                if has_table_or_code:
                    adj_score *= 1.18
            if len(def_terms) >= 2:
                # Generic definition-heading RRF channel: a single bold heading/bullet title containing
                # >=2 of the query's ASCII technical terms (e.g. '**Sidecar LoRA ...**') signals
                # a primary specification rule rather than a passing mention in a roadmap summary.
                for m_b in bold_item_re.finditer(body):
                    b_low = m_b.group(1).lower()
                    if sum(1 for dt in def_terms if dt in b_low) >= 2:
                        adj_score += 1.65 / (rrf_k + 1)
                        break
            if wants_prohibition:
                adj_score *= self.prohibition_evidence_multiplier(title_txt, body)
            cand_rows.append((adj_score, row))

        cand_rows.sort(key=lambda x: x[0], reverse=True)
        hits: list[SearchHit] = []
        for score, row in cand_rows[:top_k]:
            hits.append(
                SearchHit(
                    chunk_id=row[0],
                    title=row[1],
                    content=row[2],
                    source_uri=row[3],
                    tags=json.loads(row[4]),
                    related_ids=json.loads(row[5]),
                    rrf_score=score * self.priority_boost,
                )
            )
        return hits

    def close(self) -> None:
        if getattr(self, "conn", None) is not None:
            self.conn.close()
            self.conn = None

    def __enter__(self) -> "SlimHybridDB":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
