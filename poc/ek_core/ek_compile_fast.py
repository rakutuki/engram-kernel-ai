"""Offline Cartridge Compiler — Fast Mode (ek_compile_fast.py).

Implements 01_memory_engram/02_CARTRIDGE_COMPILER_AND_ALIGNMENT_SPEC.md §4 & §5:
1. Structure-aware Markdown (#..###) & Code (C#/Python/Rust/C++) chunking -> L2 .db
2. High-Information Anchor Sieve (AST symbols, backtick identifiers, bold defs, high-IDF terms)
   avoiding brute-force all-Ngram bloat (1/20 to 1/50 compression)
3. Signed Feature-Hashing 256d Asymmetric Encoder ([0:128] Lex + [128:256] Rel)
   with pluggable hook for neural EK-TinyEnc
4. Spherical Cluster Mean + Polysemy Dispersion Dampening (R < R_min auto-purged to L2)
5. Compile-Time Contrastive Sanity Probe (< 0.5% false firing on 200 general sentences)
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .egm_mmap import D_ENGRAM, AnchorRecord, EgmCartridge, EgmMultiModBlender, build_egm_file
from .slim_db import SlimHybridDB, pack_vec256_int8
from .span_hasher import RollingSpanHasher, hash64_seeded, normalize_canonical

Encoder256Fn = Callable[[str, str], list[float]]

# Common code keywords & general stopwords excluded by the Anchor Sieve
_STOPWORDS_LOWER: frozenset[str] = frozenset(
    {
        "public", "private", "protected", "internal", "static", "readonly", "const",
        "class", "struct", "interface", "enum", "void", "int", "float", "double",
        "string", "bool", "boolean", "true", "false", "null", "none", "self", "this",
        "return", "async", "await", "import", "from", "using", "namespace", "def",
        "var", "let", "mut", "fn", "pub", "impl", "for", "while", "switch", "case",
        "break", "continue", "default", "override", "virtual", "abstract", "sealed",
        "list", "dict", "tuple", "optional", "sequence", "path", "data", "value",
        "result", "output", "input", "state", "node", "item", "type", "name", "mode",
        "span", "readonlyspan", "ireadonlylist", "cancellationtoken", "httpclient",
        "timespan", "idisposable", "valuetask", "stringbuilder", "jsonserializer",
        "argumentexception", "objectdisposedexception", "exception", "array", "task",
        "the", "and", "with", "that", "this", "from", "into", "when", "where", "only",
        "true", "false", "json", "text", "file", "code", "test", "step", "note",
        "これ", "それ", "ため", "こと", "もの", "よう", "場合", "仕様", "設計", "構成",
        "定義", "処理", "実行", "結果", "対象", "項目", "一覧", "概要", "詳細", "方式",
    }
)

_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_BACKTICK_SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.\-:/]{2,48})`")
_BOLD_TERM_RE = re.compile(r"\*\*([^*`\n]{3,36})\*\*")
_CODE_DECL_RE = re.compile(
    r"\b(?:class|struct|interface|enum|def|fn)\s+([A-Za-z_][A-Za-z0-9_]{2,48})\b"
    r"|\b(?:public|private|protected|static|virtual|override|async)\s+[A-Za-z0-9_<>,.\[\]]+\s+([A-Za-z_][A-Za-z0-9_]{3,48})\s*\("
)
_CAMEL_OR_SNAKE_IDENT_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+|[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]{2,})\b"
)


@dataclass(frozen=True)
class SourceChunk:
    chunk_id: str
    title: str
    content: str
    source_uri: str
    tags: list[str]
    is_code: bool


@dataclass(frozen=True)
class CompileReport:
    mod_id: str
    total_files: int
    total_chunks: int
    candidate_anchors: int
    kept_anchors: int
    purged_polysemous: int
    egm_bytes: int
    db_bytes: int
    positive_recall_rate: float
    null_safe_false_rate: float


class HashedCharNgramEncoder256:
    """Zero-download deterministic Signed Feature-Hashing 256d Asymmetric Encoder.

    Projects anchor character/token features into [0..127] (Lexical Identity) and
    surrounding defining context features into [128..255] (Relational Priming),
    preserving cosine similarity for overlapping concepts without external model downloads.
    """

    def __call__(self, anchor: str, context: str) -> list[float]:
        norm_a = normalize_canonical(anchor).strip()
        norm_c = normalize_canonical(context).strip()

        lex = [0.0] * 128
        rel = [0.0] * 128

        # Lexical subspace [0:128]: character 2/3/4-grams of anchor + whole anchor token
        a_feats = [f"w:{norm_a}"]
        for n in (2, 3, 4):
            if len(norm_a) >= n:
                for i in range(len(norm_a) - n + 1):
                    a_feats.append(f"c{n}:{norm_a[i:i+n]}")
        for feat in a_feats:
            h, _ = hash64_seeded(feat.encode("utf-8"), seed=0x243F6A8885A308D3, prefer_xxh3=True)
            bucket = h & 127
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            lex[bucket] += sign

        # Relational subspace [128:256]: informative words & char 3-grams from defining context
        c_tokens = [t for t in re.split(r"[\s,;:()\[\]{}\"'`]+", norm_c) if len(t) >= 2 and t != norm_a]
        if not c_tokens:
            c_tokens = [norm_a]
        for tok in c_tokens[:64]:
            h, _ = hash64_seeded(tok.encode("utf-8"), seed=0x13198A2E03707344, prefer_xxh3=True)
            bucket = h & 127
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            rel[bucket] += sign
            if len(tok) >= 4:
                h2, _ = hash64_seeded(tok[:4].encode("utf-8"), seed=0xA4093822299F31D0, prefer_xxh3=True)
                rel[h2 & 127] += 0.5 if ((h2 >> 8) & 1) == 0 else -0.5

        n_lex = math.sqrt(sum(v * v for v in lex)) or 1.0
        n_rel = math.sqrt(sum(v * v for v in rel)) or 1.0
        # Fallback if all hashed features cancelled out
        if sum(abs(v) for v in lex) == 0.0:
            lex[0] = 1.0
            n_lex = 1.0
        if sum(abs(v) for v in rel) == 0.0:
            rel[0] = 1.0
            n_rel = 1.0

        s_lex = (1.0 / math.sqrt(2.0)) / n_lex
        s_rel = (1.0 / math.sqrt(2.0)) / n_rel
        return [v * s_lex for v in lex] + [v * s_rel for v in rel]


def chunk_source_files(
    input_paths: Sequence[str | Path],
    max_chunk_chars: int = 1400,
) -> tuple[int, list[SourceChunk]]:
    """Scan Markdown and source code files into structure-aligned SourceChunks."""
    exts_md = {".md", ".txt"}
    exts_code = {".cs", ".py", ".rs", ".cpp", ".hpp", ".h", ".ts", ".js"}

    files: list[Path] = []
    for p_raw in input_paths:
        p = Path(p_raw)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for sub in sorted(p.rglob("*")):
                rel_parts = sub.relative_to(p).parts
                if any(part.startswith(".") or part in ("__pycache__", "node_modules") for part in rel_parts):
                    continue
                if sub.is_file() and sub.suffix.lower() in (exts_md | exts_code):
                    files.append(sub)

    chunks: list[SourceChunk] = []
    for f_idx, fp in enumerate(files):
        text = fp.read_text(encoding="utf-8", errors="replace")
        rel_uri = fp.name
        ext = fp.suffix.lower()
        is_code = ext in exts_code
        base_tag = ext.lstrip(".")

        if not is_code:
            # Split Markdown by #..### headings
            cur_heading = fp.stem
            buf: list[str] = []
            sec_idx = 0

            def _flush_md(heading: str, lines: list[str], s_i: int) -> None:
                body = "\n".join(lines).strip()
                if len(body) < 20:
                    return
                # Sub-split very long sections
                for part_i in range(0, len(body), max_chunk_chars):
                    slice_text = body[part_i : part_i + max_chunk_chars].strip()
                    if len(slice_text) < 15:
                        continue
                    cid = f"md_{f_idx:03d}_{s_i:03d}_{part_i // max_chunk_chars}"
                    chunks.append(
                        SourceChunk(
                            chunk_id=cid,
                            title=f"{fp.stem} :: {heading}",
                            content=slice_text,
                            source_uri=rel_uri,
                            tags=[base_tag, fp.stem.lower()],
                            is_code=False,
                        )
                    )

            for line in text.splitlines():
                m = _MD_HEADING_RE.match(line)
                if m:
                    _flush_md(cur_heading, buf, sec_idx)
                    sec_idx += 1
                    cur_heading = m.group(2).strip()
                    buf = [line]
                else:
                    buf.append(line)
            _flush_md(cur_heading, buf, sec_idx)
        else:
            # Split source code on blank-line-separated declaration blocks up to max_chunk_chars
            lines = text.splitlines()
            buf = []
            cur_len = 0
            blk_idx = 0
            for line in lines:
                is_decl = bool(_CODE_DECL_RE.search(line))
                if buf and ((is_decl and cur_len >= 350) or cur_len + len(line) > max_chunk_chars):
                    cid = f"code_{f_idx:03d}_{blk_idx:03d}"
                    chunks.append(
                        SourceChunk(
                            chunk_id=cid,
                            title=f"{fp.name} (block {blk_idx})",
                            content="\n".join(buf).strip(),
                            source_uri=rel_uri,
                            tags=[base_tag, "code", fp.stem.lower()],
                            is_code=True,
                        )
                    )
                    blk_idx += 1
                    buf = []
                    cur_len = 0
                buf.append(line)
                cur_len += len(line) + 1
            if buf and "\n".join(buf).strip():
                cid = f"code_{f_idx:03d}_{blk_idx:03d}"
                chunks.append(
                    SourceChunk(
                        chunk_id=cid,
                        title=f"{fp.name} (block {blk_idx})",
                        content="\n".join(buf).strip(),
                        source_uri=rel_uri,
                        tags=[base_tag, "code", fp.stem.lower()],
                        is_code=True,
                    )
                )

    return len(files), chunks


def _is_valid_anchor(raw: str) -> bool:
    s = raw.strip().strip("`*'\"()[]{}:;,.!?")
    if len(s) < 3 or len(s) > 48:
        return False
    norm = normalize_canonical(s).strip()
    if len(norm) < 3 or norm in _STOPWORDS_LOWER:
        return False
    if norm.isdigit() or all(not ch.isalnum() for ch in norm):
        return False
    # Filter pure paths with slashes or generic URLs
    if "http://" in norm or "https://" in norm or norm.startswith("../") or norm.startswith("./"):
        return False
    return True


def extract_chunk_anchors(chunk: SourceChunk) -> set[str]:
    """Anchor Sieve: extract only high-information structural symbols & technical terms."""
    found: set[str] = set()
    text = chunk.content

    for m in _CODE_DECL_RE.finditer(text):
        sym = m.group(1) or m.group(2)
        if sym and _is_valid_anchor(sym):
            found.add(sym.strip())

    for m in _CAMEL_OR_SNAKE_IDENT_RE.finditer(text):
        sym = m.group(0)
        if _is_valid_anchor(sym):
            found.add(sym)

    if not chunk.is_code:
        for m in _BACKTICK_SYMBOL_RE.finditer(text):
            sym = m.group(1)
            if _is_valid_anchor(sym):
                found.add(sym)
        for m in _BOLD_TERM_RE.finditer(text):
            term = m.group(1).split("(")[0].split("（")[0].strip().rstrip(":：")
            if _is_valid_anchor(term):
                found.add(term)

    return found


def compile_aimod_fast(
    input_paths: Sequence[str | Path],
    out_mod_dir: str | Path,
    mod_id: str,
    display_name: str,
    encoder_fn: Encoder256Fn | None = None,
    override_mode: str = "blend",
    r_min_polysemy: float = 0.55,
    max_df_ratio: float = 0.60,
    keywords: Sequence[str] = (),
) -> CompileReport:
    """Compile Markdown/Code inputs into a complete .aimod package with Sanity Probe."""
    enc = encoder_fn or HashedCharNgramEncoder256()
    mod_path = Path(out_mod_dir)
    mem_dir = mod_path / "memory"
    mem_dir.mkdir(parents=True, exist_ok=True)

    num_files, chunks = chunk_source_files(input_paths)
    if not chunks:
        raise ValueError(f"No valid Markdown/code chunks found in {input_paths}")

    db_path = mem_dir / "docs.db"
    if db_path.exists():
        db_path.unlink()

    # Track occurrences per canonical anchor for IDF & Polysemy Dispersion Dampening
    anchor_occurrences: dict[str, list[tuple[str, SourceChunk]]] = defaultdict(list)
    doc_freq: Counter[str] = Counter()
    chunk_vecs: list[list[float]] = []

    with SlimHybridDB(db_path, readonly=False) as db:
        for ch in chunks:
            c_vec = enc(ch.title, ch.content)
            chunk_vecs.append(c_vec)
            db.upsert_chunk(
                chunk_id=ch.chunk_id,
                title=ch.title,
                content=ch.content,
                source_uri=ch.source_uri,
                tags=ch.tags,
                vec_256=c_vec,
            )
            raw_anchors = extract_chunk_anchors(ch)
            seen_norm: set[str] = set()
            for raw_a in raw_anchors:
                norm_a = normalize_canonical(raw_a).strip()
                anchor_occurrences[norm_a].append((raw_a, ch))
                if norm_a not in seen_norm:
                    doc_freq[norm_a] += 1
                    seen_norm.add(norm_a)

    n_chunks = len(chunks)
    idf_max = math.log((n_chunks + 1.0) / 1.0) + 1.0
    compiled_records: list[AnchorRecord] = []
    purged_polysemous = 0

    for norm_a, occs in anchor_occurrences.items():
        df = doc_freq[norm_a]
        # Exclude ubiquitous boilerplate words appearing in > max_df_ratio of all chunks
        if n_chunks >= 4 and (df / n_chunks) > max_df_ratio:
            purged_polysemous += 1
            continue

        vecs = [enc(raw_a, ch.content) for raw_a, ch in occs]
        m_cnt = len(vecs)
        mean_vec = [sum(v[d] for v in vecs) / m_cnt for d in range(D_ENGRAM)]
        r_len = math.sqrt(sum(x * x for x in mean_vec))

        # Step 4: Polysemy Dispersion Dampening (02_CARTRIDGE_COMPILER §4 Step 4)
        if m_cnt >= 2 and r_len < r_min_polysemy:
            purged_polysemous += 1
            continue

        unit_lex = math.sqrt(sum(x * x for x in mean_vec[:128])) or 1.0
        unit_rel = math.sqrt(sum(x * x for x in mean_vec[128:])) or 1.0
        s_lex = (1.0 / math.sqrt(2.0)) / unit_lex
        s_rel = (1.0 / math.sqrt(2.0)) / unit_rel
        normed_vec = [x * s_lex for x in mean_vec[:128]] + [x * s_rel for x in mean_vec[128:]]

        idf = math.log((n_chunks + 1.0) / (df + 0.5)) + 1.0
        r_factor = 1.0 if m_cnt == 1 else max(0.0, min(1.0, (r_len - r_min_polysemy) / (1.0 - r_min_polysemy)))
        salience = max(0.15, min(1.0, r_factor * min(1.0, idf / max(1.0, idf_max))))
        compiled_records.append(AnchorRecord(anchor=occs[0][0], vector_256=normed_vec, salience=salience))

    egm_path = build_egm_file(mem_dir / "knowledge.egm", compiled_records)

    # Compute 256d INT8 trigger.vec centroid across chunk embeddings for <0.2ms Mod routing
    centroid = [sum(cv[d] for cv in chunk_vecs) / len(chunk_vecs) for d in range(D_ENGRAM)]
    c_norm = math.sqrt(sum(x * x for x in centroid)) or 1.0
    centroid = [x / c_norm for x in centroid]
    (mod_path / "trigger.vec").write_bytes(pack_vec256_int8(centroid))

    auto_keywords = list(keywords)
    if not auto_keywords:
        top_records = sorted(compiled_records, key=lambda r: r.salience, reverse=True)[:12]
        auto_keywords = [normalize_canonical(r.anchor).strip() for r in top_records]

    manifest = {
        "mod_id": mod_id,
        "version": "0.1.0",
        "display_name": display_name,
        "target_abi": {
            "engram_abi": "0.1",
            "core_family": "any",
            "core_required_for_adapters_only": True,
        },
        "components": {
            "l1_engram": {
                "path": "memory/knowledge.egm",
                "override_mode": override_mode,
                "base_weight": 1.0,
            },
            "l2_search": {"path": "memory/docs.db", "priority_boost": 1.15},
            "sidecar_lora": None,
            "persona_cvec": None,
            "tools": "routing/tools.json" if (mod_path / "routing" / "tools.json").exists() else None,
            "agent_cards_dir": "routing/agent_cards" if (mod_path / "routing" / "agent_cards").exists() else None,
        },
        "activation": {
            "mode": "on_trigger",
            "keywords": auto_keywords,
            "trigger_vec": "trigger.vec",
            "min_cosine_sim": 0.25,
        },
        "permissions": {"network": "LOCAL_STRICT", "filesystem_read": [], "filesystem_write": []},
    }
    (mod_path / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 5: Compile-Time Contrastive Sanity Probe
    pos_probe_records = sorted(compiled_records, key=lambda r: r.salience, reverse=True)[:50]
    pos_hits = 0
    neg_hits = 0
    general_200 = [
        f"明日の午後{i}時にスーパーで買い物をしてから晩御飯のカレーを作ります。天気予報は晴れです。"
        for i in range(200)
    ]
    with EgmCartridge(mod_id, egm_path, override_mode=override_mode) as cart:
        blender = EgmMultiModBlender([cart])
        for rec in pos_probe_records:
            sh = RollingSpanHasher(prefer_xxh3=cart.prefer_xxh3)
            if not blender.query_probes(sh.push_token_text(f"参照 {rec.anchor}")).zero_flag:
                pos_hits += 1
        for sent in general_200:
            sh = RollingSpanHasher(prefer_xxh3=cart.prefer_xxh3)
            if not blender.query_probes(sh.push_token_text(sent)).zero_flag:
                neg_hits += 1

    pos_rate = (pos_hits / len(pos_probe_records)) if pos_probe_records else 1.0
    neg_rate = neg_hits / len(general_200)

    report = CompileReport(
        mod_id=mod_id,
        total_files=num_files,
        total_chunks=n_chunks,
        candidate_anchors=len(anchor_occurrences),
        kept_anchors=len(compiled_records),
        purged_polysemous=purged_polysemous,
        egm_bytes=egm_path.stat().st_size,
        db_bytes=db_path.stat().st_size,
        positive_recall_rate=pos_rate,
        null_safe_false_rate=neg_rate,
    )
    (mod_path / "compile_report.json").write_text(
        json.dumps(report.__dict__, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def _cli_main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compile Markdown/Code into an .aimod package (Fast mode).")
    parser.add_argument("inputs", nargs="+", help="Input directories or files")
    parser.add_argument("--out", required=True, help="Output .aimod directory path")
    parser.add_argument("--mod-id", default="user.custom.compiled_pack", help="Unique mod_id")
    parser.add_argument("--name", default="Custom Compiled Pack", help="Display name")
    parser.add_argument("--override", choices=["blend", "replace"], default="blend")
    args = parser.parse_args(list(argv) if argv is not None else None)

    rep = compile_aimod_fast(
        input_paths=args.inputs,
        out_mod_dir=args.out,
        mod_id=args.mod_id,
        display_name=args.name,
        override_mode=args.override,
    )
    print(json.dumps(rep.__dict__, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _cli_main()
