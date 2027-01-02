"""Stage-34: Turnkey `.aimod` Auto-Forge Studio v3 (4-Pack Unified Builder).

Provides deterministic, pure-data, atomically staged, 8-gate `lint-mod` verified
forging for all 4 official `.aimod` cartridge types defined in
`docs/V1_0_ROADMAP_JA.md` §3.2:

  1. `knowledge`      : Markdown / text / source code (AST-aware Python + structural
                        chunker for TS/JS/C#/MD) or topic lists -> `.egm` + `.db` +
                        canary self-probes (offline deterministic or any OpenAI `/v1`
                        teacher server with post-quarantine JSONL checkpoint resume).
  2. `roleplay_world` : World lore docs + character definition sheet (CSV/JSON) +
                        optional `world_spec` JSON -> PersonaBridge 2.0 compatible
                        `persona_rules.json` (root-placed for mtime cache),
                        `utterance_bridge.json`, `dialogue_bank.json` (Stage 1/2/3 +
                        multibeat + dynamic custom stat triggers + valid archetype keys),
                        L1/L2 memory, and optional Exact-INT4 multi-tier `Sidecar LoRA`.
  3. `persona_skill`  : Delegates to `scripts.mod_studio.build_studio_cartridges`
                        (Dual-Core + opt-in Tier-M) with atomic staging + 8-gate lint.
  4. `model_roster`   : Worker roster JSON/CSV -> pure-data `model_roster.aimod`
                        via `poc_a_router.roster_aimod.build_model_roster_aimod` +
                        PII/LAN-IP quarantine + atomic staging + 8-gate lint.

Zero bytes touched in Layer-0 (`poc/ek_core/`).
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from ek_core.aimod_loader import AimodLoader
from ek_core.ek_compile_fast import compile_aimod_fast

from poc_a_router.aimod_linter import lint_aimod
from poc_a_router.cjk_purity_gate import audit_cjk_purity, find_qwenese_chars
from poc_a_router.crystallized_promoter import (
    _build_aimod_zip_bytes,
    _finalize_sqlite_delete_mode,
    _scrub_strict_text,
    atomic_publish_staged_dir,
    validate_safe_aimod_out_dir,
)
from poc_a_router.pii_scrubber import Tier3PIIScrubber
from poc_a_router.roster_aimod import build_model_roster_aimod

_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_MOD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,79}$")
_CODE_DECL_RE = re.compile(
    r"^(?:export\s+)?(?:public|private|protected|internal|async|static|abstract)?\s*"
    r"(?:class|interface|struct|enum|record|function|def|fn|func)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)
_BLOCKED_TEACHER_HOSTS: frozenset[str] = frozenset(
    {
        ".".join(("169", "254", "169", "254")),
        "metadata.google.internal",
        "metadata.goog",
        ".".join(("100", "100", "100", "200")),
    }
)

_DEFAULT_MOOD_TAGS: tuple[str, ...] = (
    "neutral",
    "happy",
    "shy",
    "sad",
    "annoyed",
    "surprised",
    "serious",
)


def _slugify(raw: str, fallback: str = "pack") -> str:
    s = _SAFE_SLUG_RE.sub("_", str(raw or "").strip().lower()).strip("._-")
    s = re.sub(r"_+", "_", s)
    return s[:48].rstrip("_") or fallback


def _validate_mod_id(mod_id: str) -> str:
    mid = str(mod_id or "").strip()
    if not mid or not _MOD_ID_RE.match(mid) or ".." in mid:
        raise ValueError(
            f"Invalid mod_id {mod_id!r}; expected 2-80 chars matching ^[A-Za-z0-9][A-Za-z0-9._-]{{1,79}}$ without '..'"
        )
    return mid


def _split_list_field(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    txt = str(raw).strip()
    if not txt:
        return []
    return [tok.strip() for tok in re.split(r"[|;,、]+", txt) if tok.strip()]


def _assert_clean_cjk(text: str, label: str, *, target_lang: str = "ja", strict_backticks: bool = False) -> None:
    rep = audit_cjk_purity(text, target_lang=target_lang)
    raw_hits = find_qwenese_chars(text) if strict_backticks else []
    if not rep.clean or raw_hits:
        samples = list(rep.matched_chars) + list(rep.matched_phrases) + list(raw_hits)
        raise ValueError(f"Simplified-CN detected in {label}: {', '.join(samples[:6])}")


def _validate_teacher_url(teacher_url: str) -> str:
    raw = str(teacher_url or "").strip()
    parsed = urllib.parse.urlsplit(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported teacher_url scheme {parsed.scheme!r}; expected http or https")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in _BLOCKED_TEACHER_HOSTS or host.startswith("169.254."):
        raise ValueError(f"Blocked or invalid teacher_url host: {host!r}")
    base = raw.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"


def _call_openai_teacher(
    teacher_url: str,
    *,
    system_prompt: str,
    user_prompt: str,
    model: str = "default",
    api_key: str = "",
    max_tokens: int = 512,
    temperature: float = 0.2,
    timeout_s: float = 45.0,
) -> str:
    """Invoke any OpenAI-compatible `/v1/chat/completions` teacher endpoint safely."""
    url = _validate_teacher_url(teacher_url)
    payload = {
        "model": str(model or "default"),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("Teacher endpoint returned empty choices")
    return str((choices[0].get("message") or {}).get("content") or "").strip()


# =============================================================================
# AST-Aware & Structural Source Chunker (for Pack 1: `knowledge`)
# =============================================================================


def _chunk_python_ast(path: Path, text: str) -> list[tuple[str, str]]:
    """Extract clean semantic sections from Python source via stdlib `ast`."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [(f"Source: {path.name}", text[:2400])]

    lines = text.splitlines()
    chunks: list[tuple[str, str]] = []
    mod_doc = ast.get_docstring(tree)
    if mod_doc:
        chunks.append((f"Module {path.stem} Overview", mod_doc.strip()))

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            doc = ast.get_docstring(node) or ""
            methods = [
                f"{m.name}({', '.join(a.arg for a in m.args.args)})"
                for m in node.body
                if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            seg = "\n".join(lines[node.lineno - 1 : min(node.end_lineno or node.lineno, node.lineno + 35)])
            body_parts = [f"Class `{node.name}` in `{path.name}`."]
            if doc:
                body_parts.append(f"Summary: {doc.strip()}")
            if methods:
                body_parts.append("Methods: " + ", ".join(methods[:20]))
            body_parts.append("Definition excerpt:\n```python\n" + seg[:1200] + "\n```")
            chunks.append((f"Class {node.name} ({path.stem})", "\n\n".join(body_parts)))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node) or ""
            args = ", ".join(a.arg for a in node.args.args)
            seg = "\n".join(lines[node.lineno - 1 : min(node.end_lineno or node.lineno, node.lineno + 28)])
            body_parts = [f"Function `{node.name}({args})` in `{path.name}`."]
            if doc:
                body_parts.append(f"Summary: {doc.strip()}")
            body_parts.append("Implementation excerpt:\n```python\n" + seg[:1000] + "\n```")
            chunks.append((f"Function {node.name} ({path.stem})", "\n\n".join(body_parts)))

    if not chunks:
        chunks.append((f"Python Module {path.stem}", text[:2000]))
    return chunks


def _chunk_markdown_headings(path: Path, text: str) -> list[tuple[str, str]]:
    """Split Markdown/plain text along `#`/`##`/`###` heading boundaries."""
    chunks: list[tuple[str, str]] = []
    cur_title = path.stem
    cur_lines: list[str] = []

    def _flush() -> None:
        body = "\n".join(cur_lines).strip()
        if body:
            chunks.append((cur_title.strip() or path.stem, body))

    for ln in text.splitlines():
        m = re.match(r"^(#{1,3})\s+(.+)$", ln.strip())
        if m:
            _flush()
            cur_title = m.group(2).strip()
            cur_lines = []
        else:
            cur_lines.append(ln)
    _flush()

    if not chunks and text.strip():
        chunks.append((path.stem, text.strip()))
    return chunks


def _chunk_generic_code(path: Path, text: str) -> list[tuple[str, str]]:
    """Split TS/JS/C#/Go/Rust source files around class/interface/function declarations."""
    matches = list(_CODE_DECL_RE.finditer(text))
    if not matches:
        return [(f"Code: {path.name}", text[:2400])]
    chunks: list[tuple[str, str]] = []
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sym = m.group(1)
        snippet = text[start:end].strip()[:1400]
        if snippet:
            chunks.append((f"Symbol {sym} ({path.name})", f"Source `{path.name}` symbol `{sym}`:\n\n{snippet}"))
    return chunks


def chunk_sources_structured(input_paths: Sequence[str | Path]) -> list[tuple[str, str]]:
    """Collect and structurally chunk Markdown, text, Python (AST), code, and JSON inputs."""
    files: list[Path] = []
    supported_exts = {".md", ".txt", ".py", ".ts", ".tsx", ".js", ".jsx", ".cs", ".go", ".rs", ".json"}
    for raw in input_paths:
        p = Path(raw).resolve()
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            for fp in sorted(p.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in supported_exts:
                    files.append(fp)

    all_chunks: list[tuple[str, str]] = []
    for fp in files:
        text = fp.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        ext = fp.suffix.lower()
        if ext == ".py":
            all_chunks.extend(_chunk_python_ast(fp, text))
        elif ext in (".md", ".txt"):
            all_chunks.extend(_chunk_markdown_headings(fp, text))
        elif ext == ".json":
            try:
                obj = json.loads(text)
                if isinstance(obj, Mapping):
                    for k, v in obj.items():
                        all_chunks.append((f"{fp.stem}: {k}", json.dumps(v, ensure_ascii=False, indent=2)[:1600]))
                else:
                    all_chunks.append((fp.stem, text[:1800]))
            except Exception:
                all_chunks.append((fp.stem, text[:1800]))
        else:
            all_chunks.extend(_chunk_generic_code(fp, text))
    return all_chunks


# =============================================================================
# Pack 1: `knowledge` Auto-Forge (Offline AST/MD or OpenAI `/v1` Teacher + Resume)
# =============================================================================


def _topic_key(topic: str) -> str:
    return hashlib.sha256(str(topic).strip().encode("utf-8")).hexdigest()[:24]


def forge_knowledge_pack(
    *,
    mod_id: str,
    display_name: str,
    out_mod_dir: str | Path,
    input_paths: Sequence[str | Path] = (),
    inline_markdown: str = "",
    topics: Sequence[str] = (),
    keywords: Sequence[str] = (),
    override_mode: str = "blend",
    teacher_url: str = "",
    teacher_model: str = "default",
    teacher_api_key: str = "",
    checkpoint_jsonl: str | Path | None = None,
    target_lang: str = "ja",
    min_l2_recall: float = 0.90,
    export_zip: bool = False,
) -> dict[str, Any]:
    """Forge a pure-data `knowledge` `.aimod` pack with AST/structural chunking & 8-gate lint."""
    t0 = time.perf_counter()
    safe_mod_id = _validate_mod_id(mod_id)
    out_path = validate_safe_aimod_out_dir(out_mod_dir)
    if override_mode not in ("blend", "replace"):
        raise ValueError(f"Invalid override_mode: {override_mode!r}")

    scrubber = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")
    clean_sections: list[tuple[str, str]] = []

    raw_sections: list[tuple[str, str]] = []
    if input_paths:
        raw_sections.extend(chunk_sources_structured(input_paths))
    if inline_markdown and inline_markdown.strip():
        raw_sections.extend(_chunk_markdown_headings(Path("inline_knowledge.md"), inline_markdown))

    for title, body in raw_sections:
        ct = _scrub_strict_text(scrubber, title)
        cb = _scrub_strict_text(scrubber, body)
        _assert_clean_cjk(ct, f"knowledge title {ct!r}", target_lang=target_lang)
        _assert_clean_cjk(cb, f"knowledge body {ct!r}", target_lang=target_lang)
        clean_sections.append((ct, cb))

    # Optional topic distillation via OpenAI `/v1` teacher (checkpoint written ONLY AFTER PII+CJK pass)
    resumed_topics = 0
    distilled_topics = 0
    if topics:
        ckpt_path = Path(checkpoint_jsonl).resolve() if checkpoint_jsonl else None
        cached_map: dict[str, tuple[str, str]] = {}
        if ckpt_path is not None and ckpt_path.is_file():
            for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                    cached_map[str(rec["key"])] = (str(rec["title"]), str(rec["body"]))
                except Exception:
                    continue

        for raw_topic in topics:
            topic = str(raw_topic).strip()
            if not topic:
                continue
            key = _topic_key(topic)
            if key in cached_map:
                ct, cb = cached_map[key]
                ct = _scrub_strict_text(scrubber, ct)
                cb = _scrub_strict_text(scrubber, cb)
                _assert_clean_cjk(ct, f"cached topic {ct!r}", target_lang=target_lang)
                _assert_clean_cjk(cb, f"cached topic {ct!r}", target_lang=target_lang)
                clean_sections.append((ct, cb))
                resumed_topics += 1
                continue

            if teacher_url:
                ans = _call_openai_teacher(
                    teacher_url,
                    system_prompt=(
                        "You are a technical knowledge distiller. Write concise, factual, "
                        "zero-PII documentation in clean Japanese (zero Simplified Chinese)."
                    ),
                    user_prompt=f"トピック「{topic}」の要点と具体的な仕様・手順を箇条書きで整理してください。",
                    model=teacher_model,
                    api_key=teacher_api_key,
                )
                sec_t, sec_b = topic, ans
            else:
                sec_t, sec_b = topic, f"{topic} に関する構造化知識エントリ。"

            ct = _scrub_strict_text(scrubber, sec_t)
            cb = _scrub_strict_text(scrubber, sec_b)
            _assert_clean_cjk(ct, f"topic title {ct!r}", target_lang=target_lang)
            _assert_clean_cjk(cb, f"topic body {ct!r}", target_lang=target_lang)
            clean_sections.append((ct, cb))
            distilled_topics += 1
            if ckpt_path is not None:
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                with ckpt_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps({"key": key, "title": ct, "body": cb}, ensure_ascii=False) + "\n")

    if not clean_sections:
        raise ValueError("No knowledge sources, inline_markdown, or topics provided")

    safe_display = _scrub_strict_text(scrubber, display_name.strip() or safe_mod_id)
    safe_kws = [_scrub_strict_text(scrubber, k) for k in keywords if str(k).strip()]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = (out_path.parent / f".stage_{out_path.name}_{uuid.uuid4().hex[:8]}").resolve()
    try:
        with tempfile.TemporaryDirectory(prefix="ek_forge_know_") as td:
            md_lines = [f"# {safe_display}\n"]
            for idx, (st, sb) in enumerate(clean_sections, start=1):
                md_lines.append(f"## {idx}. {st}\n\n{sb}\n")
            md_file = Path(td) / f"{_slugify(safe_mod_id)}.md"
            md_file.write_text("\n".join(md_lines), encoding="utf-8")

            compile_rep = compile_aimod_fast(
                input_paths=[md_file],
                out_mod_dir=stage_dir,
                mod_id=safe_mod_id,
                display_name=safe_display,
                override_mode=override_mode,
                keywords=safe_kws[:16],
            )

        rep_json_p = stage_dir / "compile_report.json"
        if rep_json_p.is_file():
            rep_json_p.write_text(
                _scrub_strict_text(scrubber, rep_json_p.read_text(encoding="utf-8")),
                encoding="utf-8",
            )
        docs_db = stage_dir / "memory" / "docs.db"
        if docs_db.is_file():
            conn = sqlite3.connect(str(docs_db))
            try:
                conn.execute("UPDATE chunks SET source_uri = ?", (f"studio_v3://{safe_mod_id}",))
                conn.commit()
            finally:
                conn.close()
            _finalize_sqlite_delete_mode(docs_db)

        mf_p = stage_dir / "manifest.json"
        manifest = json.loads(mf_p.read_text(encoding="utf-8"))
        manifest["mod_kind"] = "knowledge"
        manifest.setdefault("permissions", {})["pure_data_only"] = True
        from poc_a_router.abi_v1_contract import stamp_manifest_v1

        manifest = stamp_manifest_v1(manifest, schema_v1=True)
        mf_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        AimodLoader.verify_pure_data_safety(stage_dir)
        lint_report = lint_aimod(stage_dir, min_l2_recall=min_l2_recall, target_lang=target_lang)
        if not lint_report["passed"]:
            raise ValueError(f"Forged knowledge pack failed 8-gate lint-mod: {lint_report['errors'][:5]}")

        atomic_publish_staged_dir(stage_dir, out_path)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    lint_report["target_name"] = out_path.name
    canary_probes = [
        {"probe_id": f"canary_{i:02d}", "query": st, "expected_keyword": st.split()[0][:32]}
        for i, (st, _) in enumerate(clean_sections[:12], start=1)
    ]

    zip_info: dict[str, Any] | None = None
    if export_zip:
        zb, zsha = _build_aimod_zip_bytes(out_path)
        zp = out_path.with_name(f"{out_path.name}.zip")
        zp.write_bytes(zb)
        zip_info = {"path": str(zp), "size_bytes": len(zb), "sha256": zsha}

    return {
        "status": "ok",
        "pack_kind": "knowledge",
        "mod_id": safe_mod_id,
        "display_name": safe_display,
        "out_dir": str(out_path),
        "sections_compiled": len(clean_sections),
        "topics_distilled": distilled_topics,
        "topics_resumed": resumed_topics,
        "canary_probes": canary_probes,
        "compile_report": dict(compile_rep.__dict__),
        "lint_report": lint_report,
        "zip_package": zip_info,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# =============================================================================
# Pack 2: `roleplay_world` Turnkey Auto-Forge (PersonaBridge 2.0 Compatible)
# =============================================================================


def _load_characters_sheet(
    *,
    characters_path: str | Path | None = None,
    characters: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if characters is not None:
        for item in characters:
            rows.append(dict(item))
    if characters_path is not None:
        cp = Path(characters_path).resolve()
        if not cp.is_file():
            raise FileNotFoundError(f"Character definition sheet not found: {cp}")
        if cp.suffix.lower() == ".csv":
            with cp.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    rows.append(dict(r))
        else:
            raw = json.loads(cp.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                raw = raw.get("characters", [])
            if not isinstance(raw, list):
                raise ValueError("Character JSON must be a list or dict with 'characters'")
            for item in raw:
                if isinstance(item, Mapping):
                    rows.append(dict(item))
    if not rows:
        raise ValueError("At least one character definition is required for roleplay_world forge")
    return rows


def _bool_field(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None or str(val).strip() == "":
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "on", "y")


def _infer_archetype(gender: str, register: str, is_trainee: bool) -> str:
    """Return canonical archetype keys emitted by `DialogueBank.derive_archetype_keys()`."""
    if gender == "neutral":
        return "neutral_trainee_polite" if is_trainee else "neutral_active_polite"
    if gender == "female":
        return "female_default_casual" if register == "casual" else "female_polite"
    if gender == "male":
        return "male_default_casual" if register == "casual" else "male_nervous_polite"
    return "neutral_active_polite"


def _default_pronouns(gender: str, register: str) -> tuple[str, str, str]:
    if gender == "female":
        if register == "casual":
            return "あたし", "あんた", "気さくでテンポの良いタメ口。親しみやすく率直に話す。"
        return "私", "あなた", "落ち着いた丁寧な日本語。芯の強さと温かみを両立して話す。"
    if gender == "male":
        if register == "casual":
            return "俺", "あんた", "飾らず率直な相棒口調。信頼感を込めて端的に話す。"
        return "私", "あなた", "実務的で落ち着いた敬語。事実を明晰に伝える。"
    return "私", "あなた", "中立で明晰な敬語。冷静かつ正確に状況を説明する。"


def forge_roleplay_world_pack(
    *,
    mod_id: str,
    display_name: str,
    out_mod_dir: str | Path,
    lore_paths: Sequence[str | Path] = (),
    lore_markdown: str = "",
    characters_path: str | Path | None = None,
    characters: Sequence[Mapping[str, Any]] | None = None,
    world_spec_path: str | Path | None = None,
    world_spec: Mapping[str, Any] | None = None,
    override_mode: str = "blend",
    dialogue_bank_mode: str = "auto",
    with_lora: bool = False,
    lora_backend: str = "cpu-fast",
    include_tier_m: bool = False,
    target_lang: str = "ja",
    min_l2_recall: float = 0.90,
    export_zip: bool = False,
) -> dict[str, Any]:
    """Turnkey forge a PersonaBridge 2.0 compatible `roleplay_world` `.aimod` cartridge."""
    t0 = time.perf_counter()
    safe_mod_id = _validate_mod_id(mod_id)
    out_path = validate_safe_aimod_out_dir(out_mod_dir)
    if dialogue_bank_mode not in ("auto", "hybrid_bank_first", "anchor_only", "off"):
        raise ValueError(f"Invalid dialogue_bank_mode: {dialogue_bank_mode!r}")

    scrubber = Tier3PIIScrubber(path_placeholder_prefix="LOCAL_PATH")
    pack_slug = _slugify(safe_mod_id.split(".")[-1], fallback="rp_world")

    spec: dict[str, Any] = {}
    if world_spec_path is not None:
        sp = Path(world_spec_path).resolve()
        spec.update(json.loads(sp.read_text(encoding="utf-8")))
    if world_spec is not None:
        spec.update(dict(world_spec))

    char_rows = _load_characters_sheet(characters_path=characters_path, characters=characters)

    # 1. Collect world lore sections (Markdown/text/code) + character dossier facts
    lore_sections: list[tuple[str, str]] = []
    if lore_paths:
        lore_sections.extend(chunk_sources_structured(lore_paths))
    if lore_markdown and lore_markdown.strip():
        lore_sections.extend(_chunk_markdown_headings(Path("world_lore.md"), lore_markdown))

    # 2. Build PersonaBridge 2.0 `persona_rules.json`
    character_overrides: dict[str, dict[str, Any]] = {}
    name_gender_map: dict[str, list[str]] = {"female": [], "male": [], "neutral": []}
    normalized_chars: list[dict[str, Any]] = []

    for idx, raw_c in enumerate(char_rows):
        cid_raw = str(raw_c.get("character_id") or raw_c.get("id") or raw_c.get("name") or f"npc_{idx+1}").strip()
        cid = _slugify(cid_raw, fallback=f"npc_{idx+1}")
        dname = _scrub_strict_text(scrubber, str(raw_c.get("display_name") or raw_c.get("name") or cid_raw).strip())
        aliases = [
            _scrub_strict_text(scrubber, a)
            for a in _split_list_field(raw_c.get("aliases"))
        ]
        if dname and dname not in aliases:
            aliases.insert(0, dname)

        gender = str(raw_c.get("gender") or "neutral").strip().lower()
        if gender not in ("female", "male", "neutral"):
            gender = "neutral"
        reg = str(raw_c.get("speech_register") or "").strip().lower()
        if reg not in ("casual", "polite"):
            reg = "polite"
        is_trainee = _bool_field(raw_c.get("is_trainee"), default=False)
        role_label = _scrub_strict_text(scrubber, str(raw_c.get("role_label") or raw_c.get("role") or "隊員").strip())

        def_fp, def_sp, def_tone = _default_pronouns(gender, reg)
        first_person = _scrub_strict_text(scrubber, str(raw_c.get("first_person") or def_fp).strip())
        second_person = _scrub_strict_text(scrubber, str(raw_c.get("second_person") or def_sp).strip())
        tone_desc = _scrub_strict_text(scrubber, str(raw_c.get("tone_desc") or def_tone).strip())
        greeting_en = _scrub_strict_text(scrubber, str(raw_c.get("greeting_en") or "").strip())
        greeting_ja = _scrub_strict_text(scrubber, str(raw_c.get("greeting_ja") or "").strip())
        domain_facts = _scrub_strict_text(scrubber, str(raw_c.get("domain_facts") or raw_c.get("bio") or "").strip())
        catchphrases = [_scrub_strict_text(scrubber, p) for p in _split_list_field(raw_c.get("catchphrases"))]

        character_overrides[cid] = {
            "aliases": aliases,
            "gender": gender,
            "first_person": first_person,
            "second_person": second_person,
            "tone_desc": tone_desc,
            "role_label": role_label,
            "speech_register": reg,
            "is_trainee": is_trainee,
        }
        for nm in [cid, dname, *aliases]:
            if nm and nm not in name_gender_map[gender]:
                name_gender_map[gender].append(nm)

        arch = _infer_archetype(gender, reg, is_trainee)
        normalized_chars.append(
            {
                "character_id": cid,
                "display_name": dname,
                "aliases": aliases,
                "gender": gender,
                "speech_register": reg,
                "is_trainee": is_trainee,
                "archetype": arch,
                "role_label": role_label,
                "first_person": first_person,
                "second_person": second_person,
                "tone_desc": tone_desc,
                "greeting_en": greeting_en,
                "greeting_ja": greeting_ja,
                "domain_facts": domain_facts,
                "catchphrases": catchphrases,
            }
        )

        bio_lines = [
            f"キャラクター名: {dname} (ID: {cid})",
            f"役職: {role_label} / 呼び方: 一人称={first_person}, 二人称={second_person}",
            f"口調特徴: {tone_desc}",
        ]
        if aliases:
            bio_lines.append("別名・コールサイン: " + "、".join(aliases))
        if domain_facts:
            bio_lines.append("設定・担当領域: " + domain_facts)
        lore_sections.append((f"キャラクター設定: {dname} ({cid})", "\n".join(bio_lines)))

    world_brief_ja = _scrub_strict_text(
        scrubber,
        str(spec.get("world_brief_ja") or f"{display_name} の世界観設定に基づき、登場人物として自然に会話する。").strip(),
    )[:140]
    mood_tags = [str(m).strip() for m in (spec.get("mood_tags") or _DEFAULT_MOOD_TAGS) if str(m).strip()]
    domain_focus_keywords = [
        _scrub_strict_text(scrubber, k) for k in (spec.get("domain_focus_keywords") or ["作戦", "装備", "規定", "編成", "システム"])
    ]
    mechanics_meta_keywords = [
        _scrub_strict_text(scrubber, k) for k in (spec.get("mechanics_meta_keywords") or ["操作", "キー", "画面", "UI", "設定"])
    ]
    romance_focus_keywords = [
        _scrub_strict_text(scrubber, k) for k in (spec.get("romance_focus_keywords") or ["二人きり", "デート", "好き"])
    ]

    stat_patterns = list(spec.get("stat_patterns") or [])
    if not stat_patterns:
        stat_patterns = [
            {
                "key": "shared_missions",
                "pattern": r"(?:shared_missions|joint\s+missions)\s*[:=]\s*(\d+)",
                "label_ja": "共同任務",
                "unit_ja": "回",
            }
        ]
    world_state_rules = list(spec.get("world_state_rules") or [])
    if not world_state_rules:
        world_state_rules = [
            {
                "pattern": r"alert[_\s]level\s*[:=]\s*([A-Za-z0-9_-]+)",
                "label_ja": "警戒レベル {0}",
            }
        ]
    story_locks = list(spec.get("story_locks") or [])

    persona_rules: dict[str, Any] = {
        "schema_version": "2.0",
        "pack_id": pack_slug,
        "world_brief_ja": world_brief_ja,
        "romance_policy": str(spec.get("romance_policy") or "standard"),
        "mood_tag_mode": str(spec.get("mood_tag_mode") or "auto"),
        "mood_tags": mood_tags,
        "domain_focus_keywords": domain_focus_keywords,
        "mechanics_meta_keywords": mechanics_meta_keywords,
        "romance_focus_keywords": romance_focus_keywords,
        "contextual_bypass_signals": list(spec.get("contextual_bypass_signals") or ["昨日", "さっき", "覚えてる"]),
        "character_overrides": character_overrides,
        "name_gender_map": name_gender_map,
        "context_extractors": {
            "player_handle_patterns": list(
                spec.get("player_handle_patterns")
                or [r"(?:player_callsign|callsign|commander_name)\s*[:=]\s*([A-Za-z0-9_\-]{2,24})"]
            ),
            "world_state_rules": world_state_rules,
            "mood_patterns": list(spec.get("mood_patterns") or []),
            "trait_patterns": list(spec.get("trait_patterns") or []),
            "stat_patterns": stat_patterns,
            "recent_openings_patterns": list(spec.get("recent_openings_patterns") or []),
        },
        "story_locks": story_locks,
    }
    # Preserve PersonaBridge built-in 5-personality voice profiles unless explicitly customized
    if isinstance(spec.get("voice_profiles"), Mapping) and spec["voice_profiles"]:
        persona_rules["voice_profiles"] = dict(spec["voice_profiles"])
    if spec.get("route_markers"):
        persona_rules["route_markers"] = dict(spec["route_markers"])
    if spec.get("role_lexicon"):
        persona_rules["role_lexicon"] = list(spec["role_lexicon"])

    # 3. Build `utterance_bridge.json`
    player_exact: dict[str, Any] = {
        "how are you holding up?": {"ja": "調子はどう？", "topic_id": "status_check", "category": "greeting"},
        "what is our next mission?": {"ja": "次の任務は何？", "topic_id": "mission_brief", "category": "briefing"},
        "good to see you.": {"ja": "会えてよかった。", "topic_id": "greeting", "category": "greeting"},
        "how many sorties have we flown together?": {
            "ja": "一緒に何回出撃したっけ？",
            "topic_id": "combat_stats",
            "category": "stats",
        },
    }
    npc_exact: dict[str, Any] = {}
    for ch in normalized_chars:
        if ch["greeting_en"] and ch["greeting_ja"]:
            clean_g_ja = re.sub(r"^\s*\[[^\]]+\]\s*", "", ch["greeting_ja"])
            clean_g_ja = (
                clean_g_ja.replace("{first_person}", ch["first_person"])
                .replace("{second_person}", ch["second_person"])
                .strip()
            )
            npc_exact[ch["greeting_en"].lower()] = {
                "ja": clean_g_ja,
                "topic_id": "greeting",
                "category": "npc_greeting",
            }
    if isinstance(spec.get("utterance_exact"), Mapping):
        for ek, ev in spec["utterance_exact"].items():
            player_exact[str(ek).lower()] = ev

    player_templates: list[dict[str, Any]] = [
        {
            "regex": r"^tell me about (?P<mission>[A-Za-z0-9 _\-]{2,40})\.?$",
            "ja_template": "{mission} について教えて。",
            "category": "briefing",
            "topic_id": "mission_brief",
        },
        {
            "regex": r"^have you seen (?P<comrade>[A-Za-z0-9 _\-]{2,32})\??$",
            "ja_template": "{comrade} を見かけた？",
            "category": "social",
            "topic_id": "comrade_memory",
        },
    ]
    if isinstance(spec.get("utterance_templates"), list):
        player_templates.extend(spec["utterance_templates"])

    utterance_bridge: dict[str, Any] = {
        "schema_version": "2.0",
        "placeholder_expansions": dict(spec.get("placeholder_expansions") or {}),
        "player_utterances": {
            "exact": player_exact,
            "templates": player_templates,
        },
        "npc_greetings": {
            "exact": npc_exact,
            "templates": [],
        },
    }

    # 4. Build `dialogue_bank.json` (Stage 1/2/3 + multibeat + custom stat slots + priority triggers)
    entries: list[dict[str, Any]] = []
    fallback_contextual: dict[str, list[str]] = {
        "default": [
            "[neutral] 了解しました。状況を整理してからお答えします。",
            "[serious] 確認しています。少しだけ整理させてください。",
        ]
    }
    topic_triggers: dict[str, Any] = {
        "combat_stats": {
            "phrases": ["何回出撃", "一緒に出撃", "出撃回数", "戦績"],
            "keywords": ["出撃", "回数", "戦績", "記録"],
            "exclude_keywords": ["操作", "キー"],
            "min_ngram_sim": 0.72,
            "priority": 20,
        },
        "mission_brief": {
            "phrases": ["次の任務", "作戦概要", "任務内容"],
            "keywords": ["任務", "作戦", "ブリーフィング"],
            "exclude_keywords": [],
            "min_ngram_sim": 0.74,
            "priority": 10,
        },
        "status_check": {
            "phrases": ["調子はどう", "体調はどう", "元気にしてる"],
            "keywords": ["調子", "体調", "コンディション"],
            "exclude_keywords": [],
            "min_ngram_sim": 0.74,
            "priority": 8,
        },
        "greeting": {
            "phrases": ["こんにちは", "お疲れ様", "やあ", "おはよう"],
            "keywords": ["挨拶", "お疲れ"],
            "exclude_keywords": ["任務", "出撃"],
            "min_ngram_sim": 0.74,
            "priority": 5,
        },
    }

    # Wire custom `stat_patterns` into dedicated priority>=15 topic triggers & entries
    custom_stat_specs: list[tuple[str, str, str, str]] = []
    for sp in stat_patterns:
        if not isinstance(sp, Mapping):
            continue
        skey = str(sp.get("key") or "").strip()
        slabel = _scrub_strict_text(scrubber, str(sp.get("label_ja") or skey).strip())
        sunit = _scrub_strict_text(scrubber, str(sp.get("unit_ja") or "回").strip())
        if skey and re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", skey):
            stid = f"stat_{skey}"
            custom_stat_specs.append((stid, skey, slabel, sunit))
            topic_triggers[stid] = {
                "phrases": [f"{slabel}は何{sunit}", f"{slabel}の回数", f"{slabel}の記録"],
                "keywords": [slabel, f"何{sunit}", "記録"],
                "exclude_keywords": ["操作", "キー"],
                "min_ngram_sim": 0.72,
                "priority": 20,
            }

    for ch in normalized_chars:
        cid = ch["character_id"]
        arch = ch["archetype"]
        is_casual = ch["speech_register"] == "casual"
        greet_line = ch["greeting_ja"] or (
            "[happy] おつかれ、{second_person}。ちょうど一息ついてたところだよ。"
            if is_casual
            else "[happy] お疲れ様です、{second_person}。ちょうど状況を確認していたところです。"
        )
        entries.append(
            {
                "id": f"greet_{cid}_01",
                "topic_id": "greeting",
                "character_ids": [cid],
                "archetypes": [arch],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": greet_line,
                "tags": ["greeting"],
            }
        )
        # Route 4 (`lounge_approach_multibeat`) 2-beat autonomous approach line
        entries.append(
            {
                "id": f"greet_mb_{cid}_01",
                "topic_id": "greeting",
                "character_ids": [cid],
                "archetypes": [arch],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": True,
                "text": (
                    "[happy] おつかれ、{second_person}。今少し時間ある？\n"
                    "[neutral] 次の予定の前に、ちょっと顔を見ておきたかったんだ。"
                    if is_casual
                    else "[happy] お疲れ様です、{second_person}。今お時間はよろしいでしょうか。\n"
                    "[neutral] 次の業務の前に一度ご挨拶しておきたくて伺いました。"
                ),
                "tags": ["greeting", "multibeat"],
            }
        )
        # Pure slot-free style anchor line (18..130 chars) for Tier-M `anchor_only` mode
        entries.append(
            {
                "id": f"anchor_{cid}_01",
                "topic_id": "status_check",
                "character_ids": [cid],
                "archetypes": [arch],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": (
                    f"[neutral] 今のところ問題ないよ。{ch['role_label']}としての準備はばっちりだから安心して。"
                    if is_casual
                    else f"[neutral] 現在の状態は良好です。{ch['role_label']}として次の任務にも万全の態勢で臨めます。"
                ),
                "tags": ["status", "style_anchor"],
            }
        )
        entries.append(
            {
                "id": f"mission_{cid}_01",
                "topic_id": "mission_brief",
                "character_ids": [cid],
                "archetypes": [arch],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": (
                    "[serious] 次の任務は油断できないね。{first_person}の方でも要点を押さえておくよ、{second_person}。"
                    if is_casual
                    else "[serious] 次の任務に向けて要点を整理しています。{first_person}から順にご報告します、{second_person}。"
                ),
                "tags": ["briefing"],
            }
        )
        entries.append(
            {
                "id": f"mission_mb_{cid}_01",
                "topic_id": "mission_brief",
                "character_ids": [cid],
                "archetypes": [arch],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": True,
                "text": (
                    "[serious] {second_person}、次の任務の段取りを少し共有していい？\n"
                    "[neutral] 準備の抜けがないように、今のうちに確認しておこう。"
                    if is_casual
                    else "[serious] {second_person}、次の任務の要点を共有してもよろしいでしょうか。\n"
                    "[neutral] 準備に漏れがないよう、今のうちに確認しておきたいのです。"
                ),
                "tags": ["briefing", "multibeat"],
            }
        )
        entries.append(
            {
                "id": f"comrade_{cid}_01",
                "topic_id": "comrade_memory",
                "character_ids": [cid],
                "archetypes": [arch],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": (
                    "[neutral] {comrade} のことならさっき見かけたよ。元気そうにしてたから大丈夫。"
                    if is_casual
                    else "[neutral] {comrade} でしたら先ほど見かけました。落ち着いた様子でしたのでご安心ください。"
                ),
                "tags": ["social"],
            }
        )
        entries.append(
            {
                "id": f"stats_{cid}_01",
                "topic_id": "combat_stats",
                "character_ids": [cid],
                "archetypes": [arch],
                "intimacy_min": 0,
                "intimacy_max": 3,
                "multibeat": False,
                "text": (
                    "[happy] {second_person}とはこれまで {sorties_together} 回も一緒に出撃したんだね。記録を見返すと頼もしいよ。"
                    if is_casual
                    else "[happy] {second_person}とはこれまで {sorties_together} 回ご一緒に出撃しました。確かな実績ですね。"
                ),
                "tags": ["stats"],
            }
        )
        for stid, skey, slabel, sunit in custom_stat_specs:
            entries.append(
                {
                    "id": f"{stid}_{cid}_01",
                    "topic_id": stid,
                    "character_ids": [cid],
                    "archetypes": [arch],
                    "intimacy_min": 0,
                    "intimacy_max": 3,
                    "multibeat": False,
                    "text": (
                        f"[happy] {{second_person}}との{slabel}はこれまで {{{skey}}} {sunit}だね。いい連携ができてるよ。"
                        if is_casual
                        else f"[happy] {{second_person}}との{slabel}はこれまで {{{skey}}} {sunit}になります。確かな積み重ねですね。"
                    ),
                    "tags": ["stats", skey],
                }
            )
        for cp_idx, phrase in enumerate(ch["catchphrases"][:2], start=1):
            clean_p = phrase if phrase.startswith("[") else f"[neutral] {phrase}"
            entries.append(
                {
                    "id": f"catch_{cid}_{cp_idx:02d}",
                    "topic_id": "greeting",
                    "character_ids": [cid],
                    "archetypes": [arch],
                    "intimacy_min": 0,
                    "intimacy_max": 3,
                    "multibeat": False,
                    "text": clean_p,
                    "tags": ["catchphrase"],
                }
            )

        fallback_contextual[cid] = [
            "[neutral] わかった、今の話を踏まえて答えるね。" if is_casual else "[neutral] 承知しました。今の状況を踏まえてお答えします。",
            "[serious] ちょっと整理させて。大事な話だから正確に答えるよ。"
            if is_casual
            else "[serious] 要点を確認しました。正確にお伝えします。",
        ]

    for sl in story_locks:
        fb_tid = str(sl.get("fallback_topic_id") or "").strip()
        if fb_tid:
            entries.append(
                {
                    "id": f"lock_{_slugify(fb_tid)}_01",
                    "topic_id": fb_tid,
                    "character_ids": [c["character_id"] for c in normalized_chars],
                    "archetypes": sorted({c["archetype"] for c in normalized_chars}),
                    "intimacy_min": 0,
                    "intimacy_max": 3,
                    "multibeat": False,
                    "text": "[serious] その件についてはまだ確認された報告が届いていません。確定してからお話しします。",
                    "tags": ["story_lock"],
                }
            )

    if isinstance(spec.get("topic_triggers"), Mapping):
        topic_triggers.update(dict(spec["topic_triggers"]))

    utterance_topic_map: dict[str, Any] = {
        "how are you holding up?": "status_check",
        "what is our next mission?": "mission_brief",
        "good to see you.": "greeting",
        "how many sorties have we flown together?": "combat_stats",
        "have you seen %s?": {"topic_id": "comrade_memory", "arg0_slot": "comrade"},
        "tell me about %s.": {"topic_id": "mission_brief", "arg0_slot": "mission"},
    }
    if isinstance(spec.get("utterance_topic_map"), Mapping):
        utterance_topic_map.update(dict(spec["utterance_topic_map"]))

    dialogue_bank: dict[str, Any] = {
        "schema_version": "2.0",
        "pack_id": pack_slug,
        "default_mode": dialogue_bank_mode,
        "contextual_bypass_signals": ["昨日", "さっき", "覚えてる", "なぜ"],
        "slot_translations": dict(spec.get("slot_translations") or {}),
        "utterance_topic_map": utterance_topic_map,
        "scene_direction_topics": [
            {"topic_id": "mission_brief", "keywords": ["mission", "briefing", "作戦", "任務"]},
            {"topic_id": "greeting", "keywords": []},
        ],
        "topic_triggers": topic_triggers,
        "entries": entries,
        "fallback_contextual": fallback_contextual,
    }

    # 5. Pre-check CJK purity (strict backtick-immune on RP payloads)
    for label, obj in (
        ("persona_rules", persona_rules),
        ("utterance_bridge", utterance_bridge),
        ("dialogue_bank", dialogue_bank),
    ):
        _assert_clean_cjk(
            json.dumps(obj, ensure_ascii=False),
            f"generated {label}",
            target_lang=target_lang,
            strict_backticks=True,
        )

    clean_lore_sections: list[tuple[str, str]] = []
    for st, sb in lore_sections:
        ct = _scrub_strict_text(scrubber, st)
        cb = _scrub_strict_text(scrubber, sb)
        _assert_clean_cjk(ct, f"lore title {ct!r}", target_lang=target_lang)
        _assert_clean_cjk(cb, f"lore body {ct!r}", target_lang=target_lang)
        clean_lore_sections.append((ct, cb))

    safe_display = _scrub_strict_text(scrubber, display_name.strip() or safe_mod_id)
    keywords_all = list(dict.fromkeys(
        [pack_slug, *domain_focus_keywords[:8], *[c["display_name"] for c in normalized_chars[:6]]]
    ))

    # 6. Atomically stage build -> 8-gate lint -> publish
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = (out_path.parent / f".stage_{out_path.name}_{uuid.uuid4().hex[:8]}").resolve()
    lora_info: dict[str, Any] | None = None
    try:
        with tempfile.TemporaryDirectory(prefix="ek_forge_rp_") as td:
            md_lines = [f"# {safe_display}\n\n{world_brief_ja}\n"]
            for idx, (st, sb) in enumerate(clean_lore_sections, start=1):
                md_lines.append(f"## {idx}. {st}\n\n{sb}\n")
            md_file = Path(td) / f"{pack_slug}_lore.md"
            md_file.write_text("\n".join(md_lines), encoding="utf-8")

            compile_rep = compile_aimod_fast(
                input_paths=[md_file],
                out_mod_dir=stage_dir,
                mod_id=safe_mod_id,
                display_name=safe_display,
                override_mode=override_mode,
                keywords=keywords_all[:16],
            )

        rep_json_p = stage_dir / "compile_report.json"
        if rep_json_p.is_file():
            rep_json_p.write_text(
                _scrub_strict_text(scrubber, rep_json_p.read_text(encoding="utf-8")),
                encoding="utf-8",
            )
        docs_db = stage_dir / "memory" / "docs.db"
        if docs_db.is_file():
            conn = sqlite3.connect(str(docs_db))
            try:
                conn.execute("UPDATE chunks SET source_uri = ?", (f"roleplay_world://{pack_slug}",))
                conn.commit()
            finally:
                conn.close()
            _finalize_sqlite_delete_mode(docs_db)

        (stage_dir / "persona_rules.json").write_text(
            json.dumps(persona_rules, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (stage_dir / "utterance_bridge.json").write_text(
            json.dumps(utterance_bridge, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (stage_dir / "dialogue_bank.json").write_text(
            json.dumps(dialogue_bank, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        manifest = json.loads((stage_dir / "manifest.json").read_text(encoding="utf-8"))
        if with_lora:
            from scripts.mod_studio import build_studio_cartridges

            with tempfile.TemporaryDirectory(prefix="ek_rp_lora_") as td_l:
                td_path = Path(td_l)
                rec_path = td_path / "rp_lora_recipe.json"
                lora_out = td_path / "lora_stage.aimod"
                seed_ex = [
                    {
                        "user": f"{normalized_chars[0]['display_name']}、今の状況を教えて。",
                        "verified_facts": [f"{normalized_chars[0]['display_name']}の担当役職は{normalized_chars[0]['role_label']}、警戒番号CODE-01。"],
                        "assistant_target": f"{normalized_chars[0]['display_name']}です。担当は{normalized_chars[0]['role_label']}、警戒番号CODE-01の状況を報告します。",
                        "assistant_neutral_contrast": f"担当役職は{normalized_chars[0]['role_label']}で、警戒番号はCODE-01です。",
                    },
                    {
                        "user": "次の作戦手順を確認したい。",
                        "verified_facts": ["作戦コードOP-102は午前08時に開始、所要時間は45分。"],
                        "assistant_target": "作戦コードOP-102は午前08時に開始し、所要時間は45分です。準備を進めましょう。",
                        "assistant_neutral_contrast": "作戦コードOP-102は午前08時開始で所要時間は45分です。",
                    },
                    {
                        "user": "少し休まないか？",
                        "verified_facts": [],
                        "assistant_target": "ありがとうございます。少し息を整えてからまた戻りましょう。",
                        "assistant_neutral_contrast": "ありがとうございます。少し休憩してから戻ります。",
                    },
                    {
                        "user": "最近の調子はどう？",
                        "verified_facts": [],
                        "assistant_target": "順調ですよ。いつでも次の任務に入れる状態です。",
                        "assistant_neutral_contrast": "状態は良好で、次の任務に対応できます。",
                    },
                ]
                recipe_obj = {
                    "schema_version": "1.0",
                    "mod_id": safe_mod_id,
                    "version": "1.0.0",
                    "display_name": safe_display,
                    "description": world_brief_ja,
                    "slot_role": "base_lang",
                    "default_alpha": 0.75,
                    "cvec_weight": 0.05,
                    "override_mode": override_mode,
                    "activation": {"keywords": keywords_all[:8], "min_cosine_sim": 0.25},
                    "knowledge_docs": [],
                    "voice_guidelines": {
                        "style_name": safe_display,
                        "opening_anchors": [],
                        "closing_anchors": [],
                        "rules": ["[VERIFIED_FACTS] の数値を改変しない。", "簡体字中国語を混入させない。"],
                        "compact_header": world_brief_ja,
                    },
                    "seed_examples": seed_ex,
                }
                rec_path.write_text(json.dumps(recipe_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                b_res = build_studio_cartridges(
                    [(rec_path, lora_out)],
                    backend=lora_backend,
                    expand_count=0,
                    install_shelf=False,
                    force=True,
                    train_steps=16,
                    include_tier_m=include_tier_m,
                )
                shutil.copytree(lora_out / "adapters", stage_dir / "adapters")
                lora_mf = json.loads((lora_out / "manifest.json").read_text(encoding="utf-8"))
                lora_comps = lora_mf.get("components") or {}
                if "sidecar_lora" in lora_comps:
                    manifest.setdefault("components", {})["sidecar_lora"] = lora_comps["sidecar_lora"]
                if "persona_cvec" in lora_comps:
                    manifest.setdefault("components", {})["persona_cvec"] = lora_comps["persona_cvec"]
                manifest["target_abi"] = lora_mf.get("target_abi", manifest.get("target_abi", {}))
                lora_info = (b_res.get("cartridges") or [{}])[0]

        manifest["mod_kind"] = "roleplay_world"
        manifest["model_aliases"] = sorted({pack_slug, safe_mod_id})
        manifest.setdefault("permissions", {})["network"] = "LOCAL_STRICT"
        manifest["permissions"]["pure_data_only"] = True
        comps = manifest.setdefault("components", {})
        comps["persona_rules"] = {"path": "persona_rules.json"}
        comps["utterance_bridge"] = {"path": "utterance_bridge.json"}
        comps["dialogue_bank"] = {"path": "dialogue_bank.json", "mode": dialogue_bank_mode}
        from poc_a_router.abi_v1_contract import stamp_manifest_v1

        manifest = stamp_manifest_v1(manifest, schema_v1=True)
        (stage_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

        AimodLoader.verify_pure_data_safety(stage_dir)
        lint_report = lint_aimod(stage_dir, min_l2_recall=min_l2_recall, target_lang=target_lang)
        if not lint_report["passed"]:
            raise ValueError(
                f"Forged roleplay_world pack failed 8-gate lint-mod: {lint_report['errors'][:5]}"
            )

        atomic_publish_staged_dir(stage_dir, out_path)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    lint_report["target_name"] = out_path.name
    zip_info: dict[str, Any] | None = None
    if export_zip:
        zb, zsha = _build_aimod_zip_bytes(out_path)
        zp = out_path.with_name(f"{out_path.name}.zip")
        zp.write_bytes(zb)
        zip_info = {"path": str(zp), "size_bytes": len(zb), "sha256": zsha}

    return {
        "status": "ok",
        "pack_kind": "roleplay_world",
        "mod_id": safe_mod_id,
        "display_name": safe_display,
        "out_dir": str(out_path),
        "character_count": len(normalized_chars),
        "dialogue_entry_count": len(entries),
        "lore_sections": len(clean_lore_sections),
        "with_lora": bool(with_lora),
        "lora_info": lora_info,
        "compile_report": dict(compile_rep.__dict__),
        "lint_report": lint_report,
        "zip_package": zip_info,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# =============================================================================
# Pack 3: `persona_skill` (Delegates to `mod_studio.py` + Atomic Staging + 8-Gate Lint)
# =============================================================================


def forge_persona_skill_pack(
    *,
    recipe_path: str | Path,
    out_mod_dir: str | Path,
    backend: str = "cpu-fast",
    expand_count: int = 0,
    train_steps: int = 320,
    include_tier_m: bool = False,
    target_profiles: Sequence[str] | None = None,
    install_shelf: bool = False,
    export_zip: bool = False,
    target_lang: str = "ja",
) -> dict[str, Any]:
    """Forge a `persona_skill` cartridge via `mod_studio.py` and verify all 8 lint gates."""
    t0 = time.perf_counter()
    from scripts.mod_studio import DEFAULT_MODS_SHELF_DIR, build_studio_cartridges

    out_path = validate_safe_aimod_out_dir(out_mod_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = (out_path.parent / f".stage_{out_path.name}_{uuid.uuid4().hex[:8]}").resolve()
    try:
        res = build_studio_cartridges(
            [(Path(recipe_path).resolve(), stage_dir)],
            backend=backend,
            expand_count=int(expand_count),
            install_shelf=False,
            force=True,
            train_steps=int(train_steps),
            target_profiles=list(target_profiles) if target_profiles else None,
            include_tier_m=bool(include_tier_m),
        )
        mf_ps = stage_dir / "manifest.json"
        if mf_ps.is_file():
            from poc_a_router.abi_v1_contract import stamp_manifest_v1

            ps_manifest = stamp_manifest_v1(json.loads(mf_ps.read_text(encoding="utf-8")), schema_v1=True)
            mf_ps.write_text(json.dumps(ps_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        lint_report = lint_aimod(stage_dir, target_lang=target_lang)
        if not lint_report["passed"]:
            raise ValueError(
                f"Forged persona_skill pack failed 8-gate lint-mod: {lint_report['errors'][:5]}"
            )
        atomic_publish_staged_dir(stage_dir, out_path)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    if install_shelf:
        shelf_root = DEFAULT_MODS_SHELF_DIR.resolve()
        shelf_root.mkdir(parents=True, exist_ok=True)
        dst_shelf = validate_safe_aimod_out_dir(shelf_root / out_path.name)
        if dst_shelf != out_path:
            s_stage = (shelf_root / f".stage_{dst_shelf.name}_{uuid.uuid4().hex[:8]}").resolve()
            try:
                shutil.copytree(out_path, s_stage)
                atomic_publish_staged_dir(s_stage, dst_shelf)
            finally:
                if s_stage.exists():
                    shutil.rmtree(s_stage, ignore_errors=True)

    lint_report["target_name"] = out_path.name
    zip_info: dict[str, Any] | None = None
    if export_zip:
        zb, zsha = _build_aimod_zip_bytes(out_path)
        zp = out_path.with_name(f"{out_path.name}.zip")
        zp.write_bytes(zb)
        zip_info = {"path": str(zp), "size_bytes": len(zb), "sha256": zsha}

    cart = (res.get("cartridges") or [{}])[0]
    return {
        "status": "ok",
        "pack_kind": "persona_skill",
        "mod_id": cart.get("mod_id", ""),
        "display_name": cart.get("display_name", ""),
        "out_dir": str(out_path),
        "studio_result": res,
        "lint_report": lint_report,
        "zip_package": zip_info,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# =============================================================================
# Pack 4: `model_roster` Turnkey Auto-Forge (JSON/CSV -> Pure-Data Roster + Lint)
# =============================================================================


def _load_roster_cards(
    *,
    workers_path: str | Path | None = None,
    workers: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    raw_items: list[dict[str, Any]] = []
    if workers is not None:
        raw_items.extend(dict(w) for w in workers)
    if workers_path is not None:
        wp = Path(workers_path).resolve()
        if not wp.is_file():
            raise FileNotFoundError(f"Workers definition file not found: {wp}")
        if wp.suffix.lower() == ".csv":
            with wp.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    raw_items.append(
                        {
                            "agent_id": str(row.get("agent_id") or "").strip(),
                            "display_name": str(row.get("display_name") or row.get("agent_id") or "").strip(),
                            "tier": int(row.get("tier") or 2),
                            "protocol": str(row.get("protocol") or "openai_chat_v1").strip(),
                            "endpoint": str(row.get("endpoint") or "http://127.0.0.1:8080/v1").strip(),
                            "privacy_level": str(row.get("privacy_level") or "LOCAL_STRICT").strip().upper(),
                            "capabilities": {
                                "domains": _split_list_field(row.get("domains") or "general"),
                                "modalities_in": _split_list_field(row.get("modalities_in") or "text"),
                                "modalities_out": _split_list_field(row.get("modalities_out") or "text"),
                                "max_context_tokens": int(row.get("max_context_tokens") or 8192),
                                "max_cloud_friction": float(row.get("max_cloud_friction") or 0.5),
                                "tags": _split_list_field(row.get("tags")),
                            },
                            "performance_profile": {
                                "quality_tier": int(row.get("quality_tier") or 3),
                                "avg_ttft_ms": float(row.get("avg_ttft_ms") or 250.0),
                                "avg_tok_per_sec": float(row.get("avg_tok_per_sec") or 40.0),
                                "cost_per_1k_tokens_usd": float(row.get("cost_per_1k_tokens_usd") or 0.0),
                                "wake_on_demand": _bool_field(row.get("wake_on_demand"), default=False),
                            },
                        }
                    )
        else:
            parsed = json.loads(wp.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                parsed = parsed.get("cards", parsed.get("workers", []))
            if not isinstance(parsed, list):
                raise ValueError("Workers JSON must be a list or dict with 'cards'/'workers'")
            raw_items.extend(dict(x) for x in parsed if isinstance(x, Mapping))
    if not raw_items:
        raise ValueError("At least one worker card is required for model_roster forge")
    return raw_items


def forge_model_roster_pack(
    *,
    mod_id: str,
    out_mod_dir: str | Path,
    workers_path: str | Path | None = None,
    workers: Sequence[Mapping[str, Any]] | None = None,
    version: str = "1.0.0",
    override_mode: str = "replace",
    description: str = "Pure-data model roster cartridge defining delegable specialist workers.",
    include_l2_summary: bool = True,
    export_zip: bool = False,
    target_lang: str = "ja",
) -> dict[str, Any]:
    """Forge a pure-data `model_roster.aimod` from JSON/CSV and verify all 8 lint gates."""
    t0 = time.perf_counter()
    safe_mod_id = _validate_mod_id(mod_id)
    out_path = validate_safe_aimod_out_dir(out_mod_dir)
    cards = _load_roster_cards(workers_path=workers_path, workers=workers)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = (out_path.parent / f".stage_{out_path.name}_{uuid.uuid4().hex[:8]}").resolve()
    try:
        build_model_roster_aimod(
            cards,
            stage_dir,
            mod_id=safe_mod_id,
            version=version,
            override_mode=override_mode,
            description=description,
            include_l2_summary=include_l2_summary,
        )
        mf_mr = stage_dir / "manifest.json"
        if mf_mr.is_file():
            from poc_a_router.abi_v1_contract import stamp_manifest_v1

            mr_manifest = stamp_manifest_v1(json.loads(mf_mr.read_text(encoding="utf-8")), schema_v1=True)
            mf_mr.write_text(json.dumps(mr_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        lint_report = lint_aimod(stage_dir, target_lang=target_lang)
        if not lint_report["passed"]:
            raise ValueError(
                f"Forged model_roster pack failed 8-gate lint-mod: {lint_report['errors'][:5]}"
            )

        atomic_publish_staged_dir(stage_dir, out_path)
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    lint_report["target_name"] = out_path.name
    zip_info: dict[str, Any] | None = None
    if export_zip:
        zb, zsha = _build_aimod_zip_bytes(out_path)
        zp = out_path.with_name(f"{out_path.name}.zip")
        zp.write_bytes(zb)
        zip_info = {"path": str(zp), "size_bytes": len(zb), "sha256": zsha}

    return {
        "status": "ok",
        "pack_kind": "model_roster",
        "mod_id": safe_mod_id,
        "out_dir": str(out_path),
        "worker_count": len(cards),
        "lint_report": lint_report,
        "zip_package": zip_info,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
