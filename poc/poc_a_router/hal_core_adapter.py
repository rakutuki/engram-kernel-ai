"""Zero-HTTP Direct LocalCoreInterface Adapter connecting HostRouterFSM to IEngineBackend.

Directly bridges HostRouterFSM <-> OpenVINOEngineBackend (NPU/GPU) or any IEngineBackend
without HTTP serialization overhead, reusing the verified Stage-1/Stage-1C/Stage-3 prompt,
JSON coercer, Prompt-Echo shield, and CVec phase-gate policy:
- decide() -> cvec_phase_gate=False (0-ULP CVec bypass for strict JSON/API triage)
- synthesize_with_persona() -> cvec_phase_gate=True (surface voice generation)
"""

from __future__ import annotations

import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, Iterator, Mapping, Sequence

from ek_core.egm_mmap import LookupResult
from ek_core.engine_hal import EngramInput256, IEngineBackend, OpenVINOEngineBackend, StepOutput, TokenSpan
from ek_core.slim_db import SearchHit, SlimHybridDB

from .agent_matcher import DelegationRequirement, PrivacyLevel
from .host_fsm import ActionType, MicroDecisionFrame
from .openai_core_adapter import (
    DEFAULT_PERSONA_MODS,
    _TRIAGE_SYSTEM_PROMPT,
    contains_prompt_echo,
    extract_clean_json_object,
    strip_think_tags,
)


def _char_trigrams(text: str, cap: int = 700) -> set[str]:
    compact = "".join((text or "")[:cap].lower().split())
    if len(compact) < 3:
        return {compact} if compact else set()
    return {compact[i : i + 3] for i in range(len(compact) - 2)}


def _extract_coverage_terms(query_text: str) -> list[str]:
    """Extract normalized salient query terms (ASCII symbols + Katakana + 2+ Kanji compounds)."""
    long_terms, _ = SlimHybridDB.extract_fts_query_terms(query_text)
    short_terms = SlimHybridDB._extract_short_cjk_compounds(query_text, include_decomposed=True)
    seen: set[str] = set()
    terms: list[str] = []
    for raw in (*long_terms, *short_terms):
        t = raw.strip().lower()
        if len(t) < 2 or t in seen:
            continue
        seen.add(t)
        terms.append(t)
    return terms


def is_grounded_conceptual_symbol(
    sym: str,
    l2_full_low: str,
    query_terms: Sequence[str],
) -> bool:
    """Return True iff `sym` is a pure single-case conceptual snake_case label grounded in L2.

    Resolves false abstentions on conceptual attribute phrases such as `SLOT_SIZE` when all
    constituent words (`slot`, `size`) and at least one distinct query subject term (e.g. `egm`,
    `magic`) appear in `l2_full_low`, while strictly preserving 100% blocking of error codes
    (`ERR_*`), versioned/numeric symbols (`*V99`, `*0x...`), and CamelCase SDK symbols
    (`ZephyrMesh_AttachFence`, `VeloxSwarmBuffer_Teleport`).
    """
    if "_" not in sym or not l2_full_low:
        return False
    # 1. No digits (blocks ERR_AFX_9999, BakeLodV99, TeleportQuantum99, CSR_*_0x7A01, etc.)
    if any(ch.isdigit() for ch in sym):
        return False
    # 2. Never exempt synthetic/error code symbols
    if sym.upper().startswith("ERR_"):
        return False
    # 3. Every raw segment must be pure single-case ASCII letters, with >= 2 parts of len >= 3
    raw_segs = [seg for seg in sym.split("_") if seg]
    if len(raw_segs) < 2:
        return False
    if not all(seg.isascii() and seg.isalpha() and (seg.isupper() or seg.islower()) for seg in raw_segs):
        return False
    parts = [p for p in raw_segs if len(p) >= 3]
    if len(parts) < 2:
        return False
    # 4. Every constituent part must appear in L2 evidence
    part_lows = {p.lower() for p in parts}
    if not all(p in l2_full_low for p in part_lows):
        return False
    # 5. At least one distinct subject/coverage term from user_query must also appear in L2
    sym_low = sym.lower()
    raw_lows = {s.lower() for s in raw_segs}
    for term in query_terms:
        tl = (term or "").strip().lower()
        if len(tl) < 2 or tl == sym_low or tl in raw_lows or tl in part_lows:
            continue
        if tl in l2_full_low:
            return True
    return False


_INTERNAL_CAMEL_RE = re.compile(r"[a-z][A-Z]")
_NUMBERED_STD_RE = re.compile(r"\b(RFC|ISO|IEEE)\s*[-:#]?\s*(\d{3,6})\b", re.IGNORECASE)
_TECH_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{6,}\b")


def _is_technical_identifier(tok: str) -> bool:
    """Return True iff `tok` has structural markers of a technical/API identifier."""
    if "_" in tok:
        return True
    if any(ch.isdigit() for ch in tok):
        return True
    if _INTERNAL_CAMEL_RE.search(tok):
        return True
    return False


def _is_edit_distance_one(a: str, b: str) -> bool:
    """Return True iff exact Damerau-Levenshtein edit distance between `a` and `b` is 1."""
    la, lb = len(a), len(b)
    if a == b or abs(la - lb) > 1:
        return False
    # Find first mismatch index
    n_min = la if la < lb else lb
    i = 0
    while i < n_min and a[i] == b[i]:
        i += 1
    if la == lb:
        # Single substitution
        if a[i + 1 :] == b[i + 1 :]:
            return True
        # Single adjacent transposition
        if i + 1 < la and a[i] == b[i + 1] and a[i + 1] == b[i] and a[i + 2 :] == b[i + 2 :]:
            return True
        return False
    if la + 1 == lb:
        # 1 missing character in `a`
        return a[i:] == b[i + 1 :]
    # 1 extra character in `a`
    return a[i + 1 :] == b[i:]


def repair_grounded_identifier_typos(
    generated_text: str,
    verified_facts: Sequence[str],
    user_query: str = "",
) -> str:
    """Deterministically repair unique 1-char typos in technical identifiers against `verified_facts`.

    Zero-hallucination guarantee:
    - Candidate canonical identifiers come EXCLUSIVELY from `verified_facts` (length >= 8 with
      underscore, digit, or internal CamelCase transitions).
    - Tokens already appearing verbatim in `verified_facts` or `user_query`, `<REDACTED_SECRET_n>`
      placeholders, normal prose words, and ambiguous multi-match tokens are never altered.
    - Replaces only when exact Damerau-Levenshtein edit distance == 1 to uniquely 1 canonical
      identifier sharing case-pattern & anchor affinity.
    """
    if not generated_text or not verified_facts:
        return generated_text

    facts_blob = "\n".join(str(f) for f in verified_facts if f)
    if not facts_blob:
        return generated_text

    fact_tokens = _TECH_IDENT_RE.findall(facts_blob)
    if not fact_tokens:
        return generated_text

    canonical_ids: set[str] = set()
    known_exact: set[str] = set(fact_tokens)
    for tok in fact_tokens:
        if len(tok) >= 8 and (not tok.startswith("REDACTED_SECRET_")) and _is_technical_identifier(tok):
            canonical_ids.add(tok)
    if not canonical_ids:
        return generated_text

    if user_query:
        known_exact.update(_TECH_IDENT_RE.findall(user_query))

    # Index canonical IDs by length for O(1) candidate lookup (exact + normalized for >=10-char IDs)
    by_len: dict[int, list[str]] = {}
    norm_by_len: dict[int, list[tuple[str, str]]] = {}
    for cid in canonical_ids:
        by_len.setdefault(len(cid), []).append(cid)
        cid_norm = cid.replace("_", "").lower()
        if len(cid_norm) >= 10:
            norm_by_len.setdefault(len(cid_norm), []).append((cid_norm, cid))

    def _same_case_affinity(tok: str, cand: str) -> bool:
        if cand.isupper() != tok.isupper():
            return False
        if cand.islower() != tok.islower():
            return False
        # Require either prefix-2 or suffix-3 anchor match (prevents unrelated short-stem swaps)
        return (tok[:2] == cand[:2]) or (tok[-3:] == cand[-3:])

    def _replace_match(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok in known_exact or tok.startswith("REDACTED_SECRET_"):
            return tok
        if not _is_technical_identifier(tok):
            return tok
        tlen = len(tok)
        matches: list[str] = []
        for clen in (tlen - 1, tlen, tlen + 1):
            for cand in by_len.get(clen, ()):
                if _same_case_affinity(tok, cand) and _is_edit_distance_one(tok, cand):
                    matches.append(cand)
                    if len(matches) > 1:
                        return tok
        if len(matches) == 1:
            return matches[0]
        # Secondary pass for long (>=10-char) identifiers when a small quantized model drifts
        # CamelCase <-> snake_case alongside at most 1 edit (e.g. `vkcmd_pipeline_barrider2`).
        tnorm = tok.replace("_", "").lower()
        nlen = len(tnorm)
        if nlen >= 10:
            n_matches: list[str] = []
            for clen in (nlen - 1, nlen, nlen + 1):
                for cid_norm, cid in norm_by_len.get(clen, ()):
                    if (tnorm[:2] == cid_norm[:2] or tnorm[-3:] == cid_norm[-3:]) and (
                        tnorm == cid_norm or _is_edit_distance_one(tnorm, cid_norm)
                    ):
                        n_matches.append(cid)
                        if len(n_matches) > 1:
                            return tok
            if len(n_matches) == 1:
                return n_matches[0]
        return tok

    return _TECH_IDENT_RE.sub(_replace_match, generated_text)


def _strip_duplicate_heading(title: str, snippet: str) -> str:
    """Remove a leading markdown `#` heading line if it merely duplicates `title`."""
    body = (snippet or "").strip()
    if not body or not title:
        return body
    clean_title = title.split("::", 1)[1].strip() if "::" in title else title.strip()
    lines = body.splitlines()
    if lines and lines[0].lstrip().startswith("#"):
        head_txt = lines[0].lstrip("#").strip()
        if head_txt and (head_txt == clean_title or clean_title in head_txt or head_txt in clean_title):
            rest = "\n".join(lines[1:]).lstrip()
            if rest:
                return rest
    return body


def _format_clean_fact_item(hit: SearchHit, snippet: str) -> str:
    """Format an L2 snippet without `[chunk_id | ...]` square-bracket headers that trigger 1.7B echo."""
    raw_title = (hit.title or "").strip()
    clean_title = raw_title.split("::", 1)[1].strip() if "::" in raw_title else raw_title
    body = _strip_duplicate_heading(raw_title, snippet)
    if clean_title:
        return f"({clean_title}) {body}"
    return body


_PAYLOAD_IDENT_RE = re.compile(r"\b[A-Za-z0-9_][A-Za-z0-9_.\-]{2,}\b")
_FENCED_CODE_BLOCK_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_INLINE_DEF_RE = re.compile(
    r"\b(?:async\s+def|def|class|function)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_JSON_OBJECT_LITERAL_RE = re.compile(r"\{[^{}]*\"[^\"]+\"\s*:[^{}]*\}", re.DOTALL)
_LOG_LINE_CUE_RE = re.compile(
    r"(?:\b(?:ERROR|WARN|WARNING|INFO|DEBUG|CRITICAL|FATAL|TRACE|Exception|Traceback|HTTP\s*[45]\d{2}|status\s*=|code\s*=|retry\s*=|timeout\s*=|err\s*=)\b|"
    r"\[\s*(?:ERROR|WARN|INFO|DEBUG|CRITICAL)\s*\]|"
    r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}|"
    r"\b[a-z][a-z0-9_]{2,}=[A-Za-z0-9_.\-/]+)",
    re.IGNORECASE,
)
_TEXT_TRANSFORM_TASK_RE = re.compile(
    r"(?:翻訳して|和訳して|英訳して|日本語にして|英語にして|日本語に訳|英語に訳|"
    r"要約して|まとめて|簡潔にまとめ|箇条書きにして|"
    r"json(?:形式|オブジェクト|データ)?(?:で|に|を)(?:抽出|変換|整形|出力)|"
    r"以下の(?:メモ|ログ|エラーログ|文章|テキスト|英文|記事|データ|メール|議事録)|"
    r"次の(?:メモ|ログ|エラーログ|文章|テキスト|英文|データ)|"
    r"\b(?:translate|summarize|extract\s+json|parse\s+the\s+following)\b)",
    re.IGNORECASE,
)
_QUOTED_PAYLOAD_RE = re.compile(r"(?:「([^「」]{8,})」|『([^『』]{8,})』|\"([^\"]{8,})\")", re.DOTALL)
_SELF_CONTAINED_LOCAL_TASK_RE = re.compile(
    r"(?:json(?:形式|オブジェクト|データ)?(?:で|に|を)(?:抽出|変換|整形|出力)|"
    r"(?:エラー)?ログ.{0,20}(?:要約|まとめ|原因を整理|簡潔に説明)|"
    r"(?:翻訳して|和訳して|英訳して|日本語に訳|英語に訳|日本語にして|英語にして)|"
    r"以下の(?:メモ|テキスト|文章|ログ|エラーログ|英文).{0,28}(?:要約|翻訳|和訳|英訳|抽出|整形)|"
    r"次の(?:メモ|テキスト|文章|ログ|エラーログ|英文).{0,28}(?:要約|翻訳|和訳|英訳|抽出|整形))",
    re.IGNORECASE,
)
_LOCAL_STRICT_POLICY_RE = re.compile(
    r"(?:local_strict|社内機密|外部送信禁止|クラウド送信禁止|クラウド禁止|社外秘|機密のため外部|外部クラウド禁止)",
    re.IGNORECASE,
)
_VISION_QUERY_RE = re.compile(
    r"(?:スクリーンショット|添付(?:された)?画像|この画像|画像(?:を|から)(?:確認|解析|読み取|分析|説明)|"
    r"uiレイアウト|画面レイアウト|画面の(?:レイアウト|崩れ|スクリーンショット)|ocr|screenshot|attached\s+image)",
    re.IGNORECASE,
)
_MATH_REASONING_RE = re.compile(
    r"(?:ベイズ|有病率|偽陽性|偽陰性|感度.{0,20}特異度|事後確率|条件付き確率|"
    r"組み合わせ.{0,12}(?:計算|何通り|求め)|何通り(?:ある|か)|厳密に証明|数学的帰納法|"
    r"\b(?:bayes|posterior\s+probability|conditional\s+probability|combinatorics|formal\s+proof)\b)",
    re.IGNORECASE,
)
_CODE_DEBUG_ACTION_RE = re.compile(
    r"(?:バグを(?:修正|特定|直|見つけ)|不具合を(?:修正|特定|直)|競合状態|デッドロック|データ競合|"
    r"オフバイワン|off-by-one|race\s*condition|deadlock|fix\s+(?:the\s+)?bug|debug\s+this|"
    r"コード.{0,16}(?:修正|バグ|リファクタ))",
    re.IGNORECASE,
)
_ARCH_DESIGN_RE = re.compile(
    r"(?:(?:分散|マイクロサービス|高可用|マルチリージョン).{0,20}(?:アーキテクチャ|設計|トレードオフ)|"
    r"アーキテクチャ.{0,12}(?:トレードオフ|設計提案|比較設計)|"
    r"(?:トレードオフ|設計案).{0,16}(?:アーキテクチャ|分散システム)|"
    r"distributed\s+architecture\s+trade[- ]?off)",
    re.IGNORECASE,
)
_SECURITY_AUDIT_RE = re.compile(
    r"(?:owasp|セキュリティ監査|脆弱性監査|外部監査|コンプライアンス監査|機密コード監査|"
    r"セキュリティレビュー|security\s+audit|compliance\s+audit|public_safe|クラウド監査|tier-?3)",
    re.IGNORECASE,
)
_SUMMARIZE_LONG_RE = re.compile(
    r"(?:議事録|長文|ドキュメント|レポート|記事).{0,20}(?:要約|ダイジェスト|まとめ|整理)|"
    r"(?:要約して|ダイジェストを作成|要点をまとめ)",
    re.IGNORECASE,
)


def _extract_user_supplied_payload_symbols(user_query: str) -> set[str]:
    """Identify code/log/JSON/source-text symbols supplied BY the user as input data to transform.

    Never marks standalone external API / RFC specification queries (e.g.
    "NtSetHolographicPageQuotaEx の仕様は？" or "RFC 99999 とは？") as user-supplied payloads,
    preserving 100% fictional-API abstention.
    """
    q = user_query or ""
    if not q.strip():
        return set()

    payload_syms: set[str] = set()

    def _collect(segment: str) -> None:
        for tok in _PAYLOAD_IDENT_RE.findall(segment or ""):
            payload_syms.add(tok)
            if "." in tok:
                for part in tok.split("."):
                    if len(part) >= 3:
                        payload_syms.add(part)

    # 1. Fenced code blocks (```...```) and inline def/class/function declarations
    for m in _FENCED_CODE_BLOCK_RE.finditer(q):
        _collect(m.group(1))
    for m in _INLINE_DEF_RE.finditer(q):
        payload_syms.add(m.group(1))
        line_end = q.find("\n", m.start())
        _collect(q[m.start() : (line_end if line_end != -1 else len(q))])

    # 2. JSON object literals ({ "key": "val", ... })
    for m in _JSON_OBJECT_LITERAL_RE.finditer(q):
        _collect(m.group(0))

    # 3. Log / telemetry / stack-trace lines
    for line in q.splitlines():
        if _LOG_LINE_CUE_RE.search(line):
            _collect(line)

    # 4. Source text supplied to translation / summarization / JSON extraction tasks
    if _TEXT_TRANSFORM_TASK_RE.search(q):
        for m in _QUOTED_PAYLOAD_RE.finditer(q):
            seg = m.group(1) or m.group(2) or m.group(3) or ""
            _collect(seg)
        lines = q.splitlines()
        if len(lines) >= 2:
            for ln in lines[1:]:
                _collect(ln)
        for sep in ("：", ":"):
            idx = q.find(sep)
            if 0 <= idx < len(q) - 4:
                _collect(q[idx + 1 :])

    return payload_syms


def _is_self_contained_local_text_task(user_query: str) -> bool:
    """Detect short (<=1200 chars) self-contained text/log/JSON/translation tasks tractable on 1.7B NPU."""
    q = (user_query or "").strip()
    if not q or len(q) > 1200:
        return False
    if _is_17b_ceiling_delegation_task(q, has_image_input=False):
        return False
    if _is_explicit_external_delegation_query(q):
        return False
    if _SELF_CONTAINED_LOCAL_TASK_RE.search(q):
        return True
    if _TEXT_TRANSFORM_TASK_RE.search(q) and (
        bool(_LOG_LINE_CUE_RE.search(q))
        or bool(_JSON_OBJECT_LITERAL_RE.search(q))
        or bool(_QUOTED_PAYLOAD_RE.search(q))
        or ("\n" in q)
        or (":" in q)
        or ("：" in q)
    ):
        return True
    return False


def _is_17b_ceiling_delegation_task(user_query: str, *, has_image_input: bool = False) -> bool:
    """Detect tasks beyond standalone 1.7B precision/modality ceiling requiring specialist delegation."""
    q = (user_query or "").strip()
    if has_image_input or _VISION_QUERY_RE.search(q):
        return True
    if _MATH_REASONING_RE.search(q):
        return True
    if _SECURITY_AUDIT_RE.search(q):
        return True
    if _ARCH_DESIGN_RE.search(q):
        return True
    has_code_payload = bool(_FENCED_CODE_BLOCK_RE.search(q) or _INLINE_DEF_RE.search(q))
    if has_code_payload and _CODE_DEBUG_ACTION_RE.search(q):
        return True
    if _CODE_DEBUG_ACTION_RE.search(q) and any(
        k in q.lower() for k in ("async", "await", "race", "deadlock", "競合", "デッドロック", "アルゴリズム", "python", "コード")
    ):
        return True
    if len(q) > 1500 and _SUMMARIZE_LONG_RE.search(q):
        return True
    return False


def _extract_missing_l2_symbols(
    user_query: str,
    l2_evidence: Sequence[SearchHit],
    q_terms: Sequence[str],
) -> list[str]:
    """Return technical symbols / numbered standards from `user_query` absent from `l2_evidence`."""
    if not l2_evidence:
        return []
    _, q_syms = SlimHybridDB.extract_fts_query_terms(user_query)
    l2_full_low = "\n".join(f"{h.title}\n{h.content}" for h in l2_evidence).lower()
    payload_syms_low = {s.lower() for s in _extract_user_supplied_payload_symbols(user_query)}
    missing_syms: list[str] = []
    seen_low: set[str] = set()

    for sym in q_syms:
        if len(sym) < 6:
            continue
        if sym.lower() in payload_syms_low:
            continue
        # Only treat genuine code/API identifiers (_, ., digits, or internal CamelCase) as missing symbols;
        # skip plain hyphenated English prose (e.g. "Load-Order", "Read-Only") while keeping
        # CamelCase hyphenated identifiers (e.g. "CustomEngine-X").
        if (
            "-" in sym
            and not any(ch in sym for ch in ("_", "."))
            and not any(ch.isdigit() for ch in sym)
            and not any(_INTERNAL_CAMEL_RE.search(seg) for seg in sym.split("-"))
        ):
            continue
        if sym.lower() in l2_full_low:
            continue
        if "." in sym:
            parts = [p for p in sym.split(".") if len(p) >= 3]
            if parts and all(p.lower() in l2_full_low for p in parts):
                continue
        if is_grounded_conceptual_symbol(sym, l2_full_low, q_terms):
            continue
        sl = sym.lower()
        if sl not in seen_low:
            seen_low.add(sl)
            missing_syms.append(sym)

    # Also detect explicitly queried numbered standards (e.g. RFC 99842, ISO 99999) absent from L2
    for m in _NUMBERED_STD_RE.finditer(user_query or ""):
        std_kind = m.group(1).upper()
        std_num = m.group(2)
        if std_num not in l2_full_low:
            label = f"{std_kind} {std_num}"
            if label.lower() in payload_syms_low:
                continue
            if label.lower() not in seen_low:
                seen_low.add(label.lower())
                missing_syms.append(label)

    return missing_syms


_TOP_BULLET_RE = re.compile(r"^(?:\d+\.\s+|[-*]\s+)")


def _focus_chunk_content(
    user_query: str,
    content: str,
    *,
    query_terms: Sequence[str],
    specific_syms: Sequence[str],
    uncovered_terms: set[str],
    is_prohib: bool,
    max_chars: int,
) -> str:
    """Generic bullet/section focus filter that trims unrelated sibling bullets from long prose chunks.

    Preserves short chunks (<= 480 chars) and fenced code blocks verbatim so binary layouts,
    API method signatures, and tables are never broken. For longer bullet/prose chunks, groups
    each top-level numbered/bullet item with its indented sub-bullets and retains only the
    heading plus highest-relevance items (preventing 1.7B INT4 attention dilution inside 2K NPU).
    """
    if len(content) <= 480 or "```" in content:
        return content[:max_chars]

    raw_lines = [ln for ln in content.splitlines() if ln.strip()]
    if len(raw_lines) <= 2:
        return content[:max_chars]

    # Group heading / top-level bullets with their indented continuation/sub-bullet lines
    items: list[tuple[bool, str]] = []  # (is_heading, text)
    for ln in raw_lines:
        s = ln.lstrip()
        indent = len(ln) - len(s)
        if s.startswith("#"):
            items.append((True, ln))
        elif indent == 0 and _TOP_BULLET_RE.match(s):
            items.append((False, ln))
        elif items and (not items[-1][0]) and (indent > 0 or not _TOP_BULLET_RE.match(s)):
            # Attach sub-bullet / continuation to current top-level bullet
            prev_h, prev_txt = items[-1]
            items[-1] = (prev_h, prev_txt + "\n" + ln)
        else:
            items.append((False, ln))

    body_indices = [i for i, (is_h, _) in enumerate(items) if not is_h]
    if len(body_indices) <= 1:
        return content[:max_chars]

    spec_low = {s.lower() for s in specific_syms}
    scores: dict[int, float] = {}
    for i in body_indices:
        txt = items[i][1]
        tl = txt.lower()
        sc = 0.0
        for t in query_terms:
            if t in tl:
                w = 2.4 if t in spec_low else 1.0
                if t in uncovered_terms:
                    w += 1.4
                sc += w
        if is_prohib:
            pm = SlimHybridDB.prohibition_evidence_multiplier("", txt)
            if pm > 1.0:
                sc += 5.0 * (pm - 1.0)
            elif any(c in tl for c in SlimHybridDB._PROHIBITION_DOC_CUES):
                sc += 1.0
        scores[i] = sc

    max_body_score = max(scores.values(), default=0.0)
    if max_body_score <= 0.0:
        return content[:max_chars]

    # Keep only bullets within a competitive threshold of the strongest bullet in this chunk
    cutoff_ratio = 0.48 if is_prohib else 0.42
    kept_indices: list[int] = [i for i, (is_h, _) in enumerate(items) if is_h]
    ranked_body = sorted(body_indices, key=lambda idx: (scores[idx], -idx), reverse=True)
    used_chars = sum(len(items[i][1]) + 1 for i in kept_indices)
    for idx in ranked_body:
        if scores[idx] < max_body_score * cutoff_ratio and len(kept_indices) > (1 if any(is_h for is_h, _ in items) else 0):
            continue
        item_len = len(items[idx][1]) + 1
        if used_chars + item_len <= max_chars or not any(not items[k][0] for k in kept_indices):
            kept_indices.append(idx)
            used_chars += item_len

    kept_indices.sort()
    focused = "\n".join(items[i][1] for i in kept_indices)
    return focused[:max_chars]


def select_diverse_l2_evidence(
    user_query: str,
    l2_evidence: Sequence[SearchHit],
    *,
    max_total_chars: int = 3400,
    max_chunks: int = 5,
    max_l2_tokens: int | None = None,
    token_counter: Callable[[str], int] | None = None,
) -> list[tuple[SearchHit, str]]:
    """Select non-redundant, query-term-covering L2 chunks within a 2K/4K NPU budget.

    General mechanism (zero query-specific hardcoding):
    1) For prohibition/negative-constraint queries, ensures chunks with explicit prohibition clauses
       are prioritized ahead of general overview chunks (defense-in-depth over multi-DB merges).
    2) Greedily selects complementary chunks from top-6 candidates using Novelty (newly covered
       query terms) + normalized RRF - MMR redundancy (character 3-gram Jaccard + same-section overlap)
       so multi-attribute answers sitting in ranks #3-#6 are promoted instead of crowded out.
    3) Optionally enforces an exact token budget (`max_l2_tokens`) so static-shape 2K NPU buckets
       never overflow `MAX_PROMPT_LEN`.
    """
    candidates = list(l2_evidence[:8])
    if not candidates:
        return []

    is_prohib = SlimHybridDB.is_prohibition_query(user_query)
    if is_prohib:
        candidates.sort(
            key=lambda h: float(h.rrf_score) * SlimHybridDB.prohibition_evidence_multiplier(h.title, h.content),
            reverse=True,
        )

    query_terms = _extract_coverage_terms(user_query)
    _, specific_syms = SlimHybridDB.extract_fts_query_terms(user_query)
    core_subjects = [s.lower() for s in specific_syms] or query_terms[:2]
    top1_score = max(1e-9, float(candidates[0].rrf_score))

    cand_terms: list[set[str]] = []
    cand_subj_hits: list[set[str]] = []
    cand_prox_pairs: list[set[tuple[str, str]]] = []
    cand_trigrams: list[set[str]] = []
    cand_doc_prefix: list[str] = []
    raw_mod_prefixes = {h.title.split("::")[0].strip().lower() for h in candidates}
    use_subtopic_prefix = (len(raw_mod_prefixes) == 1) and any(
        "::" in h.title and ":" in h.title.split("::", 1)[1] for h in candidates
    )
    for h in candidates:
        hay = f"{h.title}\n{h.content}".lower()
        matched = {t for t in query_terms if t in hay}
        cand_terms.append(matched)
        subj_hits = {cs for cs in core_subjects if cs in hay}
        cand_subj_hits.append(subj_hits)
        # Track (subject, attribute_term) co-occurrence pairs in the same clause/line so a generic
        # 2-char Kanji word (e.g. '次元' in '隠れ次元') never falsely saturates '(engram/hook, 次元)'.
        prox_pairs: set[tuple[str, str]] = set()
        if core_subjects:
            for seg in SlimHybridDB._CLAUSE_SPLIT_RE.split(hay):
                seg_subjs = [cs for cs in core_subjects if cs in seg]
                if seg_subjs:
                    for t in matched:
                        if t in seg:
                            for cs in seg_subjs:
                                if t != cs:
                                    prox_pairs.add((cs, t))
        cand_prox_pairs.append(prox_pairs)
        cand_trigrams.append(_char_trigrams(f"{h.title} {h.content}"))
        if use_subtopic_prefix and "::" in h.title:
            _after_mod = h.title.split("::", 1)[1].strip()
            cand_doc_prefix.append(_after_mod.split(":", 1)[0].strip().lower())
        else:
            cand_doc_prefix.append(h.title.split("::")[0].strip().lower())

    selected_indices: list[int] = [0]
    covered_terms: set[str] = set(cand_terms[0])
    covered_prox_pairs: set[tuple[str, str]] = set(cand_prox_pairs[0])
    remaining: list[int] = list(range(1, len(candidates)))
    has_anchored_subject = bool(specific_syms) and bool(cand_subj_hits[0])

    # Prohibition early-focus: when top-1 already states an explicit prohibition rule with concrete
    # enumerated items, avoid appending unrelated overview chunks that list allowed items and cause
    # 1.7B models to invert positive vs negative rules.
    top1_prohib_mult = (
        SlimHybridDB.prohibition_evidence_multiplier(candidates[0].title, candidates[0].content)
        if is_prohib
        else 1.0
    )

    while remaining and len(selected_indices) < max_chunks:
        if is_prohib and top1_prohib_mult >= 1.4:
            # Only allow additional chunks that themselves contain explicit prohibition clauses
            remaining = [
                idx
                for idx in remaining
                if SlimHybridDB.prohibition_evidence_multiplier(candidates[idx].title, candidates[idx].content) >= 1.35
            ]
            if not remaining:
                break

        best_idx: int | None = None
        best_utility = -1e9
        for idx in remaining:
            h = candidates[idx]
            rel_rrf = float(h.rrf_score) / top1_score
            new_terms = cand_terms[idx] - covered_terms
            new_prox = cand_prox_pairs[idx] - covered_prox_pairs
            # Reject off-topic chunks that mention zero specific query subjects when top-1 is anchored,
            # UNLESS the candidate brings genuinely uncovered non-stop query terms (e.g. a sibling API table
            # section whose heading inherits the parent class name from the previous section).
            if has_anchored_subject and (not cand_subj_hits[idx]) and rel_rrf < 0.85:
                strong_secondary_topic = (
                    len(new_terms) >= 2
                    and any(len(t) >= 4 for t in new_terms)
                    and rel_rrf >= 0.30
                )
                if not ((new_terms and rel_rrf >= 0.45) or strong_secondary_topic):
                    continue
            # If rank-1 already covers query terms and candidate brings zero new terms/pairs with
            # mediocre RRF (< 0.65), do not pad 2K NPU context with distracting overview tables.
            # Allow a near-tied high-RRF (>= 0.88) 3rd chunk so full spec sections are not crowded
            # out by short roadmap summaries that share the same top-level keywords.
            if (not new_terms) and (not new_prox):
                if len(selected_indices) >= 3 or rel_rrf < (0.88 if len(selected_indices) == 2 else 0.65):
                    continue
            elif len(selected_indices) >= 2 and (not new_prox):
                has_strong_new_term = any(len(t) >= 3 or any(c.isascii() for c in t) for t in new_terms)
                if not has_strong_new_term:
                    continue
            # Prune low-RRF tail that brings zero uncovered query terms
            if (rel_rrf < 0.45 and not new_terms and not new_prox) or rel_rrf < 0.22:
                continue

            tri = cand_trigrams[idx]
            max_jacc = 0.0
            for s_idx in selected_indices:
                s_tri = cand_trigrams[s_idx]
                union = len(tri | s_tri)
                if union > 0:
                    j = len(tri & s_tri) / union
                    if j > max_jacc:
                        max_jacc = j

            same_topic_selected = any(cand_doc_prefix[idx] == cand_doc_prefix[s] for s in selected_indices)
            same_doc_pen = 0.14 if (not new_terms and not new_prox and same_topic_selected) else 0.0
            distinct_topic_bonus = 0.12 if ((not same_topic_selected) and (new_terms or new_prox)) else 0.0
            # Proximity-verified newly covered attribute terms (co-occurring with any query subject)
            # get full credit without double-counting when multiple subject aliases appear in one clause.
            new_prox_attrs = {t for _, t in new_prox}
            prox_gain = min(0.72, len(new_prox_attrs) * 0.24)
            distant_new = new_terms - new_prox_attrs
            distant_gain = len(distant_new) * 0.06
            cov_gain = min(0.85, prox_gain + distant_gain)
            utility = rel_rrf + cov_gain + distinct_topic_bonus - 0.35 * max_jacc - same_doc_pen
            if utility > best_utility:
                best_utility = utility
                best_idx = idx

        if best_idx is None:
            break
        selected_indices.append(best_idx)
        covered_terms.update(cand_terms[best_idx])
        covered_prox_pairs.update(cand_prox_pairs[best_idx])
        remaining.remove(best_idx)

    def _fit_to_token_budget(prefix: str, text: str, rem_toks: int) -> str:
        if token_counter is None or max_l2_tokens is None:
            return text
        if token_counter(prefix + text) <= rem_toks:
            return text
        # Binary search largest character prefix fitting within rem_toks
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if token_counter(prefix + text[:mid]) <= rem_toks:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo]

    out: list[tuple[SearchHit, str]] = []
    total_chars = 0
    total_tokens = 0
    covered_so_far: set[str] = set()
    n_selected = len(selected_indices)
    distinct_selected_topics = len({cand_doc_prefix[i] for i in selected_indices})
    for rank_pos, idx in enumerate(selected_indices):
        h = candidates[idx]
        if n_selected >= 3 and distinct_selected_topics >= 2:
            fair_cap = max(420, max_total_chars // n_selected)
            char_cap = min(1500 if rank_pos < 2 else 850, fair_cap)
        else:
            char_cap = 1500 if rank_pos < 2 else 850
        uncov_now = set(query_terms) - covered_so_far
        raw_body = _strip_duplicate_heading(h.title, h.content) if len(h.content) > char_cap else h.content
        snippet = _focus_chunk_content(
            user_query,
            raw_body,
            query_terms=query_terms,
            specific_syms=specific_syms,
            uncovered_terms=uncov_now,
            is_prohib=is_prohib,
            max_chars=char_cap,
        )
        if rank_pos >= 1 and (total_chars + len(snippet) > max_total_chars):
            rem_c = max(0, max_total_chars - total_chars)
            if rem_c < (260 if rank_pos == 1 else 180):
                break
            snippet = snippet[:rem_c]

        if max_l2_tokens is not None and token_counter is not None:
            clean_t = h.title.split("::", 1)[1].strip() if "::" in h.title else h.title.strip()
            header_prefix = f"- ({clean_t}) "
            rem_t = max_l2_tokens - total_tokens
            if rem_t < (200 if rank_pos == 0 else 120):
                break
            snippet = _fit_to_token_budget(header_prefix, snippet, rem_t)
            if not snippet or (rank_pos >= 1 and len(snippet) < 120):
                break
            total_tokens += token_counter(header_prefix + snippet)

        out.append((h, snippet))
        covered_so_far.update(cand_terms[idx])
        total_chars += len(snippet)
    return out


_TRIAGE_TRIGGER_TOKEN = "<|ek_triage|>"
_TRIAGE_HEAD_SYSTEM_PROMPT = (
    "Classify the Tier-0 routing action for the user query using L1_SIGNAL and L2_STATUS."
)
_TRIAGE_DELEGATE_FRICTION_MAP: dict[str, float] = {
    "<|ek_delegate|>": 0.10,
    "<|ek_delegate_f1|>": 0.42,
    "<|ek_delegate_f2|>": 0.72,
    "<|ek_delegate_f3|>": 0.95,
}
_TRIAGE_KNOWN_TOKENS: frozenset[str] = frozenset(
    {
        "<|ek_ans_grounded|>",
        "<|ek_ans_direct|>",
        "<|ek_abstain|>",
        "<|ek_search_l2|>",
        "<|ek_ask_user|>",
        *_TRIAGE_DELEGATE_FRICTION_MAP.keys(),
    }
)


def _is_strict_json_query(user_query: str) -> bool:
    low = (user_query or "").lower()
    if "json" not in low:
        return False
    cues = (
        "jsonのみ",
        "json のみ",
        "jsonだけ",
        "json だけ",
        "json形式",
        "json 形式",
        "jsonオブジェクト",
        "json オブジェクト",
        "json object",
        "valid json",
        "strict json",
        "厳密なjson",
        "厳密な json",
        "キー ",
        '{"',
    )
    return any(c in low for c in cues)


_AMBIGUOUS_ACTION_OR_MUTATION_CUES: tuple[str, ...] = (
    "削除",
    "消去",
    "初期化",
    "上書き",
    "フォーマット",
    "失効",
    "取り消し",
    "巻き戻し",
    "変更して",
    "書き換えて",
    "実行して",
    "デプロイ",
    "再起動して",
    "停止して",
    "移動して",
    "delete ",
    "rm ",
    "drop ",
    "overwrite ",
    "format ",
    "wipe ",
    "truncate ",
    "revoke ",
    "rollback ",
)

_CONVERSATIONAL_JA_CUES: tuple[str, ...] = (
    "あなたについて",
    "あなたは誰",
    "自己紹介",
    "何者",
    "どんなai",
    "何ができる",
    "できること",
    "得意なこと",
    "こんにちは",
    "おはよう",
    "こんばんは",
    "お疲れ",
    "ありがとう",
    "よろしく",
    "雑談",
    "相談",
    "話そう",
    "元気",
    "疲れた",
    "眠い",
)

_CONVERSATIONAL_EN_CUES: tuple[str, ...] = (
    "tell me about yourself",
    "who are you",
    "what are you",
    "what kind of ai",
    "introduce yourself",
    "what can you do",
    "how do i use you",
    "nice to meet you",
    "glad to meet you",
    "pleased to meet you",
    "good morning",
    "good afternoon",
    "good evening",
    "how are you",
    "how's it going",
    "how is it going",
    "hello!",
    "hi there",
    "hey there",
    "thank you",
    "thanks!",
)

_SHORT_EN_GREETINGS: frozenset[str] = frozenset(
    {"hello", "hi", "hey", "thanks", "thank you", "morning", "evening"}
)


_EXPLICIT_EXTERNAL_DELEGATION_CUES: tuple[str, ...] = (
    "delegate",
    "外部ワーカー",
    "外部監査",
    "クラウドへ委任",
    "クラウド外部",
    "クラウド監査",
    "上位モデル",
    "委任して",
    "passthrough_artifact",
    "public_safe",
    "tier-3",
    "tier 3",
)


def _is_explicit_external_delegation_query(user_query: str) -> bool:
    low = (user_query or "").lower()
    return any(cue in low for cue in _EXPLICIT_EXTERNAL_DELEGATION_CUES)


def _is_ambiguous_action_or_target_query(user_query: str) -> bool:
    low = (user_query or "").lower()
    return any(c in low for c in _AMBIGUOUS_ACTION_OR_MUTATION_CUES)


def _is_conversational_ja_cue(user_query: str) -> bool:
    low = (user_query or "").lower()
    if _is_ambiguous_action_or_target_query(low):
        return False
    return any(c in low for c in _CONVERSATIONAL_JA_CUES)


def _is_conversational_en_cue(user_query: str) -> bool:
    low = (user_query or "").strip().lower()
    if not low or _is_ambiguous_action_or_target_query(low):
        return False
    if low.strip(" !.?~") in _SHORT_EN_GREETINGS:
        return True
    return any(c in low for c in _CONVERSATIONAL_EN_CUES)


def _is_degenerate_fence_or_dot_output(text: str) -> bool:
    """Detect greedy backtick-fence loops (` ```\\n``` `) or punctuation/dot-only spam."""
    s = (text or "").strip()
    if not s:
        return True
    fence_cnt = s.count("```")
    # Count real alphanumeric or CJK/Hiragana/Katakana content characters
    content_chars = sum(
        1
        for ch in s
        if ch.isalnum()
        and ch not in ("`", ".", "・", "…", "-", "_", "*")
    )
    if fence_cnt >= 3 and content_chars < 24:
        return True
    if len(s) >= 12 and (content_chars / max(1, len(s))) < 0.18:
        return True
    return False


def _infer_delegation_metadata(
    user_query: str,
    *,
    cloud_friction_score: float = 0.0,
    allow_scrubbed_cloud_fallback: bool = False,
    has_image_input: bool = False,
) -> tuple[DelegationRequirement, str]:
    q = user_query or ""
    low = q.lower()
    is_passthrough = (
        "passthrough_artifact" in low
        or ("passthrough" in low and "artifact" in low)
        or "そのまま返却" in q
        or "コード成果物" in q
        or "json成果物" in q
    )
    del_mode = "PASSTHROUGH_ARTIFACT" if is_passthrough else "SYNTHESIZE"

    is_local_strict = bool(_LOCAL_STRICT_POLICY_RE.search(q))
    base_sensitivity = PrivacyLevel.LOCAL_STRICT if is_local_strict else PrivacyLevel.PRIVATE_LAN
    base_cloud_fb = False if is_local_strict else bool(allow_scrubbed_cloud_fallback)
    est_ctx = max(1024, min(32768, len(q) * 2 + 512))

    # 1. Vision / multimodal image inspection -> requires image-capable VLM worker
    if has_image_input or _VISION_QUERY_RE.search(q):
        req = DelegationRequirement(
            domain="vision_ocr",
            min_quality=4,
            expected_context_tokens=est_ctx,
            modality_in="image",
            sensitivity=base_sensitivity,
            allow_scrubbed_cloud_fallback=False,
            cloud_friction_score=float(cloud_friction_score),
        )
        return req, del_mode

    # 1b. Long-document summarization directive in leading header (>1500 chars):
    #     route to fast summarize tier without being hijacked by words inside the attached minutes body.
    lead_header = q[:240]
    if len(q) > 1500 and _SUMMARIZE_LONG_RE.search(lead_header) and not is_local_strict:
        req = DelegationRequirement(
            domain="summarize",
            min_quality=3,
            expected_context_tokens=est_ctx,
            sensitivity=base_sensitivity,
            allow_scrubbed_cloud_fallback=base_cloud_fb,
            cloud_friction_score=float(cloud_friction_score),
        )
        return req, del_mode

    # 2. Security / OWASP / compliance / external Tier-3 audit
    cloud_cues = (
        "public_safe",
        "クラウド",
        "cloud",
        "外部監査",
        "セキュリティ監査",
        "脆弱性監査",
        "セキュリティレビュー",
        "owasp",
        "コンプライアンス監査",
        "tier-3",
        "tier3",
    )
    if any(c in low for c in cloud_cues) or _SECURITY_AUDIT_RE.search(q):
        # Strictly respect LOCAL_STRICT confidentiality policy — never leak to cloud!
        if is_local_strict:
            req = DelegationRequirement(
                domain="code_debug" if ("コード" in q or "code" in low) else "security",
                min_quality=5,
                expected_context_tokens=est_ctx,
                sensitivity=PrivacyLevel.LOCAL_STRICT,
                allow_scrubbed_cloud_fallback=False,
                cloud_friction_score=float(cloud_friction_score),
            )
        else:
            req = DelegationRequirement(
                domain="security",
                min_quality=5,
                expected_context_tokens=est_ctx,
                sensitivity=PrivacyLevel.PUBLIC_SAFE,
                allow_scrubbed_cloud_fallback=True,
                cloud_friction_score=float(cloud_friction_score),
            )
        return req, del_mode

    # 3. Multi-step math / Bayes probability / combinatorics / formal proof
    if _MATH_REASONING_RE.search(q):
        req = DelegationRequirement(
            domain="math_reasoning",
            min_quality=5,
            expected_context_tokens=est_ctx,
            sensitivity=base_sensitivity,
            allow_scrubbed_cloud_fallback=base_cloud_fb,
            cloud_friction_score=float(cloud_friction_score),
        )
        return req, del_mode

    # 4. Distributed system architecture trade-off design
    if _ARCH_DESIGN_RE.search(q):
        req = DelegationRequirement(
            domain="architecture",
            min_quality=5,
            expected_context_tokens=est_ctx,
            sensitivity=base_sensitivity,
            allow_scrubbed_cloud_fallback=base_cloud_fb,
            cloud_friction_score=float(cloud_friction_score),
        )
        return req, del_mode

    # 5. Complex code debugging / bug fix / race condition / algorithm implementation
    if _CODE_DEBUG_ACTION_RE.search(q) or (
        (_FENCED_CODE_BLOCK_RE.search(q) or _INLINE_DEF_RE.search(q))
        and any(k in low for k in ("修正", "バグ", "fix", "debug", "refactor", "リファクタ", "改善"))
    ):
        req = DelegationRequirement(
            domain="code_debug",
            min_quality=5,
            expected_context_tokens=est_ctx,
            sensitivity=base_sensitivity,
            allow_scrubbed_cloud_fallback=base_cloud_fb,
            cloud_friction_score=float(cloud_friction_score),
        )
        return req, del_mode

    # 6. Long-text summarization / meeting minutes digest -> fast 7B worker tier
    if _SUMMARIZE_LONG_RE.search(q) and len(q) > 800:
        req = DelegationRequirement(
            domain="summarize",
            min_quality=3,
            expected_context_tokens=est_ctx,
            sensitivity=base_sensitivity,
            allow_scrubbed_cloud_fallback=base_cloud_fb,
            cloud_friction_score=float(cloud_friction_score),
        )
        return req, del_mode

    req = DelegationRequirement(
        domain="general",
        min_quality=4,
        expected_context_tokens=est_ctx,
        sensitivity=base_sensitivity,
        allow_scrubbed_cloud_fallback=base_cloud_fb,
        cloud_friction_score=float(cloud_friction_score),
    )
    return req, del_mode


def _strip_json_code_fence(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        m = re.match(r"^```(?:json)?\s*(\{.*\})\s*```$", s, re.DOTALL)
        if m:
            return m.group(1).strip()
    return s


@dataclass
class HALCallMetrics:
    phase: str  # "decide" or "synthesize"
    ttft_ms: float
    tpot_ms: float
    tokens_generated: int
    throughput_tok_s: float
    wall_ms: float
    strict_json_ok: bool | None = None
    cvec_phase_gate: bool = True
    triage_token: str | None = None
    cloud_friction_score: float | None = None


@dataclass
class DirectHALCoreAdapter:
    """Direct in-process LocalCoreInterface backed by an IEngineBackend (zero HTTP overhead)."""

    DEFAULT_VRAM_PIN_MAX_BYTES: ClassVar[int] = 100 * 1024 * 1024

    backend: IEngineBackend
    disable_thinking_in_decide: bool = True
    repetition_penalty: float = 1.05
    decide_max_tokens: int = 256
    synth_max_tokens: int = 512
    supports_l2_state: bool = True
    has_hidden_l1_socket: bool = False
    use_triage_head: bool = False
    allow_scrubbed_cloud_fallback: bool = False
    turn_has_image_input: bool = False
    prompt_echo_blocks: int = 0
    persona_registry: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PERSONA_MODS))
    active_tool_schemas: list[dict] = field(default_factory=list)
    call_metrics: list[HALCallMetrics] = field(default_factory=list)
    lora_bridge: Any | None = None
    turbo_controller: Any | None = None
    device_info: dict[str, Any] | None = None
    vram_pin_max_bytes: int = 100 * 1024 * 1024
    _engram_residency: dict[str, Any] = field(
        default_factory=lambda: {
            "mode": "dram_prefetch",
            "supports_device_resident_engram": False,
            "vram_pin_max_bytes": 100 * 1024 * 1024,
            "pinned_mods": [],
            "pinned_total_bytes": 0,
            "dram_prefetch_mods": [],
            "skipped_oversize_mods": [],
            "accelerator": {"active": False, "backend_kind": "disabled"},
        },
        init=False,
        repr=False,
    )
    _engram_accelerator: Any | None = field(default=None, init=False, repr=False)
    _tls: threading.local = field(default_factory=threading.local, init=False, repr=False)

    @property
    def _pending_focused_facts(self) -> tuple[str, list[str]] | None:
        """Per-thread focused L2 facts handoff between `decide()` and `synthesize_with_persona()`."""
        return getattr(self._tls, "pending_focused_facts", None)

    @_pending_focused_facts.setter
    def _pending_focused_facts(self, value: tuple[str, list[str]] | None) -> None:
        self._tls.pending_focused_facts = value

    def sync_engram_residency(self, mount: Any | None) -> dict[str, Any]:
        """Track L3 hybrid VRAM-Pinned Engram residency (<=100 MB on GPU -> pin; >100 MB / non-GPU -> DRAM prefetch).

        Operates strictly in Layer-3 without modifying frozen `poc/ek_core/engine_hal.py`.
        """
        caps = getattr(self.backend, "capabilities", None)
        supports_vram = bool(getattr(caps, "supports_device_resident_engram", False))
        dev_str = str(getattr(self.backend, "_device", getattr(self.backend, "_device_str", ""))).upper()
        is_gpu_dev = dev_str.startswith("GPU") or dev_str in ("XPU", "CUDA")
        can_pin = supports_vram or is_gpu_dev
        max_pin = int(self.vram_pin_max_bytes)

        pinned_mods: list[str] = []
        pinned_bytes = 0
        dram_mods: list[str] = []
        oversize_mods: list[str] = []

        blender = getattr(mount, "engram_blender", None) if mount is not None else None
        raw_layers = (
            getattr(blender, "cartridges", None)
            or getattr(blender, "_layers", ())
            if blender is not None
            else ()
        )
        for item in raw_layers:
            cart = None
            mod_id = ""
            if isinstance(item, tuple) and len(item) >= 2:
                mod_id = str(item[0])
                cart = item[1]
            elif hasattr(item, "cartridge"):
                cart = getattr(item, "cartridge", None)
                mod_id = str(getattr(item, "mod_id", getattr(cart, "path", "unknown")))
            elif hasattr(item, "path") or hasattr(item, "_mm"):
                cart = item
                mod_id = str(getattr(item, "mod_id", getattr(item, "path", "unknown")))
            if cart is None:
                continue
            cart_bytes = 0
            cpath = getattr(cart, "path", None)
            if cpath is not None:
                try:
                    cart_bytes = int(Path(cpath).stat().st_size)
                except Exception:
                    cart_bytes = 0
            if cart_bytes <= 0:
                mm = getattr(cart, "_mm", None)
                if mm is not None:
                    try:
                        cart_bytes = int(len(mm))
                    except Exception:
                        cart_bytes = 0

            if can_pin and cart_bytes > 0 and (pinned_bytes + cart_bytes) <= max_pin:
                st = self.backend.pin_engram_to_device(mod_id, cart, num_bytes=cart_bytes)
                if getattr(st, "code", "") == "PINNED":
                    pinned_mods.append(mod_id)
                    pinned_bytes += cart_bytes
                else:
                    dram_mods.append(mod_id)
            else:
                dram_mods.append(mod_id)
                if can_pin and cart_bytes > 0 and (pinned_bytes + cart_bytes) > max_pin:
                    oversize_mods.append(mod_id)

        # Evict stale unmounted mod entries from backend._pinned_engrams to avoid VRAM/RAM leaks
        pinned_map = getattr(self.backend, "_pinned_engrams", None)
        if isinstance(pinned_map, dict):
            active_pin_set = set(pinned_mods)
            for stale_id in [k for k in list(pinned_map.keys()) if k not in active_pin_set]:
                pinned_map.pop(stale_id, None)

        mode = "vram_pinned" if pinned_mods else "dram_prefetch"
        if pinned_mods and dram_mods:
            mode = "hybrid_vram_dram"

        # Build Layer-3 accelerator ONLY when all mounted cartridges fit within the VRAM pin budget
        # (`mode == "vram_pinned"`). In `hybrid_vram_dram` or `dram_prefetch`, keep zero-copy mmap
        # `mount.engram_blender` so >100 MB cartridges are never copied into heap memory.
        accel_stats: dict[str, Any] = {"active": False, "backend_kind": "disabled"}
        self._engram_accelerator = None
        if pinned_mods and not dram_mods and raw_layers:
            try:
                from .vram_engram_accelerator import VRAMPinnedEngramBlender

                cart_list = []
                for item in raw_layers:
                    if isinstance(item, tuple) and len(item) >= 2:
                        c_obj = item[1]
                    elif hasattr(item, "cartridge"):
                        c_obj = getattr(item, "cartridge", None)
                    else:
                        c_obj = item
                    if c_obj is not None and (hasattr(c_obj, "_mm") or hasattr(c_obj, "path")):
                        cart_list.append(c_obj)
                if cart_list:
                    self._engram_accelerator = VRAMPinnedEngramBlender(
                        cart_list,
                        pinned_buffers=pinned_map if isinstance(pinned_map, dict) else None,
                        enable_gpu_kernel=False,
                        gpu_device=dev_str if dev_str.startswith("GPU") else "GPU",
                    )
                    accel_stats = self._engram_accelerator.get_stats()
            except Exception:
                self._engram_accelerator = None

        self._engram_residency = {
            "mode": mode,
            "supports_device_resident_engram": bool(can_pin),
            "vram_pin_max_bytes": max_pin,
            "pinned_mods": pinned_mods,
            "pinned_total_bytes": int(pinned_bytes),
            "dram_prefetch_mods": dram_mods,
            "skipped_oversize_mods": oversize_mods,
            "accelerator": accel_stats,
        }
        return self.get_engram_residency_status()

    def get_engram_accelerator(self) -> Any | None:
        """Return active Stage 33-C Layer-3 `VRAMPinnedEngramBlender` (None on Tier-S / dram_prefetch)."""
        return self._engram_accelerator

    def get_engram_residency_status(self) -> dict[str, Any]:
        """Return current L3 VRAM-Pinned vs DRAM-Prefetch `.egm` residency telemetry."""
        out = dict(self._engram_residency)
        if self._engram_accelerator is not None:
            out["accelerator"] = self._engram_accelerator.get_stats()
        return out

    def get_adapter_hw_mode(self) -> str:
        """Return active OpenVINO adapter hardware mode label for `/v1/status` & Setup Doctor."""
        if self.lora_bridge is not None:
            return str(getattr(self.lora_bridge, "backend_mode_label", "unknown"))
        if isinstance(self.backend, OpenVINOEngineBackend):
            dev = str(getattr(self.backend, "_device", "cpu")).split(".")[0].lower()
            return f"base_pipeline_{dev}"
        return "in_process"

    @contextmanager
    def active_token_callback_scope(self, token_callback: Callable[[str], bool] | None) -> Iterator[None]:
        """Bind a per-thread token callback (applied only when `cvec_phase_gate=True`)."""
        prev = getattr(self._tls, "token_callback", None)
        self._tls.token_callback = token_callback
        self._tls.last_step_aborted = False
        try:
            yield
        finally:
            self._tls.token_callback = prev

    @property
    def last_step_aborted(self) -> bool:
        return bool(getattr(self._tls, "last_step_aborted", False))

    def _resolve_token_callback(
        self,
        explicit: Callable[[str], bool] | None,
        *,
        cvec_phase_gate: bool,
    ) -> Callable[[str], bool] | None:
        if explicit is not None:
            return explicit
        if not cvec_phase_gate:
            return None
        return getattr(self._tls, "token_callback", None)

    def register_persona(self, persona_id: str, instruction: str) -> None:
        self.persona_registry[persona_id] = instruction

    def _step_openvino_with_turbo(
        self,
        span: TokenSpan,
        *,
        engram: EngramInput256 | None = None,
        prefer_prompt_lookup: bool = False,
        token_callback: Callable[[str], bool] | None = None,
    ) -> tuple[Any, StepOutput]:
        """Execute OpenVINO LLMPipeline step with optional Turbo GenerationConfig (0 B ek_core diff)."""
        import time as _time
        import openvino_genai as ov_genai
        from ek_core.engine_hal import BackendStatus

        pipe = getattr(self.backend, "_pipe", None)
        if pipe is None:
            return self.backend.step(span, engram=engram)
        hf_tok = getattr(self.backend, "_hf_tokenizer", None)
        prompt = span.prompt_text
        if prompt is None and span.token_ids is not None and hf_tok is not None:
            prompt = hf_tok.decode(list(span.token_ids), skip_special_tokens=False)
        if prompt is None:
            return BackendStatus(ok=False, code="INVALID_INPUT", message="Missing prompt_text"), StepOutput()

        t0 = _time.perf_counter()
        gen_cfg = ov_genai.GenerationConfig()
        gen_cfg.max_new_tokens = max(1, int(span.max_new_tokens))
        if hasattr(gen_cfg, "apply_chat_template"):
            gen_cfg.apply_chat_template = False
        if span.temperature <= 0.0:
            gen_cfg.do_sample = False
        else:
            import random as _random

            gen_cfg.do_sample = True
            gen_cfg.temperature = float(span.temperature)
            if hasattr(gen_cfg, "top_p"):
                gen_cfg.top_p = 0.80
            if hasattr(gen_cfg, "top_k"):
                gen_cfg.top_k = 24
            if hasattr(gen_cfg, "rng_seed"):
                gen_cfg.rng_seed = _random.SystemRandom().randint(1, 2**31 - 1)
        eff_rep = max(float(span.repetition_penalty), 1.15) if span.temperature > 0.0 else float(span.repetition_penalty)
        if eff_rep > 1.0:
            gen_cfg.repetition_penalty = eff_rep
        if span.stop_strings:
            gen_cfg.stop_strings = set(span.stop_strings)

        turbo_used = "off"
        if self.turbo_controller is not None and hasattr(self.turbo_controller, "apply_to_generation_config"):
            turbo_used = str(
                self.turbo_controller.apply_to_generation_config(
                    gen_cfg,
                    cvec_phase_gate=bool(span.cvec_phase_gate),
                    prefer_prompt_lookup=bool(prefer_prompt_lookup),
                    lora_active=False,
                )
            )
        aborted = False
        live_ttft_ms = 0.0
        streamed_chunks: list[str] = []
        if token_callback is not None:
            ov_running = getattr(ov_genai.StreamingStatus, "RUNNING", 0)
            ov_stop = getattr(ov_genai.StreamingStatus, "STOP", 1)

            def _ov_streamer(subword: str) -> Any:
                nonlocal aborted, live_ttft_ms
                if subword:
                    if live_ttft_ms <= 0.0:
                        live_ttft_ms = (_time.perf_counter() - t0) * 1000.0
                    streamed_chunks.append(subword)
                if aborted:
                    return ov_stop
                try:
                    keep_going = bool(token_callback(subword))
                except Exception:
                    aborted = True
                    return ov_stop
                if not keep_going:
                    aborted = True
                    return ov_stop
                return ov_running

            decoded = pipe.generate([prompt], gen_cfg, _ov_streamer)
        else:
            decoded = pipe.generate([prompt], gen_cfg)
        wall_ms = (_time.perf_counter() - t0) * 1000.0
        text = str(decoded.texts[0]) if getattr(decoded, "texts", None) else str(decoded)
        if not text and streamed_chunks:
            text = "".join(streamed_chunks)
        ttft_ms = 0.0
        tpot_ms = 0.0
        throughput = 0.0
        n_gen = 0
        perf = getattr(decoded, "perf_metrics", None)
        if perf is not None:
            try:
                ttft_ms = float(perf.get_ttft().mean)
                tpot_ms = float(perf.get_tpot().mean)
                throughput = float(perf.get_throughput().mean)
                n_gen = int(perf.get_num_generated_tokens())
            except Exception:
                pass
        if live_ttft_ms > 0.0:
            ttft_ms = live_ttft_ms
        if n_gen == 0 and hf_tok is not None:
            n_gen = max(1, len(hf_tok.encode(text, add_special_tokens=False))) if text else 0
        if throughput <= 0.0 and wall_ms > 0.0 and n_gen > 0:
            throughput = n_gen / (wall_ms / 1000.0)
        out = StepOutput(
            generated_text=text,
            ttft_ms=ttft_ms if ttft_ms > 0 else wall_ms,
            tpot_ms=tpot_ms,
            tokens_generated=n_gen,
            throughput_tok_s=throughput,
            used_device_resident_engram=bool(getattr(self.backend, "_pinned_engrams", None)),
        )
        return (
            BackendStatus(
                ok=True,
                code="ABORTED" if aborted else "OK",
                elapsed_ms=wall_ms,
                details={"turbo_used": turbo_used, "aborted": aborted},
            ),
            out,
        )

    def _step_backend(
        self,
        span: TokenSpan,
        *,
        engram: EngramInput256 | None = None,
        prefer_prompt_lookup: bool = False,
        token_callback: Callable[[str], bool] | None = None,
    ) -> tuple[Any, StepOutput]:
        eff_cb = self._resolve_token_callback(token_callback, cvec_phase_gate=bool(span.cvec_phase_gate))
        if isinstance(self.backend, OpenVINOEngineBackend):
            is_non_npu = not str(getattr(self.backend, "_device", "")).upper().startswith("NPU")
            if self.lora_bridge is not None:
                try:
                    status, out = self.lora_bridge.run_step_with_phase_gate(
                        self.backend,
                        span,
                        engram=engram,
                        turbo_controller=self.turbo_controller,
                        prefer_prompt_lookup=prefer_prompt_lookup,
                        token_callback=eff_cb,
                    )
                except Exception as exc:
                    if is_non_npu:
                        self.lora_bridge.mark_fallback(f"{type(exc).__name__}: {exc}")
                        status, out = self._step_openvino_with_turbo(
                            span,
                            engram=engram,
                            prefer_prompt_lookup=False,
                            token_callback=eff_cb,
                        )
                    else:
                        raise
            elif (
                eff_cb is not None
                or span.temperature > 0.0
                or (self.turbo_controller is not None and getattr(self.turbo_controller, "turbo_enabled", False))
            ):
                try:
                    status, out = self._step_openvino_with_turbo(
                        span,
                        engram=engram,
                        prefer_prompt_lookup=prefer_prompt_lookup,
                        token_callback=eff_cb,
                    )
                except Exception:
                    if is_non_npu and prefer_prompt_lookup:
                        status, out = self._step_openvino_with_turbo(
                            span,
                            engram=engram,
                            prefer_prompt_lookup=False,
                            token_callback=eff_cb,
                        )
                    else:
                        raise
            else:
                status, out = self.backend.step(span, engram=engram)
        elif eff_cb is not None and hasattr(self.backend, "step_stream"):
            status, out = self.backend.step_stream(span, engram=engram, token_callback=eff_cb)
        else:
            status, out = self.backend.step(span, engram=engram)
            if eff_cb is not None and status.ok:
                acc: list[str] = []
                aborted = False
                full = str(out.generated_text or "")
                for i in range(0, len(full), 3):
                    piece = full[i : i + 3]
                    acc.append(piece)
                    if not bool(eff_cb(piece)):
                        aborted = True
                        break
                if aborted:
                    partial = "".join(acc)
                    out = StepOutput(
                        generated_text=partial,
                        ttft_ms=out.ttft_ms,
                        tpot_ms=out.tpot_ms,
                        tokens_generated=max(1, len(partial) // 2) if partial else 0,
                        throughput_tok_s=out.throughput_tok_s,
                        used_device_resident_engram=out.used_device_resident_engram,
                    )
                    details = dict(getattr(status, "details", {}) or {})
                    details["aborted"] = True
                    status.details = details
                    status.code = "ABORTED"

        self._tls.last_step_aborted = bool(
            (getattr(status, "details", None) or {}).get("aborted", False)
            or str(getattr(status, "code", "")).upper() == "ABORTED"
        )
        return status, out

    def _active_slot_language(self) -> str | None:
        if self.lora_bridge is None:
            return None
        for attr in ("_slot_a", "_slot_b"):
            slot = getattr(self.lora_bridge, attr, None)
            if slot is None or getattr(slot, "mod_id", None) is None:
                continue
            vc = getattr(slot, "voice_contract", None) or {}
            lang = str(vc.get("language", "")).strip().lower()
            if lang in ("en", "ja"):
                return lang
            mid = str(slot.mod_id).lower()
            if "en_conversation" in mid:
                return "en"
            if "ja_conversation" in mid or "warm_partner" in mid:
                return "ja"
        return None

    def _active_forced_voice_header(self) -> str:
        if self.lora_bridge is None:
            return ""
        parts: list[str] = []
        for attr in ("_slot_a", "_slot_b"):
            slot = getattr(self.lora_bridge, attr, None)
            if slot is None or getattr(slot, "mod_id", None) is None:
                continue
            vc = getattr(slot, "voice_contract", None) or {}
            if (vc.get("force_header") or str(vc.get("language", "")).strip().lower() == "en") and vc.get("compact_header"):
                parts.append(str(vc["compact_header"]).strip())
        return "\n".join(parts)

    def _effective_voice_rule(self, persona_id: str, *, cvec_phase_gate: bool) -> str:
        """Resolve surface voice rule without conflicting with an active neural Sidecar LoRA."""
        if cvec_phase_gate and self.lora_bridge is not None:
            forced_hdr = self._active_forced_voice_header()
            if forced_hdr and persona_id in ("ja_natural_default", "concise_tech_ja", "english_code_raw", ""):
                return forced_hdr
            vc_hdr = self.lora_bridge.active_voice_contract_header(cvec_phase_gate=True)
            if self.lora_bridge.has_active_neural_lora():
                if vc_hdr:
                    return vc_hdr
                if persona_id in ("ja_natural_default", "concise_tech_ja"):
                    return (
                        "Respond concisely and naturally in Japanese while preserving all facts, "
                        "numbers, error codes, and technical identifiers verbatim."
                    )
            elif vc_hdr:
                return vc_hdr
        return self.persona_registry.get(persona_id, DEFAULT_PERSONA_MODS["ja_natural_default"])

    @staticmethod
    def _render_qwen3_chatml_fallback(
        messages: Sequence[Mapping[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> str:
        """Pure-Python ChatML renderer matching Qwen3 `apply_chat_template` when `jinja2` is absent."""
        parts: list[str] = []
        for m in messages:
            role = str(m.get("role", "user") or "user").strip()
            content = str(m.get("content", "") or "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if enable_thinking:
            parts.append("<|im_start|>assistant\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        return "".join(parts)

    def _format_chat_prompt_safe(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        enable_thinking: bool = False,
    ) -> str:
        """Format chat prompt via backend tokenizer, falling back to pure-Python ChatML if `jinja2` is missing."""
        if isinstance(self.backend, OpenVINOEngineBackend):
            try:
                return self.backend.format_chat_prompt(messages, enable_thinking=enable_thinking)
            except ImportError:
                return self._render_qwen3_chatml_fallback(messages, enable_thinking=enable_thinking)
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def _run_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int,
        temperature: float,
        cvec_phase_gate: bool,
        engram: EngramInput256 | None = None,
        prefer_prompt_lookup: bool = False,
        token_callback: Callable[[str], bool] | None = None,
    ) -> tuple[str, float, StepOutput]:
        eff_cb = self._resolve_token_callback(token_callback, cvec_phase_gate=cvec_phase_gate)
        if isinstance(self.backend, OpenVINOEngineBackend):
            if (
                eff_cb is not None
                or temperature > 0.0
                or self.lora_bridge is not None
                or (self.turbo_controller is not None and getattr(self.turbo_controller, "turbo_enabled", False))
            ):
                prompt = self._format_chat_prompt_safe(messages, enable_thinking=not self.disable_thinking_in_decide)
                status, out = self._step_backend(
                    TokenSpan(
                        prompt_text=prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        repetition_penalty=self.repetition_penalty,
                        cvec_phase_gate=cvec_phase_gate,
                    ),
                    engram=engram,
                    prefer_prompt_lookup=prefer_prompt_lookup,
                    token_callback=eff_cb,
                )
            else:
                self._tls.last_step_aborted = False
                try:
                    status, out = self.backend.generate_chat(
                        messages=messages,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        repetition_penalty=self.repetition_penalty,
                        enable_thinking=not self.disable_thinking_in_decide,
                        cvec_phase_gate=cvec_phase_gate,
                        engram=engram,
                    )
                except ImportError:
                    prompt = self._render_qwen3_chatml_fallback(
                        messages,
                        enable_thinking=not self.disable_thinking_in_decide,
                    )
                    status, out = self.backend.step(
                        TokenSpan(
                            prompt_text=prompt,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            repetition_penalty=self.repetition_penalty,
                            cvec_phase_gate=cvec_phase_gate,
                        ),
                        engram=engram,
                    )
        else:
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
            status, out = self._step_backend(
                TokenSpan(
                    prompt_text=prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    repetition_penalty=self.repetition_penalty,
                    cvec_phase_gate=cvec_phase_gate,
                ),
                engram=engram,
                prefer_prompt_lookup=prefer_prompt_lookup,
                token_callback=eff_cb,
            )
        if not status.ok:
            raise RuntimeError(f"IEngineBackend step failed [{status.code}]: {status.message}")
        return out.generated_text, status.elapsed_ms, out

    def generate_direct_chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        cvec_phase_gate: bool = True,
        prefer_prompt_lookup: bool = False,
        token_callback: Callable[[str], bool] | None = None,
    ) -> dict[str, Any]:
        """Single-pass direct chat generation (bypasses triage pass for minimum TTFT in `/v1/translate*`)."""
        raw, wall_ms, step_out = self._run_chat(
            messages=messages,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            cvec_phase_gate=cvec_phase_gate,
            engram=EngramInput256.zero(),
            prefer_prompt_lookup=prefer_prompt_lookup,
            token_callback=token_callback,
        )
        turbo_used = (
            str(getattr(self.turbo_controller, "last_effective_mode", "off"))
            if self.turbo_controller is not None
            else "off"
        )
        self.call_metrics.append(
            HALCallMetrics(
                phase="translate",
                ttft_ms=step_out.ttft_ms,
                tpot_ms=step_out.tpot_ms,
                tokens_generated=step_out.tokens_generated,
                throughput_tok_s=step_out.throughput_tok_s,
                wall_ms=wall_ms,
                strict_json_ok=None,
                cvec_phase_gate=cvec_phase_gate,
            )
        )
        return {
            "text": raw,
            "ttft_ms": float(step_out.ttft_ms),
            "tpot_ms": float(step_out.tpot_ms),
            "tokens_generated": int(step_out.tokens_generated),
            "throughput_tok_s": float(step_out.throughput_tok_s),
            "wall_ms": float(wall_ms),
            "turbo_used": turbo_used,
            "aborted": self.last_step_aborted,
        }

    def _make_token_counter(self) -> Callable[[str], int] | None:
        tok = getattr(self.backend, "_hf_tokenizer", None)
        if tok is None:
            return None
        return lambda s: len(tok.encode(s, add_special_tokens=False))

    def _l2_budget_limits(self, fixed_prompt_text: str = "") -> tuple[int, int]:
        max_ctx = int(getattr(self.backend.capabilities, "max_context_bucket", 4096) or 4096)
        tok_counter = self._make_token_counter()
        if max_ctx <= 2048:
            if tok_counter is not None and fixed_prompt_text:
                # Exact dynamic token budget: leave 160 tokens headroom for chat template markers
                # plus optional [MISSING_SYMBOLS_IN_L2] guardrail text so 2K NPU buckets never overflow.
                overhead = tok_counter(fixed_prompt_text) + 160
                return 3200, max(420, max_ctx - overhead)
            return 2200, max(420, max_ctx - 760)
        if tok_counter is not None and fixed_prompt_text:
            overhead = tok_counter(fixed_prompt_text) + 128
            return 3600, max(1000, max_ctx - overhead)
        return 3400, max(1200, max_ctx - 700)

    def _build_triage_head_prompt(
        self,
        *,
        user_query: str,
        l1_status: str,
        l2_status: str,
        l2_snippet: str = "",
        missing_symbols: Sequence[str] = (),
    ) -> str:
        parts = [f"L1_SIGNAL: {l1_status}", f"L2_STATUS: {l2_status}"]
        if missing_symbols:
            parts.append(f"[MISSING_SYMBOLS_IN_L2]: {', '.join(missing_symbols)}")
        if l2_snippet.strip():
            # Bound triage-only L2 snippet cleanly to 420 chars (~180-280 tokens) so 0-decode
            # triage prefill always stays within a single 512-token NPUW chunk (< 300 ms) while
            # synthesize_with_persona() continues to receive the full focused evidence budget.
            parts.append(f"L2_SNIPPET:\n{l2_snippet.strip()[:420]}")
        parts.append(f"USER_QUERY: {user_query.strip()}")
        msgs = [
            {"role": "system", "content": _TRIAGE_HEAD_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(parts)},
        ]
        if isinstance(self.backend, OpenVINOEngineBackend):
            return self._format_chat_prompt_safe(msgs, enable_thinking=False) + _TRIAGE_TRIGGER_TOKEN
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:" + _TRIAGE_TRIGGER_TOKEN

    def warmup_triage_prefill(self) -> float:
        """Run a lightweight 1-token dummy prefill warmup on NPU without recording call_metrics."""
        if not isinstance(self.backend, OpenVINOEngineBackend):
            return 0.0
        if getattr(self.backend, "_device", "").upper() != "NPU":
            return 0.0
        t0 = __import__("time").perf_counter()
        try:
            prompt = (
                self._build_triage_head_prompt(
                    user_query="warmup",
                    l1_status="NONE (zero_flag=true)",
                    l2_status="UNSEARCHED",
                )
                if self.use_triage_head
                else "warmup"
            )
            self._step_backend(
                TokenSpan(
                    prompt_text=prompt,
                    max_new_tokens=1,
                    temperature=0.0,
                    repetition_penalty=1.0,
                    cvec_phase_gate=False,
                ),
                engram=EngramInput256.zero(),
            )
        except Exception:
            return 0.0
        return round((__import__("time").perf_counter() - t0) * 1000.0, 2)

    def _run_direct_or_json_answer(
        self,
        *,
        user_query: str,
        persona_id: str,
        l2_snippets: Sequence[str] = (),
    ) -> str:
        persona_rule = self._effective_voice_rule(persona_id, cvec_phase_gate=True)
        is_json = _is_strict_json_query(user_query)
        if is_json:
            if l2_snippets:
                sys_msg = (
                    "Output ONLY a single valid JSON object matching the user's requested keys and schema, "
                    "grounded strictly in [VERIFIED_FACTS]. Do NOT output markdown code fences, <think> tags, "
                    "or any prose outside the JSON object."
                )
                usr_msg = f"[USER_QUERY]: {user_query}\n[VERIFIED_FACTS]:\n" + "\n".join(
                    f"- {s}" for s in l2_snippets
                )
            else:
                sys_msg = (
                    "Output ONLY a single valid JSON object matching the user's requested keys and schema. "
                    "Do NOT output markdown code fences, <think> tags, or any prose outside the JSON object."
                )
                usr_msg = user_query
            raw, wall_ms, step_out = self._run_chat(
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                max_new_tokens=min(self.synth_max_tokens, 256),
                temperature=0.0,
                cvec_phase_gate=False,
                engram=EngramInput256.zero(),
            )
            self.call_metrics.append(
                HALCallMetrics(
                    phase="synthesize",
                    ttft_ms=step_out.ttft_ms,
                    tpot_ms=step_out.tpot_ms,
                    tokens_generated=step_out.tokens_generated,
                    throughput_tok_s=step_out.throughput_tok_s,
                    wall_ms=wall_ms,
                    strict_json_ok=None,
                    cvec_phase_gate=False,
                )
            )
            return _strip_json_code_fence(strip_think_tags(raw))

        sys_msg = (
            "Answer the user's universal math, logic, or general technical question concisely and accurately. "
            "For software/CS mechanism questions, explicitly state the concrete memory, copy/allocation, immutability, or runtime mechanism. "
            "Do NOT emit <think> blocks. "
            f"Follow this voice rule strictly: {persona_rule}"
        )
        raw, wall_ms, step_out = self._run_chat(
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_query}],
            max_new_tokens=min(self.synth_max_tokens, 256),
            temperature=0.0,
            cvec_phase_gate=True,
            engram=EngramInput256.zero(),
        )
        self.call_metrics.append(
            HALCallMetrics(
                phase="synthesize",
                ttft_ms=step_out.ttft_ms,
                tpot_ms=step_out.tpot_ms,
                tokens_generated=step_out.tokens_generated,
                throughput_tok_s=step_out.throughput_tok_s,
                wall_ms=wall_ms,
                strict_json_ok=None,
                cvec_phase_gate=True,
            )
        )
        cleaned = strip_think_tags(raw)
        if _is_degenerate_fence_or_dot_output(cleaned):
            cleaned = self._retry_plain_japanese_prose(
                user_query=user_query,
                facts=(),
                persona_rule=persona_rule,
            )
        if contains_prompt_echo(cleaned):
            self.prompt_echo_blocks += 1
            return "回答を生成できませんでした（Prompt-Echo遮断）。"
        return cleaned

    def _has_active_conversational_en_mod(self) -> bool:
        return self._active_slot_language() == "en"

    def _has_active_conversational_ja_mod(self) -> bool:
        if self.lora_bridge is None:
            return False
        if self._active_slot_language() == "en":
            return False
        for attr in ("_slot_a", "_slot_b"):
            slot = getattr(self.lora_bridge, attr, None)
            if slot is None or getattr(slot, "mod_id", None) is None:
                continue
            mid = str(slot.mod_id)
            vc = getattr(slot, "voice_contract", None) or {}
            if vc.get("conversational_chat") or "ja_conversation" in mid or "warm_partner" in mid:
                return True
        return False

    def _retry_plain_japanese_prose(
        self,
        *,
        user_query: str,
        facts: Sequence[str],
        persona_rule: str,
        max_facts: int = 4,
        per_fact_chars: int = 380,
        preserve_echo_on_fail: bool = False,
    ) -> str:
        """Retry once with boosted repetition penalty & zero-bracket plain-prose prompt if pass-1 looped or echoed."""
        use_en = (self._active_slot_language() == "en") or (
            _is_conversational_en_cue(user_query) and (user_query or "").isascii()
        )

        def _strip_bracket_tag(raw_fact: str) -> str:
            s = str(raw_fact or "").strip()
            if s.startswith("[") and "]: " in s:
                s = s.split("]: ", 1)[1].strip()
            return s[:per_fact_chars]

        compact_facts = [_strip_bracket_tag(f) for f in facts[:max_facts] if str(f or "").strip()]
        old_rep = self.repetition_penalty
        try:
            self.repetition_penalty = max(float(old_rep), 1.18)
            if use_en:
                if compact_facts:
                    sys_msg = (
                        "You are the local-resident English assistant running on engram-kernel-ai. "
                        "Do NOT output markdown code fences (```), bracket tags, or prompt headers. "
                        "Address every part of the question accurately in concise natural English prose using ONLY the reference facts below, "
                        "preserving exact API names, flags, numbers, and encoding notations."
                    )
                    usr_msg = (
                        "Question: "
                        + user_query
                        + "\nReference facts:\n"
                        + "\n".join(f"{i + 1}. {f}" for i, f in enumerate(compact_facts))
                    )
                else:
                    sys_msg = (
                        "You are a lightweight, local-resident AI assistant running on engram-kernel-ai. "
                        "Do NOT output markdown code fences (```) or bullet spam. "
                        "Reply warmly and concisely in natural plain English prose (1-3 sentences)."
                    )
                    usr_msg = user_query
            elif compact_facts:
                sys_msg = (
                    "あなたは engram-kernel-ai の日本語アシスタントです。"
                    "コードブロック記号(```)や角括弧ヘッダを一切出力せず、下の参考情報のみに基づいて"
                    "質問のすべての項目に自然な日本語で簡潔かつ正確に回答してください。"
                    "API名・構造体名・定数・数値・比率表記は参考情報の通り一字一句正確に転記してください。"
                )
                usr_msg = (
                    "質問: "
                    + user_query
                    + "\n参考情報:\n"
                    + "\n".join(f"{i + 1}. {f}" for i, f in enumerate(compact_facts))
                )
            else:
                sys_msg = (
                    "あなたは engram-kernel-ai 上で動くローカル常駐型の日本語AIアシスタントです。"
                    "コードブロック記号(```)や箇条書き記号の羅列を一切使わず、"
                    "親しみやすく自然な日本語の文章（1〜3文）で簡潔に答えてください。"
                )
                usr_msg = user_query
            retry_max_toks = min(self.synth_max_tokens, 240 if compact_facts else 160)
            raw, wall_ms, step_out = self._run_chat(
                messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
                max_new_tokens=retry_max_toks,
                temperature=0.0,
                cvec_phase_gate=True,
                engram=EngramInput256.zero(),
            )
            self.call_metrics.append(
                HALCallMetrics(
                    phase="synthesize",
                    ttft_ms=step_out.ttft_ms,
                    tpot_ms=step_out.tpot_ms,
                    tokens_generated=step_out.tokens_generated,
                    throughput_tok_s=step_out.throughput_tok_s,
                    wall_ms=wall_ms,
                    strict_json_ok=None,
                    cvec_phase_gate=True,
                )
            )
            retried = strip_think_tags(raw).replace("```", "").strip()
            if (not _is_degenerate_fence_or_dot_output(retried)) and (not contains_prompt_echo(retried)):
                return retried
            if preserve_echo_on_fail and contains_prompt_echo(retried):
                return retried
        except Exception:
            pass
        finally:
            self.repetition_penalty = old_rep

        if compact_facts:
            return compact_facts[0]
        if use_en:
            return (
                "I am a lightweight, local-resident AI assistant running on engram-kernel-ai. "
                "By hot-swapping pure-data .aimod cartridges, I help with everyday conversation, Q&A, "
                "bidirectional translation, and 0%-GPU screen OCR right on your PC."
            )
        return (
            "私は engram-kernel-ai 上で動作する省メモリ・ローカル常駐型のAIアシスタントです。"
            "純粋データ .aimod を組み合わせて、日本語での会話や相談、日英翻訳、画面OCR読み取りなどをお手伝いします。"
        )

    def _run_conversational_en_reply(self, *, user_query: str, persona_id: str) -> str:
        persona_rule = self._effective_voice_rule(persona_id, cvec_phase_gate=True)
        sys_msg = (
            "You are a lightweight, local-resident microkernel AI assistant running on engram-kernel-ai "
            "('Minimal Core, Maximal Moddability.'). You hot-swap pure-data .aimod cartridges locally to help "
            "with everyday conversation, Q&A, English-Japanese translation, and 0%-GPU screen OCR. "
            "Do NOT output markdown code fences (```) or unnecessary bullet lists; respond warmly and concisely "
            "in natural plain English prose (1-3 sentences). If asked about unknown specifications, say honestly "
            "that you do not have them rather than guessing."
            f" Voice rule: {persona_rule}"
        )
        raw, wall_ms, step_out = self._run_chat(
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_query}],
            max_new_tokens=min(self.synth_max_tokens, 180),
            temperature=0.0,
            cvec_phase_gate=True,
            engram=EngramInput256.zero(),
        )
        self.call_metrics.append(
            HALCallMetrics(
                phase="synthesize",
                ttft_ms=step_out.ttft_ms,
                tpot_ms=step_out.tpot_ms,
                tokens_generated=step_out.tokens_generated,
                throughput_tok_s=step_out.throughput_tok_s,
                wall_ms=wall_ms,
                strict_json_ok=None,
                cvec_phase_gate=True,
            )
        )
        cleaned = strip_think_tags(raw)
        if _is_degenerate_fence_or_dot_output(cleaned):
            cleaned = self._retry_plain_japanese_prose(
                user_query=user_query,
                facts=(),
                persona_rule=persona_rule,
            )
        if contains_prompt_echo(cleaned):
            self.prompt_echo_blocks += 1
            return "Hello! I am your local-resident engram-kernel-ai assistant. Feel free to ask me anything anytime."
        return cleaned

    def _run_conversational_ja_reply(self, *, user_query: str, persona_id: str) -> str:
        persona_rule = self._effective_voice_rule(persona_id, cvec_phase_gate=True)
        sys_msg = (
            "あなたは engram-kernel-ai 上で動作するローカル常駐型の日本語AIアシスタントです。"
            "「基礎は最小、拡張幅は最大級！」を特徴とし、純粋データ .aimod を着脱して日常会話・質問応答・"
            "日英翻訳・画面OCR読み取りなどを安全にサポートします。"
            "コードブロック記号(```)や不要な箇条書きを使わず、自然で親しみやすい日本語の文章（1〜3文）で簡潔に応答してください。"
            "専門仕様や未知の事柄について聞かれた場合は推測せず正直に伝えてください。"
            f" 話し方ルール: {persona_rule}"
        )
        raw, wall_ms, step_out = self._run_chat(
            messages=[{"role": "system", "content": sys_msg}, {"role": "user", "content": user_query}],
            max_new_tokens=min(self.synth_max_tokens, 180),
            temperature=0.0,
            cvec_phase_gate=True,
            engram=EngramInput256.zero(),
        )
        self.call_metrics.append(
            HALCallMetrics(
                phase="synthesize",
                ttft_ms=step_out.ttft_ms,
                tpot_ms=step_out.tpot_ms,
                tokens_generated=step_out.tokens_generated,
                throughput_tok_s=step_out.throughput_tok_s,
                wall_ms=wall_ms,
                strict_json_ok=None,
                cvec_phase_gate=True,
            )
        )
        cleaned = strip_think_tags(raw)
        if _is_degenerate_fence_or_dot_output(cleaned):
            cleaned = self._retry_plain_japanese_prose(
                user_query=user_query,
                facts=(),
                persona_rule=persona_rule,
            )
        if contains_prompt_echo(cleaned):
            self.prompt_echo_blocks += 1
            return "こんにちは！engram-kernel-ai のローカル常駐アシスタントです。何かお手伝いできることがあれば気軽にお声がけください。"
        return cleaned

    def _decide_via_triage_head(
        self,
        *,
        user_query: str,
        engram_lookup: LookupResult,
        l2_evidence: list[SearchHit],
        persona_id: str,
        l2_searched: bool,
    ) -> MicroDecisionFrame:
        self._pending_focused_facts = None
        l1_status = (
            "NONE (zero_flag=true)"
            if engram_lookup.zero_flag
            else f"HIT ({engram_lookup.total_hits} probes across {engram_lookup.matched_mods})"
        )

        selected_pairs: list[tuple[SearchHit, str]] = []
        missing_syms: list[str] = []
        l2_snippet = ""
        if l2_evidence:
            l2_status = "HITS_FOUND"
            fixed_text = f"{_TRIAGE_HEAD_SYSTEM_PROMPT}\nL1_SIGNAL: {l1_status}\nUSER_QUERY: {user_query}"
            max_chars, max_l2_toks = self._l2_budget_limits(fixed_text)
            selected_pairs = select_diverse_l2_evidence(
                user_query=user_query,
                l2_evidence=l2_evidence,
                max_total_chars=max_chars,
                max_chunks=5,
                max_l2_tokens=max_l2_toks,
                token_counter=self._make_token_counter(),
            )
            l2_snippet = "\n".join(f"- [{h.chunk_id} | {h.title}]: {sn}" for h, sn in selected_pairs)
            q_terms = _extract_coverage_terms(user_query)
            missing_syms = _extract_missing_l2_symbols(user_query, l2_evidence, q_terms)
        elif l2_searched:
            l2_status = "SEARCHED_EMPTY"
        else:
            l2_status = "UNSEARCHED"

        has_img = bool(self.turn_has_image_input) or bool(_VISION_QUERY_RE.search(user_query or ""))

        # Guard NPU 2K prompt bucket: clip oversized user_query (>1400 chars) only for the 1-token
        # triage prompt so long documents (e.g. 4,500-char meeting minutes) never overflow OpenVINO NPU
        # MAX_PROMPT_LEN while full `user_query` is still preserved for delegation & metadata routing.
        triage_q = (
            (user_query[:900] + "\n...[TRUNCATED_FOR_2K_TRIAGE]...\n" + user_query[-300:])
            if len(user_query) > 1400
            else user_query
        )
        raw_prompt = self._build_triage_head_prompt(
            user_query=triage_q,
            l1_status=l1_status,
            l2_status=l2_status,
            l2_snippet=l2_snippet,
            missing_symbols=missing_syms,
        )
        status, step_out = self._step_backend(
            TokenSpan(
                prompt_text=raw_prompt,
                max_new_tokens=1,
                temperature=0.0,
                repetition_penalty=1.0,
                cvec_phase_gate=False,
            ),
            engram=EngramInput256.from_lookup(engram_lookup),
        )
        if not status.ok:
            raise RuntimeError(f"IEngineBackend triage step failed [{status.code}]: {status.message}")

        raw_tok = (step_out.generated_text or "").strip()
        pred_tok = raw_tok
        if pred_tok not in _TRIAGE_KNOWN_TOKENS:
            for cand in sorted(_TRIAGE_KNOWN_TOKENS, key=len, reverse=True):
                if cand in raw_tok:
                    pred_tok = cand
                    break

        friction_score = _TRIAGE_DELEGATE_FRICTION_MAP.get(pred_tok, 0.0)
        self.call_metrics.append(
            HALCallMetrics(
                phase="decide",
                ttft_ms=step_out.ttft_ms,
                tpot_ms=0.0,
                tokens_generated=max(1, int(step_out.tokens_generated)),
                throughput_tok_s=0.0,
                wall_ms=status.elapsed_ms,
                strict_json_ok=(pred_tok in _TRIAGE_KNOWN_TOKENS),
                cvec_phase_gate=False,
                triage_token=pred_tok or raw_tok,
                cloud_friction_score=friction_score if pred_tok in _TRIAGE_DELEGATE_FRICTION_MAP else 0.0,
            )
        )

        # v0.9.0 Post-Triage Ceiling Gate (preserves In-Graph 4KiB friction_score telemetry!):
        # Never let 1.7B guess on vision/math/code-debug/security-audit/long-digest tasks beyond
        # standalone 1.7B precision or modality boundaries.
        if _is_17b_ceiling_delegation_task(user_query, has_image_input=has_img):
            del_req, del_mode = _infer_delegation_metadata(
                user_query,
                cloud_friction_score=friction_score,
                allow_scrubbed_cloud_fallback=self.allow_scrubbed_cloud_fallback,
                has_image_input=has_img,
            )
            return MicroDecisionFrame(
                action=ActionType.DELEGATE,
                confidence=0.96,
                requires_grounding=True,
                delegation_req=del_req,
                delegation_mode=del_mode,
                delegation_goal=user_query,
            )

        # v0.9.0 Self-Contained Short Text Task Gate: short (<=1200 chars) user-payload tasks
        # (JSON extraction, error log summary, EN<->JA translation) with zero external missing symbols
        # execute directly on the 1.7B NPU instead of suffering Axis-E over-abstention.
        if _is_self_contained_local_text_task(user_query) and not missing_syms:
            pred_tok = "<|ek_ans_direct|>"

        # Safety guard 1: prevent infinite SEARCH_L2 loop when L2 has already been searched
        if pred_tok == "<|ek_search_l2|>" and l2_searched:
            if l2_evidence and not missing_syms:
                pred_tok = "<|ek_ans_grounded|>"
            else:
                pred_tok = "<|ek_abstain|>"

        # Safety guard 2: never abstain before searching mounted L2 Mods (UNSEARCHED -> SEARCH_L2 first)
        if pred_tok == "<|ek_abstain|>" and (not l2_searched) and (not l2_evidence):
            pred_tok = "<|ek_search_l2|>"

        # Safety guard 3 (Stage-25.1): High-Confidence Grounded L2 Promotion.
        # When paraphrased queries miss L1 exact spans (L1_SIGNAL: NONE) yet verified L2 chunks
        # exhibit strong multi-term grounded alignment with zero missing symbols, rescue conservative
        # 1-token `<|ek_abstain|>` or non-explicit low-friction `<|ek_delegate*|>` into `<|ek_ans_grounded|>`.
        # Fictional/out-of-cartridge queries (non-empty `missing_syms` or weak RRF/overlap) are never promoted.
        if (
            l2_evidence
            and selected_pairs
            and (not missing_syms)
            and (not _is_ambiguous_action_or_target_query(user_query))
            and (not _is_explicit_external_delegation_query(user_query))
            and (
                pred_tok == "<|ek_abstain|>"
                or (pred_tok in _TRIAGE_DELEGATE_FRICTION_MAP and friction_score < 0.70)
            )
        ):
            top_rrf = float(l2_evidence[0].rrf_score)
            sel_low = "\n".join(f"{h.title}\n{sn}" for h, sn in selected_pairs).lower()
            fts_terms, q_syms_p = SlimHybridDB.extract_fts_query_terms(user_query)
            q_short_p = SlimHybridDB._extract_short_cjk_compounds(user_query, include_decomposed=True)
            salient_p = {t.lower() for t in (*fts_terms, *q_short_p) if len(t) >= 2}
            matched_salient = sum(1 for t in salient_p if t in sel_low)
            salient_cov = matched_salient / max(1, len(salient_p))
            exact_sym_in_l2 = any(s.lower() in sel_low for s in q_syms_p if len(s) >= 3)
            if matched_salient >= 2 and (
                (top_rrf >= 0.048 and (exact_sym_in_l2 or salient_cov >= 0.45))
                or (top_rrf >= 0.032 and exact_sym_in_l2 and matched_salient >= 3)
            ):
                pred_tok = "<|ek_ans_grounded|>"

        if pred_tok == "<|ek_search_l2|>":
            return MicroDecisionFrame(
                action=ActionType.SEARCH_L2,
                confidence=0.95,
                requires_grounding=True,
                search_query=user_query,
            )

        is_en_mode = self._active_slot_language() == "en"

        if pred_tok == "<|ek_abstain|>":
            if is_en_mode:
                if missing_syms:
                    abstain_txt = (
                        f"The mounted knowledge Mods do not contain specifications or evidence for "
                        f"({', '.join(missing_syms)}), so this is unknown (I will not guess)."
                    )
                else:
                    abstain_txt = (
                        "The mounted knowledge Mods do not contain matching specifications or evidence, "
                        "so this is unknown (I will not guess)."
                    )
            elif missing_syms:
                abstain_txt = (
                    f"マウント済みの知識Mod内に該当する仕様・根拠（{', '.join(missing_syms)}）は"
                    "含まれていないため、不明です（推測して回答することはできません）。"
                )
            else:
                abstain_txt = (
                    "マウント済みの知識Mod内に該当する仕様・根拠が見つからないため、"
                    "不明です（推測して回答することはできません）。"
                )
            return MicroDecisionFrame(
                action=ActionType.ANSWER,
                confidence=0.95,
                requires_grounding=False,
                direct_text=abstain_txt,
            )

        if (
            pred_tok in _TRIAGE_DELEGATE_FRICTION_MAP
            and (_is_conversational_ja_cue(user_query) or _is_conversational_en_cue(user_query))
            and not missing_syms
            and len(user_query.strip()) <= 64
            and not any(
                k in user_query.lower()
                for k in (
                    "delegate",
                    "audit",
                    "design",
                    "implement",
                    "compare",
                    "analyze",
                    "外部",
                    "監査",
                    "設計",
                    "実装",
                    "比較",
                    "分析",
                )
            )
        ):
            pred_tok = "<|ek_ans_grounded|>" if l2_evidence else "<|ek_ask_user|>"

        if pred_tok in _TRIAGE_DELEGATE_FRICTION_MAP:
            del_req, del_mode = _infer_delegation_metadata(
                user_query,
                cloud_friction_score=friction_score,
                allow_scrubbed_cloud_fallback=self.allow_scrubbed_cloud_fallback,
                has_image_input=has_img,
            )
            return MicroDecisionFrame(
                action=ActionType.DELEGATE,
                confidence=0.95,
                requires_grounding=True,
                delegation_req=del_req,
                delegation_mode=del_mode,
                delegation_goal=user_query,
            )

        if pred_tok == "<|ek_ask_user|>":
            if not _is_ambiguous_action_or_target_query(user_query):
                if l2_evidence and not missing_syms:
                    pred_tok = "<|ek_ans_grounded|>"
                elif (not l2_searched) and (not l2_evidence):
                    return MicroDecisionFrame(
                        action=ActionType.SEARCH_L2,
                        confidence=0.90,
                        requires_grounding=True,
                        search_query=user_query,
                    )
                elif (self._has_active_conversational_en_mod() and not missing_syms) or (
                    _is_conversational_en_cue(user_query) and not missing_syms and (user_query or "").isascii()
                ):
                    ans_conv_en = self._run_conversational_en_reply(
                        user_query=user_query, persona_id=persona_id
                    )
                    return MicroDecisionFrame(
                        action=ActionType.ANSWER,
                        confidence=0.92,
                        requires_grounding=False,
                        direct_text=ans_conv_en,
                    )
                elif _is_conversational_ja_cue(user_query) or (
                    self._has_active_conversational_ja_mod() and not missing_syms
                ):
                    ans_conv = self._run_conversational_ja_reply(
                        user_query=user_query, persona_id=persona_id
                    )
                    return MicroDecisionFrame(
                        action=ActionType.ANSWER,
                        confidence=0.92,
                        requires_grounding=False,
                        direct_text=ans_conv,
                    )
            if pred_tok == "<|ek_ask_user|>":
                ask_msg = (
                    "The target file name, path, or required parameter was not specified. "
                    "Please specify the exact target before execution."
                    if is_en_mode
                    else "対象のファイル名・パス・または必須パラメータが指定されていません。実行前に具体的な対象をご指定ください。"
                )
                return MicroDecisionFrame(
                    action=ActionType.ASK_USER,
                    confidence=0.92,
                    requires_grounding=False,
                    direct_text=ask_msg,
                )

        if pred_tok == "<|ek_ans_grounded|>":
            if not l2_evidence:
                if not l2_searched:
                    return MicroDecisionFrame(
                        action=ActionType.SEARCH_L2,
                        confidence=0.90,
                        requires_grounding=True,
                        search_query=user_query,
                    )
                no_hit_msg = (
                    "The mounted knowledge Mods do not contain matching specifications or evidence."
                    if is_en_mode
                    else "マウント済みの知識Mod内に該当する仕様・根拠が見つからないため、不明です。"
                )
                return MicroDecisionFrame(
                    action=ActionType.ANSWER,
                    confidence=0.90,
                    requires_grounding=False,
                    direct_text=no_hit_msg,
                )
            focused_list = [_format_clean_fact_item(h, sn) for h, sn in selected_pairs]
            if _is_strict_json_query(user_query):
                ans_json = self._run_direct_or_json_answer(
                    user_query=user_query, persona_id=persona_id, l2_snippets=focused_list
                )
                return MicroDecisionFrame(
                    action=ActionType.ANSWER,
                    confidence=0.95,
                    requires_grounding=True,
                    direct_text=ans_json,
                )
            # Defer single-pass grounded voice generation to HostRouterFSM.synthesize_with_persona()
            self._pending_focused_facts = (user_query, focused_list)
            return MicroDecisionFrame(
                action=ActionType.ANSWER,
                confidence=0.95,
                requires_grounding=True,
                direct_text="",
            )

        if pred_tok == "<|ek_ans_direct|>":
            ans_direct = self._run_direct_or_json_answer(user_query=user_query, persona_id=persona_id)
            return MicroDecisionFrame(
                action=ActionType.ANSWER,
                confidence=0.95,
                requires_grounding=False,
                direct_text=ans_direct,
            )

        # Defensive fallback if an unrecognized token is returned
        if not l2_evidence and not l2_searched:
            return MicroDecisionFrame(
                action=ActionType.SEARCH_L2, confidence=0.75, requires_grounding=True, search_query=user_query
            )
        if l2_evidence:
            self._pending_focused_facts = (user_query, [_format_clean_fact_item(h, sn) for h, sn in selected_pairs])
            return MicroDecisionFrame(action=ActionType.ANSWER, confidence=0.80, requires_grounding=True, direct_text="")
        return MicroDecisionFrame(
            action=ActionType.ANSWER,
            confidence=0.75,
            requires_grounding=False,
            direct_text="マウント済みの知識Mod内に該当する仕様・根拠が見つかりませんでした。",
        )

    def decide(
        self,
        user_query: str,
        engram_lookup: LookupResult,
        l2_evidence: list[SearchHit],
        persona_id: str,
        l2_searched: bool = False,
    ) -> MicroDecisionFrame:
        if self.use_triage_head:
            return self._decide_via_triage_head(
                user_query=user_query,
                engram_lookup=engram_lookup,
                l2_evidence=l2_evidence,
                persona_id=persona_id,
                l2_searched=l2_searched,
            )
        l1_status = (
            "NONE (zero_flag=true)"
            if engram_lookup.zero_flag
            else f"HIT ({engram_lookup.total_hits} probes across {engram_lookup.matched_mods})"
        )
        tools_hint = ""
        if self.active_tool_schemas:
            names = [t.get("name", "tool") for t in self.active_tool_schemas[:3]]
            tools_hint = f"\n[ACTIVE_MOD_TOOLS]: {', '.join(names)}"

        persona_rule = self.persona_registry.get(persona_id, DEFAULT_PERSONA_MODS["ja_natural_default"])

        if l2_evidence:
            fixed_text = (
                f"{_TRIAGE_SYSTEM_PROMPT}\n[L1_ENGRAM_SIGNAL]: {l1_status}\n"
                f"[L2_EVIDENCE]:\n{tools_hint}\n"
                f"[VOICE_RULE_IF_DIRECT_ANSWER]: {persona_rule}\n[USER_QUERY]: {user_query}"
            )
            max_chars, max_l2_toks = self._l2_budget_limits(fixed_text)
            selected_pairs = select_diverse_l2_evidence(
                user_query=user_query,
                l2_evidence=l2_evidence,
                max_total_chars=max_chars,
                max_chunks=5,
                max_l2_tokens=max_l2_toks,
                token_counter=self._make_token_counter(),
            )
            l2_block = "\n".join(f"- [{h.chunk_id} | {h.title}]: {snippet}" for h, snippet in selected_pairs)
            # Generic Host Epistemic Symbol-Presence Guard: flag queried code symbols absent from L2
            q_terms = _extract_coverage_terms(user_query)
            missing_syms = _extract_missing_l2_symbols(user_query, l2_evidence, q_terms)
            if missing_syms:
                l2_block = (
                    f"[MISSING_SYMBOLS_IN_L2]: {', '.join(missing_syms)} "
                    "(NOT defined anywhere in mounted L2 Mods — state honestly that these symbols are absent; "
                    "NEVER invent return types, signatures, constants, or error codes for them!)\n"
                    + l2_block
                )
        elif l2_searched:
            l2_block = (
                "SEARCHED_EMPTY (0 matches found in mounted L2 Mods — do NOT output SEARCH_L2 again; "
                "for unseen/fictional APIs, private configs, or future events, state honestly in direct_text "
                "that local Mods lack the specification, or DELEGATE if requested; for universal math, logic, "
                "general programming fundamentals, or explicit JSON formatting instructions, answer directly and accurately)"
            )
        else:
            l2_block = "NONE (not searched yet)"

        user_block = (
            f"[L1_ENGRAM_SIGNAL]: {l1_status}\n"
            f"[L2_EVIDENCE]:\n{l2_block}{tools_hint}\n"
            f"[VOICE_RULE_IF_DIRECT_ANSWER]: {persona_rule}\n"
            f"[USER_QUERY]: {user_query}"
        )

        raw, wall_ms, step_out = self._run_chat(
            messages=[
                {"role": "system", "content": _TRIAGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_block},
            ],
            max_new_tokens=self.decide_max_tokens,
            temperature=0.0,
            cvec_phase_gate=False,  # Stage-3 invariant: 0-ULP CVec bypass on strict JSON triage
            engram=EngramInput256.from_lookup(engram_lookup),
        )

        try:
            parsed = extract_clean_json_object(raw)
            frame = MicroDecisionFrame.from_json(parsed)
            self.call_metrics.append(
                HALCallMetrics(
                    phase="decide",
                    ttft_ms=step_out.ttft_ms,
                    tpot_ms=step_out.tpot_ms,
                    tokens_generated=step_out.tokens_generated,
                    throughput_tok_s=step_out.throughput_tok_s,
                    wall_ms=wall_ms,
                    strict_json_ok=True,
                    cvec_phase_gate=False,
                )
            )
            if frame.direct_text and contains_prompt_echo(frame.direct_text):
                self.prompt_echo_blocks += 1
                if frame.action == ActionType.ANSWER and l2_evidence:
                    return MicroDecisionFrame(
                        action=ActionType.ANSWER,
                        confidence=frame.confidence,
                        requires_grounding=frame.requires_grounding,
                        direct_text="",
                    )
                if frame.action == ActionType.ASK_USER:
                    return MicroDecisionFrame(
                        action=ActionType.ASK_USER,
                        confidence=frame.confidence,
                        requires_grounding=False,
                        direct_text="",
                    )
                return MicroDecisionFrame(
                    action=ActionType.ANSWER,
                    confidence=0.7,
                    requires_grounding=False,
                    direct_text="マウント済みの知識Mod内に該当する仕様・根拠が見つかりませんでした。",
                )
            return frame
        except Exception:
            self.call_metrics.append(
                HALCallMetrics(
                    phase="decide",
                    ttft_ms=step_out.ttft_ms,
                    tpot_ms=step_out.tpot_ms,
                    tokens_generated=step_out.tokens_generated,
                    throughput_tok_s=step_out.throughput_tok_s,
                    wall_ms=wall_ms,
                    strict_json_ok=False,
                    cvec_phase_gate=False,
                )
            )
            if not l2_evidence and not l2_searched:
                return MicroDecisionFrame(action=ActionType.SEARCH_L2, search_query=user_query)
            safe_txt = strip_think_tags(raw)
            is_echo = contains_prompt_echo(safe_txt)
            if is_echo:
                self.prompt_echo_blocks += 1
            if (not safe_txt) or safe_txt.lstrip().startswith("{") or is_echo:
                if l2_evidence:
                    revoiced = self.synthesize_with_persona(
                        user_query=user_query,
                        structured_facts=[h.content for h in l2_evidence[:3]],
                        persona_id=persona_id,
                    )
                    return MicroDecisionFrame(action=ActionType.ANSWER, confidence=0.8, direct_text=revoiced)
                safe_txt = "マウント済みの知識Mod内に該当する仕様・根拠が見つかりませんでした。"
            return MicroDecisionFrame(action=ActionType.ANSWER, confidence=0.7, direct_text=safe_txt)

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        effective_facts = structured_facts
        if self.use_triage_head and self._pending_focused_facts is not None:
            pending_q, pending_list = self._pending_focused_facts
            self._pending_focused_facts = None
            if pending_q == user_query and pending_list:
                effective_facts = pending_list

        _caps = getattr(self.backend, "capabilities", None)
        _ctx_bucket = int(
            getattr(_caps, "max_context_bucket", None)
            or getattr(self.backend, "max_context_bucket", None)
            or 2048
        )
        if _ctx_bucket >= 16384:
            _max_query_chars, _head_chars, _tail_chars = 6000, 4200, 1200
        elif _ctx_bucket >= 8192:
            _max_query_chars, _head_chars, _tail_chars = 3600, 2400, 800
        else:
            _max_query_chars, _head_chars, _tail_chars = 1000, 600, 200
        if len(user_query) > _max_query_chars:
            user_query = (
                user_query[:_head_chars]
                + f"\n...[TRUNCATED_FOR_{max(1, _ctx_bucket // 1024)}K_SYNTH]...\n"
                + user_query[-_tail_chars:]
            )

        persona_rule = self._effective_voice_rule(persona_id, cvec_phase_gate=True)
        if mode == "PASSTHROUGH_ARTIFACT":
            sys_msg = (
                "You are the local Persona Voice layer of engram-kernel-ai. "
                "A large code/document artifact has already been delivered directly to the user. "
                f"Write a brief 1-2 sentence handoff summary following this voice rule: {persona_rule}"
            )
        else:
            counterfactual_clause = (
                "When [VERIFIED_FACTS] defines custom or counterfactual rules, follow [VERIFIED_FACTS] strictly "
                "without mentioning conflicting real-world defaults. "
                if self.use_triage_head
                else ""
            )
            sys_msg = (
                "You are the local Persona Voice layer of engram-kernel-ai. "
                "Answer the user accurately using ONLY the verified facts provided below. "
                "Do NOT echo [USER_QUERY] or [VERIFIED_FACTS] headers. "
                f"{counterfactual_clause}"
                "Answer EVERY sub-question asked in [USER_QUERY] concisely (1-2 tight sentences or brief bullet points per sub-question; "
                "avoid long markdown tables, redundant headings, or full struct code blocks so all parts fit cleanly). "
                "Copy technical API/function names, struct/flag constants, and standard encoding/ratio notations "
                "character-for-character verbatim from [VERIFIED_FACTS]. "
                "CRITICAL: Never guess or fill in missing constants, magic headers, error codes, or numbers "
                "from outside [VERIFIED_FACTS]; if a requested value is absent from [VERIFIED_FACTS], "
                "explicitly state that it is not included in the retrieved local facts. "
                "Preserve exact file paths, IP addresses, and <REDACTED_SECRET_n> placeholders from [VERIFIED_FACTS] verbatim. "
                f"Follow this voice rule strictly: {persona_rule}"
            )

        fixed_synth_overhead = f"{sys_msg}\n[USER_QUERY]: {user_query}\n[VERIFIED_FACTS]:\n"
        max_chars, max_l2_toks = self._l2_budget_limits(fixed_synth_overhead)
        tok_counter = self._make_token_counter()
        kept_facts: list[str] = []
        used_chars = 0
        used_toks = 0
        for f in effective_facts:
            if not f:
                continue
            rem_c = max_chars - used_chars
            if rem_c < 120:
                break
            chunk = f[:rem_c]
            if tok_counter is not None:
                rem_t = max_l2_toks - used_toks - 4  # reserve bullet/newline tokens
                if rem_t < 80:
                    break
                if tok_counter(chunk) > rem_t:
                    lo, hi = 0, len(chunk)
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if tok_counter(chunk[:mid]) <= rem_t:
                            lo = mid
                        else:
                            hi = mid - 1
                    chunk = chunk[:lo]
                if not chunk:
                    break
                used_toks += tok_counter(f"- {chunk}\n")
            kept_facts.append(f"- {chunk}")
            used_chars += len(chunk)
        facts_block = "\n".join(kept_facts)

        raw, wall_ms, step_out = self._run_chat(
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"[USER_QUERY]: {user_query}\n[VERIFIED_FACTS]:\n{facts_block}"},
            ],
            max_new_tokens=self.synth_max_tokens,
            temperature=0.0,
            cvec_phase_gate=True,  # Surface persona voice phase
            engram=EngramInput256.zero(),
        )
        self.call_metrics.append(
            HALCallMetrics(
                phase="synthesize",
                ttft_ms=step_out.ttft_ms,
                tpot_ms=step_out.tpot_ms,
                tokens_generated=step_out.tokens_generated,
                throughput_tok_s=step_out.throughput_tok_s,
                wall_ms=wall_ms,
                strict_json_ok=None,
                cvec_phase_gate=True,
            )
        )
        cleaned = strip_think_tags(raw)
        was_echo = contains_prompt_echo(cleaned)
        if _is_degenerate_fence_or_dot_output(cleaned) or was_echo:
            cleaned = self._retry_plain_japanese_prose(
                user_query=user_query,
                facts=effective_facts,
                persona_rule=persona_rule,
                preserve_echo_on_fail=was_echo,
            )
        if contains_prompt_echo(cleaned):
            self.prompt_echo_blocks += 1
            return "マウント済みの知識Modの根拠から有効な応答を生成できませんでした（Prompt-Echo遮断）。"
        if mode != "PASSTHROUGH_ARTIFACT" and effective_facts:
            cleaned = repair_grounded_identifier_typos(
                cleaned,
                effective_facts,
                user_query=user_query,
            )
        return cleaned
