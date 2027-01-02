"""Stage-24 Track 24-B (Gate 2): Anti-Qwenese CJK Purity Gate & NPU 52K Purifier.

Enforces zero Simplified-CN / Chinese-calque contagion before any SSD Deep Vault
response is spoken or crystallized to `99_user_crystallized.aimod`.

Hard Invariants:
- Zero raw Simplified-CN literals in this file: all Simplified-CN codepoints and
  Chinese-only phrases are defined strictly via `\\uXXXX` escapes so Stage-21 /
  Stage-23 repo hygiene gates pass with 0 hits.
- Whitelists valid JIS X 0208 / CP932 Japanese Kanji and fenced/inline code blocks.
- Preserves 100% of ASCII technical tokens (>= 3 chars), hex constants, numbers,
  and `<LOCAL_PATH_n>` / `<REDACTED_SECRET_n>` placeholders across NPU 52K rewrite.
- Zero-Contagion Hard Block: if any Simplified-CN hit remains after normalization
  (or when no normalizer is available), disk crystallization MUST be blocked (`0` writes).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Callable, Sequence

# Pure Simplified-CN-exclusive codepoints absent from JIS X 0208 / CP932 Japanese.
# Strictly encoded as \uXXXX escapes (zero raw Simplified-CN characters in source).
_RAW_SIMPLIFIED_CN_CODEPOINTS: tuple[str, ...] = (
    # Core Stage-3 PURE_SIMPLIFIED_CN_CHARS set
    "\u8fd9",  # zhe
    "\u4eec",  # men
    "\u8bf4",  # shuo
    "\u4e3a",  # wei
    "\u8fdb",  # jin
    "\u8fd8",  # hai
    "\u5bf9",  # dui
    "\u65f6",  # shi
    "\u8fc7",  # guo
    "\u4e48",  # me
    "\u8bf7",  # qing
    "\u7ed9",  # gei
    "\u8ba9",  # rang
    "\u73b0",  # xian
    "\u8ba4",  # ren
    "\u5173",  # guan
    "\u95ee",  # wen
    "\u9898",  # ti
    "\u4ec5",  # jin
    "\u5e94",  # ying
    "\u8be5",  # gai
    "\u987b",  # xu
    "\u9519",  # cuo
    "\u8bef",  # wu
    "\u7801",  # ma
    "\u68c0",  # jian
    "\u6d4b",  # ce
    "\u5e93",  # ku
    "\u7edf",  # tong
    "\u7ed3",  # jie
    "\u6784",  # gou
    "\u8f93",  # shu
    "\u7f16",  # bian
    "\u8bd1",  # yi
    "\u8fd0",  # yun
    "\u83b7",  # huo
    "\u663e",  # xian
    "\u8be6",  # xiang
    "\u7ec6",  # xi
    "\u8d44",  # zi
    "\u5904",  # chu
    "\u903b",  # luo
    "\u8f91",  # ji
    "\u6267",  # zhi
    "\u8c03",  # diao
    "\u8bd5",  # shi
    "\u62a5",  # bao
    "\u6807",  # biao
    "\u89c4",  # gui
    "\u6743",  # quan
    "\u62a4",  # hu
    "\u9690",  # yin
    "\u94fe",  # lian
    "\u7edc",  # luo
    "\u52a1",  # wu
    "\u6237",  # hu
    "\u8d26",  # zhang
    "\u94a5",  # yao
    "\u60a8",  # nin
    "\u54b1",  # zan
    "\u54ea",  # na
    "\u8c01",  # shei
    "\u5417",  # ma
    "\u5462",  # ne
    "\u5427",  # ba
    "\u554a",  # a
    "\u55ef",  # en
    "\u5457",  # bei
    "\u54a7",  # lie
    # Additional high-frequency technical Simplified-CN codepoints absent from JIS X 0208
    "\u4e2a",  # ge
    "\u7ebf",  # xian (thread/line)
    "\u4ea7",  # chan
    "\u53d1",  # fa
    "\u52a8",  # dong
    "\u673a",  # ji
    "\u7535",  # dian
    "\u636e",  # ju
    "\u5b9e",  # shi
    "\u9645",  # ji
    "\u9a8c",  # yan
    "\u8bc1",  # zheng
    "\u8bb0",  # ji
    "\u5f55",  # lu
    "\u9875",  # ye
    "\u8bbe",  # she
    "\u5907",  # bei
    "\u4f18",  # you
    "\u9a71",  # qu
    "\u53d8",  # bian
    "\u7f13",  # huan
    "\u50a8",  # chu
    "\u5185",  # nei (NOTE: checked below against CP932 filter!)
    # Additional high-frequency conversational Simplified-CN codepoints absent from JIS X 0208
    "\u8bdd",  # hua
    "\u8c22",  # xie
    "\u95f4",  # jian
    "\u5f00",  # kai
    "\u8fde",  # lian
    "\u9009",  # xuan
    "\u6218",  # zhan
    "\u89c9",  # jue
    "\u6837",  # yang
    "\u867d",  # sui
    "\u70b9",  # dian
    "\u5934",  # tou
    "\u5b66",  # xue
    "\u957f",  # chang
    "\u95e8",  # men
    "\u98de",  # fei
    "\u6765",  # lai
    "\u542c",  # ting
    "\u89c1",  # jian
    "\u88c5",  # zhuang
    "\u51fb",  # ji
    "\u7ea7",  # ji
    "\u7ec4",  # zu
    "\u8bad",  # xun
    "\u7ec3",  # lian
    "\u8ba1",  # ji
    "\u6761",  # tiao
    "\u79cd",  # zhong
    "\u7c7b",  # lei
    "\u5f39",  # dan
    "\u836f",  # yao
    "\u80dc",  # sheng
    "\u7b80",  # jian
    "\u5355",  # dan
    "\u590d",  # fu
    "\u8f7b",  # qing
    "\u8fdc",  # yuan
    "\u96be",  # nan
    "\u65e0",  # wu
    "\u51c6",  # zhun
)


def _is_in_cp932(ch: str) -> bool:
    try:
        ch.encode("cp932")
        return True
    except UnicodeEncodeError:
        return False


def _is_in_gb2312(ch: str) -> bool:
    try:
        ch.encode("gb2312")
        return True
    except UnicodeEncodeError:
        return False


# Guarantee 100% JIS X 0208 / CP932 Japanese Kanji whitelist safety at import time:
# includes all non-CP932 GB2312 Simplified-CN CJK Unified Ideographs (~3,385 chars) plus
# explicit non-CP932 entries, so no valid JIS X 0208 Japanese Kanji can ever be flagged.
SIMPLIFIED_CN_EXCLUSIVE_CHARS: frozenset[str] = frozenset(
    {ch for ch in _RAW_SIMPLIFIED_CN_CODEPOINTS if not _is_in_cp932(ch)}
    | {
        chr(cp)
        for cp in range(0x4E00, 0xA000)
        if (not _is_in_cp932(chr(cp))) and _is_in_gb2312(chr(cp))
    }
)
PURE_SIMPLIFIED_CN_CHARS: frozenset[str] = SIMPLIFIED_CN_EXCLUSIVE_CHARS


def find_qwenese_chars(text: str) -> list[str]:
    """Return sorted Simplified-CN-exclusive characters found in `text` (pure stdlib, zero torch)."""
    return sorted({ch for ch in str(text or "") if ch in SIMPLIFIED_CN_EXCLUSIVE_CHARS})

# Common Chinese-only function-word / technical calque sequences (all \uXXXX escaped).
# Includes sequences whose individual Kanji may exist in Japanese (e.g. \u5185\u5b58, \u5e76\u4e14)
# but whose bigram/phrase is unmistakably Simplified Chinese prose rather than Japanese.
CHINESE_CALQUE_PHRASES: tuple[str, ...] = (
    "\u8fd9\u4e2a",  # zhege
    "\u4e3a\u4e86",  # weile
    "\u5185\u5b58",  # neicun (memory in CN)
    "\u7ebf\u7a0b",  # xiancheng (thread in CN)
    "\u901a\u8fc7",  # tongguo
    "\u5e76\u4e14",  # bingqie
    "\u6211\u4eec",  # women
    "\u53ef\u4ee5\u901a\u8fc7",  # keyi tongguo
    "\u9700\u8981\u6ce8\u610f",  # xuyao zhuyi
    "\u6570\u636e\u5e93",  # shujuku
    "\u64cd\u4f5c\u7cfb\u7edf",  # caozuo xitong
    "\u5b9e\u73b0",  # shixian
    "\u8c03\u7528",  # diaoyong
    "\u9519\u8bef",  # cuowu
    "\u4ee3\u7801",  # daima
    "\u5173\u4e8e",  # guanyu
    "\u6839\u636e",  # genju
    "\u670d\u52a1\u5668",  # fuwuqi
    "\u5b58\u50a8",  # cunchu
    "\u7f13\u5b58",  # huancun
    "\u53d8\u91cf",  # bianliang
    "\u51fd\u6570",  # hanshu
    "\u914d\u7f6e\u6587\u4ef6",  # peizhi wenjian
    "\u5982\u679c\u9700\u8981",  # ruguo xuyao
    # High-frequency Chinese conversational syntax & function-word calques (zero valid JA overlap)
    "\u7684\u8bdd",  # de hua
    "\u6ca1\u6709",  # mei you
    "\u600e\u4e48",  # zen me
    "\u4ec0\u4e48",  # shen me
    "\u8fd9\u6837",  # zhe yang
    "\u90a3\u6837",  # na yang
    "\u8fd9\u91cc",  # zhe li
    "\u90a3\u91cc",  # na li
    "\u5982\u679c",  # ru guo
    "\u5c31\u662f",  # jiu shi
    "\u867d\u7136",  # sui ran
    "\u4f46\u662f",  # dan shi
    "\u56e0\u4e3a",  # yin wei
    "\u6211\u89c9\u5f97",  # wo juede
    "\u4e0d\u9519",  # bu cuo
    "\u4e0d\u4f1a",  # bu hui
    "\u8fd8\u662f",  # hai shi
    "\u5e94\u8be5",  # ying gai
    "\u5176\u5b9e",  # qi shi
    # Simplified-CN `机` (U+673A) compound calques whose individual chars are CP932 but never form JA words
    "\u673a\u5185",  # ji nei (機内)
    "\u673a\u4f53",  # ji ti (機体)
    "\u673a\u5668",  # ji qi (機器)
    "\u673a\u4f1a",  # ji hui (機会)
    "\u673a\u80fd",  # ji neng (機能)
)

# Context-guarded Chinese calque bigrams whose individual Kanji all exist in CP932/JIS X 0208.
# Negative lookbehind/lookahead prevents false positives on valid Japanese compounds
# such as 政治的話題 / 日常的話題 / 歴史的話題 / 許可以外 / 認可以降.
CHINESE_CALQUE_CONTEXT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "\u7684\u8a71",  # 的話 (not 的話題 / 的話法 / 的話者 / 的話系 / 的話術)
        re.compile(r"\u7684\u8a71(?![\u984c\u6cd5\u8005\u7cfb\u8853])"),
    ),
    (
        "\u53ef\u4ee5",  # 可以 (valid only inside [許認採賛裁]可以[上下内外前後降来], e.g. 許可以外 / 不許可以外 / 認可以降)
        re.compile(
            r"(?:(?<![\u8a31\u8a8d\u63a1\u8cdb\u88c1])\u53ef\u4ee5"
            r"|\u53ef\u4ee5(?![\u4e0a\u4e0b\u5185\u5916\u524d\u5f8c\u964d\u6765]))"
        ),
    ),
)

_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

# Technical invariants that MUST survive NPU 52K Japanese normalization verbatim
_PLACEHOLDER_RE = re.compile(r"<(?:LOCAL_PATH|USER_PATH|REDACTED_SECRET|PRIVATE_IP|EMAIL)_[0-9]+>")
_HEX_RE = re.compile(r"\b0[xX][0-9A-Fa-f]{2,}\b")
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\d+(?:\.\d+)+|\d+)(?![A-Za-z0-9_])")
_ASCII_TECH_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_.\-:/]{2,}\b")

_COMMON_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "when", "where",
        "only", "also", "then", "than", "have", "has", "are", "was", "were", "will",
        "can", "not", "but", "all", "any", "use", "used", "using", "via", "per",
        "you", "your", "our", "its", "they", "them", "their", "true", "false", "null",
        "none", "note", "info", "warn", "yes", "may", "must", "should", "would",
    }
)


@dataclass(frozen=True)
class CJKPurityReport:
    clean: bool
    target_lang: str
    simplified_cn_hits: int
    matched_chars: tuple[str, ...]
    matched_phrases: tuple[str, ...]
    code_blocks_skipped: int
    elapsed_ms: float


@dataclass(frozen=True)
class CJKPurifyResult:
    text: str
    was_tainted: bool
    normalized: bool
    blocked: bool
    initial_report: CJKPurityReport
    final_report: CJKPurityReport
    missing_invariants: tuple[str, ...] = ()
    reason: str = "clean"


def _strip_code_spans(text: str) -> tuple[str, int]:
    """Remove Markdown fenced & inline code blocks before prose purity scanning."""
    skipped = 0

    def _repl(_m: re.Match[str]) -> str:
        nonlocal skipped
        skipped += 1
        return " "

    no_fence = _FENCED_CODE_RE.sub(_repl, text)
    no_inline = _INLINE_CODE_RE.sub(_repl, no_fence)
    return no_inline, skipped


def audit_cjk_purity(text: str, target_lang: str = "ja") -> CJKPurityReport:
    """Fast (< 0.5 ms) zero-tolerance Simplified-CN & Chinese-calque purity audit."""
    t0 = time.perf_counter()
    raw = str(text or "")
    lang = str(target_lang or "ja").strip().lower()
    if not raw.strip():
        return CJKPurityReport(
            clean=True,
            target_lang=lang,
            simplified_cn_hits=0,
            matched_chars=(),
            matched_phrases=(),
            code_blocks_skipped=0,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )

    prose, skipped = _strip_code_spans(raw)
    found_chars = sorted({ch for ch in prose if ch in SIMPLIFIED_CN_EXCLUSIVE_CHARS})
    found_phrases: list[str] = []
    if lang.startswith("ja") or lang.startswith("en"):
        for phrase in CHINESE_CALQUE_PHRASES:
            if phrase in prose:
                found_phrases.append(phrase)
        for label, pat in CHINESE_CALQUE_CONTEXT_PATTERNS:
            if label not in found_phrases and pat.search(prose):
                found_phrases.append(label)

    hits = len(found_chars) + len(found_phrases)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return CJKPurityReport(
        clean=(hits == 0),
        target_lang=lang,
        simplified_cn_hits=hits,
        matched_chars=tuple(found_chars),
        matched_phrases=tuple(found_phrases),
        code_blocks_skipped=skipped,
        elapsed_ms=round(elapsed_ms, 4),
    )


def extract_technical_invariants(text: str) -> tuple[str, ...]:
    """Extract numbers, hex literals, placeholders, and >=3-char ASCII technical tokens."""
    raw = str(text or "")
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(tok: str) -> None:
        t = tok.strip(".,;:()[]{}\"'")
        if not t or t in seen:
            return
        seen.add(t)
        ordered.append(t)

    for m in _PLACEHOLDER_RE.finditer(raw):
        _add(m.group(0))
    for m in _HEX_RE.finditer(raw):
        _add(m.group(0))
    for m in _NUMBER_TOKEN_RE.finditer(raw):
        _add(m.group(0))
    for m in _ASCII_TECH_RE.finditer(raw):
        tok = m.group(0).strip(".,;:()[]{}\"'")
        if len(tok) < 3:
            continue
        if tok.lower() in _COMMON_EN_STOPWORDS:
            continue
        _add(tok)

    return tuple(ordered)


def verify_invariants_preserved(original_text: str, rewritten_text: str) -> tuple[bool, tuple[str, ...]]:
    """Verify every extracted technical invariant from `original_text` appears verbatim in `rewritten_text`."""
    invariants = extract_technical_invariants(original_text)
    if not invariants:
        return True, ()
    target = str(rewritten_text or "")
    missing = tuple(tok for tok in invariants if tok not in target)
    return (len(missing) == 0), missing


def build_npu_52k_normalization_prompt(
    tainted_text: str,
    *,
    target_lang: str = "ja",
    invariants: Sequence[str] = (),
) -> str:
    """Build a compact bounded prompt for the 52K-vocabulary NPU core to purify Vault facts."""
    inv_line = ", ".join(invariants[:24]) if invariants else "(none)"
    if str(target_lang or "ja").strip().lower().startswith("en"):
        return (
            "Rewrite the following technical notes into clean, concise English factual statements. "
            "Remove all Chinese characters and calques. "
            f"Preserve ALL technical identifiers, numbers, hex values, and placeholders verbatim: {inv_line}\n\n"
            f"INPUT:\n{tainted_text}"
        )
    return (
        "以下の技術メモを、簡体字や中国語表現を一切含まない自然で簡潔な日本語の事実記述に書き直してください。"
        "元の数値・16進定数・ASCII技術識別子・プレースホルダは1文字も改変せずすべて残してください。\n"
        f"必須保持トークン: {inv_line}\n\n"
        f"原文:\n{tainted_text}"
    )


NormalizerFn = Callable[[str, str], str]


def purify_vault_text(
    text: str,
    *,
    target_lang: str = "ja",
    normalizer_fn: NormalizerFn | None = None,
) -> CJKPurifyResult:
    """Run CJK Purity Gate and optional NPU 52K normalization with Zero-Contagion Hard Block.

    Args:
        text: Candidate Deep Vault response or crystallization chunk text.
        target_lang: `"ja"` or `"en"`.
        normalizer_fn: Optional callable `(tainted_text, target_lang) -> clean_text`
            typically backed by the 52K-vocabulary NPU core.

    Returns:
        `CJKPurifyResult`. Whenever `result.blocked` is True, callers MUST NOT write
        anything to `99_user_crystallized.aimod`.
    """
    raw = str(text or "")
    initial = audit_cjk_purity(raw, target_lang=target_lang)
    if initial.clean:
        return CJKPurifyResult(
            text=raw,
            was_tainted=False,
            normalized=False,
            blocked=False,
            initial_report=initial,
            final_report=initial,
            missing_invariants=(),
            reason="clean",
        )

    if normalizer_fn is None:
        return CJKPurifyResult(
            text="",
            was_tainted=True,
            normalized=False,
            blocked=True,
            initial_report=initial,
            final_report=initial,
            missing_invariants=(),
            reason="blocked_no_normalizer",
        )

    try:
        rewritten = str(normalizer_fn(raw, target_lang) or "").strip()
    except Exception as exc:
        return CJKPurifyResult(
            text="",
            was_tainted=True,
            normalized=False,
            blocked=True,
            initial_report=initial,
            final_report=initial,
            missing_invariants=(),
            reason=f"blocked_normalizer_error:{type(exc).__name__}",
        )

    if not rewritten:
        return CJKPurifyResult(
            text="",
            was_tainted=True,
            normalized=False,
            blocked=True,
            initial_report=initial,
            final_report=initial,
            missing_invariants=(),
            reason="blocked_empty_rewrite",
        )

    final_rep = audit_cjk_purity(rewritten, target_lang=target_lang)
    if not final_rep.clean:
        return CJKPurifyResult(
            text="",
            was_tainted=True,
            normalized=False,
            blocked=True,
            initial_report=initial,
            final_report=final_rep,
            missing_invariants=(),
            reason="blocked_residual_simplified_cn",
        )

    inv_ok, missing = verify_invariants_preserved(raw, rewritten)
    if not inv_ok:
        # Deterministically append any dropped verbatim technical constants (pure ASCII / placeholders)
        # while re-auditing purity so zero Simplified-CN can ever sneak in.
        safe_missing = [tok for tok in missing if audit_cjk_purity(tok, target_lang=target_lang).clean]
        if safe_missing:
            rewritten = f"{rewritten.rstrip()} [{' '.join(safe_missing)}]"
            inv_ok, missing = verify_invariants_preserved(raw, rewritten)
            final_rep = audit_cjk_purity(rewritten, target_lang=target_lang)

    if (not final_rep.clean) or (not inv_ok):
        return CJKPurifyResult(
            text="",
            was_tainted=True,
            normalized=False,
            blocked=True,
            initial_report=initial,
            final_report=final_rep,
            missing_invariants=missing,
            reason="blocked_invariant_loss" if not inv_ok else "blocked_residual_simplified_cn",
        )

    return CJKPurifyResult(
        text=rewritten,
        was_tainted=True,
        normalized=True,
        blocked=False,
        initial_report=initial,
        final_report=final_rep,
        missing_invariants=(),
        reason="sanitized_by_npu_52k",
    )
