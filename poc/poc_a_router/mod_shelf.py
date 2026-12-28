"""Detached On-Demand Mod Auto-Recall Plugin (`ModShelf`: Pinned / Auto-Paged / Shelf).

Implements Stage-9 Track 9-A as an optional outer-shell module under `poc/poc_a_router/`,
preserving 100% embedded purity of `poc/ek_core/`:
- Zero `.egm` or `.db` file opens while a Mod remains on the Shelf.
- Enforces `AimodLoader.verify_pure_data_safety()` during catalog scan; any `.aimod`
  containing forbidden executables (`.dll`, `.exe`, `.so`, `.pyd`, `.ps1`, `.bat`, etc.)
  is quarantined and excluded from auto-mounting.
- 3-tier slot management (`Pinned` / `Auto-Paged` / `Shelf`) with deterministic LRU cap
  (`max_auto_mods`, default 3) and lazy idle TTL eviction (`auto_mod_ttl_sec`, default 600s;
  0 disables TTL) evaluated via `time.monotonic()` with zero background threads.
- 0-token `< 1.0 ms` Null-Safe catalog lookup combining explicit keywords, specific symbol
  families, informative title tokens, and 256d INT8 trigger vectors (`trigger.vec` or
  lightweight RAM-only synthesis).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ek_core.aimod_loader import AimodLoader, ModSecurityViolationError
from ek_core.ek_compile_fast import HashedCharNgramEncoder256
from ek_core.slim_db import SlimHybridDB, dot_vec256_int8, pack_vec256_int8
from ek_core.span_hasher import normalize_canonical

# Generic domain-agnostic words excluded from standalone auto-recall triggers so
# general programming / everyday queries never false-mount shelf Mods.
_SHELF_STOPWORDS: frozenset[str] = frozenset(
    {
        "sdk", "api", "mod", "mods", "pack", "core", "docs", "doc", "spec", "specs",
        "guide", "manual", "reference", "client", "server", "runtime", "engine", "system",
        "framework", "library", "plugin", "module", "package", "component", "service",
        "tool", "tools", "helper", "utils", "common", "base", "default", "custom",
        "local", "user", "org", "com", "net", "app", "dev", "test", "bench", "demo",
        "sample", "example", "data", "file", "files", "code", "text", "json", "yaml",
        "blend", "replace", "override", "patch", "update", "version", "release", "beta",
        "alpha", "stable", "final", "mode", "config", "setting", "settings", "profile",
        "csharp", "python", "rust", "java", "javascript", "typescript", "cpp", "dotnet",
        "class", "struct", "method", "function", "buffer", "memory", "cache", "index",
        "query", "search", "router", "agent", "worker", "model", "token", "vector",
        "world", "lore", "story", "game", "general", "architecture", "specifications",
        "counterfactual", "knowledge", "protocol", "overlay", "crystallized",
        "quick", "simple", "basic", "advanced", "modern", "smart", "small", "large",
        "multi", "micro", "super", "hyper", "ultra", "first", "second", "third",
        "english", "japanese", "notes", "extra", "other", "about", "using", "build",
        "start", "check", "state", "input", "output", "value", "entry", "table",
        "binary", "loader", "driver", "parser", "socket", "stream", "thread", "render",
        "shader", "matrix", "layout", "format", "header", "packet", "schema", "bridge",
        "filter", "reader", "writer", "viewer", "editor", "status", "policy", "option",
        "record", "result", "target", "source", "handle", "window", "screen", "object",
        "entity", "vertex", "normal", "shadow", "camera", "static", "public", "global",
        "native", "remote", "secure", "secret", "access", "verify", "reload", "switch",
        "launch", "create", "delete", "insert", "select", "export", "import", "backup",
        "deploy", "branch", "commit", "sqlite", "vulkan", "opengl", "directx", "async",
        "await", "asyncio", "http", "https", "dram", "layer", "context", "alignment",
        "graphics", "kernel", "engram", "telemetry", "space", "deep",
        "アライメント", "バッファ", "グラフィックス", "キャッシュ", "プロトコル", "プロファイル",
        "パラメータ", "アルゴリズム", "アーキテクチャ", "インターフェース", "スレッド", "プロセス",
        "ネットワーク", "セキュリティ", "データベース", "インデックス", "ベクトル", "トークン",
        "フォーマット", "ヘッダ", "スロット", "ペイロード", "リクエスト", "レスポンス",
        "バックエンド", "フロントエンド", "ランタイム", "フレームワーク", "ライブラリ", "プラグイン",
        "コンテナ", "クラス", "メソッド", "オブジェクト", "インスタンス", "ストレージ",
        "デバッグ", "ベンチマーク", "バイナリ", "ローダ", "ローダー", "テキスト", "レイヤー",
        "コンテキスト", "テレメトリ",
        "設定", "仕様", "設計", "構成", "概要", "詳細", "手順", "一覧", "基本", "一般",
        "標準", "共通", "最新", "公式", "専用", "方法", "仕組み", "解説", "機能", "利用",
        "データ", "ファイル", "コード", "メモリ", "システム", "エンジン", "クライアント",
        "サーバー", "パッケージ", "モジュール", "テスト", "サンプル", "バージョン",
    }
)

_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{1,63}")
_QUERY_ASCII_SPLIT_RE = re.compile(r"[a-z0-9][a-z0-9_.\-]*")
_KATAKANA_RE = re.compile(r"[\u30A0-\u30FA\u30FC-\u30FF]{3,}")
_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]{2,}")


def _is_specific_identifier(token: str) -> bool:
    """Return True if token looks like a distinctive code symbol, product name, or proper term."""
    t = token.strip()
    if len(t) < 3:
        return False
    low = t.lower()
    if low in _SHELF_STOPWORDS:
        return False
    if "_" in t:
        return True
    has_digit = any(c.isdigit() for c in t)
    has_alpha = any(c.isalpha() for c in t)
    if has_digit and has_alpha and len(t) >= 4:
        return True
    if any(c.isupper() for c in t[1:]) and any(c.islower() for c in t):
        return True
    if t.isupper() and len(t) >= 4:
        return True
    return False


def _extract_informative_tokens(text: str, *, treat_proper_nouns_as_specific: bool = False) -> tuple[set[str], set[str]]:
    """Extract (informative_tokens_lower, specific_identifiers_lower) without touching .egm/.db."""
    if not text:
        return set(), set()
    info: set[str] = set()
    specific: set[str] = set()

    for raw in _ASCII_WORD_RE.findall(text):
        tok = raw.strip(".-")
        if len(tok) < 3:
            continue
        low = normalize_canonical(tok).strip()
        if len(low) < 3 or low.isdigit() or low in _SHELF_STOPWORDS:
            continue
        if _is_specific_identifier(tok):
            specific.add(low)
            info.add(low)
            # Also record distinctive snake_case prefix (e.g. 'astralore' from 'AstraLore_JP01')
            if "_" in low:
                prefix = low.split("_", 1)[0]
                if len(prefix) >= 5 and prefix not in _SHELF_STOPWORDS and not prefix.isdigit():
                    specific.add(prefix)
                    info.add(prefix)
        elif (
            treat_proper_nouns_as_specific
            and len(tok) >= 5
            and tok[0].isupper()
            and tok[1:].islower()
        ):
            specific.add(low)
            info.add(low)
        elif len(low) >= 4 and not re.fullmatch(r"v\d+(?:\.\d+)*", low):
            info.add(low)

    for span in _KATAKANA_RE.findall(text):
        norm = normalize_canonical(span).strip()
        if len(norm) >= 3 and norm not in _SHELF_STOPWORDS:
            info.add(norm)
            if len(norm) >= 4:
                specific.add(norm)

    for span in _KANJI_RE.findall(text):
        norm = normalize_canonical(span).strip()
        if len(norm) >= 2 and norm not in _SHELF_STOPWORDS:
            info.add(norm)
            if len(norm) >= 4:
                specific.add(norm)

    return info, specific


def _token_matches_query(
    token: str,
    norm_query: str,
    query_tokens_lower: set[str],
    query_ascii_words: set[str],
    query_ascii_prefixes: set[str],
) -> bool:
    """Zero-regex boundary-aware match for ASCII tokens and substring match for CJK tokens."""
    if not token:
        return False
    if token in query_tokens_lower:
        return True
    if token.isascii():
        if token in query_ascii_words:
            return True
        if len(token) >= 5 and token in query_ascii_prefixes:
            return True
        return False
    return len(token) >= 3 and token in norm_query


@dataclass(frozen=True)
class ShelfModEntry:
    """Lightweight in-RAM catalog record for an unmounted `.aimod` (a few KB max, zero .egm/.db handles)."""

    mod_id: str
    display_name: str
    override_mode: str
    path: Path
    version: str
    manifest: dict[str, Any]
    exact_keywords: tuple[str, ...]
    specific_identifiers: tuple[str, ...]
    title_tokens: tuple[str, ...]
    trigger_vec_blob: bytes
    has_native_trigger_vec: bool
    min_cosine_sim: float

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "mod_id": self.mod_id,
            "display_name": self.display_name,
            "override_mode": self.override_mode,
            "version": self.version,
            "path": str(self.path),
            "keywords": list(self.exact_keywords[:16]),
            "has_trigger_vec": self.has_native_trigger_vec,
        }


@dataclass(frozen=True)
class QuarantinedMod:
    """Record of an `.aimod` rejected during shelf scan (e.g. embedded executable or broken manifest)."""

    name: str
    path: str
    reason: str
    detected_at: float

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "reason": self.reason,
            "detected_at": round(self.detected_at, 3),
        }


@dataclass(frozen=True)
class ShelfRecallMatch:
    entry: ShelfModEntry
    score: float
    matched_terms: tuple[str, ...]
    vec_sim: float


@dataclass
class AutoPagedState:
    mod_id: str
    mounted_at_mono: float
    last_used_mono: float
    hit_count: int = 1
    last_score: float = 0.0


class ModShelfCatalog:
    """Lightweight shelf directory scanner & 0-token Null-Safe index (never opens `.egm` or `.db`)."""

    def __init__(self, shelf_dirs: Sequence[str | Path] = ()) -> None:
        self._encoder = HashedCharNgramEncoder256()
        self._shelf_dirs: list[Path] = []
        self._entries: dict[str, ShelfModEntry] = {}
        self._quarantined: list[QuarantinedMod] = []
        for d in shelf_dirs:
            self.add_shelf_dir(d, scan=False)
        if self._shelf_dirs:
            self.scan_all()

    @property
    def shelf_dirs(self) -> tuple[Path, ...]:
        return tuple(self._shelf_dirs)

    @property
    def entries(self) -> dict[str, ShelfModEntry]:
        return self._entries

    @property
    def quarantined(self) -> list[QuarantinedMod]:
        return list(self._quarantined)

    def add_shelf_dir(self, shelf_dir: str | Path, *, scan: bool = True) -> Path:
        p = Path(shelf_dir).resolve()
        if not p.exists() or not p.is_dir():
            raise FileNotFoundError(f"ModShelf directory not found: '{p}'")
        if p not in self._shelf_dirs:
            self._shelf_dirs.append(p)
        if scan:
            self.scan_all()
        return p

    def index_mod_dir(self, mod_dir: str | Path) -> ShelfModEntry:
        """Index a single `.aimod` directory strictly from metadata + trigger.vec (zero `.egm`/`.db` I/O)."""
        root = Path(mod_dir).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f".aimod directory not found: '{root}'")

        # Pure-data security quarantine check runs BEFORE reading any file
        AimodLoader.verify_pure_data_safety(root)

        manifest_file = root / "manifest.json"
        if not manifest_file.exists():
            raise FileNotFoundError(f"Missing manifest.json in '{root}'")

        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        mod_id = str(manifest["mod_id"]).strip()
        if not mod_id:
            raise ValueError(f"Empty mod_id in '{manifest_file}'")

        display_name = str(manifest.get("display_name", mod_id)).strip()
        version = str(manifest.get("version", "0.1.0"))
        comps = manifest.get("components", {})
        egm_cfg = comps.get("l1_engram") if isinstance(comps, dict) else None
        override_mode = (
            str(egm_cfg.get("override_mode", "blend"))
            if isinstance(egm_cfg, dict) and str(egm_cfg.get("override_mode", "blend")) in ("blend", "replace")
            else "blend"
        )

        act = manifest.get("activation", {}) if isinstance(manifest.get("activation"), dict) else {}
        min_cosine_sim = float(act.get("min_cosine_sim", 0.25))

        exact_kws: set[str] = set()
        specific_ids: set[str] = set()
        title_toks: set[str] = set()

        # 1. Explicit manifest activation.keywords & tags
        raw_kws = list(act.get("keywords", []) or [])
        raw_tags = list(manifest.get("tags", []) or [])
        for raw_kw in (*raw_kws, *raw_tags):
            s = str(raw_kw).strip()
            if not s:
                continue
            norm_kw = normalize_canonical(s).strip()
            if len(norm_kw) >= 3 and norm_kw not in _SHELF_STOPWORDS:
                exact_kws.add(norm_kw)
                if _is_specific_identifier(s) or (not norm_kw.isascii() and len(norm_kw) >= 3):
                    specific_ids.add(norm_kw)
                if "_" in norm_kw:
                    pref = norm_kw.split("_", 1)[0]
                    if len(pref) >= 5 and pref not in _SHELF_STOPWORDS and not pref.isdigit():
                        specific_ids.add(pref)
            sub_info, sub_spec = _extract_informative_tokens(s)
            title_toks.update(sub_info)
            specific_ids.update(sub_spec)

        # 2. Display name, description, and distinctive mod_id tail segments
        desc = str(manifest.get("description", "") or "")
        dn_info, dn_spec = _extract_informative_tokens(display_name, treat_proper_nouns_as_specific=True)
        title_toks.update(dn_info)
        specific_ids.update(dn_spec)
        if desc:
            d_info, d_spec = _extract_informative_tokens(desc, treat_proper_nouns_as_specific=False)
            title_toks.update(d_info)
            specific_ids.update(d_spec)

        for seg in re.split(r"[.\-/]+", mod_id):
            seg_low = normalize_canonical(seg).strip()
            if len(seg_low) >= 4 and seg_low not in _SHELF_STOPWORDS and not seg_low.startswith("stage"):
                title_toks.add(seg_low)
                if "_" in seg_low:
                    specific_ids.add(seg_low)

        # 3. Optional lightweight routing/tools.json metadata (never .egm or .db)
        tools_rel = comps.get("tools") if isinstance(comps, dict) else None
        if tools_rel and (root / str(tools_rel)).is_file():
            try:
                raw_t = json.loads((root / str(tools_rel)).read_text(encoding="utf-8"))
                t_list = raw_t.get("tools", raw_t) if isinstance(raw_t, dict) else raw_t
                if isinstance(t_list, list):
                    for item in t_list:
                        if isinstance(item, dict):
                            t_info, t_spec = _extract_informative_tokens(
                                f"{item.get('name', '')} {item.get('description', '')}"
                            )
                            title_toks.update(t_info)
                            specific_ids.update(t_spec)
            except Exception:
                pass

        # 4. 256d INT8 representative trigger vector (read 258B trigger.vec if present, else synthesize in RAM)
        trig_rel = act.get("trigger_vec")
        trig_path = (root / str(trig_rel)) if trig_rel else (root / "trigger.vec")
        has_native_trig = False
        trig_blob: bytes | None = None
        if trig_path.is_file():
            raw_bytes = trig_path.read_bytes()
            if len(raw_bytes) == 258:
                trig_blob = raw_bytes
                has_native_trig = True

        if trig_blob is None:
            summary_ctx = " ".join(sorted(exact_kws | specific_ids | title_toks)[:48])
            vec = self._encoder(display_name, summary_ctx or display_name)
            trig_blob = pack_vec256_int8(vec)

        entry = ShelfModEntry(
            mod_id=mod_id,
            display_name=display_name,
            override_mode=override_mode,
            path=root,
            version=version,
            manifest=manifest,
            exact_keywords=tuple(sorted(exact_kws)),
            specific_identifiers=tuple(sorted(specific_ids)),
            title_tokens=tuple(sorted(title_toks)),
            trigger_vec_blob=trig_blob,
            has_native_trigger_vec=has_native_trig,
            min_cosine_sim=min_cosine_sim,
        )
        self._entries[mod_id] = entry
        return entry

    def scan_all(self) -> dict[str, int]:
        """Rescan all configured shelf directories (direct `*.aimod` children)."""
        new_entries: dict[str, ShelfModEntry] = {}
        new_quarantined: list[QuarantinedMod] = []
        seen_paths: set[Path] = set()

        for sdir in self._shelf_dirs:
            if not sdir.is_dir():
                continue
            candidates = sorted(
                (p for p in sdir.iterdir() if p.is_dir() and p.name.endswith(".aimod")),
                key=lambda p: p.name.lower(),
            )
            for mod_dir in candidates:
                resolved = mod_dir.resolve()
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                try:
                    entry = self.index_mod_dir(resolved)
                    new_entries[entry.mod_id] = entry
                except ModSecurityViolationError as exc:
                    new_quarantined.append(
                        QuarantinedMod(
                            name=mod_dir.name,
                            path=str(resolved),
                            reason=str(exc),
                            detected_at=time.time(),
                        )
                    )
                except Exception as exc:
                    new_quarantined.append(
                        QuarantinedMod(
                            name=mod_dir.name,
                            path=str(resolved),
                            reason=f"{type(exc).__name__}: {exc}",
                            detected_at=time.time(),
                        )
                    )

        self._entries = new_entries
        self._quarantined = new_quarantined
        return {"indexed": len(new_entries), "quarantined": len(new_quarantined)}

    def lookup(
        self,
        query_text: str,
        *,
        query_vec_256: Sequence[float] | None = None,
        exclude_mod_ids: set[str] | frozenset[str] = frozenset(),
        max_results: int = 2,
    ) -> list[ShelfRecallMatch]:
        """Zero-token `< 1.0 ms` Null-Safe catalog lookup for on-demand auto-recall."""
        if not self._entries or not query_text or not query_text.strip():
            return []

        norm_q = normalize_canonical(query_text)
        q_terms, q_specific_syms = SlimHybridDB.extract_fts_query_terms(query_text)
        q_short_cjk = SlimHybridDB._extract_short_cjk_compounds(query_text)
        q_tok_set = {normalize_canonical(t).strip() for t in (*q_terms, *q_specific_syms, *q_short_cjk) if t}
        q_sym_set = {normalize_canonical(s).strip() for s in q_specific_syms if s}
        q_ascii_words: set[str] = set()
        q_ascii_prefixes: set[str] = set()
        for raw_w in _QUERY_ASCII_SPLIT_RE.findall(norm_q):
            w = raw_w.strip(".-")
            if not w:
                continue
            q_ascii_words.add(w)
            if "." in w:
                for dp in w.split("."):
                    if dp:
                        q_ascii_words.add(dp)
                        if "_" in dp:
                            q_ascii_prefixes.add(dp.split("_", 1)[0])
            if "_" in w:
                q_ascii_prefixes.add(w.split("_", 1)[0])

        q_vec = list(query_vec_256) if query_vec_256 is not None else self._encoder(query_text[:32], query_text)
        q_blob = pack_vec256_int8(q_vec)

        matches: list[ShelfRecallMatch] = []
        for mod_id, entry in self._entries.items():
            if mod_id in exclude_mod_ids:
                continue

            matched_terms: list[str] = []
            seen_m: set[str] = set()
            strong_hits = 0
            kw_hits = 0
            title_hits = 0

            # 1. Specific identifiers (highest precision: product names, CamelCase/snake_case symbols, CJK proper names)
            for sid in entry.specific_identifiers:
                if _token_matches_query(sid, norm_q, q_tok_set, q_ascii_words, q_ascii_prefixes):
                    strong_hits += 1
                    if sid not in seen_m:
                        seen_m.add(sid)
                        matched_terms.append(sid)

            # 2. Explicit manifest keywords
            for kw in entry.exact_keywords:
                if kw in seen_m:
                    kw_hits += 1
                    continue
                if _token_matches_query(kw, norm_q, q_tok_set, q_ascii_words, q_ascii_prefixes):
                    kw_hits += 1
                    seen_m.add(kw)
                    matched_terms.append(kw)
                    if kw in q_sym_set or len(kw) >= 5 or not kw.isascii():
                        strong_hits += 1

            # 3. Informative title/description/mod_id tokens
            for tt in entry.title_tokens:
                if tt in seen_m:
                    continue
                if _token_matches_query(tt, norm_q, q_tok_set, q_ascii_words, q_ascii_prefixes):
                    title_hits += 1
                    seen_m.add(tt)
                    matched_terms.append(tt)

            vec_sim = max(0.0, float(dot_vec256_int8(q_blob, entry.trigger_vec_blob)))
            total_lex = len(matched_terms)
            score = (1.15 * strong_hits) + (0.65 * kw_hits) + (0.45 * title_hits) + (0.85 * vec_sim)

            # Null-Safe gating: reject general chat, math, and lexical near-misses
            accepted = False
            if strong_hits >= 1 and score >= 0.90:
                accepted = True
            elif total_lex >= 2 and score >= 0.95:
                accepted = True
            elif total_lex >= 1 and vec_sim >= max(entry.min_cosine_sim, 0.34) and score >= 0.80:
                accepted = True
            elif entry.has_native_trigger_vec and vec_sim >= max(0.58, entry.min_cosine_sim + 0.28):
                accepted = True

            if accepted:
                matches.append(
                    ShelfRecallMatch(
                        entry=entry,
                        score=round(score, 4),
                        matched_terms=tuple(matched_terms[:8]),
                        vec_sim=round(vec_sim, 4),
                    )
                )

        if not matches:
            return []

        matches.sort(key=lambda m: (m.score, m.vec_sim, m.entry.mod_id), reverse=True)
        # Keep only top candidate(s) close to the leader so an unrelated second Mod is not pulled in
        best_score = matches[0].score
        filtered = [matches[0]]
        for cand in matches[1 : max(1, max_results)]:
            if cand.score >= max(0.95, best_score * 0.65):
                filtered.append(cand)
        return filtered[: max(1, max_results)]


class ModShelfManager:
    """Manages 3-tier slots (Pinned / Auto-Paged / Shelf) + LRU cap + lazy monotonic Idle TTL."""

    def __init__(
        self,
        shelf_dirs: Sequence[str | Path] = (),
        *,
        pinned_mod_ids: Sequence[str] = (),
        auto_recall_enabled: bool = True,
        max_auto_mods: int = 3,
        auto_mod_ttl_sec: float = 600.0,
    ) -> None:
        if int(max_auto_mods) < 0:
            raise ValueError("max_auto_mods must be >= 0")
        if float(auto_mod_ttl_sec) < 0.0:
            raise ValueError("auto_mod_ttl_sec must be >= 0.0")

        self.catalog = ModShelfCatalog(shelf_dirs=shelf_dirs)
        self.auto_recall_enabled: bool = bool(auto_recall_enabled)
        self.max_auto_mods: int = int(max_auto_mods)
        self.auto_mod_ttl_sec: float = float(auto_mod_ttl_sec)
        self._pinned_order: list[str] = []
        for mid in pinned_mod_ids:
            if mid and mid not in self._pinned_order:
                self._pinned_order.append(str(mid))
        self._auto_paged: dict[str, AutoPagedState] = {}

    @property
    def pinned_order(self) -> tuple[str, ...]:
        return tuple(self._pinned_order)

    @property
    def auto_paged_ids(self) -> tuple[str, ...]:
        # Deterministic order: oldest mounted first, newest recalled highest priority
        ordered = sorted(self._auto_paged.values(), key=lambda st: (st.mounted_at_mono, st.mod_id))
        return tuple(st.mod_id for st in ordered)

    @property
    def combined_load_order(self) -> tuple[str, ...]:
        return self.pinned_order + self.auto_paged_ids

    def sync_pinned_order(self, pinned_ids: Sequence[str]) -> None:
        new_pinned: list[str] = []
        for mid in pinned_ids:
            s = str(mid)
            if s and s not in new_pinned:
                new_pinned.append(s)
                self._auto_paged.pop(s, None)
        self._pinned_order = new_pinned

    def pin_mod(self, mod_id: str) -> None:
        self._auto_paged.pop(mod_id, None)
        if mod_id not in self._pinned_order:
            self._pinned_order.append(mod_id)

    def unpin_mod(self, mod_id: str) -> bool:
        removed = False
        if mod_id in self._pinned_order:
            self._pinned_order.remove(mod_id)
            removed = True
        if mod_id in self._auto_paged:
            del self._auto_paged[mod_id]
            removed = True
        return removed

    def move_pinned(self, mod_id: str, direction: str) -> bool:
        if mod_id not in self._pinned_order:
            return False
        idx = self._pinned_order.index(mod_id)
        if direction == "move_up" and idx > 0:
            self._pinned_order[idx - 1], self._pinned_order[idx] = (
                self._pinned_order[idx],
                self._pinned_order[idx - 1],
            )
            return True
        if direction == "move_down" and idx < len(self._pinned_order) - 1:
            self._pinned_order[idx + 1], self._pinned_order[idx] = (
                self._pinned_order[idx],
                self._pinned_order[idx + 1],
            )
            return True
        return False

    def touch_auto_mod(
        self,
        mod_id: str,
        *,
        now_mono: float | None = None,
        increment_hits: bool = True,
    ) -> bool:
        st = self._auto_paged.get(mod_id)
        if st is None:
            return False
        st.last_used_mono = time.monotonic() if now_mono is None else float(now_mono)
        if increment_hits:
            st.hit_count += 1
        return True

    def evict_expired_and_overflow(self, *, now_mono: float | None = None) -> list[str]:
        """Lazily evict TTL-expired and LRU-overflow auto-paged Mods (zero background threads)."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        evicted: list[str] = []

        # 1. Idle TTL eviction (disabled when auto_mod_ttl_sec <= 0)
        if self.auto_mod_ttl_sec > 0.0:
            expired = [
                mid
                for mid, st in self._auto_paged.items()
                if (now - st.last_used_mono) >= self.auto_mod_ttl_sec
            ]
            expired.sort(key=lambda mid: (self._auto_paged[mid].last_used_mono, mid))
            for mid in expired:
                del self._auto_paged[mid]
                evicted.append(mid)

        # 2. LRU cap eviction (evict least-recently-used auto-paged Mod first)
        while len(self._auto_paged) > self.max_auto_mods:
            victim_id = min(
                self._auto_paged.keys(),
                key=lambda mid: (
                    self._auto_paged[mid].last_used_mono,
                    self._auto_paged[mid].mounted_at_mono,
                    mid,
                ),
            )
            del self._auto_paged[victim_id]
            evicted.append(victim_id)

        return evicted

    def stage_auto_recalled(
        self,
        matches: Sequence[ShelfRecallMatch],
        *,
        now_mono: float | None = None,
    ) -> tuple[list[ShelfRecallMatch], list[str]]:
        """Promote recalled Shelf Mods into Auto-Paged and evict LRU overflow if needed."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        if self.max_auto_mods <= 0:
            return [], self.evict_expired_and_overflow(now_mono=now)

        added: list[ShelfRecallMatch] = []
        # Reserve cap so newly recalled mods fit cleanly
        for idx, m in enumerate(matches[: self.max_auto_mods]):
            mid = m.entry.mod_id
            if mid in self._pinned_order:
                continue
            ts = now + idx * 1e-6
            if mid in self._auto_paged:
                st = self._auto_paged[mid]
                st.last_used_mono = ts
                st.hit_count += 1
                st.last_score = m.score
            else:
                self._auto_paged[mid] = AutoPagedState(
                    mod_id=mid,
                    mounted_at_mono=ts,
                    last_used_mono=ts,
                    hit_count=1,
                    last_score=m.score,
                )
                added.append(m)

        evicted = self.evict_expired_and_overflow(now_mono=now)
        return added, evicted

    def lookup_shelf(
        self,
        query_text: str,
        *,
        query_vec_256: Sequence[float] | None = None,
        max_results: int = 2,
    ) -> list[ShelfRecallMatch]:
        if not self.auto_recall_enabled or self.max_auto_mods <= 0:
            return []
        exclude = set(self._pinned_order) | set(self._auto_paged.keys())
        return self.catalog.lookup(
            query_text,
            query_vec_256=query_vec_256,
            exclude_mod_ids=exclude,
            max_results=min(max_results, self.max_auto_mods),
        )

    def build_snapshot(
        self,
        registered_mods: dict[str, Any],
        *,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        now = time.monotonic() if now_mono is None else float(now_mono)

        def _entry_info(mid: str) -> dict[str, Any]:
            if mid in self.catalog.entries:
                return self.catalog.entries[mid].to_public_dict()
            reg = registered_mods.get(mid)
            if reg is not None:
                egm_cfg = reg.manifest.get("components", {}).get("l1_engram", {})
                omode = str(egm_cfg.get("override_mode", "blend")) if isinstance(egm_cfg, dict) else "blend"
                return {
                    "mod_id": reg.mod_id,
                    "display_name": reg.display_name,
                    "override_mode": omode,
                    "version": str(reg.manifest.get("version", "0.1.0")),
                    "path": str(reg.root_dir),
                    "keywords": list(reg.keywords[:16]),
                    "has_trigger_vec": reg.trigger_vec_blob is not None,
                }
            return {
                "mod_id": mid,
                "display_name": mid,
                "override_mode": "blend",
                "version": "0.1.0",
                "path": "",
                "keywords": [],
                "has_trigger_vec": False,
            }

        pinned_list: list[dict[str, Any]] = []
        for idx, mid in enumerate(self._pinned_order):
            d = _entry_info(mid)
            d["tier"] = "pinned"
            d["load_order_index"] = idx
            pinned_list.append(d)

        auto_list: list[dict[str, Any]] = []
        for st in sorted(self._auto_paged.values(), key=lambda x: (x.last_used_mono, x.mod_id), reverse=True):
            idle_s = max(0.0, now - st.last_used_mono)
            ttl_rem = (
                max(0.0, self.auto_mod_ttl_sec - idle_s)
                if self.auto_mod_ttl_sec > 0.0
                else None
            )
            d = _entry_info(st.mod_id)
            d["tier"] = "auto_paged"
            d["idle_sec"] = round(idle_s, 2)
            d["ttl_remaining_sec"] = round(ttl_rem, 2) if ttl_rem is not None else None
            d["hit_count"] = st.hit_count
            d["last_score"] = round(st.last_score, 4)
            auto_list.append(d)

        active_set = set(self._pinned_order) | set(self._auto_paged.keys())
        shelf_list: list[dict[str, Any]] = []
        for mid in sorted(self.catalog.entries.keys()):
            if mid in active_set:
                continue
            d = self.catalog.entries[mid].to_public_dict()
            d["tier"] = "shelf"
            shelf_list.append(d)

        return {
            "status": "ok",
            "auto_recall_enabled": self.auto_recall_enabled,
            "max_auto_mods": self.max_auto_mods,
            "auto_mod_ttl_sec": self.auto_mod_ttl_sec,
            "shelf_dirs": [str(p) for p in self.catalog.shelf_dirs],
            "pinned_mods": pinned_list,
            "auto_paged_mods": auto_list,
            "shelf_mods": shelf_list,
            "quarantined_mods": [q.to_public_dict() for q in self.catalog.quarantined],
        }
