"""Generic Pure-Data Utterance Bridge (`en -> ja` / source-to-target) for `roleplay_world` `.aimod`.

Loads an optional pure-data `utterance_bridge.json` referenced by `manifest.json["components"]["utterance_bridge"]`
and deterministically maps canned game UI utterances (`role: "user"`) and NPC opening greetings
(`role: "assistant"`) into natural target-language text in `< 0.2 ms` before PersonaBridge, L2 lore
retrieval, and local LLM inference.

Hard Invariants:
- 100% game-agnostic and IP-neutral: zero hardcoded game titles, character names, or dialogue strings.
- Pure Python stdlib (`json`, `re`, `pathlib`).
- Strict path-traversal guard (must reside inside `mod_dir`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

_LEADING_MOOD_TAG_RE = re.compile(r"^(\s*\[[A-Za-z_\-]{2,20}\]\s*)(.*)$", re.DOTALL)
_WS_COLLAPSE_RE = re.compile(r"\s+")


def _normalize_key(text: str) -> str:
    return _WS_COLLAPSE_RE.sub(" ", str(text or "").strip()).lower()


@dataclass(frozen=True)
class UtteranceMatch:
    """Structured metadata returned when an utterance matches a pure-data dictionary entry."""

    translated: str
    normalized_key: str
    en_key: str
    category: str = ""
    topic_id: str = ""
    extracted_args: tuple[tuple[str, str], ...] = ()

    @property
    def args_dict(self) -> dict[str, str]:
        return dict(self.extracted_args)


class _ExactEntry:
    __slots__ = ("ja", "en_key", "normalized_key", "category", "topic_id")

    def __init__(
        self,
        ja: str,
        *,
        en_key: str,
        normalized_key: str,
        category: str = "",
        topic_id: str = "",
    ) -> None:
        self.ja = ja
        self.en_key = en_key
        self.normalized_key = normalized_key
        self.category = category
        self.topic_id = topic_id


class _CompiledTemplate:
    __slots__ = ("regex", "ja_template", "en_key", "normalized_key", "category", "topic_id")

    def __init__(
        self,
        regex: re.Pattern[str],
        ja_template: str,
        *,
        en_key: str = "",
        normalized_key: str = "",
        category: str = "",
        topic_id: str = "",
    ) -> None:
        self.regex = regex
        self.ja_template = ja_template
        self.en_key = en_key
        self.normalized_key = normalized_key
        self.category = category
        self.topic_id = topic_id


class UtteranceBridge:
    """Fast (`< 0.2 ms`) deterministic exact + placeholder-regex utterance translator."""

    def __init__(self, data: Mapping[str, Any] | None = None) -> None:
        self._player_exact: dict[str, _ExactEntry] = {}
        self._player_templates: list[_CompiledTemplate] = []
        self._npc_exact: dict[str, _ExactEntry] = {}
        self._npc_templates: list[_CompiledTemplate] = []
        self._expansions: dict[str, str] = {}
        self._total_entries: int = 0

        if not isinstance(data, Mapping):
            return

        # Flatten optional placeholder_expansions (e.g. {"lounge_spot": {"en phrase": "ja phrase"}})
        raw_exp = data.get("placeholder_expansions")
        if isinstance(raw_exp, Mapping):
            for _group, mapping in raw_exp.items():
                if isinstance(mapping, Mapping):
                    for k, v in mapping.items():
                        nk = _normalize_key(str(k))
                        vv = str(v or "").strip()
                        if nk and vv:
                            self._expansions[nk] = vv
                elif isinstance(mapping, str):
                    nk = _normalize_key(str(_group))
                    vv = mapping.strip()
                    if nk and vv:
                        self._expansions[nk] = vv

        self._load_section(data.get("player_utterances"), self._player_exact, self._player_templates)
        self._load_section(data.get("npc_greetings"), self._npc_exact, self._npc_templates)
        self._total_entries = (
            len(self._player_exact)
            + len(self._player_templates)
            + len(self._npc_exact)
            + len(self._npc_templates)
        )

    @staticmethod
    def _load_section(
        section: Any,
        exact_dst: dict[str, _ExactEntry],
        tmpl_dst: list[_CompiledTemplate],
    ) -> None:
        if not isinstance(section, Mapping):
            return
        raw_exact = section.get("exact")
        if isinstance(raw_exact, Mapping):
            for en_k, val in raw_exact.items():
                ja_val = ""
                norm_k = ""
                cat = ""
                tid = ""
                if isinstance(val, Mapping):
                    ja_val = str(val.get("ja") or val.get("target") or "").strip()
                    norm_k = _normalize_key(str(val.get("normalized_key") or en_k))
                    cat = str(val.get("category") or "").strip()
                    tid = str(val.get("topic_id") or "").strip()
                elif isinstance(val, str):
                    ja_val = val.strip()
                    norm_k = _normalize_key(str(en_k))
                if norm_k and ja_val:
                    entry = _ExactEntry(
                        ja_val,
                        en_key=str(en_k),
                        normalized_key=norm_k,
                        category=cat,
                        topic_id=tid,
                    )
                    exact_dst[norm_k] = entry
                    nk_en = _normalize_key(str(en_k))
                    if nk_en and nk_en not in exact_dst:
                        exact_dst[nk_en] = entry

        raw_tmpls = section.get("templates")
        if isinstance(raw_tmpls, Sequence) and not isinstance(raw_tmpls, (str, bytes)):
            for item in raw_tmpls:
                if not isinstance(item, Mapping):
                    continue
                pat_str = str(item.get("regex") or "").strip()
                ja_tmpl = str(item.get("ja_template") or item.get("ja") or "").strip()
                if not pat_str or not ja_tmpl:
                    continue
                try:
                    compiled = re.compile(pat_str, re.IGNORECASE)
                except re.error:
                    continue
                en_key = str(item.get("en") or item.get("en_body") or pat_str).strip()
                norm_k = _normalize_key(en_key)
                cat = str(item.get("category") or "").strip()
                tid = str(item.get("topic_id") or "").strip()
                tmpl_dst.append(
                    _CompiledTemplate(
                        compiled,
                        ja_tmpl,
                        en_key=en_key,
                        normalized_key=norm_k,
                        category=cat,
                        topic_id=tid,
                    )
                )

    @property
    def is_empty(self) -> bool:
        return self._total_entries == 0

    @property
    def total_entries(self) -> int:
        return self._total_entries

    def _expand_placeholder_value(self, raw_val: str) -> str:
        cleaned = str(raw_val or "").strip()
        if not cleaned:
            return cleaned
        hit = self._expansions.get(_normalize_key(cleaned))
        return hit if hit is not None else cleaned

    def _match_body(
        self,
        body: str,
        exact_map: Mapping[str, _ExactEntry],
        templates: Sequence[_CompiledTemplate],
    ) -> UtteranceMatch | None:
        if not body:
            return None
        norm = _normalize_key(body)
        exact_hit = exact_map.get(norm)
        if exact_hit is not None:
            return UtteranceMatch(
                translated=exact_hit.ja,
                normalized_key=exact_hit.normalized_key,
                en_key=exact_hit.en_key,
                category=exact_hit.category,
                topic_id=exact_hit.topic_id,
                extracted_args=(),
            )

        compact = _WS_COLLAPSE_RE.sub(" ", body.strip())
        for tmpl in templates:
            m = tmpl.regex.match(compact)
            if not m:
                continue
            raw_gd = {k: str(v or "").strip() for k, v in m.groupdict().items() if v is not None}
            exp_gd = {k: self._expand_placeholder_value(v) for k, v in raw_gd.items()}
            out = tmpl.ja_template
            # Replace `{key}` placeholders safely without failing on literal braces
            for k, v in exp_gd.items():
                out = out.replace("{" + k + "}", v)
            # Support legacy `%s` if a template didn't pre-normalize to `{arg0}`
            if "%s" in out and "arg0" in exp_gd:
                out = out.replace("%s", exp_gd["arg0"], 1)
            return UtteranceMatch(
                translated=out,
                normalized_key=tmpl.normalized_key,
                en_key=tmpl.en_key,
                category=tmpl.category,
                topic_id=tmpl.topic_id,
                extracted_args=tuple(sorted(raw_gd.items())),
            )
        return None

    def match_text(self, role: str, text: str) -> UtteranceMatch | None:
        """Match a single `user` or `assistant` utterance and return structured match metadata."""
        if self.is_empty or not text:
            return None
        r = str(role or "").strip().lower()
        if r not in ("user", "assistant"):
            return None

        stripped = str(text).strip()
        if r == "user":
            hit_full = self._match_body(stripped, self._player_exact, self._player_templates)
        else:
            hit_full = self._match_body(stripped, self._npc_exact, self._npc_templates)
            if hit_full is None:
                hit_full = self._match_body(stripped, self._player_exact, ())
        if hit_full is not None:
            return hit_full

        m_tag = _LEADING_MOOD_TAG_RE.match(stripped)
        if not m_tag:
            return None
        prefix = m_tag.group(1)
        body = m_tag.group(2).strip()
        if r == "user":
            hit = self._match_body(body, self._player_exact, self._player_templates)
        else:
            hit = self._match_body(body, self._npc_exact, self._npc_templates)
            if hit is None:
                hit = self._match_body(body, self._player_exact, ())
        if hit is None:
            return None
        tr = hit.translated if _LEADING_MOOD_TAG_RE.match(hit.translated) else f"{prefix}{hit.translated}"
        return UtteranceMatch(
            translated=tr,
            normalized_key=hit.normalized_key,
            en_key=hit.en_key,
            category=hit.category,
            topic_id=hit.topic_id,
            extracted_args=hit.extracted_args,
        )

    def translate_text(self, role: str, text: str) -> tuple[str, bool]:
        """Translate a single `user` or `assistant` utterance, preserving any leading `[mood]` tag cleanly."""
        hit = self.match_text(role, text)
        if hit is None:
            return text, False
        return hit.translated, True

    def translate_messages(
        self,
        messages: Sequence[Mapping[str, Any]],
    ) -> tuple[list[dict[str, Any]], int]:
        """Return a shallow-copied message list with matched `user`/`assistant` entries translated."""
        if self.is_empty:
            return [dict(m) for m in messages], 0
        out: list[dict[str, Any]] = []
        hits = 0
        for m in messages:
            item = dict(m)
            role = str(item.get("role", "")).strip().lower()
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                translated, matched = self.translate_text(role, content)
                if matched:
                    item["content"] = translated
                    hits += 1
            out.append(item)
        return out, hits


def resolve_utterance_bridge_path(
    mod_dir: Path | str | None,
    manifest: Mapping[str, Any] | None = None,
) -> Path | None:
    """Resolve and sandbox-validate the `utterance_bridge.json` path inside `mod_dir`."""
    if mod_dir is None:
        return None
    root = Path(mod_dir).resolve()
    candidates: list[Path] = []
    if isinstance(manifest, Mapping):
        comps = manifest.get("components")
        if isinstance(comps, Mapping):
            ub_comp = comps.get("utterance_bridge")
            if isinstance(ub_comp, Mapping) and ub_comp.get("path"):
                candidates.append(root / str(ub_comp["path"]))
            elif isinstance(ub_comp, str) and ub_comp.strip():
                candidates.append(root / ub_comp.strip())
    candidates.extend(
        [
            root / "utterance_bridge.json",
            root / "data" / "utterance_bridge.json",
        ]
    )
    for cand in candidates:
        try:
            resolved = cand.resolve()
            resolved.relative_to(root)
        except Exception:
            continue
        if resolved.is_file():
            return resolved
    return None


def load_utterance_bridge(
    mod_dir: Path | str | None,
    manifest: Mapping[str, Any] | None = None,
) -> UtteranceBridge:
    """Load `UtteranceBridge` from an `.aimod` directory (returns empty bridge if absent)."""
    p = resolve_utterance_bridge_path(mod_dir, manifest=manifest)
    if p is None:
        return UtteranceBridge(None)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, Mapping):
            return UtteranceBridge(data)
    except Exception:
        pass
    return UtteranceBridge(None)
