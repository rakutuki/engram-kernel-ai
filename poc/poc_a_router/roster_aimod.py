"""Pure-data `model_roster.aimod` Cartridge Builder, Loader & Matcher Sync (Stage-27 / v0.9.0).

Strictly resides in `poc/poc_a_router/` (zero bytes touched in `poc/ek_core/`).
Zero executable code inside `.aimod` packages — verified via `AimodLoader.verify_pure_data_safety()`.

Cartridge layout:
- `manifest.json`: standard `.aimod` metadata (`mod_kind: "model_roster"`, `entry_count`, `components`)
- `roster_cards.json`: serialized list of `AgentCapabilityCard` entries
- `l2_hybrid.sqlite` (optional, default enabled): `SlimHybridDB` storing human-readable capability
  summaries per worker so `/v1/mods` & Mod Studio inspect roster cartridges uniformly.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Mapping, Sequence

from ek_core.aimod_loader import AimodLoader
from ek_core.ek_compile_fast import HashedCharNgramEncoder256
from ek_core.slim_db import SlimHybridDB

from .agent_matcher import AgentCapabilityCard, AgentCardMatcher, PrivacyLevel


def card_to_roster_dict(card: AgentCapabilityCard) -> dict[str, Any]:
    """Serialize an `AgentCapabilityCard` to the canonical `roster_cards.json` schema."""
    return {
        "agent_id": str(card.agent_id),
        "display_name": str(card.display_name),
        "tier": int(card.tier),
        "protocol": str(card.protocol),
        "endpoint": str(card.endpoint),
        "privacy_level": card.privacy_level.name if isinstance(card.privacy_level, PrivacyLevel) else str(card.privacy_level),
        "capabilities": {
            "domains": [str(d) for d in card.domains],
            "modalities_in": [str(m) for m in card.modalities_in],
            "modalities_out": [str(m) for m in card.modalities_out],
            "max_context_tokens": int(card.max_context_tokens),
            "max_cloud_friction": float(card.max_cloud_friction),
            "tags": [str(t) for t in card.tags],
        },
        "performance_profile": {
            "quality_tier": int(card.quality_tier),
            "avg_ttft_ms": float(card.avg_ttft_ms),
            "avg_tok_per_sec": float(card.avg_tok_per_sec),
            "cost_per_1k_tokens_usd": float(card.cost_per_1k_tokens_usd),
            "wake_on_demand": bool(card.wake_on_demand),
        },
    }


def _coerce_card(item: Mapping[str, Any] | AgentCapabilityCard) -> AgentCapabilityCard:
    if isinstance(item, AgentCapabilityCard):
        return item
    if isinstance(item, Mapping):
        return AgentCapabilityCard.from_dict(dict(item))
    raise TypeError(f"Expected dict or AgentCapabilityCard, got {type(item).__name__}")


def _finalize_sqlite_delete_mode(db_path: Path) -> None:
    """Ensure SQLite artifact uses portable `journal_mode=DELETE` with zero stray WAL/SHM files."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.commit()
    finally:
        conn.close()
    for suffix in ("-wal", "-shm"):
        side = Path(f"{db_path}{suffix}")
        if side.exists():
            side.unlink()


def build_model_roster_aimod(
    cards: Sequence[dict[str, Any] | AgentCapabilityCard],
    out_dir: Path | str,
    *,
    mod_id: str = "model_roster_default",
    version: str = "0.9.0",
    override_mode: str = "replace",
    description: str = "Pure-data model roster cartridge defining delegable specialist workers.",
    include_l2_summary: bool = True,
) -> Path:
    """Build a pure-data `model_roster.aimod` cartridge directory and verify safety invariants."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    normalized_cards: list[AgentCapabilityCard] = [_coerce_card(c) for c in cards]
    serialized_cards: list[dict[str, Any]] = [card_to_roster_dict(c) for c in normalized_cards]

    cards_path = root / "roster_cards.json"
    cards_path.write_text(
        json.dumps(serialized_cards, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    components: dict[str, Any] = {
        "roster_cards": "roster_cards.json",
    }

    if include_l2_summary:
        l2_path = root / "l2_hybrid.sqlite"
        if l2_path.exists():
            l2_path.unlink()
        db = SlimHybridDB(l2_path, readonly=False, mod_id=mod_id, override_mode=override_mode)
        encoder = HashedCharNgramEncoder256()
        try:
            for idx, card in enumerate(normalized_cards):
                domains_str = ", ".join(card.domains) or "general"
                mods_in_str = ", ".join(card.modalities_in) or "text"
                mods_out_str = ", ".join(card.modalities_out) or "text"
                summary_text = (
                    f"Worker `{card.agent_id}` ({card.display_name}): tier={card.tier}, "
                    f"privacy={card.privacy_level.name}, quality={card.quality_tier}/5, "
                    f"domains=[{domains_str}], modalities_in=[{mods_in_str}], "
                    f"modalities_out=[{mods_out_str}], max_context={card.max_context_tokens}, "
                    f"cost=${card.cost_per_1k_tokens_usd:.4f}/1k, wake_on_demand={card.wake_on_demand}."
                )
                vec = encoder(card.agent_id, summary_text)
                db.upsert_chunk(
                    chunk_id=f"roster_{idx:03d}_{card.agent_id}",
                    title=f"Model Roster: {card.display_name} ({card.agent_id})",
                    content=summary_text,
                    source_uri="roster_cards.json",
                    tags=[
                        "model_roster",
                        card.agent_id,
                        card.privacy_level.name.lower(),
                        *list(card.domains),
                        *list(card.modalities_in),
                    ],
                    vec_256=vec,
                )
        finally:
            db.close()
        _finalize_sqlite_delete_mode(l2_path)
        components["l2_search"] = {"path": "l2_hybrid.sqlite", "priority_boost": 1.0}

    manifest = {
        "mod_id": str(mod_id),
        "version": str(version),
        "display_name": f"Model Roster ({mod_id})",
        "mod_kind": "model_roster",
        "override_mode": str(override_mode),
        "description": str(description),
        "entry_count": len(normalized_cards),
        "target_abi": {
            "engram_abi": "0.1",
            "core_required_for_adapters_only": False,
        },
        "components": components,
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    AimodLoader.verify_pure_data_safety(root)
    return root


def load_model_roster_aimod(mod_dir: Path | str) -> list[AgentCapabilityCard]:
    """Load and validate `AgentCapabilityCard` entries from a pure-data `model_roster.aimod`."""
    root = Path(mod_dir)
    if not root.exists():
        raise FileNotFoundError(f"Model roster cartridge not found: {root}")

    AimodLoader.verify_pure_data_safety(root)

    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in model roster cartridge: {root}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    mod_kind = str(manifest.get("mod_kind", "")).strip().lower()
    if mod_kind and mod_kind != "model_roster":
        raise ValueError(f"Expected mod_kind='model_roster' in {manifest_path}, got {mod_kind!r}")

    components = manifest.get("components") if isinstance(manifest.get("components"), dict) else {}
    cards_rel = str(components.get("roster_cards") or "roster_cards.json")
    cards_path = (root / cards_rel).resolve()
    # Guard against path traversal escaping the cartridge root
    root_resolved = root.resolve()
    try:
        cards_path.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"roster_cards path escapes cartridge directory: {cards_rel!r}") from exc

    if not cards_path.exists():
        raise FileNotFoundError(f"Missing roster_cards file in model roster cartridge: {cards_path}")

    raw_payload = json.loads(cards_path.read_text(encoding="utf-8"))
    if isinstance(raw_payload, dict):
        raw_cards = raw_payload.get("cards", raw_payload.get("workers", []))
    elif isinstance(raw_payload, list):
        raw_cards = raw_payload
    else:
        raise ValueError(f"Malformed roster_cards.json in {root}: expected list or dict")

    return [AgentCapabilityCard.from_dict(dict(entry)) for entry in raw_cards]


def sync_matcher_from_roster_aimod(
    matcher: AgentCardMatcher,
    mod_dir: Path | str,
    *,
    replace: bool = True,
) -> list[str]:
    """Synchronize an `AgentCardMatcher` with cards loaded from a `model_roster.aimod` cartridge."""
    cards = load_model_roster_aimod(mod_dir)
    if replace:
        for existing in list(matcher.cards):
            matcher.remove_card(existing.agent_id)
    registered_ids: list[str] = []
    for card in cards:
        matcher.register_card(card)
        registered_ids.append(card.agent_id)
    return registered_ids
