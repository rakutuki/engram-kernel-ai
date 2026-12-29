"""Zero-Token Host CPU Agent Capability Card Matcher (< 0.5 ms).

Implements 04_AGENT_ROUTING_AND_DELEGATION_SPEC.md §2 & §3 and
03_MOD_LOADER §3 profile.json max_delegation_tier ceiling:
- Never dumps dozens of agent_card.json descriptions into the 4K NPU prompt.
- Core emits a compact DelegationRequirement tag; Host CPU filters & scores
  registered AgentCapabilityCards deterministically in microseconds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Callable, Sequence


class PrivacyLevel(IntEnum):
    """Trust rank of an execution tier (higher = stricter data confinement)."""

    PUBLIC_SAFE = 1   # Tier 3: External Cloud API (requires mandatory PII scrub)
    PRIVATE_LAN = 2   # Tier 2: Trusted Home GPU Server / Tailscale Mesh
    LOCAL_STRICT = 3  # Tier 0/1: On-Device NPU / Same-PC iGPU/dGPU (zero network)

    @classmethod
    def from_str(cls, label: str) -> "PrivacyLevel":
        norm = label.strip().upper()
        if norm in ("LOCAL_STRICT", "LOCAL", "STRICT"):
            return cls.LOCAL_STRICT
        if norm in ("PRIVATE_LAN", "PRIVATE", "LAN"):
            return cls.PRIVATE_LAN
        if norm in ("PUBLIC_SAFE", "PUBLIC", "ANONYMIZED", "CLOUD"):
            return cls.PUBLIC_SAFE
        raise ValueError(f"Unknown privacy level: {label!r}")


@dataclass(frozen=True)
class AgentCapabilityCard:
    agent_id: str
    display_name: str
    tier: int  # 1=Same-PC, 2=Trusted LAN, 3=Cloud
    protocol: str
    endpoint: str
    privacy_level: PrivacyLevel
    domains: tuple[str, ...]
    modalities_in: tuple[str, ...] = ("text",)
    modalities_out: tuple[str, ...] = ("text", "json_schema")
    max_context_tokens: int = 32768
    quality_tier: int = 4          # 1..5 scale
    avg_ttft_ms: float = 400.0
    avg_tok_per_sec: float = 60.0
    cost_per_1k_tokens_usd: float = 0.0
    wake_on_demand: bool = False
    max_cloud_friction: float = 1.0
    tags: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: dict) -> "AgentCapabilityCard":
        caps = data.get("capabilities", {})
        perf = data.get("performance_profile", {})
        raw_mcf = data.get("max_cloud_friction", caps.get("max_cloud_friction", 1.0))
        raw_tags = data.get("tags", caps.get("tags", ()))
        return cls(
            agent_id=str(data["agent_id"]),
            display_name=str(data.get("display_name", data["agent_id"])),
            tier=int(data["tier"]),
            protocol=str(data.get("protocol", "openai_chat_v1")),
            endpoint=str(data.get("endpoint", "")),
            privacy_level=PrivacyLevel.from_str(str(data.get("privacy_level", "PRIVATE_LAN"))),
            domains=tuple(str(d).lower() for d in caps.get("domains", [])),
            modalities_in=tuple(str(m).lower() for m in caps.get("modalities_in", ["text"])),
            modalities_out=tuple(str(m).lower() for m in caps.get("modalities_out", ["text"])),
            max_context_tokens=int(caps.get("max_context_tokens", 16384)),
            quality_tier=int(perf.get("quality_tier", 3)),
            avg_ttft_ms=float(perf.get("avg_ttft_ms", 500.0)),
            avg_tok_per_sec=max(1.0, float(perf.get("avg_tok_per_sec", 50.0))),
            cost_per_1k_tokens_usd=float(perf.get("cost_per_1k_tokens_usd", 0.0)),
            wake_on_demand=bool(perf.get("wake_on_demand", False)),
            max_cloud_friction=float(raw_mcf),
            tags=tuple(str(t).strip().lower() for t in raw_tags if str(t).strip()),
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> "AgentCapabilityCard":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


@dataclass(frozen=True)
class DelegationRequirement:
    domain: str
    min_quality: int = 3
    expected_context_tokens: int = 4096
    expected_output_tokens: int = 512
    modality_in: str = "text"
    modality_out: str = "text"
    sensitivity: PrivacyLevel = PrivacyLevel.PRIVATE_LAN
    allow_scrubbed_cloud_fallback: bool = False
    cloud_friction_score: float = 0.0


@dataclass(frozen=True)
class RoutingPolicyProfile:
    """Active profile.json constraints & scoring weights."""

    profile_name: str = "dev_default"
    max_delegation_tier: int = 3       # Set to 0 for pure-NPU gaming mode, 2 for LAN-only
    max_cost_per_request_usd: float = 0.05
    weight_quality: float = 2.5
    weight_speed: float = 1.5
    weight_zero_cost: float = 2.0
    async_threshold_ms: float = 3000.0  # Issue non-blocking Async Ticket above this ETA


@dataclass(frozen=True)
class MatchedWorker:
    card: AgentCapabilityCard
    score: float
    estimated_total_ms: float
    requires_pii_scrub: bool
    run_async: bool
    rerouted_by_friction: bool = False
    blocked_cloud_agents: tuple[str, ...] = ()


class AgentCardMatcher:
    """Deterministic microsecond candidate selector."""

    def __init__(
        self,
        cards: Sequence[AgentCapabilityCard] = (),
        health_probe: Callable[[AgentCapabilityCard], bool] | None = None,
    ) -> None:
        self._cards: dict[str, AgentCapabilityCard] = {c.agent_id: c for c in cards}
        self._health_probe = health_probe or (lambda _c: True)

    def register_card(self, card: AgentCapabilityCard) -> None:
        self._cards[card.agent_id] = card

    def remove_card(self, agent_id: str) -> None:
        self._cards.pop(agent_id, None)

    @property
    def cards(self) -> list[AgentCapabilityCard]:
        return list(self._cards.values())

    def select_best(
        self,
        req: DelegationRequirement,
        policy: RoutingPolicyProfile = RoutingPolicyProfile(),
    ) -> MatchedWorker | None:
        if policy.max_delegation_tier <= 0:
            return None

        dom = req.domain.strip().lower()
        mod_in = req.modality_in.strip().lower()
        mod_out = req.modality_out.strip().lower()
        total_tokens = req.expected_context_tokens + req.expected_output_tokens

        best: MatchedWorker | None = None
        friction_blocked: list[tuple[float, str]] = []
        for card in self._cards.values():
            # 1. Hard profile & capability filters
            if card.tier > policy.max_delegation_tier:
                continue
            if card.quality_tier < req.min_quality:
                continue
            if card.max_context_tokens < total_tokens:
                continue
            if mod_in not in card.modalities_in or mod_out not in card.modalities_out:
                continue
            if dom and card.domains and dom not in card.domains and "general" not in card.domains:
                continue

            # 2. Hard privacy boundary filter
            needs_scrub = card.tier >= 3 or card.privacy_level == PrivacyLevel.PUBLIC_SAFE
            if card.privacy_level < req.sensitivity:
                # Only allow Private->Cloud fallback when explicitly enabled AND NOT LOCAL_STRICT
                if not (
                    req.allow_scrubbed_cloud_fallback
                    and req.sensitivity == PrivacyLevel.PRIVATE_LAN
                    and card.privacy_level == PrivacyLevel.PUBLIC_SAFE
                ):
                    continue
                needs_scrub = True

            # 3. Hard cost cap & live health check
            est_cost = (total_tokens / 1000.0) * card.cost_per_1k_tokens_usd
            if est_cost > policy.max_cost_per_request_usd:
                continue
            if not self._health_probe(card):
                continue

            # 4. Deterministic multi-objective score
            est_ms = card.avg_ttft_ms + (req.expected_output_tokens / card.avg_tok_per_sec) * 1000.0
            if card.wake_on_demand:
                est_ms += 800.0

            quality_term = policy.weight_quality * float(card.quality_tier)
            speed_term = policy.weight_speed * (1000.0 / max(200.0, est_ms))
            cost_term = policy.weight_zero_cost * (1.0 if est_cost == 0.0 else max(0.0, 1.0 - est_cost * 20.0))
            domain_exact_bonus = 0.75 if dom in card.domains else 0.0
            score = quality_term + speed_term + cost_term + domain_exact_bonus

            # 5. Stage-13.5 Cloud-Friction Policy filter (Mechanism vs. Policy separation)
            if float(req.cloud_friction_score) > float(card.max_cloud_friction):
                friction_blocked.append((score, card.agent_id))
                continue

            candidate = MatchedWorker(
                card=card,
                score=score,
                estimated_total_ms=est_ms,
                requires_pii_scrub=needs_scrub,
                run_async=(est_ms > policy.async_threshold_ms),
            )
            if best is None or candidate.score > best.score:
                best = candidate

        if best is not None and friction_blocked:
            blocked_ids = tuple(aid for _, aid in sorted(friction_blocked, key=lambda x: (-x[0], x[1])))
            rerouted = any(sc > best.score for sc, _ in friction_blocked)
            return MatchedWorker(
                card=best.card,
                score=best.score,
                estimated_total_ms=best.estimated_total_ms,
                requires_pii_scrub=best.requires_pii_scrub,
                run_async=best.run_async,
                rerouted_by_friction=rerouted,
                blocked_cloud_agents=blocked_ids,
            )

        return best
