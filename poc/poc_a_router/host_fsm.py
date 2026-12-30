"""Deterministic 1-Hop Hub-and-Spoke Host Router FSM (PoC-A).

Implements:
- 02_NPU_CORE_AND_LANGUAGE_MOD_SPEC.md §6: 4-way MicroDecisionFrame
  (ANSWER | SEARCH_L2 | DELEGATE | ASK_USER) + Runtime Epistemic Guardrail
- 03_MOD_LOADER §4.2 & §5: Multi-DB RRF Merge + 99_user_crystallized writable overlay
- 04_AGENT_ROUTING_AND_DELEGATION_SPEC.md §1–§5:
    * Strict 1-hop Hub-and-Spoke delegation (no worker-to-worker recursion)
    * Zero-token CPU AgentCardMatcher + Tier-3 bidirectional PII scrubbing
    * Dual response integration (SYNTHESIZE vs PASSTHROUGH_ARTIFACT) preserving Persona Mod
    * Verification Gate -> Stage-1 L2 verified_delegations cache return
"""

from __future__ import annotations

import json
from pathlib import Path
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Protocol, Sequence

from ek_core.egm_mmap import EgmMultiModBlender, LookupResult
from ek_core.slim_db import SearchHit, SlimHybridDB
from ek_core.span_hasher import RollingSpanHasher

from .agent_matcher import (
    AgentCapabilityCard,
    AgentCardMatcher,
    DelegationRequirement,
    PrivacyLevel,
    RoutingPolicyProfile,
)
from .cjk_purity_gate import NormalizerFn, purify_vault_text
from .pii_scrubber import ScrubSession, Tier3PIIScrubber
from .vault_crystallizer import (
    VaultExtractionPayload,
    VaultKnowledgeChunk,
    crystallize_vault_payload,
    parse_vault_extraction,
    sanitize_topic_slug,
)


class ActionType(str, Enum):
    ANSWER = "ANSWER"
    SEARCH_L2 = "SEARCH_L2"
    DELEGATE = "DELEGATE"
    ASK_USER = "ASK_USER"
    CALL_TOOL = "CALL_TOOL"
    ABSTAIN_CAPABILITY = "ABSTAIN_CAPABILITY"


@dataclass(frozen=True)
class MicroDecisionFrame:
    """Compact CFG-constrained decision frame emitted by the local NPU core (<= 128 tokens)."""

    action: ActionType
    confidence: float = 0.9
    requires_grounding: bool = False
    direct_text: str = ""
    search_query: str = ""
    delegation_req: DelegationRequirement | None = None
    delegation_mode: str = "SYNTHESIZE"  # "SYNTHESIZE" or "PASSTHROUGH_ARTIFACT"
    delegation_goal: str = ""
    constraints: tuple[str, ...] = ()

    @classmethod
    def from_json(cls, raw_json: str | dict) -> "MicroDecisionFrame":
        data = json.loads(raw_json) if isinstance(raw_json, str) else dict(raw_json)
        act = ActionType(str(data["action"]).strip().upper())
        del_req = None
        if act == ActionType.DELEGATE:
            r = data.get("requirement", {})
            del_req = DelegationRequirement(
                domain=str(r.get("domain", "general")),
                min_quality=int(r.get("min_quality", 3)),
                expected_context_tokens=int(r.get("expected_context_tokens", 4096)),
                expected_output_tokens=int(r.get("expected_output_tokens", 512)),
                modality_in=str(r.get("modality_in", "text")),
                modality_out=str(r.get("modality_out", "text")),
                sensitivity=PrivacyLevel.from_str(str(r.get("sensitivity", "PRIVATE_LAN"))),
                allow_scrubbed_cloud_fallback=bool(r.get("allow_scrubbed_cloud_fallback", False)),
                cloud_friction_score=float(r.get("cloud_friction_score", 0.0)),
            )
        raw_dt = data.get("direct_text", "")
        if isinstance(raw_dt, (dict, list)):
            norm_dt = json.dumps(raw_dt, ensure_ascii=False)
        else:
            norm_dt = str(raw_dt)
        return cls(
            action=act,
            confidence=float(data.get("confidence", 0.85)),
            requires_grounding=bool(data.get("requires_grounding", False)),
            direct_text=norm_dt,
            search_query=str(data.get("search_query", "")),
            delegation_req=del_req,
            delegation_mode=str(data.get("delegation_mode", "SYNTHESIZE")).upper(),
            delegation_goal=str(data.get("delegation_goal", "")),
            constraints=tuple(str(c) for c in data.get("constraints", [])),
        )


@dataclass(frozen=True)
class DelegationRequestPacket:
    request_id: str
    mode: str
    goal: str
    distilled_context: list[str]
    constraints: list[str]
    privacy_scrubbed: bool
    response_format: str = "structured_points_and_artifacts"


@dataclass(frozen=True)
class DelegationWorkerResponse:
    key_points: list[str]
    warnings: list[str] = field(default_factory=list)
    summary: str = ""
    artifact_payload: str | None = None
    raw_vault_json: str | None = None
    teacher_model: str = ""
    # Any nested delegation requests from workers are ignored by design (1-hop enforcement)


class LocalCoreInterface(Protocol):
    """Contract for the Tier-0 NPU/local core (real LLM endpoint or mock test driver)."""

    def decide(
        self,
        user_query: str,
        engram_lookup: LookupResult,
        l2_evidence: list[SearchHit],
        persona_id: str,
    ) -> MicroDecisionFrame: ...

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str: ...


WorkerTransportFn = Callable[[AgentCapabilityCard, DelegationRequestPacket], DelegationWorkerResponse]
VerificationFn = Callable[[DelegationRequestPacket, DelegationWorkerResponse], bool]


@dataclass
class TurnExecutionReport:
    final_user_text: str
    final_action_taken: ActionType
    direct_artifact: str | None = None
    epistemic_guardrail_triggered: bool = False
    l1_engram_hits: int = 0
    l2_chunks_used: list[str] = field(default_factory=list)
    delegated_worker_id: str | None = None
    used_verified_l2_cache: bool = False
    pii_scrubbed: bool = False
    redacted_secret_count: int = 0
    async_ticket_id: str | None = None
    verified_and_cached: bool = False
    l2_auto_prefetched: bool = False
    upstream_failed: bool = False
    upstream_error: str | None = None
    direct_delegate_used: bool = False
    cloud_friction_score: float = 0.0
    rerouted_by_friction: bool = False
    blocked_cloud_agents: list[str] = field(default_factory=list)
    cjk_sanitized: bool = False
    cjk_blocked: bool = False
    vault_chunks_crystallized: int = 0
    vault_topic_slug: str | None = None
    fsm_steps: int = 0


def default_verification_gate(_req: DelegationRequestPacket, resp: DelegationWorkerResponse) -> bool:
    """Reject empty, malformed, contradictory, or error-flagged outputs from entering L2 permanent cache."""
    non_empty_points = [p.strip() for p in resp.key_points if isinstance(p, str) and p.strip()]
    has_substance = bool(non_empty_points) or bool(resp.artifact_payload and resp.artifact_payload.strip())
    if not has_substance:
        return False
    # Reject explicit uncertainty, contradiction, poisoning, or failure markers
    joined = " ".join(non_empty_points + [resp.summary or ""]).lower()
    warn_joined = " ".join(w for w in resp.warnings if isinstance(w, str)).lower()
    bad_markers = (
        "error:",
        "hallucination_unverified",
        "contradiction_detected",
        "poisoned_payload",
        "unverified_claim",
        "invalid_worker_payload",
        "malformed_response",
    )
    if any(m in joined for m in bad_markers):
        return False
    if any(m in warn_joined for m in ("contradict", "poison", "unverified", "rejected", "error:", "malformed", "invalid")):
        return False
    return True


_STUB_ENDINGS: tuple[str, ...] = (
    "以下の通りです。",
    "次の通りです。",
    "以下の通り。",
    "次の通り。",
    "以下のとおりです。",
    "次のとおりです。",
    ":",
    "：",
)


def _is_incomplete_stub_answer(text: str) -> bool:
    """Detect 1-line intro-only stubs (e.g. '仕組みは以下の通りです。') lacking body details."""
    s = text.strip()
    if not s:
        return True
    if len(s) <= 45 and "\n" not in s and s.endswith(_STUB_ENDINGS):
        return True
    return False


_DOMAIN_FALLBACK_CHAINS: dict[str, tuple[str, ...]] = {
    "security": ("code_debug", "architecture"),
    "summarize": ("general", "architecture", "code_debug"),
    "translation": ("general",),
}

_DOMAIN_JA_CAPABILITY_NAMES: dict[str, str] = {
    "vision_ocr": "画像・画面レイアウトの視覚解析",
    "ui_inspect": "UIスクリーンショットの視覚解析",
    "math_reasoning": "多段階の確率計算・数理推論",
    "code_debug": "複雑なコードのバグ特定・修正",
    "architecture": "高度なシステムアーキテクチャ設計",
    "security": "専門的なセキュリティ・コンプライアンス監査",
    "summarize": "長文ドキュメントの要約処理",
}


def _build_capability_abstain_message(
    req: DelegationRequirement,
    policy: RoutingPolicyProfile,
    matcher: AgentCardMatcher,
) -> str:
    """Build an honest, zero-guessing Japanese capability-boundary refusal message."""
    dom = (req.domain or "general").strip().lower()
    mod_in = (req.modality_in or "text").strip().lower()
    if mod_in == "image":
        cap_label = "画像・スクリーンショットの視覚解析（imageモダリティ）"
    else:
        cap_label = _DOMAIN_JA_CAPABILITY_NAMES.get(dom, f"高度な専門推論（domain={dom}）")

    if policy.max_delegation_tier <= 0:
        reason = (
            "現在オフラインポリシー（max_delegation_tier=0）が有効で外部ワーカーへの委任が無効化されているため、"
            "利用可能な外部ワーカーが存在しません。"
        )
    elif mod_in == "image":
        reason = (
            "画像（imageモダリティ）対応の VLM ワーカーが現在オフラインまたは未登録であり、"
            "テキスト専用モデルへの誤配を防ぐため委任を中断しました（利用可能な外部ワーカーが存在しません）。"
        )
    elif req.sensitivity == PrivacyLevel.LOCAL_STRICT:
        reason = (
            "LOCAL_STRICT（社内機密・外部クラウド送信禁止）制約により外部クラウドワーカーへの送信を遮断しており、"
            f"機密制約および要件（domain={dom}, min_quality={req.min_quality}）を満たす利用可能な外部ワーカー（ローカル/LAN）が現在オフラインです。"
        )
    else:
        reason = (
            f"要件（domain={dom}, modality_in={mod_in}, min_quality={req.min_quality}）を満たす"
            "利用可能な外部ワーカーが現在オフラインまたは未登録のため委任できませんでした。"
        )

    return (
        f"ご依頼の「{cap_label}」は、常駐 1.7B NPU コア単体の精度保証範囲を超えるため、"
        f"推測による誤答を防ぐ目的でローカル回答を控えます（能力外辞退）。\n"
        f"【委任できなかった理由】{reason}"
    )


class HostRouterFSM:
    """Deterministic Host State Machine governing EK-1.5B, L1/L2 memory, and Tier 1-3 workers."""

    MAX_SEARCH_HOPS = 2

    def __init__(
        self,
        core: LocalCoreInterface,
        matcher: AgentCardMatcher,
        worker_transport: WorkerTransportFn,
        engram_blender: EgmMultiModBlender | None = None,
        readonly_l2_dbs: Sequence[SlimHybridDB] = (),
        overlay_crystallized_db: SlimHybridDB | None = None,
        verification_gate: VerificationFn = default_verification_gate,
        epistemic_min_confidence: float = 0.65,
        direct_delegate: bool = False,
        cjk_normalizer_fn: NormalizerFn | None = None,
        overlay_mod_dir: Path | None = None,
        on_vault_crystallized: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.core = core
        self.matcher = matcher
        self.worker_transport = worker_transport
        self.engram_blender = engram_blender
        self.readonly_l2_dbs = list(readonly_l2_dbs)
        self.overlay_db = overlay_crystallized_db
        self.verification_gate = verification_gate
        self.epistemic_min_confidence = float(epistemic_min_confidence)
        self.direct_delegate = bool(direct_delegate)
        self.cjk_normalizer_fn = cjk_normalizer_fn
        self.overlay_mod_dir = overlay_mod_dir
        self.on_vault_crystallized = on_vault_crystallized
        self.scrubber = Tier3PIIScrubber()

    def _has_any_l2_chunks(self) -> bool:
        if self.overlay_db is not None and self.overlay_db.has_chunks():
            return True
        return any(db.has_chunks() for db in self.readonly_l2_dbs)

    def _query_all_l2_dbs(
        self,
        query_text: str,
        query_vec: Sequence[float] | None,
        top_k: int = 8,
        *,
        matched_l1_mods: Sequence[str] = (),
    ) -> list[SearchHit]:
        """Multi-DB Turn-Active RRF Merge across mounted .aimod DBs + 99_user_crystallized DB.

        Follows 03_mod_loader §4.2:
        - Selects up to 4 Turn-Active DBs per turn (prioritizing L1-matched Mods, top overlay DB,
          and high load-order Mods) so mounting 10+ .aimod packages never truncates higher-priority DBs.
        - Honors `override_mode == "replace"`: when a higher-priority `replace` Mod matches in L1
          (or matches a specific symbol in L2), lower-priority DBs are masked so stale specs never leak.
        - Applies a deterministic load-order priority factor so higher-priority Mods win ties.
        """
        ro_dbs = list(self.readonly_l2_dbs)
        matched_set = {m for m in matched_l1_mods if m}
        active_limit = 4
        _, specific_syms = SlimHybridDB.extract_fts_query_terms(query_text)

        # 1. If L1 Engram matched specific Mods (already replace-resolved by EgmMultiModBlender),
        #    prioritize their corresponding L2 DBs and honor any replace floor.
        l1_selected: list[tuple[int, SlimHybridDB]] = []
        replace_floor_idx = 0
        if matched_set:
            for idx in range(len(ro_dbs) - 1, -1, -1):
                db = ro_dbs[idx]
                if db.mod_id and db.mod_id in matched_set:
                    l1_selected.append((idx, db))

        merged_entries: list[tuple[int, SlimHybridDB, SearchHit]] = []
        queried_db_ids: set[int] = set()

        # Always query overlay DB (highest priority) when present, but filter out unrelated
        # vector-fallback verified_del_* chunks so prior crystallizations never hijack unseen queries.
        if self.overlay_db is not None and self.overlay_db.has_chunks():
            ov_rank = len(ro_dbs) + 1
            ov_terms, ov_syms = SlimHybridDB.extract_fts_query_terms(query_text)
            ov_short = SlimHybridDB._extract_short_cjk_compounds(query_text, include_decomposed=True)
            ov_salient = {t.lower() for t in (*ov_terms, *ov_short) if len(t) >= 2}
            ov_long_syms = [s for s in ov_syms if len(s) >= 6]
            exact_ov = self.overlay_db.find_verified_delegation(query_text, query_vec_256=query_vec)
            for h in self.overlay_db.search_hybrid(query_text, query_vec_256=query_vec, top_k=top_k):
                if h.chunk_id.startswith("verified_del_"):
                    hay = f"{h.title}\n{h.content}".lower()
                    if exact_ov is None:
                        if ov_long_syms:
                            if not any(s.lower() in hay for s in ov_long_syms):
                                continue
                        else:
                            if sum(1 for t in ov_salient if t in hay) < 2:
                                continue
                merged_entries.append((ov_rank, self.overlay_db, h))
            queried_db_ids.add(id(self.overlay_db))

        # Query L1-matched Turn-Active DBs first (high-to-low priority)
        l1_ro_hits = 0
        for idx, db in l1_selected:
            if idx < replace_floor_idx or len(queried_db_ids) >= active_limit:
                break
            if id(db) in queried_db_ids:
                continue
            queried_db_ids.add(id(db))
            ro_hits = db.search_hybrid(query_text, query_vec_256=query_vec, top_k=top_k)
            if not ro_hits:
                continue
            has_sym_match = True
            if specific_syms:
                top_hay = f"{ro_hits[0].title}\n{ro_hits[0].content}".lower()
                has_sym_match = any(s.lower() in top_hay for s in specific_syms)
            for h in ro_hits:
                merged_entries.append((idx, db, h))
            if has_sym_match:
                l1_ro_hits += len(ro_hits)
                if db.override_mode == "replace":
                    replace_floor_idx = max(replace_floor_idx, idx)
                    break

        # If L1-matched read-only DBs already yielded evidence (especially under replace), avoid
        # polluting with lower-priority un-matched DBs. Otherwise select remaining Turn-Active DBs.
        if l1_ro_hits == 0:
            # Prefer higher load-order DBs; when >4 DBs are mounted, check lexical relevance quickly
            candidates_idx = [i for i in range(len(ro_dbs) - 1, replace_floor_idx - 1, -1) if id(ro_dbs[i]) not in queried_db_ids]

            if len(candidates_idx) + len(queried_db_ids) <= active_limit:
                chosen_indices = candidates_idx
            else:
                # Score DBs cheaply by exact symbol / FTS hits (high-to-low priority) to pick Turn-Active top 4
                scored_dbs: list[tuple[float, int]] = []
                for idx in candidates_idx:
                    db = ro_dbs[idx]
                    probe_hits = db.search_hybrid(query_text, query_vec_256=query_vec, top_k=2)
                    if probe_hits:
                        top_sc = probe_hits[0].rrf_score
                        sym_bonus = 0.0
                        if specific_syms:
                            hay = f"{probe_hits[0].title}\n{probe_hits[0].content}".lower()
                            if any(s.lower() in hay for s in specific_syms):
                                sym_bonus = 1.0
                        scored_dbs.append((sym_bonus + top_sc * (1.0 + 0.02 * idx), idx))
                scored_dbs.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
                rem_slots = max(1, active_limit - len(queried_db_ids))
                chosen_indices = [idx for _, idx in scored_dbs[:rem_slots]]
                # Keep deterministic high-to-low order for replace masking
                chosen_indices.sort(reverse=True)

            for idx in chosen_indices:
                if idx < replace_floor_idx:
                    continue
                db = ro_dbs[idx]
                if id(db) in queried_db_ids:
                    continue
                queried_db_ids.add(id(db))
                hits = db.search_hybrid(query_text, query_vec_256=query_vec, top_k=top_k)
                if hits:
                    for h in hits:
                        merged_entries.append((idx, db, h))
                    if db.override_mode == "replace" and specific_syms:
                        top_hay = f"{hits[0].title}\n{hits[0].content}".lower()
                        if any(s.lower() in top_hay for s in specific_syms):
                            replace_floor_idx = max(replace_floor_idx, idx)

        # Apply load-order priority factor & replace floor filter.
        # Official pinned .aimod specs take precedence over `vault_*` overlay chunks when both cover a topic.
        has_ro_match = any(_db is not self.overlay_db for _, _db, _ in merged_entries)
        final_hits: list[SearchHit] = []
        for rank_idx, _db, h in merged_entries:
            if rank_idx < replace_floor_idx:
                continue
            if _db is self.overlay_db and h.chunk_id.startswith("vault_"):
                order_factor = 0.92 if has_ro_match else 1.10
            else:
                order_factor = 1.0 + 0.015 * rank_idx
            final_hits.append(
                SearchHit(
                    chunk_id=h.chunk_id,
                    title=h.title,
                    content=h.content,
                    source_uri=h.source_uri,
                    tags=h.tags,
                    related_ids=h.related_ids,
                    rrf_score=h.rrf_score * order_factor,
                )
            )
        final_hits.sort(key=lambda h: h.rrf_score, reverse=True)
        return final_hits[:top_k]

    def _call_core_decide(
        self,
        user_query: str,
        engram_lookup: LookupResult,
        l2_evidence: list[SearchHit],
        persona_id: str,
        l2_searched: bool,
    ) -> MicroDecisionFrame:
        if getattr(self.core, "supports_l2_state", False):
            return self.core.decide(
                user_query=user_query,
                engram_lookup=engram_lookup,
                l2_evidence=l2_evidence,
                persona_id=persona_id,
                l2_searched=l2_searched,
            )
        return self.core.decide(
            user_query=user_query,
            engram_lookup=engram_lookup,
            l2_evidence=l2_evidence,
            persona_id=persona_id,
        )

    def run_turn(
        self,
        user_query: str,
        persona_id: str = "ja_natural_default",
        policy: RoutingPolicyProfile = RoutingPolicyProfile(),
        query_vec_256: Sequence[float] | None = None,
        allow_async_defer: bool = False,
        direct_delegate: bool | None = None,
    ) -> TurnExecutionReport:
        # Step 0: O(1) L1 Pluggable Engram prefill scan across user query symbols
        hasher = RollingSpanHasher()
        probes = hasher.scan_prompt_text(user_query)
        engram_res = (
            self.engram_blender.query_probes(probes)
            if self.engram_blender is not None
            else LookupResult(True, [0.0] * 256, [], 0)
        )

        has_l2_chunks = self._has_any_l2_chunks()
        has_hidden_socket = bool(getattr(self.core, "has_hidden_l1_socket", True))
        l2_evidence: list[SearchHit] = []
        l2_searched: bool = not has_l2_chunks
        l2_prefetched: bool = False

        # Step 0b: L1-Hit Coupled 0-Token L2 Auto-Prefetch (< 1 ms) for text-only HTTP/HAL cores.
        # Since text-only cores do not receive 256d hidden-layer vectors, an L1 Verify-Tag hit acts as
        # an O(1) host interrupt to prefetch L2 chunks BEFORE Step 1 decide(), cutting mounted turns
        # from 2 LLM calls to 1 and structurally eliminating L1-signal overconfidence.
        if (not has_hidden_socket) and has_l2_chunks and engram_res.total_hits > 0:
            l2_evidence = self._query_all_l2_dbs(
                user_query, query_vec_256, matched_l1_mods=engram_res.matched_mods
            )
            l2_searched = True
            l2_prefetched = True

        # Step 0c: 99_user_crystallized overlay auto-recall (0-network, supports exact & paraphrased queries).
        # Restricted to offline/zero-network policy or non-explicit-delegation turns so fresh online
        # specialist delegations (e.g. new audit cases or artifact generation) are not hijacked by prior cache.
        q_low_pre = user_query.lower()
        explicit_delegate_intent = any(
            kw in q_low_pre for kw in ("delegate", "外部ワーカー", "外部監査", "passthrough_artifact", "クラウド外部")
        )
        if (
            (not has_hidden_socket)
            and (not l2_evidence)
            and self.overlay_db is not None
            and self.overlay_db.has_chunks()
            and (policy.max_delegation_tier == 0 or not explicit_delegate_intent)
        ):
            ov_hits = self.overlay_db.search_hybrid(user_query, query_vec_256=query_vec_256, top_k=3)
            if ov_hits:
                q_terms, q_syms = SlimHybridDB.extract_fts_query_terms(user_query)
                q_short = SlimHybridDB._extract_short_cjk_compounds(user_query, include_decomposed=True)
                salient = {t.lower() for t in (*q_terms, *q_short) if len(t) >= 2}
                long_syms = [s for s in q_syms if len(s) >= 6]
                top_hay = f"{ov_hits[0].title}\n{ov_hits[0].content}".lower()
                matched_salient = sum(1 for t in salient if t in top_hay)
                sym_hit = any(s.lower() in top_hay for s in q_syms)
                long_sym_hit = any(s.lower() in top_hay for s in long_syms)
                exact_ov = self.overlay_db.find_verified_delegation(user_query, query_vec_256=query_vec_256)
                is_vault_chunk = ov_hits[0].chunk_id.startswith("vault_")
                vault_kw_hit = is_vault_chunk and (
                    any(
                        t.lower() in top_hay or any(t.lower() in str(tag).lower() for tag in ov_hits[0].tags)
                        for t in salient
                        if len(t) >= 2
                    )
                    and (matched_salient >= 1 or sym_hit or ov_hits[0].rrf_score >= 0.015)
                )
                if (
                    exact_ov is not None
                    or vault_kw_hit
                    or (long_syms and long_sym_hit)
                    or ((not long_syms) and (matched_salient >= 2 or (sym_hit and matched_salient >= 1)))
                ):
                    l2_evidence = ov_hits
                    l2_searched = True
                    l2_prefetched = True

        # Step 0d: Null-Safe 0-Token Hybrid L2 Auto-Prefetch for mounted read-only `.aimod` cartridges.
        # Paraphrased natural-language queries often miss exact L1 3/6/12-char spans while strongly
        # matching mounted domain cartridge L2 SQLite FTS5+vector chunks. Gate strictly on symbol /
        # high-RRF salient overlap so general chat and out-of-cartridge fictional specs stay 0% false-hit.
        if (
            (not has_hidden_socket)
            and (self.engram_blender is not None)
            and (not l2_evidence)
            and any(db.has_chunks() for db in self.readonly_l2_dbs)
            and (policy.max_delegation_tier == 0 or not explicit_delegate_intent)
        ):
            ro_hits = self._query_all_l2_dbs(user_query, query_vec_256, top_k=8)
            if ro_hits:
                q_terms, q_syms = SlimHybridDB.extract_fts_query_terms(user_query)
                q_short = SlimHybridDB._extract_short_cjk_compounds(user_query, include_decomposed=True)
                salient = {t.lower() for t in (*q_terms, *q_short) if len(t) >= 2}
                long_syms = [s for s in q_syms if len(s) >= 6]
                top_hay = "\n".join(f"{h.title}\n{h.content}" for h in ro_hits[:2]).lower()
                matched_salient = sum(1 for t in salient if t in top_hay)
                sym_hit = any(s.lower() in top_hay for s in q_syms)
                long_sym_hit = any(s.lower() in top_hay for s in long_syms)
                top_rrf = float(ro_hits[0].rrf_score)
                if (
                    (long_syms and long_sym_hit and top_rrf >= 0.030)
                    or (
                        (not long_syms)
                        and top_rrf >= 0.055
                        and (matched_salient >= 4 or (sym_hit and matched_salient >= 2))
                    )
                ):
                    l2_evidence = ro_hits
                    l2_searched = True
                    l2_prefetched = True

        guardrail_fired = False
        steps = 0
        q_low = user_query.lower()
        is_destructive_cmd = any(
            kw in q_low
            for kw in (
                "削除",
                "消去",
                "初期化",
                "上書き",
                "フォーマット",
                "失効",
                "取り消し",
                "巻き戻し",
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
        )

        while steps <= self.MAX_SEARCH_HOPS:
            steps += 1
            frame = self._call_core_decide(
                user_query=user_query,
                engram_lookup=engram_res,
                l2_evidence=l2_evidence,
                persona_id=persona_id,
                l2_searched=l2_searched,
            )

            # Epistemic Guardrail (02_npu_core §6.2):
            # 1) Native socket core: intercept low-confidence ungrounded ANSWER.
            # 2) Text-only HTTP core: even if L1 had 0 exact span hits, never allow unsearched ANSWER
            #    (when requires_grounding=True) or premature non-destructive ASK_USER when mounted L2 has hits.
            if (
                frame.action == ActionType.ANSWER
                and frame.requires_grounding
                and not l2_evidence
                and not l2_searched
                and ((not has_hidden_socket) or frame.confidence < self.epistemic_min_confidence)
                and steps <= self.MAX_SEARCH_HOPS
            ):
                candidate_hits = self._query_all_l2_dbs(
                    user_query, query_vec_256, matched_l1_mods=engram_res.matched_mods
                )
                l2_searched = True
                if candidate_hits or has_hidden_socket:
                    guardrail_fired = True
                    l2_evidence = candidate_hits
                    continue

            if (
                frame.action == ActionType.ASK_USER
                and (not is_destructive_cmd)
                and (not l2_evidence)
                and (not l2_searched)
                and steps <= self.MAX_SEARCH_HOPS
            ):
                candidate_hits = self._query_all_l2_dbs(
                    user_query, query_vec_256, matched_l1_mods=engram_res.matched_mods
                )
                l2_searched = True
                if candidate_hits:
                    guardrail_fired = True
                    l2_evidence = candidate_hits
                    continue

            if frame.action == ActionType.SEARCH_L2 and steps <= self.MAX_SEARCH_HOPS:
                if l2_searched and not l2_evidence:
                    break
                q_str = frame.search_query.strip() or user_query
                l2_evidence = self._query_all_l2_dbs(
                    q_str, query_vec_256, matched_l1_mods=engram_res.matched_mods
                )
                l2_searched = True
                if not l2_evidence and policy.max_delegation_tier <= 0:
                    break
                continue

            if frame.action == ActionType.ASK_USER:
                voiced = self.core.synthesize_with_persona(
                    user_query=user_query,
                    structured_facts=[frame.direct_text or "確認が必要な曖昧な条件があります。"],
                    persona_id=persona_id,
                    mode="SYNTHESIZE",
                )
                return TurnExecutionReport(
                    final_user_text=voiced,
                    final_action_taken=ActionType.ASK_USER,
                    epistemic_guardrail_triggered=guardrail_fired,
                    l1_engram_hits=engram_res.total_hits,
                    l2_chunks_used=[h.chunk_id for h in l2_evidence],
                    l2_auto_prefetched=l2_prefetched,
                    fsm_steps=steps,
                )

            if frame.action == ActionType.ANSWER:
                use_synth = (not frame.direct_text) or (
                    bool(l2_evidence) and _is_incomplete_stub_answer(frame.direct_text)
                )
                text = (
                    self.core.synthesize_with_persona(
                        user_query=user_query,
                        structured_facts=[h.content for h in l2_evidence],
                        persona_id=persona_id,
                        mode="SYNTHESIZE",
                    )
                    if use_synth
                    else frame.direct_text
                )
                return TurnExecutionReport(
                    final_user_text=text,
                    final_action_taken=ActionType.ANSWER,
                    epistemic_guardrail_triggered=guardrail_fired,
                    l1_engram_hits=engram_res.total_hits,
                    l2_chunks_used=[h.chunk_id for h in l2_evidence],
                    used_verified_l2_cache=any(
                        h.chunk_id.startswith(("verified_del_", "vault_")) for h in l2_evidence
                    ),
                    l2_auto_prefetched=l2_prefetched,
                    fsm_steps=steps,
                )

            # Action == DELEGATE (1-Hop Hub-and-Spoke)
            rep_del = self._execute_single_hop_delegation(
                user_query=user_query,
                frame=frame,
                engram_res=engram_res,
                l2_evidence=l2_evidence,
                persona_id=persona_id,
                policy=policy,
                query_vec_256=query_vec_256,
                guardrail_fired=guardrail_fired,
                steps=steps,
                allow_async_defer=allow_async_defer,
                direct_delegate=direct_delegate,
            )
            rep_del.l2_auto_prefetched = l2_prefetched
            return rep_del

        # Max search hops reached -> synthesize honestly from gathered L2 evidence
        fallback_text = self.core.synthesize_with_persona(
            user_query=user_query,
            structured_facts=[h.content for h in l2_evidence] or ["該当するローカル根拠が見つかりませんでした。"],
            persona_id=persona_id,
            mode="SYNTHESIZE",
        )
        return TurnExecutionReport(
            final_user_text=fallback_text,
            final_action_taken=ActionType.ANSWER,
            epistemic_guardrail_triggered=guardrail_fired,
            l1_engram_hits=engram_res.total_hits,
            l2_chunks_used=[h.chunk_id for h in l2_evidence],
            used_verified_l2_cache=any(h.chunk_id.startswith("verified_del_") for h in l2_evidence),
            l2_auto_prefetched=l2_prefetched,
            fsm_steps=steps,
        )

    def _execute_single_hop_delegation(
        self,
        user_query: str,
        frame: MicroDecisionFrame,
        engram_res: LookupResult,
        l2_evidence: list[SearchHit],
        persona_id: str,
        policy: RoutingPolicyProfile,
        query_vec_256: Sequence[float] | None,
        guardrail_fired: bool,
        steps: int,
        allow_async_defer: bool,
        direct_delegate: bool | None = None,
    ) -> TurnExecutionReport:
        use_direct_delegate = self.direct_delegate if direct_delegate is None else bool(direct_delegate)
        raw_goal = frame.delegation_goal.strip()
        if (not raw_goal) or (raw_goal.startswith("<") and raw_goal.endswith(">")):
            goal_key = user_query
        else:
            goal_key = raw_goal

        # 1. Check Stage-1 Verified Local Return cache first (0 external latency / 0 cost!)
        # Never reuse text-keyed delegation cache for multimodal `image` requests (each image differs).
        req_pre = frame.delegation_req or DelegationRequirement(domain="general")
        if self.overlay_db is not None and (req_pre.modality_in or "text").strip().lower() != "image":
            scrubbed_uq_check, uq_pii_sess = self.scrubber.scrub_text(user_query)
            has_user_pii = bool(uq_pii_sess.forward_map)
            if has_user_pii:
                # Queries referencing specific local files/secrets must only reuse an exact cache match
                # for the same query, preventing cross-file audit mis-hits on generic goal summaries.
                cached = self.overlay_db.find_verified_delegation(
                    scrubbed_uq_check, query_vec_256=None
                )
            else:
                scrubbed_goal_lookup, _ = self.scrubber.scrub_text(goal_key)
                cached = self.overlay_db.find_verified_delegation(goal_key, query_vec_256=query_vec_256)
                if cached is None and scrubbed_goal_lookup != goal_key:
                    cached = self.overlay_db.find_verified_delegation(
                        scrubbed_goal_lookup, query_vec_256=query_vec_256
                    )
                if cached is None and goal_key != user_query:
                    cached = self.overlay_db.find_verified_delegation(user_query, query_vec_256=query_vec_256)
            if cached is not None:
                cached_answer, orig_worker_id, _count = cached
                safe_cached_q = uq_pii_sess.restore_safe(scrubbed_uq_check) if has_user_pii else user_query
                voiced = self.core.synthesize_with_persona(
                    user_query=safe_cached_q,
                    structured_facts=[cached_answer],
                    persona_id=persona_id,
                    mode="SYNTHESIZE",
                )
                return TurnExecutionReport(
                    final_user_text=voiced,
                    final_action_taken=ActionType.ANSWER,
                    epistemic_guardrail_triggered=guardrail_fired,
                    l1_engram_hits=engram_res.total_hits,
                    l2_chunks_used=[h.chunk_id for h in l2_evidence],
                    delegated_worker_id=orig_worker_id,
                    used_verified_l2_cache=True,
                    fsm_steps=steps,
                )

        # 2. Zero-token Host CPU candidate matching (< 0.5 ms)
        req = frame.delegation_req or DelegationRequirement(domain="general")
        friction_score = float(req.cloud_friction_score)
        matched = self.matcher.select_best(req, policy=policy)
        if (
            matched is None
            and policy.max_delegation_tier >= 3
            and req.sensitivity == PrivacyLevel.PRIVATE_LAN
            and not req.allow_scrubbed_cloud_fallback
        ):
            # When policy explicitly permits Tier-3 cloud and no LAN worker satisfies requirements
            # (e.g. min_quality=5), allow Tier-3 ONLY with mandatory Tier3PIIScrubber enforcement.
            # LOCAL_STRICT requests are NEVER escalated to cloud.
            scrubbed_fallback_req = DelegationRequirement(
                domain=req.domain,
                min_quality=req.min_quality,
                expected_context_tokens=req.expected_context_tokens,
                expected_output_tokens=req.expected_output_tokens,
                modality_in=req.modality_in,
                modality_out=req.modality_out,
                sensitivity=PrivacyLevel.PRIVATE_LAN,
                allow_scrubbed_cloud_fallback=True,
                cloud_friction_score=friction_score,
            )
            matched = self.matcher.select_best(scrubbed_fallback_req, policy=policy)

        # Related-domain fallback (never relaxes modality_in, min_quality, or LOCAL_STRICT privacy!)
        if matched is None and policy.max_delegation_tier > 0:
            fallback_domains = _DOMAIN_FALLBACK_CHAINS.get((req.domain or "").strip().lower(), ())
            for alt_dom in fallback_domains:
                alt_req = DelegationRequirement(
                    domain=alt_dom,
                    min_quality=req.min_quality,
                    expected_context_tokens=req.expected_context_tokens,
                    expected_output_tokens=req.expected_output_tokens,
                    modality_in=req.modality_in,
                    modality_out=req.modality_out,
                    sensitivity=req.sensitivity,
                    allow_scrubbed_cloud_fallback=req.allow_scrubbed_cloud_fallback,
                    cloud_friction_score=friction_score,
                )
                matched = self.matcher.select_best(alt_req, policy=policy)
                if matched is not None:
                    break

        if matched is None:
            if l2_evidence:
                # Preserve grounded L2 evidence when available (Stage-25 invariant)
                honest_fallback = self.core.synthesize_with_persona(
                    user_query=user_query,
                    structured_facts=[h.content for h in l2_evidence],
                    persona_id=persona_id,
                    mode="SYNTHESIZE",
                )
                return TurnExecutionReport(
                    final_user_text=honest_fallback,
                    final_action_taken=ActionType.ANSWER,
                    epistemic_guardrail_triggered=guardrail_fired,
                    l1_engram_hits=engram_res.total_hits,
                    l2_chunks_used=[h.chunk_id for h in l2_evidence],
                    cloud_friction_score=friction_score,
                    fsm_steps=steps,
                )
            # v0.9.0 Honest Capability Boundary Refusal: NEVER let 1.7B guess on ungrounded
            # out-of-capability / offline / modality-mismatched / LOCAL_STRICT-blocked tasks.
            abstain_msg = _build_capability_abstain_message(req, policy, self.matcher)
            return TurnExecutionReport(
                final_user_text=abstain_msg,
                final_action_taken=ActionType.ABSTAIN_CAPABILITY,
                epistemic_guardrail_triggered=True,
                l1_engram_hits=engram_res.total_hits,
                l2_chunks_used=[],
                delegated_worker_id=None,
                upstream_failed=True,
                upstream_error="no_capable_worker_available",
                cloud_friction_score=friction_score,
                fsm_steps=steps,
            )

        # 3. Optional Async Ticket non-blocking handoff for long jobs (> async_threshold_ms)
        if allow_async_defer and matched.run_async:
            ticket_id = f"job_{uuid.uuid4().hex[:10]}"
            ack = self.core.synthesize_with_persona(
                user_query=user_query,
                structured_facts=[f"バックグラウンドジョブ {ticket_id} として {matched.card.display_name} へ委任しました。"],
                persona_id=persona_id,
                mode="SYNTHESIZE",
            )
            return TurnExecutionReport(
                final_user_text=ack,
                final_action_taken=ActionType.DELEGATE,
                epistemic_guardrail_triggered=guardrail_fired,
                l1_engram_hits=engram_res.total_hits,
                delegated_worker_id=matched.card.agent_id,
                async_ticket_id=ticket_id,
                cloud_friction_score=friction_score,
                rerouted_by_friction=matched.rerouted_by_friction,
                blocked_cloud_agents=list(matched.blocked_cloud_agents),
                fsm_steps=steps,
            )

        # 4. Assemble minimal DelegationRequestPacket + mandatory Tier-3 PII scrubbing
        distilled_ctx = [f"[{h.title}] {h.content}" for h in l2_evidence[:3]]
        # Preserve original user_query details when the compact core summarized delegation_goal
        # (ensuring paths, tokens, or error details are properly scrubbed & forwarded to the specialist).
        if user_query.strip() and user_query.strip() not in goal_key:
            distilled_ctx.insert(0, f"[ORIGINAL_REQUEST] {user_query.strip()}")
        constraints = list(frame.constraints)
        goal_out = goal_key
        scrub_sess: ScrubSession | None = None

        if matched.requires_pii_scrub:
            goal_out, scrub_sess = self.scrubber.scrub_text(goal_out)
            distilled_ctx, scrub_sess = self.scrubber.scrub_list(distilled_ctx, scrub_sess)
            constraints, scrub_sess = self.scrubber.scrub_list(constraints, scrub_sess)

        packet = DelegationRequestPacket(
            request_id=f"req_{uuid.uuid4().hex[:10]}",
            mode=frame.delegation_mode,
            goal=goal_out,
            distilled_context=distilled_ctx,
            constraints=constraints,
            privacy_scrubbed=matched.requires_pii_scrub,
        )

        # 5. Execute 1-hop worker call (no recursive sub-delegation permitted) with fail-safe degradation
        try:
            worker_resp = self.worker_transport(matched.card, packet)
        except Exception as exc:
            err_kind = type(exc).__name__
            degraded_fact = (
                f"外部ワーカー({matched.card.display_name})が一時的に利用不能（{err_kind}）のため委任を中断しました。"
                "未検証の仕様や数値を推測せず、ローカル確認可能な範囲を超えているため回答を控えます。"
            )
            degraded_msg = (
                degraded_fact
                if use_direct_delegate
                else self.core.synthesize_with_persona(
                    user_query=user_query,
                    structured_facts=[degraded_fact],
                    persona_id=persona_id,
                    mode="SYNTHESIZE",
                )
            )
            return TurnExecutionReport(
                final_user_text=degraded_msg,
                final_action_taken=ActionType.ANSWER,
                direct_artifact=None,
                epistemic_guardrail_triggered=guardrail_fired,
                l1_engram_hits=engram_res.total_hits,
                l2_chunks_used=[h.chunk_id for h in l2_evidence],
                delegated_worker_id=None,
                pii_scrubbed=matched.requires_pii_scrub,
                redacted_secret_count=(scrub_sess.redacted_secret_count if scrub_sess else 0),
                verified_and_cached=False,
                upstream_failed=True,
                upstream_error=f"{err_kind}: {exc}",
                direct_delegate_used=use_direct_delegate,
                cloud_friction_score=friction_score,
                rerouted_by_friction=matched.rerouted_by_friction,
                blocked_cloud_agents=list(matched.blocked_cloud_agents),
                fsm_steps=steps,
            )

        # Restore safe local paths/IPs if Tier-3 PII scrubbing was active (secrets stay redacted!)
        restored_points = [
            scrub_sess.restore_safe(pt) if scrub_sess else pt for pt in worker_resp.key_points
        ]
        restored_summary = scrub_sess.restore_safe(worker_resp.summary) if scrub_sess else worker_resp.summary
        restored_artifact = (
            scrub_sess.restore_safe(worker_resp.artifact_payload)
            if (scrub_sess and worker_resp.artifact_payload is not None)
            else worker_resp.artifact_payload
        )
        clean_resp = DelegationWorkerResponse(
            key_points=restored_points,
            warnings=worker_resp.warnings,
            summary=restored_summary,
            artifact_payload=restored_artifact,
            raw_vault_json=worker_resp.raw_vault_json,
            teacher_model=worker_resp.teacher_model,
        )

        # Stage-24 Track 24-B Gate 1: NEVER bypass NPU 52K persona re-voicing for SSD Deep Vault
        # turns even when direct_delegate=True, unless explicit PASSTHROUGH_ARTIFACT was requested.
        is_deep_vault = (
            matched.card.agent_id == "local.ssd.deep_vault"
            or "requires_npu_revoice" in matched.card.tags
            or "deep_vault" in matched.card.tags
        )
        effective_direct_delegate = (
            False
            if (is_deep_vault and frame.delegation_mode != "PASSTHROUGH_ARTIFACT")
            else use_direct_delegate
        )

        # 6. Verification Gate -> Stage-1 L2 verified_delegations / Stage-24 multi-chunk cache
        is_verified = self.verification_gate(packet, clean_resp)
        if not is_verified:
            rejected_fact = (
                "外部ワーカーの応答が検証ゲート（VerificationGate）で空虚・矛盾・不正と判定されたため採用およびキャッシュ保存を遮断しました。"
            )
            rejected_msg = (
                rejected_fact
                if effective_direct_delegate
                else self.core.synthesize_with_persona(
                    user_query=user_query,
                    structured_facts=[rejected_fact],
                    persona_id=persona_id,
                    mode="SYNTHESIZE",
                )
            )
            return TurnExecutionReport(
                final_user_text=rejected_msg,
                final_action_taken=ActionType.DELEGATE,
                direct_artifact=None,
                epistemic_guardrail_triggered=True,
                l1_engram_hits=engram_res.total_hits,
                l2_chunks_used=[h.chunk_id for h in l2_evidence],
                delegated_worker_id=matched.card.agent_id,
                pii_scrubbed=matched.requires_pii_scrub,
                redacted_secret_count=(scrub_sess.redacted_secret_count if scrub_sess else 0),
                verified_and_cached=False,
                direct_delegate_used=effective_direct_delegate,
                cloud_friction_score=friction_score,
                rerouted_by_friction=matched.rerouted_by_friction,
                blocked_cloud_agents=list(matched.blocked_cloud_agents),
                fsm_steps=steps,
            )

        cached_ok = False
        cjk_sanitized = False
        cjk_blocked = False
        vault_chunks_written = 0
        vault_topic_slug: str | None = None

        if is_deep_vault:
            target_lang = "en" if str(persona_id or "").strip().lower().startswith("en") else "ja"
            if clean_resp.raw_vault_json:
                vault_payload = parse_vault_extraction(clean_resp.raw_vault_json, fallback_query=user_query)
            else:
                pts = [p.strip() for p in clean_resp.key_points if isinstance(p, str) and p.strip()]
                if not pts and clean_resp.summary.strip():
                    pts = [clean_resp.summary.strip()]
                slug_fb = sanitize_topic_slug(req.domain or "vault_topic")
                chunks_fb = tuple(
                    VaultKnowledgeChunk(
                        heading=f"{goal_key[:60]} — Fact {i + 1}",
                        keywords=(slug_fb,),
                        body_facts=pt,
                    )
                    for i, pt in enumerate(pts[:3])
                )
                vault_payload = VaultExtractionPayload(
                    topic_slug=slug_fb,
                    topic_title=goal_key[:80] or slug_fb,
                    answer_points=tuple(pts),
                    knowledge_chunks=chunks_fb,
                    parsed_structured_json=False,
                )

            if self.overlay_db is not None and not self.overlay_db.readonly:
                cryst_res = crystallize_vault_payload(
                    self.overlay_db,
                    vault_payload,
                    original_query=user_query,
                    teacher_model=clean_resp.teacher_model or matched.card.display_name,
                    target_lang=target_lang,
                    normalizer_fn=self.cjk_normalizer_fn,
                    overlay_mod_dir=self.overlay_mod_dir,
                    refresh_egm=True,
                )
                cjk_sanitized = cryst_res.sanitizations_applied > 0
                cjk_blocked = cryst_res.blocked
                if cryst_res.ok:
                    cached_ok = True
                    vault_chunks_written = cryst_res.chunks_written
                    vault_topic_slug = cryst_res.topic_slug
                    clean_resp = DelegationWorkerResponse(
                        key_points=list(cryst_res.answer_points) or clean_resp.key_points,
                        warnings=clean_resp.warnings,
                        summary=cryst_res.topic_title or clean_resp.summary,
                        artifact_payload=clean_resp.artifact_payload,
                        raw_vault_json=clean_resp.raw_vault_json,
                        teacher_model=clean_resp.teacher_model,
                    )
                if self.on_vault_crystallized is not None:
                    try:
                        self.on_vault_crystallized(
                            {
                                "ok": cryst_res.ok,
                                "blocked": cryst_res.blocked,
                                "block_reason": cryst_res.block_reason,
                                "topic_slug": cryst_res.topic_slug,
                                "topic_title": cryst_res.topic_title,
                                "chunks_written": cryst_res.chunks_written,
                                "sanitizations_applied": cryst_res.sanitizations_applied,
                                "cjk_blocks": cryst_res.cjk_blocks,
                                "elapsed_ms": cryst_res.elapsed_ms,
                            }
                        )
                    except Exception:
                        pass
            else:
                purified_pts: list[str] = []
                for pt in (clean_resp.key_points or [clean_resp.summary]):
                    if not str(pt or "").strip():
                        continue
                    pr = purify_vault_text(
                        str(pt), target_lang=target_lang, normalizer_fn=self.cjk_normalizer_fn
                    )
                    if pr.normalized:
                        cjk_sanitized = True
                    if pr.blocked:
                        cjk_blocked = True
                        break
                    purified_pts.append(pr.text)
                if not cjk_blocked and purified_pts:
                    clean_resp = DelegationWorkerResponse(
                        key_points=purified_pts,
                        warnings=clean_resp.warnings,
                        summary=clean_resp.summary,
                        artifact_payload=clean_resp.artifact_payload,
                        raw_vault_json=clean_resp.raw_vault_json,
                        teacher_model=clean_resp.teacher_model,
                    )

            if cjk_blocked:
                blocked_fact = (
                    "書庫ワーカーの出力に浄化不能な簡体字・中国語混入を検知したため、"
                    "Zero-Contagion 検証ゲートによりディスク結晶化（0件書込）および生出力を遮断しました。"
                )
                voiced_block = self.core.synthesize_with_persona(
                    user_query=user_query,
                    structured_facts=[blocked_fact],
                    persona_id=persona_id,
                    mode="SYNTHESIZE",
                )
                return TurnExecutionReport(
                    final_user_text=voiced_block,
                    final_action_taken=ActionType.DELEGATE,
                    direct_artifact=None,
                    epistemic_guardrail_triggered=True,
                    l1_engram_hits=engram_res.total_hits,
                    l2_chunks_used=[h.chunk_id for h in l2_evidence],
                    delegated_worker_id=matched.card.agent_id,
                    pii_scrubbed=matched.requires_pii_scrub,
                    redacted_secret_count=(scrub_sess.redacted_secret_count if scrub_sess else 0),
                    verified_and_cached=False,
                    direct_delegate_used=False,
                    cloud_friction_score=friction_score,
                    rerouted_by_friction=matched.rerouted_by_friction,
                    blocked_cloud_agents=list(matched.blocked_cloud_agents),
                    cjk_sanitized=cjk_sanitized,
                    cjk_blocked=True,
                    vault_chunks_crystallized=0,
                    vault_topic_slug=vault_topic_slug,
                    fsm_steps=steps,
                )
        elif is_verified and self.overlay_db is not None and not self.overlay_db.readonly:
            distilled_record = "\n".join(clean_resp.key_points) or clean_resp.summary or (clean_resp.artifact_payload or "")
            if distilled_record.strip():
                # Always scrub PII (paths, IPs, emails, secrets) BEFORE persisting to 99_user_crystallized
                # so the on-disk .db / .egm overlay stays 0-byte PII safe for redistribution.
                persist_goal, persist_sess = self.scrubber.scrub_text(goal_key)
                persist_record, persist_sess = self.scrubber.scrub_text(distilled_record, persist_sess)
                persist_orig_q, _ = self.scrubber.scrub_text(user_query, persist_sess)
                self.overlay_db.record_verified_delegation(
                    query_text=persist_goal,
                    distilled_answer=persist_record,
                    worker_agent_id=matched.card.agent_id,
                    domain_tag=req.domain,
                    vec_256=query_vec_256,
                    original_query=persist_orig_q,
                )
                cached_ok = True

        # 7. Response Integration:
        # Stage-11 Track 11-A Headless Direct-Delegate fast mode skips 3rd-pass NPU persona
        # re-voicing completely (zero summarization loss, zero extra NPU wait) while preserving
        # Tier3PIIScrubber, VerificationGate, bidirectional path restoration, and crystallization.
        # Stage-24 Gate 1 overrides direct_delegate -> False for SSD Deep Vault turns.
        if effective_direct_delegate:
            direct_parts: list[str] = []
            kp_text = "\n".join(
                p for p in clean_resp.key_points if isinstance(p, str) and p.strip()
            ).strip()
            summary_text = (clean_resp.summary or "").strip()
            artifact_text = (clean_resp.artifact_payload or "").strip()
            if kp_text:
                direct_parts.append(kp_text)
            elif summary_text:
                direct_parts.append(summary_text)
            if artifact_text:
                joined_so_far = "\n".join(direct_parts)
                if artifact_text not in joined_so_far:
                    direct_parts.append(artifact_text)
            raw_direct_text = "\n\n".join(direct_parts) or summary_text
            return TurnExecutionReport(
                final_user_text=raw_direct_text,
                final_action_taken=ActionType.DELEGATE,
                direct_artifact=clean_resp.artifact_payload,
                epistemic_guardrail_triggered=guardrail_fired,
                l1_engram_hits=engram_res.total_hits,
                l2_chunks_used=[h.chunk_id for h in l2_evidence],
                delegated_worker_id=matched.card.agent_id,
                pii_scrubbed=matched.requires_pii_scrub,
                redacted_secret_count=(scrub_sess.redacted_secret_count if scrub_sess else 0),
                verified_and_cached=cached_ok,
                direct_delegate_used=True,
                cloud_friction_score=friction_score,
                rerouted_by_friction=matched.rerouted_by_friction,
                blocked_cloud_agents=list(matched.blocked_cloud_agents),
                fsm_steps=steps,
            )
        # Never pass raw unredacted secrets back into local persona synthesis (paths stay restored, secrets stay masked)
        safe_synth_query = user_query
        if scrub_sess is not None:
            scrubbed_uq, _ = self.scrubber.scrub_text(user_query, scrub_sess)
            safe_synth_query = scrub_sess.restore_safe(scrubbed_uq)

        has_artifact = bool(clean_resp.artifact_payload is not None and clean_resp.artifact_payload.strip())
        if has_artifact and (frame.delegation_mode == "PASSTHROUGH_ARTIFACT" or not clean_resp.key_points or len(clean_resp.artifact_payload or "") >= 40):
            handoff_facts = [clean_resp.summary or "大型成果物の生成と検収が完了しました。"]
            voiced_intro = self.core.synthesize_with_persona(
                user_query=safe_synth_query,
                structured_facts=handoff_facts,
                persona_id=persona_id,
                mode="PASSTHROUGH_ARTIFACT",
            )
            return TurnExecutionReport(
                final_user_text=voiced_intro,
                final_action_taken=ActionType.DELEGATE,
                direct_artifact=clean_resp.artifact_payload,
                epistemic_guardrail_triggered=guardrail_fired,
                l1_engram_hits=engram_res.total_hits,
                l2_chunks_used=[h.chunk_id for h in l2_evidence],
                delegated_worker_id=matched.card.agent_id,
                pii_scrubbed=matched.requires_pii_scrub,
                redacted_secret_count=(scrub_sess.redacted_secret_count if scrub_sess else 0),
                verified_and_cached=cached_ok,
                cloud_friction_score=friction_score,
                rerouted_by_friction=matched.rerouted_by_friction,
                blocked_cloud_agents=list(matched.blocked_cloud_agents),
                fsm_steps=steps,
            )

        # Default SYNTHESIZE mode: re-voice distilled worker facts through local Persona Mod!
        voiced = self.core.synthesize_with_persona(
            user_query=safe_synth_query,
            structured_facts=clean_resp.key_points or [clean_resp.summary],
            persona_id=persona_id,
            mode="SYNTHESIZE",
        )
        # Deterministic Path Preservation Guard: if compact 1.7B persona re-voicing dropped or
        # altered a reversible local path that was already restored in worker facts, append it verbatim
        # (secrets are never in reversible_map and remain permanently redacted).
        if scrub_sess is not None and scrub_sess.reversible_map:
            restored_facts_blob = "\n".join(clean_resp.key_points + [clean_resp.summary or ""])
            missing_paths = [
                orig
                for ph, orig in scrub_sess.reversible_map.items()
                if (ph.startswith("<USER_PATH_") or ph.startswith("<LOCAL_PATH_"))
                and (orig in restored_facts_blob)
                and (orig not in voiced)
            ]
            if missing_paths:
                voiced = voiced.rstrip() + "\n[対象パス: " + ", ".join(missing_paths) + "]"
        return TurnExecutionReport(
            final_user_text=voiced,
            final_action_taken=ActionType.DELEGATE,
            epistemic_guardrail_triggered=guardrail_fired,
            l1_engram_hits=engram_res.total_hits,
            l2_chunks_used=[h.chunk_id for h in l2_evidence],
            delegated_worker_id=matched.card.agent_id,
            pii_scrubbed=matched.requires_pii_scrub,
            redacted_secret_count=(scrub_sess.redacted_secret_count if scrub_sess else 0),
            verified_and_cached=cached_ok,
            cloud_friction_score=friction_score,
            rerouted_by_friction=matched.rerouted_by_friction,
            blocked_cloud_agents=list(matched.blocked_cloud_agents),
            cjk_sanitized=cjk_sanitized,
            cjk_blocked=cjk_blocked,
            vault_chunks_crystallized=vault_chunks_written,
            vault_topic_slug=vault_topic_slug,
            fsm_steps=steps,
        )
