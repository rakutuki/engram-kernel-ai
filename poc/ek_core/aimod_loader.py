"""Dynamic .aimod Package Loader, <5ms Profile Hot-Switcher & OverlayFS Exporter.

Implements 03_mod_loader/01_MOD_PACKAGE_AND_LOADER_SPEC.md §1–§5:
- Pure-data security enforcement (rejects embedded .dll/.so/.exe/.pyd/.bat/.ps1)
- 3-state Mod lifecycle (Registered -> Warm-Mapped -> Turn-Active)
- < 0.2 ms trigger.vec + keyword lazy MCP tool injection (capped at top 1-3 tools,
  namespaced as <short_id>__<tool_name>)
- Per-asset Load-Order conflict resolution (.egm replace/blend, 2-slot exclusive
  Sidecar LoRA with core_family negotiation, multi-DB priority boost)
- 99_user_crystallized.aimod OverlayFS topic export with automatic PII scrubbing
"""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .egm_mmap import EgmCartridge, EgmMultiModBlender
from .ek_compile_fast import CompileReport, HashedCharNgramEncoder256, compile_aimod_fast
from .slim_db import SlimHybridDB, dot_vec256_int8, pack_vec256_int8
from .span_hasher import normalize_canonical

_FORBIDDEN_EXECUTABLE_EXTS: frozenset[str] = frozenset(
    {".dll", ".so", ".dylib", ".exe", ".pyd", ".bat", ".cmd", ".ps1", ".vbs"}
)


class ModSecurityViolationError(RuntimeError):
    """Raised when an .aimod package contains forbidden executable binaries."""


@dataclass(frozen=True)
class RegisteredMod:
    mod_id: str
    short_id: str
    display_name: str
    root_dir: Path
    manifest: dict
    trigger_vec_blob: bytes | None
    keywords: tuple[str, ...]
    min_cosine_sim: float
    tools_schemas: tuple[dict, ...] = ()


@dataclass(frozen=True)
class ProfileConfig:
    """profile.json runtime configuration for <5ms hot-switching."""

    profile_name: str
    load_order: tuple[str, ...]  # Ordered low-to-high priority mod_ids
    active_core_family: str = "EK-1.5B-v1"
    max_delegation_tier: int = 2  # 0=Pure NPU offline/gaming, 1=Same-PC, 2=LAN, 3=Cloud
    active_persona_id: str = "ja_natural_default"


@dataclass
class ActiveProfileMount:
    profile: ProfileConfig
    engram_blender: EgmMultiModBlender
    readonly_dbs: list[SlimHybridDB]
    overlay_db: SlimHybridDB | None
    selected_lora_slots: dict[str, tuple[str, Path, float]]  # slot_role -> (mod_id, path, alpha)
    active_cvec_paths: list[tuple[str, Path, float]]         # [(mod_id, path, weight)]
    active_agent_card_files: list[Path]
    switch_elapsed_ms: float


class AimodLoader:
    """Manages Registered -> Warm-Mapped -> Turn-Active .aimod packages."""

    def __init__(self, overlay_mod_dir: str | Path | None = None) -> None:
        self._registered: dict[str, RegisteredMod] = {}
        self._open_cartridges: list[EgmCartridge] = []
        self._open_ro_dbs: list[SlimHybridDB] = []
        self._overlay_dir = Path(overlay_mod_dir) if overlay_mod_dir is not None else None
        self._overlay_db: SlimHybridDB | None = None
        self._active_mount: ActiveProfileMount | None = None
        self._fast_encoder = HashedCharNgramEncoder256()

        if self._overlay_dir is not None:
            self._init_overlay(self._overlay_dir)

    def _init_overlay(self, overlay_dir: Path) -> None:
        mem = overlay_dir / "memory"
        mem.mkdir(parents=True, exist_ok=True)
        manifest_path = overlay_dir / "manifest.json"
        if not manifest_path.exists():
            manifest = {
                "mod_id": "local.overlay.99_user_crystallized",
                "version": "0.1.0",
                "display_name": "99 User Crystallized Overlay",
                "target_abi": {"engram_abi": "0.1", "core_required_for_adapters_only": True},
                "components": {
                    "l1_engram": {"path": "memory/learned.egm", "override_mode": "replace", "base_weight": 1.2},
                    "l2_search": {"path": "memory/verified.db", "priority_boost": 1.35},
                },
            }
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        self._overlay_db = SlimHybridDB(mem / "verified.db", readonly=False, priority_boost=1.35)

    @staticmethod
    def verify_pure_data_safety(mod_dir: Path) -> None:
        """Ensure zero in-process native binaries or shell scripts exist inside the Mod."""
        for p in mod_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in _FORBIDDEN_EXECUTABLE_EXTS:
                raise ModSecurityViolationError(
                    f"Forbidden executable file '{p.name}' detected inside pure-data Mod '{mod_dir.name}'!"
                )

    def register_mod(self, mod_dir: str | Path) -> RegisteredMod:
        """State 1 (Registered): read only manifest.json + 258B trigger.vec into RAM."""
        root = Path(mod_dir)
        manifest_file = root / "manifest.json"
        if not manifest_file.exists():
            raise FileNotFoundError(f"Missing manifest.json in {root}")

        self.verify_pure_data_safety(root)

        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        mod_id = str(manifest["mod_id"])
        short_id = mod_id.split(".")[-1].replace("-", "_")

        act = manifest.get("activation", {})
        trig_rel = act.get("trigger_vec")
        trig_blob: bytes | None = None
        if trig_rel and (root / trig_rel).exists():
            trig_blob = (root / trig_rel).read_bytes()

        kws = tuple(normalize_canonical(str(k)).strip() for k in act.get("keywords", []) if str(k).strip())
        tools_rel = manifest.get("components", {}).get("tools")
        parsed_tools: tuple[dict, ...] = ()
        if tools_rel and (root / str(tools_rel)).exists():
            raw_t = json.loads((root / str(tools_rel)).read_text(encoding="utf-8"))
            t_list = raw_t.get("tools", raw_t) if isinstance(raw_t, dict) else raw_t
            parsed_tools = tuple(dict(x) for x in t_list)

        reg = RegisteredMod(
            mod_id=mod_id,
            short_id=short_id,
            display_name=str(manifest.get("display_name", mod_id)),
            root_dir=root,
            manifest=manifest,
            trigger_vec_blob=trig_blob,
            keywords=kws,
            min_cosine_sim=float(act.get("min_cosine_sim", 0.25)),
            tools_schemas=parsed_tools,
        )
        self._registered[mod_id] = reg
        return reg

    @property
    def active_mount(self) -> ActiveProfileMount | None:
        return self._active_mount

    def _close_warm_handles(self) -> None:
        for c in self._open_cartridges:
            c.close()
        self._open_cartridges.clear()
        for db in self._open_ro_dbs:
            db.close()
        self._open_ro_dbs.clear()

    def _resolve_adapter_path(
        self,
        reg: RegisteredMod,
        rel_path_str: str,
        active_core_family: str,
    ) -> Path | None:
        """Negotiate core_family compatibility for Sidecar LoRA / Control Vector assets."""
        # 1. Check multi-tier subfolder convention: adapters/<core_family>/<filename>
        base_rel = Path(rel_path_str)
        family_slug = active_core_family.lower().replace("_", "-")
        multi_tier_candidate = reg.root_dir / "adapters" / family_slug / base_rel.name
        if multi_tier_candidate.exists():
            return multi_tier_candidate

        # 2. Check direct path if target_abi.core_family matches (or 'any')
        target_family = str(reg.manifest.get("target_abi", {}).get("core_family", "any"))
        direct_candidate = reg.root_dir / base_rel
        if direct_candidate.exists() and target_family.lower() in ("any", active_core_family.lower()):
            return direct_candidate

        # Incompatible core_family: safely skip adapter while keeping memory/ & routing/ active!
        return None

    def activate_profile(self, profile: ProfileConfig) -> ActiveProfileMount:
        """State 2 (Warm-Mapped): atomically mount profile load-order in < 5 ms."""
        t0 = time.perf_counter()
        self._close_warm_handles()

        lora_slots: dict[str, tuple[str, Path, float]] = {}
        cvec_list: list[tuple[str, Path, float]] = []
        card_files: list[Path] = []

        for mod_id in profile.load_order:
            if mod_id not in self._registered:
                raise KeyError(f"Mod '{mod_id}' in profile '{profile.profile_name}' is not registered")
            reg = self._registered[mod_id]
            comps = reg.manifest.get("components", {})

            # 1. L1 Pluggable Engram (.egm zero-copy mmap)
            egm_cfg = comps.get("l1_engram")
            if isinstance(egm_cfg, dict) and egm_cfg.get("path"):
                egm_p = reg.root_dir / egm_cfg["path"]
                if egm_p.exists():
                    self._open_cartridges.append(
                        EgmCartridge(
                            mod_id=mod_id,
                            path=egm_p,
                            override_mode=str(egm_cfg.get("override_mode", "blend")),
                            base_weight=float(egm_cfg.get("base_weight", 1.0)),
                        )
                    )

            # 2. L2 Slim Hybrid Search (.db read-only handle)
            db_cfg = comps.get("l2_search")
            if isinstance(db_cfg, dict) and db_cfg.get("path"):
                db_p = reg.root_dir / db_cfg["path"]
                if db_p.exists():
                    inherited_override = (
                        str(egm_cfg.get("override_mode", "blend")) if isinstance(egm_cfg, dict) else "blend"
                    )
                    db_override = str(db_cfg.get("override_mode", inherited_override))
                    self._open_ro_dbs.append(
                        SlimHybridDB(
                            db_path=db_p,
                            readonly=True,
                            priority_boost=float(db_cfg.get("priority_boost", 1.0)),
                            mod_id=mod_id,
                            override_mode=db_override,
                        )
                    )

            # 3. Exclusive 2-Slot Sidecar LoRA (higher load-order overwrites same slot_role)
            lora_cfg = comps.get("sidecar_lora")
            if isinstance(lora_cfg, dict) and lora_cfg.get("path"):
                resolved = self._resolve_adapter_path(reg, str(lora_cfg["path"]), profile.active_core_family)
                if resolved is not None:
                    role = str(lora_cfg.get("slot_role", "domain"))
                    if role in ("base_lang", "domain"):
                        lora_slots[role] = (mod_id, resolved, float(lora_cfg.get("default_alpha", 0.8)))

            # 4. Norm-Clamped Persona Control Vectors (additive stack)
            cvec_cfg = comps.get("persona_cvec")
            if isinstance(cvec_cfg, dict) and cvec_cfg.get("path"):
                resolved_cv = self._resolve_adapter_path(reg, str(cvec_cfg["path"]), profile.active_core_family)
                if resolved_cv is not None:
                    cvec_list.append((mod_id, resolved_cv, float(cvec_cfg.get("weight", 1.0))))

            # 5. External Agent Capability Cards (active only if max_delegation_tier > 0)
            cards_rel = comps.get("agent_cards_dir")
            if cards_rel and profile.max_delegation_tier > 0:
                c_dir = reg.root_dir / str(cards_rel)
                if c_dir.is_dir():
                    card_files.extend(sorted(c_dir.glob("*.json")))

        # Pin 99_user_crystallized learned.egm at highest priority if present
        if self._overlay_dir is not None:
            overlay_egm = self._overlay_dir / "memory" / "learned.egm"
            if overlay_egm.exists():
                self._open_cartridges.append(
                    EgmCartridge(
                        mod_id="local.overlay.99_user_crystallized",
                        path=overlay_egm,
                        override_mode="replace",
                        base_weight=1.2,
                    )
                )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._active_mount = ActiveProfileMount(
            profile=profile,
            engram_blender=EgmMultiModBlender(self._open_cartridges),
            readonly_dbs=list(self._open_ro_dbs),
            overlay_db=self._overlay_db,
            selected_lora_slots=lora_slots,
            active_cvec_paths=cvec_list,
            active_agent_card_files=card_files,
            switch_elapsed_ms=elapsed_ms,
        )
        return self._active_mount

    def select_turn_tools(
        self,
        query_text: str,
        query_vec_256: Sequence[float] | None = None,
        max_tools: int = 3,
    ) -> list[dict]:
        """State 3 (Turn-Active): <0.2ms lazy tool schema injection (capped at top 1-3 tools)."""
        if self._active_mount is None:
            return []

        norm_q = normalize_canonical(query_text)
        q_vec = list(query_vec_256) if query_vec_256 is not None else self._fast_encoder(query_text, query_text)
        q_blob = pack_vec256_int8(q_vec)

        scored_mods: list[tuple[float, RegisteredMod]] = []
        for mod_id in self._active_mount.profile.load_order:
            reg = self._registered[mod_id]
            if not reg.tools_schemas:
                continue

            # Enforce network ceiling on tools when in strict offline/gaming mode
            mod_net = str(reg.manifest.get("permissions", {}).get("network", "LOCAL_STRICT")).upper()
            if self._active_mount.profile.max_delegation_tier == 0 and mod_net not in ("LOCAL_STRICT", "NONE"):
                continue

            kw_hits = sum(1 for kw in reg.keywords if kw and kw in norm_q)
            vec_sim = dot_vec256_int8(q_blob, reg.trigger_vec_blob) if reg.trigger_vec_blob else 0.0

            if kw_hits > 0 or vec_sim >= reg.min_cosine_sim:
                score = vec_sim + 0.35 * kw_hits
                scored_mods.append((score, reg))

        scored_mods.sort(key=lambda pair: pair[0], reverse=True)
        injected_tools: list[dict] = []
        for _score, reg in scored_mods:
            for t_schema in reg.tools_schemas:
                namespaced = dict(t_schema)
                orig_name = str(namespaced.get("name", "tool"))
                namespaced["name"] = f"{reg.short_id}__{orig_name}"
                namespaced["source_mod_id"] = reg.mod_id
                injected_tools.append(namespaced)
                if len(injected_tools) >= max_tools:
                    return injected_tools
        return injected_tools

    def export_crystallized_topic(
        self,
        domain_or_tag: str,
        out_mod_dir: str | Path,
        new_mod_id: str,
        display_name: str,
    ) -> CompileReport:
        """Extract a tagged topic from 99_user_crystallized, scrub PII, and export a clean .aimod."""
        if self._overlay_db is None:
            raise RuntimeError("No 99_user_crystallized overlay DB mounted")

        # Lazy import to avoid circular dependency with poc_a_router
        from poc_a_router.pii_scrubber import Tier3PIIScrubber

        scrubber = Tier3PIIScrubber()
        cur = self._overlay_db.conn.cursor()
        tag_norm = domain_or_tag.strip().lower()
        if tag_norm in ("*", "all"):
            rows = cur.execute("SELECT id, query_text, distilled_answer FROM verified_delegations").fetchall()
        else:
            rows = cur.execute(
                "SELECT id, query_text, distilled_answer FROM verified_delegations WHERE lower(domain_tag) = ?",
                (tag_norm,),
            ).fetchall()
        if not rows:
            raise ValueError(f"No crystallized entries found for domain_tag={domain_or_tag!r}")

        md_lines = [f"# {display_name} (Crystallized Knowledge Pack)\n"]
        for idx, (row_id, q_txt, ans_txt) in enumerate(rows, start=1):
            # Prefer case-preserved rich query from indexed verified_del_<id> chunk so CamelCase
            # technical identifiers (e.g. MultiMeshInstance3D) compile into L1 .egm anchors.
            c_row = cur.execute(
                "SELECT content FROM chunks WHERE chunk_id = ?",
                (f"verified_del_{row_id}",),
            ).fetchone()
            rich_q = q_txt
            if c_row and isinstance(c_row[0], str) and c_row[0].startswith("質問: "):
                rich_q = c_row[0].splitlines()[0][len("質問: ") :].strip() or q_txt
            clean_q, _ = scrubber.scrub_text(rich_q)
            clean_a, _ = scrubber.scrub_text(ans_txt)
            md_lines.append(f"## Entry {idx}: {clean_q}\n\n{clean_a}\n")

        safe_slug = "all" if tag_norm in ("*", "all") else "".join(c if c.isalnum() or c in "_-" else "_" for c in tag_norm)
        with tempfile.TemporaryDirectory() as tmp:
            md_file = Path(tmp) / f"{safe_slug}_crystallized.md"
            md_file.write_text("\n".join(md_lines), encoding="utf-8")
            return compile_aimod_fast(
                input_paths=[md_file],
                out_mod_dir=out_mod_dir,
                mod_id=new_mod_id,
                display_name=display_name,
                override_mode="blend",
                keywords=[safe_slug],
            )

    def close(self) -> None:
        self._close_warm_handles()
        if self._overlay_db is not None:
            self._overlay_db.close()
            self._overlay_db = None

    def __enter__(self) -> "AimodLoader":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
