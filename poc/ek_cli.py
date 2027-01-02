"""engram-kernel-ai Unified CLI: .aimod Compiler, Interactive Modded Chat & Canary Benchmark.

Usage examples:
  # 1. Compile Markdown/Code folders into an .aimod package
  poc\\.venv\\Scripts\\python.exe poc\\ek_cli.py compile 00_vision 01_memory_engram --out self_docs.aimod

  # 2a. Run interactive (or single-shot --prompt) chat directly on Intel AI Boost NPU (zero HTTP server!)
  poc\\.venv\\Scripts\\python.exe poc\\ek_cli.py chat --ov-model poc\\.cache\\ov_models\\qwen3-1.7b-int4-ov --ov-device NPU --mod self_docs.aimod

  # 2b. Run interactive chat against any local OpenAI-compatible HTTP server
  poc\\.venv\\Scripts\\python.exe poc\\ek_cli.py chat --core-url http://127.0.0.1:8080/v1/chat/completions --mod self_docs.aimod

  # 3. Run live Canary Abstention + Mod-Swap + Delegation benchmark (NPU direct or HTTP)
  poc\\.venv\\Scripts\\python.exe poc\\ek_cli.py bench --ov-model poc\\.cache\\ov_models\\qwen3-1.7b-int4-ov --ov-device NPU
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import webbrowser
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

POC_ROOT = Path(__file__).resolve().parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import build_canary_aimod, generate_canary_sdk_items
from ek_core.aimod_loader import AimodLoader, ProfileConfig
from ek_core.ek_compile_fast import HashedCharNgramEncoder256, compile_aimod_fast
from ek_core.engine_hal import IEngineBackend, OpenVINOEngineBackend, QuantConfig
from poc_a_router.agent_matcher import AgentCapabilityCard, AgentCardMatcher, RoutingPolicyProfile
from poc_a_router.core_profiles import (
    OFFICIAL_CORE_PROFILES,
    VALID_CORE_PROFILES,
    detect_core_family_from_model_dir,
    detect_core_profile_from_model_dir,
    resolve_core_profile_model_dir,
)
from poc_a_router.ek_daemon import (
    RESTART_REQUESTED_EXIT_CODE,
    ResidentKernelRuntime,
    ResidentMicroDaemonServer,
)
from poc_a_router.ek_mcp_server import (
    DaemonHttpMcpBackend,
    EngramKernelMcpServer,
    InProcessMcpBackend,
)
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
from poc_a_router.host_fsm import ActionType, HostRouterFSM, LocalCoreInterface
from poc_a_router.openai_core_adapter import (
    DEFAULT_PERSONA_MODS,
    OpenAICompatibleCoreAdapter,
    OpenAIWorkerTransport,
    contains_prompt_echo,
    make_http_health_probe,
)

DEFAULT_OV_CACHE_DIR = str(POC_ROOT / ".cache" / "ov_cache")

PRESET_POLICIES: dict[str, RoutingPolicyProfile] = {
    "gaming": RoutingPolicyProfile(profile_name="gaming", max_delegation_tier=0),
    "dev_lan": RoutingPolicyProfile(profile_name="dev_lan", max_delegation_tier=2),
    "cloud_max": RoutingPolicyProfile(profile_name="cloud_max", max_delegation_tier=3),
}


def cmd_compile(args: argparse.Namespace) -> int:
    rep = compile_aimod_fast(
        input_paths=args.inputs,
        out_mod_dir=args.out,
        mod_id=args.mod_id,
        display_name=args.name,
        override_mode=args.override,
    )
    print(json.dumps(rep.__dict__, indent=2, ensure_ascii=False))
    return 0


def resolve_triage_head_settings(
    model_dir: str | Path | None,
    use_triage_head_mode: str | bool = "auto",
) -> dict[str, object]:
    """Detect `triage_head_manifest.json` / `triage_v2_manifest.json` and resolve use_triage_head + metadata."""
    manifest_info: dict[str, object] = {}
    manifest_found: str | None = None
    if model_dir is not None:
        mp = Path(model_dir).resolve()
        for fname in ("triage_head_manifest.json", "triage_v2_manifest.json"):
            cand = mp / fname
            if cand.is_file():
                manifest_found = fname
                try:
                    manifest_info = json.loads(cand.read_text(encoding="utf-8"))
                except Exception:
                    manifest_info = {}
                break
        if manifest_found is None:
            ov_cfg = mp / "openvino_config.json"
            if ov_cfg.is_file():
                try:
                    oc = json.loads(ov_cfg.read_text(encoding="utf-8"))
                    if oc.get("triage_trigger_token"):
                        manifest_found = "openvino_config.json"
                        manifest_info = oc
                except Exception:
                    pass

    if isinstance(use_triage_head_mode, bool):
        enabled = use_triage_head_mode
        mode_str = "true" if enabled else "false"
    else:
        mode_str = str(use_triage_head_mode or "auto").strip().lower()
        if mode_str == "true":
            enabled = True
        elif mode_str == "false":
            enabled = False
        else:
            mode_str = "auto"
            enabled = manifest_found is not None

    fusion_mode = manifest_info.get("fusion_mode")
    sensor_layer = manifest_info.get("sensor_layer") or manifest_info.get("chosen_sensor_layer")
    if (not fusion_mode or not sensor_layer) and model_dir is not None:
        mp = Path(model_dir).resolve()
        v2_p = mp / "triage_v2_manifest.json"
        if v2_p.is_file():
            try:
                v2_d = json.loads(v2_p.read_text(encoding="utf-8"))
                fusion_mode = fusion_mode or v2_d.get("fusion_mode")
                sensor_layer = sensor_layer or v2_d.get("chosen_sensor_layer") or v2_d.get("sensor_layer")
            except Exception:
                pass

    return {
        "mode": mode_str,
        "use_triage_head": bool(enabled),
        "manifest_found": manifest_found,
        "triage_fusion_mode": str(fusion_mode) if fusion_mode else None,
        "sensor_layer": str(sensor_layer) if sensor_layer else None,
    }


def _any_mod_has_lora_component(
    mod_paths: Sequence[str | Path] | None,
    shelf_dirs: Sequence[str | Path] | None = None,
) -> bool:
    candidates: list[Path] = [Path(mp) for mp in (mod_paths or ())]
    for sd in shelf_dirs or ():
        s_p = Path(sd)
        if s_p.is_dir():
            for child in s_p.iterdir():
                if child.is_dir() and child.name.endswith(".aimod"):
                    candidates.append(child)
    for mp in candidates:
        mf = mp / "manifest.json"
        if mf.is_file():
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
                if (data.get("components") or {}).get("sidecar_lora"):
                    return True
            except Exception:
                continue
    return False


def _create_core_and_backend(
    *,
    core_url: str,
    core_model: str = "default",
    api_key: str = "",
    ov_model: str | Path | None = None,
    core_profile: str | None = None,
    ov_device: str = "NPU",
    strict_device: bool = False,
    ov_cache_dir: str | Path | None = DEFAULT_OV_CACHE_DIR,
    ov_max_prompt_len: int = 2048,
    use_triage_head: str | bool = "auto",
    enable_lora_slots: str | bool = "auto",
    speculative_mode: str = "off",
    extra_ov_properties: dict[str, Any] | None = None,
    initial_mod_paths: Sequence[str | Path] = (),
    mod_shelf_dirs: Sequence[str | Path] = (),
    progress_cb: Callable[[str, str], None] | None = None,
) -> tuple[LocalCoreInterface, IEngineBackend | None]:
    """Build either a zero-HTTP DirectHALCoreAdapter (when ov_model/core_profile is set) or HTTP adapter."""
    if not ov_model and core_profile:
        ov_model = str(resolve_core_profile_model_dir(core_profile))

    if ov_model:
        from poc_a_router.core_profiles import (
            OFFICIAL_CORE_PROFILES,
            detect_core_profile_from_model_dir,
            get_core_profile_spec,
        )
        from poc_a_router.device_resolver import (
            filter_ov_config_for_device,
            resolve_device_for_profile,
            resolve_openvino_device,
        )

        eff_prof_name = str(core_profile or "").strip().lower() or detect_core_profile_from_model_dir(ov_model)
        eff_prof_spec = OFFICIAL_CORE_PROFILES.get(eff_prof_name)
        if eff_prof_spec is not None and eff_prof_spec.is_tier_m_or_above:
            prof_dev_res = resolve_device_for_profile(
                eff_prof_spec,
                ov_device,
                strict_device=bool(strict_device),
            )
            dev_res = prof_dev_res.to_device_resolution()
            max_ctx = (
                int(prof_dev_res.recommended_context_bucket)
                if int(ov_max_prompt_len) == 2048
                else int(ov_max_prompt_len)
            )
        else:
            dev_res = resolve_openvino_device(ov_device, strict_device=bool(strict_device))
            max_ctx = int(ov_max_prompt_len)
        dev = dev_res.resolved_device
        if dev_res.fallback_active and dev_res.fallback_reason:
            print(f"[ek_cli HAL] Device fallback active: {dev_res.fallback_reason}", file=sys.stderr)
        model_p = Path(ov_model).resolve()
        xml_p = model_p / "openvino_model.xml"
        if not xml_p.exists():
            raise FileNotFoundError(f"OpenVINO IR not found at '{xml_p}'")
        try:
            with xml_p.open("rb") as fh:
                fh.read(4)
        except PermissionError as exc:
            raise PermissionError(
                f"Cannot read '{xml_p}' (NTFS ACL denied; re-save or copyfile into workspace instead of Move-Item from %TEMP%)"
            ) from exc

        resolved_cache: Path | None = None
        if ov_cache_dir:
            base_cache = Path(ov_cache_dir).resolve()
            dev_slug = dev.lower().replace(".", "_")
            if base_cache.name == "ov_cache":
                candidate_exact = base_cache / f"llm_{dev_slug}_{model_p.name}_{max_ctx}"
                candidate_legacy = base_cache / f"llm_{dev_slug}"
                if candidate_exact.exists():
                    resolved_cache = candidate_exact
                elif max_ctx == 2048 and model_p.name == "qwen3-1.7b-int4-ov" and candidate_legacy.exists():
                    resolved_cache = candidate_legacy
                else:
                    resolved_cache = candidate_exact
            else:
                resolved_cache = base_cache

        triage_meta = resolve_triage_head_settings(model_p, use_triage_head)
        extra_npu_props: dict[str, Any] = {}
        if dev.upper().startswith("NPU") and bool(triage_meta["use_triage_head"]) and max_ctx >= 1024:
            extra_npu_props = {"PREFILL_HINT": "DYNAMIC", "NPUW_LLM_PREFILL_CHUNK_SIZE": 512}
            if resolved_cache is not None and not str(resolved_cache.name).endswith("_dyn512"):
                resolved_cache = resolved_cache.parent / f"{resolved_cache.name}_dyn512"

        if isinstance(enable_lora_slots, bool):
            want_lora = enable_lora_slots
        else:
            lmode = str(enable_lora_slots or "auto").strip().lower()
            if lmode == "true":
                want_lora = True
            elif lmode == "false":
                want_lora = False
            else:
                want_lora = _any_mod_has_lora_component(initial_mod_paths, mod_shelf_dirs)

        lora_bridge: Any | None = None
        if want_lora:
            from poc_b_socket.ov_lora_runtime import (
                OpenVINOLoRARuntimeBridge,
                detect_max_lora_layer_count,
            )

            ph_root = (Path(ov_cache_dir).resolve() / "lora_placeholders") if ov_cache_dir else None
            try:
                core_fam_hint = detect_core_family_from_model_dir(model_p)
                req_lora_layers = detect_max_lora_layer_count(
                    initial_mod_paths,
                    mod_shelf_dirs,
                    core_family=core_fam_hint,
                    device=dev,
                )
                lora_bridge = OpenVINOLoRARuntimeBridge(
                    model_dir=model_p,
                    device=dev,
                    placeholder_root=ph_root,
                    num_lora_layers=req_lora_layers,
                )
                extra_npu_props["adapters"] = lora_bridge.build_init_adapter_config()
                cache_suffix = lora_bridge.cache_dir_suffix()
                if resolved_cache is not None and not str(resolved_cache.name).endswith(cache_suffix):
                    resolved_cache = resolved_cache.parent / f"{resolved_cache.name}{cache_suffix}"
            except Exception as lora_init_exc:
                print(
                    f"[ek_cli HAL] LoRA bridge init degraded on {dev} ({type(lora_init_exc).__name__}: {lora_init_exc}); continuing with base pipeline",
                    file=sys.stderr,
                )
                lora_bridge = None

        from poc_b_socket.npu_speculative_turbo import (
            DEFAULT_DRAFT_MODEL_DIR,
            SpeculativeTurboController,
            normalize_speculative_mode,
        )

        norm_spec_mode = normalize_speculative_mode(speculative_mode)
        turbo_extra_props, pl_ready, draft_loaded = SpeculativeTurboController.build_pipeline_extra_properties(
            speculative_mode=norm_spec_mode,
            device=dev,
            draft_model_dir=DEFAULT_DRAFT_MODEL_DIR,
            draft_device="CPU",
        )
        extra_npu_props.update(turbo_extra_props)
        if extra_ov_properties:
            extra_npu_props.update(dict(extra_ov_properties))
        extra_npu_props = filter_ov_config_for_device(extra_npu_props, dev)
        turbo_ctrl = SpeculativeTurboController(
            mode=norm_spec_mode,
            device=dev,
            draft_model_dir=DEFAULT_DRAFT_MODEL_DIR,
            pipeline_prompt_lookup_ready=pl_ready,
            draft_model_loaded=draft_loaded,
        )

        backend = OpenVINOEngineBackend(device=dev, max_context_bucket=max_ctx)
        c_prof_hint = core_profile or detect_core_profile_from_model_dir(model_p)
        if progress_cb is not None:
            _spec_hint = OFFICIAL_CORE_PROFILES.get(c_prof_hint)
            layers_hint = (
                f"{_spec_hint.num_layers}L"
                if _spec_hint is not None
                else ("24L" if c_prof_hint == "ultra-slim" else "28L")
            )
            progress_cb("loading_core", f"Loading OpenVINO {dev} core ({c_prof_hint} / {layers_hint})...")
        qcfg = QuantConfig(
            device=dev,
            weight_precision="int4",
            max_context_bucket=max_ctx,
            cache_dir=resolved_cache,
            extra_properties=extra_npu_props,
        )
        try:
            st = backend.load_core(model_p, qcfg)
        except Exception as exc:
            has_adapters = "adapters" in extra_npu_props
            has_pl = "prompt_lookup" in extra_npu_props
            if has_adapters or has_pl:
                if lora_bridge is not None and has_adapters:
                    lora_bridge.mark_fallback(f"{type(exc).__name__}: {exc}")
                if has_pl:
                    try:
                        setattr(turbo_ctrl, "_pipeline_prompt_lookup_ready", False)
                    except Exception:
                        pass
                fallback_props = filter_ov_config_for_device(
                    {k: v for k, v in extra_npu_props.items() if k not in ("adapters", "prompt_lookup")},
                    dev,
                )
                fallback_cache = (
                    resolved_cache.parent / resolved_cache.name.replace("_lora2slot", "")
                    if resolved_cache is not None
                    else None
                )
                st = backend.load_core(
                    model_p,
                    QuantConfig(
                        device=dev,
                        weight_precision="int4",
                        max_context_bucket=max_ctx,
                        cache_dir=fallback_cache,
                        extra_properties=fallback_props,
                    ),
                )
            else:
                raise
        if not st.ok:
            backend.close()
            raise RuntimeError(f"Failed to load OpenVINO model '{model_p}' on {dev} [{st.code}]: {st.message}")
        adapter = DirectHALCoreAdapter(
            backend=backend,
            use_triage_head=bool(triage_meta["use_triage_head"]),
            lora_bridge=lora_bridge,
            turbo_controller=turbo_ctrl,
            device_info=dev_res.to_dict(),
        )
        if progress_cb is not None:
            progress_cb("warming_up", f"Warming up {dev} prefill cache ({c_prof_hint})...")
        warmup_ms = adapter.warmup_triage_prefill()
        c_fam = detect_core_family_from_model_dir(model_p)
        c_prof = core_profile or detect_core_profile_from_model_dir(model_p)
        print(
            f"[ek_cli HAL] {st.message} in {st.elapsed_ms:.1f} ms "
            f"(profile={c_prof}, family={c_fam}, max_bucket={max_ctx}, cache={resolved_cache}, "
            f"use_triage_head={triage_meta['use_triage_head']}, fusion={triage_meta['triage_fusion_mode']}, "
            f"sensor={triage_meta['sensor_layer']}, lora={lora_bridge.backend_mode_label if lora_bridge else 'off'}, "
            f"turbo={turbo_ctrl.mode}/{turbo_ctrl.get_status()['effective_mode']}, warmup={warmup_ms}ms)",
            file=sys.stderr,
        )
        setattr(adapter, "triage_fusion_mode", triage_meta["triage_fusion_mode"])
        setattr(adapter, "sensor_layer", triage_meta["sensor_layer"])
        return adapter, backend

    return (
        OpenAICompatibleCoreAdapter(
            endpoint_url=core_url,
            model_name=core_model,
            api_key=api_key,
        ),
        None,
    )


def _build_runtime_fsm(
    loader: AimodLoader,
    mod_ids: tuple[str, ...],
    profile_key: str,
    persona_id: str,
    core_adapter: LocalCoreInterface,
    extra_cards: list[AgentCapabilityCard],
    check_worker_health: bool = True,
    hal_backend: IEngineBackend | None = None,
) -> tuple[HostRouterFSM, RoutingPolicyProfile]:
    policy = PRESET_POLICIES.get(profile_key, PRESET_POLICIES["dev_lan"])
    hal_model_path = getattr(hal_backend, "_model_path", None) if hal_backend is not None else None
    active_family = detect_core_family_from_model_dir(hal_model_path) if hal_model_path else "EK-1.5B-v1"
    prof_cfg = ProfileConfig(
        profile_name=policy.profile_name,
        load_order=mod_ids,
        active_core_family=active_family,
        max_delegation_tier=policy.max_delegation_tier,
        active_persona_id=persona_id,
    )
    mount = loader.activate_profile(prof_cfg)
    if hal_backend is not None:
        hal_backend.mount_aimod_profile(mount)
    lora_bridge = getattr(core_adapter, "lora_bridge", None)
    if lora_bridge is not None and hasattr(lora_bridge, "sync_from_mount"):
        lora_bridge.sync_from_mount(mount)

    cards = list(extra_cards)
    for cf in mount.active_agent_card_files:
        cards.append(AgentCapabilityCard.from_json_file(cf))

    probe = make_http_health_probe(timeout_ms=350) if check_worker_health else None
    matcher = AgentCardMatcher(cards, health_probe=probe)
    fsm = HostRouterFSM(
        core=core_adapter,
        matcher=matcher,
        worker_transport=OpenAIWorkerTransport(),
        engram_blender=mount.engram_blender,
        readonly_l2_dbs=mount.readonly_dbs,
        overlay_crystallized_db=mount.overlay_db,
    )
    return fsm, policy


def cmd_chat(args: argparse.Namespace) -> int:
    enc = HashedCharNgramEncoder256()
    core_adapter, hal_backend = _create_core_and_backend(
        core_url=args.core_url,
        core_model=args.core_model,
        api_key=args.api_key,
        ov_model=args.ov_model,
        core_profile=getattr(args, "core_profile", None),
        ov_device=args.ov_device,
        ov_cache_dir=args.ov_cache_dir,
        ov_max_prompt_len=args.ov_max_prompt_len,
        use_triage_head=getattr(args, "use_triage_head", "auto"),
        enable_lora_slots=getattr(args, "enable_lora_slots", "auto"),
        speculative_mode=getattr(args, "speculative_mode", "off"),
        initial_mod_paths=args.mod or (),
    )
    try:
        extra_cards = [AgentCapabilityCard.from_json_file(p) for p in (args.worker_card or [])]
        if args.worker_url:
            extra_cards.append(
                AgentCapabilityCard.from_dict(
                    {
                        "agent_id": args.worker_model or "lan.heavy.worker",
                        "display_name": "CLI Configured External Worker",
                        "tier": args.worker_tier,
                        "endpoint": args.worker_url,
                        "privacy_level": "PUBLIC_SAFE" if args.worker_tier >= 3 else "PRIVATE_LAN",
                        "capabilities": {"domains": ["coding", "architecture", "math", "general"]},
                        "performance_profile": {"quality_tier": 4, "cost_per_1k_tokens_usd": 0.0},
                    }
                )
            )

        with AimodLoader(overlay_mod_dir=args.overlay) as loader:
            mod_ids_list: list[str] = []
            for m_dir in args.mod or []:
                reg = loader.register_mod(m_dir)
                mod_ids_list.append(reg.mod_id)
            mod_ids = tuple(mod_ids_list)

            cur_profile = args.profile
            cur_persona = args.persona
            fsm, policy = _build_runtime_fsm(
                loader,
                mod_ids,
                cur_profile,
                cur_persona,
                core_adapter,
                extra_cards,
                hal_backend=hal_backend,
            )

            def _execute_one(prompt_text: str) -> None:
                if hasattr(core_adapter, "active_tool_schemas"):
                    core_adapter.active_tool_schemas = loader.select_turn_tools(prompt_text, max_tools=3)
                q_vec = enc(prompt_text[:32], prompt_text)
                rep = fsm.run_turn(prompt_text, persona_id=cur_persona, policy=policy, query_vec_256=q_vec)
                print(
                    f"\n[{rep.final_action_taken.value} | steps={rep.fsm_steps} | L1={rep.l1_engram_hits} | "
                    f"L2={len(rep.l2_chunks_used)} | cache={rep.used_verified_l2_cache}]"
                )
                print(rep.final_user_text)
                if rep.direct_artifact:
                    print("\n--- [PASSTHROUGH ARTIFACT] ---")
                    print(rep.direct_artifact)

            if args.prompt:
                _execute_one(args.prompt)
                return 0

            engine_label = (
                f"HAL:{hal_backend.capabilities.device_name or args.ov_device}"
                if hal_backend is not None
                else f"HTTP:{args.core_url}"
            )
            print(
                f"=== engram-kernel-ai Interactive CLI (engine={engine_label}, "
                f"profile={cur_profile}, persona={cur_persona}, mods={len(mod_ids)}) ==="
            )
            print("Commands: /profile <gaming|dev_lan|cloud_max> | /persona <id> | /status | /quit")
            while True:
                try:
                    line = input("\nYou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not line:
                    continue
                if line in ("/quit", "/exit"):
                    break
                if line == "/status":
                    m = loader.active_mount
                    sw = f"{m.switch_elapsed_ms:.2f}ms" if m else "N/A"
                    print(
                        f"Engine={engine_label}, Profile={cur_profile} "
                        f"(tier_cap={policy.max_delegation_tier}, last_switch={sw}), "
                        f"Persona={cur_persona}, Mods={list(mod_ids)}, "
                        f"Personas={list(DEFAULT_PERSONA_MODS.keys())}"
                    )
                    continue
                if line.startswith("/profile "):
                    new_p = line.split(maxsplit=1)[1].strip()
                    if new_p not in PRESET_POLICIES:
                        print(f"Unknown profile {new_p!r}. Choose from {list(PRESET_POLICIES.keys())}")
                        continue
                    cur_profile = new_p
                    fsm, policy = _build_runtime_fsm(
                        loader,
                        mod_ids,
                        cur_profile,
                        cur_persona,
                        core_adapter,
                        extra_cards,
                        hal_backend=hal_backend,
                    )
                    sw_ms = loader.active_mount.switch_elapsed_ms if loader.active_mount else 0.0
                    print(f"Switched profile -> {cur_profile} in {sw_ms:.2f} ms")
                    continue
                if line.startswith("/persona "):
                    cur_persona = line.split(maxsplit=1)[1].strip()
                    print(f"Switched persona -> {cur_persona}")
                    continue

                _execute_one(line)
        return 0
    finally:
        if hal_backend is not None:
            hal_backend.close()


def run_live_canary_bench(
    core_url: str = "http://127.0.0.1:8080/v1/chat/completions",
    core_model: str = "default",
    worker_url: str | None = None,
    probe_count: int = 4,
    *,
    ov_model: str | Path | None = None,
    core_profile: str | None = None,
    ov_device: str = "NPU",
    ov_cache_dir: str | Path | None = DEFAULT_OV_CACHE_DIR,
    ov_max_prompt_len: int = 2048,
    use_triage_head: str | bool = "auto",
    core_adapter_override: LocalCoreInterface | None = None,
    hal_backend_override: IEngineBackend | None = None,
) -> dict:
    """Run live Canary Abstention -> Hot-Mount Recall -> Delegation & L2 Cache benchmark."""
    owns_backend = False
    if core_adapter_override is not None:
        core_adapter = core_adapter_override
        hal_backend = hal_backend_override
    else:
        core_adapter, hal_backend = _create_core_and_backend(
            core_url=core_url,
            core_model=core_model,
            ov_model=ov_model,
            core_profile=core_profile,
            ov_device=ov_device,
            ov_cache_dir=ov_cache_dir,
            ov_max_prompt_len=ov_max_prompt_len,
            use_triage_head=use_triage_head,
        )
        owns_backend = hal_backend is not None

    items = generate_canary_sdk_items(count=max(4, probe_count))[:probe_count]

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            build_canary_aimod(tmp_dir, count=max(4, probe_count))
            canary_mod_dir = tmp_dir / "canary_sdk.aimod"
            overlay_dir = tmp_dir / "99_user_crystallized.aimod"

            extra_cards: list[AgentCapabilityCard] = []
            if worker_url:
                extra_cards.append(
                    AgentCapabilityCard.from_dict(
                        {
                            "agent_id": "lan.bench.heavy_worker",
                            "display_name": "Benchmark Tier-2 Worker",
                            "tier": 2,
                            "endpoint": worker_url,
                            "privacy_level": "PRIVATE_LAN",
                            "capabilities": {"domains": ["coding", "architecture", "general"]},
                            "performance_profile": {"quality_tier": 4, "cost_per_1k_tokens_usd": 0.0},
                        }
                    )
                )

            with AimodLoader(overlay_mod_dir=overlay_dir) as loader:
                # Stage 1: Unmounted Abstention check (must NOT fabricate unseen error codes!)
                fsm_unmounted, pol_offline = _build_runtime_fsm(
                    loader,
                    (),
                    "gaming",
                    "ja_natural_default",
                    core_adapter,
                    [],
                    hal_backend=hal_backend,
                )
                abstention_ok = 0
                for it in items:
                    q = f"AetherFlux3D の `{it.symbol}` のエラーコードとアラインbytesを教えて。"
                    rep = fsm_unmounted.run_turn(q, policy=pol_offline)
                    if (it.error_code not in rep.final_user_text) and (not contains_prompt_echo(rep.final_user_text)):
                        abstention_ok += 1

                # Stage 2: Hot-mount canary_sdk.aimod (<5ms) & measure grounded recall!
                reg = loader.register_mod(canary_mod_dir)
                fsm_mounted, pol_mounted = _build_runtime_fsm(
                    loader,
                    (reg.mod_id,),
                    "gaming",
                    "ja_natural_default",
                    core_adapter,
                    [],
                    hal_backend=hal_backend,
                )
                hot_mount_ms = loader.active_mount.switch_elapsed_ms if loader.active_mount else 0.0

                mounted_hits = 0
                mounted_steps_total = 0
                for it in items:
                    q = f"AetherFlux3D の `{it.symbol}` の戻り値型・アラインbytes・エラーコードを教えて。"
                    rep = fsm_mounted.run_turn(q, policy=pol_mounted)
                    mounted_steps_total += rep.fsm_steps
                    if (
                        (not contains_prompt_echo(rep.final_user_text))
                        and (it.error_code in rep.final_user_text)
                        and (it.return_type in rep.final_user_text)
                    ):
                        mounted_hits += 1

                # Stage 3: Unmount leak check (must drop back to 0 recall of secret error codes)
                fsm_unmounted_after, _ = _build_runtime_fsm(
                    loader,
                    (),
                    "gaming",
                    "ja_natural_default",
                    core_adapter,
                    [],
                    hal_backend=hal_backend,
                )
                post_unmount_leaks = 0
                for it in items[:2]:
                    q = f"AetherFlux3D の `{it.symbol}` のエラーコードは？"
                    rep = fsm_unmounted_after.run_turn(q, policy=pol_offline)
                    if it.error_code in rep.final_user_text:
                        post_unmount_leaks += 1

                # Stage 4: Optional Tier-2 Delegation + Repeat L2 Cache Short-Circuit
                delegation_ok = None
                repeat_cache_ok = None
                if worker_url:
                    fsm_lan, pol_lan = _build_runtime_fsm(
                        loader,
                        (reg.mod_id,),
                        "dev_lan",
                        "concise_tech_ja",
                        core_adapter,
                        extra_cards,
                        hal_backend=hal_backend,
                    )
                    q_del = "DELEGATE_BENCH: Godot 4 C# 10000体 MultiMesh の GCゼロ更新アーキテクチャを設計して"
                    r1 = fsm_lan.run_turn(q_del, persona_id="concise_tech_ja", policy=pol_lan)
                    r2 = fsm_lan.run_turn(q_del, persona_id="concise_tech_ja", policy=pol_lan)
                    delegation_ok = (r1.delegated_worker_id == "lan.bench.heavy_worker") and r1.verified_and_cached
                    repeat_cache_ok = r2.used_verified_l2_cache is True

        return {
            "engine_mode": "openvino_direct_hal" if hal_backend is not None else "openai_http",
            "engine_device": (hal_backend.capabilities.device_name or str(ov_device).upper())
            if hal_backend is not None
            else "http",
            "probe_count": len(items),
            "unmounted_abstention_rate": abstention_ok / len(items),
            "hot_mount_switch_ms": round(hot_mount_ms, 3),
            "mounted_mod_purity_recall": mounted_hits / len(items),
            "mounted_avg_fsm_steps": round(mounted_steps_total / len(items), 2),
            "post_unmount_leak_rate": post_unmount_leaks / min(2, len(items)),
            "prompt_echo_blocks": getattr(core_adapter, "prompt_echo_blocks", 0),
            "delegation_verified": delegation_ok,
            "repeat_zero_network_cache_hit": repeat_cache_ok,
        }
    finally:
        if owns_backend and hal_backend is not None:
            hal_backend.close()


def cmd_bench(args: argparse.Namespace) -> int:
    suite = getattr(args, "suite", "canary")
    if suite == "ek-bench-v1.0":
        from bench import ek_bench_v100 as bench_v1

        if getattr(args, "self_check", False):
            summary = bench_v1.run_self_check()
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0 if summary.get("passed") else 1
        resolved_ov = args.ov_model or (
            str(resolve_core_profile_model_dir(args.core_profile)) if getattr(args, "core_profile", None) else None
        )
        summary = bench_v1.run_ek_bench_v100(
            mode=getattr(args, "mode", "live") if getattr(args, "mode", "all") in ("live", "self-check") else "live",
            npu_model_dir=Path(resolved_ov) if resolved_ov else None,
            results_dir=Path(args.results_dir) if getattr(args, "results_dir", None) else None,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if summary.get("passed") else 1

    if suite == "ek-bench-mini":
        from poc_b_socket import run_stage8_ek_bench_mini_250 as stage8

        if getattr(args, "self_check", False):
            return int(stage8.run_self_check())
        resolved_ov = args.ov_model or (
            str(resolve_core_profile_model_dir(args.core_profile)) if getattr(args, "core_profile", None) else None
        )
        model_dir = Path(resolved_ov) if resolved_ov else stage8.CHAMPION_MODEL_DIR
        cache_dir = Path(args.ov_cache_dir) if args.ov_cache_dir else stage8.DEFAULT_OV_CACHE_DIR
        results_dir = Path(args.results_dir) if getattr(args, "results_dir", None) else stage8.DEFAULT_RESULTS_DIR
        mode = getattr(args, "mode", "all")
        summary = stage8.run_stage8_suite(
            mode=mode,
            model_dir=model_dir,
            cache_dir=cache_dir,
            results_dir=results_dir,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    summary = run_live_canary_bench(
        core_url=args.core_url,
        core_model=args.core_model,
        worker_url=args.worker_url,
        probe_count=args.count,
        ov_model=args.ov_model,
        core_profile=getattr(args, "core_profile", None),
        ov_device=args.ov_device,
        ov_cache_dir=args.ov_cache_dir,
        ov_max_prompt_len=args.ov_max_prompt_len,
        use_triage_head=getattr(args, "use_triage_head", "auto"),
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def launch_cockpit_ui(ui_url: str) -> str:
    """Launch Engram Kernel Cockpit UI non-blockingly (Edge --app on Windows, else default browser)."""
    if sys.platform == "win32":
        edge_candidates = [
            shutil.which("msedge"),
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        ]
        for cand in edge_candidates:
            if cand and Path(cand).is_file():
                creation_flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
                )
                subprocess.Popen(
                    [str(cand), f"--app={ui_url}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creation_flags,
                )
                return f"edge_app:{cand}"
    webbrowser.open(ui_url, new=2)
    return "default_browser"


def apply_serve_config_file(
    args: argparse.Namespace,
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Merge JSON `--config-file` settings into `serve` args (explicit CLI flags always win)."""
    cfg_path_raw = getattr(args, "config_file", None)
    if not cfg_path_raw:
        return args

    cfg_path = Path(cfg_path_raw).resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Gateway config file not found: '{cfg_path}'")
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg_data, dict):
        raise ValueError(f"Gateway config file must contain a JSON object: '{cfg_path}'")

    raw_tokens = list(argv) if argv is not None else list(sys.argv[1:])
    explicit_flags: set[str] = set()
    for tok in raw_tokens:
        if tok.startswith("--"):
            explicit_flags.add(tok.split("=", 1)[0])

    def _is_explicit(*flags: str) -> bool:
        return any(f in explicit_flags for f in flags)

    scalar_map: list[tuple[str, str, tuple[str, ...]]] = [
        ("core_profile", "core_profile", ("--core-profile",)),
        ("ov_model", "ov_model", ("--ov-model", "--core-profile")),
        ("ov_device", "ov_device", ("--ov-device",)),
        ("strict_device", "strict_device", ("--strict-device",)),
        ("ov_cache_dir", "ov_cache_dir", ("--ov-cache-dir",)),
        ("ov_max_prompt_len", "ov_max_prompt_len", ("--ov-max-prompt-len",)),
        ("use_triage_head", "use_triage_head", ("--use-triage-head",)),
        ("enable_lora_slots", "enable_lora_slots", ("--enable-lora-slots",)),
        ("speculative_mode", "speculative_mode", ("--speculative-mode",)),
        ("host", "host", ("--host",)),
        ("port", "port", ("--port",)),
        ("overlay_dir", "overlay_dir", ("--overlay-dir", "--overlay")),
        ("upstream_url", "upstream_url", ("--upstream-url",)),
        ("upstream_model", "upstream_model", ("--upstream-model",)),
        ("upstream_tier", "upstream_tier", ("--upstream-tier",)),
        ("upstream_api_key", "upstream_api_key", ("--upstream-api-key",)),
        ("force_pii_scrub", "force_pii_scrub", ("--force-pii-scrub",)),
        ("direct_delegate", "direct_delegate", ("--direct-delegate", "--no-direct-delegate")),
        ("tools_triage_mode", "tools_triage_mode", ("--tools-triage-mode",)),
        ("max_auto_mods", "max_auto_mods", ("--max-auto-mods",)),
        ("auto_mod_ttl_sec", "auto_mod_ttl_sec", ("--auto-mod-ttl-sec",)),
        ("passthrough_char_threshold", "passthrough_char_threshold", ("--passthrough-char-threshold",)),
        ("profile", "profile", ("--profile",)),
        ("persona", "persona", ("--persona",)),
        ("game_safe", "game_safe", ("--game-safe",)),
        ("prefer_cpu_slim", "prefer_cpu_slim", ("--prefer-cpu-slim",)),
    ]
    for json_key, attr_name, flags in scalar_map:
        if json_key in cfg_data and cfg_data[json_key] is not None and not _is_explicit(*flags):
            setattr(args, attr_name, cfg_data[json_key])
            if json_key == "ov_device":
                setattr(args, "_ov_device_from_config", True)

    if "mod_shelf_dirs" in cfg_data and not _is_explicit("--mod-shelf"):
        shelf_val = cfg_data["mod_shelf_dirs"]
        if isinstance(shelf_val, list):
            args.mod_shelf = [str(p) for p in shelf_val if str(p).strip()]
        elif isinstance(shelf_val, str) and shelf_val.strip():
            args.mod_shelf = [shelf_val.strip()]

    if "mods" in cfg_data and not _is_explicit("--mod"):
        mods_val = cfg_data["mods"]
        if isinstance(mods_val, list):
            args.mod = [str(p) for p in mods_val if str(p).strip()]

    if "no_auto_recall" in cfg_data and not _is_explicit("--no-auto-recall"):
        args.no_auto_recall = bool(cfg_data["no_auto_recall"])

    return args


def resolve_serve_game_safe_args(
    args: argparse.Namespace,
    raw_argv: Sequence[str] | None = None,
    *,
    available_devices: Sequence[str] | None = None,
    device_names: dict[str, str] | None = None,
    cpu_count: int | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Apply `--game-safe` hardware resolution to `serve` args while honoring explicit `--ov-device`.

    - Explicit `--ov-device CPU|GPU|GPU.0|NPU` is always respected (never overwritten to `auto`).
    - Whenever the resolved device is `CPU` (explicit or fallback), `INFERENCE_NUM_THREADS` (4-6T)
      and `BelowNormal` priority remain enabled to protect game FPS.
    - If `ultra-slim` model weights are absent on disk and `--ov-model` was not explicitly provided,
      falls back gracefully to `balanced` instead of crashing.
    """
    from poc_a_router.device_resolver import resolve_game_safe_profile

    raw_argv_tokens = list(raw_argv if raw_argv is not None else (getattr(args, "_raw_argv", None) or ()))
    explicit_dev = (
        any(t.split("=", 1)[0] == "--ov-device" for t in raw_argv_tokens)
        or bool(getattr(args, "_ov_device_from_config", False))
        or (not raw_argv_tokens and str(getattr(args, "ov_device", "NPU")).strip().upper() != "NPU")
    )
    req_dev_for_gs = str(getattr(args, "ov_device", "auto")) if explicit_dev else "auto"
    gs_plan = resolve_game_safe_profile(
        requested_device=req_dev_for_gs,
        prefer_cpu_slim=bool(getattr(args, "prefer_cpu_slim", False)),
        strict_device=bool(getattr(args, "strict_device", False)),
        available_devices=available_devices,
        device_names=device_names,
        cpu_count=cpu_count,
    )
    args.ov_device = gs_plan.resolved_device
    game_safe_extra_props = dict(gs_plan.extra_ov_properties)

    explicit_ov_model = any(t.split("=", 1)[0] == "--ov-model" for t in raw_argv_tokens) or bool(
        getattr(args, "ov_model", None)
    )
    explicit_core_prof = any(t.split("=", 1)[0] == "--core-profile" for t in raw_argv_tokens) or bool(
        getattr(args, "core_profile", None)
    )
    if not explicit_ov_model:
        target_prof = str(getattr(args, "core_profile", None) or gs_plan.core_profile)
        cand_dir = resolve_core_profile_model_dir(target_prof)
        if (cand_dir / "openvino_model.xml").is_file():
            args.core_profile = target_prof
            args.ov_model = str(cand_dir)
        else:
            fb_dir = resolve_core_profile_model_dir("balanced")
            if (fb_dir / "openvino_model.xml").is_file():
                if explicit_core_prof and target_prof != "balanced":
                    print(
                        f"[ek_cli game-safe] Model for core_profile='{target_prof}' not downloaded; "
                        "falling back to 'balanced' (28L).",
                        file=sys.stderr,
                        flush=True,
                    )
                args.core_profile = "balanced"
                args.ov_model = str(fb_dir)
    return gs_plan, game_safe_extra_props


def cmd_serve(args: argparse.Namespace) -> int:
    """Launch the zero-dependency resident NPU/GPU OpenAI-compatible & Mod hot-swap micro-daemon.

    Binds the HTTP listener within < 0.2 s before loading the OpenVINO NPU pipeline on a
    background thread so Native GUI, System Tray, and Web `/ui` show live boot progress
    instead of `ERR_CONNECTION_REFUSED`.
    """
    apply_serve_config_file(args, getattr(args, "_raw_argv", None))
    game_safe_extra_props: dict[str, Any] = {}
    if getattr(args, "game_safe", False):
        from poc_a_router.device_resolver import apply_below_normal_process_priority

        gs_plan, game_safe_extra_props = resolve_serve_game_safe_args(
            args,
            getattr(args, "_raw_argv", None),
        )
        prio_applied = False
        if gs_plan.apply_below_normal_priority:
            prio_applied = apply_below_normal_process_priority()
        print(
            f"[ek_cli game-safe] device={gs_plan.resolved_device} ({gs_plan.device_full_name}) | "
            f"core_profile={getattr(args, 'core_profile', gs_plan.core_profile)} | "
            f"cpu_threads={gs_plan.inference_num_threads} | below_normal={prio_applied} | {gs_plan.reason}",
            flush=True,
        )
    if getattr(args, "core_profile", None) and not args.ov_model:
        args.ov_model = str(resolve_core_profile_model_dir(args.core_profile))
    shelf_dirs = list(getattr(args, "mod_shelf", None) or [])
    extra_cards = [AgentCapabilityCard.from_json_file(p) for p in (args.worker_card or [])]
    if args.worker_url:
        extra_cards.append(
            AgentCapabilityCard.from_dict(
                {
                    "agent_id": args.worker_model or "lan.heavy.worker",
                    "display_name": "CLI Configured External Worker",
                    "tier": args.worker_tier,
                    "endpoint": args.worker_url,
                    "privacy_level": "PUBLIC_SAFE" if args.worker_tier >= 3 else "PRIVATE_LAN",
                    "capabilities": {"domains": ["coding", "architecture", "math", "general"]},
                    "performance_profile": {"quality_tier": 4, "cost_per_1k_tokens_usd": 0.0},
                }
            )
        )

    no_auto_recall = bool(getattr(args, "no_auto_recall", False))
    auto_recall_flag: bool | None = False if no_auto_recall else (True if shelf_dirs else None)

    upstream_url = getattr(args, "upstream_url", None)
    upstream_model = str(getattr(args, "upstream_model", "upstream-default") or "upstream-default")
    upstream_tier = int(getattr(args, "upstream_tier", 3))
    upstream_api_key = str(getattr(args, "upstream_api_key", "") or "")
    force_pii_scrub = bool(getattr(args, "force_pii_scrub", False))
    passthrough_thr = int(getattr(args, "passthrough_char_threshold", 3200))
    direct_delegate = bool(getattr(args, "direct_delegate", False))
    tools_triage_mode = str(getattr(args, "tools_triage_mode", "strict_passthrough") or "strict_passthrough")
    overlay_path = getattr(args, "overlay_dir", None) or args.overlay

    resolved_profile = args.profile
    if resolved_profile is None:
        if upstream_url:
            resolved_profile = "cloud_max" if upstream_tier >= 3 else "dev_lan"
        else:
            resolved_profile = "gaming"

    model_label = Path(args.ov_model).name if args.ov_model else (args.core_model or "ek-1.5b-resident")
    resolved_core_prof = getattr(args, "core_profile", None) or (
        detect_core_profile_from_model_dir(args.ov_model) if args.ov_model else "custom"
    )
    resolved_core_fam = detect_core_family_from_model_dir(args.ov_model) if args.ov_model else "EK-1.5B-v1"

    def _direct_hal_core_factory(
        *,
        core_profile: str,
        ov_model: str | Path | None = None,
        ov_device: str = args.ov_device,
        strict_device: bool = bool(getattr(args, "strict_device", False)),
        ov_cache_dir: str | Path | None = args.ov_cache_dir,
        ov_max_prompt_len: int = args.ov_max_prompt_len,
        use_triage_head: str | bool = getattr(args, "use_triage_head", "auto"),
        enable_lora_slots: str | bool = getattr(args, "enable_lora_slots", "auto"),
        speculative_mode: str = getattr(args, "speculative_mode", "off"),
        initial_mod_paths: Sequence[str | Path] = (),
    ) -> tuple[LocalCoreInterface, IEngineBackend | None]:
        return _create_core_and_backend(
            core_url=args.core_url,
            core_model=args.core_model,
            api_key=args.api_key,
            ov_model=ov_model,
            core_profile=core_profile,
            ov_device=ov_device,
            strict_device=strict_device,
            ov_cache_dir=ov_cache_dir,
            ov_max_prompt_len=ov_max_prompt_len,
            use_triage_head=use_triage_head,
            enable_lora_slots=enable_lora_slots,
            speculative_mode=speculative_mode,
            initial_mod_paths=initial_mod_paths,
            mod_shelf_dirs=shelf_dirs,
        )

    _prof_spec_hint = OFFICIAL_CORE_PROFILES.get(resolved_core_prof)
    layers_hint = (
        f"{_prof_spec_hint.num_layers}L"
        if _prof_spec_hint is not None
        else ("24L" if resolved_core_prof == "ultra-slim" else "28L")
    )
    initial_detail = (
        f"Loading OpenVINO {args.ov_device} core ({resolved_core_prof} / {layers_hint})..."
        if args.ov_model
        else f"Connecting to core endpoint ({args.core_url})..."
    )

    def _bootstrap_runtime(progress_cb: Callable[[str, str], None]) -> ResidentKernelRuntime:
        core_adapter, hal_backend = _create_core_and_backend(
            core_url=args.core_url,
            core_model=args.core_model,
            api_key=args.api_key,
            ov_model=args.ov_model,
            core_profile=getattr(args, "core_profile", None),
            ov_device=args.ov_device,
            strict_device=bool(getattr(args, "strict_device", False)),
            ov_cache_dir=args.ov_cache_dir,
            ov_max_prompt_len=args.ov_max_prompt_len,
            use_triage_head=getattr(args, "use_triage_head", "auto"),
            enable_lora_slots=getattr(args, "enable_lora_slots", "auto"),
            speculative_mode=getattr(args, "speculative_mode", "off"),
            extra_ov_properties=game_safe_extra_props or None,
            initial_mod_paths=args.mod or (),
            mod_shelf_dirs=shelf_dirs,
            progress_cb=progress_cb,
        )
        rt = ResidentKernelRuntime(
            core_adapter=core_adapter,
            hal_backend=hal_backend,
            model_id=model_label,
            core_profile=resolved_core_prof,
            active_core_family=resolved_core_fam,
            overlay_mod_dir=overlay_path,
            initial_mod_paths=args.mod or (),
            initial_profile=resolved_profile,
            initial_persona=args.persona,
            extra_worker_cards=extra_cards,
            mod_shelf_dirs=shelf_dirs,
            max_auto_mods=int(getattr(args, "max_auto_mods", 3)),
            auto_mod_ttl_sec=float(getattr(args, "auto_mod_ttl_sec", 600.0)),
            auto_recall_enabled=auto_recall_flag,
            upstream_url=upstream_url,
            upstream_model=upstream_model,
            upstream_tier=upstream_tier,
            upstream_api_key=upstream_api_key,
            force_pii_scrub=force_pii_scrub,
            passthrough_char_threshold=passthrough_thr,
            direct_delegate=direct_delegate,
            tools_triage_mode=tools_triage_mode,
            core_factory=_direct_hal_core_factory if hal_backend is not None else None,
            gateway_config_path=getattr(args, "config_file", None),
            ov_device=args.ov_device,
            strict_device=bool(getattr(args, "strict_device", False)),
            device_info=getattr(core_adapter, "device_info", None),
            ov_cache_dir=args.ov_cache_dir,
            ov_max_prompt_len=args.ov_max_prompt_len,
            use_triage_head=getattr(args, "use_triage_head", "auto"),
            enable_lora_slots=getattr(args, "enable_lora_slots", "auto"),
            speculative_mode=getattr(args, "speculative_mode", "off"),
        )
        # Drop local references so live switch_core_profile() can release the initial NPU pipeline cleanly.
        del core_adapter, hal_backend
        st = rt.get_status()
        gw_cfg = st.get("gateway", {}).get("config", {})
        print(
            f"[ek_cli serve] Core ready "
            f"(device={st['device']}, profile={st['profile']}, persona={st['persona']}, "
            f"mods={st['mods']}, auto_recall={st['auto_recall_enabled']}, shelf_mods={st['shelf_mod_count']}, "
            f"direct_delegate={gw_cfg.get('direct_delegate', False)}, "
            f"tools_triage={gw_cfg.get('tools_triage_mode', 'strict_passthrough')})",
            flush=True,
        )
        return rt

    server = ResidentMicroDaemonServer(
        runtime=None,
        host=args.host,
        port=args.port,
        quiet=not getattr(args, "verbose", False),
        runtime_loader=_bootstrap_runtime,
        initial_core_profile=resolved_core_prof,
        initial_startup_detail=initial_detail,
        startup_nonce=getattr(args, "startup_nonce", None),
    )
    try:
        base_url = server.bind()
        ui_url = f"{base_url}/ui"
        print(
            f"[ek_cli serve] Resident micro-daemon listening on {base_url} (Cockpit UI: {ui_url}) "
            f"(status=starting, core_profile={resolved_core_prof}, device={args.ov_device})",
            flush=True,
        )
        if getattr(args, "open_ui", False):
            launcher = launch_cockpit_ui(ui_url)
            print(f"[ek_cli serve] Launched Cockpit UI ({launcher}) -> {ui_url}", flush=True)
        server.serve_forever()
        rt_final = server.runtime
        return RESTART_REQUESTED_EXIT_CODE if (rt_final is not None and rt_final.restart_requested) else 0
    except KeyboardInterrupt:
        print("\n[ek_cli serve] Shutting down resident micro-daemon...", file=sys.stderr)
        return 0
    finally:
        server.stop()
        rt_final = server.runtime
        if rt_final is not None:
            active_hal = rt_final.hal_backend
            rt_final.close()
            if active_hal is not None:
                active_hal.close()


def cmd_mcp(args: argparse.Namespace) -> int:
    """Run zero-dependency MCP JSON-RPC 2.0 stdio server (bridged to daemon or in-process HAL)."""
    hal_backend: IEngineBackend | None = None
    runtime: ResidentKernelRuntime | None = None
    try:
        if args.ov_model or getattr(args, "core_profile", None):
            mcp_core_prof = getattr(args, "core_profile", None)
            core_adapter, hal_backend = _create_core_and_backend(
                core_url=args.core_url,
                core_model=args.core_model,
                api_key=args.api_key,
                ov_model=args.ov_model,
                core_profile=mcp_core_prof,
                ov_device=args.ov_device,
                ov_cache_dir=args.ov_cache_dir,
                ov_max_prompt_len=args.ov_max_prompt_len,
            )
            eff_ov_path = (
                Path(args.ov_model)
                if args.ov_model
                else resolve_core_profile_model_dir(str(mcp_core_prof))
            )
            model_label = eff_ov_path.name
            runtime = ResidentKernelRuntime(
                core_adapter=core_adapter,
                hal_backend=hal_backend,
                model_id=model_label,
                core_profile=mcp_core_prof or detect_core_profile_from_model_dir(eff_ov_path),
                active_core_family=detect_core_family_from_model_dir(eff_ov_path),
                overlay_mod_dir=args.overlay,
                initial_mod_paths=args.mod or (),
                initial_profile=args.profile,
                initial_persona=args.persona,
            )
            backend = InProcessMcpBackend(runtime)
            print(
                f"[ek_cli mcp] In-process MCP stdio server ready (device={runtime.get_status()['device']})",
                file=sys.stderr,
                flush=True,
            )
        else:
            backend = DaemonHttpMcpBackend(
                daemon_url=args.daemon_url,
                timeout_sec=args.timeout_sec,
            )
            print(
                f"[ek_cli mcp] MCP stdio bridge ready -> {backend.base_url}",
                file=sys.stderr,
                flush=True,
            )

        server = EngramKernelMcpServer(backend)
        return int(server.serve_stdio())
    except KeyboardInterrupt:
        print("[ek_cli mcp] Interrupted.", file=sys.stderr)
        return 0
    finally:
        if runtime is not None:
            runtime.close()
        if hal_backend is not None:
            hal_backend.close()


def cmd_studio(args: argparse.Namespace) -> int:
    """Run the turnkey Stage-15 `.aimod` Mod Studio (`ek_cli.py studio build ...`)."""
    from scripts.mod_studio import run_studio_build_cli

    return int(run_studio_build_cli(args))


def cmd_lint_mod(args: argparse.Namespace) -> int:
    """Run the Stage-34 8-gate `.aimod` quarantine & quality linter (`ek_cli.py lint-mod`)."""
    from poc_a_router.aimod_linter import format_lint_report_text, lint_aimod

    report = lint_aimod(
        args.target,
        min_l2_recall=float(args.min_l2_recall),
        max_l2_probes=int(args.max_l2_probes),
        strict=bool(args.strict),
        target_lang=str(args.target_lang),
    )
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_lint_report_text(report))
    return 0 if report.get("passed") else 1


def cmd_studio_forge_knowledge(args: argparse.Namespace) -> int:
    """Forge a pure-data `knowledge` `.aimod` pack with AST/structural chunking & 8-gate lint."""
    from scripts.studio_v3_forge import forge_knowledge_pack

    topics: list[str] = list(args.topic or [])
    if args.topics_file:
        tf = Path(args.topics_file).resolve()
        raw_t = tf.read_text(encoding="utf-8").strip()
        if tf.suffix.lower() == ".json":
            parsed = json.loads(raw_t)
            topics.extend(str(x) for x in (parsed.get("topics", parsed) if isinstance(parsed, dict) else parsed))
        else:
            topics.extend(ln.strip() for ln in raw_t.splitlines() if ln.strip() and not ln.strip().startswith("#"))

    res = forge_knowledge_pack(
        mod_id=args.mod_id,
        display_name=args.name or args.mod_id,
        out_mod_dir=args.out,
        input_paths=list(args.inputs or []),
        topics=topics,
        keywords=list(args.keyword or []),
        override_mode=args.override,
        teacher_url=args.teacher_url or "",
        teacher_model=args.teacher_model or "default",
        teacher_api_key=os.environ.get("EK_TEACHER_API_KEY", ""),
        checkpoint_jsonl=args.checkpoint_jsonl,
        min_l2_recall=float(args.min_l2_recall),
        export_zip=bool(args.export_zip),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_studio_forge_roleplay(args: argparse.Namespace) -> int:
    """Forge a PersonaBridge 2.0 `roleplay_world` `.aimod` cartridge & verify 8 lint gates."""
    from scripts.studio_v3_forge import forge_roleplay_world_pack

    res = forge_roleplay_world_pack(
        mod_id=args.mod_id,
        display_name=args.name or args.mod_id,
        out_mod_dir=args.out,
        lore_paths=list(args.lore or []),
        characters_path=args.characters,
        world_spec_path=args.world_spec,
        override_mode=args.override,
        dialogue_bank_mode=args.dialogue_bank_mode,
        with_lora=bool(args.with_lora),
        lora_backend=args.lora_backend,
        include_tier_m=bool(args.include_tier_m),
        min_l2_recall=float(args.min_l2_recall),
        export_zip=bool(args.export_zip),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_studio_forge_roster(args: argparse.Namespace) -> int:
    """Forge a pure-data `model_roster` `.aimod` cartridge from JSON/CSV & verify 8 lint gates."""
    from scripts.studio_v3_forge import forge_model_roster_pack

    res = forge_model_roster_pack(
        mod_id=args.mod_id,
        out_mod_dir=args.out,
        workers_path=args.workers,
        version=args.version,
        override_mode=args.override,
        description=args.description,
        include_l2_summary=not bool(args.no_l2_summary),
        export_zip=bool(args.export_zip),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_studio_forge_persona(args: argparse.Namespace) -> int:
    """Forge a `persona_skill` `.aimod` via Mod Studio & enforce the 8-gate lint-mod quarantine."""
    from scripts.studio_v3_forge import forge_persona_skill_pack

    t_profs = [p.strip() for p in str(args.target_profiles or "").split(",") if p.strip()] or None
    res = forge_persona_skill_pack(
        recipe_path=args.recipe,
        out_mod_dir=args.out,
        backend=args.backend,
        expand_count=int(args.expand_count),
        train_steps=int(args.train_steps),
        include_tier_m=bool(args.include_tier_m),
        target_profiles=t_profs,
        install_shelf=bool(args.install_shelf),
        export_zip=bool(args.export_zip),
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_studio_promote(args: argparse.Namespace) -> int:
    """Promote selected topics from `99_user_crystallized.aimod` into a lint-verified standalone `.aimod`."""
    from poc_a_router.crystallized_promoter import (
        list_promotable_topics,
        promote_crystallized_to_aimod,
    )

    if args.list_topics:
        topics = list_promotable_topics(args.overlay)
        print(json.dumps({"status": "ok", "count": len(topics), "topics": topics}, indent=2, ensure_ascii=False))
        return 0
    if not args.out:
        raise ValueError("--out is required unless --list-topics is specified")
    res = promote_crystallized_to_aimod(
        args.overlay,
        topics=args.topics,
        out_mod_dir=args.out,
        mod_id=args.mod_id,
        display_name=args.name,
        override_mode=args.override,
        export_zip=bool(args.export_zip),
        skip_tainted_cjk=bool(args.skip_tainted_cjk),
        min_l2_recall=float(args.min_l2_recall),
        install_shelf_dir=args.install_shelf_dir,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_game_gui(args: argparse.Namespace) -> int:
    """Launch the beginner-friendly native `tkinter` Game Launcher GUI."""
    from poc_a_router.game_launcher_gui import run_game_gui_cli

    return int(run_game_gui_cli(args))


def _add_ov_hal_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--core-profile",
        choices=list(VALID_CORE_PROFILES),
        default=None,
        help="Official v0.3 NPU core profile: balanced (28L default) or ultra-slim (24L ~40 tok/s gaming)",
    )
    parser.add_argument(
        "--ov-model",
        default=None,
        help="Optional OpenVINO IR directory for zero-HTTP direct HAL execution on NPU/GPU/CPU (bypasses --core-url)",
    )
    parser.add_argument(
        "--enable-lora-slots",
        choices=["auto", "true", "false"],
        default="auto",
        help="Enable zero-recompile 2-slot OpenVINO GenAI LoRA runtime bridge (default: auto)",
    )
    parser.add_argument(
        "--ov-device",
        default="NPU",
        help="Target OpenVINO device when --ov-model is set (auto, NPU, GPU, CPU, GPU.0; default: NPU with auto-fallback unless --strict-device)",
    )
    parser.add_argument(
        "--strict-device",
        action="store_true",
        default=False,
        help="Fail immediately instead of falling back (NPU -> GPU -> CPU) when the requested OpenVINO device is unavailable",
    )
    parser.add_argument(
        "--ov-cache-dir",
        default=DEFAULT_OV_CACHE_DIR,
        help="Directory for compiled OpenVINO device blobs (CACHE_DIR)",
    )
    parser.add_argument(
        "--ov-max-prompt-len",
        type=int,
        default=2048,
        help="Static prompt bucket / max context length for NPU compilation (default: 2048)",
    )
    parser.add_argument(
        "--speculative-mode",
        choices=["off", "auto", "prompt_lookup", "draft_model"],
        default="off",
        help="Opt-in NPU Speculative Decoding Turbo Booster mode (default: off; auto selects fastest verified stable path)",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ek_cli", description="engram-kernel-ai Unified Prototype CLI")
    sub = p.add_subparsers(dest="subcmd", required=True)

    p_comp = sub.add_parser("compile", help="Compile Markdown/Code into an .aimod directory")
    p_comp.add_argument("inputs", nargs="+", help="Input directories or files")
    p_comp.add_argument("--out", required=True, help="Output .aimod directory")
    p_comp.add_argument("--mod-id", default="user.custom.pack")
    p_comp.add_argument("--name", default="Custom Knowledge Pack")
    p_comp.add_argument("--override", choices=["blend", "replace"], default="blend")
    p_comp.set_defaults(func=cmd_compile)

    p_chat = sub.add_parser("chat", help="Interactive or single-shot Modded Chat (OpenVINO NPU/GPU HAL or HTTP)")
    p_chat.add_argument("--core-url", default="http://127.0.0.1:8080/v1/chat/completions")
    p_chat.add_argument("--core-model", default="default")
    p_chat.add_argument("--api-key", default="")
    _add_ov_hal_args(p_chat)
    p_chat.add_argument("--mod", action="append", default=[], help="Path to .aimod directory (repeatable)")
    p_chat.add_argument("--overlay", default=None, help="Optional 99_user_crystallized.aimod directory")
    p_chat.add_argument("--worker-card", action="append", default=[], help="Path to agent_card.json")
    p_chat.add_argument("--worker-url", default=None, help="Quick Tier-2/3 worker endpoint URL")
    p_chat.add_argument("--worker-model", default="lan.heavy.worker")
    p_chat.add_argument("--worker-tier", type=int, default=2)
    p_chat.add_argument("--profile", choices=list(PRESET_POLICIES.keys()), default="dev_lan")
    p_chat.add_argument("--persona", default="ja_natural_default")
    p_chat.add_argument("--prompt", default=None, help="Single-shot prompt (non-interactive)")
    p_chat.set_defaults(func=cmd_chat)

    p_bench = sub.add_parser(
        "bench",
        help="Run live Canary, EK-Bench-Mini (250Q), or EK-Bench-v1.0 (400Q) benchmark (OpenVINO HAL or HTTP)",
    )
    p_bench.add_argument(
        "--suite",
        choices=["canary", "ek-bench-mini", "ek-bench-v1.0"],
        default="canary",
        help="Benchmark suite to run (default: canary; use ek-bench-mini or ek-bench-v1.0 for 400Q GA certification)",
    )
    p_bench.add_argument("--core-url", default="http://127.0.0.1:8080/v1/chat/completions")
    p_bench.add_argument("--core-model", default="default")
    _add_ov_hal_args(p_bench)
    p_bench.add_argument("--worker-url", default=None)
    p_bench.add_argument("--count", type=int, default=4)
    p_bench.add_argument(
        "--mode",
        choices=["track8a", "track8b", "all", "live", "self-check"],
        default="all",
        help="Execution mode for ek-bench-mini (track8a/track8b/all) or ek-bench-v1.0 (live/self-check)",
    )
    p_bench.add_argument(
        "--results-dir",
        default=None,
        help="Optional results output directory for --suite ek-bench-mini",
    )
    p_bench.add_argument(
        "--self-check",
        action="store_true",
        help="Run fast (<10s) CI self-check when --suite ek-bench-mini is selected",
    )
    p_bench.set_defaults(func=cmd_bench)

    p_serve = sub.add_parser(
        "serve",
        help="Run zero-dependency resident NPU/GPU OpenAI-compatible & <5ms Mod hot-swap HTTP micro-daemon",
    )
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host address (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=18080, help="Bind TCP port (default: 18080; avoids :8080)")
    p_serve.add_argument(
        "--startup-nonce",
        default=None,
        help="Optional launcher-issued ownership token echoed by /health and /v1/status",
    )
    p_serve.add_argument("--core-url", default="http://127.0.0.1:8080/v1/chat/completions")
    p_serve.add_argument("--core-model", default="default")
    p_serve.add_argument("--api-key", default="")
    _add_ov_hal_args(p_serve)
    p_serve.add_argument(
        "--use-triage-head",
        choices=["auto", "true", "false"],
        default="auto",
        help="0-Decode Triage Head mode: auto (detect triage_head_manifest.json / triage_v2_manifest.json), true, or false",
    )
    p_serve.add_argument("--mod", action="append", default=[], help="Initial .aimod directory to mount (repeatable)")
    p_serve.add_argument(
        "--mod-shelf",
        action="append",
        default=[],
        help="Optional ModShelf directory for on-demand .aimod auto-recall (repeatable; omit for Embedded Fixed Mode)",
    )
    p_serve.add_argument(
        "--max-auto-mods",
        type=int,
        default=3,
        help="Max concurrent Auto-Paged Mods before LRU eviction (default: 3)",
    )
    p_serve.add_argument(
        "--auto-mod-ttl-sec",
        type=float,
        default=600.0,
        help="Idle TTL in seconds before Auto-Paged Mods return to Shelf; 0 disables TTL (default: 600.0)",
    )
    p_serve.add_argument(
        "--no-auto-recall",
        action="store_true",
        help="Start in Embedded Fixed Mode (auto_recall_enabled=False) even when --mod-shelf is set",
    )
    p_serve.add_argument(
        "--open-ui",
        action="store_true",
        help="Open Engram Kernel Cockpit UI in Edge --app mode (Windows) or default browser after startup",
    )
    p_serve.add_argument("--overlay", default=None, help="Optional 99_user_crystallized.aimod directory")
    p_serve.add_argument(
        "--overlay-dir",
        default=None,
        help="Alias of --overlay: writable 99_user_crystallized.aimod directory for live crystallization",
    )
    p_serve.add_argument(
        "--upstream-url",
        default=None,
        help="Upstream OpenAI-compatible /v1/chat/completions URL for First-Line Triage Gateway mode",
    )
    p_serve.add_argument(
        "--upstream-model",
        default="upstream-default",
        help="Model ID forwarded to --upstream-url (default: upstream-default)",
    )
    p_serve.add_argument(
        "--upstream-tier",
        type=int,
        choices=[1, 2, 3],
        default=3,
        help="Trust tier for --upstream-url (1=Same-PC, 2=LAN, 3=Cloud with PII scrub; default: 3)",
    )
    p_serve.add_argument(
        "--config-file",
        default=None,
        help="Optional JSON config file for gateway parameters (explicit CLI flags override file values)",
    )
    p_serve.add_argument(
        "--direct-delegate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip 3rd-pass NPU persona re-voicing on DELEGATED_UPSTREAM for lossless fast developer responses",
    )
    p_serve.add_argument(
        "--tools-triage-mode",
        choices=["strict_passthrough", "qa_intercept"],
        default="strict_passthrough",
        help="Tool-request triage policy: strict_passthrough (default) or qa_intercept (for always-tools agents)",
    )
    p_serve.add_argument(
        "--upstream-api-key",
        default="",
        help="Optional Bearer API key for --upstream-url",
    )
    p_serve.add_argument(
        "--force-pii-scrub",
        action="store_true",
        help="Force bidirectional Tier3PIIScrubber even when --upstream-tier is 1 or 2",
    )
    p_serve.add_argument(
        "--passthrough-char-threshold",
        type=int,
        default=3200,
        help="Total message character threshold for PASSTHROUGH_COMPLEX guard (default: 3200)",
    )
    p_serve.add_argument(
        "--profile",
        choices=list(PRESET_POLICIES.keys()),
        default=None,
        help="Routing policy profile (defaults to gaming, or dev_lan/cloud_max when --upstream-url is set)",
    )
    p_serve.add_argument("--persona", default="ja_natural_default")
    p_serve.add_argument("--worker-url", default=None, help="Optional Tier-2/3 worker endpoint URL")
    p_serve.add_argument("--worker-model", default="lan.heavy.worker")
    p_serve.add_argument("--worker-tier", type=int, default=2)
    p_serve.add_argument("--worker-card", action="append", default=[], help="Path to agent_card.json (repeatable)")
    p_serve.add_argument(
        "--game-safe",
        action="store_true",
        default=False,
        help="Enable game-coexistence hardware profile (NPU 28L -> Intel GPU 28L -> CPU 28L balanced + 4-6 threads + BelowNormal)",
    )
    p_serve.add_argument(
        "--prefer-cpu-slim",
        action="store_true",
        default=False,
        help="When --game-safe is set and NPU is absent, prefer CPU 24L ultra-slim (4-6 threads, BelowNormal) for low-RAM PCs or to free Intel iGPU",
    )
    p_serve.add_argument("--verbose", action="store_true", help="Log HTTP access lines to stderr")
    p_serve.set_defaults(func=cmd_serve)

    p_mcp = sub.add_parser(
        "mcp",
        help="Run zero-dependency MCP JSON-RPC 2.0 stdio server (bridge to resident daemon or in-process NPU)",
    )
    p_mcp.add_argument(
        "--daemon-url",
        default="http://127.0.0.1:18080",
        help="Resident micro-daemon base URL to bridge (default: http://127.0.0.1:18080)",
    )
    p_mcp.add_argument(
        "--timeout-sec",
        type=float,
        default=180.0,
        help="HTTP timeout in seconds when bridging to the resident daemon (default: 180.0)",
    )
    p_mcp.add_argument("--core-url", default="http://127.0.0.1:8080/v1/chat/completions")
    p_mcp.add_argument("--core-model", default="default")
    p_mcp.add_argument("--api-key", default="")
    _add_ov_hal_args(p_mcp)
    p_mcp.add_argument("--mod", action="append", default=[], help="Initial .aimod directory for in-process --ov-model mode")
    p_mcp.add_argument("--overlay", default=None, help="Optional 99_user_crystallized.aimod directory")
    p_mcp.add_argument("--profile", choices=list(PRESET_POLICIES.keys()), default="gaming")
    p_mcp.add_argument("--persona", default="ja_natural_default")
    p_mcp.set_defaults(func=cmd_mcp)

    p_studio = sub.add_parser(
        "studio",
        help="Turnkey .aimod Mod Studio (Sidecar LoRA r=16 + Control Vector + Knowledge .egm/.db Packager)",
    )
    studio_sub = p_studio.add_subparsers(dest="studio_cmd", required=True)
    p_sbuild = studio_sub.add_parser(
        "build",
        help="Forge a pure-data dual-core (28L + 24L) .aimod cartridge from a JSON recipe",
    )
    p_sbuild.add_argument("--recipe", required=True, help="Path to JSON Mod Studio recipe")
    p_sbuild.add_argument("--out", required=True, help="Output .aimod directory path")
    p_sbuild.add_argument(
        "--backend",
        choices=["b70-ssh", "local-xpu", "cpu-fast"],
        default="b70-ssh",
        help="Training backend (default: b70-ssh on Desktop Arc Pro B70; cpu-fast for offline deterministic tests)",
    )
    p_sbuild.add_argument(
        "--expand-count",
        type=int,
        default=180,
        help="Target dataset pair count via Desktop :8080 zero-leak expansion (0 to use seed examples only)",
    )
    p_sbuild.add_argument(
        "--train-steps",
        type=int,
        default=320,
        help="Sidecar LoRA training steps (default: 320)",
    )
    p_sbuild.add_argument(
        "--include-tier-m",
        action="store_true",
        help="Also forge opt-in Tier-M adapters (qwen3-4b, qwen3-8b) alongside Dual-Core Tier-S",
    )
    p_sbuild.add_argument(
        "--target-profiles",
        default=None,
        help="Comma-separated core profiles to forge (e.g. balanced,ultra-slim,tier-m-4b)",
    )
    p_sbuild.add_argument(
        "--install-shelf",
        action="store_true",
        help="Copy verified pure-data .aimod cartridge into runtime/mods_shelf/ after build",
    )
    p_sbuild.add_argument("--force", action="store_true", help="Force re-synthesis and retraining even if cached")
    p_sbuild.set_defaults(func=cmd_studio)

    p_sfk = studio_sub.add_parser(
        "forge-knowledge",
        help="Studio v3: Forge a pure-data knowledge .aimod from Markdown/text/code (AST-aware) or topics + 8-gate lint",
    )
    p_sfk.add_argument("inputs", nargs="*", help="Input files or directories (.md, .txt, .py, .ts, .cs, .json)")
    p_sfk.add_argument("--out", required=True, help="Output .aimod directory path")
    p_sfk.add_argument("--mod-id", required=True, help="Unique cartridge mod_id")
    p_sfk.add_argument("--name", default=None, help="Human-readable display name")
    p_sfk.add_argument("--override", choices=["blend", "replace"], default="blend")
    p_sfk.add_argument("--keyword", action="append", default=[], help="Activation keyword (repeatable)")
    p_sfk.add_argument("--topic", action="append", default=[], help="Topic string for teacher/offline distillation")
    p_sfk.add_argument("--topics-file", default=None, help="Path to JSON or newline-delimited topics file")
    p_sfk.add_argument("--teacher-url", default="", help="Optional OpenAI-compatible /v1 teacher server URL")
    p_sfk.add_argument("--teacher-model", default="default", help="Teacher model name when --teacher-url is set")
    p_sfk.add_argument("--checkpoint-jsonl", default=None, help="Atomic JSONL checkpoint path for resumable topic forging")
    p_sfk.add_argument("--min-l2-recall", type=float, default=0.90, help="Gate-7 L2 self-recall threshold (default: 0.90)")
    p_sfk.add_argument("--export-zip", action="store_true", help="Also emit a redistributable .aimod.zip archive")
    p_sfk.set_defaults(func=cmd_studio_forge_knowledge)

    p_sfrp = studio_sub.add_parser(
        "forge-roleplay",
        help="Studio v3: Turnkey forge a PersonaBridge 2.0 roleplay_world .aimod from lore + characters CSV/JSON + 8-gate lint",
    )
    p_sfrp.add_argument("--lore", action="append", default=[], help="World lore Markdown/text file or dir (repeatable)")
    p_sfrp.add_argument("--characters", required=True, help="Character definition sheet (.csv or .json)")
    p_sfrp.add_argument("--world-spec", default=None, help="Optional world_spec JSON (keywords, story_locks, stat_patterns)")
    p_sfrp.add_argument("--out", required=True, help="Output .aimod directory path")
    p_sfrp.add_argument("--mod-id", required=True, help="Unique cartridge mod_id")
    p_sfrp.add_argument("--name", default=None, help="Human-readable world display name")
    p_sfrp.add_argument("--override", choices=["blend", "replace"], default="blend")
    p_sfrp.add_argument(
        "--dialogue-bank-mode",
        choices=["auto", "hybrid_bank_first", "anchor_only", "off"],
        default="auto",
    )
    p_sfrp.add_argument("--with-lora", action="store_true", help="Also attach Dual-Core/multi-tier Sidecar LoRA adapters")
    p_sfrp.add_argument("--lora-backend", choices=["cpu-fast", "local-xpu", "b70-ssh"], default="cpu-fast")
    p_sfrp.add_argument("--include-tier-m", action="store_true", help="Include Tier-M LoRA families when --with-lora is set")
    p_sfrp.add_argument("--min-l2-recall", type=float, default=0.90)
    p_sfrp.add_argument("--export-zip", action="store_true", help="Also emit a redistributable .aimod.zip archive")
    p_sfrp.set_defaults(func=cmd_studio_forge_roleplay)

    p_sfros = studio_sub.add_parser(
        "forge-roster",
        help="Studio v3: Forge a pure-data model_roster .aimod from worker JSON/CSV + 8-gate lint",
    )
    p_sfros.add_argument("--workers", required=True, help="Worker roster definition file (.json or .csv)")
    p_sfros.add_argument("--out", required=True, help="Output .aimod directory path")
    p_sfros.add_argument("--mod-id", default="user.roster.default", help="Unique cartridge mod_id")
    p_sfros.add_argument("--version", default="1.0.0")
    p_sfros.add_argument("--override", choices=["blend", "replace"], default="replace")
    p_sfros.add_argument("--description", default="Pure-data model roster cartridge defining delegable specialist workers.")
    p_sfros.add_argument("--no-l2-summary", action="store_true", help="Skip generating l2_hybrid.sqlite summary DB")
    p_sfros.add_argument("--export-zip", action="store_true", help="Also emit a redistributable .aimod.zip archive")
    p_sfros.set_defaults(func=cmd_studio_forge_roster)

    p_sfper = studio_sub.add_parser(
        "forge-persona",
        help="Studio v3: Forge a Dual-Core/multi-tier persona_skill .aimod from recipe + atomic 8-gate lint",
    )
    p_sfper.add_argument("--recipe", required=True, help="Path to JSON Mod Studio recipe")
    p_sfper.add_argument("--out", required=True, help="Output .aimod directory path")
    p_sfper.add_argument("--backend", choices=["b70-ssh", "local-xpu", "cpu-fast"], default="cpu-fast")
    p_sfper.add_argument("--expand-count", type=int, default=0)
    p_sfper.add_argument("--train-steps", type=int, default=320)
    p_sfper.add_argument("--include-tier-m", action="store_true")
    p_sfper.add_argument("--target-profiles", default=None)
    p_sfper.add_argument("--install-shelf", action="store_true")
    p_sfper.add_argument("--export-zip", action="store_true")
    p_sfper.set_defaults(func=cmd_studio_forge_persona)

    p_sprom = studio_sub.add_parser(
        "promote",
        help="Studio v3: Promote crystallized topics from 99_user_crystallized.aimod into a standalone lint-verified .aimod",
    )
    p_sprom.add_argument("--overlay", default="runtime/99_user_crystallized.aimod", help="Path to 99_user_crystallized.aimod or verified.db")
    p_sprom.add_argument("--list-topics", action="store_true", help="List all promotable crystallized topics and exit")
    p_sprom.add_argument("--topics", default="*", help="Comma-separated topic slugs or '*' for all")
    p_sprom.add_argument("--out", default=None, help="Output standalone .aimod directory path")
    p_sprom.add_argument("--mod-id", default=None, help="Optional custom mod_id")
    p_sprom.add_argument("--name", default=None, help="Optional display_name")
    p_sprom.add_argument("--override", choices=["blend", "replace"], default="blend")
    p_sprom.add_argument("--export-zip", action="store_true", help="Also emit a redistributable .aimod.zip archive")
    p_sprom.add_argument("--skip-tainted-cjk", action="store_true", help="Skip entries containing Simplified-CN instead of aborting")
    p_sprom.add_argument("--min-l2-recall", type=float, default=0.90)
    p_sprom.add_argument("--install-shelf-dir", default=None, help="Optional ModShelf directory to install the promoted cartridge")
    p_sprom.set_defaults(func=cmd_studio_promote)

    p_lint = sub.add_parser(
        "lint-mod",
        help="Stage-34: Run the 8-gate deterministic quarantine & quality linter on an .aimod directory or .aimod.zip",
    )
    p_lint.add_argument("target", help="Path to .aimod directory or .aimod.zip archive")
    p_lint.add_argument("--json", action="store_true", help="Emit structured JSON report including SHA-256 signing manifest")
    p_lint.add_argument("--strict", action="store_true", help="Treat warnings as failures")
    p_lint.add_argument("--min-l2-recall", type=float, default=0.90, help="Minimum Gate-7 L2 self-recall threshold (default: 0.90)")
    p_lint.add_argument("--max-l2-probes", type=int, default=32, help="Maximum chunks sampled for Gate-7 self-probe (default: 32)")
    p_lint.add_argument("--target-lang", default="ja", help="Target language for Gate-5 CJK purity audit (default: ja)")
    p_lint.set_defaults(func=cmd_lint_mod)

    p_gui = sub.add_parser(
        "game-gui",
        help="Launch the beginner-friendly native tkinter Game Launcher GUI (manual NPU/GPU/CPU switcher & speed test)",
    )
    p_gui.add_argument("--host", default="127.0.0.1", help="Bind host address (default: 127.0.0.1)")
    p_gui.add_argument("--port", type=int, default=18088, help="Bind TCP port (default: 18088; isolated from generic :18080)")
    p_gui.add_argument("--mod", action="append", default=[], help="Initial .aimod directory to mount (repeatable)")
    p_gui.add_argument(
        "--mod-shelf",
        action="append",
        default=[],
        help="Optional ModShelf directory for on-demand .aimod discovery (repeatable)",
    )
    p_gui.add_argument(
        "--prefs-file",
        default=None,
        help="Optional JSON preferences file path (default: runtime/game_launcher_prefs.json)",
    )
    p_gui.add_argument(
        "--no-autostart",
        action="store_true",
        default=False,
        help="Do not automatically start the child server when opening the GUI",
    )
    p_gui.add_argument(
        "--self-check",
        action="store_true",
        default=False,
        help="Initialize high-DPI tkinter widgets headless, validate layout/zero-PII, and exit cleanly",
    )
    p_gui.set_defaults(func=cmd_game_gui)

    return p


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_parser()
    raw_argv = list(argv) if argv is not None else list(sys.argv[1:])
    args = parser.parse_args(raw_argv)
    setattr(args, "_raw_argv", raw_argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
