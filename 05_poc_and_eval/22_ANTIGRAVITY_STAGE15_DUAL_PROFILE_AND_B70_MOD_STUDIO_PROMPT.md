# Stage-15 (v0.3 Finale): Official Dual-Core NPU Profile System (`balanced` & `ultra-slim`) + Desktop `Arc Pro B70` `.aimod` Mod Studio (`Sidecar LoRA r=16`, `Control Vector`, Knowledge Packager) & Zero-Recompile Silicon Certification

## 0. Background & Mission

With Stage-14F (`commit c741e78`, all 26/26 suites / 121 checks PASS), `engram-kernel-ai v0.3` core surgery is complete and empirically resolved into **two complementary 48 TOPS `Intel(R) AI Boost` NPU core profiles**:
1. **`balanced` (Default `:18080` Universal Standard Core — `core_family: "qwen3-1.7b-52k"`)**:
   - `poc/.cache/ov_models/qwen3-1.7b-52k-triage-v2-int4-ov` (`28L / FFN=6144 / 1.516B`, `52,224` vocab `0%` Simplified-CN, `shared_embed_2064` `0-Decode Triage`, `DYNAMIC chunk=512` `1.51 s` NPU load, `layer_18` `12/12` Cloud-Friction sensor, `is_grounded_conceptual_symbol` `SLOT_SIZE` fix, and `100%` mental arithmetic `12×13=156` & `19×6=114`).
2. **`ultra-slim` (3D-Game Coexistence High-Speed Core — `core_family: "ek-1.16b-52k"`)**:
   - `poc/.cache/ov_models/ek-1.16b-52k-v3-triage-v2-int4-ov` (`24L / FFN=5120 / 1.164B`, `100% homogeneous INT4_SYM g=64`, **`39.44 tok/s`**, **`299.56 ms` `decide()`**, **`1,702–1,741 MB` Warm Working Set [`-226 to -265 MB` RAM saved]**, `Canary-12 = 100%`, `Axis-1 = 100%`, `Axis-2 = 90–100%`, `Hybrid 12Q = 12/12`). *(Important: Always bind `ultra-slim` to the clean verified `ek-1.16b-52k-v3-triage-v2-int4-ov` directory, NOT the exploratory Exp-5 `v4` directory.)*

Now we enter **Stage-15 — the culmination of the v0.3 Master Plan**:
1. Expose first-class **`balanced` / `ultra-slim` NPU Core Profile switching** across CLI, gateway config, and Cockpit UI while automatically wiring `ProfileConfig.active_core_family` (`"qwen3-1.7b-52k"` vs `"ek-1.16b-52k"`) into `AimodLoader`'s built-in `adapters/<core_family>/` multi-tier resolver (`0 B` diff in `poc/ek_core/`).
2. Bridge **OpenVINO GenAI (`openvino_genai==2026.5.1`) native `Adapter` & `AdapterConfig` (`MODE_STATIC_RANK` / `MODE_STATIC` / `MODE_AUTO`)** + Phase-Gated `alpha = 0.0` (`0-ULP` Triage/JSON isolation) into the runtime generation path (`poc/poc_a_router/` & `poc/poc_b_socket/`), empirically auditing live `NPU40XX` (`Intel(R) AI Boost`) and `GPU` (`Intel Arc 140V`) zero-recompile adapter hot-swapping.
3. Build the turnkey **`.aimod` Mod Studio (`ek_cli.py studio` + `poc/scripts/mod_studio.py` + `notebooks/Stage15_Aimod_Mod_Studio_Colab.ipynb`)** powered by **Desktop `Intel Arc Pro B70` (`31.16 GB GDDR6`)**, and forge + certify **3 real, dual-core (`28L` + `24L`) pure-data `.aimod` cartridges** (`persona_tactical_navigator.aimod`, `persona_warm_partner.aimod`, and `skill_structured_analyst.aimod`) demonstrating *"One Cartridge, Any Engine Tier"* in `< 5 ms` hot-swap on real silicon!

## 1. Non-Negotiable Hard Invariants

1. **Layer-0 (`poc/ek_core/`) 0-Byte Diff & Pure-Data Security**:
   - `git diff -- poc/ek_core/` MUST remain **0 bytes**. Note that `AimodLoader` (`poc/ek_core/aimod_loader.py` lines `174–253`) and `engine_hal.py` (`lines 227–271`) **already** natively support `adapters/<family_slug>/<filename>`, `components.sidecar_lora` (`slot_role: "base_lang" | "domain"`, `default_alpha`), `components.persona_cvec` (`weight`), and `verify_pure_data_safety()`!
   - Add **0** extra dependencies to `poc\.venv`.
   - Every forged `.aimod` MUST pass `AimodLoader.verify_pure_data_safety()` (`0` `.py`/`.dll`/`.so`/`.exe`/`.pkl` files; pure `.safetensors`, `.egm`, `.db`, `.json`, `.vec` only!).
   - All `75/75` Stage-8 `.aimod` benchmark files MUST remain SHA-256 identical.
2. **Operational, Desktop `:8080` & Privacy Invariants**:
   - Default `runtime/gateway_config.json` on `:18080` MUST remain set to `balanced` (`qwen3-1.7b-52k-triage-v2-int4-ov`, `use_triage_head: "auto"`).
   - Never run blanket `taskkill /IM python.exe`.
   - Zero browser popups (`BROWSER=none`, `enable_drivemount=False`), `0` active Colab sessions.
   - Whenever Desktop `Arc Pro B70` pauses `:8080` for XPU LoRA training, wrap execution in a mandatory `finally:` block that detached-restarts `START-HERE59.bat` via `Win32_Process.Create` and polls `http://127.0.0.1:8080/health` until `HTTP 200 OK` (`{"loaded": true, "status": "ok"}`).
   - **0** private LAN IPs (`192.168.*`, `10.*`, `172.16-31.*`) or OS usernames in any repo file, JSON recipe, `.aimod` manifest/DB, notebook, or Markdown report (`PRIVATE_IP_RE` scan == `0` hits).

## 2. Step-by-Step Implementation & Execution Plan

### Track 15-1: Official Dual-Core NPU Profile System (`balanced` vs `ultra-slim`)
1. **Core Profile Registry (`poc/scripts/promote_gateway_model.py` & `poc/ek_cli.py`)**:
   - Define the two official v0.3 NPU core profiles:
     - `balanced`: `qwen3-1.7b-52k-triage-v2-int4-ov` (`core_family = "qwen3-1.7b-52k"`, 28L, 1.516B, universal default `:18080`).
     - `ultra-slim`: `ek-1.16b-52k-v3-triage-v2-int4-ov` (`core_family = "ek-1.16b-52k"`, 24L, 1.164B, ~40 tok/s, ~1.70 GB WS for heavy 3D-game coexistence).
   - Add `--core-profile {balanced,ultra-slim}` to `ek_cli.py serve`, `ek_cli.py chat`, `ek_cli.py bench`, and `promote_gateway_model.py --set-profile {balanced,ultra-slim}` (saving a backup before writing `runtime/gateway_config.json`, and keeping `balanced` as the committed/active `:18080` default at the end of the run).
   - Auto-detect `active_core_family` (`"qwen3-1.7b-52k"` for 28L 52K models vs `"ek-1.16b-52k"` for 24L 1.16B 52K models, or `"ek-1.0b-52k"` for 22L) in `ek_daemon.py` / `hal_core_adapter.py` and pass it into `ProfileConfig(active_core_family=...)` so `AimodLoader` automatically resolves `adapters/<core_family>/` from mounted `.aimod` cartridges!
   - Expose `core_profile` and `active_core_family` + active `lora_slots` / `persona_cvec` telemetry in `GET /health` and `Engram Kernel Cockpit` (`ui_cockpit.html`).

### Track 15-2: OpenVINO GenAI Zero-Recompile LoRA Runtime Bridge & Phase-Gated `0-ULP` Triage Isolation
1. **Silicon Probe & Runtime Bridge (`poc/poc_b_socket/ov_lora_runtime.py` + `poc/poc_a_router/hal_core_adapter.py` / `ek_daemon.py`, `0 B` `ek_core` diff)**:
   - `openvino_genai==2026.5.1` in `poc\.venv` exposes `ov_genai.Adapter` and `ov_genai.AdapterConfig` (`Mode.MODE_STATIC_RANK`, `Mode.MODE_STATIC`, `Mode.MODE_AUTO`, `Mode.MODE_DYNAMIC`).
   - First, run a clean subprocess silicon probe testing `ov_genai.LLMPipeline` with `AdapterConfig` (PEFT-format FP16 `.safetensors` LoRA, `r=16`, Top-4 decoder layers `self_attn.{q_proj,v_proj,o_proj}` / `mlp.down_proj`) on:
     - **`NPU` (`Intel(R) AI Boost` `NPU40XX`)** across `MODE_STATIC_RANK`, `MODE_STATIC`, and `MODE_AUTO` (with `PREFILL_HINT="DYNAMIC"`, `NPUW_LLM_PREFILL_CHUNK_SIZE=512`), AND
     - **`GPU` (`Intel Arc 140V`)** (`MODE_AUTO` / `MODE_DYNAMIC`).
   - **Zero-Recompile Phase-Gated Execution Architecture**:
     - **If `NPU40XX` compiles & runs `ov_genai.AdapterConfig` natively**: Initialize the daemon's `LLMPipeline` once with the static/auto adapter slot config (`0` recompiles on hot-swap!). During **`decide()` (`0-Decode Triage`, `cvec_phase_gate=False`) and Strict JSON generation**, pass empty/zero-alpha `AdapterConfig` (`alpha = 0.0`) so routing, epistemic abstention (`Axis-1`), friction sensing (`Hybrid 12Q`), and JSON validity remain **mathematically `0-ULP` isolated from persona/style LoRAs**! During **`synthesize_with_persona()` / surface voice responses (`cvec_phase_gate=True`)**, pass the active 1-slot or 2-slot (`base_lang` + `domain`) `AdapterConfig([(adapter_a, alpha_a), (adapter_b, alpha_b)])`!
     - **Hardware-Resilient NPU Fallback (If `NPU40XX` `vpux-compiler` rejects runtime `AdapterConfig` on `shared_embed_2064` IR)**: Record the exact `NPU40XX` compiler/driver diagnostic transparently (just like Stage-6's `u4` finding), enable native zero-recompile `ov_genai.AdapterConfig` automatically whenever `device` is `GPU` (`Arc 140V`) or `CPU` (and verify real neural LoRA `< 5 ms` hot-swap + `alpha=0.0` `0-ULP` triage parity on `Arc 140V` OpenVINO INT4 + `PyTorchGraftBackend`!), AND on `NPU40XX` combine `adapters/<core_family>/voice_contract.json` (distilled compact few-shot cadence + lexical anchor micro-header compiled automatically by Mod Studio, active ONLY when `cvec_phase_gate=True` and bypassed `0-ULP` during `decide()`) so `:18080` on `NPU` ALSO delivers `< 2 ms` zero-recompile persona/skill hot-swapping with `0%` GPU load!

### Track 15-3: Turnkey `.aimod` Mod Studio (`poc/scripts/mod_studio.py` + `ek_cli.py studio` + Colab `.ipynb`)
1. **CLI & Studio Engine (`ek_cli.py studio build --recipe <path> --out <dir.aimod> [--backend {b70-ssh,local-xpu,cpu-fast}] [--install-shelf]`)**:
   Implement an end-to-end pure-data `.aimod` cartridge builder supporting knowledge-only, style/persona-only, domain-skill, and hybrid (knowledge + style) recipes:
   - **Step A — Recipe Validation & Desktop `:8080` (`262K`) Zero-Leak Dataset Synthesis**:
     - Read a clean JSON recipe (`studio_recipes/<name>.json`) specifying `mod_id`, `display_name`, `slot_role` (`"base_lang"` or `"domain"`), `default_alpha` (`0.6–1.0`), `activation` triggers/keywords, optional `knowledge_docs` (Markdown/text/code), `voice_guidelines`, and `12–24` `seed_examples` (`user`, `optional_verified_facts`, `assistant_target`, `assistant_neutral_contrast`).
     - When `--backend b70-ssh` and `:8080` is online, optionally expand the seed examples via Desktop `:8080` (`architec-ud-iq4-xs`) into `160–240` quality-filtered training pairs (**`0%` Simplified-CN, `0` PII / private LAN IP, `0` benchmark token leakage, and `100%` exact preservation of all numbers/identifiers inside `[VERIFIED_FACTS]`** so persona adapters never hallucinate or alter grounded facts!), caching the dataset to `poc/.cache/mod_studio/<mod_id>/dataset.jsonl`.
   - **Step B — Dual-Core (`28L` + `24L`) Top-4 `r=16` Sidecar LoRA & `4 KiB` Control Vector Forge on Desktop `Arc Pro B70` (`~2–4 min`)**:
     - Over SSH on Desktop `Arc Pro B70` (`31.16 GB GDDR6`, reusing isolated `.venv_xpu`, graceful `:8080` pause + mandatory `finally:` `Win32_Process.Create` `START-HERE59.bat` restore & `/health == 200` verification):
     - Train **both** `core_family` targets in one remote session so a single `.aimod` works seamlessly on both `balanced` and `ultra-slim`:
       1. **`qwen3-1.7b-52k` (`28L` frozen 52K base)**: Train `r=16` LoRA on Top-4 layers `[24, 25, 26, 27]` (`self_attn.{q_proj,v_proj,o_proj}` + `mlp.down_proj` for PEFT/OpenVINO GenAI `peft_lora.safetensors` + `adapter_config.json`, AND residual Top-4 `ZeroRecompileSidecarLoRA` `[16, 2048]` / `[2048, 16]` `sidecar_lora.safetensors` for `EngineHAL` graft compatibility!) + compute contrastive unit-normalized FP16 `persona_cvec.safetensors` (`layers 20..26`, `h_target - h_neutral`).
       2. **`ek-1.16b-52k` (`24L` frozen `ek-1.16b-52k-v3` FP16 base)**: Train the matching `r=16` LoRA on Top-4 layers `[20, 21, 22, 23]` + `persona_cvec.safetensors` (`layers 16..22`).
     - Assert **0-ULP invariance** of all frozen base model weights & `embed_tokens` (`52,224` vocab), and verify training loss decreases monotonically without overfitting factual anchors.
   - **Step C — 64B-Aligned Pure-Data `.aimod` Packaging & Shelf Verification**:
     - Compile `memory/knowledge.egm` + `memory/search.db` (if `knowledge_docs` present) via `ek_compile_fast.py`, generate `trigger.vec`, write `adapters/qwen3-1.7b-52k/*` and `adapters/ek-1.16b-52k/*` (+ compact `voice_contract.json`), write `manifest.json`, and run `AimodLoader.verify_pure_data_safety()`.
2. **Colab Companion Notebook (`notebooks/Stage15_Aimod_Mod_Studio_Colab.ipynb`)**:
   - Create a clean, self-contained Colab notebook (zero hardcoded paths/IPs, `runtime.unassign()` auto-teardown included) mirroring the exact dual-core `.aimod` recipe -> LoRA/CVec -> `.egm`/`.db` -> `.aimod` ZIP workflow for users without a local B70 GPU.

### Track 15-4: Forge & Certify 3 Showcase Dual-Core `.aimod` Cartridges on Live Silicon + Suite #27
1. **Author Recipes (`poc/studio_recipes/`) & Forge 3 Real Dual-Core Cartridges on Desktop `Arc Pro B70`**:
   - **`persona_tactical_navigator.aimod` (`slot_role="base_lang"`)**: Calm, ultra-concise SF tactical flight/combat operator voice (crisp situation/telemetry callouts, tactical terminology, zero conversational fluff) + fictional tactical surface-craft spec sheet (`memory/knowledge.egm` + `search.db`).
   - **`persona_warm_partner.aimod` (`slot_role="base_lang"`)**: Warm, perceptive, natural Japanese everyday partner voice (gentle cadence, zero stiff translationese/Qwenese, attentive phrasing — ready as a drop-in persona reference for `reverie-core`).
   - **`skill_structured_analyst.aimod` (`slot_role="domain"`)**: Structured engineering Root-Cause / Trade-off Bullet Matrix & Verification Checklist domain formatter (`slot_role="domain"`), designed to stack orthogonally in Slot B alongside either Persona LoRA in Slot A!
2. **End-to-End Multi-Tier Silicon Certification**:
   Evaluate all 3 forged `.aimod` cartridges across **both** `balanced` (`qwen3-1.7b-52k`) and `ultra-slim` (`ek-1.16b-52k`) cores:
   - **Style / Format Transfer Lift**: Quantitative rubric evaluation across 12 test prompts showing strong style/structure adherence lift (`>= +40pp` vs unmounted neutral core) and `0.0%` Simplified-CN.
   - **2-Slot + Knowledge Orthogonality**: Mount `persona_tactical_navigator` (`base_lang`) + `skill_structured_analyst` (`domain`) + `Canary` / tactical `.egm` knowledge simultaneously: verify **`100%` exact identifier/number fidelity** (`0%` hallucination or fact corruption).
   - **Phase-Gated `0-ULP` Routing & Unmount Cleanliness**: Verify `< 5 ms` profile hot-swap (`Tactical Navigator` -> `Warm Partner` -> `Unmounted`), **`0-ULP` / `0.0%` interference** with `0-Decode Triage`, `Axis-1` abstention (`100%`), `Hybrid 12Q` friction routing (`12/12`), and Strict JSON (`100%`), plus `0%` residual persona leakage after unmount!
   - **Dual-Core *"One Cartridge, Any Engine Tier"* Proof**: Verify the **exact same SHA-256 `.aimod` packages** mount and execute cleanly on both `balanced` (`28L` NPU) and `ultra-slim` (`24L` NPU) + `Arc 140V` GPU without rebuilding a single byte of the cartridge!
3. **Suite #27 (`poc/poc_b_socket/run_stage15_mod_studio_and_dual_profile.py --self-check`) & Full 27/27 CI**:
   - Implement Suite #27 with 5 fast deterministic self-checks covering: (1) Dual-core profile registry (`balanced` vs `ultra-slim`) & `AimodLoader` automatic `adapters/<core_family>/` resolution + `poc/ek_core/` `0 B` diff, (2) Pure-data `.aimod` Mod Studio build pipeline + `verify_pure_data_safety()` rejection of `.py`/`.dll`/`.pkl`, (3) Top-4 `r=16` LoRA + `4 KiB` CVec convergence & frozen base `0-ULP` invariance, (4) Phase-gated `alpha=0.0` `0-ULP` triage/JSON isolation + 2-slot (`base_lang` + `domain`) composition + clean unmount, and (5) `75/75` Stage-8 `.aimod` SHA-256 invariance + `PRIVATE_IP_RE` zero-leak check.
   - Run **all 27/27 regression suites (`126` checks)** and verify 100% exit code `0`, `runtime/gateway_config.json` restored to default `balanced` (`qwen3-1.7b-52k-triage-v2-int4-ov`), `git diff -- poc/ek_core/` == `0 bytes`, `colab sessions == 0`, Desktop `:8080/health == 200 OK` (`loaded: true`), and `0` PII/IP/username hits.
   - Write the complete v0.3 Finale audit report in Japanese to `05_poc_and_eval/results/STAGE15_DUAL_PROFILE_AND_B70_MOD_STUDIO_AUDIT.md` (leave uncommitted for review).

※進捗ログ・最終完了報告・監査レポート（`STAGE15_DUAL_PROFILE_AND_B70_MOD_STUDIO_AUDIT.md`）の解説本文はすべて日本語で出力してください。
