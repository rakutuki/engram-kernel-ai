---
name: aimod-studio
description: Autonomously design, author, forge, tune, and verify pure-data .aimod cartridges (Knowledge .egm/.db, Dual-Core Top-4 r=16 Sidecar LoRA + 4 KiB Control Vector personas, Domain-Skill Slot-B adapters, and Hybrid packs) in engram-kernel-ai v0.3+. Use whenever an AI agent is asked to create, train, compile, tune, fix, or audit an .aimod cartridge or Mod Studio recipe.
---

# Autonomous `.aimod` Forging & Verification Skill (`engram-kernel-ai` v0.3+)

Follow this deterministic 5-phase protocol to build, tune, install, and verify `.aimod` cartridges without human trial-and-error while preserving all Layer-0 kernel invariants.

## 0. Non-Negotiable Hard Invariants (Check Before & After Every Run)

1. **Layer-0 Freeze (`poc/ek_core/` = 0-byte diff)**:
   Never modify any file under `poc/ek_core/`. `git diff -- poc/ek_core/` MUST remain `0` bytes.
2. **Environment Freeze**:
   Use `poc\.venv\Scripts\python.exe` exclusively. Do NOT run `pip install` or modify `poc\.venv`.
3. **Strict Pure-Data Cartridge Whitelist**:
   Every file inside `<name>.aimod/` MUST have an extension in `{".safetensors", ".egm", ".db", ".json", ".vec"}`. Executable or script files (`.py`, `.pyc`, `.dll`, `.exe`, `.bat`, `.ps1`, `.sh`, `.pkl`, `.md`) trigger `ModSecurityViolationError` (`HTTP 403`). SQLite `memory/docs.db` MUST be finalized with `PRAGMA journal_mode=DELETE` and zero `-wal` / `-shm` sidecar files.
4. **Zero-Leak & Zero-PII Policy**:
   Recipes, datasets, manifests, and markdown docs MUST contain:
   - **0** private LAN IPv4 addresses (`10.x.x.x`, `192.168.x.x`, `172.16-31.x.x`)
   - **0** OS user home paths (`C:\Users\<username>\...`) or real email addresses
   - **0** Simplified-Chinese-only characters (`find_qwenese_chars(text) == []`)
   - **0** evaluation benchmark tokens (`aetherflux`, `err_afx`, `zephyrmesh`, `veloxswarm`, `orbitalcore`, `aetherbus`, `quantum_lock_v9`, `ek-bench`)
5. **Windows NTFS `%TEMP%` ACL Rule**:
   Never `Move-Item` files out of `%TEMP%` into the repository or `runtime/mods_shelf/`. Always generate directly under `poc\.cache\mod_studio\` or copy via Python `shutil.copyfile` / `shutil.copytree` so readable parent NTFS ACLs are inherited.

---

## Phase 1: Classify Cartridge Pattern & Parameter Budget

Select the minimal pattern that satisfies the request:

| Pattern | When to Choose | Build Tool | `slot_role` | `default_alpha` | `cvec_weight` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Knowledge-Only** | Injecting specs, docs, lore, API references, or version hotfixes with no tone/format change | `ek_cli.py compile` (`< 1 s` CPU, 0 training) | `"none"` | N/A | N/A |
| **B. Persona / Voice (Slot-A)** | Character voice, operator tone, natural conversational partner | `ek_cli.py studio build` | `"base_lang"` | `0.75 - 0.85` (solo) / `0.55` (if paired with Slot-B) | `0.05 - 0.06` |
| **C. Domain Skill / Format (Slot-B)** | Enforcing output structure (checklists, root-cause matrices, review rubrics) composable with any Persona | `ek_cli.py studio build` | `"domain"` | `0.75 - 0.85` (solo) / `0.45 - 0.55` (stacked with Slot-A) | `0.04 - 0.05` |
| **D. Hybrid (Knowledge + LoRA)** | Bundling proprietary docs (`knowledge_docs`) together with a dedicated specialist voice or skill | `ek_cli.py studio build` | `"base_lang"` or `"domain"` | Same as B or C | `0.05 - 0.06` |

### Critical Tuning Rules
- **2-Slot Alpha Budget**: When Slot-A (`base_lang`) and Slot-B (`domain`) are mounted simultaneously, keep `alpha_A + alpha_B <= 1.0 - 1.1` (e.g., `0.55 + 0.45`) so Top-4 residual norms do not saturate numeric copy fidelity.
- **`override_mode`**: Default to `"blend"`. Use `"replace"` ONLY when the cartridge intentionally supersedes/patches conflicting facts in lower load-order Mods (`priority_boost = 1.15`).
- **Dual-Core Support**: Always forge adapters for **both** official v0.3 NPU core families (`qwen3-1.7b-52k` 28L `balanced` and `ek-1.16b-52k` 24L `ultra-slim`). `ek_cli.py studio build` handles both automatically.

---

## Phase 2: Author & Pre-Validate the Recipe (Patterns B / C / D)

Save recipes under `poc/studio_recipes/<slug>.json` (and any local knowledge Markdown files under `poc/studio_recipes/assets/` referenced by relative path in `knowledge_docs`).

### Required JSON Schema
```json
{
  "schema_version": "1.0",
  "mod_id": "user.studio.<slug>",
  "version": "1.0.0",
  "display_name": "<Human Readable Name>",
  "description": "<Concise Japanese/English purpose summary>",
  "slot_role": "base_lang",
  "default_alpha": 0.80,
  "cvec_weight": 0.06,
  "override_mode": "blend",
  "activation": {
    "keywords": ["<keyword1>", "<keyword2>", "<keyword3>", "<keyword4>"],
    "min_cosine_sim": 0.25
  },
  "knowledge_docs": [],
  "voice_guidelines": {
    "style_name": "<Style Label>",
    "opening_anchors": ["<Optional opening cue>"],
    "closing_anchors": ["<Optional closing cue>"],
    "rules": [
      "<Explicit style/structure rule 1>",
      "[VERIFIED_FACTS] の数値・識別子・単位を1文字も改変・省略せず正確に維持する。",
      "簡体字中国語を一切混入させない。"
    ],
    "compact_header": "<1-2 line compact instruction active only when cvec_phase_gate=True>"
  },
  "seed_examples": [
    {
      "user": "<Realistic user prompt>",
      "verified_facts": [
        "<Fact sentence containing model IDs / error codes / numbers, or empty [] for open QA>"
      ],
      "assistant_target": "<Ideal response in target voice/structure preserving EVERY token in verified_facts>",
      "assistant_neutral_contrast": "<Information-identical response written in neutral standard polite Japanese>"
    }
  ]
}
```

### Seed Crafting Laws (Prevent Rejection by `_item_passes_quality_and_zero_leak`)
1. **Minimum Count & Balance**: Provide **8 to 12 `seed_examples`** (`>= 4` strictly required):
   - **Half (`4-6` seeds)** with non-empty `verified_facts` containing specific alphanumeric IDs and numbers.
   - **Half (`4-6` seeds)** with `"verified_facts": []` covering general technical/conversational prompts so the LoRA generalizes without hallucinating fake IDs.
2. **Verbatim Fact-Token Survival (`_FACT_TOKEN_RE`)**:
   Every regex token matching `\b(?:[A-Z]{2,}[A-Z0-9_-]*\d[A-Z0-9_-]*|\d+(?:\.\d+)?)\b` in `verified_facts` MUST appear **character-for-character** inside `assistant_target` (only `.0` integer equivalence is permitted). Never round numbers, translate units, or alter hyphens/underscores.
3. **Contrastive Purity**:
   `assistant_neutral_contrast` must convey the **exact same facts** as `assistant_target` in plain, neutral polite prose (`です・ます`). This isolates pure stylistic direction in the `4 KiB` Control Vector (`persona_cvec.safetensors`).
4. **Pre-Validate Recipe Before Training**:
   Run this fast check (`< 1 s`) before launching GPU training:
   ```powershell
   poc\.venv\Scripts\python.exe -c "import sys; sys.path.insert(0,'poc'); from scripts.mod_studio import validate_studio_recipe, _item_passes_quality_and_zero_leak; r=validate_studio_recipe('poc/studio_recipes/<slug>.json'); res=[_item_passes_quality_and_zero_leak(s, recipe_mod_id=r['mod_id']) for s in r['seed_examples']]; print('SEEDS_CHECK:', res); assert all(ok for ok,_ in res), res"
   ```

---

## Phase 3: Execute Compilation or Mod Studio Forge

### Option 3A: Pattern A (Knowledge-Only `.aimod`)
```powershell
poc\.venv\Scripts\python.exe poc\ek_cli.py compile <input_dir_or_md_files> --out runtime\mods_shelf\<slug>.aimod --mod-id user.docs.<slug> --name "<Display Name>" --override blend
```

### Option 3B: Pattern B / C / D — Single Cartridge Forge on Desktop B70 (Production Default)
`--backend b70-ssh` synthesizes expanded zero-leak pairs while Desktop `:8080` is online, pauses `:8080` to train both 28L (`qwen3-1.7b-52k`) and 24L (`ek-1.16b-52k`) Top-4 `r=16` LoRAs + `4 KiB` CVecs on `Arc Pro B70`, and automatically restores `:8080` (`HTTP 200 OK`) in `finally:`.
```powershell
poc\.venv\Scripts\python.exe poc\ek_cli.py studio build --recipe poc\studio_recipes\<slug>.json --out poc\.cache\mod_studio\out\<slug>.aimod --backend b70-ssh --expand-count 180 --install-shelf
```

### Option 3C: Pattern B / C / D — Multi-Recipe Batch Forge (1 Pause/Restore Cycle)
When forging 2+ recipes, invoke `poc\scripts\mod_studio.py` directly so Desktop `:8080` is paused and restored only once:
```powershell
poc\.venv\Scripts\python.exe poc\scripts\mod_studio.py --recipe poc\studio_recipes\<slug1>.json --out poc\.cache\mod_studio\out\<slug1>.aimod --recipe poc\studio_recipes\<slug2>.json --out poc\.cache\mod_studio\out\<slug2>.aimod --backend b70-ssh --expand-count 180 --train-steps 320 --install-shelf
```

### Option 3D: Offline / No-B70 Deterministic Structural Validation (`cpu-fast`)
When Desktop B70 is unreachable or only pipeline/packaging verification is requested, run `--backend cpu-fast --expand-count 0` (note: produces deterministic structural weights for loader/CI tests; use `b70-ssh` or `notebooks/Stage15_Aimod_Mod_Studio_Colab.ipynb` for production neural style transfer).

---

## Phase 4: Mandatory 6-Gate Post-Forge Verification

Never declare an `.aimod` complete until all **6 verification gates** pass programmatically:

### Gate 1–3: Pure-Data Security, Dual-Core Tensor Integrity & Zero-Leak Scan
Run against `runtime\mods_shelf\<slug>.aimod`:
```powershell
poc\.venv\Scripts\python.exe -c "import sys, json, pathlib, subprocess; sys.path.insert(0,'poc'); import numpy as np; from safetensors.numpy import load_file; from scripts.mod_studio import verify_studio_pure_data_strict, _PRIVATE_IP_RE, _WIN_USER_PATH_RE; p=pathlib.Path('runtime/mods_shelf/<slug>.aimod'); sec=verify_studio_pure_data_strict(p); mf=json.loads((p/'manifest.json').read_text(encoding='utf-8')); txt=(p/'manifest.json').read_text(encoding='utf-8'); assert not _PRIVATE_IP_RE.search(txt) and not _WIN_USER_PATH_RE.search(txt); assert not list(p.rglob('*-wal')) and not list(p.rglob('*-shm')); comps=mf.get('components',{}); fams=(comps.get('sidecar_lora') or {}).get('supported_core_families',[]); [ [ (lambda arrs: [(_ for _ in ()).throw(AssertionError('NaN/Inf')) for v in arrs.values() if not np.all(np.isfinite(v))])(load_file(str(p/'adapters'/fam/fn))) for fn in ('peft_lora.safetensors','sidecar_lora.safetensors','persona_cvec.safetensors') ] for fam in fams ]; diff=subprocess.check_output(['git','diff','--','poc/ek_core/']); assert len(diff)==0; print('GATES_1_2_3_5_PASS:', sec['file_count'], 'files, families=', fams)"
```

### Gate 4: Real NPU Smoke Test (Mount -> Recall/Style -> Unmount Restoration)
- **If resident daemon `:18080` is running**:
  1. Check `GET http://127.0.0.1:18080/health` == `200`.
  2. `POST /v1/mods/shelf/config` with `{"rescan": true}` and `POST /v1/mods/mount` with `{"path": "runtime/mods_shelf/<slug>.aimod", "activate": true}`.
  3. Send 1 grounded test query via `POST /v1/chat/completions` and verify style anchors + verbatim fact retention + `0` Simplified Chinese characters.
  4. If temporary test Mod, `POST /v1/mods/unmount` with `{"mod_id": "<mod_id>"}`.
- **If no daemon is running**:
  Run a single-shot direct NPU HAL smoke test on `balanced` (and `ultra-slim` for LoRA Mods):
  ```powershell
  poc\.venv\Scripts\python.exe poc\ek_cli.py chat --core-profile balanced --ov-device NPU --mod runtime\mods_shelf\<slug>.aimod --prompt "<test prompt>"
  ```

### Gate 5 & 6: Kernel Immutability & Upstream `:8080` Continuity
- Confirm `git diff -- poc/ek_core/` outputs `0` bytes.
- If `--backend b70-ssh` was used, confirm Desktop `:8080` was cleanly restored (`forge_report` / `restore_info` in CLI JSON output shows health `200`).

---

## Phase 5: Report Summary Format

Report concisely to the user with:
1. Cartridge path, `mod_id`, `slot_role`, `default_alpha`, `cvec_weight`, total size (MB), and file count.
2. Supported core families (`["qwen3-1.7b-52k", "ek-1.16b-52k"]` or tier-agnostic knowledge).
3. Verification gate results (Pure-data `PASS`, Dual-core finite tensors `PASS`, Zero-leak/PII `PASS`, NPU smoke test output sample, `poc/ek_core/` `0-byte` diff).
