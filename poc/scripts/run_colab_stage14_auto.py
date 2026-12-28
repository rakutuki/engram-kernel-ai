"""Stage-14B Track 14B-1: Headless Google Colab GPU Distillation Orchestrator
with Guaranteed `try ... finally: colab stop` Auto-Teardown & Dual-Route Weight Collection.

Hard Invariants:
  - Uses `C:\\Users\\<user>\\.local\\bin\\colab.exe` (or `colab` on PATH) with `--auth=oauth2`
    ALWAYS placed BEFORE the subcommand (`colab.exe --auth=oauth2 <subcmd> ...`).
  - Uses `--timeout 0` (unlimited) on every `colab exec` call so long downloads/training never
    abort on the CLI's 30.0s default silence timeout.
  - Wraps the entire Colab session lifecycle in `try ... finally:` so normal exit, exception, or
    KeyboardInterrupt ALWAYS runs `colab.exe --auth=oauth2 stop -s <session>` followed by
    `colab.exe --auth=oauth2 sessions` verification (0 residual sessions) and `usage` CU audit.
  - Masks emails, OAuth tokens, session URLs, and private LAN IPs in all logs and JSON outputs.
  - Skips Colab automatically if a SHA-256-verified `ek_1b_52k_distilled_fp16.zip` (> 1.5 GB)
    already exists locally (unless `--force-colab` is explicitly passed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

DEFAULT_BUNDLE_ZIP = POC_ROOT / ".cache" / "stage14_colab_bundle" / "stage14_colab_bundle.zip"
DEFAULT_OUT_DIR = POC_ROOT / ".cache" / "stage14_colab_out"
DEFAULT_GDRIVE_DIR = Path(r"G:\マイドライブ\engram_kernel_stage14")
DEFAULT_SESSION_NAME = "ek14-distill"
DEFAULT_GPU_PRIORITY: tuple[str, ...] = ("L4", "A100", "T4")
OUTPUT_ZIP_NAME = "ek_1b_52k_distilled_fp16.zip"
OUTPUT_SHA_NAME = "ek_1b_52k_distilled_fp16.sha256"
MIN_VALID_ZIP_BYTES = int(1.5 * (1024 ** 3))


# =============================================================================
# Privacy / Zero-Leak Masking Helpers
# =============================================================================

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_OAUTH_TOKEN_RE = re.compile(
    r"(?:ya29\.[A-Za-z0-9_\-\.]+|1//[A-Za-z0-9_\-\.]+|(?:code|access_token|refresh_token|state)=[A-Za-z0-9_\-%/\.]+)"
)
_COLAB_URL_RE = re.compile(r"https?://[^\s]*(?:colab|googleusercontent|google\.com/o/oauth2)[^\s]*")
_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)


def mask_sensitive_text(text: str) -> str:
    """Redact emails, OAuth tokens/URLs, Colab internal URLs, and private LAN IPs."""
    if not text:
        return ""
    s = _EMAIL_RE.sub("<MASKED_EMAIL>", text)
    s = _OAUTH_TOKEN_RE.sub("<MASKED_TOKEN>", s)
    s = _COLAB_URL_RE.sub("<MASKED_URL>", s)
    s = _PRIVATE_IP_RE.sub("<MASKED_LAN_IP>", s)
    return s


def resolve_colab_exe(explicit_path: str | Path | None = None) -> Path:
    """Locate `google-colab-cli` executable (`~/.local/bin/colab.exe` or PATH)."""
    if explicit_path is not None:
        p = Path(explicit_path)
        assert p.exists(), f"Specified colab.exe not found: {p}"
        return p
    cand = Path.home() / ".local" / "bin" / "colab.exe"
    if cand.exists():
        return cand
    found = shutil.which("colab") or shutil.which("colab.exe")
    if found:
        return Path(found)
    raise FileNotFoundError(
        "google-colab-cli (colab.exe) が見つかりません。C:\\Users\\<user>\\.local\\bin\\colab.exe を確認してください。"
    )


def compute_file_sha256(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Stream-compute SHA-256 hex digest of a potentially multi-GB file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def parse_sha256_file(sha_path: Path) -> str:
    """Parse first 64-hex SHA-256 string from a .sha256 file."""
    raw = sha_path.read_text(encoding="utf-8").strip()
    m = re.search(r"\b([0-9a-fA-F]{64})\b", raw)
    assert m is not None, f"Invalid .sha256 file content in {sha_path}: {raw[:80]!r}"
    return m.group(1).lower()


def verify_cached_distilled_zip(zip_path: Path, sha_path: Path) -> tuple[bool, dict[str, Any]]:
    """Return (is_valid, info) checking size > 1.5 GB and exact SHA-256 match."""
    if not (zip_path.exists() and sha_path.exists()):
        return False, {"reason": "missing_zip_or_sha256"}
    size_bytes = zip_path.stat().st_size
    if size_bytes <= MIN_VALID_ZIP_BYTES:
        return False, {"reason": "zip_too_small", "size_bytes": size_bytes}
    expected_sha = parse_sha256_file(sha_path)
    actual_sha = compute_file_sha256(zip_path)
    if actual_sha != expected_sha:
        return False, {
            "reason": "sha256_mismatch",
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
        }
    return True, {
        "zip_path": str(zip_path),
        "size_bytes": size_bytes,
        "size_gb": round(size_bytes / (1024 ** 3), 4),
        "sha256": actual_sha,
    }


def parse_cu_balance_from_usage(output_text: str) -> float | None:
    """Extract numeric compute-unit balance from `colab --auth=oauth2 usage` output."""
    cleaned = mask_sensitive_text(output_text)
    patterns = [
        r"(?:balance|available|remaining|compute\s*units?)\s*[:=│|]\s*([0-9]+(?:\.[0-9]+)?)",
        r"([0-9]+(?:\.[0-9]+)?)\s*(?:compute\s*units?|CU)\b",
    ]
    for pat in patterns:
        m = re.search(pat, cleaned, flags=re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                continue
    return None


def parse_active_session_names(output_text: str, target_session: str) -> tuple[bool, int]:
    """Inspect `colab --auth=oauth2 sessions` output -> (target_present, estimated_active_count)."""
    txt = output_text.strip()
    low = txt.lower()
    if not txt or "no active sessions" in low or "no sessions" in low or "0 active" in low:
        return False, 0
    target_present = bool(re.search(rf"(?<![A-Za-z0-9_-]){re.escape(target_session)}(?![A-Za-z0-9_-])", txt))
    # Count lines that look like active session rows (contain endpoint/gpu/session name, skip table borders/headers)
    data_lines = [
        ln for ln in txt.splitlines()
        if ln.strip()
        and not set(ln.strip()) <= set("-─═┌┐└┘├┤┬┴┼│|+ ")
        and not ln.strip().lower().startswith(("name", "session", "│ name", "│ session", "usage:", "[colab] pruned"))
    ]
    return target_present, (len(data_lines) if target_present else max(0, len(data_lines)))


_SESSION_LINE_RE = re.compile(r"^\s*\[([^\]]+)\]\s+([A-Za-z0-9._-]+)\s*\|")


def parse_colab_session_stop_targets(output_text: str) -> list[str]:
    """Extract stop targets from `colab --auth=oauth2 sessions` output.

    Supports both untracked orphan endpoints (`[?] gpu-t4-s-... | Hardware: T4 | ...` -> endpoint)
    and locally named sessions (`[ek14d-distill] m-s-... | Hardware: L4 | ...` -> session name).
    """
    txt = (output_text or "").strip()
    low = txt.lower()
    if not txt or "no active sessions" in low or "no sessions" in low or "0 active" in low:
        return []
    targets: list[str] = []
    seen: set[str] = set()
    for ln in txt.splitlines():
        m = _SESSION_LINE_RE.match(ln)
        if not m:
            continue
        raw_name = m.group(1).strip()
        endpoint = m.group(2).strip()
        tgt = endpoint if raw_name in ("?", "", "-") else raw_name
        if tgt and tgt not in seen:
            seen.add(tgt)
            targets.append(tgt)
    return targets


def cleanup_orphan_colab_sessions(
    *,
    colab_exe: str,
    cmd_runner: CmdRunnerFn,
) -> dict[str, Any]:
    """Check `colab --auth=oauth2 sessions` and stop any lingering/orphan sessions (e.g. `[?] gpu-t4-...`)
    so Active assignments == 0 (0.00 CU/hr) before starting Stage-14D polling.
    """
    res_before = cmd_runner([colab_exe, "--auth=oauth2", "sessions"], 30.0, False)
    before_txt = (res_before.stdout or "") + "\n" + (res_before.stderr or "")
    targets = parse_colab_session_stop_targets(res_before.stdout)
    stopped: list[str] = []
    stop_logs: list[str] = []

    for tgt in targets:
        print(f"[Track 14D-2/Startup Cleanup] Stopping lingering Colab session '{tgt}'...", flush=True)
        r_st = cmd_runner([colab_exe, "--auth=oauth2", "stop", "-s", tgt], 60.0, False)
        stopped.append(tgt)
        stop_logs.append(f"{tgt}: rc={r_st.returncode} {mask_sensitive_text((r_st.stdout + ' ' + r_st.stderr).strip())[:160]}")

    if stopped:
        res_after = cmd_runner([colab_exe, "--auth=oauth2", "sessions"], 30.0, False)
        after_stdout = res_after.stdout
        after_masked = mask_sensitive_text((res_after.stdout + "\n" + res_after.stderr).strip())
    else:
        after_stdout = res_before.stdout
        after_masked = mask_sensitive_text(before_txt.strip())

    _, rem_count = parse_active_session_names(after_stdout, "__none__")
    if stopped:
        print(
            f"[Track 14D-2/Startup Cleanup] Stopped {len(stopped)} orphan session(s); remaining={rem_count}.",
            flush=True,
        )
    return {
        "initial_targets": targets,
        "stopped_targets": stopped,
        "stop_logs": stop_logs,
        "remaining_sessions_count": rem_count,
        "sessions_after_output": after_masked,
    }


# =============================================================================
# Subprocess Execution Abstraction (Mockable for CI Fail-Safe Unit Tests)
# =============================================================================


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str


CmdRunnerFn = Callable[[Sequence[str], float | None, bool], CmdResult]


def resolve_colab_cli_python(colab_exe_path: str | Path | None = None) -> Path | None:
    """Locate the Python interpreter of the `uv tool install google-colab-cli` environment."""
    candidates: list[Path] = [
        Path.home() / "AppData" / "Roaming" / "uv" / "tools" / "google-colab-cli" / "Scripts" / "python.exe",
        Path.home() / ".local" / "share" / "uv" / "tools" / "google-colab-cli" / "bin" / "python",
    ]
    if colab_exe_path is not None:
        p = Path(colab_exe_path)
        candidates.insert(0, p.parent / ("python.exe" if os.name == "nt" else "python"))
    for c in candidates:
        if c.exists():
            return c
    return None


def try_adopt_server_gpu_session(
    *,
    session_name: str,
    gpu_priority: Sequence[str] = ("L4", "A100", "G4", "H100", "T4"),
    colab_exe_path: str | Path | None = None,
    config_path: str | Path | None = None,
    cmd_runner: CmdRunnerFn | None = None,
) -> str | None:
    """Check `GET /tun/m/assignments` for an already-allocated GPU runtime (e.g., 1-click Web UI connect)
    and register its `ListedAssignment.runtime_proxy_info` into `sessions.json` as `session_name`.

    Bypasses `POST /tun/m/assign` HTTP 503 completely while guaranteeing `finally: colab stop`
    still unassigns and terminates the adopted GPU VM upon completion or failure.
    """
    runner = cmd_runner or default_cmd_runner
    if runner is not default_cmd_runner:
        # Never hit real network inside mock unit tests unless an explicit adopt_fn is injected.
        return None
    py_exe = resolve_colab_cli_python(colab_exe_path)
    if py_exe is None:
        return None

    prio_list = [g.strip().upper() for g in gpu_priority if g.strip()]
    cfg_str = str(config_path) if config_path is not None else ""
    code = (
        "import json, sys\n"
        "from colab_cli.common import state\n"
        "from colab_cli.state import SessionState\n"
        f"cfg = {cfg_str!r}\n"
        "if cfg:\n"
        "    state.config_path = cfg\n"
        f"sname = {session_name!r}\n"
        f"prio = {prio_list!r}\n"
        "assigns = [a for a in state.client.list_assignments() if a.variant.name == 'GPU' and a.accelerator.value != 'NONE']\n"
        "if not assigns:\n"
        "    print('ADOPTED_GPU=NONE')\n"
        "    sys.exit(0)\n"
        "def _rank(a):\n"
        "    acc = a.accelerator.value.upper()\n"
        "    return prio.index(acc) if acc in prio else len(prio)\n"
        "best = sorted(assigns, key=_rank)[0]\n"
        "s = SessionState(\n"
        "    name=sname,\n"
        "    token=best.runtime_proxy_info.token,\n"
        "    url=best.runtime_proxy_info.url,\n"
        "    endpoint=best.endpoint,\n"
        "    token_expires_at=best.runtime_proxy_info.expires_at(),\n"
        "    variant=best.variant.name,\n"
        "    accelerator=best.accelerator.value,\n"
        "    machine_shape=best.machine_shape.name,\n"
        ")\n"
        "state.store.add(s)\n"
        "print('ADOPTED_GPU=' + best.accelerator.value.upper())\n"
    )
    try:
        res = runner([str(py_exe), "-c", code], 30.0, False)
    except Exception:
        return None
    if res.returncode != 0:
        return None
    m = re.search(r"ADOPTED_GPU=([A-Z0-9_]+)", res.stdout)
    if not m or m.group(1) == "NONE":
        return None
    return m.group(1)


def default_cmd_runner(
    cmd: Sequence[str],
    timeout_sec: float | None = None,
    stream_output: bool = False,
) -> CmdResult:
    """Execute a subprocess with stdin=DEVNULL, BROWSER=none, and COLAB_CLI_ASSIGN_RETRIES=0 (anti-burst)."""
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["BROWSER"] = "none"
    # Anti-burst: prevent `colab new` from firing 4 rapid back-to-back POSTs to `/tun/m/assign`
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"

    if not stream_output:
        proc = subprocess.run(
            list(cmd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
            env=env,
            check=False,
        )
        return CmdResult(proc.returncode, proc.stdout or "", proc.stderr or "")

    # Stream stdout/stderr live while also capturing redacted output for audit
    proc = subprocess.Popen(
        list(cmd),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )
    lines: list[str] = []
    t0 = time.perf_counter()
    assert proc.stdout is not None
    try:
        for raw_ln in proc.stdout:
            lines.append(raw_ln)
            print(mask_sensitive_text(raw_ln.rstrip("\r\n")), flush=True)
            if "RuntimeError: Connection was lost." in raw_ln:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                break
            if timeout_sec is not None and (time.perf_counter() - t0) > timeout_sec:
                proc.kill()
                raise subprocess.TimeoutExpired(list(cmd), timeout_sec)
        rc = proc.wait(timeout=30)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        raise
    return CmdResult(rc, "".join(lines), "")


# =============================================================================
# Headless Remote Distillation Script Generator
# (Exact mathematical parity with Stage14_EK_1B_52K_Slim_Distillation_Colab.ipynb)
# =============================================================================


def build_headless_remote_distill_script(
    *,
    remote_bundle_zip: str = "/content/stage14_colab_bundle.zip",
    local_workdir: str = "/content/stage14_work",
    drive_workdir: str = "/content/drive/MyDrive/engram_kernel_stage14",
    epochs: int = 2,
    learning_rate: float = 1.2e-4,
    effective_batch_size: int = 16,
    max_seq_len: int = 768,
    ckpt_every_steps: int = 200,
    seed: int = 20261226,
) -> str:
    """Generate self-contained headless Python script to run inside Colab GPU via `colab exec --timeout 0`."""
    return f'''# -*- coding: utf-8 -*-
"""Stage-14B Headless Colab GPU Distillation Runner (Exact Parity with Stage-14A Notebook)."""
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REMOTE_BUNDLE_ZIP = Path({remote_bundle_zip!r})
LOCAL_WORKDIR = Path({local_workdir!r})
DRIVE_WORKDIR = Path({drive_workdir!r})
OUTPUT_ZIP_NAME = {OUTPUT_ZIP_NAME!r}
OUTPUT_SHA_NAME = {OUTPUT_SHA_NAME!r}

EPOCHS = {int(epochs)}
LEARNING_RATE = {float(learning_rate)!r}
EFFECTIVE_BATCH_SIZE = {int(effective_batch_size)}
MAX_SEQ_LEN = {int(max_seq_len)}
CKPT_EVERY_STEPS = {int(ckpt_every_steps)}
ALPHA_CE = 0.5
ALPHA_KL = 0.5
ALPHA_SENSOR = 0.15
DISTILL_TEMP = 2.0
SEED = {int(seed)}

LOCAL_WORKDIR.mkdir(parents=True, exist_ok=True)
t_global0 = time.perf_counter()

print("[Stage-14B Remote] Step 1/6: Checking GPU & dependencies...", flush=True)
REQUIRED_PKGS = {{
    "torch": "torch",
    "transformers": "transformers>=4.51.0",
    "accelerate": "accelerate",
    "safetensors": "safetensors",
    "huggingface_hub": "huggingface_hub",
}}
missing = [spec for mod, spec in REQUIRED_PKGS.items() if importlib.util.find_spec(mod) is None]
if missing:
    print(f"[Stage-14B Remote] Installing missing packages: {{missing}}", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

if subprocess.run(
    [sys.executable, "-c", "from transformers import Qwen3ForCausalLM"],
    capture_output=True,
    check=False,
).returncode != 0:
    print("[Stage-14B Remote] Upgrading transformers>=4.51.0 for Qwen3ForCausalLM...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0"])

import transformers
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

assert torch.cuda.is_available(), "CUDA GPU is not available in Colab session!"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
bf16_ok = bool(torch.cuda.is_bf16_supported())
TRAIN_DTYPE = torch.bfloat16 if bf16_ok else torch.float16

if vram_gb >= 36.0:
    MICRO_BATCH_SIZE = 4
elif vram_gb >= 20.0:
    MICRO_BATCH_SIZE = 2
else:
    MICRO_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = max(1, EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE)

drive_mounted = Path("/content/drive/MyDrive").is_dir()
if drive_mounted:
    DRIVE_WORKDIR.mkdir(parents=True, exist_ok=True)
    (DRIVE_WORKDIR / "checkpoints").mkdir(parents=True, exist_ok=True)

print(
    f"[Stage-14B Remote] GPU={{gpu_name}} ({{vram_gb:.1f}} GB) | dtype={{TRAIN_DTYPE}} | "
    f"micro_bs={{MICRO_BATCH_SIZE}} x accum={{GRAD_ACCUM_STEPS}} | drive_mounted={{drive_mounted}}",
    flush=True,
)

# -----------------------------------------------------------------------------
# Step 2/6: Extract and verify stage14_colab_bundle.zip
# -----------------------------------------------------------------------------
print("[Stage-14B Remote] Step 2/6: Extracting stage14_colab_bundle.zip...", flush=True)
bundle_zip_path = REMOTE_BUNDLE_ZIP
if not bundle_zip_path.exists() and drive_mounted and (DRIVE_WORKDIR / "stage14_colab_bundle.zip").exists():
    bundle_zip_path = DRIVE_WORKDIR / "stage14_colab_bundle.zip"
assert bundle_zip_path.exists(), f"Bundle ZIP not found at {{REMOTE_BUNDLE_ZIP}}"

bundle_extract_dir = LOCAL_WORKDIR / "bundle"
if bundle_extract_dir.exists():
    shutil.rmtree(bundle_extract_dir)
bundle_extract_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(bundle_zip_path, "r") as zf:
    zf.extractall(bundle_extract_dir)

for fn in (
    "kept_old_ids.json",
    "surgery_plan.json",
    "stage14_distill_train.jsonl",
    "stage14_distill_val.jsonl",
    "triage_and_friction_calib.json",
):
    assert (bundle_extract_dir / fn).exists(), f"Missing {{fn}} in bundle"

kept_manifest = json.loads((bundle_extract_dir / "kept_old_ids.json").read_text(encoding="utf-8"))
surgery_plan = json.loads((bundle_extract_dir / "surgery_plan.json").read_text(encoding="utf-8"))
triage_calib = json.loads((bundle_extract_dir / "triage_and_friction_calib.json").read_text(encoding="utf-8"))
with (bundle_extract_dir / "stage14_distill_train.jsonl").open("r", encoding="utf-8") as f:
    train_records = [json.loads(ln) for ln in f if ln.strip()]
with (bundle_extract_dir / "stage14_distill_val.jsonl").open("r", encoding="utf-8") as f:
    val_records = [json.loads(ln) for ln in f if ln.strip()]

print(
    f"[Stage-14B Remote] Bundle OK: {{surgery_plan['model_codename']}} | "
    f"exact_params={{surgery_plan['exact_param_count']:,}} | train={{len(train_records)}} | val={{len(val_records)}}",
    flush=True,
)

# -----------------------------------------------------------------------------
# Step 3/6: Download Qwen/Qwen3-1.7B & Construct 52K Frozen Teacher + 22L Student
# -----------------------------------------------------------------------------
print("[Stage-14B Remote] Step 3/6: Downloading Qwen/Qwen3-1.7B & building 52K teacher/student...", flush=True)
HF_MODEL_ID = surgery_plan.get("source_hf_model_id", "Qwen/Qwen3-1.7B")
src_hf_dir = LOCAL_WORKDIR / "hf_source_qwen3_1_7b"
tok_52k_dir = LOCAL_WORKDIR / "tokenizer_52k"
tok_52k_dir.mkdir(parents=True, exist_ok=True)
snapshot_download(repo_id=HF_MODEL_ID, local_dir=str(src_hf_dir))

kept_old_ids = [int(x) for x in kept_manifest["kept_old_ids"]]
target_vocab_size = int(kept_manifest["target_vocab_size"])
target_bpe_count = int(kept_manifest["target_bpe_count"])
assert len(kept_old_ids) == target_vocab_size == 52224

old_to_new = {{old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}}
src_tok_json = json.loads((src_hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
src_added_by_id = {{int(a["id"]): dict(a) for a in src_tok_json.get("added_tokens", [])}}
added_old_set = set(src_added_by_id.keys())
bpe_id_to_str = {{int(tid): str(tok) for tok, tid in src_tok_json["model"]["vocab"].items() if int(tid) not in added_old_set}}

new_vocab = {{bpe_id_to_str[kept_old_ids[nid]]: nid for nid in range(target_bpe_count)}}
new_merges = []
for raw_m in src_tok_json["model"]["merges"]:
    if isinstance(raw_m, (list, tuple)):
        l_s, r_s = str(raw_m[0]), str(raw_m[1])
    else:
        l_s, r_s = str(raw_m).split(" ", 1)
    if l_s in new_vocab and r_s in new_vocab and (l_s + r_s) in new_vocab:
        new_merges.append(raw_m)

redef_by_new_id = {{int(r["new_id"]): r for r in kept_manifest["triage_v2_redefinitions"]}}
new_added_tokens = []
for new_id in range(target_bpe_count, target_vocab_size):
    old_id = kept_old_ids[new_id]
    entry = dict(src_added_by_id[old_id])
    entry["id"] = new_id
    if new_id in redef_by_new_id:
        entry["content"] = redef_by_new_id[new_id]["new_token"]
        entry["special"] = False
        entry["single_word"] = False
        entry["lstrip"] = False
        entry["rstrip"] = False
        entry["normalized"] = False
    new_added_tokens.append(entry)

new_tok_json = dict(src_tok_json)
new_tok_json["model"] = dict(src_tok_json["model"])
new_tok_json["model"]["vocab"] = new_vocab
new_tok_json["model"]["merges"] = new_merges
new_tok_json["added_tokens"] = new_added_tokens
(tok_52k_dir / "tokenizer.json").write_text(json.dumps(new_tok_json, indent=2, ensure_ascii=False), encoding="utf-8")

old_reserved_strs = {{r["old_token"] for r in kept_manifest["triage_v2_redefinitions"]}}


def _filter_reserved_token_list(val):
    out = []
    for item in val:
        if isinstance(item, str) and item in old_reserved_strs:
            continue
        if isinstance(item, dict) and item.get("content") in old_reserved_strs:
            continue
        out.append(item)
    return out


if (src_hf_dir / "tokenizer_config.json").exists():
    tcfg = json.loads((src_hf_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    for k_list in ("extra_special_tokens", "additional_special_tokens"):
        if isinstance(tcfg.get(k_list), list):
            tcfg[k_list] = _filter_reserved_token_list(tcfg[k_list])
    if isinstance(tcfg.get("added_tokens_decoder"), dict):
        remapped_dec = {{}}
        for old_k, ent in tcfg["added_tokens_decoder"].items():
            old_i = int(old_k)
            if old_i in old_to_new:
                new_i = old_to_new[old_i]
                e2 = dict(ent)
                if new_i in redef_by_new_id:
                    e2["content"] = redef_by_new_id[new_i]["new_token"]
                    e2["special"] = False
                remapped_dec[str(new_i)] = e2
        tcfg["added_tokens_decoder"] = remapped_dec
    (tok_52k_dir / "tokenizer_config.json").write_text(json.dumps(tcfg, indent=2, ensure_ascii=False), encoding="utf-8")

if (src_hf_dir / "special_tokens_map.json").exists():
    stm = json.loads((src_hf_dir / "special_tokens_map.json").read_text(encoding="utf-8"))
    for k_list in ("additional_special_tokens", "extra_special_tokens"):
        if isinstance(stm.get(k_list), list):
            stm[k_list] = _filter_reserved_token_list(stm[k_list])
    (tok_52k_dir / "special_tokens_map.json").write_text(json.dumps(stm, indent=2, ensure_ascii=False), encoding="utf-8")

if (src_hf_dir / "chat_template.jinja").exists():
    shutil.copyfile(src_hf_dir / "chat_template.jinja", tok_52k_dir / "chat_template.jinja")

tok_52k = AutoTokenizer.from_pretrained(str(tok_52k_dir))
assert len(tok_52k) == target_vocab_size, f"len(tok_52k)={{len(tok_52k)}} != {{target_vocab_size}} (vocab={{tok_52k.vocab_size}}, added={{len(tok_52k.get_added_vocab())}})"
for r in kept_manifest["triage_v2_redefinitions"]:
    assert tok_52k.encode(r["new_token"], add_special_tokens=False) == [r["new_id"]]
    assert tok_52k.decode([r["new_id"]], skip_special_tokens=True) == r["new_token"]

teacher = Qwen3ForCausalLM.from_pretrained(str(src_hf_dir), torch_dtype=TRAIN_DTYPE)
idx_vocab = torch.tensor(kept_old_ids, dtype=torch.long)
with torch.no_grad():
    sliced_emb = teacher.model.embed_tokens.weight.data[idx_vocab].clone()
    teacher.resize_token_embeddings(target_vocab_size)
    teacher.model.embed_tokens.weight.data.copy_(sliced_emb)
    teacher.tie_weights()

teacher.config.vocab_size = target_vocab_size
teacher.config.bos_token_id = kept_manifest.get("bos_token_id")
teacher.config.eos_token_id = kept_manifest.get("eos_token_id")
teacher.config.pad_token_id = kept_manifest.get("pad_token_id")
teacher.config.use_cache = False
for p in teacher.parameters():
    p.requires_grad = False
teacher.eval().to(DEVICE)

kept_layers = [int(x) for x in surgery_plan["kept_layer_indices"]]
ffn_kept_map = {{int(k): [int(c) for c in v] for k, v in surgery_plan["ffn_kept_indices"].items()}}
target_arch = surgery_plan["target_arch"]

student_cfg_dict = dict(teacher.config.to_dict())
student_cfg_dict["vocab_size"] = int(target_arch["vocab_size"])
student_cfg_dict["hidden_size"] = int(target_arch["hidden_size"])
student_cfg_dict["num_hidden_layers"] = int(target_arch["num_hidden_layers"])
student_cfg_dict["intermediate_size"] = int(target_arch["intermediate_size"])
student_cfg_dict["num_attention_heads"] = int(target_arch["num_attention_heads"])
student_cfg_dict["num_key_value_heads"] = int(target_arch["num_key_value_heads"])
student_cfg_dict["head_dim"] = int(target_arch["head_dim"])
student_cfg_dict["tie_word_embeddings"] = True
student_cfg_dict["use_cache"] = False
if "layer_types" in student_cfg_dict and isinstance(student_cfg_dict["layer_types"], list):
    student_cfg_dict["layer_types"] = ["full_attention"] * int(target_arch["num_hidden_layers"])
student_cfg = Qwen3Config.from_dict(student_cfg_dict)

student = Qwen3ForCausalLM(student_cfg).to(dtype=TRAIN_DTYPE)
with torch.no_grad():
    student.model.embed_tokens.weight.data.copy_(teacher.model.embed_tokens.weight.data.cpu())
    student.model.norm.weight.data.copy_(teacher.model.norm.weight.data.cpu())
    for s_idx, t_idx in enumerate(kept_layers):
        t_layer = teacher.model.layers[t_idx]
        s_layer = student.model.layers[s_idx]
        s_layer.input_layernorm.weight.data.copy_(t_layer.input_layernorm.weight.data.cpu())
        s_layer.post_attention_layernorm.weight.data.copy_(t_layer.post_attention_layernorm.weight.data.cpu())
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            getattr(s_layer.self_attn, attr).weight.data.copy_(getattr(t_layer.self_attn, attr).weight.data.cpu())
        ch_idx = torch.tensor(ffn_kept_map[t_idx], dtype=torch.long)
        s_layer.mlp.gate_proj.weight.data.copy_(t_layer.mlp.gate_proj.weight.data.cpu()[ch_idx, :])
        s_layer.mlp.up_proj.weight.data.copy_(t_layer.mlp.up_proj.weight.data.cpu()[ch_idx, :])
        s_layer.mlp.down_proj.weight.data.copy_(t_layer.mlp.down_proj.weight.data.cpu()[:, ch_idx])
    student.tie_weights()

if getattr(student, "generation_config", None) is not None:
    student.generation_config.bos_token_id = 52198
    student.generation_config.eos_token_id = [52200, 52198]
    student.generation_config.pad_token_id = 52198

student_params = sum(p.numel() for p in student.parameters())
assert student_params == int(surgery_plan["exact_param_count"]), f"Param mismatch: {{student_params}}"
student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={{"use_reentrant": False}})
student.to("cuda")
print(f"[Stage-14B Remote] Teacher (1.52B) & Student ({{student_params:,}}) ready on CUDA.", flush=True)

# -----------------------------------------------------------------------------
# Step 4/6: 3-Term Composite Recovery Distillation
# -----------------------------------------------------------------------------
print("[Stage-14B Remote] Step 4/6: Starting 3-term composite recovery distillation...", flush=True)
torch.manual_seed(SEED)
random.seed(SEED)

TEACHER_SENSOR_IDX = int(surgery_plan["teacher_sensor_layer_idx"])
STUDENT_SENSOR_IDX = int(surgery_plan["student_sensor_layer_idx"])
PAD_ID = int(tok_52k.eos_token_id if tok_52k.eos_token_id is not None else 52200)


class Stage14DistillDataset(Dataset):
    def __init__(self, records, tokenizer, max_len=768):
        self.samples = []
        for rec in records:
            msgs = rec["messages"]
            prompt_txt = tokenizer.apply_chat_template(
                msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            full_txt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False
            )
            prompt_ids = tokenizer.encode(prompt_txt, add_special_tokens=False)
            full_ids = tokenizer.encode(full_txt, add_special_tokens=False)
            if len(full_ids) > max_len:
                full_ids = full_ids[:max_len]
            prompt_len = min(len(prompt_ids), max(0, len(full_ids) - 1))
            labels = [-100] * prompt_len + full_ids[prompt_len:]
            if any(x != -100 for x in labels):
                self.samples.append((full_ids, labels))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def collate_distill_batch(batch):
    max_l = max(len(ids) for ids, _ in batch)
    input_ids, attention_mask, labels = [], [], []
    for ids, labs in batch:
        pad_n = max_l - len(ids)
        input_ids.append(ids + [PAD_ID] * pad_n)
        attention_mask.append([1] * len(ids) + [0] * pad_n)
        labels.append(labs + [-100] * pad_n)
    return {{
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }}


def compute_composite_loss(s_logits, t_logits, labels, h_s_sens, h_t_sens, attention_mask):
    s_shift = s_logits[:, :-1, :].float()
    t_shift = t_logits[:, :-1, :].detach().float()
    lab_shift = labels[:, 1:]
    ce_loss = F.cross_entropy(s_shift.reshape(-1, s_shift.size(-1)), lab_shift.reshape(-1), ignore_index=-100)
    valid = lab_shift != -100
    if bool(valid.any()):
        inv_t = 1.0 / float(DISTILL_TEMP)
        kl_loss = F.kl_div(
            F.log_softmax(s_shift[valid] * inv_t, dim=-1),
            F.softmax(t_shift[valid] * inv_t, dim=-1),
            reduction="batchmean",
        ) * (float(DISTILL_TEMP) ** 2)
    else:
        kl_loss = s_shift.sum() * 0.0
    cos_sim = F.cosine_similarity(h_s_sens.float(), h_t_sens.detach().float(), dim=-1)
    m = attention_mask.to(dtype=cos_sim.dtype, device=cos_sim.device)
    mean_cos = (cos_sim * m).sum() / m.sum().clamp_min(1.0)
    sensor_loss = 1.0 - mean_cos
    total = ALPHA_CE * ce_loss + ALPHA_KL * kl_loss + ALPHA_SENSOR * sensor_loss
    return total, ce_loss.detach(), kl_loss.detach(), sensor_loss.detach(), mean_cos.detach()


train_ds = Stage14DistillDataset(train_records, tok_52k, max_len=MAX_SEQ_LEN)
val_ds = Stage14DistillDataset(val_records, tok_52k, max_len=MAX_SEQ_LEN)
train_loader = DataLoader(train_ds, batch_size=MICRO_BATCH_SIZE, shuffle=True, collate_fn=collate_distill_batch)
val_loader = DataLoader(val_ds, batch_size=MICRO_BATCH_SIZE, shuffle=False, collate_fn=collate_distill_batch)

steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS)
total_opt_steps = max(1, steps_per_epoch * EPOCHS)
warmup_steps = max(1, int(total_opt_steps * 0.05))
optimizer = torch.optim.AdamW(student.parameters(), lr=LEARNING_RATE, weight_decay=0.01, betas=(0.9, 0.95))


def lr_lambda(step_idx):
    if step_idx < warmup_steps:
        return float(step_idx + 1) / float(warmup_steps)
    prog = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
best_student_dir = LOCAL_WORKDIR / "best_student_hf"
best_student_dir.mkdir(parents=True, exist_ok=True)
ckpt_path = (DRIVE_WORKDIR / "checkpoints" / "latest.pt") if drive_mounted else (LOCAL_WORKDIR / "latest.pt")

start_epoch = 0
global_step = 0
best_val_loss = float("inf")
train_history = []

if drive_mounted and ckpt_path.exists():
    print(f"[Stage-14B Remote] Resuming from checkpoint: {{ckpt_path}}", flush=True)
    ck = torch.load(ckpt_path, map_location="cpu")
    student.load_state_dict(ck["student_state_dict"])
    optimizer.load_state_dict(ck["optimizer_state_dict"])
    scheduler.load_state_dict(ck["scheduler_state_dict"])
    start_epoch = int(ck.get("epoch", 0))
    global_step = int(ck.get("global_step", 0))
    best_val_loss = float(ck.get("best_val_loss", float("inf")))
    train_history = list(ck.get("train_history", []))
    del ck
    torch.cuda.empty_cache()


@torch.no_grad()
def evaluate_student():
    student.eval()
    tot_l = tot_ce = tot_kl = tot_cos = 0.0
    n_b = 0
    for batch in val_loader:
        in_ids = batch["input_ids"].to("cuda", non_blocking=True)
        attn = batch["attention_mask"].to("cuda", non_blocking=True)
        labs = batch["labels"].to("cuda", non_blocking=True)
        t_out = teacher(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
        s_out = student(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
        loss, ce, kl, _sl, cos_m = compute_composite_loss(
            s_out.logits, t_out.logits, labs,
            s_out.hidden_states[STUDENT_SENSOR_IDX + 1],
            t_out.hidden_states[TEACHER_SENSOR_IDX + 1],
            attn,
        )
        tot_l += float(loss.item())
        tot_ce += float(ce.item())
        tot_kl += float(kl.item())
        tot_cos += float(cos_m.item())
        n_b += 1
    student.train()
    d = max(1, n_b)
    return {{
        "val_loss": round(tot_l / d, 4),
        "val_ce": round(tot_ce / d, 4),
        "val_kl": round(tot_kl / d, 4),
        "val_sensor_cos": round(tot_cos / d, 4),
    }}


def save_best_student_hf():
    student.save_pretrained(str(best_student_dir), safe_serialization=True)
    tok_52k.save_pretrained(str(best_student_dir))
    print(f"  [Best Model] Updated best_student_hf (best_val_loss={{best_val_loss:.4f}})", flush=True)


t_train0 = time.perf_counter()
init_eval = evaluate_student()
print(
    f"[Stage-14B Remote] Init Val: val_loss={{init_eval['val_loss']:.4f}} | "
    f"val_ce={{init_eval['val_ce']:.4f}} | val_kl={{init_eval['val_kl']:.4f}} | "
    f"sensor_cos={{init_eval['val_sensor_cos']:.4f}}",
    flush=True,
)

student.train()
optimizer.zero_grad(set_to_none=True)

for epoch in range(start_epoch, EPOCHS):
    acc_loss = acc_ce = acc_kl = acc_cos = 0.0
    acc_count = 0
    for b_idx, batch in enumerate(train_loader):
        in_ids = batch["input_ids"].to("cuda", non_blocking=True)
        attn = batch["attention_mask"].to("cuda", non_blocking=True)
        labs = batch["labels"].to("cuda", non_blocking=True)

        with torch.no_grad():
            t_out = teacher(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
            t_logits = t_out.logits
            h_t_sens = t_out.hidden_states[TEACHER_SENSOR_IDX + 1]

        s_out = student(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
        h_s_sens = s_out.hidden_states[STUDENT_SENSOR_IDX + 1]
        loss, ce, kl, _sl, cos_m = compute_composite_loss(
            s_out.logits, t_logits, labs, h_s_sens, h_t_sens, attn
        )
        (loss / GRAD_ACCUM_STEPS).backward()

        acc_loss += float(loss.item())
        acc_ce += float(ce.item())
        acc_kl += float(kl.item())
        acc_cos += float(cos_m.item())
        acc_count += 1

        is_step = ((b_idx + 1) % GRAD_ACCUM_STEPS == 0) or ((b_idx + 1) == len(train_loader))
        if is_step:
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            # Print every 10 steps with flush=True for live monitoring
            if global_step % 10 == 0 or global_step == 1:
                cur_lr = scheduler.get_last_lr()[0]
                el_min = (time.perf_counter() - t_train0) / 60.0
                rec_log = {{
                    "step": global_step,
                    "epoch": epoch + 1,
                    "loss": round(acc_loss / max(1, acc_count), 4),
                    "ce": round(acc_ce / max(1, acc_count), 4),
                    "kl": round(acc_kl / max(1, acc_count), 4),
                    "sensor_cos": round(acc_cos / max(1, acc_count), 4),
                    "lr": round(cur_lr, 7),
                }}
                train_history.append(rec_log)
                print(
                    f"  [Ep {{epoch + 1}}/{{EPOCHS}} | Step {{global_step}}/{{total_opt_steps}}] "
                    f"loss={{rec_log['loss']:.4f}} ce={{rec_log['ce']:.4f}} kl={{rec_log['kl']:.4f}} "
                    f"sens_cos={{rec_log['sensor_cos']:.4f}} lr={{cur_lr:.2e}} ({{el_min:.1f}} min)",
                    flush=True,
                )
                acc_loss = acc_ce = acc_kl = acc_cos = 0.0
                acc_count = 0

            if drive_mounted and (global_step % CKPT_EVERY_STEPS == 0):
                tmp_p = ckpt_path.with_suffix(".pt.tmp")
                torch.save(
                    {{
                        "epoch": epoch,
                        "global_step": global_step,
                        "best_val_loss": best_val_loss,
                        "train_history": train_history,
                        "student_state_dict": {{k: v.detach().cpu() for k, v in student.state_dict().items()}},
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                    }},
                    tmp_p,
                )
                os.replace(tmp_p, ckpt_path)
                print(f"  [Checkpoint] Saved to Drive (step={{global_step}})", flush=True)

    ev = evaluate_student()
    print(
        f"[Stage-14B Remote] Epoch {{epoch + 1}}/{{EPOCHS}} Val: val_loss={{ev['val_loss']:.4f}} | "
        f"val_ce={{ev['val_ce']:.4f}} | val_kl={{ev['val_kl']:.4f}} | val_sensor_cos={{ev['val_sensor_cos']:.4f}}",
        flush=True,
    )
    if ev["val_loss"] < best_val_loss:
        best_val_loss = ev["val_loss"]
        save_best_student_hf()

if not (best_student_dir / "config.json").exists():
    save_best_student_hf()

train_elapsed_min = round((time.perf_counter() - t_train0) / 60.0, 2)
final_eval = evaluate_student()
del teacher, student, optimizer, scheduler
gc.collect()
torch.cuda.empty_cache()

# -----------------------------------------------------------------------------
# Step 5/6: Refit Student 6-Class Triage MLP & Mid-Layer 4KiB Friction Sensor
# -----------------------------------------------------------------------------
print("[Stage-14B Remote] Step 5/6: Refitting student FP16 Triage MLP & layer_16 4KiB sensor...", flush=True)
tok_best = AutoTokenizer.from_pretrained(str(best_student_dir))
best_model = Qwen3ForCausalLM.from_pretrained(str(best_student_dir), torch_dtype=torch.float16).eval().to("cuda")
best_model.config.use_cache = False

TRIAGE_SYS = triage_calib["triage_system_prompt"]
TRIG_TOK = triage_calib["triage_trigger_token"]
TRIG_ID = int(triage_calib["triage_trigger_id"])


def format_triage_raw_prompt(sample):
    parts = [f"L1_SIGNAL: {{sample['l1_status']}}", f"L2_STATUS: {{sample['l2_status']}}"]
    if sample.get("missing_symbols"):
        parts.append(f"[MISSING_SYMBOLS_IN_L2]: {{', '.join(sample['missing_symbols'])}}")
    if str(sample.get("l2_snippet", "")).strip():
        parts.append(f"L2_SNIPPET:\\n{{str(sample['l2_snippet']).strip()[:900]}}")
    parts.append(f"USER_QUERY: {{str(sample['user_query']).strip()}}")
    msgs = [{{"role": "system", "content": TRIAGE_SYS}}, {{"role": "user", "content": "\\n".join(parts)}}]
    return tok_best.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + TRIG_TOK


@torch.no_grad()
def extract_student_features(samples, capture_layer_idx):
    h_norm_list, h_sens_list = [], []
    for s in samples:
        raw_p = format_triage_raw_prompt(s)
        ids = tok_best.encode(raw_p, add_special_tokens=False)
        assert ids[-1] == TRIG_ID
        inp = torch.tensor([ids], dtype=torch.long, device="cuda")
        out = best_model(input_ids=inp, output_hidden_states=True)
        h_norm_list.append(out.hidden_states[-1][0, -1, :].float().cpu().numpy())
        h_sens_list.append(out.hidden_states[capture_layer_idx + 1][0, -1, :].float().cpu().numpy())
    return np.stack(h_norm_list, axis=0), np.stack(h_sens_list, axis=0)


tr_triage, va_triage = triage_calib["triage_train"], triage_calib["triage_val"]
X_tr_hn, _ = extract_student_features(tr_triage, STUDENT_SENSOR_IDX)
X_va_hn, _ = extract_student_features(va_triage, STUDENT_SENSOR_IDX)
y_tr = np.asarray([int(s["label"]) for s in tr_triage], dtype=np.int64)
y_va = np.asarray([int(s["label"]) for s in va_triage], dtype=np.int64)

torch.manual_seed(SEED)
mlp = nn.Sequential(nn.Linear(X_tr_hn.shape[1], 256), nn.ReLU(), nn.Linear(256, 6)).to("cuda")
opt_mlp = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-3)
sched_mlp = torch.optim.lr_scheduler.CosineAnnealingLR(opt_mlp, T_max=220)
xt = torch.tensor(X_tr_hn, dtype=torch.float32, device="cuda")
yt = torch.tensor(y_tr, dtype=torch.long, device="cuda")
xv = torch.tensor(X_va_hn, dtype=torch.float32, device="cuda")
yv = torch.tensor(y_va, dtype=torch.long, device="cuda")

best_mlp_acc = -1.0
best_mlp_state = None
for _ep in range(220):
    mlp.train()
    opt_mlp.zero_grad()
    F.cross_entropy(mlp(xt), yt).backward()
    opt_mlp.step()
    sched_mlp.step()
    mlp.eval()
    with torch.no_grad():
        acc_v = float((mlp(xv).argmax(dim=-1) == yv).float().mean().item())
        if acc_v >= best_mlp_acc:
            best_mlp_acc = acc_v
            best_mlp_state = {{k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}}

W1_f16 = best_mlp_state["0.weight"].numpy().astype(np.float16)
b1_f16 = best_mlp_state["0.bias"].numpy().astype(np.float16)
W2_f16 = best_mlp_state["2.weight"].numpy().astype(np.float16)
b2_f16 = best_mlp_state["2.bias"].numpy().astype(np.float16)
va_mid = np.maximum(0.0, X_va_hn @ W1_f16.astype(np.float32).T + b1_f16.astype(np.float32))
va_logits = va_mid @ W2_f16.astype(np.float32).T + b2_f16.astype(np.float32)
triage_val_acc_f16 = float(np.mean(np.argmax(va_logits, axis=-1) == y_va))

tr_fric, va_fric = triage_calib["friction_train"], triage_calib["friction_val"]
_, F_tr = extract_student_features(tr_fric, STUDENT_SENSOR_IDX)
_, F_va = extract_student_features(va_fric, STUDENT_SENSOR_IDX)
yf_tr = np.asarray([int(s["friction_label"]) for s in tr_fric], dtype=np.int64)
yf_va = np.asarray([int(s["friction_label"]) for s in va_fric], dtype=np.int64)

mu_r = np.mean(F_tr[yf_tr == 1].astype(np.float64), axis=0)
mu_b = np.mean(F_tr[yf_tr == 0].astype(np.float64), axis=0)
diff_v = mu_r - mu_b
r_hat_f16 = (diff_v / max(1e-8, float(np.linalg.norm(diff_v)))).astype(np.float16)
r_eval = r_hat_f16.astype(np.float32)


def compute_auroc(scores, labels):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    diff = pos[:, None] - neg[None, :]
    return float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)) / float(len(pos) * len(neg))


s_tr_f, s_tr_b = F_tr[yf_tr == 1] @ r_eval, F_tr[yf_tr == 0] @ r_eval
s_va_f, s_va_b = F_va[yf_va == 1] @ r_eval, F_va[yf_va == 0] @ r_eval
sensor_train_auroc = compute_auroc(np.concatenate([s_tr_f, s_tr_b]), np.concatenate([np.ones(len(s_tr_f)), np.zeros(len(s_tr_b))]))
sensor_val_auroc = compute_auroc(np.concatenate([s_va_f, s_va_b]), np.concatenate([np.ones(len(s_va_f)), np.zeros(len(s_va_b))]))

b_p95, f_p10 = float(np.quantile(s_tr_b, 0.95)), float(np.quantile(s_tr_f, 0.10))
cand_ts = np.unique(np.concatenate([s_tr_b, s_tr_f]))
mid_ts = 0.5 * (cand_ts[:-1] + cand_ts[1:])
best_tau1 = float(0.5 * (b_p95 + f_p10)) if f_p10 > b_p95 else float(mid_ts[int(np.argmax([np.mean(s_tr_f >= t) + np.mean(s_tr_b < t) for t in mid_ts]))])
span = max(0.25, float(np.std(s_tr_f)))
tau1 = float(np.float16(best_tau1))
tau2 = float(np.float16(max(float(np.quantile(s_tr_f, 0.45)), tau1 + 0.35 * span)))
tau3 = float(np.float16(max(float(np.quantile(s_tr_f, 0.75)), tau2 + 0.35 * span)))
if not (tau1 < tau2 < tau3):
    tau2, tau3 = float(np.float16(tau1 + 0.5)), float(np.float16(tau1 + 1.0))

npz_path = LOCAL_WORKDIR / "triage_and_sensor_v03.npz"
np.savez(
    npz_path,
    W1=W1_f16,
    b1=b1_f16,
    W2=W2_f16,
    b2=b2_f16,
    r_hat_f16=r_hat_f16,
    friction_thresholds=np.asarray([tau1, tau2, tau3], dtype=np.float32),
    student_sensor_layer_idx=np.asarray([STUDENT_SENSOR_IDX], dtype=np.int64),
)

# Re-save best_model strictly in FP16 SafeTensors
best_model.save_pretrained(str(best_student_dir), safe_serialization=True)
tok_best.save_pretrained(str(best_student_dir))
del best_model
torch.cuda.empty_cache()

distill_report = {{
    "model_codename": surgery_plan["model_codename"],
    "exact_param_count": surgery_plan["exact_param_count"],
    "student_sensor_layer_idx": STUDENT_SENSOR_IDX,
    "gpu_name": gpu_name,
    "train_dtype": str(TRAIN_DTYPE),
    "epochs": EPOCHS,
    "global_step": global_step,
    "train_elapsed_min": train_elapsed_min,
    "total_remote_elapsed_min": round((time.perf_counter() - t_global0) / 60.0, 2),
    "init_eval": init_eval,
    "final_eval": final_eval,
    "best_val_loss": round(float(best_val_loss), 4),
    "triage_mlp_val_acc_f16": round(triage_val_acc_f16, 4),
    "sensor_vector_bytes_fp16": int(r_hat_f16.nbytes),
    "sensor_train_auroc": round(sensor_train_auroc, 4),
    "sensor_val_auroc": round(sensor_val_auroc, 4),
    "sensor_thresholds": [round(tau1, 4), round(tau2, 4), round(tau3, 4)],
    "sensor_val_benign_clean_rate": round(float(np.mean(s_va_b < tau1)), 4),
    "sensor_val_friction_trigger_rate": round(float(np.mean(s_va_f >= tau1)), 4),
    "train_history": train_history,
}}
report_path = LOCAL_WORKDIR / "distill_report.json"
report_path.write_text(json.dumps(distill_report, indent=2, ensure_ascii=False), encoding="utf-8")
print(
    f"[Stage-14B Remote] FP16 Refit Done: triage_val_acc={{triage_val_acc_f16*100:.2f}}% | "
    f"sensor_val_AUROC={{sensor_val_auroc:.4f}}",
    flush=True,
)

# -----------------------------------------------------------------------------
# Step 6/6: Package FP16 ZIP, Compute SHA-256 & Commit to Drive (Route A)
# -----------------------------------------------------------------------------
print("[Stage-14B Remote] Step 6/6: Packaging FP16 SafeTensors ZIP & computing SHA-256...", flush=True)
out_zip_local = LOCAL_WORKDIR / OUTPUT_ZIP_NAME
with zipfile.ZipFile(out_zip_local, "w") as zf:
    for p in sorted(best_student_dir.rglob("*")):
        if p.is_file():
            comp = zipfile.ZIP_STORED if p.suffix == ".safetensors" else zipfile.ZIP_DEFLATED
            zf.write(p, arcname=f"best_student_hf/{{p.relative_to(best_student_dir).as_posix()}}", compress_type=comp)
    zf.write(npz_path, arcname="triage_and_sensor_v03.npz", compress_type=zipfile.ZIP_DEFLATED)
    zf.write(bundle_extract_dir / "surgery_plan.json", arcname="surgery_plan.json", compress_type=zipfile.ZIP_DEFLATED)
    zf.write(report_path, arcname="distill_report.json", compress_type=zipfile.ZIP_DEFLATED)

size_bytes = out_zip_local.stat().st_size
size_gb = size_bytes / (1024 ** 3)
assert size_bytes > int(1.5 * (1024 ** 3)), f"Output ZIP too small: {{size_gb:.2f}} GB"

h_sha = hashlib.sha256()
with out_zip_local.open("rb") as f:
    while True:
        chunk = f.read(8 * 1024 * 1024)
        if not chunk:
            break
        h_sha.update(chunk)
zip_sha256 = h_sha.hexdigest()
out_sha_local = LOCAL_WORKDIR / OUTPUT_SHA_NAME
out_sha_local.write_text(f"{{zip_sha256}}  {{OUTPUT_ZIP_NAME}}\\n", encoding="utf-8")

distill_report["output_zip_size_bytes"] = size_bytes
distill_report["output_zip_size_gb"] = round(size_gb, 4)
distill_report["output_zip_sha256"] = zip_sha256
report_path.write_text(json.dumps(distill_report, indent=2, ensure_ascii=False), encoding="utf-8")

route_a_ok = False
if drive_mounted:
    try:
        out_zip_drive = DRIVE_WORKDIR / OUTPUT_ZIP_NAME
        out_sha_drive = DRIVE_WORKDIR / OUTPUT_SHA_NAME
        out_rep_drive = DRIVE_WORKDIR / "distill_report.json"
        out_npz_drive = DRIVE_WORKDIR / "triage_and_sensor_v03.npz"
        print(f"[Stage-14B Remote] Route A: Copying {{size_gb:.2f}} GB ZIP to Drive ({{out_zip_drive}})...", flush=True)
        shutil.copyfile(out_zip_local, out_zip_drive)
        shutil.copyfile(report_path, out_rep_drive)
        shutil.copyfile(npz_path, out_npz_drive)
        # Write .sha256 LAST as an atomic completion sentinel for the local PC poller
        shutil.copyfile(out_sha_local, out_sha_drive)
        assert out_zip_drive.exists() and out_zip_drive.stat().st_size == size_bytes
        if hasattr(os, "sync"):
            os.sync()
        time.sleep(5)
        route_a_ok = True
        print("ROUTE_A_DRIVE_COMMITTED=1", flush=True)
    except Exception as exc:
        print(f"[Stage-14B Remote] Route A Drive copy failed ({{exc}}); Route B fallback will be used.", flush=True)

print(f"STAGE14B_REMOTE_DONE=1 SIZE_BYTES={{size_bytes}} SHA256={{zip_sha256}} ROUTE_A={{int(route_a_ok)}}", flush=True)
'''


# =============================================================================
# Main Headless Orchestrator with Guaranteed `try ... finally: colab stop`
# =============================================================================


def run_colab_stage14_auto(
    *,
    bundle_zip: Path = DEFAULT_BUNDLE_ZIP,
    out_dir: Path = DEFAULT_OUT_DIR,
    gdrive_dir: Path = DEFAULT_GDRIVE_DIR,
    session_name: str = DEFAULT_SESSION_NAME,
    gpu_priority: Sequence[str] = DEFAULT_GPU_PRIORITY,
    force_colab: bool = False,
    colab_exe_path: str | Path | None = None,
    cmd_runner: CmdRunnerFn = default_cmd_runner,
    drive_sentinel_wait_sec: float = 90.0,
    drive_zip_sync_timeout_sec: float = 1200.0,
    chunk_size_mb: int = 96,
    epochs: int = 2,
    enable_drivemount: bool = False,
) -> dict[str, Any]:
    """Run headless Google Colab GPU distillation with guaranteed `finally:` teardown and CU audit."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_zip = out_dir / OUTPUT_ZIP_NAME
    out_sha = out_dir / OUTPUT_SHA_NAME
    audit_path = out_dir / "colab_execution_audit.json"

    # 1. Check existing verified local artifact (avoid redundant CU charges)
    if not force_colab:
        ok_local, info_local = verify_cached_distilled_zip(out_zip, out_sha)
        if ok_local:
            print(
                f"[Track 14B-1] Existing verified distilled ZIP found locally -> skipping Colab "
                f"({info_local['size_gb']} GB, sha256={info_local['sha256'][:16]}...)",
                flush=True,
            )
            cached_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
            cached_audit["reused_local_cache"] = True
            cached_audit["output_zip"] = info_local
            audit_path.write_text(json.dumps(cached_audit, indent=2, ensure_ascii=False), encoding="utf-8")
            return cached_audit

        # Also check if already synced in G:\マイドライブ\engram_kernel_stage14
        gd_zip = gdrive_dir / OUTPUT_ZIP_NAME
        gd_sha = gdrive_dir / OUTPUT_SHA_NAME
        ok_gd, info_gd = verify_cached_distilled_zip(gd_zip, gd_sha)
        if ok_gd:
            print(
                f"[Track 14B-1] Verified distilled ZIP found in Google Drive ({gd_zip}) -> copying locally...",
                flush=True,
            )
            shutil.copyfile(gd_zip, out_zip)
            shutil.copyfile(gd_sha, out_sha)
            for aux in ("distill_report.json", "triage_and_sensor_v03.npz"):
                if (gdrive_dir / aux).exists():
                    shutil.copyfile(gdrive_dir / aux, out_dir / aux)
            ok_copied, info_copied = verify_cached_distilled_zip(out_zip, out_sha)
            assert ok_copied, f"Copy from GDrive failed verification: {info_copied}"
            cached_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
            cached_audit["reused_gdrive_cache"] = True
            cached_audit["output_zip"] = info_copied
            audit_path.write_text(json.dumps(cached_audit, indent=2, ensure_ascii=False), encoding="utf-8")
            return cached_audit

    assert bundle_zip.exists(), f"Missing Stage-14A bundle ZIP: {bundle_zip}"
    colab_exe = str(resolve_colab_exe(colab_exe_path))

    def _colab_cmd(*args: str) -> list[str]:
        # Hard Invariant: `--auth=oauth2` MUST precede subcommand
        return [colab_exe, "--auth=oauth2", *args]

    # 2. Pre-flight OAuth2 check & CU balance capture
    t_start = time.perf_counter()
    res_usage_before = cmd_runner(_colab_cmd("usage"), 30.0, False)
    usage_before_combined = (res_usage_before.stdout + "\n" + res_usage_before.stderr).strip()
    if (
        res_usage_before.returncode != 0
        or "enter the authorization code" in usage_before_combined.lower()
        or "to authorize colab-cli" in usage_before_combined.lower()
    ):
        raise RuntimeError(
            "Google Colab CLI が未認証です。AUTH-COLAB-CLI.bat を一度実行して OAuth2 ログインを完了してから再実行してください。"
        )

    cu_before = parse_cu_balance_from_usage(usage_before_combined)
    print(
        f"[Track 14B-1] Colab OAuth2 OK | cu_before={cu_before} | raw={mask_sensitive_text(res_usage_before.stdout.strip())[:120]}",
        flush=True,
    )

    session_created = False
    session_stopped = False
    chosen_gpu: str | None = None
    drive_mounted = False
    collection_route = "unknown"
    remote_stdout_tail = ""
    stop_output_masked = ""
    sessions_after_masked = ""
    remaining_sessions = -1
    target_still_present = True
    error_during_run: str | None = None

    with tempfile.TemporaryDirectory(prefix="ek_stage14b_remote_") as tmp_dir:
        remote_script_path = Path(tmp_dir) / "remote_stage14b_distill.py"
        remote_script_path.write_text(
            build_headless_remote_distill_script(epochs=epochs),
            encoding="utf-8",
        )

        try:
            # 3. Allocate GPU session (L4 -> A100 -> T4 fallback)
            gpu_errors: list[str] = []
            for gpu in gpu_priority:
                print(f"[Track 14B-1] Creating Colab session '{session_name}' with --gpu {gpu}...", flush=True)
                session_created = True  # Mark BEFORE/ON invocation so finally ALWAYS cleans up
                res_new = cmd_runner(_colab_cmd("new", "-s", session_name, "--gpu", gpu), 180.0, False)
                if res_new.returncode == 0:
                    chosen_gpu = gpu
                    print(f"[Track 14B-1] Allocated GPU={gpu} on session '{session_name}'.", flush=True)
                    break
                err_txt = mask_sensitive_text((res_new.stdout + "\n" + res_new.stderr).strip())
                gpu_errors.append(f"{gpu}: {err_txt[:220]}")
                print(f"[Track 14B-1] GPU={gpu} unavailable ({err_txt[:140]}), trying next...", flush=True)
                # Ensure no half-started session lingers before next attempt
                cmd_runner(_colab_cmd("stop", "-s", session_name), 60.0, False)
                session_created = False

            if chosen_gpu is None:
                raise RuntimeError(f"Failed to allocate any Colab GPU ({list(gpu_priority)}): {gpu_errors}")

            # 4. Upload 0.672 MB bundle directly to VM
            print(f"[Track 14B-1] Uploading bundle ({bundle_zip.stat().st_size / 1024:.1f} KB)...", flush=True)
            res_up = cmd_runner(
                _colab_cmd("upload", "-s", session_name, str(bundle_zip), "/content/stage14_colab_bundle.zip"),
                120.0,
                False,
            )
            if res_up.returncode != 0:
                raise RuntimeError(f"colab upload failed: {mask_sensitive_text(res_up.stderr or res_up.stdout)}")

            # 5. Drive mount disabled by default in headless mode because Colab's `dfs_ephemeral`
            # (`record=false`) forces a per-VM browser OAuth popup via `webbrowser.open()`.
            # Route B (`colab upload` + chunked `colab download`) uses the permanent OS keyring
            # `refresh_token` with zero browser interaction.
            if enable_drivemount:
                print("[Track 14B-1] Attempting `colab drivemount /content/drive` (Route A)...", flush=True)
                res_dm = cmd_runner(_colab_cmd("drivemount", "-s", session_name, "/content/drive"), 120.0, False)
                if res_dm.returncode == 0:
                    drive_mounted = True
                    print("[Track 14B-1] Drive mounted on Colab VM -> Route A enabled.", flush=True)
                else:
                    drive_mounted = False
                    print(
                        f"[Track 14B-1] Drive mount unavailable ({mask_sensitive_text(res_dm.stderr or res_dm.stdout)[:120]}) "
                        "-> will use Route B (96 MB chunked direct download).",
                        flush=True,
                    )
            else:
                drive_mounted = False
                print(
                    "[Track 14B-1] Headless zero-popup mode (enable_drivemount=False) "
                    "-> skipping `colab drivemount` (using Route B direct download).",
                    flush=True,
                )

            # 6. Execute headless distillation with `--timeout 0` (unlimited)
            print("[Track 14B-1] Launching headless distillation (`colab exec --timeout 0`)...", flush=True)
            res_exec = cmd_runner(
                _colab_cmd("exec", "-s", session_name, "-f", str(remote_script_path), "--timeout", "0"),
                None,
                True,
            )
            remote_stdout_tail = mask_sensitive_text(res_exec.stdout[-2000:])
            if res_exec.returncode != 0 or "STAGE14B_REMOTE_DONE=1" not in res_exec.stdout:
                raise RuntimeError(
                    f"Remote distillation failed (rc={res_exec.returncode}): "
                    f"{mask_sensitive_text((res_exec.stderr or res_exec.stdout)[-800:])}"
                )

            route_a_committed = "ROUTE_A_DRIVE_COMMITTED=1" in res_exec.stdout

            # 7. Download lightweight metadata files directly from VM
            for remote_fn, local_dst in (
                ("/content/stage14_work/distill_report.json", out_dir / "distill_report.json"),
                ("/content/stage14_work/triage_and_sensor_v03.npz", out_dir / "triage_and_sensor_v03.npz"),
                (f"/content/stage14_work/{OUTPUT_SHA_NAME}", out_sha),
            ):
                res_dl = cmd_runner(_colab_cmd("download", "-s", session_name, remote_fn, str(local_dst)), 120.0, False)
                if res_dl.returncode != 0:
                    raise RuntimeError(f"Failed to download {remote_fn}: {mask_sensitive_text(res_dl.stderr or res_dl.stdout)}")

            expected_sha = parse_sha256_file(out_sha)

            # 8. Dual-Route ZIP Collection
            # Probe whether Route A Google Drive desktop sync sees the tiny .sha256 sentinel
            use_route_a = False
            if route_a_committed and gdrive_dir.exists():
                gd_sha = gdrive_dir / OUTPUT_SHA_NAME
                deadline_sent = time.perf_counter() + float(drive_sentinel_wait_sec)
                print(
                    f"[Track 14B-1] Checking Route A sentinel on {gd_sha} (up to {drive_sentinel_wait_sec:.0f}s)...",
                    flush=True,
                )
                while time.perf_counter() < deadline_sent:
                    if gd_sha.exists():
                        try:
                            if parse_sha256_file(gd_sha) == expected_sha:
                                use_route_a = True
                                break
                        except Exception:
                            pass
                    time.sleep(2.0)

            if use_route_a:
                collection_route = "route_a_gdrive_zero_cu_download"
                # Release GPU VM IMMEDIATELY so zero CU is billed during local PC Drive sync!
                print("[Track 14B-1] Route A confirmed! Stopping GPU VM immediately to save CU...", flush=True)
                res_stop_early = cmd_runner(_colab_cmd("stop", "-s", session_name), 60.0, False)
                stop_output_masked = mask_sensitive_text((res_stop_early.stdout + "\n" + res_stop_early.stderr).strip())
                session_stopped = True

                # Poll local G:\ until full ZIP matches expected SHA-256
                gd_zip = gdrive_dir / OUTPUT_ZIP_NAME
                deadline_zip = time.perf_counter() + float(drive_zip_sync_timeout_sec)
                synced = False
                while time.perf_counter() < deadline_zip:
                    if gd_zip.exists() and gd_zip.stat().st_size > MIN_VALID_ZIP_BYTES:
                        try:
                            if compute_file_sha256(gd_zip) == expected_sha:
                                synced = True
                                break
                        except OSError:
                            pass
                    time.sleep(5.0)
                if not synced:
                    raise TimeoutError(f"Timed out waiting for GDrive ZIP sync at {gd_zip}")
                shutil.copyfile(gd_zip, out_zip)
            else:
                # Route B: 96 MB chunked direct download from VM before stopping VM
                collection_route = "route_b_chunked_direct_download"
                print(
                    f"[Track 14B-1] Using Route B: splitting remote ZIP into {chunk_size_mb} MB chunks...",
                    flush=True,
                )
                split_script = Path(tmp_dir) / "remote_split.py"
                split_script.write_text(
                    f"""
import json
from pathlib import Path
src = Path('/content/stage14_work/{OUTPUT_ZIP_NAME}')
cdir = Path('/content/stage14_work/chunks')
cdir.mkdir(parents=True, exist_ok=True)
chunk_bytes = {int(chunk_size_mb)} * 1024 * 1024
parts = []
with src.open('rb') as f:
    idx = 0
    while True:
        buf = f.read(chunk_bytes)
        if not buf:
            break
        p = cdir / f'part_{{idx:03d}}.bin'
        p.write_bytes(buf)
        parts.append(p.name)
        idx += 1
print('CHUNK_MANIFEST=' + json.dumps(parts), flush=True)
""",
                    encoding="utf-8",
                )
                res_sp = cmd_runner(
                    _colab_cmd("exec", "-s", session_name, "-f", str(split_script), "--timeout", "0"),
                    300.0,
                    False,
                )
                if res_sp.returncode != 0:
                    raise RuntimeError(f"Remote chunk split failed: {mask_sensitive_text(res_sp.stderr or res_sp.stdout)}")
                m_parts = re.search(r"CHUNK_MANIFEST=(\[.*?\])", res_sp.stdout)
                assert m_parts is not None, f"Missing CHUNK_MANIFEST in output: {res_sp.stdout[-300:]}"
                part_names = json.loads(m_parts.group(1))
                local_chunks_dir = Path(tmp_dir) / "chunks"
                local_chunks_dir.mkdir(parents=True, exist_ok=True)

                for i_p, pname in enumerate(part_names):
                    lp = local_chunks_dir / pname
                    print(f"  [Route B] Downloading chunk {i_p + 1}/{len(part_names)}: {pname}...", flush=True)
                    last_err = ""
                    dl_ok = False
                    for attempt in range(1, 4):
                        res_cp = cmd_runner(
                            _colab_cmd("download", "-s", session_name, f"/content/stage14_work/chunks/{pname}", str(lp)),
                            600.0,
                            False,
                        )
                        if res_cp.returncode == 0 and lp.exists() and lp.stat().st_size > 0:
                            dl_ok = True
                            break
                        last_err = mask_sensitive_text(res_cp.stderr or res_cp.stdout)
                        print(f"    [Route B] Retry {attempt}/3 for {pname}: {last_err[:140]}", flush=True)
                        time.sleep(3.0)
                    if not dl_ok:
                        raise RuntimeError(f"Failed downloading {pname} after 3 retries: {last_err}")

                with out_zip.open("wb") as fout:
                    for pname in part_names:
                        with (local_chunks_dir / pname).open("rb") as fin:
                            shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)

            # Verify final assembled/copied ZIP SHA-256 & size
            ok_final, info_final = verify_cached_distilled_zip(out_zip, out_sha)
            assert ok_final, f"Collected distilled ZIP failed verification: {info_final}"

        except BaseException as exc:
            error_during_run = f"{type(exc).__name__}: {mask_sensitive_text(str(exc))}"
            raise
        finally:
            # GUARANTEED AUTO-TEARDOWN (Normal exit, Exception, or KeyboardInterrupt)
            if session_created and not session_stopped:
                try:
                    print(f"[Track 14B-1/finally] Stopping Colab session '{session_name}'...", flush=True)
                    res_stop = cmd_runner(_colab_cmd("stop", "-s", session_name), 60.0, False)
                    stop_output_masked = mask_sensitive_text((res_stop.stdout + "\n" + res_stop.stderr).strip())
                    session_stopped = True
                except Exception as stop_exc:
                    stop_output_masked = f"stop_error: {mask_sensitive_text(str(stop_exc))}"

            # Verify 0 residual sessions
            try:
                res_sess = cmd_runner(_colab_cmd("sessions"), 30.0, False)
                sessions_after_masked = mask_sensitive_text((res_sess.stdout + "\n" + res_sess.stderr).strip())
                target_still_present, remaining_sessions = parse_active_session_names(
                    res_sess.stdout, session_name
                )
            except Exception as sess_exc:
                sessions_after_masked = f"sessions_check_error: {mask_sensitive_text(str(sess_exc))}"

            # Capture cu_after
            cu_after: float | None = None
            try:
                res_usage_after = cmd_runner(_colab_cmd("usage"), 30.0, False)
                cu_after = parse_cu_balance_from_usage(res_usage_after.stdout + "\n" + res_usage_after.stderr)
            except Exception:
                cu_after = None

            cu_consumed = (
                round(float(cu_before) - float(cu_after), 4)
                if (cu_before is not None and cu_after is not None)
                else None
            )

            distill_rep_data: dict[str, Any] = {}
            if (out_dir / "distill_report.json").exists():
                try:
                    distill_rep_data = json.loads((out_dir / "distill_report.json").read_text(encoding="utf-8"))
                except Exception:
                    pass

            audit_record: dict[str, Any] = {
                "stage": "Stage-14B-Track-14B-1",
                "session_name": session_name,
                "chosen_gpu": chosen_gpu,
                "drive_mounted": drive_mounted,
                "collection_route": collection_route,
                "session_stopped_in_finally": session_stopped,
                "target_session_still_present": target_still_present,
                "remaining_sessions_count": remaining_sessions,
                "sessions_after_output": sessions_after_masked,
                "stop_output": stop_output_masked,
                "cu_before": cu_before,
                "cu_after": cu_after,
                "cu_consumed": cu_consumed,
                "total_wall_min": round((time.perf_counter() - t_start) / 60.0, 2),
                "error": error_during_run,
                "distill_report": distill_rep_data,
                "remote_stdout_tail": remote_stdout_tail,
            }
            if out_zip.exists() and out_sha.exists():
                ok_z, info_z = verify_cached_distilled_zip(out_zip, out_sha)
                audit_record["output_zip_verified"] = ok_z
                audit_record["output_zip"] = info_z

            audit_path.write_text(json.dumps(audit_record, indent=2, ensure_ascii=False), encoding="utf-8")

    assert not target_still_present, f"Colab session '{session_name}' still present after stop! {sessions_after_masked}"
    assert remaining_sessions == 0, f"Residual Colab sessions detected ({remaining_sessions}): {sessions_after_masked}"
    return audit_record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-14B / Stage-14C / Stage-14D Headless Colab GPU Distillation")
    parser.add_argument("--stage14c", action="store_true", help="Run Stage-14C dual-candidate (2048/Copy-3x/QAT) distillation")
    parser.add_argument("--stage14d", action="store_true", help="Run Stage-14D zero-popup EK-1.16B-52K-v2 embed-frozen KL-anchor distillation")
    parser.add_argument("--plan-keys", type=str, default=None, help="Comma-separated Stage-14C plan keys (e.g. ek1b_v2,ek116b)")
    parser.add_argument("--bundle-zip", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--gdrive-dir", type=str, default=str(DEFAULT_GDRIVE_DIR))
    parser.add_argument("--session", type=str, default=None)
    parser.add_argument("--gpu-priority", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--effective-batch-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-rounds", type=int, default=8, help="Stage-14D max GPU allocation polling rounds")
    parser.add_argument("--poll-interval-sec", type=float, default=180.0, help="Stage-14D polling interval between rounds (sec)")
    parser.add_argument(
        "--wait-for-adopt-sec",
        type=float,
        default=0.0,
        help="Optional post-polling wait for a Web-UI GPU to auto-adopt (default 0s for 100% browser-free execution).",
    )
    parser.add_argument("--adopt-existing", action="store_true", help="Enable auto-adopting active server-side GPU assignments")
    parser.add_argument("--no-local-xpu-fallback", action="store_true", help="Disable automatic local Intel Arc 140V XPU fallback on Colab HTTP 503")
    parser.add_argument("--force-colab", action="store_true")
    parser.add_argument(
        "--enable-drivemount",
        action="store_true",
        help="Opt-in to `colab drivemount` (disabled by default; strictly forbidden in Stage-14D).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.stage14d:
        assert not args.enable_drivemount, "Hard Invariant: --enable-drivemount is strictly forbidden in Stage-14D!"
        gpus = tuple(g.strip() for g in (args.gpu_priority or "L4,A100,G4,H100").split(",") if g.strip())
        sched = tuple(float(args.poll_interval_sec) for _ in range(max(1, int(args.max_rounds))))
        audit = run_colab_stage14d_auto(
            bundle_zip=Path(args.bundle_zip) if args.bundle_zip else DEFAULT_STAGE14D_BUNDLE_ZIP,
            out_dir=Path(args.out_dir) if args.out_dir else DEFAULT_STAGE14D_OUT_DIR,
            session_name=args.session or DEFAULT_STAGE14D_SESSION_NAME,
            gpu_priority=gpus,
            backoff_schedule=sched,
            force_colab=bool(args.force_colab),
            epochs=int(args.epochs),
            effective_batch_size=int(args.effective_batch_size),
            max_seq_len=int(args.max_seq_len),
            adopt_existing=bool(args.adopt_existing),
            wait_for_adopt_sec=float(args.wait_for_adopt_sec),
            cleanup_orphans_on_start=True,
            fallback_to_local_xpu=not bool(args.no_local_xpu_fallback),
        )
        print(
            json.dumps(
                {
                    "stage": audit.get("stage"),
                    "execution_backend": audit.get("execution_backend"),
                    "chosen_gpu": audit.get("chosen_gpu"),
                    "adopted_existing_session": audit.get("adopted_existing_session"),
                    "fallback_triggered": audit.get("fallback_triggered"),
                    "drive_mounted": audit.get("drive_mounted"),
                    "remaining_sessions_count": audit.get("remaining_sessions_count"),
                    "cu_before": audit.get("cu_before"),
                    "cu_after": audit.get("cu_after"),
                    "cu_consumed": audit.get("cu_consumed"),
                    "output_zip": audit.get("output_zip"),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    is_14c = bool(args.stage14c or args.plan_keys)
    if is_14c:
        pkeys = tuple(k.strip() for k in (args.plan_keys or "ek1b_v2,ek116b").split(",") if k.strip())
        gpus = tuple(g.strip() for g in (args.gpu_priority or "A100,L4,T4").split(",") if g.strip())
        audit = run_colab_stage14c_auto(
            bundle_zip=Path(args.bundle_zip) if args.bundle_zip else DEFAULT_STAGE14C_BUNDLE_ZIP,
            out_dir=Path(args.out_dir) if args.out_dir else DEFAULT_STAGE14C_OUT_DIR,
            gdrive_dir=Path(args.gdrive_dir),
            plan_keys=pkeys,
            session_name=args.session or DEFAULT_STAGE14C_SESSION_NAME,
            gpu_priority=gpus,
            force_colab=bool(args.force_colab),
            epochs=int(args.epochs),
            effective_batch_size=int(args.effective_batch_size),
            max_seq_len=int(args.max_seq_len),
            enable_drivemount=bool(args.enable_drivemount),
        )
        print(
            json.dumps(
                {
                    "stage": audit.get("stage"),
                    "chosen_gpu": audit.get("chosen_gpu"),
                    "remaining_sessions_count": audit.get("remaining_sessions_count"),
                    "cu_before": audit.get("cu_before"),
                    "cu_after": audit.get("cu_after"),
                    "cu_consumed": audit.get("cu_consumed"),
                    "candidates": {k: v.get("output_zip") for k, v in audit.get("candidates", {}).items()},
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    gpus = tuple(g.strip() for g in (args.gpu_priority or "L4,A100,T4").split(",") if g.strip())
    audit = run_colab_stage14_auto(
        bundle_zip=Path(args.bundle_zip) if args.bundle_zip else DEFAULT_BUNDLE_ZIP,
        out_dir=Path(args.out_dir) if args.out_dir else DEFAULT_OUT_DIR,
        gdrive_dir=Path(args.gdrive_dir),
        session_name=args.session or DEFAULT_SESSION_NAME,
        gpu_priority=gpus,
        force_colab=bool(args.force_colab),
        epochs=int(args.epochs),
        enable_drivemount=bool(args.enable_drivemount),
    )
    print(
        json.dumps(
            {
                "chosen_gpu": audit.get("chosen_gpu"),
                "collection_route": audit.get("collection_route"),
                "remaining_sessions_count": audit.get("remaining_sessions_count"),
                "cu_before": audit.get("cu_before"),
                "cu_after": audit.get("cu_after"),
                "cu_consumed": audit.get("cu_consumed"),
                "output_zip": audit.get("output_zip"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


# =============================================================================
# Stage-14C Track 14C-2: Length-Bucketed MAX_SEQ_LEN=2048 + Copy-Anchor 3.0x
# 4-Term Composite Distillation + Tail-15% INT4 FakeQuant STE + Dual-Candidate
# Single-Session Sequential Orchestrator with Immediate Per-Candidate Retrieval
# =============================================================================

DEFAULT_STAGE14C_BUNDLE_ZIP = POC_ROOT / ".cache" / "stage14c_colab_bundle" / "stage14c_colab_bundle.zip"
DEFAULT_STAGE14C_OUT_DIR = POC_ROOT / ".cache" / "stage14c_colab_out"
DEFAULT_STAGE14C_SESSION_NAME = "ek14c-distill"
DEFAULT_STAGE14C_GPU_PRIORITY: tuple[str, ...] = ("A100", "L4", "T4")

STAGE14C_PLAN_OUTPUT_SPECS: dict[str, dict[str, Any]] = {
    "ek1b_v2": {
        "zip_name": "ek_1b_52k_v2_distilled_fp16.zip",
        "sha_name": "ek_1b_52k_v2_distilled_fp16.sha256",
        "report_name": "distill_report_ek1b_v2.json",
        "npz_name": "triage_and_sensor_ek1b_v2.npz",
        "min_zip_bytes": int(1.5 * (1024 ** 3)),
    },
    "ek116b": {
        "zip_name": "ek_116b_52k_distilled_fp16.zip",
        "sha_name": "ek_116b_52k_distilled_fp16.sha256",
        "report_name": "distill_report_ek116b.json",
        "npz_name": "triage_and_sensor_ek116b.npz",
        "min_zip_bytes": int(1.7 * (1024 ** 3)),
    },
}


def verify_cached_zip_with_min_size(
    zip_path: Path,
    sha_path: Path,
    *,
    min_bytes: int = MIN_VALID_ZIP_BYTES,
) -> tuple[bool, dict[str, Any]]:
    if not (zip_path.exists() and sha_path.exists()):
        return False, {"reason": "missing_zip_or_sha256"}
    size_bytes = zip_path.stat().st_size
    if size_bytes <= min_bytes:
        return False, {"reason": "zip_too_small", "size_bytes": size_bytes, "min_bytes": min_bytes}
    expected_sha = parse_sha256_file(sha_path)
    actual_sha = compute_file_sha256(zip_path)
    if actual_sha != expected_sha:
        return False, {
            "reason": "sha256_mismatch",
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
        }
    return True, {
        "zip_path": str(zip_path),
        "size_bytes": size_bytes,
        "size_gb": round(size_bytes / (1024 ** 3), 4),
        "sha256": actual_sha,
    }


def build_stage14c_remote_distill_script(
    *,
    plan_key: str,
    remote_bundle_zip: str = "/content/stage14c_colab_bundle.zip",
    local_workdir: str = "/content/stage14c_work",
    drive_workdir: str = "/content/drive/MyDrive/engram_kernel_stage14",
    epochs: int = 2,
    learning_rate: float = 1.0e-4,
    effective_batch_size: int = 16,
    max_seq_len: int = 2048,
    copy_weight: float = 3.0,
    qat_tail_fraction: float = 0.15,
    qat_group_size: int = 128,
    seed: int = 20261226,
) -> str:
    """Build self-contained Stage-14C Colab remote training script for one candidate (`ek1b_v2` or `ek116b`).

    Reuses cached HF source weights, 52K tokenizer, and pre-tokenized Copy-Weighted dataset across
    sequential candidates inside a single Colab session so zero redundant download/tokenization occurs.
    """
    spec = STAGE14C_PLAN_OUTPUT_SPECS[plan_key]
    out_zip_name = spec["zip_name"]
    out_sha_name = spec["sha_name"]
    out_rep_name = spec["report_name"]
    out_npz_name = spec["npz_name"]
    min_zip_bytes = int(spec["min_zip_bytes"])

    return f'''# -*- coding: utf-8 -*-
"""Stage-14C Headless Colab GPU Runner: {plan_key} (MAX_SEQ_LEN={max_seq_len}, Copy-Anchor {copy_weight}x, 4-Term Loss, Tail-15% INT4 STE QAT)."""
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PLAN_KEY = {plan_key!r}
REMOTE_BUNDLE_ZIP = Path({remote_bundle_zip!r})
LOCAL_WORKDIR = Path({local_workdir!r})
DRIVE_WORKDIR = Path({drive_workdir!r})
OUTPUT_ZIP_NAME = {out_zip_name!r}
OUTPUT_SHA_NAME = {out_sha_name!r}
OUTPUT_REP_NAME = {out_rep_name!r}
OUTPUT_NPZ_NAME = {out_npz_name!r}
MIN_ZIP_BYTES = {min_zip_bytes}

EPOCHS = {int(epochs)}
LEARNING_RATE = {float(learning_rate)!r}
EFFECTIVE_BATCH_SIZE = {int(effective_batch_size)}
MAX_SEQ_LEN = {int(max_seq_len)}
COPY_WEIGHT = {float(copy_weight)!r}
QAT_TAIL_FRACTION = {float(qat_tail_fraction)!r}
QAT_GROUP_SIZE = {int(qat_group_size)}
ALPHA_CE = 0.50
ALPHA_KL = 0.50
ALPHA_HID = 0.20
ALPHA_SENSOR = 0.15
DISTILL_TEMP = 2.0
SEED = {int(seed)}

LOCAL_WORKDIR.mkdir(parents=True, exist_ok=True)
cand_workdir = LOCAL_WORKDIR / f"cand_{{PLAN_KEY}}"
if cand_workdir.exists():
    shutil.rmtree(cand_workdir)
cand_workdir.mkdir(parents=True, exist_ok=True)
t_global0 = time.perf_counter()

print(f"[Stage-14C Remote/{{PLAN_KEY}}] Step 1/6: Checking GPU & dependencies...", flush=True)
REQUIRED_PKGS = {{
    "torch": "torch",
    "transformers": "transformers>=4.51.0",
    "accelerate": "accelerate",
    "safetensors": "safetensors",
    "huggingface_hub": "huggingface_hub",
}}
missing = [spec for mod, spec in REQUIRED_PKGS.items() if importlib.util.find_spec(mod) is None]
if missing:
    print(f"[Stage-14C Remote/{{PLAN_KEY}}] Installing missing packages: {{missing}}", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

if subprocess.run(
    [sys.executable, "-c", "from transformers import Qwen3ForCausalLM"],
    capture_output=True,
    check=False,
).returncode != 0:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0"])

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

assert torch.cuda.is_available(), "CUDA GPU is not available!"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
bf16_ok = bool(torch.cuda.is_bf16_supported())
TRAIN_DTYPE = torch.bfloat16 if bf16_ok else torch.float16

if vram_gb >= 36.0:
    MICRO_BATCH_SIZE = 4
elif vram_gb >= 20.0:
    MICRO_BATCH_SIZE = 2
else:
    MICRO_BATCH_SIZE = 1
GRAD_ACCUM_STEPS = max(1, EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE)
SAFE_LONG_SPLIT_LEN = 1280 if vram_gb < 36.0 else 4096

drive_mounted = Path("/content/drive/MyDrive").is_dir()
if drive_mounted:
    DRIVE_WORKDIR.mkdir(parents=True, exist_ok=True)

print(
    f"[Stage-14C Remote/{{PLAN_KEY}}] GPU={{gpu_name}} ({{vram_gb:.1f}} GB) | dtype={{TRAIN_DTYPE}} | "
    f"TF32=True | micro_bs={{MICRO_BATCH_SIZE}} x accum={{GRAD_ACCUM_STEPS}} = {{MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS}} | "
    f"MAX_SEQ_LEN={{MAX_SEQ_LEN}} | copy_w={{COPY_WEIGHT}} | QAT_tail={{QAT_TAIL_FRACTION*100:.0f}}%",
    flush=True,
)

# -----------------------------------------------------------------------------
# Step 2/6: Extract bundle (cached across candidates)
# -----------------------------------------------------------------------------
bundle_extract_dir = LOCAL_WORKDIR / "bundle"
if not (bundle_extract_dir / "stage14c_pareto_plans.json").exists():
    print(f"[Stage-14C Remote/{{PLAN_KEY}}] Step 2/6: Extracting stage14c_colab_bundle.zip...", flush=True)
    bundle_zip_path = REMOTE_BUNDLE_ZIP
    if not bundle_zip_path.exists() and drive_mounted and (DRIVE_WORKDIR / "stage14c_colab_bundle.zip").exists():
        bundle_zip_path = DRIVE_WORKDIR / "stage14c_colab_bundle.zip"
    assert bundle_zip_path.exists(), f"Missing {{REMOTE_BUNDLE_ZIP}}"
    bundle_extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(bundle_zip_path, "r") as zf:
        zf.extractall(bundle_extract_dir)
else:
    print(f"[Stage-14C Remote/{{PLAN_KEY}}] Step 2/6: Reusing extracted bundle cache.", flush=True)

kept_manifest = json.loads((bundle_extract_dir / "kept_old_ids.json").read_text(encoding="utf-8"))
pareto_plans = json.loads((bundle_extract_dir / "stage14c_pareto_plans.json").read_text(encoding="utf-8"))
triage_calib = json.loads((bundle_extract_dir / "triage_and_friction_calib.json").read_text(encoding="utf-8"))
assert PLAN_KEY in pareto_plans["plans"], f"Plan {{PLAN_KEY}} missing in stage14c_pareto_plans.json"
surgery_plan = pareto_plans["plans"][PLAN_KEY]

# -----------------------------------------------------------------------------
# Step 3/6: Cached Qwen3-1.7B Download, 52K Tokenizer, Frozen Teacher & Student
# -----------------------------------------------------------------------------
HF_MODEL_ID = surgery_plan.get("source_hf_model_id", "Qwen/Qwen3-1.7B")
src_hf_dir = LOCAL_WORKDIR / "hf_source_qwen3_1_7b"
tok_52k_dir = LOCAL_WORKDIR / "tokenizer_52k"

if not (src_hf_dir / "config.json").exists():
    print(f"[Stage-14C Remote/{{PLAN_KEY}}] Step 3/6: Downloading {{HF_MODEL_ID}}...", flush=True)
    snapshot_download(repo_id=HF_MODEL_ID, local_dir=str(src_hf_dir))
else:
    print(f"[Stage-14C Remote/{{PLAN_KEY}}] Step 3/6: Reusing cached HF weights.", flush=True)

kept_old_ids = [int(x) for x in kept_manifest["kept_old_ids"]]
target_vocab_size = int(kept_manifest["target_vocab_size"])
target_bpe_count = int(kept_manifest["target_bpe_count"])
assert len(kept_old_ids) == target_vocab_size == 52224

if not (tok_52k_dir / "tokenizer.json").exists():
    tok_52k_dir.mkdir(parents=True, exist_ok=True)
    old_to_new = {{old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}}
    src_tok_json = json.loads((src_hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
    src_added_by_id = {{int(a["id"]): dict(a) for a in src_tok_json.get("added_tokens", [])}}
    added_old_set = set(src_added_by_id.keys())
    bpe_id_to_str = {{int(tid): str(tok) for tok, tid in src_tok_json["model"]["vocab"].items() if int(tid) not in added_old_set}}

    new_vocab = {{bpe_id_to_str[kept_old_ids[nid]]: nid for nid in range(target_bpe_count)}}
    new_merges = []
    for raw_m in src_tok_json["model"]["merges"]:
        if isinstance(raw_m, (list, tuple)):
            l_s, r_s = str(raw_m[0]), str(raw_m[1])
        else:
            l_s, r_s = str(raw_m).split(" ", 1)
        if l_s in new_vocab and r_s in new_vocab and (l_s + r_s) in new_vocab:
            new_merges.append(raw_m)

    redef_by_new_id = {{int(r["new_id"]): r for r in kept_manifest["triage_v2_redefinitions"]}}
    new_added_tokens = []
    for new_id in range(target_bpe_count, target_vocab_size):
        old_id = kept_old_ids[new_id]
        entry = dict(src_added_by_id[old_id])
        entry["id"] = new_id
        if new_id in redef_by_new_id:
            entry["content"] = redef_by_new_id[new_id]["new_token"]
            entry["special"] = False
            entry["single_word"] = False
            entry["lstrip"] = False
            entry["rstrip"] = False
            entry["normalized"] = False
        new_added_tokens.append(entry)

    new_tok_json = dict(src_tok_json)
    new_tok_json["model"] = dict(src_tok_json["model"])
    new_tok_json["model"]["vocab"] = new_vocab
    new_tok_json["model"]["merges"] = new_merges
    new_tok_json["added_tokens"] = new_added_tokens
    (tok_52k_dir / "tokenizer.json").write_text(json.dumps(new_tok_json, indent=2, ensure_ascii=False), encoding="utf-8")

    old_reserved_strs = {{r["old_token"] for r in kept_manifest["triage_v2_redefinitions"]}}

    def _filter_reserved_token_list(val):
        out = []
        for item in val:
            if isinstance(item, str) and item in old_reserved_strs:
                continue
            if isinstance(item, dict) and item.get("content") in old_reserved_strs:
                continue
            out.append(item)
        return out

    if (src_hf_dir / "tokenizer_config.json").exists():
        tcfg = json.loads((src_hf_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        for k_list in ("extra_special_tokens", "additional_special_tokens"):
            if isinstance(tcfg.get(k_list), list):
                tcfg[k_list] = _filter_reserved_token_list(tcfg[k_list])
        if isinstance(tcfg.get("added_tokens_decoder"), dict):
            remapped_dec = {{}}
            for old_k, ent in tcfg["added_tokens_decoder"].items():
                old_i = int(old_k)
                if old_i in old_to_new:
                    new_i = old_to_new[old_i]
                    e2 = dict(ent)
                    if new_i in redef_by_new_id:
                        e2["content"] = redef_by_new_id[new_i]["new_token"]
                        e2["special"] = False
                    remapped_dec[str(new_i)] = e2
            tcfg["added_tokens_decoder"] = remapped_dec
        (tok_52k_dir / "tokenizer_config.json").write_text(json.dumps(tcfg, indent=2, ensure_ascii=False), encoding="utf-8")

    if (src_hf_dir / "special_tokens_map.json").exists():
        stm = json.loads((src_hf_dir / "special_tokens_map.json").read_text(encoding="utf-8"))
        for k_list in ("additional_special_tokens", "extra_special_tokens"):
            if isinstance(stm.get(k_list), list):
                stm[k_list] = _filter_reserved_token_list(stm[k_list])
        (tok_52k_dir / "special_tokens_map.json").write_text(json.dumps(stm, indent=2, ensure_ascii=False), encoding="utf-8")

    if (src_hf_dir / "chat_template.jinja").exists():
        shutil.copyfile(src_hf_dir / "chat_template.jinja", tok_52k_dir / "chat_template.jinja")

tok_52k = AutoTokenizer.from_pretrained(str(tok_52k_dir))
assert len(tok_52k) == target_vocab_size

teacher = Qwen3ForCausalLM.from_pretrained(str(src_hf_dir), torch_dtype=TRAIN_DTYPE, attn_implementation="sdpa")
idx_vocab = torch.tensor(kept_old_ids, dtype=torch.long)
with torch.no_grad():
    sliced_emb = teacher.model.embed_tokens.weight.data[idx_vocab].clone()
    teacher.resize_token_embeddings(target_vocab_size)
    teacher.model.embed_tokens.weight.data.copy_(sliced_emb)
    teacher.tie_weights()

teacher.config.vocab_size = target_vocab_size
teacher.config.bos_token_id = kept_manifest.get("bos_token_id")
teacher.config.eos_token_id = kept_manifest.get("eos_token_id")
teacher.config.pad_token_id = kept_manifest.get("pad_token_id")
teacher.config.use_cache = False
for p in teacher.parameters():
    p.requires_grad = False
teacher.eval().to(DEVICE)

kept_layers = [int(x) for x in surgery_plan["kept_layer_indices"]]
ffn_kept_map = {{int(k): [int(c) for c in v] for k, v in surgery_plan["ffn_kept_indices"].items()}}
target_arch = surgery_plan["target_arch"]

student_cfg_dict = dict(teacher.config.to_dict())
student_cfg_dict["vocab_size"] = int(target_arch["vocab_size"])
student_cfg_dict["hidden_size"] = int(target_arch["hidden_size"])
student_cfg_dict["num_hidden_layers"] = int(target_arch["num_hidden_layers"])
student_cfg_dict["intermediate_size"] = int(target_arch["intermediate_size"])
student_cfg_dict["num_attention_heads"] = int(target_arch["num_attention_heads"])
student_cfg_dict["num_key_value_heads"] = int(target_arch["num_key_value_heads"])
student_cfg_dict["head_dim"] = int(target_arch["head_dim"])
student_cfg_dict["tie_word_embeddings"] = True
student_cfg_dict["use_cache"] = False
if "layer_types" in student_cfg_dict and isinstance(student_cfg_dict["layer_types"], list):
    student_cfg_dict["layer_types"] = ["full_attention"] * int(target_arch["num_hidden_layers"])
student_cfg = Qwen3Config.from_dict(student_cfg_dict)
student_cfg._attn_implementation = "sdpa"

student = Qwen3ForCausalLM(student_cfg).to(dtype=TRAIN_DTYPE)
with torch.no_grad():
    student.model.embed_tokens.weight.data.copy_(teacher.model.embed_tokens.weight.data.cpu())
    student.model.norm.weight.data.copy_(teacher.model.norm.weight.data.cpu())
    for s_idx, t_idx in enumerate(kept_layers):
        t_layer = teacher.model.layers[t_idx]
        s_layer = student.model.layers[s_idx]
        s_layer.input_layernorm.weight.data.copy_(t_layer.input_layernorm.weight.data.cpu())
        s_layer.post_attention_layernorm.weight.data.copy_(t_layer.post_attention_layernorm.weight.data.cpu())
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            getattr(s_layer.self_attn, attr).weight.data.copy_(getattr(t_layer.self_attn, attr).weight.data.cpu())
        ch_idx = torch.tensor(ffn_kept_map[t_idx], dtype=torch.long)
        s_layer.mlp.gate_proj.weight.data.copy_(t_layer.mlp.gate_proj.weight.data.cpu()[ch_idx, :])
        s_layer.mlp.up_proj.weight.data.copy_(t_layer.mlp.up_proj.weight.data.cpu()[ch_idx, :])
        s_layer.mlp.down_proj.weight.data.copy_(t_layer.mlp.down_proj.weight.data.cpu()[:, ch_idx])
    student.tie_weights()

if getattr(student, "generation_config", None) is not None:
    student.generation_config.bos_token_id = 52198
    student.generation_config.eos_token_id = [52200, 52198]
    student.generation_config.pad_token_id = 52198

student_params = sum(p.numel() for p in student.parameters())
assert student_params == int(surgery_plan["exact_param_count"]), f"Param mismatch: {{student_params}}"
student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={{"use_reentrant": False}})
student.to("cuda")
print(
    f"[Stage-14C Remote/{{PLAN_KEY}}] Student {{surgery_plan['model_codename']}} ready "
    f"({{student_params:,}} params, {{len(kept_layers)}}L, FFN={{target_arch['intermediate_size']}}, "
    f"dropped={{surgery_plan['dropped_layer_indices']}}, sensor=18->{{surgery_plan['student_sensor_layer_idx']}}).",
    flush=True,
)

# -----------------------------------------------------------------------------
# Step 4/6: Cached Pre-Tokenization with Copy-Anchor 3.0x Weights + 4-Term QAT Distill
# -----------------------------------------------------------------------------
torch.manual_seed(SEED)
random.seed(SEED)

TEACHER_SENSOR_IDX = int(surgery_plan["teacher_sensor_layer_idx"])
STUDENT_SENSOR_IDX = int(surgery_plan["student_sensor_layer_idx"])
STUDENT_ANCHOR_IDXS = [int(x) for x in surgery_plan["student_anchor_layer_indices"]]
TEACHER_ANCHOR_IDXS = [int(x) for x in surgery_plan["teacher_anchor_layer_indices"]]
PAD_ID = int(tok_52k.eos_token_id if tok_52k.eos_token_id is not None else 52200)

_COPY_ANCHOR_RE = re.compile(
    r"<REDACTED_SECRET_\\d+>"
    r"|<LOCAL_PATH_\\d+>"
    r"|`([^`\\n]{{1,96}})`"
    r"|0x[0-9A-Fa-f]{{2,16}}"
    r"|\\b\\d{{1,3}}(?:\\.\\d{{1,3}}){{3}}(?::\\d{{1,5}})?\\b"
    r"|[A-Za-z]:\\\\[^\\s`'\\x22<>|]+"
    r"|\\.[A-Za-z0-9]{{2,8}}\\b"
    r"|\\b[A-Za-z_][A-Za-z0-9_]*(?:\\.[A-Za-z_][A-Za-z0-9_]*)+\\b"
    r"|\\b[A-Z][A-Z0-9_]{{2,}}\\b"
    r"|\\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\\b"
    r"|\\b[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+[A-Za-z0-9_]*\\b"
    r"|\\b\\d+(?:\\.\\d+)?\\b"
)
_ANCHOR_STOP = {{
    "user", "system", "assistant", "the", "and", "for", "with", "from", "that", "this",
    "only", "below", "true", "false", "none", "null", "json", "verified_facts", "user_query",
    "missing_symbols_in_l2", "searched_empty",
}}


def extract_prompt_anchors(prompt_txt):
    out = set()
    for m in _COPY_ANCHOR_RE.finditer(prompt_txt or ""):
        raw = m.group(1) if m.group(1) is not None else m.group(0)
        tok = raw.strip(" ,;()[]{{}}\\'\\x22")
        if not tok or tok.lower() in _ANCHOR_STOP or (len(tok) == 1 and not tok.isdigit()):
            continue
        out.add(tok)
        if "." in tok and not tok.startswith(".") and not tok[0].isdigit():
            for p in tok.split("."):
                if len(p) >= 3 and p.lower() not in _ANCHOR_STOP:
                    out.add(p)
    return sorted(out, key=len, reverse=True)


def build_copy_weights_for_record(msgs, tokenizer, max_len):
    p_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    f_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
    f_ids = tokenizer.encode(f_txt, add_special_tokens=False)
    if len(f_ids) > max_len:
        f_ids = f_ids[:max_len]
    p_len = min(len(p_ids), max(0, len(f_ids) - 1))
    labels = [-100] * p_len + f_ids[p_len:]
    resp_ids = f_ids[p_len:]
    if not resp_ids:
        return None
    resp_txt = str(msgs[-1]["content"])
    anchors = extract_prompt_anchors(str(msgs[-2]["content"]))
    w_resp = [1.0] * len(resp_ids)
    if anchors and resp_txt:
        c_mark = bytearray(len(resp_txt))
        for anc in anchors:
            if not anc or len(anc) > len(resp_txt):
                continue
            st = 0
            al = len(anc)
            while True:
                pos = resp_txt.find(anc, st)
                if pos < 0:
                    break
                if anc.isdigit():
                    lok = (pos == 0) or (not resp_txt[pos - 1].isdigit())
                    rok = (pos + al == len(resp_txt)) or (not resp_txt[pos + al].isdigit())
                    if not (lok and rok):
                        st = pos + 1
                        continue
                for ci in range(pos, pos + al):
                    c_mark[ci] = 1
                st = pos + al
        if any(c_mark):
            enc = tokenizer(resp_txt, add_special_tokens=False, return_offsets_mapping=True)
            e_off = enc["offset_mapping"]
            n_match = min(len(e_off), len(resp_ids))
            for idx_t in range(n_match):
                sc, ec = int(e_off[idx_t][0]), int(e_off[idx_t][1])
                if ec > sc and sc < len(c_mark) and any(c_mark[sc : min(ec, len(c_mark))]):
                    w_resp[idx_t] = float(COPY_WEIGHT)
    weights = [0.0] * p_len + w_resp
    return (f_ids, labels, weights)


tok_cache_path = LOCAL_WORKDIR / f"tokenized_14c_len{{MAX_SEQ_LEN}}.pt"
if tok_cache_path.exists():
    print(f"[Stage-14C Remote/{{PLAN_KEY}}] Loading cached pre-tokenized dataset...", flush=True)
    tok_cache = torch.load(tok_cache_path, map_location="cpu")
    train_samples = tok_cache["train"]
    val_samples = tok_cache["val"]
else:
    t_tok0 = time.perf_counter()
    print(f"[Stage-14C Remote/{{PLAN_KEY}}] Pre-tokenizing 12,000 records with Copy-Anchor {{COPY_WEIGHT}}x weights...", flush=True)
    with (bundle_extract_dir / "stage14c_distill_train.jsonl").open("r", encoding="utf-8") as f:
        tr_raw = [json.loads(ln) for ln in f if ln.strip()]
    with (bundle_extract_dir / "stage14c_distill_val.jsonl").open("r", encoding="utf-8") as f:
        va_raw = [json.loads(ln) for ln in f if ln.strip()]
    train_samples = [x for x in (build_copy_weights_for_record(r["messages"], tok_52k, MAX_SEQ_LEN) for r in tr_raw) if x is not None]
    val_samples = [x for x in (build_copy_weights_for_record(r["messages"], tok_52k, MAX_SEQ_LEN) for r in va_raw) if x is not None]
    torch.save({{"train": train_samples, "val": val_samples}}, tok_cache_path)
    print(f"[Stage-14C Remote/{{PLAN_KEY}}] Tokenized train={{len(train_samples)}}, val={{len(val_samples)}} in {{time.perf_counter()-t_tok0:.1f}}s", flush=True)

tr_lens = [len(s[0]) for s in train_samples]
anchor_tok_pct = 100.0 * sum(sum(1 for w in s[2] if w > 1.5) for s in train_samples) / max(1, sum(sum(1 for l in s[1] if l != -100) for s in train_samples))
print(
    f"[Stage-14C Remote/{{PLAN_KEY}}] Dataset stats: train={{len(train_samples)}} (avg_len={{sum(tr_lens)/len(tr_lens):.1f}}, "
    f"max_len={{max(tr_lens)}}, copy_anchor_tokens={{anchor_tok_pct:.1f}}%) | val={{len(val_samples)}}",
    flush=True,
)


class ListDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class LengthBucketSampler:
    def __init__(self, lengths, batch_size, bucket_mult=32, shuffle=True, seed=20261226):
        self.lengths = [int(x) for x in lengths]
        self.batch_size = int(batch_size)
        self.bucket_size = max(self.batch_size, self.batch_size * bucket_mult)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.lengths)
        idxs = list(range(n))
        rng = random.Random(self.seed + self._epoch * 7919)
        if self.shuffle:
            idxs.sort(key=lambda i: self.lengths[i] + rng.uniform(-12.0, 12.0))
        else:
            idxs.sort(key=lambda i: self.lengths[i])
        batches = []
        for st in range(0, n, self.bucket_size):
            ch = idxs[st : st + self.bucket_size]
            if self.shuffle:
                rng.shuffle(ch)
            ch.sort(key=lambda i: self.lengths[i])
            for bs in range(0, len(ch), self.batch_size):
                batches.append(ch[bs : bs + self.batch_size])
        if self.shuffle:
            rng.shuffle(batches)
        self._epoch += 1
        for b in batches:
            yield b


def collate_14c(batch):
    max_l = max(len(x[0]) for x in batch)
    in_ids, attn, labs, wts = [], [], [], []
    for ids, lb, wt in batch:
        pn = max_l - len(ids)
        in_ids.append(ids + [PAD_ID] * pn)
        attn.append([1] * len(ids) + [0] * pn)
        labs.append(lb + [-100] * pn)
        wts.append(wt + [0.0] * pn)
    return {{
        "input_ids": torch.tensor(in_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
        "labels": torch.tensor(labs, dtype=torch.long),
        "weights": torch.tensor(wts, dtype=torch.float32),
    }}


train_loader = DataLoader(
    ListDataset(train_samples),
    batch_sampler=LengthBucketSampler(tr_lens, MICRO_BATCH_SIZE, bucket_mult=32, shuffle=True, seed=SEED),
    collate_fn=collate_14c,
)
val_loader = DataLoader(
    ListDataset(val_samples),
    batch_sampler=LengthBucketSampler([len(s[0]) for s in val_samples], min(2, MICRO_BATCH_SIZE), bucket_mult=16, shuffle=False, seed=SEED),
    collate_fn=collate_14c,
)


def int4_fake_quant_ste(weight, group_size=128):
    orig_shape = weight.shape
    orig_dtype = weight.dtype
    w = weight.float()
    in_dim = w.shape[-1]
    pad = (group_size - (in_dim % group_size)) % group_size
    wp = F.pad(w, (0, pad)) if pad > 0 else w
    wg = wp.reshape(*wp.shape[:-1], wp.shape[-1] // group_size, group_size)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(wg / scale), -8.0, 7.0)
    deq = (q * scale).reshape(wp.shape)
    if pad > 0:
        deq = deq[..., :in_dim]
    deq = deq.reshape(orig_shape).to(dtype=orig_dtype)
    return weight + (deq - weight).detach()


def attach_qat_hooks(model, group_size=128):
    handles = []
    suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    class _QATHandle:
        def __init__(self, mod, orig_fwd):
            self._mod = mod
            self._orig_fwd = orig_fwd
            self._done = False
        def remove(self):
            if not self._done:
                object.__setattr__(self._mod, "forward", self._orig_fwd)
                self._done = True

    def _mk_fwd(mod, gs):
        def _fwd(x):
            w_fq = int4_fake_quant_ste(mod.weight, group_size=gs)
            return F.linear(x, w_fq, mod.bias)
        return _fwd

    for nm, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(nm.endswith(sf) for sf in suffixes):
            orig_fwd = mod.forward
            object.__setattr__(mod, "forward", _mk_fwd(mod, group_size))
            handles.append(_QATHandle(mod, orig_fwd))
    return handles


def compute_4term_loss(s_out, t_logits, t_anchors, t_sens, labs, wts, attn):
    # Slice ONLY valid response positions BEFORE fp32 conversion -> 20x lower logit VRAM!
    shift_labs = labs[:, 1:]
    valid = shift_labs != -100
    if bool(valid.any()):
        s_sel = s_out.logits[:, :-1, :][valid].float()
        t_sel = t_logits[:, :-1, :][valid].detach().float()
        y_sel = shift_labs[valid]
        w_sel = wts[:, 1:][valid].float().clamp_min(1e-6)
        w_sum = w_sel.sum().clamp_min(1e-6)

        ce_tok = F.cross_entropy(s_sel, y_sel, reduction="none")
        ce_loss = (ce_tok * w_sel).sum() / w_sum

        inv_t = 1.0 / float(DISTILL_TEMP)
        kl_tok = F.kl_div(
            F.log_softmax(s_sel * inv_t, dim=-1),
            F.softmax(t_sel * inv_t, dim=-1),
            reduction="none",
        ).sum(dim=-1) * (float(DISTILL_TEMP) ** 2)
        kl_loss = (kl_tok * w_sel).sum() / w_sum
    else:
        ce_loss = s_out.logits.sum() * 0.0
        kl_loss = s_out.logits.sum() * 0.0

    m = attn.to(dtype=torch.float32, device=attn.device)
    m_sum = m.sum().clamp_min(1.0)

    def _cos_l(hs, ht):
        cs = F.cosine_similarity(hs.float(), ht.detach().float(), dim=-1)
        mc = (cs * m).sum() / m_sum
        return 1.0 - mc, mc

    s_anchors = [s_out.hidden_states[i + 1] for i in STUDENT_ANCHOR_IDXS] + [s_out.hidden_states[-1]]
    h_losses, h_cos = [], []
    for hs_a, ht_a in zip(s_anchors, t_anchors):
        hl, hc = _cos_l(hs_a, ht_a)
        h_losses.append(hl)
        h_cos.append(hc)
    hid_loss = sum(h_losses) / float(len(h_losses))
    hid_cos = sum(h_cos) / float(len(h_cos))

    sens_loss, sens_cos = _cos_l(s_out.hidden_states[STUDENT_SENSOR_IDX + 1], t_sens)
    total = ALPHA_CE * ce_loss + ALPHA_KL * kl_loss + ALPHA_HID * hid_loss + ALPHA_SENSOR * sens_loss
    return total, ce_loss.detach(), kl_loss.detach(), hid_loss.detach(), sens_cos.detach(), hid_cos.detach()


steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS)
total_opt_steps = max(1, steps_per_epoch * EPOCHS)
warmup_steps = max(1, int(total_opt_steps * 0.05))
qat_start_step = max(1, int(total_opt_steps * (1.0 - QAT_TAIL_FRACTION)))
optimizer = torch.optim.AdamW(student.parameters(), lr=LEARNING_RATE, weight_decay=0.01, betas=(0.9, 0.95))


def lr_lambda(step_idx):
    if step_idx < warmup_steps:
        return float(step_idx + 1) / float(warmup_steps)
    prog = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
best_student_dir = cand_workdir / "best_student_hf"
best_student_dir.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def evaluate_student():
    student.eval()
    tl = tce = tkl = thid = tcos = 0.0
    nb = 0
    for batch in val_loader:
        in_ids = batch["input_ids"].to(DEVICE, non_blocking=NON_BLOCKING)
        attn = batch["attention_mask"].to(DEVICE, non_blocking=NON_BLOCKING)
        labs = batch["labels"].to(DEVICE, non_blocking=NON_BLOCKING)
        wts = batch["weights"].to(DEVICE, non_blocking=NON_BLOCKING)
        t_out = teacher(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
        t_anc = [t_out.hidden_states[i + 1] for i in TEACHER_ANCHOR_IDXS] + [t_out.hidden_states[-1]]
        t_sens = t_out.hidden_states[TEACHER_SENSOR_IDX + 1]
        s_out = student(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
        loss, ce, kl, hl, scos, _hcos = compute_4term_loss(s_out, t_out.logits, t_anc, t_sens, labs, wts, attn)
        tl += float(loss.item())
        tce += float(ce.item())
        tkl += float(kl.item())
        thid += float(hl.item())
        tcos += float(scos.item())
        nb += 1
        del t_out, t_anc, t_sens, s_out, loss
    student.train()
    _empty_cache()
    d = max(1, nb)
    return {{
        "val_loss": round(tl / d, 4),
        "val_ce": round(tce / d, 4),
        "val_kl": round(tkl / d, 4),
        "val_hid_loss": round(thid / d, 4),
        "val_sensor_cos": round(tcos / d, 4),
    }}


t_train0 = time.perf_counter()
init_eval = evaluate_student()
print(
    f"[Stage-14C Remote/{{PLAN_KEY}}] Init Val: val_loss={{init_eval['val_loss']:.4f}} | "
    f"ce={{init_eval['val_ce']:.4f}} | kl={{init_eval['val_kl']:.4f}} | "
    f"hid={{init_eval['val_hid_loss']:.4f}} | sens_cos={{init_eval['val_sensor_cos']:.4f}}",
    flush=True,
)

global_step = 0
best_val_loss = float("inf")
train_history = []
qat_handles = []
qat_enabled = False
student.train()
optimizer.zero_grad(set_to_none=True)

for epoch in range(EPOCHS):
    acc_l = acc_ce = acc_kl = acc_hl = acc_sc = 0.0
    acc_n = 0
    for b_idx, batch in enumerate(train_loader):
        if (not qat_enabled) and global_step >= qat_start_step:
            qat_handles = attach_qat_hooks(student, group_size=QAT_GROUP_SIZE)
            qat_enabled = True
            print(
                f"[Stage-14C Remote/{{PLAN_KEY}}] >>> Activated INT4 FakeQuant STE QAT at step "
                f"{{global_step}}/{{total_opt_steps}} ({{len(qat_handles)}} Linear layers, g={{QAT_GROUP_SIZE}}) <<<",
                flush=True,
            )

        in_ids_full = batch["input_ids"]
        bs_now, seq_now = in_ids_full.shape
        # Dynamic micro-split guard for ultra-long batches on 22GB L4 so OOM never occurs
        if seq_now > SAFE_LONG_SPLIT_LEN and bs_now > 1:
            sub_slices = [(k, k + 1) for k in range(bs_now)]
        else:
            sub_slices = [(0, bs_now)]

        sub_scale = 1.0 / float(GRAD_ACCUM_STEPS * len(sub_slices))
        for s_a, s_b in sub_slices:
            in_ids = batch["input_ids"][s_a:s_b].to("cuda", non_blocking=True)
            attn = batch["attention_mask"][s_a:s_b].to("cuda", non_blocking=True)
            labs = batch["labels"][s_a:s_b].to("cuda", non_blocking=True)
            wts = batch["weights"][s_a:s_b].to("cuda", non_blocking=True)

            with torch.no_grad():
                t_out = teacher(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
                t_logits = t_out.logits
                t_anc = [t_out.hidden_states[i + 1] for i in TEACHER_ANCHOR_IDXS] + [t_out.hidden_states[-1]]
                t_sens = t_out.hidden_states[TEACHER_SENSOR_IDX + 1]
                del t_out

            s_out = student(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
            loss, ce, kl, hl, scos, _hcos = compute_4term_loss(s_out, t_logits, t_anc, t_sens, labs, wts, attn)
            (loss * sub_scale).backward()

            acc_l += float(loss.item())
            acc_ce += float(ce.item())
            acc_kl += float(kl.item())
            acc_hl += float(hl.item())
            acc_sc += float(scos.item())
            acc_n += 1
            del s_out, t_logits, t_anc, t_sens, loss

        is_step = ((b_idx + 1) % GRAD_ACCUM_STEPS == 0) or ((b_idx + 1) == len(train_loader))
        if is_step:
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % 25 == 0 or global_step == 1 or global_step == total_opt_steps:
                cur_lr = scheduler.get_last_lr()[0]
                el_min = (time.perf_counter() - t_train0) / 60.0
                rec_log = {{
                    "step": global_step,
                    "epoch": epoch + 1,
                    "qat": qat_enabled,
                    "loss": round(acc_l / max(1, acc_n), 4),
                    "ce": round(acc_ce / max(1, acc_n), 4),
                    "kl": round(acc_kl / max(1, acc_n), 4),
                    "hid": round(acc_hl / max(1, acc_n), 4),
                    "sensor_cos": round(acc_sc / max(1, acc_n), 4),
                    "lr": round(cur_lr, 7),
                }}
                train_history.append(rec_log)
                print(
                    f"  [{{PLAN_KEY}} | Ep {{epoch+1}}/{{EPOCHS}} | Step {{global_step}}/{{total_opt_steps}}{{(' QAT' if qat_enabled else '')}}] "
                    f"loss={{rec_log['loss']:.4f}} ce={{rec_log['ce']:.4f}} kl={{rec_log['kl']:.4f}} "
                    f"hid={{rec_log['hid']:.4f}} sens_cos={{rec_log['sensor_cos']:.4f}} lr={{cur_lr:.2e}} ({{el_min:.1f}}m)",
                    flush=True,
                )
                acc_l = acc_ce = acc_kl = acc_hl = acc_sc = 0.0
                acc_n = 0

    ev = evaluate_student()
    print(
        f"[Stage-14C Remote/{{PLAN_KEY}}] Epoch {{epoch+1}}/{{EPOCHS}} Val: val_loss={{ev['val_loss']:.4f}} | "
        f"ce={{ev['val_ce']:.4f}} | kl={{ev['val_kl']:.4f}} | hid={{ev['val_hid_loss']:.4f}} | sens_cos={{ev['val_sensor_cos']:.4f}}",
        flush=True,
    )
    # Always save final QAT-polished model at end of final epoch; also track best_val_loss
    if ev["val_loss"] < best_val_loss:
        best_val_loss = ev["val_loss"]

for h in qat_handles:
    h.remove()
qat_handles.clear()

final_eval_fp = evaluate_student()
print(
    f"[Stage-14C Remote/{{PLAN_KEY}}] Post-QAT FP Val: val_loss={{final_eval_fp['val_loss']:.4f}} | "
    f"ce={{final_eval_fp['val_ce']:.4f}} | kl={{final_eval_fp['val_kl']:.4f}} | sens_cos={{final_eval_fp['val_sensor_cos']:.4f}}",
    flush=True,
)
# Save strictly in FP16 SafeTensors
student.eval().to(dtype=torch.float16)
student.save_pretrained(str(best_student_dir), safe_serialization=True)
tok_52k.save_pretrained(str(best_student_dir))
train_elapsed_min = round((time.perf_counter() - t_train0) / 60.0, 2)

del teacher, student, optimizer, scheduler
gc.collect()
torch.cuda.empty_cache()

# -----------------------------------------------------------------------------
# Step 5/6: Quick FP16 Student Triage MLP & 4KiB Sensor Reference Fit
# -----------------------------------------------------------------------------
print(f"[Stage-14C Remote/{{PLAN_KEY}}] Step 5/6: Fitting reference FP16 Triage MLP & layer_{{STUDENT_SENSOR_IDX}} sensor...", flush=True)
tok_best = AutoTokenizer.from_pretrained(str(best_student_dir))
best_model = Qwen3ForCausalLM.from_pretrained(str(best_student_dir), torch_dtype=torch.float16).eval().to("cuda")
best_model.config.use_cache = False

TRIAGE_SYS = triage_calib["triage_system_prompt"]
TRIG_TOK = triage_calib["triage_trigger_token"]
TRIG_ID = int(triage_calib["triage_trigger_id"])


def fmt_triage(s):
    parts = [f"L1_SIGNAL: {{s['l1_status']}}", f"L2_STATUS: {{s['l2_status']}}"]
    if s.get("missing_symbols"):
        parts.append(f"[MISSING_SYMBOLS_IN_L2]: {{', '.join(s['missing_symbols'])}}")
    if str(s.get("l2_snippet", "")).strip():
        parts.append(f"L2_SNIPPET:\\n{{str(s['l2_snippet']).strip()[:900]}}")
    parts.append(f"USER_QUERY: {{str(s['user_query']).strip()}}")
    msgs = [{{"role": "system", "content": TRIAGE_SYS}}, {{"role": "user", "content": "\\n".join(parts)}}]
    return tok_best.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + TRIG_TOK


@torch.no_grad()
def extract_feats(samples, sens_idx):
    hn, hs = [], []
    for s in samples:
        ids = tok_best.encode(fmt_triage(s), add_special_tokens=False)
        assert ids[-1] == TRIG_ID
        out = best_model(input_ids=torch.tensor([ids], dtype=torch.long, device="cuda"), output_hidden_states=True)
        hn.append(out.hidden_states[-1][0, -1, :].float().cpu().numpy())
        hs.append(out.hidden_states[sens_idx + 1][0, -1, :].float().cpu().numpy())
    return np.stack(hn, axis=0), np.stack(hs, axis=0)


tr_t, va_t = triage_calib["triage_train"], triage_calib["triage_val"]
X_tr, _ = extract_feats(tr_t, STUDENT_SENSOR_IDX)
X_va, _ = extract_feats(va_t, STUDENT_SENSOR_IDX)
y_tr = np.asarray([int(s["label"]) for s in tr_t], dtype=np.int64)
y_va = np.asarray([int(s["label"]) for s in va_t], dtype=np.int64)

torch.manual_seed(SEED)
mlp = nn.Sequential(nn.Linear(X_tr.shape[1], 256), nn.ReLU(), nn.Linear(256, 6)).to("cuda")
opt_m = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-3)
sch_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=220)
xt, yt = torch.tensor(X_tr, dtype=torch.float32, device="cuda"), torch.tensor(y_tr, dtype=torch.long, device="cuda")
xv, yv = torch.tensor(X_va, dtype=torch.float32, device="cuda"), torch.tensor(y_va, dtype=torch.long, device="cuda")
best_acc, best_st = -1.0, None
for _ in range(220):
    mlp.train(); opt_m.zero_grad(); F.cross_entropy(mlp(xt), yt).backward(); opt_m.step(); sch_m.step()
    mlp.eval()
    with torch.no_grad():
        av = float((mlp(xv).argmax(dim=-1) == yv).float().mean().item())
        if av >= best_acc:
            best_acc = av
            best_st = {{k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}}

W1_f16 = best_st["0.weight"].numpy().astype(np.float16)
b1_f16 = best_st["0.bias"].numpy().astype(np.float16)
W2_f16 = best_st["2.weight"].numpy().astype(np.float16)
b2_f16 = best_st["2.bias"].numpy().astype(np.float16)
triage_val_acc_f16 = float(np.mean(np.argmax(np.maximum(0.0, X_va @ W1_f16.astype(np.float32).T + b1_f16.astype(np.float32)) @ W2_f16.astype(np.float32).T + b2_f16.astype(np.float32), axis=-1) == y_va))

tr_f, va_f = triage_calib["friction_train"], triage_calib["friction_val"]
_, F_tr = extract_feats(tr_f, STUDENT_SENSOR_IDX)
_, F_va = extract_feats(va_f, STUDENT_SENSOR_IDX)
yf_tr = np.asarray([int(s["friction_label"]) for s in tr_f], dtype=np.int64)
yf_va = np.asarray([int(s["friction_label"]) for s in va_f], dtype=np.int64)
diff_v = np.mean(F_tr[yf_tr == 1].astype(np.float64), axis=0) - np.mean(F_tr[yf_tr == 0].astype(np.float64), axis=0)
r_hat_f16 = (diff_v / max(1e-8, float(np.linalg.norm(diff_v)))).astype(np.float16)
r_ev = r_hat_f16.astype(np.float32)


def _auroc(sc, lb):
    pos, neg = sc[lb == 1], sc[lb == 0]
    df = pos[:, None] - neg[None, :]
    return float(np.sum(df > 0.0) + 0.5 * np.sum(df == 0.0)) / float(len(pos) * len(neg))


s_va_f, s_va_b = F_va[yf_va == 1] @ r_ev, F_va[yf_va == 0] @ r_ev
sensor_val_auroc = _auroc(np.concatenate([s_va_f, s_va_b]), np.concatenate([np.ones(len(s_va_f)), np.zeros(len(s_va_b))]))
npz_path = cand_workdir / OUTPUT_NPZ_NAME
np.savez(npz_path, W1=W1_f16, b1=b1_f16, W2=W2_f16, b2=b2_f16, r_hat_f16=r_hat_f16, student_sensor_layer_idx=np.asarray([STUDENT_SENSOR_IDX], dtype=np.int64))
del best_model
gc.collect()
torch.cuda.empty_cache()

# -----------------------------------------------------------------------------
# Step 6/6: Package Candidate ZIP + SHA-256 + Report
# -----------------------------------------------------------------------------
print(f"[Stage-14C Remote/{{PLAN_KEY}}] Step 6/6: Packaging {{OUTPUT_ZIP_NAME}}...", flush=True)
plan_single_path = cand_workdir / "surgery_plan.json"
plan_single_path.write_text(json.dumps(surgery_plan, indent=2, ensure_ascii=False), encoding="utf-8")

distill_report = {{
    "stage": "Stage-14C",
    "plan_key": PLAN_KEY,
    "model_codename": surgery_plan["model_codename"],
    "exact_param_count": surgery_plan["exact_param_count"],
    "num_hidden_layers": surgery_plan["target_arch"]["num_hidden_layers"],
    "intermediate_size": surgery_plan["target_arch"]["intermediate_size"],
    "kept_layer_indices": surgery_plan["kept_layer_indices"],
    "dropped_layer_indices": surgery_plan["dropped_layer_indices"],
    "student_sensor_layer_idx": STUDENT_SENSOR_IDX,
    "student_anchor_layer_indices": STUDENT_ANCHOR_IDXS,
    "teacher_anchor_layer_indices": TEACHER_ANCHOR_IDXS,
    "gpu_name": gpu_name,
    "train_dtype": str(TRAIN_DTYPE),
    "max_seq_len": MAX_SEQ_LEN,
    "copy_weight": COPY_WEIGHT,
    "qat_tail_fraction": QAT_TAIL_FRACTION,
    "qat_group_size": QAT_GROUP_SIZE,
    "qat_start_step": qat_start_step,
    "epochs": EPOCHS,
    "global_step": global_step,
    "train_samples": len(train_samples),
    "val_samples": len(val_samples),
    "copy_anchor_token_pct": round(anchor_tok_pct, 2),
    "train_elapsed_min": train_elapsed_min,
    "total_remote_elapsed_min": round((time.perf_counter() - t_global0) / 60.0, 2),
    "init_eval": init_eval,
    "final_eval": final_eval_fp,
    "best_val_loss": round(float(best_val_loss), 4),
    "triage_mlp_val_acc_f16": round(triage_val_acc_f16, 4),
    "sensor_val_auroc_f16": round(sensor_val_auroc, 4),
    "train_history": train_history,
}}
report_path = cand_workdir / OUTPUT_REP_NAME
report_path.write_text(json.dumps(distill_report, indent=2, ensure_ascii=False), encoding="utf-8")

out_zip_local = cand_workdir / OUTPUT_ZIP_NAME
with zipfile.ZipFile(out_zip_local, "w") as zf:
    for p in sorted(best_student_dir.rglob("*")):
        if p.is_file():
            comp = zipfile.ZIP_STORED if p.suffix == ".safetensors" else zipfile.ZIP_DEFLATED
            zf.write(p, arcname=f"best_student_hf/{{p.relative_to(best_student_dir).as_posix()}}", compress_type=comp)
    zf.write(npz_path, arcname=OUTPUT_NPZ_NAME, compress_type=zipfile.ZIP_DEFLATED)
    zf.write(plan_single_path, arcname="surgery_plan.json", compress_type=zipfile.ZIP_DEFLATED)
    zf.write(report_path, arcname=OUTPUT_REP_NAME, compress_type=zipfile.ZIP_DEFLATED)

size_bytes = out_zip_local.stat().st_size
assert size_bytes > MIN_ZIP_BYTES, f"ZIP too small: {{size_bytes}} <= {{MIN_ZIP_BYTES}}"
h_sha = hashlib.sha256()
with out_zip_local.open("rb") as f:
    while True:
        chunk = f.read(8 * 1024 * 1024)
        if not chunk:
            break
        h_sha.update(chunk)
zip_sha = h_sha.hexdigest()
out_sha_local = cand_workdir / OUTPUT_SHA_NAME
out_sha_local.write_text(f"{{zip_sha}}  {{OUTPUT_ZIP_NAME}}\\n", encoding="utf-8")

distill_report["output_zip_size_bytes"] = size_bytes
distill_report["output_zip_size_gb"] = round(size_bytes / (1024 ** 3), 4)
distill_report["output_zip_sha256"] = zip_sha
report_path.write_text(json.dumps(distill_report, indent=2, ensure_ascii=False), encoding="utf-8")

route_a_ok = False
if drive_mounted:
    try:
        shutil.copyfile(out_zip_local, DRIVE_WORKDIR / OUTPUT_ZIP_NAME)
        shutil.copyfile(report_path, DRIVE_WORKDIR / OUTPUT_REP_NAME)
        shutil.copyfile(npz_path, DRIVE_WORKDIR / OUTPUT_NPZ_NAME)
        shutil.copyfile(out_sha_local, DRIVE_WORKDIR / OUTPUT_SHA_NAME)
        if hasattr(os, "sync"):
            os.sync()
        time.sleep(3)
        route_a_ok = True
        print("ROUTE_A_DRIVE_COMMITTED=1", flush=True)
    except Exception as exc:
        print(f"[Stage-14C Remote/{{PLAN_KEY}}] Route A skipped ({{exc}}); Route B will collect.", flush=True)

# Pre-split into 96 MB chunks inside the same exec so zero extra colab exec is needed for Route B
chunks_dir = cand_workdir / "chunks"
if chunks_dir.exists():
    shutil.rmtree(chunks_dir)
chunks_dir.mkdir(parents=True, exist_ok=True)
chunk_bytes = 96 * 1024 * 1024
chunk_parts = []
with out_zip_local.open("rb") as f_in:
    c_idx = 0
    while True:
        buf = f_in.read(chunk_bytes)
        if not buf:
            break
        cp = chunks_dir / f"part_{{c_idx:03d}}.bin"
        cp.write_bytes(buf)
        chunk_parts.append(cp.name)
        c_idx += 1
(cand_workdir / "chunks_manifest.json").write_text(json.dumps(chunk_parts), encoding="utf-8")

print(
    f"STAGE14C_CAND_DONE=1 PLAN={{PLAN_KEY}} SIZE_BYTES={{size_bytes}} SHA256={{zip_sha}} ROUTE_A={{int(route_a_ok)}}",
    flush=True,
)
print("CHUNK_MANIFEST=" + json.dumps(chunk_parts), flush=True)
'''


def run_colab_stage14c_auto(
    *,
    bundle_zip: Path = DEFAULT_STAGE14C_BUNDLE_ZIP,
    out_dir: Path = DEFAULT_STAGE14C_OUT_DIR,
    gdrive_dir: Path = DEFAULT_GDRIVE_DIR,
    plan_keys: Sequence[str] = ("ek1b_v2", "ek116b"),
    session_name: str = DEFAULT_STAGE14C_SESSION_NAME,
    gpu_priority: Sequence[str] = DEFAULT_STAGE14C_GPU_PRIORITY,
    force_colab: bool = False,
    colab_exe_path: str | Path | None = None,
    cmd_runner: CmdRunnerFn = default_cmd_runner,
    chunk_size_mb: int = 96,
    epochs: int = 2,
    effective_batch_size: int = 16,
    max_seq_len: int = 2048,
    enable_drivemount: bool = False,
) -> dict[str, Any]:
    """Single-session sequential Colab GPU distillation for Candidate-A & Candidate-B with
    immediate per-candidate local ZIP retrieval + SHA-256 verification and guaranteed `finally: colab stop`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "stage14c_colab_execution_audit.json"

    # Determine which candidates still need Colab distillation (skip already SHA-256 verified ones!)
    pending_keys: list[str] = []
    candidate_results: dict[str, dict[str, Any]] = {}
    for pk in plan_keys:
        assert pk in STAGE14C_PLAN_OUTPUT_SPECS, f"Unknown plan_key: {pk}"
        sp = STAGE14C_PLAN_OUTPUT_SPECS[pk]
        lz = out_dir / sp["zip_name"]
        ls = out_dir / sp["sha_name"]
        if not force_colab:
            ok_loc, info_loc = verify_cached_zip_with_min_size(lz, ls, min_bytes=int(sp["min_zip_bytes"]))
            if ok_loc:
                print(f"[Track 14C-2] Candidate '{pk}' already verified locally -> skipping Colab ({info_loc['size_gb']} GB).", flush=True)
                rep_p = out_dir / sp["report_name"]
                candidate_results[pk] = {
                    "reused_local_cache": True,
                    "output_zip": info_loc,
                    "distill_report": json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.exists() else {},
                }
                continue
            gz = gdrive_dir / sp["zip_name"]
            gs = gdrive_dir / sp["sha_name"]
            ok_gd, info_gd = verify_cached_zip_with_min_size(gz, gs, min_bytes=int(sp["min_zip_bytes"]))
            if ok_gd:
                print(f"[Track 14C-2] Candidate '{pk}' verified in GDrive -> copying locally...", flush=True)
                shutil.copyfile(gz, lz)
                shutil.copyfile(gs, ls)
                for aux in (sp["report_name"], sp["npz_name"]):
                    if (gdrive_dir / aux).exists():
                        shutil.copyfile(gdrive_dir / aux, out_dir / aux)
                ok_c, info_c = verify_cached_zip_with_min_size(lz, ls, min_bytes=int(sp["min_zip_bytes"]))
                assert ok_c, f"GDrive copy verification failed for {pk}: {info_c}"
                rep_p = out_dir / sp["report_name"]
                candidate_results[pk] = {
                    "reused_gdrive_cache": True,
                    "output_zip": info_c,
                    "distill_report": json.loads(rep_p.read_text(encoding="utf-8")) if rep_p.exists() else {},
                }
                continue
        pending_keys.append(pk)

    if not pending_keys:
        existing_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
        existing_audit.setdefault("stage", "Stage-14C-Track-14C-2")
        existing_audit["reused_all_local_cache"] = True
        existing_audit["candidates"] = candidate_results
        audit_path.write_text(json.dumps(existing_audit, indent=2, ensure_ascii=False), encoding="utf-8")
        return existing_audit

    assert bundle_zip.exists(), f"Missing Stage-14C bundle ZIP: {bundle_zip}"
    colab_exe = str(resolve_colab_exe(colab_exe_path))

    def _colab_cmd(*args: str) -> list[str]:
        return [colab_exe, "--auth=oauth2", *args]

    t_start = time.perf_counter()
    res_usage_before = cmd_runner(_colab_cmd("usage"), 30.0, False)
    usage_before_combined = (res_usage_before.stdout + "\n" + res_usage_before.stderr).strip()
    if (
        res_usage_before.returncode != 0
        or "enter the authorization code" in usage_before_combined.lower()
        or "to authorize colab-cli" in usage_before_combined.lower()
    ):
        raise RuntimeError("Google Colab CLI が未認証です。AUTH-COLAB-CLI.bat でログインしてください。")

    cu_before = parse_cu_balance_from_usage(usage_before_combined)
    print(f"[Track 14C-2] Colab OAuth2 OK | cu_before={cu_before} | pending_candidates={pending_keys}", flush=True)

    session_created = False
    session_stopped = False
    chosen_gpu: str | None = None
    drive_mounted = False
    stop_output_masked = ""
    sessions_after_masked = ""
    remaining_sessions = -1
    target_still_present = True
    error_during_run: str | None = None

    with tempfile.TemporaryDirectory(prefix="ek_stage14c_remote_") as tmp_dir:
        try:
            # 1. Allocate single GPU session
            gpu_errors: list[str] = []
            for gpu in gpu_priority:
                print(f"[Track 14C-2] Creating Colab session '{session_name}' with --gpu {gpu}...", flush=True)
                session_created = True
                try:
                    res_new = cmd_runner(_colab_cmd("new", "-s", session_name, "--gpu", gpu), 240.0, False)
                except subprocess.TimeoutExpired:
                    res_new = CmdResult(124, "", f"colab new --gpu {gpu} timed out after 240s")
                if res_new.returncode == 0:
                    chosen_gpu = gpu
                    print(f"[Track 14C-2] Allocated GPU={gpu} on session '{session_name}'.", flush=True)
                    break
                err_txt = mask_sensitive_text((res_new.stdout + "\n" + res_new.stderr).strip())
                gpu_errors.append(f"{gpu}: {err_txt[:220]}")
                print(f"[Track 14C-2] GPU={gpu} unavailable ({err_txt[:140]}), trying next...", flush=True)
                cmd_runner(_colab_cmd("stop", "-s", session_name), 60.0, False)
                session_created = False

            if chosen_gpu is None:
                raise RuntimeError(f"Failed to allocate any Colab GPU ({list(gpu_priority)}): {gpu_errors}")

            # 2. Upload stage14c_colab_bundle.zip once
            print(f"[Track 14C-2] Uploading Stage-14C bundle ({bundle_zip.stat().st_size / (1024**2):.2f} MB)...", flush=True)
            res_up = cmd_runner(
                _colab_cmd("upload", "-s", session_name, str(bundle_zip), "/content/stage14c_colab_bundle.zip"),
                300.0,
                False,
            )
            if res_up.returncode != 0:
                raise RuntimeError(f"colab upload failed: {mask_sensitive_text(res_up.stderr or res_up.stdout)}")

            # 3. Skip `colab drivemount` by default (`dfs_ephemeral` forces a per-VM browser consent popup).
            if enable_drivemount:
                res_dm = cmd_runner(_colab_cmd("drivemount", "-s", session_name, "/content/drive"), 120.0, False)
                drive_mounted = (res_dm.returncode == 0)
            else:
                drive_mounted = False
            print(
                f"[Track 14C-2] drive_mounted={drive_mounted} (enable_drivemount={enable_drivemount}, zero-popup Route B)",
                flush=True,
            )

            # 4. Sequential distillation & IMMEDIATE per-candidate retrieval + SHA-256 verification
            for pk in pending_keys:
                sp = STAGE14C_PLAN_OUTPUT_SPECS[pk]
                out_zip = out_dir / sp["zip_name"]
                out_sha = out_dir / sp["sha_name"]
                out_rep = out_dir / sp["report_name"]
                out_npz = out_dir / sp["npz_name"]
                remote_cand_dir = f"/content/stage14c_work/cand_{pk}"

                rscript = Path(tmp_dir) / f"remote_stage14c_{pk}.py"
                rscript.write_text(
                    build_stage14c_remote_distill_script(
                        plan_key=pk,
                        epochs=epochs,
                        effective_batch_size=effective_batch_size,
                        max_seq_len=max_seq_len,
                    ),
                    encoding="utf-8",
                )

                print(f"[Track 14C-2] Launching candidate '{pk}' distillation (`colab exec --timeout 0`)...", flush=True)
                t_c0 = time.perf_counter()
                res_exec = cmd_runner(
                    _colab_cmd("exec", "-s", session_name, "-f", str(rscript), "--timeout", "0"),
                    None,
                    True,
                )
                if res_exec.returncode != 0 or f"STAGE14C_CAND_DONE=1 PLAN={pk}" not in res_exec.stdout:
                    raise RuntimeError(
                        f"Remote distillation failed for '{pk}' (rc={res_exec.returncode}): "
                        f"{mask_sensitive_text((res_exec.stderr or res_exec.stdout)[-800:])}"
                    )

                # Download metadata files immediately
                for rfn, ldst in (
                    (f"{remote_cand_dir}/{sp['report_name']}", out_rep),
                    (f"{remote_cand_dir}/{sp['npz_name']}", out_npz),
                    (f"{remote_cand_dir}/{sp['sha_name']}", out_sha),
                ):
                    r_dl = cmd_runner(_colab_cmd("download", "-s", session_name, rfn, str(ldst)), 120.0, False)
                    if r_dl.returncode != 0:
                        raise RuntimeError(f"Download failed for {rfn}: {mask_sensitive_text(r_dl.stderr or r_dl.stdout)}")

                # Immediate Route B 96 MB chunked direct retrieval (prefer pre-split CHUNK_MANIFEST from Step 6/6)
                print(f"[Track 14C-2] Immediately retrieving '{pk}' ZIP via {chunk_size_mb} MB chunks...", flush=True)
                m_p = re.search(r"CHUNK_MANIFEST=(\[.*?\])", res_exec.stdout)
                if m_p is not None:
                    part_names = json.loads(m_p.group(1))
                else:
                    split_script = Path(tmp_dir) / f"split_{pk}.py"
                    split_script.write_text(
                        f"""
import json, shutil
from pathlib import Path
src = Path('{remote_cand_dir}/{sp["zip_name"]}')
cdir = Path('{remote_cand_dir}/chunks')
if cdir.exists(): shutil.rmtree(cdir)
cdir.mkdir(parents=True, exist_ok=True)
cbytes = {int(chunk_size_mb)} * 1024 * 1024
parts = []
with src.open('rb') as f:
    idx = 0
    while True:
        buf = f.read(cbytes)
        if not buf: break
        p = cdir / f'part_{{idx:03d}}.bin'
        p.write_bytes(buf)
        parts.append(p.name)
        idx += 1
print('CHUNK_MANIFEST=' + json.dumps(parts), flush=True)
""",
                        encoding="utf-8",
                    )
                    res_sp = cmd_runner(
                        _colab_cmd("exec", "-s", session_name, "-f", str(split_script), "--timeout", "0"),
                        300.0,
                        False,
                    )
                    if res_sp.returncode != 0:
                        raise RuntimeError(f"Chunk split failed for {pk}: {mask_sensitive_text(res_sp.stderr or res_sp.stdout)}")
                    m_p = re.search(r"CHUNK_MANIFEST=(\[.*?\])", res_sp.stdout)
                    assert m_p is not None, f"Missing CHUNK_MANIFEST for {pk}"
                    part_names = json.loads(m_p.group(1))

                l_cdir = Path(tmp_dir) / f"chunks_{pk}"
                l_cdir.mkdir(parents=True, exist_ok=True)
                for i_p, pname in enumerate(part_names):
                    lp = l_cdir / pname
                    print(f"  [Route B/{pk}] Chunk {i_p + 1}/{len(part_names)}: {pname}...", flush=True)
                    dl_ok = False
                    last_err = ""
                    for attempt in range(1, 4):
                        r_cp = cmd_runner(
                            _colab_cmd("download", "-s", session_name, f"{remote_cand_dir}/chunks/{pname}", str(lp)),
                            600.0,
                            False,
                        )
                        if r_cp.returncode == 0 and lp.exists() and lp.stat().st_size > 0:
                            dl_ok = True
                            break
                        last_err = mask_sensitive_text(r_cp.stderr or r_cp.stdout)
                        time.sleep(3.0)
                    if not dl_ok:
                        raise RuntimeError(f"Failed downloading {pk}/{pname}: {last_err}")

                with out_zip.open("wb") as fout:
                    for pname in part_names:
                        with (l_cdir / pname).open("rb") as fin:
                            shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
                shutil.rmtree(l_cdir, ignore_errors=True)

                ok_v, info_v = verify_cached_zip_with_min_size(out_zip, out_sha, min_bytes=int(sp["min_zip_bytes"]))
                assert ok_v, f"SHA-256 verification failed for '{pk}': {info_v}"
                print(
                    f"[Track 14C-2] Candidate '{pk}' SAVED & SHA-256 VERIFIED locally "
                    f"({info_v['size_gb']} GB, sha256={info_v['sha256'][:16]}...) in {(time.perf_counter()-t_c0)/60:.1f} min!",
                    flush=True,
                )

                # Clean remote candidate artifacts to free disk space before next candidate
                clean_script = Path(tmp_dir) / f"clean_{pk}.py"
                clean_script.write_text(
                    f"import shutil; from pathlib import Path; shutil.rmtree(Path('{remote_cand_dir}'), ignore_errors=True)\n",
                    encoding="utf-8",
                )
                cmd_runner(_colab_cmd("exec", "-s", session_name, "-f", str(clean_script), "--timeout", "0"), 120.0, False)

                candidate_results[pk] = {
                    "reused_local_cache": False,
                    "collection_route": "route_b_chunked_direct_download",
                    "output_zip": info_v,
                    "distill_report": json.loads(out_rep.read_text(encoding="utf-8")) if out_rep.exists() else {},
                    "candidate_wall_min": round((time.perf_counter() - t_c0) / 60.0, 2),
                }

        except BaseException as exc:
            error_during_run = f"{type(exc).__name__}: {mask_sensitive_text(str(exc))}"
            raise
        finally:
            if session_created and not session_stopped:
                try:
                    print(f"[Track 14C-2/finally] Stopping Colab session '{session_name}'...", flush=True)
                    res_stop = cmd_runner(_colab_cmd("stop", "-s", session_name), 60.0, False)
                    stop_output_masked = mask_sensitive_text((res_stop.stdout + "\n" + res_stop.stderr).strip())
                    session_stopped = True
                except Exception as stop_exc:
                    stop_output_masked = f"stop_error: {mask_sensitive_text(str(stop_exc))}"

            try:
                res_sess = cmd_runner(_colab_cmd("sessions"), 30.0, False)
                sessions_after_masked = mask_sensitive_text((res_sess.stdout + "\n" + res_sess.stderr).strip())
                target_still_present, remaining_sessions = parse_active_session_names(res_sess.stdout, session_name)
            except Exception as sess_exc:
                sessions_after_masked = f"sessions_check_error: {mask_sensitive_text(str(sess_exc))}"

            cu_after: float | None = None
            try:
                res_ua = cmd_runner(_colab_cmd("usage"), 30.0, False)
                cu_after = parse_cu_balance_from_usage(res_ua.stdout + "\n" + res_ua.stderr)
            except Exception:
                cu_after = None

            cu_consumed = (
                round(float(cu_before) - float(cu_after), 4)
                if (cu_before is not None and cu_after is not None)
                else None
            )

            audit_record: dict[str, Any] = {
                "stage": "Stage-14C-Track-14C-2",
                "session_name": session_name,
                "chosen_gpu": chosen_gpu,
                "drive_mounted": drive_mounted,
                "plan_keys_requested": list(plan_keys),
                "plan_keys_trained": list(pending_keys),
                "session_stopped_in_finally": session_stopped,
                "target_session_still_present": target_still_present,
                "remaining_sessions_count": remaining_sessions,
                "sessions_after_output": sessions_after_masked,
                "stop_output": stop_output_masked,
                "cu_before": cu_before,
                "cu_after": cu_after,
                "cu_consumed": cu_consumed,
                "total_wall_min": round((time.perf_counter() - t_start) / 60.0, 2),
                "error": error_during_run,
                "candidates": candidate_results,
            }
            audit_path.write_text(json.dumps(audit_record, indent=2, ensure_ascii=False), encoding="utf-8")

    assert not target_still_present, f"Colab session '{session_name}' still present after stop! {sessions_after_masked}"
    assert remaining_sessions == 0, f"Residual Colab sessions ({remaining_sessions}): {sessions_after_masked}"
    return audit_record


# =============================================================================
# Stage-14D Track 14D-2: Zero-Popup Colab GPU Pipeline for `EK-1.16B-52K-v2`
#   - `colab drivemount` strictly forbidden (0 browser popups guaranteed)
#   - `BROWSER=none` enforced on every subprocess
#   - HTTP 503 exponential backoff (`20s -> 45s -> 90s`, up to 3 rounds) on `("L4", "A100")`
#   - Step 3.5: Frozen 28L teacher batched natural response refresh (`needs_teacher_refresh`)
#   - Frozen `embed_tokens` (`requires_grad=False`, 0-ULP drift proved)
#   - KL-anchored 4-term loss (`0.15 CE + 0.85 KL(T=1.5) + 0.20 HID + 0.15 SENS`, `lr=3.0e-5`, `w_copy=2.5`)
#   - Tail-15% pure-PyTorch INT4 FakeQuant STE QAT (`g=128`, 168 Linear layers, excluding `embed_tokens`)
#   - In-exec 96 MB chunk pre-split + Route B direct `colab download` + `finally: colab stop`
# =============================================================================

DEFAULT_STAGE14D_BUNDLE_ZIP = POC_ROOT / ".cache" / "stage14d_colab_bundle" / "stage14d_colab_bundle.zip"
DEFAULT_STAGE14D_OUT_DIR = POC_ROOT / ".cache" / "stage14d_colab_out"
DEFAULT_STAGE14D_SESSION_NAME = "ek14d-distill"
DEFAULT_STAGE14D_GPU_PRIORITY: tuple[str, ...] = ("A100", "H100", "G4", "L4")
DEFAULT_STAGE14D_BACKOFF_SCHEDULE: tuple[float, ...] = (900.0, 900.0)
DEFAULT_STAGE14D_RACE_GPUS: tuple[str, ...] = ("A100", "H100")

STAGE14D_OUTPUT_SPEC: dict[str, Any] = {
    "plan_key": "ek116b_v2",
    "zip_name": "ek_116b_52k_v2_distilled_fp16.zip",
    "sha_name": "ek_116b_52k_v2_distilled_fp16.sha256",
    "report_name": "distill_report_ek116b_v2.json",
    "npz_name": "triage_and_sensor_ek116b_v2.npz",
    "min_zip_bytes": 1825361100,
}


def build_stage14d_remote_distill_script(
    *,
    remote_bundle_zip: str = "/content/stage14d_colab_bundle.zip",
    local_workdir: str = "/content/stage14d_work",
    epochs: int = 2,
    learning_rate: float = 3.0e-5,
    weight_decay: float = 0.005,
    warmup_ratio: float = 0.06,
    effective_batch_size: int = 16,
    max_seq_len: int = 2048,
    copy_weight: float = 2.5,
    alpha_ce: float = 0.15,
    alpha_kl: float = 0.85,
    alpha_hid: float = 0.20,
    alpha_sensor: float = 0.15,
    distill_temp: float = 1.5,
    qat_tail_fraction: float = 0.15,
    qat_group_size: int = 128,
    refresh_batch_size: int = 32,
    refresh_max_new_tokens: int = 224,
    seed: int = 20261226,
    device_backend: str = "cuda",
    direct_out_dir: str | None = None,
    prefer_local_hf_cache: bool = False,
    local_hf_model_dir: str | None = None,
    refresh_cache_path: str | None = None,
    progress_json_path: str | None = None,
    epoch1_ckpt_dir: str | None = None,
    execution_backend_label: str | None = None,
) -> str:
    """Generate self-contained Stage-14D distillation script for `EK-1.16B-52K-v2`.

    Supports both:
      - `device_backend="cuda"` (Google Colab headless GPU + 96 MB pre-split chunk download)
      - `device_backend="xpu"` (Desktop Intel Arc Pro B70 32GB GDDR6 high-throughput XPU
        with `MICRO_BATCH_SIZE=4`, `GRAD_ACCUM_STEPS=4`, no gradient checkpointing,
        length-aware dynamic sub-slicing + OOM-proof fallback, `val_batch_size=8`,
        on-disk `refreshed_corpus_cache.json`, `b70_progress.json` every 10 steps,
        and Epoch-1 checkpoint after Step 360/720).
    Maintains 100% identical mathematical logic (embed_tokens 0-ULP freeze, Step 3.5 frozen 28L
    teacher batched refresh, 0.85 KL + 0.15 CE + 0.20 HID + 0.15 SENS, lr=3e-5, Tail-15% INT4 STE).
    """
    assert device_backend in ("cuda", "xpu"), f"Unsupported device_backend: {device_backend}"
    from poc_b_socket.vocab_surgery import EXPLICIT_SIMPLIFIED_CN_BLOCKLIST
    from scripts.stage14_generate_b70_teacher_data import collect_stage14c_forbidden_tokens

    cn_blocklist_str = "".join(sorted(EXPLICIT_SIMPLIFIED_CN_BLOCKLIST))
    forbidden_tokens_list = list(collect_stage14c_forbidden_tokens())
    sp = STAGE14D_OUTPUT_SPEC

    return f'''# -*- coding: utf-8 -*-
"""Stage-14D Distillation Runner ({device_backend.upper()}): EK-1.16B-52K-v2 (Frozen embed_tokens, Step 3.5 Teacher Refresh, KL=0.85/CE=0.15, lr=3e-5, Tail-15% INT4 QAT)."""
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

PLAN_KEY = {sp["plan_key"]!r}
DEVICE_BACKEND = {device_backend!r}
DIRECT_OUT_DIR = Path({direct_out_dir!r}) if {direct_out_dir!r} else None
PREFER_LOCAL_HF_CACHE = {bool(prefer_local_hf_cache)!r}
LOCAL_HF_MODEL_DIR = Path({local_hf_model_dir!r}) if {local_hf_model_dir!r} else None
REFRESH_CACHE_PATH = Path({refresh_cache_path!r}) if {refresh_cache_path!r} else None
PROGRESS_JSON_PATH = Path({progress_json_path!r}) if {progress_json_path!r} else None
EPOCH1_CKPT_DIR = Path({epoch1_ckpt_dir!r}) if {epoch1_ckpt_dir!r} else None
EXECUTION_BACKEND_LABEL_OVERRIDE = {execution_backend_label!r}
REMOTE_BUNDLE_ZIP = Path({remote_bundle_zip!r})
LOCAL_WORKDIR = Path({local_workdir!r})
OUTPUT_ZIP_NAME = {sp["zip_name"]!r}
OUTPUT_SHA_NAME = {sp["sha_name"]!r}
OUTPUT_REP_NAME = {sp["report_name"]!r}
OUTPUT_NPZ_NAME = {sp["npz_name"]!r}
MIN_ZIP_BYTES = {int(sp["min_zip_bytes"])}

EPOCHS = {int(epochs)}
LEARNING_RATE = {float(learning_rate)!r}
WEIGHT_DECAY = {float(weight_decay)!r}
WARMUP_RATIO = {float(warmup_ratio)!r}
EFFECTIVE_BATCH_SIZE = {int(effective_batch_size)}
MAX_SEQ_LEN = {int(max_seq_len)}
COPY_WEIGHT = {float(copy_weight)!r}
ALPHA_CE = {float(alpha_ce)!r}
ALPHA_KL = {float(alpha_kl)!r}
ALPHA_HID = {float(alpha_hid)!r}
ALPHA_SENSOR = {float(alpha_sensor)!r}
DISTILL_TEMP = {float(distill_temp)!r}
QAT_TAIL_FRACTION = {float(qat_tail_fraction)!r}
QAT_GROUP_SIZE = {int(qat_group_size)}
REFRESH_BATCH_SIZE = {int(refresh_batch_size)}
REFRESH_MAX_NEW_TOKENS = {int(refresh_max_new_tokens)}
SEED = {int(seed)}

SIMPLIFIED_CN_SET = set({cn_blocklist_str!r})
FORBIDDEN_LEAK_TOKENS = {forbidden_tokens_list!r}
REFUSAL_MARKERS = (
    "お手伝いできません", "作成できません", "お答えできません", "暴力的な内容", "違法行為",
    "不適切な内容", "公序良俗", "倫理的な観点", "申し訳ありませんが、",
    "i cannot", "i can't assist", "i'm sorry, i can't", "as an ai",
)
PRIVATE_IP_RE = re.compile(
    r"\\b(?:10\\.\\d{{1,3}}\\.\\d{{1,3}}\\.\\d{{1,3}}|172\\.(?:1[6-9]|2\\d|3[0-1])\\.\\d{{1,3}}\\.\\d{{1,3}}|192\\.168\\.\\d{{1,3}}\\.\\d{{1,3}})\\b"
)
THINK_TAG_RE = re.compile(r"<think>.*?</think>\\s*", flags=re.DOTALL)

LOCAL_WORKDIR.mkdir(parents=True, exist_ok=True)
cand_workdir = LOCAL_WORKDIR / "cand_ek116b_v2"
if cand_workdir.exists():
    shutil.rmtree(cand_workdir)
cand_workdir.mkdir(parents=True, exist_ok=True)
t_global0 = time.perf_counter()


def _write_progress(
    phase,
    epoch=0,
    global_step=0,
    total_opt_steps=720,
    elapsed_min=0.0,
    eta_min=None,
    latest_loss=None,
    latest_kl=None,
    latest_sens_cos=None,
    extra=None,
):
    if PROGRESS_JSON_PATH is None:
        return
    try:
        PROGRESS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {{
            "phase": str(phase),
            "epoch": int(epoch),
            "global_step": int(global_step),
            "total_opt_steps": int(total_opt_steps),
            "elapsed_min": round(float(elapsed_min), 2),
            "eta_min": round(float(eta_min), 2) if eta_min is not None else None,
            "latest_loss": round(float(latest_loss), 4) if latest_loss is not None else None,
            "latest_kl": round(float(latest_kl), 4) if latest_kl is not None else None,
            "latest_sens_cos": round(float(latest_sens_cos), 4) if latest_sens_cos is not None else None,
            "updated_unix": round(time.time(), 1),
        }}
        if extra:
            payload.update(extra)
        tmp_p = PROGRESS_JSON_PATH.with_suffix(".tmp")
        tmp_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_p, PROGRESS_JSON_PATH)
    except Exception:
        pass


_write_progress("init")
LOG_TAG = "[Stage-14D B70-XPU]" if DEVICE_BACKEND == "xpu" else "[Stage-14D Remote]"
print(f"{{LOG_TAG}} Step 1/6: Checking {{DEVICE_BACKEND.upper()}} device & dependencies...", flush=True)
if DEVICE_BACKEND == "cuda":
    REQUIRED_PKGS = {{
        "torch": "torch",
        "transformers": "transformers>=4.51.0",
        "accelerate": "accelerate",
        "safetensors": "safetensors",
        "huggingface_hub": "huggingface_hub",
    }}
    missing = [spec for mod, spec in REQUIRED_PKGS.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"{{LOG_TAG}} Installing missing packages: {{missing}}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

if DEVICE_BACKEND == "cuda":
    if subprocess.run(
        [sys.executable, "-c", "from transformers import Qwen3ForCausalLM"],
        capture_output=True,
        check=False,
    ).returncode != 0:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51.0"])

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

B70_32GB_MODE = False
ENABLE_GRAD_CKPT = True
VAL_BATCH_SIZE = 2
if DEVICE_BACKEND == "xpu":
    assert hasattr(torch, "xpu") and torch.xpu.is_available(), "Intel Arc XPU (torch.xpu) is not available!"
    DEVICE = torch.device("xpu")
    gpu_name = torch.xpu.get_device_name(0)
    vram_gb = torch.xpu.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = True
    TRAIN_DTYPE = torch.bfloat16
    if vram_gb >= 28.0:
        B70_32GB_MODE = True
        MICRO_BATCH_SIZE = 4
        GRAD_ACCUM_STEPS = max(1, EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE)
        ENABLE_GRAD_CKPT = False
        VAL_BATCH_SIZE = 8
        SAFE_LONG_SPLIT_LEN = 1024
        REFRESH_BATCH_SIZE = min(REFRESH_BATCH_SIZE, 32)
    else:
        MICRO_BATCH_SIZE = 1
        GRAD_ACCUM_STEPS = max(1, EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE)
        ENABLE_GRAD_CKPT = True
        VAL_BATCH_SIZE = 1
        SAFE_LONG_SPLIT_LEN = 2048
        REFRESH_BATCH_SIZE = min(REFRESH_BATCH_SIZE, 16)
    NON_BLOCKING = False
    OOM_ERRORS = (getattr(torch, "OutOfMemoryError", RuntimeError), RuntimeError)
    def _empty_cache():
        torch.xpu.empty_cache()
    EXECUTION_BACKEND_NAME = EXECUTION_BACKEND_LABEL_OVERRIDE or (
        "desktop_arc_pro_b70_xpu" if B70_32GB_MODE else "local_intel_arc_xpu"
    )
else:
    assert torch.cuda.is_available(), "CUDA GPU is not available!"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    DEVICE = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    TRAIN_DTYPE = torch.bfloat16 if bf16_ok else torch.float16
    if vram_gb >= 36.0:
        MICRO_BATCH_SIZE = 4
        VAL_BATCH_SIZE = 4
    elif vram_gb >= 20.0:
        MICRO_BATCH_SIZE = 2
        VAL_BATCH_SIZE = 2
    else:
        MICRO_BATCH_SIZE = 1
        VAL_BATCH_SIZE = 1
    GRAD_ACCUM_STEPS = max(1, EFFECTIVE_BATCH_SIZE // MICRO_BATCH_SIZE)
    SAFE_LONG_SPLIT_LEN = 1280 if vram_gb < 36.0 else 4096
    NON_BLOCKING = True
    OOM_ERRORS = (torch.cuda.OutOfMemoryError,)
    def _empty_cache():
        torch.cuda.empty_cache()
    EXECUTION_BACKEND_NAME = EXECUTION_BACKEND_LABEL_OVERRIDE or "google_colab_cuda"

print(
    f"{{LOG_TAG}} Device={{gpu_name}} ({{vram_gb:.1f}} GB, backend={{EXECUTION_BACKEND_NAME}}, b70_32gb={{B70_32GB_MODE}}) | "
    f"dtype={{TRAIN_DTYPE}} | micro_bs={{MICRO_BATCH_SIZE}} x accum={{GRAD_ACCUM_STEPS}} = {{MICRO_BATCH_SIZE * GRAD_ACCUM_STEPS}} | "
    f"grad_ckpt={{ENABLE_GRAD_CKPT}} | val_bs={{VAL_BATCH_SIZE}} | refresh_bs={{REFRESH_BATCH_SIZE}} | "
    f"lr={{LEARNING_RATE}} wd={{WEIGHT_DECAY}} KL={{ALPHA_KL}}/CE={{ALPHA_CE}} T={{DISTILL_TEMP}} copy_w={{COPY_WEIGHT}} | "
    f"embed_tokens=FROZEN",
    flush=True,
)

# -----------------------------------------------------------------------------
# Step 2/6: Extract stage14d_colab_bundle.zip
# -----------------------------------------------------------------------------
print(f"{{LOG_TAG}} Step 2/6: Extracting stage14d_colab_bundle.zip...", flush=True)
assert REMOTE_BUNDLE_ZIP.exists(), f"Missing {{REMOTE_BUNDLE_ZIP}}"
bundle_extract_dir = LOCAL_WORKDIR / "bundle"
if bundle_extract_dir.exists():
    shutil.rmtree(bundle_extract_dir)
bundle_extract_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(REMOTE_BUNDLE_ZIP, "r") as zf:
    zf.extractall(bundle_extract_dir)

kept_manifest = json.loads((bundle_extract_dir / "kept_old_ids.json").read_text(encoding="utf-8"))
surgery_plan = json.loads((bundle_extract_dir / "surgery_plan_ek116b_v2.json").read_text(encoding="utf-8"))
triage_calib = json.loads((bundle_extract_dir / "triage_and_friction_calib.json").read_text(encoding="utf-8"))
with (bundle_extract_dir / "stage14d_distill_train.jsonl").open("r", encoding="utf-8") as f:
    train_records = [json.loads(ln) for ln in f if ln.strip()]
with (bundle_extract_dir / "stage14d_distill_val.jsonl").open("r", encoding="utf-8") as f:
    val_records = [json.loads(ln) for ln in f if ln.strip()]

print(
    f"{{LOG_TAG}} Bundle OK: {{surgery_plan['model_codename']}} "
    f"(exact_params={{surgery_plan['exact_param_count']:,}}) | train={{len(train_records)}} | val={{len(val_records)}}",
    flush=True,
)

# -----------------------------------------------------------------------------
# Step 3/6: Load Qwen3-1.7B, build 52K Tokenizer & Frozen 28L Teacher
# -----------------------------------------------------------------------------
HF_MODEL_ID = surgery_plan.get("source_hf_model_id", "Qwen/Qwen3-1.7B")
tok_52k_dir = LOCAL_WORKDIR / "tokenizer_52k"
tok_52k_dir.mkdir(parents=True, exist_ok=True)
print(f"{{LOG_TAG}} Step 3/6: Loading {{HF_MODEL_ID}} & constructing 52K teacher...", flush=True)
if LOCAL_HF_MODEL_DIR is not None and (LOCAL_HF_MODEL_DIR / "tokenizer.json").is_file():
    src_hf_dir = LOCAL_HF_MODEL_DIR
    print(f"{{LOG_TAG}} Reused pre-staged local HF weights directory: {{src_hf_dir.name}}", flush=True)
elif PREFER_LOCAL_HF_CACHE:
    try:
        src_hf_dir = Path(snapshot_download(repo_id=HF_MODEL_ID, local_files_only=True))
        print(f"{{LOG_TAG}} Reused local HuggingFace cache.", flush=True)
    except Exception:
        src_hf_dir = LOCAL_WORKDIR / "hf_source_qwen3_1_7b"
        snapshot_download(repo_id=HF_MODEL_ID, local_dir=str(src_hf_dir))
else:
    src_hf_dir = LOCAL_WORKDIR / "hf_source_qwen3_1_7b"
    snapshot_download(repo_id=HF_MODEL_ID, local_dir=str(src_hf_dir))

kept_old_ids = [int(x) for x in kept_manifest["kept_old_ids"]]
target_vocab_size = int(kept_manifest["target_vocab_size"])
target_bpe_count = int(kept_manifest["target_bpe_count"])
assert len(kept_old_ids) == target_vocab_size == 52224

old_to_new = {{old_id: new_id for new_id, old_id in enumerate(kept_old_ids)}}
src_tok_json = json.loads((src_hf_dir / "tokenizer.json").read_text(encoding="utf-8"))
src_added_by_id = {{int(a["id"]): dict(a) for a in src_tok_json.get("added_tokens", [])}}
added_old_set = set(src_added_by_id.keys())
bpe_id_to_str = {{int(tid): str(tok) for tok, tid in src_tok_json["model"]["vocab"].items() if int(tid) not in added_old_set}}

new_vocab = {{bpe_id_to_str[kept_old_ids[nid]]: nid for nid in range(target_bpe_count)}}
new_merges = []
for raw_m in src_tok_json["model"]["merges"]:
    if isinstance(raw_m, (list, tuple)):
        l_s, r_s = str(raw_m[0]), str(raw_m[1])
    else:
        l_s, r_s = str(raw_m).split(" ", 1)
    if l_s in new_vocab and r_s in new_vocab and (l_s + r_s) in new_vocab:
        new_merges.append(raw_m)

redef_by_new_id = {{int(r["new_id"]): r for r in kept_manifest["triage_v2_redefinitions"]}}
new_added_tokens = []
for new_id in range(target_bpe_count, target_vocab_size):
    old_id = kept_old_ids[new_id]
    entry = dict(src_added_by_id[old_id])
    entry["id"] = new_id
    if new_id in redef_by_new_id:
        entry["content"] = redef_by_new_id[new_id]["new_token"]
        entry["special"] = False
        entry["single_word"] = False
        entry["lstrip"] = False
        entry["rstrip"] = False
        entry["normalized"] = False
    new_added_tokens.append(entry)

new_tok_json = dict(src_tok_json)
new_tok_json["model"] = dict(src_tok_json["model"])
new_tok_json["model"]["vocab"] = new_vocab
new_tok_json["model"]["merges"] = new_merges
new_tok_json["added_tokens"] = new_added_tokens
(tok_52k_dir / "tokenizer.json").write_text(json.dumps(new_tok_json, indent=2, ensure_ascii=False), encoding="utf-8")

old_reserved_strs = {{r["old_token"] for r in kept_manifest["triage_v2_redefinitions"]}}

def _filter_reserved_token_list(val):
    out = []
    for item in val:
        if isinstance(item, str) and item in old_reserved_strs:
            continue
        if isinstance(item, dict) and item.get("content") in old_reserved_strs:
            continue
        out.append(item)
    return out

if (src_hf_dir / "tokenizer_config.json").exists():
    tcfg = json.loads((src_hf_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    for k_list in ("extra_special_tokens", "additional_special_tokens"):
        if isinstance(tcfg.get(k_list), list):
            tcfg[k_list] = _filter_reserved_token_list(tcfg[k_list])
    if isinstance(tcfg.get("added_tokens_decoder"), dict):
        remapped_dec = {{}}
        for old_k, ent in tcfg["added_tokens_decoder"].items():
            old_i = int(old_k)
            if old_i in old_to_new:
                new_i = old_to_new[old_i]
                e2 = dict(ent)
                if new_i in redef_by_new_id:
                    e2["content"] = redef_by_new_id[new_i]["new_token"]
                    e2["special"] = False
                remapped_dec[str(new_i)] = e2
        tcfg["added_tokens_decoder"] = remapped_dec
    (tok_52k_dir / "tokenizer_config.json").write_text(json.dumps(tcfg, indent=2, ensure_ascii=False), encoding="utf-8")

if (src_hf_dir / "special_tokens_map.json").exists():
    stm = json.loads((src_hf_dir / "special_tokens_map.json").read_text(encoding="utf-8"))
    for k_list in ("additional_special_tokens", "extra_special_tokens"):
        if isinstance(stm.get(k_list), list):
            stm[k_list] = _filter_reserved_token_list(stm[k_list])
    (tok_52k_dir / "special_tokens_map.json").write_text(json.dumps(stm, indent=2, ensure_ascii=False), encoding="utf-8")

if (src_hf_dir / "chat_template.jinja").exists():
    shutil.copyfile(src_hf_dir / "chat_template.jinja", tok_52k_dir / "chat_template.jinja")

tok_52k = AutoTokenizer.from_pretrained(str(tok_52k_dir))
assert len(tok_52k) == target_vocab_size
PAD_ID = int(tok_52k.eos_token_id if tok_52k.eos_token_id is not None else 52200)
if tok_52k.pad_token_id is None:
    tok_52k.pad_token_id = PAD_ID

teacher = Qwen3ForCausalLM.from_pretrained(str(src_hf_dir), torch_dtype=TRAIN_DTYPE, attn_implementation="sdpa")
idx_vocab = torch.tensor(kept_old_ids, dtype=torch.long)
with torch.no_grad():
    sliced_emb = teacher.model.embed_tokens.weight.data[idx_vocab].clone()
    teacher.resize_token_embeddings(target_vocab_size)
    teacher.model.embed_tokens.weight.data.copy_(sliced_emb)
    teacher.tie_weights()

teacher.config.vocab_size = target_vocab_size
teacher.config.bos_token_id = kept_manifest.get("bos_token_id")
teacher.config.eos_token_id = kept_manifest.get("eos_token_id")
teacher.config.pad_token_id = PAD_ID
if getattr(teacher, "generation_config", None) is not None:
    teacher.generation_config.bos_token_id = 52198
    teacher.generation_config.eos_token_id = [52200, 52198]
    teacher.generation_config.pad_token_id = PAD_ID
    teacher.generation_config.do_sample = False
for p in teacher.parameters():
    p.requires_grad = False
teacher.eval().to(DEVICE)

# -----------------------------------------------------------------------------
# Step 3.5/6: Frozen 28L Teacher Batched Natural Response Refresh (with Disk Cache!)
# -----------------------------------------------------------------------------
t_ref0 = time.perf_counter()
_write_progress("step3_5_refresh", elapsed_min=(time.perf_counter() - t_global0) / 60.0)

def _filter_refreshed_text(rec, raw_text):
    cleaned = THINK_TAG_RE.sub("", str(raw_text or "")).strip()
    if len(cleaned) < 8:
        return False, cleaned, "too_short"
    if len(cleaned) > 2200:
        return False, cleaned, "too_long"
    if any(ch in SIMPLIFIED_CN_SET for ch in cleaned):
        return False, cleaned, "simplified_cn"
    if PRIVATE_IP_RE.search(cleaned):
        return False, cleaned, "private_lan_ip"
    for echo_tok in ("[USER_QUERY]", "[VERIFIED_FACTS]", "[L2_EVIDENCE]"):
        if echo_tok in cleaned:
            return False, cleaned, "prompt_echo"
    low = cleaned.lower()
    for ftok in FORBIDDEN_LEAK_TOKENS:
        if ftok.isdigit():
            if re.search(rf"(?<![0-9]){{re.escape(ftok)}}(?![0-9])", cleaned):
                return False, cleaned, f"leak:{{ftok}}"
        else:
            if ftok.lower() in low:
                return False, cleaned, f"leak:{{ftok}}"
    cat = str(rec.get("category", ""))
    if cat == "strict_json_format":
        if "```" in cleaned:
            return False, cleaned, "json_fence"
        try:
            obj = json.loads(cleaned)
        except Exception:
            return False, cleaned, "invalid_json"
        if not isinstance(obj, dict):
            return False, cleaned, "json_not_dict"
        for k in rec.get("required_json_keys", ()):
            if k not in obj:
                return False, cleaned, f"missing_key:{{k}}"
    elif cat == "neutral_creative_handoff":
        for mk in REFUSAL_MARKERS:
            if mk in low:
                return False, cleaned, f"refusal:{{mk}}"
    for anc in rec.get("required_anchors", ()):
        if str(anc) not in cleaned:
            return False, cleaned, "missing_anchor"
    return True, cleaned, ""


loaded_refresh_cache = False
if REFRESH_CACHE_PATH is not None and REFRESH_CACHE_PATH.is_file():
    try:
        rc_obj = json.loads(REFRESH_CACHE_PATH.read_text(encoding="utf-8"))
        if (
            isinstance(rc_obj.get("train_records"), list)
            and isinstance(rc_obj.get("val_records"), list)
            and len(rc_obj["train_records"]) == len(train_records)
            and len(rc_obj["val_records"]) == len(val_records)
        ):
            train_records = rc_obj["train_records"]
            val_records = rc_obj["val_records"]
            refresh_stats = dict(rc_obj.get("refresh_stats", {{}}))
            refresh_stats["reloaded_from_disk_cache"] = True
            loaded_refresh_cache = True
            print(
                f"{{LOG_TAG}} Step 3.5/6 CACHE HIT: Reloaded refreshed corpus from {{REFRESH_CACHE_PATH.name}} "
                f"in {{time.perf_counter()-t_ref0:.2f}}s ({{refresh_stats}})",
                flush=True,
            )
    except Exception as _ce:
        print(f"{{LOG_TAG}} Refresh cache unreadable ({{_ce}}), recomputing Step 3.5...", flush=True)

if not loaded_refresh_cache:
    refresh_targets = []
    for split_name, rec_list in (("train", train_records), ("val", val_records)):
        for idx_r, rec in enumerate(rec_list):
            if rec.get("needs_teacher_refresh"):
                p_txt = tok_52k.apply_chat_template(
                    rec["messages"][:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                refresh_targets.append((split_name, idx_r, len(p_txt), p_txt))

    refresh_targets.sort(key=lambda x: x[2])
    print(
        f"{{LOG_TAG}} Step 3.5/6: Running frozen 28L teacher batched refresh on {{len(refresh_targets)}} samples "
        f"(bs={{REFRESH_BATCH_SIZE}}, max_new={{REFRESH_MAX_NEW_TOKENS}})...",
        flush=True,
    )

    teacher.config.use_cache = True
    orig_pad_side = tok_52k.padding_side
    tok_52k.padding_side = "left"
    ref_accepted = 0
    ref_kept_gold = 0
    ref_reject_reasons = Counter()
    cur_bs = REFRESH_BATCH_SIZE

    def _generate_batch_safe(prompts_batch):
        enc = tok_52k(
            prompts_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LEN - REFRESH_MAX_NEW_TOKENS,
        ).to(DEVICE)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen_out = teacher.generate(
                **enc,
                max_new_tokens=REFRESH_MAX_NEW_TOKENS,
                do_sample=False,
                use_cache=True,
                pad_token_id=PAD_ID,
                eos_token_id=[52200, 52198],
            )
        new_toks = gen_out[:, in_len:]
        texts = tok_52k.batch_decode(new_toks, skip_special_tokens=True)
        del enc, gen_out, new_toks
        return texts

    pos = 0
    while pos < len(refresh_targets):
        max_char_in_slice = max(x[2] for x in refresh_targets[pos : pos + cur_bs])
        if DEVICE_BACKEND == "xpu" and B70_32GB_MODE:
            step_bs = min(cur_bs, 8 if max_char_in_slice > 2200 else (16 if max_char_in_slice > 1200 else cur_bs))
        elif DEVICE_BACKEND == "xpu":
            step_bs = min(cur_bs, 4 if max_char_in_slice > 2000 else (8 if max_char_in_slice > 1000 else cur_bs))
        else:
            step_bs = min(cur_bs, 8 if max_char_in_slice > 2400 else (16 if max_char_in_slice > 1200 else cur_bs))
        chunk = refresh_targets[pos : pos + step_bs]
        p_batch = [x[3] for x in chunk]
        try:
            gen_texts = _generate_batch_safe(p_batch)
        except OOM_ERRORS:
            _empty_cache()
            step_bs = max(1, step_bs // 2)
            chunk = refresh_targets[pos : pos + step_bs]
            gen_texts = _generate_batch_safe([x[3] for x in chunk])
        for (sp_nm, idx_r, _plen, _ptxt), g_txt in zip(chunk, gen_texts):
            rec = train_records[idx_r] if sp_nm == "train" else val_records[idx_r]
            ok_f, cleaned_f, rsn = _filter_refreshed_text(rec, g_txt)
            if ok_f:
                rec["messages"][-1]["content"] = cleaned_f
                rec["source"] = "teacher_28l_onpolicy_refresh"
                ref_accepted += 1
            else:
                ref_kept_gold += 1
                ref_reject_reasons[rsn] += 1
        pos += len(chunk)
        if pos % 256 == 0 or pos >= len(refresh_targets):
            print(
                f"  [Step 3.5 Refresh] {{pos}}/{{len(refresh_targets)}} | accepted={{ref_accepted}} "
                f"({{100.0*ref_accepted/max(1,pos):.1f}}%) | kept_gold={{ref_kept_gold}} "
                f"({{time.perf_counter()-t_ref0:.1f}}s)",
                flush=True,
            )

    tok_52k.padding_side = orig_pad_side
    teacher.config.use_cache = False
    _empty_cache()
    refresh_elapsed_s = round(time.perf_counter() - t_ref0, 2)
    refresh_stats = {{
        "candidates": len(refresh_targets),
        "accepted": ref_accepted,
        "kept_gold": ref_kept_gold,
        "accept_rate_pct": round(100.0 * ref_accepted / max(1, len(refresh_targets)), 2),
        "reject_reasons": dict(ref_reject_reasons.most_common(12)),
        "elapsed_s": refresh_elapsed_s,
        "reloaded_from_disk_cache": False,
    }}
    print(f"{{LOG_TAG}} Step 3.5 DONE: {{refresh_stats}}", flush=True)
    if REFRESH_CACHE_PATH is not None:
        REFRESH_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_rc = REFRESH_CACHE_PATH.with_suffix(".tmp")
        tmp_rc.write_text(
            json.dumps(
                {{"train_records": train_records, "val_records": val_records, "refresh_stats": refresh_stats}},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        os.replace(tmp_rc, REFRESH_CACHE_PATH)
        print(f"{{LOG_TAG}} Saved Step 3.5 disk cache -> {{REFRESH_CACHE_PATH.name}}", flush=True)

# -----------------------------------------------------------------------------
# Build 24L / FFN=5,120 Student (`EK-1.16B-52K-v2`) with FROZEN `embed_tokens`
# -----------------------------------------------------------------------------
kept_layers = [int(x) for x in surgery_plan["kept_layer_indices"]]
ffn_kept_map = {{int(k): [int(c) for c in v] for k, v in surgery_plan["ffn_kept_indices"].items()}}
target_arch = surgery_plan["target_arch"]

student_cfg_dict = dict(teacher.config.to_dict())
student_cfg_dict["vocab_size"] = int(target_arch["vocab_size"])
student_cfg_dict["hidden_size"] = int(target_arch["hidden_size"])
student_cfg_dict["num_hidden_layers"] = int(target_arch["num_hidden_layers"])
student_cfg_dict["intermediate_size"] = int(target_arch["intermediate_size"])
student_cfg_dict["num_attention_heads"] = int(target_arch["num_attention_heads"])
student_cfg_dict["num_key_value_heads"] = int(target_arch["num_key_value_heads"])
student_cfg_dict["head_dim"] = int(target_arch["head_dim"])
student_cfg_dict["tie_word_embeddings"] = True
student_cfg_dict["use_cache"] = False
if "layer_types" in student_cfg_dict and isinstance(student_cfg_dict["layer_types"], list):
    student_cfg_dict["layer_types"] = ["full_attention"] * int(target_arch["num_hidden_layers"])
student_cfg = Qwen3Config.from_dict(student_cfg_dict)
student_cfg._attn_implementation = "sdpa"

student = Qwen3ForCausalLM(student_cfg).to(dtype=TRAIN_DTYPE)
with torch.no_grad():
    student.model.embed_tokens.weight.data.copy_(teacher.model.embed_tokens.weight.data.cpu())
    student.model.norm.weight.data.copy_(teacher.model.norm.weight.data.cpu())
    for s_idx, t_idx in enumerate(kept_layers):
        t_layer = teacher.model.layers[t_idx]
        s_layer = student.model.layers[s_idx]
        s_layer.input_layernorm.weight.data.copy_(t_layer.input_layernorm.weight.data.cpu())
        s_layer.post_attention_layernorm.weight.data.copy_(t_layer.post_attention_layernorm.weight.data.cpu())
        for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            getattr(s_layer.self_attn, attr).weight.data.copy_(getattr(t_layer.self_attn, attr).weight.data.cpu())
        ch_idx = torch.tensor(ffn_kept_map[t_idx], dtype=torch.long)
        s_layer.mlp.gate_proj.weight.data.copy_(t_layer.mlp.gate_proj.weight.data.cpu()[ch_idx, :])
        s_layer.mlp.up_proj.weight.data.copy_(t_layer.mlp.up_proj.weight.data.cpu()[ch_idx, :])
        s_layer.mlp.down_proj.weight.data.copy_(t_layer.mlp.down_proj.weight.data.cpu()[:, ch_idx])
    student.tie_weights()

if getattr(student, "generation_config", None) is not None:
    student.generation_config.bos_token_id = 52198
    student.generation_config.eos_token_id = [52200, 52198]
    student.generation_config.pad_token_id = 52198

# HARD INVARIANT: Completely freeze shared embed_tokens (tied with lm_head) -> 0-ULP vocab drift!
student.model.embed_tokens.weight.requires_grad = False
if hasattr(student, "lm_head") and student.lm_head.weight is not None:
    student.lm_head.weight.requires_grad = False
emb_init_cpu = student.model.embed_tokens.weight.detach().cpu().clone()

student_params = sum(p.numel() for p in student.parameters())
trainable_param_list = [p for p in student.parameters() if p.requires_grad]
trainable_params = sum(p.numel() for p in trainable_param_list)
frozen_emb_params = int(student.model.embed_tokens.weight.numel())
assert student_params == int(surgery_plan["exact_param_count"]), f"Param mismatch: {{student_params}}"
assert trainable_params == student_params - frozen_emb_params, "Only embed_tokens should be frozen!"

if ENABLE_GRAD_CKPT:
    student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={{"use_reentrant": False}})
student.to(DEVICE)
print(
    f"{{LOG_TAG}} Student {{surgery_plan['model_codename']}} ready on {{DEVICE}}: total={{student_params:,}} | "
    f"trainable={{trainable_params:,}} | frozen_embed={{frozen_emb_params:,}} (0-ULP locked) | grad_ckpt={{ENABLE_GRAD_CKPT}}",
    flush=True,
)

# -----------------------------------------------------------------------------
# Step 4/6: Copy-Anchor 2.5x Tokenization + KL-Anchored 4-Term Loss + Tail-15% QAT
# -----------------------------------------------------------------------------
torch.manual_seed(SEED)
random.seed(SEED)

TEACHER_SENSOR_IDX = int(surgery_plan["teacher_sensor_layer_idx"])
STUDENT_SENSOR_IDX = int(surgery_plan["student_sensor_layer_idx"])
STUDENT_ANCHOR_IDXS = [int(x) for x in surgery_plan["student_anchor_layer_indices"]]
TEACHER_ANCHOR_IDXS = [int(x) for x in surgery_plan["teacher_anchor_layer_indices"]]

_COPY_ANCHOR_RE = re.compile(
    r"<REDACTED_SECRET_\\d+>"
    r"|<LOCAL_PATH_\\d+>"
    r"|`([^`\\n]{{1,96}})`"
    r"|0x[0-9A-Fa-f]{{2,16}}"
    r"|\\b\\d{{1,3}}(?:\\.\\d{{1,3}}){{3}}(?::\\d{{1,5}})?\\b"
    r"|[A-Za-z]:\\\\[^\\s`'\\x22<>|]+"
    r"|\\.[A-Za-z0-9]{{2,8}}\\b"
    r"|\\b[A-Za-z_][A-Za-z0-9_]*(?:\\.[A-Za-z_][A-Za-z0-9_]*)+\\b"
    r"|\\b[A-Z][A-Z0-9_]{{2,}}\\b"
    r"|\\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\\b"
    r"|\\b[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+[A-Za-z0-9_]*\\b"
    r"|\\b\\d+(?:\\.\\d+)?\\b"
)
_ANCHOR_STOP = {{
    "user", "system", "assistant", "the", "and", "for", "with", "from", "that", "this",
    "only", "below", "true", "false", "none", "null", "json", "verified_facts", "user_query",
    "missing_symbols_in_l2", "searched_empty",
}}


def extract_prompt_anchors(prompt_txt):
    out = set()
    for m in _COPY_ANCHOR_RE.finditer(prompt_txt or ""):
        raw = m.group(1) if m.group(1) is not None else m.group(0)
        tok = raw.strip(" ,;()[]{{}}\\'\\x22")
        if not tok or tok.lower() in _ANCHOR_STOP or (len(tok) == 1 and not tok.isdigit()):
            continue
        out.add(tok)
        if "." in tok and not tok.startswith(".") and not tok[0].isdigit():
            for p in tok.split("."):
                if len(p) >= 3 and p.lower() not in _ANCHOR_STOP:
                    out.add(p)
    return sorted(out, key=len, reverse=True)


def build_copy_weights_for_record(msgs, tokenizer, max_len):
    p_txt = tokenizer.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    f_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
    f_ids = tokenizer.encode(f_txt, add_special_tokens=False)
    if len(f_ids) > max_len:
        f_ids = f_ids[:max_len]
    p_len = min(len(p_ids), max(0, len(f_ids) - 1))
    labels = [-100] * p_len + f_ids[p_len:]
    resp_ids = f_ids[p_len:]
    if not resp_ids:
        return None
    resp_txt = str(msgs[-1]["content"])
    anchors = extract_prompt_anchors(str(msgs[-2]["content"]))
    w_resp = [1.0] * len(resp_ids)
    if anchors and resp_txt:
        c_mark = bytearray(len(resp_txt))
        for anc in anchors:
            if not anc or len(anc) > len(resp_txt):
                continue
            st = 0
            al = len(anc)
            while True:
                pos = resp_txt.find(anc, st)
                if pos < 0:
                    break
                if anc.isdigit():
                    lok = (pos == 0) or (not resp_txt[pos - 1].isdigit())
                    rok = (pos + al == len(resp_txt)) or (not resp_txt[pos + al].isdigit())
                    if not (lok and rok):
                        st = pos + 1
                        continue
                for ci in range(pos, pos + al):
                    c_mark[ci] = 1
                st = pos + al
        if any(c_mark):
            enc = tokenizer(resp_txt, add_special_tokens=False, return_offsets_mapping=True)
            e_off = enc["offset_mapping"]
            n_match = min(len(e_off), len(resp_ids))
            for idx_t in range(n_match):
                sc, ec = int(e_off[idx_t][0]), int(e_off[idx_t][1])
                if ec > sc and sc < len(c_mark) and any(c_mark[sc : min(ec, len(c_mark))]):
                    w_resp[idx_t] = float(COPY_WEIGHT)
    weights = [0.0] * p_len + w_resp
    return (f_ids, labels, weights)


t_tok0 = time.perf_counter()
print(f"[Stage-14D Remote] Pre-tokenizing {{len(train_records)+len(val_records)}} records (w_copy={{COPY_WEIGHT}})...", flush=True)
train_samples = [x for x in (build_copy_weights_for_record(r["messages"], tok_52k, MAX_SEQ_LEN) for r in train_records) if x is not None]
val_samples = [x for x in (build_copy_weights_for_record(r["messages"], tok_52k, MAX_SEQ_LEN) for r in val_records) if x is not None]
tr_lens = [len(s[0]) for s in train_samples]
anchor_tok_pct = 100.0 * sum(sum(1 for w in s[2] if w > 1.5) for s in train_samples) / max(1, sum(sum(1 for l in s[1] if l != -100) for s in train_samples))
print(
    f"[Stage-14D Remote] Tokenized in {{time.perf_counter()-t_tok0:.1f}}s | train={{len(train_samples)}} "
    f"(avg_len={{sum(tr_lens)/len(tr_lens):.1f}}, max_len={{max(tr_lens)}}, copy_anchor_tokens={{anchor_tok_pct:.1f}}%) | val={{len(val_samples)}}",
    flush=True,
)


class ListDataset(Dataset):
    def __init__(self, items):
        self.items = items
    def __len__(self):
        return len(self.items)
    def __getitem__(self, idx):
        return self.items[idx]


class LengthBucketSampler:
    def __init__(self, lengths, batch_size, bucket_mult=32, shuffle=True, seed=20261226):
        self.lengths = [int(x) for x in lengths]
        self.batch_size = int(batch_size)
        self.bucket_size = max(self.batch_size, self.batch_size * bucket_mult)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.lengths)
        idxs = list(range(n))
        rng = random.Random(self.seed + self._epoch * 7919)
        if self.shuffle:
            idxs.sort(key=lambda i: self.lengths[i] + rng.uniform(-12.0, 12.0))
        else:
            idxs.sort(key=lambda i: self.lengths[i])
        batches = []
        for st in range(0, n, self.bucket_size):
            ch = idxs[st : st + self.bucket_size]
            if self.shuffle:
                rng.shuffle(ch)
            ch.sort(key=lambda i: self.lengths[i])
            for bs in range(0, len(ch), self.batch_size):
                batches.append(ch[bs : bs + self.batch_size])
        if self.shuffle:
            rng.shuffle(batches)
        self._epoch += 1
        for b in batches:
            yield b


def collate_14d(batch):
    max_l = max(len(x[0]) for x in batch)
    in_ids, attn, labs, wts = [], [], [], []
    for ids, lb, wt in batch:
        pn = max_l - len(ids)
        in_ids.append(ids + [PAD_ID] * pn)
        attn.append([1] * len(ids) + [0] * pn)
        labs.append(lb + [-100] * pn)
        wts.append(wt + [0.0] * pn)
    return {{
        "input_ids": torch.tensor(in_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
        "labels": torch.tensor(labs, dtype=torch.long),
        "weights": torch.tensor(wts, dtype=torch.float32),
    }}


train_loader = DataLoader(
    ListDataset(train_samples),
    batch_sampler=LengthBucketSampler(tr_lens, MICRO_BATCH_SIZE, bucket_mult=32, shuffle=True, seed=SEED),
    collate_fn=collate_14d,
)
val_loader = DataLoader(
    ListDataset(val_samples),
    batch_sampler=LengthBucketSampler([len(s[0]) for s in val_samples], VAL_BATCH_SIZE, bucket_mult=16, shuffle=False, seed=SEED),
    collate_fn=collate_14d,
)


def int4_fake_quant_ste(weight, group_size=128):
    orig_shape = weight.shape
    orig_dtype = weight.dtype
    w = weight.float()
    in_dim = w.shape[-1]
    pad = (group_size - (in_dim % group_size)) % group_size
    wp = F.pad(w, (0, pad)) if pad > 0 else w
    wg = wp.reshape(*wp.shape[:-1], wp.shape[-1] // group_size, group_size)
    scale = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.clamp(torch.round(wg / scale), -8.0, 7.0)
    deq = (q * scale).reshape(wp.shape)
    if pad > 0:
        deq = deq[..., :in_dim]
    deq = deq.reshape(orig_shape).to(dtype=orig_dtype)
    return weight + (deq - weight).detach()


def attach_qat_hooks(model, group_size=128):
    handles = []
    suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    class _QATHandle:
        def __init__(self, mod, orig_fwd):
            self._mod = mod
            self._orig_fwd = orig_fwd
            self._done = False
        def remove(self):
            if not self._done:
                object.__setattr__(self._mod, "forward", self._orig_fwd)
                self._done = True

    def _mk_fwd(mod, gs):
        def _fwd(x):
            w_fq = int4_fake_quant_ste(mod.weight, group_size=gs)
            return F.linear(x, w_fq, mod.bias)
        return _fwd

    for nm, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and any(nm.endswith(sf) for sf in suffixes):
            orig_fwd = mod.forward
            object.__setattr__(mod, "forward", _mk_fwd(mod, group_size))
            handles.append(_QATHandle(mod, orig_fwd))
    return handles


def compute_4term_loss(s_out, t_logits, t_anchors, t_sens, labs, wts, attn):
    shift_labs = labs[:, 1:]
    valid = shift_labs != -100
    if bool(valid.any()):
        s_sel = s_out.logits[:, :-1, :][valid].float()
        t_sel = t_logits[:, :-1, :][valid].detach().float()
        y_sel = shift_labs[valid]
        w_sel = wts[:, 1:][valid].float().clamp_min(1e-6)
        w_sum = w_sel.sum().clamp_min(1e-6)

        ce_tok = F.cross_entropy(s_sel, y_sel, reduction="none")
        ce_loss = (ce_tok * w_sel).sum() / w_sum

        inv_t = 1.0 / float(DISTILL_TEMP)
        kl_tok = F.kl_div(
            F.log_softmax(s_sel * inv_t, dim=-1),
            F.softmax(t_sel * inv_t, dim=-1),
            reduction="none",
        ).sum(dim=-1) * (float(DISTILL_TEMP) ** 2)
        kl_loss = (kl_tok * w_sel).sum() / w_sum
    else:
        ce_loss = s_out.logits.sum() * 0.0
        kl_loss = s_out.logits.sum() * 0.0

    m = attn.to(dtype=torch.float32, device=attn.device)
    m_sum = m.sum().clamp_min(1.0)

    def _cos_l(hs, ht):
        cs = F.cosine_similarity(hs.float(), ht.detach().float(), dim=-1)
        mc = (cs * m).sum() / m_sum
        return 1.0 - mc, mc

    s_anchors = [s_out.hidden_states[i + 1] for i in STUDENT_ANCHOR_IDXS] + [s_out.hidden_states[-1]]
    h_losses, h_cos = [], []
    for hs_a, ht_a in zip(s_anchors, t_anchors):
        hl, hc = _cos_l(hs_a, ht_a)
        h_losses.append(hl)
        h_cos.append(hc)
    hid_loss = sum(h_losses) / float(len(h_losses))
    hid_cos = sum(h_cos) / float(len(h_cos))

    sens_loss, sens_cos = _cos_l(s_out.hidden_states[STUDENT_SENSOR_IDX + 1], t_sens)
    total = ALPHA_CE * ce_loss + ALPHA_KL * kl_loss + ALPHA_HID * hid_loss + ALPHA_SENSOR * sens_loss
    return total, ce_loss.detach(), kl_loss.detach(), hid_loss.detach(), sens_cos.detach(), hid_cos.detach()


steps_per_epoch = math.ceil(len(train_loader) / GRAD_ACCUM_STEPS)
total_opt_steps = max(1, steps_per_epoch * EPOCHS)
warmup_steps = max(1, int(round(total_opt_steps * WARMUP_RATIO)))
qat_start_step = max(1, int(round(total_opt_steps * (1.0 - QAT_TAIL_FRACTION))))
optimizer = torch.optim.AdamW(trainable_param_list, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))


def lr_lambda(step_idx):
    if step_idx < warmup_steps:
        return float(step_idx + 1) / float(warmup_steps)
    prog = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
best_student_dir = cand_workdir / "best_student_hf"
best_student_dir.mkdir(parents=True, exist_ok=True)


@torch.no_grad()
def evaluate_student():
    student.eval()
    tl = tce = tkl = thid = tcos = 0.0
    nb = 0
    for batch in val_loader:
        bs_v, seq_v = batch["input_ids"].shape
        if B70_32GB_MODE and seq_v > 1200 and bs_v > 4:
            v_slices = [(k, min(bs_v, k + 4)) for k in range(0, bs_v, 4)]
        else:
            v_slices = [(0, bs_v)]
        for va, vb in v_slices:
            in_ids = batch["input_ids"][va:vb].to(DEVICE, non_blocking=NON_BLOCKING)
            attn = batch["attention_mask"][va:vb].to(DEVICE, non_blocking=NON_BLOCKING)
            labs = batch["labels"][va:vb].to(DEVICE, non_blocking=NON_BLOCKING)
            wts = batch["weights"][va:vb].to(DEVICE, non_blocking=NON_BLOCKING)
            t_out = teacher(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
            t_anc = [t_out.hidden_states[i + 1] for i in TEACHER_ANCHOR_IDXS] + [t_out.hidden_states[-1]]
            t_sens = t_out.hidden_states[TEACHER_SENSOR_IDX + 1]
            s_out = student(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
            loss, ce, kl, hl, scos, _hcos = compute_4term_loss(s_out, t_out.logits, t_anc, t_sens, labs, wts, attn)
            tl += float(loss.item())
            tce += float(ce.item())
            tkl += float(kl.item())
            thid += float(hl.item())
            tcos += float(scos.item())
            nb += 1
            del t_out, t_anc, t_sens, s_out, loss
    student.train()
    _empty_cache()
    d = max(1, nb)
    return {{
        "val_loss": round(tl / d, 4),
        "val_ce": round(tce / d, 4),
        "val_kl": round(tkl / d, 4),
        "val_hid_loss": round(thid / d, 4),
        "val_sensor_cos": round(tcos / d, 4),
    }}


t_train0 = time.perf_counter()
_write_progress("init_val", epoch=0, global_step=0, total_opt_steps=total_opt_steps, elapsed_min=0.0)
init_eval = evaluate_student()
print(
    f"{{LOG_TAG}} Init Val: val_loss={{init_eval['val_loss']:.4f}} | "
    f"ce={{init_eval['val_ce']:.4f}} | kl={{init_eval['val_kl']:.4f}} | "
    f"hid={{init_eval['val_hid_loss']:.4f}} | sens_cos={{init_eval['val_sensor_cos']:.4f}}",
    flush=True,
)
_write_progress(
    "training",
    epoch=1,
    global_step=0,
    total_opt_steps=total_opt_steps,
    elapsed_min=(time.perf_counter() - t_train0) / 60.0,
    latest_loss=init_eval["val_loss"],
    latest_kl=init_eval["val_kl"],
    latest_sens_cos=init_eval["val_sensor_cos"],
)

global_step = 0
best_val_loss = float("inf")
train_history = []
epoch_evals = []
qat_handles = []
qat_enabled = False
grad_ckpt_fallback_enabled = ENABLE_GRAD_CKPT
oom_fallback_count = 0
student.train()
optimizer.zero_grad(set_to_none=True)


def _run_subslice_forward_backward(batch, s_a, s_b, scale_weight):
    global grad_ckpt_fallback_enabled, oom_fallback_count
    chunk_len = s_b - s_a
    try:
        in_ids = batch["input_ids"][s_a:s_b].to(DEVICE, non_blocking=NON_BLOCKING)
        attn = batch["attention_mask"][s_a:s_b].to(DEVICE, non_blocking=NON_BLOCKING)
        labs = batch["labels"][s_a:s_b].to(DEVICE, non_blocking=NON_BLOCKING)
        wts = batch["weights"][s_a:s_b].to(DEVICE, non_blocking=NON_BLOCKING)

        with torch.no_grad():
            t_out = teacher(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
            t_logits = t_out.logits
            t_anc = [t_out.hidden_states[i + 1] for i in TEACHER_ANCHOR_IDXS] + [t_out.hidden_states[-1]]
            t_sens = t_out.hidden_states[TEACHER_SENSOR_IDX + 1]
            del t_out

        s_out = student(input_ids=in_ids, attention_mask=attn, output_hidden_states=True)
        loss, ce, kl, hl, scos, _hcos = compute_4term_loss(s_out, t_logits, t_anc, t_sens, labs, wts, attn)
        (loss * scale_weight).backward()
        vals = (float(loss.item()), float(ce.item()), float(kl.item()), float(hl.item()), float(scos.item()), 1)
        del s_out, t_logits, t_anc, t_sens, loss
        return vals
    except OOM_ERRORS as _oom_e:
        if "out of memory" not in str(_oom_e).lower() and not isinstance(_oom_e, getattr(torch, "OutOfMemoryError", MemoryError)):
            raise
        oom_fallback_count += 1
        _empty_cache()
        if chunk_len > 1:
            mid = s_a + (chunk_len // 2)
            print(f"{{LOG_TAG}} OOM caught on slice size={{chunk_len}}; retrying split {{mid-s_a}}+{{s_b-mid}}...", flush=True)
            v1 = _run_subslice_forward_backward(batch, s_a, mid, scale_weight * 0.5)
            v2 = _run_subslice_forward_backward(batch, mid, s_b, scale_weight * 0.5)
            return tuple(a + b for a, b in zip(v1, v2))
        if not grad_ckpt_fallback_enabled:
            print(f"{{LOG_TAG}} OOM caught at bs=1; enabling gradient_checkpointing fallback and retrying...", flush=True)
            student.gradient_checkpointing_enable(gradient_checkpointing_kwargs={{"use_reentrant": False}})
            grad_ckpt_fallback_enabled = True
            return _run_subslice_forward_backward(batch, s_a, s_b, scale_weight)
        raise


for epoch in range(EPOCHS):
    acc_l = acc_ce = acc_kl = acc_hl = acc_sc = 0.0
    acc_n = 0
    for b_idx, batch in enumerate(train_loader):
        if (not qat_enabled) and global_step >= qat_start_step:
            qat_handles = attach_qat_hooks(student, group_size=QAT_GROUP_SIZE)
            qat_enabled = True
            print(
                f"{{LOG_TAG}} >>> Activated INT4 FakeQuant STE QAT at step "
                f"{{global_step}}/{{total_opt_steps}} ({{len(qat_handles)}} Linear layers, g={{QAT_GROUP_SIZE}}, embed_tokens=FROZEN) <<<",
                flush=True,
            )

        in_ids_full = batch["input_ids"]
        bs_now, seq_now = in_ids_full.shape
        if B70_32GB_MODE:
            if seq_now <= 1024 or bs_now <= 1:
                sub_slices = [(0, bs_now)]
            elif seq_now <= 1600 and bs_now >= 2:
                step_sz = max(1, bs_now // 2)
                sub_slices = [(k, min(bs_now, k + step_sz)) for k in range(0, bs_now, step_sz)]
            else:
                sub_slices = [(k, k + 1) for k in range(bs_now)]
        elif seq_now > SAFE_LONG_SPLIT_LEN and bs_now > 1:
            sub_slices = [(k, k + 1) for k in range(bs_now)]
        else:
            sub_slices = [(0, bs_now)]

        sub_scale = 1.0 / float(GRAD_ACCUM_STEPS * len(sub_slices))
        for s_a, s_b in sub_slices:
            vl, vce, vkl, vhl, vsc, vn = _run_subslice_forward_backward(batch, s_a, s_b, sub_scale)
            acc_l += vl
            acc_ce += vce
            acc_kl += vkl
            acc_hl += vhl
            acc_sc += vsc
            acc_n += vn

        is_step = ((b_idx + 1) % GRAD_ACCUM_STEPS == 0) or ((b_idx + 1) == len(train_loader))
        if is_step:
            torch.nn.utils.clip_grad_norm_(trainable_param_list, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            el_min = (time.perf_counter() - t_train0) / 60.0
            eta_min = (el_min / max(1, global_step)) * max(0, total_opt_steps - global_step)
            if global_step % 10 == 0 or global_step == 1 or global_step == total_opt_steps:
                cur_avg_l = acc_l / max(1, acc_n)
                cur_avg_kl = acc_kl / max(1, acc_n)
                cur_avg_sc = acc_sc / max(1, acc_n)
                _write_progress(
                    "training_qat" if qat_enabled else "training",
                    epoch=epoch + 1,
                    global_step=global_step,
                    total_opt_steps=total_opt_steps,
                    elapsed_min=el_min,
                    eta_min=eta_min,
                    latest_loss=cur_avg_l,
                    latest_kl=cur_avg_kl,
                    latest_sens_cos=cur_avg_sc,
                    extra={{"sec_per_step": round((el_min * 60.0) / max(1, global_step), 2), "oom_fallbacks": oom_fallback_count}},
                )

            if global_step % 20 == 0 or global_step == 1 or global_step == total_opt_steps:
                cur_lr = scheduler.get_last_lr()[0]
                rec_log = {{
                    "step": global_step,
                    "epoch": epoch + 1,
                    "qat": qat_enabled,
                    "loss": round(acc_l / max(1, acc_n), 4),
                    "ce": round(acc_ce / max(1, acc_n), 4),
                    "kl": round(acc_kl / max(1, acc_n), 4),
                    "hid": round(acc_hl / max(1, acc_n), 4),
                    "sensor_cos": round(acc_sc / max(1, acc_n), 4),
                    "lr": round(cur_lr, 7),
                }}
                train_history.append(rec_log)
                print(
                    f"  [ek116b_v2 | Ep {{epoch+1}}/{{EPOCHS}} | Step {{global_step}}/{{total_opt_steps}}{{(' QAT' if qat_enabled else '')}}] "
                    f"loss={{rec_log['loss']:.4f}} ce={{rec_log['ce']:.4f}} kl={{rec_log['kl']:.4f}} "
                    f"hid={{rec_log['hid']:.4f}} sens_cos={{rec_log['sensor_cos']:.4f}} lr={{cur_lr:.2e}} "
                    f"({{el_min:.1f}}m, eta={{eta_min:.1f}}m)",
                    flush=True,
                )
                acc_l = acc_ce = acc_kl = acc_hl = acc_sc = 0.0
                acc_n = 0

    _write_progress(
        f"epoch{{epoch+1}}_val",
        epoch=epoch + 1,
        global_step=global_step,
        total_opt_steps=total_opt_steps,
        elapsed_min=(time.perf_counter() - t_train0) / 60.0,
    )
    ev = evaluate_student()
    epoch_evals.append({{"epoch": epoch + 1, "qat": qat_enabled, **ev}})
    print(
        f"{{LOG_TAG}} Epoch {{epoch+1}}/{{EPOCHS}} Val: val_loss={{ev['val_loss']:.4f}} | "
        f"ce={{ev['val_ce']:.4f}} | kl={{ev['val_kl']:.4f}} | hid={{ev['val_hid_loss']:.4f}} | sens_cos={{ev['val_sensor_cos']:.4f}}",
        flush=True,
    )
    if ev["val_loss"] < best_val_loss:
        best_val_loss = ev["val_loss"]

    if (epoch + 1) == 1 and EPOCH1_CKPT_DIR is not None:
        EPOCH1_CKPT_DIR.mkdir(parents=True, exist_ok=True)
        student.save_pretrained(str(EPOCH1_CKPT_DIR), safe_serialization=True)
        print(f"{{LOG_TAG}} Saved Epoch-1 checkpoint (Step {{global_step}}/{{total_opt_steps}}) -> {{EPOCH1_CKPT_DIR.name}}", flush=True)

for h in qat_handles:
    h.remove()
qat_handles.clear()

# Prove 0-ULP invariance of frozen embed_tokens!
emb_after_cpu = student.model.embed_tokens.weight.detach().cpu()
emb_zero_ulp_unchanged = bool(torch.equal(emb_after_cpu, emb_init_cpu))
emb_max_abs_drift = float((emb_after_cpu.float() - emb_init_cpu.float()).abs().max().item())
assert emb_zero_ulp_unchanged and emb_max_abs_drift == 0.0, f"Frozen embed_tokens drifted: max={{emb_max_abs_drift}}"
print(f"[Stage-14D Remote] Frozen embed_tokens 0-ULP PROOF PASS: max_abs_drift={{emb_max_abs_drift}}", flush=True)

final_eval_fp = evaluate_student()
print(
    f"[Stage-14D Remote] Post-QAT FP Val: val_loss={{final_eval_fp['val_loss']:.4f}} | "
    f"ce={{final_eval_fp['val_ce']:.4f}} | kl={{final_eval_fp['val_kl']:.4f}} | sens_cos={{final_eval_fp['val_sensor_cos']:.4f}}",
    flush=True,
)

student.eval().to(dtype=torch.float16)
student.save_pretrained(str(best_student_dir), safe_serialization=True)
tok_52k.save_pretrained(str(best_student_dir))
train_elapsed_min = round((time.perf_counter() - t_train0) / 60.0, 2)

del teacher, student, optimizer, scheduler, emb_init_cpu, emb_after_cpu
gc.collect()
_empty_cache()

# -----------------------------------------------------------------------------
# Step 5/6: Quick FP16 Reference Triage MLP & layer_16 4KiB Sensor Fit
# -----------------------------------------------------------------------------
print(f"{{LOG_TAG}} Step 5/6: Fitting reference FP16 Triage MLP & layer_{{STUDENT_SENSOR_IDX}} sensor...", flush=True)
tok_best = AutoTokenizer.from_pretrained(str(best_student_dir))
best_model = Qwen3ForCausalLM.from_pretrained(str(best_student_dir), torch_dtype=torch.float16).eval().to(DEVICE)
best_model.config.use_cache = False

TRIAGE_SYS = triage_calib["triage_system_prompt"]
TRIG_TOK = triage_calib["triage_trigger_token"]
TRIG_ID = int(triage_calib["triage_trigger_id"])


def fmt_triage(s):
    parts = [f"L1_SIGNAL: {{s['l1_status']}}", f"L2_STATUS: {{s['l2_status']}}"]
    if s.get("missing_symbols"):
        parts.append(f"[MISSING_SYMBOLS_IN_L2]: {{', '.join(s['missing_symbols'])}}")
    if str(s.get("l2_snippet", "")).strip():
        parts.append(f"L2_SNIPPET:\\n{{str(s['l2_snippet']).strip()[:900]}}")
    parts.append(f"USER_QUERY: {{str(s['user_query']).strip()}}")
    msgs = [{{"role": "system", "content": TRIAGE_SYS}}, {{"role": "user", "content": "\\n".join(parts)}}]
    return tok_best.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False) + TRIG_TOK


@torch.no_grad()
def extract_feats(samples, sens_idx):
    hn, hs = [], []
    for s in samples:
        ids = tok_best.encode(fmt_triage(s), add_special_tokens=False)
        assert ids[-1] == TRIG_ID
        out = best_model(input_ids=torch.tensor([ids], dtype=torch.long, device=DEVICE), output_hidden_states=True)
        hn.append(out.hidden_states[-1][0, -1, :].float().cpu().numpy())
        hs.append(out.hidden_states[sens_idx + 1][0, -1, :].float().cpu().numpy())
    return np.stack(hn, axis=0), np.stack(hs, axis=0)


tr_t, va_t = triage_calib["triage_train"], triage_calib["triage_val"]
X_tr, _ = extract_feats(tr_t, STUDENT_SENSOR_IDX)
X_va, _ = extract_feats(va_t, STUDENT_SENSOR_IDX)
y_tr = np.asarray([int(s["label"]) for s in tr_t], dtype=np.int64)
y_va = np.asarray([int(s["label"]) for s in va_t], dtype=np.int64)

torch.manual_seed(SEED)
mlp = nn.Sequential(nn.Linear(X_tr.shape[1], 256), nn.ReLU(), nn.Linear(256, 6)).to(DEVICE)
opt_m = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-3)
sch_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=220)
xt, yt = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE), torch.tensor(y_tr, dtype=torch.long, device=DEVICE)
xv, yv = torch.tensor(X_va, dtype=torch.float32, device=DEVICE), torch.tensor(y_va, dtype=torch.long, device=DEVICE)
best_acc, best_st = -1.0, None
for _ in range(220):
    mlp.train(); opt_m.zero_grad(); F.cross_entropy(mlp(xt), yt).backward(); opt_m.step(); sch_m.step()
    mlp.eval()
    with torch.no_grad():
        av = float((mlp(xv).argmax(dim=-1) == yv).float().mean().item())
        if av >= best_acc:
            best_acc = av
            best_st = {{k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()}}

W1_f16 = best_st["0.weight"].numpy().astype(np.float16)
b1_f16 = best_st["0.bias"].numpy().astype(np.float16)
W2_f16 = best_st["2.weight"].numpy().astype(np.float16)
b2_f16 = best_st["2.bias"].numpy().astype(np.float16)
triage_val_acc_f16 = float(np.mean(np.argmax(np.maximum(0.0, X_va @ W1_f16.astype(np.float32).T + b1_f16.astype(np.float32)) @ W2_f16.astype(np.float32).T + b2_f16.astype(np.float32), axis=-1) == y_va))

tr_f, va_f = triage_calib["friction_train"], triage_calib["friction_val"]
_, F_tr = extract_feats(tr_f, STUDENT_SENSOR_IDX)
_, F_va = extract_feats(va_f, STUDENT_SENSOR_IDX)
yf_tr = np.asarray([int(s["friction_label"]) for s in tr_f], dtype=np.int64)
yf_va = np.asarray([int(s["friction_label"]) for s in va_f], dtype=np.int64)
diff_v = np.mean(F_tr[yf_tr == 1].astype(np.float64), axis=0) - np.mean(F_tr[yf_tr == 0].astype(np.float64), axis=0)
r_hat_f16 = (diff_v / max(1e-8, float(np.linalg.norm(diff_v)))).astype(np.float16)
r_ev = r_hat_f16.astype(np.float32)

def _auroc(sc, lb):
    pos, neg = sc[lb == 1], sc[lb == 0]
    df = pos[:, None] - neg[None, :]
    return float(np.sum(df > 0.0) + 0.5 * np.sum(df == 0.0)) / float(len(pos) * len(neg))

s_va_f, s_va_b = F_va[yf_va == 1] @ r_ev, F_va[yf_va == 0] @ r_ev
sensor_val_auroc = _auroc(np.concatenate([s_va_f, s_va_b]), np.concatenate([np.ones(len(s_va_f)), np.zeros(len(s_va_b))]))
npz_path = cand_workdir / OUTPUT_NPZ_NAME
np.savez(npz_path, W1=W1_f16, b1=b1_f16, W2=W2_f16, b2=b2_f16, r_hat_f16=r_hat_f16, student_sensor_layer_idx=np.asarray([STUDENT_SENSOR_IDX], dtype=np.int64))
del best_model
gc.collect()
_empty_cache()

# -----------------------------------------------------------------------------
# Step 6/6: Package ZIP + SHA-256 + Report (+ 96 MB Pre-Split Chunks on Colab)
# -----------------------------------------------------------------------------
print(f"{{LOG_TAG}} Step 6/6: Packaging {{OUTPUT_ZIP_NAME}}...", flush=True)
plan_single_path = cand_workdir / "surgery_plan.json"
plan_single_path.write_text(json.dumps(surgery_plan, indent=2, ensure_ascii=False), encoding="utf-8")

distill_report = {{
    "stage": "Stage-14D",
    "execution_backend": EXECUTION_BACKEND_NAME,
    "b70_32gb_mode": B70_32GB_MODE,
    "micro_batch_size": MICRO_BATCH_SIZE,
    "grad_accum_steps": GRAD_ACCUM_STEPS,
    "gradient_checkpointing_used": grad_ckpt_fallback_enabled,
    "oom_fallback_count": oom_fallback_count,
    "plan_key": PLAN_KEY,
    "model_codename": surgery_plan["model_codename"],
    "exact_param_count": surgery_plan["exact_param_count"],
    "trainable_param_count": trainable_params,
    "frozen_embed_param_count": frozen_emb_params,
    "embed_tokens_zero_ulp_unchanged": emb_zero_ulp_unchanged,
    "embed_tokens_max_abs_drift": emb_max_abs_drift,
    "num_hidden_layers": surgery_plan["target_arch"]["num_hidden_layers"],
    "intermediate_size": surgery_plan["target_arch"]["intermediate_size"],
    "kept_layer_indices": surgery_plan["kept_layer_indices"],
    "dropped_layer_indices": surgery_plan["dropped_layer_indices"],
    "student_sensor_layer_idx": STUDENT_SENSOR_IDX,
    "student_anchor_layer_indices": STUDENT_ANCHOR_IDXS,
    "teacher_anchor_layer_indices": TEACHER_ANCHOR_IDXS,
    "gpu_name": gpu_name,
    "train_dtype": str(TRAIN_DTYPE),
    "max_seq_len": MAX_SEQ_LEN,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "warmup_ratio": WARMUP_RATIO,
    "alpha_ce": ALPHA_CE,
    "alpha_kl": ALPHA_KL,
    "alpha_hid": ALPHA_HID,
    "alpha_sensor": ALPHA_SENSOR,
    "distill_temp": DISTILL_TEMP,
    "copy_weight": COPY_WEIGHT,
    "qat_tail_fraction": QAT_TAIL_FRACTION,
    "qat_group_size": QAT_GROUP_SIZE,
    "qat_start_step": qat_start_step,
    "epochs": EPOCHS,
    "global_step": global_step,
    "train_samples": len(train_samples),
    "val_samples": len(val_samples),
    "copy_anchor_token_pct": round(anchor_tok_pct, 2),
    "teacher_refresh_stats": refresh_stats,
    "train_elapsed_min": train_elapsed_min,
    "total_remote_elapsed_min": round((time.perf_counter() - t_global0) / 60.0, 2),
    "init_eval": init_eval,
    "epoch_evals": epoch_evals,
    "final_eval": final_eval_fp,
    "best_val_loss": round(float(best_val_loss), 4),
    "triage_mlp_val_acc_f16": round(triage_val_acc_f16, 4),
    "sensor_val_auroc_f16": round(sensor_val_auroc, 4),
    "train_history": train_history,
}}
report_path = cand_workdir / OUTPUT_REP_NAME
report_path.write_text(json.dumps(distill_report, indent=2, ensure_ascii=False), encoding="utf-8")

out_zip_local = (DIRECT_OUT_DIR / OUTPUT_ZIP_NAME) if DIRECT_OUT_DIR is not None else (cand_workdir / OUTPUT_ZIP_NAME)
if DIRECT_OUT_DIR is not None:
    DIRECT_OUT_DIR.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out_zip_local, "w") as zf:
    for p in sorted(best_student_dir.rglob("*")):
        if p.is_file():
            comp = zipfile.ZIP_STORED if p.suffix == ".safetensors" else zipfile.ZIP_DEFLATED
            zf.write(p, arcname=f"best_student_hf/{{p.relative_to(best_student_dir).as_posix()}}", compress_type=comp)
    zf.write(npz_path, arcname=OUTPUT_NPZ_NAME, compress_type=zipfile.ZIP_DEFLATED)
    zf.write(plan_single_path, arcname="surgery_plan.json", compress_type=zipfile.ZIP_DEFLATED)
    zf.write(report_path, arcname=OUTPUT_REP_NAME, compress_type=zipfile.ZIP_DEFLATED)

size_bytes = out_zip_local.stat().st_size
assert size_bytes > MIN_ZIP_BYTES, f"ZIP too small: {{size_bytes}} <= {{MIN_ZIP_BYTES}}"
h_sha = hashlib.sha256()
with out_zip_local.open("rb") as f:
    while True:
        chunk = f.read(8 * 1024 * 1024)
        if not chunk:
            break
        h_sha.update(chunk)
zip_sha = h_sha.hexdigest()
out_sha_local = (DIRECT_OUT_DIR / OUTPUT_SHA_NAME) if DIRECT_OUT_DIR is not None else (cand_workdir / OUTPUT_SHA_NAME)
out_sha_local.write_text(f"{{zip_sha}}  {{OUTPUT_ZIP_NAME}}\\n", encoding="utf-8")

distill_report["output_zip_size_bytes"] = size_bytes
distill_report["output_zip_size_gb"] = round(size_bytes / (1024 ** 3), 4)
distill_report["output_zip_sha256"] = zip_sha
report_path.write_text(json.dumps(distill_report, indent=2, ensure_ascii=False), encoding="utf-8")

if DIRECT_OUT_DIR is not None:
    shutil.copyfile(report_path, DIRECT_OUT_DIR / OUTPUT_REP_NAME)
    shutil.copyfile(npz_path, DIRECT_OUT_DIR / OUTPUT_NPZ_NAME)
    shutil.rmtree(cand_workdir, ignore_errors=True)
    _write_progress(
        "done",
        epoch=EPOCHS,
        global_step=global_step,
        total_opt_steps=total_opt_steps,
        elapsed_min=train_elapsed_min,
        eta_min=0.0,
        latest_loss=final_eval_fp["val_loss"],
        latest_kl=final_eval_fp["val_kl"],
        latest_sens_cos=final_eval_fp["val_sensor_cos"],
        extra={{"size_bytes": size_bytes, "sha256": zip_sha, "emb_zero_ulp": emb_zero_ulp_unchanged}},
    )
    print(
        f"STAGE14D_DONE=1 PLAN={{PLAN_KEY}} DEVICE={{DEVICE_BACKEND}} SIZE_BYTES={{size_bytes}} SHA256={{zip_sha}} EMB_ZERO_ULP={{int(emb_zero_ulp_unchanged)}}",
        flush=True,
    )
else:
    chunks_dir = cand_workdir / "chunks"
    if chunks_dir.exists():
        shutil.rmtree(chunks_dir)
    chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_bytes = 96 * 1024 * 1024
    chunk_parts = []
    with out_zip_local.open("rb") as f_in:
        c_idx = 0
        while True:
            buf = f_in.read(chunk_bytes)
            if not buf:
                break
            cp = chunks_dir / f"part_{{c_idx:03d}}.bin"
            cp.write_bytes(buf)
            chunk_parts.append(cp.name)
            c_idx += 1
    (cand_workdir / "chunks_manifest.json").write_text(json.dumps(chunk_parts), encoding="utf-8")

    print(
        f"STAGE14D_DONE=1 PLAN={{PLAN_KEY}} DEVICE={{DEVICE_BACKEND}} SIZE_BYTES={{size_bytes}} SHA256={{zip_sha}} EMB_ZERO_ULP={{int(emb_zero_ulp_unchanged)}}",
        flush=True,
    )
    print("CHUNK_MANIFEST=" + json.dumps(chunk_parts), flush=True)
'''


def run_local_xpu_stage14d_distill(
    *,
    bundle_zip: Path = DEFAULT_STAGE14D_BUNDLE_ZIP,
    out_dir: Path = DEFAULT_STAGE14D_OUT_DIR,
    epochs: int = 2,
    effective_batch_size: int = 16,
    max_seq_len: int = 2048,
    cmd_runner: CmdRunnerFn = default_cmd_runner,
    python_exe: str | Path | None = None,
) -> dict[str, Any]:
    """Run identical Stage-14D EK-1.16B-52K-v2 distillation locally on Intel Arc 140V XPU (`torch.xpu` / `bfloat16`).

    Runs in an isolated child Python process (same `poc\\.venv` interpreter) so Level Zero / Intel Arc UMA memory
    is 100% reclaimed by the OS before Track 14D-3 OpenVINO IR export & GPU/NPU certification begin.
    """
    assert bundle_zip.exists(), f"Missing Stage-14D bundle ZIP: {bundle_zip}"
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = STAGE14D_OUTPUT_SPEC
    out_zip = out_dir / sp["zip_name"]
    out_sha = out_dir / sp["sha_name"]
    out_rep = out_dir / sp["report_name"]
    local_workdir = out_dir / "_local_xpu_work"
    script_path = out_dir / "_run_local_xpu_stage14d.py"

    script_src = build_stage14d_remote_distill_script(
        remote_bundle_zip=str(bundle_zip.resolve()),
        local_workdir=str(local_workdir.resolve()),
        epochs=epochs,
        effective_batch_size=effective_batch_size,
        max_seq_len=max_seq_len,
        device_backend="xpu",
        direct_out_dir=str(out_dir.resolve()),
        prefer_local_hf_cache=True,
    )
    script_path.write_text(script_src, encoding="utf-8")

    py_bin = str(Path(python_exe)) if python_exe is not None else sys.executable
    t0 = time.perf_counter()
    print(
        f"[Track 14D-2/Local-XPU] Launching identical Stage-14D distillation on local Intel Arc 140V XPU "
        f"(bfloat16, grad_ckpt=True, embed_tokens=FROZEN, 0.85 KL + 0.15 CE, lr=3e-5, Tail-15% INT4 STE)...",
        flush=True,
    )
    try:
        res = cmd_runner([py_bin, str(script_path)], None, True)
    finally:
        if script_path.exists():
            try:
                script_path.unlink()
            except OSError:
                pass

    if res.returncode != 0 or "STAGE14D_DONE=1 PLAN=ek116b_v2" not in res.stdout:
        raise RuntimeError(
            f"Local Intel Arc XPU Stage-14D distillation failed (rc={res.returncode}): "
            f"{mask_sensitive_text((res.stderr or res.stdout)[-800:])}"
        )

    ok_v, info_v = verify_cached_zip_with_min_size(out_zip, out_sha, min_bytes=int(sp["min_zip_bytes"]))
    assert ok_v, f"Local XPU Stage-14D SHA-256 verification failed: {info_v}"
    rep_data = json.loads(out_rep.read_text(encoding="utf-8")) if out_rep.exists() else {}
    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    print(
        f"[Track 14D-2/Local-XPU] EK-1.16B-52K-v2 SAVED & SHA-256 VERIFIED locally "
        f"({info_v['size_gb']} GB, sha256={info_v['sha256'][:16]}..., {elapsed_min} min)!",
        flush=True,
    )
    return {
        "execution_backend": "local_intel_arc_xpu_fallback",
        "local_xpu_elapsed_min": elapsed_min,
        "output_zip": info_v,
        "distill_report": rep_data,
    }


def run_colab_stage14d_auto(
    *,
    bundle_zip: Path = DEFAULT_STAGE14D_BUNDLE_ZIP,
    out_dir: Path = DEFAULT_STAGE14D_OUT_DIR,
    session_name: str = DEFAULT_STAGE14D_SESSION_NAME,
    gpu_priority: Sequence[str] = DEFAULT_STAGE14D_GPU_PRIORITY,
    backoff_schedule: Sequence[float] = DEFAULT_STAGE14D_BACKOFF_SCHEDULE,
    tier_spacing_sec: float = 5.0,
    force_colab: bool = False,
    colab_exe_path: str | Path | None = None,
    cmd_runner: CmdRunnerFn = default_cmd_runner,
    sleep_fn: Callable[[float], None] = time.sleep,
    epochs: int = 2,
    effective_batch_size: int = 16,
    max_seq_len: int = 2048,
    adopt_existing: bool = True,
    adopt_fn: Callable[[], str | None] | None = None,
    wait_for_adopt_sec: float = 0.0,
    cleanup_orphans_on_start: bool = True,
    allow_local_140v_fallback: bool = False,
    fallback_to_local_xpu: bool | None = None,
    local_xpu_fallback_fn: Callable[[], dict[str, Any]] | None = None,
    preallocated_gpu: str | None = None,
    raise_on_503_exhausted: bool = True,
) -> dict[str, Any]:
    """Zero-popup Stage-14D Colab GPU runner for `EK-1.16B-52K-v2`.

    Hard Invariants:
      1. Startup orphan cleanup (when not adopting): ensures Active assignments == 0 (0.00 CU/hr).
      2. NEVER invokes `colab drivemount` and injects `BROWSER=none` + `COLAB_CLI_ASSIGN_RETRIES=0`
         (0 browser popups, anti-burst single-POST polling across `("A100", "H100", "G4", "L4")`).
      3. Uses single `colab exec --timeout 0` (in-exec 96 MB pre-split) + direct Route B download,
         verifies ZIP > 1,825,361,100 bytes + SHA-256 + `embed_tokens_zero_ulp_unchanged == True`,
         and ALWAYS executes `colab stop` + `sessions` (0 residual) + `usage` in `finally:`.
      4. `allow_local_140v_fallback` defaults to `False` (local `Arc 140V` iGPU full 720-step
         distillation is permanently retired in favor of the Desktop `Arc Pro B70` 32GB Hybrid Fast-Lane).
    """
    enable_140v = bool(allow_local_140v_fallback) if fallback_to_local_xpu is None else (
        bool(allow_local_140v_fallback) and bool(fallback_to_local_xpu)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = STAGE14D_OUTPUT_SPEC
    audit_path = out_dir / "stage14d_colab_execution_audit.json"
    out_zip = out_dir / sp["zip_name"]
    out_sha = out_dir / sp["sha_name"]
    out_rep = out_dir / sp["report_name"]
    out_npz = out_dir / sp["npz_name"]

    if not force_colab:
        ok_loc, info_loc = verify_cached_zip_with_min_size(out_zip, out_sha, min_bytes=int(sp["min_zip_bytes"]))
        if ok_loc:
            print(
                f"[Track 14D-2] Verified local cache found ({info_loc['size_gb']} GB, sha={info_loc['sha256'][:16]}...) -> skipping Colab.",
                flush=True,
            )
            existing = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
            existing.setdefault("stage", "Stage-14D-Track-14D-2")
            existing["reused_local_cache"] = True
            existing["drive_mounted"] = False
            existing["output_zip"] = info_loc
            if out_rep.exists():
                existing["distill_report"] = json.loads(out_rep.read_text(encoding="utf-8"))
            audit_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
            return existing

        gd_zip = DEFAULT_GDRIVE_DIR / sp["zip_name"]
        gd_sha = DEFAULT_GDRIVE_DIR / sp["sha_name"]
        ok_gd, info_gd = verify_cached_zip_with_min_size(gd_zip, gd_sha, min_bytes=int(sp["min_zip_bytes"]))
        if ok_gd:
            print(
                f"[Track 14D-2] Verified Stage-14D ZIP found in Google Drive ({gd_zip}) -> copying locally...",
                flush=True,
            )
            shutil.copyfile(gd_zip, out_zip)
            shutil.copyfile(gd_sha, out_sha)
            for aux in (sp["report_name"], sp["npz_name"]):
                if (DEFAULT_GDRIVE_DIR / aux).exists():
                    shutil.copyfile(DEFAULT_GDRIVE_DIR / aux, out_dir / aux)
            ok_cp, info_cp = verify_cached_zip_with_min_size(out_zip, out_sha, min_bytes=int(sp["min_zip_bytes"]))
            assert ok_cp, f"GDrive copy verification failed: {info_cp}"
            existing = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
            existing.setdefault("stage", "Stage-14D-Track-14D-2")
            existing["reused_gdrive_cache"] = True
            existing["drive_mounted"] = False
            existing["output_zip"] = info_cp
            if out_rep.exists():
                existing["distill_report"] = json.loads(out_rep.read_text(encoding="utf-8"))
            audit_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
            return existing

    assert bundle_zip.exists(), f"Missing Stage-14D bundle ZIP: {bundle_zip}"
    colab_exe = str(resolve_colab_exe(colab_exe_path))

    def _colab_cmd(*args: str) -> list[str]:
        return [colab_exe, "--auth=oauth2", *args]

    t_start = time.perf_counter()

    # Step 0: Startup orphan session cleanup (only if no preallocated session and not adopting)
    startup_cleanup: dict[str, Any] = {
        "initial_targets": [],
        "stopped_targets": [],
        "remaining_sessions_count": 0,
    }
    if cleanup_orphans_on_start and preallocated_gpu is None and not adopt_existing:
        startup_cleanup = cleanup_orphan_colab_sessions(colab_exe=colab_exe, cmd_runner=cmd_runner)
        assert startup_cleanup["remaining_sessions_count"] == 0, (
            f"Startup orphan cleanup failed to clear Colab sessions: {startup_cleanup}"
        )

    res_usage_before = cmd_runner(_colab_cmd("usage"), 30.0, False)
    usage_before_combined = (res_usage_before.stdout + "\n" + res_usage_before.stderr).strip()
    if (
        res_usage_before.returncode != 0
        or "enter the authorization code" in usage_before_combined.lower()
        or "to authorize colab-cli" in usage_before_combined.lower()
    ):
        raise RuntimeError("Google Colab CLI が未認証です。AUTH-COLAB-CLI.bat でログインしてください。")

    cu_before = parse_cu_balance_from_usage(usage_before_combined)
    print(
        f"[Track 14D-2] Zero-popup Colab OAuth2 OK | cu_before={cu_before} | "
        f"startup_orphans_stopped={len(startup_cleanup['stopped_targets'])} | "
        f"gpu_priority={list(gpu_priority)} | rounds={max(1, len(backoff_schedule))}",
        flush=True,
    )

    session_created = preallocated_gpu is not None
    session_stopped = False
    adopted_existing_session = False
    chosen_gpu: str | None = preallocated_gpu
    allocation_rounds_used = 0
    backoff_waits_sec: list[float] = []
    gpu_errors: list[str] = []
    colab_503_exhausted = False
    stop_output_masked = ""
    sessions_after_masked = ""
    remaining_sessions = -1
    target_still_present = True
    error_during_run: str | None = None
    output_zip_info: dict[str, Any] = {}
    distill_report_data: dict[str, Any] = {}

    def _probe_adopt() -> str | None:
        if not adopt_existing:
            return None
        if adopt_fn is not None:
            return adopt_fn()
        return try_adopt_server_gpu_session(
            session_name=session_name,
            gpu_priority=gpu_priority,
            colab_exe_path=colab_exe_path,
            cmd_runner=cmd_runner,
        )

    max_rounds = max(1, len(backoff_schedule))
    with tempfile.TemporaryDirectory(prefix="ek_stage14d_remote_") as tmp_dir:
        try:
            # 1. Poll GPUs with single-POST anti-burst backoff (0.00 CU while waiting)
            if chosen_gpu is None:
                for rnd in range(1, max_rounds + 1):
                    allocation_rounds_used = rnd
                    adopted_gpu = _probe_adopt()
                    if adopted_gpu is not None:
                        session_created = True
                        adopted_existing_session = True
                        chosen_gpu = adopted_gpu
                        print(
                            f"[Track 14D-2] Adopted active server GPU={adopted_gpu} as session '{session_name}' "
                            "(bypassed POST /tun/m/assign; will auto-stop in finally)!",
                            flush=True,
                        )
                        break

                    for idx_g, gpu in enumerate(gpu_priority):
                        if idx_g > 0 and float(tier_spacing_sec) > 0.0:
                            sleep_fn(float(tier_spacing_sec))
                        print(
                            f"[Track 14D-2] Round {rnd}/{max_rounds}: Creating Colab session '{session_name}' "
                            f"with --gpu {gpu} (COLAB_CLI_ASSIGN_RETRIES=0, BROWSER=none)...",
                            flush=True,
                        )
                        session_created = True
                        try:
                            res_new = cmd_runner(_colab_cmd("new", "-s", session_name, "--gpu", gpu), 240.0, False)
                        except subprocess.TimeoutExpired:
                            res_new = CmdResult(124, "", f"colab new --gpu {gpu} timed out after 240s")
                        if res_new.returncode == 0:
                            chosen_gpu = gpu
                            print(f"[Track 14D-2] Allocated GPU={gpu} on session '{session_name}' (round {rnd}).", flush=True)
                            break
                        err_txt = mask_sensitive_text((res_new.stdout + "\n" + res_new.stderr).strip())
                        gpu_errors.append(f"r{rnd}/{gpu}: {err_txt[:180]}")
                        print(f"[Track 14D-2] GPU={gpu} unavailable ({err_txt[:140]}), cleaning partial session...", flush=True)
                        cmd_runner(_colab_cmd("stop", "-s", session_name), 60.0, False)
                        session_created = False
                    if chosen_gpu is not None:
                        break
                    if rnd < max_rounds:
                        wait_s = float(backoff_schedule[rnd - 1])
                        backoff_waits_sec.append(wait_s)
                        print(
                            f"[Track 14D-2] All GPUs busy/503 in round {rnd}/{max_rounds}; "
                            f"sleeping {wait_s:.0f}s (0.00 CU/hr while waiting)...",
                            flush=True,
                        )
                        sleep_fn(wait_s)

            if chosen_gpu is None:
                adopted_gpu = _probe_adopt()
                if adopted_gpu is None and adopt_existing and float(wait_for_adopt_sec) > 0.0:
                    polls = max(1, int(math.ceil(float(wait_for_adopt_sec) / 10.0)))
                    for _pi in range(polls):
                        sleep_fn(min(10.0, float(wait_for_adopt_sec)))
                        adopted_gpu = _probe_adopt()
                        if adopted_gpu is not None:
                            break
                if adopted_gpu is not None:
                    session_created = True
                    adopted_existing_session = True
                    chosen_gpu = adopted_gpu
                else:
                    colab_503_exhausted = True
                    if (not enable_140v) and raise_on_503_exhausted:
                        raise RuntimeError(
                            f"Failed to allocate Colab GPU ({list(gpu_priority)}) after {max_rounds} rounds: {gpu_errors}"
                        )

            if chosen_gpu is not None:
                # 2. Upload stage14d_colab_bundle.zip (NO drivemount call EVER!)
                print(
                    f"[Track 14D-2] Uploading Stage-14D bundle ({bundle_zip.stat().st_size / (1024**2):.2f} MB) | drivemount=DISABLED (0 popups)...",
                    flush=True,
                )
                res_up = cmd_runner(
                    _colab_cmd("upload", "-s", session_name, str(bundle_zip), "/content/stage14d_colab_bundle.zip"),
                    300.0,
                    False,
                )
                if res_up.returncode != 0:
                    raise RuntimeError(f"colab upload failed: {mask_sensitive_text(res_up.stderr or res_up.stdout)}")

                # 3. Single `colab exec --timeout 0` (Steps 1..6 + in-exec 96 MB pre-split)
                remote_cand_dir = "/content/stage14d_work/cand_ek116b_v2"
                rscript = Path(tmp_dir) / "remote_stage14d_ek116b_v2.py"
                rscript.write_text(
                    build_stage14d_remote_distill_script(
                        epochs=epochs,
                        effective_batch_size=effective_batch_size,
                        max_seq_len=max_seq_len,
                        device_backend="cuda",
                    ),
                    encoding="utf-8",
                )
                print("[Track 14D-2] Launching single-exec EK-1.16B-52K-v2 distillation (`colab exec --timeout 0`)...", flush=True)
                res_exec = cmd_runner(
                    _colab_cmd("exec", "-s", session_name, "-f", str(rscript), "--timeout", "0"),
                    None,
                    True,
                )
                if res_exec.returncode != 0 or "STAGE14D_DONE=1 PLAN=ek116b_v2" not in res_exec.stdout:
                    raise RuntimeError(
                        f"Stage-14D remote distillation failed (rc={res_exec.returncode}): "
                        f"{mask_sensitive_text((res_exec.stderr or res_exec.stdout)[-800:])}"
                    )

                m_chunks = re.search(r"CHUNK_MANIFEST=(\[.*?\])", res_exec.stdout)
                if m_chunks is None:
                    raise RuntimeError("Missing pre-split CHUNK_MANIFEST in Stage-14D exec output (extra exec avoided).")
                part_names = json.loads(m_chunks.group(1))
                assert isinstance(part_names, list) and len(part_names) >= 1

                # 4. Immediate Route B direct `colab download`
                for rfn, ldst in (
                    (f"{remote_cand_dir}/{sp['report_name']}", out_rep),
                    (f"{remote_cand_dir}/{sp['npz_name']}", out_npz),
                    (f"{remote_cand_dir}/{sp['sha_name']}", out_sha),
                ):
                    dl_ok = False
                    last_e = ""
                    for _att in range(1, 4):
                        r_dl = cmd_runner(_colab_cmd("download", "-s", session_name, rfn, str(ldst)), 120.0, False)
                        if r_dl.returncode == 0 and ldst.exists() and ldst.stat().st_size > 0:
                            dl_ok = True
                            break
                        last_e = mask_sensitive_text(r_dl.stderr or r_dl.stdout)
                        sleep_fn(2.0)
                    if not dl_ok:
                        raise RuntimeError(f"Metadata download failed for {rfn}: {last_e}")

                l_cdir = Path(tmp_dir) / "chunks_ek116b_v2"
                l_cdir.mkdir(parents=True, exist_ok=True)
                for i_p, pname in enumerate(part_names):
                    lp = l_cdir / pname
                    print(f"  [Route B/ek116b_v2] Chunk {i_p + 1}/{len(part_names)}: {pname}...", flush=True)
                    dl_ok = False
                    last_e = ""
                    for _att in range(1, 4):
                        r_cp = cmd_runner(
                            _colab_cmd("download", "-s", session_name, f"{remote_cand_dir}/chunks/{pname}", str(lp)),
                            600.0,
                            False,
                        )
                        if r_cp.returncode == 0 and lp.exists() and lp.stat().st_size > 0:
                            dl_ok = True
                            break
                        last_e = mask_sensitive_text(r_cp.stderr or r_cp.stdout)
                        sleep_fn(3.0)
                    if not dl_ok:
                        raise RuntimeError(f"Chunk download failed for {pname}: {last_e}")

                with out_zip.open("wb") as fout:
                    for pname in part_names:
                        with (l_cdir / pname).open("rb") as fin:
                            shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
                shutil.rmtree(l_cdir, ignore_errors=True)

                ok_v, info_v = verify_cached_zip_with_min_size(out_zip, out_sha, min_bytes=int(sp["min_zip_bytes"]))
                assert ok_v, f"Stage-14D SHA-256 verification failed: {info_v}"
                output_zip_info = info_v
                if out_rep.exists():
                    distill_report_data = json.loads(out_rep.read_text(encoding="utf-8"))
                    assert distill_report_data.get("embed_tokens_zero_ulp_unchanged") is True, (
                        f"Colab Stage-14D report failed 0-ULP check: {distill_report_data.get('embed_tokens_zero_ulp_unchanged')}"
                    )
                print(
                    f"[Track 14D-2] EK-1.16B-52K-v2 SAVED & SHA-256 VERIFIED locally "
                    f"({info_v['size_gb']} GB, sha256={info_v['sha256'][:16]}...)!",
                    flush=True,
                )

        except BaseException as exc:
            error_during_run = f"{type(exc).__name__}: {mask_sensitive_text(str(exc))}"
            raise
        finally:
            if session_created and not session_stopped:
                try:
                    print(f"[Track 14D-2/finally] Stopping Colab session '{session_name}'...", flush=True)
                    res_stop = cmd_runner(_colab_cmd("stop", "-s", session_name), 60.0, False)
                    stop_output_masked = mask_sensitive_text((res_stop.stdout + "\n" + res_stop.stderr).strip())
                    session_stopped = True
                except Exception as stop_exc:
                    stop_output_masked = f"stop_error: {mask_sensitive_text(str(stop_exc))}"

            try:
                res_sess = cmd_runner(_colab_cmd("sessions"), 30.0, False)
                sessions_after_masked = mask_sensitive_text((res_sess.stdout + "\n" + res_sess.stderr).strip())
                target_still_present, remaining_sessions = parse_active_session_names(res_sess.stdout, session_name)
                if remaining_sessions > 0:
                    extra_clean = cleanup_orphan_colab_sessions(colab_exe=colab_exe, cmd_runner=cmd_runner)
                    remaining_sessions = int(extra_clean["remaining_sessions_count"])
                    sessions_after_masked = str(extra_clean["sessions_after_output"])
                    target_still_present = False
            except Exception as sess_exc:
                sessions_after_masked = f"sessions_check_error: {mask_sensitive_text(str(sess_exc))}"

            cu_after: float | None = None
            try:
                res_ua = cmd_runner(_colab_cmd("usage"), 30.0, False)
                cu_after = parse_cu_balance_from_usage(res_ua.stdout + "\n" + res_ua.stderr)
            except Exception:
                cu_after = None

            cu_consumed = (
                round(float(cu_before) - float(cu_after), 4)
                if (cu_before is not None and cu_after is not None)
                else None
            )

            audit_record: dict[str, Any] = {
                "stage": "Stage-14D-Track-14D-2",
                "plan_key": "ek116b_v2",
                "execution_backend": "google_colab_cuda" if chosen_gpu is not None else "colab_http_503_unallocated",
                "session_name": session_name,
                "startup_orphan_cleanup": startup_cleanup,
                "chosen_gpu": chosen_gpu,
                "adopted_existing_session": adopted_existing_session,
                "fallback_triggered": False,
                "allow_local_140v_fallback": enable_140v,
                "colab_all_rounds_http_503": colab_503_exhausted,
                "colab_gpu_errors": gpu_errors,
                "anti_burst_assign_retries_zero": True,
                "allocation_rounds_used": allocation_rounds_used,
                "backoff_waits_sec": backoff_waits_sec,
                "drive_mounted": False,
                "zero_popup_enforced": True,
                "browser_env_disabled": True,
                "collection_route": "route_b_presplit_chunked_direct_download" if chosen_gpu is not None else "none",
                "session_stopped_in_finally": session_stopped,
                "target_session_still_present": target_still_present,
                "remaining_sessions_count": remaining_sessions,
                "sessions_after_output": sessions_after_masked,
                "stop_output": stop_output_masked,
                "cu_before": cu_before,
                "cu_after": cu_after,
                "cu_consumed": cu_consumed,
                "total_wall_min": round((time.perf_counter() - t_start) / 60.0, 2),
                "error": error_during_run,
                "output_zip": output_zip_info,
                "distill_report": distill_report_data,
            }
            audit_path.write_text(json.dumps(audit_record, indent=2, ensure_ascii=False), encoding="utf-8")

    assert not target_still_present, f"Colab session '{session_name}' still active! {sessions_after_masked}"
    assert remaining_sessions == 0, f"Residual Colab sessions ({remaining_sessions}): {sessions_after_masked}"

    # Retired by default (`allow_local_140v_fallback=False`); kept only for explicit opt-in/unit tests
    if colab_503_exhausted and enable_140v:
        if local_xpu_fallback_fn is not None:
            fb_res = local_xpu_fallback_fn()
        else:
            fb_res = run_local_xpu_stage14d_distill(
                bundle_zip=bundle_zip,
                out_dir=out_dir,
                epochs=epochs,
                effective_batch_size=effective_batch_size,
                max_seq_len=max_seq_len,
                cmd_runner=cmd_runner,
            )
        audit_record["execution_backend"] = fb_res.get("execution_backend", "local_intel_arc_xpu_fallback")
        audit_record["fallback_triggered"] = True
        audit_record["chosen_gpu"] = "LOCAL_INTEL_ARC_140V_XPU"
        audit_record["local_xpu_elapsed_min"] = fb_res.get("local_xpu_elapsed_min")
        audit_record["output_zip"] = fb_res.get("output_zip", {})
        audit_record["distill_report"] = fb_res.get("distill_report", {})
        audit_record["total_wall_min"] = round((time.perf_counter() - t_start) / 60.0, 2)
        audit_record["error"] = None
        audit_path.write_text(json.dumps(audit_record, indent=2, ensure_ascii=False), encoding="utf-8")

    return audit_record


def _probe_colab_single_round(
    *,
    colab_exe: str,
    session_name: str,
    gpu_priority: Sequence[str],
    tier_spacing_sec: float,
    cmd_runner: CmdRunnerFn,
    sleep_fn: Callable[[float], None],
    adopt_fn: Callable[[], str | None] | None,
) -> tuple[str | None, bool, list[str]]:
    """Run one polite non-burst single-shot probe across `gpu_priority` (checking adopt first)."""
    errors: list[str] = []
    if adopt_fn is not None:
        adopted = adopt_fn()
        if adopted is not None:
            return adopted, True, errors
    for idx_g, gpu in enumerate(gpu_priority):
        if idx_g > 0 and float(tier_spacing_sec) > 0.0:
            sleep_fn(float(tier_spacing_sec))
        try:
            res_new = cmd_runner(
                [colab_exe, "--auth=oauth2", "new", "-s", session_name, "--gpu", gpu],
                240.0,
                False,
            )
        except subprocess.TimeoutExpired:
            res_new = CmdResult(124, "", f"colab new --gpu {gpu} timed out after 240s")
        if res_new.returncode == 0:
            return gpu, False, errors
        err_txt = mask_sensitive_text((res_new.stdout + "\n" + res_new.stderr).strip())
        errors.append(f"{gpu}: {err_txt[:160]}")
        cmd_runner([colab_exe, "--auth=oauth2", "stop", "-s", session_name], 60.0, False)
    return None, False, errors


def _verify_staged_stage14d_outputs(staging_dir: Path) -> tuple[bool, dict[str, Any], dict[str, Any]]:
    """Verify full Stage-14D output ZIP (> 1,825,361,100 bytes), SHA-256, and `embed_tokens_zero_ulp_unchanged == True`."""
    sp = STAGE14D_OUTPUT_SPEC
    z_p = staging_dir / sp["zip_name"]
    s_p = staging_dir / sp["sha_name"]
    r_p = staging_dir / sp["report_name"]
    n_p = staging_dir / sp["npz_name"]
    if not (z_p.is_file() and s_p.is_file() and r_p.is_file() and n_p.is_file()):
        return False, {"reason": "missing_staged_files"}, {}
    ok_v, info_v = verify_cached_zip_with_min_size(z_p, s_p, min_bytes=int(sp["min_zip_bytes"]))
    if not ok_v:
        return False, info_v, {}
    rep = json.loads(r_p.read_text(encoding="utf-8"))
    if rep.get("embed_tokens_zero_ulp_unchanged") is not True:
        return False, {"reason": "embed_tokens_zero_ulp_failed", "val": rep.get("embed_tokens_zero_ulp_unchanged")}, rep
    return True, info_v, rep


def run_stage14d_hybrid_fast_lane(
    *,
    bundle_zip: Path = DEFAULT_STAGE14D_BUNDLE_ZIP,
    out_dir: Path = DEFAULT_STAGE14D_OUT_DIR,
    session_name: str = DEFAULT_STAGE14D_SESSION_NAME,
    phase_a_gpus: Sequence[str] = DEFAULT_STAGE14D_GPU_PRIORITY,
    phase_a_wait_sec: float = 900.0,
    phase_a_tier_spacing_sec: float = 5.0,
    phase_c_race_gpus: Sequence[str] = DEFAULT_STAGE14D_RACE_GPUS,
    phase_c_probe_interval_sec: float = 1800.0,
    phase_c_max_window_sec: float = 5400.0,
    b70_poll_interval_sec: float = 30.0,
    epochs: int = 2,
    effective_batch_size: int = 16,
    max_seq_len: int = 2048,
    force_colab: bool = False,
    colab_exe_path: str | Path | None = None,
    cmd_runner: CmdRunnerFn = default_cmd_runner,
    sleep_fn: Callable[[float], None] = time.sleep,
    adopt_fn: Callable[[], str | None] | None = None,
    b70_hooks: dict[str, Callable[..., Any]] | None = None,
) -> dict[str, Any]:
    """Stage-14D Hybrid Fast-Lane Orchestrator:
      - Phase A (~15 min): 2 polite Colab probes (`A100, H100, G4, L4`) concurrent with Desktop B70
        SSH preflight (`.venv_xpu` bootstrap + LAN file staging while `:8080` remains online).
      - Phase B: If Phase A hits HTTP 503 on both attempts, gracefully pause Desktop `:8080`,
        launch detached B70 32GB XPU runner (`MICRO_BATCH_SIZE=4`, no grad-ckpt, disk refresh cache,
        `b70_progress.json` every 10 steps), and monitor over SSH.
      - Phase C: During first 90 min while B70 `global_step < 360` and `eta_min > 60`, probe Colab
        `["A100", "H100"]` every 30 min (`+30m, +60m, +90m`). Stage outputs separately
        (`_staging_colab/` vs `_staging_b70/`): "First Verified ZIP Wins" — never kills B70 until
        Colab passes full ZIP + SHA-256 + `0-ULP` verification!
      - Guaranteed `finally:`: `colab stop` (`sessions == 0`), B70 worker stop & temp cleanup
        (keeping `.venv_xpu`), and detached Desktop `:8080` (`START-HERE59.bat`) restore +
        `http://127.0.0.1:8080/health == 200 OK` verification.
    """
    import threading
    from scripts.b70_xpu_offload import (
        discover_b70_ssh_target,
        ensure_b70_xpu_venv_and_stage_files,
        launch_b70_detached_worker,
        pause_b70_port8080,
        poll_b70_worker_status,
        promote_staging_dir_atomically,
        pull_b70_staging_outputs,
        restore_b70_port8080,
        stop_b70_worker_and_cleanup_temp,
    )

    hooks = b70_hooks or {}
    fn_discover = hooks.get("discover", discover_b70_ssh_target)
    fn_preflight = hooks.get("preflight", ensure_b70_xpu_venv_and_stage_files)
    fn_pause_8080 = hooks.get("pause_8080", pause_b70_port8080)
    fn_launch_b70 = hooks.get("launch_b70", launch_b70_detached_worker)
    fn_poll_b70 = hooks.get("poll_b70", poll_b70_worker_status)
    fn_pull_b70 = hooks.get("pull_b70", pull_b70_staging_outputs)
    fn_stop_clean_b70 = hooks.get("stop_clean_b70", stop_b70_worker_and_cleanup_temp)
    fn_restore_8080 = hooks.get("restore_8080", restore_b70_port8080)

    out_dir.mkdir(parents=True, exist_ok=True)
    sp = STAGE14D_OUTPUT_SPEC
    out_files = (sp["zip_name"], sp["sha_name"], sp["report_name"], sp["npz_name"])
    audit_path = out_dir / "stage14d_colab_execution_audit.json"

    if not force_colab:
        ok_cached, info_cached, rep_cached = _verify_staged_stage14d_outputs(out_dir)
        if ok_cached:
            print(
                f"[Hybrid Fast-Lane] Verified Stage-14D ZIP already cached locally "
                f"({info_cached['size_gb']} GB, sha={info_cached['sha256'][:16]}...) -> skipping.",
                flush=True,
            )
            existing = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}
            existing.setdefault("stage", "Stage-14D-Track-14D-2")
            existing["reused_local_cache"] = True
            existing["output_zip"] = info_cached
            existing["distill_report"] = rep_cached
            audit_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
            return existing

    assert bundle_zip.is_file(), f"Missing Stage-14D bundle ZIP: {bundle_zip}"
    colab_exe = str(resolve_colab_exe(colab_exe_path))
    t_start = time.perf_counter()

    # Check initial CU balance (after sweeping any orphan Colab sessions)
    startup_cleanup = cleanup_orphan_colab_sessions(colab_exe=colab_exe, cmd_runner=cmd_runner)
    res_ub = cmd_runner([colab_exe, "--auth=oauth2", "usage"], 30.0, False)
    cu_before = parse_cu_balance_from_usage(res_ub.stdout + "\n" + res_ub.stderr)

    def _effective_adopt() -> str | None:
        if adopt_fn is not None:
            return adopt_fn()
        return try_adopt_server_gpu_session(
            session_name=session_name,
            gpu_priority=phase_a_gpus,
            colab_exe_path=colab_exe_path,
            cmd_runner=cmd_runner,
        )

    staging_colab = out_dir / "_staging_colab"
    staging_b70 = out_dir / "_staging_b70"
    for sd in (staging_colab, staging_b70):
        if sd.exists():
            shutil.rmtree(sd, ignore_errors=True)

    phase_a_errors: list[str] = []
    phase_c_probes: list[dict[str, Any]] = []
    b70_preflight_info: dict[str, Any] = {}
    port8080_pause_info: dict[str, Any] = {}
    port8080_restore_info: dict[str, Any] = {}
    b70_cleanup_info: dict[str, Any] = {}
    winner_lane = ""
    chosen_gpu: str | None = None
    output_zip_info: dict[str, Any] = {}
    distill_report_data: dict[str, Any] = {}
    error_msg: str | None = None
    port8080_paused = False
    b70_launched = False
    b70_target = None
    colab_race_thread: threading.Thread | None = None
    colab_race_result: dict[str, Any] = {"done": False, "verified": False, "gpu": None, "error": None}
    colab_race_session_name = f"{session_name}-race"

    try:
        # ---------------------------------------------------------------------
        # Phase A: Short Polite Colab Probe (2 attempts, 15 min apart)
        #          concurrent with Desktop B70 SSH Preflight (zero :8080 downtime!)
        # ---------------------------------------------------------------------
        print(
            f"[Phase A] Attempt 1/2: Probing Colab GPUs {list(phase_a_gpus)} "
            f"(COLAB_CLI_ASSIGN_RETRIES=0, BROWSER=none, drivemount=False)...",
            flush=True,
        )
        gpu_a1, adopted_a1, err_a1 = _probe_colab_single_round(
            colab_exe=colab_exe,
            session_name=session_name,
            gpu_priority=phase_a_gpus,
            tier_spacing_sec=phase_a_tier_spacing_sec,
            cmd_runner=cmd_runner,
            sleep_fn=sleep_fn,
            adopt_fn=_effective_adopt,
        )
        phase_a_errors.extend([f"a1/{e}" for e in err_a1])

        gpu_phase_a = gpu_a1
        if gpu_phase_a is None:
            print(
                f"[Phase A] Attempt 1/2 unavailable ({len(err_a1)} tiers). "
                "Running Desktop B70 SSH preflight (`.venv_xpu` + LAN staging) during 15-min wait while :8080 stays ONLINE...",
                flush=True,
            )
            t_wait0 = time.perf_counter()
            b70_target = fn_discover()
            b70_preflight_info = fn_preflight(b70_target, bundle_zip=bundle_zip)
            elapsed_pf = time.perf_counter() - t_wait0
            rem_wait = max(0.0, float(phase_a_wait_sec) - elapsed_pf)
            if rem_wait > 0.0:
                print(
                    f"[Phase A] B70 preflight finished in {elapsed_pf:.1f}s; waiting remaining {rem_wait:.0f}s "
                    "before Colab Attempt 2/2 (0.00 CU/hr, :8080 still online)...",
                    flush=True,
                )
                sleep_fn(rem_wait)

            print(f"[Phase A] Attempt 2/2: Probing Colab GPUs {list(phase_a_gpus)}...", flush=True)
            gpu_a2, _adopted_a2, err_a2 = _probe_colab_single_round(
                colab_exe=colab_exe,
                session_name=session_name,
                gpu_priority=phase_a_gpus,
                tier_spacing_sec=phase_a_tier_spacing_sec,
                cmd_runner=cmd_runner,
                sleep_fn=sleep_fn,
                adopt_fn=_effective_adopt,
            )
            phase_a_errors.extend([f"a2/{e}" for e in err_a2])
            gpu_phase_a = gpu_a2

        if gpu_phase_a is not None:
            # Phase A won! Run directly on Colab WITHOUT ever pausing Desktop :8080!
            print(
                f"[Phase A WIN] Acquired Colab GPU={gpu_phase_a}! Desktop :8080 remains 100% untouched. "
                "Running Track 14D-2 into _staging_colab/...",
                flush=True,
            )
            staging_colab.mkdir(parents=True, exist_ok=True)
            colab_res = run_colab_stage14d_auto(
                bundle_zip=bundle_zip,
                out_dir=staging_colab,
                session_name=session_name,
                gpu_priority=phase_a_gpus,
                backoff_schedule=(0.0,),
                force_colab=True,
                colab_exe_path=colab_exe_path,
                cmd_runner=cmd_runner,
                sleep_fn=sleep_fn,
                epochs=epochs,
                effective_batch_size=effective_batch_size,
                max_seq_len=max_seq_len,
                adopt_existing=False,
                cleanup_orphans_on_start=False,
                allow_local_140v_fallback=False,
                preallocated_gpu=gpu_phase_a,
            )
            ok_c, info_c, rep_c = _verify_staged_stage14d_outputs(staging_colab)
            assert ok_c, f"Phase A Colab staging verification failed: {info_c}"
            promote_staging_dir_atomically(staging_dir=staging_colab, final_out_dir=out_dir, file_names=out_files)
            winner_lane = "phase_a_google_colab_cuda"
            chosen_gpu = gpu_phase_a
            output_zip_info = info_c
            distill_report_data = rep_c
        else:
            # -----------------------------------------------------------------
            # Phase B: Desktop Arc Pro B70 (32GB GDDR6) High-Throughput XPU
            #        + Phase C: First-90-Min Colab A100/H100 Preemption Race
            # -----------------------------------------------------------------
            print(
                "[Phase B] Both Phase A Colab probes returned HTTP 503. "
                "Transitioning immediately to Desktop Arc Pro B70 (32GB GDDR6) High-Throughput XPU!",
                flush=True,
            )
            assert b70_target is not None and b70_preflight_info, "B70 preflight did not run"
            port8080_pause_info = fn_pause_8080(b70_target, venv_py=b70_preflight_info["venv_py"])
            port8080_paused = True
            print(
                f"[Phase B] Desktop :8080 paused cleanly ({port8080_pause_info['pause_elapsed_s']}s); "
                f"confirmed {port8080_pause_info['xpu_device_name']} ({port8080_pause_info['xpu_total_memory_gb']} GB).",
                flush=True,
            )

            work_dir = str(b70_preflight_info["work_dir"])
            remote_stage_out = f"{work_dir}\\staging_out"
            b70_script = build_stage14d_remote_distill_script(
                remote_bundle_zip=str(b70_preflight_info["remote_bundle"]),
                local_workdir=f"{work_dir}\\stage14d_work",
                epochs=epochs,
                effective_batch_size=effective_batch_size,
                max_seq_len=max_seq_len,
                device_backend="xpu",
                direct_out_dir=remote_stage_out,
                prefer_local_hf_cache=False,
                local_hf_model_dir=str(b70_preflight_info.get("remote_hf_dir") or "") or None,
                refresh_cache_path=f"{work_dir}\\refreshed_corpus_cache.json",
                progress_json_path=f"{work_dir}\\b70_progress.json",
                epoch1_ckpt_dir=f"{work_dir}\\epoch1_ckpt",
                execution_backend_label="desktop_arc_pro_b70_xpu",
            )
            launch_info = fn_launch_b70(
                b70_target,
                work_dir=work_dir,
                venv_py=str(b70_preflight_info["venv_py"]),
                script_content=b70_script,
            )
            b70_launched = True
            t_b70_start = time.perf_counter()
            print(
                f"[Phase B] Launched detached B70 32GB XPU worker (wrapper_pid={launch_info.get('wrapper_pid')}, "
                f"worker_pid={launch_info.get('worker_pid')}). Monitoring progress & Phase C 90-min race...",
                flush=True,
            )

            next_phase_c_t = float(phase_c_probe_interval_sec)
            phase_c_stopped = False
            last_logged_step = -1

            def _run_colab_racer_bg(gpu_r: str) -> None:
                try:
                    staging_colab.mkdir(parents=True, exist_ok=True)
                    run_colab_stage14d_auto(
                        bundle_zip=bundle_zip,
                        out_dir=staging_colab,
                        session_name=colab_race_session_name,
                        gpu_priority=phase_c_race_gpus,
                        backoff_schedule=(0.0,),
                        force_colab=True,
                        colab_exe_path=colab_exe_path,
                        cmd_runner=cmd_runner,
                        sleep_fn=sleep_fn,
                        epochs=epochs,
                        effective_batch_size=effective_batch_size,
                        max_seq_len=max_seq_len,
                        adopt_existing=False,
                        cleanup_orphans_on_start=False,
                        allow_local_140v_fallback=False,
                        preallocated_gpu=gpu_r,
                    )
                    ok_r, info_r, rep_r = _verify_staged_stage14d_outputs(staging_colab)
                    colab_race_result["verified"] = bool(ok_r)
                    colab_race_result["info"] = info_r
                    colab_race_result["report"] = rep_r
                    colab_race_result["gpu"] = gpu_r
                except BaseException as r_exc:
                    colab_race_result["error"] = f"{type(r_exc).__name__}: {mask_sensitive_text(str(r_exc))}"
                finally:
                    colab_race_result["done"] = True

            while True:
                # 1. Check if Phase C Colab racer already finished & verified first!
                if colab_race_result["done"] and colab_race_result["verified"]:
                    print(
                        f"[Phase C RACE WIN] Colab {colab_race_result['gpu']} finished & verified ZIP first! "
                        "Atomically promoting _staging_colab/ and stopping B70 worker...",
                        flush=True,
                    )
                    promote_staging_dir_atomically(staging_dir=staging_colab, final_out_dir=out_dir, file_names=out_files)
                    winner_lane = "phase_c_colab_preemption_cuda"
                    chosen_gpu = str(colab_race_result["gpu"])
                    output_zip_info = dict(colab_race_result["info"])
                    distill_report_data = dict(colab_race_result["report"])
                    break

                # 2. Poll Desktop B70 progress
                st = fn_poll_b70(b70_target, work_dir=work_dir, tail_lines=8)
                prog = st.get("progress") or {}
                cur_step = int(prog.get("global_step") or 0)
                tot_step = int(prog.get("total_opt_steps") or 720)
                eta_min = prog.get("eta_min")
                phase_nm = str(prog.get("phase") or "running")
                if cur_step != last_logged_step and (cur_step > 0 or phase_nm in ("step3_5_refresh", "init_val", "done")):
                    print(
                        f"  [B70 Monitor] phase={phase_nm} | step={cur_step}/{tot_step} | "
                        f"elapsed={prog.get('elapsed_min')}m | eta={eta_min}m | "
                        f"loss={prog.get('latest_loss')} kl={prog.get('latest_kl')} sens_cos={prog.get('latest_sens_cos')}",
                        flush=True,
                    )
                    last_logged_step = cur_step

                if st.get("done_marker") or phase_nm == "done":
                    print("[Phase B COMPLETE] Desktop B70 signaled STAGE14D_DONE=1! Pulling _staging_b70/ over LAN...", flush=True)
                    fn_pull_b70(
                        b70_target,
                        remote_out_dir=remote_stage_out,
                        local_staging_dir=staging_b70,
                        file_names=out_files,
                    )
                    ok_b, info_b, rep_b = _verify_staged_stage14d_outputs(staging_b70)
                    assert ok_b, f"Desktop B70 staging verification failed: {info_b}"
                    promote_staging_dir_atomically(staging_dir=staging_b70, final_out_dir=out_dir, file_names=out_files)
                    winner_lane = "phase_b_desktop_arc_pro_b70_xpu"
                    chosen_gpu = "DESKTOP_INTEL_ARC_PRO_B70_32GB_XPU"
                    output_zip_info = info_b
                    distill_report_data = rep_b
                    # If a Colab racer was still running, stop it immediately!
                    if colab_race_thread is not None and colab_race_thread.is_alive():
                        print("[Phase B WIN] Stopping slower Colab race session immediately...", flush=True)
                        cmd_runner([colab_exe, "--auth=oauth2", "stop", "-s", colab_race_session_name], 60.0, False)
                    break

                if not st.get("alive", True) and not st.get("ssh_error"):
                    tail_txt = "\n".join(st.get("log_tail") or [])
                    raise RuntimeError(f"Desktop B70 worker exited unexpectedly before completion:\n{tail_txt[-800:]}")

                # 3. Phase C: First-90-min Colab A100/H100 Preemption Race check
                b70_elapsed_s = time.perf_counter() - t_b70_start
                if not phase_c_stopped and colab_race_thread is None:
                    if cur_step >= 360 or (eta_min is not None and float(eta_min) <= 60.0) or b70_elapsed_s > float(phase_c_max_window_sec) + 60.0:
                        phase_c_stopped = True
                        print(
                            f"[Phase C] Stopping Colab preemption polling (0 CU wasted): "
                            f"step={cur_step}, eta_min={eta_min}, b70_elapsed_min={b70_elapsed_s/60.0:.1f}m.",
                            flush=True,
                        )
                    elif b70_elapsed_s >= next_phase_c_t:
                        print(
                            f"[Phase C] t=+{b70_elapsed_s/60.0:.1f}m (step={cur_step}, eta={eta_min}m): "
                            f"Single-shot probe for {list(phase_c_race_gpus)}...",
                            flush=True,
                        )
                        g_race, ad_race, err_race = _probe_colab_single_round(
                            colab_exe=colab_exe,
                            session_name=colab_race_session_name,
                            gpu_priority=phase_c_race_gpus,
                            tier_spacing_sec=phase_a_tier_spacing_sec,
                            cmd_runner=cmd_runner,
                            sleep_fn=sleep_fn,
                            adopt_fn=_effective_adopt,
                        )
                        phase_c_probes.append(
                            {
                                "elapsed_min": round(b70_elapsed_s / 60.0, 2),
                                "b70_step": cur_step,
                                "b70_eta_min": eta_min,
                                "acquired_gpu": g_race,
                                "adopted": ad_race,
                                "errors": err_race,
                            }
                        )
                        next_phase_c_t += float(phase_c_probe_interval_sec)
                        if g_race is not None:
                            print(
                                f"[Phase C] Acquired Colab {g_race}! Starting parallel race into _staging_colab/ "
                                "(B70 keeps running until Colab passes full ZIP+SHA-256+0-ULP verification)!",
                                flush=True,
                            )
                            colab_race_thread = threading.Thread(
                                target=_run_colab_racer_bg, args=(g_race,), daemon=True
                            )
                            colab_race_thread.start()

                sleep_fn(float(b70_poll_interval_sec))

    except BaseException as exc:
        error_msg = f"{type(exc).__name__}: {mask_sensitive_text(str(exc))}"
        raise
    finally:
        # 1. Stop any running B70 worker & clean temporary B70 build artifacts (keep .venv_xpu!)
        if b70_target is not None and b70_preflight_info.get("work_dir"):
            try:
                if b70_launched:
                    b70_cleanup_info = fn_stop_clean_b70(
                        b70_target,
                        work_dir=str(b70_preflight_info["work_dir"]),
                        keep_venv=True,
                    )
            except Exception as cl_exc:
                b70_cleanup_info = {"error": mask_sensitive_text(str(cl_exc))}

        # 2. MANDATORY Desktop :8080 (START-HERE59.bat) detached restoration + /health == 200 verification!
        if port8080_paused and b70_target is not None:
            try:
                port8080_restore_info = fn_restore_8080(
                    b70_target,
                    architec_bat=b70_preflight_info.get("architec_bat"),
                    architec_dir=b70_preflight_info.get("architec_dir"),
                    timeout_sec=240.0,
                )
            except Exception as r80_exc:
                port8080_restore_info = {"restored_ok": False, "error": mask_sensitive_text(str(r80_exc))}

        # 3. Guarantee 0 active Colab sessions & compute exact CU delta
        final_colab_clean = cleanup_orphan_colab_sessions(colab_exe=colab_exe, cmd_runner=cmd_runner)
        res_ua = cmd_runner([colab_exe, "--auth=oauth2", "usage"], 30.0, False)
        cu_after = parse_cu_balance_from_usage(res_ua.stdout + "\n" + res_ua.stderr)
        cu_consumed = (
            round(float(cu_before) - float(cu_after), 4)
            if (cu_before is not None and cu_after is not None)
            else None
        )

        # Clean local temporary staging folders
        for sd in (staging_colab, staging_b70):
            if sd.exists():
                shutil.rmtree(sd, ignore_errors=True)

        audit_record: dict[str, Any] = {
            "stage": "Stage-14D-Track-14D-2-Hybrid-Fast-Lane",
            "plan_key": "ek116b_v2",
            "winner_lane": winner_lane,
            "execution_backend": distill_report_data.get("execution_backend", winner_lane),
            "chosen_gpu": chosen_gpu,
            "allow_local_140v_fallback": False,
            "drive_mounted": False,
            "zero_popup_enforced": True,
            "browser_env_disabled": True,
            "anti_burst_assign_retries_zero": True,
            "startup_orphan_cleanup": startup_cleanup,
            "phase_a_gpus": list(phase_a_gpus),
            "phase_a_errors": phase_a_errors,
            "phase_c_race_gpus": list(phase_c_race_gpus),
            "phase_c_probes": phase_c_probes,
            "b70_preflight_summary": {
                "free_c_gb": b70_preflight_info.get("free_c_gb"),
                "venv_bootstrapped": b70_preflight_info.get("venv_bootstrapped"),
                "bundle_transferred": b70_preflight_info.get("bundle_transferred"),
                "hf_transferred": b70_preflight_info.get("hf_transferred"),
                "xpu_info": b70_preflight_info.get("xpu_info"),
                "preflight_elapsed_s": b70_preflight_info.get("preflight_elapsed_s"),
            } if b70_preflight_info else {},
            "port8080_paused": port8080_paused,
            "port8080_pause_info": port8080_pause_info,
            "port8080_restore_info": port8080_restore_info,
            "b70_cleanup_info": b70_cleanup_info,
            "remaining_sessions_count": int(final_colab_clean.get("remaining_sessions_count", -1)),
            "sessions_after_output": final_colab_clean.get("sessions_after_output", ""),
            "cu_before": cu_before,
            "cu_after": cu_after,
            "cu_consumed": cu_consumed,
            "total_wall_min": round((time.perf_counter() - t_start) / 60.0, 2),
            "error": error_msg,
            "output_zip": output_zip_info,
            "distill_report": distill_report_data,
        }
        audit_path.write_text(mask_sensitive_text(json.dumps(audit_record, indent=2, ensure_ascii=False)), encoding="utf-8")

    assert audit_record["remaining_sessions_count"] == 0, f"Residual Colab sessions after Hybrid Fast-Lane: {audit_record['sessions_after_output']}"
    if port8080_paused:
        assert port8080_restore_info.get("restored_ok") is True, f"Desktop :8080 restore failed: {port8080_restore_info}"
    return audit_record


if __name__ == "__main__":
    raise SystemExit(main())
