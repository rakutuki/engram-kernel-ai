"""Stage-14D Desktop Intel Arc Pro B70 (32GB GDDR6) SSH Offload & Hybrid Fast-Lane Helper.

Hard Invariants:
  - Dynamic runtime discovery of Desktop B70 SSH target from untracked local environment
    (`EK_B70_SSH_TARGET` / `EK_B70_SSH_KEY`, `~/.ssh/config`, sibling `pc-monitor` untracked
    config/scripts, or `runtime/gateway_config.json`). Zero hardcoded private LAN IPs or usernames.
  - Touches 0 bytes inside `ArcHitecture-prod`.
  - Guarantees detached restoration of Desktop `:8080` (`START-HERE59.bat`) via
    `Invoke-CimMethod Win32_Process Create` (with one-shot `schtasks` fallback) +
    `http://127.0.0.1:8080/health == 200 OK` polling (timeout 240s) inside `finally:`.
  - Redacts all private LAN IPs, emails, tokens, and local OS usernames from logs and JSON audits.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent

_PRIVATE_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_WIN_USER_PATH_RE = re.compile(r"([A-Za-z]:\\Users\\)([^\\/\s\"']+)", flags=re.IGNORECASE)
_POSIX_USER_AT_RE = re.compile(r"\b([A-Za-z0-9._-]+)@(<MASKED_LAN_IP>|[A-Za-z0-9._-]+)")


def redact_b70_text(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact private LAN IPs, emails, OS usernames, and explicit runtime secret strings."""
    s = str(text or "")
    for sec in extra_secrets:
        if sec and len(sec) >= 3:
            s = s.replace(sec, "<REDACTED>")
    s = _PRIVATE_IP_RE.sub("<MASKED_LAN_IP>", s)
    s = _EMAIL_RE.sub("<MASKED_EMAIL>", s)
    s = _WIN_USER_PATH_RE.sub(r"\1<USER>", s)
    return s


@dataclass
class B70SshTarget:
    """Resolved runtime SSH target for Desktop Arc Pro B70 worker (never serialized raw)."""

    ssh_target: str
    ssh_key: str | None = None
    host_ip: str = ""
    remote_user: str = ""
    architec_bat: str = ""
    architec_dir: str = ""
    discovery_source: str = ""

    def secret_tokens(self) -> tuple[str, ...]:
        toks = [self.host_ip, self.remote_user, self.ssh_target]
        return tuple(t for t in toks if t and len(t) >= 3)

    def ssh_base_cmd(self, connect_timeout: int = 15) -> list[str]:
        cmd = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={int(connect_timeout)}",
            "-o",
            "StrictHostKeyChecking=accept-new",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
        ]
        if self.ssh_key:
            cmd.extend(["-i", self.ssh_key])
        cmd.append(self.ssh_target)
        return cmd

    def scp_base_cmd(self, connect_timeout: int = 15) -> list[str]:
        cmd = [
            "scp",
            "-o",
            "BatchMode=yes",
            "-o",
            f"ConnectTimeout={int(connect_timeout)}",
            "-o",
            "StrictHostKeyChecking=accept-new",
        ]
        if self.ssh_key:
            cmd.extend(["-i", self.ssh_key])
        return cmd

    def safe_summary(self) -> dict[str, Any]:
        return {
            "discovery_source": self.discovery_source,
            "has_ssh_key": bool(self.ssh_key and Path(self.ssh_key).exists()),
            "architec_bat_name": Path(self.architec_bat).name if self.architec_bat else "START-HERE59.bat",
        }


def _parse_user_host(raw: str) -> tuple[str, str]:
    s = raw.strip()
    if "@" in s:
        u, h = s.split("@", 1)
        return u.strip(), h.strip()
    return "", s


def discover_b70_ssh_target(repo_root: Path = REPO_ROOT) -> B70SshTarget:
    """Dynamically discover Desktop B70 SSH target from local untracked configs/env.

    Search order:
      1. Environment variable `EK_B70_SSH_TARGET` (+ optional `EK_B70_SSH_KEY`)
      2. `~/.ssh/config` (`Host` alias matching b70/desktop/architec)
      3. Sibling untracked `pc-monitor` config (`tools/sync_agents.py` + `config.json`)
      4. `runtime/gateway_config.json` (`upstream_url`) or `.env`
    """
    env_tgt = os.environ.get("EK_B70_SSH_TARGET", "").strip()
    env_key = os.environ.get("EK_B70_SSH_KEY", "").strip() or None
    if env_tgt:
        u, h = _parse_user_host(env_tgt)
        return B70SshTarget(
            ssh_target=env_tgt,
            ssh_key=env_key,
            host_ip=h,
            remote_user=u,
            discovery_source="env:EK_B70_SSH_TARGET",
        )

    # 2. Check ~/.ssh/config
    ssh_cfg = Path.home() / ".ssh" / "config"
    if ssh_cfg.is_file():
        txt = ssh_cfg.read_text(encoding="utf-8", errors="ignore")
        blocks = re.split(r"(?im)^\s*Host\s+", txt)
        for blk in blocks[1:]:
            lines = blk.splitlines()
            alias = lines[0].strip().split()[0] if lines else ""
            if any(k in alias.lower() for k in ("b70", "desktop", "architec")):
                m_hn = re.search(r"(?im)^\s*HostName\s+(\S+)", blk)
                m_usr = re.search(r"(?im)^\s*User\s+(\S+)", blk)
                m_id = re.search(r"(?im)^\s*IdentityFile\s+(.+)$", blk)
                return B70SshTarget(
                    ssh_target=alias,
                    ssh_key=str(Path(m_id.group(1).strip().strip('"')).expanduser()) if m_id else env_key,
                    host_ip=m_hn.group(1).strip() if m_hn else alias,
                    remote_user=m_usr.group(1).strip() if m_usr else "",
                    discovery_source="ssh_config",
                )

    # 3. Sibling untracked pc-monitor repo
    pcmon_dir = repo_root.parent / "pc-monitor"
    sync_py = pcmon_dir / "tools" / "sync_agents.py"
    pcmon_cfg = pcmon_dir / "config.json"
    arch_bat = ""
    arch_dir = ""
    cfg_host = ""
    if pcmon_cfg.is_file():
        try:
            cfg = json.loads(pcmon_cfg.read_text(encoding="utf-8"))
            arch = (cfg.get("trees") or {}).get("architec") or {}
            arch_bat = str(arch.get("bat", ""))
            arch_dir = str(arch.get("dir", ""))
            m_eh = re.search(r"https?://([^:/]+)", str(cfg.get("engine_url", "")))
            if m_eh:
                cfg_host = m_eh.group(1)
        except Exception:
            pass

    if sync_py.is_file():
        stxt = sync_py.read_text(encoding="utf-8", errors="ignore")
        m_dh = re.search(r'^DESKTOP_HOST\s*=\s*["\']([^"\']+)["\']', stxt, re.M)
        m_dk = re.search(r'^DESKTOP_KEY\s*=\s*r?["\']([^"\']+)["\']', stxt, re.M)
        if m_dh:
            raw_tgt = m_dh.group(1).strip()
            raw_key = m_dk.group(1).strip() if m_dk else env_key
            u, h = _parse_user_host(raw_tgt)
            return B70SshTarget(
                ssh_target=raw_tgt,
                ssh_key=raw_key,
                host_ip=h or cfg_host,
                remote_user=u,
                architec_bat=arch_bat,
                architec_dir=arch_dir,
                discovery_source="local_untracked:pc-monitor",
            )

    # 4. Fallback: .env or runtime/gateway_config.json
    dotenv_p = repo_root / ".env"
    if dotenv_p.is_file():
        dtxt = dotenv_p.read_text(encoding="utf-8", errors="ignore")
        m_et = re.search(r"^EK_B70_SSH_TARGET\s*=\s*(.+)$", dtxt, re.M)
        m_ek = re.search(r"^EK_B70_SSH_KEY\s*=\s*(.+)$", dtxt, re.M)
        if m_et:
            raw_tgt = m_et.group(1).strip().strip("\"'")
            u, h = _parse_user_host(raw_tgt)
            return B70SshTarget(
                ssh_target=raw_tgt,
                ssh_key=m_ek.group(1).strip().strip("\"'") if m_ek else env_key,
                host_ip=h,
                remote_user=u,
                architec_bat=arch_bat,
                architec_dir=arch_dir,
                discovery_source="local_untracked:.env",
            )

    gw_p = repo_root / "runtime" / "gateway_config.json"
    if gw_p.is_file():
        gw = json.loads(gw_p.read_text(encoding="utf-8"))
        m_uh = re.search(r"https?://([^:/]+)", str(gw.get("upstream_url", "")))
        if m_uh:
            h = m_uh.group(1)
            return B70SshTarget(
                ssh_target=h,
                ssh_key=env_key,
                host_ip=h,
                architec_bat=arch_bat,
                architec_dir=arch_dir,
                discovery_source="local_untracked:gateway_config",
            )

    raise RuntimeError(
        "Desktop B70 SSH target could not be discovered dynamically. "
        "Set EK_B70_SSH_TARGET / EK_B70_SSH_KEY or configure ~/.ssh/config."
    )


def run_b70_powershell(
    target: B70SshTarget,
    ps_script: str,
    *,
    timeout_sec: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    """Run a PowerShell script safely on Desktop B70 over SSH using `-EncodedCommand`."""
    enc = base64.b64encode(ps_script.encode("utf-16-le")).decode("ascii")
    cmd = target.ssh_base_cmd() + ["powershell", "-NoProfile", "-EncodedCommand", enc]
    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )


def scp_to_b70(
    target: B70SshTarget,
    local_path: Path,
    remote_path: str,
    *,
    recursive: bool = False,
    timeout_sec: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    """Transfer a file or directory to Desktop B70 over LAN via SCP."""
    cmd = target.scp_base_cmd()
    if recursive:
        cmd.append("-r")
    remote_norm = remote_path.replace("\\", "/")
    cmd.extend([str(local_path), f"{target.ssh_target}:{remote_norm}"])
    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )


def scp_from_b70(
    target: B70SshTarget,
    remote_path: str,
    local_path: Path,
    *,
    timeout_sec: float = 600.0,
) -> subprocess.CompletedProcess[str]:
    """Pull a file from Desktop B70 over LAN via SCP."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    remote_norm = remote_path.replace("\\", "/")
    cmd = target.scp_base_cmd() + [f"{target.ssh_target}:{remote_norm}", str(local_path)]
    return subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        check=False,
    )


def check_b70_port8080_health(target: B70SshTarget, *, via_ssh_localhost: bool = True) -> tuple[bool, int, str]:
    """Check Desktop `:8080/health` (defaults to Desktop `127.0.0.1:8080/health` over SSH)."""
    if via_ssh_localhost:
        ps = (
            "$ProgressPreference='SilentlyContinue';"
            "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8080/health' -TimeoutSec 5; "
            "Write-Output ('HTTP=' + [int]$r.StatusCode + ' BODY=' + ($r.Content -replace '[\\r\\n]+',' ')) } "
            "catch { Write-Output ('HTTP=0 ERR=' + $_.Exception.Message) }"
        )
        res = run_b70_powershell(target, ps, timeout_sec=15.0)
        m = re.search(r"HTTP=(\d+)\s+BODY=(.*)", res.stdout or "")
        if m:
            code = int(m.group(1))
            return code == 200, code, m.group(2).strip()[:160]
        return False, 0, redact_b70_text((res.stdout or res.stderr).strip()[:160], target.secret_tokens())

    if not target.host_ip:
        return False, 0, "no_host_ip"
    try:
        with urllib.request.urlopen(f"http://{target.host_ip}:8080/health", timeout=5) as resp:
            body = resp.read(200).decode("utf-8", "ignore").strip()
            return int(resp.status) == 200, int(resp.status), body
    except Exception as exc:
        return False, 0, redact_b70_text(f"{type(exc).__name__}: {exc}", target.secret_tokens())


def inspect_b70_preflight(target: B70SshTarget) -> dict[str, Any]:
    """Read-only SSH inspection of Desktop B70 disk space, GPU, `:8080` launcher, and venv status."""
    ps = r'''
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'SilentlyContinue'
$drv = Get-PSDrive C
$freeGb = [math]::Round($drv.Free / 1GB, 2)
$userHome = $env:USERPROFILE
$workDir = Join-Path $userHome 'engram_b70_stage14d_work'
$venvPy = Join-Path $workDir '.venv_xpu\Scripts\python.exe'
$batPath = Join-Path $userHome 'Desktop\ArcHitecture-prod\START-HERE59.bat'
$batDir = Join-Path $userHome 'Desktop\ArcHitecture-prod'
$uvCandidates = @(
    (Join-Path $userHome 'AppData\Local\hermes\bin\uv.exe'),
    (Join-Path $userHome '.local\bin\uv.exe')
)
$uvExe = ''
foreach ($u in $uvCandidates) { if (Test-Path $u) { $uvExe = $u; break } }
if (-not $uvExe) {
    $w = (Get-Command uv -ErrorAction SilentlyContinue)
    if ($w) { $uvExe = $w.Source }
}
$gpus = @(Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name })
$listen8080 = @(Get-NetTCPConnection -LocalPort 8080 -State Listen).Count -gt 0
$fltmcOk = $false
fltmc > $null 2>&1
if ($LASTEXITCODE -eq 0) { $fltmcOk = $true }
$out = @{
    free_c_gb = $freeGb
    user_home = $userHome
    work_dir = $workDir
    venv_py = $venvPy
    venv_exists = (Test-Path $venvPy)
    uv_exe = $uvExe
    architec_bat = $batPath
    architec_dir = $batDir
    architec_bat_exists = (Test-Path $batPath)
    gpus = $gpus
    port_8080_listening = $listen8080
    fltmc_admin_ok = $fltmcOk
}
Write-Output ("PREFLIGHT_JSON=" + ($out | ConvertTo-Json -Compress))
'''
    res = run_b70_powershell(target, ps, timeout_sec=30.0)
    if res.returncode != 0:
        raise RuntimeError(
            f"Desktop B70 SSH preflight failed (rc={res.returncode}): "
            f"{redact_b70_text((res.stderr or res.stdout)[-400:], target.secret_tokens())}"
        )
    m = re.search(r"PREFLIGHT_JSON=(\{.*\})", res.stdout)
    if not m:
        raise RuntimeError(f"Missing PREFLIGHT_JSON from Desktop B70: {redact_b70_text(res.stdout[-300:], target.secret_tokens())}")
    info = json.loads(m.group(1))
    assert float(info["free_c_gb"]) >= 20.0, f"Desktop B70 C: free space too low: {info['free_c_gb']} GB < 20 GB"
    assert info["architec_bat_exists"], "Desktop B70 START-HERE59.bat not found!"
    if not target.architec_bat:
        target.architec_bat = str(info["architec_bat"])
    if not target.architec_dir:
        target.architec_dir = str(info["architec_dir"])
    return info


def ensure_b70_xpu_venv_and_stage_files(
    target: B70SshTarget,
    *,
    bundle_zip: Path,
    local_hf_dir: Path | None = None,
) -> dict[str, Any]:
    """Run Desktop B70 preflight while `:8080` remains online:
      1. Inspect free disk (>= 20 GB) and create `<USER_HOME>\\engram_b70_stage14d_work\\`.
      2. Verify or bootstrap isolated `.venv_xpu` with Intel XPU PyTorch + transformers>=4.51 + deps
         (touches 0 bytes inside `ArcHitecture-prod` or system Python).
      3. Stage `stage14d_colab_bundle.zip` and `Qwen3-1.7B` safetensors over fast LAN (`scp`).
    """
    t0 = time.perf_counter()
    info = inspect_b70_preflight(target)
    work_dir = str(info["work_dir"])
    venv_py = str(info["venv_py"])
    uv_exe = str(info.get("uv_exe", ""))

    # Step 1: Verify existing `.venv_xpu` or bootstrap a clean isolated Python 3.12 XPU venv
    ps_check_venv = f'''
$ProgressPreference = 'SilentlyContinue'
$workDir = '{work_dir}'
$venvDir = Join-Path $workDir '.venv_xpu'
$venvPy = Join-Path $venvDir 'Scripts\\python.exe'
New-Item -ItemType Directory -Force -Path $workDir | Out-Null
$ready = $false
if (Test-Path $venvPy) {{
    $probe = & $venvPy -c "import torch, transformers, safetensors, accelerate, huggingface_hub, numpy; assert hasattr(torch,'xpu') and torch.xpu.is_available(); p=torch.xpu.get_device_properties(0); print('XPU_OK|' + torch.__version__ + '|' + transformers.__version__ + '|' + torch.xpu.get_device_name(0) + '|' + str(round(p.total_memory/(1024**3),2)))" 2>&1
    if ($LASTEXITCODE -eq 0 -and ($probe -match 'XPU_OK\\|')) {{
        $ready = $true
        Write-Output ($probe | Select-String 'XPU_OK\\|' | Select-Object -First 1).Line
    }}
}}
Write-Output ("VENV_READY=" + $ready)
'''
    r_chk = run_b70_powershell(target, ps_check_venv, timeout_sec=60.0)
    venv_ready = "VENV_READY=True" in (r_chk.stdout or "")
    venv_bootstrapped = False
    xpu_probe_line = ""
    for ln in (r_chk.stdout or "").splitlines():
        if ln.startswith("XPU_OK|"):
            xpu_probe_line = ln.strip()
            break

    if not venv_ready:
        print("[B70 Preflight] Bootstrapping isolated `.venv_xpu` (Python 3.12 + Intel XPU PyTorch + transformers) on Desktop B70...", flush=True)
        ps_bootstrap = f'''
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'Stop'
$workDir = '{work_dir}'
$venvDir = Join-Path $workDir '.venv_xpu'
$venvPy = Join-Path $venvDir 'Scripts\\python.exe'
$uvExe = '{uv_exe}'
New-Item -ItemType Directory -Force -Path $workDir | Out-Null
if ($uvExe -and (Test-Path $uvExe)) {{
    if (-not (Test-Path $venvPy)) {{
        & $uvExe venv --python 3.12 "$venvDir"
        if ($LASTEXITCODE -ne 0) {{ throw "uv venv failed" }}
    }}
    & $uvExe pip install --python "$venvPy" torch --index-url https://download.pytorch.org/whl/xpu
    if ($LASTEXITCODE -ne 0) {{ throw "uv pip install torch xpu failed" }}
    & $uvExe pip install --python "$venvPy" "transformers>=4.51.0" safetensors accelerate huggingface_hub numpy
    if ($LASTEXITCODE -ne 0) {{ throw "uv pip install hf deps failed" }}
}} else {{
    if (-not (Test-Path $venvPy)) {{
        py -3.12 -m venv "$venvDir"
        if ($LASTEXITCODE -ne 0) {{ throw "py -3.12 -m venv failed" }}
    }}
    & $venvPy -m pip install --upgrade pip -q
    & $venvPy -m pip install -q torch --index-url https://download.pytorch.org/whl/xpu
    if ($LASTEXITCODE -ne 0) {{ throw "pip install torch xpu failed" }}
    & $venvPy -m pip install -q "transformers>=4.51.0" safetensors accelerate huggingface_hub numpy
    if ($LASTEXITCODE -ne 0) {{ throw "pip install hf deps failed" }}
}}
$probe = & $venvPy -c "import torch, transformers, safetensors, accelerate, huggingface_hub, numpy; assert hasattr(torch,'xpu') and torch.xpu.is_available(); p=torch.xpu.get_device_properties(0); print('XPU_OK|' + torch.__version__ + '|' + transformers.__version__ + '|' + torch.xpu.get_device_name(0) + '|' + str(round(p.total_memory/(1024**3),2)))"
if ($LASTEXITCODE -ne 0) {{ throw "XPU verification failed after install" }}
Write-Output $probe
'''
        r_bs = run_b70_powershell(target, ps_bootstrap, timeout_sec=900.0)
        if r_bs.returncode != 0 or "XPU_OK|" not in (r_bs.stdout or ""):
            raise RuntimeError(
                f"Failed to bootstrap Desktop B70 `.venv_xpu` (rc={r_bs.returncode}): "
                f"{redact_b70_text((r_bs.stderr or r_bs.stdout)[-800:], target.secret_tokens())}"
            )
        venv_bootstrapped = True
        for ln in (r_bs.stdout or "").splitlines():
            if ln.startswith("XPU_OK|"):
                xpu_probe_line = ln.strip()
                break

    parts = xpu_probe_line.split("|") if xpu_probe_line else []
    xpu_info = {
        "torch_version": parts[1] if len(parts) > 1 else "",
        "transformers_version": parts[2] if len(parts) > 2 else "",
        "xpu_device_name": parts[3] if len(parts) > 3 else "",
        "xpu_total_vram_gb": float(parts[4]) if len(parts) > 4 else 0.0,
    }
    assert xpu_info["xpu_total_vram_gb"] >= 28.0, f"Expected ~32 GB Arc Pro B70 XPU, got {xpu_info}"
    print(
        f"[B70 Preflight] Isolated `.venv_xpu` OK (bootstrapped={venv_bootstrapped}): "
        f"device={xpu_info['xpu_device_name']} ({xpu_info['xpu_total_vram_gb']} GB) | "
        f"torch={xpu_info['torch_version']} | transformers={xpu_info['transformers_version']}",
        flush=True,
    )

    # Step 2: Stage `stage14d_colab_bundle.zip` (skip if exact SHA-256 already present on B70)
    assert bundle_zip.is_file(), f"Missing local Stage-14D bundle ZIP: {bundle_zip}"
    local_bundle_sha = hashlib.sha256(bundle_zip.read_bytes()).hexdigest()
    remote_bundle = f"{work_dir}\\stage14d_colab_bundle.zip"
    ps_chk_bundle = (
        f"$p='{remote_bundle}'; "
        "if (Test-Path $p) { Write-Output ('SHA=' + (Get-FileHash $p -Algorithm SHA256).Hash.ToLower()) } else { Write-Output 'SHA=NONE' }"
    )
    r_bsha = run_b70_powershell(target, ps_chk_bundle, timeout_sec=30.0)
    bundle_transferred = False
    if f"SHA={local_bundle_sha}" not in (r_bsha.stdout or ""):
        print(f"[B70 Preflight] Transferring stage14d_colab_bundle.zip ({bundle_zip.stat().st_size / (1024**2):.2f} MB) over LAN...", flush=True)
        r_scp = scp_to_b70(target, bundle_zip, remote_bundle, timeout_sec=180.0)
        if r_scp.returncode != 0:
            raise RuntimeError(f"SCP bundle failed: {redact_b70_text(r_scp.stderr or r_scp.stdout, target.secret_tokens())}")
        bundle_transferred = True

    # Step 3: Stage Qwen3-1.7B HF snapshot over fast LAN if available locally
    remote_hf_dir = f"{work_dir}\\hf_source_qwen3_1_7b"
    hf_transferred = False
    hf_staged_ok = False
    if local_hf_dir is None:
        cand_hf = POC_ROOT / ".cache" / "hf_source_qwen3_1_7b"
        if cand_hf.is_dir():
            local_hf_dir = cand_hf
        else:
            hub_snaps = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-1.7B" / "snapshots"
            if hub_snaps.is_dir():
                snaps = sorted([p for p in hub_snaps.iterdir() if p.is_dir()])
                if snaps:
                    local_hf_dir = snaps[-1]

    if local_hf_dir is not None and local_hf_dir.is_dir():
        expected_sf = sorted(
            [(p.name, p.stat().st_size) for p in local_hf_dir.iterdir() if p.is_file() and (p.suffix in (".safetensors", ".json", ".jinja") or p.name == "tokenizer.json")]
        )
        ps_chk_hf = (
            f"$d='{remote_hf_dir}'; "
            "if (Test-Path (Join-Path $d 'model.safetensors.index.json')) { "
            "$sz=(Get-ChildItem $d -Filter '*.safetensors' | Measure-Object Length -Sum).Sum; "
            "Write-Output ('HF_SF_BYTES=' + [long]$sz) } else { Write-Output 'HF_SF_BYTES=0' }"
        )
        local_sf_bytes = sum(sz for nm, sz in expected_sf if nm.endswith(".safetensors"))
        r_hfchk = run_b70_powershell(target, ps_chk_hf, timeout_sec=30.0)
        m_hb = re.search(r"HF_SF_BYTES=(\d+)", r_hfchk.stdout or "")
        remote_sf_bytes = int(m_hb.group(1)) if m_hb else 0
        if local_sf_bytes > 0 and remote_sf_bytes == local_sf_bytes:
            hf_staged_ok = True
            print(f"[B70 Preflight] Qwen3-1.7B snapshot already staged on Desktop B70 ({remote_sf_bytes / (1024**3):.2f} GB).", flush=True)
        else:
            print(f"[B70 Preflight] Transferring Qwen3-1.7B snapshot ({local_sf_bytes / (1024**3):.2f} GB) over fast LAN...", flush=True)
            run_b70_powershell(target, f"New-Item -ItemType Directory -Force -Path '{remote_hf_dir}' | Out-Null", timeout_sec=20.0)
            # Copy files explicitly (avoids symlink issues from HF hub snapshots)
            for fname, _sz in expected_sf:
                src_f = (local_hf_dir / fname).resolve()
                r_sf = scp_to_b70(target, src_f, f"{remote_hf_dir}\\{fname}", timeout_sec=600.0)
                if r_sf.returncode != 0:
                    raise RuntimeError(
                        f"SCP HF file {fname} failed: {redact_b70_text(r_sf.stderr or r_sf.stdout, target.secret_tokens())}"
                    )
            hf_transferred = True
            hf_staged_ok = True
            print(f"[B70 Preflight] Qwen3-1.7B snapshot transferred over LAN in {time.perf_counter() - t0:.1f}s.", flush=True)

    return {
        "preflight_elapsed_s": round(time.perf_counter() - t0, 2),
        "free_c_gb": float(info["free_c_gb"]),
        "work_dir": work_dir,
        "venv_py": venv_py,
        "remote_bundle": remote_bundle,
        "remote_hf_dir": remote_hf_dir if hf_staged_ok else "",
        "architec_bat": str(info["architec_bat"]),
        "architec_dir": str(info["architec_dir"]),
        "venv_bootstrapped": venv_bootstrapped,
        "bundle_transferred": bundle_transferred,
        "hf_transferred": hf_transferred,
        "hf_staged_ok": hf_staged_ok,
        "xpu_info": xpu_info,
        "port_8080_listening_before": bool(info["port_8080_listening"]),
    }


def pause_b70_port8080(target: B70SshTarget, *, venv_py: str) -> dict[str, Any]:
    """Gracefully stop ONLY the Desktop `:8080` ArcHitecture inference engine tree so all 32 GB GDDR6 is free.
    Never kills `cockpit.agent` or touches any file inside `ArcHitecture-prod`.
    """
    t0 = time.perf_counter()
    ps_stop = f'''
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'SilentlyContinue'
$procs = Get-CimInstance Win32_Process
$killed = @()
foreach ($p in $procs) {{
    $cmd = if ($p.CommandLine) {{ $p.CommandLine }} else {{ '' }}
    $nm = if ($p.Name) {{ $p.Name.ToLower() }} else {{ '' }}
    if ($cmd -match 'cockpit\\.agent') {{ continue }}
    $match = (
        ($nm -eq 'cmd.exe' -and ($cmd -imatch 'START-HERE|RUN-ENGINE-OVERRIDE')) -or
        ($nm -match 'python' -and ($cmd -imatch 'own\\\\serve\\\\server\\.py|launch_override\\.py')) -or
        ($nm -in @('architec.exe','architec-q4.exe','architec-ds4.exe','architec-m5.exe','architec-mg.exe','architec-vision.exe','architec-ds4-vision.exe','strata.exe','strata-vision.exe'))
    )
    if ($match) {{
        taskkill /F /T /PID $p.ProcessId 2>&1 | Out-Null
        $killed += ("PID=" + $p.ProcessId + ":" + $p.Name)
    }}
}}
Start-Sleep -Seconds 3
$still8080 = @(Get-NetTCPConnection -LocalPort 8080 -State Listen).Count
$xpuCheck = & '{venv_py}' -c "import torch; p=torch.xpu.get_device_properties(0); print('XPU_FREE_CHECK=' + torch.xpu.get_device_name(0) + '|' + str(round(p.total_memory/(1024**3),2)))" 2>&1
Write-Output ("KILLED_COUNT=" + $killed.Count)
Write-Output ("STILL_8080=" + $still8080)
Write-Output ($xpuCheck | Out-String)
'''
    res = run_b70_powershell(target, ps_stop, timeout_sec=60.0)
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to pause Desktop :8080: {redact_b70_text((res.stderr or res.stdout)[-400:], target.secret_tokens())}"
        )
    m_st = re.search(r"STILL_8080=(\d+)", res.stdout or "")
    still = int(m_st.group(1)) if m_st else -1
    m_xpu = re.search(r"XPU_FREE_CHECK=([^|\r\n]+)\|([0-9.]+)", res.stdout or "")
    xpu_name = m_xpu.group(1).strip() if m_xpu else ""
    xpu_gb = float(m_xpu.group(2)) if m_xpu else 0.0
    assert still == 0, f"Desktop :8080 is still listening after pause ({still})"
    assert xpu_gb >= 28.0, f"Desktop B70 XPU total memory check failed: {xpu_name} ({xpu_gb} GB)"
    return {
        "paused_ok": True,
        "pause_elapsed_s": round(time.perf_counter() - t0, 2),
        "xpu_device_name": xpu_name,
        "xpu_total_memory_gb": xpu_gb,
    }


def restore_b70_port8080(
    target: B70SshTarget,
    *,
    architec_bat: str | None = None,
    architec_dir: str | None = None,
    timeout_sec: float = 240.0,
) -> dict[str, Any]:
    """Re-launch `START-HERE59.bat` on Desktop B70 detached from SSH and poll `http://127.0.0.1:8080/health` until HTTP 200 OK."""
    t0 = time.perf_counter()
    bat = architec_bat or target.architec_bat
    cwd = architec_dir or target.architec_dir
    if not bat:
        info = inspect_b70_preflight(target)
        bat = str(info["architec_bat"])
        cwd = str(info["architec_dir"])
    if not cwd:
        cwd = str(Path(bat).parent)

    # Check if already healthy first
    ok_pre, code_pre, body_pre = check_b70_port8080_health(target, via_ssh_localhost=True)
    if ok_pre:
        return {
            "restored_ok": True,
            "already_online": True,
            "http_status": code_pre,
            "health_body": body_pre,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "launch_method": "already_running",
        }

    # Detached launch via Win32_Process Create (survives SSH disconnect!) with one-shot schtasks fallback
    ps_launch = f'''
$ProgressPreference = 'SilentlyContinue'
$bat = '{bat}'
$cwd = '{cwd}'
if (-not (Test-Path $bat)) {{ throw "Missing START-HERE59.bat" }}
$cmdLine = 'cmd.exe /c "' + $bat + '"'
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = $cmdLine; CurrentDirectory = $cwd }}
Write-Output ("CIM_RETURN_VALUE=" + $res.ReturnValue + " PID=" + $res.ProcessId)
if ($res.ReturnValue -ne 0) {{
    $tn = 'EK_Restore_Port8080_OneShot'
    schtasks /Delete /TN $tn /F 2>$null | Out-Null
    schtasks /Create /TN $tn /TR $cmdLine /SC ONCE /ST 00:00 /RL HIGHEST /F | Out-Null
    schtasks /Run /TN $tn | Out-Null
    Start-Sleep -Seconds 2
    schtasks /Delete /TN $tn /F 2>$null | Out-Null
    Write-Output "LAUNCH_METHOD=schtasks_fallback"
}} else {{
    Write-Output "LAUNCH_METHOD=win32_process_create"
}}
'''
    r_launch = run_b70_powershell(target, ps_launch, timeout_sec=45.0)
    if r_launch.returncode != 0:
        raise RuntimeError(
            f"Failed to launch START-HERE59.bat detached: "
            f"{redact_b70_text((r_launch.stderr or r_launch.stdout)[-400:], target.secret_tokens())}"
        )
    method = "schtasks_fallback" if "LAUNCH_METHOD=schtasks_fallback" in (r_launch.stdout or "") else "win32_process_create"
    print(f"[B70 Restore :8080] Launched START-HERE59.bat detached via {method}; polling http://127.0.0.1:8080/health (timeout {timeout_sec:.0f}s)...", flush=True)

    last_code = 0
    last_body = ""
    while (time.perf_counter() - t0) < float(timeout_sec):
        time.sleep(5.0)
        ok, code, body = check_b70_port8080_health(target, via_ssh_localhost=True)
        last_code, last_body = code, body
        if ok:
            el = round(time.perf_counter() - t0, 2)
            print(f"[B70 Restore :8080] HTTP 200 OK confirmed in {el:.1f}s ({body[:100]})!", flush=True)
            return {
                "restored_ok": True,
                "already_online": False,
                "http_status": code,
                "health_body": body,
                "elapsed_s": el,
                "launch_method": method,
            }

    raise RuntimeError(
        f"Desktop :8080/health did not reach HTTP 200 OK within {timeout_sec:.0f}s "
        f"(last_status={last_code}, body={last_body[:120]})"
    )


def launch_b70_detached_worker(
    target: B70SshTarget,
    *,
    work_dir: str,
    venv_py: str,
    script_content: str,
) -> dict[str, Any]:
    """Upload `_run_b70_xpu_stage14d.py` and launch it completely detached from SSH on Desktop B70."""
    remote_script = f"{work_dir}\\_run_b70_xpu_stage14d.py"
    remote_log = f"{work_dir}\\b70_train.log"
    remote_progress = f"{work_dir}\\b70_progress.json"
    remote_wrapper = f"{work_dir}\\_launch_b70_worker.cmd"

    # Write script locally to a temp file inside poc/.cache and SCP it cleanly
    tmp_dir = POC_ROOT / ".cache" / "stage14d_colab_out" / "_tmp_b70_upload"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    local_script = tmp_dir / "_run_b70_xpu_stage14d.py"
    local_script.write_text(script_content, encoding="utf-8")
    try:
        r_up = scp_to_b70(target, local_script, remote_script, timeout_sec=60.0)
        if r_up.returncode != 0:
            raise RuntimeError(f"SCP worker script failed: {redact_b70_text(r_up.stderr or r_up.stdout, target.secret_tokens())}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Create tiny .cmd launcher that redirects stdout+stderr to b70_train.log and launch detached via Win32_Process Create
    ps_start = f'''
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'Stop'
$workDir = '{work_dir}'
$venvPy = '{venv_py}'
$script = '{remote_script}'
$logFile = '{remote_log}'
$progFile = '{remote_progress}'
$wrapper = '{remote_wrapper}'
if (Test-Path $progFile) {{ Remove-Item -Force $progFile -ErrorAction SilentlyContinue }}
if (Test-Path $logFile) {{ Remove-Item -Force $logFile -ErrorAction SilentlyContinue }}
$cmdBody = @(
    '@echo off',
    'set PYTHONUTF8=1',
    'set PYTHONIOENCODING=utf-8',
    'set PYTHONUNBUFFERED=1',
    ('"' + $venvPy + '" -u "' + $script + '" > "' + $logFile + '" 2>&1')
) -join "`r`n"
[System.IO.File]::WriteAllText($wrapper, $cmdBody, [System.Text.Encoding]::ASCII)
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{{ CommandLine = ('cmd.exe /c "' + $wrapper + '"'); CurrentDirectory = $workDir }}
if ($res.ReturnValue -ne 0) {{ throw ("Win32_Process Create failed with rc=" + $res.ReturnValue) }}
Start-Sleep -Seconds 2
$pyProc = Get-CimInstance Win32_Process | Where-Object {{ $_.CommandLine -match '_run_b70_xpu_stage14d\\.py' }} | Select-Object -First 1
$pyPid = if ($pyProc) {{ $pyProc.ProcessId }} else {{ 0 }}
Write-Output ("LAUNCHED_WRAPPER_PID=" + $res.ProcessId + " WORKER_PID=" + $pyPid)
'''
    r_st = run_b70_powershell(target, ps_start, timeout_sec=45.0)
    if r_st.returncode != 0 or "LAUNCHED_WRAPPER_PID=" not in (r_st.stdout or ""):
        raise RuntimeError(
            f"Failed to launch detached B70 worker: {redact_b70_text((r_st.stderr or r_st.stdout)[-400:], target.secret_tokens())}"
        )
    m_p = re.search(r"LAUNCHED_WRAPPER_PID=(\d+)\s+WORKER_PID=(\d+)", r_st.stdout or "")
    return {
        "wrapper_pid": int(m_p.group(1)) if m_p else 0,
        "worker_pid": int(m_p.group(2)) if m_p else 0,
        "remote_script": remote_script,
        "remote_log": remote_log,
        "remote_progress": remote_progress,
    }


def poll_b70_worker_status(target: B70SshTarget, *, work_dir: str, tail_lines: int = 12) -> dict[str, Any]:
    """Inspect remote `b70_progress.json`, worker process liveness, and recent `b70_train.log` lines."""
    ps_poll = f'''
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'SilentlyContinue'
$workDir = '{work_dir}'
$progFile = Join-Path $workDir 'b70_progress.json'
$logFile = Join-Path $workDir 'b70_train.log'
$alive = @(Get-CimInstance Win32_Process | Where-Object {{ $_.CommandLine -match '_run_b70_xpu_stage14d\\.py' }}).Count -gt 0
$progRaw = if (Test-Path $progFile) {{ Get-Content $progFile -Raw -Encoding UTF8 }} else {{ '{{}}' }}
$tail = if (Test-Path $logFile) {{ @(Get-Content $logFile -Tail {int(tail_lines)} -Encoding UTF8) }} else {{ @() }}
$doneFlag = $false
if (Test-Path $logFile) {{
    $doneHit = Select-String -Path $logFile -Pattern 'STAGE14D_DONE=1 PLAN=ek116b_v2' -Quiet
    if ($doneHit) {{ $doneFlag = $true }}
}}
$res = @{{
    alive = $alive
    done_marker = $doneFlag
    progress = ($progRaw | ConvertFrom-Json)
    log_tail = $tail
}}
Write-Output ("POLL_JSON=" + ($res | ConvertTo-Json -Depth 6 -Compress))
'''
    r = run_b70_powershell(target, ps_poll, timeout_sec=30.0)
    if r.returncode != 0:
        return {"ssh_error": redact_b70_text((r.stderr or r.stdout)[-240:], target.secret_tokens()), "alive": True}
    m = re.search(r"POLL_JSON=(\{.*\})", r.stdout or "")
    if not m:
        return {"ssh_error": "missing_poll_json", "alive": True}
    return json.loads(m.group(1))


def stop_b70_worker_and_cleanup_temp(
    target: B70SshTarget,
    *,
    work_dir: str,
    keep_venv: bool = True,
    keep_hf_cache: bool = True,
) -> dict[str, Any]:
    """Terminate `_run_b70_xpu_stage14d.py` (if running) and clean temporary Stage-14D build artifacts
    while keeping `.venv_xpu` reusable for Stage-15.
    """
    ps_clean = f'''
$ProgressPreference = 'SilentlyContinue'
$ErrorActionPreference = 'SilentlyContinue'
$workDir = '{work_dir}'
$procs = Get-CimInstance Win32_Process | Where-Object {{ $_.CommandLine -match '_run_b70_xpu_stage14d\\.py|_launch_b70_worker\\.cmd' }}
$stopped = 0
foreach ($p in $procs) {{
    taskkill /F /T /PID $p.ProcessId 2>&1 | Out-Null
    $stopped++
}}
Start-Sleep -Seconds 2
$toRemove = @(
    (Join-Path $workDir 'stage14d_work'),
    (Join-Path $workDir 'staging_out'),
    (Join-Path $workDir '_run_b70_xpu_stage14d.py'),
    (Join-Path $workDir '_launch_b70_worker.cmd')
)
foreach ($p in $toRemove) {{
    if (Test-Path $p) {{ Remove-Item -Recurse -Force $p -ErrorAction SilentlyContinue }}
}}
Write-Output ("STOPPED_PROCS=" + $stopped + " VENV_KEPT=" + (Test-Path (Join-Path $workDir '.venv_xpu')))
'''
    r = run_b70_powershell(target, ps_clean, timeout_sec=45.0)
    return {
        "rc": r.returncode,
        "summary": redact_b70_text((r.stdout or "").strip()[:240], target.secret_tokens()),
        "keep_venv": keep_venv,
        "keep_hf_cache": keep_hf_cache,
    }


def pull_b70_staging_outputs(
    target: B70SshTarget,
    *,
    remote_out_dir: str,
    local_staging_dir: Path,
    file_names: Sequence[str],
) -> dict[str, Any]:
    """Pull verified Stage-14D artifacts from Desktop B70 over fast LAN into `_staging_b70/`."""
    t0 = time.perf_counter()
    local_staging_dir.mkdir(parents=True, exist_ok=True)
    pulled: list[str] = []
    for fn in file_names:
        dst = local_staging_dir / fn
        r = scp_from_b70(target, f"{remote_out_dir}\\{fn}", dst, timeout_sec=600.0)
        if r.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
            raise RuntimeError(
                f"Failed to pull {fn} from Desktop B70: "
                f"{redact_b70_text((r.stderr or r.stdout)[-300:], target.secret_tokens())}"
            )
        pulled.append(fn)
    return {
        "pulled_files": pulled,
        "pull_elapsed_s": round(time.perf_counter() - t0, 2),
        "staging_dir": str(local_staging_dir),
    }


def promote_staging_dir_atomically(
    *,
    staging_dir: Path,
    final_out_dir: Path,
    file_names: Sequence[str],
) -> dict[str, Any]:
    """Atomically promote verified files from `_staging_colab/` or `_staging_b70/` into `final_out_dir`."""
    final_out_dir.mkdir(parents=True, exist_ok=True)
    promoted: list[str] = []
    for fn in file_names:
        src = staging_dir / fn
        assert src.is_file(), f"Missing staged file for promotion: {src}"
        tmp_dst = final_out_dir / f".{fn}.promoting"
        dst = final_out_dir / fn
        shutil.copyfile(src, tmp_dst)
        os.replace(tmp_dst, dst)
        promoted.append(fn)
    return {"promoted_files": promoted, "final_out_dir": str(final_out_dir)}
