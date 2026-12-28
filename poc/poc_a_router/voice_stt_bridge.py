"""Stage-19 Track 19-2a: Warm Low-Latency Local STT Bridge (`WarmLocalSttWorker`).

Provides 0%-3D-GPU local speech-to-text with zero mandatory extra pip installs:
  - Tier-1 (Optional OpenVINO Whisper): Auto-detects locally cached OpenVINO `WhisperPipeline`
    under `poc/.cache/ov_whisper/` (or configured directory) on `CPU` / `NPU`.
  - Tier-2 (Guaranteed OS-Native Zero-Download Baseline): Persistent warm Windows 11
    `.NET System.Speech.Recognition.SpeechRecognitionEngine` stdio JSONL worker
    (`CREATE_NO_WINDOW`, `en-US` and `ja-JP` dictation grammars loaded once at startup,
    raw-Deflate `Z:` base64 WAV wire transfer, automatic silence-margin normalization,
    CJK spacing cleanup, `scrub_pii_text`, and deterministic owned-PID shutdown in `close()`).
"""

from __future__ import annotations

import atexit
import base64
import json
from pathlib import Path
import re
import subprocess
import threading
import time
import zlib
from typing import Any

from poc_a_router.setup_doctor import scrub_pii_text
from poc_a_router.voice_audio_vad import normalize_wav_to_16k_mono

POC_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OV_WHISPER_DIR = POC_ROOT / ".cache" / "ov_whisper"

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_CJK_INTER_SPACE_RE = re.compile(
    r"(?<=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff、。！？「」『』（）【】])\s+(?=[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff、。！？「」『』（）【】：:!])"
)


def clean_stt_transcript(text: str) -> str:
    """Collapse spurious inter-CJK whitespace and scrub PII from recognized transcripts."""
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if s and _CJK_RE.search(s):
        s = _CJK_INTER_SPACE_RE.sub("", s)
    return scrub_pii_text(s)


def _has_local_ov_whisper_model(model_dir: Path | None) -> bool:
    if model_dir is None or not model_dir.is_dir():
        return False
    return (
        (model_dir / "openvino_encoder_model.xml").is_file()
        or (model_dir / "openvino_model.xml").is_file()
    )


_WIN_STT_WORKER_PS1 = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Speech

$script:Engines = @{}
$availCultures = New-Object System.Collections.ArrayList

foreach ($ri in [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers()) {
    $tag = $ri.Culture.Name
    $key = $tag.ToLowerInvariant()
    if (-not $script:Engines.ContainsKey($key)) {
        try {
            $eng = [System.Speech.Recognition.SpeechRecognitionEngine]::new($ri)
            $eng.LoadGrammar([System.Speech.Recognition.DictationGrammar]::new())
            $script:Engines[$key] = $eng
            [void]$availCultures.Add($tag)
        } catch {}
    }
}

function Select-SttEngine {
    param([string]$Requested)
    $r = if ($Requested) { $Requested.Trim().ToLowerInvariant() } else { 'auto' }
    if ($r -eq 'ja' -or $r -eq 'ja-jp') {
        if ($script:Engines.ContainsKey('ja-jp')) { return @('ja-JP', $script:Engines['ja-jp']) }
    }
    if ($r -eq 'en' -or $r -eq 'en-us') {
        if ($script:Engines.ContainsKey('en-us')) { return @('en-US', $script:Engines['en-us']) }
    }
    if ($r -eq 'auto') {
        if ($script:Engines.ContainsKey('en-us')) { return @('en-US', $script:Engines['en-us']) }
        if ($script:Engines.ContainsKey('ja-jp')) { return @('ja-JP', $script:Engines['ja-jp']) }
    }
    foreach ($k in $script:Engines.Keys) {
        return @($k, $script:Engines[$k])
    }
    throw 'No System.Speech.Recognition engines installed'
}

function Run-Recognize {
    param($Engine, [byte[]]$WavBytes)
    $ms = [System.IO.MemoryStream]::new($WavBytes)
    $parts = New-Object System.Collections.ArrayList
    $confs = New-Object System.Collections.ArrayList
    try {
        $Engine.SetInputToWaveStream($ms)
        while ($true) {
            try {
                $rr = $Engine.Recognize()
                if ($null -eq $rr) { break }
                if ($rr.Text) {
                    [void]$parts.Add($rr.Text)
                    [void]$confs.Add([double]$rr.Confidence)
                }
            } catch {
                break
            }
        }
    } finally {
        try { $Engine.SetInputToNull() } catch {}
        $ms.Dispose()
    }
    $avgConf = 0.0
    if ($confs.Count -gt 0) {
        $sum = 0.0
        foreach ($c in $confs) { $sum += $c }
        $avgConf = [Math]::Round($sum / $confs.Count, 4)
    }
    return @{ text = ($parts -join ' '); confidence = $avgConf }
}

$readyMsg = @{ ready = $true; worker_pid = $PID; languages = @($availCultures) } | ConvertTo-Json -Compress
[Console]::Out.WriteLine($readyMsg)
[Console]::Out.Flush()

while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line) { break }
    if ($line.Length -eq 0) { continue }
    if ($line -eq 'QUIT') { break }
    $reqId = 0
    try {
        $tab1 = $line.IndexOf([char]9)
        $tab2 = if ($tab1 -ge 0) { $line.IndexOf([char]9, $tab1 + 1) } else { -1 }
        if ($tab1 -lt 0 -or $tab2 -lt 0) { throw 'Malformed STT wire frame' }
        $reqId = [int]$line.Substring(0, $tab1)
        $langReq = $line.Substring($tab1 + 1, $tab2 - $tab1 - 1)
        $payloadStr = $line.Substring($tab2 + 1)
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        if ($payloadStr.StartsWith('Z:')) {
            $compBytes = [System.Convert]::FromBase64String($payloadStr.Substring(2))
            $inMs = [System.IO.MemoryStream]::new($compBytes)
            $outMs = [System.IO.MemoryStream]::new()
            try {
                $ds = [System.IO.Compression.DeflateStream]::new($inMs, [System.IO.Compression.CompressionMode]::Decompress)
                try { $ds.CopyTo($outMs) } finally { $ds.Dispose() }
                $wavBytes = $outMs.ToArray()
            } finally {
                $inMs.Dispose()
                $outMs.Dispose()
            }
        } else {
            $wavBytes = [System.Convert]::FromBase64String($payloadStr)
        }

        $sel = Select-SttEngine $langReq
        $usedLang = $sel[0]
        $eng = $sel[1]
        $rec = Run-Recognize $eng $wavBytes

        # In auto mode, if primary en-US produced empty or very low confidence and ja-JP is available, probe ja-JP
        if (($langReq -eq 'auto') -and $script:Engines.ContainsKey('ja-jp') -and ($usedLang -ne 'ja-JP')) {
            if (([string]::IsNullOrWhiteSpace($rec.text)) -or ([double]$rec.confidence -lt 0.25)) {
                $recJa = Run-Recognize $script:Engines['ja-jp'] $wavBytes
                if ((-not [string]::IsNullOrWhiteSpace($recJa.text)) -and ([double]$recJa.confidence -gt [double]$rec.confidence)) {
                    $rec = $recJa
                    $usedLang = 'ja-JP'
                }
            }
        }
        $sw.Stop()
        $resp = @{
            id = $reqId
            ok = $true
            lang_used = $usedLang
            text = $rec.text
            confidence = $rec.confidence
            stt_ms = [Math]::Round($sw.Elapsed.TotalMilliseconds, 2)
        }
        [Console]::Out.WriteLine(($resp | ConvertTo-Json -Compress))
        [Console]::Out.Flush()
    } catch {
        $errResp = @{
            id = $reqId
            ok = $false
            error = $_.Exception.Message
            text = ''
            confidence = 0.0
        }
        [Console]::Out.WriteLine(($errResp | ConvertTo-Json -Compress))
        [Console]::Out.Flush()
    }
}

foreach ($eng in $script:Engines.Values) {
    try { $eng.Dispose() } catch {}
}
"""


class WarmLocalSttWorker:
    """Persistent warm local STT worker (OpenVINO Whisper Tier-1 optional + Win11 SAPI Tier-2)."""

    def __init__(
        self,
        *,
        ov_whisper_dir: Path | None = DEFAULT_OV_WHISPER_DIR,
        ov_device: str = "CPU",
        startup_timeout_sec: float = 20.0,
    ) -> None:
        self._ov_whisper_dir = Path(ov_whisper_dir) if ov_whisper_dir is not None else None
        self._ov_device = str(ov_device or "CPU").strip().upper()
        self._startup_timeout_sec = float(startup_timeout_sec)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._worker_pid: int | None = None
        self._available_languages: list[str] = []
        self._ov_pipeline: Any | None = None
        self._backend_name: str = self._probe_initial_backend()
        self._req_seq: int = 0
        self._closed: bool = False
        atexit.register(self.close)

    def _probe_initial_backend(self) -> str:
        if _has_local_ov_whisper_model(self._ov_whisper_dir):
            try:
                import openvino_genai  # type: ignore[import-untyped]

                if hasattr(openvino_genai, "WhisperPipeline"):
                    return f"openvino_whisper:{self._ov_device}"
            except Exception:
                pass
        return "win_speech_recognition"

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def worker_pid(self) -> int | None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return int(self._proc.pid)
            return None

    @property
    def available_languages(self) -> list[str]:
        with self._lock:
            if self._available_languages:
                return list(self._available_languages)
        if self._backend_name.startswith("openvino_whisper"):
            return ["en-US", "ja-JP"]
        return ["en-US", "ja-JP"]

    def _ensure_ov_whisper_locked(self) -> Any | None:
        if not self._backend_name.startswith("openvino_whisper"):
            return None
        if self._ov_pipeline is not None:
            return self._ov_pipeline
        if not _has_local_ov_whisper_model(self._ov_whisper_dir):
            self._backend_name = "win_speech_recognition"
            return None
        try:
            import openvino_genai  # type: ignore[import-untyped]

            self._ov_pipeline = openvino_genai.WhisperPipeline(str(self._ov_whisper_dir), self._ov_device)
            self._available_languages = ["en-US", "ja-JP"]
            return self._ov_pipeline
        except Exception:
            self._backend_name = "win_speech_recognition"
            self._ov_pipeline = None
            return None

    def _ensure_sapi_worker_locked(self) -> subprocess.Popen[str]:
        if self._closed:
            raise RuntimeError("WarmLocalSttWorker is already closed")
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        enc_cmd = base64.b64encode(_WIN_STT_WORKER_PS1.encode("utf-16-le")).decode("ascii")
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-EncodedCommand",
                enc_cmd,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=flags,
        )
        assert proc.stdout is not None and proc.stdin is not None
        ready_line = proc.stdout.readline()
        if not ready_line:
            err_txt = (proc.stderr.read() if proc.stderr else "")[:400]
            try:
                proc.kill()
            except Exception:
                pass
            raise RuntimeError(f"Windows STT worker failed to start: {err_txt}")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            try:
                proc.kill()
            except Exception:
                pass
            raise RuntimeError(f"Unexpected Windows STT ready banner: {ready}")

        self._proc = proc
        self._worker_pid = int(proc.pid)
        self._available_languages = [str(x) for x in (ready.get("languages") or [])]
        return proc

    def warmup(self) -> dict[str, Any]:
        """Ensure the active STT backend is warm and return available language list."""
        with self._lock:
            if self._backend_name.startswith("openvino_whisper"):
                pipe = self._ensure_ov_whisper_locked()
                if pipe is not None:
                    return {
                        "backend": self._backend_name,
                        "languages": list(self._available_languages),
                        "worker_pid": None,
                    }
            self._ensure_sapi_worker_locked()
            return {
                "backend": self._backend_name,
                "languages": list(self._available_languages),
                "worker_pid": self._worker_pid,
            }

    def transcribe_wav(self, wav_bytes: bytes, *, lang: str = "auto") -> dict[str, Any]:
        """Transcribe an in-memory PCM WAV buffer via OpenVINO Whisper (Tier-1) or warm Win11 STT (Tier-2)."""
        lang_norm = str(lang or "auto").strip().lower()
        if lang_norm not in ("auto", "en", "en-us", "ja", "ja-jp"):
            raise ValueError(f"Unsupported stt lang {lang!r}; use 'auto', 'en', or 'ja'")

        # Normalize to 16 kHz mono PCM16 + ensure leading/trailing silence margins for accurate endpointing
        norm_wav, mono_i16, _sr = normalize_wav_to_16k_mono(
            wav_bytes,
            target_rate=16000,
            pad_lead_ms=250,
            pad_trail_ms=330,
        )

        t0 = time.perf_counter()
        with self._lock:
            if self._closed:
                raise RuntimeError("WarmLocalSttWorker is already closed")

            # Tier-1: Optional local OpenVINO WhisperPipeline
            if self._backend_name.startswith("openvino_whisper"):
                was_cold = self._ov_pipeline is None
                pipe = self._ensure_ov_whisper_locked()
                if pipe is not None:
                    t_stt = time.perf_counter()
                    pcm_f32 = (mono_i16.astype("float32") / 32768.0).tolist()
                    kw: dict[str, Any] = {}
                    if lang_norm in ("ja", "ja-jp"):
                        kw["language"] = "<|ja|>"
                    elif lang_norm in ("en", "en-us"):
                        kw["language"] = "<|en|>"
                    out = pipe.generate(pcm_f32, **kw)
                    raw_txt = str(getattr(out, "texts", [out])[0] if hasattr(out, "texts") else out)
                    stt_ms = round((time.perf_counter() - t_stt) * 1000.0, 2)
                    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    used_lang = "ja-JP" if lang_norm in ("ja", "ja-jp") else ("en-US" if lang_norm in ("en", "en-us") else "auto")
                    return {
                        "text": clean_stt_transcript(raw_txt),
                        "lang_used": used_lang,
                        "confidence": 0.9 if raw_txt.strip() else 0.0,
                        "stt_ms": stt_ms,
                        "wall_ms": wall_ms,
                        "backend": self._backend_name,
                        "cold_start": was_cold,
                        "worker_pid": None,
                    }

            # Tier-2: Persistent warm Windows 11 System.Speech.Recognition stdio JSONL worker
            was_cold = self._proc is None or self._proc.poll() is not None
            proc = self._ensure_sapi_worker_locked()
            assert proc.stdin is not None and proc.stdout is not None

            if len(norm_wav) >= 16384:
                comp = zlib.compressobj(level=1, method=zlib.DEFLATED, wbits=-15)
                wire_payload = "Z:" + base64.b64encode(comp.compress(norm_wav) + comp.flush()).decode("ascii")
            else:
                wire_payload = base64.b64encode(norm_wav).decode("ascii")

            self._req_seq += 1
            req_id = self._req_seq
            proc.stdin.write(f"{req_id}\t{lang_norm}\t{wire_payload}\n")
            proc.stdin.flush()
            raw_resp = proc.stdout.readline()
            if not raw_resp:
                raise RuntimeError("Windows STT worker terminated unexpectedly")
            data = json.loads(raw_resp)
            if not data.get("ok"):
                raise RuntimeError(f"Windows STT error: {data.get('error')}")

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "text": clean_stt_transcript(str(data.get("text") or "")),
            "lang_used": str(data.get("lang_used") or lang_norm),
            "confidence": float(data.get("confidence") or 0.0),
            "stt_ms": float(data.get("stt_ms") or wall_ms),
            "wall_ms": wall_ms,
            "backend": self._backend_name,
            "cold_start": was_cold,
            "worker_pid": self._worker_pid,
        }

    def close(self) -> None:
        """Deterministically shut down ONLY this owned STT worker PID (0 orphan powershell.exe)."""
        with self._lock:
            self._closed = True
            proc = self._proc
            self._proc = None
            self._worker_pid = None
            self._ov_pipeline = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                except Exception:
                    pass
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        finally:
            for st in (proc.stdin, proc.stdout, proc.stderr):
                if st is not None:
                    try:
                        st.close()
                    except Exception:
                        pass
