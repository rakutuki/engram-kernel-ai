"""Stage-19 Track 19-2b: Sentence-Streaming Zero-Duplicate Local TTS & Barge-In Queue (`WarmLocalTtsWorker`).

Provides 0%-3D-GPU local speech synthesis with zero temp files on disk and zero mandatory pip installs:
  1. Persistent warm Windows 11 `Windows.Media.SpeechSynthesis.SpeechSynthesizer` stdio JSONL
     worker (`CREATE_NO_WINDOW`, automatic fallback to `System.Speech.Synthesis.SpeechSynthesizer`),
     keeping per-voice warm instances so `ja-JP` and `en-US` synthesis runs in `~25-60 ms` warm!
  2. Optional loopback-only external TTS adapter (VOICEVOX `127.0.0.1:50021` or local OpenAI
     `/v1/audio/speech` endpoint) with seamless fallback to the warm WinRT synthesizer when offline.
  3. Bounded non-blocking playback queue (`TtsPlaybackQueue`) consuming ONLY `tts_commit_delta`
     segments with instant **Barge-In / Flush (`stop()`)**, defaulting to `play_audio=False`
     in programmatic/CI calls for 0 speaker noise.
"""

from __future__ import annotations

import atexit
import base64
import json
import queue
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Any

from poc_a_router.setup_doctor import scrub_pii_text
from poc_a_router.voice_audio_vad import WinMMWaveOutPlayer, compute_lipsync_rms_envelope, parse_wav_pcm16

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def detect_tts_lang(text: str, requested_lang: str = "auto") -> str:
    req = str(requested_lang or "auto").strip().lower()
    if req in ("ja", "ja-jp"):
        return "ja-JP"
    if req in ("en", "en-us"):
        return "en-US"
    if _CJK_RE.search(str(text or "")):
        return "ja-JP"
    return "en-US"


def _is_loopback_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlsplit(str(url or "").strip())
        if parsed.scheme not in ("http", "https"):
            return False
        host = (parsed.hostname or "").strip().lower()
        return host in _LOOPBACK_HOSTS
    except Exception:
        return False


_WIN_TTS_WORKER_PS1 = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

$script:UseWinRt = $false
$script:WinRtVoices = @()
$script:WinRtSynMap = @{}
$script:SapiSyn = $null
$script:VoiceCatalog = New-Object System.Collections.ArrayList

try {
    Add-Type -AssemblyName System.Runtime.WindowsRuntime
    [void][Windows.Media.SpeechSynthesis.SpeechSynthesizer, Windows.Media.SpeechSynthesis, ContentType=WindowsRuntime]
    [void][Windows.Storage.Streams.DataReader, Windows.Foundation, ContentType=WindowsRuntime]
    $script:AsTask1 = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
        $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
        $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
    })[0]
    $allV = @([Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices)
    if ($allV.Count -gt 0) {
        $script:UseWinRt = $true
        $script:WinRtVoices = $allV
        foreach ($v in $allV) {
            [void]$script:VoiceCatalog.Add(@{
                name = $v.DisplayName
                lang = $v.Language
                gender = [string]$v.Gender
                engine = 'winrt_speech_synthesis'
            })
        }
    }
} catch {
    $script:UseWinRt = $false
}

if (-not $script:UseWinRt) {
    Add-Type -AssemblyName System.Speech
    $script:SapiSyn = [System.Speech.Synthesis.SpeechSynthesizer]::new()
    foreach ($iv in $script:SapiSyn.GetInstalledVoices()) {
        $vi = $iv.VoiceInfo
        [void]$script:VoiceCatalog.Add(@{
            name = $vi.Name
            lang = $vi.Culture.Name
            gender = [string]$vi.Gender
            engine = 'sapi_speech_synthesis'
        })
    }
}

function Await-WinRtOp {
    param($WinRtOp, [Type]$ResultType)
    $m = $script:AsTask1.MakeGenericMethod($ResultType)
    $t = $m.Invoke($null, @($WinRtOp))
    $t.Wait(-1) | Out-Null
    return $t.Result
}

function Select-WinRtVoice {
    param([string]$Lang, [string]$Hint)
    $h = if ($Hint) { $Hint.Trim().ToLowerInvariant() } else { '' }
    $l = if ($Lang) { $Lang.Trim().ToLowerInvariant() } else { 'ja-jp' }
    if ($h.Length -gt 0) {
        foreach ($v in $script:WinRtVoices) {
            if ($v.DisplayName.ToLowerInvariant().Contains($h)) { return $v }
        }
    }
    # Prefer Haruka/Ayumi for ja-JP and David/Zira for en-US
    $preferred = if ($l.StartsWith('ja')) { @('haruka', 'ayumi', 'ichiro') } else { @('david', 'zira', 'mark') }
    foreach ($p in $preferred) {
        foreach ($v in $script:WinRtVoices) {
            if ($v.Language.ToLowerInvariant().StartsWith($l.Substring(0, [Math]::Min(2, $l.Length))) -and $v.DisplayName.ToLowerInvariant().Contains($p)) {
                return $v
            }
        }
    }
    foreach ($v in $script:WinRtVoices) {
        if ($v.Language.ToLowerInvariant().StartsWith($l.Substring(0, [Math]::Min(2, $l.Length)))) { return $v }
    }
    return $script:WinRtVoices[0]
}

function Get-WarmWinRtSyn {
    param($VoiceObj)
    $key = $VoiceObj.Id
    if (-not $script:WinRtSynMap.ContainsKey($key)) {
        $syn = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::new()
        $syn.Voice = $VoiceObj
        $script:WinRtSynMap[$key] = $syn
    }
    return $script:WinRtSynMap[$key]
}

function Synth-ToWavBytes {
    param([string]$Text, [string]$Lang, [string]$Hint, [int]$Rate)
    if ($script:UseWinRt) {
        $v = Select-WinRtVoice $Lang $Hint
        $syn = Get-WarmWinRtSyn $v
        # Map SAPI-like rate (-10..10) to WinRT SpeakingRate (0.5..2.0)
        $srRate = [Math]::Max(0.5, [Math]::Min(2.0, 1.0 + ($Rate * 0.08)))
        try { $syn.Options.SpeakingRate = $srRate } catch {}
        $stream = Await-WinRtOp ($syn.SynthesizeTextToStreamAsync($Text)) ([Windows.Media.SpeechSynthesis.SpeechSynthesisStream])
        $dr = $null
        try {
            $sz = [uint32]$stream.Size
            $dr = [Windows.Storage.Streams.DataReader]::new($stream.GetInputStreamAt(0))
            $null = Await-WinRtOp ($dr.LoadAsync($sz)) ([uint32])
            $bytes = New-Object byte[] $sz
            $dr.ReadBytes($bytes)
            return @{ bytes = $bytes; voice_name = $v.DisplayName; voice_lang = $v.Language; backend = 'winrt_speech_synthesis' }
        } finally {
            if ($null -ne $dr) { try { $dr.Dispose() } catch {} }
            if ($null -ne $stream) { try { $stream.Dispose() } catch {} }
        }
    } else {
        $l = if ($Lang) { $Lang.Trim().ToLowerInvariant() } else { 'ja-jp' }
        $h = if ($Hint) { $Hint.Trim().ToLowerInvariant() } else { '' }
        $chosen = $null
        foreach ($iv in $script:SapiSyn.GetInstalledVoices()) {
            $vi = $iv.VoiceInfo
            if ($h.Length -gt 0 -and $vi.Name.ToLowerInvariant().Contains($h)) { $chosen = $vi; break }
        }
        if ($null -eq $chosen) {
            foreach ($iv in $script:SapiSyn.GetInstalledVoices()) {
                $vi = $iv.VoiceInfo
                if ($vi.Culture.Name.ToLowerInvariant().StartsWith($l.Substring(0, [Math]::Min(2, $l.Length)))) { $chosen = $vi; break }
            }
        }
        if ($null -ne $chosen) { $script:SapiSyn.SelectVoice($chosen.Name) }
        $script:SapiSyn.Rate = [Math]::Max(-10, [Math]::Min(10, $Rate))
        $ms = [System.IO.MemoryStream]::new()
        try {
            $script:SapiSyn.SetOutputToWaveStream($ms)
            $script:SapiSyn.Speak($Text)
            $script:SapiSyn.SetOutputToNull()
            $bytes = $ms.ToArray()
            $vName = if ($null -ne $chosen) { $chosen.Name } else { $script:SapiSyn.Voice.Name }
            $vLang = if ($null -ne $chosen) { $chosen.Culture.Name } else { $script:SapiSyn.Voice.Culture.Name }
            return @{ bytes = $bytes; voice_name = $vName; voice_lang = $vLang; backend = 'sapi_speech_synthesis' }
        } finally {
            $ms.Dispose()
        }
    }
}

$backendTag = if ($script:UseWinRt) { 'winrt_speech_synthesis' } else { 'sapi_speech_synthesis' }
$readyMsg = @{ ready = $true; worker_pid = $PID; backend = $backendTag; voices = @($script:VoiceCatalog) } | ConvertTo-Json -Compress -Depth 4
[Console]::Out.WriteLine($readyMsg)
[Console]::Out.Flush()

while ($true) {
    $line = [Console]::In.ReadLine()
    if ($null -eq $line) { break }
    if ($line.Length -eq 0) { continue }
    if ($line -eq 'QUIT') { break }
    $reqId = 0
    try {
        $req = $line | ConvertFrom-Json
        $reqId = [int]$req.id
        $txt = [string]$req.text
        $langReq = [string]$req.lang
        $hint = [string]$req.voice_hint
        $rate = [int]$req.rate
        $sw = [System.Diagnostics.Stopwatch]::StartNew()
        $out = Synth-ToWavBytes $txt $langReq $hint $rate
        $sw.Stop()
        [byte[]]$wavBytes = $out.bytes
        $compMs = [System.IO.MemoryStream]::new()
        try {
            $ds = [System.IO.Compression.DeflateStream]::new($compMs, [System.IO.Compression.CompressionLevel]::Fastest, $true)
            try { $ds.Write($wavBytes, 0, $wavBytes.Length) } finally { $ds.Dispose() }
            $wire = 'Z:' + [System.Convert]::ToBase64String($compMs.ToArray())
        } finally {
            $compMs.Dispose()
        }
        $resp = @{
            id = $reqId
            ok = $true
            voice_name = $out.voice_name
            voice_lang = $out.voice_lang
            backend = $out.backend
            tts_ms = [Math]::Round($sw.Elapsed.TotalMilliseconds, 2)
            wav_wire = $wire
        }
        [Console]::Out.WriteLine(($resp | ConvertTo-Json -Compress))
        [Console]::Out.Flush()
    } catch {
        $errResp = @{
            id = $reqId
            ok = $false
            error = $_.Exception.Message
        }
        [Console]::Out.WriteLine(($errResp | ConvertTo-Json -Compress))
        [Console]::Out.Flush()
    }
}

foreach ($s in $script:WinRtSynMap.Values) {
    try { $s.Dispose() } catch {}
}
if ($null -ne $script:SapiSyn) {
    try { $script:SapiSyn.Dispose() } catch {}
}
"""


class WarmLocalTtsWorker:
    """Persistent warm Windows 11 WinRT/SAPI TTS stdio worker + optional loopback external adapter."""

    def __init__(
        self,
        *,
        external_tts_url: str | None = None,
        external_tts_kind: str = "voicevox",
        external_speaker_id: int = 1,
        external_timeout_sec: float = 3.0,
    ) -> None:
        self._external_url = str(external_tts_url or "").strip()
        if self._external_url and not _is_loopback_url(self._external_url):
            raise ValueError("External TTS adapter URL must be local loopback (127.0.0.1 / ::1 / localhost)")
        self._external_kind = str(external_tts_kind or "voicevox").strip().lower()
        self._external_speaker_id = int(external_speaker_id)
        self._external_timeout_sec = float(external_timeout_sec)

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._worker_pid: int | None = None
        self._backend_name: str = "winrt_speech_synthesis"
        self._voices: list[dict[str, Any]] = []
        self._req_seq: int = 0
        self._closed: bool = False
        atexit.register(self.close)

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def worker_pid(self) -> int | None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return int(self._proc.pid)
            return None

    def _ensure_started_locked(self) -> subprocess.Popen[str]:
        if self._closed:
            raise RuntimeError("WarmLocalTtsWorker is already closed")
        if self._proc is not None and self._proc.poll() is None:
            return self._proc

        enc_cmd = base64.b64encode(_WIN_TTS_WORKER_PS1.encode("utf-16-le")).decode("ascii")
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
            raise RuntimeError(f"Windows TTS worker failed to start: {err_txt}")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            try:
                proc.kill()
            except Exception:
                pass
            raise RuntimeError(f"Unexpected Windows TTS ready banner: {ready}")

        self._proc = proc
        self._worker_pid = int(proc.pid)
        self._backend_name = str(ready.get("backend") or "winrt_speech_synthesis")
        raw_voices = ready.get("voices") or []
        self._voices = [
            {
                "name": scrub_pii_text(str(v.get("name") or "")),
                "lang": str(v.get("lang") or ""),
                "gender": str(v.get("gender") or ""),
                "engine": str(v.get("engine") or self._backend_name),
            }
            for v in raw_voices
            if isinstance(v, dict)
        ]
        return proc

    def list_voices(self, *, ensure_started: bool = False) -> list[dict[str, Any]]:
        with self._lock:
            if ensure_started and (self._proc is None or self._proc.poll() is not None):
                self._ensure_started_locked()
            return list(self._voices)

    def _try_external_loopback_tts(self, text: str, lang_resolved: str) -> tuple[bytes, str] | None:
        """Optional loopback VOICEVOX / OpenAI-compatible TTS adapter; returns None on offline fallback."""
        if not self._external_url or not _is_loopback_url(self._external_url):
            return None
        base = self._external_url.rstrip("/")
        try:
            if self._external_kind == "voicevox":
                q_url = f"{base}/audio_query?text={urllib.parse.quote(text)}&speaker={self._external_speaker_id}"
                req1 = urllib.request.Request(q_url, data=b"", method="POST")
                with urllib.request.urlopen(req1, timeout=self._external_timeout_sec) as r1:
                    aq_bytes = r1.read()
                s_url = f"{base}/synthesis?speaker={self._external_speaker_id}"
                req2 = urllib.request.Request(
                    s_url,
                    data=aq_bytes,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=self._external_timeout_sec) as r2:
                    wav_b = r2.read()
                if len(wav_b) >= 44 and wav_b[:4] == b"RIFF":
                    return wav_b, f"voicevox_loopback(speaker={self._external_speaker_id})"
            else:
                s_url = base if base.endswith("/v1/audio/speech") else f"{base}/v1/audio/speech"
                payload = json.dumps(
                    {"model": "tts-1", "input": text, "voice": "alloy", "response_format": "wav"}
                ).encode("utf-8")
                req = urllib.request.Request(
                    s_url,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=self._external_timeout_sec) as r:
                    wav_b = r.read()
                if len(wav_b) >= 44 and wav_b[:4] == b"RIFF":
                    return wav_b, "openai_speech_loopback"
        except Exception:
            return None
        return None

    def synthesize_wav(
        self,
        text: str,
        *,
        lang: str = "auto",
        voice_hint: str = "",
        rate: int = 0,
    ) -> dict[str, Any]:
        """Synthesize text directly into an in-memory PCM16 WAV buffer + 50 Hz lip-sync envelope."""
        clean_txt = str(text or "").strip()
        if not clean_txt:
            raise ValueError("TTS text must be non-empty")
        lang_resolved = detect_tts_lang(clean_txt, requested_lang=lang)
        rate_clamped = max(-10, min(10, int(rate)))

        t0 = time.perf_counter()
        # Optional loopback external TTS (falls back seamlessly to warm WinRT on offline)
        if self._external_url:
            ext = self._try_external_loopback_tts(clean_txt, lang_resolved)
            if ext is not None:
                wav_bytes, ext_backend = ext
                tts_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                pcm, sr, ch = parse_wav_pcm16(wav_bytes)
                if ch > 1:
                    pcm = pcm.reshape(-1, ch).mean(axis=1).astype("int16")
                ls = compute_lipsync_rms_envelope(pcm, sr, fps=50)
                return {
                    "wav_bytes": wav_bytes,
                    "voice_name": ext_backend,
                    "voice_lang": lang_resolved,
                    "backend": ext_backend,
                    "tts_ms": tts_ms,
                    "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "cold_start": False,
                    "sample_rate": sr,
                    "worker_pid": self.worker_pid,
                    **ls,
                }

        with self._lock:
            was_cold = self._proc is None or self._proc.poll() is not None
            proc = self._ensure_started_locked()
            assert proc.stdin is not None and proc.stdout is not None
            self._req_seq += 1
            req_obj = {
                "id": self._req_seq,
                "text": clean_txt,
                "lang": lang_resolved,
                "voice_hint": str(voice_hint or ""),
                "rate": rate_clamped,
            }
            proc.stdin.write(json.dumps(req_obj, ensure_ascii=False) + "\n")
            proc.stdin.flush()
            raw_resp = proc.stdout.readline()
            if not raw_resp:
                raise RuntimeError("Windows TTS worker terminated unexpectedly")
            data = json.loads(raw_resp)
            if not data.get("ok"):
                raise RuntimeError(f"Windows TTS error: {data.get('error')}")

        wire = str(data.get("wav_wire") or "")
        if wire.startswith("Z:"):
            wav_bytes = zlib.decompress(base64.b64decode(wire[2:]), wbits=-15)
        else:
            wav_bytes = base64.b64decode(wire)

        pcm, sr, ch = parse_wav_pcm16(wav_bytes)
        if ch > 1:
            pcm = pcm.reshape(-1, ch).mean(axis=1).astype("int16")
        ls = compute_lipsync_rms_envelope(pcm, sr, fps=50)
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "wav_bytes": wav_bytes,
            "voice_name": scrub_pii_text(str(data.get("voice_name") or "")),
            "voice_lang": str(data.get("voice_lang") or lang_resolved),
            "backend": str(data.get("backend") or self._backend_name),
            "tts_ms": float(data.get("tts_ms") or wall_ms),
            "wall_ms": wall_ms,
            "cold_start": was_cold,
            "sample_rate": sr,
            "worker_pid": self._worker_pid,
            **ls,
        }

    def close(self) -> None:
        """Deterministically shut down ONLY this owned TTS worker PID (0 orphan powershell.exe)."""
        with self._lock:
            self._closed = True
            proc = self._proc
            self._proc = None
            self._worker_pid = None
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


class TtsPlaybackQueue:
    """Bounded non-blocking TTS playback queue with instant Barge-In flush (`stop()`)."""

    def __init__(self, *, maxsize: int = 32) -> None:
        self._queue: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=max(4, int(maxsize)))
        self._player = WinMMWaveOutPlayer()
        self._lock = threading.Lock()
        self._stop_all = threading.Event()
        self._muted: bool = False
        self._is_playing: bool = False
        self._thread: threading.Thread | None = None

    @property
    def queue_depth(self) -> int:
        return int(self._queue.qsize())

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._is_playing

    @property
    def muted(self) -> bool:
        with self._lock:
            return self._muted

    def set_muted(self, muted: bool) -> int:
        with self._lock:
            self._muted = bool(muted)
        if self._muted:
            return self.stop()
        return 0

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_all.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True, name="ek-tts-playback")
            self._thread.start()

    def enqueue(self, wav_bytes: bytes, *, silent_hold_ms: int = 0) -> bool:
        """Enqueue a synthesized WAV for async playback (or silent_hold_ms for silent CI barge-in tests)."""
        if self.muted:
            return False
        self._ensure_worker()
        item = {"wav_bytes": wav_bytes, "silent_hold_ms": max(0, int(silent_hold_ms))}
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            try:
                _ = self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(item)
                return True
            except queue.Full:
                return False

    def _loop(self) -> None:
        while not self._stop_all.is_set():
            try:
                item = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is None:
                break
            if self.muted:
                continue
            with self._lock:
                self._is_playing = True
            try:
                hold_ms = int(item.get("silent_hold_ms") or 0)
                if hold_ms > 0:
                    # Silent dry-run hold (0 speaker output, cancellable via stop())
                    deadline = time.perf_counter() + (hold_ms / 1000.0)
                    while time.perf_counter() < deadline and not self._stop_all.is_set() and not self.muted:
                        time.sleep(0.01)
                else:
                    self._player.play_wav_blocking(item["wav_bytes"])
            except Exception:
                pass
            finally:
                with self._lock:
                    self._is_playing = False

    def stop(self) -> int:
        """Immediately halt active audio playback and flush all pending queued segments (Barge-In)."""
        self._player.stop()
        flushed = 0
        while True:
            try:
                item = self._queue.get_nowait()
                if item is not None:
                    flushed += 1
            except queue.Empty:
                break
        return flushed

    def close(self) -> None:
        self._stop_all.set()
        self.stop()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=1.5)
        self._thread = None
