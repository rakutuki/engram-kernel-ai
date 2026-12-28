"""Stage-19 Track 19-1: 0%-GPU Audio Device Topology, Pure-Python/NumPy VAD & In-Memory WAV Codec.

Zero extra third-party packages beyond Python stdlib (`ctypes`, `io`, `math`, `queue`, `struct`,
`subprocess`, `threading`, `wave`) + already-installed `numpy` + Windows 11 native audio APIs
(`winmm.dll` `waveIn`/`waveOut` and optional WASAPI Loopback capture helper).

Key capabilities:
  1. PII-scrubbed Windows audio input/output endpoint enumeration (`list_audio_devices`).
  2. In-memory PCM16 WAV encoding, parsing, resampling to 16 kHz mono, silence padding, and
     deterministic off-screen synthetic speech-envelope WAV generation (0 hardware dependency).
  3. Ultra-fast (`< 1.0 ms`) 50 Hz 3D-Avatar Lip-Sync RMS envelope & coarse viseme peak extractor
     (`compute_lipsync_rms_envelope`).
  4. Lightweight energy + zero-crossing Voice Activity Detection (`FrameVADSegmenter`, `< 0.5 ms`
     per 20 ms 16 kHz frame, 0% 3D-GPU) emitting rolling partial chunks (`is_utterance_end=False`)
     and final utterance chunks on silence boundaries (`is_utterance_end=True`).
  5. Opt-in 0%-GPU live capture streams (`WinMMMicCaptureStream` and `WasapiLoopbackCaptureStream`)
     plus cancellable in-memory audio playback (`WinMMWaveOutPlayer`) for instant Barge-In.
"""

from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
import io
import math
import struct
import subprocess
import threading
import time
import wave
from typing import Any, Callable, Sequence

import numpy as np

from poc_a_router.setup_doctor import scrub_pii_text

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_FRAME_MS = 20
DEFAULT_FRAME_SAMPLES = (DEFAULT_SAMPLE_RATE * DEFAULT_FRAME_MS) // 1000  # 320 samples

# WinMM constants
WAVE_MAPPER = 0xFFFFFFFF
WAVE_FORMAT_PCM = 1
CALLBACK_NULL = 0x00000000
MMSYSERR_NOERROR = 0
WHDR_DONE = 0x00000001
WHDR_PREPARED = 0x00000002
MAXPNAMELEN = 32


class WAVEINCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * MAXPNAMELEN),
        ("dwFormats", wintypes.DWORD),
        ("wChannels", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
    ]


class WAVEOUTCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * MAXPNAMELEN),
        ("dwFormats", wintypes.DWORD),
        ("wChannels", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
        ("dwSupport", wintypes.DWORD),
    ]


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_char_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


_WINMM_API: Any | None = None


def _winmm() -> Any:
    global _WINMM_API
    if _WINMM_API is not None:
        return _WINMM_API
    winmm = ctypes.WinDLL("winmm", use_last_error=True)

    winmm.waveInGetNumDevs.argtypes = []
    winmm.waveInGetNumDevs.restype = wintypes.UINT
    winmm.waveInGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.POINTER(WAVEINCAPSW), wintypes.UINT]
    winmm.waveInGetDevCapsW.restype = wintypes.UINT

    winmm.waveOutGetNumDevs.argtypes = []
    winmm.waveOutGetNumDevs.restype = wintypes.UINT
    winmm.waveOutGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.POINTER(WAVEOUTCAPSW), wintypes.UINT]
    winmm.waveOutGetDevCapsW.restype = wintypes.UINT

    winmm.waveInOpen.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.UINT,
        ctypes.POINTER(WAVEFORMATEX),
        ctypes.c_size_t,
        ctypes.c_size_t,
        wintypes.DWORD,
    ]
    winmm.waveInOpen.restype = wintypes.UINT
    winmm.waveInPrepareHeader.argtypes = [wintypes.HANDLE, ctypes.POINTER(WAVEHDR), wintypes.UINT]
    winmm.waveInPrepareHeader.restype = wintypes.UINT
    winmm.waveInUnprepareHeader.argtypes = [wintypes.HANDLE, ctypes.POINTER(WAVEHDR), wintypes.UINT]
    winmm.waveInUnprepareHeader.restype = wintypes.UINT
    winmm.waveInAddBuffer.argtypes = [wintypes.HANDLE, ctypes.POINTER(WAVEHDR), wintypes.UINT]
    winmm.waveInAddBuffer.restype = wintypes.UINT
    winmm.waveInStart.argtypes = [wintypes.HANDLE]
    winmm.waveInStart.restype = wintypes.UINT
    winmm.waveInStop.argtypes = [wintypes.HANDLE]
    winmm.waveInStop.restype = wintypes.UINT
    winmm.waveInReset.argtypes = [wintypes.HANDLE]
    winmm.waveInReset.restype = wintypes.UINT
    winmm.waveInClose.argtypes = [wintypes.HANDLE]
    winmm.waveInClose.restype = wintypes.UINT

    winmm.waveOutOpen.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.UINT,
        ctypes.POINTER(WAVEFORMATEX),
        ctypes.c_size_t,
        ctypes.c_size_t,
        wintypes.DWORD,
    ]
    winmm.waveOutOpen.restype = wintypes.UINT
    winmm.waveOutPrepareHeader.argtypes = [wintypes.HANDLE, ctypes.POINTER(WAVEHDR), wintypes.UINT]
    winmm.waveOutPrepareHeader.restype = wintypes.UINT
    winmm.waveOutUnprepareHeader.argtypes = [wintypes.HANDLE, ctypes.POINTER(WAVEHDR), wintypes.UINT]
    winmm.waveOutUnprepareHeader.restype = wintypes.UINT
    winmm.waveOutWrite.argtypes = [wintypes.HANDLE, ctypes.POINTER(WAVEHDR), wintypes.UINT]
    winmm.waveOutWrite.restype = wintypes.UINT
    winmm.waveOutReset.argtypes = [wintypes.HANDLE]
    winmm.waveOutReset.restype = wintypes.UINT
    winmm.waveOutClose.argtypes = [wintypes.HANDLE]
    winmm.waveOutClose.restype = wintypes.UINT

    _WINMM_API = winmm
    return _WINMM_API


def list_audio_devices() -> dict[str, Any]:
    """Enumerate Windows audio input/output devices via `winmm.dll` (zero PII, zero pip deps)."""
    inputs: list[dict[str, Any]] = []
    outputs: list[dict[str, Any]] = []
    try:
        winmm = _winmm()
        n_in = int(winmm.waveInGetNumDevs())
        for idx in range(n_in):
            caps = WAVEINCAPSW()
            if winmm.waveInGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(WAVEINCAPSW)) == MMSYSERR_NOERROR:
                inputs.append(
                    {
                        "id": idx,
                        "name": scrub_pii_text(str(caps.szPname).strip()),
                        "channels": int(caps.wChannels),
                    }
                )
        n_out = int(winmm.waveOutGetNumDevs())
        for idx in range(n_out):
            caps = WAVEOUTCAPSW()
            if winmm.waveOutGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(WAVEOUTCAPSW)) == MMSYSERR_NOERROR:
                outputs.append(
                    {
                        "id": idx,
                        "name": scrub_pii_text(str(caps.szPname).strip()),
                        "channels": int(caps.wChannels),
                    }
                )
    except Exception:
        pass

    wasapi_available = False
    try:
        ctypes.WinDLL("ole32")
        wasapi_available = len(outputs) > 0
    except Exception:
        wasapi_available = False

    return {
        "input_devices": inputs,
        "output_devices": outputs,
        "input_count": len(inputs),
        "output_count": len(outputs),
        "wasapi_loopback_available": wasapi_available,
    }


# =============================================================================
# In-Memory PCM16 WAV Codec, Resampler & 3D-Avatar Lip-Sync Envelope
# =============================================================================


def pcm16_to_wav_bytes(
    pcm16: np.ndarray | bytes | bytearray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = 1,
) -> bytes:
    """Encode 16-bit signed PCM samples into an in-memory RIFF/WAVE byte buffer."""
    sr = max(8000, int(sample_rate))
    ch = max(1, min(2, int(channels)))
    if isinstance(pcm16, (bytes, bytearray)):
        raw_pcm = bytes(pcm16)
    else:
        arr = np.asarray(pcm16, dtype=np.int16)
        raw_pcm = arr.tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(raw_pcm)
    return buf.getvalue()


def parse_wav_pcm16(wav_bytes: bytes) -> tuple[np.ndarray, int, int]:
    """Parse an in-memory RIFF/WAVE PCM16 buffer into `(samples_int16, sample_rate, channels)`."""
    if not wav_bytes or len(wav_bytes) < 44:
        raise ValueError("WAV buffer too small (< 44 bytes)")
    if wav_bytes[:4] != b"RIFF" or wav_bytes[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF/WAVE header")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            ch = int(wf.getnchannels())
            sw = int(wf.getsampwidth())
            sr = int(wf.getframerate())
            nframes = int(wf.getnframes())
            raw = wf.readframes(nframes)
    except wave.Error as exc:
        raise ValueError(f"Unsupported or malformed WAV stream: {exc}") from exc

    if sw == 2:
        samples = np.frombuffer(raw, dtype="<i2").copy()
    elif sw == 1:
        u8 = np.frombuffer(raw, dtype=np.uint8).astype(np.int16)
        samples = ((u8 - 128) << 8).astype(np.int16)
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw * 8}-bit (expected 16-bit PCM)")
    return samples, sr, ch


def resample_mono_pcm16(
    pcm16: np.ndarray,
    src_rate: int,
    dst_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    channels: int = 1,
) -> np.ndarray:
    """Fold multi-channel PCM16 to mono and linearly resample to `dst_rate` using NumPy."""
    arr = np.asarray(pcm16, dtype=np.int16)
    if channels > 1 and arr.size >= channels:
        usable = (arr.size // channels) * channels
        arr = arr[:usable].reshape(-1, channels).mean(axis=1).astype(np.int16)
    if arr.size == 0 or int(src_rate) == int(dst_rate):
        return arr.astype(np.int16, copy=False)
    sr_in = max(1, int(src_rate))
    sr_out = max(1, int(dst_rate))
    dst_len = max(1, int(round(arr.size * (float(sr_out) / float(sr_in)))))
    x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    resampled = np.interp(x_new, x_old, arr.astype(np.float32))
    return np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)


def normalize_wav_to_16k_mono(
    wav_bytes: bytes,
    *,
    target_rate: int = DEFAULT_SAMPLE_RATE,
    pad_lead_ms: int = 0,
    pad_trail_ms: int = 0,
) -> tuple[bytes, np.ndarray, int]:
    """Normalize arbitrary PCM WAV bytes to 16 kHz mono PCM16, with optional edge silence padding."""
    samples, sr, ch = parse_wav_pcm16(wav_bytes)
    mono = resample_mono_pcm16(samples, sr, target_rate, channels=ch)
    if pad_lead_ms > 0 or pad_trail_ms > 0:
        parts: list[np.ndarray] = []
        if pad_lead_ms > 0:
            n_lead = int((target_rate * pad_lead_ms) // 1000)
            # Only add padding if the leading edge is not already quiet
            edge_n = min(mono.size, max(160, n_lead))
            edge_rms = float(np.sqrt(np.mean(mono[:edge_n].astype(np.float32) ** 2))) if edge_n > 0 else 0.0
            if edge_rms > 120.0 or mono.size < n_lead:
                parts.append(np.zeros(n_lead, dtype=np.int16))
        parts.append(mono)
        if pad_trail_ms > 0:
            n_trail = int((target_rate * pad_trail_ms) // 1000)
            edge_n = min(mono.size, max(160, n_trail))
            edge_rms = float(np.sqrt(np.mean(mono[-edge_n:].astype(np.float32) ** 2))) if edge_n > 0 else 0.0
            if edge_rms > 120.0 or mono.size < n_trail:
                parts.append(np.zeros(n_trail, dtype=np.int16))
        mono = np.concatenate(parts) if len(parts) > 1 else mono
    return pcm16_to_wav_bytes(mono, sample_rate=target_rate, channels=1), mono, target_rate


def synthesize_test_speech_envelope_wav(
    duration_ms: int = 1600,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    syllables: int = 4,
    lead_silence_ms: int = 200,
    trail_silence_ms: int = 620,
    base_freq_hz: float = 195.0,
) -> bytes:
    """Synthesize a deterministic speech-like harmonic envelope WAV in memory (0 hardware/speaker noise)."""
    sr = max(8000, int(sample_rate))
    n_lead = max(0, int((sr * lead_silence_ms) // 1000))
    n_speech = max(320, int((sr * duration_ms) // 1000))
    n_trail = max(0, int((sr * trail_silence_ms) // 1000))

    t = np.arange(n_speech, dtype=np.float32) / float(sr)
    # Multi-harmonic formant-like carrier modulated at natural syllable cadence (~3-5 Hz)
    syl_hz = max(1.5, float(syllables) / max(0.25, duration_ms / 1000.0))
    env = 0.25 + 0.75 * np.maximum(0.0, np.sin(math.pi * syl_hz * t)) ** 1.4
    carrier = (
        0.55 * np.sin(2.0 * math.pi * base_freq_hz * t)
        + 0.30 * np.sin(2.0 * math.pi * (base_freq_hz * 2.5) * t)
        + 0.15 * np.sin(2.0 * math.pi * (base_freq_hz * 4.2) * t)
    )
    speech = np.clip(env * carrier * 14500.0, -32767, 32767).astype(np.int16)

    parts = [
        np.zeros(n_lead, dtype=np.int16),
        speech,
        np.zeros(n_trail, dtype=np.int16),
    ]
    full = np.concatenate(parts)
    return pcm16_to_wav_bytes(full, sample_rate=sr, channels=1)


def compute_lipsync_rms_envelope(
    pcm16: np.ndarray,
    sample_rate: int,
    *,
    fps: int = 50,
    max_viseme_peaks: int = 48,
) -> dict[str, Any]:
    """Compute a 50 Hz normalized 3D-avatar mouth-openness RMS envelope & coarse viseme peaks (`< 1.0 ms`)."""
    t0 = time.perf_counter()
    sr = max(1, int(sample_rate))
    arr = np.asarray(pcm16, dtype=np.float32) / 32768.0
    n_samples = int(arr.size)
    duration_ms = round((n_samples / float(sr)) * 1000.0, 2)
    if n_samples == 0:
        return {
            "duration_ms": 0.0,
            "peak_dbfs": -96.0,
            "rms_envelope_50hz": [],
            "active_ratio": 0.0,
            "viseme_peaks": [],
            "lipsync_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    peak_abs = float(np.max(np.abs(arr)))
    peak_dbfs = round(20.0 * math.log10(max(peak_abs, 1e-5)), 2)

    hop = max(1, int(round(sr / float(max(10, int(fps))))))
    n_frames = max(1, (n_samples + hop - 1) // hop)
    padded_len = n_frames * hop
    if padded_len > n_samples:
        padded = np.pad(arr, (0, padded_len - n_samples), mode="constant")
    else:
        padded = arr
    frames = padded.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1))

    # Normalize gently against active speech peak (floor 0.03 so silence never amplifies noise)
    if rms.size >= 4:
        k98 = max(0, min(rms.size - 1, int(rms.size * 0.98)))
        ref_peak = max(float(np.partition(rms, k98)[k98]), 0.03)
    else:
        ref_peak = max(float(np.max(rms)), 0.03)
    norm_rms = np.clip(rms / ref_peak, 0.0, 1.0)
    # Apply mild perceptual curve (x^0.75) for natural VRM blendshape jaw movement
    mouth = np.where(rms >= 0.008, np.power(norm_rms, 0.75), 0.0)
    env_list = [round(float(v), 3) for v in mouth]
    active_ratio = round(float(np.mean(mouth >= 0.08)), 3)

    # Coarse viseme classification using frame zero-crossing rate (high ZCR -> "ee"/"ih", low -> "oo"/"aa")
    signs = frames >= 0.0
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1) if hop > 1 else np.zeros(n_frames, dtype=np.float32)
    viseme_peaks: list[dict[str, Any]] = []
    step_ms = 1000.0 / float(max(10, int(fps)))
    stride = max(1, n_frames // max(1, int(max_viseme_peaks)))
    for i in range(0, n_frames, stride):
        lvl = float(mouth[i])
        if lvl < 0.08:
            vis = "sil"
        elif float(zcr[i]) >= 0.22:
            vis = "ee"
        elif lvl >= 0.55:
            vis = "aa"
        else:
            vis = "oo"
        viseme_peaks.append({"t_ms": int(round(i * step_ms)), "level": round(lvl, 3), "viseme": vis})

    return {
        "duration_ms": duration_ms,
        "peak_dbfs": peak_dbfs,
        "rms_envelope_50hz": env_list,
        "active_ratio": active_ratio,
        "viseme_peaks": viseme_peaks,
        "lipsync_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


# =============================================================================
# Lightweight Pure-Python/NumPy Energy + Zero-Crossing Frame VAD Segmenter
# =============================================================================


class FrameVADSegmenter:
    """0%-GPU 20 ms frame Voice Activity Detector emitting partial & utterance-end WAV chunks.

    Designed to stream directly into Stage-17's `/v1/translate/session` cumulative revision loop:
      - Rolling partial chunks every `partial_interval_ms` (`1.2-2.5 s`) with `is_utterance_end=False`
      - Final utterance chunks on `silence_end_ms` silence boundary with `is_utterance_end=True`
      - Hard cap at `max_utterance_ms` to prevent unbounded latency during continuous monologues.
    """

    def __init__(
        self,
        *,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_ms: int = DEFAULT_FRAME_MS,
        onset_frames: int = 3,
        partial_interval_ms: int = 1400,
        silence_end_ms: int = 550,
        max_utterance_ms: int = 12000,
        min_rms_threshold: float = 0.015,
        pre_roll_frames: int = 6,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.frame_ms = int(frame_ms)
        self.frame_samples = max(80, (self.sample_rate * self.frame_ms) // 1000)
        self.onset_frames = max(1, int(onset_frames))
        self.partial_interval_frames = max(10, int(round(partial_interval_ms / float(self.frame_ms))))
        self.silence_end_frames = max(3, int(round(silence_end_ms / float(self.frame_ms))))
        self.max_utterance_frames = max(self.partial_interval_frames + 10, int(round(max_utterance_ms / float(self.frame_ms))))
        self.min_rms_threshold = float(min_rms_threshold)
        self.pre_roll_frames = max(1, int(pre_roll_frames))

        self._noise_floor: float = 0.004
        self._in_speech: bool = False
        self._speech_onset_run: int = 0
        self._silence_run: int = 0
        self._frames_since_partial: int = 0
        self._pre_roll: list[np.ndarray] = []
        self._active_frames: list[np.ndarray] = []
        self._segment_seq: int = 0

    def reset(self) -> None:
        self._in_speech = False
        self._speech_onset_run = 0
        self._silence_run = 0
        self._frames_since_partial = 0
        self._pre_roll.clear()
        self._active_frames.clear()

    def _is_speech_frame(self, frame_i16: np.ndarray) -> tuple[bool, float]:
        f32 = frame_i16.astype(np.float32) * (1.0 / 32768.0)
        rms = float(np.sqrt(np.mean(f32 * f32)))
        # Zero-crossing rate helps separate voiced/fricative speech from DC hum
        signs = f32 >= 0.0
        zcr = float(np.mean(signs[1:] != signs[:-1])) if f32.size > 1 else 0.0
        dyn_thresh = max(self.min_rms_threshold, self._noise_floor * 2.6)
        is_speech = (rms >= dyn_thresh) and (0.005 <= zcr <= 0.48)
        if not self._in_speech and not is_speech:
            self._noise_floor = 0.94 * self._noise_floor + 0.06 * min(rms, 0.04)
        return is_speech, rms

    def _emit_segment(self, *, is_utterance_end: bool, emit_only_recent: bool = False) -> dict[str, Any]:
        self._segment_seq += 1
        if emit_only_recent and len(self._active_frames) > self.partial_interval_frames:
            frames_to_pack = self._active_frames[-self.partial_interval_frames :]
        else:
            frames_to_pack = list(self._active_frames)
        pcm = np.concatenate(frames_to_pack) if frames_to_pack else np.zeros(self.frame_samples, dtype=np.int16)
        rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
        seg = {
            "seq": self._segment_seq,
            "is_utterance_end": bool(is_utterance_end),
            "duration_ms": round((pcm.size / float(self.sample_rate)) * 1000.0, 2),
            "frame_count": len(frames_to_pack),
            "rms_dbfs": round(20.0 * math.log10(max(rms, 1e-5)), 2),
            "wav_bytes": pcm16_to_wav_bytes(pcm, sample_rate=self.sample_rate, channels=1),
        }
        return seg

    def push_frame(self, frame: np.ndarray | bytes) -> list[dict[str, Any]]:
        """Process one 20 ms 16 kHz PCM16 frame (`< 0.5 ms`) and return 0 or 1 emitted VAD segments."""
        if isinstance(frame, (bytes, bytearray)):
            arr = np.frombuffer(frame, dtype="<i2").copy()
        else:
            arr = np.asarray(frame, dtype=np.int16)
        if arr.size == 0:
            return []

        is_speech, _rms = self._is_speech_frame(arr)
        emitted: list[dict[str, Any]] = []

        if not self._in_speech:
            self._pre_roll.append(arr)
            if len(self._pre_roll) > self.pre_roll_frames:
                self._pre_roll.pop(0)
            if is_speech:
                self._speech_onset_run += 1
                if self._speech_onset_run >= self.onset_frames:
                    self._in_speech = True
                    self._silence_run = 0
                    self._frames_since_partial = len(self._pre_roll)
                    self._active_frames = list(self._pre_roll)
                    self._pre_roll.clear()
            else:
                self._speech_onset_run = 0
            return emitted

        # Currently inside active utterance
        self._active_frames.append(arr)
        self._frames_since_partial += 1
        if is_speech:
            self._silence_run = 0
        else:
            self._silence_run += 1

        if self._silence_run >= self.silence_end_frames or len(self._active_frames) >= self.max_utterance_frames:
            emitted.append(self._emit_segment(is_utterance_end=True, emit_only_recent=False))
            self.reset()
        elif self._frames_since_partial >= self.partial_interval_frames:
            emitted.append(self._emit_segment(is_utterance_end=False, emit_only_recent=False))
            self._frames_since_partial = 0
        return emitted

    def process_pcm16_stream(self, pcm16: np.ndarray, *, flush_end: bool = True) -> list[dict[str, Any]]:
        """Feed a contiguous 16 kHz mono PCM16 array in 20 ms frames and collect emitted VAD segments."""
        arr = np.asarray(pcm16, dtype=np.int16)
        out: list[dict[str, Any]] = []
        fs = self.frame_samples
        for pos in range(0, arr.size, fs):
            chunk = arr[pos : pos + fs]
            if chunk.size < fs:
                chunk = np.pad(chunk, (0, fs - chunk.size), mode="constant")
            out.extend(self.push_frame(chunk))
        if flush_end:
            flushed = self.flush()
            if flushed is not None:
                out.append(flushed)
        return out

    def flush(self) -> dict[str, Any] | None:
        """Finalize any active speech buffer immediately as `is_utterance_end=True`."""
        if not self._in_speech or not self._active_frames:
            self.reset()
            return None
        seg = self._emit_segment(is_utterance_end=True, emit_only_recent=False)
        self.reset()
        return seg


# =============================================================================
# Opt-In 0%-GPU Live Capture Streams (WinMM Mic + WASAPI System Loopback)
# =============================================================================


class WinMMMicCaptureStream:
    """0%-GPU Win32 `winmm.dll` 16 kHz mono PCM16 microphone capture stream (opt-in only)."""

    def __init__(
        self,
        *,
        on_frame: Callable[[np.ndarray], None],
        device_id: int = WAVE_MAPPER,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        frame_ms: int = DEFAULT_FRAME_MS,
        num_buffers: int = 8,
    ) -> None:
        self._on_frame = on_frame
        self._device_id = int(device_id)
        self._sample_rate = int(sample_rate)
        self._frame_bytes = max(320, ((self._sample_rate * int(frame_ms)) // 1000) * 2)
        self._num_buffers = max(4, int(num_buffers))
        self._stop_ev = threading.Event()
        self._thread: threading.Thread | None = None
        self._hwave = wintypes.HANDLE(0)
        self._error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def last_error(self) -> str | None:
        return self._error

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_ev.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="ek-winmm-mic")
        self._thread.start()

    def _run_loop(self) -> None:
        winmm = _winmm()
        wfx = WAVEFORMATEX()
        wfx.wFormatTag = WAVE_FORMAT_PCM
        wfx.nChannels = 1
        wfx.nSamplesPerSec = self._sample_rate
        wfx.wBitsPerSample = 16
        wfx.nBlockAlign = 2
        wfx.nAvgBytesPerSec = self._sample_rate * 2
        wfx.cbSize = 0

        hwave = wintypes.HANDLE(0)
        rc = winmm.waveInOpen(ctypes.byref(hwave), self._device_id, ctypes.byref(wfx), 0, 0, CALLBACK_NULL)
        if rc != MMSYSERR_NOERROR:
            self._error = f"waveInOpen failed (mmresult={rc})"
            return
        self._hwave = hwave

        raw_bufs = [ctypes.create_string_buffer(self._frame_bytes) for _ in range(self._num_buffers)]
        hdrs: list[WAVEHDR] = []
        try:
            for rb in raw_bufs:
                hdr = WAVEHDR()
                hdr.lpData = ctypes.cast(rb, ctypes.c_char_p)
                hdr.dwBufferLength = self._frame_bytes
                hdrs.append(hdr)
                winmm.waveInPrepareHeader(hwave, ctypes.byref(hdr), ctypes.sizeof(WAVEHDR))
                winmm.waveInAddBuffer(hwave, ctypes.byref(hdr), ctypes.sizeof(WAVEHDR))
            winmm.waveInStart(hwave)
            while not self._stop_ev.is_set():
                any_done = False
                for idx, hdr in enumerate(hdrs):
                    if hdr.dwFlags & WHDR_DONE:
                        any_done = True
                        nbytes = int(hdr.dwBytesRecorded)
                        if nbytes >= 2:
                            arr = np.frombuffer(raw_bufs[idx].raw[: (nbytes & ~1)], dtype="<i2").copy()
                            try:
                                self._on_frame(arr)
                            except Exception:
                                pass
                        hdr.dwFlags &= ~WHDR_DONE
                        hdr.dwBytesRecorded = 0
                        if not self._stop_ev.is_set():
                            winmm.waveInAddBuffer(hwave, ctypes.byref(hdr), ctypes.sizeof(WAVEHDR))
                if not any_done:
                    time.sleep(0.005)
        finally:
            try:
                winmm.waveInStop(hwave)
                winmm.waveInReset(hwave)
            except Exception:
                pass
            for hdr in hdrs:
                try:
                    winmm.waveInUnprepareHeader(hwave, ctypes.byref(hdr), ctypes.sizeof(WAVEHDR))
                except Exception:
                    pass
            try:
                winmm.waveInClose(hwave)
            except Exception:
                pass
            self._hwave = wintypes.HANDLE(0)

    def stop(self, timeout_sec: float = 2.0) -> None:
        self._stop_ev.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout_sec)
        self._thread = None


_WASAPI_LOOPBACK_HELPER_PS1 = r"""
$ErrorActionPreference = 'Stop'
$src = @'
using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;

public static class WasapiLoopbackCapturer {
    [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
    private class MMDeviceEnumeratorComObject {}

    [Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IMMDeviceEnumerator {
        int NotImpl1();
        [PreserveSig] int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice ppDevice);
    }

    [Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IMMDevice {
        [PreserveSig] int Activate(ref Guid iid, int dwClsCtx, IntPtr pActivationParams, [MarshalAs(UnmanagedType.IUnknown)] out object ppInterface);
    }

    [Guid("1CB9AD4C-DBFA-4c32-B178-C2F568A703B2"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IAudioClient {
        [PreserveSig] int Initialize(int ShareMode, uint StreamFlags, long hnsBufferDuration, long hnsPeriodicity, IntPtr pFormat, IntPtr AudioSessionGuid);
        [PreserveSig] int GetBufferSize(out uint pNumBufferFrames);
        [PreserveSig] int GetStreamLatency(out long phnsLatency);
        [PreserveSig] int GetCurrentPadding(out uint pNumPaddingFrames);
        [PreserveSig] int IsFormatSupported(int ShareMode, IntPtr pFormat, out IntPtr ppClosestMatch);
        [PreserveSig] int GetMixFormat(out IntPtr ppDeviceFormat);
        [PreserveSig] int GetDevicePeriod(out long phnsDefaultDevicePeriod, out long phnsMinimumDevicePeriod);
        [PreserveSig] int Start();
        [PreserveSig] int Stop();
        [PreserveSig] int Reset();
        [PreserveSig] int SetEventHandle(IntPtr eventHandle);
        [PreserveSig] int GetService(ref Guid riid, [MarshalAs(UnmanagedType.IUnknown)] out object ppv);
    }

    [Guid("C8ADBD64-E71E-48a0-A4DE-185C395CD317"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IAudioCaptureClient {
        [PreserveSig] int GetBuffer(out IntPtr ppData, out uint pNumFramesToRead, out uint pdwFlags, out ulong pu64DevicePosition, out ulong pu64QPCPosition);
        [PreserveSig] int ReleaseBuffer(uint NumFramesRead);
        [PreserveSig] int GetNextPacketSize(out uint pNumFramesInNextPacket);
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct WAVEFORMATEX_CS {
        public ushort wFormatTag;
        public ushort nChannels;
        public uint nSamplesPerSec;
        public uint nAvgBytesPerSec;
        public ushort nBlockAlign;
        public ushort wBitsPerSample;
        public ushort cbSize;
    }

    public static void Run() {
        var en = (IMMDeviceEnumerator)(new MMDeviceEnumeratorComObject());
        IMMDevice dev;
        Marshal.ThrowExceptionForHR(en.GetDefaultAudioEndpoint(0, 0, out dev)); // eRender, eConsole
        Guid iidClient = new Guid("1CB9AD4C-DBFA-4c32-B178-C2F568A703B2");
        object objClient;
        Marshal.ThrowExceptionForHR(dev.Activate(ref iidClient, 23, IntPtr.Zero, out objClient));
        var client = (IAudioClient)objClient;
        IntPtr fmtPtr;
        Marshal.ThrowExceptionForHR(client.GetMixFormat(out fmtPtr));
        var wfx = Marshal.PtrToStructure<WAVEFORMATEX_CS>(fmtPtr);
        // AUDCLNT_SHAREMODE_SHARED = 0, AUDCLNT_STREAMFLAGS_LOOPBACK = 0x00020000
        Marshal.ThrowExceptionForHR(client.Initialize(0, 0x00020000u, 1000000, 0, fmtPtr, IntPtr.Zero));
        Guid iidCap = new Guid("C8ADBD64-E71E-48a0-A4DE-185C395CD317");
        object objCap;
        Marshal.ThrowExceptionForHR(client.GetService(ref iidCap, out objCap));
        var cap = (IAudioCaptureClient)objCap;
        Marshal.ThrowExceptionForHR(client.Start());

        Stream stdout = Console.OpenStandardOutput();
        // Write 8-byte header: sample_rate (uint32), channels (uint16), bits_per_sample (uint16)
        byte[] hdr = new byte[8];
        Buffer.BlockCopy(BitConverter.GetBytes(wfx.nSamplesPerSec), 0, hdr, 0, 4);
        Buffer.BlockCopy(BitConverter.GetBytes(wfx.nChannels), 0, hdr, 4, 2);
        Buffer.BlockCopy(BitConverter.GetBytes(wfx.wBitsPerSample), 0, hdr, 6, 2);
        stdout.Write(hdr, 0, 8);
        stdout.Flush();

        try {
            while (true) {
                uint pkt = 0;
                if (cap.GetNextPacketSize(out pkt) != 0) break;
                if (pkt == 0) { Thread.Sleep(8); continue; }
                while (pkt > 0) {
                    IntPtr dataPtr; uint frames; uint flags; ulong dp; ulong qp;
                    if (cap.GetBuffer(out dataPtr, out frames, out flags, out dp, out qp) != 0) break;
                    int byteCount = (int)(frames * wfx.nBlockAlign);
                    byte[] raw = new byte[byteCount];
                    if ((flags & 0x2) == 0 && dataPtr != IntPtr.Zero && byteCount > 0) {
                        Marshal.Copy(dataPtr, raw, 0, byteCount);
                    }
                    cap.ReleaseBuffer(frames);
                    // Convert float32/int16 mix frames -> mono int16
                    int ch = Math.Max(1, (int)wfx.nChannels);
                    byte[] monoBytes = new byte[frames * 2];
                    if (wfx.wBitsPerSample == 32) {
                        for (int i = 0; i < (int)frames; i++) {
                            float acc = 0f;
                            for (int c = 0; c < ch; c++) {
                                acc += BitConverter.ToSingle(raw, (i * ch + c) * 4);
                            }
                            float v = Math.Max(-1f, Math.Min(1f, acc / ch));
                            short s = (short)Math.Round(v * 32767f);
                            monoBytes[i * 2] = (byte)(s & 0xFF);
                            monoBytes[i * 2 + 1] = (byte)((s >> 8) & 0xFF);
                        }
                    } else if (wfx.wBitsPerSample == 16) {
                        for (int i = 0; i < (int)frames; i++) {
                            int acc = 0;
                            for (int c = 0; c < ch; c++) {
                                acc += BitConverter.ToInt16(raw, (i * ch + c) * 2);
                            }
                            short s = (short)(acc / ch);
                            monoBytes[i * 2] = (byte)(s & 0xFF);
                            monoBytes[i * 2 + 1] = (byte)((s >> 8) & 0xFF);
                        }
                    }
                    stdout.Write(monoBytes, 0, monoBytes.Length);
                    stdout.Flush();
                    if (cap.GetNextPacketSize(out pkt) != 0) break;
                }
            }
        } finally {
            try { client.Stop(); } catch {}
            Marshal.FreeCoTaskMem(fmtPtr);
        }
    }
}
'@
Add-Type -TypeDefinition $src -Language CSharp
[WasapiLoopbackCapturer]::Run()
"""


class WasapiLoopbackCaptureStream:
    """0%-GPU Windows Core Audio WASAPI Loopback capture helper (opt-in, deterministic owned-PID stop)."""

    def __init__(
        self,
        *,
        on_frame: Callable[[np.ndarray], None],
        target_rate: int = DEFAULT_SAMPLE_RATE,
        frame_ms: int = DEFAULT_FRAME_MS,
    ) -> None:
        self._on_frame = on_frame
        self._target_rate = int(target_rate)
        self._frame_samples = max(80, (self._target_rate * int(frame_ms)) // 1000)
        self._stop_ev = threading.Event()
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._error: str | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def worker_pid(self) -> int | None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            return int(proc.pid)
        return None

    @property
    def last_error(self) -> str | None:
        return self._error

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_ev.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="ek-wasapi-loopback")
        self._thread.start()

    def _run_loop(self) -> None:
        enc_cmd = base64.b64encode(_WASAPI_LOOPBACK_HELPER_PS1.encode("utf-16-le")).decode("ascii")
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
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=flags,
        )
        self._proc = proc
        try:
            assert proc.stdout is not None
            hdr = proc.stdout.read(8)
            if len(hdr) < 8:
                err_txt = (proc.stderr.read() if proc.stderr else b"").decode("utf-8", errors="replace")[:300]
                self._error = f"WASAPI loopback helper failed: {err_txt}"
                return
            src_rate, _src_ch, _src_bps = struct.unpack("<IHH", hdr)
            src_rate = max(8000, int(src_rate))
            read_samples = max(160, (src_rate * DEFAULT_FRAME_MS) // 1000)
            read_bytes = read_samples * 2
            carry = np.zeros(0, dtype=np.int16)
            while not self._stop_ev.is_set():
                chunk = proc.stdout.read(read_bytes)
                if not chunk:
                    break
                raw_i16 = np.frombuffer(chunk[: (len(chunk) & ~1)], dtype="<i2")
                resamp = resample_mono_pcm16(raw_i16, src_rate, self._target_rate, channels=1)
                if carry.size > 0:
                    resamp = np.concatenate([carry, resamp])
                pos = 0
                while pos + self._frame_samples <= resamp.size:
                    try:
                        self._on_frame(resamp[pos : pos + self._frame_samples].copy())
                    except Exception:
                        pass
                    pos += self._frame_samples
                carry = resamp[pos:]
        finally:
            self._terminate_proc()

    def _terminate_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.5)
        finally:
            for st in (proc.stdout, proc.stderr):
                if st is not None:
                    try:
                        st.close()
                    except Exception:
                        pass

    def stop(self, timeout_sec: float = 2.0) -> None:
        self._stop_ev.set()
        self._terminate_proc()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=timeout_sec)
        self._thread = None


# =============================================================================
# Cancellable In-Memory WinMM WaveOut Playback (Opt-In `play_audio=True` Only)
# =============================================================================


class WinMMWaveOutPlayer:
    """Zero-temp-file in-memory `winmm.dll` `waveOut` PCM player with instant Barge-In stop()."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hwave: wintypes.HANDLE | None = None
        self._cancel_ev = threading.Event()

    def play_wav_blocking(self, wav_bytes: bytes) -> bool:
        """Play PCM16 WAV bytes synchronously until finished or cancelled via `stop()`."""
        samples, sr, ch = parse_wav_pcm16(wav_bytes)
        if samples.size == 0:
            return True
        raw_bytes = samples.tobytes()
        winmm = _winmm()

        wfx = WAVEFORMATEX()
        wfx.wFormatTag = WAVE_FORMAT_PCM
        wfx.nChannels = int(ch)
        wfx.nSamplesPerSec = int(sr)
        wfx.wBitsPerSample = 16
        wfx.nBlockAlign = int(ch) * 2
        wfx.nAvgBytesPerSec = int(sr) * int(ch) * 2
        wfx.cbSize = 0

        self._cancel_ev.clear()
        hwave = wintypes.HANDLE(0)
        rc = winmm.waveOutOpen(ctypes.byref(hwave), WAVE_MAPPER, ctypes.byref(wfx), 0, 0, CALLBACK_NULL)
        if rc != MMSYSERR_NOERROR:
            return False

        with self._lock:
            self._hwave = hwave

        buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        hdr = WAVEHDR()
        hdr.lpData = ctypes.cast(buf, ctypes.c_char_p)
        hdr.dwBufferLength = len(raw_bytes)
        try:
            winmm.waveOutPrepareHeader(hwave, ctypes.byref(hdr), ctypes.sizeof(WAVEHDR))
            winmm.waveOutWrite(hwave, ctypes.byref(hdr), ctypes.sizeof(WAVEHDR))
            while not (hdr.dwFlags & WHDR_DONE):
                if self._cancel_ev.is_set():
                    winmm.waveOutReset(hwave)
                    break
                time.sleep(0.01)
            return not self._cancel_ev.is_set()
        finally:
            try:
                winmm.waveOutUnprepareHeader(hwave, ctypes.byref(hdr), ctypes.sizeof(WAVEHDR))
            except Exception:
                pass
            with self._lock:
                self._hwave = None
            try:
                winmm.waveOutClose(hwave)
            except Exception:
                pass

    def stop(self) -> None:
        """Immediately halt active audio playback for instant Barge-In."""
        self._cancel_ev.set()
        with self._lock:
            hwave = self._hwave
        if hwave:
            try:
                _winmm().waveOutReset(hwave)
            except Exception:
                pass
