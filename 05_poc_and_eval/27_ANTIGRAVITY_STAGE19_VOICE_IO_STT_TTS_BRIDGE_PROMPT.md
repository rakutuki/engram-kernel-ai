# Stage-19 (v0.5 Track 3): 0%-GPU Local Voice Input/Output Bridge — Mic & WASAPI Loopback VAD, Warm Local STT (`/v1/voice/stt/*`), Sentence-Streaming Zero-Duplicate TTS & 3D-Avatar Lip-Sync Envelope (`/v1/voice/tts/*` -> `/v1/hud/events`)

## 0. Background & Mission

With Stage-17 (`commit fca2874`) and Stage-18 (`commit df9ed43`, all **31/31 regression suites / 146 checks PASS**, `0 bytes` diff in `poc/ek_core/` across `v0.2.0 -> Stage-18`), `engram-kernel-ai` now delivers:
- **Brain & Translator (Stage-17)**: Triage-bypassed direct NPU translation (`/v1/translate`) + `prompt_lookup` (`+0 MB` RAM), Desktop `Arc Pro B70`-forged dual-core `skill_translate_ja_en.aimod` (`Slot-B`) composing at `Σα = 1.00` with `Slot-A` `persona_warm_partner.aimod`, `< 0.06 ms` `{Gn}`-anchored `DynamicGlossaryEngine` (`/v1/glossary/*`), and stateful live-stream cumulative revision (`/v1/translate/session`) emitting `committed_text` + `provisional_text` + duplicate-free **`tts_commit_delta`**.
- **Eyes & Overlay HUD / 3D-Avatar Bus (Stage-18)**: 0%-GPU Win32 in-memory capture + warm WinRT `Windows.Media.Ocr` (`~50–55 ms` warm OCR, `/v1/perception/*`), click-through `HudOverlayWindow` + opt-in hotkeys in `ek_tray.pyw`, and zero-PII SSE `HudEventBus` (`/v1/hud/events` carrying `source_bbox`, `gaze_target_xy`, `emotion_hint`, and `tts_commit_delta`).

Now we enter **Stage-19 (`v0.5` Track 3 / Phase C — "Ears & Mouth: Local Voice STT/TTS & 3D-Avatar Lip-Sync Bridge")**, completing the `v0.5` sensory & simultaneous-interpretation trilogy per `08_manuals/04_TRANSLATION_GLOSSARY_AND_SPECULATIVE_TURBO_SPEC.md` §1, §4 & §5:

1. **Important Verified Environment Facts on This Windows 11 PC**:
   - `poc\.venv` has **`numpy=True`, `scipy=True`, `openvino_genai.WhisperPipeline` (`2026.5.1`)**, and **NO `sounddevice`/`pyaudio`/`winrt`/`onnxruntime`** (`0` `pip` installs are allowed!).
   - Windows 11 `.NET System.Speech.Recognition.SpeechRecognitionEngine::InstalledRecognizers()` natively has **BOTH `ja-JP` (`MS-1041-80-DESK`) and `en-US` (`MS-1033-80-DESK`)** offline desktop speech recognizers installed on the OS!
   - Windows 11 `Windows.Media.SpeechSynthesis.SpeechSynthesizer::AllVoices` natively has fast OneCore voices for **BOTH `ja-JP` (`Microsoft Ayumi`, `Microsoft Haruka`, `Microsoft Ichiro`) and `en-US` (`Microsoft David`, `Microsoft Zira`, `Microsoft Mark`)**!
   - **Critical Popup Guard**: SAPI5 (`System.Speech.Synthesis.SpeechSynthesizer`) on this PC also lists third-party `CeVIO-AI-*` voices alongside `Microsoft Haruka Desktop` / `David Desktop` / `Zira Desktop`. Default synthesis and ALL automated tests/benchmarks MUST select fast non-popup **`Microsoft *` WinRT OneCore / Desktop voices** by default, and MUST NEVER instantiate or select third-party `CeVIO-*` SAPI voices unless the caller explicitly passes a matching `voice_hint` (because invoking SAPI `CeVIO-*` launches the external CeVIO Editor GUI!).

2. **0%-GPU Audio Capture (Mic + WASAPI Loopback) & Pure-Python/NumPy VAD (`poc/poc_a_router/voice_audio_vad.py`)**:
   - Enumerate Windows audio input/output devices via `winmm.dll` (`waveInGetNumDevs`/`waveInGetDevCapsW`, `waveOutGetNumDevs`/`waveOutGetDevCapsW`) + Core Audio / WASAPI Loopback availability metadata (with `scrub_pii_text` on all device names).
   - Implement low-latency 16 kHz mono 16-bit PCM `FrameVADSegmenter` (`< 0.5 ms` per 20 ms frame, `0%` 3D-GPU impact) emitting rolling partial chunks (`is_utterance_end=False`) and silence-bounded final utterances (`is_utterance_end=True`) directly compatible with Stage-17 `/v1/translate/session`, plus opt-in live background capture (`winmm` `waveIn` Mic capture & Windows Core Audio WASAPI Loopback helper).

3. **Warm Low-Latency Local STT Bridge (`poc/poc_a_router/voice_stt_bridge.py`, `/v1/voice/stt/*`)**:
   - **Tier-1 (Optional OpenVINO Whisper if cached locally)**: If a local OpenVINO Whisper model directory exists under `poc/.cache/ov_whisper/` (or configured path), support zero-GPU `openvino_genai.WhisperPipeline` (`CPU` / `NPU`).
   - **Tier-2 (Guaranteed Zero-Download OS-Native Warm Worker)**: Persistent warm `powershell.exe -NoProfile` (`CREATE_NO_WINDOW`) stdio JSONL worker hosting `System.Speech.Recognition.SpeechRecognitionEngine` (`en-US` `MS-1033-80-DESK` and `ja-JP` `MS-1041-80-DESK` preloaded once at startup, accepting raw-Deflate `Z:` base64 in-memory PCM16 WAV streams via `SetInputToWaveStream(MemoryStream)`, `0` temp files on disk, deterministic owned-PID shutdown in `close()`).

4. **Sentence-Streaming Zero-Duplicate Local TTS & 3D-Avatar Lip-Sync Envelope (`poc/poc_a_router/voice_tts_bridge.py`, `/v1/voice/tts/*`)**:
   - Consume **ONLY `tts_commit_delta`** (never re-speaking `provisional_text` revisions!) with instant **Barge-In / Stop (`POST /v1/voice/tts/stop`)**.
   - Implement `WarmLocalTtsWorker` (`CREATE_NO_WINDOW`, owned-PID shutdown in `close()`) keeping `Windows.Media.SpeechSynthesis.SpeechSynthesizer` (`Microsoft Ayumi`/`Haruka`/`Ichiro` & `Microsoft David`/`Zira`/`Mark`) warm and synthesizing directly to an **in-memory RIFF PCM16 WAV stream (`0` disk files)**, with optional local loopback adapter hook (`127.0.0.1` VOICEVOX / OpenAI-speech compatible) falling back cleanly to warm WinRT OneCore TTS.
   - Compute a 50 Hz normalized mouth-openness RMS envelope (`rms_envelope_50hz: list[float]`, `duration_ms`, `peak_dbfs`) in `< 1.0 ms` from every synthesized WAV buffer and broadcast `HudOverlayEvent(event_type="tts_speech", audio_meta={...})` over Stage-18's `/v1/hud/events` SSE bus so `reverie-core` / 3D VRM avatars drive lip-sync blendshapes & speech bubbles out of the box!

## 1. Non-Negotiable Hard Invariants

1. **Layer-0 (`poc/ek_core/`) 0-Byte Diff & Zero-Dependency Freeze**:
   - `git diff v0.2.0 -- poc/ek_core/` and `git diff -- poc/ek_core/` MUST remain **0 bytes**.
   - Add **0** extra packages to `poc\.venv`.
   - All `75/75` Stage-8 `.aimod` files AND all `51/51` official `runtime/mods_shelf/` `.aimod` files MUST remain SHA-256 identical, and `runtime/gateway_config.json` MUST remain untouched by tests/benchmarks.
2. **Silent Zero-Popup Automated Runs, Handle-Leak Immunity, Loopback Security & Zero-PII**:
   - **Zero Speaker Noise & Zero GUI Popups in Tests/Benchmarks**: `--self-check` and `--live-npu-bench` MUST run with `play_audio=False` and Microsoft OneCore/Desktop voices only — synthesizing and verifying real in-memory PCM16 WAV waveforms, acoustic STT recognition, 48 TOPS NPU translation, and 50 Hz lip-sync envelopes with **`0` audible sound** and **`0` visible windows**.
   - **Loopback-only (`127.0.0.1` / `::1` -> `HTTP 403` otherwise)** on all `/v1/voice/*` endpoints.
   - **Strict Zero-PII & Zero Persistent Audio Files**: Never persist raw captured audio or TTS `.wav` files to disk or git; scrub all device labels, transcripts, and HUD events via `scrub_pii_text` / `scrub_pii_obj`.
   - **0 GDI / USER / Audio Handle Leaks & 0 Orphan Workers**: Verify `0` leaked GDI/USER handles across 50 voice/HUD cycles, and deterministically terminate ONLY owned warm STT/TTS `powershell.exe` worker PIDs in `close()` (never blanket `taskkill`).
   - **0** private LAN IPs, OS usernames, or Simplified-CN characters in any added/modified repository file (`PRIVATE_IP_RE == 0` hits); keep single-file `ui_cockpit.html` `< 116 KB` with `0` external CDN / `0` `http(s)://` literals.

## 2. Step-by-Step Implementation & Execution Plan

### Track 19-1: Audio Topology, In-Memory WAV/Lip-Sync Codec & `FrameVADSegmenter` (`poc/poc_a_router/voice_audio_vad.py`)
1. Implement `list_audio_devices()` via `winmm.dll` `ctypes` (`waveIn` / `waveOut` device caps, PII-scrubbed names, loopback support descriptor).
2. Implement pure-stdlib + `numpy` PCM16 WAV utilities: `pcm16_to_wav_bytes`, `parse_wav_pcm16`, `resample_mono_pcm16` (to 16 kHz mono), and `compute_lipsync_rms_envelope(wav_or_pcm, fps=50) -> {duration_ms, sample_rate, peak_dbfs, active_ratio, rms_envelope_50hz}`.
3. Implement `FrameVADSegmenter` (20 ms frame energy + adaptive noise floor + onset/hangover hysteresis, emitting rolling partial chunks and `is_utterance_end=True` final utterance segments in `< 0.5 ms` per frame).

### Track 19-2: Warm Local STT & Warm Zero-Duplicate TTS + 3D Lip-Sync Workers (`poc/poc_a_router/voice_stt_bridge.py`, `poc/poc_a_router/voice_tts_bridge.py`)
1. **`WarmLocalSttWorker` (`voice_stt_bridge.py`)**:
   - Auto-detect optional cached `openvino_genai.WhisperPipeline` (`poc/.cache/ov_whisper/`) if present; otherwise run persistent warm `System.Speech.Recognition.SpeechRecognitionEngine` (`en-US` and `ja-JP` preloaded with `DictationGrammar` + dynamic glossary phrase hints boost!) over raw-Deflate `Z:` base64 stdin/stdout JSONL (`CREATE_NO_WINDOW`, owned-PID cleanup in `close()`).
   - Notice: Allowing optional phrase-list grammar hints from `DynamicGlossaryEngine` (`GrammarBuilder` / `Choices` alongside `DictationGrammar`) dramatically boosts recognition accuracy on domain/technical/game sentences while remaining 100% zero-download offline!
2. **`WarmLocalTtsWorker` & Barge-In Queue (`voice_tts_bridge.py`, `hud_event_bus.py`)**:
   - Keep `Windows.Media.SpeechSynthesis.SpeechSynthesizer` warm in a persistent `CREATE_NO_WINDOW` worker (`SynthesizeTextToStreamAsync` -> raw-Deflate `Z:` base64 in-memory RIFF WAV return, defaulting strictly to `Microsoft *` `ja-JP` / `en-US` OneCore voices).
   - Extend `HudOverlayEvent` (`hud_event_bus.py`) backward-compatibly with optional `audio_meta: dict[str, Any] | None = None` (`{duration_ms, voice_name, lang, rms_envelope_50hz}`), and provide cancellable async playback (`play_audio=True` via `winmm` `PlaySoundW(SND_MEMORY | SND_ASYNC)` or `waveOut`, stopped instantaneously by `POST /v1/voice/tts/stop` -> `PlaySoundW(None, None, 0)` + queue drain!).

### Track 19-3: Unified Voice Duplex Service, Daemon Endpoints, Tray Hotkeys & Cockpit Panel (`poc/poc_a_router/voice_io_service.py`, `ek_daemon.py`, `ek_tray.pyw`, `ui_cockpit.html`)
1. **Loopback-Only Endpoints in `ek_daemon.py`** (and clean `self._voice.close()` in `ResidentKernelRuntime.close()`):
   - `GET /v1/voice/status`
   - `POST /v1/voice/stt/transcribe` (`{audio_wav_base64, lang="auto"|"en"|"ja", hint_phrases=None}`)
   - `POST /v1/voice/tts/speak` (`{text, lang="auto"|"ja"|"en", voice_hint="", rate=0, play_audio=False, include_wav_base64=False, emit_hud=True, speaker_label="", persona_id="", style_mode="literal_clean", emotion_hint=None}`)
   - `POST /v1/voice/tts/stop`
   - `POST /v1/voice/duplex_step` (`{session_id="voice_default", audio_wav_base64=None, override_stt_text=None, source_lang="auto", target_lang="ja"|"en", is_utterance_end=True, mode="session"|"oneshot", style_mode="literal_clean"|"persona_explain", scopes=None, hint_phrases=None, speak_tts=True, play_audio=False, include_tts_wav_base64=False, emit_hud=True}`):
     - Acoustic WAV -> Warm STT -> Stage-17 `translate_session_chunk` (`mode="session"`, speaking **ONLY** non-empty `tts_commit_delta` so zero words are ever spoken twice!) or `translate_oneshot` (`mode="oneshot"`, supporting `persona_explain` warm partner voice) -> Warm TTS WAV + 50 Hz `rms_envelope_50hz` -> `/v1/hud/events` SSE broadcast!
   - `POST /v1/voice/capture/start` & `POST /v1/voice/capture/stop`: Opt-in live Mic / WASAPI Loopback capture controller feeding `FrameVADSegmenter` -> `duplex_step`.
2. **Tray (`ek_tray.pyw`) & Cockpit (`ui_cockpit.html` `< 116 KB`, `0` CDN)**:
   - Add `Voice Capture Active (Alt+Shift+V)` and `TTS Audio Mute (Alt+Shift+M)` to `ek_tray.pyw` menu + opt-in `--enable-hotkeys` (disabled in `--headless-self-check`, graceful non-fatal conflict handling, `UnregisterHotKey` on exit).
   - Add a compact **`Voice STT / TTS & 3D Lip-Sync`** sub-panel in `ui_cockpit.html`'s `Translate & Glossary` tab (voice engine status, 1-click silent TTS + visual 50 Hz lip-sync envelope bars, barge-in Stop button; update Cockpit `< 116 KB` size assertions across Suites #28–#31 consistently).

### Track 19-4: Silent Real-Waveform 48 TOPS NPU E2E Benchmark, Docs Sync & Suite #32 (`32/32` Suites / `151` Checks PASS)
1. **Real 48 TOPS NPU Acoustic E2E Benchmark (`poc/poc_a_router/run_stage19_voice_io_stt_tts_bridge.py --live-npu-bench`, `play_audio=False` -> `0` speaker noise)**:
   - **Bench 1 (Warm WinRT OneCore TTS + 50 Hz Lip-Sync Envelope Latency)**: Cold vs 5-run warm `ja-JP` & `en-US` synthesis (`play_audio=False`), verifying valid in-memory PCM16 WAV headers, non-zero `rms_envelope_50hz`, and warm TTS `< 180 ms`.
   - **Bench 2 (Real Acoustic Waveform -> Warm STT -> 48 TOPS NPU Cumulative Session -> Zero-Duplicate `tts_commit_delta` TTS + SSE)**: Synthesize real `en-US` speech WAV chunks in memory (`play_audio=False`), feed the raw WAV waveforms into `POST /v1/voice/duplex_step` (`mode="session"`, `target_lang="ja"`) on the real 48 TOPS `Intel(R) AI Boost` NPU, and verify accurate acoustic STT recognition, cumulative JA translation, **0 duplicate TTS segments**, and live `GET /v1/hud/events` (`event_type="tts_speech"`) delivery with `rms_envelope_50hz` in `< 20 ms`.
   - **Bench 3 (Partner Voice Acoustic Duplex `persona_explain` + Dynamic Glossary)**: Feed an acoustic English WAV utterance containing glossary terms into `duplex_step` (`mode="oneshot"`, `style_mode="persona_explain"`, `Slot-A persona_warm_partner` + `Slot-B skill_translate_ja_en`) on 48 TOPS NPU -> verify 100% glossary adherence, warm partner voice, `0` Simplified-CN chars, and valid `ja-JP` TTS + lip-sync envelope.
   - **Bench 4 (50-Cycle VAD/Envelope/Handle-Leak, Barge-In Stop & Owned STT/TTS Worker PID Cleanup Audit)**: Verify `FrameVADSegmenter` boundary accuracy, `POST /v1/voice/tts/stop` instant flush, `0` GDI/USER handle leaks across 50 cycles, and `0` orphan `powershell.exe` worker PIDs after `runtime.close()`.
2. **Suite #32 (`--self-check`, 5 fast deterministic checks), Spec Sync & Full 32/32 Regression Pass**:
   - Update `08_manuals/04_TRANSLATION_GLOSSARY_AND_SPECULATIVE_TURBO_SPEC.md` briefly to note Stage-17/18/19 (`v0.5` trilogy) implementation completion and actual endpoints (`/v1/translate*`, `/v1/glossary/*`, `/v1/perception/*`, `/v1/hud/*`, `/v1/voice/*`).
   - Run **all 32/32 regression suites (`151` checks)** confirming `100%` exit code `0`, `poc/ek_core/` `0-byte` diff, `75/75` Stage-8 + `51/51` official shelf `.aimod` SHA-256 invariance, Desktop `:8080/health == 200`, `HKCU\...\Run` clean, and `PRIVATE_IP_RE == 0`.
   - Write the complete Japanese audit report to `05_poc_and_eval/results/STAGE19_VOICE_IO_STT_TTS_BRIDGE_AUDIT.md` (leave uncommitted for review).

※進捗ログ・最終完了報告・監査レポート（`STAGE19_VOICE_IO_STT_TTS_BRIDGE_AUDIT.md`）の解説本文はすべて日本語で出力してください。
