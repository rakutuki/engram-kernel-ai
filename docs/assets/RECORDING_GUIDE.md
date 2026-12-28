[← English README](../../README.md) | [← 日本語 README](../../README.ja.md)

# 15-Second Demo Recording Guide / 15秒デモ収録ガイド

This guide provides a reproducible recipe to capture a crisp **15-second demo** (MP4 → palette-optimized GIF) showcasing `engram-kernel-ai` running on a Windows 11 Copilot+ PC (48 TOPS NPU).

本ガイドでは、Windows 11 Copilot+ PC（48 TOPS NPU）上で動作する `engram-kernel-ai` の**15秒デモ**（MP4 → 高画質パレット最適化 GIF）を再現性高く収録・変換する手順をまとめます。

---

## Target Storyboard (15 seconds) / 構成タイムライン（15秒）

| Time / 時間 | Scene / シーン | What to Show / 見せるポイント | Verified Metric / 実測値 |
| --- | --- | --- | --- |
| `0.0–3.0 s` | **1. Zero-Console Launch** | Double-click `START-ENGRAM-TRAY.bat` → Windows 11 tray icon appears with zero console window, open Cockpit at `http://127.0.0.1:18080/ui`. | 0 console windows, `< 2.0 GB` WS |
| `3.0–6.0 s` | **2. Live 2-Slot LoRA Hot-Swap** | In Cockpit, drag `Slot-A` (Persona) / `Slot-B` (Domain Skill) sliders or switch cartridge (`balanced` ⇄ `ultra-slim`). | **`0.013 ms`** LoRA swap (`compile_count = 1`) |
| `6.0–9.5 s` | **3. Spatial Screen OCR HUD** | Press **`Alt+Shift+T`** over a game or English app window → click-through transparent HUD renders translation without stealing focus. | **`55.0 ms`** warm average, **`0%` 3D-GPU** |
| `9.5–13.5 s` | **4. Streaming TTS & 2.5D Companion** | Speak or submit a query → sentence-streaming TTS starts speaking immediately while **`reverie-core`** 2.5D companion drives 50 Hz lip-sync. | **`867 ms`** first-audio-ready (`3.39×` faster) |
| `13.5–15.0 s` | **5. Closing Frame** | Briefly show Cockpit Live Metrics + NPU residency with clean idle overlay. | **`5.33×`** fewer `<30 FPS` drops |

---

## Capture Setup / 収録準備

1. **Resolution / 解像度**: Record a clean `1280×720` (16:9) region or full screen at `30 fps` (OBS Studio, Xbox Game Bar `Win+G`, or ShareX).
2. **Privacy Check / プライバシー確認**: Close any windows showing usernames, local file paths, LAN IP addresses, API keys, or personal notifications before recording.
3. **Warm Up First / 事前ウォームアップ**:
   - Run `START-ENGRAM-TRAY.bat` once beforehand so the NPU blob cache is already compiled.
   - Open a synthetic English game/UI window (e.g., a Godot demo or sample text window) to demonstrate `Alt+Shift+T` cleanly.
   - Optionally start companion **`reverie-core`** (`/avatar` overlay) if capturing the 2.5D lip-sync segment.
4. **Save Raw Clip / 元動画の保存**: Export the trimmed 15-second clip as `docs/assets/engram_demo_15s.mp4`.

---

## Exact `ffmpeg` Command (15s MP4 → Crisp GIF)

Generates a custom 256-color palette (`palettegen`) and applies Floyd-Steinberg-free Bayer/Sierra dithering (`paletteuse`) for sharp UI text and minimal banding under GitHub's README size budget:

カスタム 256 色パレット（`palettegen`）と `paletteuse` による 2 パス変換で、UI テキストのにじみを抑えながら GitHub README 向けの軽量・高画質 GIF を生成します。

```powershell
# 15-second MP4 -> crisp 960px wide, 15 fps GIF (single command with split filter)
ffmpeg -y -ss 0 -t 15 -i docs\assets\engram_demo_15s.mp4 `
  -vf "fps=15,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];[s1][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle" `
  -loop 0 docs\assets\engram_demo_15s.gif
```

### Size Tuning (Optional) / ファイルサイズ調整（任意）

If `engram_demo_15s.gif` exceeds ~8 MB, reduce width to `800` or frame rate to `12` / `max_colors=128`:

ファイルサイズが 8 MB を超える場合は、幅を `800`・FPS を `12`・色数を `128` に下げてください。

```powershell
ffmpeg -y -ss 0 -t 15 -i docs\assets\engram_demo_15s.mp4 `
  -vf "fps=12,scale=800:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle" `
  -loop 0 docs\assets\engram_demo_15s.gif
```

> **Note / 注意**: Keep large raw MP4 recordings outside Git if needed (`.gitignore` / GitHub Releases or release attachments work well for high-bitrate video), and commit only the optimized `engram_demo_15s.gif` when ready.
