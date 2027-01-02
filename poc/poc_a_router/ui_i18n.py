"""Zero-dependency bilingual (`ja` <-> `en`) UI localization & persistent preferences.

Shared across:
  - Native Desktop Cockpit GUI (`poc/poc_a_router/ek_gui.pyw`)
  - Win32 System Tray Supervisor (`poc/poc_a_router/ek_tray.pyw`)
  - Micro-daemon `/v1/ui/prefs` endpoint (`poc/poc_a_router/ek_daemon.py`)

Uses Python stdlib only (`ctypes`, `json`, `locale`, `os`, `pathlib`, `sys`, `uuid`).
"""

from __future__ import annotations

import ctypes
import json
import locale
import os
import sys
import uuid
from pathlib import Path
from typing import Any, Mapping

SUPPORTED_LANGS: tuple[str, ...] = ("ja", "en")
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[2]
UI_PREFS_REL_PATH = Path("runtime") / "ui_prefs.json"

STRINGS: dict[str, dict[str, str]] = {
    "ja": {
        # Window & header
        "app_title": "Engram Kernel Cockpit — ローカル NPU AI コントロール",
        "brand_title": "engram-kernel-ai v1.0.0",
        "brand_subtitle": "ネイティブ常駐コックピット",
        "lang_toggle_btn": "日本語 | EN",
        "status_starting": "起動中 / LOADING",
        "status_online": "稼働中",
        "status_offline": "停止中 / OFFLINE",
        "status_error": "エラー / ERROR",
        "boot_banner_title": "NPU コアをロード中... {elapsed:.1f}秒 (初回は20〜30秒かかります)",
        "boot_banner_warmup": "NPU プリフィルをウォームアップ中... {elapsed:.1f}秒",
        "boot_banner_connecting": "Engram デーモンへ接続中... {elapsed:.1f}秒",
        "boot_banner_error": "コアの起動に失敗しました: {error}",
        "btn_start_daemon": "デーモンを起動",
        "footer_tray_note": "ウィンドウを閉じてもタスクトレイ常駐は継続します（UIメモリ 0 MB へ完全解放）",
        "footer_port_info": "ローカル接続: {url} · ブラウザ不要ネイティブ GUI",
        # Tab titles
        "tab_overview": "概要・コア制御",
        "tab_mods": "Mod管理・ミキサー",
        "tab_vault": "SSD書庫 (Deep Vault)",
        "tab_translate": "翻訳・用語集",
        "tab_doctor": "診断・詳細ツール",
        "tab_jobs": "非同期ジョブ (Track C)",
        # Tab 1: Overview & Core
        "sec_core_profile": "コアプロファイル切替 (Tier-S NPU / Tier-M GPU · 再起動不要)",
        "btn_core_balanced": "Balanced 28L (NPU · 1.52B)",
        "btn_core_ultraslim": "Ultra-Slim 24L (NPU ゲーム · ~40 tok/s)",
        "btn_core_tier_m_4b": "Tier-M 4B (36L GPU · 16K窓)",
        "btn_core_tier_m_8b": "Tier-M 8B (36L dGPU · 16K窓)",
        "lbl_core_switching": "コアを切替中です...",
        "lbl_core_active": "現在のコア: {profile} · {device} · RAM {ram_mb:.0f} MB · 装着 Mod {mods}件",
        "lbl_v1_telemetry": "ABI v{abi} / Schema v{schema} · Engram: {engram} · Track C: 実行中 {active} / 待機通知 {pending}",
        "sec_runtime_toggles": "リアルタイム機能 & ショートカット操作",
        "chk_auto_game": "自動ゲーム連動 (AutoGameWatcher: 3D起動時に 24L へ自動退避)",
        "chk_turbo": "Turbo 投機デコード (Prompt-Lookup 高速化)",
        "chk_hud_note": "透過 HUD 表示 (Alt+Shift+H でトレイから切替 / 下ボタンで即時消去)",
        "btn_clear_hud": "HUD 表示を消去",
        "chk_voice_capture": "音声通訳キャプチャ (Alt+Shift+V)",
        "chk_tts_mute": "TTS 読み上げミュート (Alt+Shift+M)",
        "btn_ocr_now": "今すぐ画面 OCR 翻訳 (Alt+Shift+T)",
        "sec_quick_chat": "クイック NPU テストプロンプト",
        "chat_placeholder": "メッセージを入力して Enter または送信をクリック...",
        "btn_send": "送信",
        "chat_sending": "NPU 推論中...",
        "chat_ready_hint": "ブラウザを開かずにローカル NPU コアの応答と速度をテストできます。",
        # Tab 2: Mod Shelf & Mixer
        "sec_mod_shelf": "Mod 本棚 & 装着状態 (.aimod カートリッジ)",
        "col_mod_id": "Mod ID",
        "col_mod_name": "表示名",
        "col_mod_tier": "状態",
        "col_mod_mode": "方式",
        "btn_mod_mount": "マウント (装着)",
        "btn_mod_unmount": "アンマウント (解除)",
        "btn_mod_refresh": "再読み込み",
        "btn_mod_lint": "8ゲート診断 (lint-mod)",
        "btn_mod_import": ".aimod.zip を追加",
        "msg_lint_pass": "lint-mod 合格 ({passed}/{total} ゲート · {mod_id})",
        "msg_lint_fail": "lint-mod 要修正 ({passed}/{total} ゲート · {failed})",
        "sec_lora_mixer": "2-Slot LoRA & Control Vector ライブミキサー",
        "lbl_slot_a": "Slot-A (人格・言語): {name}",
        "lbl_slot_b": "Slot-B (専門スキル): {name}",
        "lbl_cvec": "Control Vector 強度: {name}",
        "lbl_slot_empty": "未装着",
        "lbl_lora_budget": "合計バジェット Σα = {total:.2f} / 1.05 ({band})",
        "band_safe": "安全圏",
        "band_caution": "注意域",
        "band_over": "過増幅注意",
        "btn_apply_mixer": "適用",
        "btn_normalize_budget": "予算正規化 (Σα≤1.00)",
        "msg_import_ok": "純粋データ検疫を通過して導入しました: {mod_id}",
        "msg_import_err": "インポートに失敗しました: {error}",
        # Tab 3: Translate & Glossary
        "sec_quick_translate": "高速 日⇄英 翻訳 (Triage バイパス直通)",
        "lbl_tr_dir": "翻訳方向:",
        "dir_en_ja": "英語 → 日本語 (EN → JA)",
        "dir_ja_en": "日本語 → 英語 (JA → EN)",
        "btn_translate": "翻訳する",
        "lbl_tr_input": "原文:",
        "lbl_tr_output": "訳文:",
        "tr_working": "翻訳中...",
        "sec_glossary": "動的用語集 (Dynamic Glossary · <0.1 ms 適用)",
        "col_gl_src": "原語",
        "col_gl_tgt": "訳語",
        "col_gl_scope": "スコープ",
        "lbl_gl_src": "原語:",
        "lbl_gl_tgt": "訳語:",
        "lbl_gl_scope": "スコープ:",
        "btn_gl_add": "用語を追加",
        "btn_gl_delete": "選択を削除",
        # Tab 4: Setup Doctor & Tools
        "sec_doctor": "Setup Doctor 6項目システム診断",
        "col_doc_check": "診断項目",
        "col_doc_status": "判定",
        "col_doc_summary": "詳細",
        "btn_doctor_refresh": "再診断",
        "sec_tools": "ログ & 詳細オーサリングツール",
        "btn_open_log": "デーモンログを開く (ek_daemon.log)",
        "btn_open_web_studio": "ブラウザで Web Mod Studio (/ui) を開く",
        "lbl_tools_hint": "カートリッジの新規鍛造・Colab バンドル出力・X-Ray 詳細監視には Web Mod Studio (/ui) をご利用ください。",
        # Generic messages
        "msg_action_ok": "完了しました",
        "msg_daemon_not_ready": "コア起動中のため少々お待ちください。",
        "msg_daemon_starting_launched": "Engram トレイ常駐デーモンを起動しました...",
        "msg_select_mod": "操作する Mod を一覧から選択してください。",
        "msg_select_glossary": "削除する用語を一覧から選択してください。",
        "msg_empty_glossary": "原語と訳語の両方を入力してください。",
        # Tray supervisor labels & tooltips
        "tray_open_gui": "Engram 管理画面を開く",
        "tray_open_web_ui": "ブラウザで Web Mod Studio (/ui) を開く",
        "tray_translate_screen": "今すぐ画面 OCR 翻訳 (Alt+Shift+T)",
        "tray_toggle_hud": "透過 HUD オーバーレイ表示 (Alt+Shift+H)",
        "tray_voice_capture": "音声通訳キャプチャ (Alt+Shift+V)",
        "tray_tts_mute": "TTS 読み上げミュート (Alt+Shift+M)",
        "tray_core_balanced": "コア: Balanced (28L 汎用 · 1.52B)",
        "tray_core_ultraslim": "コア: Ultra-Slim (24L ゲーム共存 · ~40 tok/s)",
        "tray_core_tier_m_4b": "コア: Tier-M 4B (36L GPU · 16K窓)",
        "tray_core_tier_m_8b": "コア: Tier-M 8B (36L dGPU · 16K窓)",
        "tray_auto_game": "3D ゲーム自動連動 (Ultra-Slim へ退避)",
        "tray_turbo": "Turbo 投機デコード ({mode})",
        "tray_lang_toggle": "表示言語: 日本語 ⇄ English",
        "tray_open_log": "デーモンログを開く (ek_daemon.log)",
        "tray_run_at_login": "Windows ログイン時に自動起動",
        "tray_restart_daemon": "NPU デーモンを再起動",
        "tray_quit": "Engram Kernel を終了",
        "tray_tip_starting": "Engram Kernel [:{port}] NPU 起動中...",
        "tray_tip_switching": "Engram Kernel [:{port}] コア切替中...",
        "tray_tip_offline": "Engram Kernel [:{port}] 停止中 / エラー",
        "tray_tip_stopped": "Engram Kernel [:{port}] 停止 (exit {rc})",
        # Stage-24: SSD Deep Vault panel
        "sec_vault_status": "SSD Deep Vault (オンデマンド Sparse MoE 知識庫)",
        "vault_state_asleep": "待機中 (0 MB)",
        "vault_state_starting": "起動中...",
        "vault_state_ready": "ウォーム待機 ({mb:.0f} MB)",
        "vault_state_querying": "書庫参照中 ({mb:.0f} MB)",
        "vault_profile_desktop": "Desktop Boost · {accel} ({cap} MB上限)",
        "vault_profile_game": "Game-Safe {cap_gb:.1f}GB (CPU専用・即時解放)",
        "vault_accel_hybrid_cmoe": "Arc 140V + CPU MoE",
        "vault_accel_cpu_only": "CPU mmap専用",
        "vault_accel_full_gpu": "GPU全層",
        "vault_summary_line": "モード: {mode} · プリセット: {preset} · 参照 {queries}回 · 結晶化 {chunks}チャンク · 浄化 {sanitized}回",
        "btn_vault_evict": "今すぐメモリ解放 (0 MB)",
        "btn_vault_refresh": "トピック更新",
        "sec_vault_topics": "自動結晶化トピック一覧 (99_user_crystallized)",
        "col_vault_slug": "トピック ID",
        "col_vault_title": "タイトル",
        "col_vault_chunks": "チャンク数",
        "col_vault_preview": "プレビュー",
        "btn_vault_export": ".aimod 書き出し",
        "btn_vault_promote": "独立 Mod 昇格 (Promote)",
        "btn_vault_forget": "忘れる (削除)",
        "msg_vault_select_topic": "操作するトピックを一覧から選択してください。",
        "msg_vault_evicted": "書庫ワーカーを解放しました (RAM 0.0 MB)",
        "msg_vault_exported": "独立カートリッジとして書き出しました: {mod_id}",
        "msg_vault_promoted": "独立 Mod へ昇格・検疫完了: {mod_id}",
        "msg_vault_forgotten": "トピックを削除しました: {slug}",
        # Stage-35/36: Track C Async Dual-Brain Jobs panel
        "sec_jobs_status": "Track C 非同期デュアルブレイン・ジョブ & Turn-Taking Gate",
        "lbl_turn_taking": "Turn-Taking Gate: モード {mode} · VAD {vad} · TTS {tts} · 待機通知 {pending}件",
        "btn_jobs_refresh": "一覧更新",
        "btn_job_cancel": "選択ジョブをキャンセル",
        "btn_jobs_flush": "完了通知をフラッシュ",
        "col_job_id": "ジョブ ID",
        "col_job_state": "状態",
        "col_job_lane": "レーン",
        "col_job_progress": "進捗サマリ",
        "msg_select_job": "操作するジョブを一覧から選択してください。",
        "msg_job_cancelled": "ジョブをキャンセルしました: {job_id}",
        "msg_jobs_flushed": "完了通知をフラッシュしました ({count}件)",
    },
    "en": {
        # Window & header
        "app_title": "Engram Kernel Cockpit — Local NPU AI Control",
        "brand_title": "engram-kernel-ai v1.0.0",
        "brand_subtitle": "Native Desktop Cockpit",
        "lang_toggle_btn": "EN | 日本語",
        "status_starting": "LOADING / 起動中",
        "status_online": "ONLINE",
        "status_offline": "OFFLINE",
        "status_error": "ERROR",
        "boot_banner_title": "Loading NPU Core... {elapsed:.1f}s (takes ~20-30s on cold start)",
        "boot_banner_warmup": "Warming up NPU prefill cache... {elapsed:.1f}s",
        "boot_banner_connecting": "Connecting to Engram daemon... {elapsed:.1f}s",
        "boot_banner_error": "Core startup failed: {error}",
        "btn_start_daemon": "Start Daemon",
        "footer_tray_note": "Closing this window keeps Engram resident in the system tray (frees 100% UI RAM)",
        "footer_port_info": "Local loopback: {url} · Zero-Browser Native GUI",
        # Tab titles
        "tab_overview": "Overview & Core",
        "tab_mods": "Mod Shelf & Mixer",
        "tab_vault": "SSD Deep Vault",
        "tab_translate": "Translate & Glossary",
        "tab_doctor": "Setup Doctor & Tools",
        "tab_jobs": "Async Jobs (Track C)",
        # Tab 1: Overview & Core
        "sec_core_profile": "Core Profile Switch (Tier-S NPU / Tier-M GPU · Zero Restart)",
        "btn_core_balanced": "Balanced 28L (NPU · 1.52B)",
        "btn_core_ultraslim": "Ultra-Slim 24L (NPU Gaming · ~40 tok/s)",
        "btn_core_tier_m_4b": "Tier-M 4B (36L GPU · 16K ctx)",
        "btn_core_tier_m_8b": "Tier-M 8B (36L dGPU · 16K ctx)",
        "lbl_core_switching": "Switching core profile...",
        "lbl_core_active": "Active Core: {profile} · {device} · RAM {ram_mb:.0f} MB · {mods} Mods",
        "lbl_v1_telemetry": "ABI v{abi} / Schema v{schema} · Engram: {engram} · Track C: {active} active / {pending} pending",
        "sec_runtime_toggles": "Runtime Features & Quick Actions",
        "chk_auto_game": "Auto Game Mode (AutoGameWatcher: shift to 24L during 3D games)",
        "chk_turbo": "Turbo Speculative Decoding (Prompt-Lookup)",
        "chk_hud_note": "Transparent HUD Overlay (Alt+Shift+H via tray / clear button below)",
        "btn_clear_hud": "Clear HUD Banner",
        "chk_voice_capture": "Voice Interpreter Capture (Alt+Shift+V)",
        "chk_tts_mute": "TTS Read-Aloud Muted (Alt+Shift+M)",
        "btn_ocr_now": "Translate Screen OCR Now (Alt+Shift+T)",
        "sec_quick_chat": "Quick NPU Test Prompt",
        "chat_placeholder": "Type a prompt and press Enter or click Send...",
        "btn_send": "Send",
        "chat_sending": "Running NPU inference...",
        "chat_ready_hint": "Test your local NPU core immediately without opening a browser or CLI.",
        # Tab 2: Mod Shelf & Mixer
        "sec_mod_shelf": "Mod Shelf & Active Cartridges (.aimod)",
        "col_mod_id": "Mod ID",
        "col_mod_name": "Display Name",
        "col_mod_tier": "Status",
        "col_mod_mode": "Mode",
        "btn_mod_mount": "Mount",
        "btn_mod_unmount": "Unmount",
        "btn_mod_refresh": "Refresh",
        "btn_mod_lint": "8-Gate Lint",
        "btn_mod_import": "Import .aimod.zip",
        "msg_lint_pass": "lint-mod PASS ({passed}/{total} gates · {mod_id})",
        "msg_lint_fail": "lint-mod FAIL ({passed}/{total} gates · {failed})",
        "sec_lora_mixer": "2-Slot LoRA & Control Vector Live Mixer",
        "lbl_slot_a": "Slot-A (Persona / Lang): {name}",
        "lbl_slot_b": "Slot-B (Domain Skill): {name}",
        "lbl_cvec": "Control Vector Weight: {name}",
        "lbl_slot_empty": "Empty",
        "lbl_lora_budget": "Combined Budget Σα = {total:.2f} / 1.05 ({band})",
        "band_safe": "Safe",
        "band_caution": "Caution",
        "band_over": "Over-Amplified",
        "btn_apply_mixer": "Apply",
        "btn_normalize_budget": "Normalize (Σα≤1.00)",
        "msg_import_ok": "Pure-data verified and imported: {mod_id}",
        "msg_import_err": "Import failed: {error}",
        # Tab 3: Translate & Glossary
        "sec_quick_translate": "Fast JA ⇄ EN Translation (Triage-Bypass Direct)",
        "lbl_tr_dir": "Direction:",
        "dir_en_ja": "English → Japanese (EN → JA)",
        "dir_ja_en": "Japanese → English (JA → EN)",
        "btn_translate": "Translate",
        "lbl_tr_input": "Source:",
        "lbl_tr_output": "Translation:",
        "tr_working": "Translating...",
        "sec_glossary": "Dynamic Glossary (<0.1 ms Anchoring)",
        "col_gl_src": "Source",
        "col_gl_tgt": "Target",
        "col_gl_scope": "Scope",
        "lbl_gl_src": "Source:",
        "lbl_gl_tgt": "Target:",
        "lbl_gl_scope": "Scope:",
        "btn_gl_add": "Add Entry",
        "btn_gl_delete": "Delete Selected",
        # Tab 4: Setup Doctor & Tools
        "sec_doctor": "Setup Doctor (6-Check Diagnostics)",
        "col_doc_check": "Check",
        "col_doc_status": "Status",
        "col_doc_summary": "Summary",
        "btn_doctor_refresh": "Refresh",
        "sec_tools": "Logs & Advanced Authoring Tools",
        "btn_open_log": "Open Daemon Log (ek_daemon.log)",
        "btn_open_web_studio": "Open Web Mod Studio (/ui in Browser)",
        "lbl_tools_hint": "Use Web Mod Studio (/ui) for advanced cartridge forging, Colab bundles, and full X-Ray traces.",
        # Generic messages
        "msg_action_ok": "Done",
        "msg_daemon_not_ready": "NPU core is still loading; please wait a moment.",
        "msg_daemon_starting_launched": "Launched Engram tray resident daemon...",
        "msg_select_mod": "Select a cartridge from the list first.",
        "msg_select_glossary": "Select a glossary entry to delete.",
        "msg_empty_glossary": "Enter both source and target terms.",
        # Tray supervisor labels & tooltips
        "tray_open_gui": "Open Engram Cockpit",
        "tray_open_web_ui": "Open Web Mod Studio (/ui in Browser)",
        "tray_translate_screen": "Translate Active Screen Now (Alt+Shift+T)",
        "tray_toggle_hud": "HUD Overlay Enabled (Alt+Shift+H)",
        "tray_voice_capture": "Voice Interpreter Capture (Alt+Shift+V)",
        "tray_tts_mute": "TTS Read-Aloud Muted (Alt+Shift+M)",
        "tray_core_balanced": "Core: Balanced (28L Universal · 1.52B)",
        "tray_core_ultraslim": "Core: Ultra-Slim (24L Gaming · ~40 tok/s)",
        "tray_core_tier_m_4b": "Core: Tier-M 4B (36L GPU · 16K ctx)",
        "tray_core_tier_m_8b": "Core: Tier-M 8B (36L dGPU · 16K ctx)",
        "tray_auto_game": "Auto Game-Mode (3D -> Ultra-Slim)",
        "tray_turbo": "Turbo Speculative Mode ({mode})",
        "tray_lang_toggle": "Language: English ⇄ 日本語",
        "tray_open_log": "Open Daemon Log (ek_daemon.log)",
        "tray_run_at_login": "Run at Windows Login",
        "tray_restart_daemon": "Restart NPU Daemon",
        "tray_quit": "Quit Engram Kernel",
        "tray_tip_starting": "Engram Kernel [:{port}] Starting NPU...",
        "tray_tip_switching": "Engram Kernel [:{port}] Switching Core...",
        "tray_tip_offline": "Engram Kernel [:{port}] Offline / Error",
        "tray_tip_stopped": "Engram Kernel [:{port}] Stopped (exit {rc})",
        # Stage-24: SSD Deep Vault panel
        "sec_vault_status": "SSD Deep Vault (On-Demand Sparse MoE Knowledge Oracle)",
        "vault_state_asleep": "Sleeping (0 MB)",
        "vault_state_starting": "Starting...",
        "vault_state_ready": "Warm Standby ({mb:.0f} MB)",
        "vault_state_querying": "Querying Vault ({mb:.0f} MB)",
        "vault_profile_desktop": "Desktop Boost · {accel} ({cap} MB cap)",
        "vault_profile_game": "Game-Safe {cap_gb:.1f}GB (CPU-only · 0s TTL)",
        "vault_accel_hybrid_cmoe": "Arc 140V + CPU MoE",
        "vault_accel_cpu_only": "CPU-only mmap",
        "vault_accel_full_gpu": "Full GPU",
        "vault_summary_line": "Mode: {mode} · Preset: {preset} · Queries {queries} · Crystallized {chunks} chunks · CJK Purified {sanitized}",
        "btn_vault_evict": "Evict to 0 MB",
        "btn_vault_refresh": "Refresh Topics",
        "sec_vault_topics": "Crystallized Vault Topics (99_user_crystallized)",
        "col_vault_slug": "Topic Slug",
        "col_vault_title": "Title",
        "col_vault_chunks": "Chunks",
        "col_vault_preview": "Preview",
        "btn_vault_export": "Export .aimod",
        "btn_vault_promote": "Promote to .aimod",
        "btn_vault_forget": "Forget (Delete)",
        "msg_vault_select_topic": "Select a crystallized topic from the list first.",
        "msg_vault_evicted": "Deep Vault worker evicted (0.0 MB RAM)",
        "msg_vault_exported": "Exported standalone cartridge: {mod_id}",
        "msg_vault_promoted": "Promoted & lint-verified: {mod_id}",
        "msg_vault_forgotten": "Deleted crystallized topic: {slug}",
        # Stage-35/36: Track C Async Dual-Brain Jobs panel
        "sec_jobs_status": "Track C Async Dual-Brain Jobs & Turn-Taking Gate",
        "lbl_turn_taking": "Turn-Taking Gate: mode={mode} · VAD={vad} · TTS={tts} · pending={pending}",
        "btn_jobs_refresh": "Refresh Jobs",
        "btn_job_cancel": "Cancel Selected Job",
        "btn_jobs_flush": "Flush Notifications",
        "col_job_id": "Job ID",
        "col_job_state": "State",
        "col_job_lane": "Lane",
        "col_job_progress": "Progress Summary",
        "msg_select_job": "Select a job from the list first.",
        "msg_job_cancelled": "Cancelled job: {job_id}",
        "msg_jobs_flushed": "Flushed ready notifications ({count})",
    },
}

assert set(STRINGS["ja"]) == set(STRINGS["en"]), "ui_i18n.STRINGS key mismatch between 'ja' and 'en'!"


def detect_default_ui_lang(
    *,
    win_lang_id: int | None = None,
    locale_name: str | None = None,
) -> str:
    """Detect initial UI language (`ja` on Japanese Windows / locale, else `en`)."""
    if win_lang_id is not None:
        return "ja" if (int(win_lang_id) & 0x3FF) == 0x11 else "en"

    if locale_name is None and sys.platform == "win32":
        try:
            lang_id = int(ctypes.windll.kernel32.GetUserDefaultUILanguage())
            if lang_id > 0:
                return "ja" if (lang_id & 0x3FF) == 0x11 else "en"
        except Exception:
            pass

    cand = locale_name
    if cand is None:
        try:
            cand = locale.getlocale()[0] or ""
        except Exception:
            cand = ""
    low = str(cand or "").strip().lower()
    if low.startswith("ja") or "japanese" in low:
        return "ja"
    return "en"


def normalize_lang(lang: str | None) -> str:
    """Normalize a language string to `'ja'` or `'en'`."""
    if lang is not None:
        low = str(lang).strip().lower()
        if low in ("ja", "jp", "ja-jp", "japanese"):
            return "ja"
        if low in ("en", "en-us", "en-gb", "english"):
            return "en"
    return detect_default_ui_lang()


def t(key: str, lang: str = "ja", **kwargs: Any) -> str:
    """Lookup localized string by key and language, formatting placeholders safely."""
    norm = "ja" if str(lang).strip().lower().startswith("ja") else "en"
    template = STRINGS[norm].get(key) or STRINGS["en"].get(key) or key
    if kwargs:
        try:
            return template.format(**kwargs)
        except Exception:
            return template
    return template


def get_ui_prefs_path(repo_root: Path | str | None = None) -> Path:
    root = Path(repo_root).resolve() if repo_root is not None else DEFAULT_REPO_ROOT
    return root / UI_PREFS_REL_PATH


def load_ui_prefs(repo_root: Path | str | None = None) -> dict[str, Any]:
    """Load persisted UI preferences from `runtime/ui_prefs.json` (never raises on missing/corrupt file)."""
    path = get_ui_prefs_path(repo_root)
    saved_lang: str | None = None
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, Mapping) and raw.get("lang") is not None:
                saved_lang = str(raw["lang"])
        except Exception:
            saved_lang = None
    return {"lang": normalize_lang(saved_lang)}


def save_ui_prefs(repo_root: Path | str | None, prefs: Mapping[str, Any]) -> dict[str, Any]:
    """Atomically write UTF-8 JSON preferences under `runtime/ui_prefs.json`."""
    raw_lang = prefs.get("lang") if isinstance(prefs, Mapping) else None
    if raw_lang is not None:
        low = str(raw_lang).strip().lower()
        if low not in ("ja", "jp", "ja-jp", "japanese", "en", "en-us", "en-gb", "english"):
            raise ValueError(f"Unsupported UI language {raw_lang!r}; expected 'ja' or 'en'")
    normalized = {"lang": normalize_lang(str(raw_lang) if raw_lang is not None else None)}

    path = get_ui_prefs_path(repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(normalized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return normalized
