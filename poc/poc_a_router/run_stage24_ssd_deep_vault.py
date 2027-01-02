"""Stage-24 (`v0.8-alpha1`) SSD Deep Vault & Auto-Crystallization Regression Suite #36.

Runs 5 deterministic, zero-popup, zero-audio, zero-config-mutation checks (< 25 s):
  Check 1: On-Demand Lifecycle, Win32 Job Object & Hard Working Set Clamp
           (0.0 MB idle -> wake -> query -> 0.0 MB evict + AutoGameWatcher game_safe_coexist).
  Check 2: Anti-Qwenese Two-Gate Shield (Gate 1 direct_delegate override for Deep Vault +
           Gate 2 CJK Purity Gate, NPU 52K rewrite preserving 100% technical constants,
           and Zero-Contagion Hard Block writing 0 chunks on unrecoverable Simplified-CN).
  Check 3: Multi-Chunk Auto-Crystallization, Paraphrase NPU Recall (0 extra Vault wakeups),
           HUD event bus notifications, `/v1/vault/export_aimod` pure-data verification & `/v1/vault/forget`.
  Check 4: Loopback-only HTTP 403 security on `/v1/vault/*`, bilingual `ui_i18n.py` parity
           (0 raw Simplified-CN across all Stage-24 sources), and `ek_gui.pyw --headless-self-test` (< 45 MB RAM).
  Check 5: Branch isolation (non-main), `poc/ek_core/` 0-byte diff freeze, and Stage-8 / Stage-13 /
           Stage-21 / Stage-23 regression gate.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = int(s.getsockname()[1])
        if port in (8080, 18080, 18090):
            return _find_free_loopback_port()
        return port


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = wintypes.DWORD(0)
            if k32.GetExitCodeProcess(h, ctypes.byref(code)):
                return int(code.value) == 259  # STILL_ACTIVE
            return False
        finally:
            k32.CloseHandle(h)
    return False


def _direct_python_exe() -> str:
    base = getattr(sys, "_base_executable", None)
    if base and Path(base).is_file():
        return str(base)
    return sys.executable


def _http_req(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout_sec: float = 25.0,
) -> tuple[int, dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    headers = {"Accept": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(raw)
        except Exception:
            obj = {"raw": raw}
        return int(err.code), obj


# Lightweight loopback mock worker script spawned by SSDDeepVaultManager via real subprocess.Popen
_MOCK_VAULT_WORKER_SCRIPT = r'''
import json, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[1])

class _H(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return
    def _send(self, code, obj):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
            return
        self._send(404, {"error": "not_found"})
    def do_POST(self):
        ln = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(ln) if ln > 0 else b"{}"
        payload = {
            "topic_slug": "graphics_pbr_ggx",
            "topic_title": "PBR GGX マイクロファセット法線分布",
            "answer_points": [
                "GGX (Trowbridge-Reitz) 法線分布関数は粗さ alpha=roughness^2 を用いて長尾ハイライトを再現します。",
                "Schlick フレネル近似は F0 + (1 - F0)*(1 - cosTheta)^5 で鏡面反射率を計算します。"
            ],
            "knowledge_chunks": [
                {
                    "heading": "GGX 法線分布関数 (NDF) の定義",
                    "keywords": ["GGX", "Trowbridge-Reitz", "PBR", "NDF", "roughness", "マイクロファセット", "法線分布"],
                    "body_facts": "GGX (Trowbridge-Reitz) NDF は D(h) = alpha^2 / (pi * ((n.h)^2 * (alpha^2 - 1) + 1)^2) で定義され、alpha = roughness^2 を採用することで金属や濡れた面の自然な長尾スペキュラを再現する。"
                },
                {
                    "heading": "Schlick フレネル近似と幾何減衰項",
                    "keywords": ["Schlick", "Fresnel", "F0", "Smith-GGX", "鏡面反射", "フレネル"],
                    "body_facts": "Schlick フレネル近似 F(v,h) = F0 + (1 - F0)*(1 - (v.h))^5 と Smith-GGX 幾何減衰項を組み合わせ、非金属の基準反射率は F0=0.04 を用いる。"
                }
            ]
        }
        self._send(200, {
            "id": "chatcmpl-mock-vault",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(payload, ensure_ascii=False)}}]
        })

class _ReuseServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

srv = _ReuseServer(("127.0.0.1", port), _H)
srv.serve_forever(poll_interval=0.05)
'''


# ==============================================================================
# Check 1: On-Demand Lifecycle, Win32 Job Object & Hard Working Set Clamp
# ==============================================================================
def check_1_lifecycle_win32_clamp_and_game_safe() -> dict[str, Any]:
    from poc_a_router.ssd_deep_vault import (
        BELOW_NORMAL_PRIORITY_CLASS,
        SSDDeepVaultManager,
        VAULT_MODEL_PRESETS,
        VaultConfig,
    )

    assert set(VAULT_MODEL_PRESETS.keys()) >= {
        "qwen4_35b_a3b",
        "qwen3_8_flash_next",
        "gemma4_26b_a4b",
        "nemotron3_nano_30b_a3b",
    }

    # Security guard: reject non-loopback bind & colliding ports
    for bad_kw in (
        {"local_bind_host": "0.0.0.0"},
        {"local_port": 8080},
        {"local_port": 18080},
        {"local_port": 18090},
    ):
        raised = False
        try:
            VaultConfig(**bad_kw).validate()
        except ValueError:
            raised = True
        assert raised, f"Expected VaultConfig validation to reject {bad_kw}"

    with tempfile.TemporaryDirectory(prefix="ek_s24_c1_") as td:
        worker_py = Path(td) / "mock_vault_worker.py"
        worker_py.write_text(_MOCK_VAULT_WORKER_SCRIPT, encoding="utf-8")
        fake_gguf = Path(td) / "Qwen4-35B-A3B-UD-IQ4_XS.gguf"
        fake_gguf.write_bytes(b"GGUF_PLACEHOLDER")

        game_flag = {"active": False}
        # 1.0 Strict standalone `auto` isolation: even when oracle_url is set, `auto` MUST resolve to
        # `local_ssd_mmap` (or `disabled` if local model missing) and make 0 HTTP calls to LAN oracle!
        lan_hits = {"count": 0}
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import threading

        class _TrapLanHandler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                lan_hits["count"] += 1
                self.send_response(500)
                self.end_headers()

            def do_POST(self) -> None:
                lan_hits["count"] += 1
                self.send_response(500)
                self.end_headers()

        trap_srv = ThreadingHTTPServer(("127.0.0.1", 0), _TrapLanHandler)
        trap_port = int(trap_srv.server_address[1])
        trap_th = threading.Thread(target=trap_srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        trap_th.start()

        # Verify `auto` without local model resolves to `disabled` (never LAN!)
        mgr_no_local = SSDDeepVaultManager(
            VaultConfig(
                enabled=True,
                vault_mode="auto",
                model_path=str(Path(td) / "missing.gguf"),
                oracle_url=f"http://127.0.0.1:{trap_port}",
            ),
            total_ram_gb=32.0,
            avail_ram_mb=20000.0,
        )
        try:
            st_nl = mgr_no_local.get_status()
            assert st_nl["resolved_backend"] == "disabled", f"auto leaked to {st_nl['resolved_backend']}!"
            assert st_nl["standalone_local_only"] is True
        finally:
            mgr_no_local.close()

        # Verify dynamic physical-RAM headroom Working Set sizing (clamped 12288..20480, >= 3584 MB free)
        from poc_a_router.ssd_deep_vault import default_desktop_boost_ws_mb

        assert default_desktop_boost_ws_mb(32.0, 14000.0) == 12288
        assert default_desktop_boost_ws_mb(32.0, 22000.0) == 18416
        assert default_desktop_boost_ws_mb(32.0, 28000.0) == 20480

        port1 = _find_free_loopback_port()
        mgr = SSDDeepVaultManager(
            VaultConfig(
                enabled=True,
                vault_mode="auto",
                preset="qwen4_35b_a3b",
                model_path=str(fake_gguf),
                oracle_url=f"http://127.0.0.1:{trap_port}",  # MUST be ignored by auto!
                local_port=port1,
                profile="auto",
                desktop_accel_mode="hybrid_cmoe",
                idle_ttl_sec=45.0,
                startup_timeout_sec=10.0,
            ),
            is_game_active_fn=lambda: game_flag["active"],
            total_ram_gb=32.0,
            avail_ram_mb=20480.0,
            custom_local_cmd_builder=lambda spec: [_direct_python_exe(), str(worker_py), str(spec["port"])],
        )
        try:
            # 1a. Idle starts strictly at 0.0 MB and no PID; `auto` resolves strictly to `local_ssd_mmap`
            st_idle = mgr.get_status()
            assert st_idle["state"] == "asleep_0mb"
            assert st_idle["resolved_backend"] == "local_ssd_mmap"
            assert st_idle["standalone_local_only"] is True
            assert st_idle["desktop_accel_mode"] == "hybrid_cmoe"
            assert st_idle["no_repack_active"] is True
            assert st_idle["worker_pid"] is None
            assert st_idle["worker_working_set_mb"] == 0.0
            assert st_idle["profile"] == "desktop_boost"
            assert st_idle["effective_working_set_cap_mb"] == 16896  # 20480 - 3584

            # Verify launch spec flags for desktop_boost hybrid_cmoe
            spec_db = mgr.build_local_launch_spec()
            fl_db = spec_db["flags"]
            assert "--no-repack" in fl_db
            assert "--cpu-moe" in fl_db
            assert "-ngl" in fl_db and fl_db[fl_db.index("-ngl") + 1] == "99"
            assert "-fa" in fl_db and fl_db[fl_db.index("-fa") + 1] == "on"
            assert "-rea" in fl_db and fl_db[fl_db.index("-rea") + 1] == "off"
            assert "--reasoning-budget" in fl_db and fl_db[fl_db.index("--reasoning-budget") + 1] == "0"

            # 1b. Wake & query in desktop_boost -> warm PID under Win32 Job Object + WS clamp + 0 LAN calls
            q_out = mgr.query_structured_knowledge("Explain GGX NDF in PBR", target_lang="ja")
            assert q_out["backend"] == "local_ssd_mmap"
            assert q_out["evicted_immediately"] is False
            assert lan_hits["count"] == 0, f"auto mode touched LAN oracle ({lan_hits['count']} times)!"
            st_warm = mgr.get_status()
            warm_pid = st_warm["worker_pid"]
            assert warm_pid is not None and _is_pid_alive(warm_pid)
            assert st_warm["worker_working_set_mb"] > 0.0
            assert st_warm["win32_job_active"] is True
            assert "--mmap" in st_warm["last_launch_flags"]
            assert "--no-repack" in st_warm["last_launch_flags"]
            assert "--cpu-moe" in st_warm["last_launch_flags"]
            assert "--no-warmup" in st_warm["last_launch_flags"]
            assert st_warm["last_clamp_info"].get("applied") is True

            # 1c. Explicit evict -> 0.0 MB and dead PID
            ev_res = mgr.evict()
            assert ev_res["worker_working_set_mb"] == 0.0
            assert ev_res["worker_pid"] is None
            assert not _is_pid_alive(warm_pid), f"Worker PID {warm_pid} survived evict!"
            st_after = mgr.get_status()
            assert st_after["state"] == "asleep_0mb" and st_after["worker_working_set_mb"] == 0.0

            # 1d. AutoGameWatcher active -> automatic game_safe_coexist (-ngl 0, --no-repack, -rea off, BELOW_NORMAL, 3584 MB, TTL 0s)
            game_flag["active"] = True
            st_game_pre = mgr.get_status()
            assert st_game_pre["profile"] == "game_safe_coexist"
            assert st_game_pre["max_working_set_mb"] == 3584
            assert st_game_pre["idle_ttl_sec"] == 0.0

            q_game = mgr.query_structured_knowledge("Explain GGX NDF during game", target_lang="ja")
            assert q_game["profile"] == "game_safe_coexist"
            assert q_game["evicted_immediately"] is True
            st_game_post = mgr.get_status()
            assert st_game_post["state"] == "asleep_0mb"
            assert st_game_post["worker_pid"] is None
            assert st_game_post["worker_working_set_mb"] == 0.0
            assert "-ngl" in st_game_post["last_launch_flags"] and "0" in st_game_post["last_launch_flags"]
            assert "--no-repack" in st_game_post["last_launch_flags"]
            assert "--cpu-moe" not in st_game_post["last_launch_flags"]
            assert "-rea" in st_game_post["last_launch_flags"]
            assert bool(st_game_post["last_creation_flags"] & BELOW_NORMAL_PRIORITY_CLASS)
        finally:
            mgr.close()
            trap_srv.shutdown()
            trap_srv.server_close()

        # 1e. Automatic safe fallback: if hybrid_cmoe fails startup, auto-retry once with cpu_only (-ngl 0 --no-repack)
        attempts: list[str] = []
        port_fb = _find_free_loopback_port()

        def _fail_cmoe_builder(spec: dict[str, Any]) -> list[str]:
            attempts.append(str(spec["desktop_accel_mode"]))
            if spec["desktop_accel_mode"] == "hybrid_cmoe":
                return [_direct_python_exe(), "-c", "import sys; sys.stderr.write('vulkan init failed'); sys.exit(2)"]
            return [_direct_python_exe(), str(worker_py), str(spec["port"])]

        mgr_fb = SSDDeepVaultManager(
            VaultConfig(
                enabled=True,
                vault_mode="local_ssd_mmap",
                preset="qwen4_35b_a3b",
                model_path=str(fake_gguf),
                local_port=port_fb,
                profile="desktop_boost",
                desktop_accel_mode="hybrid_cmoe",
                idle_ttl_sec=0.0,
                startup_timeout_sec=10.0,
            ),
            total_ram_gb=32.0,
            avail_ram_mb=20480.0,
            custom_local_cmd_builder=_fail_cmoe_builder,
        )
        try:
            fb_out = mgr_fb.query_structured_knowledge("Explain GGX fallback", target_lang="ja")
            assert attempts == ["hybrid_cmoe", "cpu_only"], f"Expected hybrid_cmoe->cpu_only fallback, got {attempts}"
            assert fb_out["desktop_accel_mode"] == "cpu_only"
            assert mgr_fb.get_status()["desktop_accel_mode"] == "cpu_only"
            assert "-ngl" in mgr_fb.get_status()["last_launch_flags"] and "0" in mgr_fb.get_status()["last_launch_flags"]
            assert "--no-repack" in mgr_fb.get_status()["last_launch_flags"]
        finally:
            mgr_fb.close()

    return {
        "idle_mb": 0.0,
        "auto_standalone_lan_hits": lan_hits["count"],
        "hybrid_cmoe_fallback_seq": attempts,
        "warm_ws_mb": st_warm["worker_working_set_mb"],
        "win32_job_active": st_warm["win32_job_active"],
        "clamp_hard_or_soft": st_warm["last_clamp_info"].get("hard_clamp"),
        "post_evict_mb": st_after["worker_working_set_mb"],
        "game_safe_cap_mb": 3584,
        "game_safe_immediate_evict_mb": st_game_post["worker_working_set_mb"],
    }


# ==============================================================================
# Check 2: Anti-Qwenese Two-Gate Shield (direct_delegate Override + CJK Purity)
# ==============================================================================
def check_2_anti_qwenese_two_gate_shield() -> dict[str, Any]:
    from ek_core.slim_db import SlimHybridDB
    from poc_a_router.agent_matcher import (
        AgentCapabilityCard,
        AgentCardMatcher,
        DelegationRequirement,
        PrivacyLevel,
        RoutingPolicyProfile,
    )
    from poc_a_router.cjk_purity_gate import audit_cjk_purity, purify_vault_text
    from poc_a_router.host_fsm import (
        ActionType,
        DelegationWorkerResponse,
        HostRouterFSM,
        MicroDecisionFrame,
    )

    # Construct tainted Simplified-CN test string strictly via \uXXXX escapes (zero raw CN literals)
    tainted_cn_prose = (
        "\u8fd9\u4e2a\u5185\u5b58\u7ebf\u7a0b\u901a\u8fc7 vkCmdPipelineBarrier2 "
        "\u4e3a\u4e86\u68c0\u6d4b 0x7F4A \u5e76\u4e14\u5206\u914d 16384 \u5b57\u8282\u7f13\u5b58\u3002"
    )
    rep_tainted = audit_cjk_purity(tainted_cn_prose, target_lang="ja")
    assert not rep_tainted.clean and rep_tainted.simplified_cn_hits >= 4
    assert rep_tainted.elapsed_ms < 5.0

    # Valid Japanese Kanji + code block must pass cleanly (0 false positives)
    clean_ja_with_code = (
        "日本語の常用漢字（確認・実行・設定・検証・同期・最適化）と "
        "`vkCmdPipelineBarrier2(0x7F4A, 16384)` は正常に通過します。"
    )
    rep_clean = audit_cjk_purity(clean_ja_with_code, target_lang="ja")
    assert rep_clean.clean and rep_clean.simplified_cn_hits == 0

    synth_calls: list[dict[str, Any]] = []

    class _MockNPU52KCore:
        has_hidden_l1_socket = False

        def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str) -> MicroDecisionFrame:
            return MicroDecisionFrame(
                action=ActionType.DELEGATE,
                confidence=0.92,
                delegation_mode="SYNTHESIZE",
                delegation_goal=user_query,
                delegation_req=DelegationRequirement(
                    domain="graphics",
                    min_quality=4,
                    sensitivity=PrivacyLevel.LOCAL_STRICT,
                ),
            )

        def synthesize_with_persona(
            self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE"
        ) -> str:
            synth_calls.append({"query": user_query, "facts": list(structured_facts), "persona": persona_id})
            return f"[NPU-52K:{persona_id}] " + " / ".join(structured_facts)

    vault_card = AgentCapabilityCard(
        agent_id="local.ssd.deep_vault",
        display_name="SSD Deep Vault (qwen4_35b_a3b)",
        tier=1,
        protocol="ssd_deep_vault_v1",
        endpoint="http://127.0.0.1:18089/v1/chat/completions",
        privacy_level=PrivacyLevel.LOCAL_STRICT,
        domains=("graphics", "general"),
        quality_tier=5,
        tags=("deep_vault", "requires_npu_revoice"),
    )

    tainted_payload_json = json.dumps(
        {
            "topic_slug": "vulkan_barrier2_sync",
            "topic_title": "Vulkan vkCmdPipelineBarrier2 \u7ebf\u7a0b\u540c\u671f",
            "answer_points": [tainted_cn_prose],
            "knowledge_chunks": [
                {
                    "heading": "vkCmdPipelineBarrier2 \u5185\u5b58\u540c\u671f",
                    "keywords": ["vkCmdPipelineBarrier2", "0x7F4A", "16384", "Vulkan"],
                    "body_facts": tainted_cn_prose,
                }
            ],
        },
        ensure_ascii=False,
    )

    def _tainted_transport(_card: AgentCapabilityCard, _pkt: Any) -> DelegationWorkerResponse:
        return DelegationWorkerResponse(
            key_points=[tainted_cn_prose],
            summary="Vulkan barrier",
            raw_vault_json=tainted_payload_json,
            teacher_model="qwen4_35b_a3b",
        )

    def _npu_52k_normalizer(raw_txt: str, _lang: str) -> str:
        # Simulates 52K NPU vocabulary (physically devoid of Simplified-CN tokens) rewriting into pure Japanese
        if "0x7F4A" in raw_txt:
            return (
                "このメモリスレッドは vkCmdPipelineBarrier2 によりフラグ 0x7F4A を検査し、"
                "16384 バイトのバッファを同期します。"
            )
        return "Vulkan vkCmdPipelineBarrier2 同期仕様"

    with tempfile.TemporaryDirectory(prefix="ek_s24_c2_") as td:
        db_ok = SlimHybridDB(Path(td) / "overlay_ok.db", readonly=False)
        db_blk = SlimHybridDB(Path(td) / "overlay_blk.db", readonly=False)
        try:
            # 2a. Gate 1 + Gate 2 with working NPU 52K normalizer (direct_delegate=True MUST be overridden!)
            fsm_ok = HostRouterFSM(
                core=_MockNPU52KCore(),
                matcher=AgentCardMatcher([vault_card]),
                worker_transport=_tainted_transport,
                overlay_crystallized_db=db_ok,
                direct_delegate=True,  # MUST be overridden for local.ssd.deep_vault!
                cjk_normalizer_fn=_npu_52k_normalizer,
            )
            rep_ok = fsm_ok.run_turn(
                "vkCmdPipelineBarrier2 のメモリ同期定数を教えて",
                policy=RoutingPolicyProfile(max_delegation_tier=1),
            )
            assert len(synth_calls) == 1, "Gate 1 FAILED: synthesize_with_persona was bypassed!"
            assert rep_ok.direct_delegate_used is False
            assert rep_ok.cjk_sanitized is True and rep_ok.cjk_blocked is False
            assert rep_ok.verified_and_cached is True and rep_ok.vault_chunks_crystallized >= 1
            assert audit_cjk_purity(rep_ok.final_user_text, target_lang="ja").clean
            for const_tok in ("0x7F4A", "16384", "vkCmdPipelineBarrier2"):
                assert const_tok in rep_ok.final_user_text, f"Lost constant {const_tok} in voiced text"

            # Verify on-disk SQLite chunk has 0 Simplified-CN and 100% constants
            row_txt = db_ok.conn.execute("SELECT title, content FROM chunks").fetchone()
            assert row_txt is not None
            assert audit_cjk_purity(row_txt[0] + "\n" + row_txt[1], target_lang="ja").clean
            for const_tok in ("0x7F4A", "16384", "vkCmdPipelineBarrier2"):
                assert const_tok in row_txt[1]

            # 2b. Zero-Contagion Hard Block when normalizer is unavailable (or leaves residual Simplified-CN)
            fsm_blk = HostRouterFSM(
                core=_MockNPU52KCore(),
                matcher=AgentCardMatcher([vault_card]),
                worker_transport=_tainted_transport,
                overlay_crystallized_db=db_blk,
                direct_delegate=True,
                cjk_normalizer_fn=None,  # No normalizer -> MUST hard-block!
            )
            rep_blk = fsm_blk.run_turn(
                "vkCmdPipelineBarrier2 のメモリ同期定数を教えて",
                policy=RoutingPolicyProfile(max_delegation_tier=1),
            )
            assert rep_blk.cjk_blocked is True
            assert rep_blk.verified_and_cached is False
            assert rep_blk.vault_chunks_crystallized == 0
            cnt_blk = int(db_blk.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            assert cnt_blk == 0, f"Zero-Contagion violation: wrote {cnt_blk} tainted chunks to disk!"

            # Also verify residual-CN normalizer is hard-blocked
            bad_norm_res = purify_vault_text(
                tainted_cn_prose,
                target_lang="ja",
                normalizer_fn=lambda s, _l: "\u8fd9\u4e2a vkCmdPipelineBarrier2 0x7F4A 16384",
            )
            assert bad_norm_res.blocked is True and bad_norm_res.reason == "blocked_residual_simplified_cn"
        finally:
            db_ok.close()
            db_blk.close()

    return {
        "tainted_hits_detected": rep_tainted.simplified_cn_hits,
        "gate1_forced_npu_revoice": True,
        "constants_preserved_pct": 100.0,
        "zero_contagion_blocked_chunks": 0,
    }


# ==============================================================================
# Check 3: Multi-Chunk Auto-Crystallization, Paraphrase Recall, Forget & Export
# ==============================================================================
def check_3_multichunk_crystallization_paraphrase_export_forget() -> dict[str, Any]:
    from ek_core.aimod_loader import AimodLoader
    from poc_a_router.agent_matcher import DelegationRequirement, PrivacyLevel
    from poc_a_router.cjk_purity_gate import audit_cjk_purity
    from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
    from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
    from poc_a_router.ssd_deep_vault import SSDDeepVaultManager, VaultConfig

    vault_calls = {"count": 0}

    class _ParaphraseAwareStubCore:
        has_hidden_l1_socket = False
        supports_l2_state = True

        def decide(
            self,
            user_query: str,
            engram_lookup: Any,
            l2_evidence: list[Any],
            persona_id: str,
            l2_searched: bool = False,
        ) -> MicroDecisionFrame:
            if l2_evidence:
                facts_joined = " ".join(h.content for h in l2_evidence[:2])
                return MicroDecisionFrame(
                    action=ActionType.ANSWER,
                    confidence=0.96,
                    direct_text=f"[NPU-L2-RECALL] {facts_joined[:280]}",
                )
            return MicroDecisionFrame(
                action=ActionType.DELEGATE,
                confidence=0.88,
                delegation_mode="SYNTHESIZE",
                delegation_goal=user_query,
                delegation_req=DelegationRequirement(
                    domain="graphics",
                    min_quality=4,
                    sensitivity=PrivacyLevel.LOCAL_STRICT,
                ),
            )

        def synthesize_with_persona(
            self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE"
        ) -> str:
            return f"[NPU-VOICED] " + " / ".join(structured_facts)

    with tempfile.TemporaryDirectory(prefix="ek_s24_c3_") as td:
        td_p = Path(td)
        worker_py = td_p / "mock_vault_worker.py"
        worker_py.write_text(_MOCK_VAULT_WORKER_SCRIPT, encoding="utf-8")
        fake_gguf = td_p / "Qwen4-35B-A3B-UD-IQ4_XS.gguf"
        fake_gguf.write_bytes(b"GGUF_PLACEHOLDER")
        overlay_dir = td_p / "99_user_crystallized.aimod"
        shelf_dir = td_p / "mods_shelf"
        shelf_dir.mkdir(parents=True, exist_ok=True)

        port_v = _find_free_loopback_port()
        mgr = SSDDeepVaultManager(
            VaultConfig(
                enabled=True,
                vault_mode="local_ssd_mmap",
                preset="qwen4_35b_a3b",
                model_path=str(fake_gguf),
                local_port=port_v,
                profile="game_safe_coexist",  # immediate 0s eviction after Turn 1!
                startup_timeout_sec=10.0,
            ),
            custom_local_cmd_builder=lambda spec: [_direct_python_exe(), str(worker_py), str(spec["port"])],
        )

        orig_q = mgr.query_structured_knowledge

        def _counting_q(*args: Any, **kwargs: Any) -> dict[str, Any]:
            vault_calls["count"] += 1
            return orig_q(*args, **kwargs)

        mgr.query_structured_knowledge = _counting_q  # type: ignore[method-assign]

        rt = ResidentKernelRuntime(
            core_adapter=_ParaphraseAwareStubCore(),
            overlay_mod_dir=overlay_dir,
            mod_shelf_dirs=[shelf_dir],
            initial_profile="dev_lan",
            direct_delegate=True,
            check_worker_health=False,
            deep_vault_manager=mgr,
        )
        srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
        try:
            base = srv.start_background()

            # Turn 1: Unseen specialized topic -> wakes Deep Vault (vault_calls == 1) & crystallizes >= 2 chunks
            code1, resp1 = _http_req(
                f"{base}/v1/chat/completions",
                method="POST",
                payload={"messages": [{"role": "user", "content": "PBRにおけるGGX法線分布とSchlickフレネルの式を教えて"}]},
            )
            assert code1 == 200, f"Turn 1 failed: {code1} {resp1}"
            txt1 = resp1["choices"][0]["message"]["content"]
            assert "[NPU-VOICED]" in txt1 and "GGX" in txt1
            assert audit_cjk_purity(txt1, target_lang="ja").clean
            assert vault_calls["count"] == 1

            # Verify immediate 0.0 MB eviction & >=2 crystallized chunks
            code_vs, st_v = _http_req(f"{base}/v1/vault/status")
            assert code_vs == 200
            assert st_v["worker_working_set_mb"] == 0.0
            assert st_v["chunks_crystallized"] >= 2

            code_tp, tp_list = _http_req(f"{base}/v1/vault/topics")
            assert code_tp == 200 and tp_list["topic_count"] >= 1
            slug = tp_list["topics"][0]["topic_slug"]
            assert tp_list["topics"][0]["chunk_count"] >= 2

            # Verify HUD events were emitted for reverie-core pairing
            hud_types = {ev["event_type"] for ev in rt.hud_bus.get_recent(limit=10)}
            assert "vault_lookup_started" in hud_types and "vault_crystallized" in hud_types

            # Turn 2: Paraphrased follow-up question on the same topic -> NPU L2 recall, 0 extra Vault calls!
            code2, resp2 = _http_req(
                f"{base}/v1/chat/completions",
                method="POST",
                payload={"messages": [{"role": "user", "content": "Trowbridge-Reitzのマイクロファセット粗さや非金属のF0反射率ってどう計算する？"}]},
            )
            assert code2 == 200
            txt2 = resp2["choices"][0]["message"]["content"]
            assert "[NPU-L2-RECALL]" in txt2, f"Expected NPU L2 recall on paraphrase, got: {txt2}"
            assert vault_calls["count"] == 1, f"Deep Vault woke up again on paraphrase! calls={vault_calls['count']}"

            # Export standalone pure-data vault_<slug>.aimod and verify with AimodLoader
            code_ex, ex_res = _http_req(
                f"{base}/v1/vault/export_aimod",
                method="POST",
                payload={"topic_slug": slug},
            )
            assert code_ex == 200 and ex_res["pure_data_verified"] is True
            out_aimod = Path(ex_res["out_path"])
            assert out_aimod.is_dir() and out_aimod.name == f"vault_{slug}.aimod"
            AimodLoader.verify_pure_data_safety(out_aimod)

            # Forget topic in 1 click and verify clean removal
            code_fg, fg_res = _http_req(
                f"{base}/v1/vault/forget",
                method="POST",
                payload={"topic_slug": slug},
            )
            assert code_fg == 200 and fg_res["deleted_count"] >= 2
            assert fg_res["remaining_topic_count"] == 0
        finally:
            srv.stop()
            rt.close()

    return {
        "turn1_vault_calls": 1,
        "turn2_paraphrase_vault_calls": vault_calls["count"],
        "chunks_crystallized": st_v["chunks_crystallized"],
        "exported_aimod_pure_data_ok": True,
        "forget_deleted_count": fg_res["deleted_count"],
    }


# ==============================================================================
# Check 4: Loopback 403 Security, Native GUI Headless Check & i18n Purity
# ==============================================================================
def check_4_loopback_403_gui_and_i18n() -> dict[str, Any]:
    from poc_a_router.cjk_purity_gate import audit_cjk_purity
    from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
    from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
    from poc_a_router.ui_i18n import STRINGS
    from poc_b_socket.run_stage3_sidecar_and_cvec import find_qwenese_chars

    # 4a. Non-loopback X-Forwarded-For MUST receive HTTP 403 on all /v1/vault/* endpoints
    class _MinimalCore:
        def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str) -> MicroDecisionFrame:
            return MicroDecisionFrame(action=ActionType.ANSWER, direct_text="ok", confidence=0.95)

        def synthesize_with_persona(self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE") -> str:
            return "ok"

    rt = ResidentKernelRuntime(core_adapter=_MinimalCore(), check_worker_health=False)
    srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
    spoof_hdr = {"X-Forwarded-For": "198.51.100.25"}
    blocked_endpoints: list[str] = []
    try:
        base = srv.start_background()
        for method, ep, body in (
            ("GET", "/v1/vault/status", None),
            ("GET", "/v1/vault/topics", None),
            ("POST", "/v1/vault/config", {"enabled": True}),
            ("POST", "/v1/vault/evict", {}),
            ("POST", "/v1/vault/topics", {}),
            ("POST", "/v1/vault/forget", {"topic_slug": "demo"}),
            ("POST", "/v1/vault/export_aimod", {"topic_slug": "demo"}),
        ):
            code, _res = _http_req(f"{base}{ep}", method=method, payload=body, extra_headers=spoof_hdr)
            assert code == 403, f"Expected HTTP 403 for spoofed {method} {ep}, got {code}"
            blocked_endpoints.append(f"{method} {ep}")
    finally:
        srv.stop()
        rt.close()

    # 4b. Bilingual ui_i18n.py 100% key parity & 0 raw Simplified-CN across Stage-24 files
    assert set(STRINGS["ja"].keys()) == set(STRINGS["en"].keys())
    for k, v in STRINGS["ja"].items():
        assert not find_qwenese_chars(v), f"Simplified-CN in ui_i18n['ja'][{k!r}]"
        assert audit_cjk_purity(v, target_lang="ja").clean, f"CJK purity failed for ui_i18n['ja'][{k!r}]"

    stage24_files = (
        "poc/poc_a_router/cjk_purity_gate.py",
        "poc/poc_a_router/ssd_deep_vault.py",
        "poc/poc_a_router/vault_crystallizer.py",
        "poc/poc_a_router/ui_i18n.py",
        "poc/poc_a_router/ek_gui.pyw",
        "poc/poc_a_router/run_stage24_ssd_deep_vault.py",
        "poc/scripts/forge_aimod_via_architecture.py",
    )
    for rel in stage24_files:
        raw_src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        hits_s3 = find_qwenese_chars(raw_src)
        assert not hits_s3, f"Raw Simplified-CN literal found in {rel}: {hits_s3}"

    # 4b-bis. Verify Stage-24.1 Track 24.1-B Desktop ArcHitecture Batch Forging Pipeline self-check
    from scripts.forge_aimod_via_architecture import run_self_check as run_arch_batch_self_check

    arch_batch_res = run_arch_batch_self_check()
    assert arch_batch_res["status"] == "pass"
    assert arch_batch_res["profile_guard_ok"] is True
    assert arch_batch_res["switch_restore_success_ok"] is True
    assert arch_batch_res["switch_restore_exception_ok"] is True
    assert arch_batch_res["cjk_retry_purification_ok"] is True
    assert arch_batch_res["cvec_toggle_and_restore_ok"] is True
    assert arch_batch_res["forged_aimod_l2_hit_ok"] is True

    # 4c. Native GUI headless check via `--headless-self-test` (< 45 MB RAM, 0 lingering procs)
    py_exe = REPO_ROOT / "poc" / ".venv" / "Scripts" / "python.exe"
    gui_pyw = REPO_ROOT / "poc" / "poc_a_router" / "ek_gui.pyw"
    proc = subprocess.run(
        [str(py_exe), str(gui_pyw), "--headless-self-test"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=25,
    )
    assert proc.returncode == 0, f"ek_gui.pyw --headless-self-test failed:\n{proc.stdout}\n{proc.stderr}"
    gui_res = json.loads(proc.stdout)
    assert gui_res["status"] == "ok"
    assert gui_res["private_mb"] == 0.0 or gui_res["private_mb"] < 45.0

    return {
        "loopback_403_endpoints": len(blocked_endpoints),
        "i18n_keys": len(STRINGS["ja"]),
        "raw_simplified_cn_hits": 0,
        "arch_batch_forge_self_check_s": arch_batch_res["elapsed_s"],
        "gui_private_mb": gui_res["private_mb"],
    }


# ==============================================================================
# Check 5: Branch Isolation, ek_core 0-Byte Freeze & Regression Gate
# ==============================================================================
def check_5_freeze_and_regression_gate() -> dict[str, Any]:
    br = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=str(REPO_ROOT), text=True
    ).strip()
    if br == "main":
        # Stage-24 was merged into `main` in v0.8.0 (Stage-26); allow `main` only
        # when `v0.8.0` is an ancestor of HEAD to preserve pre-merge branch isolation.
        merged_v080 = subprocess.run(
            ["git", "merge-base", "--is-ancestor", "v0.8.0", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            check=False,
        )
        assert merged_v080.returncode == 0, "Must run Stage-24 on feature branch prior to v0.8.0 merge!"
    else:
        assert br, f"Must run Stage-24 on a valid git branch, not {br!r}!"

    for ref_args in (["git", "diff", "--", "poc/ek_core/"], ["git", "diff", "v0.2.0", "--", "poc/ek_core/"]):
        d = subprocess.run(ref_args, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        assert d.returncode == 0 and d.stdout == "", f"poc/ek_core/ freeze violated: {d.stdout[:200]}"

    py_exe = str(REPO_ROOT / "poc" / ".venv" / "Scripts" / "python.exe")
    # Note: Stage-23 Check 5 executes the full Stage-21 OSS release readiness gate
    # (zero-PII, licenses, export_public_repo, SETUP-ENGRAM.bat), so running stage8,
    # stage13, and stage23 in parallel covers Stage-8/13/21/23 cleanly in < 20s.
    suites = [
        ("stage8", [py_exe, "poc/poc_b_socket/run_stage8_ek_bench_mini_250.py", "--self-check"]),
        ("stage13", [py_exe, "poc/poc_b_socket/run_stage13_zero_drift_and_triage_head.py", "--self-check"]),
        ("stage23", [py_exe, "poc/poc_a_router/run_stage23_native_gui_and_i18n.py", "--self-check"]),
    ]

    def _run_one(item: tuple[str, list[str]]) -> tuple[str, int, float, str]:
        name, cmd = item
        t0 = time.perf_counter()
        p = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        return name, p.returncode, round(time.perf_counter() - t0, 2), (p.stdout + "\n" + p.stderr)[-600:]

    timings: dict[str, float] = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        for name, rc, sec, tail in ex.map(_run_one, suites):
            assert rc == 0, f"Regression suite {name} failed (rc={rc}):\n{tail}"
            timings[name] = sec

    return {
        "branch": br,
        "ek_core_diff_bytes": 0,
        "regression_suites_passed": ["stage8", "stage13", "stage21(via_stage23)", "stage23"],
        "regression_timings_s": timings,
    }


def run_self_check() -> int:
    _configure_utf8_stdio()
    t_all = time.perf_counter()
    checks = [
        ("Check 1: On-Demand Lifecycle, Win32 Job Object & Hard WS Clamp", check_1_lifecycle_win32_clamp_and_game_safe),
        ("Check 2: Anti-Qwenese Two-Gate Shield (direct_delegate + CJK Purity)", check_2_anti_qwenese_two_gate_shield),
        ("Check 3: Multi-Chunk Crystallize, Paraphrase Recall, Forget & Export", check_3_multichunk_crystallization_paraphrase_export_forget),
        ("Check 4: Loopback 403 Security, Native GUI Headless & i18n Parity", check_4_loopback_403_gui_and_i18n),
        ("Check 5: Branch Isolation, ek_core 0 B Freeze & Regression Gate", check_5_freeze_and_regression_gate),
    ]
    for label, fn in checks:
        t0 = time.perf_counter()
        info = fn()
        dt = time.perf_counter() - t0
        print(f"[PASS] {label} ({dt:.2f}s) -> {json.dumps(info, ensure_ascii=False)}")

    total_s = time.perf_counter() - t_all
    print(f"\n[STAGE-24 SELF-CHECK PASS] 5/5 checks passed in {total_s:.2f}s.")
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Stage-24 (v0.8-alpha1) SSD Deep Vault Regression Suite #36")
    parser.add_argument("--self-check", action="store_true", help="Run all 5 Stage-24 deterministic checks")
    _ = parser.parse_args(argv)
    return run_self_check()


if __name__ == "__main__":
    raise SystemExit(main())
