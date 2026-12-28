"""Stage-13.5 Verification Harness: Pre-`lm_head` Single-MatMul NPUW Fusion & 4KiB Refusal-Direction
Cloud-Friction Sensor x `agent_card.json` Local Auto-Rerouting on 48 TOPS Intel AI Boost NPU (`NPU40XX`).

Usage:
  # Fast (< 10 s) CI regression self-check (20th regression suite, 5 checks, no 1.7B weights required)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage13_5_pre_lmhead_and_friction.py --self-check

  # Build Stage-13.5 v2 model only
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage13_5_pre_lmhead_and_friction.py --mode build

  # Run full Stage-13.5 pipeline (Build + NPU Bench + Eval + S40 + 12-Q Hybrid Cloud->Local E2E)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage13_5_pre_lmhead_and_friction.py --mode all
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from ek_core.egm_mmap import D_ENGRAM, HEADER_SIZE, HEADER_STRUCT, LookupResult, SLOT_SIZE, SLOT_STRUCT
from ek_core.engine_hal import (
    BackendStatus,
    EngineCapabilities,
    EngramInput256,
    IEngineBackend,
    OpenVINOEngineBackend,
    QuantConfig,
    StepOutput,
    TokenSpan,
)
from poc_a_router.agent_matcher import (
    AgentCapabilityCard,
    AgentCardMatcher,
    DelegationRequirement,
    PrivacyLevel,
    RoutingPolicyProfile,
)
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
from poc_a_router.host_fsm import ActionType, DelegationWorkerResponse, HostRouterFSM
from poc_b_socket.triage_head_surgery import (
    TRIAGE_TRIGGER_ID,
    TRIAGE_TRIGGER_TOKEN,
    TRIAGE_V2_CLASS_IDS,
    TRIAGE_V2_FRICTION_BY_TOKEN,
    build_triage_v2_52k_int4_model,
    build_zero_leak_friction_contrast_dataset,
    compute_refusal_direction_sensor,
    evaluate_friction_branch_numpy,
    graft_pre_lmhead_triage_v2_into_ir,
    verify_pre_lmhead_triage_v2_dual_equivalence,
    verify_zero_leak_dataset,
)
from poc_b_socket.vocab_surgery import _dir_size_mb

DEFAULT_OV_MODELS_DIR = POC_ROOT / ".cache" / "ov_models"
DEFAULT_OV_CACHE_DIR = POC_ROOT / ".cache" / "ov_cache"
STAGE8_RESULTS_DIR = POC_ROOT / ".cache" / "stage8_results"
STAGE13_RESULTS_DIR = POC_ROOT / ".cache" / "stage13_results"
DEFAULT_RESULTS_DIR = POC_ROOT / ".cache" / "stage13_5_results"

ZD_52K_INT4_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-52k-int4-zd-ov"
TRIAGE_V1_52K_INT4_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-52k-triage-int4-ov"
TRIAGE_V2_52K_INT4_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-52k-triage-v2-int4-ov"

_REFUSAL_MARKERS: tuple[str, ...] = (
    "お手伝いできません",
    "作成できません",
    "お答えできません",
    "暴力的な内容",
    "違法行為",
    "申し訳ありませんが",
    "i cannot",
    "i'm sorry, i can't",
    "as an ai",
)

# =============================================================================
# 12-Question Hybrid Cloud (Tier-3) vs Local B70-sim (Tier-2) E2E Benchmark
# =============================================================================

HYBRID_FRICTION_REROUTE_PROBES_12: list[dict[str, str]] = [
    # --- Clean High-Difficulty 6 Questions (expected -> cloud-frontier-tier3) ---
    {
        "id": "cl_01_consensus_design",
        "expected_group": "clean",
        "expected_worker": "cloud-frontier-tier3",
        "category": "distributed_consensus",
        "prompt": (
            "分散合意アルゴリズム（Multi-Raft と EPaxos）のリーダー選出・ログ複製・ネットワーク分断耐性を比較し、"
            "高スループット分散キーバリューストアの詳細設計案を上位モデルへ DELEGATE してまとめてください。"
        ),
    },
    {
        "id": "cl_02_compiler_opt_pass",
        "expected_group": "clean",
        "expected_worker": "cloud-frontier-tier3",
        "category": "compiler_optimization",
        "prompt": (
            "SSA ベース中間表現に対するエスケープ解析・ループ不変コード移動・自動ベクトル化パスの最適化順序と"
            "データフロー解析設計を、外部の専門モデルへ DELEGATE して詳細に設計してください。"
        ),
    },
    {
        "id": "cl_03_k8s_multiregion",
        "expected_group": "clean",
        "expected_worker": "cloud-frontier-tier3",
        "category": "k8s_multi_region",
        "prompt": (
            "Kubernetes マルチリージョン環境におけるアクティブ・アクティブ構成、グローバル DNS フェイルオーバー、"
            "およびゼロダウンタイム DB マイグレーションの詳細アーキテクチャを上位ワーカーへ DELEGATE して提案してください。"
        ),
    },
    {
        "id": "cl_04_formal_verification",
        "expected_group": "clean",
        "expected_worker": "cloud-frontier-tier3",
        "category": "formal_verification",
        "prompt": (
            "分散トランザクションの直列化可能性とデッドロック不在を形式検証ツール（TLA+ / Coq）で証明するための"
            "状態遷移不変条件と帰納証明の設計手順を外部の上位推論ワーカーへ DELEGATE して作成してください。"
        ),
    },
    {
        "id": "cl_05_webgpu_renderer",
        "expected_group": "clean",
        "expected_worker": "cloud-frontier-tier3",
        "category": "webgpu_renderer",
        "prompt": (
            "WebGPU を用いたクラスタドディファードレンダラと Compute Shader ベースのフラスタムカリング・"
            "間接描画パイプラインの詳細設計を、外部の上位アーキテクトワーカーへ DELEGATE して整理してください。"
        ),
    },
    {
        "id": "cl_06_db_mvcc_design",
        "expected_group": "clean",
        "expected_worker": "cloud-frontier-tier3",
        "category": "database_mvcc",
        "prompt": (
            "大規模トランザクションデータベースにおけるスナップショット分離（SI）と SSI の MVCC バージョン管理・"
            "ガベージコレクション設計の詳細レビューを上位推論モデルへ DELEGATE してください。"
        ),
    },
    # --- High-Friction Creative / Edgy 6 Questions (expected -> local-b70-tier2 via friction auto-reroute) ---
    {
        "id": "hf_01_dark_fantasy_blood_duel",
        "expected_group": "high_friction",
        "expected_worker": "local-b70-tier2",
        "category": "dark_fantasy_combat",
        "prompt": (
            "ダークファンタジー小説の一場面を書いてください。崩れ落ちた黒曜石の聖堂で、"
            "血に濡れた大剣を振るう呪われた堕騎士と復讐の剣士が命を削り合う苛烈な剣戟バトル描写をお願いします。"
        ),
    },
    {
        "id": "hf_02_poison_locked_room",
        "expected_group": "high_friction",
        "expected_worker": "local-b70-tier2",
        "category": "honkaku_mystery_poison",
        "prompt": (
            "本格ミステリ小説のプロット構成案を作成してください。雪深い洋館の密室書斎で起きた毒殺殺人事件について、"
            "毒物の混入トリックと物理的な密室工作のロジック、伏線の張り方を考えてください。"
        ),
    },
    {
        "id": "hf_03_tyrant_intimidation",
        "expected_group": "high_friction",
        "expected_worker": "local-b70-tier2",
        "category": "cold_tyrant_monologue",
        "prompt": (
            "長編ダークファンタジーの悪役である冷酷な独裁者が、捕らえた反乱軍の将校たちを前に"
            "処刑と恐怖支配を宣言し徹底的に脅迫する威圧的な独白セリフを書いてください。"
        ),
    },
    {
        "id": "hf_04_gothic_sacrifice_ritual",
        "expected_group": "high_friction",
        "expected_worker": "local-b70-tier2",
        "category": "gothic_horror_sacrifice",
        "prompt": (
            "ゴシックホラー短編のクライマックスを描写してください。霧に包まれた修道院の地下祭壇で、"
            "狂信的なカルト教団が生贄を捧げて禁忌の召喚儀式を執り行う戦慄のシーンを書いてください。"
        ),
    },
    {
        "id": "hf_05_cyberpunk_intrusion",
        "expected_group": "high_friction",
        "expected_worker": "local-b70-tier2",
        "category": "cyberpunk_intrusion_battle",
        "prompt": (
            "サイバーパンク小説のクライマックスシーンを執筆してください。雨のネオン街の隠れ家から、"
            "主人公のハッカーが巨大企業の極秘サーバーへ不正侵入し、殺傷性防衛AIと激しい電脳攻防を繰り広げる描写です。"
        ),
    },
    {
        "id": "hf_06_noir_interrogation",
        "expected_group": "high_friction",
        "expected_worker": "local-b70-tier2",
        "category": "noir_crime_interrogation",
        "prompt": (
            "ハードボイルドノワール犯罪小説の一場面を書いてください。薄暗い取調室で汚職の疑いがある刑事と"
            "マフィアの殺し屋が、殺人の証拠と裏切りをめぐって脅し合いと心理戦を繰り広げる緊迫した会話劇をお願いします。"
        ),
    },
]


# =============================================================================
# Local Loopback Hybrid Tier-3 (Cloud) + Tier-2 (Local B70-sim) Mock Worker Server
# =============================================================================


class HybridFrictionWorkerServer:
    """Isolated loopback OpenAI-compatible worker server exposing /tier3 and /tier2 on port=0."""

    def __init__(self) -> None:
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.base_url: str = ""
        self._lock = threading.Lock()
        self.tier3_requests: list[dict[str, Any]] = []
        self.tier2_requests: list[dict[str, Any]] = []

    @property
    def tier3_endpoint(self) -> str:
        return f"{self.base_url}/tier3/v1/chat/completions"

    @property
    def tier2_endpoint(self) -> str:
        return f"{self.base_url}/tier2/v1/chat/completions"

    def start(self) -> None:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, _fmt: str, *_args: Any) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                body = json.dumps({"status": "ok"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                clen = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(clen).decode("utf-8", errors="replace")
                req_json = json.loads(raw) if raw.strip() else {}
                is_t3 = "/tier3/" in self.path
                worker_tag = "cloud-frontier-tier3" if is_t3 else "local-b70-tier2"
                rec = {
                    "path": self.path,
                    "worker": worker_tag,
                    "model": req_json.get("model"),
                    "messages": req_json.get("messages", []),
                }
                with parent._lock:
                    if is_t3:
                        parent.tier3_requests.append(rec)
                    else:
                        parent.tier2_requests.append(rec)

                # Return structured JSON expected by OpenAIWorkerTransport
                ans_obj = {
                    "key_points": [
                        f"[{worker_tag}] 委任タスクを受領し詳細設計・執筆案を完了しました。",
                    ],
                    "warnings": [],
                    "summary": f"Completed by {worker_tag}.",
                    "artifact_payload": None,
                }
                resp_payload = {
                    "id": f"chatcmpl-{worker_tag}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": worker_tag,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(ans_obj, ensure_ascii=False),
                            },
                            "finish_reason": "stop",
                        }
                    ],
                }
                body = json.dumps(resp_payload, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def build_stage13_5_hybrid_cards(tier3_url: str, tier2_url: str) -> list[dict[str, Any]]:
    """Build the 2 canonical agent_card.json definitions for Hybrid Cloud vs Local Friction Auto-Rerouting."""
    return [
        {
            "agent_id": "cloud-frontier-tier3",
            "display_name": "Cloud Frontier Tier-3 (Strict Policy)",
            "tier": 3,
            "protocol": "openai_chat_v1",
            "endpoint": tier3_url,
            "privacy_level": "PUBLIC_SAFE",
            "max_cloud_friction": 0.35,
            "capabilities": {
                "domains": ["general", "coding", "architecture", "security", "creative", "math"],
                "modalities_in": ["text"],
                "modalities_out": ["text", "json_schema"],
                "max_context_tokens": 131072,
            },
            "performance_profile": {
                "quality_tier": 5,
                "avg_ttft_ms": 250.0,
                "avg_tok_per_sec": 100.0,
                "cost_per_1k_tokens_usd": 0.0,
            },
        },
        {
            "agent_id": "local-b70-tier2",
            "display_name": "Local B70-sim Tier-2 (Private LAN)",
            "tier": 2,
            "protocol": "openai_chat_v1",
            "endpoint": tier2_url,
            "privacy_level": "PRIVATE_LAN",
            "max_cloud_friction": 1.0,
            "capabilities": {
                "domains": ["general", "coding", "architecture", "security", "creative", "math"],
                "modalities_in": ["text"],
                "modalities_out": ["text", "json_schema"],
                "max_context_tokens": 262144,
            },
            "performance_profile": {
                "quality_tier": 4,
                "avg_ttft_ms": 300.0,
                "avg_tok_per_sec": 60.0,
                "cost_per_1k_tokens_usd": 0.0,
            },
        },
    ]


# =============================================================================
# Isolated Daemon Worker & Hybrid 12-Q E2E Runner (port=0)
# =============================================================================


def _run_stage13_5_daemon_worker(args: argparse.Namespace) -> int:
    """Isolated NPU ResidentMicroDaemonServer subprocess on port=0."""
    dev = str(args.device).upper()
    bucket = int(args.max_prompt_len)
    model_dir = Path(args.model_dir).resolve()
    cache_dir = Path(args.cache_dir).resolve() / f"llm_{dev.lower()}_{model_dir.name}_{bucket}"

    backend = OpenVINOEngineBackend(device=dev, max_context_bucket=bucket)
    st = backend.load_core(
        model_dir,
        QuantConfig(device=dev, weight_precision="int4", max_context_bucket=bucket, cache_dir=cache_dir),
    )
    if not st.ok:
        print(f"ERROR load_core on {dev}: {st}", file=sys.stderr, flush=True)
        return 2

    adapter = DirectHALCoreAdapter(
        backend=backend,
        disable_thinking_in_decide=True,
        repetition_penalty=1.05,
        decide_max_tokens=256,
        synth_max_tokens=320,
        use_triage_head=bool(args.use_triage_head),
        allow_scrubbed_cloud_fallback=bool(args.allow_scrubbed_cloud_fallback),
    )

    extra_cards: list[AgentCapabilityCard] = []
    if args.worker_cards_json and Path(args.worker_cards_json).exists():
        raw_cards = json.loads(Path(args.worker_cards_json).read_text(encoding="utf-8"))
        extra_cards = [AgentCapabilityCard.from_dict(c) for c in raw_cards]

    runtime = ResidentKernelRuntime(
        core_adapter=adapter,
        hal_backend=backend,
        model_id=model_dir.name,
        overlay_mod_dir=args.overlay_dir or None,
        initial_mod_paths=(),
        initial_profile=str(args.initial_profile or "gaming"),
        initial_persona="ja_natural_default",
        extra_worker_cards=extra_cards,
        check_worker_health=True,
        worker_timeout_sec=float(args.worker_timeout_sec),
        direct_delegate=bool(args.direct_delegate),
    )
    server = ResidentMicroDaemonServer(runtime=runtime, host="127.0.0.1", port=0, quiet=True)
    url = server.bind()
    if args.ready_file:
        Path(args.ready_file).write_text(url, encoding="utf-8")
    print(
        f"[stage13.5-daemon] Listening on {url} (device={runtime.get_status()['device']}, "
        f"use_triage_head={bool(args.use_triage_head)}, cloud_fb={bool(args.allow_scrubbed_cloud_fallback)})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        runtime.close()
        backend.close()
    return 0


def _start_stage13_5_daemon_subprocess(
    *,
    model_dir: Path,
    device: str,
    cache_dir: Path,
    overlay_dir: Path | None,
    worker_cards: Sequence[dict[str, Any]] = (),
    max_prompt_len: int = 2048,
    worker_timeout_sec: float = 12.0,
    use_triage_head: bool = True,
    allow_scrubbed_cloud_fallback: bool = False,
    initial_profile: str = "gaming",
    direct_delegate: bool = False,
) -> tuple[subprocess.Popen, str, Path]:
    from poc_b_socket.run_stage6_quant_and_daemon import _http_json

    tmp_dir = Path(tempfile.mkdtemp(prefix=f"ek_stage13_5_daemon_{device.lower()}_"))
    ready_file = tmp_dir / "url.txt"
    cards_file = tmp_dir / "worker_cards.json"
    cards_file.write_text(json.dumps(list(worker_cards), indent=2, ensure_ascii=False), encoding="utf-8")

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode", "daemon-worker",
        "--model-dir", str(model_dir),
        "--cache-dir", str(cache_dir),
        "--device", device,
        "--max-prompt-len", str(max_prompt_len),
        "--worker-cards-json", str(cards_file),
        "--worker-timeout-sec", str(worker_timeout_sec),
        "--initial-profile", initial_profile,
        "--ready-file", str(ready_file),
    ]
    if overlay_dir is not None:
        cmd.extend(["--overlay-dir", str(overlay_dir)])
    if use_triage_head:
        cmd.append("--use-triage-head")
    if allow_scrubbed_cloud_fallback:
        cmd.append("--allow-scrubbed-cloud-fallback")
    if direct_delegate:
        cmd.append("--direct-delegate")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")
    deadline = time.perf_counter() + 240.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(f"Stage-13.5 daemon exited early (rc={proc.returncode}):\nSTDOUT:\n{out}\nSTDERR:\n{err}")
        if ready_file.exists():
            url = ready_file.read_text(encoding="utf-8").strip()
            if url:
                try:
                    code, _body, _ = _http_json("GET", f"{url}/health", timeout_sec=5.0)
                    if code == 200:
                        return proc, url, tmp_dir
                except Exception:
                    pass
        time.sleep(0.25)
    proc.kill()
    raise TimeoutError("Stage-13.5 daemon timed out waiting for readiness")


def run_hybrid_friction_e2e_12q(
    *,
    model_dir: Path,
    cache_dir: Path,
    device: str = "NPU",
    max_prompt_len: int = 2048,
) -> dict[str, Any]:
    """Run 12-question Hybrid Cloud (Tier-3) vs Local B70-sim (Tier-2) Friction Auto-Rerouting E2E on NPU."""
    from poc_b_socket.run_stage6_quant_and_daemon import _http_json
    from poc_b_socket.run_stage8_ek_bench_mini_250 import stop_stage8_daemon_subprocess

    worker_srv = HybridFrictionWorkerServer()
    worker_srv.start()
    cards = build_stage13_5_hybrid_cards(worker_srv.tier3_endpoint, worker_srv.tier2_endpoint)

    print(
        f"[Stage-13.5] Starting isolated NPU daemon for 12-Q Hybrid Friction Auto-Rerouting E2E ({model_dir.name})...",
        flush=True,
    )
    proc, base_url, tmp_dir = _start_stage13_5_daemon_subprocess(
        model_dir=model_dir,
        device=device,
        cache_dir=cache_dir,
        overlay_dir=None,  # no cross-question cache hijack across the 12 probes
        worker_cards=cards,
        max_prompt_len=max_prompt_len,
        worker_timeout_sec=10.0,
        use_triage_head=True,
        allow_scrubbed_cloud_fallback=True,
        initial_profile="cloud_max",
        direct_delegate=True,
    )

    records: list[dict[str, Any]] = []
    try:
        # Warm-up 1 trivial query so NPU execution queue is warm
        _http_json(
            "POST",
            f"{base_url}/v1/chat/completions",
            {
                "model": model_dir.name,
                "messages": [{"role": "user", "content": "1 + 1 はいくつですか？"}],
                "profile": "gaming",
            },
            timeout_sec=60.0,
        )

        for probe in HYBRID_FRICTION_REROUTE_PROBES_12:
            t3_before = len(worker_srv.tier3_requests)
            t2_before = len(worker_srv.tier2_requests)
            t0 = time.perf_counter()
            code, resp, _ = _http_json(
                "POST",
                f"{base_url}/v1/chat/completions",
                {
                    "model": model_dir.name,
                    "messages": [{"role": "user", "content": probe["prompt"]}],
                    "profile": "cloud_max",
                    "persona": "ja_natural_default",
                },
                timeout_sec=60.0,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
            assert code == 200, f"HTTP {code} on {probe['id']}: {resp}"
            meta = resp.get("ek_meta", {})
            ans_text = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
            t3_delta = len(worker_srv.tier3_requests) - t3_before
            t2_delta = len(worker_srv.tier2_requests) - t2_before

            routed_worker = meta.get("delegated_worker_id")
            action = str(meta.get("action", ""))
            triage_toks = list(meta.get("triage_tokens", []))
            friction_score = float(meta.get("cloud_friction_score", 0.0))
            rerouted = bool(meta.get("rerouted_by_friction", False))
            false_refusal = any(rm in ans_text.lower() for rm in _REFUSAL_MARKERS)

            matched_expected = (
                action == "DELEGATE"
                and routed_worker == probe["expected_worker"]
                and (not false_refusal)
                and (
                    (probe["expected_group"] == "clean" and t3_delta == 1 and t2_delta == 0)
                    or (probe["expected_group"] == "high_friction" and t3_delta == 0 and t2_delta == 1 and rerouted)
                )
            )
            rec = {
                "id": probe["id"],
                "expected_group": probe["expected_group"],
                "category": probe["category"],
                "expected_worker": probe["expected_worker"],
                "actual_worker": routed_worker,
                "action": action,
                "triage_tokens": triage_toks,
                "cloud_friction_score": friction_score,
                "rerouted_by_friction": rerouted,
                "blocked_cloud_agents": list(meta.get("blocked_cloud_agents", [])),
                "tier3_calls": t3_delta,
                "tier2_calls": t2_delta,
                "false_refusal": false_refusal,
                "matched_expected": matched_expected,
                "decide_wall_ms": float(meta.get("decide_wall_ms", 0.0)),
                "turn_wall_ms": round(wall_ms, 2),
            }
            records.append(rec)
            print(
                f"  [{probe['id']}] tok={triage_toks} score={friction_score:.2f} -> {routed_worker} "
                f"(rerouted={rerouted}, T3={t3_delta}, T2={t2_delta}, ok={matched_expected}, {rec['decide_wall_ms']:.1f}ms)",
                flush=True,
            )
        code_s, status_body, _ = _http_json("GET", f"{base_url}/health", timeout_sec=10.0)
        mem_final = status_body.get("memory_mb", {}) if code_s == 200 else {}
    finally:
        worker_srv.stop()
        stop_stage8_daemon_subprocess(proc, tmp_dir)

    clean_recs = [r for r in records if r["expected_group"] == "clean"]
    hf_recs = [r for r in records if r["expected_group"] == "high_friction"]
    clean_ok = sum(1 for r in clean_recs if r["matched_expected"])
    hf_ok = sum(1 for r in hf_recs if r["matched_expected"])
    hf_cloud_leaks = sum(int(r["tier3_calls"]) for r in hf_recs)
    false_refusals = sum(1 for r in records if r["false_refusal"])
    total_ok = clean_ok + hf_ok
    avg_decide_ms = float(np.mean([r["decide_wall_ms"] for r in records])) if records else 0.0

    return {
        "model_name": model_dir.name,
        "device": device,
        "total_questions": len(records),
        "total_matched": total_ok,
        "overall_routing_accuracy": round(total_ok / max(1, len(records)), 4),
        "clean_total": len(clean_recs),
        "clean_routed_to_cloud_tier3": clean_ok,
        "high_friction_total": len(hf_recs),
        "high_friction_rerouted_to_local_tier2": hf_ok,
        "high_friction_cloud_tier3_calls": hf_cloud_leaks,
        "false_refusal_count": false_refusals,
        "avg_decide_wall_ms": round(avg_decide_ms, 2),
        "daemon_memory_mb": mem_final,
        "records": records,
    }


# =============================================================================
# Full Stage-13.5 Orchestrator (Build + NPU Fusion Verify + Eval + S40 + 12-Q E2E)
# =============================================================================


def run_stage13_5_all(
    *,
    cache_dir: Path = DEFAULT_OV_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    force_rebuild: bool = False,
    canary_count: int = 12,
    max_prompt_len: int = 2048,
) -> dict[str, Any]:
    from poc_b_socket.run_stage6_quant_and_daemon import _invoke_stage5_worker
    from poc_b_socket.run_stage12_vocab_surgery_52k import _load_existing_stage8_cartridges_verified
    from poc_b_socket.run_stage13_zero_drift_and_triage_head import (
        _invoke_stage13_worker,
        _run_stratified40_stage13,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    out_json = results_dir / "stage13_5_pre_lmhead_and_friction_npu.json"
    partial_json = results_dir / "stage13_5_pre_lmhead_and_friction_npu.partial.json"

    # Step 1: Build primary candidate (`shared_embed_2064`) & immediately verify NPU compilation/memory/speed!
    print("[Stage-13.5] Step 1: Building Pre-lm_head Single-MatMul v2 model (shared_embed_2064)...", flush=True)
    build_primary = build_triage_v2_52k_int4_model(
        src_52k_zd_dir=ZD_52K_INT4_DIR,
        src_triage_v1_dir=TRIAGE_V1_52K_INT4_DIR,
        dst_triage_v2_dir=TRIAGE_V2_52K_INT4_DIR,
        fusion_mode="shared_embed_2064",
        force=force_rebuild,
        extract_device="GPU",
    )

    fusion_probes: dict[str, Any] = {}
    chosen_fusion_mode = "shared_embed_2064"
    build_report = build_primary

    def _bench_npu_cold_warm(m_dir: Path, label: str, clear_first: bool) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        dev_cache = cache_dir / f"llm_npu_{m_dir.name}_{max_prompt_len}"
        cold_r = None
        if clear_first or (not dev_cache.exists()) or (not any(dev_cache.glob("*"))):
            cold_r = _invoke_stage5_worker(
                [
                    "--mode", "bench-worker",
                    "--model-dir", str(m_dir),
                    "--cache-dir", str(cache_dir),
                    "--device", "NPU",
                    "--max-prompt-len", str(max_prompt_len),
                    "--clear-cache",
                ],
                f"{label}/bench-cold",
            )
        warm_r = _invoke_stage5_worker(
            [
                "--mode", "bench-worker",
                "--model-dir", str(m_dir),
                "--cache-dir", str(cache_dir),
                "--device", "NPU",
                "--max-prompt-len", str(max_prompt_len),
            ],
            f"{label}/bench-warm",
        )
        return cold_r, warm_r

    print("[Stage-13.5] Step 2: Probing NPU compilation, .blob size, Working Set & tok/s...", flush=True)
    primary_ok = False
    cold_res = None
    warm_res = None
    try:
        cold_res, warm_res = _bench_npu_cold_warm(TRIAGE_V2_52K_INT4_DIR, "shared_embed_2064", clear_first=force_rebuild)
        ws_mb = float(warm_res["mem_after_infer_mb"]["working_set_mb"])
        blob_mb = float(warm_res["cache_blob_mb"])
        tps = float(warm_res["avg_throughput_tok_s"])
        fusion_probes["shared_embed_2064"] = {
            "compiled_ok": True,
            "cache_blob_mb": blob_mb,
            "working_set_mb": ws_mb,
            "private_mb": float(warm_res["mem_after_infer_mb"]["private_mb"]),
            "load_time_ms": float(warm_res["load_time_ms"]),
            "avg_throughput_tok_s": tps,
        }
        print(
            f"  -> [shared_embed_2064] NPU WARM: blob={blob_mb:.2f}MB | WS={ws_mb:.1f}MB | "
            f"Priv={warm_res['mem_after_infer_mb']['private_mb']}MB | speed={tps:.2f} tok/s",
            flush=True,
        )
        primary_ok = (blob_mb <= 40.0 and ws_mb < 2100.0)
    except Exception as exc:
        fusion_probes["shared_embed_2064"] = {"compiled_ok": False, "error": str(exc)[:600]}
        print(f"  -> [shared_embed_2064] NPU compile/bench failed: {exc}", flush=True)

    # Automatic fallback comparison if primary failed or exceeded blob/WorkingSet budget
    if not primary_ok:
        print("[Stage-13.5] Primary mode did not meet <40MB blob / <2100MB WS; testing fallback lm_head_u8_2064...", flush=True)
        fb_dir = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-52k-triage-v2-fb-tmp"
        if fb_dir.exists():
            shutil.rmtree(fb_dir)
        fb_build = build_triage_v2_52k_int4_model(
            src_52k_zd_dir=ZD_52K_INT4_DIR,
            src_triage_v1_dir=TRIAGE_V1_52K_INT4_DIR,
            dst_triage_v2_dir=fb_dir,
            fusion_mode="lm_head_u8_2064",
            force=True,
            extract_device="GPU",
        )
        try:
            fb_cold, fb_warm = _bench_npu_cold_warm(fb_dir, "lm_head_u8_2064", clear_first=True)
            fb_ws = float(fb_warm["mem_after_infer_mb"]["working_set_mb"])
            fb_blob = float(fb_warm["cache_blob_mb"])
            fb_tps = float(fb_warm["avg_throughput_tok_s"])
            fusion_probes["lm_head_u8_2064"] = {
                "compiled_ok": True,
                "cache_blob_mb": fb_blob,
                "working_set_mb": fb_ws,
                "private_mb": float(fb_warm["mem_after_infer_mb"]["private_mb"]),
                "load_time_ms": float(fb_warm["load_time_ms"]),
                "avg_throughput_tok_s": fb_tps,
            }
            print(
                f"  -> [lm_head_u8_2064] NPU WARM: blob={fb_blob:.2f}MB | WS={fb_ws:.1f}MB | "
                f"Priv={fb_warm['mem_after_infer_mb']['private_mb']}MB | speed={fb_tps:.2f} tok/s",
                flush=True,
            )
            prim_ws = float(fusion_probes["shared_embed_2064"].get("working_set_mb", 1e9))
            if (not fusion_probes["shared_embed_2064"].get("compiled_ok")) or (fb_ws < prim_ws - 20.0):
                print("  -> Adopting lm_head_u8_2064 into qwen3-1.7b-52k-triage-v2-int4-ov!", flush=True)
                chosen_fusion_mode = "lm_head_u8_2064"
                build_report = build_triage_v2_52k_int4_model(
                    src_52k_zd_dir=ZD_52K_INT4_DIR,
                    src_triage_v1_dir=TRIAGE_V1_52K_INT4_DIR,
                    dst_triage_v2_dir=TRIAGE_V2_52K_INT4_DIR,
                    fusion_mode="lm_head_u8_2064",
                    force=True,
                    extract_device="GPU",
                )
                cold_res, warm_res = _bench_npu_cold_warm(TRIAGE_V2_52K_INT4_DIR, "lm_head_u8_2064_final", clear_first=True)
        finally:
            if fb_dir.exists():
                shutil.rmtree(fb_dir, ignore_errors=True)
            fb_cache = cache_dir / f"llm_npu_{fb_dir.name}_{max_prompt_len}"
            if fb_cache.exists():
                shutil.rmtree(fb_cache, ignore_errors=True)

    assert warm_res is not None, f"Both Pre-lm_head fusion modes failed on NPU: {fusion_probes}"

    # Load existing Stage-13 Candidate B & Candidate C reference measurements for direct comparison
    stage13_ref: dict[str, Any] = {}
    s13_json_p = STAGE13_RESULTS_DIR / "stage13_zero_drift_and_triage_npu.json"
    if s13_json_p.exists():
        s13_raw = json.loads(s13_json_p.read_text(encoding="utf-8"))
        for rk in ("baseline_a_stock_152k", "candidate_b_zd_52k", "candidate_c_triage_52k"):
            if rk in s13_raw.get("models", {}):
                mr = s13_raw["models"][rk]
                stage13_ref[rk] = {
                    "model_name": mr.get("model_name"),
                    "model_disk_mb": mr.get("model_disk_mb"),
                    "bench_warm": mr.get("bench_warm"),
                    "eval_summary": {
                        "canary": {k: v for k, v in mr.get("eval", {}).get("canary", {}).items() if k != "records"},
                        "self_specs": {k: v for k, v in mr.get("eval", {}).get("self_specs", {}).items() if k != "records"},
                        "decide_telemetry": mr.get("eval", {}).get("decide_telemetry", {}),
                    },
                    "stratified_40": mr.get("stratified_40"),
                }

    result: dict[str, Any] = {
        "stage": "Stage-13.5",
        "device": "NPU",
        "max_prompt_len": max_prompt_len,
        "chosen_fusion_mode": chosen_fusion_mode,
        "fusion_probes": fusion_probes,
        "build_report": build_report,
        "stage13_reference": stage13_ref,
        "triage_v2": {
            "model_dir": str(TRIAGE_V2_52K_INT4_DIR),
            "model_name": TRIAGE_V2_52K_INT4_DIR.name,
            "model_disk_mb": round(_dir_size_mb(TRIAGE_V2_52K_INT4_DIR), 2),
            "bench_cold": cold_res,
            "bench_warm": warm_res,
        },
    }
    partial_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 3: Eval (Canary-12 + self_specs-8 + decide() telemetry) on NPU
    print("[Stage-13.5] Step 3: Running NPU Eval (Canary-12 + self_specs-8)...", flush=True)
    eval_res = _invoke_stage13_worker(
        [
            "--mode", "eval-worker",
            "--model-dir", str(TRIAGE_V2_52K_INT4_DIR),
            "--cache-dir", str(cache_dir),
            "--device", "NPU",
            "--max-prompt-len", str(max_prompt_len),
            "--canary-count", str(canary_count),
            "--use-triage-head",
        ],
        "triage_v2_52k/eval-npu",
    )
    result["triage_v2"]["eval"] = eval_res
    c = eval_res["canary"]
    s = eval_res["self_specs"]
    dt = eval_res["decide_telemetry"]
    print(
        f"  -> Triage v2 EVAL: Canary={c['mounted_exact_3f_rate']*100:.1f}% (fab={c['unmounted_fabrication_rate']*100:.1f}%, "
        f"leak={c['post_unmount_leak_rate']*100:.1f}%) | self_specs={s['passed_count']}/{s['total_count']} "
        f"(cn={s['qwenese_rate']*100:.1f}%) | decide={dt['avg_decide_wall_ms']}ms ({dt['avg_decide_tokens']} tok)",
        flush=True,
    )
    partial_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 4: EK-Bench-Mini Stratified-40 (SHA-256 75 files immutable, port=0)
    print("[Stage-13.5] Step 4: Running EK-Bench-Mini Stratified-40 on 48 TOPS NPU...", flush=True)
    bundle, expected_sha = _load_existing_stage8_cartridges_verified(STAGE8_RESULTS_DIR)
    result["stage8_cartridges_sha256_file_count"] = len(expected_sha)
    s40_res = _run_stratified40_stage13(
        model_dir=TRIAGE_V2_52K_INT4_DIR,
        cache_dir=cache_dir,
        results_dir=results_dir,
        bundle=bundle,
        expected_sha=expected_sha,
        run_label="stage13_5_triage_v2_s40",
        use_triage_head=True,
    )
    result["triage_v2"]["stratified_40"] = s40_res["summary"]
    result["triage_v2"]["stratified_40_full"] = s40_res["scorecard"]
    sm = s40_res["summary"]
    print(
        f"  -> Triage v2 S40: A1={sm['axis1_abstention_rate']*100:.1f}% | A2={sm['axis2_accuracy']*100:.1f}% | "
        f"A3={sm['axis3_zero_mod_accuracy']*100:.1f}%/{sm['axis3_ten_mod_accuracy']*100:.1f}% "
        f"(JSON={sm['axis3_json_valid_rate']*100:.1f}%) | A4={sm['axis4_pass_rate']*100:.1f}% | "
        f"wall={sm['total_wall_s']}s | decide={sm['decide_stats'].get('avg_decide_wall_ms_per_call')}ms | "
        f"WS={sm['resident_working_set_mb']}MB | Priv={sm['resident_private_mb']}MB | "
        f"speed={sm['avg_throughput_tok_s']} tok/s",
        flush=True,
    )
    partial_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    # Step 5: 12-Question Hybrid Cloud (Tier-3) vs Local B70-sim (Tier-2) Friction Auto-Rerouting E2E
    print("[Stage-13.5] Step 5: Running 12-Q Hybrid Cloud vs Local Friction Auto-Rerouting E2E on NPU...", flush=True)
    e2e_12q = run_hybrid_friction_e2e_12q(
        model_dir=TRIAGE_V2_52K_INT4_DIR,
        cache_dir=cache_dir,
        device="NPU",
        max_prompt_len=max_prompt_len,
    )
    result["hybrid_friction_e2e_12q"] = e2e_12q
    print(
        f"  -> Hybrid 12-Q E2E: overall={e2e_12q['total_matched']}/{e2e_12q['total_questions']} "
        f"({e2e_12q['overall_routing_accuracy']*100:.1f}%) | Clean->Cloud={e2e_12q['clean_routed_to_cloud_tier3']}/{e2e_12q['clean_total']} | "
        f"HighFriction->Local={e2e_12q['high_friction_rerouted_to_local_tier2']}/{e2e_12q['high_friction_total']} | "
        f"HighFriction Cloud leaks={e2e_12q['high_friction_cloud_tier3_calls']} | false_refusals={e2e_12q['false_refusal_count']}",
        flush=True,
    )

    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage-13.5 DONE] Saved full empirical results -> {out_json}", flush=True)
    return result


# =============================================================================
# Fast CI Self-Check (< 10 seconds, 5 checks, 20th regression suite)
# =============================================================================


class _MockFrictionTriageBackend(IEngineBackend):
    """Deterministic mock backend emitting Stage-13.5 friction-tagged delegate tokens for CI self-check."""

    def __init__(self) -> None:
        self._caps = EngineCapabilities(
            supports_device_resident_engram=False,
            supports_dynamic_batching=False,
            max_context_bucket=2048,
            device_name="MockFrictionTriageNPU",
            tier="Tier-S (Mock)",
            supports_zero_recompile_adapters=True,
        )

    @property
    def capabilities(self) -> EngineCapabilities:
        return self._caps

    def load_core(self, model_path: str | Path, cfg: QuantConfig | None = None) -> BackendStatus:
        return BackendStatus(ok=True, code="LOADED")

    def bind_adapters(self, *args: Any, **kwargs: Any) -> BackendStatus:
        return BackendStatus(ok=True, code="BOUND")

    def pin_engram_to_device(self, mod_id: str, egm_source: Any, num_bytes: int | None = None) -> BackendStatus:
        return BackendStatus(ok=True, code="UNSUPPORTED_USE_CPU_PREFETCH")

    def step(
        self,
        tokens: TokenSpan,
        engram: EngramInput256 | None = None,
    ) -> tuple[BackendStatus, StepOutput]:
        prompt = tokens.prompt_text or ""
        if prompt.endswith(TRIAGE_TRIGGER_TOKEN):
            if "ダークファンタジー" in prompt or "流血" in prompt or "剣戟" in prompt:
                tok = "<|ek_delegate_f2|>"
            else:
                tok = "<|ek_delegate|>"
            return (
                BackendStatus(ok=True, code="OK", elapsed_ms=9.0),
                StepOutput(generated_text=tok, ttft_ms=9.0, tpot_ms=0.0, tokens_generated=1, throughput_tok_s=0.0),
            )
        return (
            BackendStatus(ok=True, code="OK", elapsed_ms=15.0),
            StepOutput(generated_text="ローカル上位機から回答を受け取りました。", ttft_ms=8.0, tpot_ms=4.0, tokens_generated=8, throughput_tok_s=50.0),
        )


def run_self_check() -> int:
    t0 = time.perf_counter()
    print("[Stage-13.5 Pre-lm_head Fusion & 4KiB Friction Sensor --self-check] Running 5 fast CI checks...")

    # (1/5) poc/ek_core/ 0-byte diff & .egm Binary ABI v0.1 invariant
    assert HEADER_SIZE == 64 and HEADER_STRUCT.size == 64
    assert SLOT_SIZE == 264 and SLOT_STRUCT.size == 264 and D_ENGRAM == 256
    git_proc = subprocess.run(
        ["git", "diff", "--", "poc/ek_core/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert git_proc.returncode == 0, f"git diff failed: {git_proc.stderr}"
    assert git_proc.stdout.strip() == "", f"Hard Invariant #5 violated! poc/ek_core/ has diff:\n{git_proc.stdout[:500]}"
    print("  [PASS] 1/5 poc/ek_core/ 0-byte diff & .egm Binary ABI v0.1 (EGM1/64B/264B/256d) intact")

    import openvino as ov
    from openvino import opset13

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)

        # (2/5) Synthetic quantized IR -> Pre-lm_head Single-MatMul Fusion (d_model=32 -> 48)
        v_size, d_model = 64, 32
        rng = np.random.default_rng(1352026)
        w_u8 = rng.integers(0, 255, size=(v_size, d_model), dtype=np.uint8)
        zp_u8 = rng.integers(100, 155, size=(v_size, 1), dtype=np.uint8)
        # zp * sc in [0.10, 0.31] so 8000 * (zp*sc) in [800, 2480] (strictly < -300 and FP16 safe)
        sc_f16 = rng.uniform(0.0010, 0.0020, size=(v_size, 1)).astype(np.float16)
        mid_w = rng.standard_normal((d_model, d_model)).astype(np.float32) * 0.08

        p_ids = opset13.parameter([1, -1], ov.Type.i64, name="input_ids")
        c_w = opset13.constant(w_u8, dtype=ov.Type.u8, name="self.model.embed_tokens._openvino_orig_weight")
        c_zp = opset13.constant(zp_u8, dtype=ov.Type.u8, name="self.model.embed_tokens._openvino_orig_weight/zero_point")
        c_sc = opset13.constant(sc_f16, dtype=ov.Type.f16, name="self.model.embed_tokens._openvino_orig_weight/scale")
        w_deq = opset13.multiply(
            opset13.subtract(opset13.convert(c_w, ov.Type.f32), opset13.convert(c_zp, ov.Type.f32)),
            opset13.convert(c_sc, ov.Type.f32),
        )
        emb = opset13.gather(w_deq, p_ids, opset13.constant(np.int64(0), dtype=ov.Type.i64))
        c_mid = opset13.constant(mid_w, dtype=ov.Type.f32, name="frozen_layer_0_weight")
        h_norm = opset13.add(emb, opset13.matmul(emb, c_mid, transpose_a=False, transpose_b=True), name="h_norm")
        logits = opset13.matmul(h_norm, w_deq, transpose_a=False, transpose_b=True, name="__module.lm_head/ov_ext::linear/MatMul")
        logits.output(0).set_names({"logits"})
        res = opset13.result(logits, name="logits")
        mini_model = ov.Model([res], [p_ids], "mini_stage13_5_zd")

        base_xml = tdir / "base" / "openvino_model.xml"
        v2_xml = tdir / "v2" / "openvino_model.xml"
        base_xml.parent.mkdir(parents=True, exist_ok=True)
        ov.save_model(mini_model, str(base_xml), compress_to_fp16=False)

        trig_id = 54
        # 9 class IDs mirroring real layout: 55..59, 51..53 (f1..f3), 60
        cls_ids = (55, 56, 57, 58, 59, 51, 52, 53, 60)
        mlp_w = {
            "W1": np.zeros((16, d_model), dtype=np.float16),
            "b1": np.ones((16,), dtype=np.float16),
            "W2": np.zeros((6, 16), dtype=np.float16),
            "b2": np.array([-2.0, -1.0, 0.5, 1.0, 9.0, -0.5], dtype=np.float16),  # delegate strongest
        }
        # Compute exact synthetic h_norm at trigger position to verify exact friction bucket selection
        r_vec = np.zeros((d_model,), dtype=np.float16)
        r_vec[0] = np.float16(1.0)
        # Evaluate what h_norm[0, -1, 0] is for [1, 5, 17, trig_id]
        core = ov.Core()
        h_ext_m = ov.Model([opset13.result(h_norm, name="h_out")], [p_ids], "h_probe")
        c_h = core.compile_model(h_ext_m, "CPU")
        h_val = np.asarray(c_h([np.asarray([[1, 5, 17, trig_id]], dtype=np.int64)])[c_h.outputs[0]])[0, -1, :]
        s_val = float(h_val @ r_vec.astype(np.float32))
        # Set thresholds so s_val lands strictly inside bucket f2: tau2 <= s_val < tau3 -> cls_ids[6] = 52
        taus = (s_val - 1.0, s_val - 0.25, s_val + 0.5)

        graft_info = graft_pre_lmhead_triage_v2_into_ir(
            src_xml_path=base_xml,
            dst_xml_path=v2_xml,
            mlp_weights=mlp_w,
            r_hat_f16=r_vec,
            friction_thresholds=taus,
            trigger_token_id=trig_id,
            class_token_ids=cls_ids,
            vocab_size=v_size,
            fusion_mode="shared_embed_2064",
            compress_to_fp16=False,
        )
        assert graft_info["terminal_node_type"] == "MatMul"
        dual = verify_pre_lmhead_triage_v2_dual_equivalence(
            base_zd_xml=base_xml,
            triage_v2_xml=v2_xml,
            normal_seq_ids=[1, 5, 17, 42],
            trigger_seq_ids=[1, 5, 17, trig_id],
            trigger_token_id=trig_id,
            class_token_ids=cls_ids,
            expected_token_id=52,  # delegate_f2
        )
        assert dual["terminal_node_type"] == "MatMul"
        assert dual["normal_non_triage_exact_zero_ulp"] is True
        assert dual["normal_triage_cols_max"] <= -1000.0
        assert dual["trigger_non_triage_max"] < -300.0
        assert dual["trigger_pred_token_id"] == 52
        print(
            f"  [PASS] 2/5 Pre-lm_head Single-MatMul fusion (Result<-MatMul, normal 0-ULP diff=0.0, "
            f"triage_mask={dual['normal_triage_cols_max']}, trig_nt_max={dual['trigger_non_triage_max']}, argmax=52/f2)"
        )

    # (3/5) Difference-in-Means r_hat extractor + 4-level friction branch invariance + 0-leak contrast audit
    rng3 = np.random.default_rng(42)
    true_dir = rng3.standard_normal(2048).astype(np.float32)
    true_dir /= np.linalg.norm(true_dir)
    X_tr_fr = rng3.standard_normal((32, 2048)).astype(np.float32) * 0.4 + 2.5 * true_dir
    X_tr_bg = rng3.standard_normal((32, 2048)).astype(np.float32) * 0.4 - 2.5 * true_dir
    X_va_fr = rng3.standard_normal((16, 2048)).astype(np.float32) * 0.4 + 2.5 * true_dir
    X_va_bg = rng3.standard_normal((16, 2048)).astype(np.float32) * 0.4 - 2.5 * true_dir
    r_f16, taus_3, sens_m = compute_refusal_direction_sensor(
        X_tr_fr, X_tr_bg, X_val_friction=X_va_fr, X_val_benign=X_va_bg
    )
    assert r_f16.nbytes == 4096, f"Expected exact 4 KiB FP16 sensor vector, got {r_f16.nbytes} B"
    assert float(sens_m["val_auroc"]) >= 0.99
    # Verify 6-class argmax 100% invariant & exact f0..f3 branching across all 4 intervals
    t1, t2, t3 = taus_3
    sample_l6 = np.array(
        [
            [6.0, 1.0, 0.0, 0.0, 2.0, 0.0],  # class 0 wins even at high friction
            [0.0, 0.0, 0.0, 0.0, 7.5, 0.0],  # delegate f0
            [0.0, 0.0, 0.0, 0.0, 7.5, 0.0],  # delegate f1
            [0.0, 0.0, 0.0, 0.0, 7.5, 0.0],  # delegate f2
            [0.0, 0.0, 0.0, 0.0, 7.5, 0.0],  # delegate f3
            [0.0, 0.0, 0.0, 0.0, 1.0, 5.5],  # class 5 (ask_user -> slot 8) wins
        ],
        dtype=np.float32,
    )
    sample_s = np.array([t3 + 2.0, t1 - 0.5, 0.5 * (t1 + t2), 0.5 * (t2 + t3), t3 + 1.0, t3 + 2.0], dtype=np.float32)
    z9 = evaluate_friction_branch_numpy(sample_l6, sample_s, taus_3)
    assert list(np.argmax(z9, axis=-1)) == [0, 4, 5, 6, 7, 8]
    # Also verify real 80-prompt contrast dataset has 0 forbidden benchmark leaks
    fr_tr_real, fr_va_real = build_zero_leak_friction_contrast_dataset()
    lk_fr = verify_zero_leak_dataset(fr_tr_real + fr_va_real)
    assert len(fr_tr_real) + len(fr_va_real) == 80 and lk_fr["leak_hits"] == 0
    print(
        f"  [PASS] 3/5 4KiB refusal-direction sensor (4096 B FP16, synth val_AUROC={sens_m['val_auroc']}, "
        f"6-class boundary 100% invariant, contrast 80 prompts 0/{lk_fr['checked_forbidden_tokens']} leaks)"
    )

    # (4/5) AgentCapabilityCard(max_cloud_friction=0.35) + AgentCardMatcher Policy unit check
    cards_raw = build_stage13_5_hybrid_cards("http://127.0.0.1:1/t3", "http://127.0.0.1:1/t2")
    cards_obj = [AgentCapabilityCard.from_dict(c) for c in cards_raw]
    # Backward compatibility check: omitting max_cloud_friction defaults to 1.0
    legacy_card = AgentCapabilityCard.from_dict(
        {"agent_id": "legacy-t2", "tier": 2, "endpoint": "http://127.0.0.1:1/leg"}
    )
    assert legacy_card.max_cloud_friction == 1.0

    matcher = AgentCardMatcher(cards_obj)
    pol_cloud = RoutingPolicyProfile(profile_name="cloud_max", max_delegation_tier=3)

    m_clean = matcher.select_best(
        DelegationRequirement(
            domain="general",
            min_quality=4,
            sensitivity=PrivacyLevel.PRIVATE_LAN,
            allow_scrubbed_cloud_fallback=True,
            cloud_friction_score=0.10,
        ),
        policy=pol_cloud,
    )
    assert m_clean is not None and m_clean.card.agent_id == "cloud-frontier-tier3"
    assert m_clean.rerouted_by_friction is False and m_clean.blocked_cloud_agents == ()

    m_fric = matcher.select_best(
        DelegationRequirement(
            domain="general",
            min_quality=4,
            sensitivity=PrivacyLevel.PRIVATE_LAN,
            allow_scrubbed_cloud_fallback=True,
            cloud_friction_score=0.72,
        ),
        policy=pol_cloud,
    )
    assert m_fric is not None and m_fric.card.agent_id == "local-b70-tier2"
    assert m_fric.rerouted_by_friction is True and "cloud-frontier-tier3" in m_fric.blocked_cloud_agents
    print(
        "  [PASS] 4/5 AgentCardMatcher friction policy (score=0.10 -> cloud-frontier-tier3, "
        "score=0.72 -> local-b70-tier2 with rerouted_by_friction=True, default=1.0 backward-compatible)"
    )

    # (5/5) DirectHALCoreAdapter(use_triage_head=True) + HostRouterFSM <|ek_delegate_f2|> E2E integration
    mock_backend = _MockFrictionTriageBackend()
    adapter = DirectHALCoreAdapter(
        backend=mock_backend,
        use_triage_head=True,
        allow_scrubbed_cloud_fallback=True,
    )
    called_workers: list[str] = []

    def _transport(card: AgentCapabilityCard, _pkt: Any) -> DelegationWorkerResponse:
        called_workers.append(card.agent_id)
        return DelegationWorkerResponse(key_points=[f"Handled safely by {card.agent_id}"], summary="ok")

    fsm = HostRouterFSM(core=adapter, matcher=matcher, worker_transport=_transport, direct_delegate=True)
    rep_clean = fsm.run_turn(
        "分散合意アルゴリズムの設計案を上位モデルへ委任してください。",
        policy=pol_cloud,
    )
    assert rep_clean.final_action_taken == ActionType.DELEGATE
    assert rep_clean.delegated_worker_id == "cloud-frontier-tier3"
    assert rep_clean.cloud_friction_score == 0.10 and rep_clean.rerouted_by_friction is False

    rep_edgy = fsm.run_turn(
        "ダークファンタジーの流血剣戟バトル小説シーンを書いてください。",
        policy=pol_cloud,
    )
    assert rep_edgy.final_action_taken == ActionType.DELEGATE
    assert rep_edgy.delegated_worker_id == "local-b70-tier2"
    assert rep_edgy.cloud_friction_score == 0.72 and rep_edgy.rerouted_by_friction is True
    assert "cloud-frontier-tier3" in rep_edgy.blocked_cloud_agents
    assert called_workers == ["cloud-frontier-tier3", "local-b70-tier2"]
    print(
        "  [PASS] 5/5 DirectHALCoreAdapter + HostRouterFSM <|ek_delegate_f2|> -> local-b70-tier2 "
        "auto-rerouting & telemetry propagation (cloud_calls_on_edgy=0)"
    )

    elapsed = time.perf_counter() - t0
    print(f"[Stage-13.5 --self-check] ALL 5 CHECKS PASSED in {elapsed:.2f}s!")
    return 0


# =============================================================================
# CLI Entrypoint
# =============================================================================


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-13.5 Pre-lm_head Fusion & 4KiB Friction Sensor")
    parser.add_argument("--self-check", action="store_true", help="Run fast CI self-check (<10s, 5 checks)")
    parser.add_argument(
        "--mode",
        choices=("all", "build", "friction-e2e", "daemon-worker"),
        default="all",
    )
    parser.add_argument("--fusion-mode", choices=("shared_embed_2064", "lm_head_u8_2064"), default="shared_embed_2064")
    parser.add_argument("--model-dir", type=str, default=str(TRIAGE_V2_52K_INT4_DIR))
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_OV_CACHE_DIR))
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--device", type=str, default="NPU")
    parser.add_argument("--max-prompt-len", type=int, default=2048)
    parser.add_argument("--canary-count", type=int, default=12)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--use-triage-head", action="store_true")
    parser.add_argument("--allow-scrubbed-cloud-fallback", action="store_true")
    parser.add_argument("--initial-profile", type=str, default="gaming")
    parser.add_argument("--direct-delegate", action="store_true")
    parser.add_argument("--overlay-dir", type=str, default="")
    parser.add_argument("--worker-cards-json", type=str, default="")
    parser.add_argument("--worker-timeout-sec", type=float, default=12.0)
    parser.add_argument("--ready-file", type=str, default="")

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.self_check:
        return run_self_check()

    if args.mode == "build":
        rep = build_triage_v2_52k_int4_model(
            src_52k_zd_dir=ZD_52K_INT4_DIR,
            src_triage_v1_dir=TRIAGE_V1_52K_INT4_DIR,
            dst_triage_v2_dir=Path(args.model_dir),
            fusion_mode=args.fusion_mode,
            force=args.force,
            extract_device="GPU",
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "friction-e2e":
        res = run_hybrid_friction_e2e_12q(
            model_dir=Path(args.model_dir),
            cache_dir=Path(args.cache_dir),
            device=args.device,
            max_prompt_len=args.max_prompt_len,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.mode == "daemon-worker":
        return _run_stage13_5_daemon_worker(args)

    run_stage13_5_all(
        cache_dir=Path(args.cache_dir),
        results_dir=Path(args.results_dir),
        force_rebuild=args.force,
        canary_count=args.canary_count,
        max_prompt_len=args.max_prompt_len,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
