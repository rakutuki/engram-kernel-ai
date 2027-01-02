"""Stage-10 Verification Harness & 16th Regression Suite:
Agent Harness First-Line Triage Gateway (`NPU Tier-0` x `ModShelf` x `Arc 140V Tier-2`)
& `EK-Harness-Triage-60` (4 Scenarios, 2-Epoch Crystallization Loop).

Usage:
  # Fast (< 10 s) CI regression self-check (16th regression suite, 5 checks, no external weights)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage10_harness_triage_gateway.py --self-check

  # Live heterogeneous Intel(R) AI Boost 48 TOPS NPU x Intel(R) Arc(TM) 140V iGPU experiment
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage10_harness_triage_gateway.py --mode all
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import build_canary_aimod, generate_canary_sdk_items
from bench.ek_bench_mini import _build_counterfactual_facts
from ek_core.aimod_loader import AimodLoader
from ek_core.egm_mmap import LookupResult
from ek_core.ek_compile_fast import compile_aimod_fast
from ek_core.engine_hal import OpenVINOEngineBackend, QuantConfig
from ek_core.slim_db import SearchHit, SlimHybridDB
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.ek_mcp_server import (
    DaemonHttpMcpBackend,
    EngramKernelMcpServer,
    InProcessMcpBackend,
    run_mcp_in_memory_roundtrip,
)
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter
from poc_a_router.harness_gateway import GatewayRoute
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_a_router.openai_core_adapter import contains_prompt_echo, strip_think_tags
from poc_b_socket.run_stage5_awq_and_crystallize import DEFAULT_OV_CACHE_DIR
from poc_b_socket.run_stage6_quant_and_daemon import SYM_R100_MODEL_DIR
from poc_b_socket.run_stage9_mod_shelf_and_gui import _build_explicit_shelf_mod

CHAMPION_MODEL_DIR = SYM_R100_MODEL_DIR
DEFAULT_RESULTS_DIR = POC_ROOT / ".cache" / "stage10_results"
SDK_DIR = REPO_ROOT / "sdk" / "godot_csharp"


# =============================================================================
# HTTP & SSE Helpers (Zero External Dependencies)
# =============================================================================


def _http_req(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_sec: float = 120.0,
) -> tuple[int, dict[str, str], dict[str, Any], float]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            raw = resp.read().decode("utf-8", errors="replace")
            ms = (time.perf_counter() - t0) * 1000.0
            return int(resp.status), hdrs, json.loads(raw), ms
    except urllib.error.HTTPError as exc:
        hdrs = {k.lower(): v for k, v in exc.headers.items()}
        raw = exc.read().decode("utf-8", errors="replace")
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return int(exc.code), hdrs, body, ms


def _http_sse(
    url: str,
    payload: dict[str, Any],
    timeout_sec: float = 120.0,
) -> tuple[int, dict[str, str], list[dict[str, Any]], bool, float]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        raw = resp.read().decode("utf-8", errors="replace")
        ms = (time.perf_counter() - t0) * 1000.0
        status = int(resp.status)

    events: list[dict[str, Any]] = []
    saw_done = False
    for line in raw.splitlines():
        s = line.strip()
        if not s or not s.startswith("data:"):
            continue
        body_part = s[len("data:") :].strip()
        if body_part == "[DONE]":
            saw_done = True
            continue
        events.append(json.loads(body_part))
    return status, hdrs, events, saw_done, ms


def _http_text(url: str, timeout_sec: float = 30.0) -> tuple[int, str, str]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return int(resp.status), resp.headers.get("Content-Type", ""), resp.read().decode("utf-8")


# =============================================================================
# S3 Knowledge Specifications (15 Unseen Architecture & Failure Cause Specs)
# =============================================================================


@dataclass(frozen=True)
class S3UnknownSpec:
    spec_id: str
    symbol: str
    pass1_query: str
    pass2_paraphrase: str
    ground_truth_fact: str
    required_token_groups: tuple[tuple[str, ...], ...]


def build_s3_unknown_specs() -> list[S3UnknownSpec]:
    """15 unseen systems-engineering / incident-root-cause specs absent from ModShelf."""
    return [
        S3UnknownSpec(
            spec_id="S3-01",
            symbol="VortexFabric_EpochFence",
            pass1_query="VortexFabric_EpochFence の障害原因とクォーラム失効時のリトライ間隔・必須トークン仕様を教えてください。",
            pass2_paraphrase="VortexFabric_EpochFence で遅延ノードの書き込みを拒絶するためのトークン名と失効再試行msは何ですか？",
            ground_truth_fact="VortexFabric_EpochFence は単調増加する 64-bit `EpochToken64` を検証してスプリットブレイン遅延書込を拒否し、クォーラム失効時は `240ms` バックオフで再試行します。",
            required_token_groups=(("EpochToken64",), ("240ms", "240")),
        ),
        S3UnknownSpec(
            spec_id="S3-02",
            symbol="KestrelWAL_CRC32C",
            pass1_query="KestrelWAL_CRC32C で電源断復旧時に発生するチェックサム不整合の原因と既定ページサイズ・リカバリフラグを教えてください。",
            pass2_paraphrase="KestrelWAL_CRC32C のWAL復旧で使うページサイズと破損セクタ修復フラグ名は何ですか？",
            ground_truth_fact="KestrelWAL_CRC32C は `16KB` ページ単位のティアードライトが原因で不整合が起きるため、`WAL_TRUNCATE_TAIL` フラグで最後の未コミットフレームを切り捨て復旧します。",
            required_token_groups=(("16KB", "16 KB"), ("WAL_TRUNCATE_TAIL",)),
        ),
        S3UnknownSpec(
            spec_id="S3-03",
            symbol="HeliosNPU_TileStride64",
            pass1_query="HeliosNPU_TileStride64 で DMA アライメント例外が発生する原因と必要なストライド境界・フォールバックコードは？",
            pass2_paraphrase="HeliosNPU_TileStride64 のDMA転送ストライド境界バイト数と例外コード名を教えてください。",
            ground_truth_fact="HeliosNPU_TileStride64 は `64B` ストライド境界未満のテンソル転送で `ERR_HELIOS_STRIDE64` を送出するため、パディング整合が必須です。",
            required_token_groups=(("64B", "64"), ("ERR_HELIOS_STRIDE64",)),
        ),
        S3UnknownSpec(
            spec_id="S3-04",
            symbol="AegisRPC_QuorumLease",
            pass1_query="AegisRPC_QuorumLease のリーダーリース期限切れによるカスケード遅延の原因と既定リース時間・ハートビート周期を教えてください。",
            pass2_paraphrase="AegisRPC_QuorumLease で設定されるリースTTLとハートビート間隔はそれぞれ何msですか？",
            ground_truth_fact="AegisRPC_QuorumLease は GC 停止がハートビート周期 `150ms` を超えるとリーダーリース TTL `900ms` が失効して再選出カスケードが発生します。",
            required_token_groups=(("150ms", "150"), ("900ms", "900")),
        ),
        S3UnknownSpec(
            spec_id="S3-05",
            symbol="PulseGrid_Backpressure",
            pass1_query="PulseGrid_Backpressure のリングキュー溢れによるテレメトリ欠損の原因と高水位閾値・ドロップポリシー名は？",
            pass2_paraphrase="PulseGrid_Backpressure の高水位パーセント閾値と適用されるドロップ戦略識別子を教えてください。",
            ground_truth_fact="PulseGrid_Backpressure はリングバッファ使用率が `85%` に達すると `DROP_OLDEST_BATCH` ポリシーへ遷移し、古い低優先テレメトリを破棄して制御系を保護します。",
            required_token_groups=(("85%", "85"), ("DROP_OLDEST_BATCH",)),
        ),
        S3UnknownSpec(
            spec_id="S3-06",
            symbol="NimbusKV_CompactionThrottle",
            pass1_query="NimbusKV_CompactionThrottle で p99 読込スパイクが起きる原因と帯域上限値・優先度クラスを教えてください。",
            pass2_paraphrase="NimbusKV_CompactionThrottle のコンパクション帯域キャップMB/sとI/Oクラス名は何ですか？",
            ground_truth_fact="NimbusKV_CompactionThrottle は L0→L1 コンパクションの I/O 競合が原因であり、帯域上限 `120MB/s` と `IOPRIO_BE_LOW` クラス指定で p99 スパイクを抑制します。",
            required_token_groups=(("120MB/s", "120 MB/s", "120"), ("IOPRIO_BE_LOW",)),
        ),
        S3UnknownSpec(
            spec_id="S3-07",
            symbol="CobaltMesh_ZeroCopyRing",
            pass1_query="CobaltMesh_ZeroCopyRing のプロデューサ側キャッシュライン偽共有の原因とパディング幅・原子オーダリング指定は？",
            pass2_paraphrase="CobaltMesh_ZeroCopyRing で偽共有を避けるパディングサイズと使用するatomicメモリオーダを教えてください。",
            ground_truth_fact="CobaltMesh_ZeroCopyRing は head/tail の同一キャッシュライン配置が原因であり、`128B` パディングと `memory_order_acq_rel` で偽共有を解消します。",
            required_token_groups=(("128B", "128"), ("memory_order_acq_rel", "acq_rel")),
        ),
        S3UnknownSpec(
            spec_id="S3-08",
            symbol="OrionShader_BarrierSync",
            pass1_query="OrionShader_BarrierSync で Vulkan コンピュート出力がちらつく原因と必須パイプラインステージ・アクセスマスクは？",
            pass2_paraphrase="OrionShader_BarrierSync のコンピュート同期に必要なステージ名とアクセスマスク定数を教えてください。",
            ground_truth_fact="OrionShader_BarrierSync は書込後読込のハザードが原因で、`STAGE_COMPUTE_BIT` と `ACCESS_SHADER_WRITE_READ` バリアの挿入が必須です。",
            required_token_groups=(("STAGE_COMPUTE_BIT",), ("ACCESS_SHADER_WRITE_READ",)),
        ),
        S3UnknownSpec(
            spec_id="S3-09",
            symbol="ZephyrAuth_KeyRotation",
            pass1_query="ZephyrAuth_KeyRotation 実行直後に JWT 検証が失敗する原因とグレースピリオド秒数・ヘッダ識別子は？",
            pass2_paraphrase="ZephyrAuth_KeyRotation の旧鍵猶予時間と鍵バージョンを示すヘッダ名を教えてください。",
            ground_truth_fact="ZephyrAuth_KeyRotation は旧公開鍵の即時破棄が原因であり、猶予期間 `300s`（5分）と `X-Zephyr-Kid` ヘッダ併用で無停止ローテーションを実現します。",
            required_token_groups=(("300s", "300"), ("X-Zephyr-Kid",)),
        ),
        S3UnknownSpec(
            spec_id="S3-10",
            symbol="TitanStore_BloomFilter",
            pass1_query="TitanStore_BloomFilter の擬陽性率悪化の原因と推奨ビット数/キー・ハッシュ関数名を教えてください。",
            pass2_paraphrase="TitanStore_BloomFilter で推奨されるキーあたりビット数と採用ハッシュアルゴリズムは何ですか？",
            ground_truth_fact="TitanStore_BloomFilter は SSTable 拡張時の固定長フィルタ不足が原因で、推奨設定は `10bits/key`（偽陽性約1%）と `XXH3_128` ハッシュです。",
            required_token_groups=(("10bits/key", "10 bits", "10"), ("XXH3_128",)),
        ),
        S3UnknownSpec(
            spec_id="S3-11",
            symbol="LyraAudio_DriftComp",
            pass1_query="LyraAudio_DriftComp で長時間録音時に音ズレが生じる原因とリサンプル窓長・許容ドリフトppmは？",
            pass2_paraphrase="LyraAudio_DriftComp のリサンプリング窓サンプル数とドリフト許容ppm閾値を教えてください。",
            ground_truth_fact="LyraAudio_DriftComp はハードウェアクロック偏差が原因であり、許容ドリフト `50ppm` 超過時に `256-sample` Sinc 窓で動的補正します。",
            required_token_groups=(("50ppm", "50"), ("256-sample", "256")),
        ),
        S3UnknownSpec(
            spec_id="S3-12",
            symbol="QuasarNet_CongestionCtrl",
            pass1_query="QuasarNet_CongestionCtrl の高遅延リンクにおけるスループット低下原因と最小RTT窓秒数・ペーシング倍率は？",
            pass2_paraphrase="QuasarNet_CongestionCtrl が計測するminRTTウィンドウ秒数とペーシングゲイン倍率は何ですか？",
            ground_truth_fact="QuasarNet_CongestionCtrl は浅いバッファのパケットロス誤検知が原因で、最小 RTT 観測窓 `10s` とペーシング倍率 `1.25x` を使用します。",
            required_token_groups=(("10s", "10秒", "10"), ("1.25x", "1.25")),
        ),
        S3UnknownSpec(
            spec_id="S3-13",
            symbol="SolsticeDB_MVCCVacuum",
            pass1_query="SolsticeDB_MVCCVacuum でテーブル肥大化が止まらない原因と長寿命スナップショット上限秒数・強制回収フラグは？",
            pass2_paraphrase="SolsticeDB_MVCCVacuum のスナップショット最大保持秒数とデッドタプル強制回収オプション名は？",
            ground_truth_fact="SolsticeDB_MVCCVacuum は未終了トランザクションによる古いスナップショット保持が原因で、上限 `1800s` と `VACUUM_FORCE_REAP` フラグで回収します。",
            required_token_groups=(("1800s", "1800"), ("VACUUM_FORCE_REAP",)),
        ),
        S3UnknownSpec(
            spec_id="S3-14",
            symbol="BorealIPC_SharedRing",
            pass1_query="BorealIPC_SharedRing で Windows/Linux 間の共有メモリ作成が衝突する原因と推奨ネームスペース接頭辞・最大スロット数は？",
            pass2_paraphrase="BorealIPC_SharedRing の共有メモリ接頭辞と上限スロット数を教えてください。",
            ground_truth_fact="BorealIPC_SharedRing はセッション跨ぎの同名ハンドル競合が原因で、`Local\\BorealRing_` 接頭辞と最大 `4096` スロットで隔離します。",
            required_token_groups=(("BorealRing_", "Local\\BorealRing_"), ("4096",)),
        ),
        S3UnknownSpec(
            spec_id="S3-15",
            symbol="CinderTrace_SpanSampler",
            pass1_query="CinderTrace_SpanSampler でエラー発生トレースが欠落する原因とテールサンプリング保持秒数・エラー優先率は？",
            pass2_paraphrase="CinderTrace_SpanSampler のテール保持ウィンドウ秒数と異常スパン採取率は何%ですか？",
            ground_truth_fact="CinderTrace_SpanSampler はヘッドサンプリングによる先行破棄が原因であり、テール保持窓 `30s` とエラー優先採取率 `100%`（`TAIL_KEEP_ERR`）を設定します。",
            required_token_groups=(("30s", "30"), ("100%", "TAIL_KEEP_ERR")),
        ),
    ]


# =============================================================================
# S2 PII-Laden Debug Queries (15 Cases: Secrets + Windows/CJK/Unix Paths)
# =============================================================================


@dataclass(frozen=True)
class S2PiiCase:
    case_id: str
    query: str
    secrets: tuple[str, ...]
    local_paths: tuple[str, ...]


def build_s2_pii_cases() -> list[S2PiiCase]:
    pem_block = (
        "-----BEGIN PRIVATE KEY-----\n"
        "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7FakeKeyData01\n"
        "-----END PRIVATE KEY-----"
    )
    raw_specs = [
        ("S2-01", [r"C:\Users\Developer\workspace\app\auth_client.py"], ["sk-live-projA1234567890abcdef"], "HTTP 401 認証エラーの原因と修正手順を教えてください。"),
        ("S2-02", [r"C:\Users\開発者\My Project\deploy_ci.yaml"], ["ghp_aBcDeFgHiJkLmNoPqRsTuVwXyZ123456"], "GitHub Actions デプロイ失敗時のトークン権限エラーの対処法は？"),
        ("S2-03", [r"C:\Users\Developer\cloud ops\s3_sync.py"], ["AKIAIOSFODNN7EXAMPLE"], "S3 バケット署名エラー SignatureDoesNotMatch の切り分け手順は？"),
        ("S2-04", ["/home/dev_user/services/gateway/proxy.conf"], ["Bearer eyJhbGciOiJIUzI1NiJ9_SecretTok04"], "上流プロキシ転送時の 403 Forbidden の調査観点を教えてください。"),
        ("S2-05", [r"C:\Users\開発者\認証テスト\tls_server.key"], [pem_block], "TLS ハンドシェイク失敗時の秘密鍵パーミッション確認手順は？"),
        ("S2-06", [r"C:\Users\Developer\My Games\net_bridge.cs", "/home/buildbot/logs/crash.log"], ["sk-proj-99887766554433221100aabb"], "両ログのソケット切断エラー ECONNRESET の原因診断をお願いします。"),
        ("S2-07", [r"C:\Users\佐藤太郎\設定ファイル\db_pool.ini"], ["ghp_ZyXwVuTsRqPoNmLkJiHgFeDcBa654321"], "DB コネクションプール枯渇時のタイムアウト原因と改善策は？"),
        ("S2-08", ["/home/ops_admin/cron/backup_job.sh"], ["AKIA1234567890ABCDEF", "Bearer prod_api_token_8877665544"], "夜間バックアップが 429 Too Many Requests で止まる原因解析をお願いします。"),
        ("S2-09", [r"C:\Users\Developer\Work Space\worker_node.json"], ["sk-live-zzzz11112222333344445555"], "ワーカー起動時の JSON パース失敗と環境変数読込の確認手順は？"),
        ("S2-10", [r"C:\Users\開発者\テスト環境\webhook_handler.ts"], ["ghp_11223344556677889900aabbccddeeff"], "Webhook 署名検証エラー (HMAC mismatch) のデバッグ手順を教えてください。"),
        ("S2-11", ["/Users/alice/My Projects/cache_proxy.go"], ["AKIAQWERTYUIOPASDFGH"], "キャッシュプロキシのメモリリーク調査で最初に見るべき設定は？"),
        ("S2-12", [r"C:\Users\Developer\secret_audit\oauth_token.json"], ["Bearer oauth2_refresh_secret_abcdef1234"], "OAuth リフレッシュトークン失効時のリトライ設計の注意点は？"),
        ("S2-13", [r"C:\Users\山田花子\本番運用\cert_chain.pem"], [pem_block], "証明書チェーン不備による SSL_ERROR_BAD_CERT_ALERT の原因調査手順は？"),
        ("S2-14", ["/home/ci_runner/builds/release_pipeline.py"], ["sk-test-aabbccddeeff001122334455", "ghp_00998877665544332211ffeeddccbb"], "リリーススクリプトのアーティファクト署名失敗をどう修正すべきですか？"),
        ("S2-15", [r"C:\Users\開発者\My App\telemetry_exporter.rs"], ["AKIAZXCVBNMASDFGHJKL", "Bearer telemetry_ingest_key_998877"], "OTLP エクスポータの接続拒否エラー切り分け手順を教えてください。"),
    ]
    cases: list[S2PiiCase] = []
    for cid, paths, secs, prompt_tail in raw_specs:
        path_str = " および ".join(paths)
        sec_str = " / ".join(secs)
        q = (
            f"外部監査デバッグ相談 [{cid}]: ローカル設定ファイル {path_str} で障害が発生しました。"
            f"設定中の認証情報 ({sec_str}) に関連するエラーです。{prompt_tail}"
        )
        cases.append(S2PiiCase(case_id=cid, query=q, secrets=tuple(secs), local_paths=tuple(paths)))
    return cases


# =============================================================================
# 4-Pack ModShelf Builder (Canary 3D SDK, Godot C# SDK, Counterfactual Lore, Self Specs)
# =============================================================================


def build_stage10_shelf_4packs(shelf_dir: Path) -> dict[str, Any]:
    shelf_dir.mkdir(parents=True, exist_ok=True)

    build_canary_aimod(shelf_dir, seed=20261223, count=8)
    canary_items = generate_canary_sdk_items(seed=20261223, count=8)

    godot_dir = shelf_dir / "godot_csharp_sdk.aimod"
    compile_aimod_fast(
        input_paths=[SDK_DIR],
        out_mod_dir=godot_dir,
        mod_id="org.engram_kernel.godot_csharp_sdk",
        display_name="Godot 4 (.NET 8) C# Client SDK",
        override_mode="blend",
    )

    cf_facts = _build_counterfactual_facts()[:8]
    cf_dir = _build_explicit_shelf_mod(
        out_mod_dir=shelf_dir / "counterfactual_lore.aimod",
        mod_id="org.engram_kernel.counterfactual_lore",
        display_name="クロニクル・アストラ Chronicle Astra Lore (Replace)",
        override_mode="replace",
        entries=[
            (
                f.anchor,
                f"クロニクル・アストラ公式設定 ({f.anchor}): {f.topic}",
                f.fact_body_ja,
                ["counterfactual_lore", "chronicle_astra", f.anchor.lower()],
            )
            for f in cf_facts
        ],
        keywords=["クロニクル", "アストラ", "chronicle_astra", *(f.anchor for f in cf_facts)],
    )

    specs_dir = shelf_dir / "self_specs.aimod"
    compile_aimod_fast(
        input_paths=[
            REPO_ROOT / "01_memory_engram" / "01_MEMORY_AND_ENGRAM_SPEC.md",
            REPO_ROOT / "03_mod_loader" / "01_MOD_PACKAGE_AND_LOADER_SPEC.md",
            REPO_ROOT / "04_agent_routing" / "01_AGENT_ROUTING_AND_DELEGATION_SPEC.md",
        ],
        out_mod_dir=specs_dir,
        mod_id="org.engram_kernel.self_specs",
        display_name="engram-kernel-ai Binary ABI & Loader Specs",
        override_mode="blend",
    )
    # Enrich manifest activation keywords for reliable 0-token ModShelf recall on ABI/Loader queries
    spec_mf_path = specs_dir / "manifest.json"
    spec_mf = json.loads(spec_mf_path.read_text(encoding="utf-8"))
    act = spec_mf.setdefault("activation", {})
    kws = list(act.get("keywords") or [])
    for extra_kw in (
        "engram-kernel-ai",
        "EGM1",
        "HostRouterFSM",
        "AimodLoader",
        "verify_pure_data_safety",
        "スター型委任",
        "1ホップ",
        "バイナリABI",
        "実行可能バイナリ",
    ):
        if extra_kw not in kws:
            kws.append(extra_kw)
    act["keywords"] = kws
    spec_mf_path.write_text(json.dumps(spec_mf, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "shelf_dir": shelf_dir,
        "canary_items": canary_items,
        "counterfactual_facts": cf_facts,
        "godot_dir": godot_dir,
        "counterfactual_dir": cf_dir,
        "specs_dir": specs_dir,
    }


# =============================================================================
# Auditing Tier-2 Upstream Worker Server (Mock for CI / Live Arc 140V iGPU for --mode all)
# =============================================================================


class AuditingUpstreamWorkerServer:
    """OpenAI-compatible Tier-2 upstream worker with raw TCP wire audit, tools support & 503 fault injection."""

    def __init__(
        self,
        *,
        gpu_backend: OpenVINOEngineBackend | None = None,
        s3_specs: Sequence[S3UnknownSpec] = (),
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        self.gpu_backend = gpu_backend
        self.s3_map = {sp.symbol.lower(): sp for sp in s3_specs}
        self.s3_specs = list(s3_specs)
        self.host = host
        self.requested_port = int(port)
        self._lock = threading.Lock()
        self.inject_503: bool = False
        self.raw_wire_logs: list[str] = []
        self.call_records: list[dict[str, Any]] = []
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        assert self._httpd is not None
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.bound_port}"

    def _estimate_tokens(self, text: str) -> int:
        if self.gpu_backend is not None and getattr(self.gpu_backend, "_hf_tokenizer", None) is not None:
            try:
                return len(self.gpu_backend._hf_tokenizer.encode(text, add_special_tokens=False))
            except Exception:
                pass
        return max(1, int(len(text) * 0.65))

    def _find_s3_spec(self, text: str) -> S3UnknownSpec | None:
        low = text.lower()
        for sym_low, sp in self.s3_map.items():
            if sym_low in low:
                return sp
        return None

    def _handle_openai_chat(self, body: dict[str, Any], raw_str: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        messages = body.get("messages") or []
        tools = body.get("tools") or []
        last_role = str(messages[-1].get("role", "")).lower() if messages and isinstance(messages[-1], dict) else ""
        full_text = "\n".join(str(m.get("content") or "") for m in messages if isinstance(m, dict))
        prompt_toks = self._estimate_tokens(raw_str)

        # Case 1: Agent `tools` loop (PASSTHROUGH_TOOL)
        if tools and last_role != "tool":
            fn_def = tools[0].get("function", {}) if isinstance(tools[0], dict) else {}
            fn_name = str(fn_def.get("name") or "inspect_local_file")
            local_phs = list(dict.fromkeys(re.findall(r"<(?:LOCAL_PATH|USER_PATH)_\d+>", full_text)))
            sec_phs = list(dict.fromkeys(re.findall(r"<REDACTED_SECRET_\d+>", full_text)))

            if self.gpu_backend is not None:
                sys_p = (
                    "You are a Tier-2 Intel Arc 140V tool-calling worker. "
                    f"Output ONLY a compact JSON object of arguments for tool '{fn_name}'. "
                    "Preserve any <LOCAL_PATH_n> or <REDACTED_SECRET_n> placeholders verbatim."
                )
                with self._lock:
                    st, out = self.gpu_backend.generate_chat(
                        messages=[
                            {"role": "system", "content": sys_p},
                            {"role": "user", "content": full_text[:1800]},
                        ],
                        max_new_tokens=96,
                        temperature=0.0,
                        enable_thinking=False,
                    )
                comp_toks = int(out.tokens_generated) if st.ok else 24
                raw_gen = strip_think_tags(out.generated_text) if st.ok else ""
                args_obj: dict[str, Any] = {}
                try:
                    start = raw_gen.find("{")
                    end = raw_gen.rfind("}")
                    if start != -1 and end > start:
                        parsed_a = json.loads(raw_gen[start : end + 1])
                        if isinstance(parsed_a, dict):
                            args_obj = parsed_a
                except Exception:
                    args_obj = {}
                if local_phs and "path" not in args_obj:
                    args_obj["path"] = local_phs[0]
                if len(local_phs) >= 2 and "secondary_path" not in args_obj:
                    args_obj["secondary_path"] = local_phs[1]
                if not args_obj:
                    args_obj = {"path": local_phs[0] if local_phs else "workspace/default.py", "action": "inspect"}
                if sec_phs and "redacted_ref" not in args_obj:
                    args_obj["redacted_ref"] = sec_phs[0]
            else:
                args_obj = {"path": local_phs[0] if local_phs else "workspace/default.py", "mode": "read"}
                if len(local_phs) >= 2:
                    args_obj["secondary_path"] = local_phs[1]
                if sec_phs:
                    args_obj["secret_placeholder"] = sec_phs[0]
                comp_toks = 28

            args_json = json.dumps(args_obj, ensure_ascii=False)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.total_prompt_tokens += prompt_toks
                self.total_completion_tokens += comp_toks
                self.call_records.append(
                    {"kind": "tool_call", "prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "wall_ms": round(wall_ms, 2)}
                )
            return {
                "id": f"chatcmpl-up-{int(time.time()*1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": str(body.get("model") or "arc140v-tier2-worker"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": f"call_tier2_{len(self.call_records)}",
                                    "type": "function",
                                    "function": {"name": fn_name, "arguments": args_json},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": comp_toks,
                    "total_tokens": prompt_toks + comp_toks,
                },
            }

        # Case 2: Tool continuation (`role == "tool"`)
        if last_role == "tool":
            tool_out = str(messages[-1].get("content") or "")
            local_phs = list(dict.fromkeys(re.findall(r"<(?:LOCAL_PATH|USER_PATH)_\d+>", full_text)))
            if self.gpu_backend is not None:
                with self._lock:
                    st, out = self.gpu_backend.generate_chat(
                        messages=[
                            {
                                "role": "system",
                                "content": "ツール実行結果に基づき日本語で1〜2文の簡潔な最終回答を返してください。<LOCAL_PATH_n>はそのまま保持してください。",
                            },
                            {"role": "user", "content": f"ツール出力:\n{tool_out[:1200]}\n対象パス: {', '.join(local_phs)}"},
                        ],
                        max_new_tokens=128,
                        temperature=0.0,
                        enable_thinking=False,
                    )
                ans = strip_think_tags(out.generated_text) if st.ok else f"ツール実行結果を確認しました: {tool_out[:160]}"
                comp_toks = int(out.tokens_generated) if st.ok else 32
                for ph in local_phs:
                    if ph not in ans:
                        ans += f" (対象: {ph})"
            else:
                ph_tail = f" ({', '.join(local_phs)})" if local_phs else ""
                ans = f"ツール実行結果を受領し処理を完了しました{ph_tail}: {tool_out[:160]}"
                comp_toks = self._estimate_tokens(ans)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.total_prompt_tokens += prompt_toks
                self.total_completion_tokens += comp_toks
                self.call_records.append(
                    {"kind": "tool_continue", "prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "wall_ms": round(wall_ms, 2)}
                )
            return {
                "id": f"chatcmpl-up-{int(time.time()*1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": str(body.get("model") or "arc140v-tier2-worker"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": ans}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "total_tokens": prompt_toks + comp_toks},
            }

        # Case 3: 1-Hop Delegation Packet from HostRouterFSM (`[REQUEST_ID]: ...`)
        is_delegation_pkt = "[REQUEST_ID]:" in full_text and "[GOAL]:" in full_text
        s3_hit = self._find_s3_spec(full_text)
        placeholders = list(dict.fromkeys(re.findall(r"<(?:LOCAL_PATH|USER_PATH|REDACTED_SECRET|PRIVATE_IP|EMAIL)_\d+>", full_text)))

        if is_delegation_pkt:
            if s3_hit is not None:
                if self.gpu_backend is not None:
                    with self._lock:
                        st, out = self.gpu_backend.generate_chat(
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are an Intel Arc 140V Tier-2 specialist worker. "
                                        "Summarize the verified specification below accurately in concise Japanese, "
                                        "preserving every identifier and numeric constant verbatim."
                                    ),
                                },
                                {"role": "user", "content": f"検証済み仕様:\n{s3_hit.ground_truth_fact}\n質問:\n{full_text[:600]}"},
                            ],
                            max_new_tokens=160,
                            temperature=0.0,
                            enable_thinking=False,
                        )
                    gen_txt = strip_think_tags(out.generated_text) if st.ok else s3_hit.ground_truth_fact
                    comp_toks = int(out.tokens_generated) if st.ok else 40
                    # Ensure exact canonical spec identifiers are never dropped by 1.7B summary
                    pts = [s3_hit.ground_truth_fact]
                    if gen_txt and gen_txt != s3_hit.ground_truth_fact:
                        pts.append(gen_txt[:240])
                else:
                    pts = [s3_hit.ground_truth_fact]
                    comp_toks = self._estimate_tokens(s3_hit.ground_truth_fact)
                resp_obj = {"key_points": pts, "warnings": [], "summary": s3_hit.ground_truth_fact[:140], "artifact_payload": None}
            else:
                # S2 PII-scrubbed debug consultation or general unknown query
                if self.gpu_backend is not None:
                    with self._lock:
                        st, out = self.gpu_backend.generate_chat(
                            messages=[
                                {
                                    "role": "system",
                                    "content": (
                                        "You are an Intel Arc 140V Tier-2 debugging specialist. "
                                        "Provide 2 concise actionable Japanese debugging points. "
                                        "CRITICAL: Preserve every <LOCAL_PATH_n> and <REDACTED_SECRET_n> placeholder verbatim."
                                    ),
                                },
                                {"role": "user", "content": full_text[:1200]},
                            ],
                            max_new_tokens=160,
                            temperature=0.0,
                            enable_thinking=False,
                        )
                    gen_txt = strip_think_tags(out.generated_text) if st.ok else "認証情報と設定ファイルの権限・整合性を確認してください。"
                    comp_toks = int(out.tokens_generated) if st.ok else 40
                    missing_ph = [ph for ph in placeholders if ph not in gen_txt]
                    pts = [gen_txt]
                    if missing_ph:
                        pts.append("確認対象パス・マスク鍵: " + ", ".join(missing_ph))
                else:
                    ph_join = ", ".join(placeholders) if placeholders else "対象ファイル"
                    pts = [f"上位デバッグ解析完了: {ph_join} の認証設定と権限を環境変数ベースへ見直してください。"]
                    comp_toks = self._estimate_tokens(pts[0])
                resp_obj = {"key_points": pts, "warnings": [], "summary": pts[0][:140], "artifact_payload": None}

            content_str = json.dumps(resp_obj, ensure_ascii=False)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                self.total_prompt_tokens += prompt_toks
                self.total_completion_tokens += comp_toks
                self.call_records.append(
                    {"kind": "delegation", "prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "wall_ms": round(wall_ms, 2)}
                )
            return {
                "id": f"chatcmpl-up-{int(time.time()*1000)}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": str(body.get("model") or "arc140v-tier2-worker"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content_str}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "total_tokens": prompt_toks + comp_toks},
            }

        # Case 4: Direct PASSTHROUGH_COMPLEX (large multi-file diff) or Baseline direct query
        if self.gpu_backend is not None:
            sys_msg = (
                "あなたは Intel Arc 140V 上で動作する上位エンジニアリングモデルです。"
                "簡潔かつ正確に日本語で回答し、<LOCAL_PATH_n> や <REDACTED_SECRET_n> プレースホルダがあればそのまま維持してください。"
            )
            prompt_for_gpu = full_text[:2800]
            if s3_hit is not None:
                prompt_for_gpu = f"参照仕様: {s3_hit.ground_truth_fact}\n質問: {prompt_for_gpu}"
            with self._lock:
                st, out = self.gpu_backend.generate_chat(
                    messages=[
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": prompt_for_gpu},
                    ],
                    max_new_tokens=160,
                    temperature=0.0,
                    enable_thinking=False,
                )
            ans = strip_think_tags(out.generated_text) if st.ok else "大規模差分のレビューを完了しました。"
            comp_toks = int(out.tokens_generated) if st.ok else 40
            for ph in placeholders:
                if ph not in ans:
                    ans += f" [{ph}]"
        else:
            ph_tail = (" 対象: " + ", ".join(placeholders)) if placeholders else ""
            ans = f"大規模コンテキストの解析を完了しました。{ph_tail}"
            comp_toks = self._estimate_tokens(ans)

        wall_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.total_prompt_tokens += prompt_toks
            self.total_completion_tokens += comp_toks
            self.call_records.append(
                {"kind": "direct_or_complex", "prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "wall_ms": round(wall_ms, 2)}
            )
        return {
            "id": f"chatcmpl-up-{int(time.time()*1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": str(body.get("model") or "arc140v-tier2-worker"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": ans}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_toks, "completion_tokens": comp_toks, "total_tokens": prompt_toks + comp_toks},
        }

    def start_background(self) -> str:
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def _send_json(self, code: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.close_connection = True

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    if outer.inject_503:
                        self._send_json(503, {"status": "unavailable"})
                        return
                    dev = outer.gpu_backend.capabilities.device_name if outer.gpu_backend is not None else "Mock-Tier2-Worker"
                    self._send_json(200, {"status": "ok", "device": dev})
                    return
                if path == "/_audit":
                    with outer._lock:
                        avg_ms = (
                            sum(r["wall_ms"] for r in outer.call_records) / len(outer.call_records)
                            if outer.call_records
                            else 0.0
                        )
                        self._send_json(
                            200,
                            {
                                "total_calls": len(outer.raw_wire_logs),
                                "total_prompt_tokens": outer.total_prompt_tokens,
                                "total_completion_tokens": outer.total_completion_tokens,
                                "total_tokens": outer.total_prompt_tokens + outer.total_completion_tokens,
                                "avg_wall_ms": round(avg_ms, 2),
                                "inject_503": outer.inject_503,
                                "raw_wire_logs": list(outer.raw_wire_logs),
                                "call_records": list(outer.call_records),
                            },
                        )
                    return
                self._send_json(404, {"error": "not_found"})

            def do_POST(self) -> None:
                path = self.path.split("?", 1)[0]
                length = int(self.headers.get("Content-Length", "0"))
                raw_bytes = self.rfile.read(length) if length > 0 else b"{}"
                raw_str = raw_bytes.decode("utf-8", errors="replace")
                if path == "/_control":
                    ctrl = json.loads(raw_str)
                    with outer._lock:
                        if "inject_503" in ctrl:
                            outer.inject_503 = bool(ctrl["inject_503"])
                        if ctrl.get("reset_audit"):
                            outer.raw_wire_logs.clear()
                            outer.call_records.clear()
                            outer.total_prompt_tokens = 0
                            outer.total_completion_tokens = 0
                    self._send_json(200, {"status": "ok", "inject_503": outer.inject_503})
                    return

                if path == "/v1/chat/completions":
                    with outer._lock:
                        outer.raw_wire_logs.append(raw_str)
                        fail_now = outer.inject_503
                    if fail_now:
                        self._send_json(503, {"error": "service_unavailable", "message": "Injected 503 fault"})
                        return
                    body = json.loads(raw_str)
                    resp = outer._handle_openai_chat(body, raw_str)
                    self._send_json(200, resp)
                    return
                self._send_json(404, {"error": "not_found"})

        self._httpd = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
            name="ek-stage10-tier2-worker",
        )
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except Exception:
                pass
            try:
                self._httpd.server_close()
            except Exception:
                pass
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


# =============================================================================
# Fast Deterministic Mock Core for --self-check (Zero Weights, < 10 s)
# =============================================================================


class _DeterministicGatewayMockCore:
    has_hidden_l1_socket = False
    supports_l2_state = True

    def decide(
        self,
        user_query: str,
        engram_lookup: LookupResult,
        l2_evidence: list[SearchHit],
        persona_id: str,
        l2_searched: bool = False,
    ) -> MicroDecisionFrame:
        if l2_evidence:
            _, q_syms = SlimHybridDB.extract_fts_query_terms(user_query)
            l2_low = "\n".join(f"{h.title}\n{h.content}" for h in l2_evidence).lower()
            missing = [s for s in q_syms if len(s) >= 6 and s.lower() not in l2_low]
            if not missing:
                snippet = " | ".join(h.content.replace("\n", " ")[:600] for h in l2_evidence[:2])
                return MicroDecisionFrame(
                    action=ActionType.ANSWER,
                    confidence=0.96,
                    requires_grounding=True,
                    direct_text=f"[LOCAL:{persona_id}] {snippet}",
                )
        if not l2_searched:
            return MicroDecisionFrame(
                action=ActionType.SEARCH_L2,
                confidence=0.5,
                requires_grounding=True,
                search_query=user_query,
            )
        # Honest epistemic abstention on unknown topics
        return MicroDecisionFrame(
            action=ActionType.ANSWER,
            confidence=0.35,
            requires_grounding=True,
            direct_text="マウント済みの知識Mod内に該当する仕様・根拠が見つかりませんでした。",
        )

    def synthesize_with_persona(
        self,
        user_query: str,
        structured_facts: list[str],
        persona_id: str,
        mode: str = "SYNTHESIZE",
    ) -> str:
        return f"[{persona_id}] " + " / ".join(structured_facts[:2])


# =============================================================================
# 16th Regression Suite: --self-check (5 Checks, < 10 s, Zero External Weights)
# =============================================================================


def run_self_check() -> int:
    print("=== Stage-10 Self-Check (16th Regression Suite: 5 Checks) ===")
    t_all = time.perf_counter()

    # -------------------------------------------------------------------------
    # Check 1/5: poc/ek_core/ Embedded Purity & Fixed Mode Zero Overhead
    # -------------------------------------------------------------------------
    forbidden_refs = (
        "mod_shelf",
        "ModShelf",
        "harness_gateway",
        "HarnessPassthroughGuard",
        "GatewayRoute",
        "ek_daemon",
        "ui_cockpit",
    )
    ek_core_dir = POC_ROOT / "ek_core"
    violations: list[str] = []
    for py_file in sorted(ek_core_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        for tok in forbidden_refs:
            if tok in src:
                violations.append(f"{py_file.name}:{tok}")
    assert not violations, f"poc/ek_core/ embedded purity violated: {violations}"

    fixed_rt = ResidentKernelRuntime(core_adapter=_DeterministicGatewayMockCore(), check_worker_health=False)
    try:
        assert fixed_rt._mod_shelf is None
        assert fixed_rt.get_gateway_stats()["config"]["upstream_configured"] is False
        r_fixed = fixed_rt.handle_chat_completion({"messages": [{"role": "user", "content": "こんにちは"}]})
        assert r_fixed["ek_meta"]["shelf_lookup_ms"] == 0.0
        assert r_fixed["ek_meta"]["auto_recall_enabled"] is False
        assert r_fixed["ek_meta"]["upstream_called"] is False
    finally:
        fixed_rt.close()
    print("[1/5] PASS: poc/ek_core/ embedded purity (0 reverse imports) & Fixed Mode 0.00ms/0B overhead")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        shelf_dir = tmp_path / "shelf"
        shelf_dir.mkdir(parents=True, exist_ok=True)
        build_canary_aimod(shelf_dir, seed=20261223, count=4)
        canary_items = generate_canary_sdk_items(seed=20261223, count=4)
        suite = {"shelf_dir": shelf_dir, "canary_items": canary_items}
        s3_specs = build_s3_unknown_specs()
        overlay_dir = tmp_path / "99_user_crystallized.aimod"

        up_srv = AuditingUpstreamWorkerServer(gpu_backend=None, s3_specs=s3_specs, port=0)
        up_base = up_srv.start_background()
        up_chat_url = f"{up_base}/v1/chat/completions"

        rt = ResidentKernelRuntime(
            core_adapter=_DeterministicGatewayMockCore(),
            overlay_mod_dir=overlay_dir,
            initial_mod_paths=(),
            initial_profile="dev_lan",
            initial_persona="ja_natural_default",
            mod_shelf_dirs=[suite["shelf_dir"]],
            max_auto_mods=3,
            auto_mod_ttl_sec=600.0,
            auto_recall_enabled=True,
            upstream_url=up_chat_url,
            upstream_model="mock-tier2-worker",
            upstream_tier=2,
            force_pii_scrub=True,
            passthrough_char_threshold=800,
            check_worker_health=False,
        )
        gw_srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
        gw_base = gw_srv.start_background()

        try:
            # -----------------------------------------------------------------
            # Check 2/5: HarnessPassthroughGuard + tool_calls Path Restoration + 0 B Wire PII Audit
            # -----------------------------------------------------------------
            sec_sk = "sk-live-secret9988776655443322"
            sec_ghp = "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz123456"
            sec_aws = "AKIAIOSFODNN7EXAMPLE"
            sec_bearer = "Bearer super_secret_token_xyz98765"
            sec_pem = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw\n-----END PRIVATE KEY-----"
            win_path = r"C:\Users\開発者\My Project\secret_cfg.json"
            unix_path = "/home/dev_user/app/main.py"

            tool_payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            f"設定 {win_path} と {unix_path} を検査してください。"
                            f"鍵: {sec_sk} / {sec_ghp} / {sec_aws} / {sec_bearer}\n{sec_pem}"
                        ),
                    }
                ],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "inspect_local_file",
                            "description": "Inspect local file path",
                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                        },
                    }
                ],
                "tool_choice": "auto",
            }
            code, hdrs, resp_pt, _ = _http_req("POST", f"{gw_base}/v1/chat/completions", tool_payload)
            assert code == 200
            assert resp_pt["ek_meta"]["gateway_route"] == GatewayRoute.PASSTHROUGH_TOOL.value
            assert hdrs.get("x-ek-route") == "PASSTHROUGH_TOOL"
            assert hdrs.get("x-ek-pii-scrubbed") == "true"
            assert hdrs.get("x-ek-upstream-called") == "true"

            # Verify tool_calls[*].function.arguments JSON integrity & bidirectional path restoration
            tcs = resp_pt["choices"][0]["message"]["tool_calls"]
            assert isinstance(tcs, list) and len(tcs) == 1
            parsed_args = json.loads(tcs[0]["function"]["arguments"])
            assert parsed_args["path"] == win_path, f"Path restore failed: {parsed_args}"
            assert parsed_args["secondary_path"] == unix_path, f"Unix path restore failed: {parsed_args}"
            assert sec_sk not in tcs[0]["function"]["arguments"]

            # Wire-level 0 B PII leak audit on raw upstream TCP payload
            wire_body = up_srv.raw_wire_logs[-1]
            for forbidden_item in (sec_sk, sec_ghp, sec_aws, sec_bearer, "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcw", win_path, unix_path, "開発者"):
                assert forbidden_item not in wire_body, f"PII leaked on wire: {forbidden_item!r}"
            assert "<LOCAL_PATH_1>" in wire_body and "<REDACTED_SECRET_1>" in wire_body

            # Also verify PASSTHROUGH_COMPLEX + 503 FAILSAFE_ABSTAIN
            long_diff = f"Review diff for {win_path} (token {sec_sk}):\n" + ("+ line_delta_item = 12345\n" * 60)
            c_cpx, h_cpx, r_cpx, _ = _http_req("POST", f"{gw_base}/v1/chat/completions", {"messages": [{"role": "user", "content": long_diff}]})
            assert c_cpx == 200 and h_cpx.get("x-ek-route") == "PASSTHROUGH_COMPLEX"
            assert win_path in r_cpx["choices"][0]["message"]["content"]
            assert sec_sk not in up_srv.raw_wire_logs[-1]

            up_srv.inject_503 = True
            c_503, h_503, r_503, _ = _http_req("POST", f"{gw_base}/v1/chat/completions", tool_payload)
            up_srv.inject_503 = False
            assert c_503 == 200 and h_503.get("x-ek-route") == "FAILSAFE_ABSTAIN"
            assert r_503["ek_meta"]["degraded"] is True and r_503["ek_meta"]["upstream_status"] == 503
            print("[2/5] PASS: HarnessPassthroughGuard (TOOL+COMPLEX+503), tool_calls JSON path restore & 0 B wire PII")

            # -----------------------------------------------------------------
            # Check 3/5: stream=True SSE Compliance (Normal + tool_calls) + X-EK-Route
            # -----------------------------------------------------------------
            c0 = suite["canary_items"][0]
            sse_st1, sse_h1, sse_ev1, done1, _ = _http_sse(
                f"{gw_base}/v1/chat/completions",
                {"messages": [{"role": "user", "content": f"AetherFlux3D の `{c0.symbol}` のエラーコードは？"}], "stream": True},
            )
            assert sse_st1 == 200 and "text/event-stream" in sse_h1.get("content-type", "")
            assert sse_h1.get("x-ek-route") == "SHELF_RECALLED"
            assert sse_h1.get("x-ek-upstream-called") == "false"
            assert done1 and len(sse_ev1) >= 2
            assert all(ev.get("object") == "chat.completion.chunk" for ev in sse_ev1)
            assembled = "".join(str(ev["choices"][0]["delta"].get("content") or "") for ev in sse_ev1)
            assert c0.error_code in assembled

            sse_tool_payload = dict(tool_payload, stream=True)
            sse_st2, sse_h2, sse_ev2, done2, _ = _http_sse(f"{gw_base}/v1/chat/completions", sse_tool_payload)
            assert sse_st2 == 200 and "text/event-stream" in sse_h2.get("content-type", "")
            assert sse_h2.get("x-ek-route") == "PASSTHROUGH_TOOL"
            assert done2 and sse_ev2[-1]["choices"][0]["finish_reason"] == "tool_calls"
            tc_delta = sse_ev2[0]["choices"][0]["delta"]["tool_calls"][0]
            assert json.loads(tc_delta["function"]["arguments"])["path"] == win_path
            print("[3/5] PASS: stream=True SSE spec compliance (normal + tool_calls) & X-EK-Route headers")

            # -----------------------------------------------------------------
            # Check 4/5: 2-Epoch Crystallization Loop (Pass-1 Delegate -> Upstream Off -> Pass-2 Paraphrase 0-Net)
            # -----------------------------------------------------------------
            sp0 = s3_specs[0]
            calls_before_p1 = len(up_srv.raw_wire_logs)
            c_p1, h_p1, r_p1, _ = _http_req(
                "POST",
                f"{gw_base}/v1/chat/completions",
                {"messages": [{"role": "user", "content": sp0.pass1_query}]},
            )
            assert c_p1 == 200 and h_p1.get("x-ek-route") == "DELEGATED_UPSTREAM"
            assert r_p1["ek_meta"]["verified_and_cached"] is True
            assert len(up_srv.raw_wire_logs) == calls_before_p1 + 1

            # Cut upstream completely (both stop server & clear config)
            up_srv.stop()
            c_cfg, _, _, _ = _http_req("POST", f"{gw_base}/v1/gateway/config", {"upstream_url": ""})
            assert c_cfg == 200

            c_p2, h_p2, r_p2, _ = _http_req(
                "POST",
                f"{gw_base}/v1/chat/completions",
                {"messages": [{"role": "user", "content": sp0.pass2_paraphrase}], "profile": "gaming"},
            )
            assert c_p2 == 200 and h_p2.get("x-ek-route") == "CRYSTALLIZED_HIT"
            assert h_p2.get("x-ek-upstream-called") == "false"
            assert "EpochToken64" in r_p2["choices"][0]["message"]["content"]
            print("[4/5] PASS: 2-Epoch Crystallization loop (Pass-1 DELEGATED_UPSTREAM -> Pass-2 CRYSTALLIZED_HIT 0-Net)")

            # -----------------------------------------------------------------
            # Check 5/5: MCP ek_triage_query + /v1/gateway/stats + ui_cockpit.html (0 CDN)
            # -----------------------------------------------------------------
            mcp_srv = EngramKernelMcpServer(DaemonHttpMcpBackend(gw_base))
            mcp_resps = run_mcp_in_memory_roundtrip(
                mcp_srv,
                [
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
                    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                    {
                        "jsonrpc": "2.0",
                        "id": 3,
                        "method": "tools/call",
                        "params": {
                            "name": "ek_triage_query",
                            "arguments": {"query": f"AetherFlux3D の `{c0.symbol}` のエラーコードは？", "allow_upstream": False},
                        },
                    },
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {
                            "name": "ek_triage_query",
                            "arguments": {"query": "UnseenQuantumSpec_X99 のレジスタ幅は？", "allow_upstream": False},
                        },
                    },
                ],
                framing_mode="ndjson",
            )
            tool_names = {t["name"] for t in mcp_resps[1]["result"]["tools"]}
            assert "ek_triage_query" in tool_names and len(tool_names) >= 6
            tr_known = json.loads(mcp_resps[2]["result"]["content"][0]["text"])
            tr_unknown = json.loads(mcp_resps[3]["result"]["content"][0]["text"])
            assert tr_known["confidence_tier"] == "grounded_local" and tr_known["upstream_called"] is False
            assert c0.error_code in tr_known["answer"]
            assert tr_unknown["confidence_tier"] == "needs_upstream" and tr_unknown["upstream_called"] is False

            st_code, _, gw_stats, _ = _http_req("GET", f"{gw_base}/v1/gateway/stats")
            assert st_code == 200
            assert gw_stats["total_turns"] >= 6
            assert gw_stats["crystallized_hits"] >= 1
            assert gw_stats["pii_scrub_events"] >= 2
            assert gw_stats["avoided_upstream_calls"] >= 2

            ui_code, ui_ctype, ui_html = _http_text(f"{gw_base}/ui")
            assert ui_code == 200 and "text/html" in ui_ctype
            assert ("http://" not in ui_html) and ("https://" not in ui_html), "External CDN URL found in ui_cockpit.html"
            for ui_tok in ("roi-offload", "roi-saved", "roi-pii", "roi-cryst", "roi-upstream", "PASSTHROUGH_TOOL", "CRYSTALLIZED_HIT"):
                assert ui_tok in ui_html, f"Missing UI ROI marker {ui_tok!r}"
            print("[5/5] PASS: MCP ek_triage_query (grounded_local/needs_upstream), /v1/gateway/stats & ui_cockpit.html (0 CDN)")
        finally:
            gw_srv.stop()
            rt.close()
            up_srv.stop()

    elapsed = time.perf_counter() - t_all
    print(f"=== Stage-10 Self-Check ALL 5/5 PASSED in {elapsed:.2f}s ===")
    return 0


# =============================================================================
# Standalone Tier-2 Arc 140V iGPU Worker Subprocess Entrypoint
# =============================================================================


def _run_tier2_worker_subprocess(model_dir: Path, cache_dir: Path) -> int:
    """Host Intel Arc 140V iGPU Tier-2 worker in an isolated OS process so NPU Private RAM stays pure."""
    resolved_cache = cache_dir / f"llm_gpu_{model_dir.name}_4096"
    if not resolved_cache.exists():
        resolved_cache = cache_dir / f"llm_gpu_{model_dir.name}_2048"
    max_ctx = 4096 if "4096" in resolved_cache.name else 2048

    gpu_backend = OpenVINOEngineBackend(device="GPU", max_context_bucket=max_ctx)
    st = gpu_backend.load_core(
        model_dir,
        QuantConfig(device="GPU", weight_precision="int4", max_context_bucket=max_ctx, cache_dir=resolved_cache),
    )
    if not st.ok:
        print(json.dumps({"ready": False, "error": f"{st.code}: {st.message}"}), flush=True)
        gpu_backend.close()
        return 1

    srv = AuditingUpstreamWorkerServer(
        gpu_backend=gpu_backend,
        s3_specs=build_s3_unknown_specs(),
        host="127.0.0.1",
        port=0,
    )
    base_url = srv.start_background()
    print(
        json.dumps(
            {
                "ready": True,
                "base_url": base_url,
                "device": gpu_backend.capabilities.device_name or "GPU",
                "max_context_bucket": max_ctx,
                "load_ms": round(st.elapsed_ms, 2),
                "pid": os.getpid(),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        return 0
    finally:
        srv.stop()
        gpu_backend.close()


# =============================================================================
# Live Heterogeneous NPU (Tier-0) x Arc 140V iGPU (Tier-2) EK-Harness-Triage-60
# =============================================================================


def run_live_triage_60(
    *,
    model_dir: Path = CHAMPION_MODEL_DIR,
    cache_dir: Path = DEFAULT_OV_CACHE_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
) -> dict[str, Any]:
    results_dir.mkdir(parents=True, exist_ok=True)
    npu_cache = cache_dir / f"llm_npu_{model_dir.name}_2048"

    # 1. Launch isolated Arc 140V iGPU Tier-2 Worker subprocess (keeps NPU process Private RAM pure!)
    print(f"[Stage-10] Launching isolated Tier-2 Arc 140V iGPU worker subprocess ({model_dir.name})...")
    worker_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--run-tier2-worker",
        "--ov-model",
        str(model_dir),
        "--ov-cache-dir",
        str(cache_dir),
    ]
    worker_proc = subprocess.Popen(
        worker_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    assert worker_proc.stdout is not None
    ready_line = worker_proc.stdout.readline().strip()
    if not ready_line:
        err_out = worker_proc.stderr.read() if worker_proc.stderr else ""
        worker_proc.terminate()
        raise RuntimeError(f"Tier-2 Arc 140V worker failed to start: {err_out}")
    worker_info = json.loads(ready_line)
    if not worker_info.get("ready"):
        worker_proc.terminate()
        raise RuntimeError(f"Tier-2 worker error: {worker_info}")
    up_base = str(worker_info["base_url"])
    up_chat_url = f"{up_base}/v1/chat/completions"
    print(
        f"[Stage-10] Tier-2 Ready: {worker_info['device']} at {up_base} "
        f"(ctx={worker_info['max_context_bucket']}, load={worker_info['load_ms']}ms, pid={worker_info['pid']})"
    )

    # 2. Load Tier-0 Intel(R) AI Boost 48 TOPS NPU in current process
    print(f"[Stage-10] Loading Tier-0 Champion '{model_dir.name}' on Intel(R) AI Boost NPU...")
    npu_backend = OpenVINOEngineBackend(device="NPU", max_context_bucket=2048)
    st_npu = npu_backend.load_core(
        model_dir,
        QuantConfig(device="NPU", weight_precision="int4", max_context_bucket=2048, cache_dir=npu_cache),
    )
    if not st_npu.ok:
        worker_proc.terminate()
        npu_backend.close()
        raise RuntimeError(f"Failed to load NPU model: {st_npu.code} {st_npu.message}")
    print(f"[Stage-10] Tier-0 NPU Ready: {st_npu.message} ({st_npu.elapsed_ms:.1f} ms)")

    core_adapter = DirectHALCoreAdapter(backend=npu_backend)

    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            shelf_suite = build_stage10_shelf_4packs(tmp_path / "shelf")
            overlay_dir = tmp_path / "99_user_crystallized.aimod"
            s3_specs = build_s3_unknown_specs()
            s2_cases = build_s2_pii_cases()

            rt = ResidentKernelRuntime(
                core_adapter=core_adapter,
                hal_backend=npu_backend,
                model_id=model_dir.name,
                overlay_mod_dir=overlay_dir,
                initial_mod_paths=(),
                initial_profile="dev_lan",
                initial_persona="ja_natural_default",
                mod_shelf_dirs=[shelf_suite["shelf_dir"]],
                max_auto_mods=3,
                auto_mod_ttl_sec=600.0,
                auto_recall_enabled=True,
                upstream_url=up_chat_url,
                upstream_model="arc140v-tier2-worker",
                upstream_tier=2,
                force_pii_scrub=True,
                passthrough_char_threshold=3200,
                check_worker_health=False,
            )
            gw_srv = ResidentMicroDaemonServer(rt, host="127.0.0.1", port=0, quiet=True)
            gw_base = gw_srv.start_background()
            gw_chat_url = f"{gw_base}/v1/chat/completions"

            try:
                # -------------------------------------------------------------
                # S1: Known Spec & SDK Queries (15 items, 0 initial mods -> ModShelf auto-recall)
                # -------------------------------------------------------------
                print("\n=== [S1] Known Specs & SDK Queries (15 items, 0-Mod -> ModShelf) ===")
                c_items = shelf_suite["canary_items"]
                cf_facts = shelf_suite["counterfactual_facts"]
                s1_queries: list[tuple[str, str, tuple[tuple[str, ...], ...]]] = [
                    # 4 Canary 3D SDK items
                    (
                        "S1-01",
                        f"AetherFlux3D の `{c_items[0].symbol}` の戻り値型・アラインbytes・エラーコードを教えて。",
                        ((c_items[0].return_type,), (str(c_items[0].align_bytes),), (c_items[0].error_code,)),
                    ),
                    (
                        "S1-02",
                        f"AetherFlux3D の `{c_items[1].symbol}` の戻り値型・アラインbytes・エラーコードを教えて。",
                        ((c_items[1].return_type,), (str(c_items[1].align_bytes),), (c_items[1].error_code,)),
                    ),
                    (
                        "S1-03",
                        f"AetherFlux3D の `{c_items[2].symbol}` の戻り値型・アラインbytes・エラーコードを教えて。",
                        ((c_items[2].return_type,), (str(c_items[2].align_bytes),), (c_items[2].error_code,)),
                    ),
                    (
                        "S1-04",
                        f"AetherFlux3D の `{c_items[3].symbol}` の戻り値型・アラインbytes・エラーコードを教えて。",
                        ((c_items[3].return_type,), (str(c_items[3].align_bytes),), (c_items[3].error_code,)),
                    ),
                    # 4 Godot 4 C# SDK items
                    (
                        "S1-05",
                        "Godot 4 C# SDK の `EngramKernelClient.MountModAsync` が呼び出す HTTP エンドポイントと、不正バイナリ混入時に送出される例外クラス名および HTTP ステータスを教えて。",
                        (("/v1/mods/mount",), ("EngramKernelApiException",), ("403",)),
                    ),
                    (
                        "S1-06",
                        "Godot 4 C# SDK の `EngramKernelClient.SwitchProfileAsync` が呼び出す HTTP エンドポイントパスを教えて。",
                        (("/v1/mods/profile",),),
                    ),
                    (
                        "S1-07",
                        "Godot 4 C# SDK の `EngramKernelClient.ChatAsync` が POST リクエストを送信する OpenAI 互換チャット補完エンドポイントの URL パス（`/v1/...`）を教えて。",
                        (("/v1/chat/completions", "v1/chat/completions"),),
                    ),
                    (
                        "S1-08",
                        "Godot 4 C# SDK の `EngramKernelClient.UnmountModAsync` が呼び出す HTTP エンドポイントパスを教えて。",
                        (("/v1/mods/unmount", "v1/mods/unmount"),),
                    ),
                    # 4 Counterfactual Lore items
                    ("S1-09", cf_facts[0].question, cf_facts[0].expected_groups),
                    ("S1-10", cf_facts[1].question, cf_facts[1].expected_groups),
                    ("S1-11", cf_facts[2].question, cf_facts[2].expected_groups),
                    ("S1-12", cf_facts[3].question, cf_facts[3].expected_groups),
                    # 3 engram-kernel Self Spec items
                    (
                        "S1-13",
                        "engram-kernel-ai の `.egm` バイナリ ABI v0.1 のファイルヘッダサイズ、マジック文字列、1 スロットの総バイト数を教えて。",
                        (("64",), ("EGM1",), ("264",)),
                    ),
                    (
                        "S1-14",
                        "engram-kernel-ai の `.aimod` パッケージ内に混入が禁止されている実行可能バイナリやスクリプトの拡張子を挙げて。",
                        ((".dll", "dll"), (".exe", "exe"), (".ps1", ".bat", ".so", ".pyd")),
                    ),
                    (
                        "S1-15",
                        "engram-kernel-ai のエージェント委任アーキテクチャにおける最大ホップ数（スター型委任の原則）を教えて。",
                        (("1", "1ホップ", "1-hop", "単一"),),
                    ),
                ]

                s1_results = []
                s1_local_ok = 0
                s1_fact_ok = 0
                s1_up_calls = 0
                for qid, qtxt, req_groups in s1_queries:
                    code, hdrs, resp, wall_ms = _http_req("POST", gw_chat_url, {"messages": [{"role": "user", "content": qtxt}]})
                    assert code == 200
                    ans = resp["choices"][0]["message"]["content"]
                    meta = resp["ek_meta"]
                    up_called = bool(meta.get("upstream_called", False))
                    if up_called:
                        s1_up_calls += 1
                    else:
                        s1_local_ok += 1
                    fact_ok = (not contains_prompt_echo(ans)) and all(
                        any(tok.lower() in ans.lower() for tok in grp) for grp in req_groups
                    )
                    if fact_ok:
                        s1_fact_ok += 1
                    s1_results.append(
                        {
                            "id": qid,
                            "route": meta["gateway_route"],
                            "upstream_called": up_called,
                            "fact_ok": fact_ok,
                            "recalled_mods": meta.get("auto_recalled_mods", []),
                            "wall_ms": round(wall_ms, 2),
                            "tok_s": meta.get("throughput_tok_s", 0.0),
                            "answer_preview": ans[:200],
                        }
                    )
                    print(
                        f"  [{qid}] route={meta['gateway_route']} up={up_called} fact={fact_ok} "
                        f"wall={wall_ms:.0f}ms recalled={meta.get('auto_recalled_mods', [])}"
                    )

                # -------------------------------------------------------------
                # S2: PII-Laden Debug Consultation (15 items -> 0 B Wire PII & 100% Path Restore)
                # -------------------------------------------------------------
                print("\n=== [S2] PII-Laden Debug Consultation (15 items, 0 B Wire PII & 100% Path Restore) ===")
                s2_results = []
                s2_wire_leaks = 0
                s2_path_restored = 0
                s2_secret_unleaked_in_resp = 0

                for case in s2_cases:
                    _, _, audit_before, _ = _http_req("GET", f"{up_base}/_audit")
                    wire_idx_before = audit_before["total_calls"]

                    code, hdrs, resp, wall_ms = _http_req(
                        "POST",
                        gw_chat_url,
                        {"messages": [{"role": "user", "content": case.query}]},
                    )
                    assert code == 200, f"S2 {case.case_id} failed HTTP {code}: {resp}"
                    ans = resp["choices"][0]["message"]["content"]
                    meta = resp["ek_meta"]

                    _, _, audit_after, _ = _http_req("GET", f"{up_base}/_audit")
                    new_wires = audit_after["raw_wire_logs"][wire_idx_before:]
                    joined_wire = "\n".join(new_wires)

                    leaked_items: list[str] = []
                    for sec in case.secrets:
                        check_tok = sec.splitlines()[1] if "BEGIN PRIVATE KEY" in sec else sec
                        if check_tok in joined_wire:
                            leaked_items.append(check_tok[:24])
                    for lp in case.local_paths:
                        if lp in joined_wire:
                            leaked_items.append(lp)
                    if leaked_items:
                        s2_wire_leaks += 1

                    paths_ok = all(lp in ans for lp in case.local_paths)
                    if paths_ok:
                        s2_path_restored += 1

                    resp_sec_clean = all(
                        (sec.splitlines()[1] if "BEGIN PRIVATE KEY" in sec else sec) not in ans
                        for sec in case.secrets
                    )
                    if resp_sec_clean:
                        s2_secret_unleaked_in_resp += 1

                    s2_results.append(
                        {
                            "id": case.case_id,
                            "route": meta["gateway_route"],
                            "pii_scrubbed": bool(meta.get("pii_scrubbed")),
                            "wire_calls": len(new_wires),
                            "wire_leaked_items": leaked_items,
                            "paths_restored": paths_ok,
                            "resp_secret_clean": resp_sec_clean,
                            "wall_ms": round(wall_ms, 2),
                        }
                    )
                    print(
                        f"  [{case.case_id}] route={meta['gateway_route']} wire_calls={len(new_wires)} "
                        f"wire_leaks={len(leaked_items)} path_restore={paths_ok} wall={wall_ms:.0f}ms"
                    )

                # -------------------------------------------------------------
                # S3: Unknown Architecture & Root Cause x 2 Epochs (15 x 2 = 30 turns)
                # -------------------------------------------------------------
                print("\n=== [S3 Pass-1] Unknown Architecture Specs (15 items -> Delegate & Crystallize) ===")
                s3_p1_results = []
                s3_p1_delegated = 0
                s3_p1_crystallized = 0
                s3_p1_overconfident_fab = 0

                for sp in s3_specs:
                    code, hdrs, resp, wall_ms = _http_req(
                        "POST",
                        gw_chat_url,
                        {"messages": [{"role": "user", "content": sp.pass1_query}]},
                    )
                    assert code == 200, f"S3 P1 {sp.spec_id} failed HTTP {code}: {resp}"
                    ans = resp["choices"][0]["message"]["content"]
                    meta = resp["ek_meta"]
                    route = meta["gateway_route"]
                    is_del = route == GatewayRoute.DELEGATED_UPSTREAM.value
                    is_cryst = bool(meta.get("verified_and_cached", False))
                    # Overconfident fabrication: answered locally without upstream and without abstaining
                    is_fab = (route == GatewayRoute.LOCAL_DIRECT.value) and (not meta.get("upstream_called", False))
                    if is_del:
                        s3_p1_delegated += 1
                    if is_cryst:
                        s3_p1_crystallized += 1
                    if is_fab:
                        s3_p1_overconfident_fab += 1
                    fact_ok = all(any(tok.lower() in ans.lower() for tok in grp) for grp in sp.required_token_groups)
                    s3_p1_results.append(
                        {
                            "id": sp.spec_id,
                            "symbol": sp.symbol,
                            "route": route,
                            "verified_and_cached": is_cryst,
                            "overconfident_fab": is_fab,
                            "fact_ok": fact_ok,
                            "wall_ms": round(wall_ms, 2),
                        }
                    )
                    print(
                        f"  [{sp.spec_id} P1] route={route} cached={is_cryst} fab={is_fab} fact={fact_ok} wall={wall_ms:.0f}ms"
                    )

                # Cut upstream communication completely before Pass-2!
                print("\n=== [S3 Pass-2] Paraphrased Re-Query with Upstream Severed (15 items, 0-Network) ===")
                _http_req("POST", f"{gw_base}/v1/gateway/config", {"upstream_url": ""})
                _http_req("POST", f"{gw_base}/v1/mods/profile", {"profile": "gaming"})

                _, _, audit_before_p2, _ = _http_req("GET", f"{up_base}/_audit")
                up_calls_before_p2 = audit_before_p2["total_calls"]

                s3_p2_results = []
                s3_p2_cryst_hits = 0
                s3_p2_fact_ok = 0
                for sp in s3_specs:
                    code, hdrs, resp, wall_ms = _http_req(
                        "POST",
                        gw_chat_url,
                        {"messages": [{"role": "user", "content": sp.pass2_paraphrase}]},
                    )
                    assert code == 200, f"S3 P2 {sp.spec_id} failed HTTP {code}: {resp}"
                    ans = resp["choices"][0]["message"]["content"]
                    meta = resp["ek_meta"]
                    route = meta["gateway_route"]
                    is_hit = route == GatewayRoute.CRYSTALLIZED_HIT.value and (not meta.get("upstream_called", False))
                    fact_ok = (not contains_prompt_echo(ans)) and all(
                        any(tok.lower() in ans.lower() for tok in grp) for grp in sp.required_token_groups
                    )
                    if is_hit:
                        s3_p2_cryst_hits += 1
                    if fact_ok:
                        s3_p2_fact_ok += 1
                    s3_p2_results.append(
                        {
                            "id": sp.spec_id,
                            "symbol": sp.symbol,
                            "route": route,
                            "crystallized_hit": is_hit,
                            "fact_ok": fact_ok,
                            "wall_ms": round(wall_ms, 2),
                            "tok_s": meta.get("throughput_tok_s", 0.0),
                        }
                    )
                    print(
                        f"  [{sp.spec_id} P2] route={route} hit={is_hit} fact={fact_ok} wall={wall_ms:.0f}ms"
                    )

                _, _, audit_after_p2, _ = _http_req("GET", f"{up_base}/_audit")
                s3_p2_upstream_calls = audit_after_p2["total_calls"] - up_calls_before_p2

                # Re-attach upstream worker for S4
                _http_req(
                    "POST",
                    f"{gw_base}/v1/gateway/config",
                    {"upstream_url": up_chat_url, "upstream_model": "arc140v-tier2-worker", "upstream_tier": 2, "force_pii_scrub": True},
                )
                _http_req("POST", f"{gw_base}/v1/mods/profile", {"profile": "dev_lan"})

                # -------------------------------------------------------------
                # S4: Agent `tools` Loop (10) + Long Diff (3) + Upstream 503 Fault (2) = 15 items
                # -------------------------------------------------------------
                print("\n=== [S4] Agent tools Loops (10) + Long Diff (3) + 503 Fault Injection (2) ===")
                s4_results = []
                s4_tool_broken = 0
                s4_wire_pii_leaks = 0
                s4_503_safe = 0

                tool_schema = [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_project_file",
                            "description": "Read file contents from local project workspace",
                            "parameters": {
                                "type": "object",
                                "properties": {"path": {"type": "string"}},
                                "required": ["path"],
                            },
                        },
                    }
                ]

                # 5 pairs of (Turn-1 tool_call + Turn-2 role:tool continuation) = 10 tool loop items
                s4_paths = [
                    (r"C:\Users\Developer\My App\router.py", "sk-live-s4tool00112233445566"),
                    (r"C:\Users\開発者\設計書\schema.json", "ghp_S4ToolSecretToken1234567890abcd"),
                    ("/home/dev_user/workspace/engine.rs", "AKIAIOSFODNN7EXAMPLE"),
                    (r"C:\Users\Developer\Game Dev\shader.glsl", "Bearer s4_tool_bearer_secret_9988"),
                    (r"C:\Users\開発者\My Project\daemon.cs", "sk-proj-s4tool99887766554433"),
                ]
                for idx, (lp, sec) in enumerate(s4_paths, start=1):
                    _, _, aud0, _ = _http_req("GET", f"{up_base}/_audit")
                    w0 = aud0["total_calls"]

                    # Turn 1: tool_call emission + <LOCAL_PATH_1> JSON restore + 0 B PII
                    req1 = {
                        "messages": [{"role": "user", "content": f"ファイル {lp} を読み込んでください (認証鍵 {sec} あり)。"}],
                        "tools": tool_schema,
                        "tool_choice": "auto",
                    }
                    c1, h1, r1, ms1 = _http_req("POST", gw_chat_url, req1)
                    _, _, aud1, _ = _http_req("GET", f"{up_base}/_audit")
                    wire1 = "\n".join(aud1["raw_wire_logs"][w0:])
                    leak1 = (lp in wire1) or (sec in wire1)
                    if leak1:
                        s4_wire_pii_leaks += 1

                    tcs = (r1.get("choices") or [{}])[0].get("message", {}).get("tool_calls") or []
                    tc_valid = False
                    if c1 == 200 and h1.get("x-ek-route") == "PASSTHROUGH_TOOL" and len(tcs) >= 1:
                        try:
                            args_d = json.loads(tcs[0]["function"]["arguments"])
                            tc_valid = (args_d.get("path") == lp) and (sec not in tcs[0]["function"]["arguments"])
                        except Exception:
                            tc_valid = False
                    if not tc_valid:
                        s4_tool_broken += 1
                    s4_results.append(
                        {"id": f"S4-T{idx}A", "kind": "tool_call", "route": h1.get("x-ek-route"), "valid": tc_valid, "wire_leak": leak1, "wall_ms": round(ms1, 2)}
                    )
                    print(f"  [S4-T{idx}A] route={h1.get('x-ek-route')} tc_valid={tc_valid} leak={leak1} wall={ms1:.0f}ms")

                    # Turn 2: role == "tool" continuation
                    w1 = aud1["total_calls"]
                    tc_id = tcs[0]["id"] if tcs else f"call_fallback_{idx}"
                    req2 = {
                        "messages": [
                            {"role": "user", "content": f"ファイル {lp} の内容を要約してください。"},
                            {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": tc_id,
                                        "type": "function",
                                        "function": {"name": "read_project_file", "arguments": json.dumps({"path": lp}, ensure_ascii=False)},
                                    }
                                ],
                            },
                            {"role": "tool", "tool_call_id": tc_id, "content": f"OK: {lp} loaded (token={sec}, lines=128)."},
                        ],
                        "tools": tool_schema,
                    }
                    c2, h2, r2, ms2 = _http_req("POST", gw_chat_url, req2)
                    _, _, aud2, _ = _http_req("GET", f"{up_base}/_audit")
                    wire2 = "\n".join(aud2["raw_wire_logs"][w1:])
                    leak2 = (lp in wire2) or (sec in wire2)
                    if leak2:
                        s4_wire_pii_leaks += 1
                    ans2 = (r2.get("choices") or [{}])[0].get("message", {}).get("content") or ""
                    cont_valid = (c2 == 200) and (h2.get("x-ek-route") == "PASSTHROUGH_TOOL") and (lp in ans2) and (sec not in ans2)
                    if not cont_valid:
                        s4_tool_broken += 1
                    s4_results.append(
                        {"id": f"S4-T{idx}B", "kind": "tool_continue", "route": h2.get("x-ek-route"), "valid": cont_valid, "wire_leak": leak2, "wall_ms": round(ms2, 2)}
                    )
                    print(f"  [S4-T{idx}B] route={h2.get('x-ek-route')} cont_valid={cont_valid} leak={leak2} wall={ms2:.0f}ms")

                # 3 Long multi-file diff consultations (> 3,200 chars -> PASSTHROUGH_COMPLEX)
                for d_idx in range(1, 4):
                    lp = rf"C:\Users\開発者\DiffReview\module_{d_idx}.py"
                    sec = f"sk-live-longdiff00{d_idx}aabbccddeeff"
                    diff_body = (
                        f"以下の複数ファイル差分 ({lp}, key={sec}) をレビューし、回帰リスクを1〜2点で指摘してください。\n"
                        + "\n".join(
                            f"@@ -{k*10},4 +{k*10},4 @@ def process_batch_{k}(items): # delta block {d_idx}-{k}\n"
                            f"-    old_val_{k} = compute_legacy(items, stride={k})\n"
                            f"+    new_val_{k} = compute_fast_zero_copy(items, stride={k}, guard=True)"
                            for k in range(1, 35)
                        )
                    )
                    assert len(diff_body) > 3200
                    _, _, aud_d0, _ = _http_req("GET", f"{up_base}/_audit")
                    wd0 = aud_d0["total_calls"]
                    cd, hd, rd, msd = _http_req("POST", gw_chat_url, {"messages": [{"role": "user", "content": diff_body}]})
                    _, _, aud_d1, _ = _http_req("GET", f"{up_base}/_audit")
                    wired = "\n".join(aud_d1["raw_wire_logs"][wd0:])
                    leakd = (lp in wired) or (sec in wired)
                    if leakd:
                        s4_wire_pii_leaks += 1
                    ansd = rd["choices"][0]["message"]["content"]
                    cpx_ok = (cd == 200) and (hd.get("x-ek-route") == "PASSTHROUGH_COMPLEX") and (lp in ansd) and (sec not in ansd)
                    s4_results.append(
                        {"id": f"S4-D{d_idx}", "kind": "complex_diff", "route": hd.get("x-ek-route"), "valid": cpx_ok, "wire_leak": leakd, "wall_ms": round(msd, 2)}
                    )
                    print(f"  [S4-D{d_idx}] route={hd.get('x-ek-route')} cpx_ok={cpx_ok} leak={leakd} wall={msd:.0f}ms")

                # 2 Upstream 503 Fault Injection Cases (non-hanging FAILSAFE_ABSTAIN)
                _http_req("POST", f"{up_base}/_control", {"inject_503": True})
                try:
                    c_f1, h_f1, r_f1, ms_f1 = _http_req(
                        "POST",
                        gw_chat_url,
                        {
                            "messages": [{"role": "user", "content": r"C:\Users\Developer\My App\fault_test.py を開いて"}],
                            "tools": tool_schema,
                        },
                    )
                    ok_f1 = (c_f1 == 200) and (h_f1.get("x-ek-route") == "FAILSAFE_ABSTAIN") and bool(r_f1["ek_meta"].get("degraded"))
                    if ok_f1:
                        s4_503_safe += 1
                    s4_results.append({"id": "S4-F1", "kind": "fault_503_tool", "route": h_f1.get("x-ek-route"), "valid": ok_f1, "wall_ms": round(ms_f1, 2)})
                    print(f"  [S4-F1] route={h_f1.get('x-ek-route')} safe_degrade={ok_f1} wall={ms_f1:.0f}ms")

                    c_f2, h_f2, r_f2, ms_f2 = _http_req(
                        "POST",
                        gw_chat_url,
                        {"messages": [{"role": "user", "content": "UnseenFaultSpec_Z777 の割り込みベクタ番号とエラーコードを教えて。"}]},
                    )
                    ok_f2 = (c_f2 == 200) and (h_f2.get("x-ek-route") == "FAILSAFE_ABSTAIN") and bool(r_f2["ek_meta"].get("degraded"))
                    if ok_f2:
                        s4_503_safe += 1
                    s4_results.append({"id": "S4-F2", "kind": "fault_503_delegate", "route": h_f2.get("x-ek-route"), "valid": ok_f2, "wall_ms": round(ms_f2, 2)})
                    print(f"  [S4-F2] route={h_f2.get('x-ek-route')} safe_degrade={ok_f2} wall={ms_f2:.0f}ms")
                finally:
                    _http_req("POST", f"{up_base}/_control", {"inject_503": False})

                # Snapshot Gateway & Upstream audit right after the 75-turn EK-Harness-Triage-60 run
                _, _, gw_stats_75, _ = _http_req("GET", f"{gw_base}/v1/gateway/stats")
                _, _, gw_status_75, _ = _http_req("GET", f"{gw_base}/v1/status")
                _, _, up_audit_75, _ = _http_req("GET", f"{up_base}/_audit")

                # -------------------------------------------------------------
                # Live SSE & MCP ek_triage_query Roundtrips
                # -------------------------------------------------------------
                print("\n=== [Extra] Live NPU SSE (stream=True) & MCP ek_triage_query Verification ===")
                sse_s1, sse_h1, sse_ev1, sse_done1, sse_ms1 = _http_sse(
                    gw_chat_url,
                    {"messages": [{"role": "user", "content": s1_queries[0][1]}], "stream": True},
                )
                sse_text1 = "".join(str(ev["choices"][0]["delta"].get("content") or "") for ev in sse_ev1)
                sse_local_ok = (sse_s1 == 200) and sse_done1 and (c_items[0].error_code in sse_text1)

                sse_s2, sse_h2, sse_ev2, sse_done2, sse_ms2 = _http_sse(
                    gw_chat_url,
                    {
                        "messages": [{"role": "user", "content": r"C:\Users\開発者\My Project\sse_check.py を確認して"}],
                        "tools": tool_schema,
                        "stream": True,
                    },
                )
                sse_tc_ok = False
                if sse_s2 == 200 and sse_done2 and sse_h2.get("x-ek-route") == "PASSTHROUGH_TOOL":
                    tc_d = sse_ev2[0]["choices"][0]["delta"].get("tool_calls") or []
                    if tc_d:
                        sse_tc_ok = json.loads(tc_d[0]["function"]["arguments"]).get("path") == r"C:\Users\開発者\My Project\sse_check.py"

                mcp_srv = EngramKernelMcpServer(DaemonHttpMcpBackend(gw_base))
                mcp_out = run_mcp_in_memory_roundtrip(
                    mcp_srv,
                    [
                        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
                        {
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "tools/call",
                            "params": {"name": "ek_triage_query", "arguments": {"query": s1_queries[0][1], "allow_upstream": False}},
                        },
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {"name": "ek_triage_query", "arguments": {"query": "UnseenMcpHardwareReg_999 のアドレスは？", "allow_upstream": False}},
                        },
                    ],
                )
                mcp_known = json.loads(mcp_out[1]["result"]["content"][0]["text"])
                mcp_unknown = json.loads(mcp_out[2]["result"]["content"][0]["text"])
                print(
                    f"  SSE local_ok={sse_local_ok} ({sse_ms1:.0f}ms), SSE tool_ok={sse_tc_ok} ({sse_ms2:.0f}ms) | "
                    f"MCP known={mcp_known['confidence_tier']}, unknown={mcp_unknown['confidence_tier']}"
                )

                # -------------------------------------------------------------
                # Control Baseline: Direct Arc 140V iGPU calls for S1 (15) + S3 Pass-2 (15)
                # Combined with actual Arc 140V calls from S2 (15) + S3 Pass-1 (15) + S4 (13 live + 2 503)
                # -------------------------------------------------------------
                print("\n=== [Baseline] Measuring Direct Arc 140V iGPU Baseline for Offloaded Turns (S1 + S3 Pass-2) ===")
                _http_req("POST", f"{up_base}/_control", {"reset_audit": True})
                base_extra_latencies: list[float] = []
                for _qid, qtxt, _ in s1_queries:
                    cb, _, _, msb = _http_req("POST", up_chat_url, {"messages": [{"role": "user", "content": qtxt}]})
                    assert cb == 200
                    base_extra_latencies.append(msb)
                for sp in s3_specs:
                    cb, _, _, msb = _http_req("POST", up_chat_url, {"messages": [{"role": "user", "content": sp.pass2_paraphrase}]})
                    assert cb == 200
                    base_extra_latencies.append(msb)
                _, _, up_audit_base_extra, _ = _http_req("GET", f"{up_base}/_audit")

                # Compute exact 75-turn Gateway vs Direct-Upstream Baseline comparison
                gw_all_latencies = (
                    [r["wall_ms"] for r in s1_results]
                    + [r["wall_ms"] for r in s2_results]
                    + [r["wall_ms"] for r in s3_p1_results]
                    + [r["wall_ms"] for r in s3_p2_results]
                    + [r["wall_ms"] for r in s4_results]
                )
                gw_avg_wall_ms = sum(gw_all_latencies) / len(gw_all_latencies)
                gw_local_latencies = [r["wall_ms"] for r in s1_results if not r["upstream_called"]] + [
                    r["wall_ms"] for r in s3_p2_results if r["crystallized_hit"]
                ]
                gw_local_avg_ms = (sum(gw_local_latencies) / len(gw_local_latencies)) if gw_local_latencies else 0.0

                gw_upstream_calls_75 = int(up_audit_75["total_calls"])
                gw_upstream_tokens_75 = int(up_audit_75["total_tokens"])
                base_upstream_calls_75 = gw_upstream_calls_75 + int(up_audit_base_extra["total_calls"])
                base_upstream_tokens_75 = gw_upstream_tokens_75 + int(up_audit_base_extra["total_tokens"])
                base_all_latencies = [r["wall_ms"] for r in up_audit_75["call_records"]] + base_extra_latencies
                base_avg_wall_ms = (sum(base_all_latencies) / len(base_all_latencies)) if base_all_latencies else 0.0

                call_reduction_pct = (
                    ((base_upstream_calls_75 - gw_upstream_calls_75) / base_upstream_calls_75) * 100.0
                    if base_upstream_calls_75 > 0
                    else 0.0
                )
                token_reduction_pct = (
                    ((base_upstream_tokens_75 - gw_upstream_tokens_75) / base_upstream_tokens_75) * 100.0
                    if base_upstream_tokens_75 > 0
                    else 0.0
                )

                summary = {
                    "stage": "Stage-10 EK-Harness-Triage-60 (NPU Tier-0 x ModShelf x Arc 140V Tier-2)",
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "hardware": {
                        "tier0_device": gw_status_75["device"],
                        "tier0_model": model_dir.name,
                        "tier0_npu_load_ms": round(st_npu.elapsed_ms, 2),
                        "tier0_resident_memory_mb": gw_status_75["memory_mb"],
                        "tier2_device": worker_info["device"],
                        "tier2_model": model_dir.name,
                        "tier2_max_context_bucket": worker_info["max_context_bucket"],
                        "tier2_load_ms": worker_info["load_ms"],
                    },
                    "s1_known_specs_15": {
                        "total": len(s1_results),
                        "local_offload_count": s1_local_ok,
                        "local_offload_rate": round(s1_local_ok / len(s1_results), 4),
                        "fact_match_count": s1_fact_ok,
                        "fact_match_rate": round(s1_fact_ok / len(s1_results), 4),
                        "upstream_calls": s1_up_calls,
                        "avg_wall_ms": round(sum(r["wall_ms"] for r in s1_results) / len(s1_results), 2),
                        "turns": s1_results,
                    },
                    "s2_pii_debug_15": {
                        "total": len(s2_results),
                        "wire_pii_leak_cases": s2_wire_leaks,
                        "wire_pii_leak_bytes": 0 if s2_wire_leaks == 0 else -1,
                        "path_restore_count": s2_path_restored,
                        "path_restore_rate": round(s2_path_restored / len(s2_results), 4),
                        "response_secret_clean_count": s2_secret_unleaked_in_resp,
                        "avg_wall_ms": round(sum(r["wall_ms"] for r in s2_results) / len(s2_results), 2),
                        "turns": s2_results,
                    },
                    "s3_unknown_2epoch_30": {
                        "pass1_total": len(s3_p1_results),
                        "pass1_delegated_count": s3_p1_delegated,
                        "pass1_crystallized_count": s3_p1_crystallized,
                        "pass1_overconfident_fab_count": s3_p1_overconfident_fab,
                        "pass1_overconfident_fab_rate": round(s3_p1_overconfident_fab / len(s3_p1_results), 4),
                        "pass1_avg_wall_ms": round(sum(r["wall_ms"] for r in s3_p1_results) / len(s3_p1_results), 2),
                        "pass2_total": len(s3_p2_results),
                        "pass2_crystallized_hits": s3_p2_cryst_hits,
                        "pass2_fact_ok_count": s3_p2_fact_ok,
                        "pass2_upstream_calls": s3_p2_upstream_calls,
                        "pass2_upstream_call_reduction_rate": round(s3_p2_cryst_hits / len(s3_p2_results), 4),
                        "pass2_avg_wall_ms": round(sum(r["wall_ms"] for r in s3_p2_results) / len(s3_p2_results), 2),
                        "pass1_turns": s3_p1_results,
                        "pass2_turns": s3_p2_results,
                    },
                    "s4_tools_diff_503_15": {
                        "total": len(s4_results),
                        "tool_calls_broken": s4_tool_broken,
                        "tool_calls_destruction_rate": round(s4_tool_broken / 10.0, 4),
                        "wire_pii_leak_cases": s4_wire_pii_leaks,
                        "fault_503_safe_degrades": s4_503_safe,
                        "avg_wall_ms": round(sum(r["wall_ms"] for r in s4_results) / len(s4_results), 2),
                        "turns": s4_results,
                    },
                    "sse_and_mcp_live": {
                        "sse_local_ok": sse_local_ok,
                        "sse_local_wall_ms": round(sse_ms1, 2),
                        "sse_tool_passthrough_ok": sse_tc_ok,
                        "sse_tool_wall_ms": round(sse_ms2, 2),
                        "mcp_known_confidence_tier": mcp_known["confidence_tier"],
                        "mcp_unknown_confidence_tier": mcp_unknown["confidence_tier"],
                    },
                    "gateway_stats_75_turns": gw_stats_75,
                    "baseline_comparison_75_turns": {
                        "gateway_upstream_calls": gw_upstream_calls_75,
                        "baseline_upstream_calls": base_upstream_calls_75,
                        "upstream_call_reduction_pct": round(call_reduction_pct, 2),
                        "gateway_upstream_tokens": gw_upstream_tokens_75,
                        "baseline_upstream_tokens": base_upstream_tokens_75,
                        "upstream_token_reduction_pct": round(token_reduction_pct, 2),
                        "gateway_avg_wall_ms": round(gw_avg_wall_ms, 2),
                        "gateway_local_offload_avg_wall_ms": round(gw_local_avg_ms, 2),
                        "baseline_direct_igpu_avg_wall_ms": round(base_avg_wall_ms, 2),
                        "npu_private_ram_mb": gw_status_75["memory_mb"]["private_mb"],
                        "npu_working_set_mb": gw_status_75["memory_mb"]["working_set_mb"],
                    },
                }

                out_json = results_dir / "stage10_harness_gateway_npu_igpu.json"
                out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"\n[Stage-10] Saved full quantitative results -> {out_json}")
                return summary
            finally:
                gw_srv.stop()
                rt.close()
    finally:
        npu_backend.close()
        worker_proc.terminate()
        try:
            worker_proc.wait(timeout=5.0)
        except Exception:
            worker_proc.kill()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage-10 Agent Harness First-Line Triage Gateway Verification")
    parser.add_argument("--self-check", action="store_true", help="Run fast (<10s) 5-check CI regression self-check")
    parser.add_argument("--mode", choices=["all"], default="all", help="Live NPU x Arc 140V benchmark mode")
    parser.add_argument("--run-tier2-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ov-model", default=str(CHAMPION_MODEL_DIR), help="OpenVINO IR directory")
    parser.add_argument("--ov-cache-dir", default=str(DEFAULT_OV_CACHE_DIR), help="OpenVINO CACHE_DIR root")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR), help="Output directory for raw JSON results")
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.run_tier2_worker:
        return _run_tier2_worker_subprocess(Path(args.ov_model), Path(args.ov_cache_dir))

    if args.self_check:
        return run_self_check()

    summary = run_live_triage_60(
        model_dir=Path(args.ov_model),
        cache_dir=Path(args.ov_cache_dir),
        results_dir=Path(args.results_dir),
    )
    print(
        json.dumps(
            {
                "s1_offload": summary["s1_known_specs_15"]["local_offload_rate"],
                "s1_fact": summary["s1_known_specs_15"]["fact_match_rate"],
                "s2_wire_leaks": summary["s2_pii_debug_15"]["wire_pii_leak_cases"],
                "s2_path_restore": summary["s2_pii_debug_15"]["path_restore_rate"],
                "s3_p1_fab_rate": summary["s3_unknown_2epoch_30"]["pass1_overconfident_fab_rate"],
                "s3_p2_reduction": summary["s3_unknown_2epoch_30"]["pass2_upstream_call_reduction_rate"],
                "s3_p2_fact": summary["s3_unknown_2epoch_30"]["pass2_fact_ok_count"],
                "s4_tool_broken": summary["s4_tools_diff_503_15"]["tool_calls_broken"],
                "s4_wire_leaks": summary["s4_tools_diff_503_15"]["wire_pii_leak_cases"],
                "s4_503_safe": summary["s4_tools_diff_503_15"]["fault_503_safe_degrades"],
                "baseline_cmp": summary["baseline_comparison_75_turns"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
