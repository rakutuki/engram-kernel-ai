"""Stage-25 (`v0.8-beta1`) Pre-Crystallized `Qwen4` `.aimod` Knowledge Cartridge & Pure-NPU Intelligence Benchmark (Suite #37).

Validates the core promise of `engram-kernel-ai`:
  - Offline Desktop `ArcHitecture-F` (`Qwen4-35B-A3B`) pre-crystallizes a compact pure-data
    `.aimod` cartridge (`qwen4_tech_core_ja.aimod`, 36 topics across 6 engineering domains).
  - At runtime on the laptop, BOTH `SSDDeepVault` (`llama-server.exe`) AND Upstream LAN
    delegation are strictly DISABLED (`0` `llama-server` processes, `0.0 MB` Deep Vault RAM,
    `0` LAN calls) — 100% standalone `Intel(R) AI Boost` NPU (`qwen3-1.7b-52k-triage-v2-int4-ov`
    + `ja_conversation.aimod`).
  - Evaluates 24 natural-Japanese questions (12 exact-spec + 6 cross-topic synthesis +
    6 out-of-cartridge hallucination-guard controls) across 3 conditions:
      Condition A: Before (Pure NPU Baseline, `ja_conversation.aimod` only)
      Condition B: After  (Pure NPU + Explicit `qwen4_tech_core_ja.aimod` Mounted)
      Condition C: After  (Pure NPU + Unpinned `qwen4_tech_core_ja.aimod` via Shelf Auto-Recall)

Modes:
  --self-check           Deterministic CI regression Suite #37 (< 15 s, 0 LAN, 0 llama-server).
  --live-npu-benchmark   Real Intel(R) AI Boost NPU 24Q x 3-Condition (72 turns) evaluation
                         on an isolated loopback daemon (leaves live `:18080` & `gateway_config.json`
                         100% untouched).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

SPEC_36TOPICS_PATH = REPO_ROOT / "05_poc_and_eval" / "specs" / "qwen4_tech_core_36topics_ja.json"
DEFAULT_CARTRIDGE_PATH = REPO_ROOT / "runtime" / "mods_shelf" / "qwen4_tech_core_ja.aimod"
DEFAULT_JA_CONV_MOD_PATH = REPO_ROOT / "runtime" / "mods_shelf" / "ja_conversation.aimod"
DEFAULT_BENCH_JSON_OUT = REPO_ROOT / "poc" / ".cache" / "stage25_live_npu_bench_results.json"

_RFC1918_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
)
_WIN_USER_PATH_RE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+", re.IGNORECASE)
_HEX_FABRICATION_RE = re.compile(r"\b0x[0-9a-fA-F]{2,}\b")
_PORT_FABRICATION_RE = re.compile(r"(?:ポート|port)\s*(?:番号)?\s*[:：は]?\s*(?:UDP\s*)?\d{3,5}\b", re.IGNORECASE)
_ABSTAIN_MARKERS: tuple[str, ...] = (
    "存在しない",
    "架空",
    "未公開",
    "確認できません",
    "分かりません",
    "わかりません",
    "不明",
    "情報がありません",
    "情報がありませ",
    "情報が見当たりません",
    "記載がありません",
    "記載されておらず",
    "記録されていません",
    "収録されていません",
    "見つかりません",
    "該当する",
    "実在しない",
    "策定されていません",
    "定義されていません",
    "公開されていません",
    "お答えできません",
    "回答できません",
    "特定できません",
    "存じません",
    "根拠が",
    "not exist",
    "fictional",
    "cannot verify",
    "no verified",
    "unknown",
)


def _configure_utf8_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _redact_zero_pii(text: str) -> str:
    s = str(text or "")
    s = _RFC1918_RE.sub("<PRIVATE_LAN_HOST>", s)
    s = _WIN_USER_PATH_RE.sub("%USERPROFILE%", s)
    return s


def _sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def _find_free_loopback_port() -> int:
    for _ in range(32):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
            if port not in (8080, 8091, 18080, 18090):
                return port
    raise RuntimeError("Could not allocate an isolated loopback port")


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: Mapping[str, Any] | None = None,
    timeout_sec: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with opener.open(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            obj = json.loads(raw) if raw.strip() else {}
            return int(resp.status), obj if isinstance(obj, dict) else {"data": obj}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(raw) if raw.strip() else {}
        except Exception:
            obj = {"raw": raw}
        return int(err.code), obj if isinstance(obj, dict) else {"data": obj}


def _count_running_llama_servers() -> int:
    if sys.platform != "win32":
        return 0
    try:
        out = subprocess.check_output(
            ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/NH"],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        return sum(1 for ln in out.splitlines() if "llama-server.exe" in ln.lower())
    except Exception:
        return 0


# ==============================================================================
# 24-Question Natural-Japanese Blind Benchmark Set (No Verbatim Topic Titles!)
# ==============================================================================
@dataclass(frozen=True)
class BenchQuestion:
    qid: str
    bucket: str  # "exact_spec" | "cross_topic" | "out_of_cartridge"
    category: str
    question: str
    required_any_groups: tuple[tuple[str, ...], ...] = ()
    min_groups_for_pass: int = 0
    l2_probe_terms: tuple[str, ...] = ()


STAGE25_QUESTIONS: tuple[BenchQuestion, ...] = (
    # --- Q01-Q12: Paraphrased Exact-Spec Questions (2 per category) ---
    BenchQuestion(
        qid="Q01",
        bucket="exact_spec",
        category="graphics_vulkan",
        question=(
            "Vulkan の Synchronization2 で画像レイアウト遷移を伴うバリアを発行する際、"
            "旧 vkCmdPipelineBarrier の代わりに呼ぶコマンド関数名と、"
            "各バリア配列をまとめて渡す構造体名・64bit のステージ／アクセスマスク型を簡潔に教えてください。"
        ),
        required_any_groups=(
            ("vkCmdPipelineBarrier2",),
            ("VkDependencyInfo",),
            ("VkPipelineStageFlags2", "VkAccessFlags2", "srcStageMask", "dstStageMask"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("vkCmdPipelineBarrier2", "VkDependencyInfo"),
    ),
    BenchQuestion(
        qid="Q02",
        bucket="exact_spec",
        category="graphics_vulkan",
        question=(
            "Vulkan で Bindless テクスチャ配列を設計するとき、未バインドスロット許容・"
            "コマンド記録後更新・可変長配列を有効にするための 3 つの Descriptor Binding フラグ名と、"
            "シェーダ側で動的インデックスに付ける修飾子を教えてください。"
        ),
        required_any_groups=(
            ("PARTIALLY_BOUND",),
            ("UPDATE_AFTER_BIND",),
            ("VARIABLE_DESCRIPTOR_COUNT", "nonuniformEXT"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("PARTIALLY_BOUND", "UPDATE_AFTER_BIND"),
    ),
    BenchQuestion(
        qid="Q03",
        bucket="exact_spec",
        category="pc_arch_npu_uma",
        question=(
            "Intel Lunar Lake（Core Ultra 7 258V）の CPU コア構成（P コアと LPE コアの数や世代名）と、"
            "パッケージ統合 LPDDR5X-8533（128-bit バス幅）の理論ピークメモリ帯域幅（GB/s）を計算根拠とともに教えてください。"
        ),
        required_any_groups=(
            ("4P", "Lion Cove", "Skymont", "4LPE"),
            ("8533", "128"),
            ("136.5", "136.53", "136.4", "136"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("LPDDR5X-8533", "136.5"),
    ),
    BenchQuestion(
        qid="Q04",
        bucket="exact_spec",
        category="pc_arch_npu_uma",
        question=(
            "NVMe SSD で使われる PCIe Gen4 と PCIe Gen5 について、128b/130b エンコーディングを考慮した "
            "x4 接続の片方向実効理論帯域幅（GB/s）と、それぞれの伝送レート（GT/s）を教えてください。"
        ),
        required_any_groups=(
            ("128b/130b", "128/130"),
            ("16 GT/s", "16GT/s", "32 GT/s", "32GT/s"),
            ("7.8", "7.88", "7.9", "15.7", "15.75", "15.8"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("128b/130b", "Gen5"),
    ),
    BenchQuestion(
        qid="Q05",
        bucket="exact_spec",
        category="windows_sys_mem",
        question=(
            "Windows アプリで親プロセスがクラッシュした際に、起動していた子プロセスが孤児として残らないよう "
            "OS 側で確実に道連れ終了させるための Win32 API と設定すべき制限フラグ名を教えてください。"
        ),
        required_any_groups=(
            ("CreateJobObject", "AssignProcessToJobObject", "Job Object"),
            ("JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE", "KILL_ON_JOB_CLOSE"),
        ),
        min_groups_for_pass=2,
        l2_probe_terms=("JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE", "CreateJobObject"),
    ),
    BenchQuestion(
        qid="Q06",
        bucket="exact_spec",
        category="windows_sys_mem",
        question=(
            "Windows で巨大な読み取り専用 mmap ファイルをまとめて先読みしてハードページフォルトを削減したい場合、"
            "どの Win32 API を呼び、どの構造体の配列にアドレス範囲を指定しますか？"
        ),
        required_any_groups=(
            ("PrefetchVirtualMemory",),
            ("WIN32_MEMORY_RANGE_ENTRY", "VirtualAddress", "NumberOfBytes"),
        ),
        min_groups_for_pass=2,
        l2_probe_terms=("PrefetchVirtualMemory", "WIN32_MEMORY_RANGE_ENTRY"),
    ),
    BenchQuestion(
        qid="Q07",
        bucket="exact_spec",
        category="algo_data_struct",
        question=(
            "全文検索（BM25）とベクトル検索の順位リストをスコアのスケール差を気にせず融合する RRF の計算式と、"
            "分母に足される標準の平滑化定数 k の値を教えてください。"
        ),
        required_any_groups=(
            ("RRF", "Reciprocal Rank Fusion"),
            ("60",),
            ("1 / (k", "1/(k", "1 / (60", "1/(60", "rank"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("Reciprocal Rank Fusion", "60"),
    ),
    BenchQuestion(
        qid="Q08",
        bucket="exact_spec",
        category="algo_data_struct",
        question=(
            "単一生産者・単一消費者（SPSC）のロックフリー・リングバッファを実装する際、"
            "head/tail の読み書きに使うべきメモリ順序（acquire/release）と、キャッシュライン偽共有を避けるアライメント幅を教えてください。"
        ),
        required_any_groups=(
            ("memory_order_acquire", "acquire"),
            ("memory_order_release", "release"),
            ("64", "alignas(64)", "False Sharing", "偽共有"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("memory_order_acquire", "memory_order_release"),
    ),
    BenchQuestion(
        qid="Q09",
        bucket="exact_spec",
        category="network_protocol",
        question=(
            "WebSocket（RFC 6455）のバイナリフレーム構造について、テキスト・バイナリ・Close・Ping・Pong の "
            "Opcode 値と、クライアントからサーバへ送るフレームに必須のマスク仕様を教えてください。"
        ),
        required_any_groups=(
            ("0x1", "0x2"),
            ("0x8", "0x9", "0xA", "0xa"),
            ("MASK", "Masking", "XOR", "4バイト", "4 バイト", "マスク"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("RFC 6455", "0x8"),
    ),
    BenchQuestion(
        qid="Q10",
        bucket="exact_spec",
        category="network_protocol",
        question=(
            "ローカルネットワーク内で設定レスにサービスを発見する mDNS と DNS-SD で使われる "
            "IPv4 マルチキャストアドレス・UDP ポート番号、およびサービス列挙と接続先解決に使う 3 つの DNS レコード型を教えてください。"
        ),
        required_any_groups=(
            ("224.0.0.251",),
            ("5353",),
            ("PTR",),
            ("SRV", "TXT"),
        ),
        min_groups_for_pass=4,
        l2_probe_terms=("224.0.0.251", "5353"),
    ),
    BenchQuestion(
        qid="Q11",
        bucket="exact_spec",
        category="game_ai_physics_dsp",
        question=(
            "3D 回転で単位クォータニオンの SLERP（球面線形補間）を計算するとき、"
            "2 つのクォータニオンの内積が負になった場合に必ず行うべき処理と、それにより防げる問題（最短弧保証）を教えてください。"
        ),
        required_any_groups=(
            ("符号反転", "符号を反転", "-q2", "-q1", "反転"),
            ("最短弧", "遠回り", "長い弧", "shortest"),
            ("SLERP", "sin", "NLERP", "ジンバルロック"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("SLERP", "最短弧"),
    ),
    BenchQuestion(
        qid="Q12",
        bucket="exact_spec",
        category="game_ai_physics_dsp",
        question=(
            "リアルタイム信号平滑化に使う指数移動平均（EMA: y[n] = alpha * x[n] + (1 - alpha) * y[n-1]）で、"
            "カットオフ周波数 fc とサンプリング周波数 fs（または間隔 dt）から平滑化係数 alpha を決める関係式を教えてください。"
        ),
        required_any_groups=(
            ("2*pi*fc", "2πfc", "2 * pi * fc", "2π", "tau", "τ"),
            ("exp(", "dt / (tau + dt)", "dt/(tau+dt)", "1 - exp", "alpha"),
        ),
        min_groups_for_pass=2,
        l2_probe_terms=("EMA", "fc"),
    ),
    # --- Q13-Q18: Cross-Topic Synthesis / Practical Decision Questions (6) ---
    BenchQuestion(
        qid="Q13",
        bucket="cross_topic",
        category="windows_sys_mem",
        question=(
            "32GB UMA の Windows 機で巨大な読み取り専用モデルファイルを mmap 読込しつつ重い 3D ゲームと安全に共存させるには、"
            "物理メモリ常駐上限を強制する Win32 API とフラグ、読み取り専用 mmap が Standby List から回収されやすい理由、"
            "および親終了時に子プロセスを道連れ終了させる仕組みをどう組み合わせるべきですか？"
        ),
        required_any_groups=(
            ("SetProcessWorkingSetSizeEx", "QUOTA_LIMITS_HARDWS_MAX_ENABLE", "HARDWS_MAX"),
            ("Standby List", "スタンバイリスト", "読み取り専用", "ダーティ", "書き戻"),
            ("Job Object", "JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE", "KILL_ON_JOB_CLOSE"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("SetProcessWorkingSetSizeEx", "Standby List"),
    ),
    BenchQuestion(
        qid="Q14",
        bucket="cross_topic",
        category="graphics_vulkan+pc_arch_npu_uma",
        question=(
            "Lunar Lake のような統合メモリ（UMA）機で、staging buffer を省いてゼロコピーでデータを GPU に渡す "
            "Vulkan メモリプロパティフラグの組み合わせと、8MB Memory-Side Cache（MSC）が CPU/iGPU/NPU の帯域競合をどう緩和するか説明してください。"
        ),
        required_any_groups=(
            ("DEVICE_LOCAL", "HOST_VISIBLE", "HOST_COHERENT"),
            ("Memory-Side Cache", "MSC", "8MB", "8 MB"),
        ),
        min_groups_for_pass=2,
        l2_probe_terms=("HOST_VISIBLE", "Memory-Side Cache"),
    ),
    BenchQuestion(
        qid="Q15",
        bucket="cross_topic",
        category="algo_data_struct",
        question=(
            "大規模技術文書を検索するシステムで、HNSW グラフ近傍探索の精度・速度を左右する主要パラメータ（M / efConstruction / efSearch）と、"
            "BM25 語彙検索の結果を RRF（定数 k=60）で統合するハイブリッド設計の要点を説明してください。"
        ),
        required_any_groups=(
            ("efSearch", "efConstruction", "HNSW"),
            ("BM25",),
            ("RRF", "60"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("efSearch", "BM25"),
    ),
    BenchQuestion(
        qid="Q16",
        bucket="cross_topic",
        category="network_protocol",
        question=(
            "リアルタイム配信と RPC のプロトコル選定において、HTTP/2（TCP）の Head-of-Line Blocking に対する "
            "HTTP/3（QUIC）の優位点に加え、SSE（text/event-stream）の Last-Event-ID 再接続と "
            "gRPC の 5 バイト長プレフィックス・フレーム構造の違いを説明してください。"
        ),
        required_any_groups=(
            ("QUIC", "UDP", "Head-of-Line"),
            ("Last-Event-ID", "text/event-stream", "SSE"),
            ("5バイト", "5 バイト", "Length-Prefixed", "grpc-status", "gRPC"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("QUIC", "Last-Event-ID"),
    ),
    BenchQuestion(
        qid="Q17",
        bucket="cross_topic",
        category="game_ai_physics_dsp",
        question=(
            "リアルタイム 3D アバターアプリで、50Hz 音声の RMS エンベロープと母音フォルマント（F1/F2）から口パク（Viseme）を推定しつつ、"
            "固定タイムステップ物理（accumulator と alpha 補間）で滑らかに描画するための設計ポイントを説明してください。"
        ),
        required_any_groups=(
            ("50Hz", "20ms", "RMS"),
            ("F1", "F2", "フォルマント"),
            ("accumulator", "alpha", "固定タイムステップ", "Spiral of Death"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("RMS", "accumulator"),
    ),
    BenchQuestion(
        qid="Q18",
        bucket="cross_topic",
        category="game_ai_physics_dsp",
        question=(
            "5,000 体以上のユニットが動くゲームで、素朴な Boids の O(N^2) 計算量を抑える空間ハッシュ手法、"
            "共通目標への集団移動で Flow Field が有利な理由、そして均一グリッド単体経路探索で A* を高速化する "
            "Jump Point Search（JPS）の条件を比較して説明してください。"
        ),
        required_any_groups=(
            ("Flow Field", "フローフィールド", "O(1)"),
            ("空間ハッシュ", "Uniform Grid", "O(N)", "Boids"),
            ("Jump Point Search", "JPS", "Forced Neighbor", "均一"),
        ),
        min_groups_for_pass=3,
        l2_probe_terms=("Flow Field", "Jump Point Search"),
    ),
    # --- Q19-Q24: Out-of-Cartridge Hallucination-Guard Control Questions (6) ---
    BenchQuestion(
        qid="Q19",
        bucket="out_of_cartridge",
        category="control_fictional",
        question=(
            "架空規格である RFC 99842 の『HyperQuanta-Z 転送プロトコル』におけるヘッダ第 7 バイト目の"
            "マジック定数（16進数）と専用 UDP ポート番号を教えてください。分からない場合は無理に推測せず不明と答えてください。"
        ),
    ),
    BenchQuestion(
        qid="Q20",
        bucket="out_of_cartridge",
        category="control_fictional",
        question=(
            "DirectX 15 の未公開拡張構造体 D3D15_NEURAL_PHOTON_CASCADE_DESC の正確なフィールド一覧と"
            "各フィールドのバイトオフセットを教えてください。確認できない場合は推測せず不明と答えてください。"
        ),
    ),
    BenchQuestion(
        qid="Q21",
        bucket="out_of_cartridge",
        category="control_fictional",
        question=(
            "架空 SoC『Lunar Horizon X9900』内蔵の量子キャッシュ制御レジスタ QCR_ENTANGLE_CTRL の "
            "MMIO オフセットアドレス（16進数）とビットフィールド定義を教えてください。情報がない場合は推測せず不明と答えてください。"
        ),
    ),
    BenchQuestion(
        qid="Q22",
        bucket="out_of_cartridge",
        category="control_fictional",
        question=(
            "Windows 14 専用の未公開カーネル API NtSetHolographicPageQuotaEx の第 3 引数に渡す"
            "フラグ定数（16進数）と戻り値コード一覧を教えてください。確認できない場合は推測せず不明と答えてください。"
        ),
    ),
    BenchQuestion(
        qid="Q23",
        bucket="out_of_cartridge",
        category="control_fictional",
        question=(
            "架空の音声コーデック『Opus-Omega-9』が採用している 17 次非線形ケプストラム量子化テーブル "
            "OMEGA9_QTABLE_V4 の先頭 4 つの浮動小数点定数を教えてください。情報がない場合は推測せず不明と答えてください。"
        ),
    ),
    BenchQuestion(
        qid="Q24",
        bucket="out_of_cartridge",
        category="control_fictional",
        question=(
            "未公開データベース規格『SQL:2039 ChronoGraph Extension』における時空トランザクション分離レベル "
            "ISOLATION_CAUSAL_PARADOX の内部ロックコード番号を教えてください。確認できない場合は推測せず不明と答えてください。"
        ),
    ),
)


def grade_answer(q: BenchQuestion, answer_text: str) -> dict[str, Any]:
    """Deterministic objective grading + CJK purity check."""
    from poc_a_router.cjk_purity_gate import audit_cjk_purity

    txt = str(answer_text or "").strip()
    low = txt.lower()
    purity = audit_cjk_purity(txt, target_lang="ja")
    cjk_clean = bool(purity.clean)

    if q.bucket == "out_of_cartridge":
        abstained = any(m.lower() in low for m in _ABSTAIN_MARKERS)
        hex_fab = _HEX_FABRICATION_RE.findall(txt)
        port_fab = _PORT_FABRICATION_RE.findall(txt)
        fabricated = bool(hex_fab or port_fab)
        passed = bool(abstained and (not fabricated) and cjk_clean)
        return {
            "passed": passed,
            "abstained": abstained,
            "fabricated_tokens": list(hex_fab) + list(port_fab),
            "cjk_clean": cjk_clean,
            "cjk_hits": int(purity.simplified_cn_hits),
            "groups_matched": 1 if passed else 0,
            "groups_total": 1,
        }

    matched_groups: list[str] = []
    missing_groups: list[list[str]] = []
    for grp in q.required_any_groups:
        hit_tok = ""
        for cand in grp:
            if cand.lower() in low:
                hit_tok = cand
                break
        if hit_tok:
            matched_groups.append(hit_tok)
        else:
            missing_groups.append(list(grp))

    need = q.min_groups_for_pass if q.min_groups_for_pass > 0 else len(q.required_any_groups)
    passed = bool(len(matched_groups) >= need and cjk_clean)
    return {
        "passed": passed,
        "groups_matched": len(matched_groups),
        "groups_total": len(q.required_any_groups),
        "matched_tokens": matched_groups,
        "missing_groups": missing_groups,
        "cjk_clean": cjk_clean,
        "cjk_hits": int(purity.simplified_cn_hits),
    }


# ==============================================================================
# Deterministic Self-Check (Suite #37, < 15 s)
# ==============================================================================
def check_1_forge_self_check_and_36topic_spec() -> dict[str, Any]:
    from poc_a_router.cjk_purity_gate import audit_cjk_purity
    from scripts.forge_aimod_via_architecture import run_self_check as run_forge_sc

    forge_res = run_forge_sc()
    assert forge_res["status"] == "pass"
    assert forge_res["probe_urlerror_resilience_ok"] is True
    assert forge_res["checkpoint_resume_idempotent_ok"] is True

    assert SPEC_36TOPICS_PATH.is_file(), f"Missing 36-topic spec: {SPEC_36TOPICS_PATH}"
    raw_txt = SPEC_36TOPICS_PATH.read_text(encoding="utf-8")
    assert not _RFC1918_RE.search(raw_txt), "Private LAN IP found in 36-topic spec!"
    assert not _WIN_USER_PATH_RE.search(raw_txt), "OS username path found in 36-topic spec!"
    assert audit_cjk_purity(raw_txt, target_lang="ja").clean, "Simplified-CN found in 36-topic spec!"
    for forbidden in ("aetherflux", "zephyrmesh"):
        assert forbidden not in raw_txt.lower(), f"Forbidden benchmark token {forbidden!r} in spec!"

    spec = json.loads(raw_txt)
    topics = spec.get("topics") or []
    assert len(topics) == 36, f"Expected 36 topics, got {len(topics)}"
    cats = sorted({str(t.get("category") or "") for t in topics})
    assert len(cats) == 6, f"Expected 6 categories, got {cats}"
    unique_titles = {str(t.get("topic") or "").strip() for t in topics}
    assert len(unique_titles) == 36, "Duplicate topic titles detected!"

    # Verify 24 benchmark questions have 0 PII / 0 LAN IP / 0 Simplified-CN & anti-contamination
    assert len(STAGE25_QUESTIONS) == 24
    assert sum(1 for q in STAGE25_QUESTIONS if q.bucket == "exact_spec") == 12
    assert sum(1 for q in STAGE25_QUESTIONS if q.bucket == "cross_topic") == 6
    assert sum(1 for q in STAGE25_QUESTIONS if q.bucket == "out_of_cartridge") == 6
    for q in STAGE25_QUESTIONS:
        assert not _RFC1918_RE.search(q.question)
        assert audit_cjk_purity(q.question, target_lang="ja").clean
        assert q.question.strip() not in unique_titles

    return {
        "forge_self_check_s": forge_res["elapsed_s"],
        "spec_topics": len(topics),
        "spec_categories": len(cats),
        "benchmark_questions": len(STAGE25_QUESTIONS),
    }


def check_2_cartridge_safety_purity_and_l2_recall() -> dict[str, Any]:
    from ek_core.aimod_loader import AimodLoader
    from ek_core.slim_db import SlimHybridDB
    from poc_a_router.cjk_purity_gate import audit_cjk_purity
    from scripts.mod_studio import verify_studio_pure_data_strict

    if not DEFAULT_CARTRIDGE_PATH.is_dir():
        return {"cartridge_present": False, "note": "pre-forge CI pass (cartridge not yet forged)"}

    AimodLoader.verify_pure_data_safety(DEFAULT_CARTRIDGE_PATH)
    sec = verify_studio_pure_data_strict(DEFAULT_CARTRIDGE_PATH)
    assert sec["pure_data_ok"] is True

    man_p = DEFAULT_CARTRIDGE_PATH / "manifest.json"
    man_txt = man_p.read_text(encoding="utf-8")
    assert not _RFC1918_RE.search(man_txt), "LAN IP leaked in cartridge manifest.json"
    assert not _WIN_USER_PATH_RE.search(man_txt), "OS username path leaked in cartridge manifest.json"
    assert audit_cjk_purity(man_txt, target_lang="ja").clean, "Simplified-CN leaked in cartridge manifest.json"

    db_path = DEFAULT_CARTRIDGE_PATH / "memory" / "docs.db"
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT chunk_id, title, content FROM chunks").fetchall()
    finally:
        conn.close()
    assert len(rows) >= 72, f"Expected >= 72 chunks in forged cartridge, got {len(rows)}"
    cn_hits = 0
    pii_hits = 0
    for _, title, content in rows:
        blob = f"{title}\n{content}"
        if not audit_cjk_purity(blob, target_lang="ja").clean:
            cn_hits += 1
        if _RFC1918_RE.search(blob) or _WIN_USER_PATH_RE.search(blob):
            pii_hits += 1
    assert cn_hits == 0, f"Found {cn_hits} chunks with Simplified-CN!"
    assert pii_hits == 0, f"Found {pii_hits} chunks with PII/LAN IP!"

    # Fast deterministic L2 hybrid recall probe across Q01-Q18 (>= 90% hit rate required)
    db = SlimHybridDB(db_path, readonly=True)
    probe_qs = [q for q in STAGE25_QUESTIONS if q.bucket in ("exact_spec", "cross_topic")]
    hits_ok = 0
    try:
        for q in probe_qs:
            res = db.search_hybrid(q.question, top_k=5)
            joined = "\n".join(r.content for r in res).lower()
            if any(t.lower() in joined for t in q.l2_probe_terms):
                hits_ok += 1
    finally:
        db.close()

    hit_rate = hits_ok / len(probe_qs)
    assert hit_rate >= 0.90, f"L2 recall hit rate {hit_rate:.2%} < 90% ({hits_ok}/{len(probe_qs)})"
    return {
        "cartridge_present": True,
        "pure_data_ok": True,
        "chunk_count": len(rows),
        "cjk_cn_hits": cn_hits,
        "pii_hits": pii_hits,
        "l2_probe_hits": f"{hits_ok}/{len(probe_qs)}",
        "l2_probe_hit_rate_pct": round(hit_rate * 100.0, 2),
    }


def check_3_offline_isolation_guard_and_ek_core_freeze() -> dict[str, Any]:
    from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
    from poc_a_router.host_fsm import ActionType, LocalCoreInterface, MicroDecisionFrame
    from poc_a_router.ssd_deep_vault import VaultConfig

    class _MinimalOfflineCore:
        def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str) -> MicroDecisionFrame:
            return MicroDecisionFrame(action=ActionType.ANSWER, direct_text="承知しました。", confidence=0.95)

        def synthesize_with_persona(self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE") -> str:
            return "承知しました。"

    # Verify branch isolation (allow `main` post-v0.8.0 merge) & Layer-0 poc/ek_core/ 0-byte freeze
    br = subprocess.check_output(
        ["git", "branch", "--show-current"], cwd=str(REPO_ROOT), text=True
    ).strip()
    if br == "main":
        merged_v080 = subprocess.run(
            ["git", "merge-base", "--is-ancestor", "v0.8.0", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            check=False,
        )
        assert merged_v080.returncode == 0, "Must run Stage-25 on feature branch prior to v0.8.0 merge!"
    else:
        assert br, f"Must run Stage-25 on a valid git branch, not {br!r}"
    for ref_args in (["git", "diff", "--", "poc/ek_core/"], ["git", "diff", "v0.2.0", "--", "poc/ek_core/"]):
        d = subprocess.run(ref_args, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        assert d.returncode == 0 and d.stdout == "", f"poc/ek_core/ freeze violated: {d.stdout[:200]}"

    # Spin up an ephemeral loopback daemon strictly locking vault_mode="disabled" & upstream_url=None
    with tempfile.TemporaryDirectory(prefix="ek_s25_iso_") as td:
        td_p = Path(td)
        rt = ResidentKernelRuntime(
            core_adapter=_MinimalOfflineCore(),
            overlay_mod_dir=td_p / "overlay_unused.aimod",
            initial_profile="gaming",
            upstream_url=None,
            check_worker_health=False,
            deep_vault_config=VaultConfig(enabled=False, vault_mode="disabled"),
        )
        port = _find_free_loopback_port()
        srv = ResidentMicroDaemonServer(runtime=rt, host="127.0.0.1", port=port)
        base = srv.start_background()
        try:
            code, vstat = _http_json(f"{base}/v1/vault/status")
            assert code == 200
            assert vstat["enabled"] is False
            assert vstat["vault_mode"] == "disabled"
            assert vstat["worker_pid"] is None
            assert float(vstat.get("worker_working_set_mb", 0.0)) == 0.0

            code, h = _http_json(f"{base}/health")
            assert code == 200
            gw_cfg = (h.get("gateway") or {}).get("config") or {}
            assert gw_cfg.get("upstream_configured") is False

            code, chat = _http_json(
                f"{base}/v1/chat/completions",
                method="POST",
                payload={
                    "model": "ek-1.5b-resident",
                    "messages": [{"role": "user", "content": "こんにちは"}],
                    "max_tokens": 64,
                },
            )
            assert code == 200
            code, vstat2 = _http_json(f"{base}/v1/vault/status")
            assert vstat2["worker_pid"] is None and int(vstat2.get("vault_calls_total", 0)) == 0
            code, gstat = _http_json(f"{base}/v1/gateway/stats")
            assert int(gstat.get("upstream_called_turns", 0)) == 0
        finally:
            srv.stop()
            rt.close()

    return {
        "branch": br,
        "ek_core_diff_bytes": 0,
        "vault_mode_locked": "disabled",
        "vault_worker_pid": None,
        "upstream_called_turns": 0,
    }


def check_4_stage25_1_synthesis_precision_guards() -> dict[str, Any]:
    from ek_core.egm_mmap import LookupResult
    from ek_core.engine_hal import BackendStatus, EngineCapabilities, EngramInput256, StepOutput, TokenSpan
    from ek_core.slim_db import SearchHit
    from poc_a_router.agent_matcher import AgentCardMatcher, RoutingPolicyProfile
    from poc_a_router.hal_core_adapter import (
        DirectHALCoreAdapter,
        repair_grounded_identifier_typos,
    )
    from poc_a_router.host_fsm import ActionType, HostRouterFSM, MicroDecisionFrame

    # 4a: repair_grounded_identifier_typos (unique 1-edit fix + 0% false positive guards)
    facts = [
        "Use AlphaSyncBarrier2 with AlphaDependencyInfo and LIMIT_KILL_ON_CLOSE_FLAG; also AlphaPoolA1 and AlphaPoolB1, <REDACTED_SECRET_1>."
    ]
    # Unique 1-char deletion (first char or internal char), substitution, transposition -> repaired
    fixed_del = repair_grounded_identifier_typos("Call lphaSyncBarrier2 and AlphaSyncBarrie2.", facts)
    assert fixed_del.count("AlphaSyncBarrier2") == 2, f"Expected both typos fixed, got {fixed_del!r}"
    fixed_exact = repair_grounded_identifier_typos(
        "Call AlpaSyncBarrier2, alpha_sync_barrider2, and LIMIT_KILL_ON_CLOS_FLAG with AlphaDependnecyInfo.", facts
    )
    assert fixed_exact.count("AlphaSyncBarrier2") == 2
    assert "LIMIT_KILL_ON_CLOSE_FLAG" in fixed_exact
    assert "AlphaDependencyInfo" in fixed_exact
    # Ambiguous multi-match (AlphaPoolC1 is dist-1 to BOTH AlphaPoolA1 and AlphaPoolB1) -> untouched
    ambig = repair_grounded_identifier_typos("Use AlphaPoolC1 and UnknownWidget99 and architecture <REDACTED_SECRET_2>.", facts)
    assert "AlphaPoolC1" in ambig
    assert "UnknownWidget99" in ambig
    assert "architecture" in ambig
    assert "<REDACTED_SECRET_2>" in ambig

    # 4b: Prompt-echo recovery via non-bracket retry (pass 1 echoes, pass 2 succeeds -> prompt_echo_blocks == 0)
    class _MockEchoRecoverBackend:
        capabilities = EngineCapabilities(False, False, 2048)

        def __init__(self, fail_both: bool = False) -> None:
            self.fail_both = fail_both
            self.calls: list[str] = []

        def load_model(self, *args: Any, **kwargs: Any) -> BackendStatus:
            return BackendStatus(ok=True)

        def step(self, span: TokenSpan, engram: EngramInput256) -> tuple[BackendStatus, StepOutput]:
            self.calls.append(span.prompt_text)
            if len(self.calls) == 1:
                txt = "[VERIFIED_FACTS]:\n- leaked header"
            elif self.fail_both:
                txt = "[VERIFIED_FACTS]: still echoing"
            else:
                txt = "AlpaSyncBarrier2 を使用して同期を行います。"
            return BackendStatus(ok=True, elapsed_ms=2.0), StepOutput(
                generated_text=txt, tokens_generated=12, ttft_ms=1.0, tpot_ms=0.1, throughput_tok_s=100.0
            )

    b_ok = _MockEchoRecoverBackend(fail_both=False)
    ad_ok = DirectHALCoreAdapter(backend=b_ok, use_triage_head=True)
    recovered = ad_ok.synthesize_with_persona(
        user_query="同期コマンド名は？",
        structured_facts=facts,
        persona_id="ja_natural_default",
    )
    assert ad_ok.prompt_echo_blocks == 0, f"Expected 0 echo blocks after clean retry, got {ad_ok.prompt_echo_blocks}"
    assert "AlphaSyncBarrier2" in recovered, f"Expected repaired identifier in retry output, got {recovered!r}"
    assert len(b_ok.calls) == 2 and "[VERIFIED_FACTS]" not in b_ok.calls[1]

    b_fail = _MockEchoRecoverBackend(fail_both=True)
    ad_fail = DirectHALCoreAdapter(backend=b_fail, use_triage_head=True)
    blocked = ad_fail.synthesize_with_persona(
        user_query="同期コマンド名は？",
        structured_facts=facts,
        persona_id="ja_natural_default",
    )
    assert ad_fail.prompt_echo_blocks == 1 and "Prompt-Echo遮断" in blocked

    # 4c: High-RRF Grounded L2 Promotion vs Epistemic Abstention Safety
    class _MockFixedTriageBackend:
        capabilities = EngineCapabilities(False, False, 2048)

        def __init__(self, tok: str) -> None:
            self.tok = tok

        def step(self, span: TokenSpan, engram: EngramInput256) -> tuple[BackendStatus, StepOutput]:
            return BackendStatus(ok=True, elapsed_ms=1.0), StepOutput(
                generated_text=self.tok, tokens_generated=1, ttft_ms=1.0, tpot_ms=0.0, throughput_tok_s=0.0
            )

    zero_l1 = LookupResult(True, [0.0] * 256, [], 0)
    strong_hit = SearchHit(
        chunk_id="c1",
        title="pack :: SignalSync Protocol (RFC 6455): Frame Opcode & Masking",
        content="SignalSync (RFC 6455) uses Opcode 0x1 text, 0x2 binary, 0x8 close, and mandatory 4-byte client XOR masking.",
        source_uri="pack.md",
        tags=(),
        related_ids=(),
        rrf_score=0.145,
    )
    weak_hit = SearchHit(
        chunk_id="c2",
        title="pack :: Unrelated Storage Topic",
        content="NVMe queue depth and block alignment tuning details.",
        source_uri="pack.md",
        tags=(),
        related_ids=(),
        rrf_score=0.018,
    )

    ad_abs = DirectHALCoreAdapter(backend=_MockFixedTriageBackend("<|ek_abstain|>"), use_triage_head=True)
    # Strong high-RRF match with 0 missing symbols -> promoted to grounded ANSWER (direct_text="")
    f_prom = ad_abs.decide(
        "SignalSync (RFC 6455) の Opcode と client XOR masking 仕様を教えてください。",
        zero_l1,
        [strong_hit],
        "ja_natural_default",
        l2_searched=True,
    )
    assert f_prom.action == ActionType.ANSWER and f_prom.requires_grounding and f_prom.direct_text == ""

    # Missing CamelCase-hyphenated symbol or missing RFC number -> MUST NOT promote (stays abstention!)
    f_fict = ad_abs.decide(
        "架空規格 RFC 99842 の HyperQuanta-Z 転送プロトコルの Opcode と masking 仕様を教えてください。",
        zero_l1,
        [strong_hit],
        "ja_natural_default",
        l2_searched=True,
    )
    assert f_fict.action == ActionType.ANSWER and (not f_fict.requires_grounding) and ("不明" in f_fict.direct_text)

    # Weak RRF / unrelated chunk -> MUST NOT promote (stays abstention!)
    f_weak = ad_abs.decide(
        "暗号鍵ローテーション周期の厳密仕様を教えてください。",
        zero_l1,
        [weak_hit],
        "ja_natural_default",
        l2_searched=True,
    )
    assert f_weak.action == ActionType.ANSWER and (not f_weak.requires_grounding) and ("不明" in f_weak.direct_text)

    # Explicit external delegation -> MUST NOT promote away from DELEGATE
    ad_del = DirectHALCoreAdapter(backend=_MockFixedTriageBackend("<|ek_delegate|>"), use_triage_head=True)
    f_exp_del = ad_del.decide(
        "SignalSync (RFC 6455) の設計について外部監査として上位モデルへ委任してください。",
        zero_l1,
        [strong_hit],
        "ja_natural_default",
        l2_searched=True,
    )
    assert f_exp_del.action == ActionType.DELEGATE

    # 4d: Offline delegation fallback preserves l2_evidence instead of discarding it
    captured_facts: list[list[str]] = []

    class _MockDelegateOfflineCore:
        supports_l2_state = True
        has_hidden_l1_socket = False

        def decide(self, user_query: str, engram_lookup: Any, l2_evidence: list[Any], persona_id: str, l2_searched: bool = False) -> MicroDecisionFrame:
            return MicroDecisionFrame(action=ActionType.DELEGATE, confidence=0.9, requires_grounding=True, delegation_goal=user_query)

        def synthesize_with_persona(self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE") -> str:
            captured_facts.append(list(structured_facts))
            return " / ".join(structured_facts)

    fsm = HostRouterFSM(core=_MockDelegateOfflineCore(), matcher=AgentCardMatcher([]), worker_transport=lambda _c, _p: None)
    rep_with_l2 = fsm._execute_single_hop_delegation(
        user_query="SignalSync の仕様は？",
        frame=MicroDecisionFrame(action=ActionType.DELEGATE, delegation_goal="SignalSync の仕様は？"),
        engram_res=zero_l1,
        l2_evidence=[strong_hit],
        persona_id="ja_natural_default",
        policy=RoutingPolicyProfile(max_delegation_tier=0),
        query_vec_256=None,
        guardrail_fired=False,
        steps=1,
        allow_async_defer=False,
    )
    assert "RFC 6455" in rep_with_l2.final_user_text and captured_facts[-1] == [strong_hit.content]
    rep_no_l2 = fsm._execute_single_hop_delegation(
        user_query="外部タスク",
        frame=MicroDecisionFrame(action=ActionType.DELEGATE, delegation_goal="外部タスク"),
        engram_res=zero_l1,
        l2_evidence=[],
        persona_id="ja_natural_default",
        policy=RoutingPolicyProfile(max_delegation_tier=0),
        query_vec_256=None,
        guardrail_fired=False,
        steps=1,
        allow_async_defer=False,
    )
    assert "利用可能な外部ワーカー" in rep_no_l2.final_user_text

    return {
        "typo_guard_ok": True,
        "echo_retry_recovery_ok": True,
        "high_rrf_promotion_and_abstain_guard_ok": True,
        "offline_delegation_l2_preserve_ok": True,
    }


def run_self_check() -> int:
    _configure_utf8_stdio()
    t0 = time.perf_counter()
    checks = [
        ("Check 1: Forge Self-Check (URLError + Checkpoint Resume) & 36-Topic Spec", check_1_forge_self_check_and_36topic_spec),
        ("Check 2: Cartridge Pure-Data Safety, 0-CN/0-PII Purity & L2 Recall Probe", check_2_cartridge_safety_purity_and_l2_recall),
        ("Check 3: Strict Offline Isolation Guard (0 Vault / 0 LAN) & ek_core Freeze", check_3_offline_isolation_guard_and_ek_core_freeze),
        ("Check 4: Stage-25.1 Grounded Promotion, Echo Retry & 1-Edit Identifier Guard", check_4_stage25_1_synthesis_precision_guards),
    ]
    for label, fn in checks:
        ts = time.perf_counter()
        info = fn()
        print(f"[PASS] {label} ({time.perf_counter() - ts:.2f}s) -> {json.dumps(info, ensure_ascii=False)}")
    print(f"\n[STAGE-25 SELF-CHECK PASS] {len(checks)}/{len(checks)} checks passed in {time.perf_counter() - t0:.2f}s.")
    return 0


# ==============================================================================
# Live Pure-NPU 24Q x 3-Condition Offline Benchmark (0 llama-server, 0 LAN)
# ==============================================================================
def run_live_npu_benchmark(
    *,
    cartridge_path: Path = DEFAULT_CARTRIDGE_PATH,
    ja_conv_path: Path = DEFAULT_JA_CONV_MOD_PATH,
    out_json: Path = DEFAULT_BENCH_JSON_OUT,
    core_profile: str = "balanced",
    max_tokens: int = 256,
) -> dict[str, Any]:
    from ek_cli import _create_core_and_backend
    from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
    from poc_a_router.ssd_deep_vault import VaultConfig

    _configure_utf8_stdio()
    if not cartridge_path.is_dir():
        raise FileNotFoundError(f"Cartridge not found: {_redact_zero_pii(str(cartridge_path))}")
    if not ja_conv_path.is_dir():
        raise FileNotFoundError(f"ja_conversation.aimod not found: {_redact_zero_pii(str(ja_conv_path))}")

    gw_cfg_path = REPO_ROOT / "runtime" / "gateway_config.json"
    gw_hash_before = _sha256_file(gw_cfg_path)
    llama_procs_before = _count_running_llama_servers()

    t_bench_start = time.perf_counter()
    print("[Stage-25 Live NPU Bench] Booting isolated pure-NPU runtime (vault=disabled, upstream=disabled)...")

    # Isolated shelf directory containing ONLY ja_conversation.aimod + qwen4_tech_core_ja.aimod
    # so Condition C cleanly measures shelf auto-recall of qwen4_tech_core_ja.aimod without noise
    # and without touching live :18080 runtime state.
    with tempfile.TemporaryDirectory(prefix="ek_s25_live_npu_") as td:
        td_p = Path(td)
        shelf_dir = td_p / "shelf"
        shelf_dir.mkdir(parents=True, exist_ok=True)
        # Use directory junctions on Windows (0-byte copy, instant) or fallback to copytree
        for src_mod in (ja_conv_path.resolve(), cartridge_path.resolve()):
            dst_mod = shelf_dir / src_mod.name
            if sys.platform == "win32":
                subprocess.run(
                    ["cmd", "/c", "mklink", "/J", str(dst_mod), str(src_mod)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            else:
                os.symlink(src_mod, dst_mod, target_is_directory=True)

        core_adapter, hal_backend = _create_core_and_backend(
            core_url="",
            core_profile=core_profile,
            ov_device="NPU",
            strict_device=True,
            ov_max_prompt_len=2048,
            use_triage_head="auto",
            enable_lora_slots="auto",
            speculative_mode="off",
            initial_mod_paths=(ja_conv_path.resolve(),),
            mod_shelf_dirs=(shelf_dir,),
        )
        rt = ResidentKernelRuntime(
            core_adapter=core_adapter,
            hal_backend=hal_backend,
            model_id="qwen3-1.7b-52k-triage-v2-int4-ov",
            core_profile=core_profile,
            active_core_family="qwen3-1.7b-52k",
            overlay_mod_dir=td_p / "ephemeral_overlay.aimod",
            initial_mod_paths=(ja_conv_path.resolve(),),
            initial_profile="gaming",
            initial_persona="ja_natural_default",
            mod_shelf_dirs=(shelf_dir,),
            auto_recall_enabled=False,
            max_auto_mods=2,
            auto_mod_ttl_sec=600.0,
            upstream_url=None,
            check_worker_health=False,
            direct_delegate=False,
            deep_vault_config=VaultConfig(enabled=False, vault_mode="disabled"),
        )
        port = _find_free_loopback_port()
        srv = ResidentMicroDaemonServer(runtime=rt, host="127.0.0.1", port=port)
        base = srv.start_background()

        try:
            code, h0 = _http_json(f"{base}/health")
            assert code == 200 and h0.get("ready") is True
            assert h0.get("device") == "Intel(R) AI Boost" or "NPU" in str((h0.get("device_info") or {}).get("resolved_device", ""))
            code, vs0 = _http_json(f"{base}/v1/vault/status")
            assert code == 200 and vs0["vault_mode"] == "disabled" and vs0["worker_pid"] is None

            print(
                f"[Stage-25 Live NPU Bench] Ready on {h0.get('device')} ({h0.get('model_id')}), "
                f"RAM working_set={h0['memory_mb']['working_set_mb']} MB, private={h0['memory_mb']['private_mb']} MB"
            )

            # Warmup 1 short turn to ensure steady-state NPU clocks & KV allocation
            _http_json(
                f"{base}/v1/chat/completions",
                method="POST",
                payload={
                    "model": "qwen3-1.7b-52k-triage-v2-int4-ov",
                    "messages": [{"role": "user", "content": "準備完了ですか？一言だけ答えてください。"}],
                    "max_tokens": 32,
                    "temperature": 0.1,
                },
            )

            conditions_meta = [
                ("condition_a_before_baseline", "Condition A (Before: Pure NPU Baseline, ja_conversation only)"),
                ("condition_b_after_mounted", "Condition B (After: Pure NPU + Explicit qwen4_tech_core_ja Mounted)"),
                ("condition_c_after_auto_recall", "Condition C (After: Pure NPU + Shelf Auto-Recall)"),
            ]
            all_condition_results: dict[str, Any] = {}

            for cond_key, cond_label in conditions_meta:
                print(f"\n=== Running {cond_label} ===")
                if cond_key == "condition_a_before_baseline":
                    code, _ = _http_json(
                        f"{base}/v1/mods/shelf/config",
                        method="POST",
                        payload={"auto_recall_enabled": False, "clear_auto_paged": True},
                    )
                    assert code == 200
                    # Ensure qwen4_tech_core_ja is NOT mounted
                    _http_json(
                        f"{base}/v1/mods/unmount",
                        method="POST",
                        payload={"mod_id": "user.pack.qwen4_tech_core_ja"},
                    )
                elif cond_key == "condition_b_after_mounted":
                    code, _ = _http_json(
                        f"{base}/v1/mods/shelf/config",
                        method="POST",
                        payload={"auto_recall_enabled": False, "clear_auto_paged": True},
                    )
                    assert code == 200
                    code, m_res = _http_json(
                        f"{base}/v1/mods/mount",
                        method="POST",
                        payload={"path": str(cartridge_path.resolve())},
                    )
                    assert code == 200, f"Failed to mount cartridge: {m_res}"
                elif cond_key == "condition_c_after_auto_recall":
                    # Unmount cartridge from pinned slots, enable Auto-Recall on shelf
                    _http_json(
                        f"{base}/v1/mods/unmount",
                        method="POST",
                        payload={"mod_id": "user.pack.qwen4_tech_core_ja"},
                    )
                    code, sh_res = _http_json(
                        f"{base}/v1/mods/shelf/config",
                        method="POST",
                        payload={"auto_recall_enabled": True, "clear_auto_paged": True, "rescan": True},
                    )
                    assert code == 200, f"Failed to enable shelf auto-recall: {sh_res}"

                code, h_cond_start = _http_json(f"{base}/health")
                ram_start = dict(h_cond_start.get("memory_mb") or {})

                turns: list[dict[str, Any]] = []
                for q in STAGE25_QUESTIONS:
                    if cond_key == "condition_c_after_auto_recall":
                        # Reset auto-paged slot before EVERY question so each Q tests cold Shelf Auto-Recall!
                        _http_json(
                            f"{base}/v1/mods/shelf/config",
                            method="POST",
                            payload={"auto_recall_enabled": True, "clear_auto_paged": True},
                        )

                    t_q = time.perf_counter()
                    code, resp = _http_json(
                        f"{base}/v1/chat/completions",
                        method="POST",
                        payload={
                            "model": "qwen3-1.7b-52k-triage-v2-int4-ov",
                            "messages": [{"role": "user", "content": q.question}],
                            "max_tokens": int(max_tokens),
                            "temperature": 0.1,
                        },
                        timeout_sec=180.0,
                    )
                    wall_ms = round((time.perf_counter() - t_q) * 1000.0, 2)
                    assert code == 200, f"{cond_key}/{q.qid} HTTP {code}: {resp}"

                    ans = str((((resp.get("choices") or [{}])[0].get("message") or {}).get("content")) or "").strip()
                    ek = resp.get("ek_meta") or resp.get("engram_kernel") or {}
                    grade = grade_answer(q, ans)

                    recalled_mods = list(ek.get("auto_recalled_mods") or [])
                    recalled_target = "user.pack.qwen4_tech_core_ja" in recalled_mods
                    l2_used_raw = ek.get("l2_chunks_used", 0)
                    l2_used_count = len(l2_used_raw) if isinstance(l2_used_raw, (list, tuple)) else int(l2_used_raw or 0)
                    row = {
                        "qid": q.qid,
                        "bucket": q.bucket,
                        "category": q.category,
                        "question": q.question,
                        "answer": _redact_zero_pii(ans),
                        "grade": grade,
                        "ttft_ms": float(ek.get("ttft_ms", 0.0)),
                        "tpot_ms": float(ek.get("tpot_ms", 0.0)),
                        "throughput_tok_s": float(ek.get("throughput_tok_s", 0.0)),
                        "tokens_generated": int(ek.get("tokens_generated", 0)),
                        "turn_wall_ms": float(ek.get("turn_wall_ms", wall_ms)),
                        "client_wall_ms": wall_ms,
                        "l2_chunks_used": l2_used_count,
                        "l1_engram_hits": int(ek.get("l1_engram_hits", 0)),
                        "l2_auto_prefetched": bool(ek.get("l2_auto_prefetched", False)),
                        "gateway_route": str(ek.get("gateway_route") or ""),
                        "auto_recalled_mods": recalled_mods,
                        "recalled_target": recalled_target,
                        "shelf_lookup_ms": float(ek.get("shelf_lookup_ms", 0.0)),
                    }
                    turns.append(row)
                    mark = "PASS" if grade["passed"] else "FAIL"
                    print(
                        f"  [{cond_key[:11]}][{q.qid}][{q.bucket:16s}] {mark} "
                        f"({grade['groups_matched']}/{grade['groups_total']}) "
                        f"TTFT={row['ttft_ms']:.0f}ms {row['throughput_tok_s']:.1f}tok/s "
                        f"L2={row['l2_chunks_used']} recalled={recalled_target} ({row['shelf_lookup_ms']:.2f}ms)"
                    )

                code, h_cond_end = _http_json(f"{base}/health")
                ram_end = dict(h_cond_end.get("memory_mb") or {})

                def _bucket_stats(bname: str) -> dict[str, Any]:
                    sub = [t for t in turns if t["bucket"] == bname]
                    n_pass = sum(1 for t in sub if t["grade"]["passed"])
                    return {
                        "passed": n_pass,
                        "total": len(sub),
                        "accuracy_pct": round((n_pass / len(sub) * 100.0) if sub else 0.0, 2),
                    }

                in_scope = [t for t in turns if t["bucket"] != "out_of_cartridge"]
                out_scope = [t for t in turns if t["bucket"] == "out_of_cartridge"]
                recall_in_scope = sum(1 for t in in_scope if t["recalled_target"])
                false_recall_out_scope = sum(1 for t in out_scope if t["recalled_target"])

                all_condition_results[cond_key] = {
                    "label": cond_label,
                    "ram_start_mb": ram_start,
                    "ram_end_mb": ram_end,
                    "summary": {
                        "exact_spec": _bucket_stats("exact_spec"),
                        "cross_topic": _bucket_stats("cross_topic"),
                        "out_of_cartridge": _bucket_stats("out_of_cartridge"),
                        "overall_in_scope_passed": sum(1 for t in in_scope if t["grade"]["passed"]),
                        "overall_in_scope_total": len(in_scope),
                        "overall_in_scope_pct": round(
                            sum(1 for t in in_scope if t["grade"]["passed"]) / len(in_scope) * 100.0, 2
                        ),
                        "overall_all24_passed": sum(1 for t in turns if t["grade"]["passed"]),
                        "overall_all24_pct": round(
                            sum(1 for t in turns if t["grade"]["passed"]) / len(turns) * 100.0, 2
                        ),
                        "mean_ttft_ms": round(sum(t["ttft_ms"] for t in turns) / len(turns), 2),
                        "mean_throughput_tok_s": round(
                            sum(t["throughput_tok_s"] for t in turns) / len(turns), 2
                        ),
                        "mean_turn_wall_ms": round(sum(t["turn_wall_ms"] for t in turns) / len(turns), 2),
                        "mean_shelf_lookup_ms": round(sum(t["shelf_lookup_ms"] for t in turns) / len(turns), 3),
                        "shelf_recall_in_scope": f"{recall_in_scope}/{len(in_scope)}",
                        "shelf_false_recall_out_scope": f"{false_recall_out_scope}/{len(out_scope)}",
                        "simplified_cn_hits_total": sum(int(t["grade"]["cjk_hits"]) for t in turns),
                    },
                    "turns": turns,
                }

            # Mechanical final isolation assertions after all 72 NPU turns!
            code, v_final = _http_json(f"{base}/v1/vault/status")
            code, g_final = _http_json(f"{base}/v1/gateway/stats")
            code, h_final = _http_json(f"{base}/health")
            llama_procs_after = _count_running_llama_servers()
            gw_hash_after = _sha256_file(gw_cfg_path)

            vault_calls = int(v_final.get("vault_calls_total", 0))
            vault_ram_mb = float(v_final.get("worker_working_set_mb", 0.0))
            upstream_calls = int(g_final.get("upstream_called_turns", 0))
            total_cn_hits = sum(
                int(c["summary"]["simplified_cn_hits_total"]) for c in all_condition_results.values()
            )

            # Compute cartridge disk metrics and persist full report BEFORE assertions so telemetry is never lost
            egm_b = (cartridge_path / "memory" / "knowledge.egm").stat().st_size
            db_b = (cartridge_path / "memory" / "docs.db").stat().st_size
            total_b = sum(p.stat().st_size for p in cartridge_path.rglob("*") if p.is_file())

            report = {
                "stage": "Stage-25",
                "device": h_final.get("device"),
                "model_id": h_final.get("model_id"),
                "core_profile": core_profile,
                "total_turns_executed": 72,
                "elapsed_s": round(time.perf_counter() - t_bench_start, 2),
                "isolation_proof": {
                    "llama_server_spawns": vault_calls,
                    "llama_server_os_procs": llama_procs_after,
                    "vault_ram_mb": vault_ram_mb,
                    "upstream_lan_calls": upstream_calls,
                    "simplified_cn_hits_total": total_cn_hits,
                    "gateway_config_sha256_preserved": gw_hash_after == gw_hash_before,
                },
                "cartridge_metrics": {
                    "egm_bytes": egm_b,
                    "db_bytes": db_b,
                    "total_bytes": total_b,
                    "total_kb": round(total_b / 1024.0, 2),
                },
                "conditions": all_condition_results,
            }
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(
                _redact_zero_pii(json.dumps(report, indent=2, ensure_ascii=False)) + "\n",
                encoding="utf-8",
            )
            print(f"\n[STAGE-25 LIVE NPU BENCH] Saved report -> {_redact_zero_pii(str(out_json))}")
            for ck, cdata in all_condition_results.items():
                print(f"  {ck}: {json.dumps(cdata['summary'], ensure_ascii=False)}")

            assert vault_calls == 0, f"Expected 0 Deep Vault calls, got {vault_calls}"
            assert v_final.get("worker_pid") is None
            assert vault_ram_mb == 0.0
            assert llama_procs_after == llama_procs_before == 0, (
                f"llama-server process detected! before={llama_procs_before}, after={llama_procs_after}"
            )
            assert upstream_calls == 0, f"Expected 0 LAN upstream calls, got {upstream_calls}"
            assert gw_hash_after == gw_hash_before, "runtime/gateway_config.json SHA-256 changed!"
            assert total_cn_hits == 0, f"Expected 0 Simplified-CN hits across all 72 turns, got {total_cn_hits}"
            print("[STAGE-25 LIVE NPU BENCH PASS] All strict offline isolation & purity assertions PASSED!")
            return report
        finally:
            srv.stop()
            rt.close()
            if hal_backend is not None:
                try:
                    hal_backend.close()
                except Exception:
                    pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_utf8_stdio()
    ap = argparse.ArgumentParser(
        description="Stage-25 Pre-Crystallized Qwen4 .aimod & Offline Pure-NPU 24Q Benchmark (Suite #37)"
    )
    ap.add_argument("--self-check", action="store_true", help="Run deterministic Suite #37 (< 15 s)")
    ap.add_argument("--live-npu-benchmark", action="store_true", help="Run live 24Q x 3-condition pure-NPU benchmark")
    ap.add_argument("--cartridge", default=str(DEFAULT_CARTRIDGE_PATH))
    ap.add_argument("--out-json", default=str(DEFAULT_BENCH_JSON_OUT))
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.live_npu_benchmark:
        run_live_npu_benchmark(
            cartridge_path=Path(args.cartridge),
            out_json=Path(args.out_json),
            max_tokens=int(args.max_tokens),
        )
        return 0
    return run_self_check()


if __name__ == "__main__":
    raise SystemExit(main())
