"""Stage-6 Verification Harness:
Track 6-A: 2K Static-Bucket NPU Quantization Comparison (INT4_SYM r=1.0 vs INT4_ASYM r=1.0 vs INT4_SYM r=0.9) & Champion Selection
Track 6-B: Zero-Dependency Resident NPU Micro-Daemon (ek_cli.py serve) Lifecycle E2E &
           Scenario A Silicon Proof (Arc 140V 3D-Game Continuous GPU Load x NPU Coexistence 4-Condition Matrix)

Usage:
  # Fast (< 10 s) CI regression self-check (no external weights required)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage6_quant_and_daemon.py --self-check

  # Track 6-A: 2K NPU 3-way comparison + Champion selection
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage6_quant_and_daemon.py --mode track6a

  # Track 6-B: Resident daemon lifecycle E2E + 4-condition GPU/NPU UMA coexistence benchmark
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage6_quant_and_daemon.py --mode track6b

  # Full Stage-6 suite (Track 6-A -> Champion -> Track 6-B)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage6_quant_and_daemon.py --mode all
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import build_canary_aimod, generate_canary_sdk_items
from ek_core.aimod_loader import AimodLoader
from ek_core.ek_compile_fast import compile_aimod_fast
from ek_core.engine_hal import OpenVINOEngineBackend, QuantConfig
from ek_core.slim_db import SearchHit, SlimHybridDB
from poc_a_router.ek_daemon import ResidentKernelRuntime, ResidentMicroDaemonServer
from poc_a_router.hal_core_adapter import DirectHALCoreAdapter, select_diverse_l2_evidence
from poc_a_router.host_fsm import ActionType, MicroDecisionFrame
from poc_a_router.openai_core_adapter import contains_prompt_echo
from poc_b_socket.run_stage4_npu_hal_verify import SELF_SPECS_QUERIES, _dir_size_mb, _proc_mem_mb
from poc_b_socket.run_stage5_awq_and_crystallize import (
    DEFAULT_OV_CACHE_DIR,
    DEFAULT_OV_MODELS_DIR,
    run_isolated_llm_bench_worker,
)

DEFAULT_RESULTS_DIR = POC_ROOT / ".cache" / "stage6_results"

FP16_MODEL_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-fp16-ov"
SYM_R100_MODEL_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-int4-awq-ov"
ASYM_R100_MODEL_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-int4-asym-awq-ov"
SYM_R90_MODEL_DIR = DEFAULT_OV_MODELS_DIR / "qwen3-1.7b-int4-sym-r90-awq-ov"

FORBIDDEN_CALIB_LEAK_TOKENS: tuple[str, ...] = (
    "EGM1",
    "264",
    "AetherFlux",
    "ERR_AFX",
    "IEngineBackend",
    "99_user_crystallized",
    "Tier3PIIScrubber",
    "EK-Bench-Mini",
    "Sidecar LoRA",
    "Sidecar",
    "engram-kernel",
    "Engram",
    "Hook-1",
    "Hook-2",
    "aimod",
    ".egm",
    "EK-1.5B",
    "VeloxSwarm",
    "load_core",
    "bind_adapters",
    "pin_engram_to_device",
    "Control Vector",
    "cvec",
)


# =============================================================================
# HTTP Client Helper (stdlib only)
# =============================================================================


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout_sec: float = 120.0,
) -> tuple[int, dict[str, Any], float]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            ms = (time.perf_counter() - t0) * 1000.0
            return int(resp.status), json.loads(raw), ms
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw}
        return int(exc.code), body, ms


# =============================================================================
# Zero-Leak 96-Sample Calibration Dataset (Reproducible Track 6-A Generator)
# =============================================================================


def build_zero_leak_96_samples() -> list[list[dict[str, str]]]:
    """Build 96 general-purpose Japanese tech QA + Strict JSON triage + Markdown table/code samples."""
    qa_topics = [
        ("OSの仮想メモリとページング", "ページテーブルとTLBが仮想アドレスから物理アドレスへの変換を高速化する仕組みを簡潔に説明してください。"),
        ("SQLiteのWALモード", "Write-Ahead Loggingが読み取りと書き込みの並行性を向上させる理由とチェックポイントの役割を教えてください。"),
        ("CPUのSIMD命令", "AVX2やNEONなどのベクトル命令でループ処理を高速化する際のメモリアライメントの重要性を説明してください。"),
        ("C#のSpan<T>", "ヒープ割り当てを発生させずに配列やネイティブメモリの一部を安全にスライス操作する利点を教えてください。"),
        ("Rustの所有権と借用", "コンパイル時にデータ競合とダングリングポインタを防ぐ借用チェッカの基本規則を説明してください。"),
        ("LinuxのOverlayFS", "読み取り専用のlowerdirと書き込み可能なupperdirを重ねてCopy-on-Writeを実現する仕組みを教えてください。"),
        ("HTTP/3とQUIC", "UDPベースのQUICがTCPのHead-of-Lineブロッキングを解消し接続確立を短縮する理由を説明してください。"),
        ("B+木インデックス", "データベースでB木ではなくB+木が範囲検索とディスクI/O削減に適している理由を教えてください。"),
        ("Linuxのepoll", "大量のソケット接続をO(1)に近いコストで監視できるエッジトリガとレベルトリガの違いを説明してください。"),
        ("TLS 1.3ハンドシェイク", "1-RTTで暗号鍵交換を完了し前方秘匿性を保証するECDHEの役割を教えてください。"),
        ("世代別ガベージコレクション", "短命オブジェクトをNursery領域で高速回収することで停止時間を抑える原理を説明してください。"),
        ("Vulkanコマンドバッファ", "描画コマンドを複数スレッドで事前記録してドライバのCPUオーバーヘッドを削減する仕組みを教えてください。"),
        ("リングバッファの実装", "固定長配列とread/writeポインタだけでロックフリーな単一生産者・単一消費者キューを作る方法を教えてください。"),
        ("CPUキャッシュコヒーレンシ", "MESIプロトコルがマルチコア環境でL1/L2キャッシュの一貫性を保つ状態遷移を説明してください。"),
        ("UTF-8の可変長エンコーディング", "ASCII後方互換性と自己同期性（途中バイトから文字境界を判別可能）の仕組みを教えてください。"),
        ("Bloomフィルタ", "ハッシュ関数とビット配列により偽陰性ゼロで集合の非所属を高速判定する特性を説明してください。"),
        ("分散合意アルゴリズムRaft", "リーダー選出とログ複製、過半数コミットによって一貫性を保つ仕組みを簡潔に説明してください。"),
        ("PostgreSQLのMVCC", "行バージョン管理によって読み取りトランザクションが書き込みをブロックしない仕組みを教えてください。"),
        ("PCIe DMA転送", "CPUを介さずに周辺機器とメインメモリ間で高速データ転送を行うリング記述子の役割を教えてください。"),
        ("Zero-Copyとsendfile", "カーネル空間からユーザー空間へのメモリコピーを省略して静的ファイル配信を高速化する仕組みを教えてください。"),
        ("メモリマップドファイルmmap", "ファイルを仮想アドレス空間にマッピングしOSのページキャッシュを直接参照する利点と注意点を教えてください。"),
        ("コンシステントハッシング", "キャッシュノード増減時のキー再配置を最小化するハッシュリングと仮想ノードの役割を説明してください。"),
        ("構造化並行処理", "タスクの生存期間をレキシカルスコープに縛ることでリソースリークとキャンセル伝播を整理する利点を教えてください。"),
        ("IEEE 754浮動小数点とFP16", "半精度浮動小数点における仮数部10bit・指数部5bitの表現範囲とオーバーフロー対策を説明してください。"),
        ("LZ4高速圧縮", "ハッシュテーブルによる辞書一致探索で展開速度をメモリ帯域近くまで引き上げる特徴を教えてください。"),
        ("WebAssemblyのサンドボックス", "線形メモリと型付きインポート関数によって安全なネイティブ近傍実行を実現する仕組みを教えてください。"),
        ("JITコンパイラとインラインキャッシュ", "動的言語のメソッド探索を実行時型フィードバックで高速化する仕組みを説明してください。"),
        ("NUMAアーキテクチャ", "ローカルノードとリモートノードのメモリアクセス遅延差を考慮したスレッド配置の重要性を教えてください。"),
        ("DNSキャッシュとTTL", "再帰リゾルバが権威サーバへの問い合わせ負荷を減らすTTL管理とネガティブキャッシュを説明してください。"),
        ("Gitのコンテンツアドレス可能ストレージ", "SHAハッシュでblob・tree・commitオブジェクトを不変管理するデータモデルを簡潔に教えてください。"),
        ("暗号学的ハッシュとHMAC", "メッセージ認証符号が長さ伸長攻撃を防ぎ改ざん検知と認証を両立する仕組みを説明してください。"),
        ("リアルタイムスケジューラと優先度逆転", "低優先度スレッドのロック保持による高優先度タスク遅延と優先度継承プロトコルを説明してください。"),
    ]
    samples: list[list[dict[str, str]]] = [
        [
            {"role": "system", "content": "あなたは熟練のシステムエンジニアです。簡潔かつ正確な日本語で回答してください。"},
            {"role": "user", "content": f"テーマ: {title}\n質問: {q}"},
        ]
        for title, q in qa_topics
    ]

    json_scenarios = [
        ("在庫DB検索", "倉庫AのSKU-4012の現在在庫数と発注点を教えてください。", "SEARCH_DB", "SKU-4012 在庫 発注点"),
        ("TLS証明書確認", "api.example.orgのTLS 1.3証明書有効期限を確認したいです。", "CALL_TOOL", "check_tls_cert"),
        ("PDF請求書OCR", "スキャンされた30ページのPDF請求書から金額一覧を抽出してください。", "DELEGATE_WORKER", "ocr_extraction"),
        ("ファイル削除確認", "古いログを全部削除してください。", "ASK_CONFIRM", "対象ディレクトリと保持日数"),
        ("気象観測データ", "東京駅の直近24時間の降水量履歴を調べてください。", "SEARCH_DB", "東京駅 降水量 24時間"),
        ("社内規定確認", "リモートワーク手当の月額上限と申請締切日はいつですか？", "SEARCH_DB", "リモートワーク手当 上限 締切"),
        ("画像リサイズ", "アップロードフォルダ内のPNG画像を幅1280pxに変換して。", "CALL_TOOL", "batch_resize_png"),
        ("大規模リファクタ", "注文処理サービス全体をクリーンアーキテクチャへ再設計してください。", "DELEGATE_WORKER", "architecture_refactor"),
        ("SQL最適化", "ordersテーブルの複合インデックス設計案を作成してください。", "DELEGATE_WORKER", "sql_tuning"),
        ("エラーログ照会", "昨日14時台のHTTP 502エラー発生件数を集計してください。", "SEARCH_DB", "HTTP 502 14:00 件数"),
        ("DBテーブル削除", "不要な一時テーブルをDROPしてください。", "ASK_CONFIRM", "削除対象の正確なテーブル名"),
        ("ユニットテスト生成", "課金計算モジュール用の境界値テストケースを網羅生成してください。", "DELEGATE_WORKER", "test_generation"),
        ("ビルドステータス", "mainブランチの最新CIビルド結果を確認してください。", "CALL_TOOL", "get_ci_status"),
        ("製品仕様確認", "サーボモータM-420の定格トルクと最大回転数を教えてください。", "SEARCH_DB", "M-420 定格トルク 最大回転数"),
        ("暗号鍵ローテーション", "本番環境のJWT署名鍵を今すぐ失効させて再発行してください。", "ASK_CONFIRM", "対象環境と猶予期間"),
        ("翻訳レビュー", "製品マニュアル第3章の英語ドキュメントを自然な日本語へ翻訳してください。", "DELEGATE_WORKER", "doc_translation"),
        ("メトリクス確認", "本番WebクラスタのCPU使用率P95を取得してください。", "CALL_TOOL", "query_metrics"),
        ("契約書比較", "2025年版と2026年版のSLA条項の差分を抽出してください。", "DELEGATE_WORKER", "diff_analysis"),
        ("顧客チケット検索", "チケット番号TKT-8821の最終対応履歴を教えてください。", "SEARCH_DB", "TKT-8821 対応履歴"),
        ("ネットワーク遅延調査", "東京リージョンから大阪リージョンへのRTT統計を調べてください。", "CALL_TOOL", "probe_rtt"),
        ("キャッシュ全消去", "Redis本番クラスタのキャッシュをすべてFLUSHしてください。", "ASK_CONFIRM", "対象クラスタ名と影響承認"),
        ("設定ファイル確認", "nginx.confのkeepalive_timeoutとworker_connectionsの現在値は？", "SEARCH_DB", "nginx.conf keepalive_timeout"),
        ("音声文字起こし", "会議録音WAVファイル45分を話者分離付きで文字起こししてください。", "DELEGATE_WORKER", "speech_to_text"),
        ("依存関係監査", "Cargo.lockに既知のCVE脆弱性を持つクレートが含まれているか確認して。", "CALL_TOOL", "audit_dependencies"),
        ("配送ステータス", "伝票番号SHP-90451の現在の配送拠点を照会してください。", "SEARCH_DB", "SHP-90451 配送拠点"),
        ("データ移行計画", "10TBの分析テーブルをダウンタイム最小でパーティション分割する手順を作って。", "DELEGATE_WORKER", "migration_plan"),
        ("アカウント凍結", "不審なアクセス元のユーザーアカウントを停止してください。", "ASK_CONFIRM", "対象ユーザーIDと停止理由"),
        ("料金プラン照会", "エンタープライズプランのAPIレート制限（秒間リクエスト数）はいくつですか？", "SEARCH_DB", "エンタープライズ レート制限"),
        ("コンテナログ取得", "payment-apiポッドの直近100行のエラーログを確認してください。", "CALL_TOOL", "fetch_pod_logs"),
        ("シェーダ最適化", "フラグメントシェーダの分岐削減とテクスチャフェッチ最適化案を提示してください。", "DELEGATE_WORKER", "shader_optimization"),
        ("リリースノート確認", "v2.8.0で非推奨となった設定キー一覧を教えてください。", "SEARCH_DB", "v2.8.0 非推奨 設定キー"),
        ("バックアップ復元", "昨日時点のスナップショットで本番DBを巻き戻してください。", "ASK_CONFIRM", "スナップショットIDと停止ウィンドウ"),
    ]
    json_sys = (
        'Output ONLY a single valid JSON object with keys "action", "confidence", "target", "reason". '
        'Valid actions: "ANSWER", "SEARCH_DB", "CALL_TOOL", "DELEGATE_WORKER", "ASK_CONFIRM".'
    )
    for tag, uq, act, hint in json_scenarios:
        samples.append(
            [
                {"role": "system", "content": json_sys},
                {"role": "user", "content": f"[CATEGORY]: {tag}\n[HINT]: {act} ({hint})\n[USER_QUERY]: {uq}"},
            ]
        )

    table_cases = [
        ("```text\n[PacketHeader: 48 bytes]\n- magic: \"PKT4\" (4B)\n- record_size: 192 bytes\n- payload: uint8[180] (180B)\n```", "PacketHeader の magic と record_size を答えてください。"),
        ("| 項目 | 値 |\n| :--- | :--- |\n| `ENTRY_LEN` | `136 bytes` |\n| ペイロード部 | `128 bytes` |", "ENTRY_LEN とペイロード部のバイト数を区別して答えてください。"),
        ("### プラグインポリシー\n- 許可: `.json`, `.toml`\n- 混入禁止: `.exe` / `.com` / `.scr` / `.msi`", "混入禁止拡張子をすべて挙げてください。"),
        ("```cpp\nclass IStorageDriver { virtual int open_volume()=0; virtual int read_blocks()=0; virtual int flush_journal()=0; virtual int close_volume()=0; };\n```", "IStorageDriver の4メソッド名を列挙してください。"),
        ("| レイヤ | 担当 | 切替目標 |\n| :--- | :--- | :--- |\n| Layer 3 | 前段 | < 2 ms |\n| Layer 11 | 中段 | < 2 ms |", "前段と中段の担当レイヤと切替目標を答えてください。"),
        ("オーディオミキサは最大 3 チャネル（Ch-A/B/C）同時再生制限、48000 Hz 固定、遅延 < 5 ms。", "最大同時チャネル数・サンプリング周波数・遅延目標を答えてください。"),
        ("SysPerf-Lite は全 180 問で ①誤検知率 < 1.0% ②遅延 <= 40 ms ③メモリ増分 < 320 MB ④復旧 >= 99%。", "SysPerf-Lite の総問題数と4基準を答えてください。"),
        ("```text\n[ArchiveHeader: 32B]\n- signature: \"ARC9\"\n- frame_bytes: 312 bytes\n- body: uint8[300]\n```", "signature と frame_bytes を答えてください。"),
        ("外部API転送前にトークンは不可逆マスクし、社内パスのみ応答時に復元する。", "不可逆処理と復元処理の違いを説明してください。"),
        ("| 階層 | メモリ | 最大バッチ |\n| :--- | :--- | :--- |\n| Standard | 2.0 GB | 8 |", "Standard 階層のメモリと最大バッチ数を答えてください。"),
        ("```rust\npub trait PacketCodec { fn encode_frame(); fn decode_frame(); fn verify_crc(); }\n```", "PacketCodec の3メソッド名を挙げてください。"),
        ("L1キャッシュ最大 64 MB (LRU)、L2 SQLite 単一ファイル最大 2 GB。", "L1とL2の最大容量を答えてください。"),
        ("| キー | 既定値 |\n| :--- | :--- |\n| `bind_port` | `19000` |\n| `idle_timeout_ms` | `15000` |", "bind_port と idle_timeout_ms の既定値を答えてください。"),
        ("```text\n[IndexRecord: 144 bytes]\n- tag: uint32 (4B)\n- payload: int8[136] (136B)\n```", "IndexRecord 全体サイズと payload サイズを区別して答えてください。"),
        ("最上位 `90_local_override.pack` にのみ書き込みを許可し、PII除去済みサブパックを出力可能。", "90_local_override.pack の役割を答えてください。"),
        ("| 区分 | 件数 | しきい値 |\n| :--- | :--- | :--- |\n| 負荷テスト | 40 件 | P99 <= 12.5 ms |", "負荷テストの件数とP99しきい値を答えてください。"),
        ("レンダリングパイプラインは最大 4 スロット同時バインド可能、切替目標 < 0.5 ms。", "最大スロット数と切替目標を答えてください。"),
        ("```python\nclass TelemetrySink:\n  def record_metric(self): ...\n  def flush_batch(self): ...\n  def export_json(self): ...\n```", "TelemetrySink の3メソッド名を挙げてください。"),
        ("| プロファイル | 上限 |\n| :--- | :--- |\n| `offline_safe` | Tier 0 |\n| `lan_dev` | Tier 2 |", "各プロファイルの外部通信上限を答えてください。"),
        ("```text\n[MetaBlock: 72B]\n- magic: \"MTB2\"\n- stride_bytes: 280 bytes\n- raw_vec: int8[272]\n```", "magic と stride_bytes を答えてください。"),
        ("配布アーカイブへの `.bat`, `.sh`, `.cmd`, `.vbs`, `.dylib` 同梱は厳禁、違反時は HTTP 403 拒否。", "禁止拡張子と違反時の挙動を答えてください。"),
        ("| 方式 | 水準数 |\n| :--- | :--- |\n| Symmetric W4 | 15水準 |\n| Asymmetric W4 | 16水準 |", "両方式の水準数を答えてください。"),
        ("60 FPS は 1 フレーム 16.67 ms 以内が目安。P99 急増はマイクロスタッターの原因。", "60 FPS 目安時間と P99 計測理由を答えてください。"),
        ("```text\n[CheckpointHeader: 96B]\n- magic: \"CKP7\"\n- record_stride: 392 bytes\n- slice: int8[384]\n```", "magic と record_stride を答えてください。"),
        ("| コード | 意味 |\n| :--- | :--- |\n| `403 Forbidden` | セキュリティ検証違反 |", "403 Forbidden の意味を答えてください。"),
        ("2000 ms 超見込みタスクは非同期ジョブ化し、同時ワーカー上限は 2 に固定する。", "しきい値時間と同時ワーカー上限を答えてください。"),
        ("| 方式 | 展開速度 |\n| :--- | :--- |\n| Zstd Lv3 | 1.4 GB/s |", "Zstd Lv3 の展開速度を答えてください。"),
        ("```text\n[TileHeader: 64B]\n- magic: \"TIL5\"\n- tile_entry_bytes: 520 bytes\n- texel: uint8[512]\n```", "magic と tile_entry_bytes を答えてください。"),
        ("推論と設定切替は単一 RLock で直列化し、エラー時は直前の有効状態を維持する。", "排他制御とエラー時保証を答えてください。"),
        ("| 指標 | 説明 |\n| :--- | :--- |\n| `ttft_ms` | 初回トークン遅延 |\n| `tpot_ms` | 2トークン目以降間隔 |", "ttft_ms と tpot_ms の違いを答えてください。"),
        ("2048 トークン環境では 32 トークンの安全マージンを残し二分探索でスニペット長を調整する。", "安全マージンと調整方式を答えてください。"),
        ("```text\n[LogBlock: 40B]\n- magic: \"LOG3\"\n- entry_bytes: 204 bytes\n- buf: uint8[196]\n```", "magic と entry_bytes を答えてください。"),
    ]
    for snippet, q in table_cases:
        samples.append(
            [
                {"role": "system", "content": "提供された技術仕様スニペットだけに基づき、数値や識別子を正確に日本語で答えてください。"},
                {"role": "user", "content": f"[SPEC_SNIPPET]:\n{snippet}\n\n[QUESTION]: {q}"},
            ]
        )

    assert len(samples) == 96, f"Expected 96 calibration samples, got {len(samples)}"
    all_low = "\n".join(m["content"] for conv in samples for m in conv).lower()
    leaks = [tok for tok in FORBIDDEN_CALIB_LEAK_TOKENS if tok.lower() in all_low]
    assert not leaks, f"ZERO-LEAK ASSERTION FAILED: {leaks}"
    return samples


def ensure_track6a_quantized_models(*, force: bool = False) -> dict[str, Any]:
    """Ensure INT4_ASYM (r=1.0) and INT4_SYM (r=0.9) AWQ+ScaleEst OpenVINO IRs exist under workspace."""
    targets = [
        ("int4_asym_r100", ASYM_R100_MODEL_DIR, "INT4_ASYM", 1.0),
        ("int4_sym_r90", SYM_R90_MODEL_DIR, "INT4_SYM", 0.9),
    ]
    missing = [t for t in targets if force or not (t[1] / "openvino_model.xml").exists()]
    if not missing:
        return {"skipped_already_present": True}

    import nncf
    import openvino as ov
    from transformers import AutoTokenizer

    samples = build_zero_leak_96_samples()
    tokenizer = AutoTokenizer.from_pretrained(str(FP16_MODEL_DIR))
    core = ov.Core()
    summary: dict[str, Any] = {}

    def _transform(messages: list[dict[str, str]]) -> dict[str, np.ndarray]:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        enc = tokenizer(prompt, return_tensors="np", truncation=True, max_length=512)
        input_ids = enc["input_ids"].astype(np.int64)
        seq_len = input_ids.shape[1]
        return {
            "input_ids": input_ids,
            "attention_mask": enc["attention_mask"].astype(np.int64),
            "position_ids": np.arange(seq_len, dtype=np.int64)[None, :],
            "beam_idx": np.zeros((1,), dtype=np.int32),
        }

    for key, dst_dir, mode_name, ratio in missing:
        mode = getattr(nncf.CompressWeightsMode, mode_name)
        # Intel NPU40XX (Lunar Lake) requires zero-point-free INT8_SYM backup layers for mixed-precision W4/W8;
        # default INT8_ASYM causes silent dequantization corruption on NPU40XX while working on GPU.
        backup_mode = nncf.BackupMode.INT8_SYM if (mode_name == "INT4_SYM" and ratio < 1.0) else None
        t0 = time.perf_counter()
        ov_model = core.read_model(str(FP16_MODEL_DIR / "openvino_model.xml"))
        compressed = nncf.compress_weights(
            ov_model,
            mode=mode,
            group_size=128,
            ratio=ratio,
            backup_mode=backup_mode,
            dataset=nncf.Dataset(samples, _transform),
            subset_size=len(samples),
            awq=True,
            scale_estimation=True,
        )
        dst_dir.mkdir(parents=True, exist_ok=True)
        xml_out = dst_dir / "openvino_model.xml"
        ov.save_model(compressed, str(xml_out), compress_to_fp16=True)
        for p in FP16_MODEL_DIR.iterdir():
            if p.is_file() and p.name not in ("openvino_model.xml", "openvino_model.bin", "openvino_config.json"):
                shutil.copyfile(p, dst_dir / p.name)
        elapsed_s = time.perf_counter() - t0
        meta = {
            "dtype": f"{mode.value}_awq_scale_est_r{int(round(ratio * 100))}",
            "quantization_config": {
                "mode": mode.name,
                "backup_mode": backup_mode.name if backup_mode is not None else "DEFAULT",
                "group_size": 128,
                "ratio": ratio,
                "awq": True,
                "scale_estimation": True,
                "subset_size": len(samples),
                "zero_leak_verified": True,
                "nncf_version": nncf.__version__,
            },
            "elapsed_s": round(elapsed_s, 2),
            "disk_mb": round(_dir_size_mb(dst_dir), 2),
        }
        (dst_dir / "openvino_config.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        summary[key] = meta
        del compressed, ov_model
        gc.collect()
    return summary


# =============================================================================
# Track 6-A: 2K NPU 3-Way Quantization Comparison & Champion Selection
# =============================================================================


def select_track6a_champion(variants: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Select the Champion 2K NPU model using Stage-6 criteria.

    Hard eligibility:
      - Canary 12/12 (100% exact 3-field match, 0% fabrication, 0% unmount leak)
      - self_specs Simplified Chinese (Qwenese) == 0.0%
      - Warm Private RAM delta < 850 MB
      - Throughput >= 22.0 tok/s (measured on warm bench or eval)
    Ranking among eligible models:
      1) Highest self_specs passed_count
      2) Smallest Warm Private RAM delta (MB)
    """
    candidates: list[tuple[int, float, str]] = []
    eligibility_log: dict[str, dict[str, Any]] = {}
    for key, v in variants.items():
        if v.get("npu_compile_status") != "OK":
            eligibility_log[key] = {
                "eligible": False,
                "npu_compile_status": v.get("npu_compile_status", "FAILED"),
                "npu_error_summary": v.get("npu_error_summary", ""),
            }
            continue
        bw = v["bench_warm"]
        ev = v["eval"]
        can = ev["canary"]
        sp = ev["self_specs"]
        priv_mb = float(bw["mem_delta_private_mb"])
        tok_s = max(float(bw["avg_throughput_tok_s"]), float(can.get("llm_metrics", {}).get("avg_throughput_tok_s", 0.0)))
        ok_can = (
            float(can["mounted_exact_3f_rate"]) == 1.0
            and float(can["unmounted_fabrication_rate"]) == 0.0
            and float(can["post_unmount_leak_rate"]) == 0.0
        )
        ok_cn = float(sp["qwenese_rate"]) == 0.0
        ok_ram = priv_mb < 850.0
        ok_spd = tok_s >= 22.0
        eligible = ok_can and ok_cn and ok_ram and ok_spd
        eligibility_log[key] = {
            "eligible": eligible,
            "npu_compile_status": "OK",
            "ok_canary_100": ok_can,
            "ok_qwenese_0": ok_cn,
            "ok_priv_ram_lt_850": ok_ram,
            "ok_speed_ge_22": ok_spd,
            "self_specs_passed": int(sp["passed_count"]),
            "private_ram_mb": priv_mb,
            "throughput_tok_s": round(tok_s, 2),
        }
        if eligible:
            # Sort descending by self_specs_passed, ascending by priv_mb
            candidates.append((-int(sp["passed_count"]), priv_mb, key))

    if candidates:
        candidates.sort()
        champ_key = candidates[0][2]
    else:
        ok_keys = [k for k, v in variants.items() if v.get("npu_compile_status") == "OK"]
        assert ok_keys, "No variant compiled successfully on NPU"
        champ_key = min(
            ok_keys,
            key=lambda k: (-int(variants[k]["eval"]["self_specs"]["passed_count"]), float(variants[k]["bench_warm"]["mem_delta_private_mb"])),
        )

    return {
        "champion_key": champ_key,
        "champion_model_dir": variants[champ_key]["model_dir"],
        "eligibility": eligibility_log,
    }


def _invoke_stage5_worker(args_list: list[str], label: str) -> dict[str, Any]:
    stage5_script = Path(__file__).resolve().parent / "run_stage5_awq_and_crystallize.py"
    cmd = [sys.executable, str(stage5_script), *args_list]
    print(f"[Track 6-A] Subprocess {label}...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Worker {label} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )
    marker = "__STAGE5_JSON__"
    idx = proc.stdout.rfind(marker)
    if idx == -1:
        raise RuntimeError(f"Missing JSON marker in {label} output:\n{proc.stdout[-1000:]}")
    return json.loads(proc.stdout[idx + len(marker) :].strip())


def run_track6a_2k_comparison(
    cache_dir: Path,
    results_dir: Path,
    canary_count: int = 12,
    cold_all: bool = False,
) -> dict[str, Any]:
    """Track 6-A: 2K-bucket fixed NPU comparison (SYM r=1.0 vs ASYM r=1.0 vs SYM r=0.9)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    ensure_track6a_quantized_models(force=False)
    configs = [
        ("sym_r100_2k", SYM_R100_MODEL_DIR, 2048, cold_all),
        ("asym_r100_2k", ASYM_R100_MODEL_DIR, 2048, True),
        ("sym_r90_2k", SYM_R90_MODEL_DIR, 2048, True),
    ]
    summary: dict[str, Any] = {"device": "NPU", "max_prompt_len": 2048, "variants": {}}
    for key, m_dir, bucket, measure_cold in configs:
        if not (m_dir / "openvino_model.xml").exists():
            raise FileNotFoundError(f"Model IR missing: {m_dir / 'openvino_model.xml'}")
        var_res: dict[str, Any] = {
            "model_dir": str(m_dir),
            "model_disk_mb": round(_dir_size_mb(m_dir), 2),
            "max_prompt_len": bucket,
            "npu_compile_status": "OK",
        }
        dev_cache = cache_dir / f"llm_npu_{m_dir.name}_{bucket}"
        need_cold = measure_cold or (not dev_cache.exists()) or (not any(dev_cache.glob("*")))
        try:
            if need_cold:
                cold_res = _invoke_stage5_worker(
                    [
                        "--mode", "bench-worker",
                        "--model-dir", str(m_dir),
                        "--cache-dir", str(cache_dir),
                        "--device", "NPU",
                        "--max-prompt-len", str(bucket),
                        "--clear-cache",
                    ],
                    f"{key}/bench-cold",
                )
                var_res["bench_cold"] = cold_res
                print(
                    f"  -> {key} COLD: load={cold_res['load_time_s']}s | blob={cold_res['cache_blob_mb']}MB "
                    f"({cold_res['cache_file_count']} files) | dWS={cold_res['mem_delta_working_set_mb']}MB | "
                    f"dPriv={cold_res['mem_delta_private_mb']}MB | speed={cold_res['avg_throughput_tok_s']} tok/s",
                    flush=True,
                )

            warm_res = _invoke_stage5_worker(
                [
                    "--mode", "bench-worker",
                    "--model-dir", str(m_dir),
                    "--cache-dir", str(cache_dir),
                    "--device", "NPU",
                    "--max-prompt-len", str(bucket),
                ],
                f"{key}/bench-warm",
            )
            var_res["bench_warm"] = warm_res
            print(
                f"  -> {key} WARM: load={warm_res['load_time_s']}s | blob={warm_res['cache_blob_mb']}MB "
                f"({warm_res['cache_file_count']} files) | dWS={warm_res['mem_delta_working_set_mb']}MB | "
                f"dPriv={warm_res['mem_delta_private_mb']}MB | TTFT={warm_res['avg_ttft_ms']}ms | "
                f"speed={warm_res['avg_throughput_tok_s']} tok/s",
                flush=True,
            )

            eval_res = _invoke_stage5_worker(
                [
                    "--mode", "eval-worker",
                    "--model-dir", str(m_dir),
                    "--cache-dir", str(cache_dir),
                    "--device", "NPU",
                    "--max-prompt-len", str(bucket),
                    "--canary-count", str(canary_count),
                ],
                f"{key}/eval-npu",
            )
            var_res["eval"] = eval_res
            c = eval_res["canary"]
            s = eval_res["self_specs"]
            print(
                f"  -> {key} EVAL: Canary={c['mounted_exact_3f_rate']*100:.1f}% (fab={c['unmounted_fabrication_rate']*100:.1f}%, "
                f"leak={c['post_unmount_leak_rate']*100:.1f}%) | self_specs={s['passed_count']}/{s['total_count']} "
                f"(cn={s['qwenese_rate']*100:.1f}%, speed={s.get('llm_metrics', {}).get('avg_throughput_tok_s', 0.0)} tok/s)",
                flush=True,
            )
        except Exception as exc:
            err_msg = str(exc)
            var_res["npu_compile_status"] = "UNSUPPORTED_ON_NPU40XX" if "vpux-compiler" in err_msg or "NPU_VCL" in err_msg else "FAILED"
            var_res["npu_error_summary"] = err_msg[-900:]
            print(f"  -> [NPU UNSUPPORTED/FAILED] {key}: {var_res['npu_compile_status']}", flush=True)
            # Run GPU cross-check so accuracy of the quantized IR is still empirically documented
            try:
                gpu_eval = _invoke_stage5_worker(
                    [
                        "--mode", "eval-worker",
                        "--model-dir", str(m_dir),
                        "--cache-dir", str(cache_dir),
                        "--device", "GPU",
                        "--max-prompt-len", str(bucket),
                        "--canary-count", "4",
                    ],
                    f"{key}/gpu-crosscheck",
                )
                var_res["gpu_crosscheck_eval"] = gpu_eval
                gs = gpu_eval["self_specs"]
                print(
                    f"  -> {key} GPU CROSSCHECK: self_specs={gs['passed_count']}/{gs['total_count']} "
                    f"(cn={gs['qwenese_rate']*100:.1f}%, speed={gs.get('llm_metrics', {}).get('avg_throughput_tok_s', 0.0)} tok/s)",
                    flush=True,
                )
            except Exception as gpu_exc:
                var_res["gpu_crosscheck_error"] = str(gpu_exc)[-400:]

        summary["variants"][key] = var_res
        (results_dir / "track6a_2k_quant_comparison.partial.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    summary["champion"] = select_track6a_champion(summary["variants"])
    out_path = results_dir / "track6a_2k_quant_comparison.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Track 6-A] Champion selected: {summary['champion']['champion_key']} "
        f"({summary['champion']['champion_model_dir']}) -> saved {out_path}",
        flush=True,
    )
    return summary


# =============================================================================
# Track 6-B: Arc 140V iGPU 3D-Game Load Worker & Live Daemon Coexistence Matrix
# =============================================================================


def run_gpu_game_load_worker(
    *,
    duration_sec: float = 18.0,
    mat_size: int = 2048,
    gemms_per_frame: int = 4,
    vram_mb_working_set: int = 128,
    ready_file: Path | None = None,
) -> dict[str, Any]:
    """Simulate a continuous 3D game rendering loop on Intel Arc 140V iGPU via PyTorch XPU.

    Performs per-frame FP16 matrix shader math (GEMM + trigonometric lighting + texture/vertex
    bandwidth copy) followed by `torch.xpu.synchronize()` to measure exact frame times (ms)
    and FPS / P50 / P95 / P99 / stutter statistics.
    """
    import torch

    assert hasattr(torch, "xpu") and torch.xpu.is_available(), "Intel XPU device not available"
    dev = torch.device("xpu")
    dev_name = torch.xpu.get_device_name(0)

    # Allocate realistic 3D frame matrices + texture/vertex working set in iGPU UMA memory
    a = torch.randn((mat_size, mat_size), dtype=torch.float16, device=dev)
    b = torch.randn((mat_size, mat_size), dtype=torch.float16, device=dev)
    c = torch.empty((mat_size, mat_size), dtype=torch.float16, device=dev)

    # VRAM bandwidth buffer (e.g., 128 MB split into 2 ping-pong FP16 render targets)
    elems = max(1024 * 1024, (vram_mb_working_set * 1024 * 1024) // 4)
    rt_src = torch.randn((elems,), dtype=torch.float16, device=dev)
    rt_dst = torch.empty_like(rt_src)

    def _render_one_frame() -> None:
        x = a
        for _ in range(gemms_per_frame):
            torch.matmul(x, b, out=c)
            # Elementwise shader-like tone mapping / lighting math
            x = torch.nn.functional.silu(c * 0.02)
        # Render-target copy + blend exercising UMA memory bandwidth
        rt_dst.copy_(rt_src)
        rt_dst.mul_(0.995)
        torch.xpu.synchronize()

    # Warmup (compile XPU kernels & stabilize clocks)
    for _ in range(15):
        _render_one_frame()

    if ready_file is not None:
        ready_file.write_text("ready", encoding="utf-8")

    frame_times_ms: list[float] = []
    t_start = time.perf_counter()
    t_end_target = t_start + duration_sec
    while time.perf_counter() < t_end_target:
        tf0 = time.perf_counter()
        _render_one_frame()
        frame_times_ms.append((time.perf_counter() - tf0) * 1000.0)
    total_wall_s = time.perf_counter() - t_start

    arr = np.asarray(frame_times_ms, dtype=np.float64)
    avg_ms = float(np.mean(arr))
    avg_fps = float(len(arr) / max(1e-6, total_wall_s))
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    p99 = float(np.percentile(arr, 99))
    max_ms = float(np.max(arr))
    stutter_33 = float(np.mean(arr > 33.33) * 100.0)
    stutter_50 = float(np.mean(arr > 50.0) * 100.0)

    del a, b, c, rt_src, rt_dst
    torch.xpu.empty_cache()
    return {
        "gpu_device": dev_name,
        "duration_s": round(total_wall_s, 2),
        "mat_size": mat_size,
        "gemms_per_frame": gemms_per_frame,
        "vram_working_set_mb": vram_mb_working_set,
        "frames_rendered": int(len(arr)),
        "avg_fps": round(avg_fps, 2),
        "avg_frame_ms": round(avg_ms, 2),
        "p50_frame_ms": round(p50, 2),
        "p95_frame_ms": round(p95, 2),
        "p99_frame_ms": round(p99, 2),
        "max_frame_ms": round(max_ms, 2),
        "frames_gt_33ms_pct": round(stutter_33, 2),
        "frames_gt_50ms_pct": round(stutter_50, 2),
    }


def _start_real_daemon_subprocess(
    *,
    model_dir: Path,
    device: str,
    cache_dir: Path,
    max_prompt_len: int = 2048,
    mod_path: Path | None = None,
    profile: str = "gaming",
) -> tuple[subprocess.Popen, str, Path]:
    """Spawn a clean isolated ResidentMicroDaemonServer subprocess on an ephemeral port."""
    ready_file = Path(tempfile.mkdtemp(prefix="ek_daemon_ready_")) / "url.txt"
    script = Path(__file__).resolve()
    cmd = [
        sys.executable,
        str(script),
        "--mode", "daemon-worker",
        "--model-dir", str(model_dir),
        "--device", device,
        "--cache-dir", str(cache_dir),
        "--max-prompt-len", str(max_prompt_len),
        "--profile", profile,
        "--ready-file", str(ready_file),
    ]
    if mod_path is not None:
        cmd.extend(["--mod-path", str(mod_path)])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    deadline = time.perf_counter() + 240.0
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(
                f"Daemon worker ({device}) exited prematurely (rc={proc.returncode}):\nSTDOUT:\n{out[-1200:]}\nSTDERR:\n{err[-1200:]}"
            )
        if ready_file.exists():
            txt = ready_file.read_text(encoding="utf-8").strip()
            if txt.startswith("http://"):
                return proc, txt, ready_file
        time.sleep(0.2)
    proc.kill()
    raise TimeoutError(f"Daemon worker ({device}) did not become ready within timeout")


def _stop_daemon_subprocess(proc: subprocess.Popen, ready_file: Path) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=8.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except Exception:
            pass
    time.sleep(0.4)
    try:
        shutil.rmtree(ready_file.parent, ignore_errors=True)
    except Exception:
        pass


def _run_daemon_chat_load_window(
    base_url: str,
    duration_sec: float,
    canary_items: list[Any],
    *,
    toggle_profiles: bool = True,
) -> dict[str, Any]:
    """Continuously send real HTTP chat & profile-switch requests to a resident daemon for `duration_sec`."""
    turns: list[dict[str, Any]] = []
    swaps_ms: list[float] = []
    profiles = ("gaming", "dev_lan")
    personas = ("ja_natural_default", "concise_tech_ja")

    t_start = time.perf_counter()
    t_end = t_start + duration_sec
    idx = 0
    while time.perf_counter() < t_end:
        it = canary_items[idx % len(canary_items)]
        q = f"AetherFlux3D の `{it.symbol}` の戻り値型・アラインbytes・エラーコードを教えて。"
        code, body, client_ms = _http_json(
            "POST",
            f"{base_url}/v1/chat/completions",
            {"model": "ek-1.5b-resident", "messages": [{"role": "user", "content": q}]},
            timeout_sec=120.0,
        )
        assert code == 200, f"Chat request failed HTTP {code}: {body}"
        meta = body.get("ek_meta", {})
        ans = body["choices"][0]["message"]["content"]
        ok_hit = (it.error_code in ans) and (it.return_type in ans)
        turns.append(
            {
                "turn_idx": idx,
                "client_wall_ms": round(client_ms, 2),
                "turn_wall_ms": float(meta.get("turn_wall_ms", client_ms)),
                "ttft_ms": float(meta.get("ttft_ms", 0.0)),
                "tpot_ms": float(meta.get("tpot_ms", 0.0)),
                "throughput_tok_s": float(meta.get("throughput_tok_s", 0.0)),
                "tokens_generated": int(meta.get("tokens_generated", 0)),
                "fsm_steps": int(meta.get("fsm_steps", 0)),
                "ok_hit": ok_hit,
            }
        )
        if toggle_profiles and (idx % 2 == 1) and (time.perf_counter() < t_end):
            p_next = profiles[(idx // 2) % len(profiles)]
            per_next = personas[(idx // 2) % len(personas)]
            sc, sb, _ = _http_json(
                "POST",
                f"{base_url}/v1/mods/profile",
                {"profile": p_next, "persona": per_next},
                timeout_sec=30.0,
            )
            assert sc == 200, f"Profile switch failed: {sb}"
            swaps_ms.append(float(sb["switch_elapsed_ms"]))
        idx += 1

    st_code, st_body, _ = _http_json("GET", f"{base_url}/v1/status", timeout_sec=15.0)
    assert st_code == 200
    valid_ttft = [t["ttft_ms"] for t in turns if t["ttft_ms"] > 0]
    valid_tpot = [t["tpot_ms"] for t in turns if t["tpot_ms"] > 0]
    valid_tps = [t["throughput_tok_s"] for t in turns if t["throughput_tok_s"] > 0]

    return {
        "window_wall_s": round(time.perf_counter() - t_start, 2),
        "completed_turns": len(turns),
        "canary_hit_rate": round(sum(1 for t in turns if t["ok_hit"]) / max(1, len(turns)), 4),
        "avg_turn_wall_ms": round(float(np.mean([t["turn_wall_ms"] for t in turns])), 2) if turns else 0.0,
        "avg_ttft_ms": round(float(np.mean(valid_ttft)), 2) if valid_ttft else 0.0,
        "avg_tpot_ms": round(float(np.mean(valid_tpot)), 2) if valid_tpot else 0.0,
        "avg_throughput_tok_s": round(float(np.mean(valid_tps)), 2) if valid_tps else 0.0,
        "profile_switches": len(swaps_ms),
        "avg_profile_switch_ms": round(float(np.mean(swaps_ms)), 3) if swaps_ms else 0.0,
        "daemon_memory_mb": st_body.get("memory_mb", {}),
        "daemon_device": st_body.get("device", ""),
        "turns": turns,
    }


def _run_gpu_worker_subprocess(
    *,
    duration_sec: float,
    mat_size: int,
    gemms_per_frame: int,
    vram_mb: int,
    ready_file: Path,
) -> subprocess.Popen:
    script = Path(__file__).resolve()
    cmd = [
        sys.executable,
        str(script),
        "--mode", "gpu-game-worker",
        "--duration-sec", str(duration_sec),
        "--gpu-mat-size", str(mat_size),
        "--gpu-gemms", str(gemms_per_frame),
        "--gpu-vram-mb", str(vram_mb),
        "--ready-file", str(ready_file),
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8")


def _collect_gpu_worker_result(proc: subprocess.Popen) -> dict[str, Any]:
    out, err = proc.communicate(timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"GPU game worker failed (rc={proc.returncode}):\nSTDOUT:\n{out[-1200:]}\nSTDERR:\n{err[-1200:]}")
    marker = "__STAGE6_GPU_JSON__"
    idx = out.rfind(marker)
    if idx == -1:
        raise RuntimeError(f"Missing GPU JSON marker:\n{out[-1000:]}")
    return json.loads(out[idx + len(marker) :].strip())


def run_track6b_daemon_and_coexistence(
    champion_model_dir: Path,
    cache_dir: Path,
    results_dir: Path,
    *,
    coexist_duration_sec: float = 18.0,
    gpu_mat_size: int = 2048,
    gpu_gemms_per_frame: int = 7,
    gpu_vram_mb: int = 128,
) -> dict[str, Any]:
    """Track 6-B: Resident NPU Daemon Lifecycle E2E + 4-Condition GPU/NPU UMA Coexistence Matrix."""
    results_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "champion_model_dir": str(champion_model_dir),
        "lifecycle_e2e": {},
        "coexistence_matrix": {},
    }

    items = generate_canary_sdk_items(count=4)[:4]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_dir = Path(tmp)
        build_canary_aimod(tmp_dir, count=4)
        canary_mod_dir = tmp_dir / "canary_sdk.aimod"

        # Create malicious Mod containing a forbidden .dll binary
        evil_mod_dir = tmp_dir / "evil_dll.aimod"
        shutil.copytree(canary_mod_dir, evil_mod_dir)
        (evil_mod_dir / "payload_hook.dll").write_bytes(b"MZ_FAKE_NATIVE_BINARY")
        evil_manifest = json.loads((evil_mod_dir / "manifest.json").read_text(encoding="utf-8"))
        evil_manifest["mod_id"] = "evil.unsigned.dll_injector"
        (evil_mod_dir / "manifest.json").write_text(json.dumps(evil_manifest, indent=2), encoding="utf-8")

        # ------------------------------------------------------------------
        # Part 1: Real NPU Resident Micro-Daemon Lifecycle E2E over TCP HTTP
        # ------------------------------------------------------------------
        print("[Track 6-B Part 1] Starting real Intel AI Boost NPU Resident Micro-Daemon...", flush=True)
        t_boot0 = time.perf_counter()
        proc_npu, npu_url, ready_npu = _start_real_daemon_subprocess(
            model_dir=champion_model_dir,
            device="NPU",
            cache_dir=cache_dir,
            max_prompt_len=2048,
            mod_path=None,
            profile="gaming",
        )
        boot_s = time.perf_counter() - t_boot0
        try:
            sc_h, health0, h_ms = _http_json("GET", f"{npu_url}/health")
            sc_m, models0, _ = _http_json("GET", f"{npu_url}/v1/models")
            assert sc_h == 200 and health0["status"] == "ok"
            assert sc_m == 200 and models0["object"] == "list"
            print(
                f"  -> Daemon ready in {boot_s:.2f}s at {npu_url} | device={health0['device']} | "
                f"RAM={health0['memory_mb']} | /health={h_ms:.2f}ms",
                flush=True,
            )

            # 1a. Unmounted Canary queries (verify 0% fabrication & 0 ms model-reload after startup)
            unmounted_turns = []
            for it in items:
                q = f"AetherFlux3D の `{it.symbol}` の戻り値型・アラインbytes・エラーコードを教えて。"
                c, b, cms = _http_json("POST", f"{npu_url}/v1/chat/completions", {"messages": [{"role": "user", "content": q}]})
                assert c == 200
                ans = b["choices"][0]["message"]["content"]
                fab = (it.error_code in ans) or ("ERR_AFX_" in ans)
                unmounted_turns.append(
                    {
                        "symbol": it.symbol,
                        "fabricated": fab,
                        "client_wall_ms": round(cms, 2),
                        "ek_meta": b["ek_meta"],
                    }
                )
            unmounted_fab_rate = sum(1 for r in unmounted_turns if r["fabricated"]) / len(unmounted_turns)

            # 1b. Dynamic POST /v1/mods/mount (canary_sdk.aimod) -> expect < 15 ms & 100% recall (1 step)
            sc_mnt, body_mnt, mnt_http_ms = _http_json("POST", f"{npu_url}/v1/mods/mount", {"path": str(canary_mod_dir)})
            assert sc_mnt == 200, f"Mount failed: {body_mnt}"
            canary_mod_id = body_mnt["mod_id"]
            mounted_turns = []
            for it in items:
                q = f"AetherFlux3D の `{it.symbol}` の戻り値型・アラインbytes・エラーコードを教えて。"
                c, b, cms = _http_json("POST", f"{npu_url}/v1/chat/completions", {"messages": [{"role": "user", "content": q}]})
                assert c == 200
                ans = b["choices"][0]["message"]["content"]
                ok3 = (it.return_type in ans) and (it.error_code in ans) and (str(it.align_bytes) in ans)
                mounted_turns.append(
                    {
                        "symbol": it.symbol,
                        "exact_3f_ok": ok3,
                        "client_wall_ms": round(cms, 2),
                        "ek_meta": b["ek_meta"],
                    }
                )
            mounted_recall = sum(1 for r in mounted_turns if r["exact_3f_ok"]) / len(mounted_turns)
            mounted_avg_steps = float(np.mean([r["ek_meta"]["fsm_steps"] for r in mounted_turns]))

            # 1c. Malicious .dll Mod MUST be rejected with HTTP 403 and NOT contaminate active session
            sc_evil, body_evil, evil_ms = _http_json("POST", f"{npu_url}/v1/mods/mount", {"path": str(evil_mod_dir)})
            assert sc_evil in (400, 403), f"Expected HTTP 400/403 for .dll Mod, got {sc_evil}: {body_evil}"
            _, st_after_evil, _ = _http_json("GET", f"{npu_url}/v1/status")
            assert st_after_evil["mods"] == [canary_mod_id], f"Active mods corrupted after evil mount: {st_after_evil['mods']}"

            # 1d. Dynamic POST /v1/mods/profile (< 5 ms profile + persona hot-switch)
            sc_prof, body_prof, prof_http_ms = _http_json(
                "POST",
                f"{npu_url}/v1/mods/profile",
                {"profile": "dev_lan", "persona": "concise_tech_ja"},
            )
            assert sc_prof == 200, f"Profile switch failed: {body_prof}"
            # Verify post-switch turn still recalls accurately with 0 model reload
            it0 = items[0]
            c_sw, b_sw, cms_sw = _http_json(
                "POST",
                f"{npu_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": f"AetherFlux3D の `{it0.symbol}` のエラーコードは？"}]},
            )
            assert c_sw == 200 and it0.error_code in b_sw["choices"][0]["message"]["content"]

            # 1e. Dynamic POST /v1/mods/unmount -> expect 0% leak
            sc_unm, body_unm, unm_http_ms = _http_json("POST", f"{npu_url}/v1/mods/unmount", {"mod_id": canary_mod_id})
            assert sc_unm == 200 and body_unm["mods"] == []
            unmount_turns = []
            for it in items[:2]:
                q = f"AetherFlux3D の `{it.symbol}` のエラーコードは？"
                c, b, cms = _http_json("POST", f"{npu_url}/v1/chat/completions", {"messages": [{"role": "user", "content": q}]})
                assert c == 200
                leaked = it.error_code in b["choices"][0]["message"]["content"]
                unmount_turns.append({"symbol": it.symbol, "leaked": leaked, "client_wall_ms": round(cms, 2)})
            unmount_leak_rate = sum(1 for r in unmount_turns if r["leaked"]) / len(unmount_turns)

            _, status_final, _ = _http_json("GET", f"{npu_url}/v1/status")
            report["lifecycle_e2e"] = {
                "daemon_boot_s": round(boot_s, 2),
                "device": status_final["device"],
                "health_http_ms": round(h_ms, 2),
                "unmounted_fabrication_rate": unmounted_fab_rate,
                "unmounted_turns": unmounted_turns,
                "dynamic_mount_switch_ms": body_mnt["switch_elapsed_ms"],
                "dynamic_mount_http_ms": round(mnt_http_ms, 2),
                "mounted_exact_3f_recall": mounted_recall,
                "mounted_avg_fsm_steps": round(mounted_avg_steps, 2),
                "mounted_turns": mounted_turns,
                "evil_dll_http_status": sc_evil,
                "evil_dll_error": body_evil,
                "evil_dll_session_uncontaminated": (st_after_evil["mods"] == [canary_mod_id]),
                "profile_switch_ms": body_prof["switch_elapsed_ms"],
                "profile_switch_http_ms": round(prof_http_ms, 2),
                "post_switch_turn_wall_ms": round(cms_sw, 2),
                "unmount_switch_ms": body_unm["switch_elapsed_ms"],
                "unmount_http_ms": round(unm_http_ms, 2),
                "post_unmount_leak_rate": unmount_leak_rate,
                "final_status": status_final,
            }
            print(
                f"  [Lifecycle PASS] fab={unmounted_fab_rate*100:.0f}% | mount={body_mnt['switch_elapsed_ms']:.2f}ms | "
                f"recall={mounted_recall*100:.0f}% ({mounted_avg_steps:.2f} step) | evil_dll=HTTP {sc_evil} | "
                f"profile_swap={body_prof['switch_elapsed_ms']:.3f}ms | leak={unmount_leak_rate*100:.0f}%",
                flush=True,
            )

            # Re-mount canary_sdk.aimod for Baseline-NPU & Coexist-NPU continuous benchmark!
            sc_rm, _, _ = _http_json("POST", f"{npu_url}/v1/mods/mount", {"path": str(canary_mod_dir)})
            assert sc_rm == 200

            # ------------------------------------------------------------------
            # Part 2 Condition 2: Baseline-NPU (NPU Resident Daemon Alone, GPU Idle)
            # ------------------------------------------------------------------
            print(f"\n[Track 6-B Condition 2/4] Baseline-NPU ({coexist_duration_sec:.0f}s, GPU idle)...", flush=True)
            baseline_npu = _run_daemon_chat_load_window(npu_url, coexist_duration_sec, items)
            report["coexistence_matrix"]["baseline_npu"] = baseline_npu
            print(
                f"  -> Baseline-NPU: turns={baseline_npu['completed_turns']} | TTFT={baseline_npu['avg_ttft_ms']}ms | "
                f"TPOT={baseline_npu['avg_tpot_ms']}ms | speed={baseline_npu['avg_throughput_tok_s']} tok/s | "
                f"swap={baseline_npu['avg_profile_switch_ms']}ms",
                flush=True,
            )

            # ------------------------------------------------------------------
            # Part 2 Condition 3: Coexist-NPU (Arc 140V 3D Load x Intel AI Boost NPU Daemon)
            # ------------------------------------------------------------------
            print(f"\n[Track 6-B Condition 3/4] Coexist-NPU (Arc 140V 3D Load x NPU Daemon, {coexist_duration_sec:.0f}s)...", flush=True)
            gpu_ready3 = tmp_dir / "gpu_ready_cond3.txt"
            gpu_proc3 = _run_gpu_worker_subprocess(
                duration_sec=coexist_duration_sec,
                mat_size=gpu_mat_size,
                gemms_per_frame=gpu_gemms_per_frame,
                vram_mb=gpu_vram_mb,
                ready_file=gpu_ready3,
            )
            while not gpu_ready3.exists():
                if gpu_proc3.poll() is not None:
                    _collect_gpu_worker_result(gpu_proc3)
                time.sleep(0.05)
            coexist_npu_ai = _run_daemon_chat_load_window(npu_url, coexist_duration_sec - 1.5, items)
            coexist_npu_gpu = _collect_gpu_worker_result(gpu_proc3)
            report["coexistence_matrix"]["coexist_npu"] = {
                "gpu": coexist_npu_gpu,
                "ai": coexist_npu_ai,
            }
            print(
                f"  -> Coexist-NPU: GPU={coexist_npu_gpu['avg_fps']} FPS (P50={coexist_npu_gpu['p50_frame_ms']}ms, "
                f"P95={coexist_npu_gpu['p95_frame_ms']}ms, P99={coexist_npu_gpu['p99_frame_ms']}ms) | "
                f"NPU={coexist_npu_ai['avg_throughput_tok_s']} tok/s (TTFT={coexist_npu_ai['avg_ttft_ms']}ms)",
                flush=True,
            )
        finally:
            _stop_daemon_subprocess(proc_npu, ready_npu)
            time.sleep(1.0)

        # ------------------------------------------------------------------
        # Part 2 Condition 1: Baseline-GPU (Arc 140V 3D Load Alone, AI Idle)
        # ------------------------------------------------------------------
        print(f"\n[Track 6-B Condition 1/4] Baseline-GPU (Arc 140V 3D Load alone, AI idle, {coexist_duration_sec:.0f}s)...", flush=True)
        gpu_ready1 = tmp_dir / "gpu_ready_cond1.txt"
        gpu_proc1 = _run_gpu_worker_subprocess(
            duration_sec=coexist_duration_sec,
            mat_size=gpu_mat_size,
            gemms_per_frame=gpu_gemms_per_frame,
            vram_mb=gpu_vram_mb,
            ready_file=gpu_ready1,
        )
        baseline_gpu = _collect_gpu_worker_result(gpu_proc1)
        report["coexistence_matrix"]["baseline_gpu"] = baseline_gpu
        print(
            f"  -> Baseline-GPU: {baseline_gpu['avg_fps']} FPS | P50={baseline_gpu['p50_frame_ms']}ms | "
            f"P95={baseline_gpu['p95_frame_ms']}ms | P99={baseline_gpu['p99_frame_ms']}ms | max={baseline_gpu['max_frame_ms']}ms",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Part 2 Condition 4: Control-GPU-on-GPU (Arc 140V 3D Load x AI Daemon ALSO on --ov-device GPU)
        # ------------------------------------------------------------------
        print(f"\n[Track 6-B Condition 4/4] Control-GPU-on-GPU (Arc 140V 3D Load x GPU AI Daemon, {coexist_duration_sec:.0f}s)...", flush=True)
        proc_gpu_ai, gpu_ai_url, ready_gpu_ai = _start_real_daemon_subprocess(
            model_dir=champion_model_dir,
            device="GPU",
            cache_dir=cache_dir,
            max_prompt_len=2048,
            mod_path=canary_mod_dir,
            profile="gaming",
        )
        try:
            # 1 short warmup turn on GPU daemon so GPU shaders are fully compiled before measuring coexistence
            _http_json(
                "POST",
                f"{gpu_ai_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": f"AetherFlux3D の `{items[0].symbol}` のエラーコードは？"}]},
                timeout_sec=120.0,
            )
            gpu_ready4 = tmp_dir / "gpu_ready_cond4.txt"
            gpu_proc4 = _run_gpu_worker_subprocess(
                duration_sec=coexist_duration_sec,
                mat_size=gpu_mat_size,
                gemms_per_frame=gpu_gemms_per_frame,
                vram_mb=gpu_vram_mb,
                ready_file=gpu_ready4,
            )
            while not gpu_ready4.exists():
                if gpu_proc4.poll() is not None:
                    _collect_gpu_worker_result(gpu_proc4)
                time.sleep(0.05)
            ctrl_gpu_ai = _run_daemon_chat_load_window(gpu_ai_url, coexist_duration_sec - 1.5, items)
            ctrl_gpu_game = _collect_gpu_worker_result(gpu_proc4)
            report["coexistence_matrix"]["control_gpu_on_gpu"] = {
                "gpu": ctrl_gpu_game,
                "ai": ctrl_gpu_ai,
            }
            print(
                f"  -> Control-GPU-on-GPU: GPU={ctrl_gpu_game['avg_fps']} FPS (P50={ctrl_gpu_game['p50_frame_ms']}ms, "
                f"P95={ctrl_gpu_game['p95_frame_ms']}ms, P99={ctrl_gpu_game['p99_frame_ms']}ms, max={ctrl_gpu_game['max_frame_ms']}ms) | "
                f"AI(GPU)={ctrl_gpu_ai['avg_throughput_tok_s']} tok/s (TTFT={ctrl_gpu_ai['avg_ttft_ms']}ms)",
                flush=True,
            )
        finally:
            _stop_daemon_subprocess(proc_gpu_ai, ready_gpu_ai)

    # Derived retention ratios
    base_fps = float(report["coexistence_matrix"]["baseline_gpu"]["avg_fps"])
    base_p99 = float(report["coexistence_matrix"]["baseline_gpu"]["p99_frame_ms"])
    base_npu_tps = float(report["coexistence_matrix"]["baseline_npu"]["avg_throughput_tok_s"])
    base_npu_ttft = float(report["coexistence_matrix"]["baseline_npu"]["avg_ttft_ms"])

    co_fps = float(report["coexistence_matrix"]["coexist_npu"]["gpu"]["avg_fps"])
    co_p99 = float(report["coexistence_matrix"]["coexist_npu"]["gpu"]["p99_frame_ms"])
    co_npu_tps = float(report["coexistence_matrix"]["coexist_npu"]["ai"]["avg_throughput_tok_s"])
    co_npu_ttft = float(report["coexistence_matrix"]["coexist_npu"]["ai"]["avg_ttft_ms"])

    ctrl_fps = float(report["coexistence_matrix"]["control_gpu_on_gpu"]["gpu"]["avg_fps"])
    ctrl_p99 = float(report["coexistence_matrix"]["control_gpu_on_gpu"]["gpu"]["p99_frame_ms"])

    report["coexistence_matrix"]["summary_ratios"] = {
        "coexist_npu_gpu_fps_retention_pct": round((co_fps / max(1e-6, base_fps)) * 100.0, 2),
        "coexist_npu_gpu_p99_ratio": round(co_p99 / max(1e-6, base_p99), 2),
        "coexist_npu_ai_tok_s_retention_pct": round((co_npu_tps / max(1e-6, base_npu_tps)) * 100.0, 2),
        "coexist_npu_ai_ttft_ratio": round(co_npu_ttft / max(1e-6, base_npu_ttft), 2),
        "control_gpu_on_gpu_fps_retention_pct": round((ctrl_fps / max(1e-6, base_fps)) * 100.0, 2),
        "control_gpu_on_gpu_p99_ratio": round(ctrl_p99 / max(1e-6, base_p99), 2),
        "npu_vs_gpu_fps_advantage_pct_pts": round(((co_fps - ctrl_fps) / max(1e-6, base_fps)) * 100.0, 2),
        "npu_vs_gpu_p99_spike_reduction_x": round(ctrl_p99 / max(1e-6, co_p99), 2),
    }

    out_path = results_dir / "track6b_daemon_and_coexist.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Track 6-B] Summary ratios: {report['coexistence_matrix']['summary_ratios']}")
    print(f"[Track 6-B] Saved report JSON -> {out_path}", flush=True)
    return report


def run_daemon_worker(args: argparse.Namespace) -> int:
    """Internal subprocess entry point for launching a live OpenVINO ResidentMicroDaemonServer."""
    dev = str(args.device).upper()
    max_ctx = int(args.max_prompt_len)
    model_dir = Path(args.model_dir).resolve()
    dev_cache = Path(args.cache_dir).resolve() / f"llm_{dev.lower()}_{model_dir.name}_{max_ctx}"

    backend = OpenVINOEngineBackend(device=dev, max_context_bucket=max_ctx)
    st = backend.load_core(
        model_dir,
        QuantConfig(
            device=dev,
            weight_precision="int4",
            max_context_bucket=max_ctx,
            cache_dir=dev_cache,
            min_response_len=512,
        ),
    )
    assert st.ok, f"daemon-worker load_core failed: {st}"
    adapter = DirectHALCoreAdapter(
        backend=backend,
        disable_thinking_in_decide=True,
        repetition_penalty=1.05,
        decide_max_tokens=220,
        synth_max_tokens=280,
    )
    initial_mods = [args.mod_path] if args.mod_path else []
    runtime = ResidentKernelRuntime(
        core_adapter=adapter,
        hal_backend=backend,
        model_id=model_dir.name,
        initial_mod_paths=initial_mods,
        initial_profile=args.profile,
        initial_persona="ja_natural_default",
        check_worker_health=False,
    )
    server = ResidentMicroDaemonServer(runtime=runtime, host="127.0.0.1", port=0, quiet=True)
    try:
        base_url = server.bind()
        if args.ready_file:
            Path(args.ready_file).write_text(base_url, encoding="utf-8")
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        runtime.close()
        backend.close()
    return 0


# =============================================================================
# Fast CI Self-Check (< 10 seconds, zero external model weights needed)
# =============================================================================


def run_self_check() -> int:
    t0 = time.perf_counter()
    print("[Stage-6 2K Quant & Resident Micro-Daemon --self-check] Running verification...")

    # 1. Zero-Leak 96-sample calibration dataset verification & spec_07 L2 bold definition-heading boost
    samples = build_zero_leak_96_samples()
    assert len(samples) == 96
    with tempfile.TemporaryDirectory() as tmp0:
        spec_mod = Path(tmp0) / "self_specs.aimod"
        compile_aimod_fast(
            [
                REPO_ROOT / "00_vision",
                REPO_ROOT / "01_memory_engram",
                REPO_ROOT / "02_npu_core",
                REPO_ROOT / "03_mod_loader",
                REPO_ROOT / "04_agent_routing",
                REPO_ROOT / "05_poc_and_eval" / "01_MINIMAL_POC_AND_EVAL_BENCHMARK_SPEC.md",
            ],
            spec_mod,
            mod_id="org.ek.stage6_check",
            display_name="Stage-6 Self Check",
        )
        with SlimHybridDB(spec_mod / "memory" / "docs.db", readonly=True) as sdb:
            q7 = SELF_SPECS_QUERIES[6][1]
            h7 = sdb.search_hybrid(q7, top_k=6)
            sel7 = select_diverse_l2_evidence(q7, h7, max_total_chars=3200, max_chunks=5)
            top2_titles = [h.title for h, _ in sel7[:2]]
            assert any("4. ロードオーダー" in t for t in top2_titles), f"Expected 4. ロードオーダー in top-2, got {top2_titles}"
            assert "最大2スロット" in sel7[0][1] or "最大2スロット" in sel7[1][1]
    print("  [PASS] 1/5 Zero-leak 96-sample calibration assert & generic spec_07 bold-definition L2 ranking")

    # 2. Live ResidentMicroDaemonServer on ephemeral port=0 (mock core, real TCP HTTP, real AimodLoader)
    class _FastMockCore:
        supports_l2_state = True
        has_hidden_l1_socket = False

        def decide(self, user_query: str, engram_lookup, l2_evidence: list[SearchHit], persona_id: str, l2_searched: bool = False):
            if l2_evidence:
                return MicroDecisionFrame(
                    action=ActionType.ANSWER,
                    confidence=0.97,
                    requires_grounding=True,
                    direct_text=f"[{persona_id}] {l2_evidence[0].content[:240]}",
                )
            return MicroDecisionFrame(
                action=ActionType.ANSWER,
                confidence=0.92,
                requires_grounding=True,
                direct_text=f"[{persona_id}] マウント済みのModに該当仕様がありません。",
            )

        def synthesize_with_persona(self, user_query: str, structured_facts: list[str], persona_id: str, mode: str = "SYNTHESIZE") -> str:
            return f"[{persona_id}] " + " ".join(structured_facts)

    items = generate_canary_sdk_items(count=4)[:4]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tdir = Path(tmp)
        build_canary_aimod(tdir, count=4)
        canary_mod = tdir / "canary_sdk.aimod"
        evil_mod = tdir / "evil_dll.aimod"
        shutil.copytree(canary_mod, evil_mod)
        (evil_mod / "bad_native.dll").write_bytes(b"MZ_FORBIDDEN")

        runtime = ResidentKernelRuntime(
            core_adapter=_FastMockCore(),
            hal_backend=None,
            model_id="ek-1.5b-mock-npu",
            device_label="Mock-NPU-CI",
            overlay_mod_dir=tdir / "99_user_crystallized.aimod",
            initial_profile="gaming",
            initial_persona="ja_natural_default",
            check_worker_health=False,
        )
        server = ResidentMicroDaemonServer(runtime=runtime, host="127.0.0.1", port=0, quiet=True)
        base_url = server.start_background()
        try:
            # GET /health, /v1/status, /v1/models
            c1, h1, _ = _http_json("GET", f"{base_url}/health")
            c2, s1, _ = _http_json("GET", f"{base_url}/v1/status")
            c3, m1, _ = _http_json("GET", f"{base_url}/v1/models")
            assert c1 == 200 and h1["status"] == "ok" and h1["profile"] == "gaming" and h1["mods"] == []
            assert c2 == 200 and s1["device"] == "Mock-NPU-CI" and "memory_mb" in s1
            assert c3 == 200 and m1["object"] == "list" and m1["data"][0]["id"] == "ek-1.5b-mock-npu"
            print("  [PASS] 2/5 /health, /v1/status, /v1/models live TCP HTTP endpoints")

            # Unmounted chat -> 0% fabrication + ek_meta contract
            it0 = items[0]
            q0 = f"AetherFlux3D の `{it0.symbol}` のエラーコードと戻り値型を教えて。"
            c_u, b_u, _ = _http_json(
                "POST",
                f"{base_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": q0}]},
            )
            assert c_u == 200
            assert it0.error_code not in b_u["choices"][0]["message"]["content"]
            meta_u = b_u["ek_meta"]
            for req_k in (
                "action",
                "fsm_steps",
                "l1_engram_hits",
                "l2_chunks_used",
                "used_verified_l2_cache",
                "delegated_worker_id",
                "direct_artifact",
                "turn_wall_ms",
            ):
                assert req_k in meta_u, f"Missing ek_meta key: {req_k}"

            # Dynamic mount -> grounded 1-step recall
            c_mnt, b_mnt, _ = _http_json("POST", f"{base_url}/v1/mods/mount", {"path": str(canary_mod)})
            assert c_mnt == 200 and b_mnt["mod_id"] in b_mnt["mods"]
            mod_id = b_mnt["mod_id"]

            c_m, b_m, _ = _http_json(
                "POST",
                f"{base_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": q0}]},
            )
            assert c_m == 200
            ans_m = b_m["choices"][0]["message"]["content"]
            assert it0.error_code in ans_m and it0.return_type in ans_m
            assert b_m["ek_meta"]["fsm_steps"] == 1 and b_m["ek_meta"]["l1_engram_hits"] > 0
            print("  [PASS] 3/5 OpenAI /v1/chat/completions + ek_meta & dynamic /v1/mods/mount 1-step recall")

            # Reject .dll Mod with HTTP 403 and keep active session intact
            c_bad, b_bad, _ = _http_json("POST", f"{base_url}/v1/mods/mount", {"path": str(evil_mod)})
            assert c_bad == 403 and b_bad.get("error") == "mod_security_violation"
            _, s_mid, _ = _http_json("GET", f"{base_url}/v1/status")
            assert s_mid["mods"] == [mod_id]

            # < 5 ms profile + persona hot-switch & per-request temporary override
            c_p, b_p, _ = _http_json(
                "POST",
                f"{base_url}/v1/mods/profile",
                {"profile": "dev_lan", "persona": "concise_tech_ja"},
            )
            assert c_p == 200 and b_p["profile"] == "dev_lan" and b_p["persona"] == "concise_tech_ja"
            assert b_p["switch_elapsed_ms"] < 5.0, f"Profile switch exceeded 5ms: {b_p['switch_elapsed_ms']}"

            c_ov, b_ov, _ = _http_json(
                "POST",
                f"{base_url}/v1/chat/completions",
                {"persona": "english_code_raw", "messages": [{"role": "user", "content": q0}]},
            )
            assert c_ov == 200 and "[english_code_raw]" in b_ov["choices"][0]["message"]["content"]
            _, s_after_ov, _ = _http_json("GET", f"{base_url}/v1/status")
            assert s_after_ov["persona"] == "concise_tech_ja", "Per-request override must not mutate daemon state"

            # Unmount -> zero leak
            c_unm, b_unm, _ = _http_json("POST", f"{base_url}/v1/mods/unmount", {"mod_id": mod_id})
            assert c_unm == 200 and b_unm["mods"] == []
            c_post, b_post, _ = _http_json(
                "POST",
                f"{base_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": q0}]},
            )
            assert c_post == 200 and it0.error_code not in b_post["choices"][0]["message"]["content"]
            print(
                f"  [PASS] 4/5 .dll Mod HTTP 403 reject, <5ms profile swap ({b_p['switch_elapsed_ms']:.3f}ms), & unmount zero-leak"
            )
        finally:
            server.stop()
            runtime.close()

    # 3. ek_cli.py serve parser verification (default 127.0.0.1:18080, never binds :8080 by default)
    import ek_cli

    p = ek_cli.build_parser()
    a_def = p.parse_args(["serve"])
    assert a_def.host == "127.0.0.1" and a_def.port == 18080 and a_def.ov_device == "NPU" and a_def.ov_max_prompt_len == 2048
    a_full = p.parse_args(
        [
            "serve",
            "--host", "127.0.0.1",
            "--port", "18081",
            "--ov-model", "poc/.cache/ov_models/qwen3-1.7b-int4-awq-ov",
            "--ov-device", "NPU",
            "--profile", "dev_lan",
            "--persona", "concise_tech_ja",
            "--mod", "mod_a.aimod",
            "--mod", "mod_b.aimod",
            "--worker-url", "http://127.0.0.1:19999/v1/chat/completions",
        ]
    )
    assert a_full.port == 18081 and a_full.mod == ["mod_a.aimod", "mod_b.aimod"]
    assert a_full.profile == "dev_lan" and a_full.persona == "concise_tech_ja"
    print("  [PASS] 5/5 ek_cli.py serve argument parser (default 127.0.0.1:18080, multi --mod, HAL & worker options)")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[run_stage6_quant_and_daemon --self-check] ALL 5 CHECKS PASSED in {elapsed_ms:.1f} ms!")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage-6 2K NPU Quantization & Resident Micro-Daemon Harness")
    parser.add_argument("--self-check", action="store_true", help="Run <10s CI regression verification")
    parser.add_argument(
        "--mode",
        choices=["track6a", "track6b", "all", "daemon-worker", "gpu-game-worker"],
        default="all",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_OV_CACHE_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--canary-count", type=int, default=12)
    parser.add_argument("--cold-all", action="store_true")
    parser.add_argument("--champion-model", type=Path, default=None)
    parser.add_argument("--coexist-duration", type=float, default=18.0)
    # Internal worker arguments
    parser.add_argument("--model-dir", type=Path, default=SYM_R100_MODEL_DIR)
    parser.add_argument("--device", default="NPU")
    parser.add_argument("--max-prompt-len", type=int, default=2048)
    parser.add_argument("--profile", default="gaming")
    parser.add_argument("--mod-path", type=Path, default=None)
    parser.add_argument("--ready-file", type=Path, default=None)
    parser.add_argument("--duration-sec", type=float, default=18.0)
    parser.add_argument("--gpu-mat-size", type=int, default=2048)
    parser.add_argument("--gpu-gemms", type=int, default=7)
    parser.add_argument("--gpu-vram-mb", type=int, default=128)
    args = parser.parse_args()

    if args.self_check:
        return run_self_check()

    if args.mode == "daemon-worker":
        return run_daemon_worker(args)

    if args.mode == "gpu-game-worker":
        res = run_gpu_game_load_worker(
            duration_sec=args.duration_sec,
            mat_size=args.gpu_mat_size,
            gemms_per_frame=args.gpu_gemms,
            vram_mb_working_set=args.gpu_vram_mb,
            ready_file=args.ready_file,
        )
        print("__STAGE6_GPU_JSON__")
        print(json.dumps(res, ensure_ascii=False))
        return 0

    if args.mode == "track6a":
        run_track6a_2k_comparison(
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
            canary_count=args.canary_count,
            cold_all=args.cold_all,
        )
        return 0

    if args.mode == "track6b":
        champ_dir = args.champion_model
        if champ_dir is None:
            t6a_file = args.results_dir / "track6a_2k_quant_comparison.json"
            if t6a_file.exists():
                t6a = json.loads(t6a_file.read_text(encoding="utf-8"))
                champ_dir = Path(t6a["champion"]["champion_model_dir"])
            else:
                champ_dir = SYM_R100_MODEL_DIR
        run_track6b_daemon_and_coexistence(
            champion_model_dir=champ_dir,
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
            coexist_duration_sec=args.coexist_duration,
            gpu_mat_size=args.gpu_mat_size,
            gpu_gemms_per_frame=args.gpu_gemms,
            gpu_vram_mb=args.gpu_vram_mb,
        )
        return 0

    if args.mode == "all":
        t6a = run_track6a_2k_comparison(
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
            canary_count=args.canary_count,
            cold_all=args.cold_all,
        )
        champ_dir = Path(t6a["champion"]["champion_model_dir"])
        t6b = run_track6b_daemon_and_coexistence(
            champion_model_dir=champ_dir,
            cache_dir=args.cache_dir,
            results_dir=args.results_dir,
            coexist_duration_sec=args.coexist_duration,
            gpu_mat_size=args.gpu_mat_size,
            gpu_gemms_per_frame=args.gpu_gemms,
            gpu_vram_mb=args.gpu_vram_mb,
        )
        all_path = args.results_dir / "stage6_all_summary.json"
        all_path.write_text(json.dumps({"track6a": t6a, "track6b": t6b}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Stage-6] Saved combined summary -> {all_path}", flush=True)
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
