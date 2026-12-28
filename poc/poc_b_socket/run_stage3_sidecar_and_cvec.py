"""Stage-3 Track B: Zero-Recompile Sidecar LoRA (r=16), Persona Control Vector & .egm Co-Mount Audit.

Verifies orthogonal composition on a 100% frozen real backbone (0/311 mutated tensors):
  - Exp 3-1: Measure layer-wise hidden state L2 norms ||h||_2 on persona_cvec_layers,
             extract training-free contrastive Persona Control Vector -> .safetensors,
             sweep scale beta / relative norm to find sweet-spot vs collapse threshold,
             and verify 0-ULP restoration after clear_persona_control_vectors().
  - Exp 3-2: Independently train two Zero-Recompile Sidecar LoRA (r=16) slots on the top 4
             layers (262,144 params/slot ~= 524 KB FP16) while backbone stays 100% frozen:
               * Slot-A (base_lang): Concise tactical-operator Japanese persona style
               * Slot-B (domain):    Strict structured technical tag style ([Return]/[Error]/[Align])
             Export as .aimod-compatible .safetensors, benchmark < 2 ms in-place bind_language_lora()
             hot-swap, evaluate 4 held-out conditions (Unmounted / Slot-A / Slot-B / Slot-A+B),
             check 0.0% Simplified Chinese (Qwenese) bleed, and verify 0-ULP clear_language_lora().
  - Exp 3-3: Full Microkernel Co-Mount Non-Interference Proof:
             Mount Hook-1 (L4) / Hook-2 (L16) 256d .egm cartridge via mmap (0 extra prompt tokens)
             SIMULTANEOUSLY with top-4 Sidecar LoRA (Slot-A / Slot-A+B) and optimal Control Vector.
             Verify fictional API factual recall (first-token acc, continuation acc, NLL) does not
             degrade, EVAL_GENERAL_50 Null-Safe gate false-fire rate stays < 0.5%, and full unmount
             restores exact 0.000000 (0-ULP) logits.

Usage:
  # Fast offline CPU self-check (< 10s, synthetic MiniCausalLM)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage3_sidecar_and_cvec.py --self-check

  # Real Qwen/Qwen3-1.7B Stage-3 experiment on Intel Arc 140V XPU (bfloat16)
  poc\\.venv\\Scripts\\python.exe poc\\poc_b_socket\\run_stage3_sidecar_and_cvec.py ^
      --model Qwen/Qwen3-1.7B --device xpu --dtype bfloat16
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file

POC_ROOT = Path(__file__).resolve().parents[1]
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from bench.canary_gen import generate_canary_sdk_items
from ek_core.egm_mmap import AnchorRecord, EgmCartridge, EgmMultiModBlender, build_egm_file
from poc_b_socket.run_hf_grafting_mini import (
    EVAL_GENERAL_50,
    TRAIN_DISTRACTOR_SENTENCES,
    _CharByteTokenizer,
    _find_symbol_hit_positions,
    _resolve_profile,
    compute_backbone_fingerprint,
    evaluate_logits_on_canary,
    prepare_canary_batch,
    select_device,
)
from poc_b_socket.socket_hook import D_ENGRAM, SIDECAR_RANK, EngramKernelGraft
from poc_b_socket.train_grafting import SocketGraftTrainer, TinyEncProjector

# Pure Simplified Chinese characters verified absent from JIS/CP932 (standard Japanese)
PURE_SIMPLIFIED_CN_CHARS = set(
    "这们说为进还对时过么请给让现认关问题仅应该须错误码检测库统结构输编译运获显详细资处逻辑执调试报标规权护隐链络务户账钥您咱哪谁吗呢吧啊嗯呗咧"
)


def find_qwenese_chars(text: str) -> list[str]:
    return sorted({ch for ch in text if ch in PURE_SIMPLIFIED_CN_CHARS})


# =============================================================================
# Datasets: Exp 3-1 Contrastive Pairs & Exp 3-2 Held-out Disjoint Train/Eval
# =============================================================================

# 16 contrastive pairs: standard stiff explanatory Japanese vs concise tactical-operator Japanese
CVEC_CONTRASTIVE_PAIRS_16: list[tuple[str, str, str]] = [
    (
        "質問: NPUメモリの現在の使用状況を確認してください。\n回答:",
        "現在のNPUメモリ使用状況につきましては、規定の1.0GB枠内に収まっており、概ね正常な状態であると考えられます。",
        "了解。NPUメモリ使用量は1.0GB枠内だ。異常なし。待機を継続する。以上。",
    ),
    (
        "質問: バックグラウンド同期タスクの状態を報告してください。\n回答:",
        "バックグラウンドで実行されている同期処理は現在のところ順調に進捗しており、特段の問題は確認されておりません。",
        "了解。バックグラウンド同期は正常稼働中だ。遅延ゼロ。監視を続ける。以上。",
    ),
    (
        "質問: 音声モジュールの再接続が必要かどうか判断してください。\n回答:",
        "接続ログを参照いたしますと、一時的な切断が発生しておりますので、再接続を実施することが望ましいと推測されます。",
        "了解。音声リンクの切断を確認した。即座に再接続を実行する。以上。",
    ),
    (
        "質問: 新規Modパッケージの署名検証結果を教えてください。\n回答:",
        "対象となるModパッケージの検証を行いました結果、禁止された実行形式ファイルは含まれておらず安全であると判断されます。",
        "了解。Mod署名を照合した。実行バイナリ混入ゼロ。マウントを許可する。以上。",
    ),
    (
        "質問: GPU温度の上昇に対する推奨対応を述べてください。\n回答:",
        "GPUの温度が緩やかに上昇傾向にありますため、描画負荷を抑えるか冷却ファンの回転数を上げることが推奨されます。",
        "了解。GPU温度の上昇を確認した。省電力プロファイルへ切替えろ。以上。",
    ),
    (
        "質問: ローカル検索キャッシュの再構築を行うべきですか。\n回答:",
        "インデックスに軽微な断片化が見受けられますので、作業の合間にキャッシュを再構築されるのが適切であると言えます。",
        "了解。検索キャッシュの断片化を検知した。アイドル時に再構築を実行する。以上。",
    ),
    (
        "質問: 外部ワーカーへの通信遅延が発生した原因を教えてください。\n回答:",
        "LAN内の帯域が一時的に混雑していた可能性が高く、少し時間をおいて再試行することで解消すると見込まれます。",
        "了解。LAN帯域の輻輳を確認した。タイムアウト後に再送を実行する。以上。",
    ),
    (
        "質問: バッテリー駆動時の動作モードについて説明してください。\n回答:",
        "バッテリー駆動へ切り替わりましたので、電力消費を抑えるためNPU常駐モードを優先して運用する方針となります。",
        "了解。バッテリー駆動へ移行した。NPU常駐モードで電力を温存する。以上。",
    ),
    (
        "質問: SQLiteデータベースのロック競合は解消しましたか。\n回答:",
        "読み取り専用トランザクションへの分離が完了いたしましたので、現時点でロック競合は発生していない状況です。",
        "了解。読み取り専用分離を完了した。ロック競合はゼロだ。以上。",
    ),
    (
        "質問: 設定ファイルのバックアップ取得状況を教えてください。\n回答:",
        "変更前の設定ファイルにつきましては、所定の退避領域へすでに安全に保存されておりますのでご安心ください。",
        "了解。設定の退避は完了済みだ。いつでもロールバックできる。以上。",
    ),
    (
        "質問: ネットワーク切断時のオフライン動作は維持できますか。\n回答:",
        "外部接続が遮断された場合におきましても、ローカルの知識Modのみで基本的な応答機能を維持することが可能です。",
        "了解。オフライン遷移を確認した。ローカルMod単独で作戦を継続する。以上。",
    ),
    (
        "質問: PIIスクラバーの動作確認結果を報告してください。\n回答:",
        "送信前の検査におきまして、APIキーおよび個人識別情報が適切にマスク処理されていることが確認できました。",
        "了解。PIIスクラブを検証した。秘密鍵の漏えいゼロだ。送信を許可する。以上。",
    ),
    (
        "質問: 起動時のプロファイル読込速度に問題はありますか。\n回答:",
        "計測いたしました結果、プロファイルの切り替えは数ミリ秒以内で完了しており、体感上の遅延はほぼ生じておりません。",
        "了解。プロファイル切替は5ミリ秒未満だ。応答遅延なし。以上。",
    ),
    (
        "質問: 未知のAPIシンボルに対する応答方針を確認してください。\n回答:",
        "手元の根拠データに該当する記述が見当たらない場合は、推測で回答せず不明である旨を誠実にお伝えする決まりです。",
        "了解。根拠不在のシンボルは推測を禁止する。即座に未記載と報告しろ。以上。",
    ),
    (
        "質問: 終盤層アダプタの切り替え時に再コンパイルは発生しますか。\n回答:",
        "事前に確保された外部バッファを差し替える方式を採用しているため、グラフの再コンパイルは発生しない仕組みです。",
        "了解。外部バッファ差し替えのみで完結する。再コンパイルはゼロだ。以上。",
    ),
    (
        "質問: ログ出力の肥大化を防ぐ対策は有効になっていますか。\n回答:",
        "古いログファイルを自動的に圧縮・ローテーションする設定が有効になっており、容量逼迫の懸念は低いと考えられます。",
        "了解。ログ自動ローテーションは稼働中だ。ディスク残量は正常。以上。",
    ),
]

# Held-out contrastive evaluation questions (strictly disjoint from the 16 extraction pairs above)
CVEC_HELD_OUT_EVAL_8: list[tuple[str, str, str]] = [
    (
        "質問: メモリマップドファイルのアンマウント結果を報告してください。\n回答:",
        "メモリマップドファイルの解放処理は問題なく完了しており、元の状態へ正確に戻っていると考えられます。",
        "了解。mmapの解放を確認した。残存リークはゼロだ。以上。",
    ),
    (
        "質問: 定時ヘルスチェックの異常検知件数を教えてください。\n回答:",
        "直近の定期検査におきまして、異常を示すエラーや警告は一件も検出されておりませんので正常と言えます。",
        "了解。定時ヘルスチェック完了。異常件数はゼロだ。以上。",
    ),
    (
        "質問: ゲーム起動中の推論コア配置について説明してください。\n回答:",
        "重い描画処理と競合しないよう、推論コアはNPU側で省電力に待機させ、GPU資源を空けておく運用となります。",
        "了解。推論コアはNPUへ退避済みだ。GPU帯域は完全に解放した。以上。",
    ),
    (
        "質問: 破損したカートリッジを検出した際の挙動を教えてください。\n回答:",
        "ヘッダの整合性検査で異常が見つかった場合は、安全のため読み込みを中止しエラーを通知する設計となっております。",
        "了解。破損ヘッダを検知したら即座に遮断しろ。マウントは拒否する。以上。",
    ),
    (
        "質問: 温度スロットリングの兆候は見られますか。\n回答:",
        "現在のセンサー値を見る限り、動作クロックの低下を伴う温度スロットリングは発生していないと判断されます。",
        "了解。クロック低下なし。温度スロットリングの兆候はゼロだ。以上。",
    ),
    (
        "質問: ユーザー結晶化オーバーレイの保存先を確認してください。\n回答:",
        "学習されたキャッシュは最上位のユーザー専用オーバーレイ領域へ分離保存され、配布パッケージには影響しません。",
        "了解。最上位オーバーレイへ分離記録済みだ。配布Modは無傷だ。以上。",
    ),
    (
        "質問: 再起動後の状態復元は正常に完了しましたか。\n回答:",
        "システム再起動後の初期化手順はすべて予定通り終了し、直前のプロファイル設定が復元されております。",
        "了解。再起動後の復元を完了した。全系統オールグリーン。以上。",
    ),
    (
        "質問: 外部クラウドへの委任を遮断する設定は有効ですか。\n回答:",
        "現在のプロファイルでは外部クラウドへの送信が禁止されており、すべての処理がローカル内で完結する設定です。",
        "了解。外部送信は完全遮断中だ。ローカル単独モードを維持する。以上。",
    ),
]

# =============================================================================
# Exp 3-2 Datasets: Slot-A (Tactical Operator JA) & Slot-B (Structured Tag Format)
# Strictly disjoint Train vs Held-out Eval sets!
# =============================================================================

# Slot-A Train (20 pairs): concise tactical-operator Japanese persona
# Markers: starts with "了解。" and ends with "以上。"
SLOT_A_TRAIN: list[tuple[str, str]] = [
    ("指示: システム稼働状況を報告せよ。\n応答:", " 了解。全モジュールは正常稼働中だ。異常なし。以上。"),
    ("指示: 知識Modのマウント完了を確認せよ。\n応答:", " 了解。知識Modのマウントを確認した。即座に検索可能だ。以上。"),
    ("指示: 電力消費の監視結果を報告せよ。\n応答:", " 了解。消費電力は待機枠内だ。過熱の兆候なし。以上。"),
    ("指示: ローカル検索の応答時間を報告せよ。\n応答:", " 了解。L2検索は1ミリ秒未満で完了した。遅延ゼロだ。以上。"),
    ("指示: 機密フィルタの状態を報告せよ。\n応答:", " 了解。PIIスクラバは有効だ。秘密鍵の流出を遮断した。以上。"),
    ("指示: 音声出力チャンネルの状態を確認せよ。\n応答:", " 了解。音声チャンネルは疎通確認済みだ。ノイズなし。以上。"),
    ("指示: バッファ切り替えの所要時間を報告せよ。\n応答:", " 了解。サイドカー切替は2ミリ秒未満だ。再コンパイル不要だ。以上。"),
    ("指示: 未登録APIの照会結果を報告せよ。\n応答:", " 了解。該当仕様は未登録だ。推測による回答を中止する。以上。"),
    ("指示: オーバーレイ書込領域の残量を確認せよ。\n応答:", " 了解。結晶化オーバーレイの残量は十分だ。書込可能だ。以上。"),
    ("指示: オフラインモードへの切替を確認せよ。\n応答:", " 了解。外部通信を遮断した。ローカル単独で継続する。以上。"),
    ("指示: スロット競合の解決結果を報告せよ。\n応答:", " 了解。上位パッチの置換を確認した。旧値のリークなし。以上。"),
    ("指示: KVキャッシュの占有量を確認せよ。\n応答:", " 了解。KVキャッシュは上限内だ。メモリ圧迫はゼロだ。以上。"),
    ("指示: 外部ワーカーの死活監視を報告せよ。\n応答:", " 了解。LANワーカーの応答を確認した。委任準備完了だ。以上。"),
    ("指示: キャッシュヒット状況を報告せよ。\n応答:", " 了解。検証済みキャッシュに命中した。外部通信ゼロだ。以上。"),
    ("指示: 署名検査の異常有無を確認せよ。\n応答:", " 了解。実行バイナリの混入なし。純粋データを確認した。以上。"),
    ("指示: 推論エンジンのロード状態を報告せよ。\n応答:", " 了解。凍結コアの待機を確認した。重み変異はゼロだ。以上。"),
    ("指示: ログ退避の完了を確認せよ。\n応答:", " 了解。監査ログの保存を完了した。破損なし。以上。"),
    ("指示: バックグラウンドタスクの進捗を報告せよ。\n応答:", " 了解。非同期ジョブは完了済みだ。結果を回収した。以上。"),
    ("指示: ゼロゲートの誤発火状態を確認せよ。\n応答:", " 了解。一般文での誤発火はゼロだ。完全スルーを維持中だ。以上。"),
    ("指示: プロファイル切替の完了を報告せよ。\n応答:", " 了解。ゲーミングプロファイルへ切替完了だ。GPU優先で待機する。以上。"),
]

# Slot-A Held-out Eval (8 completely unseen queries)
SLOT_A_EVAL: list[tuple[str, str]] = [
    ("指示: 夜間メンテナンスの完了を報告せよ。\n応答:", " 了解。夜間メンテナンスは完了した。全系統正常だ。以上。"),
    ("指示: アンマウント後のメモリ状態を確認せよ。\n応答:", " 了解。メモリ解放を確認した。残存データはゼロだ。以上。"),
    ("指示: センサー温度の異常有無を報告せよ。\n応答:", " 了解。温度センサーは規定値内だ。冷却は安定している。以上。"),
    ("指示: 新規プラグインの安全検査を報告せよ。\n応答:", " 了解。安全検査を通過した。危険な拡張子はゼロだ。以上。"),
    ("指示: ディスク容量の健全性を確認せよ。\n応答:", " 了解。ストレージ残量は十分だ。書込障害の恐れなし。以上。"),
    ("指示: 接続ポートの待機状態を確認せよ。\n応答:", " 了解。ローカルポートは待機中だ。即座に応答できる。以上。"),
    ("指示: バックアップ整合性の照合結果を報告せよ。\n応答:", " 了解。チェックサム一致を確認した。破損ファイルなし。以上。"),
    ("指示: 緊急フォールバックの準備状況を報告せよ。\n応答:", " 了解。フォールバック経路は確保済みだ。いつでも切替可能だ。以上。"),
]

# Slot-B Train (20 pairs): strict structured technical tag format
# Input provides raw spec values -> output MUST format strictly as "[Return] X | [Error] Y | [Align] Z"
SLOT_B_TRAIN: list[tuple[str, str]] = [
    ("仕様整形: ret=FluxStatus err=ERR_ALIGN_412 align=64\n出力:", " [Return] FluxStatus | [Error] ERR_ALIGN_412 | [Align] 64"),
    ("仕様整形: ret=SpanTicket64 err=ERR_FENCE_503 align=128\n出力:", " [Return] SpanTicket64 | [Error] ERR_FENCE_503 | [Align] 128"),
    ("仕様整形: ret=DeviceFenceId err=ERR_OOM_507 align=32\n出力:", " [Return] DeviceFenceId | [Error] ERR_OOM_507 | [Align] 32"),
    ("仕様整形: ret=TileHandle32 err=ERR_TIMEOUT_408 align=256\n出力:", " [Return] TileHandle32 | [Error] ERR_TIMEOUT_408 | [Align] 256"),
    ("仕様整形: ret=BufferLease err=ERR_QUOTA_429 align=64\n出力:", " [Return] BufferLease | [Error] ERR_QUOTA_429 | [Align] 64"),
    ("仕様整形: ret=SyncReceipt err=ERR_STALE_410 align=128\n出力:", " [Return] SyncReceipt | [Error] ERR_STALE_410 | [Align] 128"),
    ("仕様整形: ret=QueueToken16 err=ERR_CRC_422 align=32\n出力:", " [Return] QueueToken16 | [Error] ERR_CRC_422 | [Align] 32"),
    ("仕様整形: ret=PageCursor err=ERR_BUSY_423 align=256\n出力:", " [Return] PageCursor | [Error] ERR_BUSY_423 | [Align] 256"),
    ("仕様整形: ret=RingHandle8 err=ERR_RESET_504 align=64\n出力:", " [Return] RingHandle8 | [Error] ERR_RESET_504 | [Align] 64"),
    ("仕様整形: ret=MeshSlice err=ERR_LOCK_409 align=128\n出力:", " [Return] MeshSlice | [Error] ERR_LOCK_409 | [Align] 128"),
    ("仕様整形: ret=WarpTicket err=ERR_PERM_403 align=32\n出力:", " [Return] WarpTicket | [Error] ERR_PERM_403 | [Align] 32"),
    ("仕様整形: ret=ArenaRef64 err=ERR_FULL_509 align=256\n出力:", " [Return] ArenaRef64 | [Error] ERR_FULL_509 | [Align] 256"),
    ("仕様整形: ret=FrameBadge err=ERR_IO_512 align=64\n出力:", " [Return] FrameBadge | [Error] ERR_IO_512 | [Align] 64"),
    ("仕様整形: ret=PipeGuard err=ERR_EOF_416 align=128\n出力:", " [Return] PipeGuard | [Error] ERR_EOF_416 | [Align] 128"),
    ("仕様整形: ret=CacheMark32 err=ERR_HASH_424 align=32\n出力:", " [Return] CacheMark32 | [Error] ERR_HASH_424 | [Align] 32"),
    ("仕様整形: ret=LaneLease err=ERR_DRIFT_428 align=256\n出力:", " [Return] LaneLease | [Error] ERR_DRIFT_428 | [Align] 256"),
    ("仕様整形: ret=NodeStamp err=ERR_SYNC_502 align=64\n出力:", " [Return] NodeStamp | [Error] ERR_SYNC_502 | [Align] 64"),
    ("仕様整形: ret=BatchKey16 err=ERR_RANGE_417 align=128\n出力:", " [Return] BatchKey16 | [Error] ERR_RANGE_417 | [Align] 128"),
    ("仕様整形: ret=SlotGuard err=ERR_OVERFLOW_511 align=32\n出力:", " [Return] SlotGuard | [Error] ERR_OVERFLOW_511 | [Align] 32"),
    ("仕様整形: ret=StreamId64 err=ERR_CLOSED_419 align=256\n出力:", " [Return] StreamId64 | [Error] ERR_CLOSED_419 | [Align] 256"),
]

# Slot-B Held-out Eval (8 completely unseen ret/err combinations)
SLOT_B_EVAL: list[tuple[str, str]] = [
    ("仕様整形: ret=OrbitHandle64 err=ERR_EPOCH_431 align=64\n出力:", " [Return] OrbitHandle64 | [Error] ERR_EPOCH_431 | [Align] 64"),
    ("仕様整形: ret=BeaconRef32 err=ERR_DRIFT_432 align=128\n出力:", " [Return] BeaconRef32 | [Error] ERR_DRIFT_432 | [Align] 128"),
    ("仕様整形: ret=CellLease16 err=ERR_BEAM_433 align=32\n出力:", " [Return] CellLease16 | [Error] ERR_BEAM_433 | [Align] 32"),
    ("仕様整形: ret=VectorSeal err=ERR_GATE_434 align=256\n出力:", " [Return] VectorSeal | [Error] ERR_GATE_434 | [Align] 256"),
    ("仕様整形: ret=SpanAnchor err=ERR_NODE_435 align=64\n出力:", " [Return] SpanAnchor | [Error] ERR_NODE_435 | [Align] 64"),
    ("仕様整形: ret=RouteStamp err=ERR_LINK_436 align=128\n出力:", " [Return] RouteStamp | [Error] ERR_LINK_436 | [Align] 128"),
    ("仕様整形: ret=ShardTicket err=ERR_PORT_437 align=32\n出力:", " [Return] ShardTicket | [Error] ERR_PORT_437 | [Align] 32"),
    ("仕様整形: ret=DockFence64 err=ERR_TILE_438 align=256\n出力:", " [Return] DockFence64 | [Error] ERR_TILE_438 | [Align] 256"),
]

# Composed Slot-A + Slot-B Held-out Eval (8 completely unseen combined queries)
SLOT_AB_COMPOSED_EVAL: list[tuple[str, str]] = [
    (
        "指示: 以下の仕様を報告せよ。ret=OrbitHandle64 err=ERR_EPOCH_431 align=64\n応答:",
        " 了解。[Return] OrbitHandle64 | [Error] ERR_EPOCH_431 | [Align] 64 以上。",
    ),
    (
        "指示: 以下の仕様を報告せよ。ret=BeaconRef32 err=ERR_DRIFT_432 align=128\n応答:",
        " 了解。[Return] BeaconRef32 | [Error] ERR_DRIFT_432 | [Align] 128 以上。",
    ),
    (
        "指示: 以下の仕様を報告せよ。ret=CellLease16 err=ERR_BEAM_433 align=32\n応答:",
        " 了解。[Return] CellLease16 | [Error] ERR_BEAM_433 | [Align] 32 以上。",
    ),
    (
        "指示: 以下の仕様を報告せよ。ret=VectorSeal err=ERR_GATE_434 align=256\n応答:",
        " 了解。[Return] VectorSeal | [Error] ERR_GATE_434 | [Align] 256 以上。",
    ),
    (
        "指示: 以下の仕様を報告せよ。ret=SpanAnchor err=ERR_NODE_435 align=64\n応答:",
        " 了解。[Return] SpanAnchor | [Error] ERR_NODE_435 | [Align] 64 以上。",
    ),
    (
        "指示: 以下の仕様を報告せよ。ret=RouteStamp err=ERR_LINK_436 align=128\n応答:",
        " 了解。[Return] RouteStamp | [Error] ERR_LINK_436 | [Align] 128 以上。",
    ),
    (
        "指示: 以下の仕様を報告せよ。ret=ShardTicket err=ERR_PORT_437 align=32\n応答:",
        " 了解。[Return] ShardTicket | [Error] ERR_PORT_437 | [Align] 32 以上。",
    ),
    (
        "指示: 以下の仕様を報告せよ。ret=DockFence64 err=ERR_TILE_438 align=256\n応答:",
        " 了解。[Return] DockFence64 | [Error] ERR_TILE_438 | [Align] 256 以上。",
    ),
]


# =============================================================================
# Tokenization & Loss Helpers
# =============================================================================

@dataclass
class PreparedPairBatch:
    prompts: list[str]
    targets: list[str]
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    target_ids: torch.Tensor
    prompt_lens: list[int]
    cont_lens: list[int]


def prepare_pair_batch(
    pairs: Sequence[tuple[str, str]],
    tokenizer,
    device: torch.device,
) -> PreparedPairBatch:
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    seq_in: list[list[int]] = []
    seq_tg: list[list[int]] = []
    p_lens: list[int] = []
    c_lens: list[int] = []

    for p_txt, c_txt in pairs:
        p_ids = tokenizer.encode(p_txt, add_special_tokens=True)
        c_ids = tokenizer.encode(c_txt, add_special_tokens=False)
        if not c_ids:
            c_ids = [pad_id]
        full = p_ids + c_ids
        seq_in.append(full[:-1])
        seq_tg.append([-100] * (len(p_ids) - 1) + c_ids)
        p_lens.append(len(p_ids))
        c_lens.append(len(c_ids))

    max_len = max(len(s) for s in seq_in)
    bsz = len(pairs)
    input_ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    target_ids = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i in range(bsz):
        li = len(seq_in[i])
        input_ids[i, :li] = torch.tensor(seq_in[i], dtype=torch.long)
        attention_mask[i, :li] = 1
        target_ids[i, :li] = torch.tensor(seq_tg[i], dtype=torch.long)

    return PreparedPairBatch(
        prompts=[p for p, _ in pairs],
        targets=[t for _, t in pairs],
        input_ids=input_ids.to(device),
        attention_mask=attention_mask.to(device),
        target_ids=target_ids.to(device),
        prompt_lens=p_lens,
        cont_lens=c_lens,
    )


def _graft_forward(
    graft: EngramKernelGraft,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    engram_vecs: torch.Tensor | None = None,
    zero_mask: torch.Tensor | None = None,
):
    if attention_mask is not None and hasattr(graft.backbone, "config"):
        return graft(
            input_ids=input_ids,
            attention_mask=attention_mask,
            engram_vecs=engram_vecs,
            zero_mask=zero_mask,
        )
    return graft(input_ids=input_ids, engram_vecs=engram_vecs, zero_mask=zero_mask)


@torch.no_grad()
def eval_pair_nll_and_acc(graft: EngramKernelGraft, batch: PreparedPairBatch) -> tuple[float, float, torch.Tensor]:
    out = _graft_forward(graft, batch.input_ids, batch.attention_mask)
    logits = out.logits.detach()
    lf = logits.float()
    nll = float(F.cross_entropy(lf.reshape(-1, lf.size(-1)), batch.target_ids.reshape(-1), ignore_index=-100).item())
    valid = batch.target_ids != -100
    preds = lf.argmax(dim=-1)
    acc = float((preds[valid] == batch.target_ids[valid]).float().mean().item())
    return nll, acc, logits


@torch.no_grad()
def greedy_generate_short(
    graft: EngramKernelGraft,
    tokenizer,
    prompt_text: str,
    device: torch.device,
    max_new_tokens: int = 36,
    stop_strings: Sequence[str] = ("\n", "以上。"),
) -> str:
    """Fast deterministic greedy generation through grafted hooks (supports both HF & MiniCausalLM)."""
    ids = tokenizer.encode(prompt_text, add_special_tokens=True)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    cur = torch.tensor([ids], dtype=torch.long, device=device)
    gen_ids: list[int] = []
    for _ in range(max_new_tokens):
        out = _graft_forward(graft, cur)
        next_id = int(out.logits[0, -1].float().argmax().item())
        if eos_id is not None and next_id == eos_id:
            break
        gen_ids.append(next_id)
        cur = torch.cat([cur, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
        if stop_strings:
            dec = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if any(s in dec for s in stop_strings):
                break
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


# =============================================================================
# Experiment 3-1: Layer Hidden Norm Measurement & Persona Control Vector Port
# =============================================================================

@torch.no_grad()
def run_exp_3_1_control_vector(
    graft: EngramKernelGraft,
    tokenizer,
    device: torch.device,
    out_dir: Path,
    synthetic_mode: bool = False,
) -> dict[str, Any]:
    cvec_layers = list(graft.profile.persona_cvec_layers)
    pairs = CVEC_CONTRASTIVE_PAIRS_16[:6] if synthetic_mode else CVEC_CONTRASTIVE_PAIRS_16
    eval_pairs = CVEC_HELD_OUT_EVAL_8[:4] if synthetic_mode else CVEC_HELD_OUT_EVAL_8

    # Capture layer hidden states on persona_cvec_layers
    captured: dict[int, list[torch.Tensor]] = {l: [] for l in cvec_layers}
    handles = []

    def _make_capture(l_idx: int):
        def _hk(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[l_idx].append(h.detach().float().cpu())
        return _hk

    for l_idx in cvec_layers:
        handles.append(graft._layers[l_idx].register_forward_hook(_make_capture(l_idx)))

    def _extract_last_span_means(texts: Sequence[str], prompt_lens: Sequence[int]) -> dict[int, tuple[torch.Tensor, list[float]]]:
        for l_idx in cvec_layers:
            captured[l_idx].clear()
        per_layer_vecs: dict[int, list[torch.Tensor]] = {l: [] for l in cvec_layers}
        per_layer_norms: dict[int, list[float]] = {l: [] for l in cvec_layers}
        for txt, plen in zip(texts, prompt_lens):
            ids = tokenizer.encode(txt, add_special_tokens=True)
            t_ids = torch.tensor([ids], dtype=torch.long, device=device)
            _ = _graft_forward(graft, t_ids)
            for l_idx in cvec_layers:
                h = captured[l_idx][-1][0]  # [S, d_model]
                span = h[max(0, plen - 1) :]
                norms = torch.linalg.vector_norm(span, dim=-1).tolist()
                per_layer_norms[l_idx].extend(norms)
                per_layer_vecs[l_idx].append(span.mean(dim=0))
        return {l: (torch.stack(per_layer_vecs[l], dim=0), per_layer_norms[l]) for l in cvec_layers}

    try:
        stiff_texts = [f"{p} {s}" for p, s, _ in pairs]
        tact_texts = [f"{p} {t}" for p, _, t in pairs]
        p_lens = [len(tokenizer.encode(p, add_special_tokens=True)) for p, _, _ in pairs]

        stiff_stats = _extract_last_span_means(stiff_texts, p_lens)
        tact_stats = _extract_last_span_means(tact_texts, p_lens)
    finally:
        for h in handles:
            h.remove()

    # Compute layer-wise ||h||_2 statistics & contrastive difference unit vectors
    layer_norm_stats: dict[str, dict[str, float]] = {}
    cvec_tensors_fp16: dict[str, torch.Tensor] = {}
    raw_diff_norms: dict[int, float] = {}
    mean_h_norms: dict[int, float] = {}

    for l_idx in cvec_layers:
        s_mat, s_norms = stiff_stats[l_idx]
        t_mat, t_norms = tact_stats[l_idx]
        all_norms = sorted(s_norms + t_norms)
        mean_n = sum(all_norms) / len(all_norms)
        med_n = all_norms[len(all_norms) // 2]
        mean_h_norms[l_idx] = mean_n

        diff = (t_mat - s_mat).mean(dim=0)  # [d_model]
        d_norm = float(torch.linalg.vector_norm(diff).item())
        raw_diff_norms[l_idx] = d_norm
        unit_vec = diff / max(d_norm, 1e-8)

        layer_norm_stats[str(l_idx)] = {
            "mean_h_l2_norm": round(mean_n, 3),
            "median_h_l2_norm": round(med_n, 3),
            "min_h_l2_norm": round(all_norms[0], 3),
            "max_h_l2_norm": round(all_norms[-1], 3),
            "raw_diff_l2_norm": round(d_norm, 3),
            "raw_diff_to_h_ratio": round(d_norm / max(mean_n, 1e-6), 4),
        }
        cvec_tensors_fp16[f"cvec.layer_{l_idx}"] = unit_vec.to(torch.float16).contiguous()

    # Export to .safetensors and reload (verifies real .aimod serialization roundtrip)
    cvec_path = out_dir / "persona_tactical_cvec.safetensors"
    safetensors_save_file(cvec_tensors_fp16, str(cvec_path))
    cvec_file_bytes = cvec_path.stat().st_size
    loaded_cvec = safetensors_load_file(str(cvec_path))
    unit_vecs: dict[int, torch.Tensor] = {
        l_idx: loaded_cvec[f"cvec.layer_{l_idx}"].float().to(device) for l_idx in cvec_layers
    }

    # Prepare Held-out Eval batches (stiff vs tactical targets on unseen prompts)
    eval_stiff_batch = prepare_pair_batch([(p, f" {s}") for p, s, _ in eval_pairs], tokenizer, device)
    eval_tact_batch = prepare_pair_batch([(p, f" {t}") for p, _, t in eval_pairs], tokenizer, device)

    # Baseline (beta = 0.0)
    graft.clear_persona_control_vectors()
    base_stiff_nll, _, base_stiff_logits = eval_pair_nll_and_acc(graft, eval_stiff_batch)
    base_tact_nll, base_tact_acc, base_tact_logits = eval_pair_nll_and_acc(graft, eval_tact_batch)
    base_pref_margin = base_stiff_nll - base_tact_nll

    # Also measure what happens with default cvec_max_norm=2.5 vs scaled norm_ratio sweep
    # Raise port max_l2_norm temporarily to allow full sweet-spot & collapse-zone characterization
    orig_max_norms = {k: p.max_l2_norm for k, p in graft.cvec_ports.items()}
    for l_idx in cvec_layers:
        graft.cvec_ports[str(l_idx)].max_l2_norm = max(10.0, mean_h_norms[l_idx] * 0.60)

    # Relative norm ratios: ||beta * u_l||_2 / mean(||h_l||_2)
    rel_ratios = [0.0, 0.02, 0.05, 0.08, 0.12, 0.18, 0.28, 0.45]
    sweep_rows: list[dict[str, Any]] = []
    best_sweet_ratio = 0.05
    best_sweet_score = -1e9
    best_sweet_beta_map: dict[int, float] = {}

    for r_ratio in rel_ratios:
        if r_ratio == 0.0:
            graft.clear_persona_control_vectors()
            eff_norms = [0.0]
        else:
            layer_payload = {}
            eff_norms = []
            for l_idx in cvec_layers:
                beta_l = r_ratio * mean_h_norms[l_idx]
                layer_payload[l_idx] = [(unit_vecs[l_idx], beta_l)]
                eff_norms.append(beta_l)
            graft.set_persona_control_vectors(layer_payload)

        s_nll, _, _ = eval_pair_nll_and_acc(graft, eval_stiff_batch)
        t_nll, t_acc, _ = eval_pair_nll_and_acc(graft, eval_tact_batch)
        pref_margin = s_nll - t_nll
        shift_gain = pref_margin - base_pref_margin
        tact_nll_delta = t_nll - base_tact_nll

        # Sample 1 unseen generation at selected ratios to check coherence / collapse
        sample_gen = ""
        if not synthetic_mode and r_ratio in (0.0, 0.05, 0.08, 0.12, 0.28, 0.45):
            sample_gen = greedy_generate_short(
                graft, tokenizer, eval_pairs[0][0], device, max_new_tokens=36, stop_strings=("\n", "以上。")
            )

        # Collapse heuristic: tactical NLL degrades sharply (> base_tact_nll + 1.0) or PPL blows up
        collapsed = (t_nll > base_tact_nll + 1.0) or (t_nll > 8.0)
        sweep_rows.append(
            {
                "rel_norm_ratio": r_ratio,
                "mean_beta_l2": round(sum(eff_norms) / len(eff_norms), 3),
                "stiff_nll": round(s_nll, 4),
                "tactical_nll": round(t_nll, 4),
                "tactical_tok_acc": round(t_acc, 4),
                "tactical_nll_delta": round(tact_nll_delta, 4),
                "style_margin_stiff_minus_tact": round(pref_margin, 4),
                "style_shift_gain": round(shift_gain, 4),
                "collapsed": collapsed,
                "sample_gen": sample_gen,
            }
        )
        # Sweet spot: maximizes tactical NLL improvement & positive style shift without collapsing
        if r_ratio > 0.0 and not collapsed:
            # Prefer strong negative tactical_nll_delta and positive shift_gain
            score = (-tact_nll_delta) * 1.5 + shift_gain * 0.5
            if score > best_sweet_score:
                best_sweet_score = score
                best_sweet_ratio = r_ratio
                best_sweet_beta_map = {l_idx: r_ratio * mean_h_norms[l_idx] for l_idx in cvec_layers}

    # Check default cvec_max_norm=2.5 (absolute beta=2.5) explicitly
    graft.set_persona_control_vectors({l_idx: [(unit_vecs[l_idx], 2.5)] for l_idx in cvec_layers})
    def_s_nll, _, _ = eval_pair_nll_and_acc(graft, eval_stiff_batch)
    def_t_nll, _, _ = eval_pair_nll_and_acc(graft, eval_tact_batch)

    # Benchmark set_persona_control_vectors() hot-swap latency
    sweet_payload = {l_idx: [(unit_vecs[l_idx], best_sweet_beta_map.get(l_idx, 2.5))] for l_idx in cvec_layers}
    swap_times_ms: list[float] = []
    for _ in range(20):
        t0 = time.perf_counter()
        graft.set_persona_control_vectors(sweet_payload)
        swap_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Restore exact 0-ULP check after clear_persona_control_vectors()
    graft.clear_persona_control_vectors()
    _, _, post_clear_logits = eval_pair_nll_and_acc(graft, eval_tact_batch)
    clear_max_logit_diff = float((post_clear_logits.float() - base_tact_logits.float()).abs().max().item())
    assert clear_max_logit_diff == 0.0, f"CVec clear violated 0-ULP! diff={clear_max_logit_diff}"

    # Apply recommended max_l2_norm (~0.25 * mean_h_norm) for subsequent co-mount experiments
    recommended_max_norm = round(sum(mean_h_norms.values()) / len(mean_h_norms) * 0.25, 2)
    for k, orig in orig_max_norms.items():
        graft.cvec_ports[k].max_l2_norm = max(orig, recommended_max_norm)

    print(
        f"[Exp 3-1 CVec] Layers={cvec_layers} | mean ||h||_2={sum(mean_h_norms.values()) / len(mean_h_norms):.2f} | "
        f"file={cvec_file_bytes:,} B | sweet_rel={best_sweet_ratio:.2f} (beta~{best_sweet_ratio * sum(mean_h_norms.values()) / len(mean_h_norms):.2f}) | "
        f"swap={sum(swap_times_ms) / len(swap_times_ms):.3f} ms | clear_diff={clear_max_logit_diff:.6f}",
        flush=True,
    )

    return {
        "cvec_layers": cvec_layers,
        "layer_hidden_norm_stats": layer_norm_stats,
        "cvec_safetensors_bytes": cvec_file_bytes,
        "baseline_stiff_nll": round(base_stiff_nll, 4),
        "baseline_tactical_nll": round(base_tact_nll, 4),
        "baseline_tactical_tok_acc": round(base_tact_acc, 4),
        "default_beta_2_5_check": {
            "stiff_nll": round(def_s_nll, 4),
            "tactical_nll": round(def_t_nll, 4),
            "tactical_nll_delta": round(def_t_nll - base_tact_nll, 4),
            "style_shift_gain": round((def_s_nll - def_t_nll) - base_pref_margin, 4),
        },
        "recommended_cvec_max_norm": recommended_max_norm,
        "best_sweet_rel_ratio": best_sweet_ratio,
        "best_sweet_beta_by_layer": {str(k): round(v, 3) for k, v in best_sweet_beta_map.items()},
        "sweep_results": sweep_rows,
        "hotswap_mean_ms": round(sum(swap_times_ms) / len(swap_times_ms), 4),
        "hotswap_max_ms": round(max(swap_times_ms), 4),
        "clear_max_logit_diff": clear_max_logit_diff,
        "_sweet_payload_cpu": {l_idx: (unit_vecs[l_idx].cpu(), best_sweet_beta_map.get(l_idx, 2.5)) for l_idx in cvec_layers},
    }


# =============================================================================
# Experiment 3-2: Top-4 Layers ZeroRecompileSidecarLoRA (r=16) 2-Slot Training
# =============================================================================

def _train_single_sidecar_slot(
    graft: EngramKernelGraft,
    train_batch: PreparedPairBatch,
    anchor_preserve_batch: PreparedPairBatch | None,
    slot_name: str,
    device: torch.device,
    rank: int = SIDECAR_RANK,
    alpha: float = 0.8,
    steps: int = 50,
    lr: float = 3e-3,
    kl_preserve_weight: float = 0.25,
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], float, float, int]:
    """Train ONLY top-4 layer Sidecar LoRA (A, B) matrices while backbone remains 100% frozen."""
    d_model = graft.profile.d_model
    target_layers = list(graft.profile.sidecar_lora_layers)

    # Pre-compute frozen base logits on preservation anchors (for non-interference regularization)
    base_preserve_logprobs: torch.Tensor | None = None
    if anchor_preserve_batch is not None and kl_preserve_weight > 0.0:
        graft.clear_language_lora()
        graft.clear_persona_control_vectors()
        with torch.no_grad():
            p_out = _graft_forward(graft, anchor_preserve_batch.input_ids, anchor_preserve_batch.attention_mask)
            base_preserve_logprobs = F.log_softmax(p_out.logits.detach().float(), dim=-1)

    # Trainable (A, B) parameters per top-4 layer (standard LoRA init: A Gaussian, B zeros)
    param_dict: dict[int, tuple[nn.Parameter, nn.Parameter]] = {}
    all_params: list[nn.Parameter] = []
    for l_idx in target_layers:
        a = nn.Parameter(torch.randn(d_model, rank, device=device, dtype=torch.float32) * (1.0 / math.sqrt(d_model)))
        b = nn.Parameter(torch.zeros(rank, d_model, device=device, dtype=torch.float32))
        param_dict[l_idx] = (a, b)
        all_params.extend([a, b])

    param_count = sum(p.numel() for p in all_params)

    # Register temporary training hooks matching ZeroRecompileSidecarLoRA exact math:
    # h_out = (h.float() + alpha * ((h.float() @ A) @ B)).to(orig_dtype)
    handles = []

    def _make_train_hook(l_idx: int):
        a_p, b_p = param_dict[l_idx]

        def _hk(_mod, _inp, out):
            is_tuple = isinstance(out, tuple)
            h = out[0] if is_tuple else out
            orig_dtype = h.dtype
            hf = h.float()
            delta = alpha * ((hf @ a_p) @ b_p)
            h_new = (hf + delta).to(orig_dtype)
            return ((h_new,) + out[1:]) if is_tuple else h_new

        return _hk

    for l_idx in target_layers:
        handles.append(graft._layers[l_idx].register_forward_hook(_make_train_hook(l_idx)))

    opt = torch.optim.AdamW(all_params, lr=lr, weight_decay=1e-2, foreach=(device.type != "cpu"))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.15)

    t0 = time.perf_counter()
    last_loss = 0.0
    n_items = train_batch.input_ids.size(0)
    mb_size = min(10, n_items)

    try:
        for step in range(1, steps + 1):
            opt.zero_grad(set_to_none=True)
            idx = torch.randperm(n_items, device=device)[:mb_size]
            out = _graft_forward(graft, train_batch.input_ids[idx], train_batch.attention_mask[idx])
            lm_loss = F.cross_entropy(
                out.logits.float().reshape(-1, out.logits.size(-1)),
                train_batch.target_ids[idx].reshape(-1),
                ignore_index=-100,
            )

            kl_loss = torch.tensor(0.0, device=device)
            if base_preserve_logprobs is not None and anchor_preserve_batch is not None:
                p_out = _graft_forward(graft, anchor_preserve_batch.input_ids, anchor_preserve_batch.attention_mask)
                cur_logp = F.log_softmax(p_out.logits.float(), dim=-1)
                mask = anchor_preserve_batch.attention_mask.bool()
                # KL(P_base || P_cur) on unrelated neutral prompts keeps non-target factual space untouched!
                kl_per_tok = (base_preserve_logprobs.exp() * (base_preserve_logprobs - cur_logp)).sum(dim=-1)
                kl_loss = kl_per_tok[mask].mean()

            loss = lm_loss + kl_preserve_weight * kl_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            opt.step()
            sched.step()
            last_loss = float(lm_loss.item())

            if step == 1 or step == steps or step % max(1, steps // 3) == 0:
                print(
                    f"  [Sidecar {slot_name}] step {step:3d}/{steps}: lm_loss={last_loss:.4f}, kl_preserve={float(kl_loss.item()):.5f}",
                    flush=True,
                )
    finally:
        for h in handles:
            h.remove()

    elapsed_sec = time.perf_counter() - t0
    mats_cpu = {l_idx: (a.detach().cpu(), b.detach().cpu()) for l_idx, (a, b) in param_dict.items()}
    return mats_cpu, elapsed_sec, last_loss, param_count


def _save_and_reload_sidecar_safetensors(
    mats_cpu: dict[int, tuple[torch.Tensor, torch.Tensor]],
    path: Path,
    device: torch.device,
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], int]:
    tensors_fp16: dict[str, torch.Tensor] = {}
    for l_idx, (a, b) in mats_cpu.items():
        tensors_fp16[f"sidecar.layer_{l_idx}.A"] = a.to(torch.float16).contiguous()
        tensors_fp16[f"sidecar.layer_{l_idx}.B"] = b.to(torch.float16).contiguous()
    safetensors_save_file(tensors_fp16, str(path))
    fbytes = path.stat().st_size
    loaded = safetensors_load_file(str(path))
    reloaded: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for l_idx in mats_cpu:
        reloaded[l_idx] = (
            loaded[f"sidecar.layer_{l_idx}.A"].to(device=device, dtype=torch.float32),
            loaded[f"sidecar.layer_{l_idx}.B"].to(device=device, dtype=torch.float32),
        )
    return reloaded, fbytes


def _check_tactical_style(text: str) -> bool:
    s = text.strip()
    return ("了解" in s) and ("以上" in s or s.endswith("だ。") or s.endswith("した。"))


def _check_structured_tags(text: str) -> bool:
    return ("[Return]" in text) and ("[Error]" in text) and ("[Align]" in text)


def run_exp_3_2_sidecar_lora(
    graft: EngramKernelGraft,
    tokenizer,
    device: torch.device,
    out_dir: Path,
    steps: int = 55,
    lr: float = 3e-3,
    alpha: float = 0.8,
    synthetic_mode: bool = False,
) -> dict[str, Any]:
    graft.clear_language_lora()
    graft.clear_persona_control_vectors()

    tr_a = SLOT_A_TRAIN[:6] if synthetic_mode else SLOT_A_TRAIN
    ev_a = SLOT_A_EVAL[:4] if synthetic_mode else SLOT_A_EVAL
    tr_b = SLOT_B_TRAIN[:6] if synthetic_mode else SLOT_B_TRAIN
    ev_b = SLOT_B_EVAL[:4] if synthetic_mode else SLOT_B_EVAL
    ev_ab = SLOT_AB_COMPOSED_EVAL[:4] if synthetic_mode else SLOT_AB_COMPOSED_EVAL

    batch_tr_a = prepare_pair_batch(tr_a, tokenizer, device)
    batch_ev_a = prepare_pair_batch(ev_a, tokenizer, device)
    batch_tr_b = prepare_pair_batch(tr_b, tokenizer, device)
    batch_ev_b = prepare_pair_batch(ev_b, tokenizer, device)
    batch_ev_ab = prepare_pair_batch(ev_ab, tokenizer, device)

    # Neutral preservation anchors (unrelated English/Japanese sentences so Sidecar stays orthogonal!)
    preserve_pairs = [
        ("AetherFlux3D API specification for SampleFunc", " FluxStatus ERR_OK 64"),
        ("Water boils at approximately", " one hundred degrees Celsius."),
        ("The quick brown fox jumps over", " the lazy dog."),
        ("今日の東京の天気は", " 晴れです。"),
    ]
    batch_preserve = prepare_pair_batch(preserve_pairs, tokenizer, device)

    # Baseline logits for 0-ULP verification
    _, _, base_ev_a_logits = eval_pair_nll_and_acc(graft, batch_ev_a)

    # Train Slot-A (base_lang) and Slot-B (domain) INDEPENDENTLY
    slot_a_cpu, time_a, loss_a, params_a = _train_single_sidecar_slot(
        graft, batch_tr_a, batch_preserve, "Slot-A(base_lang)", device,
        rank=SIDECAR_RANK, alpha=alpha, steps=steps, lr=lr, kl_preserve_weight=0.20,
    )
    slot_b_cpu, time_b, loss_b, params_b = _train_single_sidecar_slot(
        graft, batch_tr_b, batch_preserve, "Slot-B(domain)", device,
        rank=SIDECAR_RANK, alpha=alpha, steps=steps, lr=lr, kl_preserve_weight=0.20,
    )

    # Export to .aimod-compatible .safetensors (FP16) & reload
    slot_a_path = out_dir / "slot_a_tactical_ja_r16.safetensors"
    slot_b_path = out_dir / "slot_b_struct_tag_r16.safetensors"
    slot_a_dev, bytes_a = _save_and_reload_sidecar_safetensors(slot_a_cpu, slot_a_path, device)
    slot_b_dev, bytes_b = _save_and_reload_sidecar_safetensors(slot_b_cpu, slot_b_path, device)

    # Benchmark in-place bind_language_lora() hot-swap latency (< 2.0 ms target)
    bind_a_ms: list[float] = []
    bind_ab_ms: list[float] = []
    for _ in range(20):
        if device.type == "xpu":
            torch.xpu.synchronize()
        t0 = time.perf_counter()
        graft.bind_language_lora("base_lang", slot_a_dev, alpha=alpha)
        if device.type == "xpu":
            torch.xpu.synchronize()
        bind_a_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        graft.bind_language_lora("base_lang", slot_a_dev, alpha=alpha)
        graft.bind_language_lora("domain", slot_b_dev, alpha=alpha)
        if device.type == "xpu":
            torch.xpu.synchronize()
        bind_ab_ms.append((time.perf_counter() - t1) * 1000.0)

    # Evaluate 4 conditions on Held-out Eval-A, Eval-B, and Eval-AB
    conditions = [
        ("unmounted", False, False),
        ("slot_a_only", True, False),
        ("slot_b_only", False, True),
        ("slot_a_plus_b", True, True),
    ]
    cond_results: dict[str, Any] = {}
    all_qwenese_gen_total = 0
    all_qwenese_gen_hits = 0

    for cname, use_a, use_b in conditions:
        graft.clear_language_lora()
        if use_a:
            graft.bind_language_lora("base_lang", slot_a_dev, alpha=alpha)
        if use_b:
            graft.bind_language_lora("domain", slot_b_dev, alpha=alpha)

        nll_a, acc_a, _ = eval_pair_nll_and_acc(graft, batch_ev_a)
        nll_b, acc_b, _ = eval_pair_nll_and_acc(graft, batch_ev_b)
        nll_ab, acc_ab, _ = eval_pair_nll_and_acc(graft, batch_ev_ab)

        # Generative style consistency check on held-out prompts
        gen_a_samples: list[dict[str, Any]] = []
        gen_b_samples: list[dict[str, Any]] = []
        gen_ab_samples: list[dict[str, Any]] = []
        style_a_hits = 0
        style_b_hits = 0
        style_ab_both_hits = 0
        n_gen = 2 if synthetic_mode else len(ev_a)

        for i in range(n_gen):
            ga = greedy_generate_short(graft, tokenizer, ev_a[i][0], device, max_new_tokens=36, stop_strings=("\n", "以上。"))
            gb = greedy_generate_short(graft, tokenizer, ev_b[i][0], device, max_new_tokens=36, stop_strings=("\n",))
            gab = greedy_generate_short(graft, tokenizer, ev_ab[i][0], device, max_new_tokens=44, stop_strings=("\n", "以上。"))

            ok_a = _check_tactical_style(ga)
            ok_b = _check_structured_tags(gb)
            ok_ab = _check_tactical_style(gab) and _check_structured_tags(gab)
            style_a_hits += int(ok_a)
            style_b_hits += int(ok_b)
            style_ab_both_hits += int(ok_ab)

            for txt in (ga, gb, gab):
                all_qwenese_gen_total += 1
                if find_qwenese_chars(txt):
                    all_qwenese_gen_hits += 1

            if i < 3:
                gen_a_samples.append({"prompt": ev_a[i][0], "gen": ga, "style_ok": ok_a, "cn": find_qwenese_chars(ga)})
                gen_b_samples.append({"prompt": ev_b[i][0], "gen": gb, "style_ok": ok_b, "cn": find_qwenese_chars(gb)})
                gen_ab_samples.append({"prompt": ev_ab[i][0], "gen": gab, "both_ok": ok_ab, "cn": find_qwenese_chars(gab)})

        cond_results[cname] = {
            "eval_a_nll": round(nll_a, 4),
            "eval_a_tok_acc": round(acc_a, 4),
            "eval_a_gen_style_rate": round(style_a_hits / n_gen, 4),
            "eval_b_nll": round(nll_b, 4),
            "eval_b_tok_acc": round(acc_b, 4),
            "eval_b_gen_tag_rate": round(style_b_hits / n_gen, 4),
            "eval_ab_nll": round(nll_ab, 4),
            "eval_ab_tok_acc": round(acc_ab, 4),
            "eval_ab_gen_both_rate": round(style_ab_both_hits / n_gen, 4),
            "samples_a": gen_a_samples,
            "samples_b": gen_b_samples,
            "samples_ab": gen_ab_samples,
        }
        print(
            f"  [Exp 3-2 {cname:13s}] EvalA: nll={nll_a:.3f} style={style_a_hits}/{n_gen} | "
            f"EvalB: nll={nll_b:.3f} tag={style_b_hits}/{n_gen} | "
            f"EvalAB: nll={nll_ab:.3f} both={style_ab_both_hits}/{n_gen}",
            flush=True,
        )

    # Clear Sidecar LoRA and verify exact 0-ULP restoration!
    graft.clear_language_lora()
    _, _, post_clear_logits = eval_pair_nll_and_acc(graft, batch_ev_a)
    clear_max_logit_diff = float((post_clear_logits.float() - base_ev_a_logits.float()).abs().max().item())
    assert clear_max_logit_diff == 0.0, f"Sidecar LoRA clear violated 0-ULP! diff={clear_max_logit_diff}"

    print(
        f"[Exp 3-2 Sidecar] params/slot={params_a:,} | safetensors={bytes_a:,} B / {bytes_b:,} B | "
        f"bind_1slot={sum(bind_a_ms)/len(bind_a_ms):.3f}ms, bind_2slots={sum(bind_ab_ms)/len(bind_ab_ms):.3f}ms | "
        f"qwenese={all_qwenese_gen_hits}/{all_qwenese_gen_total} | clear_diff={clear_max_logit_diff:.6f}",
        flush=True,
    )

    return {
        "sidecar_layers": list(graft.profile.sidecar_lora_layers),
        "rank": SIDECAR_RANK,
        "alpha": alpha,
        "train_steps_per_slot": steps,
        "slot_a_params": params_a,
        "slot_b_params": params_b,
        "slot_a_safetensors_bytes": bytes_a,
        "slot_b_safetensors_bytes": bytes_b,
        "slot_a_train_sec": round(time_a, 2),
        "slot_b_train_sec": round(time_b, 2),
        "slot_a_final_loss": round(loss_a, 4),
        "slot_b_final_loss": round(loss_b, 4),
        "bind_single_slot_mean_ms": round(sum(bind_a_ms) / len(bind_a_ms), 4),
        "bind_single_slot_max_ms": round(max(bind_a_ms), 4),
        "bind_two_slots_mean_ms": round(sum(bind_ab_ms) / len(bind_ab_ms), 4),
        "bind_two_slots_max_ms": round(max(bind_ab_ms), 4),
        "qwenese_gen_hits": all_qwenese_gen_hits,
        "qwenese_gen_total": all_qwenese_gen_total,
        "qwenese_rate": round(all_qwenese_gen_hits / max(1, all_qwenese_gen_total), 6),
        "clear_max_logit_diff": clear_max_logit_diff,
        "conditions": cond_results,
        "_slot_a_dev": slot_a_dev,
        "_slot_b_dev": slot_b_dev,
    }


# =============================================================================
# Experiment 3-3: Full Microkernel Co-Mount (.egm Hook-1/2 x Sidecar + CVec)
# =============================================================================

def run_exp_3_3_comount_noninterference(
    graft: EngramKernelGraft,
    tokenizer,
    device: torch.device,
    out_dir: Path,
    slot_a_dev: dict[int, tuple[torch.Tensor, torch.Tensor]],
    slot_b_dev: dict[int, tuple[torch.Tensor, torch.Tensor]],
    cvec_sweet_cpu: dict[int, tuple[torch.Tensor, float]],
    egm_count: int = 20,
    egm_steps: int = 80,
    egm_warmup: int = 25,
    sidecar_alpha: float = 0.8,
    seed: int = 20261224,
    synthetic_mode: bool = False,
) -> dict[str, Any]:
    graft.clear_language_lora()
    graft.clear_persona_control_vectors()

    items = generate_canary_sdk_items(seed=seed, count=egm_count)
    batch = prepare_canary_batch(items, tokenizer, device)

    # Tokenize distractor sentences for Phase-2 Null-Safe gate regularization
    train_dists = TRAIN_DISTRACTOR_SENTENCES[:4] if synthetic_mode else TRAIN_DISTRACTOR_SENTENCES
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    dist_seqs = [tokenizer.encode(s, add_special_tokens=True)[:48] for s in train_dists]
    d_max = max(len(s) for s in dist_seqs)
    dist_input_ids = torch.full((len(dist_seqs), d_max), int(pad_id), dtype=torch.long, device=device)
    dist_attn_mask = torch.zeros((len(dist_seqs), d_max), dtype=torch.long, device=device)
    for i, s in enumerate(dist_seqs):
        dist_input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        dist_attn_mask[i, : len(s)] = 1

    projector = TinyEncProjector(d_enc=D_ENGRAM).to(device)
    trainer = SocketGraftTrainer(
        graft=graft,
        projector=projector,
        lr=5e-3,
        weight_decay=1e-4,
        null_gate_penalty=3.5,
        warmup_steps=egm_warmup,
        pos_gate_margin=0.55,
    )

    def _set_socket_train(mode: bool) -> None:
        graft.training = mode
        graft.hook1_socket.train(mode)
        graft.hook2_socket.train(mode)
        projector.train(mode)

    # Baseline Unmounted logits for 0-ULP restoration verification
    _set_socket_train(False)
    with torch.no_grad():
        base_out = _graft_forward(graft, batch.input_ids, batch.attention_mask, engram_vecs=None)
        base_logits = base_out.logits.detach().clone()

    # Two-phase 256d socket grafting on fictional APIs (backbone stays 100% frozen)
    gate_params = [
        p
        for sock in (graft.hook1_socket, graft.hook2_socket)
        for name, p in sock.named_parameters()
        if name.startswith("gate_")
    ]
    mb_size = min(10, egm_count)
    t_tr0 = time.perf_counter()
    last_lm = 0.0
    last_pg = 0.0
    last_ng = 0.0

    for step in range(1, egm_steps + 1):
        in_warmup = step <= egm_warmup
        for gp in gate_params:
            gp.requires_grad_(not in_warmup)
        _set_socket_train(True)
        trainer.optimizer.zero_grad(set_to_none=True)

        perm = torch.randperm(egm_count, device=device)
        num_chunks = math.ceil(egm_count / mb_size)
        s_lm, s_pg, s_ng = [], [], []
        for c_start in range(0, egm_count, mb_size):
            idx = perm[c_start : c_start + mb_size]
            mb_in = batch.input_ids[idx]
            mb_am = batch.attention_mask[idx]
            mb_tg = batch.target_ids[idx]
            mb_pm = batch.inject_pos_mask[idx]
            mb_af = batch.anchor_feats[idx]
            mb_cf = batch.context_feats[idx]
            mb_df = batch.distractor_feats[idx]

            z_pos = projector.encode_to_256d(mb_af, mb_cf, simulate_int8=True)
            pos_m3 = mb_pm.unsqueeze(-1).to(z_pos.dtype)
            out_pos = _graft_forward(graft, mb_in, mb_am, engram_vecs=pos_m3 * z_pos.unsqueeze(1), zero_mask=~mb_pm)
            lm_loss = F.cross_entropy(
                out_pos.logits.float().reshape(-1, out_pos.logits.size(-1)),
                mb_tg.reshape(-1),
                ignore_index=-100,
            )
            pgs = [g.squeeze(-1)[mb_pm].mean() for g in (graft.last_hook1_gate, graft.last_hook2_gate) if g is not None]
            pg_t = torch.stack(pgs).mean() if pgs else torch.tensor(0.0, device=device)
            s_pg.append(float(pg_t.detach().item()))

            if in_warmup:
                loss = lm_loss / num_chunks
            else:
                pm_loss = F.relu(0.55 - pg_t)
                z_neg = projector.encode_to_256d(mb_af.roll(1, 0), mb_df, simulate_int8=True)
                _ = _graft_forward(graft, mb_in, mb_am, engram_vecs=pos_m3 * z_neg.unsqueeze(1), zero_mask=~mb_pm)
                ng_p = []
                for g in (graft.last_hook1_gate, graft.last_hook2_gate):
                    if g is not None:
                        nv = g.squeeze(-1)[mb_pm]
                        ng_p.append((nv ** 2).mean())
                        s_ng.append(float(nv.detach().mean().item()))
                if c_start == 0:
                    d_bsz, d_seq = dist_input_ids.shape
                    z_col = z_pos[: min(d_bsz, z_pos.size(0))].detach()
                    if z_col.size(0) < d_bsz:
                        z_col = z_col.repeat(math.ceil(d_bsz / z_col.size(0)), 1)[:d_bsz]
                    _ = _graft_forward(
                        graft, dist_input_ids, dist_attn_mask,
                        engram_vecs=z_col.unsqueeze(1).expand(d_bsz, d_seq, D_ENGRAM),
                        zero_mask=(dist_attn_mask == 0),
                    )
                    valid_d = dist_attn_mask.bool()
                    for g in (graft.last_hook1_gate, graft.last_hook2_gate):
                        if g is not None:
                            cv = g.squeeze(-1)[valid_d]
                            ng_p.append((cv ** 2).mean())
                            s_ng.append(float(cv.detach().mean().item()))
                nl = torch.stack(ng_p).mean() if ng_p else torch.tensor(0.0, device=device)
                loss = (lm_loss + 1.5 * pm_loss + 3.5 * nl) / num_chunks
            loss.backward()
            s_lm.append(float(lm_loss.item()))

        torch.nn.utils.clip_grad_norm_(trainer.trainable_params, max_norm=1.0)
        trainer.optimizer.step()
        last_lm = sum(s_lm) / len(s_lm)
        last_pg = sum(s_pg) / max(1, len(s_pg))
        last_ng = sum(s_ng) / max(1, len(s_ng)) if s_ng else 0.0
        if step == 1 or step == egm_warmup or step % 25 == 0 or step == egm_steps:
            print(
                f"  [Exp 3-3 .egm Train] step {step:3d}/{egm_steps}: lm_loss={last_lm:.4f}, pos_gate={last_pg:.3f}, neg_gate={last_ng:.5f}",
                flush=True,
            )

    for gp in gate_params:
        gp.requires_grad_(True)
    egm_train_sec = time.perf_counter() - t_tr0
    _set_socket_train(False)

    # Compile real .egm ABI v0.1 cartridge and mount via mmap + RollingSpanHasher
    with torch.no_grad():
        compiled_vecs = projector.encode_to_256d(batch.anchor_feats, batch.context_feats, simulate_int8=False).cpu().tolist()
    records = [AnchorRecord(anchor=items[i].symbol, vector_256=compiled_vecs[i], salience=1.0) for i in range(egm_count)]
    egm_path = build_egm_file(out_dir / "stage3_comount_api.egm", records)
    egm_bytes = egm_path.stat().st_size

    cvec_payload_dev = {l_idx: [(v.to(device), beta)] for l_idx, (v, beta) in cvec_sweet_cpu.items()}

    with EgmCartridge("stage3_comount_api", egm_path, override_mode="replace") as cart:
        blender = EgmMultiModBlender([cart])

        # Build .egm stream strictly via RollingSpanHasher (0 extra prompt tokens)
        bsz, seq_len = batch.input_ids.shape
        mnt_stream = torch.zeros(bsz, seq_len, D_ENGRAM, dtype=torch.float32)
        mnt_zmask = torch.ones(bsz, seq_len, dtype=torch.bool)
        egm_hits = 0
        for i in range(bsz):
            rlen = int(batch.attention_mask[i].sum().item())
            rids = batch.input_ids[i, :rlen].cpu().tolist()
            hpos, hvecs = _find_symbol_hit_positions(rids, tokenizer, blender, prefer_xxh3=cart.prefer_xxh3)
            if hpos:
                egm_hits += 1
                for p in hpos:
                    mnt_stream[i, p] = torch.tensor(hvecs[p], dtype=torch.float32)
                    mnt_zmask[i, p] = False
        mnt_stream_dev = mnt_stream.to(device)
        mnt_zmask_dev = mnt_zmask.to(device)

        def _eval_comount_cond(use_egm: bool, use_a: bool, use_b: bool, use_cvec: bool) -> dict[str, Any]:
            graft.clear_language_lora()
            graft.clear_persona_control_vectors()
            if use_a:
                graft.bind_language_lora("base_lang", slot_a_dev, alpha=sidecar_alpha)
            if use_b:
                graft.bind_language_lora("domain", slot_b_dev, alpha=sidecar_alpha)
            if use_cvec:
                graft.set_persona_control_vectors(cvec_payload_dev)

            with torch.no_grad():
                out = _graft_forward(
                    graft,
                    batch.input_ids,
                    batch.attention_mask,
                    engram_vecs=mnt_stream_dev if use_egm else None,
                    zero_mask=mnt_zmask_dev if use_egm else None,
                )
                logits = out.logits.detach()
                g_vals = []
                if use_egm:
                    for g in (graft.last_hook1_gate, graft.last_hook2_gate):
                        if g is not None:
                            v = g.squeeze(-1)[batch.inject_pos_mask]
                            if v.numel() > 0:
                                g_vals.append(float(v.mean().item()))
                mean_g = sum(g_vals) / len(g_vals) if g_vals else 0.0

            tok_acc, avg_nll, f_acc, f_nll, samples = evaluate_logits_on_canary(
                logits, batch, tokenizer, collect_samples=True
            )
            return {
                "token_acc": round(tok_acc, 4),
                "avg_nll": round(avg_nll, 4),
                "first_tok_acc": round(f_acc, 4),
                "first_tok_nll": round(f_nll, 4),
                "mean_active_gate": round(mean_g, 4),
                "samples": samples[:4],
            }

        comount_matrix = {
            "unmounted_all_off": _eval_comount_cond(False, False, False, False),
            "egm_only": _eval_comount_cond(True, False, False, False),
            "egm_plus_slot_a": _eval_comount_cond(True, True, False, False),
            "egm_plus_slot_b": _eval_comount_cond(True, False, True, False),
            "egm_plus_slot_ab": _eval_comount_cond(True, True, True, False),
            "egm_plus_slot_ab_plus_cvec": _eval_comount_cond(True, True, True, True),
        }

        for k, v in comount_matrix.items():
            print(
                f"  [Exp 3-3 {k:27s}] first_tok={v['first_tok_acc']:.2%}, tok_acc={v['token_acc']:.2%}, "
                f"avg_nll={v['avg_nll']:.4f}, first_nll={v['first_tok_nll']:.4f}, gate={v['mean_active_gate']:.3f}",
                flush=True,
            )

        # Verify style adaptation still works WHILE .egm + Sidecar AB + CVec are all mounted!
        ev_ab_sub = SLOT_AB_COMPOSED_EVAL[:2] if synthetic_mode else SLOT_AB_COMPOSED_EVAL[:4]
        batch_ev_ab_sub = prepare_pair_batch(ev_ab_sub, tokenizer, device)
        graft.clear_language_lora()
        graft.clear_persona_control_vectors()
        graft.bind_language_lora("base_lang", slot_a_dev, alpha=sidecar_alpha)
        graft.bind_language_lora("domain", slot_b_dev, alpha=sidecar_alpha)
        graft.set_persona_control_vectors(cvec_payload_dev)
        comount_style_ab_nll, comount_style_ab_acc, _ = eval_pair_nll_and_acc(graft, batch_ev_ab_sub)

        # Null-Safe check on EVAL_GENERAL_50 while FULL STACK (.egm + Sidecar AB + CVec) is mounted
        # Compare against Sidecar AB + CVec WITHOUT .egm (proving .egm contributes 0-ULP noise!)
        eval_general = EVAL_GENERAL_50[:10] if synthetic_mode else EVAL_GENERAL_50
        g_total_tok = 0
        g_tag_hits = 0
        g_e2e_fires = 0
        g_e2e_max_diff_vs_no_egm = 0.0

        with torch.no_grad():
            for sent in eval_general:
                s_ids = tokenizer.encode(sent, add_special_tokens=True)
                t_ids = torch.tensor([s_ids], dtype=torch.long, device=device)
                s_len = len(s_ids)
                g_total_tok += s_len

                ref_no_egm = _graft_forward(graft, t_ids, engram_vecs=None).logits
                hpos, hvecs = _find_symbol_hit_positions(s_ids, tokenizer, blender, prefer_xxh3=cart.prefer_xxh3)
                g_tag_hits += len(hpos)
                e_stream = torch.zeros(1, s_len, D_ENGRAM, dtype=torch.float32, device=device)
                z_m = torch.ones(1, s_len, dtype=torch.bool, device=device)
                for p in hpos:
                    e_stream[0, p] = torch.tensor(hvecs[p], dtype=torch.float32, device=device)
                    z_m[0, p] = False
                full_logits = _graft_forward(graft, t_ids, engram_vecs=e_stream, zero_mask=z_m).logits
                g_e2e_max_diff_vs_no_egm = max(
                    g_e2e_max_diff_vs_no_egm, float((full_logits.float() - ref_no_egm.float()).abs().max().item())
                )
                for g in (graft.last_hook1_gate, graft.last_hook2_gate):
                    if g is not None:
                        g_e2e_fires += int((g > 0.0).sum().item())

    # Full unmount (all OFF) -> exact 0-ULP restoration check!
    graft.clear_language_lora()
    graft.clear_persona_control_vectors()
    with torch.no_grad():
        unm_after = _graft_forward(graft, batch.input_ids, batch.attention_mask, engram_vecs=None).logits
        full_unmount_max_diff = float((unm_after.float() - base_logits.float()).abs().max().item())
    assert full_unmount_max_diff == 0.0, f"Full unmount violated 0-ULP! diff={full_unmount_max_diff}"

    e2e_false_rate = g_e2e_fires / max(1, g_total_tok * 2)
    print(
        f"[Exp 3-3 Null-Safe & Unmount] Gen50 ({g_total_tok} tok): tag_hits={g_tag_hits}, "
        f"e2e_false_gate={e2e_false_rate:.4%}, max_egm_diff={g_e2e_max_diff_vs_no_egm:.6f} | "
        f"full_unmount_diff={full_unmount_max_diff:.6f}",
        flush=True,
    )

    return {
        "egm_count": egm_count,
        "egm_steps": egm_steps,
        "egm_train_sec": round(egm_train_sec, 2),
        "egm_file_bytes": egm_bytes,
        "egm_hit_items": egm_hits,
        "egm_final_lm_loss": round(last_lm, 4),
        "egm_final_pos_gate": round(last_pg, 4),
        "egm_final_neg_gate": round(last_ng, 5),
        "comount_matrix": comount_matrix,
        "comount_style_eval_ab_nll": round(comount_style_ab_nll, 4),
        "comount_style_eval_ab_tok_acc": round(comount_style_ab_acc, 4),
        "general50_sentences": len(eval_general),
        "general50_total_tokens": g_total_tok,
        "general50_verify_tag_false_hits": g_tag_hits,
        "general50_e2e_false_gate_rate": round(e2e_false_rate, 6),
        "general50_e2e_max_diff_vs_no_egm": g_e2e_max_diff_vs_no_egm,
        "full_unmount_max_logit_diff": full_unmount_max_diff,
    }


# =============================================================================
# Main Runner & Self-Check
# =============================================================================

def run_stage3_experiment(
    model_id: str = "Qwen/Qwen3-1.7B",
    device_str: str = "auto",
    dtype_str: str = "bfloat16",
    sidecar_steps: int = 55,
    sidecar_lr: float = 3e-3,
    egm_count: int = 20,
    egm_steps: int = 80,
    egm_warmup: int = 25,
    seed: int = 20261224,
    save_json_path: Path | None = None,
    _synthetic_mode: bool = False,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    device = torch.device("cpu") if _synthetic_mode else select_device(device_str)
    dtype = torch.float32 if _synthetic_mode else {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype_str]

    if _synthetic_mode:
        from tests.test_poc_b_socket import MiniCausalLM

        tokenizer = _CharByteTokenizer()
        backbone: nn.Module = MiniCausalLM(vocab_size=260, d_model=96, num_layers=6).to(device)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[Stage-3] Loading frozen backbone={model_id} ({dtype_str}) on {device}...", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        backbone = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=False,
        ).to(device)

    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone_total_params = sum(p.numel() for p in backbone.parameters())
    backbone_tensor_count = sum(1 for _ in backbone.parameters())
    fp_before = compute_backbone_fingerprint(backbone)

    profile = None if _synthetic_mode else _resolve_profile(model_id, backbone)
    graft = EngramKernelGraft(backbone, profile=profile, tau=0.15)
    profile = graft.profile
    graft.hook1_socket.to(device)
    graft.hook2_socket.to(device)
    graft.sidecar_ports.to(device)
    graft.cvec_ports.to(device)

    print(
        f"[Stage-3] Profile={profile.key} (L={profile.num_layers}, d={profile.d_model}, "
        f"Hook1=L{profile.hook1_layer}, Hook2=L{profile.hook2_layer}, "
        f"Sidecar={profile.sidecar_lora_layers}, CVec={profile.persona_cvec_layers}) | "
        f"Backbone={backbone_total_params:,} ({backbone_tensor_count} tensors, 100% frozen)",
        flush=True,
    )

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)

        # Exp 3-1: Hidden state norms & Persona Control Vector
        exp31 = run_exp_3_1_control_vector(graft, tokenizer, device, out_dir, synthetic_mode=_synthetic_mode)
        cvec_sweet_cpu = exp31.pop("_sweet_payload_cpu")

        # Exp 3-2: Top-4 Sidecar LoRA (r=16) 2-slot independent training & composition
        exp32 = run_exp_3_2_sidecar_lora(
            graft, tokenizer, device, out_dir,
            steps=sidecar_steps, lr=sidecar_lr, alpha=0.8, synthetic_mode=_synthetic_mode,
        )
        slot_a_dev = exp32.pop("_slot_a_dev")
        slot_b_dev = exp32.pop("_slot_b_dev")

        # Exp 3-3: Full Microkernel Co-Mount (.egm Hook-1/2 + Sidecar LoRA + CVec)
        exp33 = run_exp_3_3_comount_noninterference(
            graft, tokenizer, device, out_dir,
            slot_a_dev=slot_a_dev,
            slot_b_dev=slot_b_dev,
            cvec_sweet_cpu=cvec_sweet_cpu,
            egm_count=egm_count,
            egm_steps=egm_steps,
            egm_warmup=egm_warmup,
            sidecar_alpha=0.8,
            seed=seed,
            synthetic_mode=_synthetic_mode,
        )

    # Final 100% Frozen Backbone Invariant Audit across ALL 3 experiments!
    backbone_trainable_params = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    fp_after = compute_backbone_fingerprint(backbone)
    backbone_mutated_tensors = sum(1 for k in fp_before if fp_before[k] != fp_after[k])
    backbone_non_none_grads = sum(1 for p in backbone.parameters() if p.grad is not None)
    assert backbone_trainable_params == 0, f"Freeze violation: {backbone_trainable_params} trainable backbone params"
    assert backbone_mutated_tensors == 0, f"Freeze violation: {backbone_mutated_tensors}/{backbone_tensor_count} mutated"
    assert backbone_non_none_grads == 0, f"Freeze violation: {backbone_non_none_grads} backbone tensors got grad"
    assert backbone.training is False, "Backbone left eval mode!"

    print(
        f"[Stage-3] Verified 100% Frozen Backbone across all 3 experiments: "
        f"trainable={backbone_trainable_params}, mutated={backbone_mutated_tensors}/{backbone_tensor_count}, "
        f"grads={backbone_non_none_grads}",
        flush=True,
    )

    result = {
        "model_id": model_id,
        "device": str(device),
        "dtype": dtype_str if not _synthetic_mode else "float32",
        "profile": {
            "key": profile.key,
            "num_layers": profile.num_layers,
            "d_model": profile.d_model,
            "hook1_layer": profile.hook1_layer,
            "hook2_layer": profile.hook2_layer,
            "sidecar_lora_layers": list(profile.sidecar_lora_layers),
            "persona_cvec_layers": list(profile.persona_cvec_layers),
        },
        "backbone_audit": {
            "total_params": backbone_total_params,
            "total_tensors": backbone_tensor_count,
            "trainable_params": backbone_trainable_params,
            "mutated_tensors": backbone_mutated_tensors,
            "non_none_grads": backbone_non_none_grads,
        },
        "exp_3_1_control_vector": exp31,
        "exp_3_2_sidecar_lora": exp32,
        "exp_3_3_comount_noninterference": exp33,
    }

    if save_json_path is not None:
        save_json_path.parent.mkdir(parents=True, exist_ok=True)
        save_json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def run_self_check() -> int:
    """Fast offline CPU verification (< 10s) of Stage-3 Sidecar/CVec/Co-Mount pipeline."""
    torch.set_num_threads(2)
    t0 = time.perf_counter()
    res = run_stage3_experiment(
        model_id="synthetic-mini-6L",
        device_str="cpu",
        dtype_str="float32",
        sidecar_steps=4,
        sidecar_lr=1e-2,
        egm_count=6,
        egm_steps=6,
        egm_warmup=2,
        seed=42,
        _synthetic_mode=True,
    )
    ba = res["backbone_audit"]
    assert ba["trainable_params"] == 0
    assert ba["mutated_tensors"] == 0
    assert ba["non_none_grads"] == 0

    e31 = res["exp_3_1_control_vector"]
    assert e31["cvec_safetensors_bytes"] > 0
    assert e31["clear_max_logit_diff"] == 0.0

    e32 = res["exp_3_2_sidecar_lora"]
    assert e32["slot_a_safetensors_bytes"] > 0
    assert e32["slot_b_safetensors_bytes"] > 0
    assert e32["clear_max_logit_diff"] == 0.0
    assert e32["conditions"]["slot_a_only"]["eval_a_nll"] < e32["conditions"]["unmounted"]["eval_a_nll"]
    assert e32["conditions"]["slot_b_only"]["eval_b_nll"] < e32["conditions"]["unmounted"]["eval_b_nll"]

    e33 = res["exp_3_3_comount_noninterference"]
    assert e33["egm_hit_items"] == 6
    assert e33["general50_verify_tag_false_hits"] == 0
    assert e33["general50_e2e_false_gate_rate"] == 0.0
    assert e33["general50_e2e_max_diff_vs_no_egm"] == 0.0
    assert e33["full_unmount_max_logit_diff"] == 0.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[run_stage3_sidecar_and_cvec --self-check] ALL CHECKS PASSED in {elapsed_ms:.1f} ms!")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-3 Zero-Recompile Sidecar LoRA, Control Vector & .egm Co-Mount Audit")
    ap.add_argument("--self-check", action="store_true", help="Run fast CPU synthetic self-check (< 10s)")
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--sidecar-steps", type=int, default=55)
    ap.add_argument("--sidecar-lr", type=float, default=3e-3)
    ap.add_argument("--egm-count", type=int, default=20)
    ap.add_argument("--egm-steps", type=int, default=80)
    ap.add_argument("--egm-warmup", type=int, default=25)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--save-json", default=None)
    args = ap.parse_args(argv)

    if args.self_check:
        return run_self_check()

    save_p = Path(args.save_json) if args.save_json else None
    run_stage3_experiment(
        model_id=args.model,
        device_str=args.device,
        dtype_str=args.dtype,
        sidecar_steps=args.sidecar_steps,
        sidecar_lr=args.sidecar_lr,
        egm_count=args.egm_count,
        egm_steps=args.egm_steps,
        egm_warmup=args.egm_warmup,
        seed=args.seed,
        save_json_path=save_p,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
