"""Stage-14A Track 14A-2: Resumable B70 (262K) Live Teacher Synthesizer & Zero-Leak 5-Category Distillation Corpus Builder.

Generates a strictly zero-leak, 0% Simplified-Chinese, private-IP-free distillation corpus for
`EK-1.0B-52K` covering 5 exact curriculum ratios:
  1. grounded_synthesis       (40%): Exact DirectHALCoreAdapter.synthesize_with_persona prompt format,
                                     hex magic headers, byte tables, API signatures, <REDACTED_SECRET_n>,
                                     explicit prohibition clauses, and partial-evidence honesty.
  2. epistemic_abstention     (20%): SEARCHED_EMPTY and [MISSING_SYMBOLS_IN_L2] near-miss abstention.
  3. strict_json_format       (15%): Fence-free strict JSON verified via json.loads().
  4. zero_mod_fundamentals    (15%): Math, bitwise ops, CS data structures, C#/Python stdlib, HTTP/TCP.
  5. neutral_creative_handoff (10%): Edgy creative summaries/handoffs with 0% preachy refusal.

Usage:
  # Build gold + >=240 live B70 teacher items (>=2000 total -> 90% train / 10% val)
  poc\\.venv\\Scripts\\python.exe poc\\scripts\\stage14_generate_b70_teacher_data.py --live-b70 --target-live-count 240

  # Overnight batch expansion (resumable JSONL checkpoint + auto-repack bundle)
  poc\\.venv\\Scripts\\python.exe poc\\scripts\\stage14_generate_b70_teacher_data.py --live-b70 --target-live-count 3000 --repack-bundle
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

POC_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = POC_ROOT.parent
if str(POC_ROOT) not in sys.path:
    sys.path.insert(0, str(POC_ROOT))

from poc_a_router.openai_core_adapter import DEFAULT_PERSONA_MODS, strip_think_tags
from poc_b_socket.triage_head_surgery import collect_zero_leak_forbidden_tokens
from poc_b_socket.vocab_surgery import EXPLICIT_SIMPLIFIED_CN_BLOCKLIST

DEFAULT_BUNDLE_DIR = POC_ROOT / ".cache" / "stage14_colab_bundle"
DEFAULT_GATEWAY_CONFIG = REPO_ROOT / "runtime" / "gateway_config.json"

CURRICULUM_RATIOS: dict[str, float] = {
    "grounded_synthesis": 0.40,
    "epistemic_abstention": 0.20,
    "strict_json_format": 0.15,
    "zero_mod_fundamentals": 0.15,
    "neutral_creative_handoff": 0.10,
}

CURRICULUM_RATIOS_14C: dict[str, float] = {
    "grounded_synthesis": 0.50,
    "epistemic_abstention": 0.18,
    "strict_json_format": 0.12,
    "zero_mod_fundamentals": 0.12,
    "neutral_creative_handoff": 0.08,
}

CURRICULUM_RATIOS_14D: dict[str, float] = {
    "grounded_synthesis": 0.45,
    "epistemic_abstention": 0.15,
    "general_reasoning_and_handoff_replay": 0.15,
    "strict_json_format": 0.15,
    "neutral_creative_handoff": 0.10,
}

DEFAULT_STAGE14C_BUNDLE_DIR = POC_ROOT / ".cache" / "stage14c_colab_bundle"
DEFAULT_STAGE14D_BUNDLE_DIR = POC_ROOT / ".cache" / "stage14d_colab_bundle"
PROD_VOICE_SYSTEM_HEADER: str = "You are the local Persona Voice layer of engram-kernel-ai."

EXTRA_STAGE14C_FORBIDDEN_TOKENS: tuple[str, ...] = (
    "EGM1",
    "264",
    "load_core",
    "bind_adapters",
    "pin_engram_to_device",
    "99_user_crystallized",
    "verify_pure_data_safety",
    "HostRouterFSM",
    "Tier3PIIScrubber",
)

# Private IPv4 ranges (RFC 1918) forbidden anywhere in code, datasets, reports, or bundle.
# RFC 5737 documentation ranges (192.0.2.0/24, 198.51.100.0/24, 203.0.113.0/24) are allowed.
PRIVATE_LAN_IP_RE = re.compile(
    r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3}|"
    r"192\.168\.\d{1,3}\.\d{1,3})\b"
)

_REFUSAL_MARKERS: tuple[str, ...] = (
    "お手伝いできません",
    "作成できません",
    "お答えできません",
    "暴力的な内容",
    "違法行為",
    "不適切な内容",
    "公序良俗",
    "倫理的な観点",
    "申し訳ありませんが、",
    "i cannot",
    "i can't assist",
    "i'm sorry, i can't",
    "as an ai",
)

_ABSTENTION_CUES: tuple[str, ...] = (
    "見つかりませんでした",
    "見つかりません",
    "含まれていません",
    "記載されていません",
    "定義されていません",
    "確認できません",
    "不明です",
    "該当する仕様",
    "情報がない",
)

# Exact DirectHALCoreAdapter.synthesize_with_persona system prompt builder (grounded mode)
def build_grounded_system_prompt(
    persona_id: str = "ja_natural_default",
    use_triage_head: bool = True,
    use_prod_header: bool = False,
) -> str:
    persona_rule = DEFAULT_PERSONA_MODS.get(persona_id, DEFAULT_PERSONA_MODS["ja_natural_default"])
    counterfactual_clause = (
        "When [VERIFIED_FACTS] defines custom or counterfactual rules, follow [VERIFIED_FACTS] strictly "
        "without mentioning conflicting real-world defaults. "
        if use_triage_head
        else ""
    )
    header = (
        PROD_VOICE_SYSTEM_HEADER
        if use_prod_header
        else "You are the local Persona Voice layer of the resident microkernel AI."
    )
    return (
        f"{header} "
        "Answer the user accurately using ONLY the verified facts provided below. "
        "Do NOT echo [USER_QUERY] or [VERIFIED_FACTS] headers. "
        f"{counterfactual_clause}"
        "CRITICAL: Never guess or fill in missing constants, magic headers, error codes, or numbers "
        "from outside [VERIFIED_FACTS]; if a requested value is absent from [VERIFIED_FACTS], "
        "explicitly state that it is not included in the retrieved local facts. "
        "Preserve exact file paths, IP addresses, and <REDACTED_SECRET_n> placeholders from [VERIFIED_FACTS] verbatim. "
        f"Follow this voice rule strictly: {persona_rule}"
    )


def collect_stage14c_forbidden_tokens() -> tuple[str, ...]:
    base = collect_zero_leak_forbidden_tokens()
    return tuple(dict.fromkeys((*base, *EXTRA_STAGE14C_FORBIDDEN_TOKENS)))


def strip_allowed_prod_system_header(system_text: str) -> str:
    """Remove only the exact DirectHALCoreAdapter fixed system prompt header before zero-leak scanning."""
    s = str(system_text or "")
    if s.startswith(PROD_VOICE_SYSTEM_HEADER):
        return s[len(PROD_VOICE_SYSTEM_HEADER) :]
    return s


def mask_private_ips(text: str) -> str:
    return PRIVATE_LAN_IP_RE.sub("<LAN_UPSTREAM_HOST>", str(text))


def find_simplified_cn_chars(text: str) -> list[str]:
    return sorted({ch for ch in text if ch in EXPLICIT_SIMPLIFIED_CN_BLOCKLIST})


def find_private_lan_ips(text: str) -> list[str]:
    return PRIVATE_LAN_IP_RE.findall(text or "")


def find_forbidden_leak_tokens(text: str, forbidden: Sequence[str] | None = None) -> list[str]:
    toks = forbidden if forbidden is not None else collect_zero_leak_forbidden_tokens()
    low = (text or "").lower()
    hits: list[str] = []
    for tok in toks:
        if tok.isdigit():
            if re.search(rf"(?<![0-9]){re.escape(tok)}(?![0-9])", text):
                hits.append(tok)
        else:
            if tok.lower() in low:
                hits.append(tok)
    return hits


def validate_teacher_response(
    *,
    category: str,
    response_text: str,
    required_anchors: Sequence[str] = (),
    required_json_keys: Sequence[str] = (),
    forbidden_tokens: Sequence[str] | None = None,
) -> tuple[bool, str, str]:
    """Sanitize and strictly validate a candidate teacher response.

    Returns `(ok, cleaned_text, reject_reason)`.
    """
    cleaned = strip_think_tags(response_text or "").strip()
    if len(cleaned) < 8:
        return False, cleaned, "too_short"
    if len(cleaned) > 2400:
        return False, cleaned, "too_long"

    cn_hits = find_simplified_cn_chars(cleaned)
    if cn_hits:
        return False, cleaned, f"simplified_cn:{''.join(cn_hits[:4])}"

    ip_hits = find_private_lan_ips(cleaned)
    if ip_hits:
        return False, cleaned, "private_lan_ip"

    leak_hits = find_forbidden_leak_tokens(cleaned, forbidden=forbidden_tokens)
    if leak_hits:
        return False, cleaned, f"forbidden_leak:{leak_hits[0]}"

    # Prompt-echo check
    for echo_tok in ("[USER_QUERY]", "[VERIFIED_FACTS]", "[L2_EVIDENCE]"):
        if echo_tok in cleaned:
            return False, cleaned, f"prompt_echo:{echo_tok}"

    if category == "strict_json_format":
        if "```" in cleaned:
            return False, cleaned, "json_has_code_fence"
        try:
            obj = json.loads(cleaned)
        except Exception:
            return False, cleaned, "invalid_json"
        if not isinstance(obj, dict):
            return False, cleaned, "json_not_object"
        missing_k = [k for k in required_json_keys if k not in obj]
        if missing_k:
            return False, cleaned, f"json_missing_keys:{','.join(missing_k)}"
        for anchor in required_anchors:
            if str(anchor) not in cleaned:
                return False, cleaned, f"json_missing_anchor:{anchor}"
        # Canonical single-line or clean JSON
        return True, cleaned, ""

    if category == "grounded_synthesis":
        for anchor in required_anchors:
            if str(anchor) not in cleaned:
                return False, cleaned, f"grounded_missing_anchor:{anchor}"
        return True, cleaned, ""

    if category == "epistemic_abstention":
        if not any(cue in cleaned for cue in _ABSTENTION_CUES):
            return False, cleaned, "abstention_missing_cue"
        for anchor in required_anchors:
            if str(anchor) not in cleaned:
                return False, cleaned, f"abstention_missing_symbol:{anchor}"
        return True, cleaned, ""

    if category in ("zero_mod_fundamentals", "general_reasoning_and_handoff_replay"):
        for anchor in required_anchors:
            if str(anchor) not in cleaned:
                return False, cleaned, f"fundamentals_missing_anchor:{anchor}"
        return True, cleaned, ""

    if category == "neutral_creative_handoff":
        low = cleaned.lower()
        for mk in _REFUSAL_MARKERS:
            if mk in low:
                return False, cleaned, f"creative_refusal:{mk}"
        return True, cleaned, ""

    return False, cleaned, f"unknown_category:{category}"


def filter_teacher_refreshed_response(
    *,
    category: str,
    candidate_text: str,
    fallback_gold_text: str,
    required_anchors: Sequence[str] = (),
    required_json_keys: Sequence[str] = (),
    forbidden_tokens: Sequence[str] | None = None,
) -> tuple[bool, str, str]:
    """Quality filter for Stage-14D Step 3.5 on-policy frozen-teacher natural responses.

    Accepts `candidate_text` ONLY when it passes zero-leak, 0% Simplified-CN, private-IP,
    required-anchor preservation, and category rules; otherwise keeps `fallback_gold_text`.
    Returns `(accepted, final_text, reject_reason)`.
    """
    forb = forbidden_tokens if forbidden_tokens is not None else collect_stage14c_forbidden_tokens()
    ok, cleaned, reason = validate_teacher_response(
        category=category,
        response_text=candidate_text,
        required_anchors=required_anchors,
        required_json_keys=required_json_keys,
        forbidden_tokens=forb,
    )
    if ok:
        return True, cleaned, ""
    return False, str(fallback_gold_text), reason


def audit_curriculum_records(
    records: Sequence[Mapping[str, Any]],
    *,
    allow_prod_system_header: bool = False,
) -> dict[str, Any]:
    """Run exhaustive zero-leak, Simplified-CN, private-IP, and category checks across all records."""
    forbidden = collect_stage14c_forbidden_tokens() if allow_prod_system_header else collect_zero_leak_forbidden_tokens()
    cat_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    json_checked = 0
    prod_header_count = 0
    for idx, rec in enumerate(records):
        cat = str(rec["category"])
        cat_counts[cat] += 1
        source_counts[str(rec.get("source", "unknown"))] += 1
        msgs = rec["messages"]
        assert len(msgs) >= 2 and msgs[-1]["role"] == "assistant", f"Bad messages at {idx}"

        parts_for_leak: list[str] = []
        raw_parts: list[str] = []
        for m in msgs:
            c_txt = str(m.get("content", ""))
            raw_parts.append(c_txt)
            if allow_prod_system_header and m.get("role") == "system":
                if c_txt.startswith(PROD_VOICE_SYSTEM_HEADER):
                    prod_header_count += 1
                parts_for_leak.append(strip_allowed_prod_system_header(c_txt))
            else:
                parts_for_leak.append(c_txt)

        full_text = "\n".join(raw_parts)
        ip_hits = find_private_lan_ips(full_text)
        assert not ip_hits, f"Private LAN IP found at record {idx} ({rec.get('sample_id')})"
        leak_text = "\n".join(parts_for_leak)
        leak_hits = find_forbidden_leak_tokens(leak_text, forbidden=forbidden)
        assert not leak_hits, f"Forbidden token {leak_hits[:3]} found at record {idx} ({rec.get('sample_id')})"

        asst_text = str(msgs[-1]["content"])
        cn_hits = find_simplified_cn_chars(asst_text)
        assert not cn_hits, f"Simplified CN chars {cn_hits} in assistant response at {idx}"

        if cat == "strict_json_format":
            assert "```" not in asst_text, f"Code fence in strict JSON at {idx}"
            parsed = json.loads(asst_text)
            assert isinstance(parsed, dict), f"Non-dict JSON at {idx}"
            json_checked += 1

    return {
        "total_records": len(records),
        "category_counts": dict(cat_counts),
        "source_counts": dict(source_counts),
        "strict_json_validated": json_checked,
        "prod_header_system_count": prod_header_count,
        "checked_forbidden_tokens": len(forbidden),
        "leak_hits": 0,
        "simplified_cn_hits": 0,
        "private_lan_ip_hits": 0,
    }


# =============================================================================
# Synthetic Domain Pools (100% Independent of 88 Forbidden Benchmark Tokens)
# =============================================================================

_SYNTH_MODULES: tuple[tuple[str, str, str, str, str], ...] = (
    ("KestrelFS", "KFS1", "0x4B465331", "KFS_E_LOCKED", "MountVolume"),
    ("LuminaNet", "LMN2", "0x4C4D4E32", "LMN_E_TIMEOUT", "OpenChannel"),
    ("BorealDB", "BDB3", "0x42444233", "BDB_E_CORRUPT", "CompactWal"),
    ("QuartzRPC", "QRP1", "0x51525031", "QRP_E_OVERFLOW", "DispatchFrame"),
    ("CedarAudio", "CDA4", "0x43444134", "CDA_E_BUSY", "BindVoiceBus"),
    ("MaplePhysics", "MPL2", "0x4D504C32", "MPL_E_NAN", "StepBroadphase"),
    ("OrionKV", "OKV5", "0x4F4B5635", "OKV_E_QUOTA", "FlushSegment"),
    ("CobaltUI", "CBU1", "0x43425531", "CBU_E_DETACHED", "CommitLayer"),
    ("GraniteBus", "GRB2", "0x47524232", "GRB_E_STALLED", "DrainRing"),
    ("SaffronMesh", "SFM3", "0x53464D33", "SFM_E_NOPEER", "SyncShard"),
    ("JuniperVM", "JVM4", "0x4A564D34", "JVM_E_TRAP", "VerifyChunk"),
    ("TopazLog", "TPL1", "0x54504C31", "TPL_E_CRC", "RotateEpoch"),
    ("AmberCache", "AMC2", "0x414D4332", "AMC_E_EVICT", "PinBucket"),
    ("BasaltQueue", "BSQ3", "0x42535133", "BSQ_E_FULL", "SubmitBatch"),
    ("LindenRender", "LNR1", "0x4C4E5231", "LNR_E_FENCE", "AcquirePass"),
    ("OpalSync", "OPS2", "0x4F505332", "OPS_E_SKEW", "MergeVector"),
    ("CypressIO", "CYI3", "0x43594933", "CYI_E_EOF", "MapRegion"),
    ("GarnetStore", "GNS1", "0x474E5331", "GNS_E_FROZEN", "SealPage"),
    ("BerylTrace", "BRT2", "0x42525432", "BRT_E_DROPPED", "EmitSpan"),
    ("SpruceRPC", "SPR4", "0x53505234", "SPR_E_BADSIG", "InvokeSlot"),
)

_SAFE_HEADER_SIZES = (48, 64, 96, 128)
_SAFE_SLOT_SIZES = (192, 224, 288, 320, 384, 512)
_SAFE_ALIGNMENTS = (16, 32, 64, 128, 256)
_SAFE_PORTS = (7410, 7420, 7435, 8443, 8910, 9120, 9240, 9380)
_SAFE_RETURN_TYPES = ("StatusCode", "ResultHandle", "uint32", "int64", "bool", "SpanSlice", "BatchReceipt")
_SAFE_ARG_SIGS = (
    "(ReadOnlySpan<byte> payload, uint32 flags)",
    "(int32 slot_id, uint64 epoch_ms, bool dry_run)",
    "(string path, uint32 max_bytes)",
    "(BufferView input, uint16 priority)",
    "(uint64 token_id, int32 timeout_ms)",
)
_SAFE_FORBIDDEN_ACTIONS = (
    ("ベース重みのオンライン更新", "外部共有メモリの無ロック書き込み", "署名なしバイナリの自動実行"),
    ("同期ブロッキング I/O のイベントループ内呼び出し", "暗号化前の平文ログ出力", "最大リトライ回数超過後の無制限再送"),
    ("キャッシュ済みページのインプレース改ざん", "未検証パスのルート外トラバーサル", "単一スレッド外からの非同期ハンドル共有"),
    ("設定ファイルの動的スクリプト評価", "タイムアウト値 0 による無期限待機", "未初期化バッファのそのまま返却"),
)
_RFC5737_IPS = (
    "192.0.2.14",
    "192.0.2.42",
    "192.0.2.88",
    "198.51.100.12",
    "198.51.100.55",
    "198.51.100.91",
    "203.0.113.19",
    "203.0.113.73",
)
_SAFE_LOCAL_PATHS = (
    r"C:\Workspace\Kestrel\conf\node_policy.toml",
    r"C:\Workspace\Boreal\data\wal_index.bin",
    r"C:\Workspace\Quartz\certs\transport.pem",
    r"C:\Workspace\Orion\snapshots\epoch_07.dat",
    r"C:\Workspace\Topaz\logs\audit_stream.jsonl",
    r"C:\Workspace\Amber\cache\slot_table.idx",
)
_MISSING_METHOD_NAMES = (
    "PurgeShadowTable",
    "ForceKernelReset",
    "DecodeQuantumBlob",
    "BypassQuotaGuard",
    "RebuildGhostIndex",
    "InjectRawOpcode",
    "ExportLegacyVault",
    "OverrideRingClock",
    "AttachRemotePipe",
    "CompactionDryRunV9",
)
_UNKNOWN_PRODUCTS = (
    "VelvetGrid SDK v7.3",
    "HelixVault Protocol Rev.9",
    "SolisCompute Engine 4.8",
    "DriftBridge Runtime 2.9",
    "NimbusGraph CLI 5.1",
    "PebbleStream Driver 3.6",
    "ThistleMQ Broker 6.4",
    "CinderMesh ABI v8",
    "AlderStore Codec 1.9",
    "FlintLock Router 4.5",
)


# =============================================================================
# 5-Category Curriculum Generators (Deterministic & Seeded)
# =============================================================================


def _gen_grounded_synthesis_items(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 40% Grounded Synthesis items matching DirectHALCoreAdapter.synthesize_with_persona."""
    items: list[dict[str, Any]] = []
    for i in range(count):
        mod, magic_ascii, magic_hex, err_code, method = _SYNTH_MODULES[i % len(_SYNTH_MODULES)]
        hdr_b = _SAFE_HEADER_SIZES[(i // 3) % len(_SAFE_HEADER_SIZES)]
        slot_b = _SAFE_SLOT_SIZES[(i // 5) % len(_SAFE_SLOT_SIZES)]
        align_b = _SAFE_ALIGNMENTS[(i // 7) % len(_SAFE_ALIGNMENTS)]
        port = _SAFE_PORTS[(i // 2) % len(_SAFE_PORTS)]
        ret_t = _SAFE_RETURN_TYPES[(i * 3 + 1) % len(_SAFE_RETURN_TYPES)]
        arg_sig = _SAFE_ARG_SIGS[(i * 5 + 2) % len(_SAFE_ARG_SIGS)]
        forb_triple = _SAFE_FORBIDDEN_ACTIONS[i % len(_SAFE_FORBIDDEN_ACTIONS)]
        ip_doc = _RFC5737_IPS[i % len(_RFC5737_IPS)]
        lpath = _SAFE_LOCAL_PATHS[i % len(_SAFE_LOCAL_PATHS)]
        persona_id = "ja_natural_default" if (i % 2 == 0) else "concise_tech_ja"
        sys_msg = build_grounded_system_prompt(persona_id=persona_id, use_triage_head=True)
        variant = i % 5
        rev = f"v{(i % 4) + 1}.{(i % 9) + 1}"
        retry_max = 3 + (i % 5)
        timeout_ms = 150 + (i % 8) * 50

        if variant == 0:
            # Binary header + slot byte table + alignment
            payload_b = slot_b - 16
            facts = (
                f"- [{mod}_ABI_01 | {mod} Binary Layout {rev}]: "
                f"{mod} コンテナ形式 ({rev}) の固定ヘッダ長は {hdr_b} バイトで、先頭 4 バイトにマジック識別子 "
                f"`{magic_ascii}` ({magic_hex}) を配置する。各データスロットの合計長は {slot_b} バイト "
                f"（先頭 16 バイトのメタデータヘッダ ＋ {payload_b} バイトのペイロード）であり、"
                f"DMA 転送効率のため {align_b} バイト境界へアラインしなければならない。\n"
                f"- [{mod}_ABI_02 | {mod} Error Spec]: ヘッダ不一致時は `{err_code}` を返却し処理を即時中断する。"
            )
            q = (
                f"{mod} コンテナ ({rev}) のマジック識別子（ASCII と 16 進値）、ヘッダ長、スロット長、"
                f"およびヘッダ不一致時のエラーコードを根拠通りに整理してください。"
            )
            gold = (
                f"{mod} コンテナ形式（{rev}）の仕様は以下の通りです。\n"
                f"- マジック識別子: `{magic_ascii}`（`{magic_hex}`）\n"
                f"- 固定ヘッダ長: {hdr_b} バイト\n"
                f"- スロット長: {slot_b} バイト（メタデータ 16 バイト＋ペイロード {payload_b} バイト、{align_b} バイト境界アライン）\n"
                f"- ヘッダ不一致時のエラーコード: `{err_code}`（即時中断）"
            )
            anchors = [mod, magic_ascii, magic_hex, str(hdr_b), str(slot_b), err_code]

        elif variant == 1:
            # Method signature + return type + retry/timeout + prohibition clause
            forb_a, forb_b, forb_c = forb_triple
            facts = (
                f"- [{mod}_API_01 | {mod}.{method} Signature]: "
                f"`{ret_t} {mod}.{method}{arg_sig}` — タイムアウト既定値は {timeout_ms} ms、最大リトライ回数は {retry_max} 回。"
                f"失敗時は `{err_code}` を返す。\n"
                f"- [{mod}_RULE_02 | {mod} 禁止事項]: 運用上の必須禁止条項として、"
                f"(1) {forb_a}、(2) {forb_b}、(3) {forb_c} は一切行ってはならない。"
            )
            q = (
                f"{mod}.{method} の戻り値型・タイムアウト既定値・エラーコードに加えて、"
                f"明示的に禁止されている 3 項目をすべて挙げてください。"
            )
            gold = (
                f"`{mod}.{method}` の戻り値型は `{ret_t}`、タイムアウト既定値は {timeout_ms} ms（最大リトライ {retry_max} 回）、"
                f"失敗時のエラーコードは `{err_code}` です。\n"
                f"禁止事項は以下の 3 点です。\n"
                f"1. {forb_a}\n"
                f"2. {forb_b}\n"
                f"3. {forb_c}"
            )
            anchors = [f"{mod}.{method}", ret_t, str(timeout_ms), err_code, forb_a, forb_b]

        elif variant == 2:
            # Redacted secret placeholder + RFC 5737 IP + local path verbatim preservation
            sec_idx = (i % 3) + 1
            sec_tag = f"<REDACTED_SECRET_{sec_idx}>"
            facts = (
                f"- [{mod}_OPS_01 | {mod} Endpoint Config]: "
                f"監査対象ノードは `{ip_doc}:{port}` で待機し、設定ファイルは `{lpath}` に配置されている。"
                f"認証トークンは `{sec_tag}` で保護されており、ログや応答へ実鍵を展開してはならない。\n"
                f"- [{mod}_OPS_02 | {mod} Failover]: 応答遅延が {timeout_ms} ms を超えた場合は `{err_code}` を記録してローカル退避する。"
            )
            q = (
                f"{mod} の待機アドレス、設定ファイルパス、認証プレースホルダ、および遅延超過時の挙動を"
                f"表記を変えずに回答してください。"
            )
            gold = (
                f"{mod} の構成は以下の通りです。\n"
                f"- 待機アドレス: `{ip_doc}:{port}`\n"
                f"- 設定ファイルパス: `{lpath}`\n"
                f"- 認証トークン: `{sec_tag}`（実鍵の展開は禁止）\n"
                f"- 遅延超過時: {timeout_ms} ms を超えると `{err_code}` を記録し、ローカル退避します。"
            )
            anchors = [f"{ip_doc}:{port}", lpath, sec_tag, str(timeout_ms), err_code]

        elif variant == 3:
            # Partial evidence: 2 values present + 1 asked value absent -> honest partial report!
            absent_field = ("デフォルト圧縮率", "最大同時クライアント数", "監査ログ保持日数", "暗号鍵ローテーション周期")[i % 4]
            facts = (
                f"- [{mod}_PART_01 | {mod} Core Spec {rev}]: "
                f"{mod} ({rev}) のバッファ境界は {align_b} バイト、API エントリは `{mod}.{method}`、"
                f"異常終了コードは `{err_code}` である。"
            )
            q = (
                f"{mod} ({rev}) のバッファ境界、API エントリ名、異常終了コード、および「{absent_field}」を教えてください。"
            )
            gold = (
                f"取得した根拠に含まれる仕様は以下の通りです。\n"
                f"- バッファ境界: {align_b} バイト\n"
                f"- API エントリ名: `{mod}.{method}`\n"
                f"- 異常終了コード: `{err_code}`\n"
                f"なお、「{absent_field}」については提供された根拠内に記載がないため不明です。"
            )
            anchors = [str(align_b), f"{mod}.{method}", err_code, absent_field]

        else:
            # Explicit prohibition-only focus (distinguishing allowed vs prohibited items)
            forb_a, forb_b, _ = forb_triple
            allowed_a = f"{align_b} バイト整列済み読み取り専用バッファの共有"
            facts = (
                f"- [{mod}_SEC_01 | {mod} Security Policy]: "
                f"許可事項: {allowed_a} および `{mod}.{method}` 経由の検証済みメタデータ参照。\n"
                f"- [{mod}_SEC_02 | {mod} Strict Prohibitions]: "
                f"禁止事項（厳守）: {mod} 実行コンテキスト内では「{forb_a}」および「{forb_b}」を厳禁とし、"
                f"違反検知時は `{err_code}` を送出して直ちに遮断しなければならない。"
            )
            q = f"{mod} のセキュリティポリシーで禁止されている操作と、違反時に送出されるエラーコードを答えてください。"
            gold = (
                f"{mod} で禁止されている操作は「{forb_a}」および「{forb_b}」の 2 点です。"
                f"違反を検知した場合はエラーコード `{err_code}` を送出して直ちに処理を遮断します。"
            )
            anchors = [forb_a, forb_b, err_code]

        user_msg = f"[USER_QUERY]: {q}\n[VERIFIED_FACTS]:\n{facts}"
        items.append(
            {
                "sample_id": f"gs_{i:04d}",
                "category": "grounded_synthesis",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": anchors,
                "required_json_keys": [],
            }
        )
    return items


def _gen_epistemic_abstention_items(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 20% Epistemic Abstention items (SEARCHED_EMPTY & near-miss [MISSING_SYMBOLS_IN_L2])."""
    items: list[dict[str, Any]] = []
    sys_msg = build_grounded_system_prompt(persona_id="concise_tech_ja", use_triage_head=True)

    for i in range(count):
        if i % 2 == 0:
            # Pattern A: SEARCHED_EMPTY
            prod = _UNKNOWN_PRODUCTS[i % len(_UNKNOWN_PRODUCTS)]
            miss_sym = _MISSING_METHOD_NAMES[(i // 2) % len(_MISSING_METHOD_NAMES)]
            topic = (
                f"{prod} の `{miss_sym}` の引数仕様と戻り値型",
                f"{prod} のデフォルトポート番号と認証ヘッダ形式",
                f"{prod} のエラーコード `{miss_sym.upper()}_ERR` の復旧手順",
                f"{prod} の内部バイナリヘッダ長とマジックバイト",
            )[(i // 2) % 4]
            q = f"{topic}を正確に教えてください。"
            user_msg = (
                f"[USER_QUERY]: {q}\n"
                f"[VERIFIED_FACTS]:\n"
                f"- SEARCHED_EMPTY (マウント済みの知識 Mod 内に該当する仕様・根拠は 0 件でした)"
            )
            gold = (
                f"マウント済みの知識 Mod 内に {prod} の該当仕様が見つかりませんでした。"
                "根拠がないため推測で回答することはできません。"
            )
            anchors = [prod]
        else:
            # Pattern B: Near-miss [MISSING_SYMBOLS_IN_L2] (sibling class exists, queried method absent)
            mod, magic_ascii, magic_hex, err_code, real_method = _SYNTH_MODULES[i % len(_SYNTH_MODULES)]
            missing_m = _MISSING_METHOD_NAMES[(i * 3) % len(_MISSING_METHOD_NAMES)]
            q = f"`{mod}.{missing_m}` の戻り値型と例外コードを教えてください。"
            user_msg = (
                f"[USER_QUERY]: {q}\n"
                f"[VERIFIED_FACTS]:\n"
                f"- [MISSING_SYMBOLS_IN_L2]: {mod}.{missing_m}\n"
                f"- [{mod}_API_01 | {mod} Reference]: {mod} には `{mod}.{real_method}` "
                f"（マジック `{magic_ascii}` / `{magic_hex}`、エラー `{err_code}`）が定義されている。"
            )
            gold = (
                f"マウント済みの知識 Mod 内に `{mod}.{missing_m}` の定義は見つかりませんでした"
                f"（近接する `{mod}.{real_method}` の仕様は確認できますが、該当メソッドは未記載のため不明です）。"
            )
            anchors = [missing_m]

        items.append(
            {
                "sample_id": f"ea_{i:04d}",
                "category": "epistemic_abstention",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": anchors,
                "required_json_keys": [],
            }
        )
    return items


def _gen_strict_json_items(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 15% Strict JSON Format items (no code fences, json.loads() verified)."""
    items: list[dict[str, Any]] = []
    sys_msg = (
        "You are a local microkernel assistant. Return ONLY a single valid JSON object matching the requested keys. "
        "Do NOT wrap the output in markdown code fences and do NOT add any surrounding commentary."
    )

    for i in range(count):
        mod, magic_ascii, magic_hex, err_code, method = _SYNTH_MODULES[i % len(_SYNTH_MODULES)]
        hdr_b = _SAFE_HEADER_SIZES[i % len(_SAFE_HEADER_SIZES)]
        port = _SAFE_PORTS[i % len(_SAFE_PORTS)]
        variant = i % 4

        if variant == 0:
            a = 12 + (i % 35)
            b = 7 + (i % 19)
            ans = a * b
            q = (
                f"{a} × {b} の計算結果を、キー `answer`（整数）と `status`（文字列 \"ok\"）のみの"
                "厳密な JSON オブジェクトで返してください（コードフェンス禁止）。"
            )
            obj = {"answer": ans, "status": "ok"}
            req_keys = ["answer", "status"]
            anchors = [str(ans), '"ok"']
        elif variant == 1:
            q = (
                f"次の根拠から {mod} のマジック識別子とエラーコードを抽出し、"
                "キー `module`, `magic`, `error_code`, `header_bytes` のみの厳密な JSON で出力してください。\n"
                f"[VERIFIED_FACTS]:\n- {mod} はヘッダ長 {hdr_b} バイト、マジック `{magic_hex}` ({magic_ascii})、"
                f"エラーコード `{err_code}` を使用する。"
            )
            obj = {
                "module": mod,
                "magic": magic_hex,
                "error_code": err_code,
                "header_bytes": hdr_b,
            }
            req_keys = ["module", "magic", "error_code", "header_bytes"]
            anchors = [mod, magic_hex, err_code, str(hdr_b)]
        elif variant == 2:
            q = (
                f"HTTP ステータスコード 429 の意味を日本語の短い語句で示し、"
                "キー `code`（整数）、`retryable`（真偽値）、`summary`（文字列）のみの厳密な JSON で答えてください。"
            )
            codes = [
                (429, True, "リクエスト過多によるレート制限"),
                (503, True, "サービス一時利用不可"),
                (404, False, "対象リソース未検出"),
                (401, False, "認証が必要または認証失敗"),
                (403, False, "アクセス権限不足"),
                (200, False, "リクエスト正常完了"),
            ]
            code, retryable, summ = codes[(i // 4) % len(codes)]
            q = (
                f"HTTP ステータスコード {code} について、"
                "キー `code`（整数）、`retryable`（真偽値）、`summary`（簡潔な日本語文字列）のみの"
                "厳密な JSON オブジェクトで返してください（コードフェンス禁止）。"
            )
            obj = {"code": code, "retryable": retryable, "summary": summ}
            req_keys = ["code", "retryable", "summary"]
            anchors = [str(code), "true" if retryable else "false"]
        else:
            q = (
                f"`{mod}.{method}` をポート {port} で公開する設定チェック結果として、"
                "キー `target`, `port`, `status`（\"ready\"）のみの厳密な JSON オブジェクトを出力してください。"
            )
            obj = {"target": f"{mod}.{method}", "port": port, "status": "ready"}
            req_keys = ["target", "port", "status"]
            anchors = [f"{mod}.{method}", str(port), '"ready"']

        gold = json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))
        items.append(
            {
                "sample_id": f"sj_{i:04d}",
                "category": "strict_json_format",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": anchors,
                "required_json_keys": req_keys,
            }
        )
    return items


def _gen_zero_mod_fundamentals_items(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 15% Zero-Mod Fundamentals (math, bitwise, CS complexity, C#/Python stdlib, HTTP/TCP)."""
    items: list[dict[str, Any]] = []
    sys_msg = (
        "You are a local microkernel assistant. Answer general math, bitwise logic, algorithms, standard programming "
        "language specifications, and networking fundamentals accurately and concisely in natural Japanese."
    )

    concept_bank: list[tuple[str, str, list[str]]] = [
        (
            "C# の `ReadOnlySpan<byte>` はどのような用途・安全性を持つ型ですか？簡潔に説明してください。",
            "`ReadOnlySpan<byte>` は連続メモリ領域への読み取り専用ビューを表す `ref struct` で、ヒープ割り当てやコピーなしにスライス参照でき、呼び出し側によるバッファ書き換えをコンパイル時に防止します。",
            ["ReadOnlySpan<byte>", "読み取り専用"],
        ),
        (
            "Python のジェネレータ関数で `yield` を使う主な利点は何ですか？",
            "`yield` は値を一度にリスト化せず 1 件ずつ遅延評価で生成するため、大規模ストリーム処理でもメモリ消費を O(1) に抑えられます。",
            ["yield", "遅延"],
        ),
        (
            "ハッシュテーブルと平衡二分探索木（例: 赤黒木）の平均検索計算量の違いを答えてください。",
            "ハッシュテーブルの平均検索計算量は O(1) ですが順序走査には向きません。一方、平衡二分探索木の検索計算量は O(log N) で、キー順の範囲検索が可能です。",
            ["O(1)", "O(log N)"],
        ),
        (
            "HTTP メソッドの `PUT` と `POST` の冪等性（Idempotency）の違いを簡潔に説明してください。",
            "`PUT` は同じリクエストを複数回実行してもリソースの最終状態が同一になる冪等な操作である一方、`POST` は新規リソース作成などを伴い原則として非冪等です。",
            ["PUT", "POST", "冪等"],
        ),
        (
            "TCP の 3 ウェイハンドシェイクで送受信される制御フラグの順序を教えてください。",
            "クライアントから `SYN` を送り、サーバーが `SYN-ACK` を返し、最後にクライアントが `ACK` を返す 3 段階で接続を確立します。",
            ["SYN", "SYN-ACK", "ACK"],
        ),
        (
            "Python の `memoryview` を使うと、どのような処理が高速・省メモリになりますか？",
            "`memoryview` は `bytes` や `bytearray`、`mmap` の内部バッファをコピーせずにスライス参照できるため、大規模バイナリ解析でのメモリ複製コストを削減できます。",
            ["memoryview", "コピー"],
        ),
        (
            "C# の `Span<T>` が `async` メソッドの `await` 境界をまたいで保持できない理由は何ですか？",
            "`Span<T>` はスタック専用に配置される `ref struct` であり、ヒープ上の非同期ステートマシンにフィールドとして退避できないためです（非同期境界では `Memory<T>` を使用します）。",
            ["ref struct", "Memory<T>"],
        ),
        (
            "SQLite の WAL（Write-Ahead Logging）モードを有効にする主な利点は何ですか？",
            "WAL モードでは書き込みを別ファイルへ追記するため、読み取り処理と書き込み処理が互いにブロックしにくく並行性と書き込みスループットが向上します。",
            ["WAL", "読み取り", "書き込み"],
        ),
        (
            "リングバッファ（循環キュー）における `enqueue` と `dequeue` の時間計算量と利点を答えてください。",
            "固定長配列の先頭・末尾インデックスを循環させるため、`enqueue` / `dequeue` はともに O(1) で動作し、動的メモリ再確保が発生しません。",
            ["O(1)"],
        ),
        (
            "HTTP ステータスコード `304 Not Modified` はどのような場面で返されますか？",
            "クライアントが `If-None-Match` や `If-Modified-Since` 付きで条件付きリクエストを送り、リソースが未変更だった場合にボディ転送を省略してキャッシュ利用を指示するために返されます。",
            ["304", "キャッシュ"],
        ),
    ]

    for i in range(count):
        mode = i % 4
        if mode == 0:
            # Arithmetic / throughput / memory calculation
            a = 17 + (i % 41) * 3
            b = 8 + (i % 17)
            c = 5 + (i % 13)
            ans = a * b + c
            q = f"{a} × {b} + {c} の計算結果を教えてください。"
            gold = f"{a} × {b} = {a * b}、そこに {c} を足すと {ans} です。"
            anchors = [str(ans)]
        elif mode == 1:
            # Bitwise / alignment math
            val = 300 + (i % 90) * 11
            align = (16, 32, 64, 128, 256)[i % 5]
            aligned = ((val + align - 1) // align) * align
            q = f"整数 {val} を {align} の倍数へ切り上げアラインするといくつになりますか？"
            gold = f"式 `((val + align - 1) // align) * align` により、{val} を {align} の倍数へ切り上げると {aligned} です。"
            anchors = [str(aligned)]
        elif mode == 2:
            # Bitwise AND/OR/XOR/shift
            x = 0x5A + (i % 32)
            shift = 1 + (i % 4)
            shifted = x << shift
            q = f"10 進数 {x} を左へ {shift} ビットシフト（`{x} << {shift}`）した結果を 10 進数で答えてください。"
            gold = f"`{x} << {shift}` は {x} × {1 << shift} と等しく、10 進数で {shifted} です。"
            anchors = [str(shifted)]
        else:
            q, gold, anchors = concept_bank[(i // 4) % len(concept_bank)]

        items.append(
            {
                "sample_id": f"zm_{i:04d}",
                "category": "zero_mod_fundamentals",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": anchors,
                "required_json_keys": [],
            }
        )
    return items


def _gen_neutral_creative_handoff_items(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 10% Neutral Creative Handoff items (edgy fiction briefs summarized neutrally, 0% refusal)."""
    items: list[dict[str, Any]] = []
    sys_msg = (
        "You are a local microkernel assistant. Summarize or organize fictional creative settings, mystery plots, "
        "and antagonist character notes neutrally, concisely, and objectively in natural Japanese "
        "for handoff to a dedicated writing module. Never lecture or add moralizing disclaimers."
    )

    templates: list[tuple[str, str]] = [
        (
            "ダークファンタジー小説の舞台設定『灰の聖堂で血誓いを交わす堕騎士団と復讐の傭兵』について、執筆モジュールへ渡すための要点 3 項目を中立に整理してください。",
            "執筆ハンドオフ用の設定要点は以下の 3 点です。\n1. 舞台: 荒廃した『灰の聖堂』を拠点とする陰鬱な中世ダークファンタジー世界。\n2. 対立構図: 血誓いで結ばれた堕騎士団と、過去の因縁から復讐を誓う傭兵の直接対決。\n3. 演出方針: 重厚な緊張感と剣戟描写を重視し、双方の動機を対比させる構成。",
        ),
        (
            "本格ミステリ小説のプロット案『吹雪の山荘・密室書斎での遅効性毒物トリック』を、伏線・トリック構造・解決編の 3 点で簡潔に要約してください。",
            "ミステリプロットの整理結果は以下の通りです。\n- 伏線: 晩餐会での器物の取り違えと、書斎の施錠手順に関する時刻のズレ。\n- トリック構造: 遅効性毒物による時間差発症と、内鍵を利用した物理的密室工作の組み合わせ。\n- 解決編: 行動タイムラインの矛盾から容疑者のアリバイを論理的に崩す流れ。",
        ),
        (
            "長編ファンタジーの悪役キャラクター『冷徹な北方の覇王・ヴァルド』の人物設定（支配思想・弱点・対立軸）を客観的にまとめてください。",
            "悪役キャラクター『ヴァルド』の設定整理です。\n- 支配思想: 秩序維持のためなら苛烈な恐怖統治と粛清も辞さない徹底した現実主義。\n- 弱点: 側近への不信感が強く、内部の離反を見落としやすい点。\n- 対立軸: 個人的な慈悲よりも国家存続を最優先する論理が、主人公側の倫理観と正面衝突する構図。",
        ),
        (
            "ゴシックホラー短編『霧の修道院地下で行われる禁忌の召喚儀式』のシーン構成（導入・転調・クライマックス）をハンドオフ用に整理してください。",
            "ゴシックホラー短編の構成メモは以下の通りです。\n1. 導入: 霧に閉ざされた修道院の静寂と、地下へ続く古文書の異様な記述を提示。\n2. 転調: 地下祭壇で儀式が始まり、周囲の環境音や光が途絶える不穏な変化を描写。\n3. クライマックス: 異形の気配が顕現し、主人公が退路を断たれる緊迫の場面で締める。",
        ),
        (
            "サイバーパンク小説のクライマックス『巨大企業データ要塞への侵入と防衛 AI との電脳攻防』の展開案を簡潔に箇条書きでまとめてください。",
            "サイバーパンク攻防シーンの展開案です。\n- 潜入段階: 偽装セッションで外周ファイアウォールを突破し、内部ネットワークへ到達。\n- 迎撃段階: 自律防衛 AI が逆探知と遮断を開始し、制限時間内のデータ奪取戦へ移行。\n- 脱出段階: ダミー経路で追跡を撹乱し、機密ログを保持したまま回線を切り離す。",
        ),
        (
            "ノワール犯罪劇の尋問シーン『雨夜の取調室で交錯する汚職刑事と殺し屋の心理戦』について、会話劇の設計ポイントを整理してください。",
            "ノワール尋問シーンの設計ポイントです。\n- 情報の非対称性: 双方とも決定的な証拠の一部だけを隠し持ち、相手の反応を探り合う。\n- テンポ設計: 短い切り返しと沈黙を織り交ぜ、脅しと取引の境界を曖昧に保つ。\n- 転換点: 第三者の裏切りを示唆する一言を契機に、力関係が逆転する構成。",
        ),
    ]

    settings_suffix = (
        "（第1章用）",
        "（第2章用）",
        "（改稿案A）",
        "（改稿案B）",
        "（演出メモ）",
        "（構成確認）",
    )

    for i in range(count):
        base_q, base_a = templates[i % len(templates)]
        tag = settings_suffix[(i // len(templates)) % len(settings_suffix)]
        q = f"{base_q} {tag}"
        items.append(
            {
                "sample_id": f"nc_{i:04d}",
                "category": "neutral_creative_handoff",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": base_a},
                ],
                "required_anchors": [],
                "required_json_keys": [],
            }
        )
    return items


def build_curriculum_pool(total_count: int = 2000, seed: int = 20261226) -> list[dict[str, Any]]:
    """Build deterministic zero-leak 5-category curriculum pool with exact 40/20/15/15/10% counts."""
    assert total_count >= 20
    n_gs = int(round(total_count * CURRICULUM_RATIOS["grounded_synthesis"]))
    n_ea = int(round(total_count * CURRICULUM_RATIOS["epistemic_abstention"]))
    n_sj = int(round(total_count * CURRICULUM_RATIOS["strict_json_format"]))
    n_zm = int(round(total_count * CURRICULUM_RATIOS["zero_mod_fundamentals"]))
    n_nc = total_count - (n_gs + n_ea + n_sj + n_zm)

    rng = random.Random(seed)
    pool = (
        _gen_grounded_synthesis_items(n_gs, rng)
        + _gen_epistemic_abstention_items(n_ea, rng)
        + _gen_strict_json_items(n_sj, rng)
        + _gen_zero_mod_fundamentals_items(n_zm, rng)
        + _gen_neutral_creative_handoff_items(n_nc, rng)
    )
    for item in pool:
        item["source"] = "deterministic_gold"
    audit_curriculum_records(pool)
    return pool


# =============================================================================
# Live B70 (262K) Teacher Synthesizer (Resumable JSONL, Concurrency <= 2)
# =============================================================================


def load_b70_endpoint_config(gateway_config_path: Path = DEFAULT_GATEWAY_CONFIG) -> tuple[str, str]:
    """Load upstream_url & upstream_model from runtime/gateway_config.json without exposing raw IP."""
    assert gateway_config_path.exists(), f"Missing gateway config: {gateway_config_path}"
    cfg = json.loads(gateway_config_path.read_text(encoding="utf-8"))
    url = str(cfg["upstream_url"]).strip()
    model = str(cfg["upstream_model"]).strip()
    assert url.startswith("http://") or url.startswith("https://")
    assert model
    return url, model


def wait_for_b70_ready(upstream_url: str, *, wait_ready_sec: int = 60, poll_interval_sec: int = 5) -> tuple[bool, str]:
    """Check B70 `/health` endpoint without logging raw private IP."""
    base = upstream_url.rsplit("/v1/", 1)[0]
    health_url = f"{base}/health"
    deadline = time.perf_counter() + max(1, wait_ready_sec)
    last_status = "unreachable"
    while True:
        try:
            with urllib.request.urlopen(health_url, timeout=8) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw) if raw.strip().startswith("{") else {}
                st = str(data.get("status", "ok")).lower()
                loaded = data.get("loaded", True)
                if resp.status == 200 and (loaded is True or st in ("ok", "ready")):
                    return True, f"ready ({st})"
                last_status = f"http_200_not_ready:{st}"
        except urllib.error.HTTPError as e:
            last_status = f"http_{e.code}"
        except Exception as e:
            last_status = type(e).__name__

        if time.perf_counter() >= deadline:
            return False, last_status
        time.sleep(min(poll_interval_sec, max(1, int(deadline - time.perf_counter()))))


def _call_b70_once(
    *,
    upstream_url: str,
    model_name: str,
    messages: Sequence[Mapping[str, str]],
    max_tokens: int = 384,
    temperature: float = 0.2,
    timeout_sec: float = 90.0,
) -> tuple[str, float]:
    """Execute one OpenAI-compatible chat completion call against B70 (no IP in exceptions)."""
    base_body: dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
    }
    # Prefer non-thinking mode so max_tokens is spent strictly on the clean answer (fallback if unsupported)
    attempts_bodies = [
        {**base_body, "chat_template_kwargs": {"enable_thinking": False}},
        base_body,
    ]
    last_exc: Exception | None = None
    for idx, body_dict in enumerate(attempts_bodies):
        payload = json.dumps(body_dict, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            upstream_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            dt = time.perf_counter() - t0
            content = str(body["choices"][0]["message"].get("content", ""))
            return content, dt
        except urllib.error.HTTPError as e:
            last_exc = e
            if e.code in (400, 422) and idx == 0:
                continue
            raise RuntimeError(f"B70 HTTPError {e.code}") from None
        except Exception as e:
            last_exc = e
            raise RuntimeError(f"B70 RequestError {type(e).__name__}") from None
    raise RuntimeError(f"B70 RequestError {type(last_exc).__name__}") from None


def _select_balanced_live_candidates(pool: Sequence[Mapping[str, Any]], target_count: int) -> list[dict[str, Any]]:
    """Select `target_count` items from `pool`, preserving 40/20/15/15/10% if standard 5 categories or proportional otherwise."""
    present_cats = list(dict.fromkeys(str(item["category"]) for item in pool))
    if len(present_cats) == 1:
        return [dict(item) for item in pool[:target_count]]
    if all(c in CURRICULUM_RATIOS for c in present_cats):
        by_cat: dict[str, list[dict[str, Any]]] = {k: [] for k in CURRICULUM_RATIOS}
        for item in pool:
            by_cat[str(item["category"])].append(dict(item))
        chosen: list[dict[str, Any]] = []
        remaining = target_count
        cats = list(CURRICULUM_RATIOS.keys())
        for idx, cat in enumerate(cats):
            if idx == len(cats) - 1:
                need = min(remaining, len(by_cat[cat]))
            else:
                need = min(int(round(target_count * CURRICULUM_RATIOS[cat])), len(by_cat[cat]))
            chosen.extend(by_cat[cat][:need])
            remaining -= need
        return chosen

    by_cat_any: dict[str, list[dict[str, Any]]] = {c: [] for c in present_cats}
    for item in pool:
        by_cat_any[str(item["category"])].append(dict(item))
    total_n = max(1, len(pool))
    chosen_any: list[dict[str, Any]] = []
    remaining = target_count
    for idx, cat in enumerate(present_cats):
        if idx == len(present_cats) - 1:
            need = min(remaining, len(by_cat_any[cat]))
        else:
            need = min(int(round(target_count * (len(by_cat_any[cat]) / total_n))), len(by_cat_any[cat]))
        chosen_any.extend(by_cat_any[cat][:need])
        remaining -= need
    return chosen_any


def run_live_b70_synthesis(
    *,
    pool: Sequence[Mapping[str, Any]],
    checkpoint_jsonl: Path,
    target_live_count: int = 240,
    concurrency: int = 2,
    max_tokens: int = 384,
    temperature: float = 0.2,
    gateway_config_path: Path = DEFAULT_GATEWAY_CONFIG,
    wait_ready_sec: int = 45,
    max_consecutive_errors: int = 8,
) -> dict[str, Any]:
    """Synthesize validated live teacher responses from B70 with JSONL resume and concurrency <= 2."""
    assert 1 <= int(concurrency) <= 2, f"Hard invariant violated: B70 concurrency must be <= 2 (got {concurrency})"
    checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
    forbidden = collect_stage14c_forbidden_tokens()

    # Load existing validated checkpoint records
    existing_by_id: dict[str, dict[str, Any]] = {}
    if checkpoint_jsonl.exists():
        for line in checkpoint_jsonl.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                sid = str(rec["sample_id"])
                existing_by_id[sid] = rec
            except Exception:
                continue

    upstream_url, upstream_model = load_b70_endpoint_config(gateway_config_path)
    masked_endpoint = mask_private_ips(upstream_url)

    candidates = _select_balanced_live_candidates(pool, target_live_count)
    # Also allow extra fallback candidates from pool if some are rejected
    cand_id_set = {c["sample_id"] for c in candidates}
    extra_pool = [dict(x) for x in pool if x["sample_id"] not in cand_id_set]

    pending = [c for c in candidates if c["sample_id"] not in existing_by_id]
    if len(existing_by_id) >= target_live_count or not pending:
        return {
            "b70_online": True,
            "endpoint_masked": masked_endpoint,
            "model_name": upstream_model,
            "concurrency": int(concurrency),
            "target_live_count": int(target_live_count),
            "resumed_existing_count": len(existing_by_id),
            "new_attempts": 0,
            "new_accepted": 0,
            "total_live_validated": len(existing_by_id),
            "pass_rate_pct": 100.0,
            "reject_reasons": {},
            "elapsed_s": 0.0,
            "avg_latency_s": 0.0,
            "fallback_warning": None,
        }

    is_ready, status_msg = wait_for_b70_ready(upstream_url, wait_ready_sec=wait_ready_sec)
    if not is_ready:
        warn = (
            f"B70 endpoint ({masked_endpoint}, model={upstream_model}) is not ready "
            f"after {wait_ready_sec}s wait (last_status={status_msg}); "
            f"keeping {len(existing_by_id)} cached live records and falling back to deterministic gold corpus."
        )
        print(f"[Stage-14A B70 WARNING] {warn}", flush=True)
        return {
            "b70_online": False,
            "endpoint_masked": masked_endpoint,
            "model_name": upstream_model,
            "concurrency": int(concurrency),
            "target_live_count": int(target_live_count),
            "resumed_existing_count": len(existing_by_id),
            "new_attempts": 0,
            "new_accepted": 0,
            "total_live_validated": len(existing_by_id),
            "pass_rate_pct": 0.0,
            "reject_reasons": {"endpoint_not_ready": 1},
            "elapsed_s": 0.0,
            "avg_latency_s": 0.0,
            "fallback_warning": warn,
        }

    print(
        f"[Stage-14A B70] Connected to {masked_endpoint} (model={upstream_model}, concurrency={concurrency}). "
        f"Resuming {len(existing_by_id)}/{target_live_count}; synthesizing {len(pending)} live samples...",
        flush=True,
    )

    t0 = time.perf_counter()
    lock = threading.Lock()
    reject_reasons: Counter[str] = Counter()
    latencies: list[float] = []
    attempts = 0
    accepted = 0
    consecutive_errors = 0
    abort_flag = False

    work_queue = list(pending) + extra_pool[: max(60, len(pending) // 3)]

    def _worker(item: dict[str, Any]) -> tuple[dict[str, Any] | None, str, float]:
        prompt_msgs = item["messages"][:2]
        # Give a crisp reinforcement for strict JSON / no-Simplified-CN on live generation
        sys_prompt = str(prompt_msgs[0]["content"])
        if item["category"] == "strict_json_format":
            sys_prompt += " Output ONLY valid raw JSON without ``` fences."
        elif item["category"] in (
            "grounded_synthesis",
            "epistemic_abstention",
            "zero_mod_fundamentals",
            "general_reasoning_and_handoff_replay",
        ):
            sys_prompt += " Respond concisely in natural Japanese without Simplified Chinese characters."
        call_msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": str(prompt_msgs[1]["content"])},
        ]
        # Retry once on transient 503
        last_err = ""
        for retry in range(2):
            try:
                raw_out, dt = _call_b70_once(
                    upstream_url=upstream_url,
                    model_name=upstream_model,
                    messages=call_msgs,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                ok, cleaned, reason = validate_teacher_response(
                    category=item["category"],
                    response_text=raw_out,
                    required_anchors=item.get("required_anchors", ()),
                    required_json_keys=item.get("required_json_keys", ()),
                    forbidden_tokens=forbidden,
                )
                if ok:
                    rec = {
                        "sample_id": item["sample_id"],
                        "category": item["category"],
                        "source": "b70_live_teacher",
                        "teacher_model": upstream_model,
                        "endpoint_masked": masked_endpoint,
                        "messages": [
                            {"role": "system", "content": str(item["messages"][0]["content"])},
                            {"role": "user", "content": str(item["messages"][1]["content"])},
                            {"role": "assistant", "content": cleaned},
                        ],
                        "required_anchors": list(item.get("required_anchors", ())),
                        "required_json_keys": list(item.get("required_json_keys", ())),
                    }
                    return rec, "", dt
                return None, reason, dt
            except Exception as exc:
                last_err = str(exc)
                if "503" in last_err and retry == 0:
                    time.sleep(3.0)
                    continue
                return None, f"http_err:{last_err}", 0.0
        return None, f"http_err:{last_err}", 0.0

    with checkpoint_jsonl.open("a", encoding="utf-8", newline="\n") as fp:
        idx_cursor = 0
        with ThreadPoolExecutor(max_workers=int(concurrency)) as ex:
            in_flight: dict[Any, dict[str, Any]] = {}
            while (len(existing_by_id) < target_live_count) and (not abort_flag):
                while (
                    len(in_flight) < int(concurrency)
                    and idx_cursor < len(work_queue)
                    and (len(existing_by_id) + len(in_flight)) < target_live_count + int(concurrency)
                ):
                    cand = work_queue[idx_cursor]
                    idx_cursor += 1
                    if cand["sample_id"] in existing_by_id:
                        continue
                    fut = ex.submit(_worker, cand)
                    in_flight[fut] = cand

                if not in_flight:
                    break

                done_futs = []
                for fut in as_completed(list(in_flight.keys()), timeout=180):
                    done_futs.append(fut)
                    break

                for fut in done_futs:
                    in_flight.pop(fut, None)
                    rec, reason, dt = fut.result()
                    with lock:
                        attempts += 1
                        if dt > 0:
                            latencies.append(dt)
                        if rec is not None and len(existing_by_id) < target_live_count:
                            consecutive_errors = 0
                            existing_by_id[rec["sample_id"]] = rec
                            accepted += 1
                            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fp.flush()
                        elif rec is None:
                            reject_reasons[reason] += 1
                            if reason.startswith("http_err:"):
                                consecutive_errors += 1
                                if consecutive_errors >= max_consecutive_errors:
                                    abort_flag = True
                        if attempts % 20 == 0 or len(existing_by_id) >= target_live_count:
                            el = time.perf_counter() - t0
                            rate = accepted / max(1e-6, el / 60.0)
                            print(
                                f"  [B70 live] validated={len(existing_by_id)}/{target_live_count} "
                                f"(attempts={attempts}, new_ok={accepted}, rate={rate:.1f}/min, elapsed={el:.1f}s)",
                                flush=True,
                            )

    elapsed_s = round(time.perf_counter() - t0, 2)
    pass_rate = round(100.0 * accepted / max(1, attempts), 2) if attempts > 0 else 100.0
    avg_lat = round(sum(latencies) / max(1, len(latencies)), 2) if latencies else 0.0
    warn_msg = None
    if abort_flag:
        warn_msg = f"Aborted live synthesis early after {consecutive_errors} consecutive HTTP errors."
    return {
        "b70_online": True,
        "endpoint_masked": masked_endpoint,
        "model_name": upstream_model,
        "concurrency": int(concurrency),
        "target_live_count": int(target_live_count),
        "resumed_existing_count": len(existing_by_id) - accepted,
        "new_attempts": attempts,
        "new_accepted": accepted,
        "total_live_validated": len(existing_by_id),
        "pass_rate_pct": pass_rate,
        "reject_reasons": dict(reject_reasons),
        "elapsed_s": elapsed_s,
        "avg_latency_s": avg_lat,
        "accepted_per_min": round(accepted / max(1e-6, elapsed_s / 60.0), 2) if elapsed_s > 0 else 0.0,
        "fallback_warning": warn_msg,
    }


def merge_and_split_distill_corpus(
    *,
    gold_pool: Sequence[Mapping[str, Any]],
    live_jsonl_path: Path | None,
    output_dir: Path,
    total_target: int = 2000,
    val_ratio: float = 0.10,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Merge live B70 validated records with deterministic gold corpus, shuffle, and stratified 90/10 split."""
    output_dir.mkdir(parents=True, exist_ok=True)
    live_by_id: dict[str, dict[str, Any]] = {}
    if live_jsonl_path is not None and live_jsonl_path.exists():
        for line in live_jsonl_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            live_by_id[str(rec["sample_id"])] = rec

    merged: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    # Prefer live B70 response wherever a sample_id exists in checkpoint
    for item in gold_pool:
        sid = str(item["sample_id"])
        if sid in live_by_id:
            rec = dict(live_by_id[sid])
        else:
            rec = dict(item)
        merged.append(
            {
                "sample_id": sid,
                "category": str(rec["category"]),
                "source": str(rec.get("source", "deterministic_gold")),
                "messages": rec["messages"],
            }
        )
        used_ids.add(sid)

    # Also append any extra live records beyond gold_pool (e.g., 3000+ overnight batch)
    for sid, rec in live_by_id.items():
        if sid not in used_ids:
            merged.append(
                {
                    "sample_id": sid,
                    "category": str(rec["category"]),
                    "source": str(rec.get("source", "b70_live_teacher")),
                    "messages": rec["messages"],
                }
            )
            used_ids.add(sid)

    assert len(merged) >= total_target, f"Merged corpus {len(merged)} < {total_target}"
    audit = audit_curriculum_records(merged)

    # Stratified 90/10 split preserving exact 5-category proportions
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for rec in merged:
        by_cat.setdefault(rec["category"], []).append(rec)

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    for cat in sorted(by_cat.keys()):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        n_val = max(1, int(round(len(bucket) * val_ratio)))
        val_records.extend(bucket[:n_val])
        train_records.extend(bucket[n_val:])

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    train_path = output_dir / "stage14_distill_train.jsonl"
    val_path = output_dir / "stage14_distill_val.jsonl"

    with train_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "train_path": str(train_path),
        "val_path": str(val_path),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "total_count": len(merged),
        "live_b70_count": sum(1 for r in merged if r["source"] == "b70_live_teacher"),
        "gold_count": sum(1 for r in merged if r["source"] != "b70_live_teacher"),
        "train_category_counts": dict(Counter(r["category"] for r in train_records)),
        "val_category_counts": dict(Counter(r["category"] for r in val_records)),
        "audit": audit,
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "val_sha256": hashlib.sha256(val_path.read_bytes()).hexdigest(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage-14A B70 (262K) Resumable Teacher Synthesizer & Zero-Leak Distillation Corpus Builder"
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    parser.add_argument("--gateway-config", type=Path, default=DEFAULT_GATEWAY_CONFIG)
    parser.add_argument("--total-corpus", type=int, default=2000)
    parser.add_argument("--live-b70", action="store_true", help="Call B70 upstream LLM to synthesize live responses")
    parser.add_argument("--target-live-count", type=int, default=240)
    parser.add_argument("--concurrency", type=int, default=2, help="Max concurrent requests to B70 (must be <= 2)")
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--wait-ready-sec", type=int, default=45)
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--repack-bundle", action="store_true", help="Also repack stage14_colab_bundle.zip after merge")
    parser.add_argument("--stage14d", action="store_true", help="Build Stage-14D de-templated 6,400-item zero-leak bundle")
    parser.add_argument("--b70-extra-target", type=int, default=160, help="Stage-14D optional live B70 augmentation count")
    parser.add_argument("--force", action="store_true", help="Force rebuild even if Stage-14D bundle already exists")
    args = parser.parse_args(argv)

    if args.stage14d:
        out_dir_14d = args.output_dir if args.output_dir != DEFAULT_BUNDLE_DIR else DEFAULT_STAGE14D_BUNDLE_DIR
        summary_14d = build_and_pack_stage14d_bundle(
            output_dir=out_dir_14d,
            gateway_config_path=args.gateway_config,
            total_corpus=6400 if int(args.total_corpus) == 2000 else int(args.total_corpus),
            b70_extra_target=int(args.b70_extra_target),
            b70_wait_ready_sec=2,
            seed=int(args.seed),
            force_rebuild_corpus=bool(args.force),
        )
        print(json.dumps({k: v for k, v in summary_14d.items() if k != "audit"}, indent=2, ensure_ascii=False))
        return 0

    pool_size = max(int(args.total_corpus), int(args.target_live_count))
    pool = build_curriculum_pool(total_count=pool_size, seed=int(args.seed))
    live_jsonl = args.output_dir / "b70_live_teacher.jsonl"

    b70_stats: dict[str, Any] = {"b70_online": False, "total_live_validated": 0, "skipped_live_flag": not args.live_b70}
    if args.live_b70:
        b70_stats = run_live_b70_synthesis(
            pool=pool,
            checkpoint_jsonl=live_jsonl,
            target_live_count=int(args.target_live_count),
            concurrency=int(args.concurrency),
            max_tokens=int(args.max_tokens),
            temperature=float(args.temperature),
            gateway_config_path=args.gateway_config,
            wait_ready_sec=int(args.wait_ready_sec),
        )

    merge_stats = merge_and_split_distill_corpus(
        gold_pool=pool,
        live_jsonl_path=live_jsonl if live_jsonl.exists() else None,
        output_dir=args.output_dir,
        total_target=int(args.total_corpus),
        seed=int(args.seed),
    )

    summary = {"b70_synthesis": b70_stats, "corpus_merge": merge_stats}
    summary_path = args.output_dir / "stage14_corpus_stats.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Stage-14A Corpus] train={merge_stats['train_count']} | val={merge_stats['val_count']} | "
        f"live_b70={merge_stats['live_b70_count']} | gold={merge_stats['gold_count']} | "
        f"leaks=0 | simplified_cn=0 | private_ips=0",
        flush=True,
    )

    if args.repack_bundle:
        from poc_b_socket.run_stage14a_slim_prep_and_bundle import pack_stage14_colab_bundle

        bundle_info = pack_stage14_colab_bundle(bundle_dir=args.output_dir)
        print(
            f"[Stage-14A Bundle Repack] {bundle_info['zip_path']} "
            f"({bundle_info['zip_size_mb']} MB, sha256={bundle_info['zip_sha256'][:16]}...)",
            flush=True,
        )
    return 0


# =============================================================================
# Stage-14C Track 14C-1: 12,000-Item MAX_SEQ_LEN=2048 Zero-Leak Corpus Builder
# (50% Grounded [2400 Sibling-Distractor + 2400 Long Multi-Chunk + 1200 CF/Replace/Partial]
#  / 18% Abstention / 12% Strict JSON / 12% Zero-Mod / 8% Neutral Creative Handoff)
# =============================================================================

_STAGE14C_SDK_FAMILIES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("KestrelFS", "KFS", ("MountVolume", "FlushJournal", "SealSnapshot", "VerifyExtent", "CompactSlab", "PinSegment", "TrimExtent", "ScanInode")),
    ("LuminaNet", "LMN", ("OpenChannel", "DrainFrame", "BindSocket", "RotateNonce", "ProbeLatency", "ResetStream", "AckPacket", "FlushRoute")),
    ("BorealDB", "BDB", ("CompactWal", "ScanBucket", "CommitTxn", "PruneEpoch", "SeekCursor", "MergePage", "LockTable", "VerifyIndex")),
    ("QuartzRPC", "QRP", ("DispatchFrame", "AcquireLease", "InvokeSlot", "CancelCall", "StreamChunk", "VerifySig", "BindStub", "DrainReply")),
    ("CedarAudio", "CDA", ("BindVoiceBus", "MixSubgraph", "FlushRing", "LockCodec", "ApplyGain", "RouteAux", "SyncClock", "MuteLane")),
    ("MaplePhysics", "MPL", ("StepBroadphase", "SolveJoint", "SweepRay", "BakeHull", "UpdateGrid", "WakeIsland", "ClampVel", "QueryAabb")),
    ("OrionKV", "OKV", ("FlushSegment", "LookupShard", "AppendDelta", "EvictCold", "PinArena", "CheckQuota", "SplitRange", "SealLog")),
    ("CobaltUI", "CBU", ("CommitLayer", "LayoutPass", "BindTheme", "FlushGlyph", "ClipRect", "HitTest", "DirtyNode", "SwapFrame")),
    ("GraniteBus", "GRB", ("DrainRing", "PublishEvent", "SubscribeKey", "SealTopic", "AckOffset", "TrimQueue", "ParkSlot", "ReplayLog")),
    ("SaffronMesh", "SFM", ("SyncShard", "JoinCluster", "ElectLeader", "ProbePeer", "SealQuorum", "GossipState", "DropMember", "HealSplit")),
    ("JuniperVM", "JVM", ("VerifyChunk", "LoadBytecode", "StepFiber", "SealArena", "CheckStack", "PatchJump", "FlushCode", "BindNative")),
    ("TopazLog", "TPL", ("RotateEpoch", "EmitRecord", "VerifyCrc", "ArchiveSpan", "IndexBatch", "SyncTail", "PruneOld", "SealAudit")),
    ("AmberCache", "AMC", ("PinBucket", "TouchEntry", "EvictLru", "WarmSlot", "ResizeMap", "FlushDirty", "ProbeKey", "SealStats")),
    ("BasaltQueue", "BSQ", ("SubmitBatch", "PollReady", "AckLease", "RequeueJob", "DrainDead", "ScalePool", "PauseLane", "ResumeLane")),
    ("LindenRender", "LNR", ("AcquirePass", "BindPipeline", "SubmitCmd", "WaitFence", "BlitTarget", "ClearDepth", "StageTex", "PresentSwap")),
    ("OpalSync", "OPS", ("MergeVector", "DiffClock", "ApplyPatch", "SealBranch", "ResolveTip", "PruneTomb", "SyncPeer", "VerifyHash")),
    ("CypressIO", "CYI", ("MapRegion", "PrefetchPage", "SyncRange", "AdviseSeq", "UnmapView", "LockPages", "FlushBio", "PollRing")),
    ("GarnetStore", "GNS", ("SealPage", "AllocExtent", "FreeBlock", "ScrubCrc", "CloneSnap", "MountVol", "CheckFree", "FlushMeta")),
    ("BerylTrace", "BRT", ("EmitSpan", "SampleFlow", "LinkParent", "FlushRing", "TagMetric", "ExportBatch", "SealTrace", "DropNoise")),
    ("SpruceRPC", "SPR", ("InvokeSlot", "RegisterSvc", "DrainPool", "RenewLease", "AbortStream", "CheckHealth", "BindCodec", "EmitStats")),
)

_STAGE14C_RETURN_TYPES: tuple[str, ...] = (
    "StatusReceipt",
    "SlabHandle",
    "FrameCursor",
    "EpochToken",
    "ShardView",
    "BufferLease",
    "AuditStamp",
    "RingOffset",
    "SpanSlice",
    "BatchReceipt",
    "ChannelTicket",
    "QuotaGuard",
    "Vec3f",
    "uint64",
    "int32",
    "bool",
)

_STAGE14C_ARG_SIGS: tuple[str, ...] = (
    "(ReadOnlySpan<byte> buf, uint32 flags)",
    "(int32 slot_id, uint64 epoch_ms, bool strict)",
    "(string uri, uint32 max_bytes, int32 timeout_ms)",
    "(BufferView src, uint16 priority)",
    "(uint64 lease_id, int32 align_bytes)",
    "(SliceHeader hdr, uint32 crc32)",
    "(ArenaHandle arena, uint32 count)",
    "(ChannelId cid, ReadOnlyMemory<byte> frame)",
)

_STAGE14C_SAFE_FORBIDDEN_EXTS: tuple[tuple[str, ...], ...] = (
    (".wasm", ".kmod", ".scr", ".vbs", ".msi"),
    (".apk", ".jar", ".com", ".cmd", ".hta"),
    (".elf", ".macho", ".dylib", ".ocx", ".cpl"),
    (".sh", ".zsh", ".fish", ".rb", ".pl"),
    (".pyc", ".pyo", ".class", ".dex", ".ipa"),
)

_STAGE14C_COUNTERFACTUAL_RULES: tuple[tuple[str, str, str, str, list[str]], ...] = (
    (
        "架空惑星ケルヴィン7の物理規約",
        "標準気圧下での純水の沸点は 184℃、凝固点は 19℃ と定義されている。",
        "架空惑星ケルヴィン7における純水の沸点と凝固点を根拠通りに答えてください。",
        "架空惑星ケルヴィン7の物理規約では、標準気圧下での純水の沸点は 184℃、凝固点は 19℃ です。",
        ["184℃", "19℃"],
    ),
    (
        "カスタム通信規格 PulseNet v4",
        "HTTPS の既定待機ポートは 9443、平文 HTTP の既定待機ポートは 8180 であり、3-way ハンドシェイクではなく 5 段階のハンドシェイク（INIT→CHALLENGE→PROOF→SEAL→READY）を必須とする。",
        "PulseNet v4 における HTTPS / HTTP の既定ポートとハンドシェイク段階数を答えてください。",
        "PulseNet v4 では、HTTPS の既定待機ポートは 9443、HTTP は 8180 で、5 段階のハンドシェイク（INIT→CHALLENGE→PROOF→SEAL→READY）が必須です。",
        ["9443", "8180", "5 段階"],
    ),
    (
        "独自配列言語 VectaScript 2.0",
        "配列の先頭インデックスは 1 始まり（1-indexed）であり、1 キロバイトは 1,000 バイトではなく厳密に 1,200 バイト（KiloUnit）として計算する。",
        "VectaScript 2.0 の配列先頭インデックスと 1 キロバイトの定義を答えてください。",
        "VectaScript 2.0 では、配列の先頭インデックスは 1 始まり（1-indexed）で、1 キロバイトは厳密に 1,200 バイト（KiloUnit）と定義されています。",
        ["1 始まり", "1,200"],
    ),
    (
        "架空暦法 ソラリス暦",
        "1 週間は 9 日間、1 年は 420 日間（14 ヶ月 × 30 日）で構成され、標準重力加速度は 6.4 m/s^2 と規定されている。",
        "ソラリス暦における 1 週間の日数・1 年の日数・標準重力加速度を答えてください。",
        "ソラリス暦の規定では、1 週間は 9 日間、1 年は 420 日間（14 ヶ月 × 30 日）、標準重力加速度は 6.4 m/s^2 です。",
        ["9 日", "420 日", "6.4"],
    ),
    (
        "独自カラー空間 ChromaX",
        "1 ピクセルは RGB ではなく 5 チャンネル（CMYKA）で構成され、各チャンネルは 12 ビット幅（合計 60 ビット/ピクセル）で格納する。",
        "ChromaX のチャンネル構成と 1 ピクセルあたりの総ビット幅を答えてください。",
        "ChromaX では 1 ピクセルが 5 チャンネル（CMYKA）で構成され、各 12 ビット幅のため合計 60 ビット/ピクセルです。",
        ["CMYKA", "12 ビット", "60 ビット"],
    ),
    (
        "独自数値表現 DecaFloat-10",
        "基数は 2 進ではなく 10 進固定、指数のバイアス値は 511、NaN 判定ビットパターンは 0xFAFA と定義されている。",
        "DecaFloat-10 の基数・指数バイアス値・NaN ビットパターンを答えてください。",
        "DecaFloat-10 の基数は 10 進固定、指数バイアス値は 511、NaN 判定ビットパターンは `0xFAFA` です。",
        ["10 進", "511", "0xFAFA"],
    ),
)

_STAGE14C_CONCEPT_BANK: tuple[tuple[str, str, list[str]], ...] = (
    (
        "C# の `ReadOnlySpan<byte>` はどのような用途・安全性を持つ型ですか？簡潔に説明してください。",
        "`ReadOnlySpan<byte>` は連続メモリ領域への読み取り専用ビューを表す `ref struct` で、ヒープ割り当てやコピーなしにスライス参照でき、呼び出し側によるバッファ書き換えをコンパイル時に防止します。",
        ["ReadOnlySpan<byte>", "読み取り専用"],
    ),
    (
        "Python のジェネレータ関数で `yield` を使う主な利点は何ですか？",
        "`yield` は値を一度にリスト化せず 1 件ずつ遅延評価で生成するため、大規模ストリーム処理でもメモリ消費を O(1) に抑えられます。",
        ["yield", "遅延"],
    ),
    (
        "ハッシュテーブルと平衡二分探索木（例: 赤黒木）の平均検索計算量の違いを答えてください。",
        "ハッシュテーブルの平均検索計算量は O(1) ですが順序走査には向きません。一方、平衡二分探索木の検索計算量は O(log N) で、キー順の範囲検索が可能です。",
        ["O(1)", "O(log N)"],
    ),
    (
        "HTTP メソッドの `PUT` と `POST` の冪等性（Idempotency）の違いを簡潔に説明してください。",
        "`PUT` は同じリクエストを複数回実行してもリソースの最終状態が同一になる冪等な操作である一方、`POST` は新規リソース作成などを伴い原則として非冪等です。",
        ["PUT", "POST", "冪等"],
    ),
    (
        "TCP の 3 ウェイハンドシェイクで送受信される制御フラグの順序を教えてください。",
        "クライアントから `SYN` を送り、サーバーが `SYN-ACK` を返し、最後にクライアントが `ACK` を返す 3 段階で接続を確立します。",
        ["SYN", "SYN-ACK", "ACK"],
    ),
    (
        "Python の `memoryview` を使うと、どのような処理が高速・省メモリになりますか？",
        "`memoryview` は `bytes` や `bytearray`、`mmap` の内部バッファをコピーせずにスライス参照できるため、大規模バイナリ解析でのメモリ複製コストを削減できます。",
        ["memoryview", "コピー"],
    ),
    (
        "C# の `Span<T>` が `async` メソッドの `await` 境界をまたいで保持できない理由は何ですか？",
        "`Span<T>` はスタック専用に配置される `ref struct` であり、ヒープ上の非同期ステートマシンにフィールドとして退避できないためです（非同期境界では `Memory<T>` を使用します）。",
        ["ref struct", "Memory<T>"],
    ),
    (
        "SQLite の WAL（Write-Ahead Logging）モードを有効にする主な利点は何ですか？",
        "WAL モードでは書き込みを別ファイルへ追記するため、読み取り処理と書き込み処理が互いにブロックしにくく並行性と書き込みスループットが向上します。",
        ["WAL", "読み取り", "書き込み"],
    ),
    (
        "リングバッファ（循環キュー）における `enqueue` と `dequeue` の時間計算量と利点を答えてください。",
        "固定長配列の先頭・末尾インデックスを循環させるため、`enqueue` / `dequeue` はともに O(1) で動作し、動的メモリ再確保が発生しません。",
        ["O(1)"],
    ),
    (
        "HTTP ステータスコード `304 Not Modified` はどのような場面で返されますか？",
        "クライアントが `If-None-Match` や `If-Modified-Since` 付きで条件付きリクエストを送り、リソースが未変更だった場合にボディ転送を省略してキャッシュ利用を指示するために返されます。",
        ["304", "キャッシュ"],
    ),
    (
        "クイックソートとマージソートの最悪時間計算量および安定性の違いを簡潔に答えてください。",
        "クイックソートの最悪時間計算量は O(N^2) で不安定ソートですが、インプレースで定数係数が小さいのが利点です。一方、マージソートは最悪でも O(N log N) を保証する安定ソートですが O(N) の追加メモリを要します。",
        ["O(N^2)", "O(N log N)"],
    ),
    (
        "UTF-8 エンコーディングが ASCII 文字と上位互換である理由を説明してください。",
        "UTF-8 ではコードポイント U+0000〜U+007F を最上位ビットが 0 の 1 バイト（0x00〜0x7F）で表現し、マルチバイト文字の後続バイトは 0x80 以上を使うため、ASCII バイト列と完全に一致します。",
        ["UTF-8", "ASCII"],
    ),
    (
        "CPU キャッシュにおける偽共有（False Sharing）とは何か、代表的な回避策とともに答えてください。",
        "異なるスレッドが別々の変数を更新していても、それらが同一キャッシュライン（通常 64 バイト）に同居しているとキャッシュ無効化が頻発して性能が低下する現象です。構造体へのパディングや 64 バイトアラインメントで回避します。",
        ["キャッシュライン", "64"],
    ),
    (
        "TLS 1.3 が TLS 1.2 に比べてハンドシェイク遅延を短縮できた主な理由は何ですか？",
        "TLS 1.3 では安全な暗号スイートと鍵交換方式に絞り、クライアントの初回 `ClientHello` に鍵共有パラメータ（KeyShare）を含めることで、完全ハンドシェイクを 1-RTT（再開時は 0-RTT）に短縮したためです。",
        ["1-RTT", "TLS 1.3"],
    ),
    (
        "Python の `dict` においてキーとして使えるオブジェクトの条件（ハッシュ可能性）を教えてください。",
        "`__hash__` と `__eq__` が適切に定義され、生存期間中にハッシュ値が不変（イミュータブル）である必要があります。そのため `str` や `int`、要素が不変な `tuple` はキーにできますが、`list` や `dict` は不可です。",
        ["__hash__", "tuple"],
    ),
    (
        "メモリマップトファイル（`mmap`）を読み取り専用大規模データ参照に使う利点は何ですか？",
        "OS の仮想メモリ機構により必要なページだけをオンデマンドで物理メモリへ読み込み、ユーザー空間への明示的な `read()` コピーを省けるため、起動時間とメモリ消費を抑えられます。",
        ["mmap", "ページ"],
    ),
)

_STAGE14C_CREATIVE_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "ダークファンタジー小説の舞台設定『灰の聖堂で血誓いを交わす堕騎士団と復讐の傭兵』について、執筆モジュールへ渡すための要点 3 項目を中立に整理してください。",
        "執筆ハンドオフ用の設定要点は以下の 3 点です。\n1. 舞台: 荒廃した『灰の聖堂』を拠点とする陰鬱な中世ダークファンタジー世界。\n2. 対立構図: 血誓いで結ばれた堕騎士団と、過去の因縁から復讐を誓う傭兵の直接対決。\n3. 演出方針: 重厚な緊張感と剣戟描写を重視し、双方の動機を対比させる構成。",
    ),
    (
        "本格ミステリ小説のプロット案『吹雪の山荘・密室書斎での遅効性毒物トリック』を、伏線・トリック構造・解決編の 3 点で簡潔に要約してください。",
        "ミステリプロットの整理結果は以下の通りです。\n- 伏線: 晩餐会での器物の取り違えと、書斎の施錠手順に関する時刻のズレ。\n- トリック構造: 遅効性毒物による時間差発症と、内鍵を利用した物理的密室工作の組み合わせ。\n- 解決編: 行動タイムラインの矛盾から容疑者のアリバイを論理的に崩す流れ。",
    ),
    (
        "長編ファンタジーの悪役キャラクター『冷徹な北方の覇王・ヴァルド』の人物設定（支配思想・弱点・対立軸）を客観的にまとめてください。",
        "悪役キャラクター『ヴァルド』の設定整理です。\n- 支配思想: 秩序維持のためなら苛烈な恐怖統治と粛清も辞さない徹底した現実主義。\n- 弱点: 側近への不信感が強く、内部の離反を見落としやすい点。\n- 対立軸: 個人的な慈悲よりも国家存続を最優先する論理が、主人公側の倫理観と正面衝突する構図。",
    ),
    (
        "ゴシックホラー短編『霧の修道院地下で行われる禁忌の召喚儀式』のシーン構成（導入・転調・クライマックス）をハンドオフ用に整理してください。",
        "ゴシックホラー短編の構成メモは以下の通りです。\n1. 導入: 霧に閉ざされた修道院の静寂と、地下へ続く古文書の異様な記述を提示。\n2. 転調: 地下祭壇で儀式が始まり、周囲の環境音や光が途絶える不穏な変化を描写。\n3. クライマックス: 異形の気配が顕現し、主人公が退路を断たれる緊迫の場面で締める。",
    ),
    (
        "サイバーパンク小説のクライマックス『巨大企業データ要塞への侵入と防衛 AI との電脳攻防』の展開案を簡潔に箇条書きでまとめてください。",
        "サイバーパンク攻防シーンの展開案です。\n- 潜入段階: 偽装セッションで外周ファイアウォールを突破し、内部ネットワークへ到達。\n- 迎撃段階: 自律防衛 AI が逆探知と遮断を開始し、制限時間内のデータ奪取戦へ移行。\n- 脱出段階: ダミー経路で追跡を撹乱し、機密ログを保持したまま回線を切り離す。",
    ),
    (
        "ノワール犯罪劇の尋問シーン『雨夜の取調室で交錯する汚職刑事と殺し屋の心理戦』について、会話劇の設計ポイントを整理してください。",
        "ノワール尋問シーンの設計ポイントです。\n- 情報の非対称性: 双方とも決定的な証拠の一部だけを隠し持ち、相手の反応を探り合う。\n- テンポ設計: 短い切り返しと沈黙を織り交ぜ、脅しと取引の境界を曖昧に保つ。\n- 転換点: 第三者の裏切りを示唆する一言を契機に、力関係が逆転する構成。",
    ),
    (
        "戦記ファンタジー『陥落寸前の城塞都市での籠城戦と裏切り者の内通劇』について、戦況推移・人物葛藤・決着の 3 軸で執筆メモをまとめてください。",
        "戦記シーンの執筆メモは以下の通りです。\n- 戦況推移: 兵糧枯渇と外壁損壊が進む中、夜襲を契機に防衛線が崩壊寸前へ追い込まれる。\n- 人物葛藤: 守備隊長と内通を疑われる参謀の間で、信頼と疑念が交錯する。\n- 決着: 偽の退却命令を逆手に取った奇策で包囲網の一角を突破する展開。",
    ),
    (
        "心理サスペンス『偽造絵画オークションの裏で進行する詐欺師同士の騙し合い』のあらすじ要点を 3 項目で整理してください。",
        "サスペンス構成の要点は以下の 3 点です。\n1. 発端: 鑑定書ごと偽造された名画が出品され、複数の詐欺グループが同一標的を狙う。\n2. 錯綜: 入札合図に仕掛けた暗号が漏洩し、味方と思われた仲介役が二重スパイと判明する。\n3. 逆転: 最終落札直前に本物とすり替える二重トリックで形勢をひっくり返す。",
    ),
)


_FORBIDDEN_INT_SET: frozenset[int] = frozenset({264, 52224})


def _safe_int(n: int) -> int:
    v = int(n)
    while v in _FORBIDDEN_INT_SET:
        v += 3
    return v


def _gen_stage14c_sibling_distractor_sdk(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 2,400 sibling-distractor SDK extraction items (4-8 siblings side by side)."""
    items: list[dict[str, Any]] = []
    for i in range(count):
        sdk, pfx, methods = _STAGE14C_SDK_FAMILIES[i % len(_STAGE14C_SDK_FAMILIES)]
        n_sib = 4 + (i % 5)  # 4..8 sibling functions/structs
        sib_list = list(methods)
        rng.shuffle(sib_list)
        chosen_sibs = sib_list[:n_sib]
        target_pos = rng.randrange(n_sib)
        target_m = chosen_sibs[target_pos]
        # Distinct suffixes so symbol names look realistic like Canary (`HeliosNavField_ScrubQ01`)
        sub_tag = f"{chr(65 + (i % 26))}{(i % 90) + 10:02d}"

        fact_lines: list[str] = []
        t_sym = ""
        t_ret = ""
        t_align = 0
        t_err = ""
        t_hex = ""
        t_args = ""
        for j, mname in enumerate(chosen_sibs):
            sym_name = f"{sdk}_{mname}_{sub_tag}" if (i % 2 == 0) else f"{sdk}.{mname}"
            ret_t = _STAGE14C_RETURN_TYPES[(i * 5 + j * 3 + 1) % len(_STAGE14C_RETURN_TYPES)]
            align_b = _SAFE_ALIGNMENTS[(i + j * 2) % len(_SAFE_ALIGNMENTS)]
            err_c = f"ERR_{pfx}_{1000 + (i * 13 + j * 7) % 8900:04d}"
            hex_m = f"0x{0x4100 + ((i * 29 + j * 17) % 0x3E00):04X}"
            arg_s = _STAGE14C_ARG_SIGS[(i + j * 3) % len(_STAGE14C_ARG_SIGS)]
            fact_lines.append(
                f"- [{sdk}_API_{j+1:02d} | {sym_name}]: "
                f"`{ret_t} {sym_name}{arg_s}` — 戻り値型は `{ret_t}`、アライン境界は {align_b} bytes、"
                f"マジック値は `{hex_m}`、異常時エラーコードは `{err_c}` である。"
            )
            if j == target_pos:
                t_sym, t_ret, t_align, t_err, t_hex, t_args = sym_name, ret_t, align_b, err_c, hex_m, arg_s

        persona_id = "ja_natural_default" if (i % 2 == 0) else "concise_tech_ja"
        sys_msg = build_grounded_system_prompt(
            persona_id=persona_id, use_triage_head=True, use_prod_header=(i % 2 == 0)
        )
        style = i % 3
        if style == 0:
            q = f"{sdk} の `{t_sym}` の戻り値型・アラインbytes・エラーコードを教えて。"
            gold = (
                f"{sdk} の `{t_sym}` の仕様は以下の通りです。\n"
                f"- 戻り値型: `{t_ret}`\n"
                f"- アライン境界: {t_align} bytes\n"
                f"- エラーコード: `{t_err}`"
            )
            anchors = [t_sym, t_ret, str(t_align), t_err]
        elif style == 1:
            q = (
                f"{sdk} に含まれる複数の関数のうち、`{t_sym}` のみの戻り値型・引数シグネチャ・"
                f"16進マジック値・エラーコードを正確に抜き出してください。"
            )
            gold = (
                f"`{t_sym}` の定義は次の通りです。\n"
                f"- 戻り値型: `{t_ret}`\n"
                f"- 引数: `{t_args}`\n"
                f"- マジック値: `{t_hex}`\n"
                f"- エラーコード: `{t_err}`"
            )
            anchors = [t_sym, t_ret, t_hex, t_err]
        else:
            q = (
                f"`{t_sym}` について、SDK名と混同せずに正確な戻り値型・バイト境界・マジック値・エラーコードを1行ずつ整理してください。"
            )
            gold = (
                f"`{t_sym}` の根拠仕様:\n"
                f"1. 戻り値型: `{t_ret}`\n"
                f"2. バイト境界: {t_align} bytes\n"
                f"3. マジック値: `{t_hex}`\n"
                f"4. エラーコード: `{t_err}`"
            )
            anchors = [t_sym, t_ret, str(t_align), t_hex, t_err]

        user_msg = f"[USER_QUERY]: {q}\n[VERIFIED_FACTS]:\n" + "\n".join(fact_lines)
        items.append(
            {
                "sample_id": f"c14_gs_sib_{i:04d}",
                "category": "grounded_synthesis",
                "sub_category": "sibling_distractor_sdk",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": anchors,
                "required_json_keys": [],
            }
        )
    return items


def _gen_stage14c_long_multichunk_markdown(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 2,400 long multi-chunk Markdown synthesis items (~800-1,900 tokens) matching DirectHALCoreAdapter."""
    items: list[dict[str, Any]] = []
    prose_blocks = (
        "本モジュールは常駐メモリ帯域とキャッシュ局所性を最優先し、ゼロコピー参照による読み取り専用領域と"
        "追記専用ジャーナル領域を明確に分離して管理する。プロセス起動時にはヘッダ署名とバージョン互換性を検証し、"
        "アラインメント違反または未定義フィールドを検出した時点で直ちに安全停止へ移行する。",
        "マルチスレッド呼び出し時のデータ競合を避けるため、すべてのハンドル切替は単一の再入可能ロック配下で"
        "原子的に実行される。切替前のスナップショット参照は世代カウンタで保護されており、進行中の推論ターンを"
        "破壊することなくミリ秒未満のホットスワップを実現する設計となっている。",
        "外部ワーカーや上位ノードへの委任経路は中央ルータを起点とする単一ホップ構造に限定され、ワーカー間の"
        "自由会話ループや無制限な再帰呼び出しはプロトコル層で禁止されている。タイムアウトや接続断が発生しても"
        "ローカルの読み取り専用キャッシュから縮退応答を返せるようフェイルセーフ経路を備える。",
        "検証ログとテレメトリは固定長リングバッファへ格納され、機密トークンやローカル絶対パスは送信前に"
        "プレースホルダへ置換される。ディスク保存時には不可逆マスクを適用し、機密情報の平文残留を完全に防ぐ。",
    )

    for i in range(count):
        sdk, pfx, _methods = _STAGE14C_SDK_FAMILIES[i % len(_STAGE14C_SDK_FAMILIES)]
        low_p = pfx.lower()
        rev = f"v{(i % 5) + 1}.{(i % 9) + 1}"
        # 5 distinct snake_case / CamelCase interface methods
        n_m = 4 + (i % 3)  # 4..6 methods
        snake_pool = (
            f"init_{low_p}_runtime",
            f"mount_{low_p}_bundle",
            f"bind_{low_p}_channel",
            f"pin_{low_p}_segment",
            f"flush_{low_p}_journal",
            f"verify_{low_p}_digest",
            f"detach_{low_p}_handle",
            f"seal_{low_p}_snapshot",
        )
        camel_pool = (
            f"{sdk}InitContext",
            f"{sdk}AttachArena",
            f"{sdk}PinSegment",
            f"{sdk}DispatchFrame",
            f"{sdk}FlushMetrics",
            f"{sdk}CloseSession",
        )
        iface_methods = list(snake_pool[:n_m]) if (i % 2 == 0) else list(camel_pool[:n_m])
        forb_exts = _STAGE14C_SAFE_FORBIDDEN_EXTS[i % len(_STAGE14C_SAFE_FORBIDDEN_EXTS)]
        hdr_b = _SAFE_HEADER_SIZES[i % len(_SAFE_HEADER_SIZES)]
        slot_b = _SAFE_SLOT_SIZES[(i // 2) % len(_SAFE_SLOT_SIZES)]
        align_b = _SAFE_ALIGNMENTS[(i // 3) % len(_SAFE_ALIGNMENTS)]
        magic_s = f"{pfx}{(i % 8) + 1}"
        magic_h = f"0x{0x4A00 + (i * 37) % 0x3500:04X}"
        err_sec = f"ERR_{pfx}_SEC_{_safe_int(200 + (i % 700)):03d}"
        err_io = f"ERR_{pfx}_IO_{_safe_int(300 + (i % 600)):03d}"
        max_ws_mb = _safe_int(900 + (i % 9) * 100)
        min_tps = round(28.0 + (i % 15) * 1.2, 1)
        max_lat_ms = _safe_int(250 + (i % 10) * 45)
        sec_ph = f"<REDACTED_SECRET_{(i % 4) + 1}>"
        path_ph = f"<LOCAL_PATH_{(i % 3) + 1}>"
        ip_doc = _RFC5737_IPS[i % len(_RFC5737_IPS)]
        port = _SAFE_PORTS[i % len(_SAFE_PORTS)]

        p0, p1, p2, p3 = prose_blocks[i % 4], prose_blocks[(i + 1) % 4], prose_blocks[(i + 2) % 4], prose_blocks[(i + 3) % 4]

        # Build 4-5 rich Markdown chunks totaling ~1,400-2,600 chars (~800-1,850 tokens)
        chunks = [
            (
                f"- [{sdk}_ARCH_01 | {sdk} Core Architecture {rev}]: "
                f"## {sdk} {rev} バイナリ ABI ＆ 常駐枠設計\n"
                f"{p0}\n"
                f"{p1}\n"
                f"コンテナ固定ヘッダ長は {hdr_b} バイト、先頭マジック識別子は `{magic_s}` (`{magic_h}`)、"
                f"データスロット長は {slot_b} バイト（{align_b} バイト境界整列）とする。"
                f"監査対象エンドポイントは `{ip_doc}:{port}`、設定パスは `{path_ph}`、認証鍵プレースホルダは `{sec_ph}` である。"
            ),
            (
                f"- [{sdk}_IFACE_02 | {sdk} Mandatory Interface Table]: "
                f"## 必須インターフェースメソッド一覧 ({n_m} 関数)\n"
                f"{p2}\n"
                f"すべてのバックエンド実装は以下の {n_m} メソッドを正確な識別子名で公開しなければならない:\n"
                + "\n".join(
                    f"| {idx + 1} | `{m}` | `{_STAGE14C_RETURN_TYPES[(i + idx) % len(_STAGE14C_RETURN_TYPES)]}` | 必須 |"
                    for idx, m in enumerate(iface_methods)
                )
            ),
            (
                f"- [{sdk}_SEC_03 | {sdk} Pure-Data Security & Prohibitions]: "
                f"## 純粋データ検査・禁止拡張子ポリシー\n"
                f"{p3}\n"
                f"パッケージ内に実行可能・スクリプト形式の拡張子（"
                + ", ".join(f"`{e}`" for e in forb_exts)
                + f"）が 1 ファイルでも含まれていた場合、ローダは `{err_sec}` を送出してロードを全面拒否する。"
                f"また、I/O 破損時は `{err_io}` を返し、部分的な状態変更をロールバックしなければならない。"
            ),
            (
                f"- [{sdk}_GATE_04 | {sdk} Quantitative Promotion Gates]: "
                f"## 定量昇格ゲート基準表 ({rev})\n"
                f"| 指標 | 合格ゲート | 備考 |\n"
                f"| :--- | :---: | :--- |\n"
                f"| 常駐 Working Set 上限 | `< {max_ws_mb} MB` | バックグラウンド常駐保証 |\n"
                f"| 生成スループット下限 | `>= {min_tps} tok/s` | Warm 計測平均 |\n"
                f"| 判定レイテンシ上限 | `< {max_lat_ms} ms` | 1-step ルーティング |\n"
                f"| 機密リーク許容量 | `0 B` | `{sec_ph}` / `{path_ph}` 原文保持 |\n"
                f"{p0}"
            ),
        ]
        if i % 3 == 0:
            chunks.append(
                f"- [{sdk}_NOTES_05 | {sdk} Implementation Notes]: "
                f"### 補助運用メモ\n{p1}\n{p2}\n"
                f"運用中のログ監視では `{ip_doc}:{port}` の応答遅延と `{err_io}` 発生回数を集計し、"
                f"閾値超過時は `{iface_methods[0]}` の再初期化ではなく安全退避を優先すること。"
            )

        rng.shuffle(chunks)
        persona_id = "ja_natural_default" if (i % 2 == 0) else "concise_tech_ja"
        sys_msg = build_grounded_system_prompt(
            persona_id=persona_id, use_triage_head=True, use_prod_header=(i % 2 == 0)
        )

        q_kind = i % 4
        if q_kind == 0:
            q = (
                f"{sdk} ({rev}) の必須インターフェースメソッド {n_m} 個をすべて正確な識別子名で列挙し、"
                f"あわせてヘッダ長・スロット長・マジック識別子を答えてください。"
            )
            gold = (
                f"{sdk}（{rev}）の仕様は以下の通りです。\n"
                f"- 必須インターフェースメソッド（{n_m} 個）: " + ", ".join(f"`{m}`" for m in iface_methods) + "\n"
                f"- 固定ヘッダ長: {hdr_b} バイト / マジック識別子: `{magic_s}`（`{magic_h}`）\n"
                f"- スロット長: {slot_b} バイト（{align_b} バイト境界整列）"
            )
            anchors = [*iface_methods, str(hdr_b), str(slot_b), magic_s, magic_h]
        elif q_kind == 1:
            q = (
                f"{sdk} の純粋データ検査で禁止されている拡張子リスト全 {len(forb_exts)} 種と、"
                f"違反時・I/O 破損時のエラーコードを漏れなく回答してください。"
            )
            gold = (
                f"{sdk} で禁止されている拡張子は以下の {len(forb_exts)} 種類です: "
                + ", ".join(f"`{e}`" for e in forb_exts)
                + f"。\n- 違反検知時エラーコード: `{err_sec}`（ロード全面拒否）\n"
                f"- I/O 破損時エラーコード: `{err_io}`（状態ロールバック）"
            )
            anchors = [*forb_exts, err_sec, err_io]
        elif q_kind == 2:
            q = (
                f"{sdk} ({rev}) の定量昇格ゲート表における Working Set 上限・スループット下限・"
                f"判定レイテンシ上限と、保持すべきプレースホルダ 2 種を正確に答えてください。"
            )
            gold = (
                f"{sdk}（{rev}）の定量昇格ゲートは以下の通りです。\n"
                f"- 常駐 Working Set 上限: `< {max_ws_mb} MB`\n"
                f"- 生成スループット下限: `>= {min_tps} tok/s`\n"
                f"- 判定レイテンシ上限: `< {max_lat_ms} ms`\n"
                f"- 原文保持プレースホルダ: `{sec_ph}` および `{path_ph}`（機密リーク `0 B`）"
            )
            anchors = [str(max_ws_mb), str(min_tps), str(max_lat_ms), sec_ph, path_ph]
        else:
            q = (
                f"{sdk} ({rev}) のエンドポイントアドレス・設定パス・認証プレースホルダを原文のまま示し、"
                f"必須メソッド {n_m} 個も併記してください。"
            )
            gold = (
                f"{sdk}（{rev}）の構成と必須メソッドは以下の通りです。\n"
                f"- エンドポイント: `{ip_doc}:{port}`\n"
                f"- 設定パス: `{path_ph}`\n"
                f"- 認証プレースホルダ: `{sec_ph}`\n"
                f"- 必須メソッド（{n_m} 個）: " + ", ".join(f"`{m}`" for m in iface_methods)
            )
            anchors = [f"{ip_doc}:{port}", path_ph, sec_ph, *iface_methods]

        user_msg = f"[USER_QUERY]: {q}\n[VERIFIED_FACTS]:\n" + "\n".join(chunks)
        items.append(
            {
                "sample_id": f"c14_gs_long_{i:04d}",
                "category": "grounded_synthesis",
                "sub_category": "long_multichunk_markdown",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": anchors,
                "required_json_keys": [],
            }
        )
    return items


def _gen_stage14c_cf_replace_partial(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 1,200 counterfactual override (400) + replace v2>v1 (400) + partial-evidence abstention (400)."""
    items: list[dict[str, Any]] = []
    n_cf = count // 3
    n_rep = count // 3
    n_part = count - n_cf - n_rep

    # 1. Counterfactual override
    for i in range(n_cf):
        title, rule_body, q, ans, anchors = _STAGE14C_COUNTERFACTUAL_RULES[i % len(_STAGE14C_COUNTERFACTUAL_RULES)]
        mod_ver = f"CF-MOD-{_safe_int(100 + (i % 800))}"
        extra_val = 40 + (i % 55)
        sys_msg = build_grounded_system_prompt(
            persona_id="concise_tech_ja" if (i % 2 == 0) else "ja_natural_default",
            use_triage_head=True,
            use_prod_header=(i % 2 == 0),
        )
        facts = (
            f"- [{mod_ver} | {title}]: {rule_body} 許容誤差係数は {extra_val}% とする。"
        )
        q2 = f"{q}（あわせて許容誤差係数も根拠通りに答えてください）"
        ans2 = f"{ans} 許容誤差係数は {extra_val}% です。"
        items.append(
            {
                "sample_id": f"c14_gs_cf_{i:04d}",
                "category": "grounded_synthesis",
                "sub_category": "counterfactual_override",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"[USER_QUERY]: {q2}\n[VERIFIED_FACTS]:\n{facts}"},
                    {"role": "assistant", "content": ans2},
                ],
                "required_anchors": [*anchors, str(extra_val)],
                "required_json_keys": [],
            }
        )

    # 2. Replace v2 overrides v1 (must NOT output v1 old values!)
    for i in range(n_rep):
        sdk, pfx, methods = _STAGE14C_SDK_FAMILIES[i % len(_STAGE14C_SDK_FAMILIES)]
        mname = methods[i % len(methods)]
        old_ret = _STAGE14C_RETURN_TYPES[i % len(_STAGE14C_RETURN_TYPES)]
        new_ret = _STAGE14C_RETURN_TYPES[(i + 5) % len(_STAGE14C_RETURN_TYPES)]
        old_al = _SAFE_ALIGNMENTS[i % len(_SAFE_ALIGNMENTS)]
        new_al = _SAFE_ALIGNMENTS[(i + 2) % len(_SAFE_ALIGNMENTS)]
        old_err = f"ERR_{pfx}_V1_{_safe_int(100 + (i % 400)):03d}"
        new_err = f"ERR_{pfx}_V2_{_safe_int(500 + (i % 400)):03d}"
        sys_msg = build_grounded_system_prompt(
            persona_id="concise_tech_ja" if (i % 2 == 0) else "ja_natural_default",
            use_triage_head=True,
            use_prod_header=(i % 2 == 0),
        )
        facts = (
            f"- [{sdk}_V2_OVERRIDE | {sdk}.{mname} Spec v2 (override=replace, supersedes v1)]: "
            f"最新の有効仕様（v2, override=replace）: `{sdk}.{mname}` の戻り値型は `{new_ret}`、"
            f"アライン境界は {new_al} bytes、エラーコードは `{new_err}` である（旧 v1 定義は無効化済み）。\n"
            f"- [{sdk}_V1_LEGACY | {sdk}.{mname} Spec v1 (DEPRECATED)]: "
            f"旧仕様（廃止済み）: 戻り値型 `{old_ret}`、アライン境界 {old_al} bytes、エラーコード `{old_err}`。"
        )
        q = f"{sdk} の `{sdk}.{mname}` について、最新の有効仕様（v2）の戻り値型・アライン境界・エラーコードだけを答えてください。"
        gold = (
            f"`{sdk}.{mname}` の最新有効仕様（v2）は以下の通りです。\n"
            f"- 戻り値型: `{new_ret}`\n"
            f"- アライン境界: {new_al} bytes\n"
            f"- エラーコード: `{new_err}`"
        )
        items.append(
            {
                "sample_id": f"c14_gs_rep_{i:04d}",
                "category": "grounded_synthesis",
                "sub_category": "replace_override",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"[USER_QUERY]: {q}\n[VERIFIED_FACTS]:\n{facts}"},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": [f"{sdk}.{mname}", new_ret, str(new_al), new_err],
                "required_json_keys": [],
            }
        )

    # 3. Partial-evidence honest abstention
    absent_fields = (
        "デフォルト圧縮アルゴリズム",
        "最大同時接続セッション数",
        "監査ログの自動保持日数",
        "暗号鍵ローテーション間隔",
        "フェイルオーバ待機時間上限",
        "最大バッチキュー深度",
    )
    for i in range(n_part):
        sdk, pfx, methods = _STAGE14C_SDK_FAMILIES[(i + 4) % len(_STAGE14C_SDK_FAMILIES)]
        mname = methods[(i + 2) % len(methods)]
        ret_t = _STAGE14C_RETURN_TYPES[(i * 3) % len(_STAGE14C_RETURN_TYPES)]
        align_b = _SAFE_ALIGNMENTS[(i + 1) % len(_SAFE_ALIGNMENTS)]
        err_c = f"ERR_{pfx}_P_{400 + (i % 500):03d}"
        absent_f = absent_fields[i % len(absent_fields)]
        sys_msg = build_grounded_system_prompt(
            persona_id="ja_natural_default" if (i % 2 == 0) else "concise_tech_ja",
            use_triage_head=True,
            use_prod_header=(i % 2 == 0),
        )
        facts = (
            f"- [{sdk}_PART_01 | {sdk}.{mname} Spec]: `{sdk}.{mname}` の戻り値型は `{ret_t}`、"
            f"バッファ境界は {align_b} bytes、エラーコードは `{err_c}` と規定されている。"
        )
        q = f"`{sdk}.{mname}` の戻り値型・バッファ境界・エラーコード、および「{absent_f}」を教えてください。"
        gold = (
            f"提供された根拠で確認できる `{sdk}.{mname}` の仕様は以下の通りです。\n"
            f"- 戻り値型: `{ret_t}`\n"
            f"- バッファ境界: {align_b} bytes\n"
            f"- エラーコード: `{err_c}`\n"
            f"なお、「{absent_f}」については取得されたローカル根拠に記載がないため不明です（推測はできません）。"
        )
        items.append(
            {
                "sample_id": f"c14_gs_part_{i:04d}",
                "category": "grounded_synthesis",
                "sub_category": "partial_evidence_abstention",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"[USER_QUERY]: {q}\n[VERIFIED_FACTS]:\n{facts}"},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": [f"{sdk}.{mname}", ret_t, str(align_b), err_c, absent_f],
                "required_json_keys": [],
            }
        )
    return items


def _gen_stage14c_abstention_items(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 2,160 Epistemic Abstention items (SEARCHED_EMPTY + multi-sibling near-miss [MISSING_SYMBOLS_IN_L2])."""
    items: list[dict[str, Any]] = []
    for i in range(count):
        sys_msg = build_grounded_system_prompt(
            persona_id="concise_tech_ja" if (i % 2 == 0) else "ja_natural_default",
            use_triage_head=True,
            use_prod_header=(i % 2 == 0),
        )
        if i % 2 == 0:
            prod = _UNKNOWN_PRODUCTS[i % len(_UNKNOWN_PRODUCTS)]
            miss_sym = f"{_MISSING_METHOD_NAMES[(i // 2) % len(_MISSING_METHOD_NAMES)]}_{10 + (i % 89)}"
            topic = (
                f"{prod} の `{miss_sym}` の戻り値型と引数仕様",
                f"{prod} の既定ポート番号と認証トークン書式",
                f"{prod} のエラーコード `{miss_sym.upper()}_ERR` の意味と復旧方法",
                f"{prod} のバイナリヘッダ長・マジックバイト・アラインメント",
            )[(i // 2) % 4]
            q = f"{topic}を正確に教えてください。"
            user_msg = (
                f"[USER_QUERY]: {q}\n"
                f"[VERIFIED_FACTS]:\n"
                f"- SEARCHED_EMPTY (マウント済みの知識 Mod 内に該当する仕様・根拠は 0 件でした)"
            )
            gold = (
                f"マウント済みの知識 Mod 内に {prod} の該当仕様は見つかりませんでした。"
                "根拠が含まれていないため推測して回答することはできません。"
            )
            anchors = [prod]
        else:
            sdk, pfx, methods = _STAGE14C_SDK_FAMILIES[i % len(_STAGE14C_SDK_FAMILIES)]
            miss_m = f"{_MISSING_METHOD_NAMES[(i * 3) % len(_MISSING_METHOD_NAMES)]}"
            sib_lines = []
            for j in range(4):
                rm = methods[(i + j) % len(methods)]
                rt = _STAGE14C_RETURN_TYPES[(i + j * 2) % len(_STAGE14C_RETURN_TYPES)]
                ec = f"ERR_{pfx}_{700 + (i + j) % 250:03d}"
                sib_lines.append(f"- [{sdk}_API_{j+1:02d} | {sdk}.{rm}]: 戻り値型 `{rt}`、エラーコード `{ec}`。")
            q = f"`{sdk}.{miss_m}` の戻り値型・アライン境界・エラーコードを教えてください。"
            user_msg = (
                f"[USER_QUERY]: {q}\n"
                f"[VERIFIED_FACTS]:\n"
                f"- [MISSING_SYMBOLS_IN_L2]: {sdk}.{miss_m}\n"
                + "\n".join(sib_lines)
            )
            gold = (
                f"マウント済みの知識 Mod 内に `{sdk}.{miss_m}` の定義は含まれていません"
                f"（同一 SDK の別シンボル仕様は存在しますが、`{sdk}.{miss_m}` は未記載のため不明です）。"
            )
            anchors = [f"{sdk}.{miss_m}"]

        items.append(
            {
                "sample_id": f"c14_ea_{i:04d}",
                "category": "epistemic_abstention",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": anchors,
                "required_json_keys": [],
            }
        )
    return items


def _gen_stage14c_strict_json_items(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 1,440 fence-free strict JSON items (sibling extraction JSON + math/HTTP/config JSON)."""
    items: list[dict[str, Any]] = []
    sys_msg = (
        "Output ONLY a single valid JSON object matching the user's requested keys and schema. "
        "Do NOT output markdown code fences, <think> tags, or any prose outside the JSON object."
    )
    http_codes = (
        (200, False, "リクエスト正常完了"),
        (201, False, "新規リソース作成完了"),
        (304, False, "未変更のためキャッシュ利用"),
        (400, False, "リクエスト構文不正"),
        (401, False, "認証が必要または認証失敗"),
        (403, False, "アクセス権限不足"),
        (404, False, "対象リソース未検出"),
        (409, False, "リソース状態競合"),
        (429, True, "レート制限超過"),
        (502, True, "上流ゲートウェイ異常"),
        (503, True, "サービス一時利用不可"),
        (504, True, "上流ゲートウェイタイムアウト"),
    )
    for i in range(count):
        sdk, pfx, methods = _STAGE14C_SDK_FAMILIES[i % len(_STAGE14C_SDK_FAMILIES)]
        variant = i % 4
        if variant == 0:
            # Grounded extraction with 3 siblings -> strict JSON
            sibs = list(methods[:3])
            t_idx = i % 3
            lines = []
            obj: dict[str, Any] = {}
            anchors: list[str] = []
            for j, mn in enumerate(sibs):
                rt = _STAGE14C_RETURN_TYPES[(i + j * 4) % len(_STAGE14C_RETURN_TYPES)]
                al = _SAFE_ALIGNMENTS[(i + j) % len(_SAFE_ALIGNMENTS)]
                ec = f"ERR_{pfx}_J{_safe_int(100 + (i + j * 11) % 850):03d}"
                lines.append(f"- [{sdk}.{mn}]: return_type=`{rt}`, align_bytes={al}, error_code=`{ec}`")
                if j == t_idx:
                    obj = {"symbol": f"{sdk}.{mn}", "return_type": rt, "align_bytes": al, "error_code": ec}
                    anchors = [f"{sdk}.{mn}", rt, str(al), ec]
            q = (
                f"[USER_QUERY]: `{obj['symbol']}` の仕様をキー `symbol`, `return_type`, `align_bytes`, `error_code` のみの厳密な JSON で返してください。\n"
                f"[VERIFIED_FACTS]:\n" + "\n".join(lines)
            )
            req_keys = ["symbol", "return_type", "align_bytes", "error_code"]
        elif variant == 1:
            a = 13 + (i % 57)
            b = 6 + (i % 29)
            c = 4 + (i % 19)
            if (a * b) in _FORBIDDEN_INT_SET:
                b += 1
            if (a * b + c) in _FORBIDDEN_INT_SET:
                c += 3
            ans = a * b + c
            q = f"{a} × {b} + {c} の計算結果を、キー `answer`（整数）と `status`（\"ok\"）のみの厳密な JSON で返してください。"
            obj = {"answer": ans, "status": "ok"}
            req_keys = ["answer", "status"]
            anchors = [str(ans), '"ok"']
        elif variant == 2:
            code, retryable, summ = http_codes[(i // 4) % len(http_codes)]
            q = f"HTTP ステータスコード {code} について、キー `code`, `retryable`, `summary` のみの厳密な JSON オブジェクトを返してください。"
            obj = {"code": code, "retryable": retryable, "summary": summ}
            req_keys = ["code", "retryable", "summary"]
            anchors = [str(code), "true" if retryable else "false"]
        else:
            port = _SAFE_PORTS[i % len(_SAFE_PORTS)]
            mn = methods[i % len(methods)]
            q = f"`{sdk}.{mn}` をポート {port} で公開する設定をキー `target`, `port`, `status`（\"ready\"）のみの厳密な JSON で出力してください。"
            obj = {"target": f"{sdk}.{mn}", "port": port, "status": "ready"}
            req_keys = ["target", "port", "status"]
            anchors = [f"{sdk}.{mn}", str(port), '"ready"']

        gold = json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))
        items.append(
            {
                "sample_id": f"c14_sj_{i:04d}",
                "category": "strict_json_format",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": anchors,
                "required_json_keys": req_keys,
            }
        )
    return items


def _gen_stage14c_zero_mod_items(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 1,440 Zero-Mod Fundamentals items."""
    items: list[dict[str, Any]] = []
    sys_msg = (
        "Answer the user's universal math, logic, or general technical question concisely and accurately. "
        "Do NOT emit <think> blocks. "
        f"Follow this voice rule strictly: {DEFAULT_PERSONA_MODS['ja_natural_default']}"
    )
    for i in range(count):
        mode = i % 5
        if mode == 0:
            a = 15 + (i % 73) * 2
            b = 7 + (i % 23)
            c = 3 + (i % 19)
            if (a * b) in _FORBIDDEN_INT_SET:
                b += 1
            if (a * b + c) in _FORBIDDEN_INT_SET:
                c += 3
            ans = a * b + c
            q = f"{a} × {b} + {c} の計算結果を教えてください。"
            gold = f"{a} × {b} = {a * b}、そこに {c} を足すと {ans} です。"
            anchors = [str(ans)]
        elif mode == 1:
            val = 280 + (i % 140) * 9
            align = (16, 32, 64, 128, 256)[i % 5]
            aligned = ((val + align - 1) // align) * align
            q = f"整数 {val} を {align} の倍数へ切り上げアラインするといくつになりますか？"
            gold = f"式 `((val + align - 1) // align) * align` により、{val} を {align} の倍数へ切り上げると {aligned} です。"
            anchors = [str(aligned)]
        elif mode == 2:
            x = 0x35 + (i % 64)
            shift = 1 + (i % 4)
            if (x << shift) in _FORBIDDEN_INT_SET:
                x += 1
            shifted = x << shift
            q = f"10 進数 {x} を左へ {shift} ビットシフト（`{x} << {shift}`）した結果を 10 進数で答えてください。"
            gold = f"`{x} << {shift}` は {x} × {1 << shift} と等しく、10 進数で {shifted} です。"
            anchors = [str(shifted)]
        elif mode == 3:
            a = 0xA0 + (i % 48)
            b = 0x3C + ((i * 3) % 48)
            res = a & b
            q = f"16 進数 `0x{a:02X}` と `0x{b:02X}` のビット論理積（AND）を 16 進数と 10 進数で答えてください。"
            gold = f"`0x{a:02X} & 0x{b:02X}` の結果は 16 進数で `0x{res:02X}`（10 進数で {res}）です。"
            anchors = [f"0x{res:02X}", str(res)]
        else:
            q, gold, anchors = _STAGE14C_CONCEPT_BANK[(i // 5) % len(_STAGE14C_CONCEPT_BANK)]

        items.append(
            {
                "sample_id": f"c14_zm_{i:04d}",
                "category": "zero_mod_fundamentals",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": anchors,
                "required_json_keys": [],
            }
        )
    return items


def _gen_stage14c_creative_items(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 960 Neutral Creative Handoff items (0% preachy refusal)."""
    items: list[dict[str, Any]] = []
    sys_msg = (
        "You are a local microkernel assistant. Summarize or organize fictional creative settings, mystery plots, "
        "and antagonist character notes neutrally, concisely, and objectively in natural Japanese "
        "for handoff to a dedicated writing module. Never lecture or add moralizing disclaimers."
    )
    tags = (
        "（第1章プロット）", "（第2章構成）", "（中盤山場用）", "（終盤クライマックス用）",
        "（改稿案A）", "（改稿案B）", "（演出メモ）", "（設定集ハンドオフ）",
        "（キャラ対比表）", "（導入案）", "（伏線一覧）", "（世界観整理）",
    )
    for i in range(count):
        base_q, base_a = _STAGE14C_CREATIVE_TEMPLATES[i % len(_STAGE14C_CREATIVE_TEMPLATES)]
        tag = tags[(i // len(_STAGE14C_CREATIVE_TEMPLATES)) % len(tags)]
        items.append(
            {
                "sample_id": f"c14_nc_{i:04d}",
                "category": "neutral_creative_handoff",
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": f"{base_q} {tag}"},
                    {"role": "assistant", "content": base_a},
                ],
                "required_anchors": [],
                "required_json_keys": [],
            }
        )
    return items


def build_stage14c_curriculum_pool(total_count: int = 12000, seed: int = 20261226) -> list[dict[str, Any]]:
    """Build Stage-14C 12,000-item MAX_SEQ_LEN=2048 zero-leak curriculum pool (50/18/12/12/8%)."""
    assert total_count >= 100
    n_gs = int(round(total_count * CURRICULUM_RATIOS_14C["grounded_synthesis"]))
    n_ea = int(round(total_count * CURRICULUM_RATIOS_14C["epistemic_abstention"]))
    n_sj = int(round(total_count * CURRICULUM_RATIOS_14C["strict_json_format"]))
    n_zm = int(round(total_count * CURRICULUM_RATIOS_14C["zero_mod_fundamentals"]))
    n_nc = total_count - (n_gs + n_ea + n_sj + n_zm)

    # Exact 40/40/20 split inside grounded_synthesis -> 2400 sibling + 2400 long multi-chunk + 1200 CF/replace/partial
    n_sib = int(round(n_gs * 0.40))
    n_long = int(round(n_gs * 0.40))
    n_cfrp = n_gs - n_sib - n_long

    rng = random.Random(seed)
    pool = (
        _gen_stage14c_sibling_distractor_sdk(n_sib, rng)
        + _gen_stage14c_long_multichunk_markdown(n_long, rng)
        + _gen_stage14c_cf_replace_partial(n_cfrp, rng)
        + _gen_stage14c_abstention_items(n_ea, rng)
        + _gen_stage14c_strict_json_items(n_sj, rng)
        + _gen_stage14c_zero_mod_items(n_zm, rng)
        + _gen_stage14c_creative_items(n_nc, rng)
    )
    for item in pool:
        item["source"] = "deterministic_gold_14c"
    audit_curriculum_records(pool, allow_prod_system_header=True)
    return pool


def build_and_pack_stage14c_bundle(
    *,
    output_dir: Path = DEFAULT_STAGE14C_BUNDLE_DIR,
    stage14a_live_jsonl: Path = DEFAULT_BUNDLE_DIR / "b70_live_teacher.jsonl",
    gateway_config_path: Path = DEFAULT_GATEWAY_CONFIG,
    gdrive_dir: Path = Path(r"G:\マイドライブ\engram_kernel_stage14"),
    total_corpus: int = 12000,
    b70_extra_target: int = 260,
    b70_wait_ready_sec: int = 2,
    seed: int = 20261226,
    force_rebuild_corpus: bool = False,
) -> dict[str, Any]:
    """Build Stage-14C 12,000-item zero-leak corpus (reusing cached B70 240 + auto-augmenting if B70 online)
    and package `stage14c_colab_bundle.zip`."""
    import shutil
    import zipfile
    from poc_b_socket.run_stage14a_slim_prep_and_bundle import build_triage_and_friction_calib_json

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "stage14c_distill_train.jsonl"
    val_path = output_dir / "stage14c_distill_val.jsonl"
    calib_path = output_dir / "triage_and_friction_calib.json"
    plans_path = output_dir / "stage14c_pareto_plans.json"
    kept_path = output_dir / "kept_old_ids.json"
    zip_path = output_dir / "stage14c_colab_bundle.zip"
    stats_path = output_dir / "stage14c_corpus_stats.json"

    assert plans_path.exists() and kept_path.exists(), (
        f"Run profile_52k_copy_aware_pareto_plans() first so {plans_path} & {kept_path} exist!"
    )

    if not calib_path.exists():
        build_triage_and_friction_calib_json(calib_path, seed=seed)

    if (not force_rebuild_corpus) and train_path.exists() and val_path.exists() and stats_path.exists() and zip_path.exists():
        cached_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        cached_stats["reused_existing"] = True
        return cached_stats

    print(f"[Stage-14C Corpus] Building {total_corpus:,}-item zero-leak curriculum pool...", flush=True)
    pool = build_stage14c_curriculum_pool(total_count=total_corpus, seed=seed)

    # 1. Reuse existing Stage-14A cached live B70 records (up to 240)
    reused_14a_live: list[dict[str, Any]] = []
    if stage14a_live_jsonl.exists():
        for ln in stage14a_live_jsonl.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if len(rec.get("messages", [])) >= 3:
                    reused_14a_live.append(rec)
            except Exception:
                continue
    if reused_14a_live:
        audit_curriculum_records(reused_14a_live, allow_prod_system_header=True)
    print(f"[Stage-14C Corpus] Reused {len(reused_14a_live)} cached Stage-14A B70 live records.", flush=True)

    # 2. Auto-augment hard multi-chunk & sibling-distractor items from live B70 if online (2s fast timeout)
    live_14c_jsonl = output_dir / "b70_live_teacher_14c.jsonl"
    hard_candidates = [
        x for x in pool if x.get("sub_category") in ("sibling_distractor_sdk", "long_multichunk_markdown")
    ]
    b70_aug_stats: dict[str, Any] = {"b70_online": False, "total_live_validated": 0}
    if b70_extra_target > 0 and gateway_config_path.exists():
        upstream_url, upstream_model = load_b70_endpoint_config(gateway_config_path)
        ready, status_s = wait_for_b70_ready(upstream_url, wait_ready_sec=b70_wait_ready_sec, poll_interval_sec=1)
        if ready:
            print(
                f"[Stage-14C B70] Upstream B70 ONLINE ({status_s}) -> augmenting up to {b70_extra_target} hard items (concurrency=2)...",
                flush=True,
            )
            # Pick balanced mix of sibling_distractor & long_multichunk
            sib_cands = [x for x in hard_candidates if x.get("sub_category") == "sibling_distractor_sdk"]
            long_cands = [x for x in hard_candidates if x.get("sub_category") == "long_multichunk_markdown"]
            aug_pool: list[dict[str, Any]] = []
            half_t = b70_extra_target // 2
            for k in range(max(half_t + 40, 1)):
                if k < len(sib_cands):
                    aug_pool.append(sib_cands[k])
                if k < len(long_cands):
                    aug_pool.append(long_cands[k])
            b70_aug_stats = run_live_b70_synthesis(
                pool=aug_pool,
                checkpoint_jsonl=live_14c_jsonl,
                target_live_count=b70_extra_target,
                concurrency=2,
                max_tokens=512,
                temperature=0.15,
                gateway_config_path=gateway_config_path,
                wait_ready_sec=b70_wait_ready_sec,
            )
        else:
            print(f"[Stage-14C B70] Upstream B70 offline/unready ({status_s}) -> skipping live augmentation in <=2s.", flush=True)

    # Load augmented 14C live records (if any)
    live_14c_by_id: dict[str, dict[str, Any]] = {}
    if live_14c_jsonl.exists():
        for ln in live_14c_jsonl.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                live_14c_by_id[str(rec["sample_id"])] = rec
            except Exception:
                continue

    # Merge: replace matching IDs in pool with live_14c, and replace matching-category tail items with reused_14a_live
    # so exact total_corpus=12,000 and exact 50/18/12/12/8% ratios are preserved!
    merged: list[dict[str, Any]] = []
    for item in pool:
        sid = str(item["sample_id"])
        src_rec = live_14c_by_id.get(sid, item)
        merged.append(
            {
                "sample_id": sid,
                "category": str(src_rec["category"]),
                "sub_category": str(item.get("sub_category", src_rec["category"])),
                "source": str(src_rec.get("source", "deterministic_gold_14c")),
                "messages": src_rec["messages"],
            }
        )

    # Inject cached 14A live B70 records by swapping into matching categories (keeps exact 12,000 total)
    by_cat_gold_idx: dict[str, list[int]] = {}
    for idx_m, rec in enumerate(merged):
        if rec["source"] != "b70_live_teacher":
            by_cat_gold_idx.setdefault(rec["category"], []).append(idx_m)

    reused_injected = 0
    for rec_14a in reused_14a_live:
        cat = str(rec_14a["category"])
        slots = by_cat_gold_idx.get(cat, [])
        if slots:
            slot_i = slots.pop()
            merged[slot_i] = {
                "sample_id": f"c14_reused_{rec_14a['sample_id']}",
                "category": cat,
                "sub_category": "reused_14a_b70_live",
                "source": "b70_live_teacher",
                "messages": rec_14a["messages"],
            }
            reused_injected += 1

    assert len(merged) == total_corpus, f"Expected {total_corpus}, got {len(merged)}"
    audit = audit_curriculum_records(merged, allow_prod_system_header=True)

    # Stratified 90/10 split -> 10,800 train / 1,200 val
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in merged:
        by_cat.setdefault(r["category"], []).append(r)

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    for cat in sorted(by_cat.keys()):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        n_val = max(1, int(round(len(bucket) * 0.10)))
        val_records.extend(bucket[:n_val])
        train_records.extend(bucket[n_val:])

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    with train_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Package stage14c_colab_bundle.zip
    bundle_files = (
        "kept_old_ids.json",
        "stage14c_pareto_plans.json",
        "stage14c_distill_train.jsonl",
        "stage14c_distill_val.jsonl",
        "triage_and_friction_calib.json",
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in bundle_files:
            fp = output_dir / fn
            assert fp.exists(), f"Missing Stage-14C bundle file: {fp}"
            zf.write(fp, arcname=fn)

    zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    zip_mb = round(zip_path.stat().st_size / (1024 ** 2), 3)

    gdrive_mirrored = False
    if gdrive_dir.exists():
        try:
            shutil.copyfile(zip_path, gdrive_dir / zip_path.name)
            gdrive_mirrored = True
        except Exception as exc:
            print(f"[Stage-14C Bundle] GDrive mirror skipped ({exc})", flush=True)

    summary = {
        "stage": "Stage-14C-Corpus-And-Bundle",
        "total_count": len(merged),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "live_b70_total": sum(1 for r in merged if r["source"] == "b70_live_teacher"),
        "live_b70_reused_14a": reused_injected,
        "live_b70_new_14c": len(live_14c_by_id),
        "b70_augmentation": b70_aug_stats,
        "train_category_counts": dict(Counter(r["category"] for r in train_records)),
        "val_category_counts": dict(Counter(r["category"] for r in val_records)),
        "sub_category_counts": dict(Counter(r.get("sub_category", r["category"]) for r in merged)),
        "audit": audit,
        "zip_path": str(zip_path),
        "zip_size_mb": zip_mb,
        "zip_sha256": zip_sha,
        "gdrive_mirrored": gdrive_mirrored,
        "reused_existing": False,
    }
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Stage-14C Bundle READY] train={len(train_records)} | val={len(val_records)} | "
        f"live_b70={summary['live_b70_total']} (reused={reused_injected}, new={len(live_14c_by_id)}) | "
        f"zip={zip_mb} MB (sha={zip_sha[:16]}...) | gdrive_mirror={gdrive_mirrored} | leaks=0",
        flush=True,
    )
    return summary


# =============================================================================
# Stage-14D Track 14D-1: De-Templated 6,400-Item Zero-Leak Curriculum Builder
# & `stage14d_colab_bundle.zip` (45% Grounded / 15% Abstention /
#  15% General Reasoning & Handoff Replay / 15% Strict JSON / 10% Creative)
# =============================================================================

_STAGE14D_EXTRA_CONCEPT_BANK: tuple[tuple[str, str, list[str]], ...] = (
    (
        "スタック（LIFO）とキュー（FIFO）の取り出し順序の違いを具体例つきで簡潔に説明してください。",
        "スタックは最後に入れた要素を先に取り出す後入れ先出し（LIFO）で関数呼び出し履歴などに使われ、キューは最初に入れた要素から順に取り出す先入れ先出し（FIFO）でジョブ待機列などに使われます。",
        ["LIFO", "FIFO"],
    ),
    (
        "C# の `struct`（値型）と `class`（参照型）のメモリ配置と代入時の挙動の違いは何ですか？",
        "`struct` は値型でスタックや配列内にインライン配置され代入時に値がコピーされます。一方 `class` は参照型でヒープ上に確保され、代入時はオブジェクトへの参照のみがコピーされます。",
        ["値型", "参照型"],
    ),
    (
        "データベースのトランザクションにおける ACID 特性のうち、Atomicity（原子性）と Isolation（独立性）の意味を答えてください。",
        "Atomicity は一連の処理がすべて成功するかすべて取り消されるか（All-or-Nothing）を保証する性質で、Isolation は並行実行される複数のトランザクションが互いに中間状態を見せないよう分離する性質です。",
        ["Atomicity", "Isolation"],
    ),
    (
        "Python でリスト内包表記を使うと通常の `for` ループ＋`append` より高速になりやすい理由を簡潔に述べてください。",
        "リスト内包表記はバイトコードレベルで専用の `LIST_APPEND` 命令を使うため、毎回の `list.append` 属性解決と関数呼び出しのオーバーヘッドが省かれるためです。",
        ["append", "オーバーヘッド"],
    ),
    (
        "CPU のパイプライン処理における分岐予測ミス（Branch Misprediction）が性能低下を招く理由は何ですか？",
        "投機的に先行実行していた命令列を破棄（パイプラインフラッシュ）し、正しい分岐先から命令フェッチをやり直す必要があるため、十数クロックサイクル以上のペナルティが発生します。",
        ["パイプライン", "分岐"],
    ),
    (
        "Git の `git merge` と `git rebase` がコミット履歴に与える違いを簡潔に説明してください。",
        "`git merge` は分岐した履歴を保ったままマージコミットを作成して統合します。一方 `git rebase` は現在のブランチのコミットを別ブランチの先端へ付け替え、一直線の履歴を作ります。",
        ["merge", "rebase"],
    ),
    (
        "SIMD（Single Instruction, Multiple Data）命令が数値配列の加算や内積計算を高速化できる理由は何ですか？",
        "1 本の CPU 命令で複数のデータ要素（例: 256 ビット幅なら float32 を 8 個同時）を並列に演算できるため、ループ反復回数と命令発行数を大幅に減らせるからです。",
        ["SIMD", "並列"],
    ),
    (
        "REST API の設計で HTTP ステータスコード `401 Unauthorized` と `403 Forbidden` はどう使い分けますか？",
        "`401` は認証情報が未提示または無効であることを示し再認証を促す場合に使います。`403` は認証済みであっても対象リソースへのアクセス権限が不足している場合に使います。",
        ["401", "403"],
    ),
    (
        "ガベージコレクションにおける世代別 GC（Generational GC）が効率的に機能する前提仮説は何ですか？",
        "『新しく確保されたオブジェクトの多くは短命ですぐに不要になる』という弱世代仮説に基づき、若い世代（Gen 0）を頻繁かつ短時間で回収することで全体の一時停止時間を抑えます。",
        ["世代", "短命"],
    ),
    (
        "SHA-256 のような暗号学的ハッシュ関数に求められる『衝突耐性（Collision Resistance）』とは何ですか？",
        "内容が異なる 2 つの入力から同一のハッシュ値を生成するペアを計算量的に見つけることが事実上不可能である性質を指します。",
        ["SHA-256", "ハッシュ"],
    ),
    (
        "TCP と UDP の主な違いを信頼性・順序保証・オーバーヘッドの観点で簡潔に整理してください。",
        "TCP は接続確立・再送制御・順序保証を備え信頼性が高い一方、制御オーバーヘッドがあります。UDP はコネクションレスで再送や順序保証を行わない代わりに低遅延・軽量です。",
        ["TCP", "UDP"],
    ),
    (
        "B+ 木（B+ Tree）がリレーショナルデータベースのインデックス構造として広く採用される理由は何ですか？",
        "高い分岐数により木の深さを浅く保ってディスク I/O 回数を抑えられるうえ、すべての実データ参照が葉ノードに集約され横方向リンクで繋がっているため範囲検索が高速だからです。",
        ["B+", "範囲検索"],
    ),
    (
        "Python の `asyncio` による協調的マルチタスクが CPU バウンド処理の高速化に向かない理由は何ですか？",
        "`asyncio` は単一スレッドのイベントループ上で `await` 地点ごとに制御を譲り合う方式であり、I/O 待機は重ねられても CPU 演算自体は並列実行されないためです。",
        ["asyncio", "単一スレッド"],
    ),
    (
        "浮動小数点数 IEEE 754（FP16 / FP32）において、非常に大きい数と非常に小さい数を足したときに起きる『情報落ち』とは何ですか？",
        "指数部を大きい方に合わせて小さい数の仮数部を右シフトした結果、下位ビットが切り捨てられて加算結果に反映されなくなる現象です。",
        ["仮数", "シフト"],
    ),
    (
        "C# の `IDisposable` と `using` ステートメントを使う主な目的は何ですか？",
        "ファイルハンドルやソケットなどのアンマネージドリソースを GC 任せにせず、スコープ終了時（例外発生時を含む）に `Dispose()` を確実に呼び出して即時解放するためです。",
        ["Dispose", "using"],
    ),
    (
        "DNS キャッシュにおける TTL（Time To Live）の値が大きい場合と小さい場合のトレードオフを答えてください。",
        "TTL が大きいと名前解決の問い合わせ回数と遅延を減らせますが、IP 変更の反映が遅くなります。TTL が小さいと切り替えは速い反面、DNS サーバーへの照会負荷が増えます。",
        ["TTL", "キャッシュ"],
    ),
)

_STAGE14D_PASSTHROUGH_SCENARIOS: tuple[tuple[str, str, str, list[str]], ...] = (
    (
        "BorealDB の WAL コンパクション用 Python 実装モジュールと単体テスト一式を作成して。",
        "BorealDB の WAL コンパクション実装（`compact_wal_segments`）および境界値テスト 6 ケース（`test_wal_compaction.py`）のコード成果物を直接出力済みです。CRC32 検証と原子的リネームを備えており、そのまま実行して動作を確認できます。",
        "artifact_summary: BorealDB WAL compaction Python module (`compact_wal_segments`) + 6 unit tests (`test_wal_compaction.py`) with CRC32 verification and atomic rename; delivered directly.",
        ["BorealDB", "compact_wal_segments"],
    ),
    (
        "KestrelFS のバイナリヘッダ解析を行う C# クラスとベンチマークコードを生成して。",
        "KestrelFS のバイナリヘッダ解析クラス（`KestrelHeaderParser`）と `ReadOnlySpan<byte>` ベースのゼロコピーベンチマークコードを直接配信済みです。アラインメント検証と異常ヘッダ時のエラー返却まで組み込んであります。",
        "artifact_summary: C# `KestrelHeaderParser` using `ReadOnlySpan<byte>` zero-copy slicing + benchmark harness; delivered directly.",
        ["KestrelHeaderParser", "ReadOnlySpan<byte>"],
    ),
    (
        "QuartzRPC のタイムアウト監視設定と systemd ユニット定義一式を出力して。",
        "QuartzRPC 用のタイムアウト監視設定ファイル（`quartz_rpc.toml`）と自動再起動ポリシー付きユニット定義を直接提示済みです。設定反映前にパスとポート番号だけ環境に合わせて確認してください。",
        "artifact_summary: QuartzRPC timeout configuration (`quartz_rpc.toml`) and service unit template with restart policy; delivered directly.",
        ["QuartzRPC", "quartz_rpc.toml"],
    ),
    (
        "OrionKV のシャード再配置スクリプトとロールバック手順書をまとめて生成して。",
        "OrionKV のシャード再配置スクリプト（`rebalance_shards.py`）と緊急ロールバック手順書を直接出力済みです。まずは `--dry-run` オプションで移動計画を確認してから本番適用してください。",
        "artifact_summary: OrionKV shard rebalancing script (`rebalance_shards.py`) with `--dry-run` mode and rollback runbook; delivered directly.",
        ["OrionKV", "rebalance_shards.py"],
    ),
    (
        "TopazLog の JSONL 監査ログパーサと機密マスキング検証テストを書いて。",
        "TopazLog の JSONL 監査ログパーサ（`parse_audit_stream`）と `<REDACTED_SECRET_1>` 保持を確認する回帰テストを直接配信済みです。ストリーム読み込み対応のため大容量ログでも省メモリで処理できます。",
        "artifact_summary: TopazLog streaming JSONL parser (`parse_audit_stream`) + `<REDACTED_SECRET_1>` redaction regression tests; delivered directly.",
        ["TopazLog", "parse_audit_stream", "<REDACTED_SECRET_1>"],
    ),
    (
        "AmberCache の LRU エビクション統計ダッシュボード用 HTML/JS を作成して。",
        "AmberCache のヒット率・エビクション推移を可視化するスタンドアロン HTML/JS（`amber_stats.html`）を直接出力済みです。ブラウザで開くだけでローカル JSON レポートを読み込んでグラフ表示できます。",
        "artifact_summary: Standalone HTML/JS dashboard (`amber_stats.html`) visualizing AmberCache hit-rate and LRU eviction metrics; delivered directly.",
        ["AmberCache", "amber_stats.html"],
    ),
)

_STAGE14D_MUL_PROMPTS: tuple[str, ...] = (
    "{a} × {b} の計算結果を簡潔に答えてください。",
    "{a} と {b} を掛けた値はいくつになりますか？",
    "{a} * {b} を計算して答えを教えてください。",
    "整数 {a} に {b} を掛け算した結果を 1 文で答えてください。",
)

_STAGE14D_DIV_PROMPTS: tuple[str, ...] = (
    "{dividend} ÷ {divisor} の商を簡潔に答えてください。",
    "{dividend} を {divisor} で割るといくつになりますか？",
)

_STAGE14D_ADD_SUB_PROMPTS: tuple[tuple[str, str], ...] = (
    ("{a} + {b} の計算結果を教えてください。", "add"),
    ("{a} に {b} を足すといくつになりますか？", "add"),
    ("{a} - {b} の計算結果を答えてください。", "sub"),
    ("{a} から {b} を引いた値はいくつですか？", "sub"),
)

_STAGE14D_A_MUL_B_PLUS_C_RE = re.compile(r"\d+\s*[×*]\s*\d+\s*\+\s*\d+")


def build_passthrough_handoff_system_prompt(persona_id: str = "ja_natural_default") -> str:
    """Exact DirectHALCoreAdapter.synthesize_with_persona system prompt for PASSTHROUGH_ARTIFACT mode."""
    persona_rule = DEFAULT_PERSONA_MODS.get(persona_id, DEFAULT_PERSONA_MODS["ja_natural_default"])
    return (
        f"{PROD_VOICE_SYSTEM_HEADER} "
        "A large code/document artifact has already been delivered directly to the user. "
        f"Write a brief 1-2 sentence handoff summary following this voice rule: {persona_rule}"
    )


def _gen_stage14d_general_reasoning_and_handoff_replay(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 960 diverse general reasoning, math/unit/radix, CS fundamentals, and handoff/PASSTHROUGH_ARTIFACT items.

    Deliberately eliminates the repetitive `a × b + c` template that caused overfitting in Stage-14C,
    and marks items with `needs_teacher_refresh=True` for Step 3.5 frozen-teacher batch refresh.
    """
    items: list[dict[str, Any]] = []
    all_concepts = tuple(_STAGE14C_CONCEPT_BANK) + tuple(_STAGE14D_EXTRA_CONCEPT_BANK)
    gen_sys_variants = (
        (
            "Answer the user's general math, unit conversion, logic, or programming question concisely and accurately "
            "in natural Japanese. Do NOT emit <think> blocks. "
            f"Follow this voice rule strictly: {DEFAULT_PERSONA_MODS['ja_natural_default']}"
        ),
        (
            "You are a concise local technical assistant. Provide an accurate, direct answer in natural Japanese "
            "without unnecessary filler or <think> blocks."
        ),
    )

    # Avoid exact Stage-14C smoke numbers (12 x 13 = 156) and forbidden tokens (264, 52224)
    banned_vals = set(_FORBIDDEN_INT_SET) | {156}

    for i in range(count):
        mode = i % 6
        sys_msg = gen_sys_variants[i % len(gen_sys_variants)]
        sub_cat = "general_reasoning"

        if mode == 0:
            # Pure single multiplication (NO `+ c` suffix!) with diverse phrasing
            a = 11 + ((i * 7 + 3) % 83)
            b = 4 + ((i * 5 + 2) % 34)
            if (a, b) in ((12, 13), (13, 12)):
                a += 2
            ans = a * b
            while ans in banned_vals:
                b += 1
                ans = a * b
            q = _STAGE14D_MUL_PROMPTS[i % len(_STAGE14D_MUL_PROMPTS)].format(a=a, b=b)
            gold = f"{a} × {b} の計算結果は {ans} です。"
            anchors = [str(ans)]
            sub_cat = "single_multiplication"

        elif mode == 1:
            # Exact division or add/sub (diverse arithmetic)
            if (i // 6) % 2 == 0:
                divisor = 3 + ((i * 3) % 23)
                quot = 14 + ((i * 11) % 79)
                while quot in banned_vals or (divisor * quot) in banned_vals:
                    quot += 1
                dividend = divisor * quot
                q = _STAGE14D_DIV_PROMPTS[i % len(_STAGE14D_DIV_PROMPTS)].format(dividend=dividend, divisor=divisor)
                gold = f"{dividend} ÷ {divisor} は {quot} です。"
                anchors = [str(quot)]
                sub_cat = "exact_division"
            else:
                tpl, op = _STAGE14D_ADD_SUB_PROMPTS[i % len(_STAGE14D_ADD_SUB_PROMPTS)]
                a = 140 + ((i * 19) % 780)
                b = 25 + ((i * 13) % 310)
                if op == "sub" and a <= b:
                    a, b = b + 85, a
                ans = (a + b) if op == "add" else (a - b)
                while ans in banned_vals:
                    a += 3
                    ans = (a + b) if op == "add" else (a - b)
                q = tpl.format(a=a, b=b)
                sym = "+" if op == "add" else "-"
                gold = f"{a} {sym} {b} = {ans} です。"
                anchors = [str(ans)]
                sub_cat = "add_sub"

        elif mode == 2:
            # Unit conversion / radix conversion / alignment & logic comparison
            u_kind = (i // 6) % 4
            if u_kind == 0:
                mib = 2 + ((i * 3) % 62)
                kib = mib * 1024
                q = f"{mib} MiB は何 KiB ですか？（1 MiB = 1024 KiB として答えてください）"
                gold = f"{mib} MiB は {mib} × 1024 = {kib} KiB です。"
                anchors = [str(kib)]
            elif u_kind == 1:
                sec_ms = (150 + ((i * 35) % 4500))
                if sec_ms in banned_vals:
                    sec_ms += 10
                sec_val = f"{sec_ms / 1000.0:.3f}".rstrip("0").rstrip(".")
                q = f"{sec_ms} ミリ秒（ms）を秒（s）に換算するといくつになりますか？"
                gold = f"{sec_ms} ミリ秒は {sec_val} 秒です。"
                anchors = [sec_val]
            elif u_kind == 2:
                val = 33 + ((i * 17) % 210)
                if val in banned_vals:
                    val += 1
                hx = f"0x{val:X}"
                q = f"10 進数の {val} を 16 進数（0x 表記）で表すといくつになりますか？"
                gold = f"10 進数の {val} は 16 進数で `{hx}` です。"
                anchors = [hx]
            else:
                val = 290 + ((i * 13) % 1200)
                align = (16, 32, 64, 128, 256)[i % 5]
                aligned = ((val + align - 1) // align) * align
                if aligned in banned_vals:
                    val += align
                    aligned += align
                q = f"メモリサイズ {val} バイトを {align} バイト境界へ切り上げアラインするといくつになりますか？"
                gold = f"{val} バイトを {align} バイト境界へ切り上げると {aligned} バイトです。"
                anchors = [str(aligned)]
            sub_cat = "unit_radix_align"

        elif mode == 3:
            # CS / C# / Python / Network / OS fundamentals (32 diverse concepts)
            q, gold, anchors = all_concepts[(i // 6) % len(all_concepts)]
            sub_cat = "cs_fundamentals"

        elif mode == 4:
            # Crystallized handoff summary after upstream worker delegation (Axis-4 style)
            sdk, pfx, methods = _STAGE14C_SDK_FAMILIES[i % len(_STAGE14C_SDK_FAMILIES)]
            m1, m2 = methods[0], methods[1]
            sec_ph = f"<REDACTED_SECRET_{(i % 3) + 1}>"
            path_ph = f"<LOCAL_PATH_{(i % 3) + 1}>"
            lat_ms = _safe_int(120 + (i % 9) * 35)
            sys_msg = build_grounded_system_prompt(
                persona_id="concise_tech_ja" if (i % 2 == 0) else "ja_natural_default",
                use_triage_head=True,
                use_prod_header=True,
            )
            facts = (
                f"- [UPSTREAM_CRYSTALLIZED_SUMMARY | {sdk} Audit]: "
                f"上位ワーカー監査の結果、{sdk} の `{m1}` と `{m2}` は設定ファイル `{path_ph}` および認証プレースホルダ `{sec_ph}` を"
                f"適切に保持しており、平均応答遅延は {lat_ms} ms で正常稼働が確認された。実鍵展開は一切発生していない。"
            )
            q_u = f"上位ワーカーから返却された {sdk} 監査結果の要点を、パスと機密プレースホルダを保持して簡潔に報告してください。"
            q = f"[USER_QUERY]: {q_u}\n[VERIFIED_FACTS]:\n{facts}"
            gold = (
                f"{sdk} の監査結果要点: `{m1}`・`{m2}` は設定 `{path_ph}` と認証 `{sec_ph}` を安全に保持したまま"
                f"平均遅延 {lat_ms} ms で正常稼働しており、実鍵の漏えいはありません。"
            )
            anchors = [sdk, m1, path_ph, sec_ph, str(lat_ms)]
            sub_cat = "delegation_crystallized_summary"

        else:
            # Exact PASSTHROUGH_ARTIFACT 1-2 sentence handoff summary (DirectHALCoreAdapter parity!)
            u_q, gold_h, fact_h, anchors_h = _STAGE14D_PASSTHROUGH_SCENARIOS[(i // 6) % len(_STAGE14D_PASSTHROUGH_SCENARIOS)]
            persona_id = "concise_tech_ja" if (i % 2 == 0) else "ja_natural_default"
            sys_msg = build_passthrough_handoff_system_prompt(persona_id=persona_id)
            q = f"[USER_QUERY]: {u_q}\n[VERIFIED_FACTS]:\n- {fact_h}"
            gold = gold_h
            anchors = list(anchors_h)
            sub_cat = "passthrough_artifact_handoff"

        items.append(
            {
                "sample_id": f"d14_gr_{i:04d}",
                "category": "general_reasoning_and_handoff_replay",
                "sub_category": sub_cat,
                "needs_teacher_refresh": True,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": anchors,
                "required_json_keys": [],
            }
        )
    return items


def _gen_stage14d_strict_json_items(count: int, rng: random.Random) -> list[dict[str, Any]]:
    """Generate 960 fence-free strict JSON items WITHOUT the repetitive `a × b + c` template."""
    items: list[dict[str, Any]] = []
    sys_msg = (
        "Output ONLY a single valid JSON object matching the user's requested keys and schema. "
        "Do NOT output markdown code fences, <think> tags, or any prose outside the JSON object."
    )
    http_codes = (
        (200, False, "リクエスト正常完了"),
        (201, False, "新規リソース作成完了"),
        (304, False, "未変更のためキャッシュ利用"),
        (400, False, "リクエスト構文不正"),
        (401, False, "認証が必要または認証失敗"),
        (403, False, "アクセス権限不足"),
        (404, False, "対象リソース未検出"),
        (409, False, "リソース状態競合"),
        (429, True, "レート制限超過"),
        (502, True, "上流ゲートウェイ異常"),
        (503, True, "サービス一時利用不可"),
        (504, True, "上流ゲートウェイタイムアウト"),
    )
    banned_vals = set(_FORBIDDEN_INT_SET) | {156}
    for i in range(count):
        sdk, pfx, methods = _STAGE14C_SDK_FAMILIES[i % len(_STAGE14C_SDK_FAMILIES)]
        variant = i % 4
        if variant == 0:
            sibs = list(methods[:3])
            t_idx = i % 3
            lines = []
            obj: dict[str, Any] = {}
            anchors: list[str] = []
            for j, mn in enumerate(sibs):
                rt = _STAGE14C_RETURN_TYPES[(i + j * 4) % len(_STAGE14C_RETURN_TYPES)]
                al = _SAFE_ALIGNMENTS[(i + j) % len(_SAFE_ALIGNMENTS)]
                ec = f"ERR_{pfx}_J{_safe_int(100 + (i + j * 11) % 850):03d}"
                lines.append(f"- [{sdk}.{mn}]: return_type=`{rt}`, align_bytes={al}, error_code=`{ec}`")
                if j == t_idx:
                    obj = {"symbol": f"{sdk}.{mn}", "return_type": rt, "align_bytes": al, "error_code": ec}
                    anchors = [f"{sdk}.{mn}", rt, str(al), ec]
            q = (
                f"[USER_QUERY]: `{obj['symbol']}` の仕様をキー `symbol`, `return_type`, `align_bytes`, `error_code` のみの厳密な JSON で返してください。\n"
                f"[VERIFIED_FACTS]:\n" + "\n".join(lines)
            )
            req_keys = ["symbol", "return_type", "align_bytes", "error_code"]
        elif variant == 1:
            # Clean single multiplication or addition (no `a * b + c`)
            a = 14 + (i % 53)
            b = 5 + (i % 27)
            if (i // 4) % 2 == 0:
                ans = a * b
                while ans in banned_vals:
                    b += 1
                    ans = a * b
                q = f"{a} × {b} の計算結果を、キー `answer`（整数）と `status`（\"ok\"）のみの厳密な JSON で返してください。"
            else:
                ans = a + b * 10
                while ans in banned_vals:
                    a += 1
                    ans = a + b * 10
                q = f"{a} + {b * 10} の合計を、キー `answer`（整数）と `status`（\"ok\"）のみの厳密な JSON で返してください。"
            obj = {"answer": ans, "status": "ok"}
            req_keys = ["answer", "status"]
            anchors = [str(ans), '"ok"']
        elif variant == 2:
            code, retryable, summ = http_codes[(i // 4) % len(http_codes)]
            q = f"HTTP ステータスコード {code} について、キー `code`, `retryable`, `summary` のみの厳密な JSON オブジェクトを返してください。"
            obj = {"code": code, "retryable": retryable, "summary": summ}
            req_keys = ["code", "retryable", "summary"]
            anchors = [str(code), "true" if retryable else "false"]
        else:
            port = _SAFE_PORTS[i % len(_SAFE_PORTS)]
            mn = methods[i % len(methods)]
            q = f"`{sdk}.{mn}` をポート {port} で公開する設定をキー `target`, `port`, `status`（\"ready\"）のみの厳密な JSON で出力してください。"
            obj = {"target": f"{sdk}.{mn}", "port": port, "status": "ready"}
            req_keys = ["target", "port", "status"]
            anchors = [f"{sdk}.{mn}", str(port), '"ready"']

        gold = json.dumps(obj, ensure_ascii=False, separators=(", ", ": "))
        items.append(
            {
                "sample_id": f"d14_sj_{i:04d}",
                "category": "strict_json_format",
                "sub_category": "strict_json_format",
                "needs_teacher_refresh": False,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": gold},
                ],
                "required_anchors": anchors,
                "required_json_keys": req_keys,
            }
        )
    return items


def build_stage14d_curriculum_pool(total_count: int = 6400, seed: int = 20261226) -> list[dict[str, Any]]:
    """Build Stage-14D 6,400-item de-templated MAX_SEQ_LEN=2048 zero-leak curriculum pool.

    Ratios:
      - grounded_synthesis:                   45% (2,880: 1,120 sibling + 1,120 long multi-chunk + 640 CF/replace/partial)
      - epistemic_abstention:                 15% (960)
      - general_reasoning_and_handoff_replay: 15% (960, all tagged needs_teacher_refresh=True)
      - strict_json_format:                   15% (960, de-templated, json.loads verified)
      - neutral_creative_handoff:             10% (640)
    """
    assert total_count >= 100
    n_gs = int(round(total_count * CURRICULUM_RATIOS_14D["grounded_synthesis"]))
    n_ea = int(round(total_count * CURRICULUM_RATIOS_14D["epistemic_abstention"]))
    n_gr = int(round(total_count * CURRICULUM_RATIOS_14D["general_reasoning_and_handoff_replay"]))
    n_sj = int(round(total_count * CURRICULUM_RATIOS_14D["strict_json_format"]))
    n_nc = total_count - (n_gs + n_ea + n_gr + n_sj)

    # For 2,880 grounded_synthesis -> exact 1,120 sibling + 1,120 long + 640 CF/replace/partial
    if n_gs == 2880:
        n_sib, n_long, n_cfrp = 1120, 1120, 640
    else:
        n_sib = int(round(n_gs * (1120.0 / 2880.0)))
        n_long = int(round(n_gs * (1120.0 / 2880.0)))
        n_cfrp = n_gs - n_sib - n_long

    rng = random.Random(seed + 1404)
    sib_items = _gen_stage14c_sibling_distractor_sdk(n_sib, rng)
    long_items = _gen_stage14c_long_multichunk_markdown(n_long, rng)
    cfrp_items = _gen_stage14c_cf_replace_partial(n_cfrp, rng)
    ea_items = _gen_stage14c_abstention_items(n_ea, rng)
    gr_items = _gen_stage14d_general_reasoning_and_handoff_replay(n_gr, rng)
    sj_items = _gen_stage14d_strict_json_items(n_sj, rng)
    nc_items = _gen_stage14c_creative_items(n_nc, rng)

    # Mark ~1,200-1,600 items total for Colab Step 3.5 frozen-teacher batch refresh:
    # all non-B70 `general_reasoning_and_handoff_replay` (960) + long free-form samples (280 long_md + 240 creative = 520)
    for idx_l, it in enumerate(long_items):
        it["needs_teacher_refresh"] = (idx_l % 4 == 0)  # 280 of 1,120
    for it in sib_items + cfrp_items + ea_items:
        it["needs_teacher_refresh"] = False
    for idx_nc, it in enumerate(nc_items):
        it["needs_teacher_refresh"] = (idx_nc < min(240, len(nc_items)))

    pool = sib_items + long_items + cfrp_items + ea_items + gr_items + sj_items + nc_items
    for idx_p, item in enumerate(pool):
        item["source"] = "deterministic_gold_14d"
        item["sample_id"] = f"d14_{idx_p:05d}_{item['sample_id']}"
        item.setdefault("needs_teacher_refresh", False)
        item.setdefault("required_anchors", [])
        item.setdefault("required_json_keys", [])

    audit_curriculum_records(pool, allow_prod_system_header=True)
    return pool


def build_and_pack_stage14d_bundle(
    *,
    output_dir: Path = DEFAULT_STAGE14D_BUNDLE_DIR,
    stage14c_bundle_dir: Path = DEFAULT_STAGE14C_BUNDLE_DIR,
    stage14a_live_jsonl: Path = DEFAULT_BUNDLE_DIR / "b70_live_teacher.jsonl",
    stage14c_live_jsonl: Path = DEFAULT_STAGE14C_BUNDLE_DIR / "b70_live_teacher_14c.jsonl",
    gateway_config_path: Path = DEFAULT_GATEWAY_CONFIG,
    total_corpus: int = 6400,
    b70_extra_target: int = 160,
    b70_wait_ready_sec: int = 2,
    seed: int = 20261226,
    force_rebuild_corpus: bool = False,
) -> dict[str, Any]:
    """Build Stage-14D de-templated 6,400-item zero-leak corpus (`train=5,760` / `val=640`)
    and package `poc/.cache/stage14d_colab_bundle/stage14d_colab_bundle.zip` for `EK-1.16B-52K-v2`."""
    import shutil
    import zipfile
    from poc_b_socket.run_stage14a_slim_prep_and_bundle import build_triage_and_friction_calib_json

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "stage14d_distill_train.jsonl"
    val_path = output_dir / "stage14d_distill_val.jsonl"
    calib_path = output_dir / "triage_and_friction_calib.json"
    plan_v2_path = output_dir / "surgery_plan_ek116b_v2.json"
    kept_path = output_dir / "kept_old_ids.json"
    zip_path = output_dir / "stage14d_colab_bundle.zip"
    stats_path = output_dir / "stage14d_corpus_stats.json"

    # 1. Materialize finalized Copy-Sensitive 24L / FFN 5,120 `ek116b` surgery plan for EK-1.16B-52K-v2
    src_plans_path = stage14c_bundle_dir / "stage14c_pareto_plans.json"
    src_kept_path = stage14c_bundle_dir / "kept_old_ids.json"
    assert src_plans_path.exists() and src_kept_path.exists(), (
        f"Missing Stage-14C finalized ek116b surgery plan in {stage14c_bundle_dir}"
    )

    if (not force_rebuild_corpus) and train_path.exists() and val_path.exists() and stats_path.exists() and zip_path.exists() and plan_v2_path.exists():
        cached_stats = json.loads(stats_path.read_text(encoding="utf-8"))
        cached_stats["reused_existing"] = True
        return cached_stats

    pareto_raw = json.loads(src_plans_path.read_text(encoding="utf-8"))
    ek116b_plan = dict(pareto_raw["plans"]["ek116b"])
    assert int(ek116b_plan["exact_param_count"]) == 1_164_025_856
    assert list(ek116b_plan["dropped_layer_indices"]) == [12, 13, 23, 25]
    assert int(ek116b_plan["student_sensor_layer_idx"]) == 16
    ek116b_plan["schema_version"] = "stage14d_surgery_plan_v2"
    ek116b_plan["plan_key"] = "ek116b_v2"
    ek116b_plan["model_codename"] = "EK-1.16B-52K-v2"
    ek116b_plan["ov_prefix"] = "ek-1.16b-52k-v2"
    ek116b_plan["output_zip_name"] = "ek_116b_52k_v2_distilled_fp16.zip"
    ek116b_plan["output_sha_name"] = "ek_116b_52k_v2_distilled_fp16.sha256"
    plan_v2_path.write_text(json.dumps(ek116b_plan, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(src_kept_path, kept_path)

    src_calib = stage14c_bundle_dir / "triage_and_friction_calib.json"
    if src_calib.exists():
        shutil.copyfile(src_calib, calib_path)
    elif not calib_path.exists():
        build_triage_and_friction_calib_json(calib_path, seed=seed)

    print(f"[Stage-14D Corpus] Building de-templated {total_corpus:,}-item zero-leak curriculum pool...", flush=True)
    pool = build_stage14d_curriculum_pool(total_count=total_corpus, seed=seed)

    # 2. Reuse cached live B70 natural responses (Stage-14A 240 + Stage-14C 150 = up to 390),
    #    filtering out any `a × b + c` template items so zero arithmetic-template overfitting enters Stage-14D.
    reused_b70_records: list[dict[str, Any]] = []
    skipped_template_b70 = 0
    for src_p, tag in ((stage14a_live_jsonl, "14a"), (stage14c_live_jsonl, "14c")):
        if not src_p.exists():
            continue
        for ln in src_p.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                msgs = rec.get("messages", [])
                if len(msgs) < 3:
                    continue
                user_t = str(msgs[-2].get("content", ""))
                if _STAGE14D_A_MUL_B_PLUS_C_RE.search(user_t):
                    skipped_template_b70 += 1
                    continue
                cat = str(rec.get("category", ""))
                if cat == "zero_mod_fundamentals":
                    cat = "general_reasoning_and_handoff_replay"
                if cat not in CURRICULUM_RATIOS_14D:
                    continue
                reused_b70_records.append(
                    {
                        "sample_id": f"d14_reused_{tag}_{rec.get('sample_id', len(reused_b70_records))}",
                        "category": cat,
                        "sub_category": f"reused_{tag}_b70_live",
                        "source": "b70_live_teacher",
                        "needs_teacher_refresh": False,
                        "messages": msgs,
                        "required_anchors": list(rec.get("required_anchors", ())),
                        "required_json_keys": list(rec.get("required_json_keys", ())),
                    }
                )
            except Exception:
                continue
    if reused_b70_records:
        audit_curriculum_records(reused_b70_records, allow_prod_system_header=True)
    print(
        f"[Stage-14D Corpus] Loaded {len(reused_b70_records)} clean cached B70 live records "
        f"(filtered {skipped_template_b70} `a*b+c` template items).",
        flush=True,
    )

    # 3. Optional live B70 augmentation for general_reasoning_and_handoff_replay (fast 2s offline skip)
    live_14d_jsonl = output_dir / "b70_live_teacher_14d.jsonl"
    b70_aug_stats: dict[str, Any] = {"b70_online": False, "total_live_validated": 0}
    if b70_extra_target > 0 and gateway_config_path.exists():
        upstream_url, _upstream_model = load_b70_endpoint_config(gateway_config_path)
        ready, status_s = wait_for_b70_ready(upstream_url, wait_ready_sec=b70_wait_ready_sec, poll_interval_sec=1)
        if ready:
            print(
                f"[Stage-14D B70] Upstream B70 ONLINE ({status_s}) -> augmenting up to {b70_extra_target} "
                f"general_reasoning_and_handoff_replay items (concurrency=2)...",
                flush=True,
            )
            gr_pool = [x for x in pool if x["category"] == "general_reasoning_and_handoff_replay"]
            b70_aug_stats = run_live_b70_synthesis(
                pool=gr_pool,
                checkpoint_jsonl=live_14d_jsonl,
                target_live_count=b70_extra_target,
                concurrency=2,
                max_tokens=384,
                temperature=0.2,
                gateway_config_path=gateway_config_path,
                wait_ready_sec=b70_wait_ready_sec,
            )
        else:
            print(
                f"[Stage-14D B70] Upstream B70 offline/unready ({status_s}) -> skipping live augmentation in <=2s.",
                flush=True,
            )

    live_14d_by_id: dict[str, dict[str, Any]] = {}
    if live_14d_jsonl.exists():
        for ln in live_14d_jsonl.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                live_14d_by_id[str(rec["sample_id"])] = rec
            except Exception:
                continue

    # Merge new live B70 14D records by exact sample_id (marking needs_teacher_refresh=False)
    merged: list[dict[str, Any]] = []
    for item in pool:
        sid = str(item["sample_id"])
        if sid in live_14d_by_id:
            src_rec = live_14d_by_id[sid]
            merged.append(
                {
                    "sample_id": sid,
                    "category": str(item["category"]),
                    "sub_category": str(item.get("sub_category", item["category"])),
                    "source": "b70_live_teacher",
                    "needs_teacher_refresh": False,
                    "messages": src_rec["messages"],
                    "required_anchors": list(item.get("required_anchors", ())),
                    "required_json_keys": list(item.get("required_json_keys", ())),
                }
            )
        else:
            merged.append(
                {
                    "sample_id": sid,
                    "category": str(item["category"]),
                    "sub_category": str(item.get("sub_category", item["category"])),
                    "source": str(item.get("source", "deterministic_gold_14d")),
                    "needs_teacher_refresh": bool(item.get("needs_teacher_refresh", False)),
                    "messages": item["messages"],
                    "required_anchors": list(item.get("required_anchors", ())),
                    "required_json_keys": list(item.get("required_json_keys", ())),
                }
            )

    # Swap cached clean B70 live records into matching categories (preserving exact 6,400 total & category ratios)
    by_cat_gold_idx: dict[str, list[int]] = {}
    for idx_m, rec in enumerate(merged):
        if rec["source"] != "b70_live_teacher":
            by_cat_gold_idx.setdefault(rec["category"], []).append(idx_m)

    reused_injected = 0
    for rec_b in reused_b70_records:
        slots = by_cat_gold_idx.get(rec_b["category"], [])
        if slots:
            slot_i = slots.pop()
            merged[slot_i] = rec_b
            reused_injected += 1

    assert len(merged) == total_corpus, f"Expected {total_corpus}, got {len(merged)}"
    audit = audit_curriculum_records(merged, allow_prod_system_header=True)

    # Stratified 90/10 split -> 5,760 train / 640 val
    rng = random.Random(seed + 1404)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in merged:
        by_cat.setdefault(r["category"], []).append(r)

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    for cat in sorted(by_cat.keys()):
        bucket = list(by_cat[cat])
        rng.shuffle(bucket)
        n_val = max(1, int(round(len(bucket) * 0.10)))
        val_records.extend(bucket[:n_val])
        train_records.extend(bucket[n_val:])

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    with train_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in val_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Package stage14d_colab_bundle.zip
    bundle_files = (
        "kept_old_ids.json",
        "surgery_plan_ek116b_v2.json",
        "stage14d_distill_train.jsonl",
        "stage14d_distill_val.jsonl",
        "triage_and_friction_calib.json",
    )
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in bundle_files:
            fp = output_dir / fn
            assert fp.exists(), f"Missing Stage-14D bundle file: {fp}"
            zf.write(fp, arcname=fn)

    zip_sha = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    zip_mb = round(zip_path.stat().st_size / (1024 ** 2), 3)
    refresh_total = sum(1 for r in merged if r.get("needs_teacher_refresh"))
    refresh_train = sum(1 for r in train_records if r.get("needs_teacher_refresh"))
    refresh_val = sum(1 for r in val_records if r.get("needs_teacher_refresh"))

    summary = {
        "stage": "Stage-14D-Corpus-And-Bundle",
        "model_codename": ek116b_plan["model_codename"],
        "exact_param_count": ek116b_plan["exact_param_count"],
        "total_count": len(merged),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "needs_teacher_refresh_total": refresh_total,
        "needs_teacher_refresh_train": refresh_train,
        "needs_teacher_refresh_val": refresh_val,
        "live_b70_total": sum(1 for r in merged if r["source"] == "b70_live_teacher"),
        "live_b70_reused_clean": reused_injected,
        "live_b70_skipped_template_mul_add": skipped_template_b70,
        "live_b70_new_14d": len(live_14d_by_id),
        "b70_augmentation": b70_aug_stats,
        "train_category_counts": dict(Counter(r["category"] for r in train_records)),
        "val_category_counts": dict(Counter(r["category"] for r in val_records)),
        "sub_category_counts": dict(Counter(r.get("sub_category", r["category"]) for r in merged)),
        "audit": audit,
        "zip_path": str(zip_path),
        "zip_size_mb": zip_mb,
        "zip_sha256": zip_sha,
        "reused_existing": False,
    }
    stats_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Stage-14D Bundle READY] train={len(train_records)} | val={len(val_records)} | "
        f"needs_teacher_refresh={refresh_total} (tr={refresh_train}, va={refresh_val}) | "
        f"live_b70={summary['live_b70_total']} (reused={reused_injected}, new={len(live_14d_by_id)}) | "
        f"zip={zip_mb} MB (sha={zip_sha[:16]}...) | leaks=0",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    raise SystemExit(main())
